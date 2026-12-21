//! SGLang static output frames with explicit last-reader dependencies and fixed budget deduction.
use crate::{Error, Result};
use mimo26f_kernels::host::{ReturnFrameMetrics, ReturnFramePool};

pub(crate) const RESERVE: usize = 4 << 20;
const RESERVATIONS: [usize; 4] = [20 << 20, 36 << 20, 644 << 20, 660 << 20];
fn error(message: &str) -> Error { Error::new(format!("r4-return-frames: {message}")) }
fn mode(value: Option<&str>) -> Result<bool> {
    match value { None | Some("0") => Ok(false), Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_RETURN_FRAMES must be Unicode 0 or 1")) }
}
pub(crate) fn requested() -> Result<bool> {
    let enabled=match std::env::var("IG_MIMO26F_R4_RETURN_FRAMES") {
        Ok(value) => mode(Some(&value)), Err(std::env::VarError::NotPresent) => mode(None),
        Err(_) => Err(error("IG_MIMO26F_R4_RETURN_FRAMES must be Unicode 0 or 1")),
    }?;
    if enabled && std::env::var("IG_MIMO26F_R4_WORKSPACE_EVENTS").as_deref()!=Ok("1") {
        return Err(error("fixed output frames require the qualified workspace event mode"));
    }
    Ok(enabled)
}
pub(crate) fn admit(enabled: bool, device: bool, parallel: bool, capacity: usize, route: bool) -> Result<()> {
    if enabled && (!device || !parallel || !route || !matches!(capacity, 3 | 32 | 64)) {
        return Err(error("fixed outputs require the qualified parallel native matrix device route"));
    }
    Ok(())
}
pub(crate) fn reservation(base: usize, enabled: bool) -> Result<usize> {
    if !enabled { return Ok(base); }
    if ![16 << 20, 32 << 20, 640 << 20, 656 << 20].contains(&base) {
        return Err(error("output reserve requires a qualified matrix factory and cannot be deducted twice"));
    }
    Ok(base + RESERVE)
}
pub(crate) fn valid_reservation(value: usize) -> bool { RESERVATIONS.contains(&value) }

pub(crate) fn resource_line(pools: &[ReturnFramePool]) -> Option<String> {
    if pools.is_empty() { return None; }
    assert_eq!(pools.len(), 8);
    let metrics: [ReturnFrameMetrics; 8] = std::array::from_fn(|i| pools[i].metrics());
    let csv = |field: fn(&ReturnFrameMetrics) -> u64| metrics.iter().map(|m| field(m).to_string()).collect::<Vec<_>>().join(",");
    Some(format!("r4_return_frames=1 r4_return_frame_snapshot=before_current_output_handoff r4_return_frame_cold_allocations={} r4_return_frame_checkouts={} r4_return_frame_reader_records={} r4_return_frame_producer_waits={} r4_return_frame_unread_cancellations={} r4_return_frame_error_drains={} r4_return_frame_live_loans={} r4_return_frame_poisoned={} r4_return_frame_explicit_device_bytes={} r4_return_frame_measured_device_bytes={} r4_return_frame_explicit_host_bytes={} r4_return_frame_pinned_bytes={} r4_return_frame_deducted_reserve_bytes={RESERVE}",
        csv(|m|m.cold_allocations),csv(|m|m.checkouts),csv(|m|m.reader_records),csv(|m|m.producer_waits),csv(|m|m.unread_cancellations),csv(|m|m.error_drains),csv(|m|u64::from(m.live_loan)),csv(|m|u64::from(m.poisoned)),csv(|m|m.explicit_device_bytes as u64),csv(|m|m.measured_device_bytes),csv(|m|m.explicit_host_bytes as u64),csv(|m|m.pinned_bytes as u64)))
}

/// Observations after the real Buffer::drop returns, never a storage ownership token.
#[derive(Default)]
pub(crate) struct Retirement { drops: u64, last: Option<ReturnFrameMetrics> }
impl Retirement {
    pub(crate) fn observe_after_drop(&mut self, owner: u8, snapshot: ReturnFrameMetrics) -> Result<()> {
        let next = self.drops.checked_add(1).ok_or_else(|| error("completed drop counter overflow"))?;
        if snapshot.owner != i32::from(owner) || !snapshot.live_loan || snapshot.poisoned
            || snapshot.cold_allocations != 1 || snapshot.checkouts != next || snapshot.reader_records != next
            || snapshot.producer_waits != next - 1 || snapshot.unread_cancellations != 0 || snapshot.error_drains != 0 {
            return Err(error("actual reader-record snapshot and completed Buffer drop disagree"));
        }
        self.drops = next; self.last = Some(snapshot); Ok(())
    }
    pub(crate) fn json(&self) -> serde_json::Value {
        match self.last {
            None => serde_json::json!({"observed":false,"completed_buffer_drops":0}),
            Some(m) => serde_json::json!({"observed":true,"owner":m.owner,"completed_buffer_drops":self.drops,
                "snapshot_scope":"Actual reader record followed by completed Buffer drop",
                "live_loan_at_reader_record":m.live_loan,"checkouts":m.checkouts,"reader_records":m.reader_records,
                "producer_waits":m.producer_waits,"cold_allocations":m.cold_allocations,"unread_cancellations":m.unread_cancellations,
                "error_drains":m.error_drains,"poisoned":m.poisoned,"explicit_device_bytes":m.explicit_device_bytes,
                "measured_device_bytes":m.measured_device_bytes,"explicit_pool_host_bytes":m.explicit_host_bytes,
                "observation_host_bytes":std::mem::size_of::<Self>(),"pinned_bytes":m.pinned_bytes,
                "deducted_reserve_bytes":RESERVE,"snapshot_gpu_api_calls":0}),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flag_and_actual_factory_scope_are_closed() {
        assert!(!mode(None).unwrap()); assert!(!mode(Some("0")).unwrap()); assert!(mode(Some("1")).unwrap());
        for value in ["", "true", "false", "2", "01", " 1"] { assert!(mode(Some(value)).is_err()); }
        for capacity in [3,32,64] { admit(true,true,true,capacity,true).unwrap(); }
        for capacity in [0,1,2,8,24,512,usize::MAX] { assert!(admit(true,true,true,capacity,true).is_err()); }
        for (device,parallel,route) in [(false,true,true),(true,false,true),(true,true,false)] {assert!(admit(true,device,parallel,3,route).is_err());}
        admit(false,false,false,1,false).unwrap();
    }
    #[test]
    fn reserve_is_deducted_exactly_once_inside_the_unchanged_original_total() {
        for (base,expected) in [16,32,640,656].into_iter().zip([20,36,644,660]) {
            let reserve=reservation(base<<20,true).unwrap();assert_eq!(reserve,expected<<20);assert!(valid_reservation(reserve));
            let total=96usize<<30;let weights=super::super::weight_budget_with_reservation(total,reserve).unwrap();assert_eq!(weights+reserve,total);
            assert_eq!(reservation(base<<20,false).unwrap(),base<<20);assert!(reservation(reserve,true).is_err());
        }
        for base in [0,8,17,24,641] {assert!(reservation(base<<20,true).is_err());}
    }
    fn snapshot(n:u64)->ReturnFrameMetrics {ReturnFrameMetrics{owner:0,explicit_device_bytes:25088,measured_device_bytes:2097152,explicit_host_bytes:512,pinned_bytes:0,cold_allocations:1,checkouts:n,reader_records:n,producer_waits:n-1,unread_cancellations:0,error_drains:0,live_loan:true,poisoned:false}}
    #[test]
    fn final_drop_observation_rejects_stale_or_incomplete_physical_reader_evidence() {
        let mut observer=Retirement::default();assert_eq!(observer.json()["observed"],false);
        for n in 1..=3375 {observer.observe_after_drop(0,snapshot(n)).unwrap();}
        assert_eq!(observer.json()["completed_buffer_drops"],3375);
        let good=snapshot(3376);
        for bad in [ReturnFrameMetrics{owner:1,..good},ReturnFrameMetrics{reader_records:3375,..good},ReturnFrameMetrics{producer_waits:0,..good},ReturnFrameMetrics{live_loan:false,..good},ReturnFrameMetrics{checkouts:3375,..good},ReturnFrameMetrics{error_drains:1,..good},ReturnFrameMetrics{unread_cancellations:1,..good},ReturnFrameMetrics{poisoned:true,..good}] {
            assert!(observer.observe_after_drop(0,bad).is_err());assert_eq!(observer.drops,3375);
        }
        observer.observe_after_drop(0,good).unwrap();assert_eq!(observer.drops,3376);
    }
}


pub(crate) type ComputeStream = std::sync::Arc<std::sync::Mutex<mimo26f_kernels::Stream>>;
pub(crate) fn prepare_compute_stream() -> Result<(ComputeStream,u64)> {
    if mimo26f_kernels::is_stub_build() || mimo26f_kernels::CaptureGuard::active() {
        return Err(error("actual eager compute stream ownership requires CUDA outside capture"));
    }
    let before=mimo26f_kernels::device_memory_info()?.0;
    let stream=mimo26f_kernels::Stream::new_nonblocking()?;
    mimo26f_kernels::mimo26f::r4_group_rows::validate_eager_stream(&stream)?;
    let done=mimo26f_kernels::Event::new_disable_timing()?;
    if let Err(failure)=done.record(&stream).and_then(|_|done.sync()) {
        eprintln!("r4-return-frames: cold compute stream completion unknown: {failure}; aborting with actual owners alive");
        std::process::abort();
    }
    drop(done);
    let after=mimo26f_kernels::device_memory_info()?.0;
    let bytes=before.checked_sub(after).ok_or_else(||error("negative isolated cold compute stream memory delta"))?;
    if bytes>RESERVE as u64 {return Err(error("cold compute stream exceeds the deducted frame reserve"));}
    Ok((std::sync::Arc::new(std::sync::Mutex::new(stream)),bytes))
}
pub(crate) fn compute_stream_host_bytes()->usize {
    std::mem::size_of::<ComputeStream>() + std::mem::size_of::<std::sync::Mutex<mimo26f_kernels::Stream>>()
        + 2*std::mem::size_of::<usize>()
}


pub(crate) fn cold_total_within_reserve(frame:u64,stream:u64)->bool {
    frame.checked_add(stream).is_some_and(|n|n<=RESERVE as u64)
}
#[cfg(test)]
mod retained_stream_tests {
    #[test]
    fn real_stream_owner_is_send_and_cold_capacity_refuses_overflow_or_double_spending() {
        fn assert_send<T:Send>(){} assert_send::<super::ComputeStream>();
        assert!(super::compute_stream_host_bytes()>0);
        for (frame,stream) in [(0,0),(2097152,2097152),(4194304,0)] {assert!(super::cold_total_within_reserve(frame,stream));}
        for (frame,stream) in [(4194304,1),(2097152,2097153),(u64::MAX,1)] {assert!(!super::cold_total_within_reserve(frame,stream));}
        if mimo26f_kernels::is_stub_build() {assert!(super::prepare_compute_stream().is_err());}
    }
}
