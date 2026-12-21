//! SGLang fixed execution buffers and shared-read events, adapted to actual Rust allocation ownership.
use std::thread::ThreadId;
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scope { owner:u8, forward:u64, ordinal:u32, layer:u32 }
impl Scope {
    fn valid(self)->bool {self.owner<8&&self.forward>0&&self.ordinal.checked_add(3)==Some(self.layer)&&(3..78).contains(&self.layer)}
    fn follows(self,old:Self)->bool {
        self.owner==old.owner&&((self.forward==old.forward&&self.ordinal==old.ordinal+1)
            ||(self.forward>old.forward&&self.ordinal==0))
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {generation:u64,scope:Scope}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Consumer {stream:usize,context:usize,thread:ThreadId}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {Idle,Writing{dependency_queued:bool},Published,Borrowed,ReaderQueued,Poisoned}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Frame {
    owner:u8,context:usize,generation:u64,last:Option<Scope>,phase:Phase,
    consumer:Option<Consumer>,reader_pending:bool,
}
impl Frame {
    fn new(owner:u8,context:usize)->Result<Self> {
        if owner>=8||context==0{return Err("Invalid actual frame owner/context identity");}
        Ok(Self{owner,context,generation:0,last:None,phase:Phase::Idle,consumer:None,reader_pending:false})
    }
    fn matches(&self,stamp:Stamp)->bool {stamp.generation==self.generation&&Some(stamp.scope)==self.last}
    fn begin(&mut self,scope:Scope)->Result<(Stamp,bool)> {
        if !scope.valid()||scope.owner!=self.owner||self.last.is_some_and(|last|!scope.follows(last))
            ||(self.last.is_none()&&scope.ordinal!=0)
            ||!matches!(self.phase,Phase::Idle|Phase::ReaderQueued) {
            return Err("Frame scope is stale, foreign or still has an accepted owner");
        }
        let generation=self.generation.checked_add(1).ok_or("Frame generation overflow")?;
        let wait=self.reader_pending;self.generation=generation;self.last=Some(scope);
        self.phase=Phase::Writing{dependency_queued:!wait};Ok((Stamp{generation,scope},wait))
    }
    // Call only after the real producer stream accepted its wait on the real reader event.
    fn dependency_queued(&mut self,stamp:Stamp)->Result<()> {
        if !self.matches(stamp)||self.phase!=(Phase::Writing{dependency_queued:false}) {
            return Err("Missing, repeated or foreign reader dependency acknowledgement");
        }
        self.phase=Phase::Writing{dependency_queued:true};Ok(())
    }
    // This is a control transition, not a substitute for real completion evidence.
    fn publish_after_producer_drain(&mut self,stamp:Stamp)->Result<()> {
        if !self.matches(stamp)||self.phase!=(Phase::Writing{dependency_queued:true}) {
            return Err("Output cannot publish before its dependency and producer drain");
        }
        self.reader_pending=false;self.phase=Phase::Published;Ok(())
    }
    fn accept_reader(&mut self,stamp:Stamp,consumer:Consumer)->Result<()> {
        if !self.matches(stamp)||self.phase!=Phase::Published||consumer.stream==0
            ||consumer.context!=self.context||self.consumer.is_some_and(|old|old!=consumer) {
            return Err("Output lease, actual consumer context, stream or thread mismatch");
        }
        self.consumer=Some(consumer);self.phase=Phase::Borrowed;Ok(())
    }
    // Call only after the real last-reader event was recorded successfully.
    fn retire_after_reader_record(&mut self,stamp:Stamp,consumer:Consumer)->Result<()> {
        if !self.matches(stamp)||self.phase!=Phase::Borrowed||self.consumer!=Some(consumer) {
            return Err("Reader cannot release a foreign or unaccepted generation");
        }
        self.reader_pending=true;self.phase=Phase::ReaderQueued;Ok(())
    }
    fn abandon_unread(&mut self,stamp:Stamp)->Result<()> {
        if !self.matches(stamp)||self.phase!=Phase::Published {
            return Err("Only a fully published unread output may be abandoned");
        }
        self.phase=Phase::Idle;Ok(())
    }
    fn poison(&mut self){self.phase=Phase::Poisoned;}
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scope(owner:u8,forward:u64,ordinal:u32)->Scope{Scope{owner,forward,ordinal,layer:ordinal+3}}
    fn consumer()->Consumer{Consumer{stream:0x2000,context:0x1000,thread:std::thread::current().id()}}
    #[test]
    fn all_owners_reuse_one_frame_across_three_persistent_requests_and_every_sparse_layer(){
        for owner in 0..8 {
            let mut frame=Frame::new(owner,0x1000).unwrap();let reader=consumer();let mut calls=0;
            for request in 0..3 {
                for step in 1..16 {
                    for ordinal in 0..75 {
                        let (stamp,wait)=frame.begin(scope(owner,request*16+1+step,ordinal)).unwrap();
                        assert_eq!(wait,calls!=0);if wait{frame.dependency_queued(stamp).unwrap();}
                        frame.publish_after_producer_drain(stamp).unwrap();frame.accept_reader(stamp,reader).unwrap();
                        frame.retire_after_reader_record(stamp,reader).unwrap();calls+=1;
                    }
                }
            }
            assert_eq!(calls,3375);assert_eq!(frame.generation,3375);assert!(frame.reader_pending);
        }
    }
    #[test]
    fn accepted_reader_prevents_reuse_and_stale_or_forged_stamps_do_not_mutate_state(){
        let mut frame=Frame::new(0,0x1000).unwrap();let (stamp,_)=frame.begin(scope(0,2,0)).unwrap();
        frame.publish_after_producer_drain(stamp).unwrap();frame.accept_reader(stamp,consumer()).unwrap();
        let previous=frame.clone();assert!(frame.begin(scope(0,2,1)).is_err());assert!(frame.abandon_unread(stamp).is_err());assert_eq!(frame,previous);
        for bad in [Stamp{generation:0,..stamp},Stamp{scope:scope(1,2,0),..stamp},Stamp{scope:scope(0,3,0),..stamp}] {
            assert!(frame.retire_after_reader_record(bad,consumer()).is_err());assert_eq!(frame,previous);
        }
        frame.retire_after_reader_record(stamp,consumer()).unwrap();let (next,wait)=frame.begin(scope(0,2,1)).unwrap();assert!(wait);
        let previous=frame.clone();assert!(frame.publish_after_producer_drain(next).is_err());assert_eq!(frame,previous);
        frame.dependency_queued(next).unwrap();assert!(frame.dependency_queued(next).is_err());frame.publish_after_producer_drain(next).unwrap();
    }
    #[test]
    fn unread_cancel_and_failed_work_have_distinct_retirement_rules(){
        let mut frame=Frame::new(0,0x1000).unwrap();let (stamp,_)=frame.begin(scope(0,2,0)).unwrap();
        frame.publish_after_producer_drain(stamp).unwrap();frame.abandon_unread(stamp).unwrap();
        let (next,wait)=frame.begin(scope(0,3,0)).unwrap();assert!(!wait);frame.publish_after_producer_drain(next).unwrap();
        frame.accept_reader(next,consumer()).unwrap();assert!(frame.abandon_unread(next).is_err());
        frame.poison();assert!(frame.begin(scope(0,4,0)).is_err());assert!(frame.retire_after_reader_record(next,consumer()).is_err());
    }
    #[test]
    fn actual_consumer_identity_is_fixed_after_first_acceptance(){
        let mut frame=Frame::new(0,0x1000).unwrap();let (stamp,_)=frame.begin(scope(0,2,0)).unwrap();
        frame.publish_after_producer_drain(stamp).unwrap();frame.accept_reader(stamp,consumer()).unwrap();frame.retire_after_reader_record(stamp,consumer()).unwrap();
        let (next,_)=frame.begin(scope(0,2,1)).unwrap();frame.dependency_queued(next).unwrap();frame.publish_after_producer_drain(next).unwrap();
        let other_thread=std::thread::spawn(||std::thread::current().id()).join().unwrap();
        for bad in [Consumer{stream:0,..consumer()},Consumer{stream:0x3000,..consumer()},Consumer{context:0,..consumer()},Consumer{context:0x4000,..consumer()},Consumer{thread:other_thread,..consumer()}] {
            let old=frame.clone();assert!(frame.accept_reader(next,bad).is_err());assert_eq!(frame,old);
        }
        frame.accept_reader(next,consumer()).unwrap();
    }
    #[test]
    fn scope_corruption_duplicate_publish_and_overflow_are_named_refusals(){
        for bad in [scope(8,2,0),scope(0,0,0),scope(0,2,1),scope(0,2,75),Scope{layer:7,..scope(0,2,0)}] {
            let mut frame=Frame::new(0,0x1000).unwrap();let old=frame.clone();assert!(frame.begin(bad).is_err());assert_eq!(frame,old);
        }
        let mut frame=Frame::new(0,0x1000).unwrap();frame.generation=u64::MAX;let old=frame.clone();assert!(frame.begin(scope(0,2,0)).is_err());assert_eq!(frame,old);
        let mut frame=Frame::new(0,0x1000).unwrap();let (stamp,_)=frame.begin(scope(0,2,0)).unwrap();frame.publish_after_producer_drain(stamp).unwrap();
        assert!(frame.publish_after_producer_drain(stamp).is_err());assert!(Frame::new(8,0x1000).is_err());assert!(Frame::new(0,0).is_err());
    }
}

use super::{DeviceBuf, Event, Stream, CaptureGuard, driver_context_identity, set_device};
use crate::Error;
use std::sync::{Arc, Mutex, MutexGuard};

const GUARD_BYTES: usize = 256;
const OUTPUT_BYTES: usize = 6144 * 4;

/// One actual owner's measured fixed output frame, not a borrowed pointer token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReturnFrameMetrics {
    pub owner: i32,
    pub explicit_device_bytes: usize,
    pub measured_device_bytes: u64,
    pub explicit_host_bytes: usize,
    pub pinned_bytes: usize,
    pub cold_allocations: u64,
    pub checkouts: u64,
    pub reader_records: u64,
    pub producer_waits: u64,
    pub unread_cancellations: u64,
    pub error_drains: u64,
    pub live_loan: bool,
    pub poisoned: bool,
}

struct Backing {
    // Options permit destruction under the actual owner before restoring the caller.
    allocation: Option<DeviceBuf>,
    last_reader: Option<Event>,
    frame: Frame,
    producer: Consumer,
    metrics: ReturnFrameMetrics,
}

/// Cold owner-local allocation. Cloning this controller retains real storage.
#[derive(Clone)]
pub struct ReturnFramePool { backing: Arc<Mutex<Backing>> }

/// A non-cloning owner lease carried by the actual returned DeviceBuf.
pub(super) struct Lease { backing: Arc<Mutex<Backing>>, stamp: Stamp }

fn locked(backing: &Mutex<Backing>) -> MutexGuard<'_, Backing> {
    backing.lock().unwrap_or_else(|_| {
        eprintln!("r4-return-frame: poisoned owner mutex; aborting with live storage");
        std::process::abort()
    })
}
fn actual_device() -> crate::Result<i32> {
    let mut device = -1;
    crate::check_rt(unsafe { super::cudaGetDevice(&mut device) }, "r4-return-frame cudaGetDevice")?;
    Ok(device)
}
fn identity(stream: &Stream, owner: i32, context: usize) -> crate::Result<Consumer> {
    if actual_device()? != owner || driver_context_identity()? != context
        || stream.as_raw().is_null() || CaptureGuard::active() || stream.is_capturing()? {
        return Err(Error("r4-return-frame: actual owner/context or eager stream mismatch"));
    }
    Ok(Consumer { stream: stream.as_raw() as usize, context, thread: std::thread::current().id() })
}
fn fatal<T>(result: crate::Result<T>) -> T {
    result.unwrap_or_else(|error| {
        eprintln!("r4-return-frame: completion or owner restoration unknown: {error}; aborting with live storage");
        std::process::abort()
    })
}
fn on_owner<T>(owner: i32, context: usize, f: impl FnOnce() -> crate::Result<T>) -> T {
    let previous = fatal(actual_device());
    let previous_context = fatal(driver_context_identity());
    fatal(set_device(owner));
    if fatal(driver_context_identity()) != context {
        eprintln!("r4-return-frame: allocation context no longer current; aborting with live storage");
        std::process::abort();
    }
    let result = fatal(f());
    fatal(set_device(previous));
    if fatal(driver_context_identity()) != previous_context {
        eprintln!("r4-return-frame: caller context restoration failed; aborting with live storage");
        std::process::abort();
    }
    result
}

impl ReturnFramePool {
    /// Cold admission requires the actual eager nonblocking producer stream.
    pub fn new(owner: u8, producer: &Stream) -> crate::Result<Self> {
        if owner >= 8 || crate::is_stub_build() {
            return Err(Error("r4-return-frame: actual CUDA owner required"));
        }
        crate::glm53::r4_group_rows::validate_eager_stream(producer)?;
        let context = driver_context_identity()?;
        let producer_identity = identity(producer, i32::from(owner), context)?;
        let before = super::device_memory_info()?.0;
        let mut allocation = DeviceBuf::alloc(OUTPUT_BYTES + 2 * GUARD_BYTES)?;
        allocation.write(0, &vec![0x5a; allocation.bytes()])?;
        let last_reader = Event::new_disable_timing()?;
        // Materialize the real ordering event before the isolated cold-memory reading.
        fatal(last_reader.record(producer)); fatal(last_reader.sync());
        let after = super::device_memory_info()?.0;
        let measured = before.checked_sub(after)
            .ok_or(Error("r4-return-frame: negative isolated cold allocation delta"))?;
        if measured > 4 << 20 {
            return Err(Error("r4-return-frame: cold allocation exceeds its four MiB reserve"));
        }
        let metrics = ReturnFrameMetrics {
            owner: i32::from(owner), explicit_device_bytes: allocation.bytes(), measured_device_bytes: measured,
            explicit_host_bytes: std::mem::size_of::<Self>() + std::mem::size_of::<Mutex<Backing>>()
                + 2 * std::mem::size_of::<usize>(), pinned_bytes: 0, cold_allocations: 1,
            checkouts: 0, reader_records: 0, producer_waits: 0, unread_cancellations: 0,
            error_drains: 0, live_loan: false, poisoned: false,
        };
        Ok(Self { backing: Arc::new(Mutex::new(Backing {
            allocation: Some(allocation), last_reader: Some(last_reader),
            frame: Frame::new(owner, context).map_err(Error)?, producer: producer_identity, metrics,
        })) })
    }

    /// Lend exactly one output. A retained handle blocks reuse even after reader record.
    pub fn checkout(&self, producer: &Stream, forward: u64, ordinal: u32, layer: u32) -> crate::Result<DeviceBuf> {
        let mut backing = locked(&self.backing);
        if !loan_available(backing.metrics.live_loan) {
            return Err(Error("r4-return-frame: previous owning output handle remains live"));
        }
        let actual = identity(producer, backing.metrics.owner, backing.frame.context)?;
        if actual != backing.producer {
            return Err(Error("r4-return-frame: producer stream, context or thread changed"));
        }
        let scope = Scope { owner: backing.frame.owner, forward, ordinal, layer };
        // Validate on a copy, so a refused scope or wait cannot partially publish credit.
        let mut next = backing.frame.clone();
        let (stamp, wait) = next.begin(scope).map_err(Error)?;
        if wait {
            producer.wait(backing.last_reader.as_ref().expect("actual reader owner"))?;
            next.dependency_queued(stamp).map_err(Error)?;
            backing.metrics.producer_waits += 1;
        }
        backing.frame = next;
        backing.metrics.live_loan = true;
        backing.metrics.checkouts += 1;
        let ptr = backing.allocation.as_ref().expect("actual allocation owner").ptr_at(GUARD_BYTES);
        Ok(DeviceBuf {
            ptr: ptr as *mut _, host: std::ptr::null_mut(), bytes: OUTPUT_BYTES,
            dev: backing.metrics.owner, owned: false, mapped: 0,
            return_lease: Some(Lease { backing: Arc::clone(&self.backing), stamp }),
            retained_parent: None,
        })
    }

    /// Qualification-only query of the actual recorded last-reader event.
    pub fn qualification_reader_pending(&self) -> crate::Result<bool> {
        let backing = locked(&self.backing);
        if actual_device()? != backing.metrics.owner || driver_context_identity()? != backing.frame.context
            || !backing.frame.reader_pending || backing.frame.phase != Phase::ReaderQueued {
            return Err(Error("r4-return-frame: no actual pending-reader witness in this owner scope"));
        }
        Ok(!backing.last_reader.as_ref().expect("actual reader owner").query()?)
    }

    /// CPU-only witness. Its Arc continues to own the real allocation and event.
    pub fn metrics(&self) -> ReturnFrameMetrics { locked(&self.backing).metrics }

    /// Read guards only after the caller has drained every submitted producer/reader.
    ///
    /// # Safety
    /// No GPU operation may be accessing this frame during the complete readback.
    pub unsafe fn qualification_allocation_image(&self) -> crate::Result<Vec<u8>> {
        let backing = locked(&self.backing);
        if actual_device()? != backing.metrics.owner || driver_context_identity()? != backing.frame.context {
            return Err(Error("r4-return-frame: guard read owner/context mismatch"));
        }
        let allocation = backing.allocation.as_ref().expect("actual allocation owner");
        let mut bytes = vec![0; allocation.bytes()]; allocation.read(0, &mut bytes)?; Ok(bytes)
    }
}

impl Lease {
    /// # Safety
    /// The original producer final event must have completed, including all failed work.
    pub(super) unsafe fn publish_after_drain(&self) -> crate::Result<()> {
        let mut backing = locked(&self.backing);
        if actual_device()? != backing.metrics.owner || driver_context_identity()? != backing.frame.context
            || std::thread::current().id() != backing.producer.thread {
            return Err(Error("r4-return-frame: producer publication owner/context/thread mismatch"));
        }
        backing.frame.publish_after_producer_drain(self.stamp).map_err(Error)
    }

    pub(super) fn bind_reader(&self, stream: &Stream) -> crate::Result<()> {
        let mut backing = locked(&self.backing);
        let consumer = identity(stream, backing.metrics.owner, backing.frame.context)?;
        // Reject the entire state/identity transition before any cold runtime query.
        let mut next = backing.frame.clone(); next.accept_reader(self.stamp, consumer).map_err(Error)?;
        if backing.frame.consumer.is_none() {
            crate::glm53::r4_group_rows::validate_eager_stream(stream)?;
        }
        backing.frame = next; Ok(())
    }

    /// # Safety
    /// All reads have been queued on this bound stream; no later operation may use the loan.
    pub(super) unsafe fn record_last_reader(&self, stream: &Stream) -> crate::Result<()> {
        let mut backing = locked(&self.backing);
        let consumer = identity(stream, backing.metrics.owner, backing.frame.context)?;
        let mut next = backing.frame.clone();
        next.retire_after_reader_record(self.stamp, consumer).map_err(Error)?;
        backing.last_reader.as_ref().expect("actual reader owner").record(stream)?;
        backing.frame = next; backing.metrics.reader_records += 1; Ok(())
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut backing = locked(&self.backing);
        if !backing.metrics.live_loan || !backing.frame.matches(self.stamp) {
            eprintln!("r4-return-frame: duplicate or stale physical owner lease; aborting with live storage");
            std::process::abort();
        }
        match backing.frame.phase {
            Phase::Published => {
                fatal(backing.frame.abandon_unread(self.stamp).map_err(Error));
                backing.metrics.unread_cancellations += 1;
            },
            Phase::ReaderQueued => (),
            Phase::Writing { .. } | Phase::Borrowed => {
                // Error-only cleanup: never an unproven return of storage credit.
                on_owner(backing.metrics.owner, backing.frame.context, || {
                    if CaptureGuard::active() {
                        return Err(Error("r4-return-frame: unfinished loan dropped during capture"));
                    }
                    crate::check_rt(unsafe { super::cudaDeviceSynchronize() }, "r4-return-frame error-only device drain")
                });
                backing.frame.reader_pending = false;
                backing.frame.poison(); backing.metrics.poisoned = true;
                backing.metrics.error_drains += 1;
            },
            _ => {
                eprintln!("r4-return-frame: impossible owner release state; aborting with live storage");
                std::process::abort();
            }
        }
        backing.metrics.live_loan = false;
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        if self.metrics.live_loan {
            eprintln!("r4-return-frame: allocation teardown with live owning loan");
            std::process::abort();
        }
        on_owner(self.metrics.owner, self.frame.context, || {
            if self.frame.reader_pending {
                self.last_reader.as_ref().expect("actual reader owner").sync()?;
            }
            // Complete all access before either actual owning field is destroyed.
            drop(self.last_reader.take()); drop(self.allocation.take()); Ok(())
        });
    }
}

impl DeviceBuf {
    /// Pure CPU snapshot; this neither retains nor releases any storage ownership.
    pub fn return_frame_metrics(&self)->Option<ReturnFrameMetrics> {
        self.return_lease.as_ref().map(|lease|locked(&lease.backing).metrics)
    }
    /// # Safety
    /// See the original producer-final-event requirement of the fixed output frame contract.
    pub unsafe fn publish_return_frame_after_drain(&self) -> crate::Result<()> {
        match &self.return_lease { Some(lease) => unsafe { lease.publish_after_drain() }, None => Ok(()) }
    }
    /// Bind before any GPU reader uses a fixed output frame; direct allocations are unchanged.
    pub fn bind_return_frame_reader(&self, stream: &Stream) -> crate::Result<()> {
        match &self.return_lease { Some(lease) => lease.bind_reader(stream), None => Ok(()) }
    }
    /// # Safety
    /// No further GPU use is permitted after recording the bound stream's last reader.
    pub unsafe fn record_return_frame_last_reader(&self, stream: &Stream) -> crate::Result<()> {
        match &self.return_lease { Some(lease) => unsafe { lease.record_last_reader(stream) }, None => Ok(()) }
    }
}


fn loan_available(live: bool) -> bool { !live }

#[cfg(test)]
mod physical_owner_admission_tests {
    use super::*;
    #[test]
    fn recorded_reader_does_not_release_the_still_owned_device_buffer() {
        let mut frame = Frame::new(0, 0x1000).unwrap();
        let scope = Scope { owner: 0, forward: 2, ordinal: 0, layer: 3 };
        let (stamp, _) = frame.begin(scope).unwrap();
        frame.publish_after_producer_drain(stamp).unwrap();
        let consumer = Consumer { stream: 0x2000, context: 0x1000, thread: std::thread::current().id() };
        frame.accept_reader(stamp, consumer).unwrap();
        frame.retire_after_reader_record(stamp, consumer).unwrap();
        assert_eq!(frame.phase, Phase::ReaderQueued);
        assert!(!loan_available(true));
        assert!(loan_available(false));
    }
    #[test]
    fn declarations_only_never_constructs_an_actual_frame() {
        if crate::is_stub_build() {
            let stream = Stream::from_raw(0x2000usize as *mut _);
            assert!(ReturnFramePool::new(0, &stream).is_err());
            assert!(ReturnFramePool::new(8, &stream).is_err());
        }
    }
}
