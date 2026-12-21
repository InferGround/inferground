//! Fixed owner-local executables; the containing Backend drains before field destruction.
use crate::{Error, Result};
use mimo26f_kernels::{Graph, Stream};

pub(crate) const GRAPH_RESERVE: usize = 16 << 20;
pub(crate) const GRAPH_MATRIX_RESERVE: usize = (16 << 20) + GRAPH_RESERVE;
pub(crate) const GRAPH_WIDE_RESERVE: usize = (640 << 20) + GRAPH_RESERVE;
const LAYERS: usize = 75;
pub(super) const REGIONS: usize = 23;

fn error(message: &str) -> Error { Error::new(format!("r4-expert-graphs: {message}")) }

fn mode(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false), Some("1") => Ok(true),
        _ => Err(error("IG_MIMO26F_R4_EXPERT_GRAPHS must be 0 or 1")),
    }
}
pub(crate) fn requested() -> Result<bool> {
    let value = match std::env::var("IG_MIMO26F_R4_EXPERT_GRAPHS") {
        Ok(value) => Some(value), Err(std::env::VarError::NotPresent) => None,
        Err(_) => return Err(error("graph flag must be Unicode")),
    };
    mode(value.as_deref())
}
pub(crate) fn host_profile_requested()->Result<bool> {
    match std::env::var("IG_MIMO26F_R4_HOST_PHASE_PROFILE") {
        Err(std::env::VarError::NotPresent)=>Ok(false),Ok(value) if value=="0"=>Ok(false),
        Ok(value) if value=="1"=>Ok(true),
        _=>Err(error("IG_MIMO26F_R4_HOST_PHASE_PROFILE must be Unicode 0 or 1")),
    }
}
pub(crate) fn elapsed_ns(start:Option<std::time::Instant>)->u64 {
    start.map_or(0,|value|value.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64)
}
pub(crate) fn combined_reservation(base: usize, graphs: bool) -> Result<usize> {
    if !graphs { return Ok(base); }
    match base {
        super::MATRIX_RESERVE => Ok(GRAPH_MATRIX_RESERVE),
        super::WIDE_MATRIX_RESERVE => Ok(GRAPH_WIDE_RESERVE),
        _ => Err(error("graphs require the qualified matrix resident factory")),
    }
}
pub(crate) fn valid_reservation(value: usize) -> bool {
    matches!(value, 0 | super::RESERVE | super::MATRIX_RESERVE | super::WIDE_MATRIX_RESERVE
        | GRAPH_MATRIX_RESERVE | GRAPH_WIDE_RESERVE) || super::return_frames::valid_reservation(value)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Region { pub ptr: usize, pub bytes: usize }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Key {
    pub owner: i32, pub layer: u32, pub stream:usize,pub context: usize,
    // Actual bind-once C ABI owners retain immutable internal allocation addresses.
    pub contexts_and_atlas: [usize; 3],
    pub regions: [Region; REGIONS],
}
impl Key {
    pub(super) fn validate(&self) -> Result<()> {
        if !(0..8).contains(&self.owner) || !(3..78).contains(&self.layer)
            || self.stream==0||self.context == 0 || self.contexts_and_atlas.contains(&0) {
            return Err(error("invalid graph owner, layer or actual context identity"));
        }
        for (index, region) in self.regions.iter().enumerate() {
            let end = region.ptr.checked_add(region.bytes)
                .ok_or_else(|| error("captured region extent overflow"))?;
            if region.ptr == 0 || region.ptr % 16 != 0 || region.bytes == 0 {
                return Err(error("invalid captured allocation address or extent"));
            }
            for previous in &self.regions[..index] {
                let previous_end = previous.ptr.checked_add(previous.bytes)
                    .ok_or_else(|| error("captured region extent overflow"))?;
                if region.ptr < previous_end && previous.ptr < end {
                    return Err(error("captured owning allocations overlap"));
                }
            }
        }
        Ok(())
    }
}
pub(super) struct Slot { pub key: Key, pub graph: Graph }
#[derive(Clone, Copy, Default)]
pub(super) struct Metrics {
    pub captures: u64, pub replays: u64, pub key_checks: u64,
    pub device_bytes: usize, pub explicit_host_bytes: usize,pub topology:[usize;3],
}
pub(super) struct Cache {
    slots: Vec<Slot>, thread: std::thread::ThreadId, metrics: Metrics,
}
impl Cache {
    pub(super) fn admit(slots: Vec<Slot>, before_free: u64, after_free: u64,bound_host_bytes:usize) -> Result<Self> {
        if slots.len() != LAYERS { return Err(error("all 75 static layers must be captured cold")); }
        let bytes = before_free.checked_sub(after_free)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| error("cold graph memory reading grew; allocation isolation is unproven"))?;
        if bytes > GRAPH_RESERVE { return Err(error("actual cold graph device memory exceeds its deducted reserve")); }
        let first = slots[0].key;
        let topology=slots[0].graph.captured_topology().ok_or_else(||error("actual native graph topology was not queried"))?;
        for (index, slot) in slots.iter().enumerate() {
            slot.key.validate()?;
            let mut expected = first; expected.layer = index as u32 + 3;
            if slot.graph.captured_topology()!=Some(topology){return Err(error("native graph topology changed between layers"));}
            if slot.key != expected { return Err(error("cold graph identities do not cover one immutable layer bank")); }
        }
        let explicit_host_bytes = slots.capacity().checked_mul(std::mem::size_of::<Slot>()).and_then(|n|n.checked_add(bound_host_bytes))
            .ok_or_else(|| error("explicit host allocation ledger overflow"))?;
        Ok(Self { slots, thread: std::thread::current().id(), metrics: Metrics {
            captures: LAYERS as u64, device_bytes: bytes, explicit_host_bytes,topology, ..Metrics::default()
        } })
    }
    pub(super) fn validate(&self, key: &Key) -> Result<usize> {
        let index = key.layer.checked_sub(3).map(|n| n as usize)
            .filter(|&n| n < self.slots.len()).ok_or_else(|| error("graph layer is outside the actual bank"))?;
        if self.thread != std::thread::current().id() || self.slots[index].key != *key {
            return Err(error("graph key changed before any round launch"));
        }
        Ok(index)
    }
    pub(super) fn launch(&mut self, key: &Key, stream: &Stream) -> Result<()> {
        if key.stream!=stream.as_raw() as usize{return Err(error("graph replay stream differs from the actual cold binding"));}
        let index = self.validate(key)?;
        self.metrics.key_checks += 1;
        self.slots[index].graph.launch(stream).map_err(|e| error(&e.to_string()))?;
        self.metrics.replays += 1;
        Ok(())
    }
    pub(super) fn metrics(&self) -> Metrics { self.metrics }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key() -> Key {
        Key { owner: 0, layer: 3,stream:0x2000,context: 0x1000, contexts_and_atlas: [1, 2, 3],
            regions: std::array::from_fn(|index| Region { ptr: 0x10000 + index * 0x1000, bytes: 64 }) }
    }
    #[test]
    fn opt_in_and_deducted_capacity_preserve_the_original_total() {
        assert!(!mode(None).unwrap()); assert!(!mode(Some("0")).unwrap()); assert!(mode(Some("1")).unwrap());
        for value in ["", "true", "2", "-1", "+1"] { assert!(mode(Some(value)).is_err()); }
        for base in [super::super::MATRIX_RESERVE, super::super::WIDE_MATRIX_RESERVE] {
            assert_eq!(combined_reservation(base, false).unwrap(), base);
            let reserve = combined_reservation(base, true).unwrap();
            assert_eq!(reserve, base + GRAPH_RESERVE);
            let total = 96usize << 30;
            assert_eq!(super::super::weight_budget_with_reservation(total, reserve).unwrap() + reserve, total);
            assert!(super::super::weight_budget_with_reservation(reserve, reserve).is_err());
        }
        for base in [0, super::super::RESERVE, 24 << 20] { assert!(combined_reservation(base, true).is_err()); }
        assert!(!valid_reservation(17 << 20)); assert!(!valid_reservation(657 << 20));
    }
    #[test]
    fn physical_key_refuses_owner_layer_context_alias_and_extent_corruption() {
        let good = key(); good.validate().unwrap();
        for owner in [-1, 8] { let mut bad = good; bad.owner = owner; assert!(bad.validate().is_err()); }
        for layer in [0, 2, 78] { let mut bad = good; bad.layer = layer; assert!(bad.validate().is_err()); }
        let mut bad=good;bad.stream=0;assert!(bad.validate().is_err());
        let mut moved_stream=good;moved_stream.stream+=16;assert_ne!(moved_stream,good);
        let mut bad = good; bad.context = 0; assert!(bad.validate().is_err());
        let mut bad = good; bad.contexts_and_atlas[0] = 0; assert!(bad.validate().is_err());
        for region in [Region {ptr:0,bytes:64}, Region {ptr:17,bytes:64}, Region {ptr:0x10000,bytes:0}, Region {ptr:usize::MAX-15,bytes:64}] {
            let mut bad = good; bad.regions[0] = region; assert!(bad.validate().is_err());
        }
        let mut bad = good; bad.regions[1] = bad.regions[0]; assert!(bad.validate().is_err());
        let mut moved = good; moved.regions[0].ptr += 16; assert_ne!(moved,good);
        let mut changed = good; changed.contexts_and_atlas[1] += 1; assert_ne!(changed,good);
    }
}
