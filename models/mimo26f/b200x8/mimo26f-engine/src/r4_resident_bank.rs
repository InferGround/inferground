//! Cold physical ownership of the immutable 75-layer expert weight atlas.
use crate::{Error, Result};
use mimo26f_kernels::DeviceBuf;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const LAYERS: usize = 75;
const PER_LAYER: usize = 32 * 6;

fn fail(message: &str) -> Error { Error::new(format!("r4-resident-bank: {message}")) }

fn validate_layer(base: usize, bytes: usize, pointers: &[usize]) -> Result<()> {
    let end = base.checked_add(bytes).ok_or_else(|| fail("arena extent overflow"))?;
    if base == 0 || base % 16 != 0 || pointers.len() != PER_LAYER { return Err(fail("invalid arena geometry")); }
    let mut ranges = Vec::with_capacity(PER_LAYER);
    for (index, &pointer) in pointers.iter().enumerate() {
        let extent = if index % 2 == 0 { 12582912 } else { 3072 };
        let limit = pointer.checked_add(extent).ok_or_else(|| fail("tensor extent overflow"))?;
        if pointer % 16 != 0 || pointer < base || limit > end { return Err(fail("tensor lies outside its actual layer arena")); }
        ranges.push((pointer, limit));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|r| r[0].1 > r[1].0) { return Err(fail("resident tensor ranges overlap")); }
    Ok(())
}

/// Holds real VRAM owners rather than cache views or a synthetic lifetime token.
/// The atlas and every bound graph must be destroyed before releasing this lease.
#[allow(dead_code)]
pub(crate) struct ResidentBank {
    pointers: Vec<usize>,
    _arenas: Vec<Arc<Mutex<DeviceBuf>>>,
    owner: u8,
    thread: ThreadId,
    _actor_local: PhantomData<Rc<()>>,
}

#[allow(dead_code)]
impl ResidentBank {
    pub(crate) fn new(owner: u8, arenas: Vec<Arc<Mutex<DeviceBuf>>>, pointers: Vec<usize>) -> Result<Self> {
        if owner >= 8 || arenas.len() != LAYERS || pointers.len() != LAYERS * PER_LAYER {
            return Err(fail("the complete fixed EP8 trunk bank is required"));
        }
        let mut arena_ranges = Vec::with_capacity(LAYERS);
        for (layer, arena) in arenas.iter().enumerate() {
            let buffer = arena.lock().map_err(|_| fail("resident arena mutex poisoned"))?;
            if !buffer.owns_device_storage() || buffer.device() != i32::from(owner) { return Err(fail("foreign or non-owning arena")); }
            let base = buffer.ptr() as usize;
            validate_layer(base, buffer.bytes(), &pointers[layer * PER_LAYER..(layer + 1) * PER_LAYER])?;
            arena_ranges.push((base, base.checked_add(buffer.bytes()).ok_or_else(|| fail("arena extent overflow"))?));
        }
        arena_ranges.sort_unstable();
        if arena_ranges.windows(2).any(|r| r[0].1 > r[1].0) { return Err(fail("layer arena allocations overlap")); }
        Ok(Self {pointers, _arenas: arenas, owner, thread: thread::current().id(), _actor_local: PhantomData})
    }

    pub(crate) fn pointers(&self) -> Result<&[usize]> {
        if self.thread != thread::current().id() || mimo26f_kernels::host::current_device_index() != i32::from(self.owner) {
            return Err(fail("atlas lease accessed by a foreign actor or device"));
        }
        Ok(&self.pointers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_physical_partition_rejects_foreign_alias_overflow_and_truncation() {
        let base = 0x10000000usize;
        let mut cursor = base;
        let pointers: Vec<_> = (0..PER_LAYER).map(|i| {let p = cursor; cursor += if i % 2 == 0 {12582912} else {3072}; p}).collect();
        assert!(validate_layer(base, cursor - base, &pointers).is_ok());
        let mut bad = pointers.clone(); bad[7] = bad[1];
        assert!(validate_layer(base, cursor - base, &bad).is_err());
        bad = pointers.clone(); bad[0] = base - 16;
        assert!(validate_layer(base, cursor - base, &bad).is_err());
        assert!(validate_layer(base, cursor - base - 16, &pointers).is_err());
        assert!(validate_layer(base, cursor - base, &pointers[..PER_LAYER - 1]).is_err());
        assert!(validate_layer(usize::MAX - 15, 32, &pointers).is_err());
    }
    #[test]
    fn compute_owner_remains_send_with_physical_bank_leases() {
        fn assert_send<T: Send>() {}
        assert_send::<crate::ep8_moe::OwnedExpertCompute>();
        assert_send::<Arc<Mutex<DeviceBuf>>>();
    }
}
