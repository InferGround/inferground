//! Retire the unused legacy streaming allocation before capacity cache admission.
use crate::resident::WeightArena;
use crate::{Error, Result};
use mimo26f_kernels::host::DeviceBuf;

pub(super) fn retire_unused(arena: &mut WeightArena) -> Result<u64> {
    if arena.bytes() == 0 || !arena.slots().is_empty() {
        return Err(Error::new(
            "capacity-cold-memory: streaming arena is used or already retired",
        ));
    }
    let bytes = arena.bytes() as u64;
    let empty = WeightArena::attach(DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0));
    let old = std::mem::replace(arena, empty);
    drop(old);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::TensorSlot;

    #[test]
    fn unused_real_owner_retires_once_and_registered_storage_stays_intact() {
        if !mimo26f_kernels::is_stub_build() {
            return;
        }
        let mut unused = WeightArena::attach(DeviceBuf::alloc_pinned(4096).unwrap());
        assert_eq!(retire_unused(&mut unused).unwrap(), 4096);
        assert_eq!(unused.bytes(), 0);
        assert!(unused.slots().is_empty());
        assert!(retire_unused(&mut unused).is_err());

        let mut used = WeightArena::attach(DeviceBuf::alloc_pinned(4096).unwrap());
        let slot = TensorSlot {
            name: "registered-expert".into(),
            off: 0,
            len: 16,
        };
        used.register([slot.clone()]).unwrap();
        let pointer = used.view(&slot).ptr();
        assert!(retire_unused(&mut used).is_err());
        assert_eq!(used.bytes(), 4096);
        assert_eq!(used.slots(), std::slice::from_ref(&slot));
        assert_eq!(used.view(&slot).ptr(), pointer);
    }
}
