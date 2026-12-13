//! G8b: a scratch arena frozen without being allocated (a combined server starts in its F state with the arena
//! off the device), in its own test binary: the arena and the fake device are process-wide.
//! English-only code.
#![cfg(feature = "cuda-ops")]

use mxh3_kernels::fake;
use mxh3_kernels::ops::{scratch, DeviceSlice, Ops};

#[test]
fn frozen_arena_starts_off_the_device() {
    if !fake::AVAILABLE {
        return; // the CUDA build: covered by the GPU gates
    }
    fake::enable().unwrap();
    let ops = Ops::open(0).unwrap();
    scratch::set_phase(Some(0)).unwrap();
    let a = ops.alloc_scratch(1000).unwrap();
    scratch::set_phase(Some(1)).unwrap();
    let b = ops.alloc_scratch(3000).unwrap();
    scratch::set_phase(None).unwrap();
    let live0 = fake::live_bytes();
    assert_eq!(ops.freeze_scratch().unwrap(), 3072);
    assert_eq!(fake::live_bytes(), live0, "freezing allocates nothing");
    assert!(scratch::committed() && !scratch::resident());
    assert!(scratch::set_phase(Some(0)).is_err(), "the layout is frozen");
    assert!(ops.freeze_scratch().is_err() && ops.commit_scratch().is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a.as_ptr())).is_err(),
            "a frozen arena's buffer panics until it is committed");
    let arena = ops.recommit_scratch().unwrap();
    assert_eq!(arena.bytes(), 3072);
    assert_eq!(fake::live_bytes(), live0 + 3072);
    assert_eq!(a.as_ptr() as usize, arena.as_ptr() as usize);
    assert_eq!(b.view(8, 8).unwrap().as_ptr() as usize, arena.as_ptr() as usize + 8);
    ops.release_scratch(arena).unwrap();
    assert_eq!(fake::live_bytes(), live0);
}
