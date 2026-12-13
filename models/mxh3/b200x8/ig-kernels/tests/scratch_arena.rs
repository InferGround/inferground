//! R3 G8a: the scratch arena (`mxh3_kernels::ops::scratch`) in its own test binary: the arena and the fake device
//! are process-wide, so this must not share a process with other tests.
//! English-only code.
#![cfg(feature = "cuda-ops")]

use mxh3_kernels::fake;
use mxh3_kernels::ops::{scratch, DeviceSlice, Ops};

#[test]
fn phases_share_one_arena() {
    if !fake::AVAILABLE {
        return; // the CUDA build: covered by the GPU gates
    }
    fake::enable().unwrap();
    let ops = Ops::open(0).unwrap();
    // no phase: a plain allocation
    let plain = ops.alloc_scratch(512).unwrap();
    assert!(!plain.is_scratch());
    assert!(scratch::set_phase(Some(scratch::PHASES)).is_err());
    let live0 = fake::live_bytes();
    scratch::set_phase(Some(0)).unwrap();
    let a = ops.alloc_scratch(1000).unwrap(); // phase 0: [0, 1024)
    let b = ops.alloc_scratch(300).unwrap(); // phase 0: [1024, 1536)
    scratch::set_phase(Some(1)).unwrap();
    let c = ops.alloc_scratch(4000).unwrap(); // phase 1: [0, 4096)
    scratch::set_phase(None).unwrap();
    let d = ops.alloc_scratch(64).unwrap(); // plain again
    assert!(a.is_scratch() && b.is_scratch() && c.is_scratch() && !d.is_scratch());
    assert_eq!((a.bytes(), b.bytes(), c.bytes()), (1000, 300, 4000));
    assert_eq!(&scratch::sizes()[..2], &[1536, 4096]);
    assert_eq!(fake::live_bytes(), live0 + 64, "nothing of the arena is allocated before the commit");
    // a buffer of the arena used before the commit panics
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| a.as_ptr())).is_err());
    let arena = ops.commit_scratch().unwrap().expect("two phases claimed bytes");
    assert_eq!(arena.bytes(), 4096, "the arena holds the larger phase");
    assert_eq!(fake::live_bytes(), live0 + 64 + 4096);
    let base = arena.as_ptr() as usize;
    assert_eq!(a.as_ptr() as usize, base);
    assert_eq!(b.as_ptr() as usize, base + 1024);
    assert_eq!(c.as_ptr() as usize, base, "phase 1 overlays phase 0");
    assert_eq!(c.view(100, 8).unwrap().as_ptr() as usize, base + 100);
    // the fake range checks see the arena: in-range uploads pass, an overrun of the arena is refused
    ops.upload(&b, &[7u8; 300]).unwrap();
    ops.upload(&c, &[1u8; 4000]).unwrap();
    // committed: no more phases; later scratch requests are plain allocations
    assert!(scratch::set_phase(Some(0)).is_err());
    assert!(ops.commit_scratch().is_err());
    let e = ops.alloc_scratch(128).unwrap();
    assert!(!e.is_scratch());
    // G8b: the arena leaves the device and comes back (same layout, another address); its buffers follow
    assert!(scratch::resident());
    let not_arena = ops.alloc(4096).unwrap();
    assert!(ops.release_scratch(not_arena).is_err(), "only the arena itself can be released");
    assert!(ops.recommit_scratch().is_err(), "a resident arena cannot be committed again");
    ops.release_scratch(arena).unwrap();
    assert!(!scratch::resident() && scratch::committed());
    assert_eq!(fake::live_bytes(), live0 + 64 + 128);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.as_ptr())).is_err(),
            "a released arena's buffer panics when used");
    let spacer = ops.alloc(1 << 20).unwrap(); // the next arena lands elsewhere
    let arena = ops.recommit_scratch().unwrap();
    assert_eq!(arena.bytes(), 4096);
    let base2 = arena.as_ptr() as usize;
    assert_ne!(base2, base);
    assert_eq!(b.as_ptr() as usize, base2 + 1024);
    ops.upload(&c, &[1u8; 4000]).unwrap();
    assert!(scratch::set_phase(Some(0)).is_err(), "the layout stays frozen");
    // aliases: a tagged buffer's alias is the same tagged pointer; a plain one's resolves to the same address and
    // frees nothing
    let ab = b.alias();
    assert!(ab.is_scratch() && ab.as_ptr() == b.as_ptr() && ab.bytes() == 300);
    let live = fake::live_bytes();
    let ad = d.alias();
    assert!(ad.is_scratch() && ad.as_ptr() == d.as_ptr());
    ops.upload(&ad, &[3u8; 64]).unwrap();
    drop(ad);
    assert_eq!(fake::live_bytes(), live, "an alias frees nothing");
    // dropping arena buffers frees nothing; the arena itself frees on drop
    drop((a, b, c, ab));
    assert_eq!(fake::live_bytes(), live0 + 64 + 4096 + 128 + (1 << 20));
    drop(arena);
    assert_eq!(fake::live_bytes(), live0 + 64 + 128 + (1 << 20));
    drop((plain, d, e, spacer));
}
