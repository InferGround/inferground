//! G8b: slabs (`mxh3_kernels::ops::Slab`) in their own test binary: the fake device's byte counts and the region
//! table are process-wide, so this must not share a process with other tests.
//! English-only code.
#![cfg(feature = "cuda-ops")]

use mxh3_kernels::fake;
use mxh3_kernels::ops::{scratch, Ops, Slab};

/// G8b: a slab's buffers follow it through evict / restore; one slab per region; carving stops at the capacity.
#[test]
fn slabs_follow_their_base() {
    if !fake::AVAILABLE {
        return;
    }
    fake::enable().unwrap();
    let ops = Ops::open(0).unwrap();
    assert!(Slab::new(&ops, 1, 64).is_err(), "region 1 is the alias region");
    assert!(Slab::new(&ops, scratch::REGIONS, 64).is_err());
    let live0 = fake::live_bytes();
    let mut s = Slab::new(&ops, scratch::SLAB0, 4096).unwrap();
    assert!(Slab::new(&ops, scratch::SLAB0, 64).is_err(), "one live slab per region");
    let mut t = Slab::new(&ops, scratch::SLAB0 + 1, 1024).unwrap();
    assert_eq!(fake::live_bytes(), live0 + 4096 + 1024);
    let w0 = s.carve(1000).unwrap(); // [0, 1000)
    let w1 = s.carve(10).unwrap(); // [1024, 1034)
    let w2 = s.carve(2000).unwrap(); // [1280, 3280)
    assert!(s.carve(1000).is_err(), "3584 + 1000 > 4096");
    assert_eq!(s.used(), 3280);
    let x = t.carve(512).unwrap();
    let base = s.whole().unwrap().as_ptr() as usize;
    assert_eq!((w0.as_ptr() as usize, w1.as_ptr() as usize, w2.as_ptr() as usize), (base, base + 1024, base + 1280));
    assert!(w0.is_scratch() && w1.is_scratch());
    ops.upload(&w2, &[9u8; 2000]).unwrap();
    // evict: the device memory goes, the buffers panic, the other slab is untouched
    s.evict();
    assert!(!s.resident() && s.whole().is_none());
    assert_eq!(fake::live_bytes(), live0 + 1024);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w1.as_ptr())).is_err());
    ops.upload(&x, &[1u8; 512]).unwrap();
    // restore: another address, the same offsets
    let spacer = ops.alloc(1 << 20).unwrap();
    s.restore(&ops).unwrap();
    assert!(s.restore(&ops).is_err(), "already resident");
    let base2 = s.whole().unwrap().as_ptr() as usize;
    assert_ne!(base2, base);
    assert_eq!(w2.as_ptr() as usize, base2 + 1280);
    ops.upload(&w2, &[9u8; 2000]).unwrap();
    // carved buffers free nothing; the slab frees on drop and gives its region back
    drop((w0, w1, w2, x));
    assert_eq!(fake::live_bytes(), live0 + 4096 + 1024 + (1 << 20));
    drop(s);
    let again = Slab::new(&ops, scratch::SLAB0, 64).unwrap();
    drop((again, t, spacer));
    assert_eq!(fake::live_bytes(), live0);
}
