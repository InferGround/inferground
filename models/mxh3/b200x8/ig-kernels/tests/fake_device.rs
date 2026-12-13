//! The fake device (`mxh3_kernels::fake`) in its own test binary: `enable` is process-wide, so it must not share a
//! process with the crate's unit tests that expect the no-backend refusals.
//! English-only code.
#![cfg(all(feature = "cuda-ops", feature = "nccl-a2a"))]

use mxh3_kernels::a2a::Exchange;
use mxh3_kernels::fake;
use mxh3_kernels::ops::{DeviceSlice, Ops};
use std::ffi::c_void;

struct Raw(*mut c_void, usize);

impl DeviceSlice for Raw {
    fn as_ptr(&self) -> *mut c_void {
        self.0
    }
    fn bytes(&self) -> usize {
        self.1
    }
}

#[test]
fn fake_device_checks_sizes_and_ranges() {
    if !fake::AVAILABLE {
        // a build with the CUDA backend refuses to fake
        assert!(fake::enable().is_err());
        assert!(!fake::enabled());
        return;
    }
    assert!(Ops::open(0).is_err(), "off until enabled");
    fake::enable().unwrap();
    let ops = Ops::open(0).unwrap();
    assert!(!ops.stream_ptr().is_null());
    // the real glue refuses a zero-byte allocation; so does the fake (FAKE-SKIP-CHECKS A45)
    let e = ops.alloc(0).err().expect("a zero-byte allocation is refused");
    assert!(e.contains("byte count must be positive"), "{e}");
    let a = ops.alloc(1000).unwrap();
    let b = ops.alloc(64).unwrap();
    assert_eq!(a.as_ptr() as usize % 256, 0);
    assert_eq!(b.as_ptr() as usize % 256, 0);

    // exact size: whole buffer, or a view of the right length
    ops.upload(&a, &[0u8; 1000]).unwrap();
    ops.upload(&a.view(0, 400).unwrap(), &[0u8; 400]).unwrap();
    // the A2 run's bug: a short source into the max-sized buffer
    let e = ops.upload(&a, &[0u8; 400]).unwrap_err();
    assert!(e.contains("source holds 400 bytes but the buffer holds 1000"), "{e}");
    let mut d = vec![7u8; 64];
    ops.download(&mut d, &b).unwrap();
    assert!(d.iter().all(|&v| v == 0));
    assert!(ops.download(&mut vec![0u8; 63], &b).is_err());

    // raw ranges: inside, overrunning, outside, after free
    let base = a.as_ptr() as usize;
    ops.upload(&Raw((base + 900) as *mut c_void, 100), &[0u8; 100]).unwrap();
    let e = ops.upload(&Raw((base + 900) as *mut c_void, 101), &[0u8; 101]).unwrap_err();
    assert!(e.contains("overruns"), "{e}");
    let e = ops.upload(&Raw((base + 1000 + 8) as *mut c_void, 8), &[0u8; 8]).unwrap_err();
    assert!(e.contains("outside every live allocation"), "{e}");
    drop(a);
    let e = ops.upload(&Raw(base as *mut c_void, 8), &[0u8; 8]).unwrap_err();
    assert!(e.contains("outside every live allocation"), "{e}");

    // collectives on raw pointers: count per rank, receive = world * count
    let ex = Exchange::open(2, 8, 2).unwrap();
    let send = ops.alloc(16 * 4).unwrap();
    let recv = ops.alloc(8 * 16 * 4).unwrap();
    let s = ops.stream_ptr();
    ex.all_gather_f32_async(send.as_ptr(), recv.as_ptr(), 16, s).unwrap();
    assert!(ex.all_gather_f32_async(send.as_ptr(), recv.as_ptr(), 17, s).is_err());
    // the real glue's argument check: a zero count or a null pointer is refused (FAKE-SKIP-CHECKS A46)
    for e in [
        ex.all_gather_f32_async(send.as_ptr(), recv.as_ptr(), 0, s).unwrap_err(),
        ex.all_to_all_equal_bf16_async(send.as_ptr(), recv.as_ptr(), 0, s).unwrap_err(),
        ex.all_reduce_sum_bf16_async(send.as_ptr(), recv.as_ptr(), 0, s).unwrap_err(),
        ex.all_reduce_sum_bf16_async(std::ptr::null(), recv.as_ptr(), 4, s).unwrap_err(),
    ] {
        assert!(e.contains("bad arguments"), "{e}");
    }
    ex.barrier().unwrap();

    let st = fake::stats();
    assert!(st.contains("bad_frees=0"), "{st}");
}
