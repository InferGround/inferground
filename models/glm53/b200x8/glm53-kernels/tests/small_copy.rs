//! The step's own small copies by kernel (`host::use_small_copy_kernel`), in a process of its own:
//! the switch is process-wide. The declarations-only build's kernel copies at once, so the bytes
//! and the recorded layout can be checked without a device.

use std::ffi::c_void;

use glm53_kernels::host::{stage_only, use_small_copy_kernel, DeviceBuf, Stream};
use glm53_kernels::{d2h_async, h2d_async, is_stub_build};

#[test]
fn uploads_and_read_backs_go_through_the_kernel_once_it_is_on() {
    if !is_stub_build() {
        eprintln!("skipped: checks the declarations-only build");
        return;
    }
    let stream = Stream::per_thread();
    let mut memory = vec![0u64; 512];
    let bytes = memory.len() * 8;
    let mut device = DeviceBuf::from_dev_ptr(memory.as_mut_ptr() as *mut c_void, bytes);
    let stage = DeviceBuf::alloc_pinned(bytes).unwrap();
    let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();

    // Off: the copy engines, which this build does not have.
    assert!(h2d_async(&mut device, 0, &data, &stage, 0, &stream).is_err());
    assert!(device.read(0, &mut [0; 4]).is_err());

    use_small_copy_kernel();
    for (off, stage_off, len) in [(0, 0, 4), (16, 64, 1000), (3, 1, 13), (8, 16, 64)] {
        h2d_async(&mut device, off, &data[..len], &stage, stage_off, &stream).unwrap();
        let mut back = vec![0; len];
        device.read(off, &mut back).unwrap();
        assert_eq!(back, data[..len], "upload and read of {len} bytes at {off}");
        d2h_async(&stage, 2048, &device, off, len, &stream).unwrap();
        assert_eq!(&stage.host_bytes().unwrap()[2048..2048 + len], &data[..len], "read-back of {len} bytes at {off}");
    }

    // A replayed step stages the same bytes and records the same copy, and launches nothing.
    let before = memory.clone();
    let (staged, layout) = stage_only(|| h2d_async(&mut device, 0, &data[5..21], &stage, 32, &stream)).unwrap();
    staged.unwrap();
    assert_eq!((layout.len(), layout[0].bytes), (1, 16));
    assert_eq!(&stage.host_bytes().unwrap()[32..48], &data[5..21]);
    assert_eq!(memory, before);
}
