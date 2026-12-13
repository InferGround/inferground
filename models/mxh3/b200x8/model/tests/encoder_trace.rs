//! R3 G8b N3 (12-09): the encoder's open / write / close path with IG_MXH3_ENCODER_NO_THP and
//! IG_MXH3_HOSTMEM_TRACE, on the fake device (no-CUDA build), against a stub encoder script that reads its
//! stdin like ffmpeg. Its own process, so turning the fake device on touches no other test.
#![cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]

use std::path::PathBuf;

use mxh3_engine::sgl_serve::device::encoder_roundtrip;
use mxh3_kernels::sgl::DevPtr;

fn scratch(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("encoder_trace-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn stub(dir: &std::path::Path, exit: i32) -> String {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join("ffmpeg-stub.sh");
    // reads every byte of stdin (as ffmpeg does) and ignores the ffmpeg arguments
    std::fs::write(&p, format!("#!/bin/sh\ncat > /dev/null\nexit {exit}\n")).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p.to_str().unwrap().to_string()
}

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split_whitespace().find_map(|t| t.strip_prefix(key)).unwrap_or_else(|| panic!("{key} missing in {line}"))
}

#[test]
fn encoder_trace_and_no_thp_on_the_fake_device() {
    assert!(mxh3_kernels::fake::AVAILABLE, "run in the no-CUDA build (IG_NO_CUDA=1): this test must not be skipped");
    mxh3_kernels::fake::enable().unwrap();
    let d = scratch("ok");
    let prog = stub(&d, 0);
    let (w, h) = (64i64, 32i64);
    let src = mxh3_kernels::fake::alloc((w * h * 3) as usize) as DevPtr;
    let stream = std::ptr::null_mut();

    // trace off: no line, and the path is the plain one (Child::wait)
    assert_eq!(encoder_roundtrip(&prog, &d.join("a.mp4"), w, h, 3, src, stream, false, false).unwrap(), None);

    // trace on, THP left as inherited
    let own = std::fs::read_to_string("/proc/self/status").unwrap();
    let own = own.lines().find_map(|l| l.strip_prefix("THP_enabled:")).unwrap().trim().to_string();
    let l = encoder_roundtrip(&prog, &d.join("b.mp4"), w, h, 3, src, stream, false, true).unwrap().unwrap();
    assert!(l.starts_with("HOSTMEM rank=0 window=encoder "), "{l}");
    assert_eq!(field(&l, "no_thp="), "0");
    assert_eq!(field(&l, "ffmpeg_thp_enabled="), own, "{l}");
    for k in ["compact_stall=+", "thp_fault_alloc=+", "thp_fault_fallback=+", "self_minflt=+", "ffmpeg_anon_huge_kib="] {
        field(&l, k);
    }
    assert!(field(&l, "ffmpeg_minflt=").parse::<u64>().unwrap() > 0, "{l}");
    assert!(field(&l, "ffmpeg_maxrss_kib=").parse::<u64>().unwrap() > 0, "{l}");

    // trace on, THP off in the child: the child's own status says so while it runs
    let l = encoder_roundtrip(&prog, &d.join("c.mp4"), w, h, 3, src, stream, true, true).unwrap().unwrap();
    assert_eq!(field(&l, "no_thp="), "1");
    assert_eq!(field(&l, "ffmpeg_thp_enabled="), "0", "{l}");
    assert_eq!(field(&l, "ffmpeg_anon_huge_kib="), "0", "{l}");

    // a failing encoder is still an error on both paths
    let bad = stub(&scratch("bad"), 3);
    for trace in [false, true] {
        let e = encoder_roundtrip(&bad, &d.join("d.mp4"), w, h, 1, src, stream, true, trace).unwrap_err();
        assert!(e.contains("ffmpeg exited"), "{e}");
    }
}

#[test]
fn encoder_staging_pipe_and_chunk_trace_on_the_fake_device() {
    use mxh3_engine::sgl_serve::device::{encoder_roundtrip_knobs, EncoderKnobs, Staging};
    assert!(mxh3_kernels::fake::AVAILABLE, "run in the no-CUDA build (IG_NO_CUDA=1): this test must not be skipped");
    mxh3_kernels::fake::enable().unwrap();
    let d = scratch("knobs");
    let prog = stub(&d, 0);
    let (w, h) = (64i64, 32i64);
    let src = mxh3_kernels::fake::alloc((w * h * 3) as usize) as DevPtr;
    let stream = std::ptr::null_mut();

    // the memfd staging maps, reports its size and unmaps on drop
    let s = Staging::new(4096, true).unwrap();
    assert_eq!((s.kind(), s.bytes()), ("memfd", 4096));
    drop(s);
    assert_eq!(Staging::new(4096, false).unwrap().kind(), "alloc");

    // chunk trace off: no ENCTRACE line
    let knobs = EncoderKnobs { memfd: true, ..EncoderKnobs::default() };
    let (hm, ct) = encoder_roundtrip_knobs(&prog, &d.join("a.mp4"), w, h, 3, src, stream, knobs, false).unwrap();
    assert_eq!((hm, ct), (None, None));

    // both staging forms, default and a resized pipe: one [received / copied / written] triple per chunk
    for (memfd, pipe) in [(false, 0usize), (true, 0), (true, 1 << 20)] {
        let knobs = EncoderKnobs { memfd, pipe_bytes: pipe, chunk_trace: true, ..EncoderKnobs::default() };
        let (hm, ct) = encoder_roundtrip_knobs(&prog, &d.join("b.mp4"), w, h, 4, src, stream, knobs, true).unwrap();
        assert!(hm.unwrap().starts_with("HOSTMEM rank=0 window=encoder "));
        let l = ct.unwrap();
        assert!(l.starts_with("ENCTRACE rank=0 "), "{l}");
        assert_eq!(field(&l, "staging="), if memfd { "memfd" } else { "alloc" }, "{l}");
        assert_eq!(field(&l, "chunks="), "4", "{l}");
        let size: i64 = field(&l, "pipe_bytes=").parse().unwrap();
        assert!(size > 0, "{l}");
        if pipe > 0 {
            // granted up to fs.pipe-max-size, or refused (a user over fs.pipe-user-pages-soft) and left as it was
            let max: i64 = std::fs::read_to_string("/proc/sys/fs/pipe-max-size").unwrap().trim().parse().unwrap();
            assert!(size == (pipe as i64).min(max) || size <= 65536, "{l}");
        }
        assert!(field(&l, "open_epoch=").parse::<f64>().unwrap() > 1.7e9, "{l}");
        let per: Vec<Vec<f64>> = field(&l, "c=").split(';')
            .map(|c| c.split('/').map(|x| x.parse().unwrap()).collect()).collect();
        assert_eq!(per.len(), 4, "{l}");
        let mut prev = 0.0;
        for c in &per {
            assert!(prev <= c[0] && c[0] <= c[1] && c[1] <= c[2], "{l}");
            prev = c[2];
        }
        let eof: f64 = field(&l, "eof_ms=").parse().unwrap();
        let exit: f64 = field(&l, "exit_ms=").parse().unwrap();
        assert!(prev <= eof && eof <= exit, "{l}");
    }
}

/// A stub encoder that copies its stdin to the output (ffmpeg's last argument), then waits `linger` seconds (the
/// x264 tail and the mux) and exits with `exit`.
fn stub_writing(dir: &std::path::Path, name: &str, exit: i32, linger: f64) -> String {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join(format!("ffmpeg-{name}.sh"));
    std::fs::write(&p, format!("#!/bin/sh\nfor a; do out=$a; done\ncat > \"$out\"\nsleep {linger}\nexit {exit}\n"))
        .unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p.to_str().unwrap().to_string()
}

#[test]
fn encoder_async_close_overlaps_the_next_request() {
    use mxh3_engine::sgl_serve::device::encoder_roundtrip_async;
    assert!(mxh3_kernels::fake::AVAILABLE, "run in the no-CUDA build (IG_NO_CUDA=1): this test must not be skipped");
    mxh3_kernels::fake::enable().unwrap();
    let d = scratch("async");
    let slow = stub_writing(&d, "slow", 0, 2.0);
    let fast = stub_writing(&d, "fast", 0, 0.0);
    let (w, h, chunks) = (64i64, 32i64, 3usize);
    let bytes = (w * h * 3) as usize;
    let src = mxh3_kernels::fake::alloc(bytes) as DevPtr;
    let stream = std::ptr::null_mut();

    // the serial reference: the close on the calling thread
    assert_eq!(encoder_roundtrip(&fast, &d.join("serial.mp4"), w, h, chunks, src, stream, false, false).unwrap(), None);
    let serial = std::fs::read(d.join("serial.mp4")).unwrap();
    assert_eq!(serial.len(), chunks * bytes);

    // back to back: the next request's encoder opens, writes and closes while the first one's is still closing
    let mut next = None;
    let (back, overlapped, r) = encoder_roundtrip_async(&slow, &d.join("first.mp4"), w, h, chunks, src, stream, || {
        next = Some(encoder_roundtrip(&fast, &d.join("second.mp4"), w, h, chunks, src, stream, false, false));
    }).unwrap();
    assert!(overlapped, "the first encoder had exited before the second request's encoder was done");
    assert!(back, "the staging buffer did not come back");
    // the result arrives once the encoder has exited: the output is whole by then
    assert_eq!(r.unwrap(), (chunks * bytes) as u64);
    assert_eq!(next.unwrap().unwrap(), None);
    assert_eq!(std::fs::read(d.join("first.mp4")).unwrap(), serial);
    assert_eq!(std::fs::read(d.join("second.mp4")).unwrap(), serial);

    // a failing encoder: the error comes through the result and the staging buffer still comes back
    let bad = stub_writing(&d, "bad", 3, 0.0);
    let (back, _, r) = encoder_roundtrip_async(&bad, &d.join("bad.mp4"), w, h, chunks, src, stream, || {}).unwrap();
    assert!(back);
    let e = r.unwrap_err();
    assert!(e.contains("ffmpeg exited"), "{e}");
}
