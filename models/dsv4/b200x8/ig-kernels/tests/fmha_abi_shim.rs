//! Round-trip gate for the GCC<=10 FMHA ABI shim (cuda/fmha_abi_shim.cpp).
//!
//! Compiled only when build.rs found the host libstdc++ missing
//! `std::to_chars(char*, char*, float)` / `std::__throw_bad_array_new_length`
//! and therefore compiled the shim. On a GCC >= 11 host this file contributes
//! no tests: the real libstdc++ overload is used and there is nothing to pin.
//!
//! The call goes through `ig_kernels::fmha_abi_shim_to_chars_f32` on purpose:
//! the wrapper pulls in the crate rlib and therefore the native link surface
//! that carries the shim archive.
#![cfg(all(target_os = "linux", fmha_abi_shim))]

use std::ffi::c_char;

/// Format through the shim; `None` when the buffer is too small.
fn fmt_with_cap(value: f32, cap: usize) -> Option<String> {
    let mut buf = vec![0 as c_char; cap];
    let n = ig_kernels::fmha_abi_shim_to_chars_f32(value, &mut buf);
    if n < 0 {
        return None;
    }
    let bytes: Vec<u8> = buf[..n as usize].iter().map(|b| *b as u8).collect();
    String::from_utf8(bytes).ok()
}

fn fmt(value: f32) -> String {
    fmt_with_cap(value, 64).expect("to_chars must fit in 64 bytes")
}

#[test]
fn random_floats_round_trip() {
    // xorshift32: deterministic and dependency-free.
    let mut s: u32 = 0x1234_5678;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    };
    let mut checked = 0usize;
    for _ in 0..4000 {
        let v = f32::from_bits(next());
        if !v.is_finite() {
            continue;
        }
        let text = fmt(v);
        let back: f32 = text.parse().unwrap_or_else(|e| panic!("parse {text:?}: {e}"));
        assert_eq!(
            back.to_bits(),
            v.to_bits(),
            "round-trip mismatch: {v} ({:#010x}) -> {text:?}",
            v.to_bits()
        );
        checked += 1;
    }
    assert!(checked >= 1000, "only {checked} finite samples");
}

#[test]
fn edge_values_round_trip() {
    for v in [
        0.0f32,
        -0.0,
        f32::MIN_POSITIVE,
        f32::from_bits(1), // smallest positive subnormal
        f32::MAX,
        f32::MIN,
        1.0,
        -1.0,
    ] {
        let text = fmt(v);
        let back: f32 = text.parse().unwrap_or_else(|e| panic!("parse {text:?}: {e}"));
        assert_eq!(back.to_bits(), v.to_bits(), "{v} -> {text:?}");
    }
    assert_eq!(fmt(f32::INFINITY), "inf");
    assert_eq!(fmt(f32::NEG_INFINITY), "-inf");
    let nan = fmt(f32::NAN);
    assert!(matches!(nan.as_str(), "nan" | "-nan"), "{nan:?}");
}

#[test]
fn too_small_buffer_is_reported() {
    assert!(fmt_with_cap(1.234_567_8e-30, 4).is_none());
    assert_eq!(fmt_with_cap(1.0, 2).as_deref(), Some("1"));
}
