//! Cross-check between the build script's ABI-shim decision and the host libstdc++.
//!
//! Guards the class of bug found on a B200 host (2026-09-23): the probe compared the
//! last `nm -D` token for exact equality, but dynamic symbol names carry an
//! `@@GLIBCXX_x.y.z` version suffix, so the shim was compiled on a host that
//! already exports both symbols. This test fails whenever build.rs's
//! `fmha_abi_shim` cfg disagrees with the symbols the linker actually sees.
//!
//! Excluded from `ig_no_cuda` builds, where the shim is irrelevant (the prebuilt
//! archives are not linked at all).
#![cfg(all(target_os = "linux", not(ig_no_cuda)))]

use std::process::Command;

/// Mirrors `host_lacks_shim_symbols()` in build.rs: `(to_chars, throw)` presence,
/// or `None` when the probe cannot answer (then build.rs skips the shim).
fn host_symbols() -> Option<(bool, bool)> {
    let cxx = std::env::var("CXX").unwrap_or_else(|_| "g++".into());
    let out = Command::new(&cxx)
        .arg("-print-file-name=libstdc++.so.6")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let lib = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if lib.is_empty() {
        return None;
    }
    let out = Command::new("nm")
        .args(["-D", "--defined-only", &lib])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let has = |sym: &str| {
        text.lines().any(|l| {
            l.split_whitespace().last().is_some_and(|name| {
                name == sym
                    || name
                        .strip_prefix(sym)
                        .is_some_and(|rest| rest.starts_with('@'))
            })
        })
    };
    Some((
        has("_ZSt8to_charsPcS_f"),
        has("_ZSt28__throw_bad_array_new_lengthv"),
    ))
}

#[test]
fn shim_decision_matches_host_libstdcxx() {
    match host_symbols() {
        Some((to_chars, throw_bad)) => assert_eq!(
            to_chars && throw_bad,
            !cfg!(fmha_abi_shim),
            "build.rs shim decision disagrees with the host libstdc++: \
             host_has_both={} but fmha_abi_shim={}",
            to_chars && throw_bad,
            cfg!(fmha_abi_shim)
        ),
        None => assert!(
            !cfg!(fmha_abi_shim),
            "the libstdc++ probe could not answer yet the shim was compiled"
        ),
    }
}
