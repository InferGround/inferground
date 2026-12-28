//! The latched-CUDA-error attribution discipline (the kernel host layer).
//!
//! The expensive lesson this file pins down (2026-09-28, ledger entries around
//! #104/#105): an unresolved device symbol left a *sticky* error in the thread's
//! last-error slot, and because every wrapper consumed it with
//! `cudaGetLastError()` and returned a bare boolean, the operation name of the
//! first unrelated launch after the fault was reported as the cause - the device
//! forward blamed `glm53f_rms_norm`, the e3 test blamed
//! `glm53f_kv_write_mla_params`, and the EP8 lane blamed `glm53f_grouped_gemm`, for
//! one fault. Several multi-GPU leases went into that misattribution.
//!
//! The checks below are constructive, not tolerance-based:
//!
//!   1. a *known-stale* code injected before a failing operation must be named by
//!      its code next to the operation (and the bare operation name must not be
//!      the whole message any more);
//!   2. the consumer drains the slot, so the same fault can never be charged to a
//!      second, innocent operation;
//!   3. the named drain at stream/context bring-up separates a *latched* error
//!      from a *fresh* one: after the drain, a failing operation reports code `0`
//!      (no CUDA error latched - the wrapper rejected its arguments);
//!   4. the CUDA sources themselves must keep peeking rather than consuming, which
//!      is what lets (1) and (2) hold on hardware at all.

use glm53f_kernels::test_hooks;
use glm53f_kernels::{check, clear_latched, Fp8Error};
use glm53f_kernels::host::Stream;

/// The code the observed 2026-09-28 fault surfaces as: `cudaErrorUnspecifiedLaunchFailure`.
const STALE: i32 = 719;

#[test]
fn w1_device_error_attribution_is_self_locating() {
    if !test_hooks::stub_mode() {
        eprintln!(
            "glm53f-w1-error-attribution SKIP: hardware build, the injection seam is inert \
             (the real runtime owns the thread's last-error slot)"
        );
        return;
    }
    // A known-stale code, exactly as an earlier unchecked call would leave it.
    test_hooks::set_latched_error_code(STALE);
    let e = check(0, "glm53f_rms_norm").unwrap_err();
    assert!(
        e.0.contains("cuda error 719"),
        "the stale code must be named, not just the operation: {}",
        e.0
    );
    assert!(
        e.0.contains("glm53f_rms_norm"),
        "the operation that observed it must still be named: {}",
        e.0
    );
    assert_ne!(
        e.0, "glm53f_rms_norm",
        "the bare operation name is the old, unattributable message shape"
    );
    assert!(
        test_hooks::stub_mode(),
        "the injected code only exists in a declarations-only build"
    );
    assert_eq!(
        test_hooks::peek_latched_error_code(),
        0,
        "the consumer must drain the slot, so the fault is reported exactly once"
    );

    // The engine sees the crate error through `Fp8Error`: the lane-visible prefix is
    // unchanged and the code stays attached to it.
    let as_fp8 = Fp8Error::from(check(0, "glm53f_grouped_gemm").unwrap_err());
    let shown = as_fp8.to_string();
    assert!(
        shown.starts_with("glm53f fp8 device failure: "),
        "the lane-visible prefix must not change: {shown}"
    );
    assert!(shown.contains("glm53f_grouped_gemm"), "{shown}");

    // Second injection: the same code must not be re-charged to the innocent
    // successor of the operation that already consumed it.
    test_hooks::set_latched_error_code(STALE);
    let first = check(0, "glm53f_rms_norm").unwrap_err();
    let second = check(0, "glm53f_kv_write_mla_params").unwrap_err();
    assert!(first.0.contains("cuda error 719"), "{}", first.0);
    assert!(
        !second.0.contains("cuda error 719"),
        "the drained code must not be charged twice: {}",
        second.0
    );

    // The named drain at stream/context bring-up: a latched error is named *there*,
    // and a later failing operation is a fresh one (code 0), not the same fault.
    test_hooks::set_latched_error_code(STALE);
    let drained = clear_latched("cudaStreamCreateWithFlags").unwrap_err();
    assert!(
        drained.0.contains("latched cuda error 719"),
        "the drain must name the latched code at the bring-up point: {}",
        drained.0
    );
    test_hooks::set_latched_error_code(STALE);
    let bring_up = Stream::new_nonblocking();
    let bring_up_err = match bring_up {
        Err(e) => e.0.to_string(),
        Ok(_) => panic!("the drain must fail a stream create that observes a stale error"),
    };
    assert!(
        bring_up_err.contains("latched cuda error 719"),
        "the stream/context drain must be the named bring-up check: {bring_up_err}"
    );
    // Slot drained by the bring-up failure: the next failing operation sees a fresh
    // (empty) slot - the two are now distinguishable.
    let fresh = check(0, "glm53f_rms_norm").unwrap_err();
    assert!(
        fresh.0.contains("cuda error 0"),
        "after the drain a failure is fresh, i.e. no CUDA error was latched: {}",
        fresh.0
    );

    eprintln!(
        "glm53f-w1-error-attribution OK stale_code={STALE} named=1 single_shot=1 drain=latched vs fresh=code0 prefix=glm53f-fp8-device-failure"
    );
}

/// Structural half of the discipline: the `.cu` wrappers must peek at the last
/// error rather than consume it. A `cudaGetLastError()` anywhere in `cuda/` would
/// clear the slot before `src/error.rs` can name the code, which is precisely how
/// the 2026-09-28 fault lost its identity. This is a source-level gate because the
/// failure only appears on hardware.
#[test]
fn w1_cu_wrappers_peek_and_do_not_consume_the_last_error() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("cuda");
    let mut files = 0usize;
    let mut peek_sites = 0usize;
    for entry in std::fs::read_dir(&dir).expect("the CUDA source directory exists") {
        let path = entry.expect("readable directory entry").path();
        if path.extension().and_then(|e| e.to_str()) != Some("cu") {
            continue;
        }
        files += 1;
        let text = std::fs::read_to_string(&path).expect("a UTF-8 CUDA source");
        assert!(
            !text.contains("cudaGetLastError"),
            "{} consumes the thread's last error; it must peek so `src/error.rs` can \
             name the code",
            path.display()
        );
        peek_sites += text.matches("cudaPeekAtLastError()").count();
    }
    assert!(files >= 15, "expected the kernel translation units, found {files}");
    // The launch checks of the current translation units (39 when the host layer landed;
    // later kernels added their wrappers since, the last being glm53f_megamoe_pack_1x32's; glm53f_vit_attn_fwd's is gone).
    assert_eq!(
        peek_sites, 116,
        "every wrapper's launch check must peek (found {peek_sites} sites)"
    );
    eprintln!("glm53f-w1-error-attribution-cu OK files={files} peek_sites={peek_sites}");
}

/// A runtime call that may legitimately return a benign non-success code must
/// consume the code it recorded, or the next kernel launch is blamed for it.
/// Source-level because the failure only appears on hardware: `host.rs`'s
/// `enable_peer_access` is the wrapper that sees the benign 704 of an
/// already-enabled pair, and it must read (and thereby clear) the slot it caused.
#[test]
fn w1_benign_peer_access_code_is_consumed_at_its_own_call_site() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/host.rs"),
    )
    .expect("host.rs is readable");
    let start = src
        .find("pub fn enable_peer_access(")
        .expect("enable_peer_access must exist");
    let rest = &src[start..];
    let end = rest.find("\n}\n").unwrap_or(rest.len());
    let body = &rest[..end];
    assert!(
        body.contains("take_latched_code()"),
        "the benign 704 of an already-enabled pair must be consumed at its own call site, \
         not left for the next kernel launch"
    );
    assert!(
        body.contains("named_code("),
        "a code that is neither the call's own return nor success must be named, not swallowed"
    );
    eprintln!("glm53f-w1-peer-access-drain OK consumes=1 names-stale=1");
}
