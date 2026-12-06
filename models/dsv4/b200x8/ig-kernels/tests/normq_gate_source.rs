//! Source invariant for the D1 fused norm+quant device gate (`IG_NORMQ_FUSE=1`).
//!
//! Round-6 close-out. The gate (`ig_normq_fuse_selftest` in
//! `cuda/ig_kernels.cu`) is HOST code: its byte comparators `nq_cmp` and
//! `nq_differs` dereference both arguments on the host, so every buffer handed
//! to them must be a host allocation. The round-6 `_nq` arm core-dumped because
//! the third negative control passed the `cudaMalloc`ed `sbad_d` straight into
//! `nq_differs`: the host read of device memory faulted, and because the gate
//! runs at model init (immediately after `NORMQ_FUSE_ARMED`, before any
//! forward) the run produced no metrics at all and never reached
//! `NORMQ_FUSE_SELFTEST_OK`.
//!
//! This test reads the shipped kernel source -- no device, no CUDA build needed,
//! so it runs in the declarations-only lane -- and fails if a device pointer
//! reaches either comparator again, or if the fused entries lose the named
//! `NORMQ_FUSE_REFUSED` refusal that replaced their bare `return 0`.

#![cfg(target_os = "linux")]

const SRC: &str = include_str!("../cuda/ig_kernels.cu");

/// Every `(callee, buffer)` pair of a call to one of the two host comparators,
/// excluding the `what` string label and the trailing byte count: those two
/// arguments are not buffers, the two in the middle are. Only single-line calls
/// are parsed, which is what the gate uses; a call split across lines would make
/// this scan under-count, so the count is asserted below.
fn comparator_args(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("static int nq_cmp") || trimmed.starts_with("static int nq_differs") {
            continue; // the definitions, not a call
        }
        for callee in ["nq_cmp(", "nq_differs("] {
            let Some(at) = line.find(callee) else { continue };
            let args = &line[at + callee.len()..];
            let Some(end) = args.find(')') else { continue };
            // `nq_*(what, a, b, bytes)`: drop the label, keep a/b, drop the size.
            let all: Vec<&str> = args[..end]
                .split(',')
                .map(str::trim)
                .filter(|arg| !arg.is_empty() && !arg.starts_with('"'))
                .collect();
            assert_eq!(
                all.len(),
                3,
                "{callee} call has an unexpected arity ({all:?}); the scan expects \
                 (what, host_a, host_b, bytes)"
            );
            for arg in &all[..2] {
                out.push((callee.trim_end_matches('(').to_string(), arg.to_string()));
            }
        }
    }
    out
}

#[test]
fn normq_gate_comparators_take_host_buffers_only() {
    let args = comparator_args(SRC);
    // The gate makes six comparisons (normed / xq / xscale plus three negative
    // controls) with two buffers each, so a scan that sees fewer than twelve
    // buffers did not parse the calls it is supposed to guard.
    assert!(
        args.len() >= 12,
        "the scan found only {} comparator buffers, so it is not covering the gate: {:?}",
        args.len(),
        args
    );
    for (callee, arg) in &args {
        assert!(
            arg.starts_with("h_"),
            "{callee} is host code but was handed `{arg}`, which is not a host buffer: a \
             cudaMalloc pointer read on the host faults the process (the round-6 core dump). \
             Copy the device artefact back into an `h_*` buffer first."
        );
    }
}

#[test]
fn normq_gate_negative_control_round_trips_through_the_device() {
    // The flip must still leave the host: control 3 uploads the corrupted
    // reference and reads it back before comparing, so the control exercises
    // the device round trip instead of degenerating into a host-only memcmp.
    assert!(
        SRC.contains("neg xscale round trip"),
        "the third negative control must copy the flipped reference back to the host before \
         comparing it"
    );
    assert!(
        SRC.contains("nq_differs(\"neg.xscale\", h_sa, h_sc, sb)"),
        "the third negative control must compare two host buffers"
    );
}

#[test]
fn normq_entries_refuse_by_name_not_silently() {
    // Round-6 close-out: both fused entries refuse their preconditions with a
    // named line instead of the bare `return 0` that read as a generic launch
    // failure. The count pins that BOTH entries carry the shape guard.
    assert!(
        SRC.contains("NORMQ_FUSE_REFUSED"),
        "the fused entries must keep their named refusal line"
    );
    assert_eq!(
        SRC.matches("nq_refuse(\"n_not_multiple_of_256\", n, rows)").count(),
        2,
        "both fused entries (the f32 and the unpack lane) must refuse a width that is not a \
         multiple of 256 by name"
    );
    assert_eq!(
        SRC.matches("nq_refuse(\"null_buffer\", n, rows)").count(),
        2,
        "both fused entries must refuse a null buffer by name"
    );
    // The device gate's own contract probe asks for a refusal on purpose, so it
    // must arm the quiet flag (else an expected refusal reads as a failure).
    assert!(
        SRC.contains("nq_refusal_quiet = 1;"),
        "the gate's contract probe must silence the refusal it asks for"
    );
    assert!(
        SRC.contains("nq_refusals == before + 1u"),
        "the gate's contract probe must witness the refusal through the counter, not a bare 0"
    );
}
