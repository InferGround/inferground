//! W-C real-machine gate for the grouped MoE MMQ path.
//!
//! Runs the device-vs-host grouped selftests and prints one compact JSON
//! line. The dense ladder proves the Q8_0 path and the MXFP4 fallback arm
//! stay usable; the W-C masked ladder proves a `-1` padding pair consumes no
//! compact row and keeps its output row zero while the valid rows still match
//! the host reference. Exits non-zero on any failure.
//!
//! `ig_no_cuda` builds (CUDA-less sandbox) print a SKIP line instead: the
//! kernel symbols are declarations-only there and cannot be linked.
//!
//! English-only code (gate: scripts/check-code-english.sh).

#[cfg(not(ig_no_cuda))]
fn main() {
    let grouped_dense = ig_kernels::mmq_grouped_selftest();
    let mxfp4_dense = ig_kernels::mmq_mxfp4_selftest();
    let ok = grouped_dense && mxfp4_dense;
    println!(
        "{{\"grouped_q8_0\":{grouped_dense},\"grouped_mxfp4\":{mxfp4_dense},\"verdict\":\"{}\"}}",
        if ok { "PASS" } else { "FAIL" }
    );
    std::process::exit(if ok { 0 } else { 1 });
}

#[cfg(ig_no_cuda)]
fn main() {
    println!("{{\"verdict\":\"SKIP\",\"reason\":\"ig_no_cuda\"}}");
}
