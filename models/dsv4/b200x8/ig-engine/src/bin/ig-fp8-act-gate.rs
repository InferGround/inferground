//! S1 W-E: device activation quantization gate (D-S1-WE-FP8-ACT).
//!
//! argv: [rows] [cols] [per_row]. Compares the CUDA E4M3 + packed UE8M0 output
//! against the matching ig-engine host reference byte for byte and re-runs for
//! determinism. per_row = 1 selects the A-double-prime per-row scale
//! (quantize_fp8_act_gran(..., 1, 128)); unset/0 keeps the historical 128x128
//! tile scale. Skip line when IG_FP8_GEMM is unset or there is no CUDA.
//!
//! English-only code (gate: scripts/check-code-english.sh).

#[cfg(all(ig_fp8_gemm, not(ig_no_cuda)))]
fn main() {
    let rows = std::env::args().nth(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(256);
    let cols = std::env::args().nth(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(256);
    let per_row = std::env::args()
        .nth(3)
        .is_some_and(|s| s == "1" || s == "true");
    match ig_engine::fp8_act_quant_device_gate(rows, cols, per_row) {
        Ok(v) => {
            println!("{v}");
            std::process::exit(if v["verdict"] == "PASS" { 0 } else { 1 });
        }
        Err(e) => {
            println!("{{\"gate\":\"W-E device FP8 activation quantization\",\"verdict\":\"FAIL\",\"error\":\"{e}\"}}");
            std::process::exit(2);
        }
    }
}

#[cfg(not(all(ig_fp8_gemm, not(ig_no_cuda))))]
fn main() {
    println!("{{\"gate\":\"W-E device FP8 activation quantization\",\"verdict\":\"SKIP\",\"reason\":\"IG_FP8_GEMM unset or ig_no_cuda\"}}");
}
