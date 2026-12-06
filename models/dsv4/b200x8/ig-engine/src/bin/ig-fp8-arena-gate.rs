//! S1 W-E (D-S1-WE-FP8-ARENA): native expert arena device round-trip gate.
//!
//! argv: <checkpoint_dir> [layer] [e0,e1,...]. Builds one layer's
//! NativeExpertArena from the official safetensors, uploads each role, and
//! D2H-verifies the weight bytes + packed UE8M0 words. Skip without CUDA.
//!
//! English-only code (gate: scripts/check-code-english.sh).

use std::path::Path;

#[cfg(not(ig_no_cuda))]
fn main() {
    let dir = match std::env::args().nth(1) {
        Some(d) => d,
        None => {
            println!("usage: ig-fp8-arena-gate <ckpt_dir> [layer] [e0,e1,...]");
            std::process::exit(2);
        }
    };
    let layer = std::env::args().nth(2).and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
    let experts: Vec<usize> = std::env::args()
        .nth(3)
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![0, 1, 2, 3]);
    match ig_engine::native_arena_roundtrip(Path::new(&dir), layer, &experts) {
        Ok(v) => {
            println!("{v}");
            std::process::exit(if v["verdict"] == "PASS" { 0 } else { 1 });
        }
        Err(e) => {
            println!("{{\"gate\":\"W-E native expert arena device round-trip\",\"verdict\":\"FAIL\",\"error\":\"{e}\"}}");
            std::process::exit(2);
        }
    }
}

#[cfg(ig_no_cuda)]
fn main() {
    println!("{{\"gate\":\"W-E native expert arena device round-trip\",\"verdict\":\"SKIP\",\"reason\":\"ig_no_cuda\"}}");
}
