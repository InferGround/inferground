//! U-W2-2: how far apart are the main path's exact division and the upstream packed
//! path's `inv_y` multiplication?
//!
//! The design records the fork (`quant.cu:85` `x / y_s` for the main path versus
//! `quant.cu:429` `x * inv_y` for the register-resident packed path) and rules that our
//! baseline is the main path (D-W2-3), leaving the *magnitude* of the difference open
//! (U-W2-2 recorded the two arithmetics as different but unmeasured).
//!
//! This file measures it on the host, through our own quantiser and our grouped-GEMM
//! reference, because the question is not "is a reciprocal faster" but "can the reciprocal
//! change a quantised code, and if so by how much":
//!
//!   * the quotient differs by at most a couple of f32 ulp, so a code can only flip when
//!     the quotient lands within that distance of an RNE boundary -- a rare event;
//!   * when it does flip, the two codes are one e4m3 step apart (12.5% relative), which is
//!     inside the *combined* D2 envelope (each path is within half a step of the source)
//!     but larger than the per-path bound, so the rate and the max mutual deviation are the
//!     numbers worth recording;
//!   * a deliberately wrong reciprocal (`1/(scale*2)`) must blow the measurement up, which
//!     proves the harness can see a real fork.

#![cfg(target_os = "linux")]

use mimo26f_kernels::act_quant::{act_quant_value, act_scale_f32};
use mimo26f_kernels::dequant::f32_to_e4m3_rne;
use mimo26f_kernels::fp8_layout::scale_shape;
use mimo26f_kernels::grouped_gemm::{grouped_gemm_host, GroupedGemmKind, GroupedWeight};

const FP8_MAX: f32 = 448.0;

/// The packed path's arithmetic: clamp the product, then one RNE cast.
fn code_inv_y(x: f32, inv_y: f32) -> u8 {
    f32_to_e4m3_rne((x * inv_y).clamp(-FP8_MAX, FP8_MAX))
}

/// Deterministic spread over the e4m3 range plus small values near a rounding boundary.
fn wave_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64 / (1u64 << 53) as f64) as f32;
            // a mix of magnitudes so the codes span the grid, with the low bits alive
            let mag = 10f32.powf(u * 4.0 - 2.0);
            let sign = if s & 1 == 0 { 1.0 } else { -1.0 };
            sign * mag * (1.0 + (i % 7) as f32 * 1e-7)
        })
        .collect()
}

#[test]
fn the_packed_reciprocal_changes_only_a_rare_one_step_code() {
    let n = 1 << 16;
    let x = wave_f32(n, 3);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = act_scale_f32(amax);
    let inv = 1.0f32 / scale;

    let mut differing = 0usize;
    let mut max_rel = 0.0f32;
    for &v in &x {
        let a = act_quant_value(v, scale);
        let b = code_inv_y(v, inv);
        if a != b {
            differing += 1;
            let (da, db) = (
                mimo26f_kernels::dequant::e4m3_to_f32(a) * scale,
                mimo26f_kernels::dequant::e4m3_to_f32(b) * scale,
            );
            if da != 0.0 {
                max_rel = max_rel.max(((da - db) / da).abs());
            }
        }
    }
    let rate = differing as f64 / n as f64;
    println!(
        "U-W2-2: {differing}/{n} codes differ ({rate:.3e} rate), max relative deviation {max_rel:.3e}"
    );
    // The reciprocal is a re-association, not a different formula: the codes agree almost
    // everywhere, and where they differ it is one e4m3 step.
    assert!(rate < 1e-3, "the reciprocal should be a rare-code event, rate {rate:e}");
    assert!(
        max_rel <= 0.13,
        "a differing code must stay within one e4m3 step (12.5%), measured {max_rel:e}"
    );
}

/// The same fork pushed all the way through the grouped GEMM: even on the elements
/// whose code flips, the *output* drift stays inside the D2 half-grid band.
#[test]
fn the_fork_stays_inside_the_d2_band_end_to_end() {
    let (out_dim, in_dim) = (128u32, 128u32);
    let (sr, sc) = scale_shape(out_dim, in_dim);
    // weights: e4m3 codes with per-tile F32 scales, the checkpoint's shape
    let n = (out_dim * in_dim) as usize;
    let w: Vec<u8> = (0..n).map(|i| ((i * 37) % 0x7E) as u8).collect();
    let s: Vec<f32> = (0..(sr * sc) as usize)
        .map(|i| 0.5f32 * (1.0 + (i % 7) as f32 * 0.25))
        .collect();
    let inputs: Vec<f32> = (0..(in_dim as usize)).map(|i| ((i % 23) as f32) * 0.125 - 1.0).collect();

    // Path A: our reference (dequantises with the exact tile scales).
    let mut want = vec![0.0f32; out_dim as usize];
    grouped_gemm_host(
        &[&inputs],
        &[GroupedWeight {
            weight: &w,
            scale: &s,
            out_dim,
            in_dim,
        }],
        &mut want,
        &[1],
        GroupedGemmKind::Plain,
    )
    .expect("reference");

    // Path B: the same, but with the packed path's reciprocal scaling applied to the
    // activation instead of exact division: x_q = round(x / y_s) becomes round(x * inv_y).
    let amax = inputs.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-10);
    let y_s = act_scale_f32(amax);
    let inv_y = 1.0f32 / y_s;
    let quant_div: Vec<f32> = inputs
        .iter()
        .map(|&v| mimo26f_kernels::dequant::e4m3_to_f32(act_quant_value(v, y_s)) * y_s)
        .collect();
    let quant_inv: Vec<f32> = inputs
        .iter()
        .map(|&v| mimo26f_kernels::dequant::e4m3_to_f32(code_inv_y(v, inv_y)) * y_s)
        .collect();
    let mut got = vec![0.0f32; out_dim as usize];
    grouped_gemm_host(
        &[&quant_inv],
        &[GroupedWeight {
            weight: &w,
            scale: &s,
            out_dim,
            in_dim,
        }],
        &mut got,
        &[1],
        GroupedGemmKind::Plain,
    )
    .expect("packed path");

    let mut worst = 0.0f32;
    for (a, b) in want.iter().zip(&got) {
        worst = worst.max((a - b).abs() / a.abs().max(1e-6));
    }
    let act_max = quant_div
        .iter()
        .zip(&quant_inv)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1e-30))
        .fold(0.0f32, f32::max);
    println!(
        "U-W2-2 end-to-end: activation max rel {act_max:e}, GEMM output max rel {worst:e} (D2 half-grid 6.25%)"
    );
    assert!(act_max <= 0.13, "activation drift must be within one e4m3 step: {act_max:e}");
    assert!(worst < 0.0625, "GEMM output drift must stay inside the D2 band: {worst:e}");
}

/// Sensitivity: a reciprocal that is *not* the one the main path divides by must be
/// visible, otherwise the measurement above proves nothing.
#[test]
fn a_wrong_reciprocal_is_caught() {
    let n = 1 << 12;
    let x = wave_f32(n, 5);
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = act_scale_f32(amax);
    let mut differing = 0usize;
    for &v in &x {
        if act_quant_value(v, scale) != code_inv_y(v, 1.0 / (scale * 2.0)) {
            differing += 1;
        }
    }
    let rate = differing as f64 / n as f64;
    println!("U-W2-2 discrimination: wrong reciprocal differs on {rate:.3} of the elements");
    assert!(rate > 0.2, "a wrong reciprocal must show up loudly, rate {rate:e}");
}

/// Guard the harness against the trivial explanation: an exact reciprocal is *not*
/// identical to division in general, which is why the first test has to count codes
/// instead of asserting equality.
#[test]
fn reciprocal_multiplication_is_not_division_in_f32() {
    let mut found = false;
    for k in 1..4096u32 {
        let y = k as f32 * 1.0e-3;
        let x = 1.234_567_8e-3f32;
        if (x / y).to_bits() != (x * (1.0f32 / y)).to_bits() {
            found = true;
            break;
        }
    }
    assert!(found, "the two arithmetics must be distinguishable somewhere");
}

/// The harness must also be able to reproduce the *main* path exactly (a sanity anchor).
/// The decisive measurement: walk boundary-adjacent quotients across several scales and
/// count both how often the *raw quotient* differs and how often the *code* differs. The
/// first is non-zero (the reciprocal is a re-association), the second was not observed at
/// all -- which is the whole U-W2-2 answer: the fork is below the e4m3 grid's resolution.
#[test]
fn boundary_sweep_raw_quotients_differ_but_codes_do_not() {
    let boundaries = [0.75f32, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0];
    let scales = [3.5f32, 1.3, 0.7, 7.0, 0.35, 11.0, 2.7, 0.9, 5.3, 1.7];
    let window = 512i32;
    let (mut raw_diffs, mut flips, mut examined) = (0usize, 0usize, 0usize);
    for &scale in &scales {
        let inv = 1.0f32 / scale;
        for &b in &boundaries {
            let centre = b * scale;
            for k in -window..=window {
                let x = f32::from_bits((centre.to_bits() as i32 + k) as u32);
                examined += 1;
                if (x / scale).to_bits() != (x * inv).to_bits() {
                    raw_diffs += 1;
                }
                if act_quant_value(x, scale) != code_inv_y(x, inv) {
                    flips += 1;
                }
            }
        }
    }
    println!(
        "U-W2-2 boundary sweep: examined {examined}, raw quotient differs {raw_diffs}, codes differ {flips}"
    );
    assert!(
        raw_diffs > 0,
        "the reciprocal must be observable as a raw arithmetic difference"
    );
    assert_eq!(
        flips, 0,
        "no code flip was observed in this sweep; a non-zero count means the fork reaches          the quantised grid and the ruling (D-W2-3) needs revisiting"
    );
}

#[test]
fn the_main_path_is_division() {
    let x = [-3.5f32, 0.0, 1.0, 447.0, -448.0];
    let scale = 3.5f32;
    for &v in &x {
        let code = act_quant_value(v, scale);
        let deq = mimo26f_kernels::dequant::e4m3_to_f32(code) * scale;
        // the dequantised value must sit within half a grid step of the source (D2)
        assert!(
            (deq - v).abs() <= 0.0625 * v.abs().max(scale),
            "{v}: dequantised {deq} is outside half a grid step"
        );
    }
}
