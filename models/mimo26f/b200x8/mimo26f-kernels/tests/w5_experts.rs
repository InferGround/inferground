//! Expert-path tests: the grouped GEMM reference (including a zero-row expert), the
//! fused gate/up form against an independent composition, the refusal paths, and the
//! **host half of U-W2-1** (the accuracy cost of re-casting block scales to UE8M0).
//!
//! The reference expectations here are written independently of the implementation
//! (dequantise with the dequantiser's host twin, then a plain dot product), so an indexing or offset
//! mistake in the grouped path cannot hide.

#![cfg(target_os = "linux")]

use mimo26f_kernels::dequant::{dequant_block_f32_host, f32_to_e4m3_rne};
use mimo26f_kernels::fp8_layout::scale_shape;
use mimo26f_kernels::grouped_gemm::{
    grouped_gemm_host, scale_fmt_ab, GroupedGemmKind, GroupedWeight,
};
use mimo26f_kernels::Fp8Error;

/// Build an FP8 weight `[out, in]` from a deterministic pattern plus F32 block scales.
fn make_weight(out_dim: u32, in_dim: u32, seed: f32) -> (Vec<u8>, Vec<f32>) {
    let n = (out_dim * in_dim) as usize;
    let bytes: Vec<u8> = (0..n)
        .map(|i| f32_to_e4m3_rne(((i % 37) as f32 * 0.11 - 2.0) * seed))
        .collect();
    let (rows, cols) = scale_shape(out_dim, in_dim);
    let scales: Vec<f32> = (0..(rows * cols) as usize)
        .map(|i| 0.25 * (1.0 + (i % 5) as f32) * seed)
        .collect();
    (bytes, scales)
}

/// Independent reference for one expert: dequantise, then dot products.
fn expert_plain(x: &[f32], w: &[u8], s: &[f32], out_dim: u32, in_dim: u32) -> Vec<f32> {
    let n = (out_dim * in_dim) as usize;
    let mut dq = vec![0.0f32; n];
    dequant_block_f32_host(w, s, out_dim, in_dim, scale_shape(out_dim, in_dim), &mut dq).unwrap();
    let rows = x.len() / in_dim as usize;
    let mut out = vec![0.0f32; rows * out_dim as usize];
    for r in 0..rows {
        for o in 0..out_dim as usize {
            let mut acc = 0.0f64;
            for c in 0..in_dim as usize {
                acc += x[r * in_dim as usize + c] as f64 * dq[o * in_dim as usize + c] as f64;
            }
            out[r * out_dim as usize + o] = acc as f32;
        }
    }
    out
}

#[test]
fn grouped_gemm_matches_an_independent_reference_with_a_zero_row_expert() {
    let in_dim = 128u32;
    let out_dim = 128u32;
    let rows = [2u32, 0u32, 1u32];
    let (w0, s0) = make_weight(out_dim, in_dim, 1.0);
    let (w1, s1) = make_weight(out_dim, in_dim, 0.5);
    let (w2, s2) = make_weight(out_dim, in_dim, 2.0);
    let x0: Vec<f32> = (0..(rows[0] as usize * in_dim as usize)).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect();
    let x1: Vec<f32> = Vec::new(); // expert 1 has no tokens
    let x2: Vec<f32> = (0..(rows[2] as usize * in_dim as usize)).map(|i| (i % 7) as f32 * 0.2 - 0.6).collect();
    let weights = [
        GroupedWeight { weight: &w0, scale: &s0, out_dim, in_dim },
        GroupedWeight { weight: &w1, scale: &s1, out_dim, in_dim },
        GroupedWeight { weight: &w2, scale: &s2, out_dim, in_dim },
    ];
    let inputs: [&[f32]; 3] = [&x0, &x1, &x2];
    let total = (rows[0] + rows[2]) as usize * out_dim as usize;
    let mut out = vec![f32::NAN; total];
    grouped_gemm_host(&inputs, &weights, &mut out, &rows, GroupedGemmKind::Plain).expect("grouped");
    // offsets are contiguous in expert order and skip the empty expert
    let want0 = expert_plain(&x0, &w0, &s0, out_dim, in_dim);
    let want2 = expert_plain(&x2, &w2, &s2, out_dim, in_dim);
    for (i, v) in want0.iter().enumerate() {
        assert!((out[i] - v).abs() <= 1e-6, "expert 0 element {i}");
    }
    for (i, v) in want2.iter().enumerate() {
        assert!((out[want0.len() + i] - v).abs() <= 1e-6, "expert 2 element {i}");
    }
    // a zero-row expert must not have read its (zeroed) weight: blank it and repeat
    let blank = vec![0u8; w1.len()];
    let weights_blank = [
        GroupedWeight { weight: &w0, scale: &s0, out_dim, in_dim },
        GroupedWeight { weight: &blank, scale: &s1, out_dim, in_dim },
        GroupedWeight { weight: &w2, scale: &s2, out_dim, in_dim },
    ];
    let mut out2 = vec![f32::NAN; total];
    grouped_gemm_host(&inputs, &weights_blank, &mut out2, &rows, GroupedGemmKind::Plain)
        .expect("grouped with blank zero-row weight");
    assert_eq!(out, out2, "a zero-row expert's weight must be irrelevant");
}

#[test]
fn fused_gate_up_equals_the_plain_composition() {
    // mi = 128 keeps the gate/up halves aligned with the 128-row scale blocks, so the two
    // halves can be run as independent plain GEMMs with their own scale row.
    let in_dim = 128u32;
    let mi = 128u32;
    let out_dim = 2 * mi;
    let (w, s) = make_weight(out_dim, in_dim, 1.0);
    let x: Vec<f32> = (0..(2 * in_dim as usize)).map(|i| (i % 13) as f32 * 0.05 - 0.3).collect();
    let rows = [2u32];
    let weights = [GroupedWeight { weight: &w, scale: &s, out_dim, in_dim }];
    let inputs: [&[f32]; 1] = [&x];
    let mut fused = vec![0.0f32; 2 * mi as usize];
    grouped_gemm_host(&inputs, &weights, &mut fused, &rows, GroupedGemmKind::GateUpFused)
        .expect("fused");
    // independent composition: plain gate and up halves, then silu(gate) * up
    let gate = expert_plain(&x, &w[..(mi * in_dim) as usize], &s[..scale_shape(mi, in_dim).0 as usize * scale_shape(mi, in_dim).1 as usize], mi, in_dim);
    let up = expert_plain(&x, &w[(mi * in_dim) as usize..], &s[scale_shape(mi, in_dim).0 as usize * scale_shape(mi, in_dim).1 as usize..], mi, in_dim);
    for r in 0..2usize {
        for j in 0..mi as usize {
            let g = gate[r * mi as usize + j] as f64;
            let u = up[r * mi as usize + j] as f64;
            let want = (g / (1.0 + (-g).exp())) * u;
            let got = fused[r * mi as usize + j] as f64;
            assert!((got - want).abs() <= 1e-6, "row {r} col {j}: got {got} want {want}");
        }
    }
}

#[test]
fn grouped_gemm_refuses_bad_shapes() {
    let (w, s) = make_weight(128, 128, 1.0);
    let x = vec![0.0f32; 128];
    let rows = [1u32];
    // in_dim not a multiple of 128
    let bad_w = [GroupedWeight { weight: &w, scale: &s, out_dim: 128, in_dim: 64 }];
    assert!(matches!(
        grouped_gemm_host(&[&x[..64]], &bad_w, &mut [0.0f32; 128], &rows, GroupedGemmKind::Plain),
        Err(Fp8Error::Unsupported(_))
    ));
    // no groups
    assert!(matches!(
        grouped_gemm_host(&[], &[], &mut [], &[], GroupedGemmKind::Plain),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // mismatched lengths
    let ok_w = [GroupedWeight { weight: &w, scale: &s, out_dim: 128, in_dim: 128 }];
    assert!(matches!(
        grouped_gemm_host(&[&x], &ok_w, &mut [0.0f32; 128], &[1, 1], GroupedGemmKind::Plain),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // output too small
    assert!(matches!(
        grouped_gemm_host(&[&x], &ok_w, &mut [0.0f32; 4], &rows, GroupedGemmKind::Plain),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // gate/up needs an even out_dim (129 is odd but still satisfies the block contract)
    let (w_odd, s_odd) = make_weight(129, 128, 1.0);
    let odd = [GroupedWeight { weight: &w_odd, scale: &s_odd, out_dim: 129, in_dim: 128 }];
    assert!(matches!(
        grouped_gemm_host(&[&x], &odd, &mut [0.0f32; 129], &rows, GroupedGemmKind::GateUpFused),
        Err(Fp8Error::InvalidArgument(_))
    ));
    // non-finite input
    let mut bad_x = x.clone();
    bad_x[0] = f32::INFINITY;
    assert!(matches!(
        grouped_gemm_host(&[&bad_x], &ok_w, &mut [0.0f32; 128], &rows, GroupedGemmKind::Plain),
        Err(Fp8Error::InvalidArgument(_))
    ));
}

/// The host half of U-W2-1: re-casting the block scales to UE8M0 is lossy, and this
/// measures by how much on one weight. The timing half needs hardware.
#[test]
fn u_w2_1_host_half_measures_the_ue8m0_cost() {
    let (out_dim, in_dim) = (256u32, 256u32);
    let (w, s) = make_weight(out_dim, in_dim, 1.0);
    let delta = scale_fmt_ab(&w, &s, out_dim, in_dim).expect("ab");
    println!(
        "U-W2-1 host A/B: max_abs={} amax={} max_rel={} rms_rel={} scale_elems={}",
        delta.max_abs, delta.amax, delta.max_rel, delta.rms_rel, delta.scale_elems
    );
    assert!(delta.max_rel >= 0.0 && delta.max_rel.is_finite());
    assert!(delta.rms_rel.is_finite() && delta.rms_rel <= delta.max_rel);
    assert!(delta.amax > 0.0);
    // the re-cast is a real quantisation of the scales: on scales that are not powers of
    // two it must change something, otherwise this measurement is vacuous
    assert!(delta.max_abs > 0.0, "the UE8M0 re-cast must be lossy on this input");
    // and the re-cast scales must be power-of-two values
    let mut w2 = w.clone();
    let mut s2 = s.clone();
    mimo26f_kernels::dequant::requant_weight_ue8m0_host(
        &mut w2,
        &mut s2,
        out_dim,
        in_dim,
        scale_shape(out_dim, in_dim),
    )
    .expect("requant");
    for v in &s2 {
        assert_eq!(v.to_bits() & 0x007F_FFFF, 0, "scale {v} is not a power of two");
    }
}
