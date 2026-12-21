//! Sparse-side contract tests: the full/shared chaining plan and sparse MLA
//! attention over an explicit index set.
//!
//! The chaining expectations come from the official `indexer_types` full set, and the
//! attention expectations from an independently written reference in this file (a
//! straightforward per-row masked softmax over the selected set) rather than from a
//! recording of the implementation.

#![cfg(target_os = "linux")]

use mimo26f_kernels::sparse::{sparse_mla_attention_host, LayerKind, SparsePlan, TopkSource};
use mimo26f_kernels::Fp8Error;

/// The official full set (21 layers), as read from the checkpoint config.
const FULL: [u16; 21] = [
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74,
];

#[test]
fn plan_matches_the_official_layer_kinds() {
    let plan = SparsePlan::from_full_layers(78, &FULL).expect("plan");
    assert_eq!(plan.num_layers(), 78);
    for l in [0u16, 1, 2, 6, 74] {
        assert_eq!(plan.kind(l).unwrap(), LayerKind::Full, "layer {l} is full");
        assert!(plan.needs_compute(l).unwrap(), "layer {l} must compute");
    }
    // the three shared layers after full layer 2 reuse it
    for l in [3u16, 4, 5] {
        assert_eq!(plan.kind(l).unwrap(), LayerKind::Shared { reuse_from: 2 }, "layer {l}");
        assert!(!plan.needs_compute(l).unwrap(), "layer {l} must NOT compute");
    }
    // the tail after full layer 74
    for l in [75u16, 76, 77] {
        assert_eq!(plan.kind(l).unwrap(), LayerKind::Shared { reuse_from: 74 }, "layer {l}");
    }
    // every full layer is followed by shared layers only until the next full one
    assert_eq!(plan.kind(7).unwrap(), LayerKind::Shared { reuse_from: 6 });
    assert!(plan.kind(78).is_err(), "layer 78 is out of range for the trunk plan");
}

#[test]
fn plan_refuses_bad_sets() {
    assert!(SparsePlan::from_full_layers(0, &FULL).is_err());
    assert!(SparsePlan::from_full_layers(78, &[]).is_err());
    assert!(SparsePlan::from_full_layers(4, &[1, 9]).is_err(), "out of range");
    assert!(SparsePlan::from_full_layers(4, &[2, 2]).is_err(), "duplicate");
    assert!(SparsePlan::from_full_layers(4, &[3, 1]).is_err(), "not ascending");
    // a shared layer before any full layer has nothing to reuse
    match SparsePlan::from_full_layers(4, &[2]) {
        Err(Fp8Error::InvalidArgument(_)) => {}
        other => panic!("a leading shared layer must be refused, got {other:?}"),
    }
}

#[test]
fn topk_for_reuses_the_group_set_and_refuses_missing_indices() {
    let plan = SparsePlan::from_full_layers(78, &FULL).expect("plan");
    let computed: Vec<u32> = vec![0, 5, 9, 11];
    // a full layer reports what it just computed
    match plan.topk_for(6, Some(&computed)).unwrap() {
        TopkSource::Computed(idx) => assert_eq!(idx, &computed[..]),
        other => panic!("full layer must report Computed, got {other:?}"),
    }
    // a shared layer reuses the group's set, naming the layer it came from
    for l in [7u16, 8, 9] {
        match plan.topk_for(l, Some(&computed)).unwrap() {
            TopkSource::Reused { from_layer, indices } => {
                assert_eq!(from_layer, 6);
                assert_eq!(indices, &computed[..], "the shared layer must reuse the same set");
            }
            other => panic!("shared layer must report Reused, got {other:?}"),
        }
    }
    // missing indices are loud for both kinds
    assert!(plan.topk_for(6, None).is_err());
    assert!(plan.topk_for(7, None).is_err());
    assert!(plan.topk_for(78, Some(&computed)).is_err());
}

/// Independent reference: per-row masked softmax over the selected indices, f64.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: &[Vec<u32>],
    s: usize,
    t: usize,
    h: usize,
    d: usize,
    dv: usize,
) -> Vec<f32> {
    let scale = 1.0f64 / (d as f64).sqrt();
    let mut out = vec![0.0f32; s * h * dv];
    for row in 0..s {
        for head in 0..h {
            let idx = &rows[row];
            let mut sc = vec![0.0f64; idx.len()];
            let mut max = f64::NEG_INFINITY;
            for (j, &key) in idx.iter().enumerate() {
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += q[(row * h + head) * d + i] as f64
                        * k[(key as usize * h + head) * d + i] as f64;
                }
                sc[j] = dot * scale;
                max = max.max(sc[j]);
            }
            let mut sum = 0.0f64;
            for x in sc.iter_mut() {
                *x = (*x - max).exp();
                sum += *x;
            }
            for (j, &key) in idx.iter().enumerate() {
                let p = sc[j] / sum;
                for i in 0..dv {
                    out[(row * h + head) * dv + i] +=
                        (p * v[(key as usize * h + head) * dv + i] as f64) as f32;
                }
            }
        }
    }
    let _ = (t, dv);
    out
}

#[test]
fn sparse_attention_matches_the_independent_reference() {
    let (s, t, h, d, dv) = (2usize, 4usize, 2usize, 2usize, 2usize);
    let q: Vec<f32> = (0..s * h * d).map(|i| (i as f32 * 0.25) - 1.0).collect();
    let k: Vec<f32> = (0..t * h * d).map(|i| ((i % 5) as f32) * 0.5 - 1.0).collect();
    let v: Vec<f32> = (0..t * h * dv).map(|i| ((i % 7) as f32) * 0.3 - 0.5).collect();
    let rows: Vec<Vec<u32>> = vec![vec![0, 2], vec![1, 2, 3]];
    let topk = 3u32;
    // fixed-width buffer with padding in the unused tail
    let mut allowed = vec![0u32; s * topk as usize];
    let mut valid = vec![0u32; s];
    for (r, idx) in rows.iter().enumerate() {
        for (j, &x) in idx.iter().enumerate() {
            allowed[r * topk as usize + j] = x;
        }
        for j in idx.len()..topk as usize {
            allowed[r * topk as usize + j] = 0; // padding; must be ignored
        }
        valid[r] = idx.len() as u32;
    }
    let got = sparse_mla_attention_host(&q, &k, &v, &allowed, &valid, s as u32, t as u32, topk, h as u32, d as u32, dv as u32)
        .expect("attention");
    let want = reference_attention(&q, &k, &v, &rows, s, t, h, d, dv);
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!((a - b).abs() <= 1e-6, "element {i}: got {a} want {b}");
    }
}

#[test]
fn sparse_attention_refuses_bad_inputs() {
    let (s, t, h, d, dv) = (1usize, 3usize, 1usize, 2usize, 2usize);
    let q = vec![0.5f32; s * h * d];
    let k = vec![0.5f32; t * h * d];
    let v = vec![0.5f32; t * h * dv];
    let topk = 2u32;
    let ok_allowed = vec![0u32, 1];
    let ok_valid = vec![2u32];
    sparse_mla_attention_host(&q, &k, &v, &ok_allowed, &ok_valid, 1, 3, topk, 1, 2, 2).expect("baseline");

    // no visible key
    assert!(sparse_mla_attention_host(&q, &k, &v, &ok_allowed, &[0u32], 1, 3, topk, 1, 2, 2).is_err());
    // valid count above the width
    assert!(sparse_mla_attention_host(&q, &k, &v, &ok_allowed, &[3u32], 1, 3, topk, 1, 2, 2).is_err());
    // duplicates / not ascending
    assert!(sparse_mla_attention_host(&q, &k, &v, &[1u32, 1], &[2u32], 1, 3, topk, 1, 2, 2).is_err());
    assert!(sparse_mla_attention_host(&q, &k, &v, &[2u32, 0], &[2u32], 1, 3, topk, 1, 2, 2).is_err());
    // out of range
    assert!(sparse_mla_attention_host(&q, &k, &v, &[0u32, 9], &[2u32], 1, 3, topk, 1, 2, 2).is_err());
    // short buffers
    assert!(sparse_mla_attention_host(&q[..1], &k, &v, &ok_allowed, &ok_valid, 1, 3, topk, 1, 2, 2).is_err());
    assert!(sparse_mla_attention_host(&q, &k, &v, &ok_allowed[..1], &ok_valid, 1, 3, topk, 1, 2, 2).is_err());
    // zero shapes
    assert!(sparse_mla_attention_host(&q, &k, &v, &ok_allowed, &ok_valid, 0, 3, topk, 1, 2, 2).is_err());
}

#[test]
fn padding_entries_are_never_read() {
    // valid=1 but the padding slot holds an out-of-range index: if the implementation
    // touched it, this would either error or read garbage.
    let (s, t, h, d, dv) = (1usize, 3usize, 1usize, 2usize, 2usize);
    let q = vec![0.25f32; s * h * d];
    let k = vec![0.5f32; t * h * d];
    let v = vec![0.75f32; t * h * dv];
    let allowed = vec![1u32, 999]; // 999 is out of range but past `valid`
    let valid = vec![1u32];
    let out = sparse_mla_attention_host(&q, &k, &v, &allowed, &valid, 1, 3, 2, 1, 2, 2)
        .expect("padding must be ignored");
    // with a single visible key the attention weight is 1, so the output is that row's v
    for i in 0..dv {
        assert!((out[i] - v[h * dv + i]).abs() <= 1e-6, "element {i}");
    }
}
