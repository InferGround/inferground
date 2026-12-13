//! DiT load-time weight folds -- slice P3.2-k (D3-a).
//!
//! # What this is
//!
//! The two weight-layout rewrites the loader performs once, at load time, so the
//! forward consumes the fused shapes the tensor contract declares:
//!
//! * [`reorder_grouped_qkv`] -- the checkpoint stores qkv `[q, k, v]` PER QUERY
//!   GROUP; the fused projection wants `[q_all | k_all | v_all]`
//!   (`MiniMaxH3ReorderGroupedQkv`, `minimax_h3.cpp:499-529`;
//!   `_reorder_grouped_qkv_to_qkv`,
//!   `minimax_h3_transformer.py:160-189 (_reorder_grouped_qkv_to_qkv)`;
//!   the loader calls it at
//!   `:1084 (MiniMaxH3DiTModel.load_weights)`).
//!
//! Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
//! vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
//! own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
//! numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
//!   [`reorder_grouped_qkv_inverse`] is the defined inverse, which the C++
//!   reference does not need but the loader and the round-trip gate do
//!   (`h3_ref_dit.py:198 (reorder_grouped_qkv_inverse)-223 (reorder_grouped_qkv_inverse)`).
//! * [`split_gate_up_weight`] -- `fc1` is `[2*ffn, H]` stored `[gate; up]`, and
//!   the forward consumes the two halves separately
//!   (`minimax_h3.cpp:412-414`;
//!   `minimax_h3_transformer.py:1091-1099 (MiniMaxH3DiTModel.load_weights)`).
//!
//! Both are PURE ROW PERMUTATIONS / ROW SLICES of the checkpoint bytes: no
//! arithmetic is performed, which is what makes them gateable as constructive
//! properties instead of numerics. The fold is the C1 silent-error site:
//! consuming the grouped rows as if they were already
//! fused moves q/k/v, so [`reorder_grouped_qkv`] must never be skipped.

/// `MiniMaxH3ReorderGroupedQkv` (`minimax_h3.cpp:499-529`).
///
/// The checkpoint stores `[q, k, v]` per query group: group `g` occupies
/// `(heads_per_group + 2) * head_dim` consecutive rows, q heads first, then one k
/// head, then one v head. The fused projection wants all q heads, then all k
/// heads, then all v heads.
///
/// `weight` is row-major `[num_query_groups * (heads_per_group + 2) * head_dim,
/// in_features]`. H3 is MHA, so `heads_per_group == 1`, but the general form is
/// kept because it is the reference's shape contract.
pub fn reorder_grouped_qkv(
    weight: &[f32],
    num_query_groups: i64,
    heads_per_group: i64,
    head_dim: i64,
    in_features: i64,
) -> Vec<f32> {
    assert!(
        num_query_groups > 0 && heads_per_group > 0 && head_dim > 0 && in_features > 0,
        "minimax_h3 qkv reorder: geometry must be positive"
    );
    let per_group = (heads_per_group + 2) * head_dim;
    let expected_rows = num_query_groups * per_group;
    assert!(
        weight.len() == (expected_rows * in_features) as usize,
        "minimax_h3 qkv reorder: weight has incompatible output dim for the grouped layout"
    );
    let in_features = in_features as usize;
    let q_rows = num_query_groups * heads_per_group * head_dim;
    let kv_rows = num_query_groups * head_dim;
    let mut out = vec![0.0_f32; weight.len()];
    for g in 0..num_query_groups {
        let src_base = g * per_group;
        for r in 0..heads_per_group * head_dim {
            let dst = g * heads_per_group * head_dim + r;
            let src = src_base + r;
            out[(dst as usize) * in_features..(dst as usize + 1) * in_features].copy_from_slice(
                &weight[(src as usize) * in_features..(src as usize + 1) * in_features],
            );
        }
        for r in 0..head_dim {
            let src_k = src_base + heads_per_group * head_dim + r;
            let dst_k = q_rows + g * head_dim + r;
            out[(dst_k as usize) * in_features..(dst_k as usize + 1) * in_features]
                .copy_from_slice(
                    &weight[(src_k as usize) * in_features..(src_k as usize + 1) * in_features],
                );
            let src_v = src_k + head_dim;
            let dst_v = q_rows + kv_rows + g * head_dim + r;
            out[(dst_v as usize) * in_features..(dst_v as usize + 1) * in_features]
                .copy_from_slice(
                    &weight[(src_v as usize) * in_features..(src_v as usize + 1) * in_features],
                );
        }
    }
    out
}

/// [`reorder_grouped_qkv`]'s inverse: fused `[q_all | k_all | v_all]` rows back
/// to the checkpoint's grouped rows (`h3_ref_dit.py:198 (reorder_grouped_qkv_inverse)-223 (reorder_grouped_qkv_inverse)`).
pub fn reorder_grouped_qkv_inverse(
    weight: &[f32],
    num_query_groups: i64,
    heads_per_group: i64,
    head_dim: i64,
    in_features: i64,
) -> Vec<f32> {
    assert!(
        num_query_groups > 0 && heads_per_group > 0 && head_dim > 0 && in_features > 0,
        "minimax_h3 qkv reorder: geometry must be positive"
    );
    let per_group = (heads_per_group + 2) * head_dim;
    let expected_rows = num_query_groups * per_group;
    assert!(
        weight.len() == (expected_rows * in_features) as usize,
        "minimax_h3 qkv reorder: weight has incompatible output dim for the fused layout"
    );
    let in_features = in_features as usize;
    let q_rows = num_query_groups * heads_per_group * head_dim;
    let kv_rows = num_query_groups * head_dim;
    let mut out = vec![0.0_f32; weight.len()];
    for g in 0..num_query_groups {
        let dst_base = g * per_group;
        for r in 0..heads_per_group * head_dim {
            let dst = dst_base + r;
            let src = g * heads_per_group * head_dim + r;
            out[(dst as usize) * in_features..(dst as usize + 1) * in_features].copy_from_slice(
                &weight[(src as usize) * in_features..(src as usize + 1) * in_features],
            );
        }
        for r in 0..head_dim {
            let dst_k = dst_base + heads_per_group * head_dim + r;
            let src_k = q_rows + g * head_dim + r;
            out[(dst_k as usize) * in_features..(dst_k as usize + 1) * in_features]
                .copy_from_slice(
                    &weight[(src_k as usize) * in_features..(src_k as usize + 1) * in_features],
                );
            let dst_v = dst_base + heads_per_group * head_dim + head_dim + r;
            let src_v = q_rows + kv_rows + g * head_dim + r;
            out[(dst_v as usize) * in_features..(dst_v as usize + 1) * in_features]
                .copy_from_slice(
                    &weight[(src_v as usize) * in_features..(src_v as usize + 1) * in_features],
                );
        }
    }
    out
}

/// The `fc1` gate/up halves, each `[ffn_hidden_size, hidden_size]`.
#[derive(Clone, Debug, PartialEq)]
pub struct GateUpWeight {
    /// `fc1` rows `[0, ffn)`.
    pub gate: Vec<f32>,
    /// `fc1` rows `[ffn, 2*ffn)`.
    pub up: Vec<f32>,
}

/// Split the fused `fc1` weight `[2*ffn, H]` into `[gate; up]`
/// (`minimax_h3.cpp:412-414`;
/// `minimax_h3_transformer.py:1091-1099 (MiniMaxH3DiTModel.load_weights)`;
/// `minimax_h3.h:1321`).
///
/// The MLP forward then computes `silu(gate) * up`
/// (`MlpForward`, `minimax_h3.cpp:293-309`), which is why the split must be by
/// whole rows: `y = x @ W^T` maps weight row `j` to output column `j`.
pub fn split_gate_up_weight(fc1: &[f32], ffn_hidden_size: i64, hidden_size: i64) -> GateUpWeight {
    assert!(
        ffn_hidden_size > 0 && hidden_size > 0,
        "minimax_h3 mlp: geometry must be positive"
    );
    let half = (ffn_hidden_size * hidden_size) as usize;
    assert!(
        fc1.len() == 2 * half,
        "minimax_h3 mlp: fc1 does not hold 2 * ffn * hidden elements"
    );
    GateUpWeight {
        gate: fc1[..half].to_vec(),
        up: fc1[half..].to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::adaln;
    use crate::h3rand;

    /// The literal per-head row mapping of the upstream test
    /// (`test_minimax_h3.cpp:6074-6102`): hard-coded source indices, independent
    /// of this port's loops.
    #[test]
    fn literal_upstream_row_mapping_holds() {
        let (groups, head_dim, in_features) = (3_i64, 2_i64, 2_i64);
        let rows = groups * 3 * head_dim;
        let weight: Vec<f32> = (0..rows * in_features).map(|v| v as f32).collect();
        let out = reorder_grouped_qkv(&weight, groups, 1, head_dim, in_features);
        assert_eq!(out.len(), weight.len());
        let q_rows = groups * head_dim;
        for g in 0..groups {
            for r in 0..head_dim {
                for c in 0..in_features {
                    let src_q = (g * 3 * head_dim + r) * in_features + c;
                    let src_k = (g * 3 * head_dim + head_dim + r) * in_features + c;
                    let src_v = (g * 3 * head_dim + 2 * head_dim + r) * in_features + c;
                    assert_eq!(
                        out[((g * head_dim + r) * in_features + c) as usize],
                        weight[src_q as usize]
                    );
                    assert_eq!(
                        out[((q_rows + g * head_dim + r) * in_features + c) as usize],
                        weight[src_k as usize]
                    );
                    assert_eq!(
                        out[((2 * q_rows + g * head_dim + r) * in_features + c) as usize],
                        weight[src_v as usize]
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_round_trips_at_the_real_reduced_geometry() {
        let arch = crate::dit::DitArch::reduced();
        let groups = arch.num_attention_heads;
        let head_dim = arch.attention_head_dim;
        let in_features = arch.hidden_size;
        let rows = (groups * 3 * head_dim) as usize;
        let grouped = h3rand::make_param_f32(
            "p3.2k.grouped_qkv.weight",
            rows * in_features as usize,
            0.05,
            0.0,
        );
        let fused = reorder_grouped_qkv(&grouped, groups, 1, head_dim, in_features);
        let back = reorder_grouped_qkv_inverse(&fused, groups, 1, head_dim, in_features);
        assert_eq!(back, grouped, "inverse must undo the fold exactly");
        let re_fused = reorder_grouped_qkv(&back, groups, 1, head_dim, in_features);
        assert_eq!(
            re_fused, fused,
            "re-fold of the inverse must be the identity"
        );
    }

    #[test]
    fn reorder_is_a_row_multiset_permutation() {
        let arch = crate::dit::DitArch::reduced();
        let (groups, head_dim, in_features) = (
            arch.num_attention_heads,
            arch.attention_head_dim,
            arch.hidden_size,
        );
        let rows = (groups * 3 * head_dim) as usize;
        let grouped = h3rand::make_param_f32(
            "p3.2k.grouped_qkv.weight",
            rows * in_features as usize,
            0.05,
            0.0,
        );
        let fused = reorder_grouped_qkv(&grouped, groups, 1, head_dim, in_features);
        let mut a: Vec<Vec<u32>> = grouped
            .chunks(in_features as usize)
            .map(|row| row.iter().map(|v| v.to_bits()).collect())
            .collect();
        let mut b: Vec<Vec<u32>> = fused
            .chunks(in_features as usize)
            .map(|row| row.iter().map(|v| v.to_bits()).collect())
            .collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "the fold must not create or drop rows");
    }

    #[test]
    fn consumption_commutes_with_the_fold() {
        // Fused weights split [q|k|v] must equal grouped checkpoint weights split
        // per query group (cases.py:962-975 (_property_ref2va_audio_ref_is_load_bearing)).
        let arch = crate::dit::DitArch::reduced();
        let (groups, head_dim, in_features) = (
            arch.num_attention_heads,
            arch.attention_head_dim,
            arch.hidden_size,
        );
        let rows = (groups * 3 * head_dim) as usize;
        let grouped = h3rand::make_param_f32(
            "p3.2k.grouped_qkv.weight",
            rows * in_features as usize,
            0.05,
            0.0,
        );
        let fused = reorder_grouped_qkv(&grouped, groups, 1, head_dim, in_features);
        let x = h3rand::make_param_f32("p3.2k.qkv_input", 5 * in_features as usize, 1.0, 0.0);
        let inner = (groups * head_dim) as usize;
        let hd = head_dim as usize;
        let qkv_fused = adaln::linear(&x, 5, in_features, &fused, 3 * inner as i64, None);
        let qkv_grouped = adaln::linear(&x, 5, in_features, &grouped, 3 * inner as i64, None);

        let fused_q = &qkv_fused[..inner];
        let fused_k = &qkv_fused[inner..2 * inner];
        let fused_v = &qkv_fused[2 * inner..3 * inner];
        let mut grouped_q = Vec::new();
        let mut grouped_k = Vec::new();
        let mut grouped_v = Vec::new();
        for g in 0..groups as usize {
            let base = g * 3 * hd;
            grouped_q.extend_from_slice(&qkv_grouped[base..base + hd]);
            grouped_k.extend_from_slice(&qkv_grouped[base + hd..base + 2 * hd]);
            grouped_v.extend_from_slice(&qkv_grouped[base + 2 * hd..base + 3 * hd]);
        }
        assert_eq!(fused_q, &grouped_q[..]);
        assert_eq!(fused_k, &grouped_k[..]);
        assert_eq!(fused_v, &grouped_v[..]);
    }

    #[test]
    fn no_fold_mutation_moves_qkv() {
        // Mutation B (negative_test.py:81-91 (main)): `reorder_grouped_qkv := identity`,
        // i.e. consume the grouped tensor contiguously as if it were fused.
        let arch = crate::dit::DitArch::reduced();
        let (groups, head_dim, in_features) = (
            arch.num_attention_heads,
            arch.attention_head_dim,
            arch.hidden_size,
        );
        let rows = (groups * 3 * head_dim) as usize;
        let grouped = h3rand::make_param_f32(
            "p3.2k.grouped_qkv.weight",
            rows * in_features as usize,
            0.05,
            0.0,
        );
        let fused = reorder_grouped_qkv(&grouped, groups, 1, head_dim, in_features);
        let x = h3rand::make_param_f32("p3.2k.qkv_input", 5 * in_features as usize, 1.0, 0.0);
        let inner = groups * head_dim;
        let want = adaln::linear(&x, 5, in_features, &fused, 3 * inner, None);
        let no_fold = adaln::linear(&x, 5, in_features, &grouped, 3 * inner, None);
        let largest = want
            .iter()
            .zip(no_fold.iter())
            .fold(0.0_f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(
            largest > 1e-6,
            "the no-fold mutation must move q/k/v (got {largest:e})"
        );
    }

    #[test]
    fn gate_up_split_round_trips_and_is_load_bearing() {
        let arch = crate::dit::DitArch::reduced();
        let ffn = arch.ffn_hidden_size;
        let hidden = arch.hidden_size;
        let fc1 = h3rand::make_param_f32(
            "blocks.0.mlp.fc1.weight",
            (2 * ffn * hidden) as usize,
            0.05,
            0.0,
        );
        let split = split_gate_up_weight(&fc1, ffn, hidden);
        assert_eq!(split.gate.len(), (ffn * hidden) as usize);
        assert_eq!(split.up.len(), (ffn * hidden) as usize);
        assert_eq!(split.gate, fc1[..split.gate.len()].to_vec());
        assert_eq!(split.up, fc1[split.gate.len()..].to_vec());
        let mut rejoined = split.gate.clone();
        rejoined.extend_from_slice(&split.up);
        assert_eq!(rejoined, fc1);

        // The halves are not interchangeable: silu(gate) * up differs from
        // silu(up) * gate, so a swapped split would be visible downstream.
        let lhs: Vec<f32> = split
            .gate
            .iter()
            .zip(split.up.iter())
            .map(|(&g, &u)| adaln::silu(g) * u)
            .collect();
        let rhs: Vec<f32> = split
            .gate
            .iter()
            .zip(split.up.iter())
            .map(|(&g, &u)| adaln::silu(u) * g)
            .collect();
        assert_ne!(lhs, rhs);
    }

    #[test]
    #[should_panic(expected = "grouped layout")]
    fn reorder_rejects_a_mismatched_row_count() {
        let _ = reorder_grouped_qkv(&[0.0; 10], 3, 1, 2, 2);
    }
}
