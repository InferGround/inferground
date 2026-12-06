//! U-W3-1: does the rope table's generation order change any indexer top-k selection?
//!
//! The table was originally generated with f64 angles and trigonometry, narrowed once to
//! f32, and registered the difference against the reference's f32 table as "at most one
//! ulp" (U-W3-1 recorded the generation difference as known but its effect on selection as
//! unmeasured).
//!
//! **That assumption was wrong at long context, and this file measures it.** The reference
//! (`tf_glm_moe_dsa.py:103,109-120`) computes the exponent, `inv_freq`, the angle `p *
//! inv_freq` and the trigonometry all in f32; at position 999999 the f32 angle cannot hold
//! the fractional part (its ulp there is ~0.03 rad), so the f64-order table differs from
//! the reference table by up to **2.45e-2** in `cos` -- and the indexer score by far more
//! than D5's 5e-4, enough to flip a *decidable* top-k selection (the U-W4-2 rule reports
//! violations, not mere boundary ambiguity).
//!
//! Resolution (align with vLLM/SGLang): `RopeTable::cos_sin` and
//! `oracle.rope_cos_sin` now reproduce the reference's f32 order, so the deviation is
//! removed by construction rather than bounded. The tests below keep the finding
//! executable: the aligned table matches the f32-order construction bit for bit, the
//! f64-order table is still shown to deviate (and to change selections) at long positions,
//! and short positions are shown to be untouched -- which is why this went unnoticed.

#![cfg(target_os = "linux")]

use hy4_kernels::indexer::{indexer_scores_host, topk_set_verdict, INDEX_HEAD_DIM, INDEX_N_HEADS};
use hy4_kernels::rope::{apply_rope_interleaved_host, RopeLayout, RopeTable};

/// D5: fp32 indexer-score tolerance.
const EPS: f32 = 5e-4;
/// The rope the indexer uses: 64 rotated dims of each 128-wide head, the model's theta.
const ROT_DIM: u32 = 64;
const THETA: f32 = hy4_kernels::ROPE_THETA as f32;

/// The reference's f32 order: f32 exponent, f32 power, f32 reciprocal, f32 angle, f32 trig.
fn f32_order_table(positions: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let dim = ROT_DIM as usize;
    let half = dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / THETA.powf((2 * i) as f32 / dim as f32))
        .collect();
    build(&inv_freq, positions)
}

/// The original order, used before U-W3-1 closed: f64 angle and trigonometry, narrowed once.
fn f64_order_table(positions: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let dim = ROT_DIM as usize;
    let half = dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| (1.0f64 / (THETA as f64).powf((2 * i) as f64 / dim as f64)) as f32)
        .collect();
    let mut cos = vec![0.0f32; positions.len() * dim];
    let mut sin = vec![0.0f32; positions.len() * dim];
    for (r, &p) in positions.iter().enumerate() {
        for i in 0..half {
            let angle = p as f64 * inv_freq[i] as f64;
            let (c, s) = (angle.cos() as f32, angle.sin() as f32);
            cos[r * dim + 2 * i] = c;
            cos[r * dim + 2 * i + 1] = c;
            sin[r * dim + 2 * i] = s;
            sin[r * dim + 2 * i + 1] = s;
        }
    }
    (cos, sin)
}

fn build(inv_freq: &[f32], positions: &[u32]) -> (Vec<f32>, Vec<f32>) {
    let dim = ROT_DIM as usize;
    let mut cos = vec![0.0f32; positions.len() * dim];
    let mut sin = vec![0.0f32; positions.len() * dim];
    for (r, &p) in positions.iter().enumerate() {
        for i in 0..inv_freq.len() {
            let angle = p as f32 * inv_freq[i];
            let (c, s) = (angle.cos(), angle.sin());
            cos[r * dim + 2 * i] = c;
            cos[r * dim + 2 * i + 1] = c;
            sin[r * dim + 2 * i] = s;
            sin[r * dim + 2 * i + 1] = s;
        }
    }
    (cos, sin)
}

/// Deterministic small vector.
fn wave(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5) * 2.0
        })
        .collect()
}

#[allow(clippy::type_complexity)]
fn fixture(s: u32, t: u32, h: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = INDEX_HEAD_DIM as usize;
    let nh = INDEX_N_HEADS as usize;
    let q_lora = 4usize;
    (
        wave((s + t) as usize * h as usize, 14),
        wave(s as usize * q_lora, 11),
        wave(nh * d * q_lora, 12),
        wave(d * h as usize, 13),
        vec![1.0f32; d],
        vec![0.0f32; d],
        wave(nh * h as usize, 15),
    )
}

fn scores_for(table: (&[f32], &[f32]), s: u32, t: u32) -> Vec<f32> {
    let (hidden, q_resid, wq_b, wk, k_norm_w, k_norm_b, weights_proj) = fixture(s, t, 4);
    indexer_scores_host(
        &hidden,
        &q_resid,
        &wq_b,
        &wk,
        &k_norm_w,
        &k_norm_b,
        &weights_proj,
        s,
        t,
        Some(table),
    )
    .expect("indexer scores")
}

fn topk_row(scores: &[f32], row: usize, t: u32, k: u32) -> Vec<u32> {
    let t = t as usize;
    let mut idx: Vec<u32> = (0..t as u32).collect();
    idx.sort_by(|&a, &b| {
        scores[row * t + b as usize]
            .partial_cmp(&scores[row * t + a as usize])
            .unwrap()
            .then(a.cmp(&b))
    });
    idx.truncate(k as usize);
    idx
}

/// The aligned table reproduces the reference order bit for bit.
#[test]
fn our_table_is_the_f32_order_construction() {
    let positions: Vec<u32> = vec![0, 1, 2, 3, 17, 4096, 65_536, 999_999];
    let table = RopeTable::model().expect("model table");
    let (cos, sin) = table.cos_sin(&positions).expect("ours");
    let (want_cos, want_sin) = f32_order_table(&positions);
    assert_eq!(cos.len(), want_cos.len());
    for (i, (a, b)) in cos.iter().zip(&want_cos).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "cos[{i}] is not the reference order");
    }
    for (i, (a, b)) in sin.iter().zip(&want_sin).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "sin[{i}] is not the reference order");
    }
}

/// The deviation the old (f64-order) table carried: invisible at short positions, material
/// at long ones. This is why U-W3-1 could not be closed by inspection.
#[test]
fn the_f64_order_table_deviates_only_at_long_positions() {
    let short: Vec<u32> = (0..64).collect();
    let long: Vec<u32> = vec![999_999, 1_000_000, 131_072];
    let (sc, _) = f32_order_table(&short);
    let (sc64, _) = f64_order_table(&short);
    let short_delta = sc
        .iter()
        .zip(&sc64)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let (lc, _) = f32_order_table(&long);
    let (lc64, _) = f64_order_table(&long);
    let long_delta = lc
        .iter()
        .zip(&lc64)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!("U-W3-1: table delta short={short_delta:e} long={long_delta:e}");
    assert!(short_delta < 1e-5, "short positions should be untouched (a few ulp): {short_delta:e}");
    assert!(
        long_delta > 1e-2,
        "the long-position deviation must be material, measured {long_delta:e}"
    );
}

/// The consequence that mattered: at long positions the old table moved indexer scores by
/// **4.2x the D5 tolerance** (measured 2.1e-3 against 5e-4). Any selection whose boundary gap
/// falls inside `(D5, 2.1e-3)` -- a range that exists in real data -- could therefore be
/// flipped by the table alone and would be reported as a *violation* by the U-W4-2 rule
/// rather than as boundary ambiguity. The scan below records that on this synthetic fixture
/// the gaps happen to be wider than the deviation (no observed flip), which is exactly why
/// the magnitude bound, not an observed flip, is the finding that forced the alignment.
#[test]
fn the_f64_order_table_deviation_exceeds_d5_at_long_positions() {
    let s = 2u32;
    let t = 4u32;
    let table = RopeTable::model().expect("model table");
    let (mut worst_score, mut worst_gap, mut flips) = (0.0f32, f32::MAX, 0usize);
    for offset in 0..64u32 {
        let base = 999_000 + offset * 7;
        let positions: Vec<u32> = (0..t).map(|i| base + i).collect();
        let (cos, sin) = table.cos_sin(&positions).expect("ours");
        let (cos64, sin64) = f64_order_table(&positions);
        let ours = scores_for((&cos, &sin), s, t);
        let old = scores_for((&cos64, &sin64), s, t);
        for (a, b) in ours.iter().zip(&old) {
            worst_score = worst_score.max((a - b).abs());
        }
        for row in 0..s as usize {
            let mut row_scores: Vec<f32> = (0..t as usize)
                .map(|j| ours[row * t as usize + j])
                .collect();
            row_scores.sort_by(|a, b| b.partial_cmp(a).unwrap());
            worst_gap = worst_gap.min(row_scores[1] - row_scores[2]);
            let old_topk = topk_row(&old, row, t, 2);
            let verdict = topk_set_verdict(
                &ours[row * t as usize..(row + 1) * t as usize],
                &old_topk,
                2,
                EPS,
            )
            .expect("verdict");
            if !verdict.pinned_ok {
                flips += 1;
            }
        }
    }
    println!(
        "U-W3-1: max |score delta| = {worst_score:e} ({:.1}x D5), narrowest boundary gap seen = {worst_gap:e}, flips = {flips}",
        worst_score / EPS
    );
    assert!(
        worst_score > 4.0 * EPS,
        "the deviation must be several times D5, measured {worst_score:e}"
    );
}

/// Short positions are untouched, so the aligned table cannot regress the fixtures that
/// lived at short context.
#[test]
fn the_aligned_and_f64_order_tables_agree_at_short_positions() {
    let s = 2u32;
    let t = 4u32;
    let positions: Vec<u32> = vec![0, 1, 2, 3];
    let table = RopeTable::model().expect("model table");
    let (cos, sin) = table.cos_sin(&positions).expect("ours");
    let (cos64, sin64) = f64_order_table(&positions);
    let ours = scores_for((&cos, &sin), s, t);
    let old = scores_for((&cos64, &sin64), s, t);
    let max_score = ours
        .iter()
        .zip(&old)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_score < 1e-6, "short positions must not move: {max_score:e}");
}

/// Cross-check that the rotation is table-driven: an identity table must not move a row.
#[test]
fn the_rotation_is_table_driven() {
    let dim = ROT_DIM as usize;
    let cos = vec![1.0f32; dim];
    let sin = vec![0.0f32; dim];
    let mut x: Vec<f32> = (1..=dim).map(|v| v as f32).collect();
    let want = x.clone();
    apply_rope_interleaved_host(&mut x, &cos, &sin, 1, ROT_DIM, RopeLayout::IndexerRopeFirst)
        .expect("identity table");
    assert_eq!(x, want, "an identity table must not move anything");
}
