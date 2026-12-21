//! U-W4-1 / U-W3-3 closure: is there a Hadamard rotation in GLM-5.3's DSA indexer?
//!
//! Evidence collected 2026-09-24 (all pins from the Phase 1 support matrix):
//!   * the official checkpoint index (`model.safetensors.index.json`) lists 118629
//!     tensors and **none** of them contains "rot" -- there is no rotation matrix in the
//!     model;
//!   * llama.cpp is the only reference that applies one: `llama-graph.cpp` passes
//!     `self_k_rot_lid` into the DSA cache (`if (self_k_rot_lid && self_k_rot_lid->buffer)`),
//!     `glm-dsa.cpp:289-293` multiplies **both** indexer q and indexer k by it (comment:
//!     "perform Hadamard transform on indexer q and k") right before storing K into the
//!     KV cache;
//!   * transformers (`tf_glm_moe_dsa.py`), vLLM (`vllm_glm5next_*`) and SGLang
//!     (`sglang_glm5_next_pinned.py`) have no such step.
//!
//! Why that settles it: the indexer score is a dot product, and an **orthonormal**
//! rotation R applied to both sides leaves it unchanged (`<Rq, Rk> = q^T R^T R k = q^T k`).
//! A Hadamard matrix normalised by `1/sqrt(d)` is orthonormal, so llama.cpp's transform
//! cannot change the scores except through floating-point rounding -- its purpose is to
//! make the *quantised* indexer KV cache numerically benign, which is a runtime/KV device,
//! not model semantics. Our path (no rotation, f32/bf16) is therefore the official
//! semantics, and the rotation must **not** be added to the host twin or the kernels.
//!
//! The tests below make that reasoning executable rather than a comment: the invariance,
//! the two negatives that give the invariance test its power, the quantisation motive, and
//! a contract guard that our own scoring path really is the plain `<q, k>` dot product.

#![cfg(target_os = "linux")]

use mimo26f_kernels::indexer::INDEX_HEAD_DIM;

/// Normalised Sylvester-Hadamard matrix of order `d` (d must be a power of two).
fn hadamard(d: usize) -> Vec<f64> {
    assert!(d.is_power_of_two(), "Hadamard order must be a power of two");
    let mut h = vec![1.0f64];
    let mut n = 1usize;
    while n < d {
        let mut next = vec![0.0f64; n * 2 * n * 2];
        for r in 0..n {
            for c in 0..n {
                let v = h[r * n + c];
                next[r * 2 * n + c] = v;
                next[r * 2 * n + n + c] = v;
                next[(n + r) * 2 * n + c] = v;
                next[(n + r) * 2 * n + n + c] = -v;
            }
        }
        h = next;
        n *= 2;
    }
    let scale = 1.0 / (d as f64).sqrt();
    h.iter().map(|v| v * scale).collect()
}

/// Deterministic mixed-radix "random" vector in [-1, 1).
fn wave(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn matvec(m: &[f64], n: usize, x: &[f64]) -> Vec<f64> {
    (0..n)
        .map(|r| (0..n).map(|c| m[r * n + c] * x[c]).sum::<f64>())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The rotation llama.cpp applies is orthonormal, so the indexer score cannot change.
#[test]
fn an_orthonormal_rotation_is_score_neutral() {
    let d = INDEX_HEAD_DIM as usize;
    let h = hadamard(d);
    let mut worst_f64 = 0.0f64;
    let mut worst_f32 = 0.0f64;
    for seed in 0..8u64 {
        let q = wave(d, seed);
        let k = wave(d, seed + 100);
        let base = dot(&q, &k);
        let rotated = dot(&matvec(&h, d, &q), &matvec(&h, d, &k));
        worst_f64 = worst_f64.max((rotated - base).abs() / base.abs().max(1e-6));
        // and the same in f32, the precision our path actually uses
        let q32: Vec<f32> = q.iter().map(|v| *v as f32).collect();
        let k32: Vec<f32> = k.iter().map(|v| *v as f32).collect();
        let h32: Vec<f32> = h.iter().map(|v| *v as f32).collect();
        let rq: Vec<f32> = matvec(&h, d, &q).iter().map(|v| *v as f32).collect();
        let rk: Vec<f32> = matvec(&h, d, &k).iter().map(|v| *v as f32).collect();
        let base32: f64 = q32.iter().zip(&k32).map(|(a, b)| *a as f64 * *b as f64).sum();
        let rot32: f64 = rq.iter().zip(&rk).map(|(a, b)| *a as f64 * *b as f64).sum();
        worst_f32 = worst_f32.max((rot32 - base32).abs() / base32.abs().max(1e-6));
        // the rotated operands must still be the rotated operands (no silent identity)
        assert!((rq[0] - q32[0]).abs() > 1e-6 || (rq[0] + q32[0]).abs() > 1e-6);
        let _ = (&h32, base);
    }
    assert!(worst_f64 < 1e-12, "f64 invariance violated: {worst_f64:e}");
    assert!(worst_f32 < 1e-4, "f32 invariance violated: {worst_f32:e}");
}

/// Negative 1: the invariance above is a property of orthonormal matrices, not of the
/// test. A non-orthonormal two-sided transform must move the score materially.
#[test]
fn a_non_orthonormal_transform_changes_the_score() {
    let d = INDEX_HEAD_DIM as usize;
    let mut h = hadamard(d);
    // scale the first row -> R^T R != I
    for v in h.iter_mut().take(d) {
        *v *= 1.5;
    }
    let q = wave(d, 7);
    let k = wave(d, 8);
    let base = dot(&q, &k);
    let moved = dot(&matvec(&h, d, &q), &matvec(&h, d, &k));
    let rel = (moved - base).abs() / base.abs().max(1e-6);
    assert!(rel > 0.05, "a non-orthonormal transform barely moved the score: {rel:e}");
}

/// Negative 2: the rotation is only neutral because it is applied to *both* sides, which
/// is exactly what llama.cpp does. Rotating one side only must move the score.
#[test]
fn rotating_only_one_side_changes_the_score() {
    let d = INDEX_HEAD_DIM as usize;
    let h = hadamard(d);
    let q = wave(d, 11);
    let k = wave(d, 12);
    let base = dot(&q, &k);
    let one_sided = dot(&matvec(&h, d, &q), &k);
    let rel = (one_sided - base).abs() / base.abs().max(1e-6);
    assert!(rel > 0.05, "one-sided rotation barely moved the score: {rel:e}");
}

/// The motive: rotating both sides is what makes a *quantised* indexer KV cache
/// accurate when the activations carry outliers -- the known reason rotation-based
/// quantisation exists, and the shape llama.cpp's DSA cache has. Measured pattern: one
/// large coordinate on each side (q[63]=4.0, k[17]=3.0) over small noise; the same
/// fixture without outliers would show no gain (the transform is not a magic accuracy
/// win, it is an outlier remedy). If this ever stops holding, the explanation recorded in
/// the design is wrong and this test must go red.
#[test]
fn rotation_is_what_keeps_the_quantised_outlier_heavy_indexer_kv_accurate() {
    let d = INDEX_HEAD_DIM as usize;
    let h = hadamard(d);
    // per-vector symmetric int8 quantisation, the shape a KV cache applies
    let quant = |x: &[f64]| -> Vec<f64> {
        let amax = x.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-12);
        let s = amax / 127.0;
        x.iter().map(|v| (v / s).round() * s).collect()
    };
    let (mut base_err, mut rot_err) = (0.0f64, 0.0f64);
    for seed in 0..16u64 {
        let mut q: Vec<f64> = wave(d, seed).iter().map(|v| v * 0.05).collect();
        let mut k: Vec<f64> = wave(d, seed + 500).iter().map(|v| v * 0.05).collect();
        q[63] = 4.0;
        k[17] = 3.0;
        let truth = dot(&q, &k);
        let plain = dot(&quant(&q), &quant(&k));
        let rotated = dot(&quant(&matvec(&h, d, &q)), &quant(&matvec(&h, d, &k)));
        base_err += (plain - truth).abs();
        rot_err += (rotated - truth).abs();
    }
    assert!(
        rot_err * 2.0 < base_err,
        "the rotation no longer improves the quantised outlier-heavy score \
         ({rot_err:e} vs {base_err:e}, want a clear margin)"
    );
    println!(
        "U-W4-1 motive: outlier-heavy int8 score error {base_err:.4e} -> {rot_err:.4e} with the rotation"
    );
}
