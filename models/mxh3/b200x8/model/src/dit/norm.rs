//! P3.2-m D3-c: the DiT RMSNorm and the per-head q/k norm.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:49-59` (`RmsNormRows`) and its
//! per-head q/k call site `:256-261`, cross-checked against the Python host twin
//! `scripts/mxh3/h3_ref_dit.py:77 (rms_norm)-81 (rms_norm)` (`rms_norm`) and `:424-425` (the
//! `RefAttention` call sites that apply it to `q` and `k`). The vendored revision has
//! `_norm` (with its "fp32 accumulation" comment) at
//! `minimax_h3_transformer.py:192-196 (_norm)`.
//!
//! Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
//! vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
//! own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
//! numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
//!
//! ```cpp
//! // nn.RMSNorm with fp32 variance accumulation (minimax_h3_transformer.py:171-175).
//! void RmsNormRows(const float* in, const float* weight, float* out, int64_t rows, int64_t width,
//!                  double eps) {
//!   for (int64_t r = 0; r < rows; ++r) {
//!     const float* src = in + r * width;
//!     double sum = 0.0;
//!     for (int64_t i = 0; i < width; ++i) sum += static_cast<double>(src[i]) * src[i];
//!     const float inv = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(width) + eps));
//!     float* dst = out + r * width;
//!     for (int64_t i = 0; i < width; ++i) dst[i] = src[i] * inv * weight[i];
//!   }
//! }
//! ```
//!
//! ```cpp
//!   // Per-head RMSNorm over head_dim: [rows, heads, head_dim] -> [rows*heads, head_dim].
//!   std::vector<float> qn(qbuf.size()), kn(kbuf.size());
//!   RmsNormRows(qbuf.data(), w.q_norm->Ptr<float>(), qn.data(), rows * heads, head_dim,
//!               params.qk_norm_eps);
//!   RmsNormRows(kbuf.data(), w.k_norm->Ptr<float>(), kn.data(), rows * heads, head_dim,
//!               params.qk_norm_eps);
//! ```
//!
//! The twin states the same op as a last-axis reduction:
//!
//! ```python
//! def rms_norm(x, weight, eps):
//!     x = np.asarray(x, dtype=np.float32)
//!     variance = np.mean((x.astype(np.float32) ** 2), axis=-1, keepdims=True)
//!     inv = np.reciprocal(np.sqrt(variance + np.float32(eps))).astype(np.float32)
//!     return (x * inv * weight).astype(np.float32)
//! ```
//!
//! Two line-level details of `RmsNormRows` are load-bearing, and both are
//! asserted by the tests below because the oracle property `l1.dit.norm` is
//! built on them:
//!
//! 1. **The sum of squares is accumulated in fp64** (`sum +=
//!    static_cast<double>(src[i]) * src[i]`, `minimax_h3.cpp:54`). A sequential
//!    f32 accumulator rounds every partial sum; on a row with a wide dynamic
//!    range the relative error grows past the f32 gate. [`row_sum_squares_f32`]
//!    exists so that claim is testable, and the emitter's `--mutation
//!    f32-variance` writes the wrong bytes.
//! 2. **Eps is added to the mean, after the division** (`sum / width + eps`,
//!    `minimax_h3.cpp:55`), and it is present at all on the per-head path
//!    (`params.qk_norm_eps`, `:258-261`). Moving eps into the unreduced sum
//!    (`(sum + eps) / width`) or dropping it in the per-head path are both
//!    observable at the case's geometry; the emitter's `--mutation
//!    eps-inside-sqrt` writes the first one.
//!
//! The fp64 accumulation is a deliberate hardening by the vendored C++ over the
//! twin, whose `np.mean` over a float32 array accumulates in f32 (pairwise). The
//! two agree to a small fraction of the f32 gate at this geometry (see the
//! `l1.dit.norm` property), which is what lets the golden be twin-generated and
//! the candidate be Rust-generated.

/// The C++ `sum` accumulator (`minimax_h3.cpp:54`): fp64, one product per element.
pub fn row_sum_squares_fp64(row: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for value in row {
        // `sum += static_cast<double>(src[i]) * src[i];`
        sum += (*value as f64) * (*value as f64);
    }
    sum
}

/// The documented DEFECT (a): the same accumulator kept in f32.
///
/// This is the naive port a reader is tempted to write (`let mut sum = 0.0f32`).
/// It is not used by [`rms_norm_rows`]; it exists so the fp64-accumulation
/// invariant can be measured, and the candidate emitter's `--mutation
/// f32-variance` mode builds the wrong bytes from it.
pub fn row_sum_squares_f32(row: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for value in row {
        sum += *value * *value;
    }
    sum
}

/// Inverse RMS of one row: exactly the C++ `inv` line (`minimax_h3.cpp:55`).
///
/// `mean_square = sum / width`, eps is added to the mean, the reciprocal square
/// root is evaluated in fp64 and narrowed to f32 exactly where the C++ narrows
/// it (`static_cast<float>(1.0 / std::sqrt(...))`).
///
/// Panics if `row` is empty.
pub fn row_inv_rms_fp64(row: &[f32], eps: f64) -> f32 {
    assert!(!row.is_empty(), "rms norm row must be non-empty");
    let mean_square = row_sum_squares_fp64(row) / row.len() as f64;
    (1.0f64 / (mean_square + eps).sqrt()) as f32
}

/// `dst[i] = src[i] * inv * weight[i]` (`minimax_h3.cpp:57-58`), f32 throughout.
///
/// `input` is `[rows, width]` row-major, `inv` holds one scale per row and
/// `weight` is broadcast across rows. The multiplication order (left to right,
/// weight last) is the C++ association and is preserved.
///
/// Panics if any length is too short or if `width` is zero.
pub fn apply_inv_rms(
    input: &[f32],
    inv: &[f32],
    weight: &[f32],
    rows: usize,
    width: usize,
) -> Vec<f32> {
    assert!(width > 0, "rms norm width must be positive");
    assert!(inv.len() >= rows, "inv must hold one scale per row");
    assert!(weight.len() >= width, "weight must hold width values");
    assert!(
        input.len() >= rows * width,
        "input must hold rows*width fp32 values"
    );
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        let src = &input[r * width..(r + 1) * width];
        let dst = &mut out[r * width..(r + 1) * width];
        let scale = inv[r];
        for i in 0..width {
            // `dst[i] = src[i] * inv * weight[i];`
            dst[i] = src[i] * scale * weight[i];
        }
    }
    out
}

/// `RmsNormRows` (`minimax_h3.cpp:49-59`; twin `h3_ref_dit.py:77 (rms_norm)-81 (rms_norm)`).
///
/// `input` is `[rows, width]` fp32 row-major, `weight` is the per-column scale
/// broadcast across rows, `eps` is a double exactly as in the C++ signature.
/// Each row is normalised independently: fp64 variance accumulation, eps added
/// to the mean, the inverse RMS narrowed to f32 once, then the f32
/// `src * inv * weight` epilogue.
///
/// Panics if `width` is zero or any buffer is too short.
pub fn rms_norm_rows(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    width: usize,
    eps: f64,
) -> Vec<f32> {
    assert!(width > 0, "rms norm width must be positive");
    assert!(weight.len() >= width, "weight must hold width values");
    assert!(
        input.len() >= rows * width,
        "input must hold rows*width fp32 values"
    );
    let inv: Vec<f32> = (0..rows)
        .map(|r| row_inv_rms_fp64(&input[r * width..(r + 1) * width], eps))
        .collect();
    apply_inv_rms(input, &inv, weight, rows, width)
}

/// The per-head q/k norm (`minimax_h3.cpp:256-261`; twin `h3_ref_dit.py:424-425 (RefAttention.__call__)`).
///
/// This is exactly ONE of the two `RmsNormRows` calls in the C++ snippet:
/// `RmsNormRows(qbuf, w.q_norm, qn, rows * heads, head_dim, params.qk_norm_eps)`,
/// with the caller passing `k`/`k_weight` for the other. `input` is
/// `[rows, heads, head_dim]` fp32 row-major and the C++ flattens it to
/// `[rows*heads, head_dim]`, so this delegates to [`rms_norm_rows`] with
/// `rows * heads` rows of `head_dim` columns.
///
/// Panics if `head_dim` is zero or `input` is too short.
pub fn per_head_norm(
    input: &[f32],
    weight: &[f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f64,
) -> Vec<f32> {
    assert!(head_dim > 0, "per-head norm head_dim must be positive");
    let flat_rows = rows * heads;
    assert!(
        input.len() >= flat_rows * head_dim,
        "input must hold rows*heads*head_dim fp32 values"
    );
    rms_norm_rows(input, weight, flat_rows, head_dim, eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `cases.py` geometry: one unit spike, then a flat tail whose square sits
    /// just above half an ulp of the spike square, so every f32 addition rounds
    /// up. `NORM_TAIL_ULP_FRACTION = 0.6`, `NORM_TAIL_JITTER = 0.0` here (the
    /// generated case jitters it by +-5%, which stays inside the same band).
    fn dynamic_range_row(width: usize) -> Vec<f32> {
        let ulp_one = f32::EPSILON; // 2^-23 == ulp(1.0) in the f32 format
        let tail = (0.6f32 * ulp_one).sqrt();
        let mut row = vec![tail; width];
        row[0] = 1.0;
        row
    }

    fn gate_limit(reference: f32) -> f32 {
        // `compare.TOLERANCE["f32"]` = (atol, rtol) = (1e-6, 1e-5).
        1e-6 + 1e-5 * reference.abs()
    }

    #[test]
    fn rms_norm_matches_the_hand_computed_twin_formula() {
        // rows = 2, width = 4, eps = 1e-5, unit weights.
        let input = [3.0f32, 4.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let weight = [1.0f32; 4];
        let out = rms_norm_rows(&input, &weight, 2, 4, 1e-5);
        // Row 0: mean square = (9 + 16) / 4 = 6.25; inv = 1/sqrt(6.25 + 1e-5).
        let inv0 = (1.0f64 / (6.25f64 + 1e-5).sqrt()) as f32;
        // Row 1: mean square = 1; inv = 1/sqrt(1 + 1e-5).
        let inv1 = (1.0f64 / (1.0f64 + 1e-5).sqrt()) as f32;
        let expect = [3.0 * inv0, 4.0 * inv0, 0.0, 0.0, inv1, inv1, inv1, inv1];
        for (got, want) in out.iter().zip(expect.iter()) {
            assert_eq!(got.to_bits(), want.to_bits(), "element mismatch");
        }
    }

    #[test]
    fn fp64_accumulation_is_load_bearing_on_a_dynamic_range_row() {
        let width = 4096usize;
        let row = dynamic_range_row(width);
        let exact = row_sum_squares_fp64(&row);
        let narrow = row_sum_squares_f32(&row) as f64;
        let relative = (narrow - exact).abs() / exact;
        // The sequential f32 accumulator overshoots by ~0.4 ulp per tail element.
        assert!(
            relative > 2e-5,
            "f32 accumulation must diverge by more than the f32 rtol, got {relative:e}"
        );
        // And the resulting norm must leave the f32 gate, element by element.
        let weight = vec![1.0f32; width];
        let good = rms_norm_rows(&row, &weight, 1, width, 1e-5);
        let mut inv = [0.0f32; 1];
        let mean_square = (row_sum_squares_f32(&row) / width as f32) + 1e-5f32;
        inv[0] = 1.0f32 / mean_square.sqrt();
        let bad = apply_inv_rms(&row, &inv, &weight, 1, width);
        let outside = (0..width)
            .filter(|i| (bad[*i] - good[*i]).abs() > gate_limit(good[*i]))
            .count();
        assert!(outside > 0, "f32 variance must move the gate");
    }

    #[test]
    fn eps_site_is_load_bearing() {
        let width = 4096usize;
        let row = dynamic_range_row(width);
        let eps = 1e-5f64;
        let correct = row_inv_rms_fp64(&row, eps);
        // Defect (b1): eps folded into the unreduced sum.
        let sum = row_sum_squares_fp64(&row);
        let pre_division = (1.0f64 / ((sum + eps) / width as f64).sqrt()) as f32;
        assert!(
            (pre_division - correct).abs() > 1e-3 * correct,
            "the eps site must move the inverse RMS measurably"
        );
        // Defect (b2): eps omitted.
        let omitted = (1.0f64 / (sum / width as f64).sqrt()) as f32;
        assert!(
            (omitted - correct).abs() > 1e-3 * correct,
            "omitting eps must move the inverse RMS measurably"
        );
    }

    #[test]
    fn per_head_norm_is_the_flattened_row_norm_with_the_qk_eps() {
        let (rows, heads, head_dim) = (4usize, 2usize, 16usize);
        let n = rows * heads * head_dim;
        let q: Vec<f32> = (0..n).map(|i| (i as f32) * 1e-3 - 0.03).collect();
        let k: Vec<f32> = (0..n).map(|i| 0.02 - (i as f32) * 5e-4).collect();
        let q_weight: Vec<f32> = (0..head_dim).map(|i| 0.5 + i as f32 * 0.1).collect();
        let k_weight: Vec<f32> = (0..head_dim).map(|i| 1.0 - i as f32 * 0.05).collect();
        // The C++ calls `RmsNormRows` once for q and once for k; the pairing
        // lives at the call site, exactly as it does there.
        let q_normed = per_head_norm(&q, &q_weight, rows, heads, head_dim, 1e-5);
        let k_normed = per_head_norm(&k, &k_weight, rows, heads, head_dim, 1e-5);
        let q_expect = rms_norm_rows(&q, &q_weight, rows * heads, head_dim, 1e-5);
        let k_expect = rms_norm_rows(&k, &k_weight, rows * heads, head_dim, 1e-5);
        assert_eq!(q_normed, q_expect);
        assert_eq!(k_normed, k_expect);
        // The qk eps is not a no-op at this scaling: dropping it moves the values.
        let q_no_eps = per_head_norm(&q, &q_weight, rows, heads, head_dim, 0.0);
        assert!(q_no_eps
            .iter()
            .zip(q_normed.iter())
            .any(|(a, b)| (a - b).abs() > gate_limit(*b)));
    }

    #[test]
    fn a_f32_variance_port_would_fail_the_l1_dit_norm_gate() {
        // Same construction as `cases.py`: the wide key is only caught because
        // the accumulation is fp64. If this ever stops holding, the invariant is
        // no longer load-bearing and the case must be re-geometried.
        let width = 4096usize;
        let row = dynamic_range_row(width);
        let weight: Vec<f32> = (0..width)
            .map(|i| 1.0 - 2.0 * (i % 7) as f32 / 7.0)
            .collect();
        let good = rms_norm_rows(&row, &weight, 1, width, 1e-5);
        let mut inv = [0.0f32; 1];
        let mean_square = (row_sum_squares_f32(&row) / width as f32) + 1e-5f32;
        inv[0] = 1.0f32 / mean_square.sqrt();
        let bad = apply_inv_rms(&row, &inv, &weight, 1, width);
        assert_ne!(good, bad);
        assert!(good
            .iter()
            .zip(bad.iter())
            .any(|(g, b)| (b - g).abs() > gate_limit(*g)));
    }
}
