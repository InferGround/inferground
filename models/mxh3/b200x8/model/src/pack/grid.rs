//! fp64 position-grid primitives for the MiniMax-H3 packed sequence.
//!
//! # What this is
//!
//! Slice P3.2-c (D1-b) of the H3 Phase 3 construction plan. These eight
//! functions are the shared arithmetic base the fl2va/ref2va packed-sequence
//! builders (P3.2-f/P3.2-g) and DiT RoPE (P3.2-l) consume. All of them are
//! ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp:28-127`, with the Python
//! host twin's `:42 (TAG_TEXT)` … `:54 (PATCH_W)` constants plus the eight primitives
//! `:60-138 (linspace_noendpoint)` … `:137-138 (align_up)` as the executable cross-check.
//!
//! # The invariant is the arithmetic ORDER, not the formula
//!
//! The position grid is fp64 and feeds RoPE directly, so a last-ulp difference
//! silently rotates the whole model. Three orders are load-bearing and must not
//! be "simplified":
//!
//! 1. [`linspace_no_endpoint`] evaluates `i * (delta / num) + start` -- NOT
//!    `start + i * (delta / num)`, which is the same bits, and NOT
//!    `(i * delta) / num + start`, which is not.
//! 2. [`pairwise_sum`] / [`temporal_position_span`] reproduce numpy's pairwise
//!    kernel (8-way unrolled body, then halving with `n2 -= n2 % 8`).
//! 3. [`video_t_span`] reproduces Python's sequential `sum()`. Upstream keeps
//!    the pairwise and sequential strategies deliberately separate because they
//!    diverge in the last ulp from `n = 16` on
//!    (`minimax_h3_packing.cpp:9-14`; `h3_ref_pack.py:77-80 (pairwise_sum)`). The L1 cases
//!    `l1.packed_sequence.fl2va_last_keyframe` (pairwise anchor) and
//!    `l1.packed_sequence.ref2va_long_video_audio` (sequential cursor) exist to
//!    catch a merge of the two; see `reports/mxh3/p3.2-goldens-gap/`.
//!
//! `tests/grid_bit_exact.rs` pins every function bit-for-bit against a fixture
//! regenerated from the Python twin, and the unit tests below carry a subset of
//! the exact bit patterns inline.
//!
//! # Reference constants (`minimax_h3_packing.cpp:28-34`)
//!
//! ```cpp
//! constexpr double kInterp = 32.0;
//! constexpr int64_t kTGroup = 5;
//! constexpr double kFramePerToken[kTGroup] = {1.0, 4.0, 4.0, 4.0, 4.0};
//! constexpr double kFrameRescale = 5.0 / 3.0;
//! constexpr int64_t kSeqAlign = 64;
//! constexpr int64_t kPatchH = 2;
//! constexpr int64_t kPatchW = 2;
//! ```

/// `kInterp` (`minimax_h3_packing.cpp:28`; `h3_ref_pack.py:48 (INTERP)`).
pub const INTERP: f64 = 32.0;
/// `kTGroup` (`minimax_h3_packing.cpp:29`; `h3_ref_pack.py:49 (T_GROUP)`).
pub const T_GROUP: usize = 5;
/// `kFramePerToken` (`minimax_h3_packing.cpp:30`; `h3_ref_pack.py:50 (FRAME_PER_TOKEN)`).
pub const FRAME_PER_TOKEN: [f64; T_GROUP] = [1.0, 4.0, 4.0, 4.0, 4.0];
/// `kFrameRescale = 5.0 / 3.0` (`minimax_h3_packing.cpp:31`; `h3_ref_pack.py:51 (FRAME_RESCALE)`).
pub const FRAME_RESCALE: f64 = 5.0 / 3.0;
/// `kSeqAlign` (`minimax_h3_packing.cpp:32`; `h3_ref_pack.py:52 (SEQ_ALIGN)`).
pub const SEQ_ALIGN: i64 = 64;
/// `kPatchH` (`minimax_h3_packing.cpp:33`; `h3_ref_pack.py:53 (PATCH_H)`).
pub const PATCH_H: i64 = 2;
/// `kPatchW` (`minimax_h3_packing.cpp:34`; `h3_ref_pack.py:54 (PATCH_W)`).
pub const PATCH_W: i64 = 2;

/// `numpy.linspace(start, stop, num, endpoint=False)`.
///
/// Ported from `minimax_h3_packing.cpp:38-46`:
///
/// ```cpp
/// std::vector<double> NumpyLinspaceNoEndpoint(double start, double stop, int64_t num) {
///   VT_CHECK(num > 0, "minimax_h3: linspace num must be positive");
///   const double step = (stop - start) / static_cast<double>(num);
///   std::vector<double> out(static_cast<size_t>(num));
///   for (int64_t i = 0; i < num; ++i) {
///     out[static_cast<size_t>(i)] = static_cast<double>(i) * step + start;
///   }
///   return out;
/// }
/// ```
///
/// The reference evaluates `i * step + start` with `step = (stop - start) / num`
/// computed once. Both the precomputed division and the multiply-before-add are
/// reproduced here; rewriting it as `start + i * step` happens to be bit-equal
/// (IEEE addition is commutative) but rewriting the division away is not.
///
/// # Edge cases
///
/// The reference rejects `num <= 0` (`VT_CHECK`) rather than returning an empty
/// vector; this port panics for the same inputs. `num == 1` yields `[start]`,
/// matching numpy and the reference.
pub fn linspace_no_endpoint(start: f64, stop: f64, num: i64) -> Vec<f64> {
    assert!(num > 0, "minimax_h3: linspace num must be positive");
    let step = (stop - start) / (num as f64);
    let mut out = Vec::with_capacity(num as usize);
    let mut i: i64 = 0;
    while i < num {
        out.push((i as f64) * step + start);
        i += 1;
    }
    out
}

/// `_axis_from_sqrt_area` (`packed_sequence.py:258-263`).
///
/// Ported from `minimax_h3_packing.cpp:49-56`:
///
/// ```cpp
/// std::vector<double> AxisFromSqrtArea(int64_t dim, int64_t patch, double sqrt_area) {
///   const double ratio = static_cast<double>(dim) / sqrt_area;
///   const double left = (1.0 - ratio) * 1.0 / 2.0;
///   const double right = left + ratio * 1.0;
///   std::vector<double> grid = NumpyLinspaceNoEndpoint(left, right, dim / patch);
///   for (double& value : grid) value *= kInterp;
///   return grid;
/// }
/// ```
///
/// `left = (1.0 - ratio) * 1.0 / 2.0` is quoted as written: the reference keeps
/// the redundant `* 1.0`, so this port keeps it too. `dim / patch` is integer
/// division (the reference passes `dim / patch`, a truncating `int64_t` divide).
///
/// # Edge cases
///
/// The reference has no guard on `dim`, `patch` or `sqrt_area`. `dim < patch`
/// therefore makes `dim / patch == 0`, and the inner `linspace` `VT_CHECK`
/// aborts; `sqrt_area == 0` makes `ratio` infinite, which propagates through
/// `left`/`right` into the grid. Both are unreachable from the builders (the
/// latent sizes are patch-divisible and the area is a product of positive
/// sizes); this port reproduces the same panic/infinity behaviour rather than
/// inventing a fallback.
pub fn axis_from_sqrt_area(dim: i64, patch: i64, sqrt_area: f64) -> Vec<f64> {
    let ratio = (dim as f64) / sqrt_area;
    let left = (1.0 - ratio) * 1.0 / 2.0;
    let right = left + ratio * 1.0;
    let mut grid = linspace_no_endpoint(left, right, dim / patch);
    for value in grid.iter_mut() {
        *value *= INTERP;
    }
    grid
}

/// numpy's float64 pairwise summation kernel.
///
/// Ported from `minimax_h3_packing.cpp:59-79`, which mirrors
/// `numpy/core/src/umath/loops_utils.h` `pairwise_sum_@TYPE@`:
///
/// ```cpp
/// double NumpyPairwiseSum(const double* data, int64_t n) {
///   if (n < 8) {
///     double res = 0.0;
///     for (int64_t i = 0; i < n; ++i) res += data[i];
///     return res;
///   }
///   if (n <= 128) {
///     double r[8];
///     for (int i = 0; i < 8; ++i) r[i] = data[i];
///     const int64_t body = n - (n % 8);
///     for (int64_t i = 8; i < body; i += 8) {
///       for (int j = 0; j < 8; ++j) r[j] += data[i + j];
///     }
///     double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
///     for (int64_t i = body; i < n; ++i) res += data[i];
///     return res;
///   }
///   int64_t n2 = n / 2;
///   n2 -= n2 % 8;
///   return NumpyPairwiseSum(data, n2) + NumpyPairwiseSum(data + n2, n - n2);
/// }
/// ```
///
/// The recursion halves the *prefix* at `n2` and keeps `n - n2` on the right
/// (`data + n2`), and `n2` is truncated down to a multiple of 8 first. The
/// 8-lane `r` accumulators are a separate sequential chain per lane, then folded
/// in the exact parenthesisation quoted above. None of that may be re-associated.
///
/// # Edge cases
///
/// `n == 0` returns `0.0` (the reference takes the `n < 8` branch and the loop
/// body does not run), and `n == 1` returns `data[0]`. The recursion only runs
/// for `n > 128`, so `n2 >= 64` and the split is never empty.
pub fn pairwise_sum(values: &[f64]) -> f64 {
    pairwise_sum_slice(values)
}

/// Recursive worker for [`pairwise_sum`]; `data` is the current sub-slice
/// (the C++ `data` pointer after the `data + n2` offsets).
fn pairwise_sum_slice(data: &[f64]) -> f64 {
    let n = data.len();
    if n < 8 {
        let mut res = 0.0;
        let mut i = 0;
        while i < n {
            res += data[i];
            i += 1;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [0.0_f64; 8];
        let mut i = 0;
        while i < 8 {
            r[i] = data[i];
            i += 1;
        }
        let body = n - (n % 8);
        let mut i = 8;
        while i < body {
            let mut j = 0;
            while j < 8 {
                r[j] += data[i + j];
                j += 1;
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        let mut i = body;
        while i < n {
            res += data[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum_slice(&data[..n2]) + pairwise_sum_slice(&data[n2..])
}

/// `_temporal_position_span` (`packed_sequence.py:101-113`): numpy PAIRWISE sum.
///
/// Ported from `minimax_h3_packing.cpp:82-90`:
///
/// ```cpp
/// double TemporalPositionSpan(int64_t temporal_length) {
///   std::vector<double> spans(static_cast<size_t>(temporal_length), kFrameRescale);
///   for (int64_t token_index = 0; token_index < kTGroup; ++token_index) {
///     for (int64_t i = token_index; i < temporal_length; i += kTGroup) {
///       spans[static_cast<size_t>(i)] *= kFramePerToken[token_index];
///     }
///   }
///   return NumpyPairwiseSum(spans.data(), temporal_length);
/// }
/// ```
///
/// This is the only pairwise consumer in the engine: the fl2va LAST-frame
/// keyframe anchor (`minimax_h3_packing.cpp:344-345`). It must not be replaced
/// by a sequential sum -- that is exactly the mutation the L1 negative case
/// catches (documented `exact max_abs=1.421e-14` at `latent_t = 16`).
///
/// # Edge cases
///
/// `temporal_length == 0` returns `0.0` (empty array through the `n < 8`
/// branch), and `1` returns `FRAME_RESCALE * FRAME_PER_TOKEN[0]` once. A
/// negative length is unreachable in the reference (`static_cast<size_t>` would
/// wrap to a huge allocation, i.e. it aborts); this port rejects it explicitly.
pub fn temporal_position_span(temporal_length: i64) -> f64 {
    assert!(
        temporal_length >= 0,
        "minimax_h3: span length must be non-negative"
    );
    let n = temporal_length as usize;
    let mut spans = vec![FRAME_RESCALE; n];
    let mut token_index = 0;
    while token_index < T_GROUP {
        let mut i = token_index;
        while i < n {
            spans[i] *= FRAME_PER_TOKEN[token_index];
            i += T_GROUP;
        }
        token_index += 1;
    }
    pairwise_sum(&spans)
}

/// `_video_t_span` (`packed_sequence.py:274-277`): Python sequential `sum()`.
///
/// Ported from `minimax_h3_packing.cpp:93-97`:
///
/// ```cpp
/// double VideoTSpan(int64_t n) {
///   double total = 0.0;
///   for (int64_t k = 0; k < n; ++k) total += kFrameRescale * kFramePerToken[k % kTGroup];
///   return total;
/// }
/// ```
///
/// This is deliberately a SEPARATE implementation from
/// [`temporal_position_span`]: it accumulates left to right, one term at a time,
/// and the two disagree from `n = 16` on. It drives the ref2va
/// `t_cursor += max(ref_audio_t, VideoTSpan(latent_t))` cursor
/// (`minimax_h3_packing.cpp:537`).
///
/// # Edge cases
///
/// `n <= 0` returns `0.0` (the reference's loop body never runs for `n == 0`
/// and, for negative `n`, the `k < n` test fails immediately).
pub fn video_t_span(n: i64) -> f64 {
    let mut total = 0.0;
    let mut k: i64 = 0;
    while k < n {
        total += FRAME_RESCALE * FRAME_PER_TOKEN[(k % T_GROUP as i64) as usize];
        k += 1;
    }
    total
}

/// `_video_t_grid` (`packed_sequence.py:266-271`): `origin + [0, cumsum(spans[:-1])]`.
///
/// Ported from `minimax_h3_packing.cpp:100-108`:
///
/// ```cpp
/// std::vector<double> VideoTGrid(int64_t n, double origin) {
///   std::vector<double> grid(static_cast<size_t>(n));
///   double running = 0.0;
///   for (int64_t k = 0; k < n; ++k) {
///     grid[static_cast<size_t>(k)] = origin + running;
///     running += kFrameRescale * kFramePerToken[k % kTGroup];
///   }
///   return grid;
/// }
/// ```
///
/// The `running` accumulator is sequential and each entry is `origin + running`
/// with the running value from BEFORE the current step; the sum is never
/// re-derived from scratch, so this is not bit-equal to `origin +
/// video_t_span(k)`.
///
/// # Edge cases
///
/// `n == 0` returns an empty grid. A negative `n` is unreachable in the
/// reference (`static_cast<size_t>` would wrap); this port rejects it.
pub fn video_t_grid(n: i64, origin: f64) -> Vec<f64> {
    assert!(
        n >= 0,
        "minimax_h3: video_t_grid length must be non-negative"
    );
    let mut grid = vec![0.0_f64; n as usize];
    let mut running = 0.0;
    let mut k: i64 = 0;
    while k < n {
        grid[k as usize] = origin + running;
        running += FRAME_RESCALE * FRAME_PER_TOKEN[(k % T_GROUP as i64) as usize];
        k += 1;
    }
    grid
}

/// `FrameGrid` (`minimax_h3_packing.cpp:111-121`): `meshgrid(h_grid, w_grid, "ij")`
/// flattened to `[h, w]` pairs.
///
/// Ported from `minimax_h3_packing.cpp:111-121`:
///
/// ```cpp
/// std::vector<double> FrameGrid(const std::vector<double>& h_grid, const std::vector<double>& w_grid) {
///   std::vector<double> frame(h_grid.size() * w_grid.size() * 2);
///   size_t k = 0;
///   for (double h : h_grid) {
///     for (double w : w_grid) {
///       frame[k++] = h;
///       frame[k++] = w;
///     }
///   }
///   return frame;
/// }
/// ```
///
/// The `"ij"` indexing means `h` is the outer loop and `w` the inner one, with
/// no broadcasting arithmetic (the reference emits no `IndexError` guard because
/// both grids are non-empty for every reachable latent size). The output length
/// is `h_grid.len() * w_grid.len() * 2`; each element is copied verbatim.
///
/// # Edge cases
///
/// Either grid empty yields an empty vector, exactly as the reference's zero
/// sized allocation does.
pub fn frame_grid(h_grid: &[f64], w_grid: &[f64]) -> Vec<f64> {
    let mut frame = Vec::with_capacity(h_grid.len() * w_grid.len() * 2);
    for &h in h_grid {
        for &w in w_grid {
            frame.push(h);
            frame.push(w);
        }
    }
    frame
}

/// `AlignUp` (`minimax_h3_packing.cpp:127`; `h3_ref_pack.py:137-138 (align_up)`).
///
/// Ported verbatim:
///
/// ```cpp
/// int64_t AlignUp(int64_t used) { return ((used + kSeqAlign - 1) / kSeqAlign) * kSeqAlign; }
/// ```
///
/// # Edge cases
///
/// The reference has exactly one alignment, the compile-time constant
/// `kSeqAlign = 64`, and exactly two call sites (`minimax_h3_packing.cpp:288`
/// and `:425`), both `AlignUp(used)` with `used >= 0`. There is therefore no
/// code path with a zero or non-power-of-two alignment to mirror: this port
/// keeps the reference's fixed `64` instead of inventing a generic
/// `align_up(used, align)` that the builders would not call. `align_up(0) == 0`
/// and `align_up(1) == 64`; integer division truncates toward zero, so negative
/// `used` values inside `(-64, 0]` also return 0, exactly as the C++ does.
pub fn align_up(used: i64) -> i64 {
    ((used + SEQ_ALIGN - 1) / SEQ_ALIGN) * SEQ_ALIGN
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bit pattern of an f64 literal, so the assertions are exact and the
    /// expected values are visibly the oracle's, not a rounded re-typing.
    fn bits(value: f64) -> u64 {
        value.to_bits()
    }

    #[test]
    fn linspace_matches_the_oracle_step_order() {
        // scripts/mxh3/h3_ref_pack.py:60-65 (linspace_no_endpoint), num=4 from 0.5 to 1.5.
        let out = linspace_no_endpoint(0.5, 1.5, 4);
        assert_eq!(
            out.iter().map(|v| bits(*v)).collect::<Vec<_>>(),
            vec![
                0x3fe0_0000_0000_0000, // 0.5
                0x3fe8_0000_0000_0000, // 0.75
                0x3ff0_0000_0000_0000, // 1.0
                0x3ff4_0000_0000_0000, // 1.25
            ]
        );
        // num == 1 is the endpoint-exclusive degenerate: [start].
        let single = linspace_no_endpoint(-0.1, 0.9, 1);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0], -0.1);
    }

    #[test]
    fn linspace_rejects_non_positive_num_like_the_reference() {
        assert!(std::panic::catch_unwind(|| linspace_no_endpoint(0.0, 1.0, 0)).is_err());
        assert!(std::panic::catch_unwind(|| linspace_no_endpoint(0.0, 1.0, -1)).is_err());
    }

    #[test]
    fn linspace_step_order_is_load_bearing_at_num_seven() {
        // The fixture's (-0.1, 0.9, 7) case is the one input in the set where the
        // reference's `i * (delta / num) + start` and the algebraically equal
        // `(i * delta) / num + start` differ (by 1 ulp). Pinning this proves the
        // fixture is not blind to a step-order rewrite.
        let oracle = linspace_no_endpoint(-0.1, 0.9, 7);
        let delta = 0.9 - (-0.1);
        let reassociated: Vec<f64> = (0..7).map(|i| (i as f64 * delta) / 7.0 - 0.1).collect();
        assert_ne!(
            oracle.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            reassociated.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn axis_grids_match_the_fl2va_shape() {
        // The l1.packed_sequence.fl2va geometry: latent_h=4, latent_w=6, so
        // sqrt_area = sqrt(24) and the two axis grids are 2 entries each.
        // Values from scripts/mxh3/h3_ref_pack.py:68-74 (axis_from_sqrt_area).
        let sqrt_area = 24.0_f64.sqrt();
        let h = axis_from_sqrt_area(4, PATCH_H, sqrt_area);
        let w = axis_from_sqrt_area(6, PATCH_W, sqrt_area);
        assert_eq!(h.len(), 2);
        assert_eq!(w.len(), 3);
        assert_eq!(
            h.iter().map(|v| bits(*v)).collect::<Vec<_>>(),
            vec![0x4007_7d0a_3fcf_4f04, 0x4030_0000_0000_0000]
        );
        assert_eq!(
            w.iter().map(|v| bits(*v)).collect::<Vec<_>>(),
            vec![
                0xc00c_c470_a049_0978,
                0x4022_efa1_47f9_e9e2,
                0x4036_882f_5c03_0b11,
            ]
        );
    }

    #[test]
    fn axis_scales_by_interp_last() {
        // dim == patch -> grid has a single entry; INTERP is applied after the
        // linspace, so the value is exactly interp * middle.
        let grid = axis_from_sqrt_area(2, 2, 2.0);
        assert_eq!(grid.len(), 1);
        // ratio = 1 -> left = 0, right = 1, linspace(0,1,1) = [0], so 0 * 32 = 0.
        assert_eq!(bits(grid[0]), 0x0000_0000_0000_0000);
    }

    #[test]
    fn pairwise_sum_small_and_large_branches() {
        assert_eq!(pairwise_sum(&[]), 0.0);
        assert_eq!(pairwise_sum(&[1.5]), 1.5);
        // n < 8: plain left-to-right sum.
        let seven = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
        assert_eq!(bits(pairwise_sum(&seven)), 0x402c_0000_0000_0000); // 14.0
                                                                       // n == 8: the 8-way folded parenthesisation.
        let eight = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
        assert_eq!(bits(pairwise_sum(&eight)), 0x4032_0000_0000_0000); // 18.0
                                                                       // n = 129 takes the halving branch (n2 = 64).
        let long = (0..129)
            .map(|i| (i % 11) as f64 * 0.05 + 0.0125)
            .collect::<Vec<f64>>();
        assert_eq!(bits(pairwise_sum(&long)), 0x4040_a199_9999_999a); // oracle value
    }

    #[test]
    fn temporal_span_and_video_span_diverge_from_sixteen() {
        // The load-bearing separation (minimax_h3_packing.cpp:9-14). Below 16 the
        // two strategies agree bit-for-bit; at 16 they must not.
        for n in [0_i64, 1, 2, 15] {
            assert_eq!(
                bits(temporal_position_span(n)),
                bits(video_t_span(n)),
                "n={n}"
            );
        }
        let pairwise = temporal_position_span(16);
        let sequential = video_t_span(16);
        assert_ne!(bits(pairwise), bits(sequential));
        assert_eq!(bits(pairwise), 0x4055_aaaa_aaaa_aaab);
        assert_eq!(bits(sequential), 0x4055_aaaa_aaaa_aaac);
        // Rechecking the divergence with a length where the ulp is visible.
        let pairwise24 = temporal_position_span(24);
        let sequential24 = video_t_span(24);
        assert_ne!(bits(pairwise24), bits(sequential24));
        assert_eq!(bits(pairwise24), 0x4060_e000_0000_0000);
        assert_eq!(bits(sequential24), 0x4060_e000_0000_0001);
    }

    #[test]
    fn video_t_grid_matches_the_oracle_at_the_fl2va_origin() {
        // l1.packed_sequence.fl2va_last_keyframe: latent_t=16, origin=text_len=7.
        let grid = video_t_grid(16, 7.0);
        assert_eq!(grid.len(), 16);
        assert_eq!(bits(grid[0]), 0x401c_0000_0000_0000); // 7.0
        assert_eq!(bits(grid[1]), 0x4021_5555_5555_5555); // 7 + 5/3
        assert_eq!(bits(grid[15]), 0x4057_0000_0000_0001);
        assert!(video_t_grid(0, 1.0).is_empty());
    }

    #[test]
    fn frame_grid_is_meshgrid_ij_flattened() {
        let h = [0.0, 1.0];
        let w = [0.0, 1.0, 2.0];
        assert_eq!(
            frame_grid(&h, &w),
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 1.0, 2.0]
        );
        assert!(frame_grid(&[], &w).is_empty());
        assert!(frame_grid(&h, &[]).is_empty());
    }

    #[test]
    fn align_up_rounds_to_the_64_token_document_grid() {
        assert_eq!(align_up(0), 0);
        assert_eq!(align_up(1), 64);
        assert_eq!(align_up(63), 64);
        assert_eq!(align_up(64), 64);
        assert_eq!(align_up(65), 128);
        assert_eq!(align_up(192), 192);
        assert_eq!(align_up(256), 256);
    }
}
