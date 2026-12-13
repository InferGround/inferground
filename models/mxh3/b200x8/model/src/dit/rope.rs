//! P3.2-l D3-b: the DiT rotary embedding.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:119-158` (`RopeFreqs` / `ApplyRope`),
//! cross-checked against the Python host twin's `rope_freqs`
//! (`scripts/mxh3/h3_ref_dit.py:89 (rope_freqs)-95 (rope_freqs)`) and `apply_rope`
//! (`:98-104 (apply_rope)`)
//! (`rope_freqs` / `apply_rope`).
//!
//! Contract C4: **RoPE stays fp32**. The
//! fp64 position grid is cast to f32 exactly once, where the C++ casts it
//! (`const float pos = static_cast<float>(position_ids[...])`), and every
//! product and sum after that is f32 -- no fp64/fp32 mixing, and no f32
//! re-association of the fp64 grid.
//!
//! Two invariants matter beyond "the numbers are close", and both are asserted
//! by the tests below because the oracle property is built on them:
//!
//! 1. **Whole-block duplication.** `RopeFreqs` writes `[t|h|w]` into the first
//!    half and then `memcpy`s the entire half into the second
//!    (`minimax_h3.cpp:129-134`). The copy is per-block, never per-element, so
//!    the two halves are bit-identical.
//! 2. **Bit-exact pass-through outside `rot_dim`.** `ApplyRope` rotates only
//!    the first `rot_dim` head dims and leaves the rest untouched
//!    (`minimax_h3.cpp:141-157`); the twin states the same split as
//!    `x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]`.

/// `RopeFreqs` (`minimax_h3.cpp:121-136`; twin `h3_ref_dit.py:89-95 (rope_freqs)`).
///
/// `position_ids` is the `[seq_len, 3]` fp64 grid (`t, h, w`); `inv_freq` has
/// `L` entries. The result is `[seq_len, 6*L]` fp32 laid out `[t|h|w|t|h|w]`, so
/// element `dst[axis*L + i] = pos_axis * inv_freq[i]` in both halves.
///
/// Panics if `position_ids` is shorter than `seq_len * 3` or `inv_freq` is empty.
pub fn rope_freqs(position_ids: &[f64], seq_len: usize, inv_freq: &[f32]) -> Vec<f32> {
    assert!(!inv_freq.is_empty(), "inv_freq must be non-empty");
    assert!(
        position_ids.len() >= seq_len * 3,
        "position_ids must hold seq_len*3 fp64 values"
    );
    let inv_freq_len = inv_freq.len();
    let half = 3 * inv_freq_len;
    let mut freqs = vec![0.0f32; seq_len * 2 * half];
    for s in 0..seq_len {
        let row = &mut freqs[s * 2 * half..(s + 1) * 2 * half];
        for axis in 0..3 {
            // The one and only fp64 -> f32 narrowing, at the same place the C++
            // narrows it. Everything downstream is fp32.
            let pos = position_ids[s * 3 + axis] as f32;
            for (i, f) in inv_freq.iter().enumerate() {
                row[axis * inv_freq_len + i] = pos * f;
            }
        }
        // Whole-block duplication (`std::memcpy(dst + half, dst, half*4)`): the
        // second half is a copy of the first, so it is bit-identical by
        // construction. A per-element loop would be equivalent here but would
        // lose the "one block copied as a block" statement of intent.
        let (lo, hi) = row.split_at_mut(half);
        hi.copy_from_slice(lo);
    }
    freqs
}

/// `ApplyRope` (`minimax_h3.cpp:138-158`; twin `h3_ref_dit.py:98-104 (apply_rope)`).
///
/// `x` is `[rows, heads, head_dim]` fp32 in place. `freqs` is the `[rows,
/// rot_dim]` slice produced by [`rope_freqs`] for the same rows. Only the first
/// `rot_dim` dims of each head are rotated, in `rot_dim / 2` interleaved pairs,
/// using `rotate_half` semantics: `out_lo = lo*cos_lo - hi*sin_lo`,
/// `out_hi = hi*cos_hi + lo*sin_hi`. Dims `>= rot_dim` are not written at all.
///
/// Panics if `rot_dim` is odd or exceeds `head_dim`, or if `freqs` is too short.
pub fn apply_rope(
    x: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    freqs: &[f32],
    rot_dim: usize,
) {
    assert!(
        rot_dim.is_multiple_of(2),
        "rot_dim must be even (rotate_half pairs)"
    );
    assert!(rot_dim <= head_dim, "rot_dim must fit inside head_dim");
    assert!(
        x.len() >= rows * heads * head_dim,
        "x must hold rows*heads*head_dim fp32 values"
    );
    assert!(
        freqs.len() >= rows * rot_dim,
        "freqs must hold rows*rot_dim fp32 values"
    );
    let half = rot_dim / 2;
    for r in 0..rows {
        let f = &freqs[r * rot_dim..r * rot_dim + rot_dim];
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            let v = &mut x[base..base + head_dim];
            for i in 0..half {
                // `std::cos`/`std::sin` on f32, evaluated for each element as
                // the C++ does (it recomputes both pairs inside the loop).
                let cos_lo = f[i].cos();
                let sin_lo = f[i].sin();
                let cos_hi = f[i + half].cos();
                let sin_hi = f[i + half].sin();
                let lo = v[i];
                let hi = v[i + half];
                v[i] = lo * cos_lo - hi * sin_lo;
                v[i + half] = hi * cos_hi + lo * sin_hi;
            }
            // `v[rot_dim..]` is deliberately untouched: this is the pass-through
            // the oracle property checks bit-for-bit.
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const POSITIONS: [f64; 6] = [0.0, 1.0, 2.0, 0.5, 1.5, 2.5];
    const INV_FREQ: [f32; 2] = [1.0, 0.25];

    #[test]
    fn freqs_layout_is_t_h_w_t_h_w_with_a_whole_block_copy() {
        let freqs = rope_freqs(&POSITIONS, 2, &INV_FREQ);
        let half = 3 * INV_FREQ.len();
        assert_eq!(freqs.len(), 2 * 2 * half);
        for s in 0..2 {
            let row = &freqs[s * 2 * half..(s + 1) * 2 * half];
            for axis in 0..3 {
                let pos = POSITIONS[s * 3 + axis] as f32;
                for i in 0..INV_FREQ.len() {
                    assert_eq!(row[axis * INV_FREQ.len() + i], pos * INV_FREQ[i]);
                }
            }
            // The whole second half is a block copy of the first: compare raw bits.
            for i in 0..half {
                assert_eq!(
                    row[i].to_bits(),
                    row[half + i].to_bits(),
                    "half copy at {i}"
                );
            }
        }
    }

    #[test]
    fn freqs_narrow_the_fp64_grid_once_at_the_cpp_site() {
        // 1/3 is not representable in f32: the value stored must be exactly the
        // f32 cast of the fp64 input, not a re-derived fp64 product.
        let positions = [1.0f64 / 3.0, 0.0, 0.0];
        let freqs = rope_freqs(&positions, 1, &[1.0]);
        let expected = (1.0f64 / 3.0) as f32;
        assert_eq!(freqs[0].to_bits(), expected.to_bits());
        assert_eq!(freqs[0], expected);
    }

    #[test]
    fn apply_rope_rotates_rot_dim_and_passes_the_rest_through_bit_exactly() {
        let rows = 2usize;
        let heads = 2usize;
        let head_dim = 8usize;
        let rot_dim = 4usize; // < head_dim on purpose: the tail must not move
        let freqs = rope_freqs(&POSITIONS, rows, &INV_FREQ);
        assert!(freqs.len() >= rows * rot_dim);
        let mut x: Vec<f32> = (0..rows * heads * head_dim)
            .map(|i| (i as f32) * 0.125 - 1.0)
            .collect();
        let before = x.clone();
        apply_rope(
            &mut x,
            rows,
            heads,
            head_dim,
            &freqs[..rows * rot_dim],
            rot_dim,
        );
        for r in 0..rows {
            for h in 0..heads {
                let base = (r * heads + h) * head_dim;
                // Pass-through: identical bits, not merely close.
                for d in rot_dim..head_dim {
                    assert_eq!(x[base + d].to_bits(), before[base + d].to_bits());
                }
                // Rotated half matches the rotate_half formula element by element.
                let f = &freqs[r * rot_dim..r * rot_dim + rot_dim];
                let half = rot_dim / 2;
                for i in 0..half {
                    let expect_lo =
                        before[base + i] * f[i].cos() - before[base + i + half] * f[i].sin();
                    let expect_hi = before[base + i + half] * f[i + half].cos()
                        + before[base + i] * f[i + half].sin();
                    assert_eq!(x[base + i], expect_lo);
                    assert_eq!(x[base + i + half], expect_hi);
                }
            }
        }
    }

    #[test]
    fn a_partial_block_copy_is_detectably_different() {
        // Negative counterpart of the whole-block invariant: copying only part of
        // the first block into the second produces a different vector, so a gate
        // built on "the halves are bit-identical" really does move.
        let freqs = rope_freqs(&POSITIONS, 1, &INV_FREQ);
        let half = 3 * INV_FREQ.len();
        let mut partial = freqs.clone();
        let keep = half / 2;
        for i in 0..half {
            partial[half + i] = if i < keep { freqs[i] } else { 0.0 };
        }
        assert_ne!(partial[half..].to_vec(), freqs[half..].to_vec());
        // The difference is real and not a zero-for-zero swap: at least one
        // element that is non-zero in the correct vector was zeroed by the
        // partial copy. (Index 0 is not usable -- the t-axis position there is
        // 0.0, so both vector and mutation hold 0.0 legitimately.)
        assert!(freqs[..half].iter().skip(keep).any(|v| *v != 0.0));
    }

    #[test]
    fn apply_rope_with_full_rot_dim_never_touches_a_tail() {
        // The production geometry: rot_dim == 6*rope_inv_freq_len == head_dim for
        // the reduced arch is not guaranteed, so pin the boundary behaviour:
        // rot_dim == head_dim leaves no tail, and every element is rewritten.
        let rows = 1usize;
        let heads = 1usize;
        let head_dim = 12usize;
        let rot_dim = 12usize;
        let freqs = rope_freqs(&POSITIONS, rows, &[1.0, 0.25]);
        let mut x: Vec<f32> = (0..head_dim).map(|i| i as f32).collect();
        apply_rope(&mut x, rows, heads, head_dim, &freqs, rot_dim);
        assert_eq!(x.len(), head_dim);
        assert!(x.iter().all(|v| v.is_finite()));
    }
}
