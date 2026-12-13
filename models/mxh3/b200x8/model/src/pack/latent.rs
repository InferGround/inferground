//! Latent packing primitives: video patchify/unpatchify and audio pack/unpack.
//!
//! # What this is
//!
//! Slice P4.2-c1 of the H3 Phase 4 construction plan. These four functions are
//! pure data movement between the layout the VAE decoders emit (`[B,C,T,H,W]`
//! video, `[C,D,T]` audio) and the row layout the DiT consumes. They are ported
//! from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp:137-257`, with the Python
//! host twin `scripts/mxh3/h3_ref_pack.py:144-157 (patchify_video_latent)`,
//! `:160-171 (unpatchify_video_tokens)`, `:174-177 (pack_audio_latent)`,
//! `:180-187 (unpack_audio_tokens)` as the executable
//! cross-check.
//!
//! # The load-bearing part is the INDEX ORDER
//!
//! [`patchify_video_latent`] is `einsum("nctrhpwq->nthwcrpq")`: the row index
//! runs `(c, pt, ph, pw)`-major inside a `(t, h, w)`-major row, and the patch
//! offsets are added to the *full* axes (`ti*pt + r`, `hi*ph + p`, `wi*pw + q`).
//! A transpose-based port is value-identical; a port that reorders `c` with the
//! patch offsets, or that indexes the full grid as
//! `(ti, r, hi, p, wi, q)` instead of `(ti, r)` on the t axis first, silently
//! permutes every row. `l1.patchify.video_latent` and `l1.pack.audio_latent`
//! pin the row bytes, and the emitter's negative mutations exercise both.

/// `minimax_h3_patchify_video_latent` (`minimax_h3_packing.cpp:137-175`;
/// `h3_ref_pack.py:144-157 (patchify_video_latent)`).
///
/// `einsum("nctrhpwq->nthwcrpq")` over `[B,C,t,pt,h,ph,w,pw]`, emitted as
/// `batch * t * h * w` contiguous rows of width `channels * pt * ph * pw`.
///
/// Panics on non-positive patch sizes, on latent dims not divisible by the
/// patch, and on a `latent.len()` that disagrees with `[B,C,T,H,W]` -- the same
/// `VT_CHECK`s the reference performs.
pub fn patchify_video_latent(
    latent: &[f32],
    batch: i64,
    channels: i64,
    full_t: i64,
    full_h: i64,
    full_w: i64,
    patch: (i64, i64, i64),
) -> Vec<f32> {
    let (patch_t, patch_h, patch_w) = patch;
    assert!(
        patch_t > 0 && patch_h > 0 && patch_w > 0,
        "minimax_h3 patchify: patch_size must be positive"
    );
    assert!(
        full_t % patch_t == 0 && full_h % patch_h == 0 && full_w % patch_w == 0,
        "minimax_h3 patchify: latent dims must be divisible by patch_size"
    );
    let expected = batch * channels * full_t * full_h * full_w;
    assert!(
        latent.len() as i64 == expected,
        "minimax_h3 patchify: latent size does not match [B,C,T,H,W]"
    );
    let t = full_t / patch_t;
    let h = full_h / patch_h;
    let w = full_w / patch_w;
    let row_width = channels * patch_t * patch_h * patch_w;
    let mut rows = vec![0.0f32; (batch * t * h * w * row_width) as usize];
    for n in 0..batch {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let row = ((n * t + ti) * h + hi) * w + wi;
                    let mut k: i64 = 0;
                    for c in 0..channels {
                        for r in 0..patch_t {
                            for p in 0..patch_h {
                                for q in 0..patch_w {
                                    let src = (((n * channels + c) * full_t + ti * patch_t + r)
                                        * full_h
                                        + hi * patch_h
                                        + p)
                                        * full_w
                                        + wi * patch_w
                                        + q;
                                    rows[(row * row_width + k) as usize] = latent[src as usize];
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    rows
}

/// `minimax_h3_unpatchify_video_tokens` (`minimax_h3_packing.cpp:178-215`;
/// `h3_ref_pack.py:160-171 (unpatchify_video_tokens)`).
///
/// The exact inverse of [`patchify_video_latent`]: `batch` is inferred from
/// `rows.len()`, `full_t/full_h/full_w` are `t/h/w * patch`.
pub fn unpatchify_video_tokens(
    rows: &[f32],
    t: i64,
    h: i64,
    w: i64,
    channels: i64,
    patch: (i64, i64, i64),
) -> Vec<f32> {
    let (patch_t, patch_h, patch_w) = patch;
    let row_width = channels * patch_t * patch_h * patch_w;
    let rows_per_sample = t * h * w;
    assert!(
        row_width > 0 && rows_per_sample > 0,
        "minimax_h3 unpatchify: degenerate shape"
    );
    assert!(
        (rows.len() as i64) % (rows_per_sample * row_width) == 0,
        "minimax_h3 unpatchify: rows not divisible by t*h*w"
    );
    let batch = rows.len() as i64 / (rows_per_sample * row_width);
    let full_t = t * patch_t;
    let full_h = h * patch_h;
    let full_w = w * patch_w;
    let mut latent = vec![0.0f32; (batch * channels * full_t * full_h * full_w) as usize];
    for n in 0..batch {
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let row = ((n * t + ti) * h + hi) * w + wi;
                    let mut k: i64 = 0;
                    for c in 0..channels {
                        for r in 0..patch_t {
                            for p in 0..patch_h {
                                for q in 0..patch_w {
                                    let dst = (((n * channels + c) * full_t + ti * patch_t + r)
                                        * full_h
                                        + hi * patch_h
                                        + p)
                                        * full_w
                                        + wi * patch_w
                                        + q;
                                    latent[dst as usize] = rows[(row * row_width + k) as usize];
                                    k += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    latent
}

/// `minimax_h3_pack_audio_latent` (`minimax_h3_packing.cpp:218-232`;
/// `h3_ref_pack.py:174-177 (pack_audio_latent)`).
///
/// `permute(0,2,1).reshape` over `[audio_channel, latent_dim, steps]`: row
/// `(c, s)` carries the `latent_dim` samples `latent[c, :, s]`.
pub fn pack_audio_latent(
    latent: &[f32],
    audio_channel: i64,
    latent_dim: i64,
    steps: i64,
) -> Vec<f32> {
    assert!(
        latent.len() as i64 == audio_channel * latent_dim * steps,
        "minimax_h3 audio pack: latent size does not match [C,D,T]"
    );
    let mut rows = vec![0.0f32; (audio_channel * steps * latent_dim) as usize];
    for c in 0..audio_channel {
        for s in 0..steps {
            for d in 0..latent_dim {
                rows[((c * steps + s) * latent_dim + d) as usize] =
                    latent[((c * latent_dim + d) * steps + s) as usize];
            }
        }
    }
    rows
}

/// `minimax_h3_unpack_audio_tokens` (`minimax_h3_packing.cpp:235-253`;
/// `h3_ref_pack.py:180-187 (unpack_audio_tokens)`).
pub fn unpack_audio_tokens(
    rows: &[f32],
    audio_t: i64,
    audio_channel: i64,
    latent_dim: i64,
) -> Vec<f32> {
    assert!(
        audio_t > 0 && audio_channel > 0,
        "minimax_h3 audio unpack: dims must be positive"
    );
    assert!(
        audio_t % audio_channel == 0,
        "minimax_h3 audio unpack: audio_t must be divisible by audio_channel"
    );
    assert!(
        rows.len() as i64 == audio_t * latent_dim,
        "minimax_h3 audio unpack: rows size does not match [audio_t, D]"
    );
    let steps = audio_t / audio_channel;
    let mut latent = vec![0.0f32; (audio_channel * latent_dim * steps) as usize];
    for c in 0..audio_channel {
        for s in 0..steps {
            for d in 0..latent_dim {
                latent[((c * latent_dim + d) * steps + s) as usize] =
                    rows[((c * steps + s) * latent_dim + d) as usize];
            }
        }
    }
    latent
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand::h3_rand_f32;

    /// The pinned `l1.patchify.video_latent` geometry: `[1,5,2,4,6]`, patch
    /// `(1,2,2)` -> 12 rows of width 20 (`minimax_h3_goldens.inc:196-201`).
    #[test]
    fn patchify_matches_the_pinned_row_geometry() {
        let shape = (1i64, 5i64, 2i64, 4i64, 6i64);
        let latent = h3_rand_f32("packing.video_latent", 240);
        let rows = patchify_video_latent(
            &latent,
            shape.0,
            shape.1,
            shape.2,
            shape.3,
            shape.4,
            (1, 2, 2),
        );
        assert_eq!(rows.len(), 240);
        let num_rows = 12;
        let row_width = 20;
        assert_eq!(rows.len(), num_rows * row_width);
        // Row 0, k = 0 is the c=0/r=0/p=0/q=0 corner of the first t/h/w cell;
        // k = 1 is q = 1, i.e. full_w stride 1.
        assert_eq!(rows[0], latent[0]);
        assert_eq!(rows[1], latent[1]);
        // k = 2 moves to p = 1, a full_w row down.
        assert_eq!(rows[2], latent[6]);
        // patch_t is 1 here, so after the four (p, q) positions the next k is
        // c = 1 -- a full_t*full_h*full_w block down -- NOT r = 1.
        assert_eq!(rows[4], latent[2 * 4 * 6]);
        assert_eq!(rows[8], latent[2 * 2 * 4 * 6]);
        // Row 1 (wi = 1) starts one patch_w column over.
        assert_eq!(rows[row_width], latent[2]);
    }

    /// The pinned `l1.pack.audio_latent` geometry: `[2,6,4]` -> 8 rows of
    /// width 6 (`minimax_h3_goldens.inc:246-248`).
    #[test]
    fn audio_pack_matches_the_pinned_row_geometry() {
        let latent = h3_rand_f32("packing.audio_latent", 48);
        let rows = pack_audio_latent(&latent, 2, 6, 4);
        assert_eq!(rows.len(), 48);
        assert_eq!(rows.len(), 8 * 6);
        // Row (0,0) is latent[0, :, 0] -- latent_dim entries, stride `steps`.
        for d in 0..6i64 {
            assert_eq!(rows[d as usize], latent[(d * 4) as usize]);
        }
        // Row (0,1) is latent[0, :, 1].
        for d in 0..6i64 {
            assert_eq!(rows[(6 + d) as usize], latent[(d * 4 + 1) as usize]);
        }
        // Row (1,0) is latent[1, :, 0].
        for d in 0..6i64 {
            assert_eq!(rows[(24 + d) as usize], latent[(6 * 4 + d * 4) as usize]);
        }
    }

    /// A row-major reshape that skips the `(0,2,1)` permute is the classic
    /// wrong port; pin that it is NOT what this function does.
    #[test]
    fn audio_pack_is_not_a_plain_reshape() {
        let latent = h3_rand_f32("packing.audio_latent", 48);
        let rows = pack_audio_latent(&latent, 2, 6, 4);
        let mut plain = latent.clone();
        plain.truncate(48);
        assert_ne!(rows, plain);
        assert_eq!(rows[1], latent[4]);
        assert_ne!(rows[1], latent[1]);
    }

    /// Round trips are exact: these are pure index permutations, so f32 values
    /// must survive bit-for-bit.
    #[test]
    fn video_and_audio_round_trips_are_bit_exact() {
        let latent = h3_rand_f32("packing.video_latent", 240);
        let rows = patchify_video_latent(&latent, 1, 5, 2, 4, 6, (1, 2, 2));
        let back = unpatchify_video_tokens(&rows, 2, 2, 3, 5, (1, 2, 2));
        assert_eq!(back, latent);

        let audio = h3_rand_f32("packing.audio_latent", 48);
        let arows = pack_audio_latent(&audio, 2, 6, 4);
        let aback = unpack_audio_tokens(&arows, 8, 2, 6);
        assert_eq!(aback, audio);
    }

    /// A 2-batch video latent: `batch` is a real axis and the second sample's
    /// rows follow the first sample's `t*h*w` rows.
    #[test]
    fn patchify_second_sample_follows_the_first() {
        let latent = h3_rand_f32("packing.video_latent.batch2", 2 * 5 * 2 * 4 * 6);
        let rows = patchify_video_latent(&latent, 2, 5, 2, 4, 6, (1, 2, 2));
        let single = patchify_video_latent(&latent[..240], 1, 5, 2, 4, 6, (1, 2, 2));
        assert_eq!(&rows[..240], &single[..]);
        assert_eq!(rows[240], latent[240]);
    }

    #[test]
    #[should_panic(expected = "patch_size must be positive")]
    fn patchify_rejects_a_zero_patch() {
        let latent = vec![0.0f32; 240];
        let _ = patchify_video_latent(&latent, 1, 5, 2, 4, 6, (0, 2, 2));
    }

    #[test]
    #[should_panic(expected = "must be divisible by patch_size")]
    fn patchify_rejects_an_indivisible_latent() {
        let latent = vec![0.0f32; 240];
        let _ = patchify_video_latent(&latent, 1, 5, 2, 5, 6, (1, 2, 2));
    }

    #[test]
    #[should_panic(expected = "latent size does not match")]
    fn patchify_rejects_a_size_mismatch() {
        let latent = vec![0.0f32; 239];
        let _ = patchify_video_latent(&latent, 1, 5, 2, 4, 6, (1, 2, 2));
    }

    #[test]
    #[should_panic(expected = "latent size does not match [C,D,T]")]
    fn audio_pack_rejects_a_size_mismatch() {
        let latent = vec![0.0f32; 47];
        let _ = pack_audio_latent(&latent, 2, 6, 4);
    }

    #[test]
    #[should_panic(expected = "must be divisible by audio_channel")]
    fn audio_unpack_rejects_a_non_multiple() {
        let rows = vec![0.0f32; 7 * 6];
        let _ = unpack_audio_tokens(&rows, 7, 2, 6);
    }
}
