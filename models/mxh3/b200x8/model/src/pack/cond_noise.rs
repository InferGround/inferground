//! Condition-noise augmentation for the visual and reference-audio conditions.
//!
//! # What this is
//!
//! Slice P4.2-c1 of the H3 Phase 4 construction plan. Ported from the vendored
//! C++ reference `scripts/mxh3/upstream/cpp/minimax_h3_packing.cpp:652-715`,
//! with the Python host twin `scripts/mxh3/h3_ref_pack.py:537-560 (imgvid_cond_row_count)`,
//! `:563-590 (imgvid_cond_noise_aug_rows)`, `:593-602 (audio_cond_row_count)`,
//! `:605-623 (audio_cond_noise_aug_rows)` as the
//! executable cross-check. The pinned cases are `l1.cond_noise.imgvid` and
//! `l1.cond_noise.audio`.
//!
//! # What is load-bearing
//!
//! fl2va/ref2va pin their keyframe (and reference-audio) rows to a NOISED anchor
//! rather than the clean latent: `out = aug * clean + (1 - aug) * noise`. The
//! mix itself is trivial; what these functions own and validate is the ROW
//! ACCOUNTING around it:
//!
//! * each visual condition contributes `t * (h/2) * (w/2)` rows derived from the
//!   recorded `(t, h, w)` triples -- never an echoed row count;
//! * each audio condition contributes [`AUDIO_COND_CHANNELS`] `* audio_t` rows;
//! * the clean rows and the noise rows must BOTH match that derived count
//!   exactly; a disagreement must panic, never silently mis-slice.
//!
//! NOISE IS AN INPUT. Upstream draws it from a seeded torch CPU generator;
//! reproducing torch's RNG decides WHICH sample you get, not whether the
//! accounting is right, so the pinned case feeds the noise from its golden and
//! the interior prefix slicing is applied before the rows reach this function.
//! `noise_aug == 1.0` is the documented clean identity (an early return, not a
//! multiply by 1.0 that would reformat -0.0 or NaN).

/// Video row width (`kMiniMaxH3VideoRowWidth`; `minimax_h3.h:394-397`).
pub const VIDEO_ROW_WIDTH: i64 = 96;
/// Audio row width (`kMiniMaxH3AudioRowWidth`; `minimax_h3.h:394-397`).
pub const AUDIO_ROW_WIDTH: i64 = 32;
/// Condition-audio channels (`kMiniMaxH3AudioCondChannels`).
pub const AUDIO_COND_CHANNELS: i64 = 2;

/// Shape-derived patchified row count over `(latent_t, h, w)` triples.
///
/// Ported from the accounting half of
/// `minimax_h3_packing.cpp:652-689`; twin `h3_ref_pack.py:537-560 (imgvid_cond_row_count)`.
///
/// Validates the same contract [`imgvid_cond_noise_aug_rows`] relies on:
/// positive dims, spatial dims divisible by 2, and `latent_t` no longer than the
/// noise draw length `target_latent_t + imgvid_cond_num_frames`.
pub fn imgvid_cond_row_count(
    condition_shapes: &[i64],
    target_latent_t: i64,
    imgvid_cond_num_frames: i64,
) -> i64 {
    assert!(
        !condition_shapes.is_empty() && condition_shapes.len().is_multiple_of(3),
        "minimax_h3 cond noise: condition_shapes must be (t, h, w) triples"
    );
    assert!(
        target_latent_t > 0 && imgvid_cond_num_frames > 0,
        "minimax_h3 cond noise: target_latent_t and imgvid_cond_num_frames must be positive"
    );
    let mut expected_rows: i64 = 0;
    let num_conditions = condition_shapes.len() / 3;
    for c in 0..num_conditions {
        let t = condition_shapes[c * 3];
        let h = condition_shapes[c * 3 + 1];
        let w = condition_shapes[c * 3 + 2];
        assert!(
            t > 0 && h > 0 && w > 0,
            "minimax_h3 cond noise: condition shape must be positive"
        );
        assert!(
            h % 2 == 0 && w % 2 == 0,
            "minimax_h3 cond noise: condition spatial dims must be divisible by 2"
        );
        assert!(
            t <= target_latent_t + imgvid_cond_num_frames,
            "minimax_h3 cond noise: condition latent_t exceeds the noise draw length"
        );
        expected_rows += t * (h / 2) * (w / 2);
    }
    expected_rows
}

/// `out = aug * clean + (1 - aug) * noise` over the shape-derived row count.
///
/// Ported from `minimax_h3_packing.cpp:652-689`; twin `h3_ref_pack.py:563-590 (imgvid_cond_noise_aug_rows)`.
pub fn imgvid_cond_noise_aug_rows(
    clean_rows: &[f32],
    condition_shapes: &[i64],
    target_latent_t: i64,
    imgvid_cond_num_frames: i64,
    noise_aug: f64,
    noise_rows: &[f32],
) -> Vec<f32> {
    assert!(
        (0.0..=1.0).contains(&noise_aug),
        "minimax_h3 cond noise: noise_aug must be in [0, 1]"
    );
    if noise_aug == 1.0 {
        return clean_rows.to_vec();
    }
    let expected_rows =
        imgvid_cond_row_count(condition_shapes, target_latent_t, imgvid_cond_num_frames);
    assert!(
        clean_rows.len() as i64 == expected_rows * VIDEO_ROW_WIDTH,
        "minimax_h3 cond noise: clean rows do not match the shape-derived row count"
    );
    assert!(
        noise_rows.len() == clean_rows.len(),
        "minimax_h3 cond noise: noise rows must match the clean rows"
    );
    let t_mix = noise_aug as f32;
    let one = 1.0f32;
    let mut out = vec![0.0f32; clean_rows.len()];
    for i in 0..out.len() {
        out[i] = t_mix * clean_rows[i] + (one - t_mix) * noise_rows[i];
    }
    out
}

/// Shape-derived reference-audio row count: [`AUDIO_COND_CHANNELS`] `* audio_t`
/// per condition.
///
/// Twin `h3_ref_pack.py:593-602 (audio_cond_row_count)`; accounting half of
/// `minimax_h3_packing.cpp:691-715`.
pub fn audio_cond_row_count(condition_audio_t: &[i64]) -> i64 {
    assert!(
        !condition_audio_t.is_empty(),
        "minimax_h3 cond noise: condition_audio_t must not be empty"
    );
    let mut expected_rows: i64 = 0;
    for audio_t in condition_audio_t {
        assert!(
            *audio_t > 0,
            "minimax_h3 cond noise: condition audio length must be positive"
        );
        expected_rows += AUDIO_COND_CHANNELS * *audio_t;
    }
    expected_rows
}

/// Same mix, same "the derived row count must match" contract, with
/// [`AUDIO_COND_CHANNELS`] `* audio_t` rows per condition.
///
/// Ported from `minimax_h3_packing.cpp:691-715`; twin `h3_ref_pack.py:605-623 (audio_cond_noise_aug_rows)`.
pub fn audio_cond_noise_aug_rows(
    clean_rows: &[f32],
    condition_audio_t: &[i64],
    noise_aug: f64,
    noise_rows: &[f32],
) -> Vec<f32> {
    assert!(
        (0.0..=1.0).contains(&noise_aug),
        "minimax_h3 cond noise: noise_aug must be in [0, 1]"
    );
    if noise_aug == 1.0 {
        return clean_rows.to_vec();
    }
    let expected_rows = audio_cond_row_count(condition_audio_t);
    assert!(
        clean_rows.len() as i64 == expected_rows * AUDIO_ROW_WIDTH,
        "minimax_h3 cond noise: clean audio rows do not match the derived row count"
    );
    assert!(
        noise_rows.len() == clean_rows.len(),
        "minimax_h3 cond noise: noise rows must match the clean rows"
    );
    let t_mix = noise_aug as f32;
    let one = 1.0f32;
    let mut out = vec![0.0f32; clean_rows.len()];
    for i in 0..out.len() {
        out[i] = t_mix * clean_rows[i] + (one - t_mix) * noise_rows[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand::h3_rand_f32;

    /// The pinned `l1.cond_noise.imgvid` inputs: shapes `[1,4,6, 2,4,6]`,
    /// `target_latent_t = 3`, `imgvid_cond_num_frames = 1`, `noise_aug = 0.999`
    /// -> 18 rows (`minimax_h3_goldens.inc:8005-8020`).
    const PINNED_SHAPES: [i64; 6] = [1, 4, 6, 2, 4, 6];

    #[test]
    fn pinned_imgvid_row_count_is_eighteen() {
        assert_eq!(imgvid_cond_row_count(&PINNED_SHAPES, 3, 1), 18);
        assert_eq!(18 * VIDEO_ROW_WIDTH, 1728);
        // 1*(4/2)*(6/2) = 6 and 2*(4/2)*(6/2) = 12.
        assert_eq!(imgvid_cond_row_count(&PINNED_SHAPES[..3], 3, 1), 6);
        assert_eq!(imgvid_cond_row_count(&PINNED_SHAPES[3..], 3, 1), 12);
    }

    /// The pinned `l1.cond_noise.audio` input: `audio_t = [2, 3]` -> 10 rows
    /// (`minimax_h3_goldens.inc:8009-8020`).
    #[test]
    fn pinned_audio_row_count_is_ten() {
        assert_eq!(audio_cond_row_count(&[2, 3]), 10);
        assert_eq!(10 * AUDIO_ROW_WIDTH, 320);
        assert_eq!(audio_cond_row_count(&[2]), 4);
        assert_eq!(audio_cond_row_count(&[3]), 6);
    }

    /// The whole point of `noise_aug = 0.999`: the anchor is almost the clean
    /// latent but NOT the clean latent, and swapping the operands moves it.
    #[test]
    fn pinned_mix_is_not_the_identity_and_operand_order_matters() {
        let rows = 18;
        let clean = h3_rand_f32("cond.clean_video", rows * VIDEO_ROW_WIDTH as usize);
        let noise = h3_rand_f32("cond.noise.video", rows * VIDEO_ROW_WIDTH as usize);
        let mixed = imgvid_cond_noise_aug_rows(&clean, &PINNED_SHAPES, 3, 1, 0.999, &noise);
        assert_eq!(mixed.len(), clean.len());
        assert_ne!(mixed, clean);
        // 0.999 as f32 is < 1, so at least one element must differ from clean.
        let mut moved = 0usize;
        for i in 0..mixed.len() {
            let want = 0.999f32 * clean[i] + (1.0f32 - 0.999f32) * noise[i];
            assert_eq!(mixed[i], want);
            if mixed[i] != clean[i] {
                moved += 1;
            }
        }
        assert!(moved > 0, "the pinned mix must move at least one element");
        // Swapping the operands is a different array.
        let swapped = imgvid_cond_noise_aug_rows(&noise, &PINNED_SHAPES, 3, 1, 0.999, &clean);
        assert_ne!(swapped, mixed);
    }

    /// `noise_aug == 1.0` is the exact clean identity (`to_vec`, not a mix
    /// rounded through f32 arithmetic).
    #[test]
    fn noise_aug_one_is_the_exact_clean_identity() {
        let clean = h3_rand_f32("cond.clean_video", 18 * VIDEO_ROW_WIDTH as usize);
        let noise = h3_rand_f32("cond.noise.video", 18 * VIDEO_ROW_WIDTH as usize);
        assert_eq!(
            imgvid_cond_noise_aug_rows(&clean, &PINNED_SHAPES, 3, 1, 1.0, &noise),
            clean
        );
        let clean_audio = h3_rand_f32("cond.clean_audio", 10 * AUDIO_ROW_WIDTH as usize);
        let noise_audio = h3_rand_f32("cond.noise.audio", 10 * AUDIO_ROW_WIDTH as usize);
        assert_eq!(
            audio_cond_noise_aug_rows(&clean_audio, &[2, 3], 1.0, &noise_audio),
            clean_audio
        );
    }

    /// The audio mix uses `2 * audio_t` rows per condition, and the second
    /// condition's rows start at `2 * audio_t[0] * AUDIO_ROW_WIDTH`.
    #[test]
    fn audio_mix_covers_both_conditions() {
        let clean = h3_rand_f32("cond.clean_audio", 10 * AUDIO_ROW_WIDTH as usize);
        let noise = h3_rand_f32("cond.noise.audio", 10 * AUDIO_ROW_WIDTH as usize);
        let mixed = audio_cond_noise_aug_rows(&clean, &[2, 3], 0.999, &noise);
        assert_eq!(mixed.len(), 320);
        let boundary = (2 * 2 * AUDIO_ROW_WIDTH) as usize; // 4 rows of condition 0
        let r = 0.999f32;
        for i in 0..mixed.len() {
            assert_eq!(mixed[i], r * clean[i] + (1.0f32 - r) * noise[i]);
        }
        // Both sides of the condition boundary are mixed (neither is a copy).
        assert!(mixed[boundary - 1] != clean[boundary - 1]);
        assert!(mixed[boundary] != clean[boundary]);
    }

    #[test]
    #[should_panic(expected = "clean rows do not match the shape-derived row count")]
    fn imgvid_rejects_a_short_clean_row_block() {
        let clean = vec![0.0f32; 17 * VIDEO_ROW_WIDTH as usize];
        let noise = vec![0.0f32; 18 * VIDEO_ROW_WIDTH as usize];
        let _ = imgvid_cond_noise_aug_rows(&clean, &PINNED_SHAPES, 3, 1, 0.999, &noise);
    }

    #[test]
    #[should_panic(expected = "noise rows must match the clean rows")]
    fn imgvid_rejects_a_noise_length_mismatch() {
        let clean = vec![0.0f32; 18 * VIDEO_ROW_WIDTH as usize];
        let noise = vec![0.0f32; 18 * VIDEO_ROW_WIDTH as usize - 1];
        let _ = imgvid_cond_noise_aug_rows(&clean, &PINNED_SHAPES, 3, 1, 0.999, &noise);
    }

    #[test]
    #[should_panic(expected = "condition spatial dims must be divisible by 2")]
    fn row_count_rejects_an_odd_spatial_dim() {
        let _ = imgvid_cond_row_count(&[1, 3, 6], 3, 1);
    }

    #[test]
    #[should_panic(expected = "exceeds the noise draw length")]
    fn row_count_rejects_an_overlong_condition() {
        let _ = imgvid_cond_row_count(&[9, 4, 6], 3, 1);
    }

    #[test]
    #[should_panic(expected = "(t, h, w) triples")]
    fn row_count_rejects_a_non_triple_table() {
        let _ = imgvid_cond_row_count(&[1, 4], 3, 1);
    }

    #[test]
    #[should_panic(expected = "clean audio rows do not match the derived row count")]
    fn audio_rejects_a_short_clean_row_block() {
        let clean = vec![0.0f32; 9 * AUDIO_ROW_WIDTH as usize];
        let noise = vec![0.0f32; 10 * AUDIO_ROW_WIDTH as usize];
        let _ = audio_cond_noise_aug_rows(&clean, &[2, 3], 0.999, &noise);
    }

    #[test]
    #[should_panic(expected = "noise_aug must be in [0, 1]")]
    fn mix_rejects_an_out_of_range_aug() {
        let clean = vec![0.0f32; 18 * VIDEO_ROW_WIDTH as usize];
        let _ = imgvid_cond_noise_aug_rows(&clean, &PINNED_SHAPES, 3, 1, 1.5, &clean);
    }
}
