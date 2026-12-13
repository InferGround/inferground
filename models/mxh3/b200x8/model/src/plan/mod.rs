//! Host-side request planning and reference-video geometry (slice P4.2-c2).
//!
//! Ported from the vendored upstream `scripts/mxh3/upstream/cpp/minimax_h3_planner.cpp`
//! with the Python host twin `scripts/mxh3/h3_ref_planner.py` as the executable
//! cross-check. Only the PURE-MATH half is here: upstream's probe/transcode/decode
//! helpers shell out to ffmpeg and share the MP4 muxing dependency decision
//! (`minimax_h3_planner.cpp:256-258`).
//!
//! # The exactness contract (copied from the baseline, which is explicit about it)
//!
//! * Python's `round()` is banker's rounding (round-half-to-EVEN) while C's is
//!   half-away-from-zero. `align_multiple`, `audio_latent_t` and `nearest_multiple`
//!   all go through Python's, so the difference is load-bearing at exact `.5`
//!   boundaries (`minimax_h3_planner.cpp:23-27`). [`round_half_to_even`] reproduces it.
//! * The rectified-flow sigma schedule is built at FLOAT32: `linspace(1, 0, n)` in
//!   f32, the shift applied to those f32 values, `unique_consecutive` (runs of equal
//!   values, NOT a global unique), and the terminal sigma pinned to exactly 0.
//! * `audio_latent_t` divides by the 40 Hz latent rate AFTER converting frames to
//!   seconds at 24 fps.
//!
//! Every fallible function returns a named `Err` instead of panicking: these are
//! request-derived values, so an invalid request must be reportable, not fatal.

/// Output frame rate is FIXED (`minimax_h3.h:218`).
pub const FPS: i64 = 24;
/// Reference-image rescale target (`minimax_h3.h:220-221`).
pub const REFERENCE_IMAGE_SHORT_EDGE: i64 = 2048;
pub const REFERENCE_IMAGE_MULTIPLE: i64 = 32;
/// Default frame counts when the request names neither duration nor num_frames
/// (`minimax_h3.h:224-225`).
pub const DEFAULT_FRAMES_T2VA: i64 = 209;
pub const DEFAULT_FRAMES_REF2VA: i64 = 124;
/// Reference-video canvas (`minimax_h3.h:253-257`).
pub const REF_VIDEO_SHORT_EDGE: i64 = 768;
pub const REF_VIDEO_MAX_PIXELS: i64 = 768 * 1344;
pub const REF_VIDEO_CANVAS_MULTIPLE: i64 = 32;
pub const QWEN_VIDEO_SAMPLE_FPS: f64 = 2.0;
pub const QWEN_TEMPORAL_PATCH: usize = 2;

/// The resolved request geometry (`minimax_h3.h`, `MiniMaxH3ShapePlan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapePlan {
    pub height: i64,
    pub width: i64,
    pub num_frames: i64,
    pub latent_t: i64,
    pub audio_t: i64,
}

/// Python `round()` semantics: round half to EVEN, not half away from zero.
///
/// `minimax_h3_planner.cpp:28-34`; twin `h3_ref_planner.py:49-57 (round_half_to_even)`.
pub fn round_half_to_even(value: f64) -> f64 {
    let floor_value = value.floor();
    let diff = value - floor_value;
    if diff > 0.5 {
        return floor_value + 1.0;
    }
    if diff < 0.5 {
        return floor_value;
    }
    if floor_value % 2.0 == 0.0 {
        floor_value
    } else {
        floor_value + 1.0
    }
}

/// Snap a frame count up to the next `5 mod 17` boundary (`:47-52`).
pub fn align_frame_count(frame_count: i64) -> i64 {
    if frame_count <= 0 {
        return 1;
    }
    let mut current = frame_count;
    while current % 17 != 5 {
        current += 1;
    }
    current
}

/// Aligned frame count -> video latent T (`:55-58`).
pub fn video_latent_t(frame_count: i64) -> i64 {
    if frame_count <= 5 {
        return 2;
    }
    ((frame_count - 5) / 17) * 5 + 2
}

/// Video latent T -> frame count; rejects a T that is neither 1 nor `5n+2`
/// (`:61-66`) instead of silently rounding.
pub fn frame_count_from_video_latent_t(out_t: i64) -> Result<i64, String> {
    if out_t == 1 {
        return Ok(1);
    }
    if out_t < 2 || (out_t - 2) % 5 != 0 {
        return Err(format!(
            "frame_count_from_video_latent_t: video latent T must be 1 or match 5n+2, got {out_t}"
        ));
    }
    Ok(17 * ((out_t - 2) / 5) + 5)
}

/// Seconds -> the 40 Hz audio latent boundary (`:69-71`; twin `:92-94`).
pub fn audio_latent_t(duration_seconds: f64) -> i64 {
    round_half_to_even(duration_seconds * 40.0) as i64
}

/// `max(multiple, round_half_to_even(value / multiple) * multiple)` (`:74-79`).
pub fn align_multiple(value: f64, multiple: i64) -> Result<i64, String> {
    if multiple <= 0 {
        return Err(format!(
            "align_multiple: multiple must be positive, got {multiple}"
        ));
    }
    let snapped = round_half_to_even(value / multiple as f64) as i64 * multiple;
    Ok(snapped.max(multiple))
}

/// Reference-image canvas: short edge to 2048, then SNAP both axes onto the 32
/// grid. An aspect outside [1:4, 4:1] is rejected, not clamped (`:82-92`).
pub fn reference_image_shape(width: i64, height: i64) -> Result<(i64, i64), String> {
    if width <= 0 || height <= 0 {
        return Err(format!(
            "reference_image_shape: dims must be positive, got {width}x{height}"
        ));
    }
    if width > 4 * height || height > 4 * width {
        return Err(format!(
            "reference_image_shape: aspect ratio must be in [1:4, 4:1], got {width}x{height}"
        ));
    }
    let scale = REFERENCE_IMAGE_SHORT_EDGE as f64 / width.min(height) as f64;
    Ok((
        align_multiple(width as f64 * scale, REFERENCE_IMAGE_MULTIPLE)?,
        align_multiple(height as f64 * scale, REFERENCE_IMAGE_MULTIPLE)?,
    ))
}

/// The rectified-flow time-shifted sigma schedule (`:95-133`; twin `:123-162`).
///
/// f32 linspace endpoint construction, f32 shift, run-collapse, terminal 0.
pub fn time_shift_sigmas(num_steps: usize, shift_scale: f64) -> Result<Vec<f32>, String> {
    if num_steps == 0 {
        return Err("time_shift_sigmas: num_steps must be > 0".to_string());
    }
    if shift_scale <= 0.0 || shift_scale.is_nan() {
        return Err(format!(
            "time_shift_sigmas: shift_scale must be > 0, got {shift_scale}"
        ));
    }

    let mut base = vec![0f32; num_steps];
    if num_steps == 1 {
        base[0] = 1.0;
    } else {
        let step = 1.0f64 / (num_steps - 1) as f64;
        for (i, value) in base.iter_mut().enumerate() {
            *value = (1.0f64 - i as f64 * step) as f32;
        }
        // torch.linspace pins both endpoints exactly.
        base[num_steps - 1] = 0.0;
    }

    let scale = shift_scale as f32;
    let one = 1.0f32;
    let mut shifted = vec![0f32; num_steps];
    for (i, value) in shifted.iter_mut().enumerate() {
        let b = base[i];
        // `(s * b) / (1 + (s - 1) * b)`: the multiply happens before the divide.
        *value = scale * b / (one + (scale - one) * b);
    }

    // torch.unique_consecutive: collapse RUNS of equal values.
    let mut collapsed: Vec<f32> = Vec::with_capacity(num_steps);
    for value in shifted {
        if collapsed.last() != Some(&value) {
            collapsed.push(value);
        }
    }
    // A one-point request stays exactly one point; otherwise the schedule must end
    // at sigma 0 so the terminal Euler step is the identity.
    if num_steps > 1 && collapsed.last().copied().unwrap_or(0.0) > 0.0 {
        collapsed.push(0.0);
    }
    Ok(collapsed)
}

/// `_resolve_shape` (`:265-309`; twin `:168-202`).
///
/// `duration_seconds <= 0.0` means "absent", and a non-positive height/width means
/// "not requested". Canvas axes are TRUNCATED onto the 32 grid, unlike the
/// reference-image path which SNAPS.
pub fn resolve_shape(
    task: &str,
    duration_seconds: f64,
    requested_frames: i64,
    mut height: i64,
    mut width: i64,
    image_width: i64,
    image_height: i64,
) -> Result<ShapePlan, String> {
    let fps = FPS as f64;
    let requested = if duration_seconds > 0.0 {
        round_half_to_even(duration_seconds * fps) as i64
    } else if requested_frames > 1 {
        requested_frames
    } else if task == "ref2va" {
        DEFAULT_FRAMES_REF2VA
    } else {
        DEFAULT_FRAMES_T2VA
    };
    let num_frames = align_frame_count(requested);

    if height <= 0 || width <= 0 {
        if task == "fl2va" && image_width > 0 && image_height > 0 {
            let ratio = image_width as f64 / image_height as f64;
            if ratio >= 1.0 {
                height = 768;
                width = align_multiple(768.0 * ratio, REFERENCE_IMAGE_MULTIPLE)?;
            } else {
                width = 768;
                height = align_multiple(768.0 / ratio, REFERENCE_IMAGE_MULTIPLE)?;
            }
        } else {
            height = 768;
            width = 1344;
        }
    }
    // Truncate (not round) onto the 32 grid.
    height = height / 32 * 32;
    width = width / 32 * 32;
    if height <= 0 || width <= 0 {
        return Err(format!("resolve_shape: invalid canvas {width}x{height}"));
    }
    if width > 4 * height || height > 4 * width {
        return Err(format!(
            "resolve_shape: canvas aspect ratio must be in [1:4, 4:1], got {width}x{height}"
        ));
    }

    Ok(ShapePlan {
        height,
        width,
        num_frames,
        latent_t: video_latent_t(num_frames),
        audio_t: audio_latent_t(num_frames as f64 / fps),
    })
}

/// `_nearest_multiple` (`:325-329`; twin `:208-211`), floored at one multiple.
pub fn nearest_multiple(value: f64, multiple: i64) -> Result<i64, String> {
    if multiple <= 0 {
        return Err(format!(
            "nearest_multiple: multiple must be positive, got {multiple}"
        ));
    }
    let snapped = round_half_to_even(value / multiple as f64) as i64 * multiple;
    Ok(snapped.max(multiple))
}

/// Reference-video canvas: aspect clamp onto a 768 short edge, then a max-pixel
/// rescale, then the snap to the nearest multiple of 32 (`:334-355`).
///
/// The pixel budget is applied BEFORE the snap, so the snapped canvas may exceed
/// it slightly (upstream does not re-check).
pub fn reference_video_shape(width: i64, height: i64) -> Result<(i64, i64), String> {
    if width <= 0 || height <= 0 {
        return Err(format!(
            "reference_video_shape: dims must be positive, got {width}x{height}"
        ));
    }
    let ratio = width as f64 / height as f64;
    if !(0.25..=4.0).contains(&ratio) {
        return Err(format!(
            "reference_video_shape: aspect ratio must be in [1:4, 4:1], got {width}x{height}"
        ));
    }
    let (mut target_w, mut target_h) = if ratio >= 1.0 {
        (
            REF_VIDEO_SHORT_EDGE as f64 * ratio,
            REF_VIDEO_SHORT_EDGE as f64,
        )
    } else {
        (
            REF_VIDEO_SHORT_EDGE as f64,
            REF_VIDEO_SHORT_EDGE as f64 / ratio,
        )
    };
    let area = target_w * target_h;
    if area > REF_VIDEO_MAX_PIXELS as f64 {
        let factor = (REF_VIDEO_MAX_PIXELS as f64 / area).sqrt();
        target_w *= factor;
        target_h *= factor;
    }
    Ok((
        nearest_multiple(target_w, REF_VIDEO_CANVAS_MULTIPLE)?,
        nearest_multiple(target_h, REF_VIDEO_CANVAS_MULTIPLE)?,
    ))
}

/// The reference-video frame schedule (`:360-389`; twin `:238-266`).
///
/// 24 fps resampled to the 2 fps Qwen rate with duplicate indices dropped, then a
/// timestamp average over each temporal patch with the tail repeated. Returns
/// `(indices, block_timestamps)`; timestamps are fp64 and compared bitwise.
pub fn reference_video_frame_schedule(frame_count: i64) -> Result<(Vec<i64>, Vec<f64>), String> {
    if frame_count <= 0 {
        return Err(format!(
            "reference_video_frame_schedule: frame_count must be positive, got {frame_count}"
        ));
    }
    let ratio = FPS as f64 / QWEN_VIDEO_SAMPLE_FPS;
    let mut indices: Vec<i64> = Vec::new();
    let mut cursor = 0.0f64;
    loop {
        let frame_index = round_half_to_even(cursor) as i64;
        if frame_index >= frame_count {
            break;
        }
        if indices.last().is_none_or(|last| frame_index > *last) {
            indices.push(frame_index);
        }
        cursor += ratio;
    }
    if indices.is_empty() {
        return Err("reference_video_frame_schedule: no frames sampled".to_string());
    }

    let mut timestamps: Vec<f64> = (0..indices.len())
        .map(|i| i as f64 / QWEN_VIDEO_SAMPLE_FPS)
        .collect();
    let pad = (QWEN_TEMPORAL_PATCH - timestamps.len() % QWEN_TEMPORAL_PATCH) % QWEN_TEMPORAL_PATCH;
    for _ in 0..pad {
        timestamps.push(*timestamps.last().expect("non-empty"));
    }
    let mut blocks = Vec::with_capacity(timestamps.len() / QWEN_TEMPORAL_PATCH);
    let mut at = 0usize;
    while at < timestamps.len() {
        blocks.push((timestamps[at] + timestamps[at + QWEN_TEMPORAL_PATCH - 1]) / 2.0);
        at += QWEN_TEMPORAL_PATCH;
    }
    Ok((indices, blocks))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Python twin's answers for these inputs are the expected values below
    /// (`h3_ref_planner.py` run on the host, 2026-09-23).
    #[test]
    fn round_half_to_even_is_bankers_rounding() {
        let cases = [
            (0.5, 0.0),
            (1.5, 2.0),
            (2.5, 2.0),
            (-0.5, 0.0),
            (-1.5, -2.0),
            (2.4, 2.0),
            (2.6, 3.0),
        ];
        for (value, want) in cases {
            assert_eq!(round_half_to_even(value), want, "round({value})");
        }
        // Half away from zero would give 1.0 / 3.0 here: the whole point.
        assert_ne!(round_half_to_even(0.5), 1.0);
    }

    #[test]
    fn frame_geometry_matches_the_twin() {
        for (input, want) in [
            (0, 1),
            (1, 5),
            (5, 5),
            (6, 22),
            (17, 22),
            (124, 124),
            (209, 209),
        ] {
            assert_eq!(align_frame_count(input), want, "align({input})");
        }
        for (input, want) in [(1, 2), (5, 2), (6, 2), (22, 7), (209, 62)] {
            assert_eq!(video_latent_t(input), want, "latent_t({input})");
        }
        for (input, want) in [(1, 1), (2, 5), (7, 22), (62, 209)] {
            assert_eq!(frame_count_from_video_latent_t(input).expect("valid"), want);
        }
        let error = frame_count_from_video_latent_t(3).expect_err("3 is neither 1 nor 5n+2");
        assert!(error.contains("must be 1 or match 5n+2"), "{error}");
    }

    #[test]
    fn audio_latent_rate_is_forty_hertz_after_the_fps_conversion() {
        assert_eq!(audio_latent_t(209.0 / 24.0), 348);
        assert_eq!(audio_latent_t(17.0 / 24.0), 28);
        // 0.0125 s * 40 = 0.5 -> banker's rounding keeps it at 0.
        assert_eq!(audio_latent_t(0.0125), 0);
        // 0.0375 s * 40 = 1.5 -> banker's rounding goes to 2.
        assert_eq!(audio_latent_t(0.0375), 2);
    }

    #[test]
    fn align_multiple_and_nearest_multiple_snap_and_floor() {
        for (value, want) in [
            (100.0, 96),
            (1.0, 32),
            (48.0, 64),
            (80.0, 64),
            (2080.0, 2080),
        ] {
            assert_eq!(
                align_multiple(value, 32).expect("snap"),
                want,
                "align({value})"
            );
            assert_eq!(
                nearest_multiple(value, 32).expect("snap"),
                want,
                "nearest({value})"
            );
        }
        assert!(align_multiple(1.0, 0).is_err());
        assert!(nearest_multiple(1.0, 0).is_err());
    }

    #[test]
    fn reference_image_canvas_scales_the_short_edge_to_2048() {
        assert_eq!(
            reference_image_shape(1920, 1080).expect("shape"),
            (3648, 2048)
        );
        assert_eq!(
            reference_image_shape(1024, 4096).expect("shape"),
            (2048, 8192)
        );
        let error = reference_image_shape(100, 800).expect_err("aspect 1:8");
        assert!(error.contains("[1:4, 4:1]"), "{error}");
        assert!(reference_image_shape(0, 100).is_err());
    }

    #[test]
    fn reference_video_canvas_clamps_then_applies_the_pixel_budget() {
        assert_eq!(
            reference_video_shape(1920, 1080).expect("shape"),
            (1344, 768)
        );
        assert_eq!(
            reference_video_shape(1024, 4096).expect("shape"),
            (512, 2016)
        );
        assert_eq!(reference_video_shape(768, 768).expect("shape"), (768, 768));
        let error = reference_video_shape(100, 800).expect_err("aspect 1:8");
        assert!(error.contains("[1:4, 4:1]"), "{error}");
    }

    #[test]
    fn reference_video_frame_schedule_resamples_and_averages_patches() {
        let (indices, blocks) = reference_video_frame_schedule(17).expect("schedule");
        assert_eq!(indices, vec![0, 12]);
        assert_eq!(blocks, vec![0.25]);
        let (indices, blocks) = reference_video_frame_schedule(1).expect("schedule");
        assert_eq!(indices, vec![0]);
        assert_eq!(blocks, vec![0.0]);
        let (indices, blocks) = reference_video_frame_schedule(209).expect("schedule");
        assert_eq!(indices.len(), 18);
        assert_eq!(blocks.len(), 9);
        assert_eq!(&indices[..5], &[0, 12, 24, 36, 48]);
        // 18 timestamps (0, 0.5, ... 8.5) pair up with no padding, so the final
        // block is (8.0 + 8.5) / 2. A tail REPEAT would only appear for an odd
        // timestamp count.
        assert_eq!(blocks[8], 8.25);
        assert!(reference_video_frame_schedule(0).is_err());
    }

    #[test]
    fn sigma_schedule_is_f32_and_ends_at_exactly_zero() {
        let sigmas = time_shift_sigmas(4, 12.0).expect("schedule");
        assert_eq!(sigmas.len(), 4);
        assert_eq!(sigmas[0], 1.0f32);
        assert_eq!(sigmas[3], 0.0f32);
        // Bit patterns taken from the twin's f32 array (numpy view(uint32)).
        assert_eq!(sigmas[1].to_bits(), 0x3f75_c28e);
        assert_eq!(sigmas[2].to_bits(), 0x3f5b_6db6);
        // A one-point request stays exactly one point (no terminal 0 appended).
        assert_eq!(time_shift_sigmas(1, 12.0).expect("schedule"), vec![1.0f32]);
        let long = time_shift_sigmas(50, 12.0).expect("schedule");
        assert_eq!(long.len(), 50);
        assert_eq!(long[0], 1.0);
        assert_eq!(long[1].to_bits(), 0x3f7f_8e6b);
        assert_eq!(*long.last().expect("last"), 0.0);
        assert!(time_shift_sigmas(0, 12.0).is_err());
        assert!(time_shift_sigmas(4, 0.0).is_err());
    }

    #[test]
    fn resolve_shape_defaults_canvas_and_latent_lengths() {
        let plan = resolve_shape("t2va", -1.0, 1, 0, 0, 0, 0).expect("plan");
        assert_eq!(
            plan,
            ShapePlan {
                height: 768,
                width: 1344,
                num_frames: 209,
                latent_t: 62,
                audio_t: 348
            }
        );
        let plan = resolve_shape("ref2va", -1.0, 1, 0, 0, 0, 0).expect("plan");
        assert_eq!(plan.num_frames, 124);
        assert_eq!(plan.latent_t, 37);
        assert_eq!(plan.audio_t, 207);
    }

    #[test]
    fn resolve_shape_inherits_the_keyframe_aspect_for_fl2va() {
        let plan = resolve_shape("fl2va", -1.0, 1, 0, 0, 1920, 1080).expect("plan");
        assert_eq!((plan.height, plan.width), (768, 1376));
        assert_eq!(plan.num_frames, 209);
    }

    #[test]
    fn resolve_shape_truncates_a_requested_canvas_onto_the_32_grid() {
        let plan = resolve_shape("t2va", 8.0, 1, 1000, 2000, 0, 0).expect("plan");
        // 1000 -> 992 and 2000 -> 1984 (TRUNCATE, not snap).
        assert_eq!((plan.height, plan.width), (992, 1984));
        assert_eq!(plan.num_frames, 192);
        assert_eq!(plan.latent_t, 57);
        assert_eq!(plan.audio_t, 320);
        // An aspect outside [1:4, 4:1] is rejected after the truncation.
        assert!(resolve_shape("t2va", 1.0, 1, 100, 2000, 0, 0).is_err());
    }
}
