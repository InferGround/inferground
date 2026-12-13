//! The rectified-flow denoise loop (slice P4.2-c3).
//!
//! Ported from `MiniMaxH3DenoiseLoop` (`scripts/mxh3/upstream/cpp/minimax_h3.cpp:792-1130`)
//! with the Python host twin `scripts/mxh3/h3_ref_dit.py::denoise_loop` as the
//! executable cross-check. The pieces are gated separately
//! (`l1.dit.forward_*` pins ONE DiT forward, `l1.scheduler.euler_ancestral_eta0`
//! pins ONE Euler step); this module owns the COMPOSITION the pipeline runs:
//!
//! * the per-step timestep rebuild (`:935-957`): non-media rows inherit `t_v`,
//!   condition rows take `max(t_v, 0.999)`, audio rows `t_a` or `max(t_a, 1.0)`;
//! * the condition rows are PINNED to their anchors before the first step
//!   (`:874-898`) and re-pinned after every step (`:1109-1124`), so conditioning
//!   stays put instead of being denoised away;
//! * only the TARGET rows are chained (`:1083-1103`):
//!   `x0 = rf_v_to_x0(x, v, t)` then `x = euler_eta0_step(x, x0, sigma, sigma_next)`;
//! * video and audio run their own sigma tables (`:301-306`).
//!
//! This module performs no model arithmetic of its own: the caller supplies a
//! `predict` closure (the DiT forward) and the scheduler step is the already
//! ported [`crate::pack::sched`] one.

/// Condition anchors the loop pins (`minimax_h3.h:130-131`).
pub const IMGVID_COND_TIMESTEP: f64 = 0.999;
pub const AUDIO_REF_COND_TIMESTEP: f64 = 1.0;

/// The deliberately-wrong switches the mutation arms flip.
///
/// Everything is `false` in the reference behaviour; a `true` field is a
/// documented defect, never a tolerance change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopOptions {
    /// Do NOT re-pin the condition rows to their anchors (`minimax_h3.cpp:1081-1124`).
    pub no_pin: bool,
    /// Run one step fewer than `len(sigmas) - 1`.
    pub skip_last_step: bool,
    /// Give the condition rows `t_v` instead of `max(t_v, 0.999)`
    /// (`minimax_h3.cpp:917,935-945`).
    pub ignore_cond_timestep: bool,
    /// Use `sigmas[step + 1]` as the current sigma (a swapped step pairing).
    pub swap_sigma_pair: bool,
    /// Chain EVERY image row, not just the update targets.
    pub all_rows_target: bool,
}

/// The packed layout the loop scatters the state into.
#[derive(Clone, Copy, Debug)]
pub struct DenoiseLayout<'a> {
    pub img_pos: &'a [i64],
    pub audio_pos: &'a [i64],
    /// One flag per image row: `true` = a denoise target, `false` = pinned.
    pub update_mask: &'a [bool],
    /// One flag per audio row; `None` means every audio row is a target
    /// (`minimax_h3.cpp:855-856`).
    pub audio_update_mask: Option<&'a [bool]>,
    pub seq_len: i64,
    pub video_width: i64,
    pub audio_width: i64,
}

impl DenoiseLayout<'_> {
    /// The audio mask with the C++ default applied.
    pub fn audio_update(&self) -> Vec<bool> {
        match self.audio_update_mask {
            None => vec![true; self.audio_pos.len()],
            Some(mask) => mask.to_vec(),
        }
    }
}

/// The loop's initial state: the FULL layout (the caller scatters target-only
/// noise into it; `minimax_h3_pipeline.cpp:316-358`).
#[derive(Clone, Debug)]
pub struct DenoiseInputs {
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
    pub keyframe_cond_rows: Vec<f32>,
    pub audio_ref_rows: Vec<f32>,
    pub sigmas_video: Vec<f64>,
    pub sigmas_audio: Vec<f64>,
}

/// One step's model inputs, rebuilt from the current state (`:935-957`).
#[derive(Clone, Debug)]
pub struct DenoiseStep {
    pub t_v: f64,
    pub t_a: f64,
    pub imgvid_cond_t: f64,
    pub audio_ref_cond_t: f64,
    pub x: Vec<f32>,
    pub audio_x: Vec<f32>,
    pub unique_timesteps: Vec<f32>,
    pub inverse_indices: Vec<i64>,
}

/// What the loop returns: the final FULL-layout state plus the per-step `x0`.
#[derive(Clone, Debug)]
pub struct DenoiseOutput {
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
    /// One `[targets * video_width]` block per step.
    pub per_step_x0_video: Vec<Vec<f32>>,
    /// One `[audio_targets * audio_width]` block per step.
    pub per_step_x0_audio: Vec<Vec<f32>>,
    pub steps: usize,
}

/// Re-pin the condition rows to their anchors.
fn pin_condition(
    video_rows: &mut [f32],
    audio_rows: &mut [f32],
    layout: &DenoiseLayout<'_>,
    audio_update: &[bool],
    inputs: &DenoiseInputs,
) {
    let vw = layout.video_width as usize;
    let aw = layout.audio_width as usize;
    let mut cond_index = 0usize;
    for (row, is_target) in layout.update_mask.iter().enumerate() {
        if *is_target {
            continue;
        }
        let at = cond_index * vw;
        video_rows[row * vw..(row + 1) * vw]
            .copy_from_slice(&inputs.keyframe_cond_rows[at..at + vw]);
        cond_index += 1;
    }
    let mut ref_index = 0usize;
    for (row, is_target) in audio_update.iter().enumerate() {
        if *is_target {
            continue;
        }
        let at = ref_index * aw;
        audio_rows[row * aw..(row + 1) * aw].copy_from_slice(&inputs.audio_ref_rows[at..at + aw]);
        ref_index += 1;
    }
}

/// Build one step's scattered state and per-row timesteps (`:935-957`).
pub fn build_step(
    layout: &DenoiseLayout<'_>,
    video_rows: &[f32],
    audio_rows: &[f32],
    audio_update: &[bool],
    t_v: f64,
    t_a: f64,
    options: &LoopOptions,
) -> DenoiseStep {
    let vw = layout.video_width as usize;
    let aw = layout.audio_width as usize;
    let seq_len = layout.seq_len as usize;
    let mut x = vec![0f32; seq_len * vw];
    for (row, pos) in layout.img_pos.iter().enumerate() {
        let at = (*pos as usize) * vw;
        x[at..at + vw].copy_from_slice(&video_rows[row * vw..(row + 1) * vw]);
    }
    let mut audio_x = vec![0f32; seq_len * aw];
    for (row, pos) in layout.audio_pos.iter().enumerate() {
        let at = (*pos as usize) * aw;
        audio_x[at..at + aw].copy_from_slice(&audio_rows[row * aw..(row + 1) * aw]);
    }

    let imgvid_cond_t = if options.ignore_cond_timestep {
        t_v
    } else {
        t_v.max(IMGVID_COND_TIMESTEP)
    };
    let audio_ref_cond_t = if options.ignore_cond_timestep {
        t_a
    } else {
        t_a.max(AUDIO_REF_COND_TIMESTEP)
    };
    let mut timesteps = vec![t_v as f32; seq_len];
    for (row, pos) in layout.img_pos.iter().enumerate() {
        timesteps[*pos as usize] = if layout.update_mask[row] {
            t_v as f32
        } else {
            imgvid_cond_t as f32
        };
    }
    for (row, pos) in layout.audio_pos.iter().enumerate() {
        timesteps[*pos as usize] = if audio_update[row] {
            t_a as f32
        } else {
            audio_ref_cond_t as f32
        };
    }

    // torch.unique(sorted=True, return_inverse=True): the timesteps are f32, so
    // the comparison happens on the same values the model consumes.
    let mut unique: Vec<f32> = timesteps.clone();
    unique.sort_by(f32::total_cmp);
    unique.dedup();
    let inverse_indices = timesteps
        .iter()
        .map(|value| {
            unique
                .iter()
                .position(|candidate| candidate.to_bits() == value.to_bits())
                .expect("every timestep is in the unique set") as i64
        })
        .collect();

    DenoiseStep {
        t_v,
        t_a,
        imgvid_cond_t,
        audio_ref_cond_t,
        x,
        audio_x,
        unique_timesteps: unique,
        inverse_indices,
    }
}

/// Chain the TARGET rows of one modality and return the `x0` block
/// (`:1083-1103`): `x0 = rf_v_to_x0(x, v, t)`, `x = euler_eta0_step(x, x0, ...)`.
fn advance(
    rows: &mut [f32],
    velocity: &[f32],
    mask: &[bool],
    width: i64,
    // `(t, sigma_curr, sigma_next)`: grouped so the helper stays under clippy's
    // argument-count lint without hiding any of the three values behind a struct.
    schedule: (f64, f64, f64),
    x0_out: &mut Vec<f32>,
) -> Result<(), String> {
    let (t, sigma_curr, sigma_next) = schedule;
    let w = width as usize;
    let mut target = Vec::new();
    let mut target_v = Vec::new();
    for (row, is_target) in mask.iter().enumerate() {
        if !is_target {
            continue;
        }
        target.extend_from_slice(&rows[row * w..(row + 1) * w]);
        target_v.extend_from_slice(&velocity[row * w..(row + 1) * w]);
    }
    let x0 = crate::pack::sched::rf_v_to_x0(&target, &target_v, t);
    let stepped = crate::pack::sched::euler_eta0_step(&target, &x0, sigma_curr, sigma_next);
    let mut k = 0usize;
    for (row, is_target) in mask.iter().enumerate() {
        if !is_target {
            continue;
        }
        rows[row * w..(row + 1) * w].copy_from_slice(&stepped[k * w..(k + 1) * w]);
        k += 1;
    }
    *x0_out = x0;
    Ok(())
}

/// Run the loop. `predict` receives the per-step model inputs and returns
/// `(video_velocity, audio_velocity)`.
pub fn denoise_loop<F>(
    layout: &DenoiseLayout<'_>,
    inputs: &DenoiseInputs,
    options: &LoopOptions,
    mut predict: F,
) -> Result<DenoiseOutput, String>
where
    F: FnMut(&DenoiseStep) -> Result<(Vec<f32>, Vec<f32>), String>,
{
    if inputs.sigmas_video.len() != inputs.sigmas_audio.len() || inputs.sigmas_video.len() < 2 {
        return Err("denoise_loop: the two sigma schedules need equal length >= 2".to_string());
    }
    let img_rows = layout.img_pos.len();
    let audio_rows = layout.audio_pos.len();
    let vw = layout.video_width;
    let aw = layout.audio_width;
    if inputs.video_rows.len() != img_rows * vw as usize {
        return Err("denoise_loop: initial video rows do not match the layout".to_string());
    }
    if inputs.audio_rows.len() != audio_rows * aw as usize {
        return Err("denoise_loop: initial audio rows do not match the layout".to_string());
    }
    if layout.update_mask.len() != img_rows {
        return Err("denoise_loop: update_mask must index the image rows".to_string());
    }
    let audio_update = layout.audio_update();
    if audio_update.len() != audio_rows {
        return Err("denoise_loop: audio_update_mask must index the audio rows".to_string());
    }

    let mut video_rows = inputs.video_rows.clone();
    let mut audio_rows_state = inputs.audio_rows.clone();
    let video_mask: Vec<bool> = if options.all_rows_target {
        vec![true; img_rows]
    } else {
        layout.update_mask.to_vec()
    };
    if !options.no_pin {
        pin_condition(
            &mut video_rows,
            &mut audio_rows_state,
            layout,
            &audio_update,
            inputs,
        );
    }

    let mut steps = inputs.sigmas_video.len() - 1;
    if options.skip_last_step && steps > 0 {
        steps -= 1;
    }
    let mut per_step_x0_video = Vec::with_capacity(steps);
    let mut per_step_x0_audio = Vec::with_capacity(steps);
    let profile = std::env::var_os("MXH3_DENOISE_PROFILE").is_some();
    let mut build_seconds = 0.0f64;
    let mut predict_seconds = 0.0f64;
    let mut advance_seconds = 0.0f64;
    let mut pin_seconds = 0.0f64;
    for step in 0..steps {
        let (mut s_v, mut s_v_next) = (inputs.sigmas_video[step], inputs.sigmas_video[step + 1]);
        let (mut s_a, mut s_a_next) = (inputs.sigmas_audio[step], inputs.sigmas_audio[step + 1]);
        if options.swap_sigma_pair && step + 2 <= steps {
            s_v = inputs.sigmas_video[step + 1];
            s_v_next = inputs.sigmas_video[step + 2];
            s_a = inputs.sigmas_audio[step + 1];
            s_a_next = inputs.sigmas_audio[step + 2];
        }
        let t_v = 1.0 - s_v;
        let t_a = 1.0 - s_a;
        let started = std::time::Instant::now();
        let step_inputs = build_step(
            layout,
            &video_rows,
            &audio_rows_state,
            &audio_update,
            t_v,
            t_a,
            options,
        );
        build_seconds += started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let (video_velocity, audio_velocity) = predict(&step_inputs)?;
        predict_seconds += started.elapsed().as_secs_f64();
        if video_velocity.len() != img_rows * vw as usize
            || audio_velocity.len() != audio_rows * aw as usize
        {
            return Err(format!(
                "denoise_loop: the model returned {} video / {} audio values, expected {} / {}",
                video_velocity.len(),
                audio_velocity.len(),
                img_rows * vw as usize,
                audio_rows * aw as usize
            ));
        }
        let started = std::time::Instant::now();
        let mut x0_video = Vec::new();
        advance(
            &mut video_rows,
            &video_velocity,
            &video_mask,
            vw,
            (t_v, s_v, s_v_next),
            &mut x0_video,
        )?;
        let mut x0_audio = Vec::new();
        advance(
            &mut audio_rows_state,
            &audio_velocity,
            &audio_update,
            aw,
            (t_a, s_a, s_a_next),
            &mut x0_audio,
        )?;
        advance_seconds += started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        if !options.no_pin {
            pin_condition(
                &mut video_rows,
                &mut audio_rows_state,
                layout,
                &audio_update,
                inputs,
            );
        }
        pin_seconds += started.elapsed().as_secs_f64();
        per_step_x0_video.push(x0_video);
        per_step_x0_audio.push(x0_audio);
    }

    if profile {
        eprintln!(
            "DENOISE_PROFILE steps={steps} build_s={build_seconds:.3} predict_s={predict_seconds:.3} \
             advance_s={advance_seconds:.3} pin_s={pin_seconds:.3}"
        );
    }
    Ok(DenoiseOutput {
        video_rows,
        audio_rows: audio_rows_state,
        per_step_x0_video,
        per_step_x0_audio,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny layout: 5 packed rows, 3 image rows (row 1 pinned) at positions
    /// 0, 2, 4 and 2 audio rows at 1, 3; video/audio width 2.
    fn layout() -> (Vec<i64>, Vec<i64>, Vec<bool>, i64, i64, i64) {
        (vec![0, 2, 4], vec![1, 3], vec![true, false, true], 5, 2, 2)
    }

    fn inputs() -> DenoiseInputs {
        DenoiseInputs {
            video_rows: vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0],
            audio_rows: vec![1.0, 2.0, 3.0, 4.0],
            keyframe_cond_rows: vec![-1.0, -2.0],
            audio_ref_rows: vec![],
            sigmas_video: vec![1.0, 0.5, 0.0],
            sigmas_audio: vec![1.0, 0.25, 0.0],
        }
    }

    fn predict_zero(_step: &DenoiseStep) -> Result<(Vec<f32>, Vec<f32>), String> {
        Ok((vec![0.0; 6], vec![0.0; 4]))
    }

    #[test]
    fn pinned_rows_are_restored_after_every_step() {
        let (img_pos, audio_pos, mask, seq_len, vw, aw) = layout();
        let layout = DenoiseLayout {
            img_pos: &img_pos,
            audio_pos: &audio_pos,
            update_mask: &mask,
            audio_update_mask: None,
            seq_len,
            video_width: vw,
            audio_width: aw,
        };
        let out =
            denoise_loop(&layout, &inputs(), &LoopOptions::default(), predict_zero).expect("loop");
        assert_eq!(out.steps, 2);
        // Row 1 is pinned: it must hold the anchor (rows are [row, video_width]).
        assert_eq!(&out.video_rows[2..4], &[-1.0, -2.0]);
    }

    #[test]
    fn the_per_step_x0_blocks_cover_the_targets_only() {
        let (img_pos, audio_pos, mask, seq_len, vw, aw) = layout();
        let layout = DenoiseLayout {
            img_pos: &img_pos,
            audio_pos: &audio_pos,
            update_mask: &mask,
            audio_update_mask: None,
            seq_len,
            video_width: vw,
            audio_width: aw,
        };
        let out =
            denoise_loop(&layout, &inputs(), &LoopOptions::default(), predict_zero).expect("loop");
        assert_eq!(out.per_step_x0_video.len(), 2);
        for block in &out.per_step_x0_video {
            assert_eq!(block.len(), 2 * 2, "two targets x video_width");
        }
        for block in &out.per_step_x0_audio {
            assert_eq!(block.len(), 2 * 2);
        }
    }

    #[test]
    fn the_step_count_is_sigmas_minus_one() {
        let (img_pos, audio_pos, mask, seq_len, vw, aw) = layout();
        let layout = DenoiseLayout {
            img_pos: &img_pos,
            audio_pos: &audio_pos,
            update_mask: &mask,
            audio_update_mask: None,
            seq_len,
            video_width: vw,
            audio_width: aw,
        };
        let mut two = inputs();
        two.sigmas_video = vec![1.0, 0.0];
        two.sigmas_audio = vec![1.0, 0.0];
        assert_eq!(
            denoise_loop(&layout, &two, &LoopOptions::default(), predict_zero)
                .expect("loop")
                .steps,
            1
        );
        let mut five = inputs();
        five.sigmas_video = vec![1.0, 0.75, 0.5, 0.25, 0.0];
        five.sigmas_audio = vec![1.0, 0.75, 0.5, 0.25, 0.0];
        assert_eq!(
            denoise_loop(&layout, &five, &LoopOptions::default(), predict_zero)
                .expect("loop")
                .steps,
            4
        );
        let mut one = inputs();
        one.sigmas_video = vec![1.0];
        one.sigmas_audio = vec![1.0];
        assert!(denoise_loop(&layout, &one, &LoopOptions::default(), predict_zero).is_err());
    }

    #[test]
    fn build_step_rebuilds_the_timesteps_like_the_reference() {
        let (img_pos, audio_pos, mask, seq_len, vw, aw) = layout();
        let layout = DenoiseLayout {
            img_pos: &img_pos,
            audio_pos: &audio_pos,
            update_mask: &mask,
            audio_update_mask: None,
            seq_len,
            video_width: vw,
            audio_width: aw,
        };
        let inputs = inputs();
        let audio_update = layout.audio_update();
        let step = build_step(
            &layout,
            &inputs.video_rows,
            &inputs.audio_rows,
            &audio_update,
            0.25,
            1.0,
            &LoopOptions::default(),
        );
        // Non-media rows inherit t_v; the pinned row takes max(t_v, 0.999).
        assert_eq!(step.t_v, 0.25);
        assert_eq!(step.imgvid_cond_t, IMGVID_COND_TIMESTEP);
        assert_eq!(step.t_a, 1.0);
        assert_eq!(step.audio_ref_cond_t, AUDIO_REF_COND_TIMESTEP);
        // Positions: image rows at 0, 2, 4; audio at 1, 3.
        // Three distinct values: the non-media rows inherit t_v = 0.25, the one
        // pinned image row takes max(t_v, 0.999) and both audio rows t_a = 1.0.
        assert_eq!(
            step.unique_timesteps.len(),
            3,
            "{:?}",
            step.unique_timesteps
        );
        assert_eq!(step.unique_timesteps[0], 0.25);
        assert_eq!(step.unique_timesteps[1], IMGVID_COND_TIMESTEP as f32);
        assert_eq!(step.unique_timesteps[2], 1.0);
        assert_eq!(step.inverse_indices.len(), seq_len as usize);
        // Image row r sits at packed position img_pos[r], so its first element is
        // x[img_pos[r] * video_width].
        assert_eq!(step.x[0], 10.0);
        assert_eq!(step.x[2 * 2], 20.0);
        assert_eq!(step.x[4 * 2], 30.0);
        assert_eq!(step.audio_x[2], 1.0);
    }

    /// Every `LoopOptions` switch is constructive: it changes the observable
    /// result, so the driver's mutation arms are not vacuous.
    #[test]
    fn the_loop_options_are_constructive() {
        let (img_pos, audio_pos, mask, seq_len, vw, aw) = layout();
        let layout = DenoiseLayout {
            img_pos: &img_pos,
            audio_pos: &audio_pos,
            update_mask: &mask,
            audio_update_mask: None,
            seq_len,
            video_width: vw,
            audio_width: aw,
        };
        let clean = denoise_loop(
            &layout,
            &inputs(),
            &LoopOptions::default(),
            timestep_predict,
        )
        .expect("loop");

        let unpinned = denoise_loop(
            &layout,
            &inputs(),
            &LoopOptions {
                no_pin: true,
                ..LoopOptions::default()
            },
            timestep_predict,
        )
        .expect("loop");
        assert_ne!(
            unpinned.video_rows[2..4],
            [-1.0, -2.0],
            "no_pin must let the pinned row drift"
        );

        let short = denoise_loop(
            &layout,
            &inputs(),
            &LoopOptions {
                skip_last_step: true,
                ..LoopOptions::default()
            },
            timestep_predict,
        )
        .expect("loop");
        assert_eq!(short.steps, clean.steps - 1);
        assert_eq!(short.per_step_x0_video.len(), clean.steps - 1);

        let cond_ignored = build_step(
            &layout,
            &inputs().video_rows,
            &inputs().audio_rows,
            &layout.audio_update(),
            0.25,
            1.0,
            &LoopOptions {
                ignore_cond_timestep: true,
                ..LoopOptions::default()
            },
        );
        assert_eq!(cond_ignored.imgvid_cond_t, 0.25);
        assert_eq!(cond_ignored.audio_ref_cond_t, 1.0);

        let swapped = denoise_loop(
            &layout,
            &inputs(),
            &LoopOptions {
                swap_sigma_pair: true,
                ..LoopOptions::default()
            },
            timestep_predict,
        )
        .expect("loop");
        assert_ne!(swapped.video_rows, clean.video_rows);

        let all = denoise_loop(
            &layout,
            &inputs(),
            &LoopOptions {
                all_rows_target: true,
                ..LoopOptions::default()
            },
            timestep_predict,
        )
        .expect("loop");
        // The observable effect is the EXTRA x0 block for the pinned row: because
        // the arm does not disable the re-pin, the pinned row's transient is erased
        // from the final state, so `video_rows` can legitimately match the clean
        // run. The case pins `x0_video`, which is where this arm shows up.
        assert_eq!(
            all.per_step_x0_video[0].len(),
            3 * 2,
            "all three image rows are chained"
        );
        assert_eq!(all.video_rows, clean.video_rows);
    }

    /// A CONSTANT velocity telescopes (`x_final = x_init + (sigma0 - sigmaN) * v`,
    /// the invariance the C++ trace comment calls out), so a schedule change is
    /// only observable with a velocity that actually varies. The predictor here
    /// returns the step's own timestep, so the schedules differ.
    fn timestep_predict(step: &DenoiseStep) -> Result<(Vec<f32>, Vec<f32>), String> {
        let v = step.t_v as f32;
        let a = step.t_a as f32;
        Ok((vec![v; 6], vec![a; 4]))
    }

    #[test]
    fn a_constant_velocity_telescopes_but_a_varying_one_does_not() {
        let (img_pos, audio_pos, mask, seq_len, vw, aw) = layout();
        let layout = DenoiseLayout {
            img_pos: &img_pos,
            audio_pos: &audio_pos,
            update_mask: &mask,
            audio_update_mask: None,
            seq_len,
            video_width: vw,
            audio_width: aw,
        };
        // Constant velocity: both schedules land on the same state.
        let constant = |_step: &DenoiseStep| Ok((vec![1.0; 6], vec![1.0; 4]));
        let clean =
            denoise_loop(&layout, &inputs(), &LoopOptions::default(), constant).expect("loop");
        let mut wider = inputs();
        wider.sigmas_video = vec![1.0, 1.0, 0.0];
        wider.sigmas_audio = vec![1.0, 1.0, 0.0];
        let same = denoise_loop(
            &layout,
            &wider,
            &LoopOptions::default(),
            |_step: &DenoiseStep| Ok((vec![1.0; 6], vec![1.0; 4])),
        )
        .expect("loop");
        assert_eq!(clean.video_rows, same.video_rows);

        // Varying velocity: the schedule changes the outcome.
        let varying = denoise_loop(
            &layout,
            &inputs(),
            &LoopOptions::default(),
            timestep_predict,
        )
        .expect("loop");
        let varying_wider =
            denoise_loop(&layout, &wider, &LoopOptions::default(), timestep_predict).expect("loop");
        assert_ne!(varying.video_rows, varying_wider.video_rows);
    }
}
