//! P3.2-r D3-h: the DiT final layer and its dual output heads.
//!
//! Ported from the vendored C++ reference
//! `scripts/mxh3/upstream/cpp/minimax_h3.cpp:733-786` -- the final-layer tail of
//! `MiniMaxH3DitForward`, opened by the C++ `--- final layer ... ---` banner whose
//! inherited `minimax_h3_transformer.py` numbers are stale; the vendored revision has
//! `MiniMaxH3FinalLayer` at `minimax_h3_transformer.py:812-869 (MiniMaxH3FinalLayer)`
//! (`forward` at `:850-869 (MiniMaxH3FinalLayer.forward)`) and the update-mask zeroing
//! at `:1350-1355 (MiniMaxH3DiTModel.forward)` -- cross-checked
//! against the Python host twin `scripts/mxh3/h3_ref_dit.py:605 (RefDiT.__call__)-617 (RefDiT.__call__)` (the
//! `# Final layer` block of `RefDiT.__call__`). The brief cited the twin at
//! `:366-378`; those lines are `validate_dit_tensor_manifest`, so the citation was
//! stale and the real final layer is at `:605-617` (verified by reading the file).
//!
//! ```cpp
//!   std::vector<float> video_all(static_cast<size_t>(seq_len * video_width));
//!   Linear(q, normed.data(), seq_len, hidden, weights.video_out_w, &weights.video_out_b,
//!          video_all.data(), lora_find("final_layer.video_out.weight"));
//!   std::vector<float> audio_all(static_cast<size_t>(seq_len * audio_width));
//!   Linear(q, normed.data(), seq_len, hidden, weights.audio_out_w, &weights.audio_out_b,
//!          audio_all.data(), lora_find("final_layer.audio_out.weight"));
//!
//!   // Select the inference-output rows, then zero the pinned condition rows
//!   // (minimax_h3_transformer.py:1087-1101).
//!   MiniMaxH3DitOutputs out;
//!   out.video_logits.resize(static_cast<size_t>(inputs.num_infer_out_pos * video_width));
//!   for (int64_t r = 0; r < inputs.num_infer_out_pos; ++r) {
//!     std::memcpy(out.video_logits.data() + r * video_width,
//!                 video_all.data() + inputs.infer_out_pos[r] * video_width,
//!                 static_cast<size_t>(video_width) * sizeof(float));
//!   }
//!   out.audio_logits.resize(static_cast<size_t>(inputs.num_audio_pos * audio_width));
//!   for (int64_t r = 0; r < inputs.num_audio_pos; ++r) {
//!     std::memcpy(out.audio_logits.data() + r * audio_width,
//!                 audio_all.data() + inputs.audio_pos[r] * audio_width,
//!                 static_cast<size_t>(audio_width) * sizeof(float));
//!   }
//!   if (!inputs.skip_mask_out_condition) {
//!     VT_CHECK(inputs.update_mask != nullptr, "minimax_h3: update_mask is required");
//!     for (int64_t r = 0; r < inputs.num_infer_out_pos; ++r) {
//!       if (inputs.update_mask[r]) continue;
//!       std::fill_n(out.video_logits.data() + r * video_width, video_width, 0.0f);
//!     }
//!     if (inputs.audio_update_mask != nullptr) {
//!       for (int64_t r = 0; r < inputs.num_audio_pos; ++r) {
//!         if (inputs.audio_update_mask[r]) continue;
//!         std::fill_n(out.audio_logits.data() + r * audio_width, audio_width, 0.0f);
//!       }
//!     }
//!   }
//!   return out;
//! ```
//!
//! # The wiring, and why it is the point of this slice
//!
//! The final layer is the only part of the DiT that is single-modality, so its
//! AdaLN modulation is indexed by `inverse_indices` DIRECTLY (`:743-746`) rather
//! than by the block's `combined = inverse * modality + tag` index:
//!
//! ```text
//!   final_projected = AdalnProject(t_emb, final_adaln_w, final_adaln_b)  // :734-737
//!   final_shift     = AdalnChunk(final_projected, m, 1, hidden, 2, 0)    // :738
//!   final_scale     = AdalnChunk(final_projected, m, 1, hidden, 2, 1)    // :739
//!   normed          = RmsNormRows(stream, final_norm, final_norm_eps)    // :740-741
//!   normed          = ModulateScaleShift(normed, shift, scale, inverse)  // :743-746
//!   video_all       = Linear(normed, video_out_w, video_out_b)           // :750-752
//!   audio_all       = Linear(normed, audio_out_w, audio_out_b)           // :753-755
//!   video_logits    = select(video_all, infer_out_pos)                   // :760-765
//!   audio_logits    = select(audio_all, audio_pos)                       // :766-771
//!   zero the pinned rows (update_mask / audio_update_mask)               // :772-784
//! ```
//!
//! Both output heads read the SAME modulated `normed` buffer, and the pinned rows
//! are zeroed AFTER selection. [`FinalLayerSelection`] carries the one documented
//! selection defect, and `FinalLayerInputs::skip_mask_out_condition` is the C++'s
//! own switch that turns the zeroing off, so the oracle's `--mutation` modes can
//! push a wrong final layer through this very code path; the reference forward path
//! always passes [`FinalLayerSelection::Indexed`] and `false`.
//!
//! # The fp32 island (contract C4)
//!
//! C4 keeps the output projections in fp32 while the DiT
//! trunk is bf16-resident, and the C++ makes the boundary explicit at `:747-748`:
//!
//! ```cpp
//!   // Cast UP before both output heads: they are fp32 islands.
//!   dt.Apply(normed);
//! ```
//!
//! This module is fp32-only, exactly like [`crate::dit::adaln`],
//! [`crate::dit::norm`], [`crate::dit::refiner`], [`crate::dit::attention`] and
//! [`crate::dit::block`]: the `dt.Apply` stream-dtype casts are the C4 bf16 stream
//! policy of slice P3.2-s and are NOT modelled here. Consequently bit-equality
//! with the Python twin is NOT expected, for the same two C++ reasons the earlier
//! slices documented: [`norm::rms_norm_rows`] accumulates the RMSNorm variance in
//! fp64 exactly as `RmsNormRows` does (`minimax_h3.cpp:54`) while the twin's
//! `rms_norm` uses an f32 `np.mean` (`h3_ref_dit.py:79-80 (rms_norm)`), and the two output-head
//! GEMMs delegate to `vt::*` in the C++ whereas this port is a sequential f32 dot
//! product (`h3_ref_dit.py:391 (RefLinear.__call__)` and the twin's `np.matmul`). The oracle gate is the
//! f32 tolerance, not `array_equal`.
//!
//! # Scope and deferred pieces
//!
//! The final AdaLN projection and its two chunks are materialized INSIDE this
//! function, exactly as the C++ does at `:734-739`, using
//! [`adaln::adaln_project`] / [`adaln::adaln_chunk`]. The norm is
//! [`norm::rms_norm_rows`], the two GEMMs are [`adaln::linear`], and the
//! modulation helper is [`crate::dit::block::modulate_scale_shift`] (ported once,
//! from `minimax_h3.cpp:161-170`). The runtime-LoRA arguments of the C++ head calls
//! (`lora_find("final_layer.video_out.weight")`, `:752` / `:755`) are P3.2-s.

use crate::dit::{adaln, block, norm, DitArch};

/// The final-layer weights (`MiniMaxH3DitWeights` restricted to what the final
/// layer consumes, `minimax_h3.cpp:733-755`).
///
/// All weights are `[out_features, in_features]` row-major (`vt::MatmulBT`
/// layout) except the two biases and the norm scale, which are `[width]`. The
/// four output-head tensors are the fp32 islands of `DIT_FP32_NAMES`
/// (`h3_ref_dit.py:229-237 (DIT_FP32_NAMES)`); the norm and AdaLN projection are stream-stored
/// (bf16 in the production path) but are consumed here in fp32, exactly like the
/// C++ consumes every activation in fp32.
#[derive(Clone, Copy, Debug)]
pub struct FinalLayerWeights<'a> {
    /// `final_layer.norm.weight`, `[hidden]`.
    pub final_norm: &'a [f32],
    /// `final_layer.adaln_proj.linear.weight`, `[2*hidden, time_embed_dim]`.
    pub final_adaln_w: &'a [f32],
    /// `final_layer.adaln_proj.linear.bias`, `[2*hidden]`.
    pub final_adaln_b: &'a [f32],
    /// `final_layer.video_out.weight`, `[video_width, hidden]` (fp32 island).
    pub video_out_w: &'a [f32],
    /// `final_layer.video_out.bias`, `[video_width]` (fp32 island).
    pub video_out_b: &'a [f32],
    /// `final_layer.audio_out.weight`, `[audio_width, hidden]` (fp32 island).
    pub audio_out_w: &'a [f32],
    /// `final_layer.audio_out.bias`, `[audio_width]` (fp32 island).
    pub audio_out_b: &'a [f32],
}

/// The final-layer inputs: the post-block stream, the timestep embedding and the
/// four selection / mask tables the C++ reads off `inputs` (`:734-784`).
#[derive(Clone, Copy, Debug)]
pub struct FinalLayerInputs<'a> {
    /// Post-block hidden stream `[rows, hidden]` fp32 row-major (`stream` in the
    /// C++, `hidden` in the twin).
    pub stream: &'a [f32],
    /// Timestep embedding `[m, time_embed_dim]` (`t_emb`, `:735`).
    pub t_emb: &'a [f32],
    /// `inverse_indices` (`[rows]`): the final layer is single-modality, so it
    /// indexes the modulation rows by this directly (`:743-746`).
    pub inverse_indices: &'a [i64],
    /// `infer_out_pos` (`[num_infer_out_pos]`): the `video_all` rows to emit.
    pub infer_out_pos: &'a [i64],
    /// `update_mask` (`[num_infer_out_pos]`): output row `r` is ZEROED when this
    /// is `0` (`:773-777`). Required unless `skip_mask_out_condition` is set.
    pub update_mask: Option<&'a [i64]>,
    /// `audio_pos` (`[num_audio_pos]`): the `audio_all` rows to emit.
    pub audio_pos: &'a [i64],
    /// `audio_update_mask` (`[num_audio_pos]`, optional in the C++): output row
    /// `r` is ZEROED when this is `Some` and `0` (`:778-783`).
    pub audio_update_mask: Option<&'a [i64]>,
    /// `skip_mask_out_condition` (`:772`): when true the C++ skips BOTH zeroing
    /// loops and ignores the masks entirely. The reference path passes `false`.
    pub skip_mask_out_condition: bool,
}

/// The final-layer outputs, mirroring `MiniMaxH3DitOutputs` plus the two
/// intermediate buffers the C++ materializes (`:750-771`).
///
/// `video_all` / `audio_all` are the full `[rows, width]` head outputs, and
/// `video_logits` / `audio_logits` are the selected (and, unless skipped, zeroed)
/// output rows. `normed` is the shared modulated head input (`:743-748`).
#[derive(Clone, Debug, PartialEq)]
pub struct FinalLayerOutputs {
    /// The modulated, pre-head stream `[rows, hidden]` (`normed`).
    pub normed: Vec<f32>,
    /// `video_all` `[rows, video_width]` (`:750-752`).
    pub video_all: Vec<f32>,
    /// `audio_all` `[rows, audio_width]` (`:753-755`).
    pub audio_all: Vec<f32>,
    /// `out.video_logits` `[num_infer_out_pos, video_width]` (`:760-765`).
    pub video_logits: Vec<f32>,
    /// `out.audio_logits` `[num_audio_pos, audio_width]` (`:766-771`).
    pub audio_logits: Vec<f32>,
}

/// How the output rows are chosen, i.e. the one structural choice at `:760-771`
/// that this slice exists to pin.
///
/// The C++ has no field for this: the selection is implicit in which row
/// `std::memcpy` reads. The variants exist so the oracle's `--mutation` modes can
/// push a wrong selection through the very same code path and show it is
/// load-bearing. Nothing in the crate instantiates the defect variant outside
/// tests and the candidate emitter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FinalLayerSelection {
    /// The C++ order: output row `r` copies `all[infer_out_pos[r]]` (video) /
    /// `all[audio_pos[r]]` (audio) (`:760-771`).
    Indexed,
    /// The documented DEFECT: output row `r` copies `all[r]`, i.e. the first
    /// `num_*_pos` rows are emitted and the pinned index tables are ignored.
    FirstRows,
}

/// Copy the selected rows of `all` (`[all_rows, width]`) into a fresh
/// `[positions.len(), width]` buffer (`minimax_h3.cpp:760-771`).
///
/// Panics if `all` is too short, or if an `Indexed` position is negative or out
/// of range for `all_rows`.
fn select_rows(
    all: &[f32],
    all_rows: usize,
    width: usize,
    positions: &[i64],
    selection: FinalLayerSelection,
    what: &str,
) -> Vec<f32> {
    assert!(
        all.len() >= all_rows * width,
        "minimax_h3 final layer: {what} head output is too short"
    );
    let count = positions.len();
    let mut out = vec![0.0f32; count * width];
    for r in 0..count {
        let src_row = match selection {
            FinalLayerSelection::FirstRows => r,
            FinalLayerSelection::Indexed => {
                let pos = positions[r];
                assert!(
                    pos >= 0 && (pos as usize) < all_rows,
                    "minimax_h3 final layer: {what} selection row {r} is out of range"
                );
                pos as usize
            }
        };
        out[r * width..(r + 1) * width]
            .copy_from_slice(&all[src_row * width..(src_row + 1) * width]);
    }
    out
}

/// Zero every row `r` whose `mask[r]` is `0`, exactly as the C++ does with
/// `std::fill_n(..., 0.0f)` (`minimax_h3.cpp:774-783`).
///
/// Panics if `mask` is shorter than the number of rows in `out`.
fn zero_pinned_rows(out: &mut [f32], width: usize, mask: &[i64], what: &str) {
    let count = out.len() / width;
    assert!(
        mask.len() >= count,
        "minimax_h3 final layer: {what} update mask is shorter than the selected row count"
    );
    for r in 0..count {
        if mask[r] != 0 {
            continue;
        }
        for value in out[r * width..(r + 1) * width].iter_mut() {
            // `std::fill_n(dst, width, 0.0f);`
            *value = 0.0;
        }
    }
}

/// The DiT final layer (`minimax_h3.cpp:733-786`; twin `h3_ref_dit.py:605 (RefDiT.__call__)-617 (RefDiT.__call__)`).
///
/// `rows` is `seq_len` (the packed stream length). `stream` is the post-block
/// hidden `[rows, hidden]`, and the final AdaLN projection is computed here from
/// `inputs.t_emb` exactly as `:734-739` does.
///
/// [`FinalLayerSelection::Indexed`] is the reference path; the
/// `skip_mask_out_condition` flag is the C++'s own switch that disables the
/// after-selection zeroing.
///
/// Panics if `stream` is shorter than `rows * hidden_size`, if `t_emb` is not a
/// whole number of `time_embed_dim` rows, if `inverse_indices` is shorter than
/// `rows`, if a selected position is out of range, or if `update_mask` is absent
/// while the zeroing is enabled.
pub fn final_layer_forward(
    arch: &DitArch,
    weights: &FinalLayerWeights<'_>,
    inputs: &FinalLayerInputs<'_>,
    rows: usize,
    selection: FinalLayerSelection,
) -> FinalLayerOutputs {
    let hidden = arch.hidden_size as usize;
    let time_embed_dim = arch.time_embed_dim as usize;
    let video_width = arch.video_row_width() as usize;
    let audio_width = arch.audio_latents_dim as usize;
    assert!(
        inputs.stream.len() >= rows * hidden,
        "minimax_h3 final layer: stream does not hold rows * hidden_size elements"
    );
    assert_eq!(
        inputs.t_emb.len() % time_embed_dim,
        0,
        "minimax_h3 final layer: t_emb is not a whole number of time_embed_dim rows"
    );
    assert!(
        inputs.inverse_indices.len() >= rows,
        "minimax_h3 final layer: inverse_indices is shorter than the stream"
    );
    let m = (inputs.t_emb.len() / time_embed_dim) as i64;

    // `:734-739`: the final AdaLN projection and its two chunks. This projection
    // applies SiLU (`!params.use_adaln_curves()`); the pruned curve form is
    // P3.2-s, like every other `dt` cast here.
    let projected = adaln::adaln_project(
        inputs.t_emb,
        m,
        arch.time_embed_dim,
        weights.final_adaln_w,
        arch.final_adaln_out_features(),
        weights.final_adaln_b,
        true,
    );
    let final_shift = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 0);
    let final_scale = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 1);

    // `:740-746`: norm, then modulate by `inverse_indices` DIRECTLY.
    let mut normed = norm::rms_norm_rows(
        &inputs.stream[..rows * hidden],
        weights.final_norm,
        rows,
        hidden,
        arch.final_norm_eps,
    );
    block::modulate_scale_shift(
        &mut normed,
        rows,
        hidden,
        &final_shift,
        &final_scale,
        inputs.inverse_indices,
    );

    // `:750-755`: both fp32 output heads read the SAME modulated buffer.
    let video_all = adaln::linear(
        &normed,
        rows as i64,
        arch.hidden_size,
        weights.video_out_w,
        arch.video_row_width(),
        Some(weights.video_out_b),
    );
    let audio_all = adaln::linear(
        &normed,
        rows as i64,
        arch.hidden_size,
        weights.audio_out_w,
        arch.audio_latents_dim,
        Some(weights.audio_out_b),
    );

    // `:760-771`: select the inference-output rows.
    let mut video_logits = select_rows(
        &video_all,
        rows,
        video_width,
        inputs.infer_out_pos,
        selection,
        "video",
    );
    let mut audio_logits = select_rows(
        &audio_all,
        rows,
        audio_width,
        inputs.audio_pos,
        selection,
        "audio",
    );

    // `:772-784`: zero the pinned rows AFTER selection. The video mask is
    // required (`VT_CHECK`); the audio mask is optional and only zeroes when
    // present.
    if !inputs.skip_mask_out_condition {
        let video_mask = inputs
            .update_mask
            .expect("minimax_h3 final layer: update_mask is required");
        zero_pinned_rows(&mut video_logits, video_width, video_mask, "video");
        if let Some(audio_mask) = inputs.audio_update_mask {
            zero_pinned_rows(&mut audio_logits, audio_width, audio_mask, "audio");
        }
    }

    FinalLayerOutputs {
        normed,
        video_all,
        audio_all,
        video_logits,
        audio_logits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand;

    /// `cases.py FINAL_LAYER_*` geometry: nine rows, five video and three audio
    /// output rows, two of the video rows and one of the audio rows pinned.
    const ROWS: usize = 9;
    const UNIQUE_TIMESTEPS: usize = 2;
    const INVERSE_INDICES: [i64; 9] = [0, 1, 0, 1, 0, 1, 0, 1, 1];
    const INFER_OUT_POS: [i64; 5] = [0, 2, 4, 6, 8];
    const UPDATE_MASK: [i64; 5] = [1, 0, 1, 0, 1];
    const AUDIO_POS: [i64; 3] = [1, 3, 5];
    const AUDIO_UPDATE_MASK: [i64; 3] = [1, 1, 0];
    /// `cases.py FINAL_LAYER_X_STREAM` / `FINAL_LAYER_T_EMB_STREAM`.
    const X_STREAM: &str = "dit.final_layer.x";
    const T_EMB_STREAM: &str = "dit.final_layer.t_emb";

    /// `compare.TOLERANCE["f32"]` = (atol, rtol) = (1e-6, 1e-5).
    fn gate_limit(reference: f32) -> f32 {
        1e-6 + 1e-5 * reference.abs()
    }

    /// Deterministic weights and rows from the same named H3Rand streams the
    /// oracle case uses (`cases.py::_dit_final_layer_inputs`).
    struct Inputs {
        stream: Vec<f32>,
        t_emb: Vec<f32>,
        final_norm: Vec<f32>,
        final_adaln_w: Vec<f32>,
        final_adaln_b: Vec<f32>,
        video_out_w: Vec<f32>,
        video_out_b: Vec<f32>,
        audio_out_w: Vec<f32>,
        audio_out_b: Vec<f32>,
    }

    fn inputs() -> Inputs {
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let p = "final_layer";
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        Inputs {
            stream: h3rand::h3_rand_f32(X_STREAM, ROWS * h),
            t_emb: h3rand::h3_rand_f32(
                T_EMB_STREAM,
                UNIQUE_TIMESTEPS * arch.time_embed_dim as usize,
            ),
            final_norm: h3rand::make_param_f32(&format!("{p}.norm.weight"), h, 0.1, 1.0),
            final_adaln_w: h3rand::make_param_f32(
                &format!("{p}.adaln_proj.linear.weight"),
                (arch.final_adaln_out_features() * arch.time_embed_dim) as usize,
                0.05,
                0.0,
            ),
            final_adaln_b: h3rand::make_param_f32(
                &format!("{p}.adaln_proj.linear.bias"),
                arch.final_adaln_out_features() as usize,
                0.02,
                0.0,
            ),
            video_out_w: h3rand::make_param_f32(
                &format!("{p}.video_out.weight"),
                video_width * h,
                0.05,
                0.0,
            ),
            video_out_b: h3rand::make_param_f32(
                &format!("{p}.video_out.bias"),
                video_width,
                0.02,
                0.0,
            ),
            audio_out_w: h3rand::make_param_f32(
                &format!("{p}.audio_out.weight"),
                audio_width * h,
                0.05,
                0.0,
            ),
            audio_out_b: h3rand::make_param_f32(
                &format!("{p}.audio_out.bias"),
                audio_width,
                0.02,
                0.0,
            ),
        }
    }

    fn run(inputs: &Inputs, selection: FinalLayerSelection, skip_mask: bool) -> FinalLayerOutputs {
        let arch = DitArch::reduced();
        let weights = FinalLayerWeights {
            final_norm: &inputs.final_norm,
            final_adaln_w: &inputs.final_adaln_w,
            final_adaln_b: &inputs.final_adaln_b,
            video_out_w: &inputs.video_out_w,
            video_out_b: &inputs.video_out_b,
            audio_out_w: &inputs.audio_out_w,
            audio_out_b: &inputs.audio_out_b,
        };
        let layer_inputs = FinalLayerInputs {
            stream: &inputs.stream,
            t_emb: &inputs.t_emb,
            inverse_indices: &INVERSE_INDICES,
            infer_out_pos: &INFER_OUT_POS,
            update_mask: Some(&UPDATE_MASK),
            audio_pos: &AUDIO_POS,
            audio_update_mask: Some(&AUDIO_UPDATE_MASK),
            skip_mask_out_condition: skip_mask,
        };
        final_layer_forward(&arch, &weights, &layer_inputs, ROWS, selection)
    }

    #[test]
    fn final_layer_forward_has_the_case_geometry() {
        let arch = DitArch::reduced();
        let inputs = inputs();
        let out = run(&inputs, FinalLayerSelection::Indexed, false);
        let h = arch.hidden_size as usize;
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        assert_eq!(out.normed.len(), ROWS * h);
        assert_eq!(out.video_all.len(), ROWS * video_width);
        assert_eq!(out.audio_all.len(), ROWS * audio_width);
        assert_eq!(out.video_logits.len(), INFER_OUT_POS.len() * video_width);
        assert_eq!(out.audio_logits.len(), AUDIO_POS.len() * audio_width);
        assert!(out.normed.iter().all(|v| v.is_finite()));
        assert!(out.video_all.iter().all(|v| v.is_finite()));
        assert!(out.audio_all.iter().all(|v| v.is_finite()));
        assert!(out.normed.iter().fold(0.0f32, |a, &v| a.max(v.abs())) > 1e-3);
        // The selection is neither the identity nor a prefix, so the `FirstRows`
        // defect is a genuinely different set of rows.
        assert_ne!(INFER_OUT_POS, [0, 1, 2, 3, 4]);
        assert_ne!(AUDIO_POS, [0, 1, 2]);
    }

    #[test]
    fn the_reference_path_is_deterministic() {
        let inputs = inputs();
        assert_eq!(
            run(&inputs, FinalLayerSelection::Indexed, false),
            run(&inputs, FinalLayerSelection::Indexed, false)
        );
    }

    #[test]
    fn the_pinned_rows_are_exactly_zero_and_the_kept_rows_are_not() {
        let arch = DitArch::reduced();
        let inputs = inputs();
        let out = run(&inputs, FinalLayerSelection::Indexed, false);
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        for (r, &keep) in UPDATE_MASK.iter().enumerate() {
            let row = &out.video_logits[r * video_width..(r + 1) * video_width];
            if keep == 0 {
                // Exactly the C++ `fill_n(..., 0.0f)`: all 32 bits zero.
                assert!(row.iter().all(|v| v.to_bits() == 0), "video row {r}");
            } else {
                assert!(row.iter().any(|v| *v != 0.0), "video row {r}");
            }
        }
        for (r, &keep) in AUDIO_UPDATE_MASK.iter().enumerate() {
            let row = &out.audio_logits[r * audio_width..(r + 1) * audio_width];
            if keep == 0 {
                assert!(row.iter().all(|v| v.to_bits() == 0), "audio row {r}");
            } else {
                assert!(row.iter().any(|v| *v != 0.0), "audio row {r}");
            }
        }
    }

    #[test]
    fn skip_mask_out_condition_leaves_the_pinned_rows_nonzero() {
        let inputs = inputs();
        let base = run(&inputs, FinalLayerSelection::Indexed, false);
        let skipped = run(&inputs, FinalLayerSelection::Indexed, true);
        let video_width = DitArch::reduced().video_row_width() as usize;
        let audio_width = DitArch::reduced().audio_latents_dim as usize;
        // Selection is unchanged, so only the pinned rows move.
        for (r, &keep) in UPDATE_MASK.iter().enumerate() {
            let base_row = &base.video_logits[r * video_width..(r + 1) * video_width];
            let skip_row = &skipped.video_logits[r * video_width..(r + 1) * video_width];
            if keep == 0 {
                assert!(base_row.iter().all(|v| v.to_bits() == 0));
                assert!(skip_row.iter().all(|v| v.to_bits() != 0));
            } else {
                assert_eq!(base_row, skip_row);
            }
        }
        for (r, &keep) in AUDIO_UPDATE_MASK.iter().enumerate() {
            let base_row = &base.audio_logits[r * audio_width..(r + 1) * audio_width];
            let skip_row = &skipped.audio_logits[r * audio_width..(r + 1) * audio_width];
            if keep == 0 {
                assert!(base_row.iter().all(|v| v.to_bits() == 0));
                assert!(skip_row.iter().all(|v| v.to_bits() != 0));
            } else {
                assert_eq!(base_row, skip_row);
            }
        }
    }

    #[test]
    fn first_rows_selection_moves_the_logits_past_the_gate() {
        let inputs = inputs();
        let base = run(&inputs, FinalLayerSelection::Indexed, false);
        let mutated = run(&inputs, FinalLayerSelection::FirstRows, false);
        assert_ne!(base.video_logits, mutated.video_logits);
        assert_ne!(base.audio_logits, mutated.audio_logits);
        let outside = base
            .video_logits
            .iter()
            .zip(mutated.video_logits.iter())
            .filter(|(g, m)| (*m - *g).abs() > gate_limit(**g))
            .count()
            + base
                .audio_logits
                .iter()
                .zip(mutated.audio_logits.iter())
                .filter(|(g, m)| (*m - *g).abs() > gate_limit(**g))
                .count();
        assert!(outside > 0, "the first-rows defect must leave the f32 gate");
    }

    #[test]
    fn the_two_head_defects_are_distinct() {
        let inputs = inputs();
        assert_ne!(
            run(&inputs, FinalLayerSelection::FirstRows, false),
            run(&inputs, FinalLayerSelection::Indexed, true)
        );
    }

    #[test]
    fn final_layer_assembles_the_primitives_in_the_cxx_order() {
        // Independent recomputation of `minimax_h3.cpp:733-786` from the public
        // primitives. Any change to the final layer's wiring -- or to the order in
        // which it consumes a ported primitive -- moves this.
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let video_width = arch.video_row_width() as usize;
        let audio_width = arch.audio_latents_dim as usize;
        let inputs = inputs();
        let got = run(&inputs, FinalLayerSelection::Indexed, false);

        let m = UNIQUE_TIMESTEPS as i64;
        let projected = adaln::adaln_project(
            &inputs.t_emb,
            m,
            arch.time_embed_dim,
            &inputs.final_adaln_w,
            arch.final_adaln_out_features(),
            &inputs.final_adaln_b,
            true,
        );
        let shift = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 0);
        let scale = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 1);
        let mut normed = norm::rms_norm_rows(
            &inputs.stream,
            &inputs.final_norm,
            ROWS,
            h,
            arch.final_norm_eps,
        );
        block::modulate_scale_shift(&mut normed, ROWS, h, &shift, &scale, &INVERSE_INDICES);
        assert_eq!(got.normed, normed);
        let video_all = adaln::linear(
            &normed,
            ROWS as i64,
            arch.hidden_size,
            &inputs.video_out_w,
            arch.video_row_width(),
            Some(&inputs.video_out_b),
        );
        let audio_all = adaln::linear(
            &normed,
            ROWS as i64,
            arch.hidden_size,
            &inputs.audio_out_w,
            arch.audio_latents_dim,
            Some(&inputs.audio_out_b),
        );
        assert_eq!(got.video_all, video_all);
        assert_eq!(got.audio_all, audio_all);
        // Both heads read the same stream: the two recomputed head outputs above
        // are distinct linear maps of `normed` (different widths and weights), so
        // their agreement pins the shared-input wiring.
        let mut video_logits: Vec<f32> = Vec::new();
        for &pos in INFER_OUT_POS.iter() {
            video_logits.extend_from_slice(
                &video_all[pos as usize * video_width..(pos as usize + 1) * video_width],
            );
        }
        let mut audio_logits: Vec<f32> = Vec::new();
        for &pos in AUDIO_POS.iter() {
            audio_logits.extend_from_slice(
                &audio_all[pos as usize * audio_width..(pos as usize + 1) * audio_width],
            );
        }
        for (r, &keep) in UPDATE_MASK.iter().enumerate() {
            if keep == 0 {
                for v in video_logits[r * video_width..(r + 1) * video_width].iter_mut() {
                    *v = 0.0;
                }
            }
        }
        for (r, &keep) in AUDIO_UPDATE_MASK.iter().enumerate() {
            if keep == 0 {
                for v in audio_logits[r * audio_width..(r + 1) * audio_width].iter_mut() {
                    *v = 0.0;
                }
            }
        }
        assert_eq!(got.video_logits, video_logits);
        assert_eq!(got.audio_logits, audio_logits);
    }

    #[test]
    fn final_layer_uses_inverse_indices_directly_not_combined() {
        // The final layer is single-modality: its modulation index is
        // `inverse_indices[r]` (`:744`), not the block's
        // `inverse_indices[r] * modality + tag`. Freezing the modulation to row 0
        // must therefore move the stream on the rows whose index is 1.
        let inputs = inputs();
        let base = run(&inputs, FinalLayerSelection::Indexed, false);
        let arch = DitArch::reduced();
        let h = arch.hidden_size as usize;
        let m = UNIQUE_TIMESTEPS as i64;
        let projected = adaln::adaln_project(
            &inputs.t_emb,
            m,
            arch.time_embed_dim,
            &inputs.final_adaln_w,
            arch.final_adaln_out_features(),
            &inputs.final_adaln_b,
            true,
        );
        let shift = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 0);
        let scale = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 1);
        let mut frozen = norm::rms_norm_rows(
            &inputs.stream,
            &inputs.final_norm,
            ROWS,
            h,
            arch.final_norm_eps,
        );
        let zeros = vec![0i64; ROWS];
        block::modulate_scale_shift(&mut frozen, ROWS, h, &shift, &scale, &zeros);
        assert_ne!(base.normed, frozen);
        // Row 8 has index 1 (the last row repeats row 1) while row 0 has index 0.
        let moved_rows = (0..ROWS)
            .filter(|&r| base.normed[r * h..(r + 1) * h] != frozen[r * h..(r + 1) * h])
            .count();
        assert_eq!(moved_rows, 5, "rows with inverse_indices == 1 must move");
    }
}
