//! The whole MiniMax-H3 DiT forward (P3.2-t).
//!
//! # What this slice is
//!
//! Every mechanism this file assembles already existed and was judged on its own
//! (P3.2-l rope, -m norm, -n adaln, -o refiner, -p attention, -q block, -r final
//! layer, -s dtype). P3.2-t adds no new arithmetic: it is the WIRING -- one block
//! stack of `DitArch::num_layers` layers, the token refiner ahead of it, the
//! final layer behind it, and the stream-dtype policy applied at the C++'s cast
//! points -- plus the first Rust values for the whole-forward cases
//! `l1.dit.forward_fl2va`, `l1.dit.ladder_r0..r6` and `l1.dit.ref2va`.
//!
//! Order of assembly, restated from the C++ (`minimax_h3.cpp:600-790`) and the
//! Python host twin (`h3_ref_dit.py:562 (RefDiT.__call__)-617 (RefDiT.__call__)`), which is what the goldens were
//! generated from:
//!
//! 1. `rope_freqs` from `inv_freq` and the fp32 `img_position_ids`;
//! 2. the two patch projections (fp32 ISLANDS, contract C4) followed by the
//!    per-stream cast at the scatter (`:650-658`);
//! 3. `condition_proj` on the rounded prompt embedding, then the token refiner
//!    stack on its OWN `refiner_cu_seqlens`, then `refiner_final_norm`;
//! 4. the three-way scatter into the packed stream;
//! 5. `sinusoidal_time_embed` and `combined_indices`;
//! 6. the block stack: `norm1 -> AdaLN(m) -> attention -> gated residual ->
//!    norm2 -> AdaLN(m) -> MLP -> gated residual`;
//! 7. the final layer: `final_adaln -> RMSNorm(final_norm) ->
//!    ModulateScaleShift(inverse_indices) -> video_out / audio_out ->
//!    select `infer_out_pos` / `audio_pos` -> zero the pinned mask rows`.
//!
//! # Stream dtype
//!
//! [`StreamDtype::FP32`] is the parity gate and every cast below is then the
//! identity; [`StreamDtype::BF16`] is the production stream. The casts are placed
//! at exactly the twin's `q()` call sites; the fp32 islands never round their
//! OUTPUT, and the two patch-island streams are cast separately
//! (`apply_dual_stream` semantics, invariant C4).
//!
//! # Coverage boundary
//!
//! [`DitArch::reduced`] is the only geometry this file implements, matching the
//! one the L1 goldens pin. The packed-sequence INPUTS (`x`, `audio_x`,
//! `prompt_embeds`, the position tables and the timestep partition) arrive
//! through [`DitInputs`] because MiniMax-H3 sequence packing is D1 slices
//! d/e/f/g and is not ported to Rust yet; the Rust-side judgement begins at the
//! DiT input tensors. The shipped 5376-wide geometry is deliberately absent.

use std::sync::OnceLock;

use crate::dit::{adaln, attention, block, dtype, norm, rope, DitArch, ADALN_MODALITY_NUM};
use crate::h3rand;

/// One `RefLinear` (`h3_ref_dit.py:383-399 (RefLinear)`): `y = x @ W^T + b`, weights from the
/// per-tensor H3Rand stream at the twin's scale/offset.
///
/// Every `RefLinear` in the twin draws `weight` at scale `0.05` and, when it has
/// one, `bias` at scale `0.02` with offset `0.0`; only the norm scales and the
/// q/k norms use the `(0.1, 1.0)` pair.
#[derive(Clone, Debug)]
pub struct DitLinear {
    /// `[out_features, in_features]` row-major.
    pub weight: Vec<f32>,
    /// `[out_features]`, absent for the bias-free projections.
    pub bias: Option<Vec<f32>>,
}

impl DitLinear {
    /// Build one parameter group from its checkpoint name.
    pub fn new(name: &str, out_features: i64, in_features: i64, bias: bool) -> DitLinear {
        assert!(
            out_features > 0 && in_features > 0,
            "minimax_h3 forward: linear shape must be positive"
        );
        DitLinear {
            weight: h3rand::make_param_f32(
                &format!("{name}.weight"),
                (out_features * in_features) as usize,
                0.05,
                0.0,
            ),
            bias: if bias {
                Some(h3rand::make_param_f32(
                    &format!("{name}.bias"),
                    out_features as usize,
                    0.02,
                    0.0,
                ))
            } else {
                None
            },
        }
    }

    /// `y = x @ W^T + b` over `rows` rows.
    pub fn apply(
        &self,
        input: &[f32],
        rows: usize,
        in_features: i64,
        out_features: i64,
    ) -> Vec<f32> {
        adaln::linear(
            input,
            rows as i64,
            in_features,
            &self.weight,
            out_features,
            self.bias.as_deref(),
        )
    }

    /// `RefLinear.as_bf16()` (`h3_ref_dit.py:395-398 (RefLinear)`): round the STORED
    /// parameters. Only the tensors the twin's `to_bf16_weights` names call this.
    fn round_stored_bf16(&mut self) {
        for value in self.weight.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        if let Some(bias) = self.bias.as_mut() {
            for value in bias.iter_mut() {
                *value = dtype::round_bf16(*value);
            }
        }
    }
}

/// `RefAttention` (`h3_ref_dit.py:402-430 (RefAttention)`): fused qkv -> per-head q/k RMSNorm ->
/// optional RoPE -> packed varlen non-causal attention -> out_proj.
#[derive(Clone, Debug)]
pub struct DitAttention {
    /// `attn.qkv_proj`, bias-free.
    pub qkv_proj: DitLinear,
    /// `attn.q_norm.weight`, `[head_dim]`, scale `0.1` offset `1.0`.
    pub q_norm: Vec<f32>,
    /// `attn.k_norm.weight`, `[head_dim]`, scale `0.1` offset `1.0`.
    pub k_norm: Vec<f32>,
    /// `attn.out_proj`, bias-free.
    pub out_proj: DitLinear,
}

impl DitAttention {
    fn new(name: &str, arch: &DitArch) -> DitAttention {
        let inner = arch.inner();
        DitAttention {
            qkv_proj: DitLinear::new(
                &format!("{name}.qkv_proj"),
                3 * inner,
                arch.hidden_size,
                false,
            ),
            q_norm: h3rand::make_param_f32(
                &format!("{name}.q_norm.weight"),
                arch.attention_head_dim as usize,
                0.1,
                1.0,
            ),
            k_norm: h3rand::make_param_f32(
                &format!("{name}.k_norm.weight"),
                arch.attention_head_dim as usize,
                0.1,
                1.0,
            ),
            out_proj: DitLinear::new(&format!("{name}.out_proj"), arch.hidden_size, inner, false),
        }
    }

    /// The borrowed view [`attention::attention_forward`] takes.
    pub fn layer(&self) -> attention::AttentionLayer<'_> {
        attention::AttentionLayer {
            qkv: &self.qkv_proj.weight,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            out_proj: &self.out_proj.weight,
        }
    }

    fn round_stored_bf16(&mut self) {
        self.qkv_proj.round_stored_bf16();
        self.out_proj.round_stored_bf16();
        for value in self.q_norm.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        for value in self.k_norm.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
    }
}

/// `RefMLP` (`h3_ref_dit.py:433-444 (RefMLP)`): `fc2(silu(gate) * up)`.
#[derive(Clone, Debug)]
pub struct DitMlp {
    /// `mlp.fc1`, `[2*ffn, hidden]`, bias-free.
    pub fc1: DitLinear,
    /// `mlp.fc2`, `[hidden, ffn]`, bias-free.
    pub fc2: DitLinear,
}

impl DitMlp {
    fn new(name: &str, arch: &DitArch) -> DitMlp {
        DitMlp {
            fc1: DitLinear::new(
                &format!("{name}.fc1"),
                2 * arch.ffn_hidden_size,
                arch.hidden_size,
                false,
            ),
            fc2: DitLinear::new(
                &format!("{name}.fc2"),
                arch.hidden_size,
                arch.ffn_hidden_size,
                false,
            ),
        }
    }

    fn round_stored_bf16(&mut self) {
        self.fc1.round_stored_bf16();
        self.fc2.round_stored_bf16();
    }
}

/// `RefAdalnProj` (`h3_ref_dit.py:447-467 (RefAdalnProj)`), as the single linear the chunks are
/// cut out of. The twin's `__call__` returns the `expand_ratio` chunks; the Rust
/// caller projects once and then cuts with
/// [`adaln::adaln_chunk`], which is the same buffer.
#[derive(Clone, Debug)]
pub struct DitAdaln {
    /// `adaln_proj.linear`, `[out_features, time_embed_dim]`, WITH bias.
    pub linear: DitLinear,
}

impl DitAdaln {
    fn new(name: &str, arch: &DitArch, out_features: i64) -> DitAdaln {
        DitAdaln {
            linear: DitLinear::new(
                &format!("{name}.linear"),
                out_features,
                arch.time_embed_dim,
                true,
            ),
        }
    }

    /// `AdalnProject` with the unpruned form's SiLU, plus the stream cast the
    /// twin applies to each chunk. Rounding the whole projected buffer once is
    /// elementwise the same as the twin rounding its `expand_ratio` views, which
    /// together cover the buffer.
    fn project(
        &self,
        arch: &DitArch,
        t_emb: &[f32],
        m: i64,
        out_features: i64,
        stream: dtype::StreamDtype,
    ) -> Vec<f32> {
        let bias = self
            .linear
            .bias
            .as_deref()
            .expect("minimax_h3 forward: AdaLN linear always has a bias");
        let mut projected = adaln::adaln_project(
            t_emb,
            m,
            arch.time_embed_dim,
            &self.linear.weight,
            out_features,
            bias,
            true,
        );
        stream.apply(&mut projected);
        projected
    }

    fn round_stored_bf16(&mut self) {
        self.linear.round_stored_bf16();
    }
}

/// One `token_refiner.blocks.<i>` (`h3_ref_dit.py:502-508 (RefDiT.__init__)`).
#[derive(Clone, Debug)]
pub struct DitRefinerBlock {
    /// `norm1.weight`, `[hidden]`, scale `0.1` offset `1.0`.
    pub norm1: Vec<f32>,
    /// `norm2.weight`, `[hidden]`, scale `0.1` offset `1.0`.
    pub norm2: Vec<f32>,
    /// `attn.*`.
    pub attn: DitAttention,
    /// `mlp.*`.
    pub mlp: DitMlp,
}

impl DitRefinerBlock {
    fn new(index: i64, arch: &DitArch) -> DitRefinerBlock {
        let prefix = format!("token_refiner.blocks.{index}");
        DitRefinerBlock {
            norm1: h3rand::make_param_f32(
                &format!("{prefix}.norm1.weight"),
                arch.hidden_size as usize,
                0.1,
                1.0,
            ),
            norm2: h3rand::make_param_f32(
                &format!("{prefix}.norm2.weight"),
                arch.hidden_size as usize,
                0.1,
                1.0,
            ),
            attn: DitAttention::new(&format!("{prefix}.attn"), arch),
            mlp: DitMlp::new(&format!("{prefix}.mlp"), arch),
        }
    }

    fn round_stored_bf16(&mut self) {
        for value in self.norm1.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        for value in self.norm2.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        self.attn.round_stored_bf16();
        self.mlp.round_stored_bf16();
    }
}

/// One `blocks.<i>` (`h3_ref_dit.py:510-521 (RefDiT.__init__)`): the refiner body plus the AdaLN
/// projection the refiner does not have.
#[derive(Clone, Debug)]
pub struct DitBlock {
    /// `norm1.weight`, `[hidden]`, scale `0.1` offset `1.0`.
    pub norm1: Vec<f32>,
    /// `norm2.weight`, `[hidden]`, scale `0.1` offset `1.0`.
    pub norm2: Vec<f32>,
    /// `attn.*`, driven with the RoPE table (unlike the refiner).
    pub attn: DitAttention,
    /// `mlp.*`.
    pub mlp: DitMlp,
    /// `adaln_proj.*`, `[6*hidden*3, time_embed_dim]`.
    pub adaln: DitAdaln,
}

impl DitBlock {
    fn new(index: i64, arch: &DitArch) -> DitBlock {
        let prefix = format!("blocks.{index}");
        DitBlock {
            norm1: h3rand::make_param_f32(
                &format!("{prefix}.norm1.weight"),
                arch.hidden_size as usize,
                0.1,
                1.0,
            ),
            norm2: h3rand::make_param_f32(
                &format!("{prefix}.norm2.weight"),
                arch.hidden_size as usize,
                0.1,
                1.0,
            ),
            attn: DitAttention::new(&format!("{prefix}.attn"), arch),
            mlp: DitMlp::new(&format!("{prefix}.mlp"), arch),
            adaln: DitAdaln::new(
                &format!("{prefix}.adaln_proj"),
                arch,
                arch.adaln_out_features(),
            ),
        }
    }

    fn round_stored_bf16(&mut self) {
        for value in self.norm1.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        for value in self.norm2.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        self.attn.round_stored_bf16();
        self.mlp.round_stored_bf16();
        self.adaln.round_stored_bf16();
    }
}

/// Every parameter of the reduced-geometry DiT, built by the twin's own names.
///
/// The 13 fp32 islands (`tensors::DIT_FP32_NAMES`) are exactly the fields
/// [`DitWeights::round_stored_bf16`] leaves alone: the two patch projections, the
/// two time-embedder projections and the two output heads.
#[derive(Clone, Debug)]
pub struct DitWeights {
    /// `video_patch_proj`, `[hidden, video_row_width]`, fp32 island.
    pub video_patch_proj: DitLinear,
    /// `audio_patch_proj`, `[hidden, audio_latents_dim]`, fp32 island.
    pub audio_patch_proj: DitLinear,
    /// `condition_proj`, `[hidden, text_dim]`; bf16-STORED in the stream.
    pub condition_proj: DitLinear,
    /// `time_embedder.proj_in`, fp32 island.
    pub time_proj_in: DitLinear,
    /// `time_embedder.proj_out`, fp32 island.
    pub time_proj_out: DitLinear,
    /// `rope.inv_freq`, fp32 island (
    /// `[10000 ** (-(2i)/(2L)) for i in range(L)]`, `h3_ref_dit.py:491-493 (RefDiT.__init__)`).
    pub inv_freq: Vec<f32>,
    /// `token_refiner.blocks.<i>`.
    pub refiner: Vec<DitRefinerBlock>,
    /// `token_refiner.final_norm.weight`.
    pub refiner_final_norm: Vec<f32>,
    /// `blocks.<i>`.
    pub blocks: Vec<DitBlock>,
    /// `final_layer.norm.weight`.
    pub final_norm: Vec<f32>,
    /// `final_layer.adaln_proj`, `[2*hidden, time_embed_dim]`.
    pub final_adaln: DitAdaln,
    /// `final_layer.video_out`, `[video_row_width, hidden]`, fp32 island.
    pub video_out: DitLinear,
    /// `final_layer.audio_out`, `[audio_latents_dim, hidden]`, fp32 island.
    pub audio_out: DitLinear,
}

impl DitWeights {
    /// Build the whole weight table exactly as `RefDiT.__init__`
    /// (`h3_ref_dit.py:470-523 (RefDiT)`) does, for the REDUCED geometry.
    pub fn reduced() -> DitWeights {
        Self::for_arch(&DitArch::reduced())
    }

    /// The same builder for an arbitrary arch.
    ///
    /// Added by P4.2-c7: the pipeline has to compose the DiT with the encoder
    /// and the two VAEs, and the corpus' reduced fixtures were designed
    /// independently (the DiT's `latents_dim` 8 vs the video decoder's
    /// `in_channels` 4, its `audio_latents_dim` 6 vs the audio decoder's
    /// `num_mels` 16). Composing them for real needs ONE consistent geometry, so
    /// the builder has to take the arch instead of hard-coding the reduced one.
    /// `reduced()` keeps the old behaviour byte for byte.
    pub fn for_arch(arch: &DitArch) -> DitWeights {
        let hidden = arch.hidden_size as usize;
        let length = arch.rope_inv_freq_len;
        let inv_freq = (0..length)
            .map(|i| {
                let exponent = -(2.0 * i as f64) / (2.0 * length as f64);
                10000.0_f64.powf(exponent) as f32
            })
            .collect();
        DitWeights {
            video_patch_proj: DitLinear::new(
                "video_patch_proj",
                arch.hidden_size,
                arch.video_row_width(),
                true,
            ),
            audio_patch_proj: DitLinear::new(
                "audio_patch_proj",
                arch.hidden_size,
                arch.audio_latents_dim,
                true,
            ),
            condition_proj: DitLinear::new("condition_proj", arch.hidden_size, arch.text_dim, true),
            time_proj_in: DitLinear::new(
                "time_embedder.proj_in",
                arch.time_embed_hidden_size,
                arch.timestep_input_dim,
                true,
            ),
            time_proj_out: DitLinear::new(
                "time_embedder.proj_out",
                arch.time_embed_dim,
                arch.time_embed_hidden_size,
                true,
            ),
            inv_freq,
            refiner: (0..arch.token_refiner_num_layers)
                .map(|i| DitRefinerBlock::new(i, arch))
                .collect(),
            refiner_final_norm: h3rand::make_param_f32(
                "token_refiner.final_norm.weight",
                hidden,
                0.1,
                1.0,
            ),
            blocks: (0..arch.num_layers)
                .map(|i| DitBlock::new(i, arch))
                .collect(),
            final_norm: h3rand::make_param_f32("final_layer.norm.weight", hidden, 0.1, 1.0),
            final_adaln: DitAdaln::new(
                "final_layer.adaln_proj",
                arch,
                arch.final_adaln_out_features(),
            ),
            video_out: DitLinear::new(
                "final_layer.video_out",
                arch.video_row_width(),
                arch.hidden_size,
                true,
            ),
            audio_out: DitLinear::new(
                "final_layer.audio_out",
                arch.audio_latents_dim,
                arch.hidden_size,
                true,
            ),
        }
    }

    /// `RefDiT.to_bf16_weights` (`h3_ref_dit.py:523-540 (RefDiT.to_bf16_weights)`): round every
    /// bf16-STORED parameter and leave the fp32 islands alone.
    ///
    /// This is one of the two halves of the bf16 policy; the other is the
    /// activation stream ([`StreamDtype`]). The mutation that drops it is pinned
    /// by `bf16_stream_is_load_bearing` in the oracle.
    pub fn round_stored_bf16(&mut self) {
        self.condition_proj.round_stored_bf16();
        for layer in self.refiner.iter_mut() {
            layer.round_stored_bf16();
        }
        for value in self.refiner_final_norm.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        for layer in self.blocks.iter_mut() {
            layer.round_stored_bf16();
        }
        for value in self.final_norm.iter_mut() {
            *value = dtype::round_bf16(*value);
        }
        self.final_adaln.round_stored_bf16();
    }
}

/// The DiT input tensors of one packed sequence (`MiniMaxH3DitInputs`).
///
/// Every slice is the exact array the twin's `RefDiT.__call__` receives; the
/// packing that produced them is D1 and is not ported here (see the module doc).
#[derive(Clone, Copy, Debug)]
pub struct DitInputs<'a> {
    /// `x`, `[seq_len, video_row_width]` fp32 (the twin's `[1, S, W]` flat).
    pub x: &'a [f32],
    /// `audio_x`, `[seq_len, audio_latents_dim]` fp32.
    pub audio_x: &'a [f32],
    /// `img_position_ids`, `[seq_len * 3]` fp32 (the MODEL-facing narrowing; the
    /// fp64 grid is the packing artifact and is not read here).
    pub img_position_ids: &'a [f32],
    /// `unique_timesteps`, `[num_unique]` fp32.
    pub unique_timesteps: &'a [f32],
    /// `inverse_indices`, `[seq_len]`.
    pub inverse_indices: &'a [i64],
    /// `update_mask`, `[img_pos.len()]`: 0 zeroes the selected video row.
    pub update_mask: &'a [i64],
    /// `token_tags`, `[seq_len]`; `-1` padding folds to modality 0.
    pub token_tags: &'a [i64],
    /// `prompt_embeds`, `[text_pos.len(), text_dim]` fp32.
    pub prompt_embeds: &'a [f32],
    /// `img_pos`, `[num_img]`.
    pub img_pos: &'a [i64],
    /// `audio_pos`, `[num_audio]`.
    pub audio_pos: &'a [i64],
    /// `text_pos`, `[num_text]`.
    pub text_pos: &'a [i64],
    /// `infer_out_pos`: the `video_all` rows the final layer emits.
    pub infer_out_pos: &'a [i64],
    /// `cu_seqlens`, the MAIN packed document bounds.
    pub cu_seqlens: &'a [i64],
    /// `refiner_cu_seqlens`, the refiner's OWN table.
    pub refiner_cu_seqlens: &'a [i64],
    /// `audio_update_mask`, present only on the ref2va path.
    pub audio_update_mask: Option<&'a [i64]>,
}

/// The whole-forward wiring variants, used by the candidate emitter's
/// constructive mutations.
///
/// The reference path passes [`DitForwardMutation::None`]. The variants exist so
/// the oracle's `--mutation` modes push a wrong WIRING through the very same
/// forward code and show the wiring is load-bearing; nothing in the crate
/// instantiates them outside tests and the emitter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DitForwardMutation {
    /// The C++ order (`minimax_h3.cpp:600-790`).
    None,
    /// The documented DEFECT: the final layer's after-selection mask zeroing is
    /// skipped (`skip_mask_out_condition = true`, `minimax_h3.cpp:772`), so the
    /// pinned condition rows keep their head values.
    SkipFinalMaskZero,
    /// The documented DEFECT: the token refiner runs AFTER the block stack on the
    /// post-block stream instead of before it on the text embedding
    /// (`minimax_h3.cpp:608-639` runs it before the stack).
    RefinerAfterBlocks,
}

impl DitForwardMutation {
    /// The CLI name of this variant.
    pub const fn name(self) -> &'static str {
        match self {
            DitForwardMutation::None => "none",
            DitForwardMutation::SkipFinalMaskZero => "forward-skip-final-mask-zero",
            DitForwardMutation::RefinerAfterBlocks => "forward-refiner-after-blocks",
        }
    }

    /// Parse a CLI name.
    pub fn parse(text: &str) -> Option<DitForwardMutation> {
        match text {
            "none" => Some(DitForwardMutation::None),
            "forward-skip-final-mask-zero" => Some(DitForwardMutation::SkipFinalMaskZero),
            "forward-refiner-after-blocks" => Some(DitForwardMutation::RefinerAfterBlocks),
            _ => None,
        }
    }
}

/// The two output heads after selection and mask zeroing, flattened
/// (`MiniMaxH3DitOutputs::video_logits` / `::audio_logits`).
#[derive(Clone, Debug, PartialEq)]
pub struct DitForwardOutput {
    /// `[infer_out_pos.len() * video_row_width]`.
    pub video: Vec<f32>,
    /// `[audio_pos.len() * audio_latents_dim]`.
    pub audio: Vec<f32>,
}

/// Gather `positions.len()` rows of width `width` from a `[rows, width]` buffer.
fn gather_rows(source: &[f32], positions: &[i64], width: usize, what: &str) -> Vec<f32> {
    let mut out = vec![0.0f32; positions.len() * width];
    for (r, &position) in positions.iter().enumerate() {
        assert!(
            position >= 0 && (position as usize + 1) * width <= source.len(),
            "minimax_h3 forward: {what} position {position} is out of range"
        );
        let start = position as usize * width;
        out[r * width..(r + 1) * width].copy_from_slice(&source[start..start + width]);
    }
    out
}

/// `MlpForward` (`minimax_h3.cpp:294-311`): `fc1 -> silu(gate) * up -> fc2`.
///
/// Byte-for-byte the same construction as `block`'s and `refiner`'s private
/// copies; this module keeps its own so no judged slice is re-homed.
fn mlp_forward(arch: &DitArch, layer: &DitMlp, input: &[f32], rows: usize) -> Vec<f32> {
    let ffn = arch.ffn_hidden_size as usize;
    let hidden = layer
        .fc1
        .apply(input, rows, arch.hidden_size, 2 * arch.ffn_hidden_size);
    let mut act = vec![0.0f32; rows * ffn];
    for r in 0..rows {
        let src = &hidden[r * 2 * ffn..(r + 1) * 2 * ffn];
        let dst = &mut act[r * ffn..(r + 1) * ffn];
        for i in 0..ffn {
            // `dst[i] = Silu(src[i]) * src[ffn + i];`
            dst[i] = adaln::silu(src[i]) * src[ffn + i];
        }
    }
    layer
        .fc2
        .apply(&act, rows, arch.ffn_hidden_size, arch.hidden_size)
}

/// The token refiner stack (`minimax_h3.cpp:608-639`; twin `h3_ref_dit.py:573-580 (RefDiT.__call__)`).
///
/// Pre-norm attention with a residual, then pre-norm MLP with a residual, on the
/// refiner's OWN `cu_seqlens` and with NO AdaLN and NO RoPE, then the final norm.
/// Every activation the twin wraps in `q()` is cast here.
fn refiner_stack(
    arch: &DitArch,
    weights: &DitWeights,
    input: &[f32],
    rows: usize,
    cu_seqlens: &[i64],
    stream: dtype::StreamDtype,
    sp: Option<&crate::dit::sp::SpContext<'_>>,
) -> Vec<f32> {
    let hidden_size = arch.hidden_size as usize;
    let width = rows * hidden_size;
    let mut hidden = input[..width].to_vec();
    for layer in &weights.refiner {
        // `q(rms_norm(text_embed, norm1))`
        let mut normed =
            norm::rms_norm_rows(&hidden, &layer.norm1, rows, hidden_size, arch.norm_eps);
        stream.apply(&mut normed);
        // `q(attn(...))` -- no RoPE table at the refiner call site.
        let mut attn = match sp {
            Some(sp) => crate::dit::sp::sp_attention_forward(
                arch,
                &layer.attn.layer(),
                &normed,
                rows,
                None,
                cu_seqlens,
                sp,
            )
            .expect("minimax_h3 forward: the Ulysses refiner attention must fit the geometry"),
            None => attention::attention_forward(
                arch,
                &layer.attn.layer(),
                &normed,
                rows,
                None,
                cu_seqlens,
                attention::SegmentMask::None,
            ),
        };
        stream.apply(&mut attn);
        for i in 0..width {
            // `text_embed = q(text_embed + attn)`
            hidden[i] += attn[i];
        }
        stream.apply(&mut hidden);

        let mut normed =
            norm::rms_norm_rows(&hidden, &layer.norm2, rows, hidden_size, arch.norm_eps);
        stream.apply(&mut normed);
        let mut mlp = mlp_forward(arch, &layer.mlp, &normed, rows);
        stream.apply(&mut mlp);
        for i in 0..width {
            hidden[i] += mlp[i];
        }
        stream.apply(&mut hidden);
    }
    let mut out = norm::rms_norm_rows(
        &hidden,
        &weights.refiner_final_norm,
        rows,
        hidden_size,
        arch.final_norm_eps,
    );
    stream.apply(&mut out);
    out
}

/// One DiT block (`minimax_h3.cpp:707-730`; twin `h3_ref_dit.py:589-603 (RefDiT.__call__)`) with
/// the stream casts at the twin's `q()` sites.
#[allow(clippy::too_many_arguments)]
fn block_stream(
    arch: &DitArch,
    layer: &DitBlock,
    hidden: &mut [f32],
    rows: usize,
    t_emb: &[f32],
    m: i64,
    freqs: &[f32],
    cu_seqlens: &[i64],
    combined: &[i64],
    stream: dtype::StreamDtype,
    sp: Option<&crate::dit::sp::SpContext<'_>>,
) {
    let hidden_size = arch.hidden_size as usize;
    let projected = layer
        .adaln
        .project(arch, t_emb, m, arch.adaln_out_features(), stream);
    let chunk = |index: i64| {
        adaln::adaln_chunk(
            &projected,
            m,
            ADALN_MODALITY_NUM,
            arch.hidden_size,
            6,
            index,
        )
    };

    // `h = q(rms_norm(hidden, norm1))`, then the attention sub-layer.
    let mut normed = norm::rms_norm_rows(hidden, &layer.norm1, rows, hidden_size, arch.norm_eps);
    stream.apply(&mut normed);
    block::modulate_scale_shift(
        &mut normed,
        rows,
        hidden_size,
        &chunk(0),
        &chunk(1),
        combined,
    );
    stream.apply(&mut normed);
    let mut attn = match sp {
        Some(sp) => crate::dit::sp::sp_attention_forward(
            arch,
            &layer.attn.layer(),
            &normed,
            rows,
            Some(freqs),
            cu_seqlens,
            sp,
        )
        .expect("minimax_h3 forward: the Ulysses attention must fit the geometry"),
        None => attention::attention_forward(
            arch,
            &layer.attn.layer(),
            &normed,
            rows,
            Some(freqs),
            cu_seqlens,
            attention::SegmentMask::None,
        ),
    };
    stream.apply(&mut attn);
    // `hidden = q(modulate_gate(residual, gate_msa, attn, combined))`, in place so
    // the residual the twin saved is exactly the pre-sublayer stream.
    block::modulate_gate(hidden, rows, hidden_size, &chunk(2), &attn, combined);
    stream.apply(hidden);

    // `h = q(rms_norm(hidden, norm2))`, then the MLP sub-layer.
    let mut normed = norm::rms_norm_rows(hidden, &layer.norm2, rows, hidden_size, arch.norm_eps);
    stream.apply(&mut normed);
    block::modulate_scale_shift(
        &mut normed,
        rows,
        hidden_size,
        &chunk(3),
        &chunk(4),
        combined,
    );
    stream.apply(&mut normed);
    let mut mlp = mlp_forward(arch, &layer.mlp, &normed, rows);
    stream.apply(&mut mlp);
    block::modulate_gate(hidden, rows, hidden_size, &chunk(5), &mlp, combined);
    stream.apply(hidden);
}

/// Assert the three modality position tables are pairwise disjoint.
///
/// The twin scatters them with `np.add.at`, which only differs from an assignment
/// when two positions coincide; the packed builder guarantees they do not, and
/// this assertion is what lets the Rust scatter be an assignment.
fn assert_positions_disjoint(text_pos: &[i64], img_pos: &[i64], audio_pos: &[i64], seq_len: usize) {
    let mut seen = vec![false; seq_len];
    for (what, positions) in [
        ("text_pos", text_pos),
        ("img_pos", img_pos),
        ("audio_pos", audio_pos),
    ] {
        for &position in positions {
            assert!(
                position >= 0 && (position as usize) < seq_len,
                "minimax_h3 forward: {what} position {position} is out of range"
            );
            assert!(
                !seen[position as usize],
                "minimax_h3 forward: {what} shares a stream row with another modality"
            );
            seen[position as usize] = true;
        }
    }
}

/// The final layer's ROW-LOCAL half, for both entry points.
///
/// The AdaLN projection and its two chunks come from `t_emb`/`m` and are replicated under
/// Ulysses; the RMSNorm, the modulation and the two output projections are row-local, so the
/// sharded entry point runs them on its own rows and passes its own slice of
/// `inverse_indices` (the AdaLN row index travels WITH the rows, like the position table).
/// The SELECTION is deliberately not here: it is defined over the global row order and is
/// what the sharded path has to gather.
#[allow(clippy::too_many_arguments)]
fn final_layer_rows(
    arch: &DitArch,
    weights: &DitWeights,
    hidden: &[f32],
    rows: usize,
    inverse_indices: &[i64],
    t_emb: &[f32],
    m: i64,
    stream: dtype::StreamDtype,
) -> (Vec<f32>, Vec<f32>) {
    let hidden_size = arch.hidden_size as usize;
    // The final layer.
    let projected =
        weights
            .final_adaln
            .project(arch, t_emb, m, arch.final_adaln_out_features(), stream);
    let final_shift = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 0);
    let final_scale = adaln::adaln_chunk(&projected, m, 1, arch.hidden_size, 2, 1);
    let mut normed = norm::rms_norm_rows(
        hidden,
        &weights.final_norm,
        rows,
        hidden_size,
        arch.final_norm_eps,
    );
    stream.apply(&mut normed);
    block::modulate_scale_shift(
        &mut normed,
        rows,
        hidden_size,
        &final_shift,
        &final_scale,
        inverse_indices,
    );
    stream.apply(&mut normed);
    let video_all =
        weights
            .video_out
            .apply(&normed, rows, arch.hidden_size, arch.video_row_width());
    let audio_all =
        weights
            .audio_out
            .apply(&normed, rows, arch.hidden_size, arch.audio_latents_dim);

    (video_all, audio_all)
}

/// The REPLICATED prefix of the whole forward, for both entry points.
///
/// Embeddings, the token refiner, the three-way scatter into the packed rows and the AdaLN
/// inputs. Under Ulysses these run on EVERY rank: the vendored upstream states that text
/// refinement runs on replicated rows before `sp_prepare`
/// (`minimax_h3_transformer.py:651 (MiniMaxH3TokenRefinerBlock)`, with the SP plan at `:915`/`:932`/`:939`), and it warns
/// that applying Ulysses there would all-to-all an unsharded sequence while keeping the
/// packed `cu_seqlens`. Split out by the P5.4 forward slice so `forward_sharded` runs the
/// same code instead of a second copy of it.
struct PackedStage {
    hidden: Vec<f32>,
    freqs: Vec<f32>,
    combined: Vec<i64>,
    t_emb: Vec<f32>,
    m: i64,
}

fn packed_stage(
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
) -> PackedStage {
    let rows = inputs.inverse_indices.len();
    let hidden_size = arch.hidden_size as usize;
    let video_width = arch.video_row_width() as usize;
    let audio_width = arch.audio_latents_dim as usize;
    let num_text = inputs.text_pos.len();
    let num_img = inputs.img_pos.len();
    let num_audio = inputs.audio_pos.len();
    // `rope_freqs`: the model-facing fp32 positions, so the narrowing inside
    // `rope::rope_freqs` is the identity here and the multiplication stays fp32.
    let positions_f64: Vec<f64> = inputs.img_position_ids[..rows * 3]
        .iter()
        .map(|&value| value as f64)
        .collect();
    let freqs = rope::rope_freqs(&positions_f64, rows, &weights.inv_freq);

    // `_embed`: the two patch projections are fp32 ISLANDS, and each stream is
    // cast SEPARATELY at its own scatter (`minimax_h3.cpp:650-658`).
    let gathered = gather_rows(inputs.x, inputs.img_pos, video_width, "img_pos");
    let mut video_embed = weights.video_patch_proj.apply(
        &gathered,
        num_img,
        arch.video_row_width(),
        arch.hidden_size,
    );
    stream.apply(&mut video_embed);
    let gathered = gather_rows(inputs.audio_x, inputs.audio_pos, audio_width, "audio_pos");
    let mut audio_embed = weights.audio_patch_proj.apply(
        &gathered,
        num_audio,
        arch.audio_latents_dim,
        arch.hidden_size,
    );
    stream.apply(&mut audio_embed);

    // `text_embed = q(condition_proj(q(prompt_embeds)))`, then the refiner.
    let mut prompt = inputs.prompt_embeds.to_vec();
    stream.apply(&mut prompt);
    let mut text_embed =
        weights
            .condition_proj
            .apply(&prompt, num_text, arch.text_dim, arch.hidden_size);
    stream.apply(&mut text_embed);
    let refiner_after_blocks = mutation == DitForwardMutation::RefinerAfterBlocks;
    if !refiner_after_blocks {
        text_embed = refiner_stack(
            arch,
            weights,
            &text_embed,
            num_text,
            inputs.refiner_cu_seqlens,
            stream,
            None,
        );
    }

    // The three-way scatter (`np.add.at`, disjoint by construction).
    let mut hidden = vec![0.0f32; rows * hidden_size];
    let mut scatter = |positions: &[i64], source: &[f32]| {
        for (r, &position) in positions.iter().enumerate() {
            let start = position as usize * hidden_size;
            hidden[start..start + hidden_size]
                .copy_from_slice(&source[r * hidden_size..(r + 1) * hidden_size]);
        }
    };
    scatter(inputs.text_pos, &text_embed);
    scatter(inputs.img_pos, &video_embed);
    scatter(inputs.audio_pos, &audio_embed);

    // `t_emb` and the modality index row.
    let t_emb = adaln::sinusoidal_time_embed(
        arch,
        inputs.unique_timesteps,
        &weights.time_proj_in.weight,
        weights.time_proj_in.bias.as_deref().expect("proj_in bias"),
        &weights.time_proj_out.weight,
        weights
            .time_proj_out
            .bias
            .as_deref()
            .expect("proj_out bias"),
    );
    let m = inputs.unique_timesteps.len() as i64;
    let combined = adaln::combined_indices(
        inputs.inverse_indices,
        inputs.token_tags,
        ADALN_MODALITY_NUM,
    );

    PackedStage {
        hidden,
        freqs,
        combined,
        t_emb,
        m,
    }
}

/// The sharded half of the whole forward: ONE rank of a Ulysses run.
///
/// The replicated prefix ([`packed_stage`]) runs on every rank -- embeddings, conditioning
/// and the token refiner are replicated by upstream design (`minimax_h3_transformer.py:651 (MiniMaxH3TokenRefinerBlock)`).
/// From the packed rows on, the work is this rank's own: its row span of the block stream,
/// its slice of the position table and of the AdaLN row index, and the final layer's
/// row-local half.
///
/// The final layer's SELECTION is deliberately NOT applied here: it is defined over the
/// GLOBAL row order, so the returned `(video, audio)` are this rank's rows of the
/// pre-selection outputs, which [`select_sharded_output`] gathers from every rank.
///
/// The `RefinerAfterBlocks` defect arm is refused rather than mis-wired: it consumes the
/// post-block stream's text rows, which are not this rank's to own under USP.
pub fn forward_sharded(
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
    sp: &crate::dit::sp::SpContext<'_>,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let rows = inputs.inverse_indices.len();
    if sp.rows() != rows {
        return Err(format!(
            "minimax_h3 forward: the context carries {} row(s) but the packed stream has {rows}",
            sp.rows()
        ));
    }
    if mutation == DitForwardMutation::RefinerAfterBlocks {
        return Err(
            "minimax_h3 forward: the RefinerAfterBlocks arm is not wired for the Ulysses path"
                .to_string(),
        );
    }
    let hidden_size = arch.hidden_size as usize;
    let rot_dim = arch.rope_rot_dim() as usize;
    let world = sp.world();
    let rank = sp.rank();
    let spans = crate::dit::sp::split_rows(rows, world)?;
    let (start, end) = spans[rank];
    let own_rows = end - start;

    let PackedStage {
        hidden,
        freqs,
        combined,
        t_emb,
        m,
    } = packed_stage(arch, weights, inputs, stream, mutation);

    // The three things that travel WITH the rows: the rows, the position table and the AdaLN
    // row index. `cu_seqlens` stays global, which is the whole point of the exchange.
    let mut local_hidden = hidden[start * hidden_size..end * hidden_size].to_vec();
    let local_freqs = crate::dit::sp::local_rope_table(&freqs, rows, rot_dim, world, rank)?;
    let local_combined = combined[start..end].to_vec();
    let local_inverse = inputs.inverse_indices[start..end].to_vec();

    for layer in &weights.blocks {
        block_stream(
            arch,
            layer,
            &mut local_hidden,
            own_rows,
            &t_emb,
            m,
            &local_freqs,
            inputs.cu_seqlens,
            &local_combined,
            stream,
            Some(sp),
        );
    }

    Ok(final_layer_rows(
        arch,
        weights,
        &local_hidden,
        own_rows,
        &local_inverse,
        &t_emb,
        m,
        stream,
    ))
}

/// Gather the selected rows of a sharded forward, the way the single machine produces them.
///
/// Each shard is one rank's `[own_rows, width]` output from [`forward_sharded`], in rank
/// order. The selection (`infer_out_pos` for video, `audio_pos` for audio) is over the GLOBAL
/// packed rows, so this is the explicit gather the sharded path needs; the pinned-row zeroing
/// that follows is row-local and is applied here, after the selection, exactly as `forward`
/// does it.
pub fn select_sharded_output(
    video_shards: &[Vec<f32>],
    audio_shards: &[Vec<f32>],
    inputs: &DitInputs<'_>,
    arch: &DitArch,
    mutation: DitForwardMutation,
) -> Result<DitForwardOutput, String> {
    let rows = inputs.inverse_indices.len();
    let video_width = arch.video_row_width() as usize;
    let audio_width = arch.audio_latents_dim as usize;
    let video_selected: Vec<usize> = inputs.infer_out_pos.iter().map(|&p| p as usize).collect();
    let audio_selected: Vec<usize> = inputs.audio_pos.iter().map(|&p| p as usize).collect();
    let mut video =
        crate::dit::sp::gather_selected_rows(video_shards, rows, video_width, &video_selected)?;
    let mut audio =
        crate::dit::sp::gather_selected_rows(audio_shards, rows, audio_width, &audio_selected)?;
    if mutation != DitForwardMutation::SkipFinalMaskZero {
        for (r, &keep) in inputs
            .update_mask
            .iter()
            .enumerate()
            .take(video.len() / video_width)
        {
            if keep == 0 {
                for value in video[r * video_width..(r + 1) * video_width].iter_mut() {
                    *value = 0.0;
                }
            }
        }
        if let Some(mask) = inputs.audio_update_mask {
            for (r, &keep) in mask.iter().enumerate().take(audio.len() / audio_width) {
                if keep == 0 {
                    for value in audio[r * audio_width..(r + 1) * audio_width].iter_mut() {
                        *value = 0.0;
                    }
                }
            }
        }
    }
    Ok(DitForwardOutput { video, audio })
}

/// The whole DiT forward: `RefDiT.__call__` (`h3_ref_dit.py:562 (RefDiT.__call__)-617 (RefDiT.__call__)`), assembled
/// from the judged slices.
///
/// `stream` is the activation dtype policy; pass [`dtype::StreamDtype::FP32`] for
/// the parity gate and [`dtype::StreamDtype::BF16`] for the production stream
/// (which only has an effect together with [`DitWeights::round_stored_bf16`]).
///
/// Panics if a buffer is too short for the declared geometry or if a position
/// table is inconsistent with `inverse_indices`.
pub fn forward(
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
) -> DitForwardOutput {
    let rows = inputs.inverse_indices.len();
    let hidden_size = arch.hidden_size as usize;
    let video_width = arch.video_row_width() as usize;
    let audio_width = arch.audio_latents_dim as usize;
    let num_text = inputs.text_pos.len();
    let _num_img = inputs.img_pos.len();
    let _num_audio = inputs.audio_pos.len();
    assert!(rows > 0, "minimax_h3 forward: the packed stream is empty");
    assert!(
        inputs.x.len() >= rows * video_width,
        "minimax_h3 forward: x does not hold seq_len * video_row_width elements"
    );
    assert!(
        inputs.audio_x.len() >= rows * audio_width,
        "minimax_h3 forward: audio_x does not hold seq_len * audio_latents_dim elements"
    );
    assert_eq!(
        inputs.prompt_embeds.len(),
        num_text * arch.text_dim as usize,
        "minimax_h3 forward: prompt_embeds does not hold num_text * text_dim elements"
    );
    assert!(
        inputs.img_position_ids.len() >= rows * 3,
        "minimax_h3 forward: img_position_ids does not hold seq_len * 3 positions"
    );
    assert!(
        inputs.token_tags.len() >= rows,
        "minimax_h3 forward: token_tags is shorter than the packed stream"
    );
    assert!(
        inputs.update_mask.len() >= inputs.infer_out_pos.len(),
        "minimax_h3 forward: update_mask is shorter than the selected video rows"
    );
    if let Some(mask) = inputs.audio_update_mask {
        assert!(
            mask.len() >= inputs.audio_pos.len(),
            "minimax_h3 forward: audio_update_mask is shorter than the selected audio rows"
        );
    }
    assert_positions_disjoint(inputs.text_pos, inputs.img_pos, inputs.audio_pos, rows);

    let PackedStage {
        mut hidden,
        freqs,
        combined,
        t_emb,
        m,
    } = packed_stage(arch, weights, inputs, stream, mutation);
    // The mutated wiring consumes the post-block stream's text rows, so the entry point
    // still needs to know which order the refiner ran in.
    let refiner_after_blocks = mutation == DitForwardMutation::RefinerAfterBlocks;

    // The block stack.
    for layer in &weights.blocks {
        block_stream(
            arch,
            layer,
            &mut hidden,
            rows,
            &t_emb,
            m,
            &freqs,
            inputs.cu_seqlens,
            &combined,
            stream,
            None,
        );
    }

    // The mutated wiring: the refiner consumes the post-block stream's text rows.
    if refiner_after_blocks {
        let refined = refiner_stack(
            arch,
            weights,
            &hidden[..num_text * hidden_size],
            num_text,
            inputs.refiner_cu_seqlens,
            stream,
            None,
        );
        hidden[..num_text * hidden_size].copy_from_slice(&refined);
    }

    let (video_all, audio_all) = final_layer_rows(
        arch,
        weights,
        &hidden,
        rows,
        inputs.inverse_indices,
        &t_emb,
        m,
        stream,
    );
    // Selection, then the pinned-row zeroing the `SkipFinalMaskZero` defect drops.
    let mut video_all = gather_rows(
        &video_all,
        inputs.infer_out_pos,
        video_width,
        "infer_out_pos",
    );
    let mut audio_all = gather_rows(&audio_all, inputs.audio_pos, audio_width, "audio_pos");
    if mutation != DitForwardMutation::SkipFinalMaskZero {
        for (r, &keep) in inputs
            .update_mask
            .iter()
            .enumerate()
            .take(video_all.len() / video_width)
        {
            if keep == 0 {
                for value in video_all[r * video_width..(r + 1) * video_width].iter_mut() {
                    *value = 0.0;
                }
            }
        }
        if let Some(mask) = inputs.audio_update_mask {
            for (r, &keep) in mask.iter().enumerate().take(audio_all.len() / audio_width) {
                if keep == 0 {
                    for value in audio_all[r * audio_width..(r + 1) * audio_width].iter_mut() {
                        *value = 0.0;
                    }
                }
            }
        }
    }
    DitForwardOutput {
        video: video_all,
        audio: audio_all,
    }
}

/// Which execution backend [`forward_auto`] dispatches to.
///
/// Mirrors [`attention::AttentionBackend`]'s shape: one enum, one environment variable, one
/// cached read, and a pure parser so the choice is testable without touching the process
/// environment. The difference from the attention switch is deliberate: `forward` does not
/// return a `Result`, so a device failure is a NAMED PANIC rather than a silent host
/// fallback.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DitBackend {
    /// The pure-Rust host [`forward`]: the default and the rollback target.
    Host,
    /// The assembled device forward ([`crate::dit::forward_device::forward_device`]),
    /// available only when the `cuda-exec` feature is built in.
    Device,
}

/// Environment variable that selects the run-time backend.
///
/// Read exactly once per process (see [`dit_backend`]); any value other than `device` means
/// [`DitBackend::Host`], so a typo cannot silently change the execution path.
pub const DIT_BACKEND_ENV: &str = "MXH3_DIT_BACKEND";

/// Parse an `MXH3_DIT_BACKEND` value. Pure, so it is testable without touching the process
/// environment.
pub fn backend_from_env_value(value: Option<&str>) -> DitBackend {
    match value {
        Some("device") => DitBackend::Device,
        _ => DitBackend::Host,
    }
}

/// The backend selected by `MXH3_DIT_BACKEND`, read once per process.
///
/// Caching in a `OnceLock` is deliberate: the choice must not flip halfway through a forward
/// pass. Rollback needs no rebuild -- unset the variable (or set it to `host`) and the next
/// process runs the host arm.
pub fn dit_backend() -> DitBackend {
    static CHOICE: OnceLock<DitBackend> = OnceLock::new();
    *CHOICE.get_or_init(|| backend_from_env_value(std::env::var(DIT_BACKEND_ENV).ok().as_deref()))
}

/// The dispatch itself, on an explicit backend so both arms are testable deterministically.
///
/// [`DitBackend::Host`] is exactly [`forward`]. [`DitBackend::Device`] calls the assembled
/// device forward; with the `cuda-exec` feature off it is a NAMED PANIC mentioning the
/// feature, never a silent host fallback.
#[allow(clippy::too_many_arguments)]
pub fn forward_with_backend(
    backend: DitBackend,
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
) -> DitForwardOutput {
    match backend {
        DitBackend::Host => forward(arch, weights, inputs, stream, mutation),
        DitBackend::Device => {
            #[cfg(feature = "cuda-exec")]
            {
                crate::dit::forward_device::forward_device(arch, weights, inputs, stream, mutation)
                    .unwrap_or_else(|reason| {
                        panic!("minimax_h3 forward: the device backend failed: {reason}")
                    })
            }
            #[cfg(not(feature = "cuda-exec"))]
            {
                panic!(
                    "minimax_h3 forward: {DIT_BACKEND_ENV} selected the device backend, but this \
                     build was built without feature cuda-exec; rebuild with --features \
                     cuda-exec or unset {DIT_BACKEND_ENV}"
                )
            }
        }
    }
}

/// The whole DiT forward, dispatching on `MXH3_DIT_BACKEND`.
///
/// Reads the environment ONCE per process, prints exactly `BACKEND host` or `BACKEND device`
/// so the log proves which arm ran, and then runs [`forward_with_backend`]. The host arm is
/// byte-for-byte [`forward`]; the device arm's failure is a named panic, not a fallback.
#[allow(clippy::too_many_arguments)]
pub fn forward_auto(
    arch: &DitArch,
    weights: &DitWeights,
    inputs: &DitInputs<'_>,
    stream: dtype::StreamDtype,
    mutation: DitForwardMutation,
) -> DitForwardOutput {
    let backend = dit_backend();
    match backend {
        DitBackend::Host => println!("BACKEND host"),
        DitBackend::Device => println!("BACKEND device"),
    }
    forward_with_backend(backend, arch, weights, inputs, stream, mutation)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal but VALID packed sequence: 2 text rows, 2 video rows (one
    /// pinned condition row and one target), 2 audio rows and 2 padding rows.
    /// The three modality tables are disjoint and `cu_seqlens` splits the used
    /// span from the padding, exactly as `h3_ref_pack.packed_sequence_fl2va`
    /// does at the 2x3 geometry.
    struct Synthetic {
        x: Vec<f32>,
        audio_x: Vec<f32>,
        img_position_ids: Vec<f32>,
        unique_timesteps: Vec<f32>,
        inverse_indices: Vec<i64>,
        update_mask: Vec<i64>,
        token_tags: Vec<i64>,
        prompt_embeds: Vec<f32>,
        img_pos: Vec<i64>,
        audio_pos: Vec<i64>,
        text_pos: Vec<i64>,
        infer_out_pos: Vec<i64>,
        cu_seqlens: Vec<i64>,
        refiner_cu_seqlens: Vec<i64>,
    }

    const ROWS: usize = 8;
    const VIDEO_WIDTH: usize = 32;
    const AUDIO_WIDTH: usize = 6;

    fn synthetic() -> Synthetic {
        let mut values = crate::h3rand::h3_rand_f32("dit.forward.test.values", 4096);
        let mut take = |count: usize| -> Vec<f32> {
            let out = values.drain(..count).collect();
            out
        };
        Synthetic {
            x: take(ROWS * VIDEO_WIDTH),
            audio_x: take(ROWS * AUDIO_WIDTH),
            img_position_ids: take(ROWS * 3),
            unique_timesteps: vec![0.4],
            inverse_indices: vec![0; ROWS],
            update_mask: vec![0, 1],
            token_tags: vec![1, 1, 0, 0, 2, 2, -1, -1],
            prompt_embeds: take(2 * 24),
            img_pos: vec![2, 3],
            audio_pos: vec![4, 5],
            text_pos: vec![0, 1],
            infer_out_pos: vec![2, 3],
            cu_seqlens: vec![0, 6, ROWS as i64],
            refiner_cu_seqlens: vec![0, 2, 2],
        }
    }

    impl Synthetic {
        fn inputs(&self) -> DitInputs<'_> {
            DitInputs {
                x: &self.x,
                audio_x: &self.audio_x,
                img_position_ids: &self.img_position_ids,
                unique_timesteps: &self.unique_timesteps,
                inverse_indices: &self.inverse_indices,
                update_mask: &self.update_mask,
                token_tags: &self.token_tags,
                prompt_embeds: &self.prompt_embeds,
                img_pos: &self.img_pos,
                audio_pos: &self.audio_pos,
                text_pos: &self.text_pos,
                infer_out_pos: &self.infer_out_pos,
                cu_seqlens: &self.cu_seqlens,
                refiner_cu_seqlens: &self.refiner_cu_seqlens,
                audio_update_mask: None,
            }
        }
    }

    /// P5.4: the WHOLE forward under Ulysses equals the single machine BIT FOR BIT.
    ///
    /// Every rank runs the replicated prefix (embeddings, conditioning, the token refiner --
    /// upstream runs those replicated), then its own row span of the block stack with the real
    /// exchange behind it, then the final layer's row-local half. The selection is over the
    /// global row order, so the shards go through `select_sharded_output`; the merged result
    /// must equal `forward`'s exactly, which is the machine-independent half of G-1.
    #[test]
    fn the_sharded_forward_equals_the_single_machine_bit_for_bit() {
        use crate::dit::sp::{HostBus, SpContext};
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        // Worlds up to the reduced arch's four heads run the reduced geometry unchanged.
        // World 8 widens ONLY the head count (the same `arch_for` the `run_usp_forward` gate
        // uses), so that world must build its weights for the widened arch: `DitWeights::reduced()`
        // is hard-coded to four heads, and its qkv projection then trips the linear shape check.
        for world in [1usize, 2, 4, 8] {
            let mut arch = DitArch::reduced();
            if world as i64 > arch.num_attention_heads {
                arch.num_attention_heads = world as i64;
            }
            let weights = DitWeights::for_arch(&arch);
            let single = forward(
                &arch,
                &weights,
                &inputs,
                dtype::StreamDtype::FP32,
                DitForwardMutation::None,
            );
            let bus = HostBus::new(world);
            let mut video_shards: Vec<(usize, Vec<f32>)> = Vec::new();
            let mut audio_shards: Vec<(usize, Vec<f32>)> = Vec::new();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..world {
                    let bus = &bus;
                    let arch = &arch;
                    let weights = &weights;
                    let inputs = &inputs;
                    handles.push(scope.spawn(
                        move || -> Result<(usize, Vec<f32>, Vec<f32>), String> {
                            let sp = SpContext::new(rank, world, ROWS, bus)?;
                            let (video, audio) = forward_sharded(
                                arch,
                                weights,
                                inputs,
                                dtype::StreamDtype::FP32,
                                DitForwardMutation::None,
                                &sp,
                            )?;
                            Ok((rank, video, audio))
                        },
                    ));
                }
                for handle in handles {
                    let (rank, video, audio) = handle
                        .join()
                        .expect("a rank thread panicked")
                        .expect("a rank failed");
                    video_shards.push((rank, video));
                    audio_shards.push((rank, audio));
                }
            });
            video_shards.sort_by_key(|(rank, _)| *rank);
            audio_shards.sort_by_key(|(rank, _)| *rank);
            let videos: Vec<Vec<f32>> = video_shards.into_iter().map(|(_, v)| v).collect();
            let audios: Vec<Vec<f32>> = audio_shards.into_iter().map(|(_, v)| v).collect();
            let out =
                select_sharded_output(&videos, &audios, &inputs, &arch, DitForwardMutation::None)
                    .expect("the sharded selection gathers");
            assert_eq!(out.video.len(), single.video.len(), "world={world}");
            assert_eq!(out.audio.len(), single.audio.len(), "world={world}");
            for (index, (a, b)) in out.video.iter().zip(single.video.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} video[{index}]: the sharded forward must equal the single machine"
                );
            }
            for (index, (a, b)) in out.audio.iter().zip(single.audio.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "world={world} audio[{index}]: the sharded forward must equal the single machine"
                );
            }
        }
    }

    /// The weight table must have exactly `RefDiT.__init__`'s shapes; a typo here
    /// would silently change the model rather than fail.
    #[test]
    fn reduced_weight_table_matches_the_twin_shapes() {
        let arch = DitArch::reduced();
        let weights = DitWeights::reduced();
        let h = arch.hidden_size as usize;
        assert_eq!(weights.video_patch_proj.weight.len(), h * 32);
        assert_eq!(weights.audio_patch_proj.weight.len(), h * 6);
        assert_eq!(weights.condition_proj.weight.len(), h * 24);
        assert_eq!(weights.time_proj_in.weight.len(), 64 * 16);
        assert_eq!(weights.time_proj_out.weight.len(), 32 * 64);
        assert_eq!(weights.time_proj_in.bias.as_ref().unwrap().len(), 64);
        assert_eq!(weights.time_proj_out.bias.as_ref().unwrap().len(), 32);
        // `[10000 ** (-(2i)/(2L)) for i in range(L)]` at L = 2.
        assert_eq!(weights.inv_freq, vec![1.0f32, 0.01]);
        assert_eq!(weights.refiner.len(), 1);
        let refiner = &weights.refiner[0];
        assert_eq!(refiner.norm1.len(), h);
        assert_eq!(refiner.attn.qkv_proj.weight.len(), 3 * 64 * h);
        assert_eq!(refiner.attn.out_proj.weight.len(), h * 64);
        assert_eq!(refiner.attn.q_norm.len(), 16);
        assert_eq!(refiner.attn.k_norm.len(), 16);
        assert_eq!(refiner.mlp.fc1.weight.len(), 2 * 128 * h);
        assert_eq!(refiner.mlp.fc2.weight.len(), h * 128);
        assert_eq!(weights.refiner_final_norm.len(), h);
        assert_eq!(weights.blocks.len(), 2);
        for block in &weights.blocks {
            assert_eq!(block.norm1.len(), h);
            assert_eq!(block.norm2.len(), h);
            assert_eq!(block.adaln.linear.weight.len(), 18 * h * 32);
            assert_eq!(block.adaln.linear.bias.as_ref().unwrap().len(), 18 * h);
            assert_eq!(block.attn.qkv_proj.weight.len(), 3 * 64 * h);
            assert_eq!(block.mlp.fc1.weight.len(), 2 * 128 * h);
        }
        assert_eq!(weights.final_norm.len(), h);
        assert_eq!(weights.final_adaln.linear.weight.len(), 2 * h * 32);
        assert_eq!(
            weights.final_adaln.linear.bias.as_ref().unwrap().len(),
            2 * h
        );
        assert_eq!(weights.video_out.weight.len(), 32 * h);
        assert_eq!(weights.video_out.bias.as_ref().unwrap().len(), 32);
        assert_eq!(weights.audio_out.weight.len(), 6 * h);
        assert_eq!(weights.audio_out.bias.as_ref().unwrap().len(), 6);
    }

    /// Contract C4: `round_stored_bf16` rounds every bf16-STORED tensor and
    /// leaves the eight island tensors plus `inv_freq` untouched.
    #[test]
    fn stored_bf16_rounding_skips_exactly_the_fp32_islands() {
        let mut rounded = DitWeights::reduced();
        let reference = DitWeights::reduced();
        rounded.round_stored_bf16();
        assert_eq!(
            rounded.video_patch_proj.weight,
            reference.video_patch_proj.weight
        );
        assert_eq!(
            rounded.audio_patch_proj.bias,
            reference.audio_patch_proj.bias
        );
        assert_eq!(rounded.time_proj_in.weight, reference.time_proj_in.weight);
        assert_eq!(rounded.time_proj_out.bias, reference.time_proj_out.bias);
        assert_eq!(rounded.video_out.weight, reference.video_out.weight);
        assert_eq!(rounded.audio_out.bias, reference.audio_out.bias);
        assert_eq!(rounded.inv_freq, reference.inv_freq);
        // ... and rounds the bf16-stored ones, keeping every value a bf16 pattern.
        let values: Vec<f32> = rounded
            .condition_proj
            .weight
            .iter()
            .chain(rounded.refiner[0].norm1.iter())
            .chain(rounded.blocks[1].adaln.linear.bias.as_ref().unwrap())
            .chain(rounded.final_norm.iter())
            .copied()
            .collect();
        assert!(values.iter().any(|value| *value != 0.0));
        for value in values {
            assert_eq!(
                value.to_bits() & 0x0000_ffff,
                0,
                "stored-bf16 parameter kept fp32 mantissa bits"
            );
        }
        assert_eq!(
            rounded.blocks[0].adaln.linear.bias,
            reference.blocks[0]
                .adaln
                .linear
                .bias
                .clone()
                .map(|bias| bias.iter().map(|v| dtype::round_bf16(*v)).collect())
        );
    }

    #[test]
    fn forward_shapes_and_the_pinned_rows_are_zeroed() {
        let arch = DitArch::reduced();
        let weights = DitWeights::reduced();
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        let out = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
        );
        assert_eq!(out.video.len(), inputs.infer_out_pos.len() * VIDEO_WIDTH);
        assert_eq!(out.audio.len(), inputs.audio_pos.len() * AUDIO_WIDTH);
        // `update_mask` is [0, 1]: the first selected row is pinned and must be
        // all zeros, the second must not be.
        assert!(out.video[..VIDEO_WIDTH].iter().all(|value| *value == 0.0));
        assert!(out.video[VIDEO_WIDTH..].iter().any(|value| *value != 0.0));
    }

    /// The `forward-skip-final-mask-zero` defect must move exactly the pinned
    /// rows, and it must be visible at all (a white DiT would not show it).
    #[test]
    fn skip_final_mask_zero_moves_only_the_pinned_rows() {
        let arch = DitArch::reduced();
        let weights = DitWeights::reduced();
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        let reference = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
        );
        let mutated = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::SkipFinalMaskZero,
        );
        assert_eq!(reference.audio, mutated.audio);
        assert!(mutated.video[..VIDEO_WIDTH]
            .iter()
            .any(|value| *value != 0.0));
        assert_eq!(
            reference.video[VIDEO_WIDTH..],
            mutated.video[VIDEO_WIDTH..],
            "the unpinned rows must be untouched by the mask-zeroing defect"
        );
    }

    /// The refiner's position is load-bearing: moving it behind the blocks
    /// changes the logits.
    #[test]
    fn refiner_after_blocks_changes_the_logits() {
        let arch = DitArch::reduced();
        let weights = DitWeights::reduced();
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        let reference = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
        );
        let mutated = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::RefinerAfterBlocks,
        );
        assert_ne!(reference.video, mutated.video);
    }

    /// The bf16 policy is the PAIR `round_stored_bf16` + `StreamDtype::BF16`;
    /// each half alone must move the logits, which is what the oracle's
    /// `bf16_stream_is_load_bearing` property asserts end-to-end.
    #[test]
    fn each_half_of_the_bf16_policy_moves_the_logits() {
        let arch = DitArch::reduced();
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        let fp32 = DitWeights::reduced();
        let reference = forward(
            &arch,
            &fp32,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
        );
        let stream_only = forward(
            &arch,
            &DitWeights::reduced(),
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
        );
        let mut weights_only = DitWeights::reduced();
        weights_only.round_stored_bf16();
        let weights_rounded = forward(
            &arch,
            &weights_only,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
        );
        assert_ne!(reference.video, stream_only.video);
        assert_ne!(reference.video, weights_rounded.video);
    }

    /// The Rust scatter is an assignment because the packed builder never gives
    /// two modalities the same stream row; that assumption is enforced.
    #[test]
    #[should_panic(expected = "shares a stream row")]
    fn overlapping_modality_positions_are_rejected() {
        let arch = DitArch::reduced();
        let weights = DitWeights::reduced();
        let mut synthetic = synthetic();
        synthetic.audio_pos = vec![1, 5];
        let inputs = synthetic.inputs();
        let _ = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::FP32,
            DitForwardMutation::None,
        );
    }

    #[test]
    fn mutation_names_round_trip() {
        for name in [
            "none",
            "forward-skip-final-mask-zero",
            "forward-refiner-after-blocks",
        ] {
            let mode = DitForwardMutation::parse(name).expect("known mutation");
            assert_eq!(mode.name(), name);
        }
        assert!(DitForwardMutation::parse("not-a-mutation").is_none());
    }

    /// The `MXH3_DIT_BACKEND` parser is pure, so both arms are exercised without touching
    /// the process environment; anything unknown defaults to the host arm.
    #[test]
    fn dit_backend_parses_only_the_two_names_and_defaults_to_host() {
        assert_eq!(backend_from_env_value(Some("host")), DitBackend::Host);
        assert_eq!(backend_from_env_value(Some("device")), DitBackend::Device);
        assert_eq!(backend_from_env_value(Some("")), DitBackend::Host);
        assert_eq!(backend_from_env_value(None), DitBackend::Host);
        assert_eq!(backend_from_env_value(Some("garbage")), DitBackend::Host);
        // Case-sensitive on purpose: a typo must not silently change the arithmetic.
        assert_eq!(backend_from_env_value(Some("HOST")), DitBackend::Host);
        assert_eq!(backend_from_env_value(Some("Device")), DitBackend::Host);
        assert_eq!(backend_from_env_value(Some("device ")), DitBackend::Host);
    }

    /// The host arm of the dispatch must be the very same arithmetic as `forward`, bit for
    /// bit; otherwise every existing host gate would be judging a different code path.
    #[test]
    fn the_host_arm_of_the_dispatch_is_bit_identical_to_forward() {
        let arch = DitArch::reduced();
        let mut weights = DitWeights::reduced();
        weights.round_stored_bf16();
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        let reference = forward(
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
        );
        let dispatched = forward_with_backend(
            DitBackend::Host,
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
        );
        assert_eq!(dispatched.video.len(), reference.video.len());
        assert_eq!(dispatched.audio.len(), reference.audio.len());
        for (index, (got, want)) in dispatched
            .video
            .iter()
            .zip(reference.video.iter())
            .enumerate()
        {
            assert_eq!(got.to_bits(), want.to_bits(), "video[{index}]");
        }
        for (index, (got, want)) in dispatched
            .audio
            .iter()
            .zip(reference.audio.iter())
            .enumerate()
        {
            assert_eq!(got.to_bits(), want.to_bits(), "audio[{index}]");
        }
    }

    /// With `cuda-exec` off, selecting the device arm must be a NAMED panic, never a silent
    /// host fallback.
    #[cfg(not(feature = "cuda-exec"))]
    #[test]
    #[should_panic(expected = "cuda-exec")]
    fn the_device_arm_without_the_feature_is_a_named_panic() {
        let arch = DitArch::reduced();
        let weights = DitWeights::reduced();
        let synthetic = synthetic();
        let inputs = synthetic.inputs();
        let _ = forward_with_backend(
            DitBackend::Device,
            &arch,
            &weights,
            &inputs,
            dtype::StreamDtype::BF16,
            DitForwardMutation::None,
        );
    }
}
