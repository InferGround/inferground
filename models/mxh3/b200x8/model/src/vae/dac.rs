//! P3.3-o/p: the DAC audio graphs -- the ENCODER (`preprocess`, the three-stage
//! `EncoderBlock` stack, the causal `AttnProjection` and `mean_proj`) and the
//! BigVGAN DECODER (`dec_in_proj`, `conv_pre`, two upsampling stages of
//! `ConvTranspose1d` + three AVERAGED AMPBlocks, `activation_post`, `conv_post`
//! and the final CLAMP).
//!
//! A line-faithful port of the vendored upstream C++
//! `scripts/mxh3/upstream/cpp/minimax_h3_audio_vae.cpp`:
//!
//! * `Snake1d` `:262-277` -- `x + (alpha + 1e-9)^-1 sin^2(alpha x)`, the
//!   ENCODER's snake: one parameter, centred on 1, NEVER log-scaled (unlike the
//!   decoder's `SnakeBeta`, which lives in slice P3.3-n);
//! * `PadZero` `:278-290` -- what `nn.Conv1d`'s `padding=` does;
//! * `WnConv1d` `:291-307` -- materialize `(g, v)`, zero-pad, convolve;
//! * `ResidualUnit` `:309-337` and `CeilDiv2` `:339-344`;
//! * `EncoderBlock` `:343-362` -- three dilated residual units at `dim/2`, then
//!   `Snake1d`, then the strided conv that doubles the channel count;
//! * `LayerNorm` `:364-386`, `Linear` `:388-406`, `GeluTanh` `:408-413`,
//!   `AdaptiveAvgPool1d` `:415-432`;
//! * `MiniMaxH3AudioVaeEncoderForward` `:454-505` -- `preprocess` right-pads to a
//!   whole number of hops (`:463-468`), then `block.0`, one `EncoderBlock` per
//!   rate, `block.{n+1}`'s Snake and the `latent_dim` projection;
//! * `MiniMaxH3AudioVaeAttnProjection` `:507-633` -- the assembled
//!   `[q_bias | zero_k_bias | v_bias]` qkv bias (`:533-550`), the causal
//!   head-mean attention (`:562-593`) and the adaptive pool (`:595-599`);
//! * `MiniMaxH3AudioVaeEncodeToLatent` `:635-678` -- transpose to rows, project,
//!   transpose back, `mean_proj` (a plain 1x1 conv).
//!
//! cross-checked against the Python twin `scripts/mxh3/h3_ref_audio.py`:
//! `encoder_hop_length` `:134-139`, `audio_encoder_forward` `:411-432`,
//! `audio_attn_projection` `:435-496`, `audio_encode_to_latent` `:499-519`,
//! `snake1d` `:332-338`, `residual_unit` `:341-355`, `encoder_block` `:358-369`,
//! `layer_norm_last_dim` `:372-378`, `linear` `:381-386`, `gelu_tanh` `:389-393`,
//! `adaptive_avg_pool1d` `:396-408`.
//!
//! # The invariants this graph exists to pin
//!
//! 1. **`preprocess` right-pads.** 25 samples at hop 4 pad to 28 and give 7
//!    frames; skipping the pad gives 6 (`h3_ref_audio.py:413-434 (audio_encoder_forward)` -- the twin's own note
//!    above its `AUDIO_ENCODER` table, implemented at `:418`). The case pins
//!    `kH3AudioEncFrames`, so the mutation changes a scalar AND the three array
//!    shapes -- the strongest kind of negative.
//! 2. **The attention is mean-pooled over heads.** Summing instead keeps every
//!    shape and moves `attn_proj` by 8.258e-03 on the twin's measurement, far
//!    outside the `f32_block` gate.
//! 3. **The encoder's `Snake1d` divides by `alpha + 1e-9`.** Unlike the decoder's
//!    `SnakeBeta` there is no `exp`; an encoder alpha that was exponentiated
//!    would be a "sounds like speech, is wrong" defect.
//!
//! # Recorded non-discriminating variants (erratum-style honesty)
//!
//! Two planned counterfactuals turn out to be NO-OPs on this reduced geometry and
//! are registered as such rather than counted as negatives (the plan's E16/E17/E20
//! handling; they were measured on the twin during the H3 P3.3 construction
//! work):
//!
//! * [`DacEncoderOptions::gelu_cubic_off`] -- dropping the `0.044715 v^3` term
//!   moves `block` by `0.000e+00` (the activations never leave the near-linear
//!   part of GELU-tanh at this scale);
//! * [`DacEncoderOptions::snake_eps_off`] -- `alpha + 1e-9 -> alpha` moves `block`
//!   by `4.657e-10`, inside the `1e-5` gate.
//!
//! Both are emitted by the candidate emitter so the drivers can assert they still
//! PASS byte-identically, and both constants are source-anchored by unit tests
//! here (`vocoder1d.h:49-58` upstream makes the same argument for `kSnakeEps`).
//!
//! # Slice P3.3-p: the BigVGAN decoder (`minimax_h3_audio_vae.cpp:75-241`)
//!
//! [`audio_vae_decode`] is a line-faithful port of `MiniMaxH3AudioVaeDecode`:
//!
//! * `dec_in_proj` `:95-113` -- a 1x1 conv applied ONLY when the weight bag
//!   carries it; the standalone/reduced BigVGAN gate does NOT supply it, which is
//!   why the branch is unit-tested here rather than exercised by the gate;
//! * `conv_pre` `:119-134` -- `Conv1d(num_mels -> initial, k=7)` with zero padding
//!   3 on each side;
//! * the two upsampling stages `:136-206` -- `ConvTranspose1d` then THREE
//!   `AMPBlock1`s whose outputs are **AVERAGED** (`:151` comment, `:204`
//!   `sum /= num_kernels`), each block `alias_free(h) -> convs1 -> alias_free ->
//!   convs2` added onto the residual `h`;
//! * `activation_post` `:208-214` and `conv_post` `:215-234`;
//! * the final bound `:235-237` -- `use_tanh_at_final` is FALSE for H3, so the
//!   output is CLAMPED to `[-1, 1]`, not `tanh`-squashed.
//!
//! The decoder's Snake/Beta activation, its shared kaiser window and both of its
//! REPLICATE pads come from slice P3.3-n (`vae::vocoder`). Three measured
//! boundaries are recorded rather than papered over: dropping the final bound is
//! bit-identical to the baseline and `clamp -> tanh` moves the reduced waveform by
//! only `1.779e-07` (inside the `1e-5` gate), because the reduced golden's peak is
//! `0.0081` -- far from `+-1`. Both are registered as NO-OPs by the driver and the
//! clamped semantics are pinned constructively by
//! [`FinalClamp`] + [`apply_final_clamp`] unit tests, plus the source-anchored
//! [`USE_TANH_AT_FINAL`] assertion (`minimax_h3_audio_vae.cpp:235-237`).

use crate::vae::tensors::TensorBag;
use crate::vae::vocoder::{self, AliasFreeActivation, AliasFreeOptions, SnakeOptions};
use crate::vae::weights::{encoder_attn_proj_dim, AudioDecoderCfg, AudioEncoderCfg};

/// `kSnakeEps` (`vocoder1d.h:58`; the encoder's own literal at
/// `minimax_h3_audio_vae.cpp:268`). Upstream documents that no reduced-dim tensor
/// gate can separate `1e-9` from `0.0`, so this constant is held by the
/// source-anchored assertion in the tests rather than by a tolerance.
pub const SNAKE_EPS: f64 = 1e-9;

/// `sqrt(2/pi)`, the exact constant `GeluTanh` uses
/// (`minimax_h3_audio_vae.cpp:411`).
pub const GELU_TANH_SQRT_2_OVER_PI: f64 = 0.7978845608028654;

/// The cubic coefficient of the tanh GELU approximation
/// (`minimax_h3_audio_vae.cpp:411`).
pub const GELU_TANH_CUBIC: f64 = 0.044715;

/// `hop_length()` (`minimax_h3_audio_vae.cpp:436-443`; twin
/// `h3_ref_audio.py:136-141 (encoder_hop_length)`): the product of the encoder rates.
pub fn encoder_hop_length(cfg: &AudioEncoderCfg) -> usize {
    cfg.encoder_rates.iter().product()
}

/// What `preprocess` does with the tail that does not fill a whole hop
/// (`minimax_h3_audio_vae.cpp:463-468`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreprocessPad {
    /// The baseline: right-pad with zeros to a whole number of hops.
    #[default]
    Right,
    /// The documented must-fail counterfactual: encode the raw sample count, so
    /// 25 samples at hop 4 yield 6 frames instead of 7.
    Skip,
}

/// How the causal attention combines its heads
/// (`minimax_h3_audio_vae.cpp:590-593`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadCombine {
    /// The baseline: divide the pooled heads by the head count.
    #[default]
    Mean,
    /// The documented must-fail counterfactual: sum them instead.
    Sum,
}

/// Documented departures from the encoder baseline. Every field is at its
/// baseline value in [`DacEncoderOptions::default`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DacEncoderOptions {
    /// Right-pad to a whole hop, or skip it.
    pub preprocess: PreprocessPad,
    /// Mean or sum the attention heads.
    pub head_combine: HeadCombine,
    /// Drop the `0.044715 v^3` cubic term of `GeluTanh`
    /// (`minimax_h3_audio_vae.cpp:411`). Recorded NO-OP on this geometry.
    pub gelu_cubic_off: bool,
    /// Drop the `+ 1e-9` inside the encoder `Snake1d`'s reciprocal
    /// (`minimax_h3_audio_vae.cpp:268`). Recorded NO-OP on this geometry.
    pub snake_eps_off: bool,
}

impl DacEncoderOptions {
    /// The baseline options.
    pub fn baseline() -> Self {
        Self::default()
    }
}

/// `Snake1d` (`minimax_h3_audio_vae.cpp:262-277`; twin
/// `h3_ref_audio.py:334-340 (snake1d)`). `x` is the flat `[channels, length]` tensor.
pub fn snake1d(
    x: &[f32],
    channels: usize,
    length: usize,
    alpha: &[f32],
    options: DacEncoderOptions,
) -> Result<Vec<f32>, String> {
    if x.len() != channels * length {
        return Err(format!(
            "snake1d: payload has {} elements, expected {channels} x {length}",
            x.len()
        ));
    }
    if alpha.len() != channels {
        return Err(format!(
            "snake1d: alpha has {} values, expected one per channel ({channels})",
            alpha.len()
        ));
    }
    let eps = if options.snake_eps_off {
        0.0
    } else {
        SNAKE_EPS
    };
    let mut out = vec![0.0f32; x.len()];
    for c in 0..channels {
        let a = alpha[c] as f64;
        let inv = 1.0 / (a + eps);
        for t in 0..length {
            let v = x[c * length + t] as f64;
            let s = (a * v).sin();
            out[c * length + t] = (v + inv * s * s) as f32;
        }
    }
    Ok(out)
}

/// `PadZero` (`minimax_h3_audio_vae.cpp:278-290`), i.e. [`vocoder::pad1d`] with
/// the zero (non-replicate) branch.
fn pad_zero(
    x: &[f32],
    channels: usize,
    in_len: usize,
    left: usize,
    right: usize,
) -> Result<Vec<f32>, String> {
    vocoder::pad1d(x, channels, in_len, left, right, false)
}

/// `WnConv1d` (`minimax_h3_audio_vae.cpp:291-307`; twin `h3_ref_audio.py:325-331 (wn_conv1d)`):
/// the bag already holds the MATERIALIZED weight as
/// `<prefix>.weight` (`[C_out, C_in, K]`).
#[allow(clippy::too_many_arguments)]
pub fn wn_conv1d(
    bag: &TensorBag,
    prefix: &str,
    x: &[f32],
    in_channels: usize,
    in_len: usize,
    out_channels: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
) -> Result<(Vec<f32>, usize), String> {
    let weight = bag.get(&format!("{prefix}.weight"))?.data();
    if weight.len() != out_channels * in_channels * kernel {
        return Err(format!(
            "wn_conv1d: {prefix}.weight has {} elements, expected [{out_channels}, {in_channels}, \
             {kernel}]",
            weight.len()
        ));
    }
    let bias = bag.get(&format!("{prefix}.bias"))?.data();
    let padded = pad_zero(x, in_channels, in_len, padding, padding)?;
    vocoder::conv1d(
        &padded,
        in_channels,
        in_len + 2 * padding,
        weight,
        Some(bias),
        kernel,
        stride,
        dilation,
        1,
    )
}

/// `ResidualUnit` (`minimax_h3_audio_vae.cpp:309-337`; twin
/// `h3_ref_audio.py:343-357 (residual_unit)`): `x[:, trim:] + conv(snake(conv7(snake(x))))`.
pub fn residual_unit(
    bag: &TensorBag,
    prefix: &str,
    x: &[f32],
    dim: usize,
    length: usize,
    dilation: usize,
    options: DacEncoderOptions,
) -> Result<(Vec<f32>, usize), String> {
    let pad = ((7 - 1) * dilation) / 2;
    let y = snake1d(
        x,
        dim,
        length,
        bag.get(&format!("{prefix}.block.0.alpha"))?.data(),
        options,
    )?;
    let (y, len1) = wn_conv1d(
        bag,
        &format!("{prefix}.block.1"),
        &y,
        dim,
        length,
        dim,
        7,
        1,
        dilation,
        pad,
    )?;
    let y = snake1d(
        &y,
        dim,
        len1,
        bag.get(&format!("{prefix}.block.2.alpha"))?.data(),
        options,
    )?;
    let (y, len2) = wn_conv1d(
        bag,
        &format!("{prefix}.block.3"),
        &y,
        dim,
        len1,
        dim,
        1,
        1,
        1,
        0,
    )?;
    if len2 > length {
        return Err(format!(
            "residual_unit: the unit grew the sequence ({len2} > {length})"
        ));
    }
    let trim = (length - len2) / 2;
    let mut out = vec![0.0f32; dim * len2];
    for c in 0..dim {
        for t in 0..len2 {
            out[c * len2 + t] = x[c * length + trim + t] + y[c * len2 + t];
        }
    }
    Ok((out, len2))
}

/// `EncoderBlock` (`minimax_h3_audio_vae.cpp:345-362`; twin
/// `h3_ref_audio.py:360-371 (encoder_block)`).
pub fn encoder_block(
    bag: &TensorBag,
    prefix: &str,
    x: &[f32],
    dim: usize,
    length: usize,
    stride: usize,
    options: DacEncoderOptions,
) -> Result<(Vec<f32>, usize), String> {
    if !dim.is_multiple_of(2) {
        return Err(format!("encoder_block: dim must be even, got {dim}"));
    }
    let half = dim / 2;
    let mut h = x.to_vec();
    let mut len = length;
    for (u, dilation) in [1usize, 3, 9].iter().enumerate() {
        let (next, next_len) = residual_unit(
            bag,
            &format!("{prefix}.block.{u}"),
            &h,
            half,
            len,
            *dilation,
            options,
        )?;
        h = next;
        len = next_len;
    }
    let h = snake1d(
        &h,
        half,
        len,
        bag.get(&format!("{prefix}.block.3.alpha"))?.data(),
        options,
    )?;
    wn_conv1d(
        bag,
        &format!("{prefix}.block.4"),
        &h,
        half,
        len,
        dim,
        2 * stride,
        stride,
        1,
        stride.div_ceil(2),
    )
}

/// `LayerNorm` over the last dim (`minimax_h3_audio_vae.cpp:364-386`; twin
/// `h3_ref_audio.py:374-380 (layer_norm_last_dim)`). torch normalizes by `N` (biased), not `N-1`.
pub fn layer_norm_last_dim(
    x: &[f32],
    rows: usize,
    dim: usize,
    gamma: &[f32],
    beta: &[f32],
    eps: f64,
) -> Result<Vec<f32>, String> {
    if x.len() != rows * dim {
        return Err(format!(
            "layer_norm_last_dim: payload has {} elements, expected {rows} x {dim}",
            x.len()
        ));
    }
    if gamma.len() != dim || beta.len() != dim {
        return Err(format!(
            "layer_norm_last_dim: weight/bias width mismatch (want {dim})"
        ));
    }
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut sum = 0.0f64;
        for &value in row {
            sum += value as f64;
        }
        let mean = sum / dim as f64;
        let mut var = 0.0f64;
        for &value in row {
            let d = value as f64 - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / dim as f64 + eps).sqrt();
        for i in 0..dim {
            out[r * dim + i] =
                ((row[i] as f64 - mean) * inv * gamma[i] as f64 + beta[i] as f64) as f32;
        }
    }
    Ok(out)
}

/// `Linear` (`minimax_h3_audio_vae.cpp:388-406`; twin `h3_ref_audio.py:383-388 (linear)`):
/// `y[r, o] = sum_i x[r, i] w[o, i] + b[o]`.
pub fn linear(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != rows * in_dim {
        return Err(format!(
            "linear: payload has {} elements, expected {rows} x {in_dim}",
            x.len()
        ));
    }
    if weight.len() != out_dim * in_dim {
        return Err(format!(
            "linear: weight has {} elements, not [{out_dim}, {in_dim}]",
            weight.len()
        ));
    }
    if let Some(bias) = bias {
        if bias.len() != out_dim {
            return Err(format!(
                "linear: bias has {} values, expected {out_dim}",
                bias.len()
            ));
        }
    }
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        for o in 0..out_dim {
            let mut acc = bias.map_or(0.0f64, |values| values[o] as f64);
            for i in 0..in_dim {
                acc += x[r * in_dim + i] as f64 * weight[o * in_dim + i] as f64;
            }
            out[r * out_dim + o] = acc as f32;
        }
    }
    Ok(out)
}

/// `GeluTanh`, `nn.GELU(approximate="tanh")`
/// (`minimax_h3_audio_vae.cpp:408-413`; twin `h3_ref_audio.py:391-395 (gelu_tanh)`).
pub fn gelu_tanh(x: &[f32], options: DacEncoderOptions) -> Vec<f32> {
    x.iter()
        .map(|value| {
            let v = *value as f64;
            let cubic = if options.gelu_cubic_off {
                0.0
            } else {
                GELU_TANH_CUBIC * v * v * v
            };
            let inner = GELU_TANH_SQRT_2_OVER_PI * (v + cubic);
            (0.5 * v * (1.0 + inner.tanh())) as f32
        })
        .collect()
}

/// `AdaptiveAvgPool1d` over the last dim of `[rows, in_dim]`
/// (`minimax_h3_audio_vae.cpp:415-432`; twin `h3_ref_audio.py:398-410 (adaptive_avg_pool1d)`).
pub fn adaptive_avg_pool1d(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != rows * in_dim {
        return Err(format!(
            "adaptive_avg_pool1d: payload has {} elements, expected {rows} x {in_dim}",
            x.len()
        ));
    }
    if in_dim == 0 || out_dim == 0 {
        return Err("adaptive_avg_pool1d: dimensions must be positive".to_string());
    }
    let mut out = vec![0.0f32; rows * out_dim];
    for o in 0..out_dim {
        // torch's bin bounds: start = floor(o*in/out), end = ceil((o+1)*in/out).
        let start = (o * in_dim) / out_dim;
        let end = ((o + 1) * in_dim).div_ceil(out_dim);
        let count = (end - start) as f64;
        for r in 0..rows {
            let mut acc = 0.0f64;
            for i in start..end {
                acc += x[r * in_dim + i] as f64;
            }
            out[r * out_dim + o] = (acc / count) as f32;
        }
    }
    Ok(out)
}

/// One `[channels, frames]` activation block.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderStages {
    /// Flat row-major `[channels, frames]`.
    pub data: Vec<f32>,
    /// Channel count of `data`.
    pub channels: usize,
    /// Frame count of `data`.
    pub frames: usize,
}

/// Transpose a flat `[rows, cols]` tensor into `[cols, rows]`.
fn transpose(x: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    if x.len() != rows * cols {
        return Err(format!(
            "transpose: payload has {} elements, expected {rows} x {cols}",
            x.len()
        ));
    }
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    Ok(out)
}

/// `MiniMaxH3AudioVaeEncoderForward` (`minimax_h3_audio_vae.cpp:454-505`; twin
/// `h3_ref_audio.py:413-434 (audio_encoder_forward)`): `preprocess` + the three-stage DAC encoder.
pub fn audio_encoder_forward(
    cfg: &AudioEncoderCfg,
    bag: &TensorBag,
    samples: &[f32],
    options: DacEncoderOptions,
) -> Result<EncoderStages, String> {
    if samples.is_empty() {
        return Err("audio encoder: an empty waveform has nothing to encode".to_string());
    }
    if cfg.encoder_rates.is_empty() {
        return Err("audio encoder: encoder_rates is empty".to_string());
    }
    let hop = encoder_hop_length(cfg);
    // --- preprocess: right-pad to a whole number of hops (`:463-468`). ---
    let (x, length) = match options.preprocess {
        PreprocessPad::Right => {
            let padded = samples.len().div_ceil(hop) * hop;
            let mut x = vec![0.0f32; padded];
            x[..samples.len()].copy_from_slice(samples);
            (x, padded)
        }
        PreprocessPad::Skip => (samples.to_vec(), samples.len()),
    };
    let target_frames = length / hop;

    // --- block.0: WnConv1d(1, d_model, k=7, padding=3) (`:470-477`). ---
    let mut channels = cfg.encoder_dim;
    let (mut x, mut len) = wn_conv1d(bag, "block.0", &x, 1, length, channels, 7, 1, 1, 3)?;

    // --- one EncoderBlock per rate, doubling the channels (`:479-487`). ---
    for (i, &rate) in cfg.encoder_rates.iter().enumerate() {
        channels *= 2;
        let (next, next_len) = encoder_block(
            bag,
            &format!("block.{}", i + 1),
            &x,
            channels,
            len,
            rate,
            options,
        )?;
        x = next;
        len = next_len;
    }

    // --- Snake1d + WnConv1d(d_model, d_latent, k=3, padding=1) (`:489-499`). ---
    let tail = cfg.encoder_rates.len() + 1;
    let x = snake1d(
        &x,
        channels,
        len,
        bag.get(&format!("block.{tail}.alpha"))?.data(),
        options,
    )?;
    let (x, len) = wn_conv1d(
        bag,
        &format!("block.{}", cfg.encoder_rates.len() + 2),
        &x,
        channels,
        len,
        cfg.latent_dim,
        3,
        1,
        1,
        1,
    )?;
    if len != target_frames {
        return Err(format!(
            "audio encoder: the strided stack produced {len} frames, expected {target_frames}"
        ));
    }
    Ok(EncoderStages {
        data: x,
        channels: cfg.latent_dim,
        frames: len,
    })
}

/// `MiniMaxH3AudioVaeAttnProjection` (`minimax_h3_audio_vae.cpp:507-633`; twin
/// `h3_ref_audio.py:437-498 (audio_attn_projection)`). `tokens` is `[token_count, latent_dim]`; the
/// return is `[token_count, attn_proj_dim]`.
pub fn audio_attn_projection(
    cfg: &AudioEncoderCfg,
    bag: &TensorBag,
    tokens: &[f32],
    token_count: usize,
    options: DacEncoderOptions,
) -> Result<Vec<f32>, String> {
    let in_dim = cfg.latent_dim;
    let out_dim = encoder_attn_proj_dim(cfg);
    let heads = cfg.attn_proj_heads;
    if token_count == 0 || heads == 0 {
        return Err("audio attn projection: needs tokens and heads".to_string());
    }
    if tokens.len() != token_count * in_dim {
        return Err(format!(
            "audio attn projection: input has {} elements, expected [{token_count}, {in_dim}]",
            tokens.len()
        ));
    }
    // The checkpoint's AttnProjection NARROWS; the widening branch is a different
    // qkv shape and no shipped H3 config selects it (`:517-523`).
    if in_dim <= out_dim {
        return Err("audio attn projection: only the narrowing branch is ported".to_string());
    }
    if !in_dim.is_multiple_of(heads) {
        return Err("audio attn projection: latent_dim must divide by the head count".to_string());
    }
    let head_dim = in_dim / heads;
    let eps = cfg.layer_norm_eps;

    // --- x = proj(norm3(x)) + attn(norm1(x))  (`:528-609`) ---
    let h1 = layer_norm_last_dim(
        tokens,
        token_count,
        in_dim,
        bag.get("pre_block.norm1.weight")?.data(),
        bag.get("pre_block.norm1.bias")?.data(),
        eps,
    )?;
    // The qkv bias is ASSEMBLED, not stored: [q_bias | zero_k_bias | v_bias].
    let q_bias = bag.get("pre_block.attn.q_bias")?.data();
    let v_bias = bag.get("pre_block.attn.v_bias")?.data();
    let zero_k_bias = bag.get("pre_block.attn.zero_k_bias")?.data();
    if q_bias.len() != in_dim || v_bias.len() != in_dim || zero_k_bias.len() != in_dim {
        return Err(
            "audio attn projection: q_bias/zero_k_bias/v_bias must be latent_dim wide".to_string(),
        );
    }
    let mut qkv_bias = vec![0.0f32; 3 * in_dim];
    qkv_bias[..in_dim].copy_from_slice(q_bias);
    qkv_bias[in_dim..2 * in_dim].copy_from_slice(zero_k_bias);
    qkv_bias[2 * in_dim..].copy_from_slice(v_bias);
    let qkv = linear(
        &h1,
        token_count,
        in_dim,
        bag.get("pre_block.attn.qkv.weight")?.data(),
        Some(&qkv_bias),
        3 * in_dim,
    )?;

    // qkv.reshape(B, N, 3, heads, head_dim).permute(2, 0, 3, 1, 4): the head axis
    // is the SLOWEST inside each of q/k/v, and q/k/v are the OUTER split.
    let at = |which: usize, token: usize, head: usize, d: usize| -> f64 {
        qkv[token * 3 * in_dim + which * in_dim + head * head_dim + d] as f64
    };
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut pooled = vec![0.0f64; token_count * head_dim];
    for head in 0..heads {
        for i in 0..token_count {
            let mut max_logit = f64::NEG_INFINITY;
            let mut logits = vec![0.0f64; i + 1];
            for (j, slot) in logits.iter_mut().enumerate() {
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += at(0, i, head, d) * at(1, j, head, d);
                }
                *slot = dot * scale;
                max_logit = max_logit.max(*slot);
            }
            let mut denom = 0.0f64;
            for slot in logits.iter_mut() {
                *slot = (*slot - max_logit).exp();
                denom += *slot;
            }
            for (j, slot) in logits.iter().enumerate() {
                let p = *slot / denom;
                for d in 0..head_dim {
                    pooled[i * head_dim + d] += p * at(2, j, head, d);
                }
            }
        }
    }
    let divisor = match options.head_combine {
        HeadCombine::Mean => heads as f64,
        HeadCombine::Sum => 1.0,
    };
    let head_mean: Vec<f32> = pooled
        .iter()
        .map(|value| (value / divisor) as f32)
        .collect();
    let narrowed = if head_dim == out_dim {
        head_mean
    } else {
        adaptive_avg_pool1d(&head_mean, token_count, head_dim, out_dim)?
    };
    let attn_out = linear(
        &narrowed,
        token_count,
        out_dim,
        bag.get("pre_block.attn.proj.weight")?.data(),
        Some(bag.get("pre_block.attn.proj.bias")?.data()),
        out_dim,
    )?;

    let h3 = layer_norm_last_dim(
        tokens,
        token_count,
        in_dim,
        bag.get("pre_block.norm3.weight")?.data(),
        bag.get("pre_block.norm3.bias")?.data(),
        eps,
    )?;
    let mut x = linear(
        &h3,
        token_count,
        in_dim,
        bag.get("pre_block.proj.weight")?.data(),
        Some(bag.get("pre_block.proj.bias")?.data()),
        out_dim,
    )?;
    for (slot, value) in x.iter_mut().zip(attn_out.iter()) {
        *slot += value;
    }

    // --- x = x + mlp(norm2(x)); the MLP applies its OWN LayerNorm too (`:611-631`) ---
    let h2 = layer_norm_last_dim(
        &x,
        token_count,
        out_dim,
        bag.get("pre_block.norm2.weight")?.data(),
        bag.get("pre_block.norm2.bias")?.data(),
        eps,
    )?;
    let h2 = layer_norm_last_dim(
        &h2,
        token_count,
        out_dim,
        bag.get("pre_block.mlp.norm.weight")?.data(),
        bag.get("pre_block.mlp.norm.bias")?.data(),
        eps,
    )?;
    let w0 = bag.get("pre_block.mlp.w0.weight")?.data();
    if !w0.len().is_multiple_of(out_dim) {
        return Err(
            "audio attn projection: mlp.w0 does not divide by the projection width".to_string(),
        );
    }
    let hidden = w0.len() / out_dim;
    let gate = linear(
        &h2,
        token_count,
        out_dim,
        w0,
        Some(bag.get("pre_block.mlp.w0.bias")?.data()),
        hidden,
    )?;
    let up = linear(
        &h2,
        token_count,
        out_dim,
        bag.get("pre_block.mlp.w1.weight")?.data(),
        Some(bag.get("pre_block.mlp.w1.bias")?.data()),
        hidden,
    )?;
    let gate = gelu_tanh(&gate, options);
    let mut product = gate;
    for (slot, value) in product.iter_mut().zip(up.iter()) {
        *slot *= value;
    }
    let mlp = linear(
        &product,
        token_count,
        hidden,
        bag.get("pre_block.mlp.w2.weight")?.data(),
        Some(bag.get("pre_block.mlp.w2.bias")?.data()),
        out_dim,
    )?;
    for (slot, value) in x.iter_mut().zip(mlp.iter()) {
        *slot += value;
    }
    Ok(x)
}

/// `MiniMaxH3AudioVaeEncodeToLatent` (`minimax_h3_audio_vae.cpp:635-678`; twin
/// `h3_ref_audio.py:501-521 (audio_encode_to_latent)`): encoder -> `AttnProjection` -> `mean_proj`.
///
/// `mean_proj` is a PLAIN (not weight-normalized) 1x1 conv over `[width, frames]`
/// producing `[vae_latent_channels, frames]`.
pub fn audio_encode_to_latent(
    cfg: &AudioEncoderCfg,
    bag: &TensorBag,
    samples: &[f32],
    options: DacEncoderOptions,
) -> Result<EncoderStages, String> {
    let enc = audio_encoder_forward(cfg, bag, samples, options)?;
    let width = enc.channels;
    let frames = enc.frames;
    let tokens = transpose(&enc.data, width, frames)?;
    let rows = audio_attn_projection(cfg, bag, &tokens, frames, options)?;
    let out_dim = encoder_attn_proj_dim(cfg);
    let latent = transpose(&rows, frames, out_dim)?;
    let weight = bag.get("mean_proj.weight")?.data();
    if weight.len() != cfg.vae_latent_channels * out_dim {
        return Err("audio encode: mean_proj is not [vae_latent_channels, width, 1]".to_string());
    }
    let (mean, len) = vocoder::conv1d(
        &latent,
        out_dim,
        frames,
        weight,
        Some(bag.get("mean_proj.bias")?.data()),
        1,
        1,
        1,
        1,
    )?;
    if len != frames {
        return Err(format!(
            "audio encode: mean_proj changed the frame count ({len} != {frames})"
        ));
    }
    Ok(EncoderStages {
        data: mean,
        channels: cfg.vae_latent_channels,
        frames,
    })
}

/// `MiniMaxH3AudioVaeEncodeToRows` (`minimax_h3_audio_vae.cpp:679-728`; upstream
/// `vae.py:317-322` for the independent per-channel encode and `:327-341` for the
/// row layout and normalisation).
///
/// Channels encode INDEPENDENTLY: the reference hands the VAE a `[C, 1, T]`
/// batch, so each channel is its own `[1, T]` clip (that is why the loop calls
/// [`audio_encode_to_latent`] per channel rather than once for the waveform).
/// The resulting `[vae_latent_channels, frames]` latent is repacked into the DiT's
/// row layout
///
/// ```text
/// rows[(c * frames + t) * width + d] = (latent[d * frames + t] - mean[d]) / std[d]
/// ```
///
/// with the subtraction and division in fp64 and an f32 store, exactly as the
/// reference does. `latents_mean` / `latents_std` are the audio VAE config's
/// per-latent-channel statistics (`goldens/minimax_h3_vae_configs.inc`, the
/// `kH3AudioVaeConfigJson` block); passing both empty skips the normalisation,
/// which the reference allows (`normalize = !mean.empty() || !std.empty()`).
///
/// `waveform` is channel-major `[channels, samples_per_channel]`. Returns the
/// rows and the latent `frames` (the audio reference's `ref_audio_t`).
pub fn audio_encode_to_rows(
    cfg: &AudioEncoderCfg,
    bag: &TensorBag,
    waveform: &[f32],
    shape: (usize, usize),
    latents_mean: &[f32],
    latents_std: &[f32],
    options: DacEncoderOptions,
) -> Result<(Vec<f32>, usize), String> {
    let (channels, samples_per_channel) = shape;
    if channels == 0 || samples_per_channel == 0 {
        return Err("audio encode: a reference waveform needs channels and samples".to_string());
    }
    if waveform.len() != channels * samples_per_channel {
        return Err(format!(
            "audio encode: waveform has {} elements, want [{} channels, {} samples]",
            waveform.len(),
            channels,
            samples_per_channel
        ));
    }
    let width = cfg.vae_latent_channels;
    let normalize = !latents_mean.is_empty() || !latents_std.is_empty();
    if normalize && (latents_mean.len() != width || latents_std.len() != width) {
        return Err(format!(
            "audio encode: latents_mean/std must have {width} values (one per latent channel)"
        ));
    }

    let mut rows: Vec<f32> = Vec::new();
    let mut frames = 0usize;
    for c in 0..channels {
        let channel = &waveform[c * samples_per_channel..(c + 1) * samples_per_channel];
        let latent = audio_encode_to_latent(cfg, bag, channel, options)?;
        if latent.channels != width {
            return Err(format!(
                "audio encode: the encoder produced {} latent channels, want {width}",
                latent.channels
            ));
        }
        if c == 0 {
            frames = latent.frames;
            rows = vec![0.0f32; channels * frames * width];
        } else if latent.frames != frames {
            return Err("audio encode: channels produced different frame counts".to_string());
        }
        for t in 0..frames {
            for d in 0..width {
                let mut value = latent.data[d * frames + t] as f64;
                if normalize {
                    value = (value - latents_mean[d] as f64) / latents_std[d] as f64;
                }
                rows[(c * frames + t) * width + d] = value as f32;
            }
        }
    }
    Ok((rows, frames))
}

// ---------------------------------------------------------------------------
// P3.3-p: the BigVGAN decoder graph
// ---------------------------------------------------------------------------

/// `AUDIO_DECODER["snake_logscale"]` (twin `h3_ref_audio.py:548 (audio_vae_latent_stats)`): the decoder's
/// alpha/beta enter through `exp()`. The ENCODER's `Snake1d` is the opposite
/// (centred on 1, never log-scaled); see [`snake1d`].
pub const DECODER_SNAKE_LOGSCALE: bool = true;

/// `AUDIO_DECODER["use_tanh_at_final"]` (`minimax_h3_audio_vae.cpp:235-237`;
/// twin `h3_ref_audio.py:548 (audio_vae_latent_stats)`). H3 sets this FALSE, so the decoder's output is
/// CLAMPED to `[-1, 1]` (`std::min(1, std::max(-1, v))`) rather than squashed.
/// `tanh` would "rescue" a saturated sample and hide a wrong port.
pub const USE_TANH_AT_FINAL: bool = false;

/// How the `num_kernels` `AMPBlock1` outputs are pooled
/// (`minimax_h3_audio_vae.cpp:151-204`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResblockPool {
    /// The baseline: accumulate the three blocks and divide ONCE
    /// (`:202-204`).
    #[default]
    Average,
    /// The documented must-fail counterfactual: leave the sum, i.e. a 3x
    /// amplitude. Measured on the twin at `1.430e-02`.
    Sum,
    /// The other documented must-fail counterfactual: divide each block before
    /// accumulating. Measured on the twin at `5.357e-03`.
    DivideThenAccumulate,
}

/// What the end of the decoder does (`minimax_h3_audio_vae.cpp:235-237`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FinalClamp {
    /// The baseline: `min(1, max(-1, v))` because `use_tanh_at_final` is false.
    #[default]
    Clamp,
    /// The recorded NO-OP counterfactual: leave the value alone.
    Off,
    /// The recorded NO-OP counterfactual: `tanh`-squash instead.
    Tanh,
}

/// Documented departures from the BigVGAN decoder baseline
/// (`minimax_h3_audio_vae.cpp:75-241`). Every field is at its baseline value in
/// [`AudioDecoderOptions::default`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioDecoderOptions {
    /// The `AMPBlock1` pool: average (baseline), sum, or divide-then-accumulate.
    pub resblock_pool: ResblockPool,
    /// The final bound: clamp (baseline), identity, or `tanh`.
    pub final_clamp: FinalClamp,
    /// The SnakeBeta log-scale/eps departures (slice P3.3-n).
    pub snake: SnakeOptions,
    /// The anti-aliasing pad/gain departures (slice P3.3-n).
    pub alias_free: AliasFreeOptions,
}

impl AudioDecoderOptions {
    /// The baseline options.
    pub fn baseline() -> Self {
        Self::default()
    }
}

/// One decoded waveform: the flat `[1, samples]` tensor and its length.
#[derive(Clone, Debug, PartialEq)]
pub struct DecoderWaveform {
    /// Flat row-major `[1, samples]`.
    pub data: Vec<f32>,
    /// Sample count of `data`.
    pub samples: usize,
}

/// Apply the decoder's final bound (`minimax_h3_audio_vae.cpp:235-237`) in
/// place. `Clamp` is the baseline because [`USE_TANH_AT_FINAL`] is false; `Off`
/// and `Tanh` are the two recorded NO-OP counterfactuals.
pub fn apply_final_clamp(values: &mut [f32], clamp: FinalClamp) {
    match clamp {
        FinalClamp::Clamp => {
            for value in values.iter_mut() {
                *value = value.clamp(-1.0f32, 1.0f32);
            }
        }
        FinalClamp::Off => {}
        FinalClamp::Tanh => {
            for value in values.iter_mut() {
                *value = (*value as f64).tanh() as f32;
            }
        }
    }
}

/// `MiniMaxH3AudioVaeDecode` (`minimax_h3_audio_vae.cpp:75-241`; twin
/// `h3_ref_audio.py:788-844 (audio_vae_decode)`). `latent` is the flat `[C, frames]` tensor the
/// caller supplies, BEFORE `dec_in_proj`; `frames` is its time extent.
///
/// When the bag carries `dec_in_proj.weight` the latent is projected from its
/// own channel count to `num_mels` first (`:95-113`); otherwise it must already
/// be `[num_mels, frames]` (`:114-117`). The reduced gate's bag does NOT carry
/// `dec_in_proj`, so the presence branch is unit-tested rather than gated.
pub fn audio_vae_decode(
    cfg: &AudioDecoderCfg,
    bag: &TensorBag,
    latent: &[f32],
    frames: usize,
    options: AudioDecoderOptions,
) -> Result<DecoderWaveform, String> {
    if frames == 0 {
        return Err("audio decoder: frames must be positive".to_string());
    }
    if latent.is_empty() || !latent.len().is_multiple_of(frames) {
        return Err(format!(
            "audio decoder: latent has {} elements, not a positive [C, {frames}]",
            latent.len()
        ));
    }
    let in_channels = latent.len() / frames;
    if cfg.num_mels == 0 || cfg.upsample_initial_channel == 0 {
        return Err(
            "audio decoder: num_mels and upsample_initial_channel must be positive".to_string(),
        );
    }
    let num_upsamples = cfg.upsample_rates.len();
    let num_kernels = cfg.resblock_kernel_sizes.len();
    if num_upsamples == 0 || num_kernels == 0 {
        return Err("audio decoder: empty decoder config".to_string());
    }
    if cfg.upsample_kernel_sizes.len() != num_upsamples {
        return Err("audio decoder: upsample rates/kernels length mismatch".to_string());
    }
    if cfg.resblock_dilation_sizes.len() != num_kernels {
        return Err("audio decoder: resblock kernels/dilations length mismatch".to_string());
    }

    // --- dec_in_proj: applied ONLY when the bag carries it (`:95-117`). ---
    let (mels, mel_channels) = if bag.contains("dec_in_proj.weight") {
        let weight = bag.get("dec_in_proj.weight")?.data();
        if !weight.len().is_multiple_of(cfg.num_mels) {
            return Err(
                "audio decoder: dec_in_proj weight does not divide by num_mels".to_string(),
            );
        }
        let proj_in = weight.len() / cfg.num_mels;
        if proj_in != in_channels {
            return Err(format!(
                "audio decoder: latent is [{in_channels}, {frames}] but dec_in_proj wants \
                 {proj_in} input channels"
            ));
        }
        let bias = if bag.contains("dec_in_proj.bias") {
            Some(bag.get("dec_in_proj.bias")?.data())
        } else {
            None
        };
        let (projected, len) =
            vocoder::conv1d(latent, in_channels, frames, weight, bias, 1, 1, 1, 1)?;
        if len != frames {
            return Err("audio decoder: dec_in_proj changed the length".to_string());
        }
        (projected, cfg.num_mels)
    } else {
        if in_channels != cfg.num_mels {
            return Err(format!(
                "audio decoder: latent is [{in_channels}, {frames}] but the bag has no \
                 dec_in_proj, so it must be [num_mels, frames]"
            ));
        }
        (latent.to_vec(), cfg.num_mels)
    };

    let act = AliasFreeActivation::build(vocoder::ACT_RATIO, vocoder::ACT_KERNEL)?;
    let logscale = DECODER_SNAKE_LOGSCALE;

    // --- conv_pre: Conv1d(num_mels -> initial, k=7, zero padding 3) (`:119-134`). ---
    let mut channels = cfg.upsample_initial_channel;
    let padded = pad_zero(&mels, mel_channels, frames, 3, 3)?;
    let (mut x, mut length) = vocoder::conv1d(
        &padded,
        mel_channels,
        frames + 6,
        bag.get("conv_pre.weight")?.data(),
        Some(bag.get("conv_pre.bias")?.data()),
        7,
        1,
        1,
        1,
    )?;

    // --- the upsampling stages (`:136-206`). ---
    for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
        let kernel = cfg.upsample_kernel_sizes[i];
        if i + 1 >= usize::BITS as usize {
            return Err("audio decoder: too many upsampling stages".to_string());
        }
        let out_channels = cfg.upsample_initial_channel / (1usize << (i + 1));
        if out_channels == 0 {
            return Err(format!(
                "audio decoder: stage {i} would have zero output channels"
            ));
        }
        let prefix = format!("ups.{i}.0");
        // ConvTranspose1d's weight is [in, out/groups, k]; weight-norm dim 0 is
        // the INPUT channel (`:142-147`).
        let (up, up_len) = vocoder::conv_transpose1d(
            &x,
            channels,
            length,
            bag.get(&format!("{prefix}.weight"))?.data(),
            Some(bag.get(&format!("{prefix}.bias"))?.data()),
            kernel,
            rate,
            (kernel - rate) / 2,
            1,
        )?;
        x = up;
        length = up_len;
        channels = out_channels;

        // --- the num_kernels AMPBlock1s, AVERAGED (`:151-205`). ---
        let mut pool = vec![0.0f32; channels * length];
        for j in 0..num_kernels {
            let kernel_size = cfg.resblock_kernel_sizes[j];
            let dilations = cfg.resblock_dilation_sizes[j];
            let block = format!("resblocks.{}", i * num_kernels + j);
            // `h` is the residual and must survive the whole unit.
            let mut h = x.clone();
            for (d, &dilation) in dilations.iter().enumerate() {
                let c1 = format!("{block}.convs1.{d}");
                let c2 = format!("{block}.convs2.{d}");
                let a1 = format!("{block}.activations.{}", 2 * d);
                let a2 = format!("{block}.activations.{}", 2 * d + 1);

                let (xt, act_len) = act.apply(
                    &h,
                    channels,
                    length,
                    bag.get(&format!("{a1}.act.alpha"))?.data(),
                    Some(bag.get(&format!("{a1}.act.beta"))?.data()),
                    logscale,
                    options.snake,
                    options.alias_free,
                )?;
                if act_len != length {
                    return Err(format!(
                        "audio decoder: anti-aliased activation changed length ({act_len} != \
                         {length})"
                    ));
                }
                let pad1 = vocoder::get_padding(kernel_size, dilation);
                let padded1 = pad_zero(&xt, channels, length, pad1, pad1)?;
                let (xt, conv_len) = vocoder::conv1d(
                    &padded1,
                    channels,
                    length + 2 * pad1,
                    bag.get(&format!("{c1}.weight"))?.data(),
                    Some(bag.get(&format!("{c1}.bias"))?.data()),
                    kernel_size,
                    1,
                    dilation,
                    1,
                )?;

                let (xt, act2_len) = act.apply(
                    &xt,
                    channels,
                    conv_len,
                    bag.get(&format!("{a2}.act.alpha"))?.data(),
                    Some(bag.get(&format!("{a2}.act.beta"))?.data()),
                    logscale,
                    options.snake,
                    options.alias_free,
                )?;
                let pad2 = vocoder::get_padding(kernel_size, 1);
                let padded2 = pad_zero(&xt, channels, act2_len, pad2, pad2)?;
                let (xt, conv2_len) = vocoder::conv1d(
                    &padded2,
                    channels,
                    act2_len + 2 * pad2,
                    bag.get(&format!("{c2}.weight"))?.data(),
                    Some(bag.get(&format!("{c2}.bias"))?.data()),
                    kernel_size,
                    1,
                    1,
                    1,
                )?;
                if conv2_len != length {
                    return Err(format!(
                        "audio decoder: resblock changed the sequence length ({conv2_len} != \
                         {length})"
                    ));
                }
                for (slot, value) in h.iter_mut().zip(xt.iter()) {
                    *slot += value;
                }
            }
            match options.resblock_pool {
                ResblockPool::DivideThenAccumulate => {
                    let divisor = num_kernels as f32;
                    for (slot, value) in pool.iter_mut().zip(h.iter()) {
                        *slot += *value / divisor;
                    }
                }
                _ => {
                    for (slot, value) in pool.iter_mut().zip(h.iter()) {
                        *slot += *value;
                    }
                }
            }
        }
        if options.resblock_pool != ResblockPool::Sum {
            let divisor = num_kernels as f32;
            for value in pool.iter_mut() {
                *value /= divisor;
            }
        }
        x = pool;
    }

    // --- post activation + conv_post + bound (`:208-238`). ---
    let (x, length) = act.apply(
        &x,
        channels,
        length,
        bag.get("activation_post.act.alpha")?.data(),
        Some(bag.get("activation_post.act.beta")?.data()),
        logscale,
        options.snake,
        options.alias_free,
    )?;
    let padded = pad_zero(&x, channels, length, 3, 3)?;
    let post_weight = bag.get("conv_post.weight")?.data();
    let post_bias = if cfg.use_bias_at_final {
        Some(bag.get("conv_post.bias")?.data())
    } else {
        None
    };
    let (mut x, samples) = vocoder::conv1d(
        &padded,
        channels,
        length + 6,
        post_weight,
        post_bias,
        7,
        1,
        1,
        1,
    )?;
    apply_final_clamp(&mut x, options.final_clamp);
    Ok(DecoderWaveform { data: x, samples })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3rand;
    use crate::vae::vocoder::WeightNormOptions;
    use crate::vae::weights::{self, AUDIO_DECODER, AUDIO_ENCODER};

    /// The case's input stream and length (`cases.py:4467-4470 (_property_video_vae_block_rope_is_rotation)`: 25 samples).
    const INPUT_STREAM: &str = "audiovae.encoder.input";
    const SAMPLES: usize = 25;

    /// The case's `f32_block` gate (`compare.py:44 (TOLERANCE)`) and its `exact` class.
    const BLOCK_GATE: f64 = 1e-5;

    const INPUT_GOLDEN: [f64; 25] = [
        -0.996517241,
        -0.928762972,
        -0.0854872763,
        0.565218449,
        0.353265047,
        -0.859112382,
        -0.568568826,
        0.616092801,
        0.956712544,
        0.125359058,
        0.617079437,
        0.555017412,
        -0.492701381,
        -0.713567853,
        -0.495044649,
        -0.616983473,
        -0.764478743,
        -0.522185266,
        0.482539684,
        -0.626400113,
        0.475179613,
        0.602462053,
        0.956581891,
        -0.124502763,
        0.87525934,
    ];

    const BLOCK_GOLDEN: [f64; 112] = [
        0.00744111789,
        0.00945140049,
        0.0090844119,
        0.00911143608,
        0.00947892573,
        0.00915240403,
        0.0121479165,
        -0.0406957492,
        -0.0456981659,
        -0.0470272191,
        -0.0469177589,
        -0.0465101637,
        -0.0472135991,
        -0.0453818701,
        -0.0404146202,
        -0.0428102501,
        -0.042226281,
        -0.0420760065,
        -0.0425957926,
        -0.0427792892,
        -0.0434204042,
        -0.049407538,
        -0.0505231582,
        -0.0498396046,
        -0.0508168042,
        -0.0503279679,
        -0.0506520383,
        -0.0476027951,
        0.0298064444,
        0.0298818182,
        0.0286593679,
        0.0303253513,
        0.0297649857,
        0.0290962607,
        0.0312649682,
        0.0204932094,
        0.0195147898,
        0.0192108136,
        0.0193540044,
        0.0188648086,
        0.0178254116,
        0.0204383414,
        -0.00684522279,
        -0.00804489851,
        -0.00761325378,
        -0.00810076948,
        -0.00810084771,
        -0.00640848838,
        -0.00677413074,
        0.0450298861,
        0.0411362685,
        0.0408697017,
        0.0397591367,
        0.0402197838,
        0.0406537391,
        0.0378447995,
        0.0298743118,
        0.0323865376,
        0.0324012563,
        0.0330815092,
        0.0329335146,
        0.0322220176,
        0.030722307,
        0.0465482026,
        0.044800438,
        0.0450100936,
        0.0452062525,
        0.0448908024,
        0.0454649813,
        0.0436415784,
        -0.0390654728,
        -0.038579829,
        -0.0378300846,
        -0.0373443812,
        -0.0377354845,
        -0.0383077599,
        -0.034314163,
        0.0324162655,
        0.0347327515,
        0.0351068899,
        0.0350909866,
        0.0346708558,
        0.0344813094,
        0.0315887779,
        0.029812241,
        0.0265280362,
        0.0264153164,
        0.0271478891,
        0.0262003597,
        0.0261751395,
        0.0253360216,
        0.0486792549,
        0.0505047552,
        0.0498945825,
        0.0504469573,
        0.0503460616,
        0.0505397469,
        0.0496150479,
        -0.0384124666,
        -0.0364880674,
        -0.0365874916,
        -0.0368787237,
        -0.0368895978,
        -0.0365522057,
        -0.034855511,
        -0.00935205724,
        -0.0104675787,
        -0.0107695907,
        -0.0101618674,
        -0.00998985581,
        -0.0101575553,
        -0.00877371803,
    ];

    const ATTN_PROJ_GOLDEN: [f64; 28] = [
        -0.0459364764,
        -0.0157652833,
        -0.0137237348,
        -0.00701446086,
        -0.0108876899,
        -0.0151353404,
        -0.0209955573,
        -0.110648558,
        -0.114096545,
        -0.112632915,
        -0.118582614,
        -0.115707427,
        -0.114288658,
        -0.106874205,
        0.327704668,
        0.31373018,
        0.318265378,
        0.31578511,
        0.313651025,
        0.315576702,
        0.287185133,
        -0.117315166,
        -0.102521457,
        -0.0984839723,
        -0.101726383,
        -0.101504542,
        -0.103327394,
        -0.118676007,
    ];

    const MEAN_GOLDEN: [f64; 28] = [
        -0.0373153053,
        -0.0383006595,
        -0.0391526073,
        -0.0387527645,
        -0.0385237373,
        -0.0384519808,
        -0.0350583829,
        -0.000351943541,
        -0.0024503381,
        -0.00298886513,
        -0.00321778469,
        -0.00283447327,
        -0.00253127795,
        0.000217293855,
        -0.0139565961,
        -0.0148590412,
        -0.0149568785,
        -0.0153686963,
        -0.0150939049,
        -0.0149497315,
        -0.0142772216,
        -0.041000843,
        -0.0415197611,
        -0.0415256731,
        -0.042607978,
        -0.0419391841,
        -0.041783791,
        -0.0404332131,
    ];

    fn max_abs_vs_golden(values: &[f32], golden: &[f64]) -> f64 {
        assert_eq!(
            values.len(),
            golden.len(),
            "the pin must compare like sizes"
        );
        values
            .iter()
            .zip(golden.iter())
            .map(|(value, want)| (*value as f64 - *want).abs())
            .fold(0.0f64, f64::max)
    }

    fn flat_max_abs(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len(), "the counterfactual must keep the shape");
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (*x as f64 - *y as f64).abs())
            .fold(0.0f64, f64::max)
    }

    fn samples() -> Vec<f32> {
        h3rand::h3_rand_f32(INPUT_STREAM, SAMPLES)
    }

    /// The case's own three-stage candidate: forward, AttnProjection over
    /// `enc.T`, and the full `encode_to_latent` (mirroring the twin's producer
    /// `cases.py:4442-4483 (_property_video_vae_block_rope_is_rotation)`, which computes all three independently).
    fn stages(
        options: DacEncoderOptions,
        weight_norm: WeightNormOptions,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let bag = weights::audio_encoder_bag_with(weight_norm).expect("encoder bag");
        let x = samples();
        let enc = audio_encoder_forward(&AUDIO_ENCODER, &bag, &x, options).expect("forward");
        let tokens = transpose(&enc.data, enc.channels, enc.frames).expect("transpose");
        let rows = audio_attn_projection(&AUDIO_ENCODER, &bag, &tokens, enc.frames, options)
            .expect("attn projection");
        // The golden is the upstream [1, out_dim, frames] tensor, so the candidate
        // is transposed back to channel-major (the producer does the same).
        let attn_proj = transpose(&rows, enc.frames, encoder_attn_proj_dim(&AUDIO_ENCODER))
            .expect("transpose back");
        let mean =
            audio_encode_to_latent(&AUDIO_ENCODER, &bag, &x, options).expect("encode_to_latent");
        (enc.data, attn_proj, mean.data)
    }

    /// P4.2-c10: the reference ROW layout and the encode-side inverse of
    /// `latent_denormalize` (`minimax_h3_audio_vae.cpp:714-724`).
    #[test]
    fn audio_encode_to_rows_is_the_reference_layout_and_the_inverse_normalisation() {
        let bag = weights::audio_encoder_bag().expect("encoder bag");
        let mono = samples();
        let width = AUDIO_ENCODER.vae_latent_channels;
        let mean = crate::vae::seam::AUDIO_VAE_LATENTS_MEAN;
        let std = crate::vae::seam::AUDIO_VAE_LATENTS_STD;

        // Two channels = two INDEPENDENT mono clips (channel-major waveform).
        let mut wave = Vec::new();
        wave.extend_from_slice(&mono);
        wave.extend_from_slice(&mono);
        let (rows, frames) = audio_encode_to_rows(
            &AUDIO_ENCODER,
            &bag,
            &wave,
            (2, mono.len()),
            &mean[..width],
            &std[..width],
            DacEncoderOptions::baseline(),
        )
        .expect("encode to rows");
        assert_eq!(frames, 7, "25 samples at hop 4 pad to 7 frames");
        assert_eq!(rows.len(), 2 * frames * width, "[(c*frames + t)*width + d]");

        // Recompute independently with the forward primitive: the rows are the
        // per-channel latent repacked [t, d] and normalised per LATENT channel.
        let latent =
            audio_encode_to_latent(&AUDIO_ENCODER, &bag, &mono, DacEncoderOptions::baseline())
                .expect("encode to latent");
        for c in 0..2 {
            for t in 0..frames {
                for d in 0..width {
                    let want = ((latent.data[d * frames + t] as f64 - mean[d] as f64)
                        / std[d] as f64) as f32;
                    assert_eq!(
                        rows[(c * frames + t) * width + d],
                        want,
                        "row c={c} t={t} d={d}"
                    );
                }
            }
        }

        // Empty statistics skip the normalisation, which the reference allows.
        let (raw, raw_frames) = audio_encode_to_rows(
            &AUDIO_ENCODER,
            &bag,
            &mono,
            (1, mono.len()),
            &[],
            &[],
            DacEncoderOptions::baseline(),
        )
        .expect("unnormalised rows");
        assert_eq!(raw_frames, frames);
        assert_eq!(
            raw[0], latent.data[0],
            "no stats must store the latent itself"
        );

        // Malformed inputs are refused by name.
        assert!(
            audio_encode_to_rows(
                &AUDIO_ENCODER,
                &bag,
                &mono,
                (2, mono.len()),
                &mean[..width],
                &std[..width],
                DacEncoderOptions::baseline()
            )
            .is_err(),
            "a 25-element waveform is not [2, 25]"
        );
        assert!(
            audio_encode_to_rows(
                &AUDIO_ENCODER,
                &bag,
                &mono,
                (1, mono.len()),
                &mean[..width + 1],
                &std[..width + 1],
                DacEncoderOptions::baseline()
            )
            .is_err(),
            "stats must have one value per latent channel"
        );
    }

    #[test]
    fn preprocess_right_pads_25_samples_to_seven_frames() {
        let bag = weights::audio_encoder_bag().expect("bag");
        let x = samples();
        let enc = audio_encoder_forward(&AUDIO_ENCODER, &bag, &x, DacEncoderOptions::baseline())
            .expect("forward");
        assert_eq!(encoder_hop_length(&AUDIO_ENCODER), 4);
        assert_eq!(enc.frames, 7, "25 samples at hop 4 must pad to 7 frames");
        assert_eq!(enc.channels, AUDIO_ENCODER.latent_dim);
        assert_eq!(enc.data.len(), 16 * 7);

        // The documented counterfactual: skipping the pad returns 6 frames.
        let skipped = audio_encoder_forward(
            &AUDIO_ENCODER,
            &bag,
            &x,
            DacEncoderOptions {
                preprocess: PreprocessPad::Skip,
                ..DacEncoderOptions::baseline()
            },
        )
        .expect("skipped preprocess still runs");
        assert_eq!(skipped.frames, 6, "unpadded would give 6 frames, not 7");
        assert_eq!(skipped.data.len(), 16 * 6);
    }

    #[test]
    fn eleven_golden_keys_are_reproduced_at_the_case_geometry() {
        let (block, attn_proj, mean) =
            stages(DacEncoderOptions::baseline(), WeightNormOptions::default());
        // `input` is `exact`: the H3Rand sample stream must be bit-identical.
        let x = samples();
        assert_eq!(x.len(), INPUT_GOLDEN.len());
        for (index, (value, want)) in x.iter().zip(INPUT_GOLDEN.iter()).enumerate() {
            assert_eq!(
                value.to_bits(),
                (*want as f32).to_bits(),
                "input[{index}] must be the frozen golden value"
            );
        }
        // The three arrays reproduce the frozen golden inside the case's own
        // `f32_block` gate.
        let worst_block = max_abs_vs_golden(&block, &BLOCK_GOLDEN);
        let worst_attn = max_abs_vs_golden(&attn_proj, &ATTN_PROJ_GOLDEN);
        let worst_mean = max_abs_vs_golden(&mean, &MEAN_GOLDEN);
        assert!(worst_block <= BLOCK_GATE, "block worst={worst_block:e}");
        assert!(worst_attn <= BLOCK_GATE, "attn_proj worst={worst_attn:e}");
        assert!(worst_mean <= BLOCK_GATE, "mean worst={worst_mean:e}");
        // The six scalars and the two rates.
        assert_eq!(AUDIO_ENCODER.encoder_dim, 8);
        assert_eq!(AUDIO_ENCODER.latent_dim, 16);
        assert_eq!(AUDIO_ENCODER.vae_latent_channels, 4);
        assert_eq!(AUDIO_ENCODER.attn_proj_heads, 2);
        assert_eq!(SAMPLES, 25);
        assert_eq!(encoder_attn_proj_dim(&AUDIO_ENCODER), 4);
    }

    #[test]
    fn head_sum_counterfactual_clears_the_gate() {
        let (_, baseline, _) = stages(DacEncoderOptions::baseline(), WeightNormOptions::default());
        let (_, summed, _) = stages(
            DacEncoderOptions {
                head_combine: HeadCombine::Sum,
                ..DacEncoderOptions::baseline()
            },
            WeightNormOptions::default(),
        );
        let worst = flat_max_abs(&baseline, &summed);
        assert!(
            worst > BLOCK_GATE,
            "head-sum must clear the f32_block gate, worst={worst:e}"
        );
        // The twin measured 8.258e-03 on `attn_proj`; a band keeps this honest.
        assert!(
            (1e-3..1e-1).contains(&worst),
            "head-sum worst={worst:e}, want the twin's ~8.258e-03 order"
        );
    }

    #[test]
    fn global_norm_weight_norm_counterfactual_clears_the_gate_through_the_graph() {
        let (baseline, _, _) = stages(DacEncoderOptions::baseline(), WeightNormOptions::default());
        let (mutated, _, _) = stages(
            DacEncoderOptions::baseline(),
            WeightNormOptions { global_norm: true },
        );
        let worst = flat_max_abs(&baseline, &mutated);
        assert!(
            worst > BLOCK_GATE,
            "the global-norm fold must clear the f32_block gate, worst={worst:e}"
        );
        // The twin measured 6.884e-03 on `block`; a band keeps this honest.
        assert!(
            (1e-4..1e-1).contains(&worst),
            "global-norm worst={worst:e}, want the twin's ~6.884e-03 order"
        );
    }

    #[test]
    fn recorded_noops_stay_inside_the_gate() {
        let (block, attn, mean) =
            stages(DacEncoderOptions::baseline(), WeightNormOptions::default());
        // GELU's cubic term: the twin measured 0.000e+00 on `block`.
        let (g_block, g_attn, g_mean) = stages(
            DacEncoderOptions {
                gelu_cubic_off: true,
                ..DacEncoderOptions::baseline()
            },
            WeightNormOptions::default(),
        );
        let gelu_block = flat_max_abs(&block, &g_block);
        assert!(
            gelu_block < BLOCK_GATE,
            "recorded: GELU's cubic term stays inside the gate ({gelu_block:e})"
        );
        assert!(flat_max_abs(&attn, &g_attn) < BLOCK_GATE);
        assert!(flat_max_abs(&mean, &g_mean) < BLOCK_GATE);
        // The encoder Snake's 1e-9: the twin measured 4.657e-10 on `block`.
        let (s_block, _, _) = stages(
            DacEncoderOptions {
                snake_eps_off: true,
                ..DacEncoderOptions::baseline()
            },
            WeightNormOptions::default(),
        );
        let snake_block = flat_max_abs(&block, &s_block);
        assert!(
            snake_block < BLOCK_GATE,
            "recorded: Snake1d's 1e-9 stays inside the gate ({snake_block:e})"
        );
        assert!(snake_block > 0.0, "the constant must still be load-bearing");
    }

    #[test]
    fn snake1d_divides_by_alpha_plus_the_source_anchored_eps() {
        // `minimax_h3_audio_vae.cpp:268`: inv = 1/(alpha + 1e-9), no exp().
        assert_eq!(SNAKE_EPS, 1e-9);
        assert_eq!(GELU_TANH_SQRT_2_OVER_PI, 0.7978845608028654);
        assert_eq!(GELU_TANH_CUBIC, 0.044715);
        let alpha = [1.0f32];
        let x = [0.5f32];
        let out = snake1d(&x, 1, 1, &alpha, DacEncoderOptions::baseline()).expect("snake");
        let want = 0.5 + (1.0 / (1.0 + 1e-9)) * (0.5f64.sin()).powi(2);
        assert!((out[0] as f64 - want).abs() < 1e-7);
        // An exp() on the encoder alpha (the DECODER's SnakeBeta rule) is a
        // different function: the amplitude moves.
        let wrong = 0.5 + (1.0 / (1.0f64.exp() + 1e-9)) * (1.0f64.exp() * 0.5).sin().powi(2);
        assert!((out[0] as f64 - wrong).abs() > 0.1);
    }

    #[test]
    fn gelu_tanh_matches_the_baseline_formula() {
        let values = [-3.0f32, -0.5, 0.0, 0.25, 2.0];
        let out = gelu_tanh(&values, DacEncoderOptions::baseline());
        for (value, got) in values.iter().zip(out.iter()) {
            let v = *value as f64;
            let want = 0.5
                * v
                * (1.0 + (GELU_TANH_SQRT_2_OVER_PI * (v + GELU_TANH_CUBIC * v * v * v)).tanh());
            assert!((*got as f64 - want).abs() < 1e-7);
        }
    }

    #[test]
    fn adaptive_pool_uses_torch_bin_bounds() {
        // in 5 -> out 2: bins [0,3) and [2,5) (start=floor, end=ceil).
        let x = [0.0f32, 1.0, 2.0, 3.0, 4.0];
        let out = adaptive_avg_pool1d(&x, 1, 5, 2).expect("pool");
        assert_eq!(out, [1.0, 3.0]);
    }

    #[test]
    fn attn_projection_assembles_the_key_bias_as_zeros() {
        // The bag's `zero_k_bias` is all zeros; the assembled [q|0|v] layout is
        // pinned by the unit test because no attention golden can see a uniform
        // key bias (erratum E20: softmax is shift-invariant along the key axis).
        let bag = weights::audio_encoder_bag().expect("bag");
        let zero = bag.get("pre_block.attn.zero_k_bias").expect("zero_k_bias");
        assert_eq!(zero.len(), AUDIO_ENCODER.latent_dim);
        assert!(zero.data().iter().all(|value| *value == 0.0));
    }

    // -----------------------------------------------------------------------
    // P3.3-p: the BigVGAN decoder.
    // -----------------------------------------------------------------------

    /// The case's latent frame count: `AUDIO_DECODER["frames"]`
    /// (`h3_ref_audio.py:549 (audio_vae_latent_stats)`, `cases.py:4537-4538 (_property_video_vae_decoder_rope_structure)`).
    const DECODER_FRAMES: usize = 8;

    /// The named stream the decoder case's latent comes from
    /// (`cases.py:4537-4538 (_property_video_vae_decoder_rope_structure)`).
    const DECODER_INPUT_STREAM: &str = "audiovae.input";

    /// The 32 frozen `kH3AudioVaeWaveformGolden` values
    /// (`goldens/minimax_h3_audio_vae_goldens.inc:23-30`), verbatim at the
    /// `%.9g` emit precision that round-trips `f32`.
    const WAVEFORM_GOLDEN: [f64; 32] = [
        -0.000981161371,
        -0.000977792079,
        0.00320230541,
        0.00634984206,
        0.00706541445,
        0.00629444607,
        0.00785835553,
        0.0068855565,
        0.00711112889,
        0.00659469049,
        0.00810943544,
        0.00727024721,
        0.00724928128,
        0.00671261642,
        0.00803683139,
        0.00723272655,
        0.00693816831,
        0.00673233438,
        0.00811647717,
        0.0066558565,
        0.00719360868,
        0.00686675915,
        0.00795679726,
        0.00663859304,
        0.00713692885,
        0.00677527767,
        0.00782371312,
        0.00639861356,
        0.00792965107,
        0.00712114293,
        0.0052891681,
        0.0034062583,
    ];

    fn decoder_latent() -> Vec<f32> {
        h3rand::h3_rand_f32(
            DECODER_INPUT_STREAM,
            AUDIO_DECODER.num_mels * DECODER_FRAMES,
        )
    }

    fn decode_with(pool: ResblockPool, clamp: FinalClamp) -> DecoderWaveform {
        let bag = weights::audio_decoder_bag().expect("decoder bag");
        audio_vae_decode(
            &AUDIO_DECODER,
            &bag,
            &decoder_latent(),
            DECODER_FRAMES,
            AudioDecoderOptions {
                resblock_pool: pool,
                final_clamp: clamp,
                ..AudioDecoderOptions::baseline()
            },
        )
        .expect("decode")
    }

    /// The five `decoder_waveform` keys at the case's own geometry: the 32-sample
    /// waveform inside the `f32_block` gate, and the four scalars.
    #[test]
    fn five_golden_decoder_keys_are_reproduced_at_the_case_geometry() {
        let cfg = AUDIO_DECODER;
        assert_eq!(cfg.num_mels, 16);
        assert_eq!(cfg.upsample_initial_channel, 16);
        assert_eq!(DECODER_FRAMES, 8);
        // frames 8 at rates [2, 2] -> 32 samples.
        assert_eq!(8usize * cfg.upsample_rates.iter().product::<usize>(), 32);
        let decoded = decode_with(ResblockPool::Average, FinalClamp::Clamp);
        assert_eq!(decoded.samples, 32);
        assert_eq!(decoded.data.len(), 32);
        let worst = max_abs_vs_golden(&decoded.data, &WAVEFORM_GOLDEN);
        assert!(worst <= BLOCK_GATE, "waveform worst={worst:e}");
        // The golden is unsaturated by construction, which is exactly why the
        // final bound is a recorded NO-OP on this geometry (erratum E16/E17
        // disposition): its peak is far from +-1.
        let peak = decoded
            .data
            .iter()
            .map(|v| (*v as f64).abs())
            .fold(0.0f64, f64::max);
        assert!(
            peak < 0.05,
            "the reduced golden's peak is small, peak={peak:e}"
        );
    }

    /// The averaged (not summed) resblock pool: both counterfactuals keep every
    /// shape and clear the `f32_block` gate, with the twin's measured magnitudes.
    #[test]
    fn decoder_resblock_pool_counterfactuals_clear_the_gate() {
        let base = decode_with(ResblockPool::Average, FinalClamp::Clamp);
        let summed = decode_with(ResblockPool::Sum, FinalClamp::Clamp);
        let divided = decode_with(ResblockPool::DivideThenAccumulate, FinalClamp::Clamp);
        assert_eq!(base.data.len(), summed.data.len());
        assert_eq!(base.samples, summed.samples);
        let sum_delta = flat_max_abs(&base.data, &summed.data);
        let div_delta = flat_max_abs(&base.data, &divided.data);
        assert!(
            sum_delta > BLOCK_GATE,
            "sum-not-average must clear the gate, worst={sum_delta:e}"
        );
        assert!(
            div_delta > BLOCK_GATE,
            "divide-then-accumulate must clear the gate, worst={div_delta:e}"
        );
        // Order-of-magnitude bands, the twin measured 1.430e-02 and 5.357e-03.
        assert!(
            (1e-3..1e-1).contains(&sum_delta),
            "sum-not-average worst={sum_delta:e}, want ~1.430e-02"
        );
        assert!(
            (1e-4..1e-2).contains(&div_delta),
            "divide-then-accumulate worst={div_delta:e}, want ~5.357e-03"
        );
    }

    /// The final bound is CLAMP, not `tanh` (`USE_TANH_AT_FINAL == false`,
    /// `minimax_h3_audio_vae.cpp:235-237`). Pinned constructively on an
    /// out-of-range input AND end to end with an out-of-range latent, because the
    /// reduced golden's peak (0.0081) never exercises it.
    #[test]
    fn final_clamp_clamps_out_of_range_input_and_is_source_anchored() {
        // `black_box` keeps these source-anchored constant assertions from being
        // folded away at compile time (clippy's `assertions_on_constants`).
        assert!(
            !std::hint::black_box(USE_TANH_AT_FINAL),
            "minimax_h3_audio_vae.cpp:235-237"
        );
        assert!(std::hint::black_box(DECODER_SNAKE_LOGSCALE));
        assert_eq!(FinalClamp::default(), FinalClamp::Clamp);

        // The bound itself, on out-of-range values.
        let mut values = [2.0f32, -3.0, 0.5, -0.5];
        apply_final_clamp(&mut values, FinalClamp::Clamp);
        assert_eq!(values, [1.0, -1.0, 0.5, -0.5]);
        let mut identity = [2.0f32, -3.0];
        apply_final_clamp(&mut identity, FinalClamp::Off);
        assert_eq!(identity, [2.0, -3.0]);
        let mut squashed = [2.0f32, -3.0];
        apply_final_clamp(&mut squashed, FinalClamp::Tanh);
        assert!((squashed[0] as f64 - 2.0f64.tanh()).abs() < 1e-7);
        assert!(squashed[0] < 1.0 && squashed[1] > -1.0);

        // End to end: an intentionally out-of-range latent comes back inside
        // [-1, 1] and reaches the bound; with the bound off it does not.
        let cfg = AUDIO_DECODER;
        let bag = weights::audio_decoder_bag().expect("decoder bag");
        let huge: Vec<f32> = decoder_latent().iter().map(|value| value * 1.0e6).collect();
        let clamped = audio_vae_decode(
            &cfg,
            &bag,
            &huge,
            DECODER_FRAMES,
            AudioDecoderOptions::baseline(),
        )
        .expect("clamped");
        assert!(
            clamped
                .data
                .iter()
                .all(|value| (-1.0..=1.0).contains(value)),
            "the clamped decoder stays inside [-1, 1]"
        );
        assert!(
            clamped.data.iter().any(|value| value.abs() == 1.0),
            "some sample must reach +-1 on an out-of-range latent"
        );
        let unbounded = audio_vae_decode(
            &cfg,
            &bag,
            &huge,
            DECODER_FRAMES,
            AudioDecoderOptions {
                final_clamp: FinalClamp::Off,
                ..AudioDecoderOptions::baseline()
            },
        )
        .expect("unbounded");
        assert!(
            unbounded.data.iter().any(|value| value.abs() > 1.0),
            "without the bound the output leaves [-1, 1]"
        );
    }

    /// The `dec_in_proj` presence/absence branch (`minimax_h3_audio_vae.cpp:95-117`).
    /// The reduced gate's bag does NOT carry it, so this unit test is the only
    /// evidence that the branch is implemented rather than stubbed.
    #[test]
    fn dec_in_proj_presence_and_absence_branch() {
        let cfg = AUDIO_DECODER;
        let frames = DECODER_FRAMES;
        let base = weights::audio_decoder_bag().expect("decoder bag");
        // Absence: the standalone BigVGAN gate's bag has no projection.
        assert!(!base.contains("dec_in_proj.weight"));
        let mels = decoder_latent();
        let direct = audio_vae_decode(&cfg, &base, &mels, frames, AudioDecoderOptions::baseline())
            .expect("absence branch");
        assert_eq!(direct.samples, 32);
        assert_eq!(direct.data.len(), 32);

        // Presence: a NON-identity 1x1 projection from the encoder's latent
        // width (4) to num_mels (16), plus a bias.
        let latent_channels = 4usize;
        let mut weight = vec![0.0f32; cfg.num_mels * latent_channels];
        for o in 0..cfg.num_mels {
            for c in 0..latent_channels {
                weight[o * latent_channels + c] = if c == o % latent_channels {
                    1.0
                } else {
                    0.02 * (o as f32 - c as f32)
                };
            }
        }
        let bias: Vec<f32> = (0..cfg.num_mels).map(|o| 0.01 * o as f32).collect();
        let mut bag = weights::audio_decoder_bag().expect("decoder bag");
        bag.insert(
            "dec_in_proj.weight",
            &[cfg.num_mels, latent_channels, 1],
            weight.clone(),
        )
        .expect("insert weight");
        bag.insert("dec_in_proj.bias", &[cfg.num_mels], bias.clone())
            .expect("insert bias");
        let latent = h3rand::h3_rand_f32("audiovae.latent.small", latent_channels * frames);
        let projected =
            audio_vae_decode(&cfg, &bag, &latent, frames, AudioDecoderOptions::baseline())
                .expect("presence branch");
        assert_eq!(projected.samples, 32);

        // The presence branch is EXACTLY "project, then run BigVGAN": feeding the
        // projected tensor down the absence branch must be bit-identical.
        let (mels2, len) = vocoder::conv1d(
            &latent,
            latent_channels,
            frames,
            &weight,
            Some(&bias),
            1,
            1,
            1,
            1,
        )
        .expect("project");
        assert_eq!(len, frames);
        let via_absence =
            audio_vae_decode(&cfg, &base, &mels2, frames, AudioDecoderOptions::baseline())
                .expect("absence with projected mels");
        assert_eq!(flat_max_abs(&projected.data, &via_absence.data), 0.0);

        // A channel count the projection does not accept is an explicit error,
        // and the absence branch refuses a wrong width instead of silently
        // reinterpreting the payload.
        assert!(
            audio_vae_decode(&cfg, &bag, &mels, frames, AudioDecoderOptions::baseline()).is_err()
        );
        assert!(audio_vae_decode(
            &cfg,
            &base,
            &latent,
            frames,
            AudioDecoderOptions::baseline()
        )
        .is_err());
        assert!(
            audio_vae_decode(&cfg, &base, &[], frames, AudioDecoderOptions::baseline()).is_err()
        );
        assert_eq!(
            audio_vae_decode(&cfg, &base, &mels, 0, AudioDecoderOptions::baseline()).unwrap_err(),
            "audio decoder: frames must be positive"
        );
    }
}
