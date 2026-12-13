//! P3.3-g/h/i/j: the video VAE decoder block, its 3D RoPE and the whole graph.
//!
//! Ported from the vendored C++ `minimax_h3_video_vae.cpp`:
//!
//! ```text
//!   RmsNormLastDim                    :38-53   (weight optional: the qk norm is affine-free)
//!   SiluF                             :55
//!   LinearRows                        :57-73   (y = x @ W^T + b, fp64 accumulation)
//!   MiniMaxH3VideoVaeBlockForward     :78-218
//!     per-head interleaved qkv split  :103-117
//!     qk RMSNorm WITHOUT affine       :118-120
//!     3D RoPE on q and k             :122-141
//!     full (non-causal) attention     :143-174
//!     per-channel residual scale1     :179-186
//!     gated SiLU, the gate is FIRST   :194-205
//!     per-channel residual scale2     :209-215
//!   MiniMaxH3VideoVaeRope             :228-275  (length_normalized + .tile(2))
//!   MiniMaxH3VideoVaeDecode           :276-380
//!     _pack_tensors_3d                :287-295
//!     x_embedder + registers + cls    :297-311
//!     norm_out LAYER norm (affine)    :321-338
//!     proj_out on the patch rows      :340-345
//!     _unpack_tensors_3d              :347-372
//! ```
//!
//! Cross-checked against the Python twin `h3_ref_vae.py`: `rms_norm_last_dim`
//! `:522-533`, `linear_rows` `:536-543`, `split_qkv` `:546-565`,
//! `apply_video_vae_rope` `:568-585`, `video_vae_attention` `:588-600`,
//! `video_vae_block` `:603-647`, `video_vae_rope` `:701-736`,
//! `layer_norm_last_dim` `:738-748`, `video_vae_decode` `:749-800`.
//!
//! Slice P3.3-k appends the temporal chunk plan: the four derived quantities
//! `minimax_h3.h:690-702` (Python-semantics modulo) plus the chunk count
//! `minimax_h3_video_vae_device.cpp:584-590`, carried by [`TemporalChunkCfg`].
//!
//! # What this slice deliberately does NOT contain
//!
//! RoPE. The standalone block golden is rope-free by construction
//! (`h3_ref_vae.py:613-626 (VIDEO_VAE_BLOCK_PARAMS)`: "RoPE is off by default because the standalone block
//! golden is rope-free"); the C++ rotation at `:122-141` lands in P3.3-i together
//! with `video_vae_rope`. The block below therefore implements the `rope_cos ==
//! nullptr` path of `:124`.
//!
//! # The two choices this slice makes switchable
//!
//! Both are easy to get silently wrong, and both are carried as options so the
//! gate can be SHOWN to be sensitive to them (the construction plan's per-slice
//! mutations):
//!
//! * the fused qkv row is PER-HEAD INTERLEAVED `[head][q|k|v]`, not three
//!   contiguous q/k/v blocks ([`QkvLayout`], C++ `:103-117`);
//! * the gated SiLU takes the GATE from the FIRST half of the fused `ff.w1`
//!   output ([`GateHalves`], C++ `:202-203`).
//!
//! Two further knobs exist only to make the arithmetic pins constructive:
//! [`QkNormAffine`] (the checkpoint has no affine weight on the qk norm, C++
//! `:118-119`) and [`EpsPlacement`] (eps is added AFTER the mean, `:46`).
//!
//! # Scale1 / scale2 are NOT folded here
//!
//! `:179-186` and `:209-215` apply the learned PER-CHANNEL vectors to the branch
//! output at run time. Folding them into the projection weights is the load-time
//! C1 fold, a different layer of the port;
//! this module keeps the L2 semantics (unfolded) that the golden pins.

use crate::vae::item_plan;
use crate::vae::tensors::TensorBag;
use crate::vae::tiling::{self, TilePlan, TILE_OVERLAP_MIN, TILE_SIZE, VAE_RATIO};
use crate::vae::weights::{VideoVaeBlockCfg, VideoVaeDecoderCfg};

/// The standalone block gate geometry's token count (`h3_ref_vae.py:477 (encfcn_weight_specs)`).
///
/// It is not part of [`VideoVaeBlockCfg`] because that struct describes the block
/// itself, while `seq` is a property of the case's input.
pub const VIDEO_VAE_BLOCK_SEQ: usize = 6;

/// How the fused qkv row is laid out (C++ `:103-117`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkvLayout {
    /// `[head][q|k|v]` inside each row: the checkpoint's actual layout.
    Interleaved,
    /// Three contiguous `q`/`k`/`v` blocks: the common wrong assumption, kept so
    /// the gate can be shown to reject it.
    Contiguous,
}

/// Which half of the fused `ff.w1` output is the SiLU gate (C++ `:202-203`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateHalves {
    /// `chunk(2)` gives `[gate, up]`: the gate is the first half.
    GateFirst,
    /// The swapped reading, kept for the mutation.
    UpFirst,
}

/// Whether the qk RMSNorm carries an affine weight (C++ `:118-119`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkNormAffine {
    /// `elementwise_affine=False`: the checkpoint's qk norm has no weight.
    None,
    /// The mutation: reuse the first `dim_head` entries of `norm1.weight` as a qk
    /// affine weight (the checkpoint has none; any non-trivial vector shows the
    /// gate is sensitive to adding one).
    UseNorm1Slice,
}

/// Where `eps` enters the RMSNorm (C++ `:46`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpsPlacement {
    /// `sum / width + eps`: the baseline (`:46`).
    AfterMean,
    /// `sum / (width + eps)`: the mutation, to show the gate is sensitive to it.
    InsideDenominator,
}

/// The block's switchable choices; [`Default`] is the upstream behaviour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockOptions {
    /// The fused qkv layout.
    pub layout: QkvLayout,
    /// Which half of `ff.w1` is the gate.
    pub gate: GateHalves,
    /// Whether the qk norm is affine.
    pub qk_norm_affine: QkNormAffine,
    /// Where eps enters the RMSNorm.
    pub eps_placement: EpsPlacement,
}

impl Default for BlockOptions {
    fn default() -> Self {
        Self {
            layout: QkvLayout::Interleaved,
            gate: GateHalves::GateFirst,
            qk_norm_affine: QkNormAffine::None,
            eps_placement: EpsPlacement::AfterMean,
        }
    }
}

/// `nn.RMSNorm` over the last dim, fp64 accumulation (`minimax_h3_video_vae.cpp:38-53`).
///
/// `weight == None` is the qk-norm case (`:39`, "`weight` may be empty, which is
/// the qk-norm case (`elementwise_affine=False`)"). The sum of squares accumulates
/// in `f64` (`:45`) and eps is added to the MEAN, not to the unreduced sum (`:46`).
pub fn rms_norm_last_dim(
    x: &[f32],
    width: usize,
    weight: Option<&[f32]>,
    eps: f64,
    placement: EpsPlacement,
) -> Result<Vec<f32>, String> {
    if width == 0 || !x.len().is_multiple_of(width) {
        return Err(format!(
            "rms_norm_last_dim: {} elements do not form rows of width {width}",
            x.len()
        ));
    }
    if let Some(w) = weight {
        if w.len() != width {
            return Err(format!(
                "rms_norm_last_dim: weight has {} elements, want {width}",
                w.len()
            ));
        }
    }
    let rows = x.len() / width;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * width..(r + 1) * width];
        let mut sum = 0.0f64;
        for value in row {
            sum += *value as f64 * *value as f64;
        }
        let mean = match placement {
            EpsPlacement::AfterMean => sum / width as f64 + eps,
            EpsPlacement::InsideDenominator => sum / (width as f64 + eps),
        };
        let inv = 1.0 / mean.sqrt();
        for (i, value) in row.iter().enumerate() {
            let mut scaled = *value as f64 * inv;
            if let Some(w) = weight {
                scaled *= w[i] as f64;
            }
            out[r * width + i] = scaled as f32;
        }
    }
    Ok(out)
}

/// `SiluF` (`minimax_h3_video_vae.cpp:55`): `x / (1 + exp(-x))` in f32.
#[inline]
pub fn silu_f(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `y = x @ W^T + b` with `W` `[out, in]`, fp64 accumulation
/// (`minimax_h3_video_vae.cpp:57-73`).
///
/// The accumulation order is the C++'s: the bias seeds the accumulator and the
/// products then run over `in_features` in order (`:64-68`). That is deliberately
/// NOT NumPy's BLAS order, so this function is not expected to be bit-identical to
/// the twin; the case's own `f32_block` gate is what judges it.
#[allow(clippy::too_many_arguments)]
pub fn linear_rows(
    x: &[f32],
    rows: usize,
    in_features: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    out_features: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != rows * in_features {
        return Err(format!(
            "linear_rows: x has {} elements, want {}",
            x.len(),
            rows * in_features
        ));
    }
    if weight.len() != out_features * in_features {
        return Err(format!(
            "linear_rows: weight has {} elements, want {}",
            weight.len(),
            out_features * in_features
        ));
    }
    if let Some(b) = bias {
        if b.len() != out_features {
            return Err(format!(
                "linear_rows: bias has {} elements, want {out_features}",
                b.len()
            ));
        }
    }
    let mut out = vec![0.0f32; rows * out_features];
    for r in 0..rows {
        let row = &x[r * in_features..(r + 1) * in_features];
        for o in 0..out_features {
            let mut acc = match bias {
                Some(b) => b[o] as f64,
                None => 0.0f64,
            };
            let w_row = &weight[o * in_features..(o + 1) * in_features];
            for i in 0..in_features {
                acc += row[i] as f64 * w_row[i] as f64;
            }
            out[r * out_features + o] = acc as f32;
        }
    }
    Ok(out)
}

/// The three per-head tensors [`split_qkv`] returns, each `[seq * heads, dim_head]`.
pub type Qkv = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Split the fused qkv projection into `q`/`k`/`v`, each `[seq * heads, dim_head]`
/// (`minimax_h3_video_vae.cpp:103-117`; twin `h3_ref_vae.py:680-699 (split_qkv)`).
pub fn split_qkv(
    qkv: &[f32],
    seq: usize,
    heads: usize,
    dim_head: usize,
    layout: QkvLayout,
) -> Result<Qkv, String> {
    let inner = heads * dim_head;
    if qkv.len() != seq * 3 * inner {
        return Err(format!(
            "split_qkv: qkv has {} elements, want {}",
            qkv.len(),
            seq * 3 * inner
        ));
    }
    let mut q = vec![0.0f32; seq * inner];
    let mut k = vec![0.0f32; seq * inner];
    let mut v = vec![0.0f32; seq * inner];
    for s in 0..seq {
        let row = &qkv[s * 3 * inner..(s + 1) * 3 * inner];
        match layout {
            QkvLayout::Interleaved => {
                for head in 0..heads {
                    let src = head * 3 * dim_head;
                    let dst = head * dim_head;
                    for d in 0..dim_head {
                        q[s * inner + dst + d] = row[src + d];
                        k[s * inner + dst + d] = row[src + dim_head + d];
                        v[s * inner + dst + d] = row[src + 2 * dim_head + d];
                    }
                }
            }
            QkvLayout::Contiguous => {
                for j in 0..inner {
                    q[s * inner + j] = row[j];
                    k[s * inner + j] = row[inner + j];
                    v[s * inner + j] = row[2 * inner + j];
                }
            }
        }
    }
    Ok((q, k, v))
}

// ---------------------------------------------------------------------------
// Load-time folds (P6.2 step 3a sub-step 1d; frozen op-surface contract).
//
// The upstream device path's own note for this decoder is "NO NEW KERNELS"
// (in its design doc). The device assembly instead reuses
// the frozen ops for the two linear layers whose host form is `h += projected *
// scale[d]` and the fused qkv projection. That reuse costs exactly two load-time
// folds, implemented here as pure host functions so they are testable with no GPU:
//
//   * F1 `fold_qkv_rows_interleaved_to_sections`: a pure OUTPUT-ROW permutation.
//     The checkpoint's `to_qkv` row is per-head interleaved (`[head][q|k|v]`,
//     [`QkvLayout::Interleaved`], `:277-287`), while the FMHA closure's PackedQkv
//     row is the section order `[q_all | k_all | v_all]` -- the addressing
//     `dit/device_tables.rs::packed_qkv_view` (base 0/inner/2*inner, head_stride
//     `dim_head`, row_stride `3*inner`) pins, which is exactly what
//     [`split_qkv`]'s `QkvLayout::Contiguous` branch reads. Because a GEMM output
//     row is a dot product of the WHOLE weight row, moving whole rows cannot change
//     any product: `permute_rows(W) * x + permute(b)` is the row-permuted
//     `W * x + b`, bit for bit. F1 therefore IS bit-exact.
//   * F2 `fold_channel_scale_into_rows`: multiplies each OUTPUT row by that
//     channel's scale, so the device residual can be a plain `add_bf16`. This is
//     NOT bit-exact: `(x*W)*s` and `x*(W*s)` associate differently and round at a
//     different point. It is an ACCOUNTING ITEM (op-surface contract), never an
//     equivalence claim; the difference is one rounding per output element.
// ---------------------------------------------------------------------------

/// The named shape refusal for [`fold_qkv_rows_interleaved_to_sections`].
///
/// Pure, in the style of the device surface's `checked_*` validators
/// (`ig-kernels/src/ops.rs:63-392`): a wrong length is refused by name instead of
/// being silently truncated or allowed to index-panic.
///
/// `weight` is `[out_features, in_features]`; only its total length is known here,
/// so the row width `in_features = weight_len / out_features` must divide exactly.
/// Returns `out_features = 3 * heads * dim_head`.
pub fn checked_qkv_fold_shape(
    weight_len: usize,
    bias_len: usize,
    heads: usize,
    dim_head: usize,
) -> Result<usize, String> {
    if heads == 0 || dim_head == 0 {
        return Err(format!(
            "vit3d_fold_qkv_rows: heads/dim_head must be positive, got {heads}/{dim_head}"
        ));
    }
    let out_features = 3 * heads * dim_head;
    if weight_len == 0 || !weight_len.is_multiple_of(out_features) {
        return Err(format!(
            "vit3d_fold_qkv_rows: weight has {weight_len} elements, want a positive multiple \
             of 3*heads*dim_head = {out_features}"
        ));
    }
    if bias_len != out_features {
        return Err(format!(
            "vit3d_fold_qkv_rows: bias has {bias_len} elements, want 3*heads*dim_head = \
             {out_features}"
        ));
    }
    Ok(out_features)
}

/// F1: permute the OUTPUT ROWS of `to_qkv`'s weight (and its bias) from the
/// checkpoint's per-head interleaved `[head][q|k|v]` layout
/// ([`QkvLayout::Interleaved`], `:277-287`) into the FMHA closure's PackedQkv
/// section order `[q_all | k_all | v_all]`.
///
/// The reading of section order is pinned by `dit/device_tables.rs::packed_qkv_view`
/// (section bases `0`/`inner`/`2*inner`, `head_stride = dim_head`), which the DiT
/// device forward consumes and which is exactly [`split_qkv`]'s
/// [`QkvLayout::Contiguous`] branch. The row map is therefore derived from
/// `split_qkv`'s own index arithmetic, not guessed:
///
/// ```text
///   section = new_row / inner        // 0 = q, 1 = k, 2 = v
///   within  = new_row % inner        // head * dim_head + d
///   head    = within / dim_head
///   d       = within % dim_head
///   source  = head * 3*dim_head + section*dim_head + d
/// ```
///
/// [`split_qkv`]`(folded_w * x + folded_b, Contiguous)` must equal
/// `split_qkv(w * x + b, Interleaved)` bit for bit; this is asserted by P8
/// in the test module below.
pub fn fold_qkv_rows_interleaved_to_sections(
    weight: &[f32],
    bias: &[f32],
    heads: usize,
    dim_head: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let out_features = checked_qkv_fold_shape(weight.len(), bias.len(), heads, dim_head)?;
    let in_features = weight.len() / out_features;
    let inner = heads * dim_head;
    let source_row = |new_row: usize| -> usize {
        let section = new_row / inner;
        let within = new_row % inner;
        let head = within / dim_head;
        let d = within % dim_head;
        head * 3 * dim_head + section * dim_head + d
    };
    let mut folded_w = vec![0.0f32; weight.len()];
    let mut folded_b = vec![0.0f32; out_features];
    for new_row in 0..out_features {
        let src = source_row(new_row);
        folded_w[new_row * in_features..(new_row + 1) * in_features]
            .copy_from_slice(&weight[src * in_features..(src + 1) * in_features]);
        folded_b[new_row] = bias[src];
    }
    Ok((folded_w, folded_b))
}

/// The named shape refusal for [`fold_channel_scale_into_rows`]. Pure, same house
/// style as [`checked_qkv_fold_shape`].
pub fn checked_channel_scale_fold_shape(
    weight_len: usize,
    scale_len: usize,
    out_features: usize,
    in_features: usize,
) -> Result<(), String> {
    if out_features == 0 || in_features == 0 {
        return Err(format!(
            "vit3d_fold_channel_scale: out_features/in_features must be positive, got \
             {out_features}/{in_features}"
        ));
    }
    if weight_len != out_features * in_features {
        return Err(format!(
            "vit3d_fold_channel_scale: weight has {weight_len} elements, want \
             out_features*in_features = {}",
            out_features * in_features
        ));
    }
    if scale_len != out_features {
        return Err(format!(
            "vit3d_fold_channel_scale: scale has {scale_len} elements, want out_features = \
             {out_features}"
        ));
    }
    Ok(())
}

/// F2: fold the learned per-channel residual scale into the OUTPUT ROWS of
/// `to_out` / `ff.w2`: `w'[o, :] = w[o, :] * scale[o]`, so the device residual
/// becomes the plain `add_bf16(h, h, projected)`.
///
/// **THE BIAS MUST BE FOLDED WITH THE SAME SCALE.** The host computes
/// `(x . W^T + b) * s`, so scaling only the weight rows leaves the bias unscaled and
/// changes the arithmetic by a FIRST-ORDER term, not by rounding. A bias is a
/// `[out_features, 1]` weight, so this same function folds it with `in_features = 1`.
/// The P6.2 step 3a arm A (see `reports/mxh3/p6.2-eight-card-e2e/`) measured exactly
/// this: folding the weight rows alone gave a relative gap of 1.14 (a broken path),
/// while folding the bias too gave 7.09e-08 -- one f32 epsilon, i.e. a true rounding
/// band. The original contract text mentioned only the weight rows; that omission is
/// recorded as a contract correction rather than quietly absorbed.
///
/// **This is NOT bit-exact against the host's `h += projected * scale[d]`.** The
/// host multiplies the finished accumulator `(x*W)*s`; the folded form multiplies
/// each product `x*(W*s)`, so the two associate differently and can round at a
/// different point (order one rounding per output element). The contract registers
/// that difference as an ACCOUNTING ITEM for the known-band list, not as an
/// equivalence. The `scale == 1.0` identity IS bit-exact and is asserted by P9
/// (op-surface contract): a fold that rounded even when there was nothing to fold
/// would be introducing error it has no right to.
pub fn fold_channel_scale_into_rows(
    weight: &[f32],
    scale: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, String> {
    checked_channel_scale_fold_shape(weight.len(), scale.len(), out_features, in_features)?;
    let mut folded = vec![0.0f32; weight.len()];
    for o in 0..out_features {
        let s = scale[o];
        for i in 0..in_features {
            folded[o * in_features + i] = weight[o * in_features + i] * s;
        }
    }
    Ok(folded)
}

/// Full (non-causal) per-head attention, fp64 accumulation
/// (`minimax_h3_video_vae.cpp:143-174`; twin `h3_ref_vae.py:583-593 (enchead_weights)`).
///
/// `q`/`k`/`v` are `[seq * heads, dim_head]`. The scale is `1/sqrt(dim_head)`
/// (`:144`) and every query attends to every key of the single sequence: this
/// graph is not segmented and not causal.
pub fn video_vae_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq: usize,
    heads: usize,
    dim_head: usize,
) -> Result<Vec<f32>, String> {
    let rows = seq * heads;
    for (name, values) in [("q", q), ("k", k), ("v", v)] {
        if values.len() != rows * dim_head {
            return Err(format!(
                "video_vae_attention: {name} has {} elements, want {}",
                values.len(),
                rows * dim_head
            ));
        }
    }
    let scale = 1.0 / (dim_head as f64).sqrt();
    let mut out = vec![0.0f32; rows * dim_head];
    let mut probs = vec![0.0f64; seq];
    for head in 0..heads {
        for i in 0..seq {
            let q_row = &q[(i * heads + head) * dim_head..(i * heads + head + 1) * dim_head];
            let mut max_score = f64::NEG_INFINITY;
            for j in 0..seq {
                let k_row = &k[(j * heads + head) * dim_head..(j * heads + head + 1) * dim_head];
                let mut dot = 0.0f64;
                for d in 0..dim_head {
                    dot += q_row[d] as f64 * k_row[d] as f64;
                }
                probs[j] = dot * scale;
                if probs[j] > max_score {
                    max_score = probs[j];
                }
            }
            let mut denom = 0.0f64;
            for p in probs.iter_mut() {
                *p = (*p - max_score).exp();
                denom += *p;
            }
            for d in 0..dim_head {
                let mut acc = 0.0f64;
                for (j, p) in probs.iter().enumerate() {
                    acc += *p * v[(j * heads + head) * dim_head + d] as f64;
                }
                out[(i * heads + head) * dim_head + d] = (acc / denom) as f32;
            }
        }
    }
    Ok(out)
}

/// Per-token 3D RoPE tables, `[seq, rot_dim]`, each row carrying TWO duplicated
/// halves of the `[n_dim * freqs]` per-axis block.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeTables {
    /// Cosine table, `[seq, rot_dim]`.
    pub cos: Vec<f32>,
    /// Sine table, `[seq, rot_dim]`.
    pub sin: Vec<f32>,
    /// Rotated head dimensions (`== rope_apply_dim`).
    pub rot_dim: usize,
    /// Rows, `latent_t * latent_h * latent_w + num_suffix`.
    pub seq: usize,
}

/// Documented departures from the RoPE baseline (`minimax_h3_video_vae.cpp:228-275`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RopeOptions {
    /// The `[n_dim * freqs]` block is written ONCE instead of tiled twice, so
    /// the second half of every row keeps the `cos = 1 / sin = 0` identity.
    pub tile_once: bool,
    /// Coordinates use the symmetric `i / (n - 1)` arange instead of the
    /// baseline `(i + 0.5) / n` ("length_normalized") one.
    pub coord_symmetric: bool,
}

/// The number of rotary axes (`kNDim`, `minimax_h3_video_vae.cpp:230`).
pub const ROPE_N_DIM: usize = 3;

/// 3D RoPE tables (`MiniMaxH3VideoVaeRope`, `minimax_h3_video_vae.cpp:228-275`;
/// twin `h3_ref_vae.py:702-719 (apply_video_vae_rope)`,
/// `:722-734 (video_vae_attention)`).
///
/// Coordinates are "length_normalized": `2 * ((i + 0.5) / n) - 1` in `[-1, 1)`,
/// scaled by `2 * pi` (`use_angle=True`). The per-axis frequency blocks are
/// concatenated in `[t, h, w]` order and then TILED TWICE to fill `rot_dim`.
/// The suffix rows (register tokens followed by the zero cls row) keep
/// `cos = 1 / sin = 0`, i.e. RoPE identity.
pub fn video_vae_rope(
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    num_suffix: usize,
    rope_apply_dim: usize,
    rope_theta: f64,
    options: RopeOptions,
) -> Result<RopeTables, String> {
    if rope_apply_dim == 0 || !rope_apply_dim.is_multiple_of(2 * ROPE_N_DIM) {
        return Err(format!(
            "video_vae_rope: rope_apply_dim {rope_apply_dim} must be a positive multiple \
             of {} (2 * n_dim)",
            2 * ROPE_N_DIM
        ));
    }
    if latent_t == 0 || latent_h == 0 || latent_w == 0 {
        return Err("video_vae_rope: latent_t/h/w must be positive".to_string());
    }
    let freqs = rope_apply_dim / (2 * ROPE_N_DIM);
    let rot_dim = 2 * ROPE_N_DIM * freqs;
    let patches = latent_t * latent_h * latent_w;
    let seq = patches + num_suffix;
    let half = ROPE_N_DIM * freqs;

    let step = (2 * ROPE_N_DIM) as f64 / rope_apply_dim as f64;
    let inv_freq: Vec<f64> = (0..freqs)
        .map(|i| 1.0 / rope_theta.powf(i as f64 * step))
        .collect();

    // `coord(i, n)`: the baseline is length_normalized; the mutation is the
    // symmetric arange. `n == 1` has no span, so both conventions give 0.
    let coord = |index: usize, size: usize| -> f64 {
        if options.coord_symmetric {
            if size <= 1 {
                0.0
            } else {
                2.0 * (index as f64 / (size as f64 - 1.0)) - 1.0
            }
        } else {
            2.0 * ((index as f64 + 0.5) / size as f64) - 1.0
        }
    };

    let mut cos = vec![1.0f32; seq * rot_dim];
    let mut sin = vec![0.0f32; seq * rot_dim];
    for p in 0..patches {
        let w = p % latent_w;
        let h = (p / latent_w) % latent_h;
        let t = p / (latent_w * latent_h);
        let ids = [coord(t, latent_t), coord(h, latent_h), coord(w, latent_w)];
        for (axis, id) in ids.iter().enumerate() {
            for (i, freq) in inv_freq.iter().enumerate() {
                let angle = 2.0 * std::f64::consts::PI * id * freq;
                let slot = axis * freqs + i;
                let (c, s) = (angle.cos() as f32, angle.sin() as f32);
                cos[p * rot_dim + slot] = c;
                sin[p * rot_dim + slot] = s;
                if !options.tile_once {
                    // `.tile(2)`: the `[n_dim * freqs]` block is repeated.
                    cos[p * rot_dim + half + slot] = c;
                    sin[p * rot_dim + half + slot] = s;
                }
            }
        }
    }
    Ok(RopeTables {
        cos,
        sin,
        rot_dim,
        seq,
    })
}

/// Apply 3D RoPE to `[seq, heads, dim_head]` values (`func.py:82-102`; C++
/// `minimax_h3_video_vae.cpp:122-141`).
///
/// The tables carry two duplicated halves, so the paired update below is a
/// rotation (norm-preserving) on the first `rot_dim` dims of each `(token, head)`
/// row; dims at or beyond `rot_dim` are copied through untouched.
pub fn apply_video_vae_rope(
    values: &[f32],
    seq: usize,
    heads: usize,
    dim_head: usize,
    tables: &RopeTables,
) -> Result<Vec<f32>, String> {
    let rot_dim = tables.rot_dim;
    if rot_dim == 0 || !rot_dim.is_multiple_of(2) || rot_dim > dim_head {
        return Err(format!(
            "apply_video_vae_rope: rot_dim {rot_dim} must be even and <= dim_head {dim_head}"
        ));
    }
    if tables.seq != seq || tables.cos.len() != seq * rot_dim || tables.sin.len() != seq * rot_dim {
        return Err(format!(
            "apply_video_vae_rope: tables are [{} rows, {}], want [{seq} rows, {rot_dim}]",
            tables.seq,
            tables.cos.len() / rot_dim.max(1)
        ));
    }
    if values.len() != seq * heads * dim_head {
        return Err(format!(
            "apply_video_vae_rope: values have {} elements, want {}",
            values.len(),
            seq * heads * dim_head
        ));
    }
    let half = rot_dim / 2;
    let mut out = values.to_vec();
    for s in 0..seq {
        let cos = &tables.cos[s * rot_dim..(s + 1) * rot_dim];
        let sin = &tables.sin[s * rot_dim..(s + 1) * rot_dim];
        for head in 0..heads {
            let base = (s * heads + head) * dim_head;
            let lo: Vec<f32> = out[base..base + half].to_vec();
            let hi: Vec<f32> = out[base + half..base + rot_dim].to_vec();
            for i in 0..half {
                out[base + i] = lo[i] * cos[i] - hi[i] * sin[i];
                out[base + half + i] = hi[i] * cos[half + i] + lo[i] * sin[half + i];
            }
        }
    }
    Ok(out)
}

/// One decoder TransformerBlock (`minimax_h3_video_vae.cpp:78-218`; twin
/// `h3_ref_vae.py:629-653 (video_vae_block_weights)`).
///
/// `hidden` is `[seq, dim]`, flattened. `bag` is the block's weight bag and
/// `prefix` its key prefix (`"block"` for the standalone gate, or
/// `"transformer_blocks.N"` inside the whole decoder).
pub fn video_vae_block(
    hidden: &[f32],
    seq: usize,
    cfg: &VideoVaeBlockCfg,
    bag: &TensorBag,
    prefix: &str,
    options: BlockOptions,
    rope: Option<&RopeTables>,
) -> Result<Vec<f32>, String> {
    let dim = cfg.dim;
    let heads = cfg.heads;
    let dim_head = cfg.dim_head;
    let inner = heads * dim_head;
    if seq == 0 || dim == 0 || heads == 0 || dim_head == 0 {
        return Err("video_vae_block: bad geometry".to_string());
    }
    if hidden.len() != seq * dim {
        return Err(format!(
            "video_vae_block: hidden has {} elements, want {}",
            hidden.len(),
            seq * dim
        ));
    }
    let key = |suffix: &str| format!("{prefix}.{suffix}");
    let norm1 = bag.get(&key("norm1.weight"))?.data();
    let norm2 = bag.get(&key("norm2.weight"))?.data();
    let scale1 = bag.get(&key("scale1"))?.data();
    let scale2 = bag.get(&key("scale2"))?.data();
    let qkv_w = bag.get(&key("attn.to_qkv.weight"))?.data();
    let qkv_b = bag.get(&key("attn.to_qkv.bias"))?.data();
    let out_w = bag.get(&key("attn.to_out.weight"))?.data();
    let out_b = bag.get(&key("attn.to_out.bias"))?.data();
    let w1_w = bag.get(&key("ff.w1.weight"))?.data();
    let w1_b = bag.get(&key("ff.w1.bias"))?.data();
    let w2_w = bag.get(&key("ff.w2.weight"))?.data();
    let w2_b = bag.get(&key("ff.w2.bias"))?.data();

    let mut h = hidden.to_vec();

    // --- attention branch (`:94-187`) ---
    let normed = rms_norm_last_dim(
        h_norm_input(&h, seq, dim),
        dim,
        Some(norm1),
        cfg.eps,
        options.eps_placement,
    )?;
    let qkv = linear_rows(&normed, seq, dim, qkv_w, Some(qkv_b), 3 * inner)?;
    let (q, k, v) = split_qkv(&qkv, seq, heads, dim_head, options.layout)?;
    // `:118-120`: the qk RMSNorm has NO affine weight in this checkpoint.
    let qk_weight = match options.qk_norm_affine {
        QkNormAffine::None => None,
        QkNormAffine::UseNorm1Slice => {
            if norm1.len() < dim_head {
                return Err(format!(
                    "video_vae_block: the qk affine mutation needs {dim_head} entries, \
                     norm1 has {}",
                    norm1.len()
                ));
            }
            Some(&norm1[..dim_head])
        }
    };
    let q = rms_norm_last_dim(&q, dim_head, qk_weight, cfg.eps, options.eps_placement)?;
    let k = rms_norm_last_dim(&k, dim_head, qk_weight, cfg.eps, options.eps_placement)?;
    // `:122-141`: 3D RoPE on q and k, AFTER the qk norm and BEFORE attention.
    // The tables are per TOKEN (shared across heads) and cover only `rot_dim`
    // head dims; the rest pass through.
    let (q, k) = match rope {
        Some(tables) => (
            apply_video_vae_rope(&q, seq, heads, dim_head, tables)?,
            apply_video_vae_rope(&k, seq, heads, dim_head, tables)?,
        ),
        None => (q, k),
    };
    let attn = video_vae_attention(&q, &k, &v, seq, heads, dim_head)?;
    let projected = linear_rows(&attn, seq, inner, out_w, Some(out_b), dim)?;
    // `:179-186`: scale1 is a learned PER-CHANNEL vector, applied unfolded.
    for s in 0..seq {
        for d in 0..dim {
            h[s * dim + d] += projected[s * dim + d] * scale1[d];
        }
    }

    // --- feed-forward branch, gated SiLU (`:189-216`) ---
    let normed = rms_norm_last_dim(
        h_norm_input(&h, seq, dim),
        dim,
        Some(norm2),
        cfg.eps,
        options.eps_placement,
    )?;
    let ff_inner = cfg.ff_inner;
    let fused = linear_rows(&normed, seq, dim, w1_w, Some(w1_b), 2 * ff_inner)?;
    let mut act = vec![0.0f32; seq * ff_inner];
    for s in 0..seq {
        let row = &fused[s * 2 * ff_inner..(s + 1) * 2 * ff_inner];
        for i in 0..ff_inner {
            // `:202-203`: chunk(2) gives [gate, up]; the gate is the FIRST half.
            act[s * ff_inner + i] = match options.gate {
                GateHalves::GateFirst => silu_f(row[i]) * row[ff_inner + i],
                GateHalves::UpFirst => silu_f(row[ff_inner + i]) * row[i],
            };
        }
    }
    let projected = linear_rows(&act, seq, ff_inner, w2_w, Some(w2_b), dim)?;
    // `:209-215`: scale2, likewise per channel and unfolded.
    for s in 0..seq {
        for d in 0..dim {
            h[s * dim + d] += projected[s * dim + d] * scale2[d];
        }
    }
    Ok(h)
}

/// The norm's input is the current `h`; the C++ normalises a COPY (`:96`, `:191`)
/// and leaves `h` untouched, so this is a plain borrow of the same values.
#[inline]
fn h_norm_input(h: &[f32], seq: usize, dim: usize) -> &[f32] {
    debug_assert_eq!(h.len(), seq * dim);
    h
}

/// LayerNorm over the last dim: mean AND variance removed, affine applied,
/// fp64 accumulation (`minimax_h3_video_vae.cpp:321-338`; twin
/// `h3_ref_vae.py:738-748 (video_vae_block)`).
///
/// This is deliberately NOT the blocks' RMSNorm: `norm_out` subtracts the mean
/// and carries both a weight and a bias.
pub fn layer_norm_last_dim(
    x: &[f32],
    rows: usize,
    width: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f64,
) -> Result<Vec<f32>, String> {
    if rows == 0 || width == 0 || x.len() != rows * width {
        return Err(format!(
            "layer_norm_last_dim: x has {} elements, want {rows} rows x {width}",
            x.len()
        ));
    }
    if weight.len() != width {
        return Err(format!(
            "layer_norm_last_dim: weight has {} entries, want {width}",
            weight.len()
        ));
    }
    if let Some(bias) = bias {
        if bias.len() != width {
            return Err(format!(
                "layer_norm_last_dim: bias has {} entries, want {width}",
                bias.len()
            ));
        }
    }
    let mut out = vec![0.0f32; x.len()];
    for row in 0..rows {
        let src = &x[row * width..(row + 1) * width];
        let mean = src.iter().map(|v| *v as f64).sum::<f64>() / width as f64;
        let var = src
            .iter()
            .map(|v| {
                let d = *v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / width as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..width {
            let value = (src[i] as f64 - mean) * inv * weight[i] as f64;
            out[row * width + i] = match bias {
                Some(bias) => (value + bias[i] as f64) as f32,
                None => value as f32,
            };
        }
    }
    Ok(out)
}

/// The decoded frame shape (`MiniMaxH3VideoFrameShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedFrames {
    /// Output channels.
    pub channels: usize,
    /// `latent_t * patch_t`.
    pub t: usize,
    /// `latent_h * patch`.
    pub h: usize,
    /// `latent_w * patch`.
    pub w: usize,
}

/// Documented departures from the whole-decoder baseline
/// (`minimax_h3_video_vae.cpp:276-380`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeOptions {
    /// Use the blocks' affine-free RMSNorm for `norm_out` instead of the
    /// baseline LayerNorm (mean not subtracted, no affine).
    pub norm_out_rms: bool,
    /// Make the cls row a learned vector instead of the explicit ZERO row.
    /// The vector is mutation-only input (no checkpoint tensor backs it).
    pub cls_learned: bool,
    /// Documented departures from the 3D RoPE baseline (slice P3.3-i).
    pub rope: RopeOptions,
}

/// Whole ViT3D decoder (`MiniMaxH3VideoVaeDecode`,
/// `minimax_h3_video_vae.cpp:276-380`; twin `h3_ref_vae.py:883-934 (video_vae_decode)`).
///
/// `latent` is `[C, T, H, W]` flattened with `C` outermost. The graph is:
/// `_pack_tensors_3d` (`:287-295`) -> `x_embedder` + learned registers + an
/// explicit ZERO cls row (`:297-311`) -> 3D RoPE (`:312-313`) -> the block stack
/// (`:315-319`) -> a LAYER norm `norm_out` (`:321-338`) -> `proj_out` on the patch
/// rows (`:340-345`) -> `_unpack_tensors_3d` (`:347-372`).
#[allow(clippy::too_many_arguments)]
pub fn video_vae_decode(
    latent: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &VideoVaeDecoderCfg,
    bag: &TensorBag,
    options: DecodeOptions,
) -> Result<(Vec<f32>, DecodedFrames), String> {
    let dim = cfg.block.dim;
    let patches = latent_t * latent_h * latent_w;
    let num_suffix = 1 + cfg.num_register_tokens; // register tokens + cls
    let seq = patches + num_suffix;
    if latent_t == 0 || latent_h == 0 || latent_w == 0 || dim == 0 {
        return Err("video_vae_decode: bad geometry".to_string());
    }
    if latent.len() != cfg.in_channels * patches {
        return Err(format!(
            "video_vae_decode: latent has {} elements, want {} (in_channels x patches)",
            latent.len(),
            cfg.in_channels * patches
        ));
    }

    // `:287-295`: [C,T,H,W] -> [T*H*W, C] (channels last).
    let tokens = transpose_latent_to_tokens(latent, cfg.in_channels, patches);

    // `:297-311`: x_embedder, then [patches | register_tokens | zero cls].
    let mut hidden = vec![0.0f32; seq * dim];
    let embedded = linear_rows(
        &tokens,
        patches,
        cfg.in_channels,
        bag.get("x_embedder.weight")?.data(),
        Some(bag.get("x_embedder.bias")?.data()),
        dim,
    )?;
    hidden[..patches * dim].copy_from_slice(&embedded);
    let registers = bag.get("register_tokens")?.data();
    if registers.len() != cfg.num_register_tokens * dim {
        return Err(format!(
            "video_vae_decode: register_tokens has {} entries, want {}",
            registers.len(),
            cfg.num_register_tokens * dim
        ));
    }
    hidden[patches * dim..(patches + cfg.num_register_tokens) * dim].copy_from_slice(registers);
    // `:308-311`: the cls row is the explicit ZERO row the init already wrote.
    if options.cls_learned {
        let learned = crate::h3rand::h3_rand_f32("videovae.dec.cls.mutation", dim);
        let base = (seq - 1) * dim;
        hidden[base..base + dim].copy_from_slice(&learned);
    }

    // `:312-313`: the 3D RoPE tables, suffix rows at the identity.
    let tables = video_vae_rope(
        latent_t,
        latent_h,
        latent_w,
        num_suffix,
        cfg.rope_apply_dim,
        cfg.rope_theta,
        options.rope,
    )?;

    // `:315-319`: the block stack, each block rotating q/k with the same tables.
    for layer in 0..cfg.num_layers {
        let prefix = format!("transformer_blocks.{layer}");
        hidden = video_vae_block(
            &hidden,
            seq,
            &cfg.block,
            bag,
            &prefix,
            BlockOptions::default(),
            Some(&tables),
        )?;
    }

    // `:321-338`: norm_out is a LAYER norm (mean subtracted, affine).
    hidden = if options.norm_out_rms {
        rms_norm_last_dim(&hidden, dim, None, cfg.eps, EpsPlacement::AfterMean)?
    } else {
        layer_norm_last_dim(
            &hidden,
            seq,
            dim,
            bag.get("norm_out.weight")?.data(),
            Some(bag.get("norm_out.bias")?.data()),
            cfg.eps,
        )?
    };

    // `:340-345`: proj_out on the patch rows only (the suffix rows are dropped).
    let patch_dim = cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch;
    let projected = linear_rows(
        &hidden[..patches * dim],
        patches,
        dim,
        bag.get("proj_out.weight")?.data(),
        Some(bag.get("proj_out.bias")?.data()),
        patch_dim,
    )?;

    // `:347-372`: _unpack_tensors_3d, [patches, C*pt*ps*ps] -> [C, T*pt, H*ps, W*ps].
    unpack_video_patches_3d(&projected, cfg, latent_t, latent_h, latent_w)
}

/// `:287-295`: the entry transpose `[C, T, H, W] -> [T*H*W, C]` (channels last).
///
/// A LAYOUT move, not an operator. `video_vae_decode` runs it on the host, and the device
/// assembly uploads its result (P6.2 step 3a contract). Extracted so the host
/// decoder and the device assembly have ONE implementation and cannot drift.
pub fn transpose_latent_to_tokens(latent: &[f32], in_channels: usize, patches: usize) -> Vec<f32> {
    let mut tokens = vec![0.0f32; patches * in_channels];
    for p in 0..patches {
        for c in 0..in_channels {
            tokens[p * in_channels + c] = latent[c * patches + p];
        }
    }
    tokens
}

/// `:347-372`: `_unpack_tensors_3d`, `[patches, C*pt*ps*ps] -> [C, T*pt, H*ps, W*ps]`.
///
/// The export pixel-shuffle is a LAYOUT expansion, not an operator: the device assembly
/// downloads `[patches, patch_dim]` and runs this on the host.
/// Moved out of `video_vae_decode` verbatim, so the host path and the device path share one
/// implementation rather than two copies that must agree.
pub fn unpack_video_patches_3d(
    projected: &[f32],
    cfg: &VideoVaeDecoderCfg,
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
) -> Result<(Vec<f32>, DecodedFrames), String> {
    let patches = latent_t * latent_h * latent_w;
    let patch_dim = cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch;
    if latent_t == 0 || latent_h == 0 || latent_w == 0 || patch_dim == 0 {
        return Err("unpack_video_patches_3d: bad geometry".to_string());
    }
    if projected.len() != patches * patch_dim {
        return Err(format!(
            "unpack_video_patches_3d: projected has {} elements, want {} \
             (patches x out_channels*patch_t*patch*patch)",
            projected.len(),
            patches * patch_dim
        ));
    }
    let pt = cfg.patch_t;
    let ps = cfg.patch;
    let video_t = latent_t * pt;
    let video_h = latent_h * ps;
    let video_w = latent_w * ps;
    let mut frames = vec![0.0f32; cfg.out_channels * video_t * video_h * video_w];
    for ti in 0..latent_t {
        for hi in 0..latent_h {
            for wi in 0..latent_w {
                let row = (ti * latent_h + hi) * latent_w + wi;
                let mut k = 0;
                for c in 0..cfg.out_channels {
                    for r in 0..pt {
                        for p in 0..ps {
                            for q in 0..ps {
                                let dst = ((c * video_t + ti * pt + r) * video_h + hi * ps + p)
                                    * video_w
                                    + wi * ps
                                    + q;
                                frames[dst] = projected[row * patch_dim + k];
                                k += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((
        frames,
        DecodedFrames {
            channels: cfg.out_channels,
            t: video_t,
            h: video_h,
            w: video_w,
        },
    ))
}

// ---------------------------------------------------------------------------
// Temporal chunk planning (P3.3-k)
// ---------------------------------------------------------------------------
//
// `MiniMaxH3VideoVaeDecoderConfig`'s derived temporal-chunk accessors
// (`minimax_h3.h:690-702`) and the device path's chunk count
// (`minimax_h3_video_vae_device.cpp:584-590`). The vendored header writes both
// remainders in PYTHON semantics (`((-a) % b + b) % b`); C's truncated `%` gives
// a NEGATIVE remainder, which upstream explicitly gates against
// (`test_minimax_h3.cpp:2817-2820`). This port keeps the Python form and carries
// the truncated form behind [`TemporalChunkOptions::c_remainder`] so the gate can
// be shown to reject it.

/// The shipped `clip_length` (`minimax_h3.h:686`).
pub const TEMPORAL_CLIP_LENGTH: i64 = 17;
/// The shipped `token_drop` (`minimax_h3.h:687`).
pub const TEMPORAL_TOKEN_DROP: i64 = 3;
/// The shipped `vae_ratio_t`, the product of the temporal downsample factors
/// (`minimax_h3.h:688`).
pub const TEMPORAL_VAE_RATIO_T: i64 = 4;

/// The temporal-chunk configuration fields (`minimax_h3.h:686-688`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TemporalChunkCfg {
    /// `clip_length` (`minimax_h3.h:686`): the checkpoint's clip length.
    pub clip_length: i64,
    /// `token_drop` (`minimax_h3.h:687`): latent tokens dropped per clip.
    pub token_drop: i64,
    /// `vae_ratio_t` (`minimax_h3.h:688`): `prod(temporal_downsample_factors)`.
    pub vae_ratio_t: i64,
}

impl Default for TemporalChunkCfg {
    /// The shipped defaults 17 / 3 / 4 (`minimax_h3.h:686-688`).
    fn default() -> Self {
        Self {
            clip_length: TEMPORAL_CLIP_LENGTH,
            token_drop: TEMPORAL_TOKEN_DROP,
            vae_ratio_t: TEMPORAL_VAE_RATIO_T,
        }
    }
}

/// Documented departures from the temporal-chunk baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TemporalChunkOptions {
    /// Use C's (and Rust's) TRUNCATED `%` for the two remainders instead of the
    /// baseline's Python-semantics `((-a) % b + b) % b` (`minimax_h3.h:693-699`).
    /// For the shipped 17/3/4 this makes `frame_pre_padding = -1` and
    /// `token_overlap = -3`, i.e. exactly the negative pre-padding upstream gates
    /// against (`test_minimax_h3.cpp:2817-2820`). It is the must-fail mutation.
    pub c_remainder: bool,
}

/// The temporal chunk plan: the four derived quantities (`minimax_h3.h:690-702`),
/// the three baselines and the chunk count
/// (`minimax_h3_video_vae_device.cpp:584-590`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemporalChunkPlan {
    /// `(clip_length + vae_ratio_t - 1) / vae_ratio_t`, i.e. `ceil`
    /// (`minimax_h3.h:690-692`).
    pub tokens_chunk_size: i64,
    /// `((-clip_length) % vae_ratio_t + vae_ratio_t) % vae_ratio_t`
    /// (`minimax_h3.h:693-695`).
    pub frame_pre_padding: i64,
    /// `0` when `tokens_chunk_size == 0`, else
    /// `((-token_drop) % tokens_chunk_size + tokens_chunk_size) % tokens_chunk_size`
    /// (`minimax_h3.h:696-699`).
    pub token_overlap: i64,
    /// `max(token_overlap * vae_ratio_t - frame_pre_padding, 0)`
    /// (`minimax_h3.h:700-702`).
    pub frame_overlap: i64,
    /// The `clip_length` this plan was built from (`minimax_h3.h:686`).
    pub clip_length: i64,
    /// The `token_drop` this plan was built from (`minimax_h3.h:687`).
    pub token_drop: i64,
    /// The `vae_ratio_t` this plan was built from (`minimax_h3.h:688`).
    pub vae_ratio_t: i64,
    /// The latent temporal extent this plan was built for.
    pub latent_t: i64,
    /// `pseudo_total / tokens_chunk_size - (token_drop > 0 ? 1 : 0)`
    /// (`minimax_h3_video_vae_device.cpp:586-590`).
    pub num_chunks: i64,
    /// The pad that lifts `latent_t + token_drop` to a whole number of chunks
    /// (`minimax_h3_video_vae_device.cpp:587-589`).
    pub pad_tokens: i64,
    /// Per-chunk start token, `i * tokens_chunk_size`
    /// (`minimax_h3_video_vae_device.cpp:640`).
    pub starts: Vec<i64>,
    /// Per-chunk token count on the PADDED device plane,
    /// `min(tokens_chunk_size + token_overlap, z_t - start)` with
    /// `z_t = latent_t + pad_tokens` (`minimax_h3_video_vae_device.cpp:608-623,639-642`).
    pub lengths: Vec<i64>,
}

impl TemporalChunkCfg {
    /// Build the plan at `latent_t` with the baseline (Python-semantics) modulo.
    pub fn plan(&self, latent_t: i64) -> Result<TemporalChunkPlan, String> {
        self.plan_with(latent_t, TemporalChunkOptions::default())
    }

    /// Build the plan, optionally reproducing the truncated-`%` counterfactual.
    ///
    /// Bad geometry (non-positive `clip_length`/`vae_ratio_t`, negative
    /// `token_drop`/`latent_t`) is an explicit error: the C++ device path would
    /// divide by a zero chunk size or index a negative token.
    pub fn plan_with(
        &self,
        latent_t: i64,
        options: TemporalChunkOptions,
    ) -> Result<TemporalChunkPlan, String> {
        if self.clip_length <= 0 || self.vae_ratio_t <= 0 || self.token_drop < 0 {
            return Err(format!(
                "temporal_chunk: clip_length/vae_ratio_t must be positive and token_drop \
                 non-negative, got clip_length={}, token_drop={}, vae_ratio_t={}",
                self.clip_length, self.token_drop, self.vae_ratio_t
            ));
        }
        if latent_t < 0 {
            return Err(format!(
                "temporal_chunk: latent_t must be non-negative, got {latent_t}"
            ));
        }

        // `minimax_h3.h:690-692`.
        let tokens_chunk_size = (self.clip_length + self.vae_ratio_t - 1) / self.vae_ratio_t;
        if tokens_chunk_size <= 0 {
            return Err(format!(
                "temporal_chunk: degenerate tokens_chunk_size {tokens_chunk_size}"
            ));
        }
        // `minimax_h3.h:693-695`, Python semantics (or the C counterfactual).
        let frame_pre_padding = if options.c_remainder {
            (-self.clip_length) % self.vae_ratio_t
        } else {
            ((-self.clip_length) % self.vae_ratio_t + self.vae_ratio_t) % self.vae_ratio_t
        };
        // `minimax_h3.h:696-699`. The C++ `c == 0 ? 0` guard is unreachable here
        // because `tokens_chunk_size <= 0` already returned.
        let token_overlap = if options.c_remainder {
            (-self.token_drop) % tokens_chunk_size
        } else {
            ((-self.token_drop) % tokens_chunk_size + tokens_chunk_size) % tokens_chunk_size
        };
        // `minimax_h3.h:700-702`.
        let frame_overlap = (token_overlap * self.vae_ratio_t - frame_pre_padding).max(0);

        // `minimax_h3_video_vae_device.cpp:584-590`.
        let mut pseudo_total = latent_t + self.token_drop;
        let remainder = pseudo_total % tokens_chunk_size;
        let pad_tokens = if remainder == 0 {
            0
        } else {
            tokens_chunk_size - remainder
        };
        pseudo_total += pad_tokens;
        let num_chunks = pseudo_total / tokens_chunk_size - if self.token_drop > 0 { 1 } else { 0 };

        // `minimax_h3_video_vae_device.cpp:639-642`. The device repeats the last
        // frame `pad_tokens` times first (`:608-623`), so the slice upper bound is
        // the PADDED `z_t = latent_t + pad_tokens`, not `latent_t`.
        let z_t = latent_t + pad_tokens;
        let mut starts = Vec::new();
        let mut lengths = Vec::new();
        for i in 0..num_chunks.max(0) {
            let start = i * tokens_chunk_size;
            starts.push(start);
            lengths.push((tokens_chunk_size + token_overlap).min(z_t - start));
        }

        Ok(TemporalChunkPlan {
            tokens_chunk_size,
            frame_pre_padding,
            token_overlap,
            frame_overlap,
            clip_length: self.clip_length,
            token_drop: self.token_drop,
            vae_ratio_t: self.vae_ratio_t,
            latent_t,
            num_chunks,
            pad_tokens,
            starts,
            lengths,
        })
    }
}

// ---------------------------------------------------------------------------
// The COMPOSITION: temporal chunk is the OUTER loop, spatial tiling the INNER one
// (P3.3-r).
//
// Ported from `MiniMaxH3VideoVaeDecodeTemporalDevice`
// (`minimax_h3_video_vae_device.cpp:571-759`) calling
// `MiniMaxH3VideoVaeDecodeTiledDevice` (`:464-547`) once per temporal chunk. The
// two compose; they are not alternatives (`:655-663`). The spatial axis order is
// H outer, W inner (`:487`/`:491`), the seam conversion is
// `ov = (plan.overlaps[j-1] / vae_ratio) * patch_size` (`:521-523`), and the
// output canvas extent is decided by the blend arithmetic (`:538-544`).
//
// Upstream's own constructive gates (`test_minimax_h3.cpp:2885-2962`) are the
// reason this case exists:
//   * a canvas within ONE tile is the untiled decode, bit for bit (`:2885-2901`);
//   * on a multi-tile canvas the assembled output's un-blended interior equals a
//     standalone decode of tile (0,0) EXACTLY (`:2903-2962`, `keep =
//     (tile_lat - ov_lat) * patch_size`).
// Both are re-implemented as unit tests below, because (erratum E12) a case
// property runs against the host twin, never the Rust bytes.
// ---------------------------------------------------------------------------

/// The tile geometry the composed decode runs under.
///
/// The shipped tile is 256 px with a 64 px minimum overlap at `vae_ratio` 16
/// (tile latent 16); the gate shrinks the tile extent exactly as the reduced
/// decoder shrinks the layer count and width. Ratio stays the shipped 16. The
/// unit tests re-assert upstream's own invariants at the SHIPPED extents too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileGeometry {
    /// Elements per tile axis in CANVAS pixels (`kMiniMaxH3VaeTileSize`).
    pub tile_size: i64,
    /// Minimum overlap per seam in canvas pixels
    /// (`kMiniMaxH3VaeTileOverlapMin`).
    pub tile_overlap_min: i64,
    /// Canvas pixels per latent unit (`kMiniMaxH3VaeRatio`).
    pub vae_ratio: i64,
}

impl TileGeometry {
    /// The upstream shipped geometry (`minimax_h3.h:842-844`).
    pub const SHIPPED: Self = Self {
        tile_size: TILE_SIZE,
        tile_overlap_min: TILE_OVERLAP_MIN,
        vae_ratio: VAE_RATIO,
    };
    /// The P3.3-r gate's reduced tile extent (ratio unchanged).
    pub const GATE: Self = Self {
        tile_size: 64,
        tile_overlap_min: 16,
        vae_ratio: VAE_RATIO,
    };
}

impl Default for TileGeometry {
    fn default() -> Self {
        Self::GATE
    }
}

/// Documented departures from the composed-decode baseline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileDecodeOptions {
    /// The tile geometry to run under (default: the reduced gate geometry).
    pub geometry: TileGeometry,
    /// Use the OTHER axis' seam extent in each blend (`BlendAlongW` gets the H
    /// overlap and `BlendAlongH` the W one). The slicing stays correct, so the
    /// canvas keeps its element count but its H/W extents cross.
    pub blend_axes_swapped: bool,
    /// Move every tile after the first by one latent unit towards the origin
    /// before slicing it -- a wrong slice ORIGIN, the thing upstream says "still
    /// produces plausible finite frames" (`test_minimax_h3.cpp:2926-2928`). The
    /// output shape is unchanged.
    pub place_off_by_one: bool,
    /// Do NOT short-circuit the single-tile case (`:474-479`); run it through
    /// the tiling loop instead. Recorded as a NO-OP: with one tile there is no
    /// blend, so the assembled canvas is the same decode bit for bit.
    pub single_tile_still_tiles: bool,
}

/// One temporal chunk's spatially tiled decode.
pub struct SpatialTileDecode {
    /// `[out_channels, latent_t * patch_t, h, w]`, contiguous.
    pub frames: Vec<f32>,
    /// The assembled canvas shape.
    pub shape: DecodedFrames,
    /// The H-axis tile plan, in CANVAS pixels (`latent * vae_ratio`).
    pub plan_h: TilePlan,
    /// The W-axis tile plan, in CANVAS pixels.
    pub plan_w: TilePlan,
}

/// The composed decode's result.
pub struct TiledDecode {
    /// `[out_channels, total_frames, h, w]`, contiguous.
    pub frames: Vec<f32>,
    /// The assembled canvas shape.
    pub shape: DecodedFrames,
    /// The temporal chunk plan the composition ran under.
    pub temporal: TemporalChunkPlan,
    /// The H tile plan (same for every temporal chunk).
    pub plan_h: TilePlan,
    /// The W tile plan.
    pub plan_w: TilePlan,
}

/// Cross-fade `b` onto `a` along the last axis of a `[C, T, H, W]` buffer.
/// `MiniMaxH3VideoVaeDecodeTiledDevice`'s file-local `BlendAlongW` (`:414-433`).
#[allow(clippy::too_many_arguments)]
fn blend_along_w(
    a: &[f32],
    b: &[f32],
    channels: usize,
    frames: usize,
    height: usize,
    width_a: usize,
    width_b: usize,
    extent: usize,
) -> Result<Vec<f32>, String> {
    let wout = width_a - extent + width_b;
    let rows = channels * frames * height;
    let mut out = vec![0.0f32; rows * wout];
    let mut la = vec![0.0f32; width_a];
    let mut lb = vec![0.0f32; width_b];
    for i in 0..rows {
        la.copy_from_slice(&a[i * width_a..(i + 1) * width_a]);
        lb.copy_from_slice(&b[i * width_b..(i + 1) * width_b]);
        let merged = tiling::blend_tiles(&la, &lb, extent as i64)?;
        out[i * wout..i * wout + width_a - extent].copy_from_slice(&la[..width_a - extent]);
        out[i * wout + width_a - extent..(i + 1) * wout].copy_from_slice(&merged);
    }
    Ok(out)
}

/// The same cross-fade along H (`:436-460`); columns are gathered, then blended.
#[allow(clippy::too_many_arguments)]
fn blend_along_h(
    a: &[f32],
    b: &[f32],
    channels: usize,
    frames: usize,
    height_a: usize,
    height_b: usize,
    width: usize,
    extent: usize,
) -> Result<Vec<f32>, String> {
    let hout = height_a - extent + height_b;
    let mut out = vec![0.0f32; channels * frames * hout * width];
    let mut la = vec![0.0f32; height_a];
    let mut lb = vec![0.0f32; height_b];
    for plane in 0..channels * frames {
        for x in 0..width {
            for y in 0..height_a {
                la[y] = a[(plane * height_a + y) * width + x];
            }
            for y in 0..height_b {
                lb[y] = b[(plane * height_b + y) * width + x];
            }
            let merged = tiling::blend_tiles(&la, &lb, extent as i64)?;
            for y in 0..height_a - extent {
                out[(plane * hout + y) * width + x] = la[y];
            }
            for (y, value) in merged.iter().enumerate() {
                out[(plane * hout + height_a - extent + y) * width + x] = *value;
            }
        }
    }
    Ok(out)
}

/// The tile ASSEMBLY of [`video_vae_decode_tiled_spatial`], with the per-item
/// decode behind a closure (P6.2 step 4a sub-step 4a-ii-a).
///
/// `decode` is the seam: `(sub_latent, latent_t, latent_h, latent_w) ->
/// (frames, DecodedFrames)`. The host binds it to [`video_vae_decode`]; the
/// single-rank DEVICE tiled driver binds it to
/// `crate::vae::decode_device::DeviceDecoder::decode`. Everything else here --
/// the two axis plans, the per-tile window extraction
/// ([`item_plan::latent_window`]), the sub-latent gather and the
/// [`blend_along_w`] / [`blend_along_h`] assembly -- is ONE implementation, so
/// the host's tiled semantics and the device's cannot drift.
///
/// The body is arithmetic-verbatim from the pre-extraction
/// `video_vae_decode_tiled_spatial`. The host's whole-canvas fingerprints in
/// this module's tests (`GATE_TILED_CANVAS_FNV`, `SHIPPED_TILED_CANVAS_FNV`) are
/// the evidence that the seam did not move a byte.
#[allow(clippy::too_many_arguments)]
pub fn assemble_spatial_tiles<F>(
    latent: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &VideoVaeDecoderCfg,
    options: TileDecodeOptions,
    mut decode: F,
) -> Result<SpatialTileDecode, String>
where
    F: FnMut(&[f32], usize, usize, usize) -> Result<(Vec<f32>, DecodedFrames), String>,
{
    let geometry = options.geometry;
    let ratio = geometry.vae_ratio;
    let plan_h = tiling::split_tiles(
        latent_h as i64 * ratio,
        geometry.tile_size,
        geometry.tile_overlap_min,
        ratio,
    )?;
    let plan_w = tiling::split_tiles(
        latent_w as i64 * ratio,
        geometry.tile_size,
        geometry.tile_overlap_min,
        ratio,
    )?;
    if !options.single_tile_still_tiles && plan_h.starts.len() == 1 && plan_w.starts.len() == 1 {
        let (frames, shape) = decode(latent, latent_t, latent_h, latent_w)?;
        return Ok(SpatialTileDecode {
            frames,
            shape,
            plan_h,
            plan_w,
        });
    }

    let out_channels = cfg.out_channels;
    let ps = cfg.patch;
    let pt = cfg.patch_t;
    let frames_t = latent_t * pt;
    let mut assembled: Vec<f32> = Vec::new();
    let mut assembled_h = 0usize;
    let mut assembled_w = 0usize;
    for i in 0..plan_h.starts.len() {
        // P6.2 4a-i: the tile-window arithmetic is shared with the item planner
        // (`vae::item_plan::latent_window`) so the host and the per-item device
        // worker cannot drift.
        let window_h = item_plan::latent_window(&plan_h, i, ratio);
        let mut h0 = window_h.start;
        let hl = window_h.len;
        if options.place_off_by_one && i > 0 {
            h0 = h0.saturating_sub(1);
        }
        let mut row: Vec<f32> = Vec::new();
        let mut row_w = 0usize;
        for j in 0..plan_w.starts.len() {
            let window_w = item_plan::latent_window(&plan_w, j, ratio);
            let mut w0 = window_w.start;
            let wl = window_w.len;
            if options.place_off_by_one && j > 0 {
                w0 = w0.saturating_sub(1);
            }
            if h0 + hl > latent_h || w0 + wl > latent_w {
                return Err(format!(
                    "video vae tiling: tile [{h0}, {}) x [{w0}, {}) exceeds the latent grid \
                     [{latent_h}, {latent_w}]",
                    h0 + hl,
                    w0 + wl
                ));
            }
            let mut sub = vec![0.0f32; cfg.in_channels * latent_t * hl * wl];
            for c in 0..cfg.in_channels {
                for tt in 0..latent_t {
                    for y in 0..hl {
                        for x in 0..wl {
                            sub[((c * latent_t + tt) * hl + y) * wl + x] = latent
                                [((c * latent_t + tt) * latent_h + h0 + y) * latent_w + w0 + x];
                        }
                    }
                }
            }
            let (tile, tshape) = decode(&sub, latent_t, hl, wl)?;
            let tw = tshape.w;
            if j == 0 {
                row = tile;
                row_w = tw;
            } else {
                let seam = if options.blend_axes_swapped {
                    plan_h.overlaps[j - 1]
                } else {
                    plan_w.overlaps[j - 1]
                };
                let ov = ((seam / ratio) * ps as i64) as usize;
                row = blend_along_w(&row, &tile, out_channels, frames_t, hl * ps, row_w, tw, ov)?;
                row_w = row_w - ov + tw;
            }
        }
        let th = hl * ps;
        if i == 0 {
            assembled = row;
            assembled_h = th;
            assembled_w = row_w;
        } else {
            if row_w != assembled_w {
                return Err(format!(
                    "video vae tiling: tile rows disagree on width ({row_w} vs {assembled_w})"
                ));
            }
            let seam = if options.blend_axes_swapped {
                plan_w.overlaps[i - 1]
            } else {
                plan_h.overlaps[i - 1]
            };
            let ov = ((seam / ratio) * ps as i64) as usize;
            assembled = blend_along_h(
                &assembled,
                &row,
                out_channels,
                frames_t,
                assembled_h,
                th,
                assembled_w,
                ov,
            )?;
            assembled_h = assembled_h - ov + th;
        }
    }
    Ok(SpatialTileDecode {
        frames: assembled,
        shape: DecodedFrames {
            channels: out_channels,
            t: frames_t,
            h: assembled_h,
            w: assembled_w,
        },
        plan_h,
        plan_w,
    })
}

/// `MiniMaxH3VideoVaeDecodeTiledDevice` (`minimax_h3_video_vae_device.cpp:464-547`),
/// one temporal chunk. A canvas within one tile falls through to the untiled
/// decode (`:474-479`).
///
/// The whole body now lives in [`assemble_spatial_tiles`], which the host and the
/// single-rank device driver share; the host binds the decode seam to
/// [`video_vae_decode`].
#[allow(clippy::too_many_arguments)]
pub fn video_vae_decode_tiled_spatial(
    latent: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &VideoVaeDecoderCfg,
    bag: &TensorBag,
    options: TileDecodeOptions,
) -> Result<SpatialTileDecode, String> {
    assemble_spatial_tiles(
        latent,
        latent_t,
        latent_h,
        latent_w,
        cfg,
        options,
        |sub, nt, h, w| video_vae_decode(sub, nt, h, w, cfg, bag, DecodeOptions::default()),
    )
}

/// The temporal COMPOSITION of [`video_vae_decode_tiled`], with each chunk's
/// spatial decode behind a closure (P6.2 step 4a sub-step 4a-ii-a).
///
/// `spatial` is the seam: `(chunk_latent, latent_t, latent_h, latent_w) ->
/// SpatialTileDecode`. The host binds it to [`video_vae_decode_tiled_spatial`];
/// the single-rank DEVICE tiled driver binds it to the shared
/// [`assemble_spatial_tiles`] with the per-item decode bound to
/// `crate::vae::decode_device::DeviceDecoder::decode`. The repeat-pad, the chunk
/// slicing, the `frame_pre_padding` walk and the cross-fade carry are therefore
/// ONE implementation for both paths.
///
/// The body is arithmetic-verbatim from the pre-extraction
/// `video_vae_decode_tiled`; the host's whole-canvas fingerprints are the
/// evidence.
///
/// Mirrors `MiniMaxH3VideoVaeDecodeTemporalDevice` (`:571-759`): repeat the last
/// latent frame to a whole number of chunks (`:608-623`), slice each chunk on the
/// padded plane (`:639-642`), tiled-decode it, then walk the `j` loop that keeps
/// `frame_pre_padding` and cross-fades the carried overlap (`:669-716`).
#[allow(clippy::too_many_arguments)]
pub fn compose_temporal_chunks<F>(
    latent: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &VideoVaeDecoderCfg,
    mut spatial: F,
) -> Result<TiledDecode, String>
where
    F: FnMut(&[f32], usize, usize, usize) -> Result<SpatialTileDecode, String>,
{
    let plan = TemporalChunkCfg::default().plan(latent_t as i64)?;
    if plan.num_chunks < 1 {
        let chunk = spatial(latent, latent_t, latent_h, latent_w)?;
        return Ok(TiledDecode {
            frames: chunk.frames,
            shape: chunk.shape,
            temporal: plan,
            plan_h: chunk.plan_h,
            plan_w: chunk.plan_w,
        });
    }

    let chan = cfg.in_channels;
    let chunk_tokens = plan.tokens_chunk_size as usize;
    let overlap_tokens = plan.token_overlap as usize;
    let pre_pad = plan.frame_pre_padding;
    let frame_ov = plan.frame_overlap;
    let chunk_dec = chunk_tokens * TEMPORAL_VAE_RATIO_T as usize;

    let mut z = latent.to_vec();
    let mut z_t = latent_t;
    if plan.pad_tokens > 0 {
        let pad = plan.pad_tokens as usize;
        let plane = latent_h * latent_w;
        let mut padded = vec![0.0f32; chan * (z_t + pad) * plane];
        for c in 0..chan {
            for tt in 0..z_t + pad {
                let src = tt.min(z_t - 1);
                padded[(c * (z_t + pad) + tt) * plane..(c * (z_t + pad) + tt + 1) * plane]
                    .copy_from_slice(&z[(c * z_t + src) * plane..(c * z_t + src + 1) * plane]);
            }
        }
        z = padded;
        z_t += pad;
    }

    let mut pieces: Vec<(Vec<f32>, usize)> = Vec::new();
    let mut carry: Option<(Vec<f32>, usize)> = None;
    let mut plan_h = None;
    let mut plan_w = None;
    let mut final_shape = DecodedFrames {
        channels: cfg.out_channels,
        t: 0,
        h: latent_h * cfg.patch,
        w: latent_w * cfg.patch,
    };
    for i in 0..plan.num_chunks.max(0) as usize {
        let t0 = i * chunk_tokens;
        let t1 = (t0 + chunk_tokens + overlap_tokens).min(z_t);
        let nt = t1 - t0;
        if nt == 0 {
            return Err("temporal decode: empty chunk".to_string());
        }
        let lplane = latent_h * latent_w;
        let mut sub = vec![0.0f32; chan * nt * lplane];
        for c in 0..chan {
            for k in 0..nt {
                sub[(c * nt + k) * lplane..(c * nt + k + 1) * lplane].copy_from_slice(
                    &z[(c * z_t + t0 + k) * lplane..(c * z_t + t0 + k + 1) * lplane],
                );
            }
        }
        let chunk = spatial(&sub, nt, latent_h, latent_w)?;
        let dec = chunk.frames;
        let dec_frames = chunk.shape.t;
        let plane = chunk.shape.h * chunk.shape.w;
        final_shape = chunk.shape;
        plan_h = Some(chunk.plan_h);
        plan_w = Some(chunk.plan_w);

        for j in 0..(if plan.token_drop > 0 { 2 } else { 1 }) {
            let f0 = (j * chunk_dec) as i64;
            if f0 >= dec_frames as i64 {
                break;
            }
            let f1 = ((j * chunk_dec) as i64 + chunk_dec as i64).min(dec_frames as i64);
            let keep0 = f0 + pre_pad;
            if keep0 >= f1 {
                continue;
            }
            let nf = (f1 - keep0) as usize;
            let mut piece = vec![0.0f32; cfg.out_channels * nf * plane];
            for c in 0..cfg.out_channels {
                for f in 0..nf {
                    let src = (c * dec_frames + keep0 as usize + f) * plane;
                    piece[(c * nf + f) * plane..(c * nf + f + 1) * plane]
                        .copy_from_slice(&dec[src..src + plane]);
                }
            }
            if j == 0 {
                if let Some((carry_data, carry_frames)) = carry.take() {
                    let ext = carry_frames.min(nf).min(frame_ov.max(0) as usize);
                    for c in 0..cfg.out_channels {
                        for e in 0..plane {
                            for f in 0..ext {
                                let wb = f as f64 / ext as f64;
                                let a_v = carry_data
                                    [(c * carry_frames + carry_frames - ext + f) * plane + e]
                                    as f64;
                                let b_v = piece[(c * nf + f) * plane + e] as f64;
                                piece[(c * nf + f) * plane + e] =
                                    (a_v * (1.0 - wb) + b_v * wb) as f32;
                            }
                        }
                    }
                }
                pieces.push((piece, nf));
            } else {
                carry = Some((piece, nf));
            }
        }
    }
    if let Some(entry) = carry {
        pieces.push(entry);
    }

    let total: usize = pieces.iter().map(|(_, nf)| *nf).sum();
    let plane = final_shape.h * final_shape.w;
    let mut out = vec![0.0f32; cfg.out_channels * total * plane];
    let mut at = 0usize;
    for (data, nf) in &pieces {
        for c in 0..cfg.out_channels {
            for f in 0..*nf {
                out[(c * total + at + f) * plane..(c * total + at + f + 1) * plane]
                    .copy_from_slice(&data[(c * nf + f) * plane..(c * nf + f + 1) * plane]);
            }
        }
        at += nf;
    }
    Ok(TiledDecode {
        frames: out,
        shape: DecodedFrames {
            channels: cfg.out_channels,
            t: total,
            h: final_shape.h,
            w: final_shape.w,
        },
        temporal: plan,
        plan_h: plan_h.ok_or("tiled decode: no temporal chunk ran")?,
        plan_w: plan_w.ok_or("tiled decode: no temporal chunk ran")?,
    })
}

/// The composed decode: temporal chunk OUTER, spatial tile INNER.
///
/// The whole body now lives in [`compose_temporal_chunks`], which the host and the
/// single-rank device driver share; the host binds the spatial seam to
/// [`video_vae_decode_tiled_spatial`].
#[allow(clippy::too_many_arguments)]
pub fn video_vae_decode_tiled(
    latent: &[f32],
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &VideoVaeDecoderCfg,
    bag: &TensorBag,
    options: TileDecodeOptions,
) -> Result<TiledDecode, String> {
    compose_temporal_chunks(
        latent,
        latent_t,
        latent_h,
        latent_w,
        cfg,
        |sub, nt, h, w| video_vae_decode_tiled_spatial(sub, nt, h, w, cfg, bag, options),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::weights::{video_vae_block_bag, VIDEO_VAE_BLOCK};

    fn block_bag() -> TensorBag {
        video_vae_block_bag("block", "videovae.", &VIDEO_VAE_BLOCK).expect("bag")
    }

    fn block_input(seq: usize, dim: usize) -> Vec<f32> {
        crate::h3rand::h3_rand_f32("videovae.input", seq * dim)
    }

    #[test]
    fn rms_norm_matches_the_fp64_formula_and_has_no_affine_by_default() {
        let x = vec![3.0f32, 4.0, 0.0, 5.0];
        let out = rms_norm_last_dim(&x, 2, None, 1e-5, EpsPlacement::AfterMean).unwrap();
        // row 0: mean square (9 + 16) / 2 = 12.5; row 1: (0 + 25) / 2 = 12.5
        let inv = 1.0 / (12.5f64 + 1e-5).sqrt();
        let close = |got: f32, want: f64| (got as f64 - want).abs() <= 1e-6 * want.abs();
        assert!(close(out[0], 3.0 * inv));
        assert!(close(out[1], 4.0 * inv));
        assert!(close(out[3], 5.0 * inv));
        // A weight is optional and, when present, multiplies elementwise.
        let w = vec![2.0f32, 0.5];
        let weighted = rms_norm_last_dim(&x, 2, Some(&w), 1e-5, EpsPlacement::AfterMean).unwrap();
        assert!(close(weighted[0], 2.0 * out[0] as f64));
        assert!(close(weighted[1], 0.5 * out[1] as f64));
        assert!(close(weighted[2], out[2] as f64));
        assert!(weighted != out, "an affine weight must move the row");
    }

    #[test]
    fn rms_norm_eps_placement_is_constructive() {
        // A row whose sum is large enough that dividing by `width + eps` differs
        // from dividing by `width` and then adding eps.
        let x = vec![1.0e4f32; 8];
        let after = rms_norm_last_dim(&x, 8, None, 1e-5, EpsPlacement::AfterMean).unwrap();
        let inside = rms_norm_last_dim(&x, 8, None, 1e-5, EpsPlacement::InsideDenominator).unwrap();
        assert_ne!(after, inside, "the two eps placements must differ here");
    }

    #[test]
    fn linear_rows_accumulates_in_fp64_not_step_by_step_f32() {
        // 2^24 + 1 + 1 + 1: a sequential f32 accumulator never leaves 2^24
        // (each +1 ties to even and rounds back), while the fp64 sum reaches
        // 2^24 + 3 and narrows to 2^24 + 4.
        let x = vec![1.0f32; 4];
        let w = vec![16777216.0f32, 1.0, 1.0, 1.0];
        let out = linear_rows(&x, 1, 4, &w, None, 1).unwrap();
        let mut f32_acc = 0.0f32;
        for i in 0..4 {
            f32_acc += x[i] * w[i];
        }
        let f64_acc: f64 = (0..4).map(|i| x[i] as f64 * w[i] as f64).sum();
        assert_eq!(out[0], f64_acc as f32);
        assert_ne!(
            out[0], f32_acc,
            "fp64 accumulation must beat sequential f32"
        );
    }

    #[test]
    fn split_qkv_interleaved_is_head_major_and_differs_from_contiguous() {
        // seq = 1, heads = 2, dim_head = 2: the row is
        // [q0a q0b k0a k0b v0a v0b | q1a q1b k1a k1b v1a v1b].
        let qkv = vec![
            1.0f32, 2.0, 11.0, 12.0, 21.0, 22.0, //
            3.0, 4.0, 13.0, 14.0, 23.0, 24.0,
        ];
        let (q, k, v) = split_qkv(&qkv, 1, 2, 2, QkvLayout::Interleaved).unwrap();
        assert_eq!(q, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(k, vec![11.0, 12.0, 13.0, 14.0]);
        assert_eq!(v, vec![21.0, 22.0, 23.0, 24.0]);
        let (cq, ck, cv) = split_qkv(&qkv, 1, 2, 2, QkvLayout::Contiguous).unwrap();
        assert_eq!(cq, vec![1.0, 2.0, 11.0, 12.0]);
        assert_eq!(ck, vec![21.0, 22.0, 3.0, 4.0]);
        assert_eq!(cv, vec![13.0, 14.0, 23.0, 24.0]);
        assert_ne!(q, cq, "the two layouts must be distinguishable");
    }

    /// The bit-level evidence this lane's gate discipline requires: a mismatch count
    /// plus the first mismatching index and the two `to_bits` values there. `to_bits`
    /// is the comparison the contract's P8/P9 pin, so +/-0.0 and distinct NaN payloads
    /// are distinguished rather than compared by `==`.
    fn bit_diff(got: &[f32], want: &[f32]) -> (usize, Option<(usize, u32, u32)>) {
        assert_eq!(got.len(), want.len(), "bit comparison needs equal lengths");
        let mut mismatches = 0usize;
        let mut first = None;
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            if a.to_bits() != b.to_bits() {
                mismatches += 1;
                if first.is_none() {
                    first = Some((i, a.to_bits(), b.to_bits()));
                }
            }
        }
        (mismatches, first)
    }

    /// The same over the three `split_qkv` sections, so the P8 arms report ONE count.
    fn qkv_bit_diff(a: &Qkv, b: &Qkv) -> (usize, Option<(usize, u32, u32)>) {
        let mut mismatches = 0usize;
        let mut first = None;
        for (left, right) in [(&a.0, &b.0), (&a.1, &b.1), (&a.2, &b.2)] {
            let (m, f) = bit_diff(left, right);
            mismatches += m;
            if first.is_none() {
                first = f;
            }
        }
        (mismatches, first)
    }

    /// A cheap whole-buffer fingerprint (FNV-1a 64 over the little-endian f32 bits), so
    /// a log line shows that the BYTES moved rather than only that a boolean went false.
    fn fnv1a64(values: &[f32]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for value in values {
            for byte in value.to_bits().to_le_bytes() {
                hash ^= byte as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        hash
    }

    /// [`fnv1a64`] over the three `split_qkv` sections in `q`/`k`/`v` order.
    fn qkv_fnv(qkv: &Qkv) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for part in [&qkv.0, &qkv.1, &qkv.2] {
            for value in part {
                for byte in value.to_bits().to_le_bytes() {
                    hash ^= byte as u64;
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        hash
    }

    /// P8 (F1): the row permutation must be bit-exact
    /// against `split_qkv`'s OWN interleaved reading, and the identity permutation must
    /// FAIL that comparison, or the assertion has no discriminating power.
    ///
    /// This is the P6.1 lesson the contract quotes: a `to_bits` end-to-end gate cannot
    /// catch "the addressing is right but the wrong thing was fed in", and a bijection
    /// check alone is blind to a wrong `k` order. Only the end-to-end bit-exactness
    /// against the interleaved reading pins the layout.
    #[test]
    fn fold_qkv_rows_is_bit_exact_against_split_qkv_and_identity_is_red() {
        // The contract's G11 geometry: heads=3, dim_head=4, rows=2.
        // `in_features` is arbitrary; out_features = 3*3*4 = 36.
        let (heads, dim_head, seq, in_features) = (3usize, 4usize, 2usize, 5usize);
        let out_features = 3 * heads * dim_head;
        let weight =
            crate::h3rand::h3_rand_f32("gate.vit3d_qkv_fold.weight", out_features * in_features);
        let bias = crate::h3rand::h3_rand_f32("gate.vit3d_qkv_fold.bias", out_features);
        let x = crate::h3rand::h3_rand_f32("gate.vit3d_qkv_fold.x", seq * in_features);

        let (folded_w, folded_b) =
            fold_qkv_rows_interleaved_to_sections(&weight, &bias, heads, dim_head)
                .expect("folded qkv");

        // The DEVICE side: a plain GEMM over the folded rows, then the section-order read.
        let device_row = linear_rows(
            &x,
            seq,
            in_features,
            &folded_w,
            Some(&folded_b),
            out_features,
        )
        .expect("device-row linear");
        let device_split = split_qkv(&device_row, seq, heads, dim_head, QkvLayout::Contiguous)
            .expect("device split");
        // The HOST side: the checkpoint layout, read as per-head interleaved.
        let host_row = linear_rows(&x, seq, in_features, &weight, Some(&bias), out_features)
            .expect("host-row linear");
        let host_split =
            split_qkv(&host_row, seq, heads, dim_head, QkvLayout::Interleaved).expect("host split");

        let (mismatches, first) = qkv_bit_diff(&device_split, &host_split);
        println!(
            "P8 correct: qkv_bit_mismatches={mismatches} first={first:?} \
             device_row_fnv={:016x} host_row_fnv={:016x} device_split_fnv={:016x} \
             host_split_fnv={:016x}",
            fnv1a64(&device_row),
            fnv1a64(&host_row),
            qkv_fnv(&device_split),
            qkv_fnv(&host_split)
        );
        assert_eq!(
            mismatches, 0,
            "the interleaved -> section fold must be bit-exact against split_qkv"
        );

        // The IDENTITY permutation (the fold that does nothing): the two readings must
        // then differ, so the assertion above is shown to be discriminating.
        let identity_split = split_qkv(&host_row, seq, heads, dim_head, QkvLayout::Contiguous)
            .expect("identity split");
        let (id_mismatches, id_first) = qkv_bit_diff(&identity_split, &host_split);
        let (index, got_bits, want_bits) =
            id_first.expect("the identity permutation must mismatch somewhere");
        println!(
            "P8 MUTATION identity-permutation: qkv_bit_mismatches={id_mismatches} \
             first_mismatch={index} identity_bits=0x{got_bits:08x} host_bits=0x{want_bits:08x} \
             identity_split_fnv={:016x} host_split_fnv={:016x}",
            qkv_fnv(&identity_split),
            qkv_fnv(&host_split)
        );
        assert!(
            id_mismatches > 0,
            "the identity permutation must move the comparison (P8 is blind otherwise)"
        );
    }

    /// P9 (F2): the fold's own arithmetic is exactly
    /// `w[o*in_f+i] * s[o]`, the all-ones scale is a bit-for-bit identity, and
    /// `s = 1.0000001` makes that identity assertion red.
    ///
    /// F2 is NOT bit-exact against the unfolded host residual (`(x*W)*s` vs `x*(W*s)`);
    /// only the fold's own arithmetic and the `s == 1` identity are pinned here.
    #[test]
    fn fold_channel_scale_matches_the_explicit_product_and_ones_is_identity() {
        // The contract's G12 geometry: out_f=4, in_f=3.
        let (out_features, in_features) = (4usize, 3usize);
        let weight =
            crate::h3rand::h3_rand_f32("gate.vit3d_scale_fold.weight", out_features * in_features);
        let ones = vec![1.0f32; out_features];

        let folded = fold_channel_scale_into_rows(&weight, &ones, out_features, in_features)
            .expect("ones fold");
        let (ones_mismatches, _) = bit_diff(&folded, &weight);
        println!(
            "P9 s=1: weight_bit_mismatches={ones_mismatches} folded_fnv={:016x} \
             weight_fnv={:016x}",
            fnv1a64(&folded),
            fnv1a64(&weight)
        );
        assert_eq!(
            ones_mismatches, 0,
            "an all-ones scale must be a bit-for-bit identity"
        );

        // The explicit product, element by element, with to_bits.
        let scale = crate::h3rand::h3_rand_f32("gate.vit3d_scale_fold.scale", out_features);
        let folded = fold_channel_scale_into_rows(&weight, &scale, out_features, in_features)
            .expect("scaled fold");
        let mut product_mismatches = 0usize;
        for o in 0..out_features {
            for i in 0..in_features {
                let want = weight[o * in_features + i] * scale[o];
                if folded[o * in_features + i].to_bits() != want.to_bits() {
                    product_mismatches += 1;
                }
            }
        }
        println!("P9 product: explicit_product_bit_mismatches={product_mismatches}");
        assert_eq!(
            product_mismatches, 0,
            "w'[o,in_f+i] must be exactly w[o,in_f+i]*s[o]"
        );

        // The mutation: a scale that is not 1.0 must make the identity assertion red.
        let almost_ones = vec![1.000_000_1f32; out_features];
        let mutated =
            fold_channel_scale_into_rows(&weight, &almost_ones, out_features, in_features)
                .expect("mutated fold");
        let (mutated_mismatches, first) = bit_diff(&mutated, &weight);
        let (index, got_bits, want_bits) =
            first.expect("a scale of 1.0000001 must move at least one weight byte");
        println!(
            "P9 MUTATION s=1.0000001: weight_bit_mismatches={mutated_mismatches} \
             first_mismatch={index} folded_bits=0x{got_bits:08x} weight_bits=0x{want_bits:08x} \
             folded_fnv={:016x} weight_fnv={:016x}",
            fnv1a64(&mutated),
            fnv1a64(&weight)
        );
        assert!(
            mutated_mismatches > 0,
            "s=1.0000001 must break the bit-for-bit identity assertion (G12 mutation)"
        );
    }

    /// The fold functions' NAMED refusals (deliverable 1): a
    /// wrong length is refused by name, never silently truncated and never an index
    /// panic. Style follows `ig-kernels/src/ops.rs`'s `checked_*` validators.
    #[test]
    fn fold_functions_refuse_wrong_lengths_by_name() {
        let (heads, dim_head, in_features) = (3usize, 4usize, 5usize);
        let out_features = 3 * heads * dim_head;
        let weight = vec![0.0f32; out_features * in_features];
        let bias = vec![0.0f32; out_features];

        let err = fold_qkv_rows_interleaved_to_sections(
            &weight[..weight.len() - 1],
            &bias,
            heads,
            dim_head,
        )
        .expect_err("a short weight must be refused");
        assert!(
            err.starts_with("vit3d_fold_qkv_rows: weight has"),
            "unexpected refusal: {err}"
        );

        let err = fold_qkv_rows_interleaved_to_sections(
            &weight,
            &bias[..bias.len() - 1],
            heads,
            dim_head,
        )
        .expect_err("a short bias must be refused");
        assert!(err.contains("bias has"), "unexpected refusal: {err}");

        let err = fold_qkv_rows_interleaved_to_sections(&weight, &bias, 0, dim_head)
            .expect_err("zero heads must be refused");
        assert!(
            err.contains("must be positive"),
            "unexpected refusal: {err}"
        );

        let scale = vec![1.0f32; out_features];
        let err = fold_channel_scale_into_rows(
            &weight[..weight.len() - 1],
            &scale,
            out_features,
            in_features,
        )
        .expect_err("a short weight must be refused");
        assert!(
            err.starts_with("vit3d_fold_channel_scale: weight has"),
            "unexpected refusal: {err}"
        );

        let err = fold_channel_scale_into_rows(
            &weight,
            &scale[..scale.len() - 1],
            out_features,
            in_features,
        )
        .expect_err("a short scale must be refused");
        assert!(err.contains("scale has"), "unexpected refusal: {err}");
    }

    #[test]
    fn attention_is_non_causal_and_scaled() {
        let (seq, heads, dim_head) = (2usize, 1usize, 2usize);
        let q = vec![1.0f32, 0.0, 1.0, 0.0];
        let k = vec![1.0f32, 0.0, 0.0, 1.0];
        let v = vec![1.0f32, 0.0, 0.0, 1.0];
        let out = video_vae_attention(&q, &k, &v, seq, heads, dim_head).unwrap();
        // Row 0 must see token 1: its output cannot be v0 alone.
        assert_ne!(&out[0..2], &v[0..2], "row 0 attends to the future key");
        // Every row is a convex combination of the v rows.
        for i in 0..seq {
            let norm: f32 = (0..dim_head).map(|d| out[i * dim_head + d].abs()).sum();
            assert!(norm > 0.0, "row {i} is not all zero");
        }
        // The scale is load bearing: the same softmax WITHOUT the 1/sqrt(dim_head)
        // factor gives a different row here, so a missing scale cannot hide.
        let mut unscaled = vec![0.0f32; seq * heads * dim_head];
        for i in 0..seq {
            let mut scores = [0.0f64; 2];
            for j in 0..seq {
                let mut dot = 0.0f64;
                for d in 0..dim_head {
                    dot += q[i * dim_head + d] as f64 * k[j * dim_head + d] as f64;
                }
                scores[j] = dot;
            }
            let max = scores[0].max(scores[1]);
            let e: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let denom: f64 = e.iter().sum();
            for d in 0..dim_head {
                let acc: f64 = (0..seq).map(|j| e[j] * v[j * dim_head + d] as f64).sum();
                unscaled[i * dim_head + d] = (acc / denom) as f32;
            }
        }
        assert_ne!(out, unscaled, "the 1/sqrt(dim_head) scale must be applied");
    }

    #[test]
    fn block_is_a_pure_residual_when_both_scales_are_zero() {
        let cfg = VIDEO_VAE_BLOCK;
        let source = block_bag();
        let mut bag = TensorBag::new();
        for name in source.keys() {
            let tensor = source.get(name).unwrap();
            let mut data = tensor.data().to_vec();
            if name == "block.scale1" || name == "block.scale2" {
                data.iter_mut().for_each(|value| *value = 0.0);
            }
            bag.insert(name, tensor.shape(), data).unwrap();
        }
        let hidden = block_input(VIDEO_VAE_BLOCK_SEQ, cfg.dim);
        let out = video_vae_block(
            &hidden,
            VIDEO_VAE_BLOCK_SEQ,
            &cfg,
            &bag,
            "block",
            BlockOptions::default(),
            None,
        )
        .unwrap();
        assert_eq!(out, hidden, "zero scale vectors must zero both branches");
    }

    #[test]
    fn block_mutations_depart_from_the_baseline_in_the_documented_way() {
        let cfg = VIDEO_VAE_BLOCK;
        let bag = block_bag();
        let hidden = block_input(VIDEO_VAE_BLOCK_SEQ, cfg.dim);
        let run = |options: BlockOptions| {
            video_vae_block(
                &hidden,
                VIDEO_VAE_BLOCK_SEQ,
                &cfg,
                &bag,
                "block",
                options,
                None,
            )
            .unwrap()
        };
        let base = run(BlockOptions::default());
        let swapped_gate = run(BlockOptions {
            gate: GateHalves::UpFirst,
            ..BlockOptions::default()
        });
        let contiguous = run(BlockOptions {
            layout: QkvLayout::Contiguous,
            ..BlockOptions::default()
        });
        let affine_qk = run(BlockOptions {
            qk_norm_affine: QkNormAffine::UseNorm1Slice,
            ..BlockOptions::default()
        });
        let eps_inside = run(BlockOptions {
            eps_placement: EpsPlacement::InsideDenominator,
            ..BlockOptions::default()
        });
        let delta = |other: &[f32]| {
            base.iter()
                .zip(other)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        for (name, other) in [
            ("gate-swapped", &swapped_gate),
            ("contiguous", &contiguous),
            ("qk-affine", &affine_qk),
        ] {
            assert!(
                delta(other) > 1e-6,
                "{name} must move the block output (max_abs={:e})",
                delta(other)
            );
        }
        // eps placement is a much finer effect; record its magnitude rather than
        // assuming it clears the gate (the emitter measures it against the gate).
        println!("eps-placement max_abs = {:e}", delta(&eps_inside));
    }

    // -----------------------------------------------------------------------
    // P3.3-i: 3D RoPE (`minimax_h3_video_vae.cpp:228-275`, twin `:701-737`).
    // -----------------------------------------------------------------------

    /// The whole-decoder gate geometry (`VIDEO_VAE_DECODER`: latent 2x2x3).
    const VIDEO_VAE_DECODER_GEOM: (usize, usize, usize) = (2, 2, 3);

    fn rope_geometry() -> (usize, usize, usize, usize, usize, f64) {
        // The decoder gate geometry: latent 2x2x3, 4 registers + cls, rot 6.
        (2, 2, 3, 5, 6, 100.0)
    }

    #[test]
    fn rope_rows_tile_the_axis_block_twice_and_keep_the_suffix_identity() {
        let (t, h, w, suffix, rot, theta) = rope_geometry();
        let tables = video_vae_rope(t, h, w, suffix, rot, theta, RopeOptions::default()).unwrap();
        assert_eq!(tables.seq, t * h * w + suffix);
        assert_eq!(tables.rot_dim, rot);
        let half = ROPE_N_DIM * (rot / (2 * ROPE_N_DIM));
        assert_eq!(2 * half, rot, "rot_dim must be two identical halves");
        for p in 0..t * h * w {
            for slot in 0..half {
                assert_eq!(
                    tables.cos[p * rot + slot].to_bits(),
                    tables.cos[p * rot + half + slot].to_bits(),
                    "patch {p} slot {slot}: the cosine halves must be identical"
                );
                assert_eq!(
                    tables.sin[p * rot + slot].to_bits(),
                    tables.sin[p * rot + half + slot].to_bits(),
                    "patch {p} slot {slot}: the sine halves must be identical"
                );
            }
        }
        // Register tokens and the zero cls row carry the RoPE identity.
        for p in t * h * w..tables.seq {
            for slot in 0..rot {
                assert_eq!(tables.cos[p * rot + slot], 1.0, "suffix cos must be 1");
                assert_eq!(tables.sin[p * rot + slot], 0.0, "suffix sin must be 0");
            }
        }
    }

    #[test]
    fn rope_coordinates_are_length_normalized_per_axis() {
        let (t, h, w, suffix, rot, theta) = rope_geometry();
        let tables = video_vae_rope(t, h, w, suffix, rot, theta, RopeOptions::default()).unwrap();
        let freqs = rot / (2 * ROPE_N_DIM);
        let step = (2 * ROPE_N_DIM) as f64 / rot as f64;
        // Patch 0 is (t, h, w) = (0, 0, 0). Assert the cos/sin of the first
        // frequency slot of each axis against the DOCUMENTED coordinates --
        // hard-coded, not re-derived from the implementation: the W axis first
        // index of 3 is -2/3, the H axis first index of 2 is -1/2, the T axis
        // first index of 2 is -1/2.
        for (axis, _size, want) in [(0usize, t, -0.5f64), (1, h, -0.5), (2, w, -2.0 / 3.0)] {
            let inv = 1.0 / theta.powf(0.0 * step);
            let angle = 2.0 * std::f64::consts::PI * want * inv;
            let slot = axis * freqs;
            assert!(
                (tables.cos[slot] as f64 - angle.cos()).abs() < 1e-5,
                "axis {axis}: cos {} != cos({angle})",
                tables.cos[slot]
            );
            assert!(
                (tables.sin[slot] as f64 - angle.sin()).abs() < 1e-5,
                "axis {axis}: sin {} != sin({angle})",
                tables.sin[slot]
            );
        }
    }

    #[test]
    fn rope_mutations_depart_from_the_baseline_in_the_documented_way() {
        let (t, h, w, suffix, rot, theta) = rope_geometry();
        let base = video_vae_rope(t, h, w, suffix, rot, theta, RopeOptions::default()).unwrap();
        let half = rot / 2;
        // (a) tiling only once leaves the second half at the identity.
        let once = video_vae_rope(
            t,
            h,
            w,
            suffix,
            rot,
            theta,
            RopeOptions {
                tile_once: true,
                coord_symmetric: false,
            },
        )
        .unwrap();
        assert_ne!(once, base, "the tile mutation must move the tables");
        assert_eq!(once.cos[half], 1.0);
        assert_eq!(once.sin[half], 0.0);
        // (b) the symmetric arange moves every axis coordinate.
        let sym = video_vae_rope(
            t,
            h,
            w,
            suffix,
            rot,
            theta,
            RopeOptions {
                tile_once: false,
                coord_symmetric: true,
            },
        )
        .unwrap();
        assert_ne!(sym, base, "the coordinate mutation must move the tables");
        let freqs = rot / (2 * ROPE_N_DIM);
        let slot = 2 * freqs; // w axis, first frequency
                              // w index 0 of 3: the baseline coordinate is -2/3 (cos -0.5, sin +0.8660),
                              // the symmetric arange gives -1 (angle -2*pi, i.e. cos 1 / sin 0).
        let baseline_angle = 2.0 * std::f64::consts::PI * (-2.0 / 3.0);
        assert!((base.cos[slot] as f64 - baseline_angle.cos()).abs() < 1e-5);
        assert!((base.sin[slot] as f64 - baseline_angle.sin()).abs() < 1e-5);
        assert!(
            (sym.cos[slot] as f64 - 1.0).abs() < 1e-5,
            "symmetric cos at w[0]"
        );
        assert!((sym.sin[slot] as f64).abs() < 1e-5, "symmetric sin at w[0]");
    }

    #[test]
    fn rope_application_is_a_rotation_and_passes_dims_beyond_rot_dim_through() {
        let (t, h, w, suffix, rot, theta) = rope_geometry();
        let tables = video_vae_rope(t, h, w, suffix, rot, theta, RopeOptions::default()).unwrap();
        let (seq, heads, dim_head) = (tables.seq, 2usize, 8usize);
        let values = crate::h3rand::h3_rand_f32("videovae.rope.probe", seq * heads * dim_head);
        let out = apply_video_vae_rope(&values, seq, heads, dim_head, &tables).unwrap();
        assert_eq!(out.len(), values.len());
        let mut moved = 0usize;
        for s in 0..seq {
            for head in 0..heads {
                let base = (s * heads + head) * dim_head;
                let norm = |v: &[f32]| -> f64 {
                    v.iter()
                        .map(|x| (*x as f64) * (*x as f64))
                        .sum::<f64>()
                        .sqrt()
                };
                let before = norm(&values[base..base + rot]);
                let after = norm(&out[base..base + rot]);
                assert!(
                    (before - after).abs() <= 1e-5 * before.max(1.0),
                    "row {s} head {head}: the rotation must preserve the L2 norm"
                );
                // dims at or beyond rot_dim are copied bit-for-bit.
                for d in rot..dim_head {
                    assert_eq!(
                        values[base + d].to_bits(),
                        out[base + d].to_bits(),
                        "row {s} head {head} dim {d} must pass through"
                    );
                }
                if out[base..base + rot] != values[base..base + rot] {
                    moved += 1;
                }
            }
        }
        assert!(moved > 0, "RoPE must actually rotate some rows");
    }

    #[test]
    fn rope_identity_when_every_coordinate_is_zero() {
        // A 1x1x1 latent has all three coordinates equal to 0, so every angle is
        // 0 and the rotation is the identity.
        let tables = video_vae_rope(1, 1, 1, 1, 6, 100.0, RopeOptions::default()).unwrap();
        let values = crate::h3rand::h3_rand_f32("videovae.rope.identity", 16);
        let out = apply_video_vae_rope(&values, 2, 1, 8, &tables).unwrap();
        assert_eq!(out, values, "zero coordinates must leave the values alone");
    }

    // -----------------------------------------------------------------------
    // P3.3-j: the whole ViT3D decoder (`minimax_h3_video_vae.cpp:276-380`).
    // -----------------------------------------------------------------------

    fn decoder_bag() -> TensorBag {
        crate::vae::weights::video_vae_decoder_bag().expect("decoder bag")
    }

    fn decoder_input(cfg: &VideoVaeDecoderCfg) -> Vec<f32> {
        let count = cfg.in_channels
            * VIDEO_VAE_DECODER_GEOM.0
            * VIDEO_VAE_DECODER_GEOM.1
            * VIDEO_VAE_DECODER_GEOM.2;
        crate::h3rand::h3_rand_f32("videovae.dec.input", count)
    }

    #[test]
    fn decoder_reports_the_upstream_frame_shape() {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let (t, h, w) = VIDEO_VAE_DECODER_GEOM;
        let bag = decoder_bag();
        let latent = decoder_input(&cfg);
        let (frames, shape) =
            video_vae_decode(&latent, t, h, w, &cfg, &bag, DecodeOptions::default()).unwrap();
        // `:347-372`: [C, T*pt, H*ps, W*ps] with the reduced gate geometry.
        assert_eq!(
            shape,
            DecodedFrames {
                channels: cfg.out_channels,
                t: t * cfg.patch_t,
                h: h * cfg.patch,
                w: w * cfg.patch,
            }
        );
        assert_eq!(frames.len(), 3 * 2 * 4 * 6);
        assert!(frames.iter().all(|value| value.is_finite()));
        // Structural predicate for the packed sequence: patches + registers + cls.
        let patches = t * h * w;
        assert_eq!(
            patches + cfg.num_register_tokens + 1,
            patches + 1 + cfg.num_register_tokens
        );
        let proj = bag.get("proj_out.weight").unwrap();
        assert_eq!(
            proj.shape(),
            &[
                cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch,
                cfg.block.dim
            ]
        );
    }

    #[test]
    fn decoder_mutations_depart_from_the_baseline_in_the_documented_way() {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let (t, h, w) = VIDEO_VAE_DECODER_GEOM;
        let bag = decoder_bag();
        let latent = decoder_input(&cfg);
        let run = |options: DecodeOptions| {
            video_vae_decode(&latent, t, h, w, &cfg, &bag, options)
                .unwrap()
                .0
        };
        let base = run(DecodeOptions::default());
        let max_abs = |other: &[f32]| -> f32 {
            base.iter()
                .zip(other)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        let rms = run(DecodeOptions {
            norm_out_rms: true,
            ..DecodeOptions::default()
        });
        let cls = run(DecodeOptions {
            cls_learned: true,
            ..DecodeOptions::default()
        });
        // The cls row is an explicit ZERO row: making it learned must move the
        // output, which is the constructive proof that the baseline row is zero.
        assert!(
            max_abs(&cls) > 0.0,
            "the learned-cls mutation must move the frames (max_abs={:e})",
            max_abs(&cls)
        );
        // norm_out is a LayerNorm, not the block RMSNorm.
        assert!(
            max_abs(&rms) > 0.0,
            "the rms-norm-out mutation must move the frames (max_abs={:e})",
            max_abs(&rms)
        );
        println!(
            "decoder mutations: cls_learned max_abs={:e}, norm_out_rms max_abs={:e}",
            max_abs(&cls),
            max_abs(&rms)
        );
    }

    // -----------------------------------------------------------------------
    // P3.3-k: the temporal chunk plan (`minimax_h3.h:686-702`).
    // -----------------------------------------------------------------------

    #[test]
    fn temporal_chunk_plan_pins_the_upstream_derived_values() {
        // `test_minimax_h3.cpp:2806-2815`: shipped 17/3/4 -> 5/3/2/5, and by
        // construction from the four formulas rather than from the constants.
        fn pymod(a: i64, b: i64) -> i64 {
            // `((-a) % b + b) % b` in the vendored header, i.e. Python's modulo.
            ((a % b) + b) % b
        }
        let plan = TemporalChunkCfg::default().plan(12).unwrap();
        assert_eq!(plan.clip_length, 17);
        assert_eq!(plan.token_drop, 3);
        assert_eq!(plan.vae_ratio_t, 4);
        assert_eq!(plan.tokens_chunk_size, (17 + 4 - 1) / 4);
        assert_eq!(plan.frame_pre_padding, pymod(-17, 4));
        assert_eq!(plan.token_overlap, pymod(-3, plan.tokens_chunk_size));
        assert_eq!(
            plan.frame_overlap,
            (plan.token_overlap * plan.vae_ratio_t - plan.frame_pre_padding).max(0)
        );
        assert_eq!(
            (
                plan.tokens_chunk_size,
                plan.frame_pre_padding,
                plan.token_overlap,
                plan.frame_overlap
            ),
            (5, 3, 2, 5)
        );
    }

    #[test]
    fn temporal_chunk_plan_counts_two_chunks_at_latent_t_12() {
        // `test_minimax_h3.cpp:2822-2827`: pseudo = 12 + 3 = 15, a whole number of
        // 5-token chunks, so num_chunks = 15/5 - 1 = 2.
        let plan = TemporalChunkCfg::default().plan(12).unwrap();
        assert_eq!(plan.pad_tokens, 0);
        assert_eq!(plan.num_chunks, 2);
        // `minimax_h3_video_vae_device.cpp:639-642`: [0,7) and [5,12).
        assert_eq!(plan.starts, vec![0, 5]);
        assert_eq!(plan.lengths, vec![7, 7]);
        assert_eq!(plan.starts[0] + plan.lengths[0], 7);
        assert_eq!(plan.starts[1] + plan.lengths[1], 12);
        assert_eq!(plan.starts[1] - plan.starts[0], plan.tokens_chunk_size);
        assert_eq!(
            plan.lengths[0] - (plan.starts[1] - plan.starts[0]),
            plan.token_overlap
        );
    }

    #[test]
    fn temporal_chunk_plan_slices_on_the_padded_device_plane() {
        // `latent_t = 10`: pseudo = 13, remainder 3, pad = 2, so `z_t = 12` and
        // `num_chunks = 15/5 - 1 = 2`. The device repeats the last frame to `z_t`
        // (`minimax_h3_video_vae_device.cpp:608-623`) and slices against that
        // PADDED plane (`:639-642`), so the last chunk reaches 12, not 10.
        let plan = TemporalChunkCfg::default().plan(10).unwrap();
        assert_eq!(plan.pad_tokens, 2);
        assert_eq!(plan.num_chunks, 2);
        assert_eq!(plan.starts, vec![0, 5]);
        assert_eq!(plan.lengths, vec![7, 7]);
        assert_eq!(plan.starts[1] + plan.lengths[1], 12);
    }

    #[test]
    fn temporal_chunk_plan_derived_quantities_stay_non_negative() {
        // `test_minimax_h3.cpp:2817-2820`: the Python-semantics modulo is what
        // keeps both derived quantities from going negative across the geometry
        // space (C's `%` would not).
        for clip_length in 1..=64i64 {
            for vae_ratio_t in 1..=8i64 {
                for token_drop in 0..=32i64 {
                    let cfg = TemporalChunkCfg {
                        clip_length,
                        token_drop,
                        vae_ratio_t,
                    };
                    let plan = cfg.plan(24).unwrap();
                    assert!(
                        plan.frame_pre_padding >= 0 && plan.frame_pre_padding < vae_ratio_t,
                        "clip={clip_length} ratio={vae_ratio_t} drop={token_drop}: \
                         frame_pre_padding={}",
                        plan.frame_pre_padding
                    );
                    assert!(
                        plan.token_overlap >= 0 && plan.token_overlap < plan.tokens_chunk_size,
                        "clip={clip_length} ratio={vae_ratio_t} drop={token_drop}: \
                         token_overlap={}",
                        plan.token_overlap
                    );
                    assert!(plan.frame_overlap >= 0);
                    assert_eq!(
                        plan.frame_overlap,
                        (plan.token_overlap * vae_ratio_t - plan.frame_pre_padding).max(0)
                    );
                }
            }
        }
    }

    #[test]
    fn temporal_chunk_c_remainder_mutation_is_constructive() {
        let cfg = TemporalChunkCfg::default();
        let baseline = cfg.plan(12).unwrap();
        let mutated = cfg
            .plan_with(12, TemporalChunkOptions { c_remainder: true })
            .unwrap();
        // Baseline: both derived quantities non-negative.
        assert!(baseline.frame_pre_padding >= 0 && baseline.token_overlap >= 0);
        // Mutation: the truncated remainder is negative, exactly as upstream warns.
        assert_eq!(mutated.frame_pre_padding, -1);
        assert_eq!(mutated.token_overlap, -3);
        assert_eq!(mutated.frame_overlap, 0);
        // Shape unchanged: only the two remainders (and `frame_overlap`) move; the
        // chunking itself is untouched, so every emitted key keeps its 0-d shape.
        assert_eq!(mutated.tokens_chunk_size, baseline.tokens_chunk_size);
        assert_eq!(mutated.num_chunks, baseline.num_chunks);
        assert_eq!(mutated.starts, baseline.starts);
        assert_eq!(mutated.starts.len(), mutated.lengths.len());
        assert_ne!(
            (
                mutated.frame_pre_padding,
                mutated.token_overlap,
                mutated.frame_overlap
            ),
            (
                baseline.frame_pre_padding,
                baseline.token_overlap,
                baseline.frame_overlap
            )
        );
    }

    #[test]
    fn temporal_chunk_plan_rejects_bad_geometry() {
        assert!(TemporalChunkCfg {
            clip_length: 0,
            ..TemporalChunkCfg::default()
        }
        .plan(12)
        .is_err());
        assert!(TemporalChunkCfg {
            vae_ratio_t: 0,
            ..TemporalChunkCfg::default()
        }
        .plan(12)
        .is_err());
        assert!(TemporalChunkCfg {
            token_drop: -1,
            ..TemporalChunkCfg::default()
        }
        .plan(12)
        .is_err());
        assert!(TemporalChunkCfg::default().plan(-1).is_err());
    }

    // -----------------------------------------------------------------------
    // P3.3-r: temporal chunk x spatial tile, the composed decode
    // (`minimax_h3_video_vae_device.cpp:464-759`).
    // -----------------------------------------------------------------------

    /// The gate geometry: latent 12 x 6 x 7. With the reduced tile extents
    /// (64 px / 16 px overlap, ratio 16 -> tile latent 4) BOTH axes tile (2 tiles
    /// each) while the temporal plan is upstream's two-chunk example. A composed
    /// decode is therefore ~112 tokens per tile instead of ~1792, which keeps the
    /// debug-profile tests and the emitter's mutation sweep fast; the shipped
    /// 256/64 extents are re-asserted explicitly below.
    const TILE_E2E_GEOM: (usize, usize, usize) = (12, 6, 7);

    fn tile_e2e_input(geom: (usize, usize, usize)) -> Vec<f32> {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        crate::h3rand::h3_rand_f32(
            "videovae.tile.input",
            cfg.in_channels * geom.0 * geom.1 * geom.2,
        )
    }

    #[test]
    fn tiled_decode_matches_the_pinned_canvas_geometry() {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let bag = decoder_bag();
        let (lt, lh, lw) = TILE_E2E_GEOM;
        let latent = tile_e2e_input(TILE_E2E_GEOM);
        let decoded = video_vae_decode_tiled(
            &latent,
            lt,
            lh,
            lw,
            &cfg,
            &bag,
            TileDecodeOptions::default(),
        )
        .unwrap();
        assert_eq!(decoded.temporal.starts, vec![0, 5]);
        assert_eq!(decoded.temporal.lengths, vec![7, 7]);
        assert_eq!(decoded.temporal.num_chunks, 2);
        // H: 6 latent = 96 px, tile 64, overlap 16 -> 2 tiles: starts 0/32 px
        // (latent 0/2), overlap 32 px (latent 2).
        assert_eq!(decoded.plan_h.starts, vec![0, 32]);
        assert_eq!(decoded.plan_h.lengths, vec![64, 64]);
        assert_eq!(decoded.plan_h.overlaps, vec![32]);
        // W: 7 latent = 112 px -> 2 tiles: starts 0/48 (latent 0/3), overlap 16.
        assert_eq!(decoded.plan_w.starts, vec![0, 48]);
        assert_eq!(decoded.plan_w.lengths, vec![64, 64]);
        assert_eq!(decoded.plan_w.overlaps, vec![16]);
        // Canvas: 8 frames (2 chunks x 4 kept), 12 x 14 px.
        assert_eq!(decoded.shape.t, 8);
        assert_eq!(decoded.shape.h, lh * cfg.patch);
        assert_eq!(decoded.shape.w, lw * cfg.patch);
        assert_eq!(decoded.frames.len(), cfg.out_channels * 8 * 12 * 14);
        assert!(decoded.frames.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn tiled_decode_single_tile_is_the_untiled_decode_bit_for_bit() {
        // `test_minimax_h3.cpp:2885-2901`, at the SHIPPED tile geometry: a canvas
        // within one tile (2 x 3 latent = 32 x 48 px < 256, and latent_t = 2 so
        // there is no temporal chunk either) is the untiled decode, bit for bit.
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let bag = decoder_bag();
        let (lt, lh, lw) = (2usize, 2usize, 3usize);
        assert_eq!(
            tiling::split_tiles(
                lh as i64 * VAE_RATIO,
                TILE_SIZE,
                TILE_OVERLAP_MIN,
                VAE_RATIO
            )
            .unwrap()
            .starts
            .len(),
            1
        );
        let latent =
            crate::h3rand::h3_rand_f32("videovae.tile.small", cfg.in_channels * lt * lh * lw);
        let (untiled, untiled_shape) =
            video_vae_decode(&latent, lt, lh, lw, &cfg, &bag, DecodeOptions::default()).unwrap();
        let tiled = video_vae_decode_tiled(
            &latent,
            lt,
            lh,
            lw,
            &cfg,
            &bag,
            TileDecodeOptions {
                geometry: TileGeometry::SHIPPED,
                ..TileDecodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(tiled.frames.len(), untiled.len());
        assert_eq!(tiled.shape, untiled_shape);
        assert_eq!(
            tiled.frames, untiled,
            "the single-tile path must be bit-exact"
        );
    }

    /// The upstream multi-tile placement invariant (`test_minimax_h3.cpp:2903-2962`)
    /// at an arbitrary geometry: the assembled canvas' un-blended interior must
    /// equal a standalone decode of tile (0,0) EXACTLY. Returns the worst gap.
    fn tile_interior_worst(geom: (usize, usize, usize), geometry: TileGeometry) -> f32 {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let bag = decoder_bag();
        let (lt, lh, lw) = geom;
        let latent = tile_e2e_input(geom);
        let tiled = video_vae_decode_tiled(
            &latent,
            lt,
            lh,
            lw,
            &cfg,
            &bag,
            TileDecodeOptions {
                geometry,
                ..TileDecodeOptions::default()
            },
        )
        .unwrap();
        let tile_lat = (tiled.plan_h.lengths[0] / geometry.vae_ratio) as usize;
        let ov_h = (tiled.plan_h.overlaps[0] / geometry.vae_ratio) as usize;
        let ov_w = (tiled.plan_w.overlaps[0] / geometry.vae_ratio) as usize;
        let mut sub = vec![0.0f32; cfg.in_channels * lt * tile_lat * tile_lat];
        for c in 0..cfg.in_channels {
            for tt in 0..lt {
                for y in 0..tile_lat {
                    for x in 0..tile_lat {
                        sub[((c * lt + tt) * tile_lat + y) * tile_lat + x] =
                            latent[((c * lt + tt) * lh + y) * lw + x];
                    }
                }
            }
        }
        let tile0 = video_vae_decode_tiled(
            &sub,
            lt,
            tile_lat,
            tile_lat,
            &cfg,
            &bag,
            TileDecodeOptions {
                geometry,
                ..TileDecodeOptions::default()
            },
        )
        .unwrap();
        let keep_h = (tile_lat - ov_h) * cfg.patch;
        let keep_w = (tile_lat - ov_w) * cfg.patch;
        assert!(keep_h > 0 && keep_w > 0);
        let mut worst = 0.0f32;
        for c in 0..tiled.shape.channels {
            for tt in 0..tiled.shape.t {
                for y in 0..keep_h {
                    for x in 0..keep_w {
                        let a = tiled.frames
                            [((c * tiled.shape.t + tt) * tiled.shape.h + y) * tiled.shape.w + x];
                        let b = tile0.frames
                            [((c * tile0.shape.t + tt) * tile0.shape.h + y) * tile0.shape.w + x];
                        worst = worst.max((a - b).abs());
                    }
                }
            }
        }
        worst
    }

    #[test]
    fn tiled_decode_multi_tile_interior_matches_a_standalone_tile_decode() {
        // The same structural claim upstream gates, at its own shipped geometry
        // (20 x 20 latent = 320 px, 2 tiles per axis, overlap 192 px = latent 12,
        // latent_t = 2 so there is no temporal chunk) ...
        let shipped = tile_interior_worst((2, 20, 20), TileGeometry::SHIPPED);
        // ... and at the gate geometry, where the temporal loop is live.
        let gate = tile_interior_worst(TILE_E2E_GEOM, TileGeometry::GATE);
        println!(
            "tile (0,0) interior vs standalone: shipped max|diff|={shipped:e}, \
             gate max|diff|={gate:e}"
        );
        assert_eq!(shipped, 0.0);
        assert_eq!(gate, 0.0);
    }

    #[test]
    fn tiled_decode_mutations_depart_from_the_baseline_in_the_documented_way() {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let bag = decoder_bag();
        let (lt, lh, lw) = TILE_E2E_GEOM;
        let latent = tile_e2e_input(TILE_E2E_GEOM);
        let run = |options: TileDecodeOptions| {
            video_vae_decode_tiled(&latent, lt, lh, lw, &cfg, &bag, options).unwrap()
        };
        let base = run(TileDecodeOptions::default());
        let delta = |other: &TiledDecode| -> f32 {
            assert_eq!(other.frames.len(), base.frames.len());
            base.frames
                .iter()
                .zip(other.frames.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        // The seam extents crossed: same element count, wrong canvas extents.
        let swapped = run(TileDecodeOptions {
            blend_axes_swapped: true,
            ..TileDecodeOptions::default()
        });
        assert_eq!(swapped.frames.len(), base.frames.len());
        assert_eq!(swapped.shape.h, base.shape.w);
        assert_eq!(swapped.shape.w, base.shape.h);
        assert!(delta(&swapped) > 1e-3, "axis swap must be visible");
        // A wrong tile ORIGIN keeps the shape and moves the canvas.
        let placed = run(TileDecodeOptions {
            place_off_by_one: true,
            ..TileDecodeOptions::default()
        });
        assert_eq!(placed.shape, base.shape);
        assert!(
            delta(&placed) > 1e-3,
            "the off-by-one placement must be visible"
        );
        // The single-tile short-circuit removal is a recorded NO-OP.
        let latent_small =
            crate::h3rand::h3_rand_f32("videovae.tile.small", cfg.in_channels * 2 * 2 * 3);
        let still = video_vae_decode_tiled(
            &latent_small,
            2,
            2,
            3,
            &cfg,
            &bag,
            TileDecodeOptions {
                geometry: TileGeometry::SHIPPED,
                single_tile_still_tiles: true,
                ..TileDecodeOptions::default()
            },
        )
        .unwrap();
        let reference = video_vae_decode_tiled(
            &latent_small,
            2,
            2,
            3,
            &cfg,
            &bag,
            TileDecodeOptions {
                geometry: TileGeometry::SHIPPED,
                ..TileDecodeOptions::default()
            },
        )
        .unwrap();
        assert_eq!(still.frames, reference.frames);
    }

    /// P6.2 4a-i: the whole-canvas fingerprints the tiled window extraction must
    /// leave untouched. Both are captured BEFORE `item_plan::latent_window` became
    /// the host's single source for the tile window and re-asserted afterwards, so
    /// "bit-for-bit behaviour-preserving" is a value and not a sentence. GATE
    /// exercises 2 temporal chunks x 2 x 2 tiles; SHIPPED exercises a multi-tile
    /// spatial canvas (320 px, 2 x 2 tiles, overlap 192 px).
    const GATE_TILED_CANVAS_FNV: u64 = 0x66b8_f478_c86b_15d1;
    const SHIPPED_TILED_CANVAS_FNV: u64 = 0xca70_82db_f590_0f60;

    #[test]
    fn tiled_decode_canvas_fingerprint_pins_the_window_extraction() {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let bag = decoder_bag();
        let gate = {
            let (lt, lh, lw) = TILE_E2E_GEOM;
            let latent = tile_e2e_input(TILE_E2E_GEOM);
            video_vae_decode_tiled(
                &latent,
                lt,
                lh,
                lw,
                &cfg,
                &bag,
                TileDecodeOptions::default(),
            )
            .unwrap()
        };
        let shipped = {
            let geom = (2usize, 20usize, 20usize);
            let latent = tile_e2e_input(geom);
            video_vae_decode_tiled(
                &latent,
                geom.0,
                geom.1,
                geom.2,
                &cfg,
                &bag,
                TileDecodeOptions {
                    geometry: TileGeometry::SHIPPED,
                    ..TileDecodeOptions::default()
                },
            )
            .unwrap()
        };
        println!(
            "tiled canvas fnv1a64: gate={:#018x} ({} values, {}x{} canvas, {} items), \
             shipped={:#018x} ({} values, {}x{} canvas, {} items)",
            fnv1a64(&gate.frames),
            gate.frames.len(),
            gate.shape.h,
            gate.shape.w,
            gate.temporal.num_chunks * 2 * 2,
            fnv1a64(&shipped.frames),
            shipped.frames.len(),
            shipped.shape.h,
            shipped.shape.w,
            shipped.temporal.num_chunks.max(1) * 2 * 2,
        );
        assert_eq!(
            fnv1a64(&gate.frames),
            GATE_TILED_CANVAS_FNV,
            "gate canvas bytes moved"
        );
        assert_eq!(
            fnv1a64(&shipped.frames),
            SHIPPED_TILED_CANVAS_FNV,
            "shipped canvas bytes moved"
        );
    }

    /// The maximum absolute gap between two equal-length outputs.
    ///
    /// Arm A's band is a MAGNITUDE, so this is max-abs rather than the bit-level
    /// `bit_diff` the fold tests use (those answer "how many differ", which cannot say
    /// how far apart the two paths are).
    fn max_f32_gap(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len(), "max_f32_gap needs equal lengths");
        got.iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    /// Arm A's F2 bag surgery, shared by its two arms so neither can drift.
    ///
    /// Copies `baseline_bag`, optionally forces every block's `scale1`/`scale2` to 1.0
    /// (making the host's UNCONDITIONAL `h += projected * scale[d]` a bit-exact no-op),
    /// and optionally folds F2 into `to_out`/`ff.w2` weight rows AND biases. The bias
    /// fold is mandatory: the host computes `(x . W^T + b) * s`, so folding the weight
    /// rows alone leaves the bias unscaled and changes the arithmetic by a FIRST-ORDER
    /// term (arm A's red reading was a relative gap of 1.14). A bias is an
    /// `[out_features, 1]` weight, so the same fold applies with `in_features = 1`.
    ///
    /// `fold_weights = false, force_ones = true` is the sensitivity mutation: the scales
    /// are one but the weights are not folded, so the arithmetic changes outright.
    fn rebuild_decoder_bag_with_f2(
        baseline_bag: &TensorBag,
        fold_weights: bool,
        force_ones: bool,
    ) -> TensorBag {
        let mut out = TensorBag::new();
        for name in baseline_bag.keys() {
            let tensor = baseline_bag.get(name).unwrap();
            let mut data = tensor.data().to_vec();
            let shape = tensor.shape().to_vec();
            if force_ones && (name.ends_with(".scale1") || name.ends_with(".scale2")) {
                data.iter_mut().for_each(|value| *value = 1.0);
            } else if fold_weights
                && (name.ends_with(".attn.to_out.weight")
                    || name.ends_with(".ff.w2.weight")
                    || name.ends_with(".attn.to_out.bias")
                    || name.ends_with(".ff.w2.bias"))
            {
                let (scale_suffix, stem) = if name.ends_with(".attn.to_out.weight") {
                    (".scale1", ".attn.to_out.weight")
                } else if name.ends_with(".ff.w2.weight") {
                    (".scale2", ".ff.w2.weight")
                } else if name.ends_with(".attn.to_out.bias") {
                    (".scale1", ".attn.to_out.bias")
                } else {
                    (".scale2", ".ff.w2.bias")
                };
                let block = name.trim_end_matches(stem);
                let scale = baseline_bag
                    .get(&format!("{block}{scale_suffix}"))
                    .expect("the block's scale vector")
                    .data()
                    .to_vec();
                let out_features = scale.len();
                let in_features = data.len() / out_features;
                data = fold_channel_scale_into_rows(&data, &scale, out_features, in_features)
                    .expect("the F2 fold takes the block's own shapes");
            }
            out.insert(name, &shape, data).unwrap();
        }
        out
    }

    /// Arm A of the P6.2 step 3a assembly contract: the arithmetic band that
    /// the load-time fold F2 opens between the folded path and the unfolded host baseline.
    /// It is the DENOMINATOR of the device-vs-host judgement -- without it that judgement
    /// would need an absolute constant, which the P6.1 design forbids.
    ///
    /// Constructing it without touching any code (the contract argues this; here it is
    /// executed): the host block applies `scale1`/`scale2` UNCONDITIONALLY and
    /// `BlockOptions` has no fold switch, so feeding a folded bag to the host would apply
    /// the scale TWICE. Writing both scales as all-ones makes that multiply a bit-exact
    /// no-op, so the host then computes exactly the folded path. F1 is deliberately NOT
    /// applied here: it is bit-exact (see its own test), so it contributes exactly zero to
    /// the band, and `video_vae_decode` pins the interleaved layout internally anyway.
    ///
    /// The mutation arm is the sensitivity check: setting the scales to one WITHOUT folding
    /// the weights changes the arithmetic outright, so it must depart far more than the band
    /// does. A band-only test could otherwise pass by doing nothing at all.
    #[test]
    fn arm_a_measures_the_f2_fold_band_against_the_unfolded_baseline() {
        let cfg = crate::vae::weights::VIDEO_VAE_DECODER;
        let (t, h, w) = VIDEO_VAE_DECODER_GEOM;
        let baseline_bag = decoder_bag();
        let latent = decoder_input(&cfg);
        let (baseline, _) = video_vae_decode(
            &latent,
            t,
            h,
            w,
            &cfg,
            &baseline_bag,
            DecodeOptions::default(),
        )
        .unwrap();

        // Rebuild the bag with F2 applied to every block's `to_out`/`ff.w2` weight rows AND
        // biases, and both scale vectors set to one. `fold_weights = false` is the mutation
        // arm. The surgery lives in `rebuild_decoder_bag_with_f2` so arm A's layer-scaling
        // sibling uses the identical construction.
        let folded_bag = rebuild_decoder_bag_with_f2(&baseline_bag, true, true);
        let (folded, _) = video_vae_decode(
            &latent,
            t,
            h,
            w,
            &cfg,
            &folded_bag,
            DecodeOptions::default(),
        )
        .unwrap();
        let band = max_f32_gap(&folded, &baseline);

        // The mutation: scales forced to one but the weights left unfolded.
        let mutated_bag = rebuild_decoder_bag_with_f2(&baseline_bag, false, true);
        let (mutated, _) = video_vae_decode(
            &latent,
            t,
            h,
            w,
            &cfg,
            &mutated_bag,
            DecodeOptions::default(),
        )
        .unwrap();
        let mutated_gap = max_f32_gap(&mutated, &baseline);

        // The ABSOLUTE gap is not comparable across configurations: this fixture's H3Rand
        // weights drive large activations, so a tiny relative rounding difference is a
        // large absolute number. The band is therefore reported RELATIVE to the baseline's
        // own magnitude -- the same reason the per-op gate reports `rel` next to `max_abs`.
        let baseline_max = baseline.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
        let band_rel = band / baseline_max;
        let mutation_rel = mutated_gap / baseline_max;
        let finite = |values: &[f32]| values.iter().all(|value| value.is_finite());
        println!(
            "ARM A f2-fold band: layers={} elems={} baseline_max_abs={:.6e} \
             band_max_abs={:.6e} band_rel={:.6e} folded_finite={} \
             | mutation scales-one-without-folding max_abs={:.6e} rel={:.6e} finite={}",
            cfg.num_layers,
            baseline.len(),
            baseline_max,
            band,
            band_rel,
            finite(&folded),
            mutated_gap,
            mutation_rel,
            finite(&mutated)
        );
        assert!(
            finite(&folded),
            "the folded decode must stay finite (a non-finite value means the bag surgery broke the graph)"
        );
        // The band must be non-zero (F2 IS a rounding change) but far below the mutation,
        // which is what makes it a band rather than a defect.
        assert!(
            band > 0.0,
            "F2 folds the weights, so the band cannot be exactly zero -- a zero here means the \
             fold never reached the weights and the measurement is vacuous"
        );
        assert!(
            mutation_rel > band_rel * 16.0,
            "the sensitivity check failed: forcing the scales to one WITHOUT folding changed the \
             output by rel {mutation_rel:e}, which is not far above the {band_rel:e} band, so \
             this test cannot tell a correct fold from a dropped scale"
        );
    }

    /// Arm A's LAYER SCALING: the F2 band's growth with the decoder's layer count.
    ///
    /// The step 3a assembly contract's arm A records `band_rel = 7.086e-08` on the
    /// REDUCED two-layer decoder, while the shipped decoder is 36 layers, so that number is
    /// not the shipped denominator. This measures the band at 2/4/8/16 layers on ONE fixed
    /// geometry and prints the per-layer growth, so a 36-layer value can be an
    /// EXTRAPOLATION from a measured trend rather than the first data point. It is still a
    /// DIFFERENT configuration from the shipped decoder (reduced block width, 2x2x3
    /// latent), so the shipped band remains a lease item; this supplies the trend only.
    ///
    /// Geometry held fixed while `num_layers` varies: `VIDEO_VAE_DECODER`'s block (dim 16,
    /// 2 heads x 8, ff_inner 64, eps 1e-5), `in_channels` 4, `out_channels` 3, patch 2,
    /// patch_t 1, 4 registers, rope_apply_dim 6, and a 2x2x3 latent. Only `num_layers`
    /// changes, and the input is the same `videovae.dec.input` stream at every count.
    ///
    /// The growth is REPORTED, not asserted: this lane forbids pinning a law it has not
    /// measured, so the only assertions are that the band is finite and non-zero at every
    /// layer count.
    ///
    /// Measured on this fixture (step 3a-i log): `band_rel` is 7.086e-8 / 1.073e-7 /
    /// 7.717e-8 / 1.347e-7 at 2/4/8/16 layers. That is NON-MONOTONIC and stays within a
    /// factor of ~1.9, i.e. a few f32 ulp of the baseline magnitude rather than a
    /// per-layer accumulation -- so a 36-layer value may NOT be extrapolated by a
    /// per-layer rate. The measurement is reported verbatim; the constraint on the
    /// shipped fixture remains a lease item.
    #[test]
    fn arm_a_layer_scaling_measures_the_f2_band_growth() {
        let (t, h, w) = VIDEO_VAE_DECODER_GEOM;
        let layers = [2usize, 4, 8, 16];
        let mut measured: Vec<(usize, f32, f32)> = Vec::new();
        for &num_layers in &layers {
            let cfg = VideoVaeDecoderCfg {
                num_layers,
                ..crate::vae::weights::VIDEO_VAE_DECODER
            };
            let baseline_bag = crate::vae::weights::video_vae_decoder_bag_for(&cfg).expect("bag");
            assert_eq!(
                baseline_bag.len(),
                7 + num_layers * 12,
                "layers={num_layers}: the bag builder must be generic in the layer count"
            );
            let latent =
                crate::h3rand::h3_rand_f32("videovae.dec.input", cfg.in_channels * t * h * w);
            let (baseline, _) = video_vae_decode(
                &latent,
                t,
                h,
                w,
                &cfg,
                &baseline_bag,
                DecodeOptions::default(),
            )
            .expect("baseline decode");
            let folded_bag = rebuild_decoder_bag_with_f2(&baseline_bag, true, true);
            let (folded, _) = video_vae_decode(
                &latent,
                t,
                h,
                w,
                &cfg,
                &folded_bag,
                DecodeOptions::default(),
            )
            .expect("folded decode");
            let band = max_f32_gap(&folded, &baseline);
            let baseline_max = baseline
                .iter()
                .fold(0.0f32, |acc, value| acc.max(value.abs()));
            let band_rel = band / baseline_max;
            let per_layer = band_rel / num_layers as f32;
            println!(
                "ARM A layer-scaling: layers={num_layers} block=(dim 16, heads 2, dim_head 8, \
                 ff_inner 64, eps 1e-5) latent={t}x{h}x{w} in_channels={} elems={} \
                 baseline_max_abs={baseline_max:.6e} band_max_abs={band:.6e} \
                 band_rel={band_rel:.6e} band_rel_per_layer={per_layer:.6e} folded_finite={}",
                cfg.in_channels,
                baseline.len(),
                folded.iter().all(|value| value.is_finite())
            );
            assert!(
                band_rel.is_finite() && band_rel > 0.0,
                "layers={num_layers}: the F2 band must be a finite, non-zero rounding band"
            );
            measured.push((num_layers, band_rel, band));
        }
        for pair in measured.windows(2) {
            let (a_layers, a_rel, _) = pair[0];
            let (b_layers, b_rel, _) = pair[1];
            println!(
                "ARM A layer-scaling growth: {a_layers}->{b_layers} layers band_rel {a_rel:.6e} \
                 -> {b_rel:.6e} ratio={:.4} layers_ratio={:.4}",
                b_rel / a_rel,
                b_layers as f32 / a_layers as f32
            );
        }
    }
}
