//! P3.3-b: the VAE/audio weight bags -- name -> tensor, replayed from the same
//! H3Rand streams the Python twin draws.
//!
//! The twin is the only authority for *which* stream feeds *which* bag key and
//! with which affine store; the golden pins numbers, so a wrong stream name is
//! not a typo that shows up as a slightly different value, it is noise. This
//! module therefore mirrors the twin's own generation algorithms line for line
//! instead of hand-expanding tables:
//!
//! | bag | twin baseline |
//! | -- | -- |
//! | `resnet3d` | `h3_ref_vae.py:324-348 (encoder_fcn3d)` (`RES3D_PARAMS` + reshape) |
//! | `down3d` | `h3_ref_vae.py:357-363 (encoder_fcn3d)` |
//! | `encfcn` | `h3_ref_vae.py:470-519 (encfcn_weight_specs)` + `:531-554 (_structure_encfcn)` |
//! | `videovae` block | `h3_ref_vae.py:479-519 (encfcn_weight_specs)` (`VIDEO_VAE_BLOCK_PARAMS`) |
//! | `videovae.dec` | `h3_ref_vae.py:806-814 (VIDEO_VAE_DECODER_PARAMS)` + `:817-832 (video_vae_decoder_weights)` |
//! | audio encoder | `h3_ref_audio.py:157-173 (audio_encoder_conv_specs)` + `:176-215 (audio_encoder_tensor_specs)` + `:223-252 (audio_encoder_weights)`er_tensor_specs` + `_bag_key` + `_reshape_encoder_dense`) |
//! | audio decoder | `h3_ref_audio.py:730-785 (audio_decoder_weights)` |
//!
//! # Two boundaries this slice does NOT cross
//!
//! * `audio_decoder_weights` also returns `_up_filter`, the kaiser-sinc filter
//!   (`h3_ref_audio.py:704 (alias_free_activation)`). That is a *derived* filter, not an H3Rand draw, and
//!   `kaiser_sinc_filter1d` is slice P3.3-l's deliverable -- so the bag here has
//!   no `_up_filter` key and the gate treats it as an expected extra on the twin
//!   side.
//! * `conv_post` is built with `use_bias_at_final=False`, so the twin stores
//!   `out["conv_post.bias"] = None`. A bag of tensors has no `None`, so that key
//!   is absent here and the gate drops `None`-valued twin entries explicitly.
//!
//! Both are reported, not silently skipped.

use crate::h3rand::make_param_f32;
use crate::vae::tensors::{numel, TensorBag};

// ---------------------------------------------------------------------------
// Per-role H3Rand affine stores (`_PARAM_SCALES`, `h3_ref_audio.py:126-133 (_PARAM_SCALES)`)
// ---------------------------------------------------------------------------

/// `original0`: the weight-norm magnitude `g`.
pub const SCALE_ORIGINAL0: (f64, f64) = (0.03, 0.15);
/// `original1`: the weight-norm direction `v`.
pub const SCALE_ORIGINAL1: (f64, f64) = (0.08, 0.0);
/// `alpha`: Snake1d/SnakeBeta alpha, centred on the upstream init of 1.
pub const SCALE_ALPHA: (f64, f64) = (0.2, 1.0);
/// Plain bias.
pub const SCALE_BIAS: (f64, f64) = (0.05, 0.0);
/// 1-D LayerNorm/GroupNorm gain, centred on 1.
pub const SCALE_NORM_WEIGHT: (f64, f64) = (0.1, 1.0);
/// Plain dense/conv weight.
pub const SCALE_PLAIN: (f64, f64) = (0.1, 0.0);
/// The DECODER's activation parameters are log-scaled, so they are centred on 0
/// (`exp(0) == 1`, `h3_ref_audio.py:682-684 (conv_transpose1d)`).
pub const SCALE_DECODER_ACT: (f64, f64) = (0.2, 0.0);

// ---------------------------------------------------------------------------
// Reduced-dim configurations (the twin's gate geometries)
// ---------------------------------------------------------------------------

/// `resnet3d_weights` geometry (`h3_ref_vae.py:324-348 (encoder_fcn3d)`).
#[derive(Clone, Copy, Debug)]
pub struct Resnet3dCfg {
    /// Input channels.
    pub in_channels: usize,
    /// Output channels.
    pub out_channels: usize,
}

/// The ResnetBlock3D gate geometry (`cases.py` `RES3D`).
pub const RESNET3D: Resnet3dCfg = Resnet3dCfg {
    in_channels: 32,
    out_channels: 64,
};

/// `downsample3d_weights` geometry (`h3_ref_vae.py:354-363 (encoder_fcn3d)`).
#[derive(Clone, Copy, Debug)]
pub struct Downsample3dCfg {
    /// Channels in and out (the gate keeps them equal).
    pub channels: usize,
}

/// The Downsample3D gate geometry.
pub const DOWNSAMPLE3D: Downsample3dCfg = Downsample3dCfg { channels: 32 };

/// `ENCFCN` (`h3_ref_vae.py:465-467 (ENCFCN)`).
#[derive(Clone, Copy, Debug)]
pub struct EncfcnCfg {
    /// Base channel count.
    pub ch: usize,
    /// Per-level channel multiplier.
    pub ch_mult: &'static [usize],
    /// Per-level spatial downsampling flag.
    pub space_down: &'static [usize],
    /// Per-level temporal downsampling flag.
    pub time_down: &'static [usize],
    /// Residual blocks per level.
    pub num_res_blocks: usize,
    /// Input channels.
    pub in_channels: usize,
    /// Latent channels (`conv_out` outputs).
    pub z_channels: usize,
    /// GroupNorm groups.
    pub num_groups: usize,
    /// GroupNorm epsilon.
    pub eps: f64,
}

/// The EncoderFCN3D gate geometry.
pub const ENCFCN: EncfcnCfg = EncfcnCfg {
    ch: 32,
    ch_mult: &[1, 2],
    space_down: &[2, 1],
    time_down: &[2, 1],
    num_res_blocks: 1,
    in_channels: 3,
    z_channels: 4,
    num_groups: 32,
    eps: 1e-6,
};

/// The ENCODE HEAD gate geometry (`h3_ref_vae.py::ENCHEAD`, P4.3-f).
///
/// The same level loop as [`ENCFCN`], but with the encoder built the way the
/// checkpoint builds it -- `double_z=True` (`klvae.py:1158`) -- so `z_channels`
/// here is the MOMENTS width (8 = 2 x 4) and `conv_out` emits 8
/// (`vae_cnn.py:272-278`). The head then halves it to a 4-channel latent
/// (`minimax_h3_vae_loader.cpp:311-317`). The real checkpoint is 48 moments / 24
/// latent; only the sizes shrink.
pub const ENCHEAD: EncfcnCfg = EncfcnCfg {
    ch: 32,
    ch_mult: &[1, 2],
    space_down: &[2, 1],
    time_down: &[2, 1],
    num_res_blocks: 1,
    in_channels: 3,
    z_channels: 8,
    num_groups: 32,
    eps: 1e-6,
};

/// The SHIPPED video-VAE 3D-CNN encoder geometry (P4.3-d, corrected by P4.3-f).
///
/// Every geometry value is the vendored C++ default (`minimax_h3.h:781-791`:
/// `ch 128`, `ch_mult {1,2,2,4,4,8}`, `space_down {2,2,2,2,1,1}`,
/// `time_down {1,2,2,1,1,1}`, `num_res_blocks 2`, `in_channels 3`,
/// `num_groups 32`, `eps 1e-6`) and agrees key-for-key with `kH3VideoVaeConfigJson`
/// (`scripts/mxh3/goldens/minimax_h3_vae_configs.inc:139-168`:
/// `block_out_channels [128,256,256,512,512,1024]` = `128 * ch_mult`,
/// `spatial_downsample_factors`, `temporal_downsample_factors`,
/// `layers_per_block 2`, `in_channels 3`, `latent_channels 24`,
/// `norm_num_groups 32`, `norm_eps 1e-6`).
///
/// `z_channels` is the MOMENTS width, NOT the latent width: the checkpoint builds
/// this encoder with `double_z=True` (`klvae.py:1158`), so `conv_out` emits
/// `2 * latent_channels = 48` (`vae_cnn.py:272-278`) and `quant_conv` is
/// `[48,48,1,1,1]`. That is exactly what the manifest carries --
/// `encoder.conv_out.weight [48, 1024, 3, 3, 3]` (`vae/manifest.rs:468`) and
/// `quant_conv.weight [48, 48, 1, 1, 1]` (`:584`) -- and what the checkpoint's own
/// module produces at this geometry (measured 2026-09-24: all 118 `encoder.*` +
/// `quant_conv.*` tensors match the video manifest, shapes included; see the
/// P4.3-f report). P4.3-d carried 24 here, which made `conv_out` the one shape
/// gap; upstream's own C++ builds it the same small way
/// (`minimax_h3_vae_cnn.cpp:339-341`) because it never implemented the head, which
/// is why [`crate::vae::cnn::video_vae_encode_to_latent`] exists: it halves the
/// moments the way `MiniMaxH3VideoVaeEncodeToLatent` does
/// (`minimax_h3_vae_loader.cpp:299-349`).
///
/// The reduced [`ENCFCN`] stays untouched (every judged slice reads it).
pub const VIDEO_VAE_ENCODER_SHIPPED: EncfcnCfg = EncfcnCfg {
    ch: 128,
    ch_mult: &[1, 2, 2, 4, 4, 8],
    space_down: &[2, 2, 2, 2, 1, 1],
    time_down: &[1, 2, 2, 1, 1, 1],
    num_res_blocks: 2,
    in_channels: 3,
    z_channels: 48,
    num_groups: 32,
    eps: 1e-6,
};

/// `VIDEO_VAE_BLOCK` (`h3_ref_vae.py:477 (encfcn_weight_specs)`).
#[derive(Clone, Copy, Debug)]
pub struct VideoVaeBlockCfg {
    /// Model width.
    pub dim: usize,
    /// Attention heads.
    pub heads: usize,
    /// Per-head dimension.
    pub dim_head: usize,
    /// Feed-forward inner width.
    pub ff_inner: usize,
    /// RMSNorm epsilon.
    pub eps: f64,
}

/// The standalone decoder-block gate geometry.
pub const VIDEO_VAE_BLOCK: VideoVaeBlockCfg = VideoVaeBlockCfg {
    dim: 16,
    heads: 2,
    dim_head: 8,
    ff_inner: 64,
    eps: 1e-5,
};

/// The SHIPPED decoder-block geometry (P4.3-d).
///
/// `minimax_h3.h:660-662` states the checkpoint's `vit_decoder_kwargs` are
/// "36 layers, 32 heads x 64", and `test_minimax_h3.cpp:7173-7177` pins what the
/// real parser must produce: `block.heads 32`, `block.dim_head 64`,
/// `block.dim == 2048`, `block.ff_inner == 2048 * 4`. The `4` is
/// `decoder_ffn_mult` from `kH3VideoVaeConfigJson:174`, and the manifest agrees:
/// `decoder.transformer_blocks.0.attn.to_qkv.weight` is `[6144, 2048]` and
/// `decoder.transformer_blocks.0.ff.w1.weight` is `[16384, 2048]`
/// (`vae/manifest.rs`, `VIDEO_VAE_MANIFEST`). The block RMSNorm eps is the
/// C++ default `1e-5` (`minimax_h3.h:642`), the same as the JSON's
/// `decoder_norm_eps`.
pub const VIDEO_VAE_BLOCK_SHIPPED: VideoVaeBlockCfg = VideoVaeBlockCfg {
    dim: 2048,
    heads: 32,
    dim_head: 64,
    ff_inner: 8192,
    eps: 1e-5,
};

/// `VIDEO_VAE_DECODER` (`h3_ref_vae.py:802-804 (VIDEO_VAE_DECODER)`).
#[derive(Clone, Copy, Debug)]
pub struct VideoVaeDecoderCfg {
    /// Transformer layers.
    pub num_layers: usize,
    /// Latent channels.
    pub in_channels: usize,
    /// Output channels (`proj_out` outputs `out_channels * patch_t * patch^2`).
    pub out_channels: usize,
    /// Spatial patch size.
    pub patch: usize,
    /// Temporal patch size.
    pub patch_t: usize,
    /// Learned register tokens.
    pub num_register_tokens: usize,
    /// Rotary dimensions.
    pub rope_apply_dim: usize,
    /// RoPE theta.
    pub rope_theta: f64,
    /// Final LayerNorm epsilon.
    pub eps: f64,
    /// The per-layer block geometry.
    pub block: VideoVaeBlockCfg,
}

/// The whole-decoder gate geometry.
pub const VIDEO_VAE_DECODER: VideoVaeDecoderCfg = VideoVaeDecoderCfg {
    num_layers: 2,
    in_channels: 4,
    out_channels: 3,
    patch: 2,
    patch_t: 1,
    num_register_tokens: 4,
    rope_apply_dim: 6,
    rope_theta: 100.0,
    eps: 1e-5,
    block: VIDEO_VAE_BLOCK,
};

/// The SHIPPED ViT3D decoder geometry (P4.3-d).
///
/// Transcribed from the vendored C++ config struct, whose fields ARE the shipped
/// values (`minimax_h3.h:663-673`): `num_layers 36` (`:665`), `in_channels 24`
/// (`:666`), `out_channels 3` (`:667`), `patch_size 16` (`:668`),
/// `patch_size_t 4` (`:669`), `num_register_tokens 4` (`:670`),
/// `rope_apply_dim 48` (`:671`, with the derivation `int(dim_head *
/// rope_dim_ratio)` in the comment and `test_minimax_h3.cpp:7178-7179`), and
/// `rope_theta 100.0` (`:672`). The `eps` is the JSON's `decoder_norm_eps 1e-5`
/// (`minimax_h3_vae_configs.inc:177`).
///
/// `patch`/`patch_t` are the `proj_out` expansion factors: the C++ decoder
/// unpacks `[patches, C*pt*ps*ps] -> [C, T*pt, H*ps, W*ps]` with
/// `pt = config.patch_size_t, ps = config.patch_size`
/// (`minimax_h3_video_vae.cpp:340-350`), and the manifest pins them exactly:
/// `decoder.proj_out.weight` is `[3072, 2048]` = `3 * 4 * 16 * 16`, i.e.
/// `out_channels * patch_t * patch * patch`.
///
/// The twin's own note (`scripts/mxh3/h3_ref_vae.py:664-665 (rms_norm_last_dim)`) calls the shipped
/// patch "(1,2,2)", which contradicts both the C++ struct and the VAE ratio
/// 16/4 (`vae/tiling.rs::VAE_RATIO`, `vit3d::TEMPORAL_VAE_RATIO_T`); the C++
/// struct and the manifest are authoritative here and the twin note is recorded
/// as an erratum by the P4.3-d evidence README.
pub const VIDEO_VAE_DECODER_SHIPPED: VideoVaeDecoderCfg = VideoVaeDecoderCfg {
    num_layers: 36,
    in_channels: 24,
    out_channels: 3,
    patch: 16,
    patch_t: 4,
    num_register_tokens: 4,
    rope_apply_dim: 48,
    rope_theta: 100.0,
    eps: 1e-5,
    block: VIDEO_VAE_BLOCK_SHIPPED,
};

/// `AUDIO_ENCODER` (`h3_ref_audio.py:120-121 (AUDIO_ENCODER)`).
#[derive(Clone, Copy, Debug)]
pub struct AudioEncoderCfg {
    /// Base encoder width.
    pub encoder_dim: usize,
    /// Per-stage rates.
    pub encoder_rates: &'static [usize],
    /// Latent width.
    pub latent_dim: usize,
    /// Latent channels.
    pub vae_latent_channels: usize,
    /// Attention heads in `pre_block`.
    pub attn_proj_heads: usize,
    /// LayerNorm epsilon.
    pub layer_norm_eps: f64,
}

/// The DAC encoder gate geometry.
pub const AUDIO_ENCODER: AudioEncoderCfg = AudioEncoderCfg {
    encoder_dim: 8,
    encoder_rates: &[2, 2],
    latent_dim: 16,
    vae_latent_channels: 4,
    attn_proj_heads: 2,
    layer_norm_eps: 1e-5,
};

/// The SHIPPED DAC encoder geometry, transcribed from the vendored
/// `kH3AudioVaeConfigJson` (`scripts/mxh3/goldens/minimax_h3_vae_configs.inc`:
/// `encoder_dim 64`, `encoder_rates [2,4,4,5,5]`, `latent_dim 2048`,
/// `latent_channels 32`, `num_attention_heads 8`; the layer-norm epsilon is the
/// twin's default, `h3_ref_audio.py:120-121 (AUDIO_ENCODER)`).
///
/// P4.3-c added this because the REDUCED [`AUDIO_ENCODER`] tail (`encoder.block.3`
/// and `encoder.block.4`) has no counterpart in the real checkpoint: its 5 rates
/// put the last block at `encoder.block.6`. The reduced constant stays untouched
/// (every judged slice reads it); this one is what the real checkpoint needs.
pub const AUDIO_ENCODER_SHIPPED: AudioEncoderCfg = AudioEncoderCfg {
    encoder_dim: 64,
    encoder_rates: &[2, 4, 4, 5, 5],
    latent_dim: 2048,
    vae_latent_channels: 32,
    attn_proj_heads: 8,
    layer_norm_eps: 1e-5,
};

/// `AUDIO_DECODER` (`h3_ref_audio.py:545-549 (audio_vae_latent_stats)`).
#[derive(Clone, Copy, Debug)]
pub struct AudioDecoderCfg {
    /// The width `conv_pre` consumes: `num_mels` (2048 shipped).
    ///
    /// The checkpoint's `dec_in_proj` (`minimax_h3_audio_vae.cpp`'s decoder entry,
    /// keys `dec_in_proj.weight [num_mels, latent_channels, 1]` /
    /// `dec_in_proj.bias [num_mels]` in `vae/manifest.rs`) maps the AUDIO LATENT onto
    /// this width, so `num_mels` is NOT the latent width unless the bag carries no
    /// projection.
    pub num_mels: usize,
    /// The audio LATENT's channel count (`latent_channels` = 32 in
    /// `kH3AudioVaeConfigJson`, the same 32 the DiT's `audio_latents_dim` uses and the
    /// same 32 entries `AUDIO_VAE_LATENTS_MEAN/STD` carry).
    ///
    /// The shipped geometry needs the projection (`32 -> 2048`); the reduced GATE
    /// geometry sets this EQUAL to `num_mels`, which is why its synthetic bag carries
    /// no `dec_in_proj` and every judged slice's bytes stay exactly as pinned.
    pub latent_channels: usize,
    /// Per-stage upsample rates.
    pub upsample_rates: &'static [usize],
    /// Per-stage transposed-conv kernel sizes.
    pub upsample_kernel_sizes: &'static [usize],
    /// First-stage channel count.
    pub upsample_initial_channel: usize,
    /// Resblock kernel sizes.
    pub resblock_kernel_sizes: &'static [usize],
    /// Resblock dilations, one list per kernel size.
    pub resblock_dilation_sizes: &'static [&'static [usize]],
    /// Whether the final projection carries a bias.
    pub use_bias_at_final: bool,
}

/// The BigVGAN decoder gate geometry.
pub const AUDIO_DECODER: AudioDecoderCfg = AudioDecoderCfg {
    num_mels: 16,
    latent_channels: 16,
    upsample_rates: &[2, 2],
    upsample_kernel_sizes: &[4, 4],
    upsample_initial_channel: 16,
    resblock_kernel_sizes: &[3, 7, 11],
    resblock_dilation_sizes: &[&[1, 3, 5], &[1, 3, 5], &[1, 3, 5]],
    use_bias_at_final: false,
};

/// The SHIPPED BigVGAN decoder geometry (P4.3-d).
///
/// Transcribed from the vendored C++ config struct (`minimax_h3.h:477-485`):
/// `num_mels 2048` (`:478`, "== DacAudioVAE latent_dim"; when the weights carry
/// `dec_in_proj` the input is `[vae_latent_channels, frames]` and this is the
/// projection's OUTPUT width, `minimax_h3.h:534-535`),
/// `upsample_initial_channel 1024` (`:479`, "decoder_dim"),
/// `upsample_rates {5,5,2,2,2,2,2}` (`:480`), `upsample_kernel_sizes
/// {9,9,4,4,4,4,4}` (`:481`), `resblock_kernel_sizes {3,7,11}` (`:482`),
/// `resblock_dilation_sizes` all `{1,3,5}` (`:483`), `use_bias_at_final false`
/// (`:485`). Every shape-bearing value also agrees with
/// `kH3AudioVaeConfigJson` (`minimax_h3_vae_configs.inc:23-63`: `decoder_dim
/// 1024`, `decoder_rates`, `decoder_kernel_sizes`, `resblock_*`).
pub const AUDIO_DECODER_SHIPPED: AudioDecoderCfg = AudioDecoderCfg {
    num_mels: 2048,
    latent_channels: 32,
    upsample_rates: &[5, 5, 2, 2, 2, 2, 2],
    upsample_kernel_sizes: &[9, 9, 4, 4, 4, 4, 4],
    upsample_initial_channel: 1024,
    resblock_kernel_sizes: &[3, 7, 11],
    resblock_dilation_sizes: &[&[1, 3, 5], &[1, 3, 5], &[1, 3, 5]],
    use_bias_at_final: false,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Draw `count` values from `stream` and store them through the affine
/// `(scale, offset)` exactly as the twin's `make_param` does.
fn draw(stream: &str, count: usize, scale: (f64, f64)) -> Vec<f32> {
    make_param_f32(stream, count, scale.0, scale.1)
}

/// Insert a freshly drawn tensor whose payload length comes from `shape`.
fn insert_drawn(
    bag: &mut TensorBag,
    key: &str,
    stream: &str,
    shape: &[usize],
    scale: (f64, f64),
) -> Result<(), String> {
    let count = numel(shape)?;
    bag.insert(key, shape, draw(stream, count, scale))
}

/// Where a bag enumeration sends its `(key, shape)` pairs (P4.3-d).
///
/// The SHIPPED video decoder is ~9.7 GB of weights, far beyond what this sandbox
/// can hold, yet its SHAPES are exactly what must agree with the checkpoint
/// manifest. This sink lets one enumeration serve every consumer:
///
/// * [`Sink::Bag`] draws the H3Rand values and inserts them -- the historical
///   behaviour, byte for byte;
/// * [`Sink::Shapes`] records the key and shape and allocates nothing;
/// * [`Sink::Subset`] draws only the requested keys, so a large bag can be
///   loaded at real shapes one affordable slice at a time. Skipping a key cannot
///   move another key's values because the H3Rand stream is keyed by name.
pub enum Sink<'a> {
    /// Draw and insert (the bag builders' behaviour).
    Bag(&'a mut TensorBag),
    /// Record `(key, shape)` only.
    Shapes(&'a mut Vec<(String, Vec<usize>)>),
    /// Draw and insert only the keys in `want`.
    Subset {
        /// The bag being filled.
        bag: &'a mut TensorBag,
        /// The keys to keep.
        want: &'a [String],
    },
}

impl Sink<'_> {
    /// Insert one H3Rand-drawn tensor of `shape`.
    pub fn insert_drawn(
        &mut self,
        key: &str,
        stream: &str,
        shape: &[usize],
        scale: (f64, f64),
    ) -> Result<(), String> {
        match self {
            Sink::Bag(bag) => {
                let count = numel(shape)?;
                bag.insert(key, shape, draw(stream, count, scale))
            }
            Sink::Shapes(out) => {
                out.push((key.to_string(), shape.to_vec()));
                Ok(())
            }
            Sink::Subset { bag, want } => {
                if !want.iter().any(|wanted| wanted == key) {
                    return Ok(());
                }
                let count = numel(shape)?;
                bag.insert(key, shape, draw(stream, count, scale))
            }
        }
    }

    /// Insert one tensor whose values were computed by the caller.
    pub fn insert_tensor(
        &mut self,
        key: &str,
        shape: &[usize],
        data: Vec<f32>,
    ) -> Result<(), String> {
        match self {
            Sink::Bag(bag) => bag.insert(key, shape, data),
            Sink::Shapes(out) => {
                out.push((key.to_string(), shape.to_vec()));
                Ok(())
            }
            Sink::Subset { bag, want } => {
                if !want.iter().any(|wanted| wanted == key) {
                    return Ok(());
                }
                bag.insert(key, shape, data)
            }
        }
    }
}

/// `materialize_weight_norm` (`h3_ref_audio.py:273-285 (materialize_weight_norm)`): torch `weight_norm`
/// with `dim=0` folds the magnitude `g` and the direction `v` into
/// `w = g * v / ||v||`, the norm taken over every axis except 0.
///
/// The accumulation is `f64` and the store is `f32`, the same as the twin.
/// Whether the *sum order* matches NumPy's pairwise reduction is measured by the
/// gate rather than assumed (see the P3.3-b README).
///
/// The arithmetic lives in [`crate::vae::vocoder::materialize_weight_norm`]
/// (slice P3.3-m owns the primitive, with the `global_norm` counterfactual); this
/// entry point keeps the name every weight bag already calls. It is
/// byte-identical to the body P3.3-b shipped.
pub fn materialize_weight_norm(g: &[f32], v: &[f32], dim0: usize) -> Result<Vec<f32>, String> {
    crate::vae::vocoder::materialize_weight_norm(g, v, dim0)
}

// ---------------------------------------------------------------------------
// resnet3d / down3d / encfcn
// ---------------------------------------------------------------------------

/// The ResnetBlock3D gate weight bag (`h3_ref_vae.py:338-348 (encoder_fcn3d)`).
///
/// Ten tensors; the three conv kernels are stored in their kernel shape, which is
/// what `_structure_encfcn` does for the encoder's blocks and what
/// `resnet3d_weights` does here.
pub fn resnet3d_bag() -> Result<TensorBag, String> {
    let ci = RESNET3D.in_channels;
    let co = RESNET3D.out_channels;
    let mut bag = TensorBag::new();
    insert_drawn(
        &mut bag,
        "norm1.weight",
        "resnet3d.norm1.weight",
        &[ci],
        SCALE_NORM_WEIGHT,
    )?;
    insert_drawn(
        &mut bag,
        "norm1.bias",
        "resnet3d.norm1.bias",
        &[ci],
        SCALE_BIAS,
    )?;
    insert_drawn(
        &mut bag,
        "norm2.weight",
        "resnet3d.norm2.weight",
        &[co],
        SCALE_NORM_WEIGHT,
    )?;
    insert_drawn(
        &mut bag,
        "norm2.bias",
        "resnet3d.norm2.bias",
        &[co],
        SCALE_BIAS,
    )?;
    insert_drawn(
        &mut bag,
        "conv1.weight",
        "resnet3d.conv1.weight",
        &[co, ci, 3, 3, 3],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "conv1.bias",
        "resnet3d.conv1.bias",
        &[co],
        SCALE_BIAS,
    )?;
    insert_drawn(
        &mut bag,
        "conv2.weight",
        "resnet3d.conv2.weight",
        &[co, co, 3, 3, 3],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "conv2.bias",
        "resnet3d.conv2.bias",
        &[co],
        SCALE_BIAS,
    )?;
    insert_drawn(
        &mut bag,
        "nin_shortcut.weight",
        "resnet3d.nin_shortcut.weight",
        &[co, ci, 1, 1, 1],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "nin_shortcut.bias",
        "resnet3d.nin_shortcut.bias",
        &[co],
        SCALE_BIAS,
    )?;
    Ok(bag)
}

/// The Downsample3D gate weight bag (`h3_ref_vae.py:357-363 (encoder_fcn3d)`).
pub fn downsample3d_bag() -> Result<TensorBag, String> {
    let channels = DOWNSAMPLE3D.channels;
    let mut bag = TensorBag::new();
    insert_drawn(
        &mut bag,
        "conv.weight",
        "down3d.conv.weight",
        &[channels, channels, 3, 3, 3],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "conv.bias",
        "down3d.conv.bias",
        &[channels],
        SCALE_BIAS,
    )?;
    Ok(bag)
}

/// The EncoderFCN3D weight bag (`h3_ref_vae.py:470-519 (encfcn_weight_specs)`,
/// `:522-528 (encfcn_weights)`).
///
/// Mirrors `encfcn_weight_specs` + `_structure_encfcn` in one pass: the stream
/// name is always `encfcn.<flat name>`, and the kernel shapes follow the twin's
/// two structural rules -- `nin_shortcut` exists only where the channel count
/// changes, and a level gets a Downsample3D only when
/// `space_down * time_down > 1`.
pub fn encfcn_bag() -> Result<TensorBag, String> {
    encfcn_bag_for(&ENCFCN)
}

/// The same bag for an arbitrary config (P4.3-d: the real checkpoint's
/// `encoder.*` tensors carry the SHIPPED geometry, `VIDEO_VAE_ENCODER_SHIPPED`).
pub fn encfcn_bag_for(config: &EncfcnCfg) -> Result<TensorBag, String> {
    encfcn_bag_with_stream(config, "encfcn.")
}

/// The same bag with a chosen H3Rand stream prefix (the ENCODE HEAD draws from
/// `enchead.*`; `h3_ref_vae.py::enchead_weights`). Public so the emitter can build
/// the head bag WITHOUT `quant_conv`, which is upstream's own branch
/// (`minimax_h3_vae_loader.cpp:324`).
pub fn encfcn_bag_with_stream(
    config: &EncfcnCfg,
    stream_prefix: &str,
) -> Result<TensorBag, String> {
    let stream = |name: &str| format!("{stream_prefix}{name}");
    let cfg = *config;
    let levels = cfg.ch_mult.len();
    let block_mid: Vec<usize> = cfg.ch_mult.iter().map(|m| cfg.ch * m).collect();
    let mut block_in = vec![block_mid[0]];
    block_in.extend_from_slice(&block_mid[..levels - 1]);
    let mut bag = TensorBag::new();
    insert_drawn(
        &mut bag,
        "conv_in.weight",
        &stream("conv_in.weight"),
        &[block_in[0], cfg.in_channels, 3, 3, 3],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "conv_in.bias",
        &stream("conv_in.bias"),
        &[block_in[0]],
        SCALE_BIAS,
    )?;
    for level in 0..levels {
        for b in 0..cfg.num_res_blocks {
            let prefix = format!("down.{level}.block.{b}");
            let ci = if b == 0 {
                block_in[level]
            } else {
                block_mid[level]
            };
            let co = block_mid[level];
            for (suffix, width, scale) in [
                ("norm1.weight", ci, SCALE_NORM_WEIGHT),
                ("norm1.bias", ci, SCALE_BIAS),
                ("norm2.weight", co, SCALE_NORM_WEIGHT),
                ("norm2.bias", co, SCALE_BIAS),
            ] {
                insert_drawn(
                    &mut bag,
                    &format!("{prefix}.{suffix}"),
                    &stream(&format!("{prefix}.{suffix}")),
                    &[width],
                    scale,
                )?;
            }
            insert_drawn(
                &mut bag,
                &format!("{prefix}.conv1.weight"),
                &stream(&format!("{prefix}.conv1.weight")),
                &[co, ci, 3, 3, 3],
                SCALE_PLAIN,
            )?;
            insert_drawn(
                &mut bag,
                &format!("{prefix}.conv1.bias"),
                &stream(&format!("{prefix}.conv1.bias")),
                &[co],
                SCALE_BIAS,
            )?;
            insert_drawn(
                &mut bag,
                &format!("{prefix}.conv2.weight"),
                &stream(&format!("{prefix}.conv2.weight")),
                &[co, co, 3, 3, 3],
                SCALE_PLAIN,
            )?;
            insert_drawn(
                &mut bag,
                &format!("{prefix}.conv2.bias"),
                &stream(&format!("{prefix}.conv2.bias")),
                &[co],
                SCALE_BIAS,
            )?;
            if ci != co {
                insert_drawn(
                    &mut bag,
                    &format!("{prefix}.nin_shortcut.weight"),
                    &stream(&format!("{prefix}.nin_shortcut.weight")),
                    &[co, ci, 1, 1, 1],
                    SCALE_PLAIN,
                )?;
                insert_drawn(
                    &mut bag,
                    &format!("{prefix}.nin_shortcut.bias"),
                    &stream(&format!("{prefix}.nin_shortcut.bias")),
                    &[co],
                    SCALE_BIAS,
                )?;
            }
        }
        if cfg.space_down[level] * cfg.time_down[level] > 1 {
            let prefix = format!("down.{level}.downsample");
            insert_drawn(
                &mut bag,
                &format!("{prefix}.conv.weight"),
                &stream(&format!("{prefix}.conv.weight")),
                &[block_mid[level], block_mid[level], 3, 3, 3],
                SCALE_PLAIN,
            )?;
            insert_drawn(
                &mut bag,
                &format!("{prefix}.conv.bias"),
                &stream(&format!("{prefix}.conv.bias")),
                &[block_mid[level]],
                SCALE_BIAS,
            )?;
        }
    }
    let last = block_mid[levels - 1];
    insert_drawn(
        &mut bag,
        "norm_out.weight",
        &stream("norm_out.weight"),
        &[last],
        SCALE_NORM_WEIGHT,
    )?;
    insert_drawn(
        &mut bag,
        "norm_out.bias",
        &stream("norm_out.bias"),
        &[last],
        SCALE_BIAS,
    )?;
    insert_drawn(
        &mut bag,
        "conv_out.weight",
        &stream("conv_out.weight"),
        &[cfg.z_channels, last, 3, 3, 3],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "conv_out.bias",
        &stream("conv_out.bias"),
        &[cfg.z_channels],
        SCALE_BIAS,
    )?;
    Ok(bag)
}

/// The ENCODE HEAD's weight bag (P4.3-f): the [`ENCHEAD`] level loop drawn from
/// the `enchead.*` streams, plus the encoder-side `quant_conv`.
///
/// Mirrors `h3_ref_vae.py::enchead_weight_specs`: `encfcn_weight_specs` verbatim
/// plus `quant_conv.weight`/`quant_conv.bias`, whose width is `2 * z_channels`
/// (`klvae.py:1175`; the manifest's `[48,48,1,1,1]` + `[48]`,
/// `vae/manifest.rs:583-584`). Keeping `quant_conv` out of
/// [`encfcn_bag_for`] is deliberate: that bag is the level loop's, and the
/// `l2.video_vae.encoder_fcn3d` gate pins a graph that never reads it.
pub fn enchead_bag() -> Result<TensorBag, String> {
    enchead_bag_for(&ENCHEAD)
}

/// The [`enchead_bag`] for an arbitrary config.
pub fn enchead_bag_for(config: &EncfcnCfg) -> Result<TensorBag, String> {
    let cfg = *config;
    let two_z = cfg.z_channels;
    let mut bag = encfcn_bag_with_stream(config, "enchead.")?;
    insert_drawn(
        &mut bag,
        "quant_conv.weight",
        "enchead.quant_conv.weight",
        &[two_z, two_z, 1, 1, 1],
        SCALE_PLAIN,
    )?;
    insert_drawn(
        &mut bag,
        "quant_conv.bias",
        "enchead.quant_conv.bias",
        &[two_z],
        SCALE_BIAS,
    )?;
    Ok(bag)
}

// ---------------------------------------------------------------------------
// Video VAE decoder blocks
// ---------------------------------------------------------------------------

/// One decoder block's weights (`h3_ref_vae.py:479-519 (encfcn_weight_specs)`).
///
/// `prefix` is the weight-bag key prefix and `stream_prefix` the H3Rand stream
/// prefix; the twin keeps them as two namespaces on purpose -- the standalone
/// block uses `videovae.` for both, while decoder layer N uses
/// `transformer_blocks.N` for the key and
/// `videovae.dec.transformer_blocks.N.` for the stream.
pub fn video_vae_block_bag(
    prefix: &str,
    stream_prefix: &str,
    cfg: &VideoVaeBlockCfg,
) -> Result<TensorBag, String> {
    let mut bag = TensorBag::new();
    video_vae_block_into(&mut Sink::Bag(&mut bag), prefix, stream_prefix, cfg)?;
    Ok(bag)
}

/// The one enumeration of a decoder block's tensors (P4.3-d).
///
/// [`video_vae_block_bag`] wraps it with [`Sink::Bag`], so the bag bytes and the
/// shape list cannot drift: there is exactly one table.
fn video_vae_block_into(
    sink: &mut Sink<'_>,
    prefix: &str,
    stream_prefix: &str,
    cfg: &VideoVaeBlockCfg,
) -> Result<(), String> {
    let inner = cfg.heads * cfg.dim_head;
    for (suffix, shape, scale) in [
        ("norm1.weight", vec![cfg.dim], SCALE_NORM_WEIGHT),
        ("norm2.weight", vec![cfg.dim], SCALE_NORM_WEIGHT),
        ("scale1", vec![cfg.dim], (0.3, 0.0)),
        ("scale2", vec![cfg.dim], (0.3, 0.0)),
        ("attn.to_qkv.weight", vec![3 * inner, cfg.dim], SCALE_PLAIN),
        ("attn.to_qkv.bias", vec![3 * inner], SCALE_BIAS),
        ("attn.to_out.weight", vec![cfg.dim, inner], SCALE_PLAIN),
        ("attn.to_out.bias", vec![cfg.dim], SCALE_BIAS),
        ("ff.w1.weight", vec![2 * cfg.ff_inner, cfg.dim], SCALE_PLAIN),
        ("ff.w1.bias", vec![2 * cfg.ff_inner], SCALE_BIAS),
        ("ff.w2.weight", vec![cfg.dim, cfg.ff_inner], SCALE_PLAIN),
        ("ff.w2.bias", vec![cfg.dim], SCALE_BIAS),
    ] {
        sink.insert_drawn(
            &format!("{prefix}.{suffix}"),
            &format!("{stream_prefix}{suffix}"),
            &shape,
            scale,
        )?;
    }
    Ok(())
}

/// The whole ViT3D decoder's weights (`h3_ref_vae.py:817-832 (video_vae_decoder_weights)`): seven globals
/// plus one block bag per layer.
pub fn video_vae_decoder_bag() -> Result<TensorBag, String> {
    video_vae_decoder_bag_for(&VIDEO_VAE_DECODER)
}

/// The same bag for an arbitrary config.
///
/// Added by P4.2-c7: the pipeline composes the DiT with this decoder, and the
/// pipeline's latent channel count is the DiT's `latents_dim` (4 here, matching
/// `in_channels`). `video_vae_decoder_bag()` keeps the reduced behaviour.
pub fn video_vae_decoder_bag_for(cfg: &VideoVaeDecoderCfg) -> Result<TensorBag, String> {
    let mut bag = TensorBag::new();
    video_vae_decoder_into(&mut Sink::Bag(&mut bag), cfg)?;
    Ok(bag)
}

/// The SHAPES the graph reads for a decoder config, in bag order (P4.3-d).
///
/// The shipped decoder is ~9.7 GB of H3Rand weights, so building the bag to
/// learn its shapes is not possible in the sandbox; this is the same enumeration
/// with [`Sink::Shapes`], so the list cannot disagree with
/// [`video_vae_decoder_bag_for`].
pub fn video_vae_decoder_shapes(
    cfg: &VideoVaeDecoderCfg,
) -> Result<Vec<(String, Vec<usize>)>, String> {
    let mut shapes = Vec::new();
    video_vae_decoder_into(&mut Sink::Shapes(&mut shapes), cfg)?;
    Ok(shapes)
}

/// A decoder reference bag holding only `want` (P4.3-d).
///
/// Used to load the shipped decoder's tensors from a real file one affordable
/// slice at a time; the shapes come from the same enumeration as the full bag.
pub fn video_vae_decoder_subset_bag(
    cfg: &VideoVaeDecoderCfg,
    want: &[String],
) -> Result<TensorBag, String> {
    let mut bag = TensorBag::new();
    video_vae_decoder_into(
        &mut Sink::Subset {
            bag: &mut bag,
            want,
        },
        cfg,
    )?;
    Ok(bag)
}

/// The one enumeration of the whole ViT3D decoder (P4.3-d).
fn video_vae_decoder_into(sink: &mut Sink<'_>, cfg: &VideoVaeDecoderCfg) -> Result<(), String> {
    let patch_dim = cfg.out_channels * cfg.patch_t * cfg.patch * cfg.patch;
    sink.insert_drawn(
        "x_embedder.weight",
        "videovae.dec.x_embedder.weight",
        &[cfg.block.dim, cfg.in_channels],
        SCALE_PLAIN,
    )?;
    sink.insert_drawn(
        "x_embedder.bias",
        "videovae.dec.x_embedder.bias",
        &[cfg.block.dim],
        SCALE_BIAS,
    )?;
    sink.insert_drawn(
        "register_tokens",
        "videovae.dec.register_tokens",
        &[cfg.num_register_tokens, cfg.block.dim],
        SCALE_PLAIN,
    )?;
    sink.insert_drawn(
        "norm_out.weight",
        "videovae.dec.norm_out.weight",
        &[cfg.block.dim],
        SCALE_NORM_WEIGHT,
    )?;
    sink.insert_drawn(
        "norm_out.bias",
        "videovae.dec.norm_out.bias",
        &[cfg.block.dim],
        SCALE_BIAS,
    )?;
    sink.insert_drawn(
        "proj_out.weight",
        "videovae.dec.proj_out.weight",
        &[patch_dim, cfg.block.dim],
        SCALE_PLAIN,
    )?;
    sink.insert_drawn(
        "proj_out.bias",
        "videovae.dec.proj_out.bias",
        &[patch_dim],
        SCALE_BIAS,
    )?;
    for layer in 0..cfg.num_layers {
        let prefix = format!("transformer_blocks.{layer}");
        let stream_prefix = format!("videovae.dec.transformer_blocks.{layer}.");
        video_vae_block_into(sink, &prefix, &stream_prefix, &cfg.block)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Audio: DAC encoder
// ---------------------------------------------------------------------------

/// `encoder_attn_proj_dim` (`h3_ref_audio.py:144-154 (encoder_attn_proj_dim)`): `vae_latent_channels`
/// when it divides `latent_dim`, else the smallest power of two above it.
pub fn encoder_attn_proj_dim(cfg: &AudioEncoderCfg) -> usize {
    if cfg.latent_dim.is_multiple_of(cfg.vae_latent_channels) {
        return cfg.vae_latent_channels;
    }
    let mut pow2 = 1usize;
    while pow2 < cfg.vae_latent_channels {
        pow2 *= 2;
    }
    pow2
}

/// `(full name, out_ch, in_ch, kernel)` for every encoder conv
/// (`h3_ref_audio.py:157-173 (audio_encoder_conv_specs)`).
pub fn audio_encoder_conv_specs(cfg: &AudioEncoderCfg) -> Vec<(String, usize, usize, usize)> {
    let mut specs = vec![(
        "encoder.block.0".to_string(),
        cfg.encoder_dim,
        1usize,
        7usize,
    )];
    let mut channels = cfg.encoder_dim;
    for (i, &rate) in cfg.encoder_rates.iter().enumerate() {
        channels *= 2;
        let half = channels / 2;
        let block = format!("encoder.block.{}", i + 1);
        for u in 0..3 {
            let unit = format!("{block}.block.{u}");
            specs.push((format!("{unit}.block.1"), half, half, 7));
            specs.push((format!("{unit}.block.3"), half, half, 1));
        }
        specs.push((format!("{block}.block.4"), channels, half, 2 * rate));
    }
    let tail = cfg.encoder_rates.len();
    specs.push((
        format!("encoder.block.{}", tail + 2),
        cfg.latent_dim,
        channels,
        3,
    ));
    specs
}

/// The role of one non-conv encoder tensor (`h3_ref_audio.py:176-215 (audio_encoder_tensor_specs)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioParamKind {
    /// Weight-norm magnitude (`original0`).
    Original0,
    /// Weight-norm direction (`original1`).
    Original1,
    /// Snake1d alpha.
    Alpha,
    /// Plain bias.
    Bias,
    /// 1-D norm gain.
    NormWeight,
    /// Plain dense weight.
    Plain,
    /// A bias the loader pins to zero (`zero_k_bias`).
    ZeroKBias,
}

impl AudioParamKind {
    /// The affine store this role uses (`_PARAM_SCALES`).
    pub fn scale(self) -> (f64, f64) {
        match self {
            AudioParamKind::Original0 => SCALE_ORIGINAL0,
            AudioParamKind::Original1 => SCALE_ORIGINAL1,
            AudioParamKind::Alpha => SCALE_ALPHA,
            AudioParamKind::Bias => SCALE_BIAS,
            AudioParamKind::NormWeight => SCALE_NORM_WEIGHT,
            AudioParamKind::Plain => SCALE_PLAIN,
            AudioParamKind::ZeroKBias => SCALE_PLAIN,
        }
    }
}

/// `(full name, count, role)` for every non-conv encoder tensor
/// (`h3_ref_audio.py:176-215 (audio_encoder_tensor_specs)`).
pub fn audio_encoder_tensor_specs(cfg: &AudioEncoderCfg) -> Vec<(String, usize, AudioParamKind)> {
    let in_dim = cfg.latent_dim;
    let out_dim = encoder_attn_proj_dim(cfg);
    let hidden = 2 * out_dim;
    let mut specs = Vec::new();
    let mut channels = cfg.encoder_dim;
    for (i, _rate) in cfg.encoder_rates.iter().enumerate() {
        channels *= 2;
        let half = channels / 2;
        let block = format!("encoder.block.{}", i + 1);
        for u in 0..3 {
            specs.push((
                format!("{block}.block.{u}.block.0.alpha"),
                half,
                AudioParamKind::Alpha,
            ));
            specs.push((
                format!("{block}.block.{u}.block.2.alpha"),
                half,
                AudioParamKind::Alpha,
            ));
        }
        specs.push((
            format!("{block}.block.3.alpha"),
            half,
            AudioParamKind::Alpha,
        ));
    }
    specs.push((
        format!("encoder.block.{}.alpha", cfg.encoder_rates.len() + 1),
        channels,
        AudioParamKind::Alpha,
    ));
    for (name, width) in [
        ("pre_block.norm1", in_dim),
        ("pre_block.norm3", in_dim),
        ("pre_block.norm2", out_dim),
        ("pre_block.mlp.norm", out_dim),
    ] {
        specs.push((format!("{name}.weight"), width, AudioParamKind::NormWeight));
        specs.push((format!("{name}.bias"), width, AudioParamKind::Bias));
    }
    specs.push((
        "pre_block.attn.q_bias".to_string(),
        in_dim,
        AudioParamKind::Bias,
    ));
    specs.push((
        "pre_block.attn.v_bias".to_string(),
        in_dim,
        AudioParamKind::Bias,
    ));
    specs.push((
        "pre_block.attn.zero_k_bias".to_string(),
        in_dim,
        AudioParamKind::ZeroKBias,
    ));
    specs.push((
        "pre_block.attn.qkv.weight".to_string(),
        3 * in_dim * in_dim,
        AudioParamKind::Plain,
    ));
    specs.push((
        "pre_block.attn.proj.weight".to_string(),
        out_dim * out_dim,
        AudioParamKind::Plain,
    ));
    specs.push((
        "pre_block.attn.proj.bias".to_string(),
        out_dim,
        AudioParamKind::Bias,
    ));
    specs.push((
        "pre_block.proj.weight".to_string(),
        out_dim * in_dim,
        AudioParamKind::Plain,
    ));
    specs.push((
        "pre_block.proj.bias".to_string(),
        out_dim,
        AudioParamKind::Bias,
    ));
    specs.push((
        "pre_block.mlp.w0.weight".to_string(),
        hidden * out_dim,
        AudioParamKind::Plain,
    ));
    specs.push((
        "pre_block.mlp.w0.bias".to_string(),
        hidden,
        AudioParamKind::Bias,
    ));
    specs.push((
        "pre_block.mlp.w1.weight".to_string(),
        hidden * out_dim,
        AudioParamKind::Plain,
    ));
    specs.push((
        "pre_block.mlp.w1.bias".to_string(),
        hidden,
        AudioParamKind::Bias,
    ));
    specs.push((
        "pre_block.mlp.w2.weight".to_string(),
        out_dim * hidden,
        AudioParamKind::Plain,
    ));
    specs.push((
        "pre_block.mlp.w2.bias".to_string(),
        out_dim,
        AudioParamKind::Bias,
    ));
    specs.push((
        "mean_proj.weight".to_string(),
        cfg.vae_latent_channels * out_dim,
        AudioParamKind::Plain,
    ));
    specs.push((
        "mean_proj.bias".to_string(),
        cfg.vae_latent_channels,
        AudioParamKind::Bias,
    ));
    specs
}

/// `_bag_key` (`h3_ref_audio.py:218-220 (_bag_key)`): the loader strips `encoder.`, the
/// H3Rand stream keeps the full name.
pub fn audio_encoder_bag_key(full: &str) -> &str {
    full.strip_prefix("encoder.").unwrap_or(full)
}

/// The dense encoder weights whose flat stream is reshaped
/// (`_reshape_encoder_dense`, `h3_ref_audio.py:255-270 (_reshape_encoder_dense)`).
fn audio_encoder_dense_shape(key: &str, cfg: &AudioEncoderCfg) -> Option<Vec<usize>> {
    let in_dim = cfg.latent_dim;
    let out_dim = encoder_attn_proj_dim(cfg);
    let hidden = 2 * out_dim;
    let shape = match key {
        "pre_block.attn.qkv.weight" => vec![3 * in_dim, in_dim],
        "pre_block.attn.proj.weight" => vec![out_dim, out_dim],
        "pre_block.proj.weight" => vec![out_dim, in_dim],
        "pre_block.mlp.w0.weight" => vec![hidden, out_dim],
        "pre_block.mlp.w1.weight" => vec![hidden, out_dim],
        "pre_block.mlp.w2.weight" => vec![out_dim, hidden],
        "mean_proj.weight" => vec![cfg.vae_latent_channels, out_dim],
        _ => return None,
    };
    Some(shape)
}

/// The DAC encoder's weight bag (`h3_ref_audio.py:223-252 (audio_encoder_weights)`), with every
/// weight-normalized conv MATERIALIZED on the way in, exactly as the twin does.
pub fn audio_encoder_bag() -> Result<TensorBag, String> {
    audio_encoder_bag_with(crate::vae::vocoder::WeightNormOptions::default())
}

/// [`audio_encoder_bag`] with the weight-norm fold's counterfactual spelled out.
///
/// Slice P3.3-m's `vocoder-weightnorm-global-norm` mutation threads
/// [`crate::vae::vocoder::WeightNormOptions::global_norm`] through here; at the
/// default options the bag is byte-identical to what P3.3-b verified against the
/// twin.
pub fn audio_encoder_bag_with(
    weight_norm: crate::vae::vocoder::WeightNormOptions,
) -> Result<TensorBag, String> {
    audio_encoder_bag_impl(&AUDIO_ENCODER, weight_norm)
}

/// [`audio_encoder_bag`] for a caller-supplied encoder config.
///
/// P4.2-c10: the composed reduced pipeline's audio encoder must emit the DiT's
/// `audio_latents_dim` channels, which is not the standalone gate's 4 -- the
/// same "widen the builder rather than bend a fixture" move P4.2-c7 made for the
/// video side. Nothing below the config changed, so the bag at [`AUDIO_ENCODER`]
/// is byte-identical to what [`audio_encoder_bag`] returns.
pub fn audio_encoder_bag_for(cfg: &AudioEncoderCfg) -> Result<TensorBag, String> {
    audio_encoder_bag_impl(cfg, crate::vae::vocoder::WeightNormOptions::default())
}

fn audio_encoder_bag_impl(
    cfg: &AudioEncoderCfg,
    weight_norm: crate::vae::vocoder::WeightNormOptions,
) -> Result<TensorBag, String> {
    let cfg = *cfg;
    let mut bag = TensorBag::new();
    for (full, out_ch, in_ch, kernel) in audio_encoder_conv_specs(&cfg) {
        let g = draw(
            &format!("{full}.parametrizations.weight.original0"),
            out_ch,
            AudioParamKind::Original0.scale(),
        );
        let v = draw(
            &format!("{full}.parametrizations.weight.original1"),
            out_ch * in_ch * kernel,
            AudioParamKind::Original1.scale(),
        );
        let weight =
            crate::vae::vocoder::materialize_weight_norm_with(&g, &v, out_ch, weight_norm)?;
        let key = audio_encoder_bag_key(&full);
        bag.insert(&format!("{key}.weight"), &[out_ch, in_ch, kernel], weight)?;
        bag.insert(
            &format!("{key}.bias"),
            &[out_ch],
            draw(
                &format!("{full}.bias"),
                out_ch,
                AudioParamKind::Bias.scale(),
            ),
        )?;
    }
    for (full, count, kind) in audio_encoder_tensor_specs(&cfg) {
        let key = audio_encoder_bag_key(&full).to_string();
        let data = if kind == AudioParamKind::ZeroKBias {
            vec![0.0f32; count]
        } else {
            let (scale, offset) = kind.scale();
            draw(&full, count, (scale, offset))
        };
        let shape = audio_encoder_dense_shape(&key, &cfg).unwrap_or_else(|| vec![count]);
        bag.insert(&key, &shape, data)?;
    }
    Ok(bag)
}

// ---------------------------------------------------------------------------
// Audio: BigVGAN decoder
// ---------------------------------------------------------------------------

/// `put_conv` (`h3_ref_audio.py:665-671 (conv_transpose1d)`): a weight-normalized conv, with the
/// bias omitted entirely when `use_bias` is false (the twin stores `None`).
fn put_conv(
    bag: &mut TensorBag,
    prefix: &str,
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    use_bias: bool,
) -> Result<(), String> {
    let g = draw(
        &format!("{prefix}.parametrizations.weight.original0"),
        out_ch,
        SCALE_ORIGINAL0,
    );
    let v = draw(
        &format!("{prefix}.parametrizations.weight.original1"),
        out_ch * in_ch * kernel,
        SCALE_ORIGINAL1,
    );
    let weight = materialize_weight_norm(&g, &v, out_ch)?;
    bag.insert(
        &format!("{prefix}.weight"),
        &[out_ch, in_ch, kernel],
        weight,
    )?;
    if use_bias {
        bag.insert(
            &format!("{prefix}.bias"),
            &[out_ch],
            draw(&format!("{prefix}.bias"), out_ch, SCALE_BIAS),
        )?;
    }
    Ok(())
}

/// `put_conv_transpose` (`h3_ref_audio.py:673-679 (conv_transpose1d)`): dim 0 of the weight-norm
/// fold is the INPUT channel, and the stored layout is `[in, out, kernel]`.
fn put_conv_transpose(
    bag: &mut TensorBag,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
) -> Result<(), String> {
    let g = draw(
        &format!("{prefix}.parametrizations.weight.original0"),
        in_ch,
        SCALE_ORIGINAL0,
    );
    let v = draw(
        &format!("{prefix}.parametrizations.weight.original1"),
        in_ch * out_ch * kernel,
        SCALE_ORIGINAL1,
    );
    let weight = materialize_weight_norm(&g, &v, in_ch)?;
    bag.insert(
        &format!("{prefix}.weight"),
        &[in_ch, out_ch, kernel],
        weight,
    )?;
    bag.insert(
        &format!("{prefix}.bias"),
        &[out_ch],
        draw(&format!("{prefix}.bias"), out_ch, SCALE_BIAS),
    )?;
    Ok(())
}

/// `put_act` (`h3_ref_audio.py:681-684 (conv_transpose1d)`): SnakeBeta alpha and beta, centred on 0
/// because the decoder is log-scaled.
fn put_act(bag: &mut TensorBag, prefix: &str, channels: usize) -> Result<(), String> {
    bag.insert(
        &format!("{prefix}.act.alpha"),
        &[channels],
        draw(&format!("{prefix}.act.alpha"), channels, SCALE_DECODER_ACT),
    )?;
    bag.insert(
        &format!("{prefix}.act.beta"),
        &[channels],
        draw(&format!("{prefix}.act.beta"), channels, SCALE_DECODER_ACT),
    )?;
    Ok(())
}

/// The BigVGAN decoder's weight bag (`h3_ref_audio.py:730-785 (audio_decoder_weights)`).
///
/// `_up_filter` is deliberately absent: it is a derived kaiser-sinc filter, not
/// an H3Rand draw, and it belongs to slice P3.3-l.
pub fn audio_decoder_bag() -> Result<TensorBag, String> {
    audio_decoder_bag_for(&AUDIO_DECODER)
}

/// The same bag for an arbitrary config (P4.2-c7: the pipeline's DiT produces
/// `audio_latents_dim` channels, which must be this cfg's `num_mels` when the bag
/// has no `dec_in_proj`).
pub fn audio_decoder_bag_for(cfg: &AudioDecoderCfg) -> Result<TensorBag, String> {
    let mut bag = TensorBag::new();
    // The checkpoint's `dec_in_proj` (`[num_mels, latent_channels, 1]` + `[num_mels]`
    // bias) maps the audio LATENT onto the width `conv_pre` consumes. The shipped
    // geometry needs it (32 -> 2048); the reduced gate geometry states
    // `latent_channels == num_mels` and therefore emits no projection at all, so its
    // bag -- and every judged slice's bytes -- is unchanged.
    if cfg.latent_channels != cfg.num_mels {
        put_conv(
            &mut bag,
            "dec_in_proj",
            cfg.num_mels,
            cfg.latent_channels,
            1,
            true,
        )?;
    }
    put_conv(
        &mut bag,
        "conv_pre",
        cfg.upsample_initial_channel,
        cfg.num_mels,
        7,
        true,
    )?;
    let mut channels = cfg.upsample_initial_channel;
    for (i, &rate) in cfg.upsample_rates.iter().enumerate() {
        let _ = rate;
        let out_channels = cfg.upsample_initial_channel / (1 << (i + 1));
        put_conv_transpose(
            &mut bag,
            &format!("ups.{i}.0"),
            channels,
            out_channels,
            cfg.upsample_kernel_sizes[i],
        )?;
        channels = out_channels;
        for (j, &kernel) in cfg.resblock_kernel_sizes.iter().enumerate() {
            let block = format!("resblocks.{}", i * cfg.resblock_kernel_sizes.len() + j);
            for d in 0..cfg.resblock_dilation_sizes[j].len() {
                put_conv(
                    &mut bag,
                    &format!("{block}.convs1.{d}"),
                    channels,
                    channels,
                    kernel,
                    true,
                )?;
                put_conv(
                    &mut bag,
                    &format!("{block}.convs2.{d}"),
                    channels,
                    channels,
                    kernel,
                    true,
                )?;
                put_act(
                    &mut bag,
                    &format!("{block}.activations.{}", 2 * d),
                    channels,
                )?;
                put_act(
                    &mut bag,
                    &format!("{block}.activations.{}", 2 * d + 1),
                    channels,
                )?;
            }
        }
    }
    put_act(&mut bag, "activation_post", channels)?;
    put_conv(&mut bag, "conv_post", 1, channels, 7, cfg.use_bias_at_final)?;
    Ok(bag)
}

/// Every bag this slice owns, in a fixed order, as `(name, bag)`.
///
/// The emitter walks this list; keeping it here means the bag set cannot drift
/// between the emitter, the unit tests and the gate.
pub fn all_bags() -> Result<Vec<(&'static str, TensorBag)>, String> {
    Ok(vec![
        ("resnet3d", resnet3d_bag()?),
        ("down3d", downsample3d_bag()?),
        ("encfcn", encfcn_bag()?),
        (
            "videovae",
            video_vae_block_bag("block", "videovae.", &VIDEO_VAE_BLOCK)?,
        ),
        ("videovae.dec", video_vae_decoder_bag()?),
        ("audio_encoder", audio_encoder_bag()?),
        ("audio_decoder", audio_decoder_bag()?),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(value: f32) -> u32 {
        value.to_bits()
    }

    #[test]
    fn resnet3d_bag_matches_the_twin_bit_for_bit() {
        let bag = resnet3d_bag().unwrap();
        assert_eq!(bag.len(), 10);
        assert_eq!(bag.total_elems(), 168_320);
        assert_eq!(bag.get("conv1.weight").unwrap().shape(), &[64, 32, 3, 3, 3]);
        assert_eq!(bag.get("conv2.weight").unwrap().shape(), &[64, 64, 3, 3, 3]);
        assert_eq!(
            bag.get("nin_shortcut.weight").unwrap().shape(),
            &[64, 32, 1, 1, 1]
        );
        assert_eq!(bag.get("conv1.bias").unwrap().shape(), &[64]);
        // First four `resnet3d.norm1.weight` values, read off the twin
        // (`norm1.weight` is `h3_rand("resnet3d.norm1.weight", 32) * 0.1 + 1.0`).
        let got: Vec<u32> = bag.get("norm1.weight").unwrap().data()[..4]
            .iter()
            .map(|v| bits(*v))
            .collect();
        assert_eq!(
            got,
            vec![0x3F7D_0E24, 0x3F7D_54D2, 0x3F8B_CB45, 0x3F89_63A6]
        );
    }

    #[test]
    fn downsample3d_bag_matches_the_twin_bit_for_bit() {
        let bag = downsample3d_bag().unwrap();
        assert_eq!(bag.keys(), vec!["conv.bias", "conv.weight"]);
        assert_eq!(bag.get("conv.weight").unwrap().shape(), &[32, 32, 3, 3, 3]);
        assert_eq!(bits(bag.get("conv.weight").unwrap().data()[0]), 0xBD98_2DFE);
        assert_eq!(bits(bag.get("conv.bias").unwrap().data()[0]), 0x3C97_F208);
    }

    #[test]
    fn encfcn_bag_follows_the_two_structural_rules() {
        let bag = encfcn_bag().unwrap();
        assert_eq!(bag.len(), 26);
        assert_eq!(
            bag.get("conv_in.weight").unwrap().shape(),
            &[32, 3, 3, 3, 3]
        );
        assert_eq!(bag.get("conv_in.bias").unwrap().shape(), &[32]);
        // level 0: 32 -> 32 (no nin_shortcut), level 1: 32 -> 64 (nin_shortcut),
        // and only level 0 downsamples.
        assert!(!bag.contains("down.0.block.0.nin_shortcut.weight"));
        assert!(bag.contains("down.1.block.0.nin_shortcut.weight"));
        assert_eq!(
            bag.get("down.1.block.0.nin_shortcut.weight")
                .unwrap()
                .shape(),
            &[64, 32, 1, 1, 1]
        );
        assert!(bag.contains("down.0.downsample.conv.weight"));
        assert!(!bag.contains("down.1.downsample.conv.weight"));
        assert_eq!(
            bag.get("conv_out.weight").unwrap().shape(),
            &[4, 64, 3, 3, 3]
        );
        assert_eq!(
            bits(bag.get("conv_in.weight").unwrap().data()[0]),
            0x3D71_5DF2
        );
        assert_eq!(
            bits(bag.get("conv_in.weight").unwrap().data()[1]),
            0x3D90_D3AC
        );
    }

    /// P4.3-f: the head's bag is the level-loop bag plus exactly one extra pair
    /// (`quant_conv`), drawn from its own `enchead.` streams -- so the two bags
    /// cannot be confused, and the level-loop gate stays without `quant_conv`.
    #[test]
    fn enchead_bag_carries_quant_conv_but_the_level_bag_does_not() {
        let level = encfcn_bag().unwrap();
        assert!(!level.contains("quant_conv.weight"));
        assert!(!level.contains("quant_conv.bias"));

        let head = enchead_bag().unwrap();
        assert_eq!(head.len(), level.len() + 2);
        assert_eq!(
            head.get("quant_conv.weight").unwrap().shape(),
            &[8, 8, 1, 1, 1]
        );
        assert_eq!(head.get("quant_conv.bias").unwrap().shape(), &[8]);
        assert_eq!(
            head.get("conv_out.weight").unwrap().shape(),
            &[8, 64, 3, 3, 3]
        );
        // Same key, different stream: the head draws `enchead.conv_out.weight`, so
        // its bytes must differ from the level-loop bag's `encfcn.conv_out.weight`.
        assert_ne!(
            head.get("conv_out.bias").unwrap().data(),
            level.get("conv_out.bias").unwrap().data()
        );
        // A bag without `quant_conv` is upstream's own optional branch
        // (`minimax_h3_vae_loader.cpp:324`), and it also has to be drawable from
        // the head's streams.
        let bare = encfcn_bag_with_stream(&ENCHEAD, "enchead.").unwrap();
        assert_eq!(bare.len(), level.len());
        assert!(!bare.contains("quant_conv.weight"));
        assert_eq!(
            bare.get("conv_out.weight").unwrap().data(),
            head.get("conv_out.weight").unwrap().data()
        );
    }

    #[test]
    fn block_bag_matches_the_twin_and_separates_the_two_namespaces() {
        let bag = video_vae_block_bag("block", "videovae.", &VIDEO_VAE_BLOCK).unwrap();
        assert_eq!(bag.len(), 12);
        assert_eq!(
            bag.get("block.attn.to_qkv.weight").unwrap().shape(),
            &[48, 16]
        );
        assert_eq!(
            bag.get("block.attn.to_out.weight").unwrap().shape(),
            &[16, 16]
        );
        assert_eq!(bag.get("block.ff.w1.weight").unwrap().shape(), &[128, 16]);
        assert_eq!(bag.get("block.ff.w2.weight").unwrap().shape(), &[16, 64]);
        assert_eq!(bag.get("block.scale1").unwrap().shape(), &[16]);
        assert_eq!(
            bits(bag.get("block.attn.to_qkv.weight").unwrap().data()[0]),
            0xBD9B_6E43
        );
        assert_eq!(
            bits(bag.get("block.attn.to_qkv.weight").unwrap().data()[1]),
            0x3D08_51FE
        );

        // Same suffix, different stream prefix -> different bytes (the twin's
        // `rand_prefix` argument). If it did not, layer N would reuse layer 0's
        // weights and the decoder would still "run", which is the silent defect
        // this assertion exists to prevent.
        let layer0 = video_vae_block_bag(
            "transformer_blocks.0",
            "videovae.dec.transformer_blocks.0.",
            &VIDEO_VAE_BLOCK,
        )
        .unwrap();
        assert_ne!(
            layer0
                .get("transformer_blocks.0.norm1.weight")
                .unwrap()
                .data(),
            bag.get("block.norm1.weight").unwrap().data()
        );
        assert_eq!(
            bits(
                layer0
                    .get("transformer_blocks.0.attn.to_qkv.weight")
                    .unwrap()
                    .data()[0]
            ),
            0x3B6E_7190
        );
    }

    #[test]
    fn decoder_bag_is_seven_globals_plus_one_block_bag_per_layer() {
        let bag = video_vae_decoder_bag().unwrap();
        assert_eq!(bag.len(), 7 + VIDEO_VAE_DECODER.num_layers * 12);
        assert_eq!(bag.get("x_embedder.weight").unwrap().shape(), &[16, 4]);
        assert_eq!(bag.get("register_tokens").unwrap().shape(), &[4, 16]);
        assert_eq!(bag.get("proj_out.weight").unwrap().shape(), &[12, 16]);
        assert_eq!(
            bag.get("transformer_blocks.0.attn.to_qkv.weight")
                .unwrap()
                .shape(),
            &[48, 16]
        );
        assert_eq!(
            bag.get("transformer_blocks.1.attn.to_qkv.weight")
                .unwrap()
                .shape(),
            &[48, 16]
        );
        assert_eq!(
            bits(bag.get("x_embedder.weight").unwrap().data()[0]),
            0x3C01_B58C
        );
        assert_eq!(
            bits(bag.get("x_embedder.weight").unwrap().data()[1]),
            0xBC97_ED83
        );
        assert_eq!(
            bits(
                bag.get("transformer_blocks.0.attn.to_qkv.weight")
                    .unwrap()
                    .data()[0]
            ),
            0x3B6E_7190
        );
    }

    #[test]
    fn audio_encoder_bag_has_the_twin_key_count_and_strips_the_encoder_prefix() {
        let bag = audio_encoder_bag().unwrap();
        assert_eq!(bag.len(), 71);
        assert!(bag.contains("block.0.weight"));
        assert!(!bag.contains("encoder.block.0.weight"));
        assert_eq!(bag.get("block.0.weight").unwrap().shape(), &[8, 1, 7]);
        assert_eq!(bag.get("block.0.bias").unwrap().shape(), &[8]);
        assert_eq!(
            bag.get("pre_block.attn.qkv.weight").unwrap().shape(),
            &[48, 16]
        );
        assert_eq!(bag.get("mean_proj.weight").unwrap().shape(), &[4, 4]);
        assert_eq!(
            bag.get("pre_block.attn.zero_k_bias").unwrap().data(),
            &[0.0f32; 16]
        );
        assert_eq!(
            bits(bag.get("block.0.weight").unwrap().data()[0]),
            0xBD7E_9782
        );
        assert_eq!(
            bits(bag.get("pre_block.attn.qkv.weight").unwrap().data()[0]),
            0x3D82_8C29
        );
    }

    #[test]
    fn audio_decoder_bag_omits_the_up_filter_and_the_absent_final_bias() {
        let bag = audio_decoder_bag().unwrap();
        assert_eq!(bag.len(), 153);
        assert!(!bag.contains("_up_filter"));
        assert!(!bag.contains("conv_post.bias"));
        assert_eq!(bag.get("conv_pre.weight").unwrap().shape(), &[16, 16, 7]);
        assert_eq!(bag.get("conv_post.weight").unwrap().shape(), &[1, 4, 7]);
        // Transposed convs fold dim 0 = INPUT channels, so the stored layout is
        // [in, out, kernel].
        assert_eq!(bag.get("ups.0.0.weight").unwrap().shape(), &[16, 8, 4]);
        assert_eq!(bag.get("ups.1.0.weight").unwrap().shape(), &[8, 4, 4]);
        assert_eq!(
            bag.get("resblocks.0.convs1.0.weight").unwrap().shape(),
            &[8, 8, 3]
        );
        assert_eq!(bag.get("activation_post.act.alpha").unwrap().shape(), &[4]);
        assert_eq!(
            bits(bag.get("conv_pre.weight").unwrap().data()[0]),
            0x3CB7_BB66
        );
        assert_eq!(
            bits(bag.get("conv_pre.weight").unwrap().data()[1]),
            0x3CB3_BC5E
        );
    }

    #[test]
    fn every_bag_is_valid_f32_and_holds_no_bf16_exact_copy() {
        for (name, bag) in all_bags().unwrap() {
            bag.validate().unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!bag.is_empty(), "{name} is empty");
            assert!(
                bag.tensors_changed_by_bf16_roundtrip() > 0,
                "{name}: every tensor survives a bf16 round-trip unchanged, so the bag \
                 cannot be shown to be f32 rather than bf16"
            );
            for key in bag.keys() {
                let tensor = bag.get(key).unwrap();
                assert_eq!(tensor.len(), numel(tensor.shape()).unwrap());
                assert_eq!(tensor.strides().len(), tensor.shape().len());
            }
        }
    }

    #[test]
    fn materialize_weight_norm_matches_the_twin_recipe() {
        // A 2x2 direction with known norms: ||[3,4]|| = 5 and ||[0,0]|| = 0.
        let g = [10.0f32, 7.0];
        let v = [3.0f32, 4.0, 0.0, 0.0];
        let folded = materialize_weight_norm(&g, &v, 2).unwrap();
        assert_eq!(folded, vec![6.0, 8.0, 0.0, 0.0]);
        // The zero slice is pinned to 0 rather than NaN, matching the twin's
        // `np.where(norms > 0, ...)` guard.
        assert!(folded[2].is_finite() && folded[3].is_finite());
        assert!(materialize_weight_norm(&g, &[1.0, 2.0, 3.0], 2).is_err());
        assert!(materialize_weight_norm(&[1.0], &[1.0, 2.0], 2).is_err());
        assert!(materialize_weight_norm(&[1.0], &[1.0, 2.0], 0).is_err());
    }

    #[test]
    fn encoder_attn_proj_dim_follows_the_twin_rule() {
        // `latent_dim % vae_latent_channels == 0` -> the channel count itself.
        assert_eq!(encoder_attn_proj_dim(&AUDIO_ENCODER), 4);
        let divisor = AudioEncoderCfg {
            latent_dim: 15,
            vae_latent_channels: 3,
            ..AUDIO_ENCODER
        };
        assert_eq!(encoder_attn_proj_dim(&divisor), 3);
        // Otherwise the smallest power of two >= the channel count.
        let pow2 = AudioEncoderCfg {
            latent_dim: 15,
            vae_latent_channels: 4,
            ..AUDIO_ENCODER
        };
        assert_eq!(encoder_attn_proj_dim(&pow2), 4);
        let rounded_up = AudioEncoderCfg {
            latent_dim: 15,
            vae_latent_channels: 6,
            ..AUDIO_ENCODER
        };
        assert_eq!(encoder_attn_proj_dim(&rounded_up), 8);
    }
}
