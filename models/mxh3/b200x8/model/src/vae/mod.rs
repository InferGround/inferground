//! P3.3: the MiniMax-H3 video VAE and audio VAE, ported from the vendored
//! upstream sources under `scripts/mxh3/upstream/`.
//!
//! The module tree grows one gated slice at a time (per the H3 P3.3
//! construction plan). As of P3.3-g/h the tile
//! planner, the tensor container, the H3Rand-replayed weight bags, the 3D-CNN
//! encoder primitives (causal Conv3d, `reflect` padding, GroupNorm3d,
//! ResnetBlock3D, Downsample3D, the encoder layer loop), the ViT decoder block's
//! common parts plus its attention, its 3D RoPE and the WHOLE ViT3D decoder graph
//! exist; D5 is closed end to end at the gate geometry. Slice P3.3-l opens the
//! audio (BigVGAN/DAC) tree with its kaiser-sinc anti-aliasing filter
//! ([`vocoder`]); slice P3.3-m adds the shared 1-D primitives (`pad1d`,
//! `conv1d`, `conv_transpose1d`, `materialize_weight_norm`) to that module, and
//! slice P3.3-o adds the DAC encoder graph ([`dac`]). Slice P3.3-p closes the
//! audio tree with the BigVGAN decoder, slice P3.3-q adds the three video-VAE
//! seam steps that live outside the decoder ([`seam`]: `post_quant_conv`, latent
//! de-normalization, pixel de/normalization) and slice P3.3-r adds the composed
//! temporal-chunk x spatial-tile decode ([`vit3d::video_vae_decode_tiled`]).
//!
//! Every slice keeps a 1:1 line correspondence with two independent references:
//! the vendored C++ (`scripts/mxh3/upstream/cpp/`) and the Python twin
//! (`scripts/mxh3/h3_ref_vae.py`, `h3_ref_audio.py`) that produces the frozen
//! oracle goldens.

pub mod cnn;
pub mod dac;
// P6.2 step 4a sub-step 4a-i: the pure (temporal chunk x spatial tile) item planner.
// Ungated on purpose: it is booking-only host code, so a CUDA-free host both builds
// and tests it, and `vit3d` calls its shared `latent_window` helper.
pub mod item_plan;
pub mod load;
pub mod load_fixture;
pub mod loader;
pub mod manifest;
pub mod mapper;
pub mod seam;
pub mod tensors;
pub mod tiling;
pub mod vit3d;
pub mod vocoder;
pub mod weights;
// P6.2 step 3a sub-step 3a-i: the decoder's load-time folded DEVICE weight tables.
// Gated exactly like `dit::weights_device` (see `model/Cargo.toml`'s `cuda-exec`):
// off by default so a CUDA-free host still builds and tests this tree, and with the
// feature on a declarations-only `mxh3-kernels` still compiles it (only the upload
// then refuses, by name).
#[cfg(feature = "cuda-exec")]
pub mod weights_device;
// P6.2 step 3a sub-step 3a-ii: the ViT3D decoder's DEVICE ASSEMBLY. Gated like the table
// above (and like `dit::forward_device`): with the feature off a CUDA-free host still
// builds and tests this tree, and with the feature on a declarations-only `mxh3-kernels`
// still compiles it (only `Ops::open` then refuses, by name).
#[cfg(feature = "cuda-exec")]
pub mod decode_device;
