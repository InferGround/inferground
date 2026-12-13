//! MiniMax-H3 forward engine (crate `mxh3-engine`).
//!
//! # Scope of this skeleton
//!
//! Slice P3.2-b of the H3 Phase 3 construction plan creates the crate so the
//! later implementation slices have somewhere to live, and ports the line's
//! deterministic input generator ([`h3rand`]) so a Rust emitter can replay the
//! same inputs the Python oracle pins in its cases.
//!
//! Slice P3.2-c adds the fp64 position-grid primitives ([`pack::grid`]) and the
//! dependency-free [`npy`] writer the candidate emitter uses. Slices P3.2-k and
//! P3.2-n add the DiT weight/tensor contract, the load-time folds and the AdaLN
//! timestep embedding ([`dit`]); slices P3.2-l .. P3.2-s add the rest of the DiT
//! graph (RoPE, norms, refiner, attention, block, final layer, dtype policy).
//! Slice P3.3-a opens the video VAE tree with its tile planner ([`vae::tiling`]).
//! The remaining VAE/audio graph and the scheduler are later slices
//! (P3.3-b .. P3.3-s) and are deliberately absent here.
//!
//! Slice P4.1 (Phase 4) lands the generation-line seam ([`seam`]):
//! `generate(Request) -> Artifacts`, the request/product types and their
//! validation. The graph behind the entry point is P4.2, so [`seam::generate`]
//! refuses with a named `NotWired` stage rather than fabricating an artifact.
//!
//! Slice P4.2-a adds the dependency-free `safetensors` reader ([`safetensors`])
//! that the VAE weights are loaded through (C1: read the checkpoint directly, no
//! conversion step).
//!
//! Slice P4.2-c7 adds the composed pipeline ([`pipeline`]) and installs it behind
//! [`seam::generate`]: tokenizer -> text encoder -> conditioning pack -> DiT
//! denoise -> video VAE decode -> audio VAE decode -> `Artifacts`. The seam's
//! named refusal stays reachable when no pipeline is installed.
//!
//! # Why the crate is standalone
//!
//! `models/mxh3/b200x8` is its own cargo sub-workspace, mirroring the sibling model
//! sub-workspaces: the H3 kernel crate will eventually drive
//! nvcc from `build.rs`, which must not be folded into the host workspace. The
//! root `Cargo.toml` excludes this directory once the host model axis registers
//! `model-mxh3`; no `mxh3` symbol is reachable from `crates/**` yet, by design.

pub mod dit;
pub mod encoder;
pub mod h3rand;
pub mod io;
pub mod npy;
pub mod pack;
pub mod parallel;
pub mod plan;
pub mod safetensors;
pub mod safetensors_sharded;
pub mod sha256;
pub mod sgl_r1;
pub mod sgl_numa;
pub mod sgl_mrope;
pub mod sgl_reserve;
pub mod sgl_vae_enc;
pub mod sgl_audio_enc;
pub mod sgl_vision;
pub mod sgl_image;
pub mod sgl_resample;
pub mod sgl_par;
#[cfg(feature = "sgl-gate")]
pub mod sgl_loop;
#[cfg(feature = "sgl-gate")]
pub mod seg_dump;
#[cfg(feature = "sgl-gate")]
pub mod sgl_noise;
#[cfg(feature = "sgl-gate")]
pub mod sgl_request;
#[cfg(feature = "sgl-gate")]
pub mod sgl_prep;
#[cfg(feature = "sgl-gate")]
pub mod sgl_refiner;
#[cfg(feature = "sgl-gate")]
pub mod sgl_mx;
#[cfg(feature = "sgl-gate")]
pub mod sgl_fa8;
#[cfg(feature = "sgl-gate")]
pub mod sgl_encoder;
#[cfg(feature = "sgl-gate")]
pub mod sgl_serve;
#[cfg(feature = "sgl-gate")]
pub mod sgl_front;
#[cfg(feature = "sgl-gate")]
pub mod sgl_fl2va;
#[cfg(feature = "sgl-gate")]
pub mod sgl_ref2va;
#[cfg(feature = "sgl-gate")]
pub mod sgl_ref2va_host;
#[cfg(feature = "sgl-gate")]
pub mod sgl_video_share;
pub mod sgl_spawn;
pub mod sgl_prefetch;
pub mod sgl_a2a_plan;
#[cfg(feature = "sgl-gate")]
pub mod sgl_audio_share;
#[cfg(feature = "sgl-gate")]
pub mod sgl_media;
#[cfg(feature = "sgl-gate")]
pub mod sgl_audio;
#[cfg(feature = "sgl-gate")]
pub mod sgl_decode;
#[cfg(feature = "sgl-gate")]
pub mod sgl_vae;
pub mod vae;
pub mod serve;
