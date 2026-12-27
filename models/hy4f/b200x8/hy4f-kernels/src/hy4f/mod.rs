//! GLM-5.3 FP8 block-128 domain.
//!
//! Scope of this module: the *layout contract* of the official FP8 checkpoint
//! plus the two scalar transforms every later wave shares — block
//! dequantization and per-token x 128-column dynamic activation quantization.
//! Deliberately absent: any GEMM, the DSA indexer, KV handling
//! and the MTP artifacts (each in its own module).
//!
//! The contract itself is not invented here; it is measured from the official
//! shard headers and cross-checked against two independent upstream
//! implementations (the FP8 block dequantization of the vLLM and SGLang loaders); the
//! short form:
//!
//!   * weight: `F8_E4M3`, row-major, shape `[out, in]`;
//!   * scale:  `F32`, shape `[ceil(out/128), ceil(in/128)]`, applied per
//!     128x128 tile with the partial edge tile still occupying one slot;
//!   * activation: dynamic, one scale per token per 128 columns.
//!
//! `ceil` is not a detail: `kv_a_proj_with_mqa` is `[576, 6144]` and its scale
//! is `[5, 48]`, so the "obvious" `out / 128` gives 4 and silently misaligns
//! every following block.

pub mod act_quant;
pub mod decode;
pub mod dequant;
/// DFly2 draft glue (two elementwise/assembly kernels and their CPU references).
pub mod dfly_glue;
pub mod elementwise;
pub mod engram;
pub mod finite;
pub mod fp8_layout;
pub mod grouped_gemm;
pub mod ihc3072;
pub mod indexer;
pub mod indexpool;
pub mod moe;
pub mod indexer_k;
pub mod kv_dev;
pub mod lm_head;
pub mod megamoe;
pub mod r5_greedy;
pub mod norm;
pub mod rope;
pub mod sparse;
pub mod swa_ring;
pub mod sym;
pub mod r4_parallel_copy;

pub use fp8_layout::{Fp8ScaleFmt, ACT_QUANT_EPS, FP8_BLOCK, FP8_E4M3_MAX};
pub use rope::{RopeLayout, RopeTable, ROPE_CHUNK, ROPE_DIM, ROPE_THETA};

/// Errors of the FP8 domain.
///
/// The two failure classes are kept apart on purpose: `Unsupported` means "this
/// build/format cannot express the request at all" while `InvalidArgument`
/// means "the caller handed us data that violates the checkpoint contract".
/// Collapsing them hides the difference between a missing feature and a
/// malformed checkpoint, which is exactly the mistake the layout contract was
/// written to prevent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8Error {
    /// Not implemented / not expressible in this configuration.
    Unsupported(&'static str),
    /// Input violates the block-128 layout contract.
    InvalidArgument(&'static str),
    /// A CUDA runtime call failed (only reachable on hardware builds).
    Device(&'static str),
}

impl std::fmt::Display for Fp8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Fp8Error::Unsupported(m) => write!(f, "hy4f fp8 unsupported: {m}"),
            Fp8Error::InvalidArgument(m) => write!(f, "hy4f fp8 invalid argument: {m}"),
            Fp8Error::Device(m) => write!(f, "hy4f fp8 device failure: {m}"),
        }
    }
}

impl std::error::Error for Fp8Error {}

impl From<crate::error::Error> for Fp8Error {
    fn from(e: crate::error::Error) -> Self {
        Fp8Error::Device(e.0)
    }
}

pub type Fp8Result<T = ()> = std::result::Result<T, Fp8Error>;

pub mod r4_group_rows;
pub mod r4_device_record;
