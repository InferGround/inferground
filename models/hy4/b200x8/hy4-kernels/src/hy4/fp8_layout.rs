//! The block-128 FP8 layout contract (pure host, no CUDA, no dependencies).
//!
//! Everything here is a shape/format predicate. It exists so the loader, the
//! reference dequantizer and the eventual GEMM all agree on the same layout by
//! calling the same functions instead of each re-deriving `ceil` from memory.

use super::{Fp8Error, Fp8Result};

/// Side of a quantization tile, for both weights and activations.
///
/// Fixed by the checkpoint (`weight_block_size = [128, 128]`); it is a constant
/// rather than a parameter because a second value would silently produce a
/// different model.
pub const FP8_BLOCK: u32 = 128;

/// Largest finite magnitude of OCP E4M3 (code `0x7E`). The format has no
/// infinity: values beyond this saturate.
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Floor applied to a group's absolute maximum before it becomes a scale, so an
/// all-zero group cannot divide by zero (upstream: `fmaxf(eps, ...)`, eps = 1e-10).
pub const ACT_QUANT_EPS: f32 = 1e-10;

/// How the per-block scale is stored.
///
/// The official checkpoint stores F32 scales; UE8M0 (power-of-two,
/// exponent-only) is what the Blackwell block-scaled tensor-core paths want, so
/// it is implemented but *off* by default. Which one becomes the baseline is
/// decided when the GEMM backend is fixed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fp8ScaleFmt {
    /// Scale exactly as published in the checkpoint.
    F32,
    /// Scale coerced to the nearest power of two >= the F32 scale.
    Ue8m0,
}

impl Fp8ScaleFmt {
    pub const fn is_ue8m0(self) -> bool {
        matches!(self, Fp8ScaleFmt::Ue8m0)
    }
}

/// `ceil(n / d)` for `d > 0`.
pub const fn ceil_div(n: u32, d: u32) -> u32 {
    n / d + if n.is_multiple_of(d) { 0 } else { 1 }
}

/// Number of scale slots along each dimension: `(ceil(out/128), ceil(in/128))`.
pub const fn scale_shape(out_dim: u32, in_dim: u32) -> (u32, u32) {
    (ceil_div(out_dim, FP8_BLOCK), ceil_div(in_dim, FP8_BLOCK))
}

/// Number of f32 scale elements a `[out, in]` FP8 weight requires.
pub const fn scale_elems(out_dim: u32, in_dim: u32) -> u32 {
    let (r, c) = scale_shape(out_dim, in_dim);
    r * c
}

/// Number of f32 scale elements the dequantized `[out, in]` tensor occupies.
pub const fn dequant_elems(out_dim: u32, in_dim: u32) -> u32 {
    out_dim * in_dim
}

/// Reject anything that is not exactly the checkpoint's `(weight, scale)` pair.
///
/// Note the *direction* of this check: it compares against the contract derived
/// from `FP8_BLOCK`, not against a ratio between the two shapes. Deriving the
/// block size as `in / scale_cols` (which one upstream helper does, safely only
/// because it is applied to `indexer.wk` whose `out` is a multiple of 128) is
/// wrong for `kv_a_proj_with_mqa` and is rejected here.
pub fn validate_block_shapes(
    out_dim: u32,
    in_dim: u32,
    scale_out: u32,
    scale_in: u32,
) -> Fp8Result<()> {
    if out_dim == 0 || in_dim == 0 {
        return Err(Fp8Error::InvalidArgument("empty weight shape"));
    }
    let (want_out, want_in) = scale_shape(out_dim, in_dim);
    if scale_out != want_out || scale_in != want_in {
        return Err(Fp8Error::InvalidArgument(
            "scale shape is not (ceil(out/128), ceil(in/128))",
        ));
    }
    Ok(())
}

/// Number of 128-wide activation column groups in a row, with the divisibility
/// the upstream kernels assert (`x.shape[-1] % group_size == 0`).
///
/// Activation rows have no partial trailing group: every activation input width
/// in this model (6144, 12288, 16384, 2048) is a multiple of 128. A width that
/// is not is refused rather than padded, because padding a hidden state is not
/// something the reference does either.
pub fn act_groups(cols: u32) -> Fp8Result<u32> {
    if cols == 0 || !cols.is_multiple_of(FP8_BLOCK) {
        return Err(Fp8Error::InvalidArgument(
            "activation width must be a non-zero multiple of 128",
        ));
    }
    Ok(cols / FP8_BLOCK)
}
