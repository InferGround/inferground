//! E4M3 decode/encode and FP8 block dequantization (host side).
//!
//! The host twins here are the *expectation source* for the device kernels: the
//! The dequantiser's judgement gates compare device output against these bit for bit, so every
//! step below is exact rather than "numerically equivalent":
//!
//!   * E4M3 decode is a bit-field decode, not a table;
//!   * encode is round-to-nearest-even with saturation, implemented on exact
//!     power-of-two rescalings (the same derivation as the Python twin in
//!     `scripts/mimo26f/oracle/mimo26f_ref.py`, which the Phase 2 Oracle gates);
//!   * dequantization multiplies in f32 and casts to bf16 exactly once, which is
//!     what the upstream loader does (`_dequant_fp8_block`).

use super::fp8_layout::{ceil_div, scale_shape, validate_block_shapes, FP8_BLOCK, FP8_E4M3_MAX};
use super::{Fp8Error, Fp8Result};

/// Decode one OCP E4M3 byte. Exact for all 256 codes (`0x7F`/`0xFF` are NaN).
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let man = (bits & 0x07) as f32;
    let mag = if exp == 0 {
        // subnormal: (man / 8) * 2**-6 == man * 2**-9
        man * pow2(-9)
    } else if exp == 15 && (bits & 0x07) == 0x07 {
        f32::NAN
    } else {
        (1.0 + man / 8.0) * pow2(exp - 7)
    };
    sign * mag
}

/// `2**e` for the small exponents this module needs (exact by construction).
fn pow2(e: i32) -> f32 {
    debug_assert!((-126..=127).contains(&e));
    f32::from_bits((((e + 127) as u32) & 0xFF) << 23)
}

/// `2.0f64**e`, exact for `-1022 < e < 1023`.
fn pow2_f64(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Encode an f32 into OCP E4M3 with round-to-nearest-even and saturation.
///
/// This is the rule of CUDA's `cvt.rn.satfinite.e4m3x2.f32` and of PyTorch's
/// `.to(torch.float8_e4m3fn)`, i.e. of the upstream activation quantization.
/// Rounding is performed on an exactly scaled quotient (`|x| * 2**(3-E)` for
/// normals, `|x| * 2**9` for subnormals), where `f64::round_ties_even` *is* the
/// hardware rule rather than an approximation of it.
///
/// Non-finite input maps to the format's NaN code / the saturated maximum; the
/// activation quantizer refuses non-finite input before reaching this function.
pub fn f32_to_e4m3_rne(x: f32) -> u8 {
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    if x.is_nan() {
        return sign | 0x7F;
    }
    if x.is_infinite() {
        return sign | 0x7E; // the format has no infinity: saturate
    }
    let a = (x.abs() as f64).min(FP8_E4M3_MAX as f64);
    if a == 0.0 {
        return sign;
    }
    let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023; // a = 1.f * 2**e
    if e >= -6 {
        let k = (a * pow2_f64(3 - e)).round_ties_even(); // in [8, 16], or 16 on carry
        let (k, e) = if k >= 16.0 { (8.0, e + 1) } else { (k, e) };
        let exp_field = e + 7;
        if exp_field > 15 {
            return sign | 0x7E; // defensive: unreachable after the clamp to 448
        }
        sign | ((exp_field as u8) << 3) | ((k - 8.0) as u8)
    } else {
        // subnormal grid: step 2**-9, codes 0..=8 where 8 is the smallest normal
        let k = (a * 512.0).round_ties_even();
        if k >= 8.0 {
            sign | 0x08
        } else {
            sign | (k as u8)
        }
    }
}

/// f32 -> bf16 with round-to-nearest-even (one cast, matching the upstream
/// loader's `.to(torch.bfloat16)`).
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

/// bf16 bits -> f32 (exact).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Smallest power of two `>= |x|` (the UE8M0 coercion), `0` for `x == 0`.
///
/// Equivalent to `exp2f(ceilf(log2f(x)))` but derived from the exponent field,
/// so it is exact (no `log2` rounding hazard) and identical on host and device.
pub fn ceil_to_ue8m0(x: f32) -> Fp8Result<f32> {
    if !x.is_finite() {
        return Err(Fp8Error::InvalidArgument("ue8m0 scale from a non-finite value"));
    }
    let a = x.abs();
    if a == 0.0 {
        return Ok(0.0);
    }
    let bits = a.to_bits();
    let exp_field = ((bits >> 23) & 0xFF) as i32;
    let mant_field = bits & 0x007F_FFFF;
    let (e, exact_pow2) = if exp_field == 0 {
        let p = 31 - mant_field.leading_zeros() as i32; // highest set bit
        (p - 149, mant_field == (1u32 << p))
    } else {
        (exp_field - 127, mant_field == 0)
    };
    let exp = if exact_pow2 { e } else { e + 1 };
    if exp < -149 {
        return Ok(0.0);
    }
    if exp < -126 {
        return Ok(f32::from_bits(1u32 << (exp + 149)));
    }
    Ok(pow2(exp))
}

/// Walk the `[ceil(out/128), ceil(in/128)]` tile grid, handing each element's
/// dequantized value to `emit(linear_index, value)`.
///
/// The partial edge tile is broadcast from its single scale slot exactly like the
/// upstream pad/broadcast/crop sequence; walking only the valid indices makes the
/// crop implicit and keeps the arithmetic free of padding zeros.
fn walk_blocks(
    w: &[u8],
    s: &[f32],
    out_dim: u32,
    in_dim: u32,
    scale_dims: (u32, u32),
    mut emit: impl FnMut(usize, f32),
) -> Fp8Result<()> {
    validate_block_shapes(out_dim, in_dim, scale_dims.0, scale_dims.1)?;
    let out = out_dim as usize;
    let inn = in_dim as usize;
    let n_scale_cols = scale_dims.1 as usize;
    if w.len() < out * inn {
        return Err(Fp8Error::InvalidArgument("weight buffer shorter than [out, in]"));
    }
    if s.len() < n_scale_cols * scale_dims.0 as usize {
        return Err(Fp8Error::InvalidArgument("scale buffer shorter than the tile grid"));
    }
    for br in 0..scale_dims.0 as usize {
        let r0 = br * FP8_BLOCK as usize;
        let r1 = (r0 + FP8_BLOCK as usize).min(out);
        for bc in 0..n_scale_cols {
            let c0 = bc * FP8_BLOCK as usize;
            let c1 = (c0 + FP8_BLOCK as usize).min(inn);
            let scale = s[br * n_scale_cols + bc];
            for r in r0..r1 {
                for c in c0..c1 {
                    let i = r * inn + c;
                    emit(i, e4m3_to_f32(w[i]) * scale);
                }
            }
        }
    }
    Ok(())
}

/// Dequantize a block-FP8 weight into f32 (host twin / reference path).
///
/// `scale_dims` is the shape *declared by the checkpoint* and is validated
/// against `(ceil(out/128), ceil(in/128))`; passing the tempting `(out/128,
/// in/128)` is a hard error rather than a silent misalignment.
pub fn dequant_block_f32_host(
    w: &[u8],
    s: &[f32],
    out_dim: u32,
    in_dim: u32,
    scale_dims: (u32, u32),
    dst: &mut [f32],
) -> Fp8Result<()> {
    let need = out_dim as usize * in_dim as usize;
    if dst.len() < need {
        return Err(Fp8Error::InvalidArgument("destination shorter than [out, in]"));
    }
    walk_blocks(w, s, out_dim, in_dim, scale_dims, |i, v| dst[i] = v)
}

/// Dequantize a block-FP8 weight into bf16 (the engine's activation dtype).
///
/// The multiply happens in f32 and the cast to bf16 happens once, matching the
/// upstream `_dequant_fp8_block`; a two-step cast would be a different tensor.
pub fn dequant_block_bf16_host(
    w: &[u8],
    s: &[f32],
    out_dim: u32,
    in_dim: u32,
    scale_dims: (u32, u32),
    dst: &mut [u16],
) -> Fp8Result<()> {
    let need = out_dim as usize * in_dim as usize;
    if dst.len() < need {
        return Err(Fp8Error::InvalidArgument("destination shorter than [out, in]"));
    }
    walk_blocks(w, s, out_dim, in_dim, scale_dims, |i, v| dst[i] = f32_to_bf16_rne(v))
}

/// In-place requantization of a weight block to UE8M0 scales.
///
/// Mirrors the upstream `per_block_cast_to_fp8(..., use_ue8m0=True)`: the block
/// absolute maximum is clamped at `1e-4`, divided by 448, rounded up to a power
/// of two, and the weight is re-encoded against the new scale. Because the new
/// scale is a power of two, the upstream reciprocal multiplication and a
/// division are the same exact operation here.
///
/// This is lossy and irreversible; the default landing keeps F32 scales.
pub fn requant_weight_ue8m0_host(
    w: &mut [u8],
    s: &mut [f32],
    out_dim: u32,
    in_dim: u32,
    scale_dims: (u32, u32),
) -> Fp8Result<()> {
    validate_block_shapes(out_dim, in_dim, scale_dims.0, scale_dims.1)?;
    let out = out_dim as usize;
    let inn = in_dim as usize;
    let n_scale_cols = scale_dims.1 as usize;
    if w.len() < out * inn {
        return Err(Fp8Error::InvalidArgument("weight buffer shorter than [out, in]"));
    }
    if s.len() < n_scale_cols * scale_dims.0 as usize {
        return Err(Fp8Error::InvalidArgument("scale buffer shorter than the tile grid"));
    }
    for br in 0..scale_dims.0 as usize {
        let r0 = br * FP8_BLOCK as usize;
        let r1 = (r0 + FP8_BLOCK as usize).min(out);
        for bc in 0..n_scale_cols {
            let c0 = bc * FP8_BLOCK as usize;
            let c1 = (c0 + FP8_BLOCK as usize).min(inn);
            let mut amax = 1.0e-4f32;
            for r in r0..r1 {
                for c in c0..c1 {
                    let v = e4m3_to_f32(w[r * inn + c]) * s[br * n_scale_cols + bc];
                    amax = amax.max(v.abs());
                }
            }
            let sf = ceil_to_ue8m0(amax / FP8_E4M3_MAX)?;
            for r in r0..r1 {
                for c in c0..c1 {
                    let v = e4m3_to_f32(w[r * inn + c]) * s[br * n_scale_cols + bc];
                    let q = (v / sf).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX);
                    w[r * inn + c] = f32_to_e4m3_rne(q);
                }
            }
            s[br * n_scale_cols + bc] = sf;
        }
    }
    Ok(())
}

/// Tile grid of a weight, for callers that need it without the dequantizer.
pub fn weight_scale_shape(out_dim: u32, in_dim: u32) -> (u32, u32) {
    scale_shape(out_dim, in_dim)
}

/// Number of tiles along a dimension (exposed for loader accounting).
pub fn tiles(dim: u32) -> u32 {
    ceil_div(dim, FP8_BLOCK)
}

// ---------------------------------------------------------------------------
// Device entry point
// ---------------------------------------------------------------------------
//
// The launch itself lives in `cuda/mimo26f_fp8_dequant.cu`: kernel launches need
// the `<<<>>>` syntax, which only the CUDA front end accepts, so the translation
// unit exports a C wrapper and Rust declares it. The wrapper returns 1 on success,
// matching the kernel-library convention in `crate::error::check`.

#[cfg(not(mimo26f_no_cuda))]
mod device {
    use super::*;
    use crate::error::check;
    use crate::host::{DeviceBuf, Stream};

    extern "C" {
        fn mimo26f_dequant_block_bf16(
            stream: *mut core::ffi::c_void,
            w: *const u8,
            s: *const f32,
            dst: *mut u16,
            out_dim: u32,
            in_dim: u32,
            scale_rows: u32,
            scale_cols: u32,
        ) -> i32;

        fn mimo26f_dequant_block_f32(
            stream: *mut core::ffi::c_void,
            w: *const u8,
            s: *const f32,
            dst: *mut f32,
            out_dim: u32,
            in_dim: u32,
            scale_rows: u32,
            scale_cols: u32,
        ) -> i32;
    }

    /// Dequantize one FP8 weight into BF16 on `stream` (device twin of
    /// [`super::dequant_block_bf16_host`]).
    ///
    /// The buffers must already live on the device; only their sizes are checked
    /// here, because the layout contract itself is enforced by
    /// [`validate_block_shapes`] on both sides.
    pub fn dequant_block_bf16(
        stream: &Stream,
        w: &DeviceBuf,
        s: &DeviceBuf,
        dst: &mut DeviceBuf,
        out_dim: u32,
        in_dim: u32,
        scale_dims: (u32, u32),
    ) -> Fp8Result<()> {
        validate_block_shapes(out_dim, in_dim, scale_dims.0, scale_dims.1)?;
        let need = out_dim as usize * in_dim as usize;
        if w.bytes() < need {
            return Err(Fp8Error::InvalidArgument("weight device buffer shorter than [out, in]"));
        }
        if s.bytes() < scale_dims.0 as usize * scale_dims.1 as usize * 4 {
            return Err(Fp8Error::InvalidArgument("scale device buffer shorter than the tile grid"));
        }
        if dst.bytes() < need * 2 {
            return Err(Fp8Error::InvalidArgument("destination device buffer shorter than [out, in] bf16"));
        }
        let ret = unsafe {
            mimo26f_dequant_block_bf16(
                stream.as_raw(),
                w.ptr() as *const u8,
                s.ptr() as *const f32,
                dst.ptr_mut() as *mut u16,
                out_dim,
                in_dim,
                scale_dims.0,
                scale_dims.1,
            )
        };
        check(ret, "mimo26f_dequant_block_bf16").map_err(Fp8Error::from)
    }

    /// Dequantize one FP8 block row into F32 on `stream` (device twin of
    /// [`super::dequant_block_f32_host`]).
    ///
    /// This is the E4 FP8 KV NoPE consumer: the packed MLA row's 512-wide latent is
    /// e4m3 with four f32 block scales, and [`dequant_block_bf16`] would round each
    /// element to bf16 before the attention matvec. The f32 twin multiplies once in f32
    /// and never narrows, so it is bit-exact against the host twin. The context is the
    /// same block-128 grid contract as the bf16 entry.
    pub fn dequant_block_f32(
        stream: &Stream,
        w: &DeviceBuf,
        s: &DeviceBuf,
        dst: &mut DeviceBuf,
        out_dim: u32,
        in_dim: u32,
        scale_dims: (u32, u32),
    ) -> Fp8Result<()> {
        validate_block_shapes(out_dim, in_dim, scale_dims.0, scale_dims.1)?;
        let need = out_dim as usize * in_dim as usize;
        if w.bytes() < need {
            return Err(Fp8Error::InvalidArgument("weight device buffer shorter than [out, in]"));
        }
        if s.bytes() < scale_dims.0 as usize * scale_dims.1 as usize * 4 {
            return Err(Fp8Error::InvalidArgument("scale device buffer shorter than the tile grid"));
        }
        if dst.bytes() < need * 4 {
            return Err(Fp8Error::InvalidArgument("destination device buffer shorter than [out, in] f32"));
        }
        let ret = unsafe {
            mimo26f_dequant_block_f32(
                stream.as_raw(),
                w.ptr() as *const u8,
                s.ptr() as *const f32,
                dst.ptr_mut() as *mut f32,
                out_dim,
                in_dim,
                scale_dims.0,
                scale_dims.1,
            )
        };
        check(ret, "mimo26f_dequant_block_f32").map_err(Fp8Error::from)
    }
}

#[cfg(mimo26f_no_cuda)]
mod device_stub {
    use super::*;
    use crate::host::{DeviceBuf, Stream};

    /// Declarations-only build: there is no device, so the call fails loudly
    /// rather than pretending to have converted anything.
    pub fn dequant_block_bf16(
        _stream: &Stream,
        _w: &DeviceBuf,
        _s: &DeviceBuf,
        _dst: &mut DeviceBuf,
        _out_dim: u32,
        _in_dim: u32,
        _scale_dims: (u32, u32),
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device dequantization requires a CUDA build (this is declarations-only)",
        ))
    }

    /// See the CUDA twin.
    pub fn dequant_block_f32(
        _stream: &Stream,
        _w: &DeviceBuf,
        _s: &DeviceBuf,
        _dst: &mut DeviceBuf,
        _out_dim: u32,
        _in_dim: u32,
        _scale_dims: (u32, u32),
    ) -> Fp8Result<()> {
        Err(Fp8Error::Unsupported(
            "device FP8 NoPE dequantization requires a CUDA build (this is declarations-only)",
        ))
    }
}

#[cfg(not(mimo26f_no_cuda))]
pub use device::{dequant_block_bf16, dequant_block_f32};
#[cfg(mimo26f_no_cuda)]
pub use device_stub::{dequant_block_bf16, dequant_block_f32};
