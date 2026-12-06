//! F4.2a -- pure-host quant primitive conversions for the official
//! DeepSeek-V4 checkpoint (no CUDA, no unsafe, no loader integration).
//!
//! Three official layouts land here; each is a line-for-line port of a named
//! upstream function (the exact reference is repeated at each item):
//!
//!   * dense linear weights   = F8_E4M3 element bytes + F8_E8M0 128x128 block
//!     scale -> f32 (SGLang `_dequant_fp8`, deepseek_v4.py L4072; llama.cpp
//!     `dequant_fp8_weight`, conversion/deepseek.py L695).
//!   * routed-expert weights  = I8 packed E2M1 (low nibble = element 2i, high
//!     nibble = 2i+1) + per-32 F8_E8M0 scale -> ggml `block_mxfp4` (llama.cpp
//!     `repack_mxfp4_blocks`, conversion/base.py L743-777). Bit-lossless.
//!   * dense requant target   = Q8_0 blocks, the llama.cpp `tensor_force_quant`
//!     choice (conversion/deepseek.py L894).
//!
//! The E4M3/E8M0 scalar decoders follow the OCP FP8 / MX encodings as the
//! engine's own CUDA path implements them (`mmq/common.cuh` L825
//! `ggml_cuda_e8m0_to_fp32` and L843 `ggml_cuda_ue4m3_to_fp32`,
//! `mmq/ggml-common.h` L1124 `kvalues_fp4`) and match PyTorch
//! `float8_e4m3fn` / `float8_e8m0fnu`, which is what SGLang and the official
//! inference code cast with. Everything in this file is host-only, allocation
//! only, and panic-free (errors are returned; no unwrap/expect).

use super::Result;

/// Q8_0 block: 32 f32 values -> 34 bytes (f16 d + 32xi8).
pub const Q8_0_BLOCK: usize = 32;

/// Byte size of one Q8_0 block.
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Size in bytes of one ggml `block_mxfp4` (1 E8M0 exponent + 16 E2M1 bytes).
pub const MXFP4_BLOCK_BYTES: usize = 17;

/// E8M0 -> f32: value = 2^(b - 127) for b in 0..=254, 0xFF = NaN.
///
/// The format is exponent-only (OCP MX spec; PyTorch `float8_e8m0fnu`), so
/// the conversion is exact bit construction. b == 0 is the smallest E8M0
/// exponent, 2^-127, which is a subnormal f32 (biased exponent 0, mantissa
/// 0x400000); the engine CUDA fallback `ggml_cuda_e8m0_to_fp32`
/// (mmq/common.cuh L825) uses that same `0x00400000` special case. 0xFF is
/// reserved as NaN by the MX spec and by the native
/// `__nv_cvt_e8m0_to_bf16raw` path; the pre-12.8 shift fallback would yield
/// +inf, but NaN is the upstream semantic we keep.
#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    if b == 0xFF {
        return f32::NAN;
    }
    if b == 0 {
        return f32::from_bits(0x0040_0000); // 2^-127 (subnormal)
    }
    // Biased exponent = b, zero mantissa.
    f32::from_bits((b as u32) << 23)
}

/// E4M3 -> f32 with the sign preserved (OCP / `float8_e4m3fn`).
///
/// exp == 0 is subnormal (m/8 * 2^-6 = m * 2^-9); exp == 15 with mantissa 7 is
/// NaN (0x7F / 0xFF); every other pattern is (-1)^s * 2^(e-7) * (1 + m/8),
/// which reaches the 448.0 maximum at 0x7E. This is the exact software branch
/// of ggml `ggml_cuda_ue4m3_to_fp32` (mmq/common.cuh L856-867) except that
/// it keeps the sign and returns NaN as NaN instead of mapping it to 0 (ggml
/// does the latter only for the unsigned UE4M3 scale path).
#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0xF;
    let man = b & 0x7;
    if exp == 0xF && man == 0x7 {
        return f32::NAN;
    }
    let mag = if exp == 0 {
        (man as f32) * (1.0 / 512.0) // m * 2^-9
    } else {
        let scale = f32::from_bits(((exp as u32) + 120) << 23); // 2^(e-7)
        (1.0 + (man as f32) / 8.0) * scale
    };
    if sign == 1 {
        -mag
    } else {
        mag
    }
}

/// Dequantize an official dense FP8 E4M3 weight with a 128x128 (or general
/// `block` x `block`) E8M0 block scale.
///
/// `weight` is row-major `rows x cols` E4M3 bytes; `scale` is row-major
/// `[ceil(rows/block), ceil(cols/block)]` E8M0 bytes. Each output element is
/// `e4m3_to_f32(weight[r,c]) * e8m0_to_f32(scale[r/block, c/block])`.
///
/// Ported from SGLang `_dequant_fp8` (deepseek_v4.py L4072-4090), which
/// rearranges `(sn bn) (sk bk) -> sn bn sk bk` with bn = bk = 128 and
/// broadcasts `scale.float()`, and from llama.cpp `dequant_fp8_weight`
/// (conversion/deepseek.py L695-700), which expands each scale by
/// `repeat_interleave(128)` along both axes. Unlike both, non-multiples are
/// not rejected here: `ceil` (the F4 "non-128-multiple padding" case) is used
/// and only the exact byte counts are validated.
///
/// Errors when `block == 0`, when `weight.len() != rows*cols`, or when
/// `scale.len() != ceil(rows/block)*ceil(cols/block)`.
pub fn dequant_fp8_e4m3(
    weight: &[u8],
    scale: &[u8],
    rows: usize,
    cols: usize,
    block: usize,
) -> Result<Vec<f32>> {
    if block == 0 {
        return Err("dequant_fp8_e4m3: block must be non-zero".to_string().into());
    }
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| "dequant_fp8_e4m3: rows*cols overflows usize".to_string())?;
    if weight.len() != n {
        return Err(format!(
            "dequant_fp8_e4m3: weight has {} bytes, expected rows*cols = {n}",
            weight.len()
        )
        .into());
    }
    let row_blocks = rows.div_ceil(block);
    let col_blocks = cols.div_ceil(block);
    let want_scale = row_blocks
        .checked_mul(col_blocks)
        .ok_or_else(|| "dequant_fp8_e4m3: scale element count overflows usize".to_string())?;
    if scale.len() != want_scale {
        return Err(format!(
            "dequant_fp8_e4m3: scale has {} bytes, expected ceil(rows/block)*ceil(cols/block) = {want_scale} ([{row_blocks},{col_blocks}])",
            scale.len()
        )
        .into());
    }
    let mut out = Vec::with_capacity(n);
    for r in 0..rows {
        let srow = (r / block) * col_blocks;
        for c in 0..cols {
            let s = scale[srow + c / block];
            out.push(e4m3_to_f32(weight[r * cols + c]) * e8m0_to_f32(s));
        }
    }
    Ok(out)
}

/// f32 -> BF16 with round-to-nearest-even. Matches the CUDA f32_to_bf16_rne
/// the engine uses for activation casts; the official loader needs it when a
/// weight the reference path keeps in BF16 is produced from an FP8 source
/// (for example the attention wo_a projection).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    // Round the low 16 bits to nearest; the +lsb makes exact ties round to
    // even instead of always up.
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// f32 slice -> little-endian BF16 bytes.
pub fn f32_slice_to_bf16(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&f32_to_bf16(x).to_le_bytes());
    }
    out
}

/// Largest finite magnitude of `float8_e4m3fn` (OCP FP8: exponent bias 7, a
/// 3-bit mantissa, no infinity; `0x7F`/`0xFF` are the two NaN codes).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Elements per block scale of the IG_DENSE_WQ weight quantization.
pub const WQ_BLOCK: usize = 32;

/// 2^e for the small exponents the E4M3 encoder walks (|e| < 100).
#[inline]
fn pow2i(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

/// f32 -> E4M3 (`float8_e4m3fn`) with round-to-nearest-even and saturation.
///
/// The contract is PyTorch's `float8_e4m3fn` cast: round-to-nearest-even on
/// the 3-bit mantissa, saturating at +-448, subnormal grid 2^-9, no infinity.
/// An identical encoder exists in a sibling model crate; it is duplicated
/// here instead of depended on because the per-model boundary forbids one
/// model crate referencing another. This is the *only* fp8 encoder on the
/// IG_DENSE_WQ load path -- the device kernel never encodes, it decodes with
/// the verified `e4m3_kv_codec.h` path. Every finite E4M3 code survives
/// `encode(decode(code))` unchanged; the two NaN codes are never emitted
/// because the magnitude saturates to 448.0 (`0x7E`) first.
#[inline]
pub fn f32_to_e4m3_rne(x: f32) -> u8 {
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    if x.is_nan() {
        return sign | 0x7F;
    }
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    if a >= FP8_E4M3_MAX {
        return sign | 0x7E; // saturate: the format has no infinity
    }
    // a = 1.f * 2^e (a is finite and non-zero here).
    let e = ((a.to_bits() >> 23) & 0xFF) as i32 - 127;
    if e >= -6 {
        let mut ee = e;
        let mut q = (a * pow2i(3 - e)).round_ties_even(); // mantissa in [8,16]
        if q >= 16.0 {
            q = 8.0;
            ee += 1;
        }
        if ee > 8 {
            return sign | 0x7E; // defensive: unreachable after the saturate
        }
        sign | (((ee + 7) as u8) << 3) | ((q - 8.0) as u8)
    } else {
        // Subnormal grid: step 2^-9, codes 0..=8 (8 is the smallest normal).
        let q = (a * 512.0).round_ties_even();
        if q >= 8.0 {
            sign | 0x08
        } else {
            sign | (q as u8)
        }
    }
}

/// One quantized dense weight matrix: fp8 e4m3 codes plus one bf16 block
/// scale per (output row, 32-element K block).
///
/// Layout (row-major, no padding): `w` is `n * k` codes, `s` is
/// `n * (k / WQ_BLOCK)` little-endian bf16 scales. The device kernel
/// (`ig_dense_wq_gemv`, ig_kernels.cu) consumes exactly this layout and
/// dequantizes with `code * scale` -- the arithmetic [`dequant_w_fp8_per32`]
/// implements, which is what pins the error floor.
pub struct WqHost {
    pub w: Vec<u8>,
    pub s: Vec<u8>,
    pub k: usize,
    pub n: usize,
}

impl WqHost {
    /// Cache footprint of this matrix (codes + scales).
    pub fn len_bytes(&self) -> usize {
        self.w.len() + self.s.len()
    }
}

/// IG_DENSE_WQ load-time quantizer: f32 weight matrix (row-major `n x k`,
/// `k % 32 == 0`) -> fp8 e4m3 + per-(row, 32-K block) bf16 scales.
///
/// Per block: `amax` = max |w|, `scale` = amax / 448 stored as bf16, and each
/// code is `round_e4m3_rne(w * 448 / amax)` (the division folds into one
/// multiply and the max element lands exactly on +-448, so nothing
/// saturates). Every output row carries its own scale chain -- no scale is
/// shared across rows, unlike the 128x128 block form vLLM ships -- which is
/// the conservative choice for the router gate.
///
/// Errors on `k == 0`, `n == 0`, `k % WQ_BLOCK != 0` or a length mismatch.
pub fn quantize_w_f32_per32(host: &[f32], k: usize, n: usize) -> Result<WqHost> {
    if k == 0 || n == 0 {
        return Err(format!("quantize_w_f32_per32: k={k} n={n} must be non-zero").into());
    }
    if !k.is_multiple_of(WQ_BLOCK) {
        return Err(format!(
            "quantize_w_f32_per32: k={k} is not a multiple of {WQ_BLOCK}"
        )
        .into());
    }
    if host.len() != k * n {
        return Err(format!(
            "quantize_w_f32_per32: {} values, expected k*n = {}",
            host.len(),
            k * n
        )
        .into());
    }
    let nblk = k / WQ_BLOCK;
    let mut w = vec![0u8; n * k];
    let mut s = Vec::with_capacity(n * nblk * 2);
    for r in 0..n {
        for b in 0..nblk {
            let base = r * k + b * WQ_BLOCK;
            let src = &host[base..base + WQ_BLOCK];
            let mut amax = 0.0f32;
            for &v in src {
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / FP8_E4M3_MAX } else { 0.0 };
            s.extend_from_slice(&f32_to_bf16(scale).to_le_bytes());
            if amax > 0.0 {
                let inv = FP8_E4M3_MAX / amax;
                for (i, &v) in src.iter().enumerate() {
                    w[base + i] = f32_to_e4m3_rne(v * inv);
                }
            }
        }
    }
    Ok(WqHost { w, s, k, n })
}


/// Repack official routed-expert MXFP4 into ggml `block_mxfp4`.
///
/// Source (the "mxfp4-pack-quantized" / compressed-tensors layout, also used
/// by DeepSeek-V4): `packed` is row-major `rows x cols_packed` I8 bytes where
/// byte j holds element 2j in the low nibble and 2j+1 in the high nibble;
/// `scale` is row-major `[rows, ceil(cols/32)]` E8M0 bytes, one per 32-element
/// group. Destination, per group: one scale byte followed by 16 code bytes,
/// where destination byte k holds element k in the low nibble and element
/// k+16 in the high nibble.
///
/// One-to-one port of llama.cpp `repack_mxfp4_blocks`
/// (conversion/base.py L743-777). The 4-bit E2M1 codes need no remapping
/// because both sides index the same ggml `kvalues_mxfp4` order
/// (mmq/ggml-common.h L1124, the doubled table, with the scale halved on the
/// device); only nibble positions move, so the repack is bit-lossless.
///
/// Errors when `cols_packed*2` is zero or not a multiple of 32, when
/// `packed.len() != rows*cols_packed`, or when
/// `scale.len() != rows*ceil(cols/32)`.
pub fn repack_mxfp4_expert(
    packed: &[u8],
    scale: &[u8],
    rows: usize,
    cols_packed: usize,
) -> Result<Vec<u8>> {
    let cols = cols_packed
        .checked_mul(2)
        .ok_or_else(|| "repack_mxfp4_expert: cols overflows usize".to_string())?;
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(format!(
            "repack_mxfp4_expert: row has {cols} values, expected a non-zero multiple of 32"
        )
        .into());
    }
    let n_blocks = cols / 32;
    let want_packed = rows
        .checked_mul(cols_packed)
        .ok_or_else(|| "repack_mxfp4_expert: packed byte count overflows usize".to_string())?;
    if packed.len() != want_packed {
        return Err(format!(
            "repack_mxfp4_expert: packed has {} bytes, expected rows*cols_packed = {want_packed}",
            packed.len()
        )
        .into());
    }
    let want_scale = rows
        .checked_mul(n_blocks)
        .ok_or_else(|| "repack_mxfp4_expert: scale element count overflows usize".to_string())?;
    if scale.len() != want_scale {
        return Err(format!(
            "repack_mxfp4_expert: scale has {} bytes, expected rows*ceil(cols/32) = {want_scale}",
            scale.len()
        )
        .into());
    }
    let out_bytes = want_scale
        .checked_mul(MXFP4_BLOCK_BYTES)
        .ok_or_else(|| "repack_mxfp4_expert: output byte count overflows usize".to_string())?;
    let mut out = Vec::with_capacity(out_bytes);
    let mut elems = [0u8; 32];
    for r in 0..rows {
        let pbase = r * cols_packed;
        for b in 0..n_blocks {
            out.push(scale[r * n_blocks + b]);
            let sbase = pbase + b * 16;
            for j in 0..16 {
                let byte = packed[sbase + j];
                elems[2 * j] = byte & 0x0F; // element 2j -> even slot
                elems[2 * j + 1] = byte >> 4; // element 2j+1 -> odd slot
            }
            for k in 0..16 {
                // destination byte k: element k low, element k+16 high
                out.push(elems[k] | (elems[k + 16] << 4));
            }
        }
    }
    Ok(out)
}



