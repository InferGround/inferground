//! Host-side FP8 E4M3 block quantization with UE8M0 scales and BF16 `*_scale_inv` widening
//! for Hy4-Flash-FP8 on SM100 (B200).
//!
//! Derived from the existing sparse-MLA line's host FP8 conversion module (`fp8.rs`),
//! extended for Hy4-Flash-FP8's two checkpoint format differences:
//!
//!   * Checkpoint block scales (`*.weight_scale_inv`, `experts.*_scale_inv`) are stored in
//!     **BF16** rather than F32; [`bf16_scale_inv_to_f32`] performs exact lossless widening
//!     before dequantization and SM100 UE8M0 requantization;
//!   * Routed expert weights are stored as packed 3D tensors (`[512, 3072, 1536]` for
//!     `gate_up_proj`, `[512, 1536, 1536]` for `down_proj`); [`slice_packed_experts_3d`]
//!     extracts one EP8 rank's local expert range (`[rank*64 .. (rank+1)*64]`) together with
//!     its BF16 scale tiles.

use std::fmt;

/// Side of a weight quantization block along both dimensions (`weight_block_size = [128, 128]`).
pub const FP8_BLOCK: usize = 128;

/// Largest finite magnitude of OCP E4M3 (`float8_e4m3fn`, code `0x7E`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Floor of a block's absolute maximum before computing its scale (`amax.clamp(1e-4)`).
pub const AMAX_FLOOR: f32 = 1.0e-4;

/// TMA alignment of the packed scale tensor in bytes (DeepGEMM `get_tma_aligned_size`).
const TMA_ALIGNMENT_BYTES: usize = 16;

/// Errors returned by host FP8 conversion and slicing helpers.
#[derive(Debug, Clone, PartialEq)]
pub enum Fp8Error {
    /// A buffer length or expert slice does not match the declared shape.
    Shape(String),
    /// A non-finite input element (would turn a block scale into NaN).
    NonFinite {
        /// Linear index of the first offending element.
        index: usize,
    },
    /// An E4M3 NaN code (`0x7F` or `0xFF`) in an FP8 input.
    NanCode {
        /// Linear index of the first offending element.
        index: usize,
    },
    /// A scale that cannot be packed as UE8M0 (not a positive normal power of two).
    NotUe8m0 {
        /// Index of the scale in the block grid.
        index: usize,
        /// The offending value.
        value: f32,
    },
}

impl fmt::Display for Fp8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fp8Error::Shape(m) => write!(f, "fp8 conversion: {m}"),
            Fp8Error::NonFinite { index } => write!(f, "fp8 conversion: non-finite input at element {index}"),
            Fp8Error::NanCode { index } => write!(f, "fp8 conversion: E4M3 NaN code at element {index}"),
            Fp8Error::NotUe8m0 { index, value } => {
                write!(f, "fp8 conversion: scale {index} = {value:e} is not a UE8M0 power of two")
            }
        }
    }
}

impl std::error::Error for Fp8Error {}

/// Result type for host FP8 helpers.
pub type Fp8Result<T> = Result<T, Fp8Error>;

/// `ceil(n / d)` for `d > 0`.
pub const fn ceil_div(n: usize, d: usize) -> usize {
    n.div_ceil(d)
}

/// `ceil(n / d) * d` for `d > 0`.
pub const fn align(n: usize, d: usize) -> usize {
    n.div_ceil(d) * d
}

/// Block grid of an `[n, k]` weight: `(ceil(n/128), ceil(k/128))`.
pub const fn scale_grid(n: usize, k: usize) -> (usize, usize) {
    (ceil_div(n, FP8_BLOCK), ceil_div(k, FP8_BLOCK))
}

/// Exact widening from BF16 bits to F32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round-to-nearest-even F32 -> BF16 (`tensor.to(torch.bfloat16)`).
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn pow2(e: i32) -> f32 {
    debug_assert!((-126..=127).contains(&e));
    f32::from_bits(((e + 127) as u32) << 23)
}

fn pow2_f64(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Decode one OCP E4M3 (`float8_e4m3fn`) byte. Exact for all 256 codes (`0x7F`/`0xFF` are NaN).
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = if bits & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let man = (bits & 0x07) as f32;
    let mag = if exp == 0 {
        man * pow2(-9)
    } else if exp == 15 && (bits & 0x07) == 0x07 {
        f32::NAN
    } else {
        (1.0 + man / 8.0) * pow2(exp - 7)
    };
    sign * mag
}

/// True for the two OCP E4M3 NaN codes (`0x7F` and `0xFF`).
#[inline]
pub fn e4m3_is_nan(bits: u8) -> bool {
    bits & 0x7F == 0x7F
}

/// Encode an F32 value into OCP E4M3 with round-to-nearest-even and saturation at 448.
pub fn f32_to_e4m3_rne(x: f32) -> u8 {
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    if x.is_nan() {
        return sign | 0x7F;
    }
    if x.is_infinite() {
        return sign | 0x7E;
    }
    let a = (x.abs() as f64).min(FP8_E4M3_MAX as f64);
    if a == 0.0 {
        return sign;
    }
    let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    if e >= -6 {
        let k = (a * pow2_f64(3 - e)).round_ties_even();
        let (k, e) = if k >= 16.0 { (8.0, e + 1) } else { (k, e) };
        let exp_field = e + 7;
        if exp_field > 15 {
            return sign | 0x7E;
        }
        sign | ((exp_field as u8) << 3) | ((k - 8.0) as u8)
    } else {
        let k = (a * 512.0).round_ties_even();
        if k >= 8.0 {
            sign | 0x08
        } else {
            sign | (k as u8)
        }
    }
}

/// DeepGEMM's bitwise `ceil_to_ue8m0` with biased exponent clamped to `[1, 254]`.
pub fn ceil_to_ue8m0(x: f32) -> f32 {
    let bits = x.abs().to_bits();
    let mut exp = (bits >> 23) & 0xFF;
    if bits & 0x007F_FFFF != 0 {
        exp += 1;
    }
    f32::from_bits(exp.clamp(1, 254) << 23)
}

/// Return the UE8M0 biased exponent byte if `scale` is a positive normal power of two.
pub fn ue8m0_byte(scale: f32) -> Option<u8> {
    let bits = scale.to_bits();
    let exp = (bits >> 23) & 0xFF;
    (bits & 0x807F_FFFF == 0 && (1..=254).contains(&exp)).then_some(exp as u8)
}

fn check_len(what: &str, have: usize, need: usize) -> Fp8Result<()> {
    if have == need {
        Ok(())
    } else {
        Err(Fp8Error::Shape(format!("{what} has {have} elements, expected {need}")))
    }
}

fn for_each_block(n: usize, k: usize, mut f: impl FnMut(usize, usize, std::ops::Range<usize>, std::ops::Range<usize>)) {
    let (nb, kb) = scale_grid(n, k);
    for br in 0..nb {
        let rows = br * FP8_BLOCK..((br + 1) * FP8_BLOCK).min(n);
        for bc in 0..kb {
            let cols = bc * FP8_BLOCK..((bc + 1) * FP8_BLOCK).min(k);
            f(br, bc, rows.clone(), cols);
        }
    }
}

/// Losslessly widen a checkpoint BF16 `*_scale_inv` buffer into F32, refusing non-finite values.
pub fn bf16_scale_inv_to_f32(scale_bf16: &[u16], out: &mut [f32]) -> Fp8Result<()> {
    check_len("F32 scale output", out.len(), scale_bf16.len())?;
    for (index, (&b, dst)) in scale_bf16.iter().zip(out.iter_mut()).enumerate() {
        let v = bf16_to_f32(b);
        if !v.is_finite() {
            return Err(Fp8Error::NonFinite { index });
        }
        *dst = v;
    }
    Ok(())
}

/// Quantize a row-major `[n, k]` BF16 weight into E4M3 plus one UE8M0 scale per 128x128 block.
pub fn per_block_cast_to_fp8_ue8m0_host(x: &[u16], n: usize, k: usize, q: &mut [u8], scale: &mut [f32]) -> Fp8Result<()> {
    let (nb, kb) = scale_grid(n, k);
    check_len("BF16 input", x.len(), n * k)?;
    check_len("FP8 output", q.len(), n * k)?;
    check_len("scale output", scale.len(), nb * kb)?;
    if let Some(index) = x.iter().position(|&b| !bf16_to_f32(b).is_finite()) {
        return Err(Fp8Error::NonFinite { index });
    }
    for_each_block(n, k, |br, bc, rows, cols| {
        let mut amax = 0.0f32;
        for r in rows.clone() {
            for c in cols.clone() {
                amax = amax.max(bf16_to_f32(x[r * k + c]).abs());
            }
        }
        let sf = ceil_to_ue8m0(amax.max(AMAX_FLOOR) / FP8_E4M3_MAX);
        let inv = 1.0f32 / sf;
        for r in rows {
            for c in cols.clone() {
                q[r * k + c] = f32_to_e4m3_rne(bf16_to_f32(x[r * k + c]) * inv);
            }
        }
        scale[br * kb + bc] = sf;
    });
    Ok(())
}

/// Dequantize a block-FP8 weight (E4M3 plus an F32 multiplier per 128x128 block) into BF16.
pub fn block_dequant_to_bf16_host(q: &[u8], scale: &[f32], n: usize, k: usize, out: &mut [u16]) -> Fp8Result<()> {
    let (nb, kb) = scale_grid(n, k);
    check_len("FP8 input", q.len(), n * k)?;
    check_len("scale input", scale.len(), nb * kb)?;
    check_len("BF16 output", out.len(), n * k)?;
    if let Some(index) = q.iter().position(|&b| e4m3_is_nan(b)) {
        return Err(Fp8Error::NanCode { index });
    }
    if let Some(index) = scale.iter().position(|s| !s.is_finite()) {
        return Err(Fp8Error::NonFinite { index });
    }
    for_each_block(n, k, |br, bc, rows, cols| {
        let s = scale[br * kb + bc];
        for r in rows {
            for c in cols.clone() {
                out[r * k + c] = f32_to_bf16_rne(e4m3_to_f32(q[r * k + c]) * s);
            }
        }
    });
    Ok(())
}

/// Requantize a checkpoint FP8 weight with F32 block scales to UE8M0 block scales through BF16.
pub fn requant_fp8_ue8m0_via_bf16_host(
    q_in: &[u8],
    scale_in: &[f32],
    n: usize,
    k: usize,
    q: &mut [u8],
    scale: &mut [f32],
) -> Fp8Result<()> {
    let mut bf16 = vec![0u16; n * k];
    block_dequant_to_bf16_host(q_in, scale_in, n, k, &mut bf16)?;
    per_block_cast_to_fp8_ue8m0_host(&bf16, n, k, q, scale)
}

/// Requantize a Hy4-Flash-FP8 checkpoint weight with **BF16** `*_scale_inv` to UE8M0 scales.
pub fn requant_fp8_ue8m0_from_bf16_scale_host(
    q_in: &[u8],
    scale_inv_bf16: &[u16],
    n: usize,
    k: usize,
    q_out: &mut [u8],
    scale_out: &mut [f32],
) -> Fp8Result<()> {
    let (nb, kb) = scale_grid(n, k);
    check_len("BF16 scale_inv input", scale_inv_bf16.len(), nb * kb)?;
    let mut scale_f32 = vec![0.0f32; nb * kb];
    bf16_scale_inv_to_f32(scale_inv_bf16, &mut scale_f32)?;
    requant_fp8_ue8m0_via_bf16_host(q_in, &scale_f32, n, k, q_out, scale_out)
}

/// Borrow one EP rank's slice `[start_expert .. start_expert + count]` from a 3D packed expert
/// tensor `[n_experts, n, k]` and its BF16 scale tensor `[n_experts, ceil(n/128), ceil(k/128)]`.
pub fn slice_packed_experts_3d<'a>(
    weights_3d: &'a [u8],
    scales_bf16_3d: &'a [u16],
    n_experts: usize,
    n: usize,
    k: usize,
    start_expert: usize,
    count: usize,
) -> Fp8Result<(&'a [u8], &'a [u16])> {
    let (nb, kb) = scale_grid(n, k);
    let w_stride = n.checked_mul(k).ok_or_else(|| Fp8Error::Shape("expert weight stride overflow".into()))?;
    let s_stride = nb.checked_mul(kb).ok_or_else(|| Fp8Error::Shape("expert scale stride overflow".into()))?;
    check_len("3D expert weights", weights_3d.len(), n_experts * w_stride)?;
    check_len("3D expert BF16 scales", scales_bf16_3d.len(), n_experts * s_stride)?;
    let end = start_expert
        .checked_add(count)
        .ok_or_else(|| Fp8Error::Shape("expert range overflow".into()))?;
    if end > n_experts {
        return Err(Fp8Error::Shape(format!(
            "expert slice {start_expert}..{end} out of bounds for n_experts={n_experts}"
        )));
    }
    Ok((
        &weights_3d[start_expert * w_stride..end * w_stride],
        &scales_bf16_3d[start_expert * s_stride..end * s_stride],
    ))
}

/// UE8M0 scales packed for DeepGEMM's SM100 FP8 GEMM (MN-major, 16-byte TMA aligned).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedUe8m0 {
    /// Storage in memory order: word `g * mn_aligned + r` holds 4 K-block UE8M0 bytes for row `r`.
    pub words: Vec<u32>,
    /// Rows (`n` of the weight).
    pub mn: usize,
    /// Rows padded to the 16-byte TMA alignment (a multiple of 4).
    pub mn_aligned: usize,
    /// Packed words per row: `ceil(ceil(k/128) / 4)`.
    pub k_words: usize,
}

impl PackedUe8m0 {
    /// Logical `[mn, k_words]` int32 view DeepGEMM sees, element `(r, g)`.
    pub fn at(&self, r: usize, g: usize) -> u32 {
        self.words[g * self.mn_aligned + r]
    }
}

/// Pack `[ceil(n/128), ceil(k/128)]` UE8M0 block scales into DeepGEMM's MN-major TMA layout.
pub fn pack_ue8m0_mn_major(scale: &[f32], n: usize, k: usize) -> Fp8Result<PackedUe8m0> {
    let (nb, kb) = scale_grid(n, k);
    check_len("scale input", scale.len(), nb * kb)?;
    let mut bytes = Vec::with_capacity(scale.len());
    for (index, &value) in scale.iter().enumerate() {
        bytes.push(ue8m0_byte(value).ok_or(Fp8Error::NotUe8m0 { index, value })?);
    }
    let mn_aligned = align(n, TMA_ALIGNMENT_BYTES / 4);
    let k_words = ceil_div(kb, 4);
    let mut words = vec![0u32; k_words * mn_aligned];
    for r in 0..n {
        let row = &bytes[(r / FP8_BLOCK) * kb..(r / FP8_BLOCK + 1) * kb];
        for (j, &b) in row.iter().enumerate() {
            words[(j / 4) * mn_aligned + r] |= (b as u32) << (8 * (j % 4));
        }
    }
    Ok(PackedUe8m0 { words, mn: n, mn_aligned, k_words })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c10_fp8e4m3fn_from_fp32(f: f32) -> u8 {
        let fp8_max: u32 = 1087 << 20;
        let denorm_mask: u32 = 141 << 23;
        let mut f_bits = f.to_bits();
        let sign = f_bits & 0x8000_0000;
        f_bits ^= sign;
        let result: u8 = if f_bits >= fp8_max {
            0x7f
        } else if f_bits < (121 << 23) {
            let sum = f32::from_bits(f_bits) + f32::from_bits(denorm_mask);
            (sum.to_bits().wrapping_sub(denorm_mask)) as u8
        } else {
            let mant_odd = (f_bits >> 20) & 1;
            let mut b = f_bits.wrapping_add(((7u32.wrapping_sub(127)) << 23).wrapping_add(0x7FFFF));
            b = b.wrapping_add(mant_odd);
            (b >> 20) as u8
        };
        result | (sign >> 24) as u8
    }

    #[test]
    fn encoder_matches_torch_below_464() {
        let mut values = Vec::new();
        for code in 0u8..0x7F {
            let v = e4m3_to_f32(code);
            let next = e4m3_to_f32(code + 1);
            let mid = if code + 1 < 0x7F { (v + next) / 2.0 } else { v };
            values.extend([v, mid, f32::from_bits(mid.to_bits() + 1), f32::from_bits(mid.to_bits().saturating_sub(1))]);
        }
        let top = 464.0f32.to_bits();
        let mut b = 0u32;
        while b < top {
            values.push(f32::from_bits(b));
            b += 4099;
        }
        for x in values.into_iter().filter(|x| x.abs() < 464.0) {
            for s in [x, -x] {
                assert_eq!(f32_to_e4m3_rne(s), c10_fp8e4m3fn_from_fp32(s), "x = {s:e}");
            }
        }
    }

    #[test]
    fn every_finite_code_round_trips() {
        for code in 0u8..=255 {
            if e4m3_is_nan(code) {
                assert!(e4m3_to_f32(code).is_nan());
                continue;
            }
            assert_eq!(f32_to_e4m3_rne(e4m3_to_f32(code)), code);
        }
        assert_eq!(e4m3_to_f32(0x7E), FP8_E4M3_MAX);
        assert_eq!(f32_to_e4m3_rne(1.0e6), 0x7E);
    }

    #[test]
    fn bf16_scale_requant_and_3d_expert_slicing() {
        // Test exact BF16 scale widening + requant on a 2-expert 128x128 tile.
        let n_experts = 4;
        let (n, k) = (128, 128);
        let mut w3d = vec![f32_to_e4m3_rne(1.0); n_experts * n * k];
        // Give expert 2 a distinct value (2.0) and BF16 scale (0.75 -> UE8M0 rounds up).
        let e2_off = 2 * n * k;
        w3d[e2_off..e2_off + n * k].fill(f32_to_e4m3_rne(2.0));
        let mut s3d = vec![f32_to_bf16_rne(0.5); n_experts];
        s3d[2] = f32_to_bf16_rne(0.75);

        let (ws, ss) = slice_packed_experts_3d(&w3d, &s3d, n_experts, n, k, 2, 1).unwrap();
        assert_eq!(ws.len(), n * k);
        assert_eq!(ss.len(), 1);

        let mut q_out = vec![0u8; n * k];
        let mut sc_out = vec![0.0f32; 1];
        requant_fp8_ue8m0_from_bf16_scale_host(ws, ss, n, k, &mut q_out, &mut sc_out).unwrap();
        // Original value = 2.0 * 0.75 = 1.5; amax/448 = 1.5/448 -> ceil_to_ue8m0 = 2^-8 = 1/256.
        let expected_sf = ceil_to_ue8m0(1.5 / FP8_E4M3_MAX);
        assert_eq!(sc_out[0], expected_sf);
        let packed = pack_ue8m0_mn_major(&sc_out, n, k).unwrap();
        assert_eq!(packed.k_words, 1);
        assert_eq!(packed.mn_aligned, 128);
        assert_eq!(packed.at(0, 0), ue8m0_byte(expected_sf).unwrap() as u32);
        // Reconstructed value matches 1.5 closely.
        let recon = e4m3_to_f32(q_out[0]) * sc_out[0];
        assert!((recon - 1.5).abs() < 0.1, "recon={recon}");
    }

    #[test]
    fn refuses_non_finite_bf16_scale_and_oob_expert_slice() {
        let mut out = [0.0f32; 2];
        let err = bf16_scale_inv_to_f32(&[f32_to_bf16_rne(1.0), 0x7FC0], &mut out).unwrap_err();
        assert_eq!(err, Fp8Error::NonFinite { index: 1 });

        let w = vec![0u8; 2 * 128 * 128];
        let s = vec![f32_to_bf16_rne(1.0); 2];
        assert!(matches!(
            slice_packed_experts_3d(&w, &s, 2, 128, 128, 1, 2),
            Err(Fp8Error::Shape(_))
        ));
    }

    #[test]
    fn latent_moe_1536_packs_into_three_exact_ue8m0_words() {
        let (n, k) = (3072, 1536);
        let (nb, kb) = scale_grid(n, k);
        assert_eq!((nb, kb), (24, 12));
        let scales = vec![1.0f32; nb * kb];
        let packed = pack_ue8m0_mn_major(&scales, n, k).unwrap();
        assert_eq!(packed.k_words, 3);
        assert_eq!(packed.mn_aligned, 3072);
        assert_eq!(packed.at(0, 2), 0x7F7F_7F7F);
    }
}
