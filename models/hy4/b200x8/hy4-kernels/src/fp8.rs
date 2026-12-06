//! BF16 -> FP8 E4M3 block quantization with UE8M0 scales (host side).
//!
//! Hy4-FP8 keeps most linear layers in BF16 (the checkpoint's `ignore` list and every
//! unmatched layer); this line converts them to FP8 to fit 1M context per card
//! (the cast decision of gate 2). The format is the competitor's DeepGEMM path:
//! 128x128 weight blocks, power-of-two (UE8M0) scales, packed MN-major for the GEMM.
//!
//! Every function here reproduces the competitor's loader bit for bit, not "numerically
//! close":
//!
//!   * [`per_block_cast_to_fp8_ue8m0_host`] is SGLang's (DeepGEMM's)
//!     `per_block_cast_to_fp8(x_bf16, (128, 128), use_ue8m0=True)`:
//!     `amax = max(|x|).clamp(1e-4)`, `sf = ceil_to_ue8m0(amax / 448)`,
//!     `q = (x * (1 / sf)).to(float8_e4m3fn)`, with every step in f32;
//!   * [`requant_fp8_ue8m0_via_bf16_host`] is SGLang's `requant_weight_ue8m0` for the
//!     layers the checkpoint already stores as FP8 with F32 block scales: dequantize
//!     through a **BF16** intermediate (`block_quant_dequant(..., torch.bfloat16)`), then
//!     the cast above. vLLM keeps an f32 intermediate instead; that variant gives a
//!     different tensor and is not used;
//!   * [`ceil_to_ue8m0`] is DeepGEMM's bitwise rule with the exponent clamped to
//!     `[1, 254]`, not `2**ceil(log2(x))`;
//!   * [`pack_ue8m0_mn_major`] is DeepGEMM's
//!     `get_mn_major_tma_aligned_packed_ue8m0_tensor` (the torch reference
//!     implementation SGLang ships next to `transform_scale_ue8m0`).
//!
//! Derived from the existing sparse-MLA line's host dequantizer
//! (`models/<line>/<line>-kernels/src/<line>/dequant.rs`): the E4M3 codec,
//! the BF16 codec and the block walk are that file's, the UE8M0 rounding is replaced by
//! the DeepGEMM rule and the input side by BF16.
//!
//! The internal gate 2 weight oracle compares these
//! functions against the competitor's Python on the checkpoint's own tensors.

use std::fmt;

/// Side of a weight quantization block along both dimensions (the checkpoint's
/// `block_structure = [128, 128]`; DeepGEMM's dense 1D2D recipe).
pub const FP8_BLOCK: usize = 128;

/// Largest finite magnitude of OCP E4M3 (`float8_e4m3fn`, code `0x7E`).
pub const FP8_E4M3_MAX: f32 = 448.0;

/// Floor of a block's absolute maximum before it becomes a scale
/// (`x_amax.clamp(1e-4)` in `per_block_cast_to_fp8`).
pub const AMAX_FLOOR: f32 = 1.0e-4;

/// TMA alignment of the packed scale tensor, in bytes (DeepGEMM `get_tma_aligned_size`).
const TMA_ALIGNMENT_BYTES: usize = 16;

/// Errors of the conversion functions.
#[derive(Debug, Clone, PartialEq)]
pub enum Fp8Error {
    /// A buffer length does not match the declared shape.
    Shape(String),
    /// A non-finite input element (the competitor's amax would turn the block into NaN).
    NonFinite {
        /// Linear index of the first offending element.
        index: usize,
    },
    /// An E4M3 NaN code in an FP8 input.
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

/// Result of the conversion functions.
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

/// bf16 bits -> f32 (exact).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32 -> bf16 with round-to-nearest-even (`tensor.to(torch.bfloat16)`).
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

/// `2**e` as f32 for `-126 <= e <= 127` (exact by construction).
fn pow2(e: i32) -> f32 {
    debug_assert!((-126..=127).contains(&e));
    f32::from_bits(((e + 127) as u32) << 23)
}

/// `2**e` as f64 for `-1022 <= e <= 1023` (exact by construction).
fn pow2_f64(e: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&e));
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// Decode one OCP E4M3 (`float8_e4m3fn`) byte. Exact for all 256 codes (`0x7F` and
/// `0xFF` are NaN).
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

/// True for the two E4M3 NaN codes.
pub fn e4m3_is_nan(bits: u8) -> bool {
    bits & 0x7F == 0x7F
}

/// Encode an f32 into OCP E4M3 with round-to-nearest-even and saturation at 448.
///
/// The rule of CUDA's `cvt.rn.satfinite.e4m3x2.f32`. For `|x| < 464` it is also exactly
/// PyTorch's `.to(torch.float8_e4m3fn)` (c10 `fp8e4m3fn_from_fp32_value`), which differs
/// only above that bound (it returns NaN from 480 on, where this saturates). The
/// quantizers in this module never pass a magnitude above `448 * (1 + 2**-23)`; the unit
/// tests pin the agreement with a port of the c10 conversion.
///
/// Rounding is performed on an exactly scaled quotient, where `f64::round_ties_even` is
/// the hardware rule rather than an approximation of it.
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
    let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023; // a = 1.f * 2**e
    if e >= -6 {
        let k = (a * pow2_f64(3 - e)).round_ties_even(); // in [8, 16]
        let (k, e) = if k >= 16.0 { (8.0, e + 1) } else { (k, e) };
        let exp_field = e + 7;
        if exp_field > 15 {
            return sign | 0x7E; // unreachable after the clamp to 448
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

/// DeepGEMM's `ceil_to_ue8m0`: the smallest power of two `>= |x|`, computed on the bit
/// pattern, with the biased exponent clamped to `[1, 254]`.
///
/// ```text
/// bits = x.abs().float().view(int32)
/// exp  = ((bits >> 23) & 0xFF) + (bits & 0x7FFFFF != 0)
/// return (exp.clamp(1, 254) << 23).view(float32)
/// ```
///
/// So `0` and every subnormal give `2**-126`, and nothing exceeds `2**127`. (vLLM's
/// float `2**ceil(log2(x))` has no clamp; the rule follows SGLang.)
pub fn ceil_to_ue8m0(x: f32) -> f32 {
    let bits = x.abs().to_bits();
    let mut exp = (bits >> 23) & 0xFF;
    if bits & 0x007F_FFFF != 0 {
        exp += 1;
    }
    f32::from_bits(exp.clamp(1, 254) << 23)
}

/// The UE8M0 byte of a scale (its biased exponent), if the scale is a positive normal
/// power of two.
pub fn ue8m0_byte(scale: f32) -> Option<u8> {
    let bits = scale.to_bits();
    let exp = (bits >> 23) & 0xFF;
    (bits & 0x807F_FFFF == 0 && (1..=254).contains(&exp)).then_some(exp as u8)
}

/// Check `[n, k]` buffers against their lengths.
fn check_len(what: &str, have: usize, need: usize) -> Fp8Result<()> {
    if have == need {
        Ok(())
    } else {
        Err(Fp8Error::Shape(format!("{what} has {have} elements, the shape needs {need}")))
    }
}

/// Visit the block grid of an `[n, k]` tensor: `f(block_row, block_col, rows, cols)`.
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

/// Quantize a row-major `[n, k]` BF16 weight into E4M3 plus one UE8M0 scale per
/// 128x128 block (`scale` is row-major `[ceil(n/128), ceil(k/128)]`, the multiplier:
/// `w ~= e4m3(q) * scale`).
///
/// Bit-exact with `per_block_cast_to_fp8(x, (128, 128), use_ue8m0=True)`; the partial
/// edge blocks behave like the competitor's zero padding (zeros never raise the amax and
/// are cropped away). Refuses non-finite input, where the competitor would produce a NaN
/// scale.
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
        let inv = 1.0f32 / sf; // exact: sf is a power of two in [2**-126, 2**127]
        for r in rows {
            for c in cols.clone() {
                q[r * k + c] = f32_to_e4m3_rne(bf16_to_f32(x[r * k + c]) * inv);
            }
        }
        scale[br * kb + bc] = sf;
    });
    Ok(())
}

/// Dequantize a block-FP8 weight (E4M3 plus an F32 multiplier per 128x128 block) into
/// BF16: `(q.to(float32) * scale).to(bfloat16)`, SGLang's `block_quant_dequant`. The
/// multiply is f32 and the cast to BF16 happens once.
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

/// Requantize a checkpoint FP8 weight with F32 block scales to UE8M0 block scales,
/// through a BF16 intermediate: SGLang's `requant_weight_ue8m0` (the DeepGEMM path of
/// layers 1-77 `o_proj` / `linear_gate`). Lossy: the checkpoint's scales are not powers
/// of two, so the weight is quantized a second time.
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

/// UE8M0 scales packed for DeepGEMM's FP8 GEMM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedUe8m0 {
    /// Storage in memory order: word `g * mn_aligned + r` holds the UE8M0 bytes of
    /// row `r`, K blocks `4g .. 4g + 3` (byte `j` = block `4g + j`, little endian);
    /// rows `mn ..mn_aligned` and blocks past the last are zero.
    pub words: Vec<u32>,
    /// Rows (`n` of the weight).
    pub mn: usize,
    /// Rows padded to the 16-byte TMA alignment (a multiple of 4).
    pub mn_aligned: usize,
    /// Packed words per row: `ceil(ceil(k/128) / 4)`.
    pub k_words: usize,
}

impl PackedUe8m0 {
    /// The logical `[mn, k_words]` int32 view DeepGEMM sees, element `(r, g)`
    /// (strides `(1, mn_aligned)`).
    pub fn at(&self, r: usize, g: usize) -> u32 {
        self.words[g * self.mn_aligned + r]
    }
}

/// Pack the block scales of an `[n, k]` weight into DeepGEMM's MN-major, TMA-aligned
/// UE8M0 layout (`transform_scale_ue8m0(sf, mn=n, block_mn=128)`): every row gets its
/// block row's scales, four K blocks per int32.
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

    /// Port of PyTorch's c10 `fp8e4m3fn_from_fp32_value` (the conversion behind
    /// `.to(torch.float8_e4m3fn)`), to pin [`f32_to_e4m3_rne`] against it.
    fn c10_fp8e4m3fn_from_fp32(f: f32) -> u8 {
        let fp8_max: u32 = 1087 << 20; // 480.0f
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
    fn the_encoder_matches_torch_below_464() {
        // Every code's value, the midpoints between neighbouring codes (ties) and their
        // f32 neighbours, both signs.
        let mut values = Vec::new();
        for code in 0u8..0x7F {
            let v = e4m3_to_f32(code);
            let next = e4m3_to_f32(code + 1);
            let mid = if code + 1 < 0x7F { (v + next) / 2.0 } else { v };
            values.extend([v, mid, f32::from_bits(mid.to_bits() + 1), f32::from_bits(mid.to_bits().saturating_sub(1))]);
        }
        // A dense stride over [0, 464) of f32 bit patterns.
        let top = 464.0f32.to_bits();
        let mut b = 0u32;
        while b < top {
            values.push(f32::from_bits(b));
            b += 4099;
        }
        for x in values.into_iter().filter(|x| x.abs() < 464.0) {
            for s in [x, -x] {
                assert_eq!(f32_to_e4m3_rne(s), c10_fp8e4m3fn_from_fp32(s), "x = {s:e} ({:#010x})", s.to_bits());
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
            assert_eq!(f32_to_e4m3_rne(e4m3_to_f32(code)), code, "code {code:#04x}");
        }
        assert_eq!(e4m3_to_f32(0x7E), FP8_E4M3_MAX);
        assert_eq!(f32_to_e4m3_rne(1.0e6), 0x7E);
    }

    #[test]
    fn ceil_to_ue8m0_follows_the_bitwise_rule() {
        assert_eq!(ceil_to_ue8m0(1.0), 1.0);
        assert_eq!(ceil_to_ue8m0(1.0000001), 2.0);
        assert_eq!(ceil_to_ue8m0(0.75), 1.0);
        assert_eq!(ceil_to_ue8m0(-3.0), 4.0);
        assert_eq!(ceil_to_ue8m0(0.0), pow2(-126));
        assert_eq!(ceil_to_ue8m0(f32::from_bits(1)), pow2(-126)); // subnormal
        assert_eq!(ceil_to_ue8m0(f32::MAX), pow2(127));
        assert_eq!(ceil_to_ue8m0(pow2(127)), pow2(127));
        // The amax floor's scale.
        assert_eq!(ceil_to_ue8m0(AMAX_FLOOR / FP8_E4M3_MAX), pow2(-22));
    }

    #[test]
    fn ue8m0_bytes_are_biased_exponents() {
        assert_eq!(ue8m0_byte(1.0), Some(127));
        assert_eq!(ue8m0_byte(pow2(-126)), Some(1));
        assert_eq!(ue8m0_byte(pow2(127)), Some(254));
        assert_eq!(ue8m0_byte(1.5), None);
        assert_eq!(ue8m0_byte(-1.0), None);
        assert_eq!(ue8m0_byte(0.0), None);
    }

    fn bf16(v: f32) -> u16 {
        f32_to_bf16_rne(v)
    }

    #[test]
    fn a_block_is_scaled_by_its_power_of_two_amax() {
        // One 2x3 block: amax 3.0 -> 3/448 -> 2**-7, values * 128.
        let x: Vec<u16> = [1.0, -3.0, 0.5, 0.0, 2.0, -0.25].iter().map(|&v| bf16(v)).collect();
        let (mut q, mut s) = (vec![0u8; 6], vec![0f32; 1]);
        per_block_cast_to_fp8_ue8m0_host(&x, 2, 3, &mut q, &mut s).unwrap();
        assert_eq!(s, vec![pow2(-7)]);
        let back: Vec<f32> = q.iter().map(|&b| e4m3_to_f32(b) * s[0]).collect();
        assert_eq!(back, vec![1.0, -3.0, 0.5, 0.0, 2.0, -0.25]); // all representable after scaling
    }

    #[test]
    fn an_all_zero_block_takes_the_floor_scale() {
        let x = vec![0u16; 4];
        let (mut q, mut s) = (vec![0xAAu8; 4], vec![0f32; 1]);
        per_block_cast_to_fp8_ue8m0_host(&x, 2, 2, &mut q, &mut s).unwrap();
        assert_eq!((q, s), (vec![0u8; 4], vec![pow2(-22)]));
    }

    #[test]
    fn edge_blocks_are_independent_and_never_saturate() {
        // [130, 260]: grid 2 x 3 with a partial last row and column block. Block b has
        // magnitude 4**b * 2**-8, reached exactly by its first element, so every block
        // gets its own scale.
        let (n, k) = (130, 260);
        let (nb, kb) = scale_grid(n, k);
        assert_eq!((nb, kb), (2, 3));
        let mag = |r: usize, c: usize| pow2(2 * ((r / FP8_BLOCK) * kb + c / FP8_BLOCK) as i32 - 8);
        let mut x: Vec<u16> = (0..n * k).map(|i| bf16(mag(i / k, i % k) * ((i % 97) as f32 - 48.0) / 48.0)).collect();
        for br in 0..nb {
            for bc in 0..kb {
                let (r0, c0) = (br * FP8_BLOCK, bc * FP8_BLOCK);
                x[r0 * k + c0] = bf16(-mag(r0, c0));
            }
        }
        let (mut q, mut s) = (vec![0u8; n * k], vec![0f32; nb * kb]);
        per_block_cast_to_fp8_ue8m0_host(&x, n, k, &mut q, &mut s).unwrap();
        for (i, &code) in q.iter().enumerate() {
            assert!(!e4m3_is_nan(code), "element {i}");
            let (r, c) = (i / k, i % k);
            let sf = s[(r / FP8_BLOCK) * kb + c / FP8_BLOCK];
            assert_eq!(sf, ceil_to_ue8m0(mag(r, c) / FP8_E4M3_MAX));
            // |q| <= 448 by construction; the error is within half an E4M3 step.
            let v = bf16_to_f32(x[i]);
            let err = (e4m3_to_f32(code) * sf - v).abs();
            assert!(err <= v.abs() / 16.0 + sf * pow2(-10), "element {i}: {v} vs {}", e4m3_to_f32(code) * sf);
        }
        let mut sorted = s.clone();
        sorted.sort_by(f32::total_cmp);
        sorted.dedup();
        assert_eq!(sorted.len(), s.len());
    }

    #[test]
    fn shapes_and_non_finite_input_are_refused() {
        let (mut q, mut s) = (vec![0u8; 4], vec![0f32; 1]);
        assert!(matches!(per_block_cast_to_fp8_ue8m0_host(&[0u16; 3], 2, 2, &mut q, &mut s), Err(Fp8Error::Shape(_))));
        let inf = [0u16, 0x7F80, 0, 0];
        assert_eq!(per_block_cast_to_fp8_ue8m0_host(&inf, 2, 2, &mut q, &mut s), Err(Fp8Error::NonFinite { index: 1 }));
        let mut out = vec![0u16; 4];
        assert_eq!(block_dequant_to_bf16_host(&[0, 0, 0x7F, 0], &[1.0], 2, 2, &mut out), Err(Fp8Error::NanCode { index: 2 }));
    }

    #[test]
    fn requant_goes_through_bf16() {
        // A checkpoint block whose F32 scale is not a power of two: the requantized block
        // equals the direct cast of the BF16 dequantization, by definition of the path.
        let (n, k) = (4, 4);
        let q_in: Vec<u8> = (0..16u8).map(|i| i * 7 % 0x7E).collect();
        let scale_in = [0.0123f32];
        let mut bf = vec![0u16; 16];
        block_dequant_to_bf16_host(&q_in, &scale_in, n, k, &mut bf).unwrap();
        let (mut q1, mut s1) = (vec![0u8; 16], vec![0f32; 1]);
        per_block_cast_to_fp8_ue8m0_host(&bf, n, k, &mut q1, &mut s1).unwrap();
        let (mut q2, mut s2) = (vec![0u8; 16], vec![0f32; 1]);
        requant_fp8_ue8m0_via_bf16_host(&q_in, &scale_in, n, k, &mut q2, &mut s2).unwrap();
        assert_eq!((q1, s1), (q2, s2));
        // The BF16 step is a real rounding: 0x0F * 0.0123 is not a BF16 value in f32.
        let f32_value = e4m3_to_f32(q_in[3]) * scale_in[0];
        assert_ne!(bf16_to_f32(f32_to_bf16_rne(f32_value)), f32_value);
    }

    #[test]
    fn packing_is_mn_major_with_four_blocks_per_word() {
        // [130, 640]: block grid 2 x 5 -> 2 words per row, rows padded 130 -> 132.
        let (n, k) = (130, 640);
        let (nb, kb) = scale_grid(n, k);
        let scale: Vec<f32> = (0..nb * kb).map(|i| pow2(i as i32 - 5)).collect();
        let p = pack_ue8m0_mn_major(&scale, n, k).unwrap();
        assert_eq!((p.mn, p.mn_aligned, p.k_words, p.words.len()), (130, 132, 2, 264));
        let byte = |br: usize, j: usize| ue8m0_byte(scale[br * kb + j]).unwrap() as u32;
        for r in [0usize, 127, 128, 129] {
            let br = r / FP8_BLOCK;
            assert_eq!(p.at(r, 0), byte(br, 0) | byte(br, 1) << 8 | byte(br, 2) << 16 | byte(br, 3) << 24, "row {r}");
            assert_eq!(p.at(r, 1), byte(br, 4), "row {r}");
        }
        // Padding rows are zero.
        assert_eq!((p.words[130], p.words[131], p.words[132 + 130], p.words[132 + 131]), (0, 0, 0, 0));
        assert!(matches!(pack_ue8m0_mn_major(&[1.5; 10], n, k), Err(Fp8Error::NotUe8m0 { index: 0, .. })));
    }
}
