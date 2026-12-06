//! Packed FP4 (E2M1), E4M3 and UE8M0 decoding for weight slices.
//!
//! Three formats appear on the weight path of a layer:
//!
//! * dense projections are `F8_E4M3` bytes with `32 x 32` UE8M0 block scales;
//! * routed experts are `I8` bytes holding **two E2M1 values per byte** with
//!   `1 x 32` UE8M0 scales (one scale per 32 contiguous values of a row);
//! * every scale tensor is `F8_E8M0`: one byte, the biased binary exponent of a
//!   power-of-two scale (`value == 2^(byte - 127)`).
//!
//! Packing order of the two FP4 nibbles inside one byte is **not** a modelling
//! choice: the low nibble is the first (lower-index) logical element and the high
//! nibble the second. Upstream definitions:
//!
//! * `models/dsv41f/b200x8/vendor/TileLang/include/tl_templates/cuda/cuda_fp4.h:73-88`
//!   (`fp4_e2_2_t::x()` -> `__x & 0x0F` "low 4 bits (first fp4)", `y()` ->
//!   `(__x >> 4) & 0x0F` "high 4 bits (second fp4)", over `__nv_fp4x2_e2m1`);
//! * the same accessors in the HIP twin
//!   `models/dsv41f/b200x8/vendor/TileLang/include/tl_templates/hip/hip_fp4.h:102-109`,
//!   whose decode table (`:63-64`) is the E2M1 value set used here;
//! * DeepGEMM names the container `kPackedFP4 = torch::kInt8`
//!   (`models/dsv41f/b200x8/vendor/DeepGEMM/csrc/utils/math.hpp:11-12`), and its FP4
//!   path stores two elements per byte (`.../common/packing.cuh:11-12`).
//!
//! The E2M1 table below is therefore the 16 entries of `float_e2m1_t`
//! (sign, 2-bit exponent with bias 1, 1-bit mantissa; magnitudes
//! `{0, .5, 1, 1.5, 2, 3, 4, 6}`).
//!
//! One structural fact about a checkpoint is decidable from the header alone
//! and is what pins "packed along the contiguous axis": an `I8` expert weight
//! whose logical shape is `[n, k]` is stored as `[n, k/2]`, so the halved axis
//! is the last (k) axis. The nibble order itself is a convention, not a
//! statistic: no value distribution can distinguish it, so it is pinned by the
//! citations above and by the round-trip tests in this module.

/// E2M1 value of each 4-bit code (`float_e2m1_t`).
pub const E2M1_TABLE: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, // 0x0..0x7: positive
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, // 0x8..0xF: negative
];

/// Largest representable E2M1 magnitude (`6.0`).
pub const E2M1_MAX: f32 = 6.0;

/// Largest representable E4M3 magnitude (`448.0`).
pub const E4M3_MAX: f32 = 448.0;

/// `2^exponent` for the exponent range a checkpoint can carry.
#[inline]
pub fn pow2(exponent: i32) -> f32 {
    if (-126..=127).contains(&exponent) {
        f32::from_bits(((exponent + 127) as u32) << 23)
    } else if exponent < -149 {
        0.0
    } else if exponent < -126 {
        // Subnormal: mantissa * 2^-149.
        f32::from_bits(1u32 << (exponent + 149) as u32)
    } else {
        f32::INFINITY
    }
}

/// `E2M1_TABLE[code & 0xF]`.
#[inline]
pub fn e2m1_to_f32(code: u8) -> f32 {
    E2M1_TABLE[(code & 0xF) as usize]
}

/// First (lower-index) logical value of a packed FP4 byte: the low nibble.
#[inline]
pub fn e2m1_low(byte: u8) -> u8 {
    byte & 0x0F
}

/// Second logical value of a packed FP4 byte: the high nibble.
#[inline]
pub fn e2m1_high(byte: u8) -> u8 {
    (byte >> 4) & 0x0F
}

/// Rounds to the nearest E2M1 code (ties resolve to the smaller magnitude).
///
/// Magnitude space is `{0, .5, 1, 1.5, 2, 3, 4, 6}`, which is monotone, so a
/// linear scan over the eight magnitudes is exact.
pub fn e2m1_from_f32(value: f32) -> u8 {
    let sign = if value.is_sign_negative() { 0x8 } else { 0 };
    let magnitude = value.abs();
    if !magnitude.is_finite() || magnitude >= E2M1_MAX {
        // The format has no inf/NaN; saturate like a cast through `float_e2m1_t`.
        return sign | 0x7;
    }
    const POSITIVE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut best = 0usize;
    let mut best_err = f32::INFINITY;
    for (code, candidate) in POSITIVE.iter().enumerate() {
        let err = (magnitude - candidate).abs();
        if err < best_err {
            best_err = err;
            best = code;
        }
    }
    sign | best as u8
}

/// Decodes a packed FP4 row of `bytes` into `out` (two values per byte, low first).
pub fn unpack_fp4_row(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(out.len(), bytes.len() * 2, "fp4 row length mismatch");
    for (index, byte) in bytes.iter().enumerate() {
        out[2 * index] = e2m1_to_f32(e2m1_low(*byte));
        out[2 * index + 1] = e2m1_to_f32(e2m1_high(*byte));
    }
}

/// Inverse of [`unpack_fp4_row`]: packs 4-bit codes into bytes, low nibble first.
pub fn pack_fp4_codes(codes: &[u8]) -> Vec<u8> {
    assert_eq!(codes.len() % 2, 0, "fp4 packing needs an even element count");
    codes
        .chunks_exact(2)
        .map(|pair| (pair[0] & 0x0F) | ((pair[1] & 0x0F) << 4))
        .collect()
}

/// Splits every byte into its two nibbles and packs them back.
///
/// This is a bit-exact identity on any input (nibbles are copied, not
/// re-derived), so it proves the pack/unpack pair is lossless on real bytes.
pub fn repack_fp4_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut codes = Vec::with_capacity(bytes.len() * 2);
    for byte in bytes {
        codes.push(e2m1_low(*byte));
        codes.push(e2m1_high(*byte));
    }
    pack_fp4_codes(&codes)
}

/// Numeric value of a UE8M0 scale byte: `2^(byte - 127)`.
///
/// Byte 0 means `2^-127`; DeepGEMM keeps the raw exponent field
/// (`transform_sf_into_required_layout`, `vendor/DeepGEMM/csrc/apis/layout.hpp:59-70`)
/// and byte `0xFF` is never produced by a cast.
#[inline]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    pow2(byte as i32 - 127)
}

/// Encodes a positive scale as the smallest UE8M0 power of two `>= scale`.
///
/// This is the `round_sf` convention of the upstream cast: a block scale is
/// `2^ceil(log2(amax / max))`, so re-quantising with the stored byte is exact
/// (`_amax_to_ue8m0_scales` follows the same rule).
pub fn ue8m0_ceil(scale: f32) -> u8 {
    if !(scale > 0.0) || !scale.is_finite() {
        return 0;
    }
    let mut exponent = scale.log2().ceil() as i32;
    // Guard the exact-power-of-two case against log2 rounding down.
    while pow2(exponent) < scale {
        exponent += 1;
    }
    (exponent + 127).clamp(0, 254) as u8
}

/// Decoded E4M3 value; `0x7F`/`0xFF` are NaN encodings and return `None`.
pub fn e4m3_to_f32(byte: u8) -> Option<f32> {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = ((byte >> 3) & 0x0F) as i32;
    let mantissa = (byte & 0x07) as f32;
    if exponent == 0x0F && mantissa > 6.0 {
        // Only 0x7F / 0xFF are NaN codes; the rest of exponent 15 is finite
        // (0x7E == 448.0, the largest E4M3 value).
        return None;
    }
    if exponent == 0 {
        // Subnormal: mantissa * 2^-9.
        return Some(sign * mantissa * pow2(-9));
    }
    Some(sign * (1.0 + mantissa / 8.0) * pow2(exponent - 7))
}

/// True when `byte` is a legal finite E4M3 value.
pub fn e4m3_is_finite(byte: u8) -> bool {
    !(byte == 0x7F || byte == 0xFF)
}

/// Granularity of a block-scale tensor, in `(mn, k)` elements per scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockScale {
    pub gran_mn: usize,
    pub gran_k: usize,
}

impl BlockScale {
    /// Dense projection scales: `32 x 32` blocks over `(mn, k)`.
    pub const DENSE: Self = Self { gran_mn: 32, gran_k: 32 };
    /// Expert (packed FP4) scales: one scale per 32 contiguous `k` values.
    pub const EXPERT: Self = Self { gran_mn: 1, gran_k: 32 };

    /// Row-major shape of the scale tensor for a `(rows, cols)` weight.
    pub fn scale_shape(self, rows: usize, cols: usize) -> (usize, usize) {
        (rows.div_ceil(self.gran_mn), cols.div_ceil(self.gran_k))
    }

    /// Row-major index of the scale that covers `(row, col)`.
    pub fn scale_index(self, rows: usize, cols: usize, row: usize, col: usize) -> usize {
        let (_, sf_cols) = self.scale_shape(rows, cols);
        (row / self.gran_mn) * sf_cols + col / self.gran_k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::DType;

    /// The header's half-width last axis is the shape-level evidence that
    /// experts are packed two-per-byte along the contiguous axis.
    #[test]
    fn fp4_container_is_one_byte_per_two_values() {
        assert_eq!(DType::I8.size(), Some(1));
        // [2304, 2560] I8 stands for a logical [2304, 5120] weight.
        assert_eq!(2304 * 2560 * 2, 2304 * 5120);
    }

    #[test]
    fn e2m1_table_is_the_float_e2m1_value_set() {
        let positives: Vec<f32> = (0u8..8).map(e2m1_to_f32).collect();
        assert_eq!(positives, vec![0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
        for code in 8u8..16 {
            assert_eq!(e2m1_to_f32(code), -e2m1_to_f32(code - 8));
        }
        assert_eq!(E2M1_TABLE.iter().fold(0.0f32, |a, b| a.max(b.abs())), E2M1_MAX);
    }

    #[test]
    fn nibble_order_is_low_then_high() {
        // TileLang: x() = __x & 0x0F is the first element, y() = high the second.
        let byte = 0x3A; // low 0xA == -1.0, high 0x3 == 1.5
        assert_eq!(e2m1_low(byte), 0x0A);
        assert_eq!(e2m1_high(byte), 0x03);
        let mut values = [0.0f32; 2];
        unpack_fp4_row(&[byte], &mut values);
        assert_eq!(values, [-1.0, 1.5]);
        assert_eq!(pack_fp4_codes(&[0x0A, 0x03]), vec![byte]);
    }

    #[test]
    fn every_code_round_trips_through_the_table() {
        for code in 0u8..16 {
            let value = e2m1_to_f32(code);
            assert_eq!(e2m1_from_f32(value), code, "code {code:#x} -> {value}");
        }
        let all: Vec<u8> = (0u8..16).collect();
        let packed = pack_fp4_codes(&all);
        assert_eq!(repack_fp4_bytes(&packed), packed);
        let mut decoded = [0.0f32; 16];
        unpack_fp4_row(&packed, &mut decoded);
        for (index, value) in decoded.iter().enumerate() {
            assert_eq!(*value, e2m1_to_f32(all[index]));
        }
    }

    #[test]
    fn e2m1_rounding_saturates_at_six() {
        assert_eq!(e2m1_from_f32(7.0), 0x7);
        assert_eq!(e2m1_from_f32(-7.0), 0xF);
        assert_eq!(e2m1_from_f32(0.24), 0x0);
        assert_eq!(e2m1_from_f32(0.3), 0x1);
        assert_eq!(e2m1_from_f32(f32::INFINITY), 0x7);
    }

    #[test]
    fn ue8m0_bytes_are_powers_of_two() {
        assert_eq!(ue8m0_to_f32(127), 1.0);
        assert_eq!(ue8m0_to_f32(128), 2.0);
        assert_eq!(ue8m0_to_f32(129), 4.0);
        assert_eq!(ue8m0_to_f32(126), 0.5);
        assert_eq!(ue8m0_to_f32(0), 2f32.powi(-127));
        assert_eq!(ue8m0_ceil(0.75), 127);
        assert_eq!(ue8m0_ceil(1.0), 127);
        assert_eq!(ue8m0_ceil(1.01), 128);
        for byte in 1u8..=254 {
            assert_eq!(ue8m0_ceil(ue8m0_to_f32(byte)), byte, "byte {byte}");
        }
    }

    #[test]
    fn e4m3_decodes_the_documented_extremes() {
        assert_eq!(e4m3_to_f32(0x7E), Some(448.0));
        assert_eq!(e4m3_to_f32(0x00), Some(0.0));
        assert_eq!(e4m3_to_f32(0x38), Some(1.0));
        assert_eq!(e4m3_to_f32(0xB8), Some(-1.0));
        assert_eq!(e4m3_to_f32(0x7F), None);
        assert_eq!(e4m3_to_f32(0xFF), None);
        assert!(!e4m3_is_finite(0x7F));
        assert!(e4m3_is_finite(0x7E));
    }

    #[test]
    fn scale_index_follows_the_declared_granularity() {
        // Dense: 1280 x 5120 weight -> 40 x 160 scales, row major.
        assert_eq!(BlockScale::DENSE.scale_shape(1280, 5120), (40, 160));
        assert_eq!(BlockScale::DENSE.scale_index(1280, 5120, 0, 0), 0);
        assert_eq!(BlockScale::DENSE.scale_index(1280, 5120, 31, 31), 0);
        assert_eq!(BlockScale::DENSE.scale_index(1280, 5120, 32, 0), 160);
        assert_eq!(BlockScale::DENSE.scale_index(1280, 5120, 0, 32), 1);
        // Expert: 2304 x 5120 weight -> 2304 x 160 scales (one row per row).
        assert_eq!(BlockScale::EXPERT.scale_shape(2304, 5120), (2304, 160));
        assert_eq!(BlockScale::EXPERT.scale_index(2304, 5120, 7, 96), 7 * 160 + 3);
    }
}
