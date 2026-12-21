//! The MXFP8 activation rule of the competitor's quantizer (FlashInfer 0.7.2 CuTe DSL
//! `MXFP8QuantizeLinearKernel`, linear scale layout), as host code.
//!
//! The MoE input of every routed layer goes through that kernel on the device: the engine launches the
//! competitor's cubin, never a quantizer of its own. This module is the host statement of the rule the
//! cubin implements, used by the fake device and by the tests that pin the two places where it differs
//! from the quantizer of the DSV4 line (the engine's starting point):
//! - a block whose amax is 0 (all +-0) gets scale byte **0**, not 127;
//! - scale byte 0 means inverse scale **0**: for 0 < amax <= 448 * 2^-127 (about 2.633e-36) every
//!   quantized value is a signed zero;
//! - the target `amax * fl32(1/448)` is an IEEE multiply that keeps subnormal results (no flush to zero),
//!   so the 127 bf16 amax values 0x0461..0x04df get byte 1, not 0.
//!
//! Per 32-element block of a row: `amax = max |x|` ignoring NaN (NaN only when every element is NaN);
//! `target = amax * fl32(1/448)`; byte = 0 when `target <= 0`, else the biased exponent of `target`
//! plus 1 when its mantissa is nonzero (no bump for a subnormal target with mantissa <= 0x400000),
//! clamped to 254; inverse scale = 0 for byte 0, else the float with exponent field `max(254 - byte, 0)`;
//! each element `q = e4m3_satfinite_rne(clamp(x * inv, -448, 448))`, where the clamp returns the bound
//! for a NaN product.

use super::num::{bf16_to_f32, f32_to_e4m3, E4M3_MAX, INV_448};

/// Elements per scale byte.
pub const MX_BLOCK: usize = 32;

/// The scale byte of a block with maximum magnitude `amax` (NaN for an all-NaN block).
pub fn scale_byte(amax: f32) -> u8 {
    let target = amax * INV_448;
    // `setp.le.f32` is false for NaN, so an all-NaN block takes the exponent path (255 + bump -> 254).
    if target <= 0.0 {
        return 0;
    }
    let bits = target.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let man = bits & 0x7F_FFFF;
    let bump = u32::from(man != 0 && !(exp == 0 && man <= 0x40_0000));
    (exp + bump).min(254) as u8
}

/// The inverse scale the kernel multiplies by for scale byte `byte`.
pub fn inverse_scale(byte: u8) -> f32 {
    if byte == 0 {
        return 0.0;
    }
    f32::from_bits(254u32.saturating_sub(byte as u32) << 23)
}

/// One element: `cvt.rn.satfinite.e4m3(clamp(x * inv, -448, 448))`, the clamp ignoring a NaN product.
pub fn quantize_element(x: f32, inv: f32) -> u8 {
    let y = x * inv;
    // PTX min/max return the non-NaN operand: a NaN product becomes min(NaN, 448) = 448.
    let y = if y.is_nan() { E4M3_MAX } else { y.clamp(-E4M3_MAX, E4M3_MAX) };
    f32_to_e4m3(y)
}

/// Quantize one bf16 row (length a multiple of 32): e4m3 bytes and one scale byte per 32 elements.
pub fn quantize_row(row: &[u16]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(row.len() % MX_BLOCK, 0, "MXFP8 rows are whole 32-element blocks");
    let mut q = Vec::with_capacity(row.len());
    let mut sf = Vec::with_capacity(row.len() / MX_BLOCK);
    for block in row.chunks_exact(MX_BLOCK) {
        let mut amax = f32::NAN;
        for &b in block {
            let v = bf16_to_f32(b).abs();
            // fmax semantics: NaN loses against a number.
            amax = if amax.is_nan() { v } else if v.is_nan() { amax } else { amax.max(v) };
        }
        let byte = scale_byte(amax);
        let inv = inverse_scale(byte);
        sf.push(byte);
        q.extend(block.iter().map(|&b| quantize_element(bf16_to_f32(b), inv)));
    }
    (q, sf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DSV4 line's byte rule: 127 for a non-positive amax; else ceil(log2(amax / 448)) + 127,
    /// clamped to [0, 254].
    fn engine_byte(amax: f32) -> u8 {
        if amax.is_nan() || amax <= 0.0 {
            return 127;
        }
        let target = amax / 448.0;
        if target.is_nan() || target <= 0.0 {
            return 0;
        }
        let e = (target as f64).log2().ceil() as i64 + 127;
        e.clamp(0, 254) as u8
    }

    #[test]
    fn zero_block_gets_byte_zero_and_signed_zeros() {
        let row: Vec<u16> = (0..32).map(|i| if i % 2 == 0 { 0x0000 } else { 0x8000 }).collect();
        let (q, sf) = quantize_row(&row);
        assert_eq!(sf, vec![0]);
        for (i, &b) in q.iter().enumerate() {
            assert_eq!(b, if i % 2 == 0 { 0x00 } else { 0x80 });
        }
    }

    #[test]
    fn tiny_amax_gets_inverse_zero() {
        // bf16 0x0460 is the largest amax with byte 0; every value of the block becomes a signed zero.
        assert_eq!(scale_byte(bf16_to_f32(0x0460)), 0);
        let mut row = vec![0x0001u16; 32];
        row[3] = 0x8460;
        let (q, sf) = quantize_row(&row);
        assert_eq!(sf, vec![0]);
        assert_eq!(q[0], 0x00);
        assert_eq!(q[3], 0x80);
    }

    #[test]
    fn subnormal_targets_are_kept() {
        // 0x0461..0x04df give a subnormal target; IEEE keeps it, so the byte is 1 (an FTZ multiply would
        // give 0 for all 127 of them).
        let mut count = 0;
        for bits in 0x0461u16..=0x04DF {
            let amax = bf16_to_f32(bits);
            let target = amax * INV_448;
            assert!(target > 0.0 && target.to_bits() >> 23 == 0, "target subnormal");
            assert_eq!(scale_byte(amax), 1, "amax {bits:#06x}");
            count += 1;
        }
        assert_eq!(count, 127);
    }

    #[test]
    fn positive_bytes_match_the_ceil_rule_exhaustively() {
        // Every positive finite bf16 amax: the byte equals the DSV4 ceil-log2 rule (0 of 32,639 differ).
        let mut n = 0;
        for bits in 1u16..0x7F80 {
            let amax = bf16_to_f32(bits);
            assert_eq!(scale_byte(amax), engine_byte(amax), "amax {bits:#06x}");
            n += 1;
        }
        assert_eq!(n, 32639);
        // Byte of the bf16 maximum.
        assert_eq!(scale_byte(bf16_to_f32(0x7F7F)), 247);
    }

    #[test]
    fn non_finite_blocks() {
        assert_eq!(scale_byte(f32::INFINITY), 254);
        assert_eq!(scale_byte(f32::NAN), 254);
        assert_eq!(inverse_scale(254), 0.0);
        let mut row = vec![0x3F80u16; 32];
        row[0] = 0x7FC0;
        let (q, _) = quantize_row(&row);
        assert_eq!(q[0], 0x7E, "a NaN element becomes +448");
        let (q, sf) = quantize_row(&[0x7FC0u16; 32]);
        assert_eq!(sf, vec![254]);
        assert!(q.iter().all(|&b| b == 0x7E));
    }

    #[test]
    fn values_equal_division_by_the_power_of_two_scale() {
        for byte in 1u8..=247 {
            let scale = f32::from_bits((byte as u32) << 23);
            let inv = inverse_scale(byte);
            for bits in (0u16..0x7F80).step_by(97) {
                let x = bf16_to_f32(bits);
                if x / scale > 448.0 {
                    continue;
                }
                assert_eq!(quantize_element(x, inv), f32_to_e4m3(x / scale), "byte {byte} x {bits:#06x}");
            }
        }
    }
}
