//! R3 FP4 stage A: bindings of `cuda/pro_r3_fp4_quant.cu`, BF16 activations to
//! packed MXFP4 (E2M1 codes two per byte, UE8M0 scale per row and 32 columns as
//! MN-major packed words `[cols / 128][align4(rows)]`), plus the host reference
//! used by the start-up check and the weight conversion.

use crate::DeviceBuf;
use std::ffi::c_void;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_r3_fp4_quant(
        input: *const c_void, codes: *mut c_void, scales: *mut c_void, rows: u32, cols: u32, tma_rows: u32,
        stream: *mut c_void,
    ) -> i32;
}

/// Byte extents of (codes, scales) for `rows x cols`.
pub fn bytes(rows: usize, cols: usize) -> (usize, usize) {
    (rows * cols / 2, cols / 128 * rows.div_ceil(4) * 4 * 4)
}

/// DeepGEMM `ceil_to_ue8m0(max(amax, 1e-4) / 6)` as a biased exponent byte.
pub fn ue8m0_exponent(amax: f32) -> u8 {
    let bits = (amax.max(1e-4) / 6.0).to_bits();
    (((bits >> 23) & 0xff) as i32 + i32::from(bits & 0x7f_ffff != 0)).clamp(1, 254) as u8
}

/// DeepGEMM `_quantize_to_fp4_e2m1` code (sign in bit 3) of `x` at 2^(exponent - 127).
pub fn e2m1_code(x: f32, exponent: u8) -> u8 {
    let ax = x.abs() * f32::from_bits((254 - exponent as u32) << 23);
    let mut code = 0u8;
    for (boundary, round_up) in [(0.25, false), (0.75, true), (1.25, false), (1.75, true), (2.5, false), (3.5, true), (5.0, false)] {
        if if round_up { ax >= boundary } else { ax > boundary } {
            code += 1;
        }
    }
    if x < 0.0 && code != 0 { code | 8 } else { code }
}

/// Host reference: one row of `cols` values -> (packed codes `cols / 2`, exponents `cols / 32`).
pub fn reference_row(values: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let mut codes = Vec::with_capacity(values.len() / 2);
    let mut exponents = Vec::with_capacity(values.len() / 32);
    for chunk in values.chunks(32) {
        let exponent = ue8m0_exponent(chunk.iter().fold(0f32, |m, v| m.max(v.abs())));
        exponents.push(exponent);
        codes.extend(chunk.chunks(2).map(|pair| e2m1_code(pair[0], exponent) | (e2m1_code(pair[1], exponent) << 4)));
    }
    (codes, exponents)
}

/// Enqueue the quantization of `rows` BF16 rows of `cols` (row stride `cols`) on `stream`.
///
/// # Safety
/// All buffers stay resident until `stream` has executed the launch.
pub unsafe fn enqueue(
    input: &DeviceBuf, codes: &mut DeviceBuf, scales: &mut DeviceBuf, rows: usize, cols: usize, stream: *mut c_void,
) -> Result<(), String> {
    let (code_bytes, scale_bytes) = bytes(rows, cols);
    if rows == 0 || rows > u32::MAX as usize || cols == 0 || cols % 128 != 0 || input.bytes() < rows * cols * 2
        || codes.bytes() < code_bytes || scales.bytes() < scale_bytes
        || [input, &*codes, &*scales].iter().any(|b| b.is_pinned())
    {
        return Err("Pro R3 FP4 activation quant operands differ".into());
    }
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro R3 FP4 activation quant requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        ig_pro_r3_fp4_quant(
            input.ptr(), codes.ptr_mut(), scales.ptr_mut(), rows as u32, cols as u32, (rows.div_ceil(4) * 4) as u32,
            stream,
        )
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 FP4 activation quant CUDA status {code}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_matches_deepgemm_boundaries_and_scale() {
        // amax 6.0 -> scale 1.0 (exponent 127); amax just above 6 -> scale 2.
        assert_eq!(ue8m0_exponent(6.0), 127);
        assert_eq!(ue8m0_exponent(6.0001), 128);
        assert_eq!(ue8m0_exponent(0.0), ue8m0_exponent(1e-4));
        // Grid {0, .5, 1, 1.5, 2, 3, 4, 6}; ties: 0.25 -> 0, 0.75 -> 1.0, 1.25 -> 1.0, 1.75 -> 2.0, 2.5 -> 2, 3.5 -> 4, 5 -> 4.
        for (x, code) in [(0.25, 0), (0.26, 1), (0.75, 2), (1.25, 2), (1.75, 4), (2.5, 4), (3.5, 6), (5.0, 6), (5.1, 7), (9.0, 7)] {
            assert_eq!(e2m1_code(x, 127), code, "x {x}");
            assert_eq!(e2m1_code(-x, 127), if code == 0 { 0 } else { code | 8 }, "x -{x}");
        }
        let row: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.37).collect();
        let (codes, exponents) = reference_row(&row);
        assert_eq!((codes.len(), exponents.len()), (32, 2));
        assert_eq!(codes[0] & 0xf, e2m1_code(row[0], exponents[0]));
        assert_eq!(codes[0] >> 4, e2m1_code(row[1], exponents[0]));
    }
}
