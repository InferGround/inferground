//! R3-2b: bindings of `cuda/pro_r3_rope_woa.cu`, the attention output inverse
//! RoPE folded into the WoA FP8 activation quant.
//!
//! The input is the un-rotated attention output `[rows, 16 * 4096]` BF16 (row
//! stride in elements); the rope dims are the last 64 of every 512-dim head,
//! paired (real, imag) as in SGLang's `deepseek_rope_kernel<inverse>`. Codes
//! `[rows, 16, 4096]` E4M3 and UE8M0 scales `[16][8][align4(rows)]` (four per
//! int32) are byte-identical to the unfused rope + `fp8_wo_a_group_major_quant`.

use crate::DeviceBuf;
use std::ffi::c_void;

pub const GROUPS: usize = 16;
pub const GROUP_HIDDEN: usize = 4096;
pub const INPUT_COLS: usize = GROUPS * GROUP_HIDDEN;
pub const HEAD_DIM: usize = 512;
pub const ROPE_DIM: usize = 64;
const TILE: usize = 128;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_r3_rope_woa_quant(
        input: *const c_void, input_stride: i64, codes: *mut c_void, scales: *mut c_void, rotary: *const c_void,
        positions: *const c_void, rows: u32, pdl: i32, stream: *mut c_void,
    ) -> i32;
}

pub fn aligned_rows(rows: usize) -> usize {
    rows.div_ceil(4) * 4
}

/// Byte extents of (codes, scales) for `rows`.
pub fn output_bytes(rows: usize) -> (usize, usize) {
    (rows * INPUT_COLS, GROUPS * (GROUP_HIDDEN / TILE / 4) * aligned_rows(rows) * 4)
}

fn disjoint(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 + a.1 <= b.0 || b.0 + b.1 <= a.0
}

/// Checks the geometry the kernel relies on; returns the input byte extent.
pub fn check_geometry(
    rows: usize, input_stride: usize, input: (usize, usize), codes: (usize, usize), scales: (usize, usize),
    rotary_bytes: usize, rotary_rows: usize, positions_bytes: usize,
) -> Result<(), String> {
    if rows == 0 || rows > u32::MAX as usize || input_stride < INPUT_COLS || input_stride % 8 != 0 {
        return Err("Pro R3 rope WoA quant needs rows and a 16-byte aligned stride of at least 65536".into());
    }
    let input_extent = ((rows - 1) * input_stride + INPUT_COLS) * 2;
    let (codes_extent, scales_extent) = output_bytes(rows);
    if input.1 < input_extent || codes.1 < codes_extent || scales.1 < scales_extent
        || positions_bytes < rows * 8 || rotary_rows == 0 || rotary_bytes < rotary_rows * ROPE_DIM * 4
    {
        return Err("Pro R3 rope WoA quant operand extents differ".into());
    }
    if [input.0, codes.0, scales.0].iter().any(|&address| address == 0 || address % 16 != 0) {
        return Err("Pro R3 rope WoA quant needs 16-byte aligned operands".into());
    }
    let (input, codes, scales) = ((input.0, input_extent), (codes.0, codes_extent), (scales.0, scales_extent));
    if !disjoint(input, codes) || !disjoint(input, scales) || !disjoint(codes, scales) {
        return Err("Pro R3 rope WoA quant operands overlap".into());
    }
    Ok(())
}

/// Enqueue the fused rotation and quant of `rows` attention output rows.
///
/// # Safety
/// Every buffer stays resident (and, under graph capture, at a fixed address)
/// until `stream` has executed the launch; `positions` holds `rows` int64
/// positions below `rotary_rows`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn enqueue(
    input: &DeviceBuf, input_stride: usize, codes: &mut DeviceBuf, scales: &mut DeviceBuf, rotary: &DeviceBuf,
    rotary_rows: usize, positions: &DeviceBuf, rows: usize, pdl: bool, stream: *mut c_void,
) -> Result<(), String> {
    if stream.is_null() || [&*input, &*codes, &*scales, rotary, positions].iter().any(|b| b.is_pinned()) {
        return Err("Pro R3 rope WoA quant needs device-resident operands and a stream".into());
    }
    check_geometry(
        rows, input_stride, (input.ptr() as usize, input.bytes()), (codes.ptr() as usize, codes.bytes()),
        (scales.ptr() as usize, scales.bytes()), rotary.bytes(), rotary_rows, positions.bytes(),
    )?;
    #[cfg(ig_no_cuda)]
    return { let _ = pdl; Err("Pro R3 rope WoA quant requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        ig_pro_r3_rope_woa_quant(
            input.ptr(), input_stride as i64, codes.ptr_mut(), scales.ptr_mut(), rotary.ptr(), positions.ptr(),
            rows as u32, pdl as i32, stream,
        )
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 rope WoA quant CUDA status {code}")),
    }
}

/// Host reference of the fused operator for one row (tests and probes):
/// rotates the rope pairs like the upstream inverse kernel, rounds to BF16,
/// then quantizes every 128-column tile like the upstream WoA quant.
/// Returns (codes, per-tile UE8M0 exponents).
pub fn reference_row(row: &[u16], freqs: &[f32]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(row.len(), INPUT_COLS);
    assert_eq!(freqs.len(), ROPE_DIM);
    let bf = |bits: u16| f32::from_bits((bits as u32) << 16);
    let mut values: Vec<f32> = row.iter().map(|&b| bf(b)).collect();
    for head in 0..INPUT_COLS / HEAD_DIM {
        let base = head * HEAD_DIM + HEAD_DIM - ROPE_DIM;
        for pair in 0..ROPE_DIM / 2 {
            let (x_real, x_imag) = (values[base + 2 * pair], values[base + 2 * pair + 1]);
            let (f_real, f_imag) = (freqs[2 * pair], freqs[2 * pair + 1]);
            values[base + 2 * pair] = round_bf16(x_real.mul_add(f_real, x_imag * f_imag));
            values[base + 2 * pair + 1] = round_bf16(x_imag.mul_add(f_real, -(x_real * f_imag)));
        }
    }
    let mut codes = Vec::with_capacity(INPUT_COLS);
    let mut exponents = Vec::with_capacity(INPUT_COLS / TILE);
    for tile in values.chunks(TILE) {
        let amax = tile.iter().fold(1e-10f32, |m, v| m.max(v.abs()));
        let bits = (amax * (1.0 / 448.0)).to_bits();
        let exponent = ((bits >> 23) & 0xff) + u32::from(bits & 0x7f_ffff != 0);
        let scale = f32::from_bits((254 - exponent) << 23);
        exponents.push(exponent as u8);
        codes.extend(tile.iter().map(|v| e4m3((v * scale).clamp(-448.0, 448.0))));
    }
    (codes, exponents)
}

fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
    f32::from_bits(rounded)
}

/// Round-to-nearest-even E4M3 (finite input already clamped to +-448).
fn e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    // Subnormal step 2^-9; normal exponents 1..=15 with bias 7, three mantissa bits.
    let e = a.log2().floor().max(-6.0) as i32;
    let step = 2f32.powi(e - 3);
    let mut q = (a / step).round_ties_even() * step;
    if q > 448.0 {
        q = 448.0;
    }
    if q == 0.0 {
        return sign;
    }
    let qe = q.log2().floor() as i32;
    if qe < -6 {
        return sign | (q / 2f32.powi(-9)) as u8;
    }
    let mantissa = ((q / 2f32.powi(qe) - 1.0) * 8.0).round() as u8;
    sign | (((qe + 7) as u8) << 3) | mantissa
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extents_and_geometry() {
        assert_eq!(output_bytes(64), (64 * 65536, 16 * 8 * 64 * 4));
        assert_eq!(output_bytes(8192), (512 << 20, 4 << 20));
        assert_eq!(output_bytes(5).1, 16 * 8 * 8 * 4);
        let (c, s) = output_bytes(64);
        let input = (0x1000_0000, 64 * INPUT_COLS * 2);
        let ok = |stride, i, cd, sc| check_geometry(64, stride, i, cd, sc, 65536 * 256, 65536, 512);
        assert!(ok(INPUT_COLS, input, (0x2000_0000, c), (0x3000_0000, s)).is_ok());
        assert!(ok(INPUT_COLS + 4, input, (0x2000_0000, c), (0x3000_0000, s)).is_err());
        assert!(ok(INPUT_COLS, input, (0x1000_0010, c), (0x3000_0000, s)).is_err());
        assert!(ok(INPUT_COLS, input, (0x2000_0008, c), (0x3000_0000, s)).is_err());
        assert!(check_geometry(64, INPUT_COLS, input, (0x2000_0000, c), (0x3000_0000, s), 1024, 65536, 512).is_err());
        assert!(check_geometry(64, INPUT_COLS, input, (0x2000_0000, c), (0x3000_0000, s), 65536 * 256, 65536, 504).is_err());
        assert!(check_geometry(0, INPUT_COLS, input, (0x2000_0000, c), (0x3000_0000, s), 65536 * 256, 65536, 512).is_err());
    }

    #[test]
    fn e4m3_matches_known_codes() {
        assert_eq!(e4m3(0.0), 0x00);
        assert_eq!(e4m3(1.0), 0x38);
        assert_eq!(e4m3(-1.0), 0xb8);
        assert_eq!(e4m3(448.0), 0x7e);
        assert_eq!(e4m3(2f32.powi(-9)), 0x01);
        assert_eq!(e4m3(1.0625), 0x38); // tie to even
        assert_eq!(e4m3(1.1875), 0x3a); // tie to even (1.125 -> 1.25)
    }

    #[test]
    fn rotation_touches_only_the_rope_half_of_each_heads_last_tile() {
        let row: Vec<u16> = (0..INPUT_COLS).map(|i| 0x3f80 + (i % 7) as u16).collect();
        let identity: Vec<f32> = (0..ROPE_DIM).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
        let quarter: Vec<f32> = (0..ROPE_DIM).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
        let (plain, plain_scales) = reference_row(&row, &identity);
        let (turned, turned_scales) = reference_row(&row, &quarter);
        assert_eq!(plain_scales, turned_scales);
        // Identity frequencies leave the row as it was; a quarter turn (inverse)
        // maps each rope pair (re, im) to (im, -re) and nothing else moves.
        for i in 0..INPUT_COLS {
            if i % HEAD_DIM < HEAD_DIM - ROPE_DIM {
                assert_eq!(plain[i], turned[i], "column {i}");
            } else if i % 2 == 0 {
                assert_eq!(turned[i], plain[i + 1], "column {i}");
                assert_eq!(turned[i + 1], plain[i] ^ 0x80, "column {}", i + 1);
            }
        }
    }
}
