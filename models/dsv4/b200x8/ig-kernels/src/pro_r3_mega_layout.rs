//! R3 9.25: bindings of `cuda/pro_r3_mega_layout.cu`, the in-place weight
//! layouts of the FlashMLA fused prefill attention.
//!
//! WQ_B: 65536 output rows (128 heads x 512 dims) permuted in 16-row segments,
//! natural segment `h * 32 + c` <-> mega segment `c * 128 + h`, so the DeepGEMM
//! output is the fused kernel's permuted Q (`[32][128][16]` per token). WoA:
//! every 4096-byte FP8 row permuted in 32-byte pieces, natural `head * 16 +
//! chunk` <-> mega `chunk * 8 + head` (the fused kernel's interleaved output).

use crate::DeviceBuf;
use std::ffi::c_void;

pub const Q_HEADS: usize = 128;
pub const Q_SEGMENTS: usize = 32;
pub const Q_ROWS: usize = Q_HEADS * Q_SEGMENTS * 16;
pub const WOA_ROW_BYTES: usize = 4096;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_r3_q_b_rows(
        src: *const c_void, dst: *mut c_void, row_bytes: u32, planes: u32, plane_bytes: u64, inverse: i32,
        stream: *mut c_void,
    ) -> i32;
    fn ig_pro_r3_woa_columns(weight: *mut c_void, rows: u32, inverse: i32, stream: *mut c_void) -> i32;
}

/// Mega row of natural WQ_B row `row` (`inverse` maps back).
pub fn q_b_row(row: usize, inverse: bool) -> usize {
    let (segment, lane) = (row / 16, row % 16);
    let out = if inverse {
        let (c, h) = (segment / Q_HEADS, segment % Q_HEADS);
        h * Q_SEGMENTS + c
    } else {
        let (h, c) = (segment / Q_SEGMENTS, segment % Q_SEGMENTS);
        c * Q_HEADS + h
    };
    out * 16 + lane
}

/// Mega 32-byte piece of natural WoA piece `piece` within a row (`inverse` maps back).
pub fn woa_piece(piece: usize, inverse: bool) -> usize {
    if inverse { (piece % 8) * 16 + piece / 8 } else { (piece % 16) * 8 + piece / 16 }
}

/// Enqueue `dst[planes][rows] = permute(src)` for WQ_B rows of `row_bytes`.
///
/// # Safety
/// `src` and `dst` are distinct live device allocations of at least
/// `planes * plane_bytes`, kept until `stream` has executed the launch.
pub unsafe fn enqueue_q_b_rows(
    src: &DeviceBuf, dst: &mut DeviceBuf, row_bytes: usize, planes: usize, plane_bytes: usize, inverse: bool,
    stream: *mut c_void,
) -> Result<(), String> {
    let total = planes.checked_mul(plane_bytes).ok_or("WQ_B layout extent overflows")?;
    if row_bytes == 0 || (16 * row_bytes) % 16 != 0 || plane_bytes < Q_ROWS * row_bytes || plane_bytes % 16 != 0
        || src.bytes() < total || dst.bytes() < total || src.ptr() == dst.ptr() as *const c_void
        || src.is_pinned() || dst.is_pinned()
    {
        return Err("Pro R3 WQ_B layout operands differ".into());
    }
    #[cfg(ig_no_cuda)]
    return { let _ = (inverse, stream); Err("Pro R3 WQ_B layout requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        ig_pro_r3_q_b_rows(
            src.ptr(), dst.ptr_mut(), row_bytes as u32, planes as u32, plane_bytes as u64, inverse as i32, stream,
        )
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 WQ_B layout CUDA status {code}")),
    }
}

/// Enqueue the in-place WoA column permutation of `rows` 4096-byte rows.
///
/// # Safety
/// `weight` stays live until `stream` has executed the launch and no other
/// stream reads it meanwhile.
pub unsafe fn enqueue_woa_columns(weight: &mut DeviceBuf, rows: usize, inverse: bool, stream: *mut c_void)
    -> Result<(), String>
{
    if rows == 0 || rows > u32::MAX as usize || weight.bytes() < rows * WOA_ROW_BYTES || weight.is_pinned() {
        return Err("Pro R3 WoA layout operands differ".into());
    }
    #[cfg(ig_no_cuda)]
    return { let _ = (inverse, stream); Err("Pro R3 WoA layout requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    match unsafe { ig_pro_r3_woa_columns(weight.ptr_mut(), rows as u32, inverse as i32, stream) } {
        0 => Ok(()),
        code => Err(format!("Pro R3 WoA layout CUDA status {code}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_b_rows_match_flashmla_permute_q_b_proj() {
        // FlashMLA: out_row = d % 16 + h * 16 + (d / 16) * (h_q * 16) for row = h * 512 + d.
        for row in (0..Q_ROWS).step_by(7).chain([0, 15, 16, 511, 512, Q_ROWS - 1]) {
            let (h, d) = (row / 512, row % 512);
            let expected = d % 16 + h * 16 + (d / 16) * (Q_HEADS * 16);
            assert_eq!(q_b_row(row, false), expected);
            assert_eq!(q_b_row(expected, true), row);
        }
    }

    #[test]
    fn woa_pieces_match_interleave_output_columns() {
        // SGLang: w.view(..., 8, 16, 32).transpose(-3, -2): natural (head, chunk) -> (chunk, head).
        let mut seen = [false; 128];
        for piece in 0..128 {
            let (head, chunk) = (piece / 16, piece % 16);
            let out = woa_piece(piece, false);
            assert_eq!(out, chunk * 8 + head);
            assert_eq!(woa_piece(out, true), piece);
            seen[out] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }
}
