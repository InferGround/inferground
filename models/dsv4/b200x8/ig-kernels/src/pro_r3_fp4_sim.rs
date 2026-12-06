//! R3 FP4 accuracy simulation for activations: bindings of `cuda/pro_r3_fp4_sim.cu`
//! (measurement only). Rewrites FP8 activations in place to FP4-representable
//! values: E4M3 codes `[rows, cols]`, UE8M0 scales as MN-major packed words
//! `[cols / 128 / 4][align4(rows)]` (byte `block % 4`).

use crate::DeviceBuf;
use std::ffi::c_void;

#[cfg(not(ig_no_cuda))]
extern "C" {
    fn ig_pro_r3_fp4_sim_rows(
        codes: *mut c_void, scales: *mut c_void, rows: u32, cols: u32, tma_rows: u32, stream: *mut c_void,
    ) -> i32;
}

/// Byte extents of (codes, scales) for `rows x cols`.
pub fn bytes(rows: usize, cols: usize) -> (usize, usize) {
    (rows * cols, (cols / 128).div_ceil(4) * rows.div_ceil(4) * 4 * 4)
}

/// Enqueue the in-place rewrite on `stream`.
///
/// # Safety
/// Both buffers stay resident until `stream` has executed the launch, and no
/// other stream touches them meanwhile.
pub unsafe fn enqueue_rows(
    codes: &mut DeviceBuf, scales: &mut DeviceBuf, rows: usize, cols: usize, stream: *mut c_void,
) -> Result<(), String> {
    let (code_bytes, scale_bytes) = bytes(rows, cols);
    if rows == 0 || rows > u32::MAX as usize || cols == 0 || cols % 128 != 0 || codes.bytes() < code_bytes
        || scales.bytes() < scale_bytes || codes.is_pinned() || scales.is_pinned()
    {
        return Err("Pro R3 FP4 activation simulation operands differ".into());
    }
    #[cfg(ig_no_cuda)]
    return { let _ = stream; Err("Pro R3 FP4 activation simulation requires a CUDA build".into()) };
    #[cfg(not(ig_no_cuda))]
    match unsafe {
        ig_pro_r3_fp4_sim_rows(
            codes.ptr_mut(), scales.ptr_mut(), rows as u32, cols as u32, (rows.div_ceil(4) * 4) as u32, stream,
        )
    } {
        0 => Ok(()),
        code => Err(format!("Pro R3 FP4 activation simulation CUDA status {code}")),
    }
}
