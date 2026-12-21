//! The attention value scale `v * 0.707` (ATen semantics on bf16), `cuda/mimo26f_v_scale.cu`.

use core::ffi::c_void;

#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn mimo26f_v_scale(stream: *mut c_void, src: *const c_void, src_stride: i64, dst: *mut c_void, rows: i64, cols: i64) -> i32;
}

/// Launches `dst[r, c] = bf16(f32(src[r * src_stride + c]) * f32(0.707))` on `stream`; `dst` is a
/// contiguous `[rows, cols]` bf16 buffer.
///
/// # Safety
/// `src` must be readable for `rows` rows of `cols` bf16 values `src_stride` elements apart and `dst`
/// writable for `rows * cols` values, both on the current device, alive until the launch completes.
pub unsafe fn v_scale(stream: *mut c_void, src: u64, src_stride: i64, dst: u64, rows: i64, cols: i64) -> Result<(), &'static str> {
    if src == 0 || dst == 0 || rows < 1 || cols < 1 || src_stride < cols {
        return Err("v_scale: empty shape, null pointer or a stride narrower than the row");
    }
    #[cfg(not(mimo26f_no_cuda))]
    {
        let ok = unsafe { mimo26f_v_scale(stream, src as *const c_void, src_stride, dst as *mut c_void, rows, cols) };
        if ok == 1 {
            Ok(())
        } else {
            Err("v_scale: launch failed")
        }
    }
    #[cfg(mimo26f_no_cuda)]
    {
        let _ = stream;
        Err("v_scale: no device in the declarations-only build")
    }
}
