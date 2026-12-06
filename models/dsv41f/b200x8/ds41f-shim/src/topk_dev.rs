//! The device top-k (a separate symbol from the host-oracle `topk_f32`).
//!
//! Contract: `csrc/d41f_abi_topk_dev.h`. The arithmetic is the host oracle's
//! verbatim (k strictly-greater scans, lower index on an exact tie); the point
//! is that a captured decode step selects blocks and tokens where the scores
//! are, instead of reading the score row back.

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

extern "C" {
    fn d41f_topk_f32_device(scores: *const Tensor, values: *mut Tensor, indices: *mut Tensor,
                            k: i32, stream: *mut c_void) -> i32;
    fn d41f_topk_f32_device_dispatch_kind() -> i32;
}

/// Whether the compiled device body is linked (`1`) or the host oracle (`0`).
pub fn dispatch_kind() -> i32 {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    unsafe { d41f_topk_f32_device_dispatch_kind() }
}

/// The top-k of `k` over a 1-D f32 row, on the device.
///
/// # Safety
///
/// The three descriptors must point at live device storage that outlives the call
/// on `stream`; the entry validates them before it writes and retains no pointer.
pub unsafe fn topk_f32_device(
    scores: *const Tensor,
    values: *mut Tensor,
    indices: *mut Tensor,
    k: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: the callers pass live descriptors; the entry validates them before
    // it writes and does not retain the pointers.
    unsafe { d41f_topk_f32_device(scores, values, indices, k, stream) }
}
