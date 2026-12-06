//! The bf16 -> f32 widening where the bytes are.
//!
//! Contract and semantics: `csrc/d41f_abi_bf16cast.h`. The compressor's two
//! projections (wgate, wkv) write bf16 rows and the compressor entry that
//! consumes them takes f32; the widening is `bits << 16`, exact for every value,
//! so this entry's output is byte-identical to the host oracle's. It exists so
//! the decode step's widening is a graph node instead of a read-back, which a
//! captured step cannot hold.
//!
//! Two bodies exist and a build links exactly one: the host oracle in
//! `csrc/bf16_to_f32_ops.cpp` and the grid-stride launcher in
//! `csrc/cuda/bf16_to_f32_cuda.cu`. [`dispatch_kind`] reports which one this
//! build linked.

use core::ffi::c_void;

use ds41f_sys::abi::Tensor;

extern "C" {
    fn d41f_bf16_to_f32(input: *const Tensor, output: *mut Tensor, stream: *mut c_void) -> i32;
    fn d41f_bf16_to_f32_dispatch_kind() -> i32;
}

/// Whether the compiled device body is linked (`1`) or the host oracle (`0`).
pub fn dispatch_kind() -> i32 {
    // SAFETY: the shim exports this symbol in every build; it returns a constant.
    unsafe { d41f_bf16_to_f32_dispatch_kind() }
}

/// Widens `input` (bf16) into `output` (f32) on `stream`.
///
/// # Safety
///
/// `input` and `output` must point at live descriptors whose storage outlives the
/// call on `stream`; the entry validates them before it writes and retains neither.
pub unsafe fn bf16_to_f32(input: *const Tensor, output: *mut Tensor, stream: *mut c_void) -> i32 {
    // SAFETY: the callers pass live descriptors; the entry validates them before
    // it writes and does not retain either pointer.
    unsafe { d41f_bf16_to_f32(input, output, stream) }
}
