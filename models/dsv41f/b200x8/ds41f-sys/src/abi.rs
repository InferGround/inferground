//! POD types shared with the C++ shim.
//!
//! Layout must match `ds41f-shim/csrc/d41f_abi.h`; `d41f_abi_sizeof_tensor`
//! is checked at runtime so drift fails loud.

use core::ffi::{c_char, c_void};

/// ABI revision. Bump together with `D41F_ABI_VERSION` in the C header.
pub const ABI_VERSION: u32 = 10;

/// Status codes returned by every ABI entry.
pub mod status {
    pub const OK: i32 = 0;
    pub const ERR_INVALID: i32 = -1;
    pub const ERR_UNSUPPORTED: i32 = -2;
    pub const ERR_SHAPE: i32 = -3;
    pub const ERR_BACKEND: i32 = -4;
}

/// Element types crossing the boundary.
pub mod dtype {
    pub const F32: i32 = 0;
    pub const BF16: i32 = 1;
    pub const FP8_E4M3: i32 = 2;
    pub const FP8_E5M2: i32 = 3;
    pub const FP4: i32 = 4;
    pub const I32: i32 = 5;
    /// One-byte boolean, values exactly 0 or 1 (upstream `T.bool`).
    pub const U8: i32 = 6;
}

/// A borrowed tensor descriptor.
///
/// Ownership stays on the Rust side; the shim wraps the pointer without taking
/// ownership. The mock backend treats `data` as host memory.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Tensor {
    pub data: *mut c_void,
    pub shape: [i64; 4],
    pub stride: [i64; 4],
    pub ndim: i32,
    pub dtype: i32,
}

impl Tensor {
    /// Builds a contiguous 1-D descriptor.
    pub fn contiguous_1d(data: *mut c_void, len: i64, dtype: i32) -> Self {
        Self {
            data,
            shape: [len, 0, 0, 0],
            stride: [1, 0, 0, 0],
            ndim: 1,
            dtype,
        }
    }

    /// Builds a contiguous row-major 2-D descriptor (stride in elements).
    pub fn contiguous_2d(data: *mut c_void, rows: i64, cols: i64, dtype: i32) -> Self {
        Self {
            data,
            shape: [rows, cols, 0, 0],
            stride: [cols, 1, 0, 0],
            ndim: 2,
            dtype,
        }
    }

    /// Builds a contiguous descriptor from up to four dimensions.
    pub fn contiguous(data: *mut c_void, dims: &[i64], dtype: i32) -> Self {
        assert!(!dims.is_empty() && dims.len() <= 4, "ndim must be 1..=4");
        let mut shape = [0i64; 4];
        let mut stride = [0i64; 4];
        let mut acc = 1i64;
        for i in (0..dims.len()).rev() {
            shape[i] = dims[i];
            stride[i] = acc;
            acc *= dims[i];
        }
        Self {
            data,
            shape,
            stride,
            ndim: dims.len() as i32,
            dtype,
        }
    }

    /// Row-major shape of the first `ndim` dimensions.
    pub fn dims(&self) -> &[i64] {
        &self.shape[..self.ndim as usize]
    }
}

/// Arguments for the sparse MLA decode entry (FlashMLA shape contract).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MlaDecodeArgs {
    pub q: *const Tensor,
    pub kv: *const Tensor,
    pub indices: *const Tensor,
    pub topk_length: *const Tensor,
    pub attn_sink: *const Tensor,
    pub out: *mut Tensor,
    pub softmax_lse: *mut Tensor,
    pub d_v: i32,
    pub sm_scale: f32,
    pub batch_invariant: i32,
}

/// Backend bring-up config (ABI v5). Null fields fall back to the DS41F_*
/// environment variables documented in `d41f_abi.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BackendConfig {
    pub cache_dir: *const c_char,
    pub deep_gemm_root: *const c_char,
    pub cutlass_include: *const c_char,
    pub cuda_home: *const c_char,
    /// Non-zero forbids DeepGEMM's cuBLASLt fast path (JIT kernels under test).
    pub deterministic_algorithms: i32,
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            cache_dir: core::ptr::null(),
            deep_gemm_root: core::ptr::null(),
            cutlass_include: core::ptr::null(),
            cuda_home: core::ptr::null(),
            deterministic_algorithms: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_is_abi_sized() {
        assert_eq!(core::mem::size_of::<Tensor>(), 8 + 32 + 32 + 4 + 4);
    }

    #[test]
    fn two_d_descriptor_is_row_major() {
        let mut buf = [0f32; 6];
        let t = Tensor::contiguous_2d(buf.as_mut_ptr().cast(), 2, 3, dtype::F32);
        assert_eq!(t.dims(), &[2, 3]);
        assert_eq!(t.stride[0], 3);
    }
}
