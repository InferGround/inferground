//! Hy4f (`hy_v4_flash`) CUDA host primitives, kernel FFI surface, FP8 UE8M0 conversion,
//! Engram N-gram hashing, and checkpoint geometry contract.

#[cfg(target_os = "linux")]
/// The CUDA architectures this build compiled the kernels for (`IG_CUDA_ARCH`, default
/// `100`), or `none` in a declarations-only (`IG_NO_CUDA`) build.
pub const CUDA_ARCHS: &str = env!("HY4F_CUDA_ARCHS");

pub mod contract;
pub mod engram_hash;
pub mod error;
pub mod fp8;
#[cfg(target_os = "linux")]
pub mod host;
#[cfg(target_os = "linux")]
pub mod hy4f;
pub mod r4_local_graph;
#[cfg(target_os = "linux")]
pub mod r4_segment_graph;

#[cfg(target_os = "linux")]
pub use error::{check, check_rt, clear_latched, Error, Result};
#[cfg(target_os = "linux")]
pub use host::{
    can_access_peer, current_device_index, d2d_async, d2d_sync, d2h_async, device_count,
    device_memory_info, enable_peer_access, h2d_async, pinned_alloc, pinned_free, set_device,
    CaptureGuard, DeviceBuf, Event, Graph, Stream,
};
#[cfg(target_os = "linux")]
pub use hy4f::rope::{RopeLayout, RopeTable, ROPE_DIM, ROPE_THETA};
#[cfg(target_os = "linux")]
pub use hy4f::{
    act_quant, decode, dequant, elementwise, engram, finite, fp8_layout, grouped_gemm, ihc3072,
    indexer, indexer_k, indexpool, kv_dev, lm_head, moe, norm, r4_parallel_copy, rope, sparse,
    swa_ring, sym, Fp8Error, Fp8Result, Fp8ScaleFmt, ACT_QUANT_EPS, FP8_BLOCK, FP8_E4M3_MAX,
};

/// True when the CUDA entry points are declarations-only host stubs (`IG_NO_CUDA=1`).
pub fn is_stub_build() -> bool {
    cfg!(hy4f_no_cuda)
}

#[cfg(target_os = "linux")]
#[doc(hidden)]
pub mod test_hooks {
    pub fn stub_mode() -> bool {
        crate::host::stub_mode()
    }
    pub fn alloc_calls() -> (usize, usize) {
        crate::host::stub_alloc_calls()
    }
    pub fn free_calls() -> (usize, usize) {
        crate::host::stub_free_calls()
    }
    pub fn destroy_calls() -> (usize, usize) {
        crate::host::stub_destroy_calls()
    }
    pub fn graph_calls() -> (usize, usize, usize, usize) {
        crate::host::stub_graph_calls()
    }
    pub fn touch_teardown_paths() {
        crate::host::stub_touch_teardown_paths()
    }
    pub fn set_latched_error_code(code: i32) {
        #[cfg(hy4f_no_cuda)]
        crate::error::stub_set_latched_code(code);
        #[cfg(not(hy4f_no_cuda))]
        let _ = code;
    }
    pub fn peek_latched_error_code() -> i32 {
        #[cfg(hy4f_no_cuda)]
        {
            crate::error::stub_peek_latched_code()
        }
        #[cfg(not(hy4f_no_cuda))]
        {
            0
        }
    }
}
