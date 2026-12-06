//! Host-side primitives and the FFI surface for the GLM-5.3 (`glm_moe_dsa`) CUDA
//! kernels. Linux + NVIDIA only; on other hosts the crate compiles to nothing so
//! the wider workspace still builds.
//!
//! # What this crate is (and is not)
//!
//! This crate started as the *host* layer only: device memory, streams, events and
//! graph capture. The model kernels came later (the weight loader, the
//! DSA indexer and sparse MLA attention, the MoE experts and the graph/KV work).
//! The primitives are ported from the `ds41-kernels` sibling crate, whose host layer
//! is itself a port of the V4-Flash device layer and has been validated on B200.
//!
//! The V4-Flash sibling keeps everything in one `mod real` block gated on
//! `target_os = "linux"`. This crate is split across files from the start, so the
//! same gate is applied per module and the public items are re-exported here: the
//! crate root stays the single import path for consumers.

#[cfg(target_os = "linux")]
/// The CUDA architectures this build compiled the kernels for (`IG_CUDA_ARCH`, default
/// `100`), or `none` in a declarations-only (`IG_NO_CUDA`) build.
pub const CUDA_ARCHS: &str = env!("HY4_CUDA_ARCHS");

pub mod error;
/// Hy4 checkpoint conversion (P1): BF16 linear layers to FP8 with UE8M0 block scales, and
/// the UE8M0 requantization of the F32-scaled FP8 layers. Host code; no CUDA.
pub mod fp8;
#[cfg(target_os = "linux")]
pub mod hy4;
#[cfg(target_os = "linux")]
pub mod host;
#[cfg(target_os = "linux")]
pub mod r4_segment_graph;

#[cfg(target_os = "linux")]
pub use error::{check, check_rt, clear_latched, Error, Result};
#[cfg(target_os = "linux")]
pub use hy4::rope::{RopeLayout, RopeTable, ROPE_DIM, ROPE_THETA};
pub use hy4::{
    act_quant, decode, dequant, elementwise, finite, fp8_layout, grouped_gemm, indexer, indexer_k, kv_dev,
    lm_head, moe, norm, r4_parallel_copy, rope, sparse, sym, Fp8Error, Fp8Result, Fp8ScaleFmt, ACT_QUANT_EPS,
    FP8_BLOCK, FP8_E4M3_MAX,
};
#[cfg(target_os = "linux")]
pub use host::{
    can_access_peer, current_device_index, d2d_async, d2d_sync, d2h_async, device_count,
    device_memory_info,
    enable_peer_access, h2d_async, pinned_alloc, pinned_free, set_device, CaptureGuard, DeviceBuf,
    Event, Graph, Stream,
};

/// True when the CUDA entry points are the declarations-only host stubs, i.e. the
/// build has no usable CUDA runtime. Consumers (a CLI, a lane script's helper) need
/// this at run time: `cfg!(hy4_no_cuda)` is set by *this* crate's build script, so
/// it evaluates correctly here and would be a silent `false` anywhere else.
pub fn is_stub_build() -> bool {
    cfg!(hy4_no_cuda)
}

/// Test-only hooks.
///
/// Ownership invariants ("a non-owning view must not free or destroy the owner's
/// handle") are only observable by watching what the CUDA entry points were asked
/// to do. Integration tests live in a separate crate and cannot see the private
/// counters, hence this narrow seam. It exists in every build so the test file
/// compiles on hardware too, where [`test_hooks::stub_mode`] reports that the
/// counters are inert. Not part of the crate's contract.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub mod test_hooks {
    /// True when the CUDA entry points are the declarations-only host stubs.
    pub fn stub_mode() -> bool {
        crate::host::stub_mode()
    }

    /// `(device allocs, host allocs)` attempted so far.
    pub fn alloc_calls() -> (usize, usize) {
        crate::host::stub_alloc_calls()
    }

    /// `(device frees, host frees)` performed so far.
    pub fn free_calls() -> (usize, usize) {
        crate::host::stub_free_calls()
    }

    /// `(stream destroys, event destroys)` performed so far.
    pub fn destroy_calls() -> (usize, usize) {
        crate::host::stub_destroy_calls()
    }

    /// `(end-capture calls, graph destroys, exec destroys, last captured stream)`.
    /// The last entry identifies which stream a capture actually targeted.
    pub fn graph_calls() -> (usize, usize, usize, usize) {
        crate::host::stub_graph_calls()
    }

    /// Drives the free and destroy paths once: the known-bad direction of the
    /// "a non-owning view must not tear down the owner's handle" checks.
    pub fn touch_teardown_paths() {
        crate::host::stub_touch_teardown_paths()
    }

    /// Inject the code the declarations-only `cudaGetLastError` reports on **this
    /// thread** (the CUDA slot is per-thread, and so is this seam). A no-op on a
    /// CUDA build, where the real runtime owns the slot. Used by the latched-error
    /// attribution negative: an error left by an earlier unchecked call must be
    /// named by its code, not charged to the next innocent operation.
    pub fn set_latched_error_code(code: i32) {
        #[cfg(hy4_no_cuda)]
        crate::error::stub_set_latched_code(code);
        #[cfg(not(hy4_no_cuda))]
        let _ = code;
    }

    /// The code still latched on this thread, without clearing it. `0` on a CUDA
    /// build (the seam is inert there).
    pub fn peek_latched_error_code() -> i32 {
        #[cfg(hy4_no_cuda)]
        {
            crate::error::stub_peek_latched_code()
        }
        #[cfg(not(hy4_no_cuda))]
        {
            0
        }
    }
}

/// Same-context local MoE child graph ownership; not enabled by model forward.
pub mod r4_local_graph;

/// The internal cfg follows the checkout being built. A build script output reused from
/// another checkout that shares the target directory would break this (build.rs).
#[cfg(test)]
#[test]
fn the_internal_cfg_follows_this_checkout() {
    let listed = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../INTERNAL-ONLY.txt").is_file();
    assert_eq!(
        cfg!(hy4_internal),
        listed,
        "hy4_internal does not match INTERNAL-ONLY.txt here: a stale build script output from another \
         checkout sharing this target directory; `cargo clean -p hy4-kernels`"
    );
}
