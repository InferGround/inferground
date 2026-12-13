//! Host-side surface for the MiniMax-H3 CUDA kernels.
//!
//! # Build modes
//!
//! `build.rs` selects one of two modes for every compilation of this crate:
//!
//! * [`BuildMode::DeclarationsOnly`] -- `IG_NO_CUDA` is set, `nvcc` is not
//!   reachable, or the target is not Linux. No translation unit is compiled, no
//!   library is linked, and the `ig_no_cuda` cfg is set. This is what keeps a
//!   CUDA-free host able to `cargo check` / `cargo test` the crate.
//! * [`BuildMode::CudaClosureLinked`] -- `build.rs` compiled this line's own
//!   FMHA closure under `cuda/fmha-kernels/` (8 host TUs with the host C++
//!   compiler, 2 device TUs with nvcc) and linked this line's prebuilt archives
//!   `libTrtLlmGenFmhaLib.a` / `libTrtLlmGen.a` plus `cudart`, `cuda` and `dl`.
//!
//! The mode is a compile-time statement about the build, not a runtime probe,
//! so a consumer reads [`BUILD_MODE`] directly.
//!
//! # What is bound, and what is still owed
//!
//! The closure is compiled, linked **and bound**: step 2 of the P3.2-p swap adds
//! the H3-authored glue `cuda/h3-fmha-glue.cpp` to the host set and
//! [`fmha::attention_f32`] declares/calls its `extern "C"` entry point. The glue
//! drives this line's closure exactly as the P3.1 probe did (PackedQkv + Dense +
//! Context over `cu_seqlens`) and follows the three driving rules that probe
//! paid for with real failures.
//!
//! Still owed, and NOT claimed here:
//!
//! * selection: whether the forward pass uses the closure is the opt-in runtime
//!   switch in `models/mxh3/b200x8/model/src/dit/attention.rs`. The reference SDPA seam
//!   is the default in every build and remains the rollback target;
//! * the real-machine link and run: the sandbox host cannot link this line's
//!   prebuilt archives (g++ 9.4 vs the GCC 11+ libstdc++ they were built
//!   against). The compile is proven here; the link/run is the machine step,
//!   reached through the broker with a job id;
//! * the numbers: the kernel-faithful numeric gate and the per-segment isolation
//!   property, both measured after the swap on hardware.
//!
//! # Why this crate has no runtime dependencies
//!
//! It is the leaf of the sub-workspace: `mxh3-engine` may depend on it, never
//! the other way around, so it stays free to be gated on Linux + CUDA later
//! without dragging the host code along.

/// Which build mode `build.rs` selected for this compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildMode {
    /// Nothing compiled, nothing linked: `IG_NO_CUDA` was set, `nvcc` was not
    /// reachable, or the target is not Linux.
    DeclarationsOnly,
    /// This line's FMHA closure was compiled and linked in place.
    CudaClosureLinked,
}

/// The mode this crate was built in.
pub const BUILD_MODE: BuildMode = if cfg!(ig_no_cuda) {
    BuildMode::DeclarationsOnly
} else {
    BuildMode::CudaClosureLinked
};

impl BuildMode {
    /// True when no CUDA input was compiled and no CUDA library was linked.
    pub const fn is_declarations_only(self) -> bool {
        matches!(self, BuildMode::DeclarationsOnly)
    }

    /// True when the FMHA closure is part of this build's link line.
    pub const fn links_closure(self) -> bool {
        matches!(self, BuildMode::CudaClosureLinked)
    }
}

/// True: the closure is bound. [`fmha::attention_f32`] drives the
/// H3-authored glue `cuda/h3-fmha-glue.cpp`, which in turn drives this line's
/// vendored FMHA closure.
///
/// This is a compile-time statement about the **binding**, not about any call
/// site: selecting it is the opt-in runtime switch in
/// `models/mxh3/b200x8/model/src/dit/attention.rs`, and only a build that enables the
/// `fmha-closure` feature there compiles that switch. In a declarations-only
/// build ([`BuildMode::DeclarationsOnly`]) the glue is not compiled and
/// [`fmha::attention_f32`] reports [`fmha::FmhaOutcome::Unavailable`].
pub const CUDA_BACKEND_WIRED: bool = true;

/// What `build.rs` compiled in each mode.
///
/// The TU lists are the exact set of the P3.1 probe
/// (`scripts/mxh3/h3-fmha-probe/build.sh`), which is the recipe `build.rs`
/// reuses; they state the build's compile inputs inside the crate instead of
/// only in a shell script. [`GLUE_TU`] is the H3-authored TU that binds them.
pub mod closure {
    use super::BuildMode;

    /// The mode `build.rs` selected, so the closure's compilation state travels
    /// with its description.
    pub const MODE: BuildMode = super::BUILD_MODE;

    /// The H3-authored glue TU, compiled into the same host archive as the
    /// closure's own host TUs. It is the `extern "C"` boundary
    /// [`super::fmha`] binds; it is a host TU and never goes through nvcc.
    pub const GLUE_TU: &str = "cuda/h3-fmha-glue.cpp";

    /// Host TUs compiled with the host C++ compiler in the CUDA build.
    #[cfg(not(ig_no_cuda))]
    pub const HOST_TUS: &[&str] = &[
        "fmhaRunner.cpp",
        "cubin/cubinAggregator.cpp",
        "tensorrt_llm/common/cudaDriverWrapper.cpp",
        "tensorrt_llm/common/envUtils.cpp",
        "tensorrt_llm/common/stringUtils.cpp",
        "tensorrt_llm/common/tllmException.cpp",
        "tensorrt_llm/common/logger.cpp",
        "tensorrt_llm/common/assert.cpp",
    ];

    /// Device TUs compiled with nvcc in the CUDA build.
    #[cfg(not(ig_no_cuda))]
    pub const DEVICE_TUS: &[&str] = &["fmhaReduction.cu", "prepareCustomMask.cu"];

    /// Host TUs compiled in a declarations-only build: none.
    #[cfg(ig_no_cuda)]
    pub const HOST_TUS: &[&str] = &[];

    /// Device TUs compiled in a declarations-only build: none.
    #[cfg(ig_no_cuda)]
    pub const DEVICE_TUS: &[&str] = &[];
}

pub mod a2a;
/// Fake device for no-CUDA rehearsals (`--dry-device`): sizes, views and ranges checked, nothing run.
pub mod fake;
pub mod fmha;
/// CUDA launch-configuration limits checked on the host before every glue launch (the fake device refuses too),
/// and the registry of every launch point under `cuda/` (R3 G8a launch audit).
pub mod launch;
/// Device primitives, the two GEMMs, the two boundary casts, the sub-buffer views, the
/// device memory query and the FMHA device-pointer entry (P6.1 steps 2a-2e and 4a): the
/// cuBLASLt / kernel surface, behind the opt-in `cuda-ops` feature. `cuda/h3-ops-glue.cpp`
/// is its C ABI.
#[cfg(feature = "cuda-ops")]
pub mod ops;
// The launchers take device addresses (`DevPtr`) and hand them to the C glue, which only enqueues kernels that
// read and write device memory; Rust never dereferences them. The functions that do take host memory
// (`rt::copy_d2h`, `rt::host_register`, `rt::host_unregister`) are `unsafe fn` with their contracts.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub mod sgl;

#[cfg(test)]
mod tests {
    use super::closure;
    use super::*;

    #[test]
    fn build_mode_matches_the_closure_tu_lists() {
        assert_eq!(closure::MODE, BUILD_MODE);
        if BUILD_MODE.is_declarations_only() {
            assert!(closure::HOST_TUS.is_empty());
            assert!(closure::DEVICE_TUS.is_empty());
            assert!(!BUILD_MODE.links_closure());
        } else {
            assert_eq!(closure::HOST_TUS.len(), 8);
            assert_eq!(closure::DEVICE_TUS.len(), 2);
            assert!(!closure::MODE.is_declarations_only());
        }
    }

    #[test]
    fn the_attention_swap_is_wired() {
        // Step 1 linked the closure; step 2 binds it through the H3 glue. The
        // flag is a compile-time statement about the binding; the forward pass
        // still selects it only through the opt-in switch in attention.rs.
        // It is a constant, so the assertion belongs in a const block.
        const { assert!(CUDA_BACKEND_WIRED) };
        assert!(closure::GLUE_TU.ends_with("h3-fmha-glue.cpp"));
        // The glue is a host TU compiled on top of the closure's own host TUs,
        // never a device TU and never one of the closure's own sources.
        assert!(!closure::DEVICE_TUS.contains(&closure::GLUE_TU));
        if BUILD_MODE.links_closure() {
            assert_eq!(closure::HOST_TUS.len(), 8);
            assert_eq!(closure::DEVICE_TUS.len(), 2);
        } else {
            // A declarations-only build compiles no TU at all, so the glue that
            // fmha.rs binds is absent and `attention_f32` reports Unavailable.
            assert!(closure::HOST_TUS.is_empty());
            assert!(closure::DEVICE_TUS.is_empty());
        }
    }
}
