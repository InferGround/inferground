//! Device kernels built from cuda/*.cu, plus the host-side
//! expert-parallel dispatch/combine reference (`ep_dispatch`).
//!
//! Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).

#![deny(unsafe_op_in_unsafe_fn)]

/// Host reference for expert-parallel dispatch and combine.
pub mod ep_dispatch;

/// Crate marker used by wiring probes.
pub const CRATE: &str = "ds41f-ops";

#[cfg(ig_no_cuda)]
pub const CUDA_BACKEND: bool = false;

#[cfg(not(ig_no_cuda))]
pub const CUDA_BACKEND: bool = true;

/// Backend name for smoke output and probes.
pub fn backend() -> &'static str {
    if CUDA_BACKEND {
        "cuda"
    } else {
        "stub"
    }
}
