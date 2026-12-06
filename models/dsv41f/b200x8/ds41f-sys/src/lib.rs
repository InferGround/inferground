//! C ABI declarations, handles, error and stream wrappers.
//!
//! Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).

#![deny(unsafe_op_in_unsafe_fn)]

pub mod abi;

/// Crate marker used by wiring probes.
pub const CRATE: &str = "ds41f-sys";
