//! Checkpoint loading and HF to internal layout mapping.
//!
//! Subsystem rules: Rust crates call the C++ shim only through the C ABI in ds41f-shim/csrc/d41f_abi.h (POD types and opaque handles, an explicit stream on every call, errors as an int32 code plus a thread-local message, no exceptions across it).
//! Hugging Face tensor names map to internal names in `names` (the control
//! flow) and `tables` (generated from DeepInfer's `names.py`); the layout
//! transforms the kernels index are `layout` and `moe_layout`.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod engram_shard;
pub mod ep_shard;
pub mod fp4;
pub mod layout;
pub mod load;
pub mod moe_layout;
pub mod names;
pub mod plan;
pub mod safetensors;
pub mod slice;
pub mod tables;

/// Crate marker used by wiring probes.
pub const CRATE: &str = "ds41f-weights";
