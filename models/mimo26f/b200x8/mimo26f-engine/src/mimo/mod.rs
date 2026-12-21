//! MiMo-V2.6-Flash (`mimo_v2`) host side of the P3 engine: number formats, the load transforms the
//! competitor applies to the checkpoint, the MXFP8 activation scale rule, the per-layer dump writer,
//! the checkpoint reader and the layer-0 forward orchestration.
//!
//! Everything here is host code. Device work goes through competitor kernels only; the layer-0 ops
//! trait names each one and the device binding plan lists the artifact it launches.

pub mod checkpoint;
pub mod device;
pub mod dump;
pub mod installed;
pub mod launch;
pub mod layer0;
pub mod load;
pub mod mxfp8;
pub mod num;
pub mod s0;
pub mod sampler;
pub mod serve_worker;
