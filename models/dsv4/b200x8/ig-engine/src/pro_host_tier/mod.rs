//! The Pro cache tiers shared by the serve front end and the worker: the
//! tree and pool geometry (`cache_spec`), the host tier's pool group
//! (`host_tier`) and the device-side allocator view (`kv_alloc`). The front
//! end (dsv4pro-serve) re-exports these modules; the worker's host tier
//! builds on the same declarations, so the two never drift.

pub mod cache_spec;
pub mod host_tier;
pub mod kv_alloc;
