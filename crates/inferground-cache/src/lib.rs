//! Cross-request KV cache framework: radix tree core, tiered controller,
//! storage backends and cache-aware DP routing.
//!
//! The `radix` module is a port of SGLang's `rust/sglang-radix-tree`
//! (Apache-2.0); see `UPSTREAM.md` for the source commit and the deviation
//! ledger. Nothing in this crate names a specific model: each model describes
//! its pools through `spec::ModelCacheSpec`.

pub mod radix;
pub mod router;
pub mod cache;
pub mod hicache;
pub mod host_size;
pub mod page_key;
pub mod spec;
pub mod storage;

pub use spec::{
    default_host_pages, Anchor, DevicePoolView, KeyKind, LockId, ModelCacheSpec, PoolDecl, PoolHitPolicy, PoolLayout,
    PoolName, PoolRole, PrefixHit, SidecarSpec, TreeComponent,
};
