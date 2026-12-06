//! DeepSeek-V4.1-Flash serving backend for the single `inferground` binary.
//!
//! - `backend`: the `Backend` (admission, DP routing, workers, events)
//!   and the `Prepare` implementation.
//! - `geometry`: per-request length geometry (YOCO split, tail padding, KV
//!   pages, exact cache-hit cap).
//! - `stop`: stop ids, `min_new_tokens`, `max_new_tokens` over multi-token
//!   DSpark steps.
//! - `ipc`: frontend <-> worker frames.
//! - `grammar`: the frontend coordinator of structured output (matchers in
//!   the shared mask pool, `Drafts` in, `Mask` out).
//! - `mask_buffer`: the shared grammar bitmap buffer of the workers.
//! - `rank_loop`: the per-rank serving loop over the engine's DP8 votes.
//! - `official`: the official configuration as compiled-in defaults.
//! - `tunables`: the documented `[scheduler]` keys and the default config.
//! - `cache_spec`: V4.1F `[Full, State]` components for the cache framework.
pub mod backend;
pub mod cache_spec;
pub mod geometry;
pub mod grammar;
pub mod jit_prepare;
#[cfg(feature = "engine")]
pub mod logit_device;
pub mod ipc;
pub mod mask_buffer;
#[cfg(any(test, feature = "mock-engine"))]
pub mod mock_engine;
pub mod official;
pub mod host_tier;
pub mod prefix_cache;
pub mod rank_loop;
pub mod stop;
pub mod tunables;

pub use backend::Backend;

#[cfg(all(feature = "engine", feature = "mock-engine"))]
compile_error!("dsv41f-serve: enable at most one of `engine` and `mock-engine`");
