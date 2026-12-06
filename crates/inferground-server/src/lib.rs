//! InferGround serving frontend.
//!
//! * [`frontend`]: OpenAI (`/v1/chat/completions`, `/v1/completions`) and
//!   Anthropic (`/v1/messages`) compatible HTTP with per-token SSE, query
//!   endpoints, metrics and the serving lifecycle, generic over
//!   `B: ModelBackend` and statically dispatched.
//! * [`backend`]: re-export of `inferground-backend`, the seam model backends
//!   implement.
//!
//! The binary `inferground` (crate `crates/inferground`) binds the frontend to the
//! model backend selected at compile time.

#![deny(missing_docs)]

/// Serving seam: `ModelBackend`, requests, events, prepare (re-export).
pub use inferground_backend as backend;

/// Streaming serving frontend over a compile-time selected `ModelBackend`.
pub mod frontend;
