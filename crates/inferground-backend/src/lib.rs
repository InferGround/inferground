//! The seam between the shared serving frontend and one model backend.
//!
//! Two interfaces: the `ModelBackend` trait and artifact preparation (`prepare`).
//!
//! * The frontend (`inferground-server`, model-agnostic) owns HTTP, tokenization,
//!   chat templates, tool/reasoning parsing, stop strings, grammar matchers,
//!   DP routing, the cache tree and metrics.
//! * A backend (one per model) owns worker topology, scheduling, the forward
//!   pass, on-device sampling and KV.
//!
//! The trait sits at the "submit a request, receive an event stream" level, so
//! each backend keeps its scheduler where it already is. The binary binds the
//! frontend to exactly one backend at compile time; every call is statically
//! dispatched (`B: ModelBackend`), there is no runtime model selection.
//!
//! This crate is intentionally dependency-light: model serve crates depend on
//! it, so it must not pull in the HTTP stack or any model runtime.

#![deny(missing_docs)]

pub mod grammar;
pub mod mock;
pub mod prepare;
pub mod profile;
mod sink;
mod types;
pub mod worker;

pub use grammar::{GrammarHandle, GrammarMatcher};
pub use prepare::{
    ArtifactClass, ArtifactIssue, ArtifactIssueKind, ArtifactKey, ArtifactRecord, ArtifactSpec,
    GpuSet, HwId, Manifest, Prepare, WeightsInfo,
};
pub use sink::{event_channel, EventSink, EventStream, TryRecv, DEFAULT_EVENT_CAPACITY};
pub use types::*;
