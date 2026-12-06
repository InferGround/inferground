//! The Pro serving stack's host modules, compiled into the library so that the
//! `inferground` worker and backend can call them. The sources stay in
//! `src/bin/support/`; each submodule tree mirrors the binary that used to own it, so the
//! files' `super::` paths are unchanged.

/// The worker: `ig-pro-runtime`'s module tree.
pub mod runtime;
/// The serving process: `ig-pro-serve`'s module tree (batcher, workers, planner, HTTP).
pub mod serve;
/// The serving process's switch values (the backend's switch table, else the environment).
pub mod settings;
