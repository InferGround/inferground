// Copyright 2023-2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Ported from sglang `rust/sglang-radix-tree/src/lib.rs` at v0.5.22
// (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Modifications: the
// `python_bindings` module (pyo3) is dropped and `tch::Tensor` is replaced by
// the host-side `tensor::Tensor`. See ../../UPSTREAM.md for the full ledger.

//! Rust radix tree core for the unified radix cache.
// TODO(Jialin): Replace recoverable panics with explicit Rust errors and map
// them to PyErr at the Python boundary.
#![allow(
    dead_code,
    unsafe_op_in_unsafe_fn,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::owned_cow,
    clippy::panic,
    clippy::print_stdout,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unimplemented,
    clippy::unreachable,
    clippy::useless_conversion
)]

pub(crate) mod components;
pub(crate) mod node;
pub mod tensor;
#[cfg(test)]
#[path = "tests/test_utils.rs"]
pub(crate) mod test_utils;
pub(crate) mod unified_lru_list;
pub(crate) mod unified_tree_core;
