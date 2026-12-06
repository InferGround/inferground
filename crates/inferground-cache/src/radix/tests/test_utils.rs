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
// Ported from sglang `rust/sglang-radix-tree/src/tests/test_utils.rs` at v0.5.22
// (commit baa9befa381511cd4d56f83980951e5a45fffc6d). Modified: libtorch
// tensors replaced by `crate::radix::tensor::Tensor`; see UPSTREAM.md.

//! Shared helpers for the crate's unit tests.

use std::collections::HashMap;

use crate::radix::tensor::Tensor;

use crate::radix::components::ComponentType;
use crate::radix::node::ChildKeyType;
use crate::radix::unified_tree_core::{CacheAction, EvictionStepResult, MatchResult, UnifiedTreeCore};

pub(crate) fn matched_device_indices<K: ChildKeyType>(
    tc: &UnifiedTreeCore<K>,
    result: &MatchResult,
) -> Tensor {
    tc.collect_full_device_indices(result.last_device_node_id, tc.root_node_handle(None))
        .expect("live match node")
}

/// Fold an eviction step into a caller's running accumulators (the Controller
/// consumption contract: deltas add, freed tensors append).
pub(crate) fn accumulate_step(
    step: EvictionStepResult,
    tracker: &mut HashMap<ComponentType, usize>,
    device_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
    host_frees: &mut HashMap<ComponentType, Vec<Tensor>>,
) {
    for (ct, delta) in step.tracker {
        *tracker.entry(ct).or_insert(0) += delta;
    }
    for (ct, tensors) in step.device_frees {
        device_frees.entry(ct).or_default().extend(tensors);
    }
    for (ct, tensors) in step.host_frees {
        host_frees.entry(ct).or_default().extend(tensors);
    }
}

/// Short variant names for diagnosing an action sequence's shape.
pub(crate) fn action_kinds(actions: &[CacheAction]) -> Vec<&'static str> {
    actions
        .iter()
        .map(|action| match action {
            CacheAction::FreeDeviceKV(_) => "FreeDeviceKV",
            CacheAction::FreeDeviceKVFullOnly(_) => "FreeDeviceKVFullOnly",
            CacheAction::BackupKV(_) => "BackupKV",
            CacheAction::ReplaceWriteThroughOnNodeSplit { .. } => "ReplaceWriteThroughOnNodeSplit",
            CacheAction::MambaEvictExcessPathStates { .. } => "MambaEvictExcessPathStates",
            CacheAction::FreeComponentDeviceSlot { .. } => "FreeComponentDeviceSlot",
            CacheAction::FreeComponentHostSlot { .. } => "FreeComponentHostSlot",
            CacheAction::RebuildFullToSwaMapping { .. } => "RebuildFullToSwaMapping",
            CacheAction::RecoverSwaWithLockedFull { .. } => "RecoverSwaWithLockedFull",
            CacheAction::SwaRebuild { .. } => "SwaRebuild",
        })
        .collect()
}
