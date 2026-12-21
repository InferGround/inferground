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
// Ported from sglang `python/sglang/srt/mem_cache/unified_radix_cache.py` at
// v0.5.22 (commit baa9befa381511cd4d56f83980951e5a45fffc6d): `_match_tree`,
// `insert`, `checkpoint_into_tree` (finished-request path), `lock`/`unlock`,
// `evict_for_alloc`/`_evict`/`_evict_components` (Full), `_apply_cache_action`,
// `_execute_and_commit_kv_backup`, `_track_write_through_node`,
// `_replace_pending_write_through_node`, `_finish_write_through_ack`,
// `writing_check`, `flush_pending_backups`, `evict_host`, `init_load_back`,
// `load_back`/`_load_back_transfers`, `loading_check`, `ready_to_load_host_cache`,
// `has_free_load_back_slot`; plus the glue the
// dropped pyo3 layer (`rust/sglang-radix-tree/src/python_bindings.rs`) adds
// around `evict_device_next_node`. Python -> Rust; see UPSTREAM.md.

//! The prefix cache a backend scheduler drives.
//!
//! The cache lives in the process that owns the KV pages. Per request:
//! 1. admission: `match_prefix` returns a `PrefixHit` and locks the matched
//!    path;
//! 2. end: `cache_finished` hands the request's pages to the tree and drops
//!    the lock; the caller frees the slots the tree did not take;
//! 3. allocation shortfall: `evict_for_alloc`.
//!
//! Once per scheduler step, `check_events` submits queued host backups and
//! retires finished ones.
//!
//! A host hit is loaded back during `match_prefix`: the returned device slots
//! include the loaded pages, whose data lands asynchronously. Before the
//! batch's forward the scheduler calls `start_loading` once and binds the
//! returned index with `LayerDoneCounter::set_consumer`; the forward then
//! calls `wait_until(layer)` before reading each layer.
//!
//! Supported in this version: the `Full` tree component with sidecars that
//! follow it, the host tier with write-through, and the disk tier on top;
//! and `Full + Swa` (upstream `unified_cache/components/swa.py` cache hooks)
//! with the allocator's `SwaKvOps`, on the device tier or with the
//! write-through host tier (a `PoolName::Swa` host pool whose device hooks
//! allocate SWA-side slots), in paged form or in per-request rings; and
//! `Full + State` (upstream `unified_cache/components/mamba.py` cache hooks),
//! alone or with a ring `Swa`, with the allocator's `StateSlotOps`, on the
//! device tier or with the write-through host tier (a `PoolName::Mamba` host
//! pool of one-slot pages whose device hooks allocate state slots). A
//! host-tier hit's snapshot is loaded back with its Full KV: copy it out of
//! `PrefixMatch::state_slot` only after the load-back landed. The disk tier
//! ([`PrefixCache::with_storage`]) attaches to `[Full]`, `[Full, Swa]` with a
//! paged window and `[Full, State]`; a per-request SWA ring, alone or with
//! `State`, keeps no SWA on the host and is refused with
//! `CacheError::Unsupported`.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::hicache::{
    ControllerError, DeviceKvAllocator, HiCacheController, L2Backend, OpPoolTransfer, WritePolicy,
};
use crate::page_key::Namespace;
use crate::hicache::{StateSlotOps, SwaKvOps};
use crate::storage::{
    HostPageIo, PageGroup, PrefetchProgress, QueryPool, StorageBackend, StoragePool, StorageWorker,
};
use crate::radix::components::{ComponentSet, ComponentType, FULL, MAMBA, SWA};
use crate::radix::node::{ChildKeyType, NodeAccessError, NodeId, TreeCoreRuntimeError};

/// Tree-core runtime errors carry crate-private node handles; report the
/// message only.
fn runtime_err(e: TreeCoreRuntimeError) -> CacheError {
    CacheError::Tree(e.to_string())
}
use crate::radix::tensor::Tensor;
use crate::radix::unified_tree_core::{
    BackupKV, CacheAction, CacheInitParams, CacheTransferPhase, DecLockRefParams, InsertParams,
    MatchPrefixParams, PoolTransfer, PoolTransferResult, UnifiedTreeCore,
};
use crate::spec::{Anchor, LockId, PoolName, PrefixHit, SidecarSpec, TreeComponent};

/// Agreement among the ranks that share one tree (upstream
/// `tp_cache_group`). With DP attention every group has one rank and
/// nothing is exchanged.
pub trait RankConsensus: Send {
    /// Ranks holding a copy of this tree.
    fn group_size(&self) -> usize;
    /// Replace every element with its minimum across the group.
    fn all_reduce_min(&self, values: &mut [i64]);
}

/// The single-rank group: no communication.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalOnly;

impl RankConsensus for LocalOnly {
    fn group_size(&self) -> usize {
        1
    }

    fn all_reduce_min(&self, _values: &mut [i64]) {}
}

#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    #[error("unsupported cache configuration: {0}")]
    Unsupported(String),
    #[error("unknown or already released lock {0:?}")]
    UnknownLock(LockId),
    #[error(transparent)]
    Node(#[from] NodeAccessError),
    #[error(transparent)]
    Controller(#[from] ControllerError),
    #[error("tree invariant broken: {0}")]
    Tree(String),
}

/// Static cache configuration (the slice of upstream `CacheInitParams` and
/// server args the cache reads).
#[derive(Clone, Debug)]
pub struct CacheConfig {
    /// Tokens per tree page.
    pub page_size: usize,
    pub components: Vec<TreeComponent>,
    /// Pools riding a primary's page ids, with how storage gates their hits.
    pub sidecars: Vec<(PoolName, SidecarSpec)>,
    /// `lru` (default), `lfu`, `slru`, ... as accepted by the tree core.
    pub eviction_policy: String,
    /// Host write policy; `None` disables the host tier.
    pub write_policy: Option<WritePolicy>,
}

impl CacheConfig {
    /// A `State` component is configured.
    fn has_state(&self) -> bool {
        self.components
            .iter()
            .any(|c| matches!(c, TreeComponent::State { .. }))
    }

    /// The Swa component keeps its window in per-request rings.
    fn swa_request_ring(&self) -> bool {
        self.components
            .iter()
            .any(|c| matches!(c, TreeComponent::Swa { request_ring: true, .. }))
    }

    fn swa_window(&self) -> Option<usize> {
        self.components.iter().find_map(|c| match c {
            TreeComponent::Swa { window_tokens, .. } => Some(*window_tokens as usize),
            _ => None,
        })
    }

    fn init_params(&self) -> CacheInitParams {
        let write_through_threshold = match self.write_policy {
            Some(WritePolicy::WriteThrough) => 1,
            _ => 2,
        };
        CacheInitParams {
            eviction_policy: self.eviction_policy.clone(),
            page_size: self.page_size,
            is_write_back: self.write_policy == Some(WritePolicy::WriteBack),
            enable_hicache: self.write_policy.is_some(),
            write_through_threshold,
            swa_sliding_window_size: self.swa_window(),
            swa_req_ring: self.swa_request_ring(),
            // Snapshots sit on node boundaries, which are page-aligned.
            mamba_cache_chunk_size: self.has_state().then_some(self.page_size),
            ..Default::default()
        }
    }
}

/// Disk-tier parameters (upstream `--hicache-storage-prefetch-threshold`,
/// `prefetch_timeout_base`, `prefetch_timeout_per_ki_token`; stop policy
/// `timeout`, the upstream default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StorageConfig {
    /// Fewer uncached tokens than this are not worth a prefetch.
    pub prefetch_threshold: usize,
    pub timeout_base_s: f64,
    pub timeout_per_ki_token_s: f64,
}

impl Default for StorageConfig {
    fn default() -> Self {
        StorageConfig {
            prefetch_threshold: 256,
            timeout_base_s: 1.0,
            timeout_per_ki_token_s: 0.25,
        }
    }
}

/// Handle of a storage prefetch started by `PrefixCache::prefetch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PrefetchId(pub u64);

/// What `poll_prefetch` reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchStatus {
    /// Still running: keep the request waiting.
    Pending,
    /// Finished; `loaded_tokens` now sit in the host tier, so the next
    /// `match_prefix` hits them.
    Done { loaded_tokens: usize },
}

struct OngoingPrefetch {
    anchor: NodeId,
    anchor_lock: DecLockRefParams,
    /// Raw ids of the prefetch span (bigram keys carry one extra token).
    raw: Vec<i64>,
    namespace: (Option<String>, Option<String>),
    hashes: Vec<String>,
    progress: std::sync::Arc<PrefetchProgress>,
    /// Host slots allocated for the read, once the query hit enough pages.
    host_indices: Option<Tensor>,
    /// The SWA / state transfers of the prefetch (upstream `comp_xfers`):
    /// placeholders until the hit is known, then staged host slots and the
    /// hit's trailing page keys.
    comp_xfers: CompXfers,
    started: std::time::Instant,
}

/// The pools a storage operation moves, by page group: pools in one group
/// share page keys and host slots (upstream sidecars riding their source).
struct StorageLayout {
    /// The anchor, then the Full-anchored sidecars.
    kv: Vec<StoragePool>,
    /// The Swa pool, then the Swa-anchored sidecars; empty without SWA.
    swa: Vec<StoragePool>,
    /// The state pool.
    mamba: Option<StoragePool>,
}

impl StorageLayout {
    /// Side pools of an existence query: the Full-anchored sidecars over
    /// every page, the Swa group over its last `swa_pages`, the state pool
    /// over the last page (upstream `batch_exists_v2` pool transfers).
    fn queries(&self, swa_pages: Option<usize>, mamba: bool) -> Vec<QueryPool> {
        let q = |p: &StoragePool, trailing_pages: usize| QueryPool {
            label: p.label.clone().expect("side pools have labels"),
            hit: p.hit,
            trailing_pages,
        };
        let mut out: Vec<QueryPool> = self.kv[1..].iter().map(|p| q(p, 1)).collect();
        if let Some(n) = swa_pages {
            out.extend(self.swa.iter().map(|p| q(p, n)));
        }
        if mamba && let Some(p) = &self.mamba {
            out.push(q(p, 1));
        }
        out
    }
}

/// Host tokens per page of a component's host pool (the state pool keeps
/// one state per slot).
fn host_page_tokens(ct: ComponentType, page: usize) -> usize {
    if ct == MAMBA { 1 } else { page }
}

/// First host slot of each `page`-token page of `t`.
fn page_slots(t: &Tensor, page: usize) -> Vec<u32> {
    (0..t.numel() / page)
        .map(|i| t.int64_value(&[(i * page) as i64]) as u32)
        .collect()
}

struct StorageState {
    worker: StorageWorker,
    config: StorageConfig,
    layout: StorageLayout,
    next_id: u64,
    ongoing_backup: BTreeMap<u64, (NodeId, DecLockRefParams)>,
    /// Acks received but not yet agreed on across the group.
    pending_backup_acks: std::collections::VecDeque<crate::storage::worker::BackupAck>,
    prefetches: BTreeMap<u64, OngoingPrefetch>,
}

/// What admission learned: the hit and the device slots it covers.
#[derive(Debug)]
pub struct PrefixMatch {
    pub hit: PrefixHit,
    /// Device token slots of the first `hit.device_len + hit.host_len`
    /// tokens. The last `hit.host_len` are being loaded back from host.
    pub device_indices: Tensor,
    /// The longest page-aligned position that could have hit had an SWA
    /// window been there (upstream `swa_branching_seqlen`); carried into the
    /// request state so caching the request materializes that window.
    pub swa_branching_seqlen: Option<usize>,
    /// With a `State` component: the snapshot slot at the end of the hit,
    /// pinned by `hit.lock`. Copy it into the request's own state before
    /// the forward reads it (upstream copy-on-write); `None` on a miss.
    pub state_slot: Option<u32>,
    /// With a `State` component: the page-aligned position past the hit
    /// where a snapshot would let the Full KV hit extend (upstream
    /// `mamba_branching_seqlen`).
    pub state_branching_seqlen: Option<usize>,
    /// Whether the host part of the match was loaded back, and if not, why.
    pub load_back: LoadBackReport,
}

/// What became of a match's host part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadBackOutcome {
    /// Nothing past the device hit was on host.
    #[default]
    NoHostHit,
    /// The load-back is queued; `PrefixHit::host_len` counts its tokens.
    Loaded,
    /// The Full part is below the load-back threshold and is recomputed,
    /// as upstream.
    BelowThreshold,
    /// All three per-layer event sets are in flight.
    NoSlot,
    /// The device pool had no room for it, even after the backups in
    /// flight landed and eviction ran again.
    NoRoom,
}

/// A match's host part and what became of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LoadBackReport {
    /// Full tokens past the device hit that the host tier holds.
    pub host_hit_len: u32,
    pub outcome: LoadBackOutcome,
}

impl LoadBackReport {
    /// A host hit that was not loaded for want of an event set or device
    /// room: admitting now recomputes `host_hit_len` tokens the host holds,
    /// while a later attempt may load them.
    pub fn deferrable(&self) -> bool {
        self.host_hit_len > 0 && matches!(self.outcome, LoadBackOutcome::NoSlot | LoadBackOutcome::NoRoom)
    }
}

/// The result of `PrefixCache::match_prefix_or_defer`.
#[derive(Debug)]
pub enum Admission {
    Admitted(PrefixMatch),
    /// The host hit could not be loaded now. Nothing is locked or counted
    /// as a match; keep the request queued and match it again later
    /// (upstream `AddReqResult::NO_TOKEN`).
    Deferred(LoadBackReport),
}

impl PrefixMatch {
    /// The request's cache state right after admission with this match.
    pub fn cache_state(&self) -> RequestCacheState {
        RequestCacheState {
            swa_branching_seqlen: self.swa_branching_seqlen,
            ..RequestCacheState::admitted(&self.hit)
        }
    }
}

/// What a waiting request would hit now (`PrefixCache::peek_prefix`).
/// Write-back victims of one device walk whose copies are queued and whose
/// demotes wait for one shared copy wait.
#[derive(Default)]
struct WriteBackBatch {
    nodes: Vec<NodeId>,
    /// Full tokens the queued demotes free.
    tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixPeek {
    /// Tokens resident on device: what admission would hit on device now.
    pub device_len: usize,
    /// Further tokens backed up on host past `device_len`. Admission loads
    /// them back only when a load-back slot and device room are free.
    pub host_len: usize,
}

/// Per-request cache bookkeeping the scheduler keeps (upstream `req.kv`
/// fields and `req.lock`).
#[derive(Debug, Default)]
pub struct RequestCacheState {
    /// The lock taken at admission (`PrefixHit::lock`).
    pub lock: Option<LockId>,
    /// Leading tokens whose slots the tree owns (`cache_protected_len`).
    pub protected_len: usize,
    /// Leading tokens this request already inserted (`cache_inserted_len`).
    pub inserted_len: usize,
    /// Eviction priority applied along the inserted path.
    pub priority: i64,
    /// Leading tokens whose SWA slots the backend already released (the
    /// window moved past them); the insert keeps them as SWA tombstones.
    pub swa_evicted_seqlen: usize,
    /// From `PrefixMatch::swa_branching_seqlen`; cleared once inserted.
    pub swa_branching_seqlen: Option<usize>,
    /// With a `State` component: a snapshot the backend took after its
    /// first `tokens` tokens, in a slot from `PrefixCache::alloc_state_slot`.
    /// `cache_finished` inserts only those tokens and hands the slot to the
    /// tree, or frees it when the tree already holds a snapshot there.
    /// Without one nothing is inserted (upstream `prepare_for_caching_req`
    /// returns no cache length).
    pub state_snapshot: Option<StateSnapshot>,
}

/// A request's state snapshot for `cache_finished`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSnapshot {
    /// Tokens the snapshot covers; cut down to whole pages on insert.
    pub tokens: usize,
    pub slot: u32,
}

impl RequestCacheState {
    /// State right after admission with `hit`: the tree owns the device
    /// and the loaded-back slots alike.
    pub fn admitted(hit: &PrefixHit) -> Self {
        RequestCacheState {
            lock: hit.lock,
            protected_len: (hit.device_len + hit.host_len) as usize,
            ..Default::default()
        }
    }
}

/// Result of caching a finished request.
#[derive(Debug)]
pub struct CacheFinished {
    /// The caller still owns `slots[free_from..]` and must free them; the tree
    /// owns or has already freed everything before.
    pub free_from: usize,
    /// Tokens the tree already held (the insert's duplicate prefix).
    pub prefix_len: usize,
}

/// Result of [`PrefixCache::cache_checkpoint`].
#[derive(Debug, Clone)]
pub struct CacheCheckpoint {
    /// Device slots of the request's first `state.protected_len` tokens as
    /// the tree holds them: the caller rebinds its own slots in
    /// `[previous protected_len, protected_len)` to these (upstream writes
    /// them into `req_to_token`); its duplicates there were freed by the
    /// insert.
    pub tree_indices: Tensor,
    /// Tokens the tree already held (the insert's duplicate prefix).
    pub prefix_len: usize,
}

/// Cumulative cache counters: matches, hit tokens per tier, evictions,
/// backups, load-backs, storage prefetches and storage backups.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CacheCounters {
    pub match_requests: u64,
    pub match_input_tokens: u64,
    pub cached_tokens_device: u64,
    pub cached_tokens_host: u64,
    pub evicted_tokens: u64,
    pub backup_tokens: u64,
    pub backup_bytes: u64,
    pub load_back_bytes: u64,
    /// Tokens prefetched from storage into the host tier.
    pub prefetched_tokens: u64,
    /// Tokens a storage prefetch found but could not load (timeout, failure).
    pub storage_prefetch_unfulfilled_tokens: u64,
    /// Pages written to storage.
    pub storage_backup_pages: u64,
    /// Sum of timed load-back durations, when the backend times events.
    pub load_back_ms_total: f64,
    /// Write-back: nodes copied to host as eviction took them off the device.
    pub write_back_backups: u64,
    /// Write-back: tokens eviction dropped because the host tier had no room.
    pub write_back_dropped_tokens: u64,
    /// Write-back: blocking waits for eviction's copies, and their total time.
    pub write_back_waits: u64,
    pub write_back_wait_ns: u64,
    /// Write-back: batches the forward stream was fenced on instead of a
    /// wait, or (deferred) retired for a later `await_write_backs`.
    pub write_back_fences: u64,
    /// Write-back (deferred): `await_write_backs` calls that fenced copies.
    pub write_back_awaits: u64,
    /// Admissions whose host hit was not loaded, by reason.
    pub load_back_skipped_no_slot: u64,
    pub load_back_skipped_no_room: u64,
    pub load_back_skipped_below_threshold: u64,
    /// Host-hit tokens admitted without their load-back (no slot or no
    /// room): the request recomputes them although the host holds them.
    pub load_back_skipped_tokens: u64,
    /// Matches deferred by `match_prefix_or_defer`.
    pub load_back_deferrals: u64,
    /// Load-backs that waited for backups in flight to free device room,
    /// the time spent, the longest wait, and the waits of 100 ms or more.
    pub load_back_backup_waits: u64,
    pub load_back_backup_wait_ns: u64,
    pub load_back_backup_wait_max_ns: u64,
    pub load_back_backup_slow_waits: u64,
}

struct HeldLock {
    node_id: NodeId,
    receipt: DecLockRefParams,
}

struct OngoingLoadBack {
    lock: DecLockRefParams,
    host_lock: DecLockRefParams,
}

/// Upstream `load_back_threshold`: smaller Full loads are recomputed.
const LOAD_BACK_THRESHOLD: usize = 10;

/// A wait for backups in flight at least this long counts as slow.
const SLOW_BACKUP_WAIT: std::time::Duration = std::time::Duration::from_millis(100);

/// Device room one load-back needs, per pool.
#[derive(Clone, Copy)]
struct LoadRoom {
    kv_tokens: usize,
    swa_tokens: usize,
    state_slots: usize,
}

/// What `load_back` did.
enum LoadBackStep {
    Loaded,
    BelowThreshold,
    NoRoom,
}

struct OngoingWriteThrough {
    lock_node_id: NodeId,
    lock: Option<DecLockRefParams>,
    publish_node_ids: Vec<NodeId>,
}

/// One rank's prefix cache over key type `K` (tokens or bigrams).
pub struct PrefixCache<K, B, A, R = LocalOnly>
where
    K: ChildKeyType,
    B: L2Backend,
    A: DeviceKvAllocator<B>,
    R: RankConsensus,
{
    config: CacheConfig,
    tree: UnifiedTreeCore<K>,
    allocator: Arc<A>,
    controller: Option<HiCacheController<B, A>>,
    consensus: R,
    locks: BTreeMap<u64, HeldLock>,
    next_lock: u64,
    /// Keyed by ack id (the backed-up node).
    ongoing_write_through: BTreeMap<NodeId, OngoingWriteThrough>,
    /// Keyed by the loaded node (the ack id).
    ongoing_load_back: BTreeMap<NodeId, OngoingLoadBack>,
    storage: Option<StorageState>,
    counters: CacheCounters,
    /// See `set_write_back_deferred`.
    write_back_deferred: bool,
    /// Whether a load-back short of device room waits for the backups in
    /// flight before giving up (on by default).
    load_back_waits_for_backups: bool,
}

impl<K, B, A, R> PrefixCache<K, B, A, R>
where
    K: ChildKeyType,
    B: L2Backend,
    A: DeviceKvAllocator<B>,
    R: RankConsensus,
{
    /// `controller` must be `Some` exactly when `config.write_policy` is.
    pub fn new(
        config: CacheConfig,
        allocator: Arc<A>,
        controller: Option<HiCacheController<B, A>>,
        consensus: R,
    ) -> Result<Self, CacheError> {
        let (has_swa, has_state) = match config.components.as_slice() {
            [TreeComponent::Full] => (false, false),
            [TreeComponent::Full, TreeComponent::Swa { .. }] => (true, false),
            [TreeComponent::Full, TreeComponent::State { .. }] => (false, true),
            // A per-request SWA ring plus snapshots of it at node ends.
            [
                TreeComponent::Full,
                TreeComponent::Swa {
                    request_ring: true, ..
                },
                TreeComponent::State { .. },
            ] => (true, true),
            other => {
                return Err(CacheError::Unsupported(format!(
                    "tree components {other:?}: [Full], [Full, Swa], [Full, State] and [Full, Swa (ring), State] are wired so far"
                )));
            }
        };
        if has_state && allocator.state_ops().is_none() {
            return Err(CacheError::Unsupported(
                "a State component needs an allocator with state_ops()".into(),
            ));
        }
        if has_state
            && let Some(c) = &controller
        {
            let entry = c.host().entry(PoolName::Mamba);
            if !entry.is_some_and(|e| e.allocator.is_some() && e.device.is_some()) {
                return Err(CacheError::Unsupported(
                    "a host tier with a State component needs a PoolName::Mamba host pool with device hooks".into(),
                ));
            }
        }
        let ring = config.swa_request_ring();
        if has_swa && allocator.swa_ops().is_none() {
            return Err(CacheError::Unsupported(
                "a Swa component needs an allocator with swa_ops()".into(),
            ));
        }
        // A ring has no host copy: upstream builds no SWA host pool for it
        // ("unified_kv keeps SWA as a device-only ring", swa.rs
        // `build_hicache_transfers`), and the ring validator accepts a
        // backed-up Full node with no SWA value.
        if ring
            && let Some(c) = &controller
            && c.host().entry(PoolName::Swa).is_some()
        {
            return Err(CacheError::Unsupported(
                "a per-request SWA ring takes no Swa host pool".into(),
            ));
        }
        if has_swa
            && !ring
            && let Some(c) = &controller
        {
            let entry = c.host().entry(PoolName::Swa);
            if !entry.is_some_and(|e| e.allocator.is_some() && e.device.is_some()) {
                return Err(CacheError::Unsupported(
                    "a host tier with a Swa component needs a Swa host pool with device hooks".into(),
                ));
            }
        }
        if let Some((name, s)) = config.sidecars.iter().find(|(_, s)| s.anchor == Anchor::Swa && !has_swa) {
            return Err(CacheError::Unsupported(format!(
                "sidecar {name:?} follows {:?} but no Swa component is configured",
                s.anchor
            )));
        }
        if config.write_policy.is_some() != controller.is_some() {
            return Err(CacheError::Unsupported(
                "a host write policy needs a controller and vice versa".into(),
            ));
        }
        if let (Some(policy), Some(c)) = (config.write_policy, &controller)
            && c.write_policy() != policy {
                return Err(CacheError::Unsupported(format!(
                    "cache write policy {policy:?} differs from the controller's {:?}",
                    c.write_policy()
                )));
            }
        // Write-back is wired for a Full tree on one rank: Swa / State
        // eviction would back up component state mid-walk, and a group of
        // ranks would have to agree on every blocking ack.
        if config.write_policy == Some(WritePolicy::WriteBack) && (has_swa || has_state) {
            return Err(CacheError::Unsupported(
                "write_back is wired for a Full tree only (no Swa or State component)".into(),
            ));
        }
        if config.write_policy == Some(WritePolicy::WriteBack) && consensus.group_size() > 1 {
            return Err(CacheError::Unsupported("write_back is wired for a group of one rank".into()));
        }
        let mut components = vec![FULL];
        if has_swa {
            components.push(SWA);
        }
        if has_state {
            components.push(MAMBA);
        }
        let mut tree = UnifiedTreeCore::new(config.init_params(), components);
        if has_swa && !ring && controller.is_some() {
            tree.set_has_swa_host_pool();
        }
        Ok(PrefixCache {
            config,
            tree,
            allocator,
            controller,
            consensus,
            locks: BTreeMap::new(),
            next_lock: 1,
            ongoing_write_through: BTreeMap::new(),
            ongoing_load_back: BTreeMap::new(),
            storage: None,
            counters: CacheCounters::default(),
            write_back_deferred: false,
            load_back_waits_for_backups: true,
        })
    }

    /// Attach the disk tier: pages backed up to host are then written to
    /// `backend`, and `prefetch` can bring them back. Needs the host tier.
    /// `labels` gives the file label (`PoolDecl::label`) of every side pool:
    /// each sidecar, and `PoolName::Swa` / `PoolName::Mamba` with a Swa /
    /// State component. Their pages move with the anchor (Full-anchored
    /// sidecars), with the Swa pool (Swa-anchored sidecars, trailing pages),
    /// or alone (the state, one page).
    pub fn with_storage(
        mut self,
        backend: std::sync::Arc<dyn StorageBackend>,
        host_io: std::sync::Arc<dyn HostPageIo>,
        config: StorageConfig,
        labels: &[(PoolName, String)],
    ) -> Result<Self, CacheError> {
        if self.controller.is_none() {
            return Err(CacheError::Unsupported("the disk tier needs the host tier".into()));
        }
        if self.consensus.group_size() > 1 {
            // Upstream reduces prefetch hits and reads across the group
            // (`_sync_prefetch_hit_query`, `_reduce_prefetch_ack`).
            return Err(CacheError::Unsupported(
                "the disk tier for a group of ranks sharing one tree is not wired so far".into(),
            ));
        }
        if self.config.swa_request_ring() {
            // Upstream: a unified_kv SWA has no host pool, so storage holds no SWA.
            return Err(CacheError::Unsupported(
                "a per-request SWA ring keeps no SWA on the host for the disk tier to restore".into(),
            ));
        }
        let label = |name: PoolName| {
            labels
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, l)| l.clone())
                .ok_or_else(|| CacheError::Unsupported(format!("no file label for {name:?}")))
        };
        let mut kv = vec![StoragePool {
            name: PoolName::Kv,
            label: None,
            hit: crate::spec::PoolHitPolicy::AllPages,
        }];
        let mut swa = Vec::new();
        if self.has_swa() {
            swa.push(StoragePool {
                name: PoolName::Swa,
                label: Some(label(PoolName::Swa)?),
                hit: crate::spec::PoolHitPolicy::TrailingPages,
            });
        }
        for (name, spec) in &self.config.sidecars {
            let pool = StoragePool {
                name: *name,
                label: Some(label(*name)?),
                hit: spec.hit,
            };
            match spec.anchor {
                Anchor::Full => kv.push(pool),
                Anchor::Swa => {
                    if spec.hit != crate::spec::PoolHitPolicy::TrailingPages {
                        return Err(CacheError::Unsupported(format!(
                            "sidecar {name:?} rides the Swa pool, so its storage pages are trailing pages"
                        )));
                    }
                    swa.push(pool);
                }
            }
        }
        let mamba = if self.config.has_state() {
            Some(StoragePool {
                name: PoolName::Mamba,
                label: Some(label(PoolName::Mamba)?),
                hit: crate::spec::PoolHitPolicy::TrailingPages,
            })
        } else {
            None
        };
        self.tree.set_enable_storage(true);
        self.tree.backfill_missing_hash_values();
        self.storage = Some(StorageState {
            worker: StorageWorker::spawn(backend, host_io),
            config,
            layout: StorageLayout { kv, swa, mamba },
            next_id: 1,
            ongoing_backup: BTreeMap::new(),
            pending_backup_acks: std::collections::VecDeque::new(),
            prefetches: BTreeMap::new(),
        });
        Ok(self)
    }

    pub fn page_size(&self) -> usize {
        self.config.page_size
    }

    pub fn counters(&self) -> &CacheCounters {
        &self.counters
    }

    pub fn controller(&self) -> Option<&HiCacheController<B, A>> {
        self.controller.as_ref()
    }

    pub fn controller_mut(&mut self) -> Option<&mut HiCacheController<B, A>> {
        self.controller.as_mut()
    }

    fn swa(&self) -> Result<&dyn SwaKvOps, CacheError> {
        self.allocator
            .swa_ops()
            .ok_or_else(|| CacheError::Tree("SWA action without an SWA allocator".into()))
    }

    fn state(&self) -> Result<&dyn StateSlotOps, CacheError> {
        self.allocator
            .state_ops()
            .ok_or_else(|| CacheError::Tree("State action without state slots".into()))
    }

    fn free_state_slot(&self, slot: u32) -> Result<(), CacheError> {
        self.state()?.free(&slot_tensor(slot));
        Ok(())
    }

    /// A slot for a request's state snapshot (upstream `_alloc_mamba_slot`):
    /// evicts one cached snapshot when none is free. `None` when every
    /// snapshot is locked.
    pub fn alloc_state_slot(&mut self) -> Result<Option<u32>, CacheError> {
        if let Some(t) = self.state()?.alloc(1) {
            return Ok(Some(t.int64_value(&[0]) as u32));
        }
        self.evict_state_slots(1)?;
        Ok(self.state()?.alloc(1).map(|t| t.int64_value(&[0]) as u32))
    }

    /// Evictable and locked snapshot slots in the tree.
    pub fn state_sizes(&self) -> (usize, usize) {
        (self.tree.mamba_evictable_size(), self.tree.mamba_protected_size())
    }

    fn has_swa(&self) -> bool {
        self.config.swa_window().is_some()
    }

    /// Evictable and locked SWA device tokens.
    pub fn swa_sizes(&self) -> (usize, usize) {
        (self.tree.swa_evictable_size(), self.tree.swa_protected_size())
    }

    /// Evictable and locked device tokens (upstream `evictable_size`,
    /// `protected_size`).
    pub fn device_sizes(&self) -> (usize, usize) {
        (self.tree.evictable_size(), self.tree.protected_size())
    }

    /// Tokens trimmed to a whole number of pages, as raw ids for `K`
    /// (a bigram key keeps one extra trailing token).
    fn page_aligned_raw(&self, tokens: &[u32]) -> Vec<i64> {
        let page = self.config.page_size;
        let atoms = if K::IS_BIGRAM {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let aligned = atoms / page * page;
        let raw_len = if K::IS_BIGRAM && aligned > 0 {
            aligned + 1
        } else {
            aligned
        };
        tokens[..raw_len].iter().map(|&t| i64::from(t)).collect()
    }

    fn take_lock(&mut self, node_id: NodeId) -> Result<LockId, CacheError> {
        let receipt = self.tree.inc_lock_ref(node_id, ComponentSet::EMPTY)?;
        let id = self.next_lock;
        self.next_lock += 1;
        self.locks.insert(
            id,
            HeldLock {
                node_id,
                receipt: receipt.to_dec_params(),
            },
        );
        Ok(LockId(id))
    }

    /// Release a lock from `match_prefix` (upstream `unlock`). Releasing an
    /// unknown or already released lock is an error.
    pub fn release(&mut self, lock: LockId) -> Result<(), CacheError> {
        let held = self.locks.remove(&lock.0).ok_or(CacheError::UnknownLock(lock))?;
        self.tree.dec_lock_ref(held.node_id, &held.receipt, false)?;
        Ok(())
    }

    /// Locks currently held (for leak checks).
    pub fn held_locks(&self) -> usize {
        self.locks.len()
    }

    /// Admission match over the first `input_len - 1` tokens of `tokens`
    /// (the last prompt token is always recomputed). Locks the matched path.
    /// A host hit that cannot be loaded now is left out of the hit and
    /// recomputed; `PrefixMatch::load_back` says why.
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
        namespace: Namespace<'_>,
    ) -> Result<PrefixMatch, CacheError> {
        match self.admit_match(tokens, namespace, false)? {
            Admission::Admitted(m) => Ok(m),
            Admission::Deferred(_) => unreachable!("a match that may not defer never defers"),
        }
    }

    /// `match_prefix`, except that a host hit which cannot be loaded now
    /// for want of an event set or device room (`LoadBackReport::deferrable`)
    /// returns `Admission::Deferred`: nothing is locked and no match is
    /// counted, so the caller can keep the request queued and try again
    /// (upstream returns `NO_TOKEN` and the request stays in the waiting
    /// queue). Eviction already done for the attempt stands.
    pub fn match_prefix_or_defer(
        &mut self,
        tokens: &[u32],
        namespace: Namespace<'_>,
    ) -> Result<Admission, CacheError> {
        self.admit_match(tokens, namespace, true)
    }

    fn admit_match(
        &mut self,
        tokens: &[u32],
        namespace: Namespace<'_>,
        may_defer: bool,
    ) -> Result<Admission, CacheError> {
        let limit = tokens.len().saturating_sub(1);
        let raw = self.page_aligned_raw(&tokens[..limit]);
        let key = K::key_from(Cow::Owned(raw));
        let result = self.tree.match_prefix(&MatchPrefixParams {
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
        });
        let mut result = result;
        let actions = std::mem::take(&mut result.cache_actions);
        self.apply_cache_actions(actions)?;
        let root = self.tree.root_node_handle(None);
        let device_len = result.device_prefix_len;
        let last_device = result.last_device_node_id;
        let mut last_node = last_device;
        let mut host_len = 0;
        let mut load_back = LoadBackReport {
            host_hit_len: result.host_hit_length as u32,
            outcome: LoadBackOutcome::NoHostHit,
        };
        // Upstream `init_load_back`: load the host part of the match now.
        if self.controller.is_some()
            && (result.host_hit_length > 0
                || result.swa_host_hit_length > 0
                || result.mamba_host_hit_length > 0
                || self.tree.is_full_device_evicted(result.best_match_node_id)?)
        {
            load_back.outcome = if !self.has_free_load_back_slot() {
                LoadBackOutcome::NoSlot
            } else {
                match self.load_back(result.best_match_node_id)? {
                    LoadBackStep::Loaded => LoadBackOutcome::Loaded,
                    LoadBackStep::BelowThreshold => LoadBackOutcome::BelowThreshold,
                    LoadBackStep::NoRoom => LoadBackOutcome::NoRoom,
                }
            };
            if load_back.outcome == LoadBackOutcome::Loaded {
                let loaded = self
                    .tree
                    .collect_full_device_indices(result.best_match_node_id, last_device)?;
                if loaded.numel() > 0 {
                    host_len = loaded.numel();
                    last_node = result.best_match_node_id;
                }
            }
        }
        if may_defer && load_back.deferrable() {
            self.counters.load_back_deferrals += 1;
            return Ok(Admission::Deferred(load_back));
        }
        match load_back.outcome {
            LoadBackOutcome::NoSlot => self.counters.load_back_skipped_no_slot += 1,
            LoadBackOutcome::NoRoom => self.counters.load_back_skipped_no_room += 1,
            LoadBackOutcome::BelowThreshold => self.counters.load_back_skipped_below_threshold += 1,
            LoadBackOutcome::NoHostHit | LoadBackOutcome::Loaded => {}
        }
        if matches!(load_back.outcome, LoadBackOutcome::NoSlot | LoadBackOutcome::NoRoom) {
            self.counters.load_back_skipped_tokens += u64::from(load_back.host_hit_len);
        }
        let device_indices = self.tree.collect_full_device_indices(last_node, root)?;
        if device_indices.numel() != device_len + host_len {
            return Err(CacheError::Tree(format!(
                "matched {device_len}+{host_len} tokens but collected {} device slots",
                device_indices.numel()
            )));
        }
        let state_slot = if self.config.has_state() {
            let slot = self
                .tree
                .get_component_device_value(last_node, MAMBA)?
                .filter(|v| v.numel() > 0)
                .map(|v| v.int64_value(&[0]) as u32);
            // A hit always ends on a snapshot on device (loaded back if it
            // came from host): the State validator accepts only nodes that
            // hold one, and a host hit is reported only once its load-back
            // is queued, snapshot included.
            if device_len + host_len > 0 && slot.is_none() {
                return Err(CacheError::Tree(format!(
                    "a {}-token hit ends on a node with no State snapshot on device",
                    device_len + host_len
                )));
            }
            slot
        } else {
            None
        };
        let lock = self.take_lock(last_node)?;
        self.counters.match_requests += 1;
        self.counters.match_input_tokens += tokens.len() as u64;
        self.counters.cached_tokens_device += device_len as u64;
        self.counters.cached_tokens_host += host_len as u64;
        Ok(Admission::Admitted(PrefixMatch {
            hit: PrefixHit {
                device_len: device_len as u32,
                host_len: host_len as u32,
                storage_len: 0,
                lock: Some(lock),
            },
            device_indices,
            swa_branching_seqlen: result.swa_branching_seqlen,
            state_slot,
            state_branching_seqlen: result.mamba_branching_seqlen,
            load_back,
        }))
    }

    /// The hit `match_prefix` would see for `tokens`, without admitting
    /// (upstream `touch_prefix`, and the waiting-queue match of the
    /// cache-aware policies). Same key as `match_prefix`; walks the tree,
    /// refreshes recency along the matched path and applies the walk's
    /// cache actions, but takes no lock, queues no load-back and counts
    /// nothing. Call it on queued requests so eviction spares the prefixes
    /// they are about to reuse, and to sort them by hit.
    pub fn peek_prefix(&mut self, tokens: &[u32], namespace: Namespace<'_>) -> Result<PrefixPeek, CacheError> {
        let limit = tokens.len().saturating_sub(1);
        let raw = self.page_aligned_raw(&tokens[..limit]);
        let key = K::key_from(Cow::Owned(raw));
        let mut result = self.tree.match_prefix(&MatchPrefixParams {
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
        });
        let actions = std::mem::take(&mut result.cache_actions);
        self.apply_cache_actions(actions)?;
        Ok(PrefixPeek {
            device_len: result.device_prefix_len,
            host_len: result.host_hit_length,
        })
    }

    /// Whether another load-back may be queued (upstream
    /// `has_free_load_back_slot`): the three per-layer event sets bound
    /// how many load-backs can be in flight.
    pub fn has_free_load_back_slot(&self) -> bool {
        self.controller.as_ref().is_some_and(|c| {
            c.load_acks_in_flight() < crate::hicache::layer_done::NUM_COUNTERS as usize
        })
    }

    /// Load `node_id`'s host-resident path back to device (upstream
    /// `load_back` / `_load_back_transfers`).
    fn load_back(&mut self, node_id: NodeId) -> Result<LoadBackStep, CacheError> {
        let host_anchor = self.tree.inc_host_lock_ref(node_id)?.to_dec_params();
        // Lock the path before building transfers (eviction may run below).
        let ancestor = self.tree.inc_lock_ref(node_id, ComponentSet::EMPTY)?.to_dec_params();
        let outcome = self.load_back_transfers(node_id);
        self.tree.dec_lock_ref(node_id, &ancestor, false)?;
        match outcome {
            Ok(LoadBackStep::Loaded) => {
                let lock = self
                    .tree
                    .inc_lock_ref(node_id, ComponentSet::EMPTY)?
                    .to_dec_params();
                self.ongoing_load_back.insert(
                    node_id,
                    OngoingLoadBack {
                        lock,
                        host_lock: host_anchor,
                    },
                );
                Ok(LoadBackStep::Loaded)
            }
            other => {
                self.tree.dec_host_lock_ref(node_id, &host_anchor)?;
                other
            }
        }
    }

    fn load_back_transfers(&mut self, node_id: NodeId) -> Result<LoadBackStep, CacheError> {
        let (kv_xfer, comp_xfers) = self
            .tree
            .build_load_back_spec(node_id, None)
            .map_err(runtime_err)?;
        let mut comp_xfers = comp_xfers;
        let host_indices = kv_xfer
            .host_indices
            .as_ref()
            .map_or_else(|| Tensor::empty([0], (crate::radix::tensor::Kind::Int64, crate::radix::tensor::Device::Cpu)), Tensor::shallow_clone);
        let kv_tokens = host_indices.numel();
        // Component transfers still run when the Full load is below the
        // threshold (upstream: `kv_tokens < max(1, threshold) and not comp_xfers`).
        if kv_tokens < LOAD_BACK_THRESHOLD.max(1) && comp_xfers.is_empty() {
            return Ok(LoadBackStep::BelowThreshold);
        }
        // Upstream's SWA pool entry reclaims device room on allocation
        // failure (`device_swa_evict_fn` -> `_evict_swa_for_device_alloc`,
        // the shortfall); here the cache reclaims first.
        // The State pool likewise (`device_mamba_evict_fn` ->
        // `_evict_mamba_for_device_alloc`).
        let room = LoadRoom {
            kv_tokens,
            swa_tokens: component_tokens(&comp_xfers, SWA, |t| t.host_indices.as_ref()),
            state_slots: component_tokens(&comp_xfers, MAMBA, |t| t.host_indices.as_ref()),
        };
        if !self.reclaim_load_room(room)? && !self.wait_backups_for_load_room(room)? {
            // A Full shortfall gives the load up, as before; an SWA or State
            // one is left to the pools' own allocation.
            if self.allocator.available_size() < kv_tokens {
                return Ok(LoadBackStep::NoRoom);
            }
        }
        let mut pools = to_op_transfers(&comp_xfers);
        pools.extend(self.sidecar_transfers(Some(&host_indices), &comp_xfers, |t| t.host_indices.as_ref()));
        let controller = self.controller.as_mut().expect("load-back needs a host tier");
        let Some((device_indices, resolved)) = controller.load_with_pools(
            host_indices,
            None,
            Some(node_id),
            (!pools.is_empty()).then_some(pools),
            None,
            None,
        ) else {
            return Ok(LoadBackStep::NoRoom);
        };
        fill_from_resolved(&mut comp_xfers, resolved.as_deref(), |t, r| {
            t.device_indices = r.device_indices.clone();
        });
        let actions = self
            .tree
            .commit_load_back(node_id, device_indices, kv_xfer, comp_xfers)?;
        self.apply_cache_actions(actions)?;
        Ok(LoadBackStep::Loaded)
    }

    /// Evict toward the device room a load-back needs. True when it fits.
    fn reclaim_load_room(&mut self, room: LoadRoom) -> Result<bool, CacheError> {
        let avail = self.allocator.available_size();
        if avail < room.kv_tokens {
            self.evict_for_alloc(room.kv_tokens - avail)?;
        }
        if self.allocator.available_size() < room.kv_tokens {
            return Ok(false);
        }
        let mut fits = true;
        if room.swa_tokens > 0 {
            let swa_avail = self.swa()?.swa_available_size();
            if swa_avail < room.swa_tokens {
                self.evict_for_alloc_components(0, room.swa_tokens - swa_avail)?;
            }
            fits &= self.swa()?.swa_available_size() >= room.swa_tokens;
        }
        if room.state_slots > 0 {
            let avail = self.state()?.available_size();
            if avail < room.state_slots {
                self.evict_state_slots(room.state_slots - avail)?;
            }
            fits &= self.state()?.available_size() >= room.state_slots;
        }
        Ok(fits)
    }

    /// A load-back short of device room: the nodes locked by backups in
    /// flight (a request that has just finished keeps its path locked until
    /// the host copy of its last pages lands) may hold the room it needs.
    /// Retire the oldest backups one at a time, waiting for each copy, and
    /// evict again after each, until the load fits or no backup is left.
    /// True when it fits.
    ///
    /// The wait cannot deadlock: a backup's copy is ordered only behind
    /// device work already submitted (the forward passes that wrote its
    /// pages), never behind anything this thread does after the match, and
    /// queued backups are submitted first. Ranks sharing one tree retire
    /// the same acks in the same order, since they see the same queue and
    /// the same room, so no time limit (which could stop them at different
    /// acks) is needed: the wait is bounded by the copies in flight.
    fn wait_backups_for_load_room(&mut self, room: LoadRoom) -> Result<bool, CacheError> {
        if !self.load_back_waits_for_backups {
            return Ok(false);
        }
        let Some(controller) = self.controller.as_mut() else {
            return Ok(false);
        };
        controller.start_writing()?;
        let started = std::time::Instant::now();
        let mut waited = false;
        let mut fits = false;
        while let Some(ack) = self.controller.as_mut().expect("checked above").pop_write_ack() {
            waited = true;
            self.counters.backup_bytes += ack.num_bytes;
            for ack_id in ack.node_ids {
                self.finish_write_through_ack(ack_id)?;
            }
            if self.reclaim_load_room(room)? {
                fits = true;
                break;
            }
        }
        if waited {
            let elapsed = started.elapsed();
            let ns = elapsed.as_nanos() as u64;
            self.counters.load_back_backup_waits += 1;
            self.counters.load_back_backup_wait_ns += ns;
            self.counters.load_back_backup_wait_max_ns = self.counters.load_back_backup_wait_max_ns.max(ns);
            if elapsed >= SLOW_BACKUP_WAIT {
                self.counters.load_back_backup_slow_waits += 1;
            }
        }
        Ok(fits)
    }

    /// Whether a load-back short of device room waits for the backups in
    /// flight before giving up its host hit (default true).
    pub fn set_load_back_waits_for_backups(&mut self, enabled: bool) {
        self.load_back_waits_for_backups = enabled;
    }

    /// Sidecars riding their anchor pool's indices (upstream
    /// `_build_sidecar_transfers`): a sidecar whose source moves nothing in
    /// this transfer is left out. `kv` is the Full side's indices and
    /// `indices` picks a component transfer's side for this direction.
    fn sidecar_transfers(
        &self,
        kv: Option<&Tensor>,
        comp_xfers: &HashMap<ComponentType, Vec<PoolTransfer>>,
        indices: impl Fn(&PoolTransfer) -> Option<&Tensor>,
    ) -> Vec<OpPoolTransfer> {
        let mut out = Vec::new();
        for (name, spec) in &self.config.sidecars {
            let (source_pool, source) = match spec.anchor {
                Anchor::Full => (PoolName::Kv, kv),
                Anchor::Swa => (
                    PoolName::Swa,
                    comp_xfers.get(&SWA).and_then(|v| v.first()).and_then(&indices),
                ),
            };
            if source.is_none_or(|t| t.numel() == 0) {
                continue;
            }
            out.push(OpPoolTransfer {
                name: *name,
                hit_policy: spec.hit,
                indices_from_pool: Some(source_pool),
                ..Default::default()
            });
        }
        out
    }

    /// Submit every queued load-back as one per-layer H2D (upstream
    /// `ready_to_load_host_cache`). Call once before the forward of a batch
    /// with host hits; bind the returned index with
    /// `LayerDoneCounter::set_consumer`. `None` when nothing is queued.
    pub fn start_loading(&mut self) -> Result<Option<usize>, CacheError> {
        match self.controller.as_mut() {
            Some(c) => Ok(c.start_loading()?),
            None => Ok(None),
        }
    }

    /// Load-backs queued or in flight.
    pub fn pending_load_backs(&self) -> usize {
        self.ongoing_load_back.len()
    }

    /// Run a resumable insert to completion, applying each step's actions
    /// (upstream `insert`).
    fn insert(&mut self, params: &InsertParams<'_, K>) -> Result<crate::radix::unified_tree_core::InsertResult, CacheError> {
        if self.tree.has_ongoing_insert() {
            return Err(CacheError::Tree("re-entrant insert".into()));
        }
        let mut step = self.tree.try_begin_insert(params).map_err(runtime_err)?;
        let outcome = loop {
            if let Err(e) = self.apply_cache_actions(std::mem::take(&mut step.actions)) {
                break Err(e);
            }
            if let Some(result) = step.result.take() {
                break Ok(result);
            }
            match self.tree.try_resume_insert() {
                Ok(next) => step = next,
                Err(e) => break Err(runtime_err(e)),
            }
        };
        // Drain still-pending actions so frees reach the allocator on abort.
        let pending = self.tree.end_insert();
        self.apply_cache_actions(pending)?;
        outcome
    }

    /// Hand a finished request's pages to the tree and release its lock
    /// (upstream `checkpoint_into_tree` for a finished request).
    ///
    /// `tokens` are the request's tokens up to what is cached, `slots` the
    /// device slots holding them (`slots.numel() >= tokens.len()`), and
    /// `prompt_len` the prompt length. The caller then frees
    /// `slots[free_from..]`.
    pub fn cache_finished(
        &mut self,
        tokens: &[u32],
        slots: &Tensor,
        prompt_len: usize,
        namespace: Namespace<'_>,
        state: &mut RequestCacheState,
    ) -> Result<CacheFinished, CacheError> {
        assert!(slots.numel() >= tokens.len(), "a slot per cached token");
        // Upstream SwaComponent::prepare_for_caching_req: stop at the SWA
        // branch boundary so the insert materializes that window.
        let mut tokens = tokens;
        let mut swa_branching_seqlen = None;
        if let Some(branching) = state.swa_branching_seqlen {
            let effective = branching + usize::from(K::IS_BIGRAM);
            if branching > state.protected_len && effective <= tokens.len() {
                tokens = &tokens[..effective];
                swa_branching_seqlen = Some(branching);
            }
        }
        // Upstream MambaComponent::prepare_for_caching_req: cache only up to
        // the snapshot; nothing without one.
        let snapshot = if self.config.has_state() {
            match state.state_snapshot.take() {
                // A snapshot short of the tree-owned prefix adds nothing.
                Some(snap) if snap.tokens < state.protected_len => {
                    self.free_state_slot(snap.slot)?;
                    tokens = &tokens[..0];
                    None
                }
                Some(snap) => {
                    let effective = (snap.tokens + usize::from(K::IS_BIGRAM)).min(tokens.len());
                    tokens = &tokens[..effective];
                    Some(snap)
                }
                None => {
                    tokens = &tokens[..0];
                    None
                }
            }
        } else {
            None
        };
        let raw = self.page_aligned_raw(tokens);
        let key = K::key_from(Cow::Owned(raw));
        let aligned = key.atom_len();
        if aligned == 0 {
            if let Some(snap) = snapshot {
                self.free_state_slot(snap.slot)?;
            }
            if let Some(lock) = state.lock.take() {
                self.release(lock)?;
            }
            return Ok(CacheFinished {
                free_from: state.protected_len,
                prefix_len: 0,
            });
        }
        let values = slots.narrow(0, 0, aligned as i64).copy();
        let params = InsertParams {
            rotation_base: None,
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
            session_id: None,
            value: values.shallow_clone(),
            prev_prefix_len: state.protected_len,
            swa_evicted_seqlen: state.swa_evicted_seqlen,
            swa_branching_seqlen,
            mamba_value: snapshot.map(|s| slot_tensor(s.slot)),
            inserted_len: state.inserted_len,
            priority: state.priority,
            track_adopted_ranges: false,
        };
        let result = self.insert(&params)?;
        // The tree keeps a snapshot it already had (upstream
        // cleanup_after_caching_req frees the donated value on `mamba_exist`).
        if let Some(snap) = snapshot
            && (result.rotation_tail_declined || result.mamba_exist)
        {
            self.free_state_slot(snap.slot)?;
        }
        if result.rotation_tail_declined {
            if let Some(lock) = state.lock.take() {
                self.release(lock)?;
            }
            return Ok(CacheFinished {
                free_from: state.protected_len,
                prefix_len: 0,
            });
        }
        state.inserted_len = state.inserted_len.max(aligned);
        if result.swa_branch_inserted {
            state.swa_branching_seqlen = None;
        }

        // Split the leaf at the prompt boundary so eviction can drop the
        // output KV without the prompt.
        let prompt_raw = self.page_aligned_raw(&tokens[..prompt_len.min(tokens.len())]);
        let prompt_key = K::key_from(Cow::Owned(prompt_raw));
        let prompt_aligned = prompt_key.atom_len();
        // Upstream splits only a lone Full component.
        if self.config.components.len() == 1 && 0 < prompt_aligned && prompt_aligned < aligned {
            let prompt_params = InsertParams {
                key: prompt_key.as_ref(),
                value: values.narrow(0, 0, prompt_aligned as i64),
                prev_prefix_len: prompt_aligned,
                inserted_len: prompt_aligned,
                priority: state.priority.saturating_add(1),
                ..params
            };
            self.insert(&prompt_params)?;
        }

        // The tree's own walk over the inserted key.
        let mut matched = self.tree.match_prefix(&MatchPrefixParams {
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
        });
        let actions = std::mem::take(&mut matched.cache_actions);
        self.apply_cache_actions(actions)?;
        let root = self.tree.root_node_handle(None);
        let new_indices = self
            .tree
            .collect_full_device_indices(matched.last_device_node_id, root)?;
        if state.protected_len > new_indices.numel() + self.config.page_size - 1
            || result.prefix_len > new_indices.numel()
        {
            return Err(CacheError::Tree(format!(
                "protected {} / prefix {} exceed the {} cached slots",
                state.protected_len,
                result.prefix_len,
                new_indices.numel()
            )));
        }
        if let Some(lock) = state.lock.take() {
            self.release(lock)?;
        }
        state.protected_len = new_indices.numel();
        Ok(CacheFinished {
            free_from: state.protected_len,
            prefix_len: result.prefix_len,
        })
    }

    /// Publish a running request's computed tokens (upstream
    /// `checkpoint_into_tree` for an unfinished request, which SGLang runs
    /// after every prefill, `checkpoint_kv_cache`): insert
    /// `[state.protected_len, tokens.len())` page-aligned, then move the
    /// request's lock onto the node the insert ended on and raise
    /// `state.protected_len` to the tree's path. The tree then owns those
    /// pages; the request keeps reading them and later finishes with
    /// [`Self::cache_finished`] from the new protected length.
    ///
    /// `tokens` are the request's tokens up to `up_to`, which must not pass
    /// the prompt (a prefill's `extend_end`; upstream's prompt split cannot
    /// fire there, so none is done), `slots` the device slots holding them.
    /// The SWA branch point cuts the insert as in [`Self::cache_finished`].
    ///
    /// SWA contract (upstream `free_out_of_window_slots`, which the unfinished
    /// path runs by default): the caller frees the request's out-of-window
    /// SWA slots and raises `state.swa_evicted_seqlen` before the call, and
    /// frees again after a branch insert. Without that the insert leaves a
    /// leaf with no live window, which the next match rejects (lost hits).
    ///
    /// A tree with a `State` component is refused (`CacheError::Unsupported`):
    /// its snapshot is handed over only at finish. The finished-request path
    /// is unchanged. See UPSTREAM.md C16.
    pub fn cache_checkpoint(
        &mut self,
        tokens: &[u32],
        slots: &Tensor,
        namespace: Namespace<'_>,
        state: &mut RequestCacheState,
    ) -> Result<CacheCheckpoint, CacheError> {
        assert!(slots.numel() >= tokens.len(), "a slot per cached token");
        if self.config.has_state() {
            return Err(CacheError::Unsupported("checkpointing a running request into a tree with State".into()));
        }
        let mut tokens = tokens;
        let mut swa_branching_seqlen = None;
        if let Some(branching) = state.swa_branching_seqlen {
            let effective = branching + usize::from(K::IS_BIGRAM);
            if branching > state.protected_len && effective <= tokens.len() {
                tokens = &tokens[..effective];
                swa_branching_seqlen = Some(branching);
            }
        }
        let raw = self.page_aligned_raw(tokens);
        let key = K::key_from(Cow::Owned(raw));
        let aligned = key.atom_len();
        // Nothing new to publish: the protected prefix is the tree's already.
        let unchanged = |state: &RequestCacheState| -> Result<CacheCheckpoint, CacheError> {
            Ok(CacheCheckpoint { tree_indices: slots.narrow(0, 0, state.protected_len as i64).copy(), prefix_len: 0 })
        };
        if aligned <= state.protected_len {
            return unchanged(state);
        }
        let values = slots.narrow(0, 0, aligned as i64).copy();
        let params = InsertParams {
            rotation_base: None,
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
            session_id: None,
            value: values.shallow_clone(),
            prev_prefix_len: state.protected_len,
            swa_evicted_seqlen: state.swa_evicted_seqlen,
            swa_branching_seqlen,
            mamba_value: None,
            inserted_len: state.inserted_len,
            priority: state.priority,
            track_adopted_ranges: false,
        };
        let result = self.insert(&params)?;
        if result.rotation_tail_declined {
            // Upstream: the request keeps its own pages; no rebind, no
            // protection change.
            return unchanged(state);
        }
        state.inserted_len = state.inserted_len.max(aligned);
        if result.swa_branch_inserted {
            state.swa_branching_seqlen = None;
        }
        // The tree's own walk over the inserted key.
        let mut matched = self.tree.match_prefix(&MatchPrefixParams {
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
        });
        let actions = std::mem::take(&mut matched.cache_actions);
        self.apply_cache_actions(actions)?;
        let root = self.tree.root_node_handle(None);
        let last = matched.last_device_node_id;
        let tree_indices = self.tree.collect_full_device_indices(last, root)?;
        if state.protected_len > tree_indices.numel() + self.config.page_size - 1
            || result.prefix_len > tree_indices.numel()
        {
            return Err(CacheError::Tree(format!(
                "protected {} / prefix {} exceed the {} cached slots",
                state.protected_len,
                result.prefix_len,
                tree_indices.numel()
            )));
        }
        if let Some(lock) = state.lock.take() {
            self.release(lock)?;
        }
        state.lock = Some(self.take_lock(last)?);
        state.protected_len = tree_indices.numel();
        Ok(CacheCheckpoint { tree_indices, prefix_len: result.prefix_len })
    }

    /// Evict until the device allocator can serve `full_shortfall` more
    /// Full token slots (upstream `evict_for_alloc` for Full). Returns evicted
    /// Full tokens.
    pub fn evict_for_alloc(&mut self, full_shortfall: usize) -> Result<usize, CacheError> {
        self.evict_for_alloc_components(full_shortfall, 0)
            .map(|(full, _)| full)
    }

    /// Evict until the allocator can serve `full_shortfall` more Full slots
    /// and `swa_shortfall` more SWA slots (upstream `evict_for_alloc` /
    /// `_evict_components`; a component's eviction can cascade to its peer).
    /// Returns evicted (Full, SWA) tokens.
    pub fn evict_for_alloc_components(
        &mut self,
        full_shortfall: usize,
        swa_shortfall: usize,
    ) -> Result<(usize, usize), CacheError> {
        let tracker = self.evict_components(full_shortfall, swa_shortfall, 0)?;
        Ok((tracker[&FULL], tracker.get(&SWA).copied().unwrap_or(0)))
    }

    /// Free cached state snapshots until `shortfall` more slots are free
    /// (upstream `evict_for_alloc(mamba_num=..)`). Returns the slots freed.
    pub fn evict_state_slots(&mut self, shortfall: usize) -> Result<usize, CacheError> {
        let tracker = self.evict_components(0, 0, shortfall)?;
        Ok(tracker.get(&MAMBA).copied().unwrap_or(0))
    }

    fn evict_components(
        &mut self,
        full_shortfall: usize,
        swa_shortfall: usize,
        state_shortfall: usize,
    ) -> Result<HashMap<ComponentType, usize>, CacheError> {
        let mut targets: Vec<(ComponentType, usize, usize)> = Vec::new();
        if full_shortfall > 0 {
            targets.push((FULL, full_shortfall, self.allocator.available_size() + full_shortfall));
        }
        // A ring frees nothing when the tree tombstones its window (its
        // capacity is request slots), so no SWA walk runs; upstream's
        // prefill budget never asks for one (`evictable = 0 if req_ring`).
        if swa_shortfall > 0 && !self.config.swa_request_ring() {
            let swa = self.swa()?;
            targets.push((SWA, swa_shortfall, swa.swa_available_size() + swa_shortfall));
        }
        if state_shortfall > 0 {
            let state = self.state()?;
            targets.push((MAMBA, state_shortfall, state.available_size() + state_shortfall));
        }
        let mut tracker: HashMap<ComponentType, usize> = HashMap::from([(FULL, 0)]);
        if self.has_swa() {
            tracker.insert(SWA, 0);
        }
        if self.config.has_state() {
            tracker.insert(MAMBA, 0);
        }
        let write_back = self.config.write_policy == Some(WritePolicy::WriteBack);
        for (ct, request_cnt, target) in targets {
            if self.component_available(ct)? >= target {
                continue;
            }
            // An allocation-driven Full walk runs to the target, not to the
            // shortfall: allocators may hide headroom behind page rounding.
            let quota = if ct == FULL {
                request_cnt.max(tracker[&FULL] + self.tree.full_evictable_size())
            } else {
                request_cnt
            };
            self.tree.evict_device_start(ct, quota);
            let mut batch = WriteBackBatch::default();
            let walk = (|| -> Result<(), CacheError> {
                loop {
                    // Queued victims count as evicted toward the walk's quota.
                    *tracker.entry(ct).or_insert(0) += batch.tokens;
                    let next = self.evict_device_next_node(ct, &mut tracker);
                    *tracker.get_mut(&ct).expect("seeded above") -= batch.tokens;
                    let (node_id, made_progress) = next?;
                    match node_id {
                        // Landing the batch can make queued victims' parents D-leaves.
                        None if !made_progress && !batch.nodes.is_empty() => {
                            self.land_write_back_batch(&mut batch, &mut tracker)?;
                            continue;
                        }
                        None if !made_progress => break,
                        None => {}
                        // A re-admitted parent can sit in the heap twice.
                        Some(node_id) if batch.nodes.contains(&node_id) => {}
                        Some(node_id) => {
                            let (backup, step) = self.tree.evict_device_leaf(node_id, write_back)?;
                            debug_assert!(write_back || backup.is_none(), "write-through never defers a demote");
                            self.free_values(step.device_frees, step.host_frees)?;
                            accumulate(&mut tracker, step.tracker);
                            if let Some(backup) = backup {
                                self.queue_write_back(node_id, &backup, &mut batch, &mut tracker)?;
                            }
                        }
                    }
                    let available = self.component_available(ct)?;
                    if !batch.nodes.is_empty() && available + batch.tokens >= target {
                        self.land_write_back_batch(&mut batch, &mut tracker)?;
                    }
                    if batch.nodes.is_empty() && self.component_available(ct)? >= target {
                        break;
                    }
                }
                Ok(())
            })();
            let landed = self.land_write_back_batch(&mut batch, &mut tracker);
            self.tree.evict_device_end(ct);
            walk?;
            landed?;
        }
        if write_back {
            // Upstream `evict` ends with a blocking `writing_check`.
            self.settle_write_backs()?;
        }
        self.counters.evicted_tokens += tracker[&FULL] as u64;
        Ok(tracker)
    }

    /// Write-back eviction of an unbacked device leaf: queue its copy to host
    /// and its demote in `batch` (upstream `_evict_device_walk`). With no host
    /// room even after landing the batch and host eviction, drop the subtree
    /// uncopied; a subtree a lock or a load-back pins stays on device.
    fn queue_write_back(
        &mut self,
        node_id: NodeId,
        backup: &BackupKV,
        batch: &mut WriteBackBatch,
        tracker: &mut HashMap<ComponentType, usize>,
    ) -> Result<(), CacheError> {
        let mut written = self.execute_and_commit_kv_backup(backup, true)?;
        if written == 0 && !batch.nodes.is_empty() {
            // Landed victims become host-evictable, as they would be by now
            // had each been demoted on its own.
            self.land_write_back_batch(batch, tracker)?;
            written = self.execute_and_commit_kv_backup(backup, true)?;
        }
        if written > 0 {
            batch.nodes.push(node_id);
            batch.tokens += written;
            return Ok(());
        }
        let (dropped, step) = self.tree.drop_subtree_no_host(node_id)?;
        let freed = step.tracker.get(&FULL).copied().unwrap_or(0);
        self.free_values(step.device_frees, step.host_frees)?;
        accumulate(tracker, step.tracker);
        if dropped {
            self.counters.write_back_dropped_tokens += freed as u64;
        }
        Ok(())
    }

    /// Wait once for every queued copy, then demote the queued victims in
    /// order (upstream `_demote_backed_up`). The wait stalls the caller for
    /// the batch's copy time (tokens x bytes per token / D2H bandwidth).
    fn land_write_back_batch(
        &mut self,
        batch: &mut WriteBackBatch,
        tracker: &mut HashMap<ComponentType, usize>,
    ) -> Result<(), CacheError> {
        if batch.nodes.is_empty() {
            return Ok(());
        }
        self.settle_write_backs()?;
        batch.tokens = 0;
        for node_id in std::mem::take(&mut batch.nodes) {
            let step = self.tree.demote(node_id).map_err(runtime_err)?;
            self.free_values(step.device_frees, step.host_frees)?;
            accumulate(tracker, step.tracker);
            self.counters.write_back_backups += 1;
            self.tree.readmit_parent_device_leaf(node_id)?;
        }
        Ok(())
    }

    /// Land every queued write-back copy before its device slots are reused:
    /// fence the forward stream on the copies when the model enabled it and
    /// no disk tier reads the host pages, else wait for them.
    fn settle_write_backs(&mut self) -> Result<(), CacheError> {
        let fence = self.storage.is_none() && self.controller.as_ref().is_some_and(|c| c.write_back_fence());
        if !fence {
            return self.writing_check_blocking();
        }
        if self.write_back_deferred { self.defer_write_backs() } else { self.fence_write_backs() }
    }

    /// Retire every queued and submitted write ack now and leave the copies
    /// running unfenced: the model fences its forward with
    /// `await_write_backs` before it writes slots this eviction freed.
    fn defer_write_backs(&mut self) -> Result<(), CacheError> {
        let controller = self.controller.as_mut().expect("deferring needs a host tier");
        let acks = controller.defer_write_acks()?;
        controller.retire_fenced_writes();
        self.retire_write_back_acks(acks)
    }

    /// Order the forward stream behind every queued and submitted write ack
    /// and retire them now (upstream `_fence_write_back_on_streams`); the
    /// copies complete in the background.
    fn fence_write_backs(&mut self) -> Result<(), CacheError> {
        let controller = self.controller.as_mut().expect("fencing needs a host tier");
        let acks = controller.fence_write_acks()?;
        controller.retire_fenced_writes();
        self.retire_write_back_acks(acks)
    }

    fn retire_write_back_acks(&mut self, acks: Vec<(Vec<NodeId>, u64)>) -> Result<(), CacheError> {
        if !acks.is_empty() {
            self.counters.write_back_fences += 1;
        }
        for (node_ids, num_bytes) in acks {
            self.counters.backup_bytes += num_bytes;
            for ack_id in node_ids {
                self.finish_write_through_ack(ack_id)?;
            }
        }
        if !self.ongoing_write_through.is_empty() {
            return Err(CacheError::Tree(format!(
                "{} backups still pending after every write ack was fenced",
                self.ongoing_write_through.len()
            )));
        }
        Ok(())
    }

    /// Submit every queued backup and retire all write acks, waiting for
    /// each copy (upstream `writing_check(write_back=True)`).
    fn writing_check_blocking(&mut self) -> Result<(), CacheError> {
        let Some(controller) = self.controller.as_mut() else {
            return Ok(());
        };
        controller.start_writing()?;
        let started = std::time::Instant::now();
        let mut waited = false;
        while let Some(ack) = self.controller.as_mut().expect("checked above").pop_write_ack() {
            waited = true;
            self.counters.backup_bytes += ack.num_bytes;
            for ack_id in ack.node_ids {
                self.finish_write_through_ack(ack_id)?;
            }
        }
        if waited {
            self.counters.write_back_waits += 1;
            self.counters.write_back_wait_ns += started.elapsed().as_nanos() as u64;
        }
        if !self.ongoing_write_through.is_empty() {
            return Err(CacheError::Tree(format!(
                "{} backups still pending after every write ack retired",
                self.ongoing_write_through.len()
            )));
        }
        Ok(())
    }

    /// Capacity the component's next allocation could use (upstream
    /// `_component_available_size`).
    fn component_available(&self, ct: ComponentType) -> Result<usize, CacheError> {
        match ct {
            FULL => Ok(self.allocator.available_size()),
            SWA => Ok(self.swa()?.swa_available_size()),
            MAMBA => Ok(self.state()?.available_size()),
        }
    }

    /// One eviction-walk step (upstream `_evict_device_next_node` plus the
    /// binding's `made_progress`).
    fn evict_device_next_node(
        &mut self,
        component_type: ComponentType,
        tracker: &mut HashMap<ComponentType, usize>,
    ) -> Result<(Option<NodeId>, bool), CacheError> {
        let (node_id, step) = self.tree.evict_device_next_node(component_type, tracker);
        if step.mamba_backup_node_id.is_some() || step.swa_backup_node_id.is_some() {
            // Only write-back trees ask for these (swa.rs / mamba.rs device
            // walks gate on `is_write_back`), and write-back is not wired.
            return Err(CacheError::Unsupported(
                "component state backups during eviction (write-back) are not wired so far".into(),
            ));
        }
        let made_progress = node_id.is_some() || !step.tracker.is_empty();
        self.free_values(step.device_frees, step.host_frees)?;
        accumulate(tracker, step.tracker);
        Ok((node_id, made_progress))
    }

    /// Free host slots by evicting host-only leaves (upstream `evict_host`).
    /// Returns freed tokens. A node whose host copy is still being written to
    /// the disk tier is host-locked until `check_events` retires the backup
    /// (as upstream), so it is skipped: to empty the host tier, wait until
    /// `pending_storage_backups()` is 0 first.
    pub fn evict_host(&mut self, num_tokens: usize) -> Result<usize, CacheError> {
        self.evict_host_component(num_tokens, FULL)
    }

    /// Host eviction driven by one component's host pool.
    fn evict_host_component(&mut self, num_tokens: usize, ct: ComponentType) -> Result<usize, CacheError> {
        let step = self.tree.drive_host_eviction(ct, num_tokens);
        let freed = step.tracker.get(&ct).copied().unwrap_or(0);
        self.free_values(step.device_frees, step.host_frees)?;
        Ok(freed)
    }

    /// Free a step's device and host values, in component order.
    fn free_values(
        &mut self,
        device_frees: HashMap<ComponentType, Vec<Tensor>>,
        host_frees: HashMap<ComponentType, Vec<Tensor>>,
    ) -> Result<(), CacheError> {
        let device = sorted_by_component(device_frees);
        let host = sorted_by_component(host_frees);
        let mut first_err = None;
        for (ct, values) in device {
            if let Err(e) = self.free_device_slots(ct, &values) {
                first_err.get_or_insert(e);
            }
        }
        for (ct, values) in host {
            if let Err(e) = self.free_host_slots(ct, &values) {
                first_err.get_or_insert(e);
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    fn free_device_slots(&self, ct: ComponentType, values: &[Tensor]) -> Result<(), CacheError> {
        match ct {
            // Upstream FullComponent.apply_component_action: with SWA enabled a
            // Full device free goes to `full_attn_allocator` (the Full side
            // only); the SWA side arrives as its own SWA free.
            FULL => match self.allocator.swa_ops() {
                Some(swa) => values.iter().for_each(|v| swa.free_full_only(v)),
                None => values.iter().for_each(|v| self.allocator.free(v)),
            },
            SWA => {
                let swa = self.swa()?;
                for v in values {
                    swa.free_swa(v);
                }
            }
            MAMBA => {
                let state = self.state()?;
                values.iter().filter(|v| v.numel() > 0).for_each(|v| state.free(v));
            }
        }
        Ok(())
    }

    /// Point `kept_full` at the SWA slots of `incoming_full` and return them
    /// (upstream `SwaComponent._set_swa`, static-pool path).
    fn set_swa(&self, kept_full: &Tensor, incoming_full: &Tensor) -> Result<Tensor, CacheError> {
        let swa = self.swa()?;
        let swa_value = swa.translate_full_to_swa(incoming_full);
        swa.clear_full_to_swa_mapping(incoming_full);
        swa.set_full_to_swa_mapping(kept_full, &swa_value);
        Ok(swa_value)
    }

    fn free_host_slots(&self, ct: ComponentType, values: &[Tensor]) -> Result<(), CacheError> {
        let Some(controller) = &self.controller else {
            return Err(CacheError::Tree("host frees without a host tier".into()));
        };
        if ct == SWA || ct == MAMBA {
            // Upstream `host_pool_group.free(pool=SWA / MAMBA)` /
            // `append_host_mem_release`.
            let pool = if ct == SWA { PoolName::Swa } else { PoolName::Mamba };
            let transfers: Vec<OpPoolTransfer> = values
                .iter()
                .filter(|v| v.numel() > 0)
                .map(|v| OpPoolTransfer {
                    name: pool,
                    host_indices: Some(v.shallow_clone()),
                    ..Default::default()
                })
                .collect();
            controller
                .release_transfers(&transfers)
                .map_err(|e| CacheError::Controller(e.into()))?;
            return Ok(());
        }
        if ct != FULL {
            return Err(CacheError::Unsupported(format!("{ct:?} host frees")));
        }
        for v in values {
            controller
                .evict_host(v)
                .map_err(|e| CacheError::Controller(e.into()))?;
        }
        Ok(())
    }

    /// Apply actions in order (upstream `_apply_cache_actions`).
    fn apply_cache_actions(&mut self, actions: Vec<CacheAction>) -> Result<(), CacheError> {
        for action in actions {
            self.apply_cache_action(action)?;
        }
        Ok(())
    }

    fn apply_cache_action(&mut self, action: CacheAction) -> Result<(), CacheError> {
        match action {
            CacheAction::FreeDeviceKV(indices) => {
                for v in &indices {
                    self.allocator.free(v);
                }
                Ok(())
            }
            CacheAction::FreeDeviceKVFullOnly(indices) => {
                // The node's SWA is already a tombstone: free the Full side only.
                match self.allocator.swa_ops() {
                    Some(swa) => indices.iter().for_each(|v| swa.free_full_only(v)),
                    None => indices.iter().for_each(|v| self.allocator.free(v)),
                }
                Ok(())
            }
            CacheAction::RebuildFullToSwaMapping {
                full_indices,
                swa_indices,
            } => {
                if full_indices.len() != swa_indices.len() {
                    return Err(CacheError::Tree("unpaired full -> swa rebuild".into()));
                }
                let swa = self.swa()?;
                for (full, s) in full_indices.iter().zip(&swa_indices) {
                    swa.set_full_to_swa_mapping(full, s);
                }
                Ok(())
            }
            CacheAction::RecoverSwaWithLockedFull {
                node_id,
                kept_full,
                incoming_full,
            } => {
                // Keep the locked full; hand the node the incoming ids' SWA
                // slots, free only the incoming full, store the SWA value.
                let swa_value = self.set_swa(&kept_full, &incoming_full)?;
                self.swa()?.free_full_only(&incoming_full);
                self.tree
                    .set_component_device_value(node_id, SWA, swa_value)?;
                Ok(())
            }
            CacheAction::SwaRebuild {
                node_id,
                source_value,
            } => {
                let swa_value = self.swa()?.translate_full_to_swa(&source_value);
                self.tree
                    .set_component_device_value(node_id, SWA, swa_value)?;
                Ok(())
            }
            CacheAction::BackupKV(backup) => self.execute_and_commit_kv_backup(&backup, false).map(|_| ()),
            CacheAction::ReplaceWriteThroughOnNodeSplit {
                ack_id,
                old_node_id,
                new_node_id,
                new_child_node_id,
            } => {
                self.replace_pending_write_through_node(
                    ack_id,
                    old_node_id,
                    &[new_node_id, new_child_node_id],
                );
                Ok(())
            }
            CacheAction::FreeComponentDeviceSlot {
                component_type,
                indices,
            } => self.free_device_slots(component_type, &indices),
            CacheAction::MambaEvictExcessPathStates { tail_node_id } => {
                let step = self.tree.evict_excess_path_states(tail_node_id)?;
                self.free_values(step.device_frees, step.host_frees)
            }
            CacheAction::FreeComponentHostSlot {
                component_type,
                host_indices,
            } => self.free_host_slots(component_type, &host_indices),
        }
    }

    /// Back up `action.node_ids` top-down, stopping at the first failure
    /// (upstream `_execute_and_commit_kv_backup`). Returns the tokens of the
    /// last successful backup. A write-through backup locks its node until
    /// the ack; a write-back one does not (its caller waits for the ack).
    fn execute_and_commit_kv_backup(&mut self, action: &BackupKV, write_back: bool) -> Result<usize, CacheError> {
        let mut written = 0;
        for &node_id in &action.node_ids {
            let (device_value, comp_xfers) = self.tree.build_backup_spec(node_id)?;
            if device_value.numel() == 0 && comp_xfers.is_empty() {
                continue;
            }
            let Some((host_indices, comp_xfers)) =
                self.execute_kv_backup(node_id, &device_value, comp_xfers)?
            else {
                return Ok(0);
            };
            let publish_node_ids = backup_publish_node_ids(node_id, &comp_xfers);
            self.tree
                .commit_backup(node_id, host_indices.shallow_clone(), comp_xfers)?;
            let lock = if write_back {
                None
            } else {
                Some(
                    self.tree
                        .inc_lock_ref(node_id, ComponentSet::EMPTY)?
                        .to_dec_params(),
                )
            };
            let publish_node_ids = self
                .tree
                .mark_write_through_pending(publish_node_ids, node_id)?;
            self.ongoing_write_through.insert(
                node_id,
                OngoingWriteThrough {
                    lock_node_id: node_id,
                    lock,
                    publish_node_ids,
                },
            );
            written = host_indices.numel();
            self.counters.backup_tokens += written as u64;
        }
        Ok(written)
    }


    /// Queue one node's D2H, evicting host leaves first if short
    /// (upstream `_execute_kv_backup`).
    fn execute_kv_backup(
        &mut self,
        node_id: NodeId,
        device_value: &Tensor,
        mut comp_xfers: HashMap<ComponentType, Vec<PoolTransfer>>,
    ) -> Result<Option<(Tensor, CompXfers)>, CacheError> {
        let kv_tokens = device_value.numel();
        let host_avail = self
            .controller
            .as_ref()
            .and_then(|c| c.host().anchor().allocator.as_ref().map(|a| a.available_size()))
            .ok_or_else(|| CacheError::Tree("backup without a host tier".into()))?;
        if host_avail < kv_tokens {
            let needed = kv_tokens - host_avail;
            if self.evict_host(needed)? < needed {
                return Ok(None);
            }
        }
        // Upstream's SWA host pool reclaims on allocation failure with the
        // whole request (`HostPoolGroup.alloc` -> `reclaim(need_size)` ->
        // `evict_host(n, SWA)`); here the cache reclaims first, under the
        // same condition.
        // The State host pool likewise (`host_mamba_evict_fn` =
        // `evict_host(n, MAMBA)`).
        for (ct, pool) in [(SWA, PoolName::Swa), (MAMBA, PoolName::Mamba)] {
            let need = component_tokens(&comp_xfers, ct, |t| t.device_indices.as_ref());
            if need > 0 && self.host_available(pool)? < need {
                self.evict_host_component(need, ct)?;
            }
        }
        let mut pools = to_op_transfers(&comp_xfers);
        pools.extend(self.sidecar_transfers(Some(device_value), &comp_xfers, |t| t.device_indices.as_ref()));
        let controller = self.controller.as_mut().expect("checked above");
        // Deferred submission: the next flush merges pending node backups.
        let Some((host_indices, resolved)) = controller.write_with_pools(
            device_value.shallow_clone(),
            None,
            Some(node_id),
            (!pools.is_empty()).then_some(pools),
            false,
        )?
        else {
            return Ok(None);
        };
        fill_from_resolved(&mut comp_xfers, resolved.as_deref(), |t, r| {
            t.host_indices = r.host_indices.clone();
        });
        Ok(Some((host_indices, comp_xfers)))
    }

    /// Free host slots of one pool.
    fn host_available(&self, pool: PoolName) -> Result<usize, CacheError> {
        self.controller
            .as_ref()
            .and_then(|c| c.host().entry(pool))
            .and_then(|e| e.allocator.as_ref())
            .map(|a| a.available_size())
            .ok_or_else(|| CacheError::Tree(format!("no {pool:?} host pool")))
    }

    /// A split replaced a node awaiting its write-through ack.
    fn replace_pending_write_through_node(
        &mut self,
        ack_id: usize,
        old_node_id: NodeId,
        new_node_ids: &[NodeId],
    ) {
        let Some(pending) = self.ongoing_write_through.get_mut(&ack_id) else {
            return;
        };
        let mut updated = Vec::with_capacity(pending.publish_node_ids.len() + 1);
        let mut replaced = false;
        for &id in &pending.publish_node_ids {
            if id == old_node_id {
                updated.extend_from_slice(new_node_ids);
                replaced = true;
            } else {
                updated.push(id);
            }
        }
        // The lock node stays: the tree carries lock refs across the split.
        if replaced {
            pending.publish_node_ids = updated;
        }
    }

    /// Submit queued host backups as one merged D2H (upstream
    /// `flush_pending_backups`).
    pub fn flush_pending_backups(&mut self) -> Result<(), CacheError> {
        if let Some(c) = self.controller.as_mut() {
            c.start_writing()?;
        }
        Ok(())
    }

    /// Per scheduler step: flush backups, then retire the write acks every
    /// rank of the group has finished (upstream `check_hicache_events`,
    /// `writing_check`).
    pub fn check_events(&mut self) -> Result<(), CacheError> {
        self.flush_pending_backups()?;
        let Some(controller) = self.controller.as_mut() else {
            return Ok(());
        };
        controller.retire_fenced_writes();
        let mut ready = [
            controller.count_ready_write_acks() as i64,
            controller.count_ready_load_acks() as i64,
        ];
        if self.consensus.group_size() > 1 {
            self.consensus.all_reduce_min(&mut ready);
        }
        self.writing_check(ready[0].max(0) as usize)?;
        self.loading_check(ready[1].max(0) as usize)?;
        self.backup_check()
    }

    /// Retire `finish_count` write acks (upstream `writing_check`).
    fn writing_check(&mut self, finish_count: usize) -> Result<(), CacheError> {
        for _ in 0..finish_count {
            let ack = self
                .controller
                .as_mut()
                .expect("checked above")
                .pop_write_ack()
                .ok_or_else(|| CacheError::Tree("agreed on more acks than queued".into()))?;
            self.counters.backup_bytes += ack.num_bytes;
            for ack_id in ack.node_ids {
                self.finish_write_through_ack(ack_id)?;
            }
        }
        Ok(())
    }

    /// Retire `finish_count` load acks (upstream `loading_check`): drop the
    /// load-back locks and unpin the loaded nodes.
    fn loading_check(&mut self, finish_count: usize) -> Result<(), CacheError> {
        for _ in 0..finish_count {
            let controller = self.controller.as_mut().expect("acks need a host tier");
            let ack = controller
                .pop_load_ack()
                .ok_or_else(|| CacheError::Tree("agreed on more load acks than queued".into()))?;
            if let Some(ms) = controller.ack_duration_ms(&ack) {
                self.counters.load_back_ms_total += f64::from(ms);
            }
            self.counters.load_back_bytes += ack.num_bytes;
            for node_id in ack.node_ids {
                let Some(pending) = self.ongoing_load_back.remove(&node_id) else {
                    return Err(CacheError::Tree(format!("no load-back pending for node {node_id}")));
                };
                self.tree.dec_lock_ref(node_id, &pending.lock, false)?;
                self.tree.dec_host_lock_ref(node_id, &pending.host_lock)?;
                // Unpin the loaded nodes; host copies stay as reclaimable duplicates.
                self.tree.finish_load_back(node_id)?;
            }
        }
        Ok(())
    }

    fn finish_write_through_ack(&mut self, ack_id: NodeId) -> Result<(), CacheError> {
        let Some(pending) = self.ongoing_write_through.remove(&ack_id) else {
            return Err(CacheError::Tree(format!("no write-through pending for ack {ack_id}")));
        };
        let publish = pending.publish_node_ids.clone();
        self.tree
            .finish_write_through(pending.publish_node_ids, ack_id)?;
        if let Some(lock) = pending.lock {
            self.tree.dec_lock_ref(pending.lock_node_id, &lock, false)?;
        }
        if self.storage.is_some() {
            // Back up each fragment: after a split the lock node holds only
            // the suffix, and the prefix fragment must be persisted as well.
            for node_id in publish {
                self.write_backup_storage(node_id)?;
            }
        }
        Ok(())
    }

    /// Queue a host -> storage write of `node_id`'s pages (upstream
    /// `write_backup_storage`); the node's host copy stays locked until done.
    /// The anchor group writes every page of the node; a Swa / state host
    /// value rides along as its own group (upstream `BACKUP_STORAGE`
    /// transfers: the node's whole SWA pages under its trailing hashes, the
    /// state under the last hash).
    fn write_backup_storage(&mut self, node_id: NodeId) -> Result<(), CacheError> {
        let Some(spec) = self.tree.build_storage_backup_spec(node_id, false)? else {
            return Ok(());
        };
        let Some(hashes) = spec.hash_value else {
            return Ok(());
        };
        let page = self.config.page_size;
        if spec.host_value.numel() != hashes.len() * page {
            return Err(CacheError::Tree(format!(
                "{} host slots for {} page hashes",
                spec.host_value.numel(),
                hashes.len()
            )));
        }
        let st = self.storage.as_ref().expect("checked by the caller");
        let mut groups = vec![PageGroup {
            slots: page_slots(&spec.host_value, page),
            hashes,
            pools: st.layout.kv.clone(),
        }];
        for (ct, transfers) in sorted_by_component_ref(&spec.comp_xfers) {
            let Some(t) = transfers.first() else { continue };
            let (Some(host), Some(keys)) = (&t.host_indices, &t.keys) else {
                continue;
            };
            let pools = match ct {
                SWA => st.layout.swa.clone(),
                MAMBA => st.layout.mamba.clone().into_iter().collect(),
                _ => Vec::new(),
            };
            if pools.is_empty() {
                return Err(CacheError::Unsupported(format!("{ct:?} storage transfers without a storage pool")));
            }
            let slots = page_slots(host, host_page_tokens(ct, page));
            if slots.len() != keys.len() {
                return Err(CacheError::Tree(format!(
                    "{ct:?}: {} host pages for {} page hashes",
                    slots.len(),
                    keys.len()
                )));
            }
            groups.push(PageGroup {
                hashes: keys.clone(),
                slots,
                pools,
            });
        }
        let lock = self.tree.inc_host_lock_ref(node_id)?.to_dec_params();
        let st = self.storage.as_mut().expect("checked by the caller");
        let id = st.next_id;
        st.next_id += 1;
        st.worker.backup(id, groups);
        st.ongoing_backup.insert(id, (node_id, lock));
        Ok(())
    }

    /// Retire storage backups every rank of the group finished.
    fn backup_check(&mut self) -> Result<(), CacheError> {
        let Some(st) = self.storage.as_mut() else {
            return Ok(());
        };
        st.pending_backup_acks.extend(st.worker.take_backup_acks());
        let mut ready = [st.pending_backup_acks.len() as i64];
        if self.consensus.group_size() > 1 {
            self.consensus.all_reduce_min(&mut ready);
        }
        for _ in 0..ready[0].max(0) {
            let st = self.storage.as_mut().expect("checked above");
            let ack = st.pending_backup_acks.pop_front().expect("counted above");
            let Some((node_id, lock)) = st.ongoing_backup.remove(&ack.id) else {
                return Err(CacheError::Tree(format!("no storage backup {}", ack.id)));
            };
            self.counters.storage_backup_pages += ack.completed_pages as u64;
            self.tree.dec_host_lock_ref(node_id, &lock)?;
        }
        Ok(())
    }

    /// Storage backups queued or running.
    pub fn pending_storage_backups(&self) -> usize {
        self.storage.as_ref().map_or(0, |s| s.ongoing_backup.len())
    }

    /// Start prefetching the uncached part of `tokens` from storage into the
    /// host tier (upstream `prefetch_from_storage`); call when a request
    /// arrives, before it is admitted. `None` when storage is off or the
    /// uncached span is shorter than the threshold. While a prefetch is
    /// pending, poll it with `poll_prefetch` before admitting the request.
    pub fn prefetch(
        &mut self,
        tokens: &[u32],
        namespace: Namespace<'_>,
    ) -> Result<Option<PrefetchId>, CacheError> {
        let Some(threshold) = self.storage.as_ref().map(|s| s.config.prefetch_threshold) else {
            return Ok(None);
        };
        // Match like admission does (all but the last token), then prefetch
        // the page-aligned rest of the whole input, as upstream does with
        // `fill_ids[matched_len:]`.
        let limit = tokens.len().saturating_sub(1);
        let key = K::key_from(Cow::Owned(self.page_aligned_raw(&tokens[..limit])));
        let raw = self.page_aligned_raw(tokens);
        let aligned = raw.len().saturating_sub(usize::from(K::IS_BIGRAM && !raw.is_empty()));
        let mut result = self.tree.match_prefix(&MatchPrefixParams {
            key: key.as_ref(),
            namespace: namespace.as_key_ref(),
        });
        let actions = std::mem::take(&mut result.cache_actions);
        self.apply_cache_actions(actions)?;
        // Upstream `_prefetch_kvcache`: the anchor is the match's
        // `last_host_node`, the span starts after `prefix_len +
        // host_hit_length` (the anchor's depth), and its chain continues from
        // the anchor's own last page hash. A non-root anchor without a host
        // copy means a sure storage miss (the backed-up prefix is contiguous
        // from the root), so nothing is fetched.
        let anchor = result.last_host_node_id;
        let anchor_is_root = self.tree.is_root(anchor)?;
        if !anchor_is_root && !self.tree.node_backuped(anchor)? {
            return Ok(None);
        }
        let prior_hash = self.tree.get_last_hash_value(anchor)?;
        if !anchor_is_root && prior_hash.is_none() {
            return Err(CacheError::Tree("a backed-up prefetch anchor has no page hash".into()));
        }
        let (anchor_extra_key, anchor_salt) = self.tree.prefetch_anchor_info(anchor)?;
        if anchor_extra_key.as_deref().is_some_and(|k| Some(k) != namespace.extra_key)
            || anchor_salt
                .as_deref()
                .is_some_and(|s| Some(s) != namespace.cache_salt.filter(|s| !s.is_empty()))
        {
            return Err(CacheError::Tree("prefetch anchor namespace differs from the request's".into()));
        }
        let depth = result.device_prefix_len + result.host_hit_length;
        if !depth.is_multiple_of(self.config.page_size) || depth > aligned {
            return Err(CacheError::Tree(format!("prefetch anchor depth {depth} is not a page boundary of the input")));
        }
        if aligned - depth < threshold.max(1) {
            return Ok(None);
        }
        // The span's raw ids: a bigram key spans one more raw token.
        let span_raw: Vec<i64> = raw[depth..].to_vec();
        let span_tokens: Vec<u32> = span_raw.iter().map(|&t| t as u32).collect();
        let kind = if K::IS_BIGRAM {
            crate::spec::KeyKind::Bigram
        } else {
            crate::spec::KeyKind::Token
        };
        let hashes = crate::page_key::page_hashes(
            &span_tokens,
            kind,
            namespace,
            prior_hash.as_deref(),
            self.config.page_size,
        );
        // The side pools' placeholders (upstream `prepare_prefetch` +
        // `build_hicache_transfers(PREFETCH)`); their staging waits for the hit.
        let page = self.config.page_size;
        let span_pages = hashes.len();
        let mut comp_xfers: CompXfers = HashMap::new();
        if let Some(window) = self.config.swa_window() {
            // SWA `prepare_prefetch`: the whole window when the span covers
            // it; at the root a shorter sequence's whole SWA is its window;
            // a mid-tree short span would need the window head from the
            // device prefix, which the match validator does not promise.
            let sw_pages = window.div_ceil(page);
            let pages = if span_pages >= sw_pages {
                sw_pages
            } else if anchor_is_root {
                span_pages
            } else {
                0
            };
            let staging_tokens: usize = pages * page;
            if staging_tokens > 0 {
                let built = self
                    .tree
                    .build_hicache_transfers(
                        SWA,
                        anchor,
                        CacheTransferPhase::Prefetch,
                        None,
                        Some(&span_raw),
                        span_pages * page,
                        staging_tokens,
                        prior_hash.as_deref(),
                    )
                    .map_err(runtime_err)?;
                if let Some(t) = built {
                    comp_xfers.insert(SWA, t);
                }
            }
        }
        if self.config.has_state()
            && let Some(t) = self
                .tree
                .build_hicache_transfers(
                    MAMBA,
                    anchor,
                    CacheTransferPhase::Prefetch,
                    None,
                    Some(&span_raw),
                    span_pages * page,
                    1,
                    prior_hash.as_deref(),
                )
                .map_err(runtime_err)?
        {
            comp_xfers.insert(MAMBA, t);
        }
        let swa_pages = comp_xfers
            .get(&SWA)
            .and_then(|t| t.first())
            .and_then(|t| t.keys.as_ref())
            .map(Vec::len);
        let anchor_lock = self.tree.inc_host_lock_ref(anchor)?.to_dec_params();
        let st = self.storage.as_mut().expect("checked above");
        let queries = st.layout.queries(swa_pages, comp_xfers.contains_key(&MAMBA));
        let progress = st.worker.query(hashes.clone(), queries);
        let id = st.next_id;
        st.next_id += 1;
        st.prefetches.insert(
            id,
            OngoingPrefetch {
                anchor,
                anchor_lock,
                raw: span_raw,
                namespace: (
                    namespace.extra_key.map(str::to_owned),
                    namespace.cache_salt.filter(|s| !s.is_empty()).map(str::to_owned),
                ),
                hashes,
                progress,
                host_indices: None,
                comp_xfers,
                started: std::time::Instant::now(),
            },
        );
        Ok(Some(PrefetchId(id)))
    }

    /// Advance a prefetch (upstream `check_prefetch_progress` with the
    /// `timeout` stop policy). Once it reports `Done`, admit the request:
    /// its next `match_prefix` hits the loaded pages on the host tier.
    pub fn poll_prefetch(&mut self, id: PrefetchId) -> Result<PrefetchStatus, CacheError> {
        let page = self.config.page_size;
        let st = self.storage.as_mut().ok_or_else(|| CacheError::Tree("no disk tier".into()))?;
        let threshold = st.config.prefetch_threshold;
        let (base, per_ki) = (st.config.timeout_base_s, st.config.timeout_per_ki_token_s);
        let mut pf = st
            .prefetches
            .remove(&id.0)
            .ok_or_else(|| CacheError::Tree(format!("unknown prefetch {}", id.0)))?;
        // Phase 1: the existence query.
        if pf.host_indices.is_none() {
            let Some(hit_pages) = pf.progress.hit_pages() else {
                st.prefetches.insert(id.0, pf);
                return Ok(PrefetchStatus::Pending);
            };
            if hit_pages * page < threshold.max(1) {
                return self.finish_prefetch(pf, &[]);
            }
            pf.hashes.truncate(hit_pages);
            let need = hit_pages * page;
            let Some(host_indices) = self.alloc_prefetch_host(need)? else {
                self.counters.storage_prefetch_unfulfilled_tokens += need as u64;
                return self.finish_prefetch(pf, &[]);
            };
            pf.host_indices = Some(host_indices);
            if !self.stage_prefetch_components(&mut pf)? {
                self.counters.storage_prefetch_unfulfilled_tokens += need as u64;
                return self.finish_prefetch(pf, &[]);
            }
            let groups = self.prefetch_groups(&pf);
            let st = self.storage.as_mut().expect("checked above");
            st.worker.read(groups, &pf.progress);
            st.prefetches.insert(id.0, pf);
            return Ok(PrefetchStatus::Pending);
        }
        // Phase 2: the read, bounded by the timeout.
        let pages = pf.hashes.len();
        let timeout = base + (pages * page) as f64 / 1024.0 * per_ki;
        if !pf.progress.read_finished() {
            if pf.started.elapsed().as_secs_f64() <= timeout {
                st.prefetches.insert(id.0, pf);
                return Ok(PrefetchStatus::Pending);
            }
            pf.progress.terminate();
        }
        // The worker stops after the page in flight; then its slots are ours.
        let completed = pf.progress.wait_read_finished();
        self.finish_prefetch(pf, &completed)
    }

    /// Host slots for a prefetch, evicting host leaves when short.
    fn alloc_prefetch_host(&mut self, need: usize) -> Result<Option<Tensor>, CacheError> {
        let allocator = self
            .controller
            .as_ref()
            .and_then(|c| c.host().anchor().allocator.clone())
            .ok_or_else(|| CacheError::Tree("prefetch without a host tier".into()))?;
        let avail = allocator.available_size();
        if avail < need {
            self.evict_host(need - avail)?;
        }
        allocator
            .alloc(need)
            .map_err(|e| CacheError::Controller(e.into()))
    }

    /// Host slots of a component's host pool, evicting that pool's host
    /// leaves when short (upstream `alloc_prefetch_staging`).
    fn alloc_component_host(&mut self, ct: ComponentType, n: usize) -> Result<Option<Tensor>, CacheError> {
        let pool = if ct == SWA { PoolName::Swa } else { PoolName::Mamba };
        let allocator = self
            .controller
            .as_ref()
            .and_then(|c| c.host().entry(pool))
            .and_then(|e| e.allocator.clone())
            .ok_or_else(|| CacheError::Tree(format!("no {pool:?} host pool")))?;
        if allocator.available_size() < n {
            self.evict_host_component(n, ct)?;
        }
        allocator
            .alloc(n)
            .map_err(|e| CacheError::Controller(e.into()))
    }

    /// Stage the side pools next to the KV staging, all or none (upstream
    /// `_alloc_prefetch_aux_staging`), each sized to the hit and keyed by
    /// the hit's trailing page hashes (upstream `_sync_trailing_keys`).
    /// False when a pool could not be staged; nothing stays staged then.
    fn stage_prefetch_components(&mut self, pf: &mut OngoingPrefetch) -> Result<bool, CacheError> {
        let page = self.config.page_size;
        let hit_pages = pf.hashes.len();
        for ct in [SWA, MAMBA] {
            let Some(transfers) = pf.comp_xfers.get(&ct) else { continue };
            for i in 0..transfers.len() {
                let wanted = pf.comp_xfers[&ct][i].keys.as_ref().map_or(0, Vec::len);
                let pages = wanted.min(hit_pages);
                if pages == 0 {
                    continue;
                }
                let Some(host) = self.alloc_component_host(ct, pages * host_page_tokens(ct, page))? else {
                    self.release_prefetch_components(&mut pf.comp_xfers)?;
                    return Ok(false);
                };
                let t = &mut pf.comp_xfers.get_mut(&ct).expect("checked above")[i];
                t.keys = Some(pf.hashes[hit_pages - pages..].to_vec());
                t.host_indices = Some(host);
            }
        }
        Ok(true)
    }

    /// Give back the side pools' staged host slots.
    fn release_prefetch_components(&self, comp_xfers: &mut CompXfers) -> Result<(), CacheError> {
        for ct in [SWA, MAMBA] {
            for t in comp_xfers.get_mut(&ct).into_iter().flatten() {
                if let Some(host) = t.host_indices.take() {
                    self.free_host_slots(ct, &[host])?;
                }
            }
        }
        Ok(())
    }

    /// The read's page groups: the anchor's first, then each staged side
    /// pool's (upstream `_page_transfer` then `_page_transfer_sidecar`).
    fn prefetch_groups(&self, pf: &OngoingPrefetch) -> Vec<PageGroup> {
        let page = self.config.page_size;
        let layout = &self.storage.as_ref().expect("prefetch needs storage").layout;
        let mut groups = vec![PageGroup {
            hashes: pf.hashes.clone(),
            slots: page_slots(pf.host_indices.as_ref().expect("staged"), page),
            pools: layout.kv.clone(),
        }];
        for ct in Self::staged_components(pf) {
            let t = &pf.comp_xfers[&ct][0];
            groups.push(PageGroup {
                hashes: t.keys.clone().expect("staged keys"),
                slots: page_slots(t.host_indices.as_ref().expect("staged"), host_page_tokens(ct, page)),
                pools: if ct == SWA {
                    layout.swa.clone()
                } else {
                    layout.mamba.clone().into_iter().collect()
                },
            });
        }
        groups
    }

    /// Side components with staged host slots, in read-group order.
    fn staged_components(pf: &OngoingPrefetch) -> Vec<ComponentType> {
        [SWA, MAMBA]
            .into_iter()
            .filter(|ct| {
                pf.comp_xfers
                    .get(ct)
                    .and_then(|t| t.first())
                    .is_some_and(|t| t.host_indices.is_some())
            })
            .collect()
    }

    /// Insert the loaded pages as host nodes, release what the tree did not
    /// take and the anchor lock (upstream `_handle_prefetch_result`).
    /// `completed` holds the leading pages read per page group, the anchor's
    /// first; empty when nothing was read.
    fn finish_prefetch(&mut self, mut pf: OngoingPrefetch, completed: &[usize]) -> Result<PrefetchStatus, CacheError> {
        let page = self.config.page_size;
        let host_allocator = self
            .controller
            .as_ref()
            .and_then(|c| c.host().anchor().allocator.clone())
            .expect("prefetch needs a host tier");
        let free_kv = |t: &Tensor| host_allocator.free(t).map_err(|e| CacheError::Controller(e.into()));
        let staged = Self::staged_components(&pf);
        let mut loaded = 0;
        if let Some(host_indices) = pf.host_indices.take() {
            let completed_pages = completed.first().copied().unwrap_or(0);
            let completed_tokens = completed_pages * page;
            let allocated = host_indices.numel();
            // With side pools a fetch is all or nothing (upstream
            // `_check_hybrid_prefetch_result`): a window or state cannot be
            // cut page by page, so any shortfall discards it all.
            let mut extra_pool_hit_pages = HashMap::new();
            let mut all_succeeded = completed_pages == pf.hashes.len();
            for (i, ct) in staged.iter().enumerate() {
                let got = completed.get(i + 1).copied().unwrap_or(0);
                let wanted = pf.comp_xfers[ct][0].keys.as_ref().map_or(0, Vec::len);
                all_succeeded &= got == wanted;
                extra_pool_hit_pages.insert(if *ct == SWA { PoolName::Swa } else { PoolName::Mamba }, got);
            }
            let usable_tokens = if !staged.is_empty() && !all_succeeded { 0 } else { completed_tokens };
            if usable_tokens < allocated {
                self.counters.storage_prefetch_unfulfilled_tokens += (allocated - usable_tokens) as u64;
                free_kv(&host_indices.narrow(0, usable_tokens as i64, (allocated - usable_tokens) as i64))?;
            }
            if usable_tokens == 0 {
                self.release_prefetch_components(&mut pf.comp_xfers)?;
            } else {
                let raw_len = usable_tokens + usize::from(K::IS_BIGRAM);
                let key = K::key_from(Cow::Owned(pf.raw[..raw_len].to_vec()));
                let fetched = host_indices.narrow(0, 0, usable_tokens as i64).copy();
                let ns = Namespace {
                    extra_key: pf.namespace.0.as_deref(),
                    cache_salt: pf.namespace.1.as_deref(),
                };
                let mut insert = self
                    .tree
                    .insert_host_in_namespace(
                        pf.anchor,
                        ns.as_key_ref(),
                        key.into_owned(),
                        fetched.shallow_clone(),
                        pf.hashes[..completed_pages].to_vec(),
                    )
                    .map_err(runtime_err)?;
                let actions = std::mem::take(&mut insert.cache_actions);
                self.apply_cache_actions(actions)?;
                if insert.host_insert_dropped {
                    free_kv(&fetched)?;
                    self.release_prefetch_components(&mut pf.comp_xfers)?;
                } else {
                    if !staged.is_empty() {
                        // Hang the window / state host values on the new
                        // nodes (upstream `commit_hicache_transfers(PREFETCH)`).
                        let result = PoolTransferResult {
                            kv_hit_pages: completed_pages,
                            extra_pool_hit_pages,
                        };
                        let mut actions = Vec::new();
                        self.tree.commit_hicache_transfers(
                            pf.anchor,
                            CacheTransferPhase::Prefetch,
                            std::mem::take(&mut pf.comp_xfers),
                            &mut actions,
                            Some(&mut insert),
                            Some(&result),
                        )?;
                        self.apply_cache_actions(actions)?;
                    }
                    // Pages the tree already held are duplicates.
                    if insert.prefix_len > 0 {
                        free_kv(&fetched.narrow(0, 0, insert.prefix_len as i64))?;
                    }
                    loaded = usable_tokens - insert.prefix_len;
                }
            }
        }
        self.tree.dec_host_lock_ref(pf.anchor, &pf.anchor_lock)?;
        self.counters.prefetched_tokens += loaded as u64;
        Ok(PrefetchStatus::Done { loaded_tokens: loaded })
    }

    /// Abandon a prefetch (request aborted): wait for the page in flight and
    /// release everything it held.
    pub fn cancel_prefetch(&mut self, id: PrefetchId) -> Result<(), CacheError> {
        let st = self.storage.as_mut().ok_or_else(|| CacheError::Tree("no disk tier".into()))?;
        let Some(mut pf) = st.prefetches.remove(&id.0) else {
            return Ok(());
        };
        pf.progress.terminate();
        if let Some(host_indices) = &pf.host_indices {
            pf.progress.wait_read_finished();
            let allocator = self
                .controller
                .as_ref()
                .and_then(|c| c.host().anchor().allocator.clone())
                .expect("prefetch needs a host tier");
            allocator
                .free(host_indices)
                .map_err(|e| CacheError::Controller(e.into()))?;
            self.release_prefetch_components(&mut pf.comp_xfers)?;
        }
        self.tree.dec_host_lock_ref(pf.anchor, &pf.anchor_lock)?;
        Ok(())
    }

    /// Prefetches started and not yet finished or cancelled.
    pub fn pending_prefetches(&self) -> usize {
        self.storage.as_ref().map_or(0, |s| s.prefetches.len())
    }

    /// Write-throughs submitted or queued but not yet acknowledged.
    pub fn pending_write_throughs(&self) -> usize {
        self.ongoing_write_through.len()
    }

    /// Let write-back eviction order the forward stream behind its copies
    /// instead of blocking the host until they land. Off by default.
    ///
    /// The model must run its forward, and every other write into device KV
    /// slots, on the stream the backend's `None` names, issued after the
    /// eviction that freed the slots; loads are fenced behind that stream.
    /// With a disk tier attached the copies are still waited for (it reads
    /// the host pages on the host).
    pub fn set_write_back_fence(&mut self, enabled: bool) -> Result<(), CacheError> {
        if enabled && self.config.write_policy != Some(WritePolicy::WriteBack) {
            return Err(CacheError::Unsupported("the write-back fence needs the write_back policy".into()));
        }
        if let Some(c) = self.controller.as_mut() {
            c.set_write_back_fence(enabled);
        }
        Ok(())
    }

    /// Fenced write-back copies not yet seen complete by `check_events`.
    pub fn fenced_write_backs_in_flight(&self) -> usize {
        self.controller.as_ref().map_or(0, |c| c.fenced_writes_in_flight())
    }

    /// With the write-back fence on, leave eviction's copies unfenced until
    /// the model calls `await_write_backs`. Off by default; implies the
    /// fence.
    ///
    /// The model must call `await_write_backs` before any forward that
    /// writes a device KV slot allocated after an eviction (on the stream
    /// the backend's `None` names). A model that reserves a request's slots
    /// at admission and never allocates during decode needs to call it only
    /// before steps that write freshly admitted requests. Loads wait for the
    /// copies on their own stream.
    pub fn set_write_back_deferred(&mut self, enabled: bool) -> Result<(), CacheError> {
        if enabled {
            self.set_write_back_fence(true)?;
        }
        self.write_back_deferred = enabled;
        Ok(())
    }

    /// Order the current (forward) stream behind every write-back copy left
    /// unfenced; no host wait. Returns whether any copy was still running.
    pub fn await_write_backs(&mut self) -> bool {
        let Some(controller) = self.controller.as_mut() else {
            return false;
        };
        let waited = controller.fence_deferred_writes() > 0;
        if waited {
            self.counters.write_back_awaits += 1;
        }
        waited
    }

    /// Write-back copies the forward stream is not yet fenced on.
    pub fn deferred_write_backs_in_flight(&self) -> usize {
        self.controller.as_ref().map_or(0, |c| c.deferred_writes_in_flight())
    }

    /// Check every tree invariant (tests and debug builds).
    ///
    /// Call it at a quiescent point: after `check_events` has retired every
    /// load-back. Under write-through a load-back sets no pin, and the
    /// tree's set of nodes holding Full on both device and host is refreshed
    /// only when the load-back finishes, so a check in between reports those
    /// nodes as missing (as upstream does).
    pub fn sanity_check(&self) -> Result<(), String> {
        let wt: Vec<(i64, NodeId)> = self
            .ongoing_write_through
            .keys()
            .map(|&id| (id as i64, id))
            .collect();
        let lb: Vec<(i64, NodeId)> = self
            .ongoing_load_back
            .keys()
            .map(|&id| (id as i64, id))
            .collect();
        self.tree.try_sanity_check(&wt, &lb)
    }
}

/// The acked node plus every node a component transfer covers, deduplicated
/// in first-seen order (upstream `_backup_publish_node_ids`).
fn backup_publish_node_ids(
    node_id: NodeId,
    comp_xfers: &HashMap<ComponentType, Vec<PoolTransfer>>,
) -> Vec<NodeId> {
    let mut ids: Vec<NodeId> = Vec::new();
    for (_, transfers) in sorted_by_component_ref(comp_xfers) {
        for t in transfers {
            for &id in t.nodes_to_load.iter().flatten() {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
    }
    if !ids.contains(&node_id) {
        ids.push(node_id);
    }
    ids
}

fn accumulate(tracker: &mut HashMap<ComponentType, usize>, delta: HashMap<ComponentType, usize>) {
    for (ct, n) in delta {
        *tracker.entry(ct).or_insert(0) += n;
    }
}

/// Map entries in component order: std `HashMap` order differs per process.
fn sorted_by_component<V>(map: HashMap<ComponentType, V>) -> Vec<(ComponentType, V)> {
    let mut v: Vec<_> = map.into_iter().collect();
    v.sort_by_key(|(ct, _)| ct.idx());
    v
}

fn sorted_by_component_ref<V>(map: &HashMap<ComponentType, V>) -> Vec<(ComponentType, &V)> {
    let mut v: Vec<_> = map.iter().map(|(ct, x)| (*ct, x)).collect();
    v.sort_by_key(|(ct, _)| ct.idx());
    v
}

/// One state slot as a tree value.
fn slot_tensor(slot: u32) -> Tensor {
    Tensor::from_indices(vec![slot], (crate::radix::tensor::Kind::Int64, crate::radix::tensor::Device::Cpu))
}

/// Per-component transfers of one tree operation.
type CompXfers = HashMap<ComponentType, Vec<PoolTransfer>>;

/// Tokens a component's transfers move on the side `indices` picks.
fn component_tokens(
    comp_xfers: &HashMap<ComponentType, Vec<PoolTransfer>>,
    ct: ComponentType,
    indices: impl Fn(&PoolTransfer) -> Option<&Tensor>,
) -> usize {
    comp_xfers
        .get(&ct)
        .into_iter()
        .flatten()
        .filter_map(&indices)
        .map(Tensor::numel)
        .sum()
}

/// The tree's component transfers as controller transfers, in component order.
fn to_op_transfers(comp_xfers: &HashMap<ComponentType, Vec<PoolTransfer>>) -> Vec<OpPoolTransfer> {
    sorted_by_component_ref(comp_xfers)
        .into_iter()
        .flat_map(|(_, ts)| ts.iter())
        .map(|t| OpPoolTransfer {
            name: t.name,
            host_indices: t.host_indices.as_ref().map(Tensor::shallow_clone),
            device_indices: t.device_indices.as_ref().map(Tensor::shallow_clone),
            keys: t.keys.clone(),
            hit_policy: t.hit_policy,
            indices_from_pool: None,
        })
        .collect()
}

/// Copy what the controller resolved back onto the tree's transfers, which
/// `to_op_transfers` emitted first and in the same order.
fn fill_from_resolved(
    comp_xfers: &mut HashMap<ComponentType, Vec<PoolTransfer>>,
    resolved: Option<&[OpPoolTransfer]>,
    mut fill: impl FnMut(&mut PoolTransfer, &OpPoolTransfer),
) {
    let Some(resolved) = resolved else { return };
    let mut cts: Vec<ComponentType> = comp_xfers.keys().copied().collect();
    cts.sort_by_key(|ct| ct.idx());
    let mut it = resolved.iter();
    for ct in cts {
        for t in comp_xfers.get_mut(&ct).expect("key listed above") {
            let r = it.next().expect("one resolved transfer per component transfer");
            debug_assert_eq!(r.name, t.name);
            fill(t, r);
        }
    }
}

#[cfg(test)]
#[path = "tests/cache.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/storage.rs"]
mod storage_tests;
