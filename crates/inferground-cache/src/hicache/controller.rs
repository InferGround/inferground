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
// Ported from sglang v0.5.22 (commit baa9befa381511cd4d56f83980951e5a45fffc6d):
// - `python/sglang/srt/managers/cache_controller.py`: `CacheOperation`,
//   `HiCacheAck`, `HiCacheController.{write,start_writing,load,start_loading,
//   evict_host,has_inflight_device_transfers}`;
// - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py`:
//   the side-pool overrides (`allocate_host_transfers`, `write`, `load`,
//   `_resolve_device_transfers`, `_l2_transfers`, `_l2_load_transfers`,
//   `_num_tokens_by_pool`, `_transfer_num_bytes`);
// - `python/sglang/srt/mem_cache/pool_host/group.py`: `resolve_host_transfers`,
//   `release_transfers`.
// Python -> Rust. Storage (L3) threads live in `crate::storage`. See UPSTREAM.md.

//! Device-tier half of the host-cache controller: queues device<->host
//! copies for the anchor pool and its side pools, submits them on the two
//! transfer streams, and hands back acks the cache polls.

use std::collections::VecDeque;
use std::sync::Arc;

use super::backend::{
    BackendError, DeviceKvAllocator, L2Backend, L2Transfer, LayerMapper, TransferDirection,
};
use super::host_alloc::{HostAllocError, HostSlotAllocator};
use super::l2::L2TransferEngine;
use super::layer_done::LayerDoneCounter;
use crate::radix::node::NodeId;
use crate::radix::tensor::{Device, Kind, Tensor};
use crate::spec::{PoolHitPolicy, PoolName};

/// Host write policy (`--hicache-write-policy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WritePolicy {
    /// Back up every node once it reaches the hit threshold of 1.
    WriteThrough,
    /// Back up a node once its hit count reaches `write_through_threshold`.
    WriteThroughSelective,
    /// Back up only on device eviction.
    WriteBack,
}

/// Per-pool transfer descriptor carried by a cache operation (upstream
/// Python `PoolTransfer`, which adds `indices_from_pool` to the tree's type).
#[derive(Clone, Debug, Default)]
pub struct OpPoolTransfer {
    pub name: PoolName,
    pub host_indices: Option<Tensor>,
    pub device_indices: Option<Tensor>,
    pub keys: Option<Vec<String>>,
    pub hit_policy: PoolHitPolicy,
    /// A sidecar riding another pool's indices; never allocated itself.
    pub indices_from_pool: Option<PoolName>,
}

fn cat_or_none<'a>(parts: impl Iterator<Item = Option<&'a Tensor>>) -> Option<Tensor> {
    let parts: Vec<&Tensor> = parts.flatten().collect();
    if parts.is_empty() {
        None
    } else {
        Some(Tensor::cat(&parts, 0))
    }
}

/// One queued device<->host copy (upstream `CacheOperation`).
#[derive(Debug)]
pub struct CacheOperation {
    pub host_indices: Tensor,
    pub device_indices: Tensor,
    pub node_ids: Vec<NodeId>,
    pub id: u64,
    /// Lower runs first; defaults to creation order.
    pub priority: i64,
    pub pool_transfers: Option<Vec<OpPoolTransfer>>,
}

impl CacheOperation {
    fn new(
        id: u64,
        host_indices: Tensor,
        device_indices: Tensor,
        node_id: Option<NodeId>,
        priority: Option<i64>,
        pool_transfers: Option<Vec<OpPoolTransfer>>,
    ) -> Self {
        CacheOperation {
            host_indices,
            device_indices,
            node_ids: node_id.into_iter().collect(),
            id,
            priority: priority.unwrap_or(id as i64),
            pool_transfers,
        }
    }

    /// Group side-pool transfers by `(name, indices_from_pool)` in first-seen
    /// order and concatenate each group (upstream `_merge_pool_transfers`).
    fn merge_pool_transfers(ops: &[CacheOperation]) -> Option<Vec<OpPoolTransfer>> {
        type GroupKey = (PoolName, Option<PoolName>);
        let mut groups: Vec<(GroupKey, Vec<&OpPoolTransfer>)> = Vec::new();
        for op in ops {
            for t in op.pool_transfers.iter().flatten() {
                let key = (t.name, t.indices_from_pool);
                match groups.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, v)) => v.push(t),
                    None => groups.push((key, vec![t])),
                }
            }
        }
        if groups.is_empty() {
            return None;
        }
        Some(
            groups
                .into_iter()
                .map(|(_, ts)| {
                    let keys: Vec<String> = ts
                        .iter()
                        .filter_map(|t| t.keys.as_ref())
                        .flatten()
                        .cloned()
                        .collect();
                    OpPoolTransfer {
                        name: ts[0].name,
                        host_indices: cat_or_none(ts.iter().map(|t| t.host_indices.as_ref())),
                        device_indices: cat_or_none(ts.iter().map(|t| t.device_indices.as_ref())),
                        keys: if keys.is_empty() { None } else { Some(keys) },
                        hit_policy: ts[0].hit_policy,
                        indices_from_pool: ts[0].indices_from_pool,
                    }
                })
                .collect(),
        )
    }

    /// Merge queued operations into one (upstream `merge_ops`).
    fn merge_ops(id: u64, mut ops: Vec<CacheOperation>) -> CacheOperation {
        assert!(!ops.is_empty());
        if ops.len() == 1 {
            return ops.pop().expect("one op");
        }
        let host_indices = Tensor::cat(&ops.iter().map(|o| &o.host_indices).collect::<Vec<_>>(), 0);
        let device_indices =
            Tensor::cat(&ops.iter().map(|o| &o.device_indices).collect::<Vec<_>>(), 0);
        let priority = ops.iter().map(|o| o.priority).min().expect("non-empty");
        let pool_transfers = Self::merge_pool_transfers(&ops);
        let node_ids = ops.iter().flat_map(|o| o.node_ids.iter().copied()).collect();
        CacheOperation {
            host_indices,
            device_indices,
            node_ids,
            id,
            priority,
            pool_transfers,
        }
    }
}

/// Completion record of one submitted operation (upstream `HiCacheAck`).
pub struct HiCacheAck<B: L2Backend> {
    pub start_event: B::Event,
    pub finish_event: B::Event,
    pub node_ids: Vec<NodeId>,
    pub num_tokens: usize,
    pub timing_enabled: bool,
    /// Tokens moved per pool, excluding sidecars riding another pool.
    pub num_tokens_by_pool: Vec<(PoolName, usize)>,
    /// Bytes moved across all pools, sidecars included.
    pub num_bytes: u64,
    /// Index buffers the device work reads; dropped only after completion.
    _in_flight: Vec<L2Transfer>,
}

/// Device-side hooks of a side pool with its own device allocator (for
/// example a sliding-window pool); upstream `device_alloc_fn`,
/// `device_free_fn`, `device_evict_fn`.
pub struct DevicePoolHooks {
    pub alloc: Box<dyn Fn(usize) -> Option<Tensor> + Send + Sync>,
    pub free: Box<dyn Fn(&Tensor) + Send + Sync>,
    pub evict: Option<Box<dyn Fn(usize) + Send + Sync>>,
}

/// One host pool (upstream `PoolEntry`).
pub struct HostPoolEntry {
    pub name: PoolName,
    /// `None` for sidecars that only ride another pool's indices.
    pub allocator: Option<Arc<HostSlotAllocator>>,
    /// Bytes per token slot across this pool's host layers.
    pub size_per_token: usize,
    pub layer_mapper: Option<LayerMapper>,
    /// Frees host room in this pool by evicting tree nodes (`host_evict_fn`).
    pub host_evict: Option<Box<dyn Fn(usize) + Send + Sync>>,
    pub device: Option<DevicePoolHooks>,
    /// Packed draft-model device pools served by this host pool, by depth.
    pub packed_draft_depths: u32,
}

/// The anchor (Full KV) pool plus every side pool (upstream `HostPoolGroup`).
pub struct HostPoolGroup {
    anchor: HostPoolEntry,
    others: Vec<HostPoolEntry>,
}

impl HostPoolGroup {
    pub fn new(anchor: HostPoolEntry, others: Vec<HostPoolEntry>) -> Self {
        assert!(anchor.allocator.is_some(), "the anchor pool owns host slots");
        HostPoolGroup { anchor, others }
    }

    pub fn anchor(&self) -> &HostPoolEntry {
        &self.anchor
    }

    pub fn entry(&self, name: PoolName) -> Option<&HostPoolEntry> {
        if self.anchor.name == name {
            return Some(&self.anchor);
        }
        self.others.iter().find(|e| e.name == name)
    }

    fn entries(&self) -> impl Iterator<Item = &HostPoolEntry> {
        std::iter::once(&self.anchor).chain(self.others.iter())
    }

    /// Anchor alloc, evicting through the anchor's `host_evict` hook once if
    /// short (upstream `alloc(..., reclaim=...)`).
    fn alloc_anchor(&self, n: usize) -> Result<Option<Tensor>, HostAllocError> {
        alloc_with_reclaim(&self.anchor, n)
    }

    /// Allocate host slots for side pools that need their own, atomically
    /// (upstream `resolve_host_transfers`).
    fn resolve_host_transfers(
        &self,
        transfers: &mut [OpPoolTransfer],
        primary_device: &Tensor,
        primary_host: &Tensor,
    ) -> Result<bool, HostAllocError> {
        // Same order on every rank (upstream sorts by name).
        let mut order: Vec<usize> = (0..transfers.len()).collect();
        order.sort_by_key(|&i| pool_sort_key(transfers[i].name));
        let mut allocated: Vec<usize> = Vec::new();
        let rollback = |transfers: &mut [OpPoolTransfer], allocated: &[usize]| {
            for &i in allocated {
                if let (Some(entry), Some(idx)) = (
                    self.entry(transfers[i].name),
                    transfers[i].host_indices.take(),
                )
                    && let Some(a) = &entry.allocator {
                        a.free(&idx).expect("rollback frees what it allocated");
                    }
            }
        };
        for &i in &order {
            let t = &transfers[i];
            if t.indices_from_pool.is_some() || t.host_indices.is_some() {
                continue;
            }
            let Some(device) = &t.device_indices else { continue };
            let Some(entry) = self.entry(t.name) else { continue };
            let n = device.numel();
            match alloc_with_reclaim(entry, n)? {
                Some(idx) => {
                    transfers[i].host_indices = Some(idx);
                    allocated.push(i);
                }
                None => {
                    rollback(transfers, &allocated);
                    return Ok(false);
                }
            }
        }
        for i in 0..transfers.len() {
            let Some(src) = transfers[i].indices_from_pool else { continue };
            if src == self.anchor.name {
                transfers[i].host_indices = Some(primary_host.shallow_clone());
                if transfers[i].device_indices.is_none() {
                    transfers[i].device_indices = Some(primary_device.shallow_clone());
                }
                continue;
            }
            let source = transfers
                .iter()
                .find(|c| c.indices_from_pool.is_none() && c.name == src)
                .map(|c| (c.host_indices.clone(), c.device_indices.clone()));
            let Some((host, device)) = source else {
                rollback(transfers, &allocated);
                return Ok(false);
            };
            transfers[i].host_indices = host;
            if transfers[i].device_indices.is_none() {
                transfers[i].device_indices = device;
            }
        }
        Ok(true)
    }
}

/// Stable order for pool names (upstream sorts its string-valued enum).
fn pool_sort_key(name: PoolName) -> (u8, u16) {
    match name {
        PoolName::Kv => (0, 0),
        PoolName::Mamba => (1, 0),
        PoolName::Swa => (2, 0),
        PoolName::Indexer => (3, 0),
        PoolName::Sidecar(id) => (4, id),
        PoolName::Draft => (5, 0),
        PoolName::DraftIndexer => (6, 0),
        PoolName::DraftSwa => (7, 0),
    }
}

fn alloc_with_reclaim(entry: &HostPoolEntry, n: usize) -> Result<Option<Tensor>, HostAllocError> {
    let allocator = entry.allocator.as_ref().expect("pool owns host slots");
    if let Some(idx) = allocator.alloc(n)? {
        return Ok(Some(idx));
    }
    if let Some(evict) = &entry.host_evict {
        evict(n);
        return allocator.alloc(n);
    }
    Ok(None)
}

#[derive(Debug, thiserror::Error)]
pub enum ControllerError {
    #[error(transparent)]
    HostAlloc(#[from] HostAllocError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("unresolved L2 transfer for {0:?}")]
    Unresolved(PoolName),
}

/// Anchor host slots plus the resolved side-pool transfers.
type HostAllocation = (Tensor, Option<Vec<OpPoolTransfer>>);

/// The device-tier controller of one rank.
pub struct HiCacheController<B: L2Backend, A: DeviceKvAllocator<B>> {
    engine: L2TransferEngine<B>,
    device_allocator: Arc<A>,
    host: HostPoolGroup,
    write_policy: WritePolicy,
    page_size: usize,
    transfer_layer_id_max: u32,
    layer_done_counter: Arc<LayerDoneCounter<B>>,
    /// Fence H2D behind the forward stream (overlap scheduling).
    load_fence: bool,
    /// Order the forward stream behind write-back copies instead of blocking
    /// the host on them; implies the H2D fence.
    write_back_fence: bool,
    /// Write acks the forward stream was fenced on, kept until their copies
    /// complete (the device work still reads their index buffers).
    fenced_write_acks: VecDeque<HiCacheAck<B>>,
    /// Write acks retired without a fence yet: the caller fences the forward
    /// stream on them (`fence_deferred_writes`) before it writes freed slots.
    deferred_write_acks: VecDeque<HiCacheAck<B>>,
    next_op_id: u64,
    write_queue: Vec<CacheOperation>,
    load_queue: Vec<CacheOperation>,
    ack_write_queue: VecDeque<HiCacheAck<B>>,
    ack_load_queue: VecDeque<HiCacheAck<B>>,
}

impl<B: L2Backend, A: DeviceKvAllocator<B>> HiCacheController<B, A> {
    pub fn new(
        backend: Arc<B>,
        device_allocator: Arc<A>,
        host: HostPoolGroup,
        page_size: usize,
        transfer_layer_id_max: u32,
        write_policy: WritePolicy,
        timing: bool,
    ) -> Self {
        let layer_done_counter =
            Arc::new(LayerDoneCounter::new(Arc::clone(&backend), transfer_layer_id_max));
        HiCacheController {
            engine: L2TransferEngine::new(backend, timing),
            device_allocator,
            host,
            write_policy,
            page_size,
            transfer_layer_id_max,
            layer_done_counter,
            load_fence: false,
            write_back_fence: false,
            fenced_write_acks: VecDeque::new(),
            deferred_write_acks: VecDeque::new(),
            next_op_id: 0,
            write_queue: Vec::new(),
            load_queue: Vec::new(),
            ack_write_queue: VecDeque::new(),
            ack_load_queue: VecDeque::new(),
        }
    }

    pub fn write_policy(&self) -> WritePolicy {
        self.write_policy
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn host(&self) -> &HostPoolGroup {
        &self.host
    }

    /// The counter the forward waits on (`wait_until(layer)`).
    pub fn layer_done_counter(&self) -> &Arc<LayerDoneCounter<B>> {
        &self.layer_done_counter
    }

    /// Enable the H2D fence behind the forward stream (upstream
    /// `load_fence_stream`, set by overlap schedulers).
    pub fn set_load_fence(&mut self, enabled: bool) {
        self.load_fence = enabled;
    }

    /// Fence write-back copies on the forward stream instead of waiting for
    /// them on the host (upstream `_fence_write_back_on_streams`). Loads are
    /// then fenced behind the forward stream too, so a load reads a host page
    /// only after the copy writing it.
    pub fn set_write_back_fence(&mut self, enabled: bool) {
        self.write_back_fence = enabled;
    }

    pub fn write_back_fence(&self) -> bool {
        self.write_back_fence
    }

    /// Submit queued writes and make the current (forward) stream wait for
    /// every write ack; the host does not block. Returns each ack's node ids
    /// and bytes, as `pop_write_ack` would; the acks stay held until
    /// `retire_fenced_writes` sees them complete.
    pub fn fence_write_acks(&mut self) -> Result<Vec<(Vec<NodeId>, u64)>, ControllerError> {
        self.start_writing()?;
        let mut fenced = Vec::with_capacity(self.ack_write_queue.len());
        while let Some(mut ack) = self.ack_write_queue.pop_front() {
            self.engine.backend().wait_event(None, &ack.finish_event);
            fenced.push((std::mem::take(&mut ack.node_ids), ack.num_bytes));
            self.fenced_write_acks.push_back(ack);
        }
        Ok(fenced)
    }

    /// Submit queued writes and hand back every write ack's node ids and
    /// bytes without ordering any stream behind them; the acks stay held
    /// until `fence_deferred_writes` or completion.
    pub fn defer_write_acks(&mut self) -> Result<Vec<(Vec<NodeId>, u64)>, ControllerError> {
        self.start_writing()?;
        let mut deferred = Vec::with_capacity(self.ack_write_queue.len());
        while let Some(mut ack) = self.ack_write_queue.pop_front() {
            deferred.push((std::mem::take(&mut ack.node_ids), ack.num_bytes));
            self.deferred_write_acks.push_back(ack);
        }
        Ok(deferred)
    }

    /// Make the current (forward) stream wait for every deferred write ack
    /// still running. Returns how many it waited on.
    pub fn fence_deferred_writes(&mut self) -> usize {
        self.retire_fenced_writes();
        let n = self.deferred_write_acks.len();
        while let Some(ack) = self.deferred_write_acks.pop_front() {
            self.engine.backend().wait_event(None, &ack.finish_event);
            self.fenced_write_acks.push_back(ack);
        }
        n
    }

    /// Drop the fenced and deferred write acks whose copies completed; never
    /// blocks. Returns how many are still in flight.
    pub fn retire_fenced_writes(&mut self) -> usize {
        let backend = self.engine.backend().as_ref();
        let done = count_ready(backend, &self.fenced_write_acks);
        self.fenced_write_acks.drain(..done);
        let done = count_ready(backend, &self.deferred_write_acks);
        self.deferred_write_acks.drain(..done);
        self.fenced_writes_in_flight()
    }

    /// Fenced or deferred write copies not yet seen complete.
    pub fn fenced_writes_in_flight(&self) -> usize {
        self.fenced_write_acks.len() + self.deferred_write_acks.len()
    }

    /// Deferred write copies the forward stream is not yet fenced on.
    pub fn deferred_writes_in_flight(&self) -> usize {
        self.deferred_write_acks.len()
    }

    fn op_id(&mut self) -> u64 {
        let id = self.next_op_id;
        self.next_op_id += 1;
        id
    }

    /// Load-backs submitted but not yet acknowledged. At most
    /// `LayerDoneCounter`'s three event sets may be in flight (upstream
    /// `has_free_load_back_slot`).
    pub fn load_acks_in_flight(&self) -> usize {
        self.ack_load_queue.len()
    }

    /// Whether queued or unacknowledged transfers still use device rows.
    pub fn has_inflight_device_transfers(&self) -> bool {
        !(self.write_queue.is_empty()
            && self.load_queue.is_empty()
            && self.ack_write_queue.is_empty()
            && self.ack_load_queue.is_empty())
    }

    /// Host slots for the anchor plus resolved side pools, or `None`.
    fn allocate_host_transfers(
        &self,
        device_indices: &Tensor,
        extra_pools: Option<Vec<OpPoolTransfer>>,
    ) -> Result<Option<HostAllocation>, ControllerError> {
        let Some(host_indices) = self.host.alloc_anchor(device_indices.numel())? else {
            return Ok(None);
        };
        let Some(mut pools) = extra_pools.filter(|p| !p.is_empty()) else {
            return Ok(Some((host_indices, None)));
        };
        if !self
            .host
            .resolve_host_transfers(&mut pools, device_indices, &host_indices)?
        {
            self.host
                .anchor
                .allocator
                .as_ref()
                .expect("anchor allocator")
                .free(&host_indices)?;
            return Ok(None);
        }
        Ok(Some((host_indices, Some(pools))))
    }

    /// Queue a device -> host backup; returns the anchor host slots, or `None`
    /// when the host is full.
    pub fn write(
        &mut self,
        device_indices: Tensor,
        priority: Option<i64>,
        node_id: Option<NodeId>,
        extra_pools: Option<Vec<OpPoolTransfer>>,
        flush: bool,
    ) -> Result<Option<Tensor>, ControllerError> {
        Ok(self
            .write_with_pools(device_indices, priority, node_id, extra_pools, flush)?
            .map(|(host, _)| host))
    }

    /// `write`, also returning the side pools with their host slots resolved
    /// (upstream fills the caller's `PoolTransfer` objects in place).
    pub fn write_with_pools(
        &mut self,
        device_indices: Tensor,
        priority: Option<i64>,
        node_id: Option<NodeId>,
        extra_pools: Option<Vec<OpPoolTransfer>>,
        flush: bool,
    ) -> Result<Option<HostAllocation>, ControllerError> {
        let Some((host_indices, pool_transfers)) =
            self.allocate_host_transfers(&device_indices, extra_pools)?
        else {
            return Ok(None);
        };
        let id = self.op_id();
        self.write_queue.push(CacheOperation::new(
            id,
            host_indices.shallow_clone(),
            device_indices,
            node_id,
            priority,
            pool_transfers.clone(),
        ));
        if flush {
            self.start_writing()?;
        }
        Ok(Some((host_indices, pool_transfers)))
    }

    /// Submit every queued write as one merged D2H.
    pub fn start_writing(&mut self) -> Result<(), ControllerError> {
        if self.write_queue.is_empty() {
            return Ok(());
        }
        let id = self.op_id();
        let op = CacheOperation::merge_ops(id, std::mem::take(&mut self.write_queue));
        let transfers = self.l2_transfers(&op)?;
        let num_tokens_by_pool = self.num_tokens_by_pool(&op);
        let num_bytes = self.transfer_num_bytes(&op);
        let (completion, in_flight) = self.engine.submit_device_to_host(transfers)?;
        self.device_allocator
            .set_transfer_done_event(TransferDirection::Write, &completion.finish_event);
        self.ack_write_queue.push_back(HiCacheAck {
            start_event: completion.start_event,
            finish_event: completion.finish_event,
            node_ids: op.node_ids,
            num_tokens: op.device_indices.numel(),
            timing_enabled: completion.timing_enabled,
            num_tokens_by_pool,
            num_bytes,
            _in_flight: in_flight,
        });
        Ok(())
    }

    /// Bind device slots for side pools with their own device allocator,
    /// atomically (upstream `_resolve_device_transfers`).
    fn resolve_device_transfers(
        &self,
        pools: &mut [OpPoolTransfer],
        kv_device: &Tensor,
        kv_host: &Tensor,
    ) -> bool {
        let mut allocated: Vec<usize> = Vec::new();
        let rollback = |pools: &mut [OpPoolTransfer], allocated: &[usize]| {
            for &i in allocated.iter().rev() {
                if let (Some(hooks), Some(idx)) = (
                    self.host.entry(pools[i].name).and_then(|e| e.device.as_ref()),
                    pools[i].device_indices.take(),
                ) {
                    (hooks.free)(&idx);
                }
            }
        };
        for i in 0..pools.len() {
            let p = &pools[i];
            if p.indices_from_pool.is_some() || p.device_indices.is_some() {
                continue;
            }
            let Some(host) = &p.host_indices else { continue };
            let Some(entry) = self.host.entry(p.name) else { continue };
            let Some(hooks) = &entry.device else { continue };
            let size = host.numel();
            let mut idx = (hooks.alloc)(size);
            if idx.is_none()
                && let Some(evict) = &hooks.evict {
                    evict(size);
                    idx = (hooks.alloc)(size);
                }
            match idx {
                Some(idx) => {
                    pools[i].device_indices = Some(idx);
                    allocated.push(i);
                }
                None => {
                    rollback(pools, &allocated);
                    return false;
                }
            }
        }
        for i in 0..pools.len() {
            let Some(src) = pools[i].indices_from_pool else { continue };
            if src == self.host.anchor.name {
                pools[i].host_indices = Some(kv_host.shallow_clone());
                if pools[i].device_indices.is_none() {
                    pools[i].device_indices = Some(kv_device.shallow_clone());
                }
                continue;
            }
            let source = pools
                .iter()
                .find(|c| c.indices_from_pool.is_none() && c.name == src)
                .map(|c| (c.host_indices.clone(), c.device_indices.clone()));
            let Some((host, device)) = source else {
                rollback(pools, &allocated);
                return false;
            };
            pools[i].host_indices = host;
            if pools[i].device_indices.is_none() {
                pools[i].device_indices = device;
            }
        }
        true
    }

    /// Queue a host -> device load into fresh anchor device slots, or into
    /// caller-owned `device_indices` (kept on failure). Side pools bind
    /// against `anchor_indices` (default: the anchor destination slots).
    /// Returns the anchor device slots, or `None` when allocation failed.
    pub fn load(
        &mut self,
        host_indices: Tensor,
        priority: Option<i64>,
        node_id: Option<NodeId>,
        extra_pools: Option<Vec<OpPoolTransfer>>,
        device_indices: Option<Tensor>,
        anchor_indices: Option<Tensor>,
    ) -> Option<Tensor> {
        self.load_with_pools(host_indices, priority, node_id, extra_pools, device_indices, anchor_indices)
            .map(|(device, _)| device)
    }

    /// `load`, also returning the side pools with their device slots resolved.
    /// Fresh anchor slots are Full-only on an SWA allocator (upstream
    /// `full_attn_allocator`): the SWA side loads as its own pool.
    pub fn load_with_pools(
        &mut self,
        host_indices: Tensor,
        priority: Option<i64>,
        node_id: Option<NodeId>,
        extra_pools: Option<Vec<OpPoolTransfer>>,
        device_indices: Option<Tensor>,
        anchor_indices: Option<Tensor>,
    ) -> Option<(Tensor, Option<Vec<OpPoolTransfer>>)> {
        let need_load_kv = host_indices.numel() > 0;
        let caller_owned = device_indices.is_some();
        let device_indices = match device_indices {
            Some(d) => {
                assert_eq!(d.numel(), host_indices.numel());
                d
            }
            None if !need_load_kv => Tensor::empty([0], (Kind::Int64, Device::Cpu)),
            None => match self.device_allocator.swa_ops() {
                Some(swa) => swa.alloc_full_only(host_indices.numel())?,
                None => self.device_allocator.alloc(host_indices.numel())?,
            },
        };
        let mut pool_transfers = extra_pools.filter(|p| !p.is_empty());
        if let Some(pools) = pool_transfers.as_mut() {
            let anchor = anchor_indices.as_ref().unwrap_or(&device_indices);
            if !self.resolve_device_transfers(pools, anchor, &host_indices) {
                if need_load_kv && !caller_owned {
                    match self.device_allocator.swa_ops() {
                        Some(swa) => swa.free_full_only(&device_indices),
                        None => self.device_allocator.free(&device_indices),
                    }
                }
                return None;
            }
        }
        let id = self.op_id();
        self.load_queue.push(CacheOperation::new(
            id,
            host_indices,
            device_indices.shallow_clone(),
            node_id,
            priority,
            pool_transfers.clone(),
        ));
        Some((device_indices, pool_transfers))
    }

    /// Submit every queued load as one merged H2D with per-layer events.
    /// Returns the producer index for `LayerDoneCounter::set_consumer`, or
    /// `None` when nothing was queued.
    pub fn start_loading(&mut self) -> Result<Option<usize>, ControllerError> {
        if self.load_queue.is_empty() {
            return Ok(None);
        }
        let producer_id = self.layer_done_counter.update_producer();
        let id = self.op_id();
        let op = CacheOperation::merge_ops(id, std::mem::take(&mut self.load_queue));
        let transfers = self.l2_load_transfers(&op)?;
        let num_tokens_by_pool = self.num_tokens_by_pool(&op);
        let num_bytes = self.transfer_num_bytes(&op);
        let counter = Arc::clone(&self.layer_done_counter);
        let producer = counter.event_set(producer_id);
        let backend = Arc::clone(self.engine.backend());
        backend.record(&producer.start_event, None);
        if self.load_fence || self.write_back_fence {
            self.engine.fence_host_to_device_on_current_stream();
        }
        // A load may read a host page a deferred copy is writing, or write a
        // device slot it is reading; the forward stream need not be fenced yet.
        let h2d = self.engine.host_to_device_stream();
        for ack in &self.deferred_write_acks {
            self.engine.backend().wait_event(Some(h2d), &ack.finish_event);
        }
        let mut on_layer_done = |layer: u32, stream: &B::Stream| producer.complete(layer, stream);
        let (completion, in_flight) = self.engine.submit_host_to_device(
            transfers,
            self.transfer_layer_id_max,
            Some(&producer.start_event),
            Some(&mut on_layer_done),
        )?;
        self.device_allocator
            .set_transfer_done_event(TransferDirection::Load, &completion.finish_event);
        self.ack_load_queue.push_back(HiCacheAck {
            start_event: completion.start_event,
            finish_event: completion.finish_event,
            node_ids: op.node_ids,
            num_tokens: op.device_indices.numel(),
            timing_enabled: completion.timing_enabled,
            num_tokens_by_pool,
            num_bytes,
            _in_flight: in_flight,
        });
        Ok(Some(producer_id))
    }

    /// Free anchor host slots (upstream `evict_host` with `backup_only`).
    pub fn evict_host(&self, host_indices: &Tensor) -> Result<usize, HostAllocError> {
        self.host
            .anchor
            .allocator
            .as_ref()
            .expect("anchor allocator")
            .free(host_indices)
    }

    /// Free independently allocated side-pool host slots (upstream
    /// `release_transfers`); sidecars riding another pool are skipped.
    pub fn release_transfers(&self, transfers: &[OpPoolTransfer]) -> Result<usize, HostAllocError> {
        let mut freed = 0;
        for t in transfers {
            if t.indices_from_pool.is_some() {
                continue;
            }
            let (Some(idx), Some(entry)) = (&t.host_indices, self.host.entry(t.name)) else {
                continue;
            };
            if let Some(a) = &entry.allocator {
                freed += a.free(idx)?;
            }
        }
        Ok(freed)
    }

    fn l2_transfers(&self, op: &CacheOperation) -> Result<Vec<L2Transfer>, ControllerError> {
        let anchor = &self.host.anchor;
        let mut transfers = Vec::new();
        if op.host_indices.numel() > 0 {
            transfers.push(L2Transfer {
                pool: anchor.name,
                host_indices: op.host_indices.shallow_clone(),
                device_indices: op.device_indices.shallow_clone(),
                layer_mapper: anchor.layer_mapper.clone(),
                draft_depth: None,
            });
        }
        for p in op.pool_transfers.iter().flatten() {
            let (Some(host), Some(device)) = (&p.host_indices, &p.device_indices) else {
                return Err(ControllerError::Unresolved(p.name));
            };
            let entry = self
                .host
                .entry(p.name)
                .ok_or(ControllerError::Unresolved(p.name))?;
            transfers.push(L2Transfer {
                pool: p.name,
                host_indices: host.shallow_clone(),
                device_indices: device.shallow_clone(),
                layer_mapper: entry.layer_mapper.clone(),
                draft_depth: None,
            });
        }
        Ok(transfers)
    }

    /// Load transfers plus one per packed draft layer, mapped so every draft
    /// copy finishes before the last target layer's event.
    fn l2_load_transfers(&self, op: &CacheOperation) -> Result<Vec<L2Transfer>, ControllerError> {
        let mut transfers = self.l2_transfers(op)?;
        let layer_max = self.transfer_layer_id_max;
        for entry in self.host.entries() {
            if entry.packed_draft_depths == 0 {
                continue;
            }
            let Some(target) = transfers
                .iter()
                .find(|t| t.pool == entry.name && t.draft_depth.is_none())
                .cloned()
            else {
                continue;
            };
            let Some(mapper) = target.layer_mapper.clone() else {
                continue;
            };
            for depth in 0..entry.packed_draft_depths {
                let Some(draft_host_layer) = mapper(layer_max + depth) else {
                    continue;
                };
                let expected_layer_id = depth.min(layer_max - 1);
                let draft_mapper: LayerMapper = Arc::new(move |layer_id| {
                    (layer_id == expected_layer_id).then_some(draft_host_layer)
                });
                transfers.push(L2Transfer {
                    pool: target.pool,
                    host_indices: target.host_indices.shallow_clone(),
                    device_indices: target.device_indices.shallow_clone(),
                    layer_mapper: Some(draft_mapper),
                    draft_depth: Some(depth),
                });
            }
        }
        Ok(transfers)
    }

    fn num_tokens_by_pool(&self, op: &CacheOperation) -> Vec<(PoolName, usize)> {
        let mut counts = vec![(self.host.anchor.name, op.device_indices.numel())];
        for t in op.pool_transfers.iter().flatten() {
            if t.indices_from_pool.is_some() {
                continue;
            }
            let Some(host) = &t.host_indices else { continue };
            match counts.iter_mut().find(|(n, _)| *n == t.name) {
                Some((_, c)) => *c += host.numel(),
                None => counts.push((t.name, host.numel())),
            }
        }
        counts
    }

    fn transfer_num_bytes(&self, op: &CacheOperation) -> u64 {
        let kv_tokens = op.device_indices.numel();
        let mut num_bytes = kv_tokens as u64 * self.host.anchor.size_per_token as u64;
        let mut source_len = vec![(self.host.anchor.name, kv_tokens)];
        for t in op.pool_transfers.iter().flatten() {
            if t.indices_from_pool.is_none()
                && let Some(h) = &t.host_indices {
                    source_len.push((t.name, h.numel()));
                }
        }
        for t in op.pool_transfers.iter().flatten() {
            let Some(entry) = self.host.entry(t.name) else { continue };
            let num_slots = match t.indices_from_pool {
                Some(src) => source_len
                    .iter()
                    .rev()
                    .find(|(n, _)| *n == src)
                    .map_or(0, |(_, l)| *l),
                None => t.host_indices.as_ref().map_or(0, Tensor::numel),
            };
            num_bytes += num_slots as u64 * entry.size_per_token as u64;
        }
        num_bytes
    }

    /// Leading write acks whose finish event has completed (the cache then
    /// agrees on a count across ranks before popping).
    pub fn count_ready_write_acks(&self) -> usize {
        count_ready(self.engine.backend().as_ref(), &self.ack_write_queue)
    }

    pub fn count_ready_load_acks(&self) -> usize {
        count_ready(self.engine.backend().as_ref(), &self.ack_load_queue)
    }

    /// Pop the oldest write ack, synchronizing on its finish event.
    pub fn pop_write_ack(&mut self) -> Option<HiCacheAck<B>> {
        let ack = self.ack_write_queue.pop_front()?;
        self.engine.backend().synchronize_event(&ack.finish_event);
        Some(ack)
    }

    /// Pop the oldest load ack, synchronizing on its finish event.
    pub fn pop_load_ack(&mut self) -> Option<HiCacheAck<B>> {
        let ack = self.ack_load_queue.pop_front()?;
        self.engine.backend().synchronize_event(&ack.finish_event);
        Some(ack)
    }

    /// Milliseconds an ack's transfer took, when timed.
    pub fn ack_duration_ms(&self, ack: &HiCacheAck<B>) -> Option<f32> {
        if !ack.timing_enabled {
            return None;
        }
        self.engine
            .backend()
            .elapsed_ms(&ack.start_event, &ack.finish_event)
    }
}

/// Upstream `_count_ready_acks`: the prefix of acks that are done.
fn count_ready<B: L2Backend>(backend: &B, queue: &VecDeque<HiCacheAck<B>>) -> usize {
    queue
        .iter()
        .take_while(|ack| backend.query(&ack.finish_event))
        .count()
}

#[cfg(test)]
#[path = "tests/controller.rs"]
mod tests;
