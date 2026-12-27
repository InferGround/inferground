//! Per-rank KDA linear-attention state pool, MTP zero-copy rollback table, and prefix-cache snapshots.
//!
//! GLM-5.3-Flash has 34 KDA layers (`flash_contract::KDA_LAYERS`). Each active sequence slot owns:
//! - `conv_state`: `[34, 3, 24576]` BF16 (`3 * 8192` packed Q|K|V channels, 3-step conv history)
//!   = `34 * 3 * 24576 * 2 B = 5,013,504 B` (~4.78 MiB/slot)
//! - `ssm_state`: `[34, 64, 128, 128]` FP32
//!   = `34 * 64 * 128 * 128 * 4 B = 142,606,336 B` (~136.0 MiB/slot)
//! Total per slot = `147,619,840 B` (~140.78 MiB/slot), independent of context length.
//!
//! For MTP-1 speculative verification (up to `K` draft steps + 1 base token = `K+1` verify tokens),
//! a sequence borrows `K` temporary scratch slots from the free pool (`verify_slots[0..K]`), runs
//! `glm53f_kda_fused_forward` with `save_every_step = 1`, and commits the accepted prefix `a` in O(1)
//! by swapping its active slot pointer to `verify_slots[a - 1]` and returning all unused slots.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::flash_contract::{
    KDA_CONV_STATE_LEN, KDA_HEAD_DIM, KDA_HEADS, KDA_LAYERS, KDA_PROJ_DIM,
};
use crate::{Error, Result};

/// Conv state elements per KDA layer per slot: `3 * (3 * 8192) = 73,728` BF16 elements.
pub const CONV_ELEMS_PER_LAYER: usize = KDA_CONV_STATE_LEN * (3 * KDA_PROJ_DIM);
/// Conv state bytes per KDA layer per slot (`147,456 B`).
pub const CONV_BYTES_PER_LAYER: usize = CONV_ELEMS_PER_LAYER * 2;
/// Conv state bytes across all 34 KDA layers for one slot (`5,013,504 B`).
pub const CONV_BYTES_PER_SLOT: usize = KDA_LAYERS * CONV_BYTES_PER_LAYER;

/// SSM recurrent matrix elements per KDA layer per slot: `64 * 128 * 128 = 1,048,576` F32 elements.
pub const SSM_ELEMS_PER_LAYER: usize = KDA_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM;
/// SSM recurrent matrix bytes per KDA layer per slot (`4,194,304 B = 4 MiB`).
pub const SSM_BYTES_PER_LAYER: usize = SSM_ELEMS_PER_LAYER * 4;
/// SSM recurrent matrix bytes across all 34 KDA layers for one slot (`142,606,336 B = 136 MiB`).
pub const SSM_BYTES_PER_SLOT: usize = KDA_LAYERS * SSM_BYTES_PER_LAYER;

/// Total device bytes per KDA state slot (`~140.78 MiB`).
pub const TOTAL_BYTES_PER_SLOT: usize = CONV_BYTES_PER_SLOT + SSM_BYTES_PER_SLOT;

/// Repair descriptor for a lazy-verify sequence that rejected at least one draft
/// (`accepted < verify_tokens`) or crossed a 128-token prefix-cache boundary before the final
/// verify token. Executed in 1 single GPU kernel launch across all 34 KDA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaLazyRepair {
    pub init_slot: i32,
    pub bos: i32,
    pub steps: i32,
    pub dst_slot: i32,
    pub snap_step: i32,
    pub snap_slot: i32,
}

/// Whether a step writes a sequence's state into a slot that some sequence of it reads
/// (`KdaStatePool::ensure_writable_active` says why it must not). `init_slots` has one entry per
/// sequence (-1: starts from zeros), `out_slots` one per sequence or per row (-1: not saved).
pub fn step_slots_alias(init_slots: &[i32], out_slots: &[i32]) -> bool {
    out_slots.iter().any(|&out| out >= 0 && init_slots.contains(&out))
}

/// Per-request KDA slot ownership and active MTP speculative rollback window.
#[derive(Debug, Clone)]
pub struct ReqKdaBinding {
    /// Current committed state slot index in `[0, total_slots)`.
    pub active_slot: i32,
    /// Temporary rollback slots borrowed during an MTP verify step (`len == draft_steps` for eager
    /// save-every-step verify, or `len == 1` for lazy 1-write verify).
    pub rollback_slots: Vec<i32>,
    /// Lazy 1-write verify metadata (`verify_tokens > 0` when active).
    pub lazy_verify_tokens: usize,
    pub lazy_verify_bos: i32,
    /// Number of tokens processed into `active_slot`.
    pub committed_tokens: usize,
    /// Most recent non-stride decode-generated 128-token boundary snapshot block for this
    /// turn so long decode replies keep 1 latest decode snapshot instead of burning N slots.
    pub last_decode_snap: Option<u32>,
    /// Prompt-boundary GPU KDA snapshot slot(s) (at most 2: prompt tail + optional straddle
    /// predecessor) pinned for this active request so LRU churn cannot evict them before
    /// retirement mirrors them to Host L2 / Disk L3.
    pub pinned_prompt_snaps: Vec<i32>,
}

/// A snapshot waiting for a free copy stage. Its slot is pinned (`KdaStatePool::pin_d2h_slot`)
/// from the push to the end of the copy, so neither an eviction nor a new owner of the block can
/// change what the copy reads.
#[derive(Debug, PartialEq, Eq)]
pub struct WaitingCopy<P> {
    pub slot: i32,
    pub prefix_len: usize,
    pub hash: String,
    pub policy: P,
}

/// Snapshots to copy to the host once a stage is free: those a next turn continues from first,
/// interior anchors of long prompts after them. Bounded, because every entry holds a slot.
#[derive(Debug)]
pub struct CopyQueue<P> {
    ends: VecDeque<WaitingCopy<P>>,
    anchors: VecDeque<WaitingCopy<P>>,
}

impl<P> Default for CopyQueue<P> {
    fn default() -> Self {
        Self { ends: VecDeque::new(), anchors: VecDeque::new() }
    }
}

impl<P> CopyQueue<P> {
    pub const MAX_ENDS: usize = 64;
    pub const MAX_ANCHORS: usize = 32;

    /// Queue `copy` and pin its slot; `false` when the queue is full. The two kinds together
    /// take at most three eighths of the snapshot slots, so that waiting copies never leave a
    /// small pool without a slot for a running request.
    pub fn push(&mut self, pool: &mut KdaStatePool, copy: WaitingCopy<P>, anchor: bool) -> bool {
        let (queue, max) =
            if anchor { (&mut self.anchors, Self::MAX_ANCHORS) } else { (&mut self.ends, Self::MAX_ENDS) };
        let share = pool.max_prefix_slots / if anchor { 8 } else { 4 };
        if queue.len() >= max.min(share) {
            return false;
        }
        pool.pin_d2h_slot(copy.slot);
        queue.push_back(copy);
        true
    }

    /// The next copy to start. Its pin goes with it: the copy's end releases it.
    pub fn next(&mut self) -> Option<WaitingCopy<P>> {
        self.ends.pop_front().or_else(|| self.anchors.pop_front())
    }

    /// Move the copy of `hash` to the front; `false` when it does not wait here.
    pub fn promote(&mut self, hash: &str) -> bool {
        let take = |queue: &mut VecDeque<WaitingCopy<P>>| {
            queue.iter().position(|c| c.hash == hash).and_then(|at| queue.remove(at))
        };
        let Some(copy) = take(&mut self.ends).or_else(|| take(&mut self.anchors)) else {
            return false;
        };
        self.ends.push_front(copy);
        true
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty() && self.anchors.is_empty()
    }

    /// Give up every waiting copy and its pin (the server stops and no tier outlives it).
    pub fn clear(&mut self, pool: &mut KdaStatePool) {
        while let Some(copy) = self.next() {
            pool.unpin_d2h_slot(copy.slot);
        }
    }

}

/// Host-side free-list allocator managing device KDA state slots on one DP rank,
/// including O(1) MTP rollback slots and 128-token page-boundary prefix-cache snapshots.
#[derive(Debug)]
pub struct KdaStatePool {
    total_slots: usize,
    free_slots: Vec<i32>,
    bindings: BTreeMap<u64, ReqKdaBinding>,
    /// Whether 128-token boundary snapshots are recorded during prefill.
    prefix_cache_enabled: bool,
    /// Maximum slots reserved for prefix-cache snapshots (preserving headroom for active/MTP).
    max_prefix_slots: usize,
    /// Physical 128-token arena block ID -> read-only KDA state slot index.
    prefix_snapshots: BTreeMap<u32, i32>,
    /// LRU eviction order of `prefix_snapshots` block IDs (oldest at front).
    prefix_lru: VecDeque<u32>,
    /// Request ID -> read-only prefix snapshot slot to use as `init_slot` on its first step.
    admitted_prefix_init: BTreeMap<u64, i32>,
    /// Set of KDA slot IDs currently owned by `prefix_snapshots` (never mutated in place).
    prefix_slot_set: BTreeSet<i32>,
    /// Slots being read as `init_slots` in the current step (cannot be evicted or reused as
    /// `out_slots` by another sequence in the same kernel launch).
    step_pinned: BTreeSet<i32>,
    /// Private slots detached during the current step; returned to `free_slots` on `end_step()`.
    deferred_frees: Vec<i32>,
    /// GPU KDA slots pinned by asynchronous Host L2 D2H copies in flight (`slot -> refcount`).
    in_flight_d2h: BTreeMap<i32, usize>,
    /// Per-request Marconi shared-prefix junction token position (multiple of 128) to snapshot
    /// during prefill so shared prefixes of arbitrary length hit GPU L1 / Host L2 / Disk L3.
    request_junctions: BTreeMap<u64, u32>,
    /// Per-request prompt boundary token positions (`primary`, optional straddle `prev`; 0 = none)
    /// to snapshot and pin during prefill regardless of chunked-prefill chunk split.
    request_prompt_boundaries: BTreeMap<u64, (u32, u32)>,
    /// Prompt-boundary snapshot slots pinned at admission (before the request's first step
    /// creates its `ReqKdaBinding`), transferred into `ReqKdaBinding::pinned_prompt_snaps` on
    /// `allocate`.
    pending_prompt_pins: BTreeMap<u64, Vec<i32>>,
}

impl KdaStatePool {
    pub fn new(total_slots: usize) -> Self {
        let free_slots = (0..total_slots as i32).rev().collect();
        Self {
            total_slots,
            free_slots,
            bindings: BTreeMap::new(),
            prefix_cache_enabled: false,
            max_prefix_slots: 0,
            prefix_snapshots: BTreeMap::new(),
            prefix_lru: VecDeque::new(),
            admitted_prefix_init: BTreeMap::new(),
            prefix_slot_set: BTreeSet::new(),
            step_pinned: BTreeSet::new(),
            deferred_frees: Vec::new(),
            in_flight_d2h: BTreeMap::new(),
            request_junctions: BTreeMap::new(),
            request_prompt_boundaries: BTreeMap::new(),
            pending_prompt_pins: BTreeMap::new(),
        }
    }

    /// Record a shared-prefix junction token position (multiple of 128) to snapshot during
    /// `req_id`'s prefill.
    pub fn set_request_junction(&mut self, req_id: u64, token_pos: u32) {
        if token_pos > 0 && token_pos % 128 == 0 {
            self.request_junctions.insert(req_id, token_pos);
        }
    }

    /// Query the pending shared-prefix junction token position for `req_id`, if any.
    pub fn request_junction(&self, req_id: u64) -> Option<u32> {
        self.request_junctions.get(&req_id).copied()
    }

    /// Record the prompt boundary token positions (`primary_pos`, optional straddle `prev_pos`;
    /// 0 means unused) to snapshot and pin during `req_id`'s prefill across any chunk split.
    pub fn set_request_prompt_boundaries(&mut self, req_id: u64, primary_pos: u32, prev_pos: u32) {
        if primary_pos > 0 || prev_pos > 0 {
            self.request_prompt_boundaries.insert(req_id, (primary_pos, prev_pos));
        }
    }

    /// Query the prompt boundary token positions for `req_id`, if configured.
    pub fn request_prompt_boundaries(&self, req_id: u64) -> Option<(u32, u32)> {
        self.request_prompt_boundaries.get(&req_id).copied()
    }

    /// Pin a GPU KDA snapshot slot while an asynchronous Host L2 D2H copy reads it.
    pub fn pin_d2h_slot(&mut self, slot: i32) {
        if slot >= 0 {
            *self.in_flight_d2h.entry(slot).or_insert(0) += 1;
        }
    }

    /// Release an asynchronous Host L2 D2H pin; returns the slot to `free_slots` (or
    /// `deferred_frees` if currently `step_pinned`) when it was detached while the copy was
    /// in flight and no other holder remains.
    pub fn unpin_d2h_slot(&mut self, slot: i32) {
        let mut dropped_pin = false;
        if let Some(cnt) = self.in_flight_d2h.get_mut(&slot) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.in_flight_d2h.remove(&slot);
                dropped_pin = true;
            }
        }
        if dropped_pin {
            self.release_detached_slot(slot);
        }
    }

    /// Begin staging a step; flushes any leftover pins/frees from an aborted step.
    pub fn begin_step(&mut self) {
        self.end_step();
    }

    /// Pin a slot read as `init_slot` during the current step so no sibling sequence can
    /// overwrite it concurrently in the same kernel launch.
    pub fn pin_step_slot(&mut self, slot: i32) {
        if slot >= 0 {
            self.step_pinned.insert(slot);
        }
    }

    /// Finish staging a step and return any detached private slots to `free_slots` for the next
    /// stream-ordered step (still protecting any slot held by D2H, active bindings, or prefix).
    pub fn end_step(&mut self) {
        self.step_pinned.clear();
        let deferred = std::mem::take(&mut self.deferred_frees);
        for slot in deferred {
            self.release_detached_slot(slot);
        }
    }

    pub fn enable_prefix_cache(&mut self, max_prefix_slots: usize) {
        self.prefix_cache_enabled = max_prefix_slots > 0;
        self.max_prefix_slots = max_prefix_slots.min(self.total_slots.saturating_sub(32));
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache_enabled
    }

    pub fn snapshot_for_block(&self, block_id: u32) -> Option<i32> {
        self.prefix_snapshots.get(&block_id).copied()
    }

    pub fn bind_admitted_prefix(&mut self, req_id: u64, snap_slot: i32) {
        self.admitted_prefix_init.insert(req_id, snap_slot);
    }

    pub fn take_admitted_prefix(&mut self, req_id: u64) -> Option<i32> {
        let slot = self.admitted_prefix_init.remove(&req_id)?;
        // Protect the slot for the duration of this step; if its prefix block was already
        // detached while queued, schedule deferred release once the step ends.
        self.pin_step_slot(slot);
        self.release_detached_slot(slot);
        Some(slot)
    }

    fn slot_held_outside_step(&self, slot: i32) -> bool {
        self.in_flight_d2h.contains_key(&slot)
            || self.bindings.values().any(|b| {
                b.active_slot == slot
                    || b.rollback_slots.contains(&slot)
                    || b.pinned_prompt_snaps.contains(&slot)
            })
            || self.pending_prompt_pins.values().any(|v| v.contains(&slot))
            || self.admitted_prefix_init.values().any(|&s| s == slot)
    }

    /// Pin a prompt-boundary prefix snapshot slot for active request `req_id` until retirement
    /// so other requests' prefill churn cannot evict it before it is mirrored to Host L2 / Disk L3.
    pub fn pin_prompt_snapshot(&mut self, req_id: u64, slot: i32) {
        if slot < 0 {
            return;
        }
        if let Some(binding) = self.bindings.get_mut(&req_id) {
            if !binding.pinned_prompt_snaps.contains(&slot) {
                binding.pinned_prompt_snaps.push(slot);
            }
        } else {
            let pins = self.pending_prompt_pins.entry(req_id).or_default();
            if !pins.contains(&slot) {
                pins.push(slot);
            }
        }
    }

    /// Pin an existing GPU prefix snapshot for `block_id` on behalf of `req_id` until retirement.
    pub fn pin_prompt_block(&mut self, req_id: u64, block_id: u32) {
        if let Some(slot) = self.snapshot_for_block(block_id) {
            self.pin_prompt_snapshot(req_id, slot);
        }
    }

    fn slot_in_use_by_active_req(&self, slot: i32) -> bool {
        self.step_pinned.contains(&slot) || self.slot_held_outside_step(slot)
    }

    /// Return `slot` to `free_slots` (or `deferred_frees` if `step_pinned`) once neither the
    /// prefix table nor any active request / queued admission / in-flight D2H holds it.
    fn release_detached_slot(&mut self, slot: i32) {
        if slot < 0 || self.prefix_slot_set.contains(&slot) || self.slot_held_outside_step(slot) {
            return;
        }
        if self.step_pinned.contains(&slot) {
            if !self.deferred_frees.contains(&slot) {
                self.deferred_frees.push(slot);
            }
        } else if !self.free_slots.contains(&slot) {
            self.free_slots.push(slot);
        }
    }

    /// Evict the least recently used snapshot that nothing holds. The ones in use keep their
    /// place in the order.
    fn evict_one_prefix_snapshot(&mut self) -> Option<i32> {
        let at = self.prefix_lru.iter().position(|block_id| {
            self.prefix_snapshots.get(block_id).is_some_and(|&slot| !self.slot_in_use_by_active_req(slot))
        })?;
        let block_id = self.prefix_lru.remove(at)?;
        let slot = self.prefix_snapshots.remove(&block_id)?;
        self.prefix_slot_set.remove(&slot);
        Some(slot)
    }

    /// Allocate or reuse a KDA snapshot slot for a completed 128-token prefix block.
    /// Returns `None` if the pool is at capacity and every snapshot is currently pinned.
    pub fn record_prefix_snapshot(&mut self, block_id: u32) -> Option<i32> {
        if !self.prefix_cache_enabled || self.max_prefix_slots == 0 {
            return None;
        }
        if let Some(&existing) = self.prefix_snapshots.get(&block_id) {
            if self.step_pinned.contains(&existing) {
                return None;
            }
            if self.in_flight_d2h.contains_key(&existing) {
                // A host copy still reads this slot (the block's last owner retired and the
                // block was handed out again): leave the slot to the copy and take another.
                self.invalidate_block(block_id);
            } else {
                self.prefix_lru.retain(|&b| b != block_id);
                self.prefix_lru.push_back(block_id);
                return Some(existing);
            }
        }
        // Keep at least 32 free slots for active requests & MTP rollback headroom.
        let slot = if self.prefix_snapshots.len() < self.max_prefix_slots && self.free_slots.len() > 32 {
            self.free_slots.pop()?
        } else {
            self.evict_one_prefix_snapshot()?
        };
        self.prefix_snapshots.insert(block_id, slot);
        self.prefix_slot_set.insert(slot);
        self.prefix_lru.push_back(block_id);
        Some(slot)
    }

    /// Snapshot an interior stride of a prompt that no retirement copies: it serves requests that
    /// branch off there while the pool has room, and is the first to go when it has not. Never
    /// in the step that writes it: its slot is pinned until `end_step`.
    pub fn record_spare_snapshot(&mut self, block_id: u32) -> Option<i32> {
        let slot = self.record_prefix_snapshot(block_id)?;
        self.pin_step_slot(slot);
        if self.prefix_lru.back() == Some(&block_id) {
            self.prefix_lru.pop_back();
            self.prefix_lru.push_front(block_id);
        }
        Some(slot)
    }

    /// When a prefill chunk ends right on a 128-token boundary, point `req_id`'s active slot at
    /// the newly written prefix snapshot slot (avoiding any D2D copy) and free any old private slot.
    pub fn set_active_to_snapshot(&mut self, req_id: u64, snap_slot: i32) {
        if let Some(binding) = self.bindings.get_mut(&req_id) {
            let old = binding.active_slot;
            binding.active_slot = snap_slot;
            if old != snap_slot {
                self.release_detached_slot(old);
            }
        }
    }

    /// A private slot this step may write `req_id`'s state to, now its active slot: another one
    /// than a read-only prefix snapshot, and than a slot this step reads (`pin_step_slot`).
    ///
    /// The kernels split a head over several blocks. All of them read the convolution history of
    /// the initial slot, one writes the new history, and nothing orders the blocks: in one slot
    /// a block that starts late would read the history already moved on. The slot read stays as
    /// it is until `end_step` and is free again after it.
    pub fn ensure_writable_active(&mut self, req_id: u64) -> Result<i32> {
        let cur = self.active_slot(req_id)?;
        if !self.prefix_slot_set.contains(&cur) && !self.step_pinned.contains(&cur) {
            return Ok(cur);
        }
        let fresh = self
            .free_slots
            .pop()
            .or_else(|| self.evict_one_prefix_snapshot())
            .ok_or_else(|| Error::new("kda_state: out of writable KDA slots"))?;
        if let Some(binding) = self.bindings.get_mut(&req_id) {
            binding.active_slot = fresh;
        }
        // Back to the pool at the end of the step, unless it is a snapshot or held elsewhere.
        self.release_detached_slot(cur);
        Ok(fresh)
    }

    /// Invalidate any cached KDA snapshot for `block_id` (called when the arena block is
    /// freed/evicted or overwritten without a new snapshot) and return its slot if unpinned.
    pub fn invalidate_block(&mut self, block_id: u32) {
        let Some(&slot) = self.prefix_snapshots.get(&block_id) else {
            return;
        };
        // Detach block mapping so no future request matches stale block contents,
        // while keeping the physical slot protected until all active/D2H/step holders release it.
        self.prefix_snapshots.remove(&block_id);
        self.prefix_lru.retain(|&b| b != block_id);
        self.prefix_slot_set.remove(&slot);
        self.release_detached_slot(slot);
    }

    /// Invalidate a batch of freed or evicted arena blocks.
    pub fn invalidate_blocks(&mut self, blocks: &[u32]) {
        for &b in blocks {
            self.invalidate_block(b);
        }
    }

    /// Touch `block_id` in LRU order when a prefix-cache hit reuses its snapshot.
    pub fn touch_prefix_snapshot(&mut self, block_id: u32) {
        if self.prefix_snapshots.contains_key(&block_id) {
            self.prefix_lru.retain(|&b| b != block_id);
            self.prefix_lru.push_back(block_id);
        }
    }

    /// Re-key an existing GPU prefix snapshot from `from_block` (a duplicate page being freed
    /// on `cache.finish`) onto `to_block` (the radix tree's already-cached page for the same
    /// prefix), preserving the snapshot without any GPU copy or slot leak.
    pub fn transfer_prefix_snapshot(&mut self, from_block: u32, to_block: u32) -> bool {
        if from_block == to_block || self.prefix_snapshots.contains_key(&to_block) {
            return false;
        }
        let Some(slot) = self.prefix_snapshots.remove(&from_block) else {
            return false;
        };
        self.prefix_lru.retain(|&b| b != from_block);
        self.prefix_snapshots.insert(to_block, slot);
        self.prefix_lru.push_back(to_block);
        true
    }

    /// Record a decode-phase 128-token boundary snapshot for `req_id`, replacing any prior
    /// non-stride decode snapshot from the same turn when `!keep_prior`.
    pub fn record_decode_prefix_snapshot(
        &mut self,
        req_id: u64,
        block_id: u32,
        keep_prior: bool,
    ) -> Option<i32> {
        if !self.prefix_cache_enabled || self.max_prefix_slots == 0 {
            return None;
        }
        if !keep_prior {
            if let Some(prev) = self.bindings.get(&req_id).and_then(|b| b.last_decode_snap) {
                if prev != block_id {
                    self.invalidate_block(prev);
                }
            }
        }
        let snap = self.record_prefix_snapshot(block_id)?;
        if let Some(binding) = self.bindings.get_mut(&req_id) {
            binding.last_decode_snap = if keep_prior { None } else { Some(block_id) };
        }
        Some(snap)
    }

    /// Drop all unpinned prefix-cache snapshots (called on `/flush_cache`).
    pub fn clear_prefix_snapshots(&mut self) {
        let blocks: Vec<u32> = self.prefix_snapshots.keys().copied().collect();
        for block_id in blocks {
            if let Some(&slot) = self.prefix_snapshots.get(&block_id) {
                if !self.slot_in_use_by_active_req(slot) {
                    self.prefix_snapshots.remove(&block_id);
                    self.prefix_slot_set.remove(&slot);
                    self.free_slots.push(slot);
                }
            }
        }
        self.prefix_lru.retain(|b| self.prefix_snapshots.contains_key(b));
    }

    pub fn total_slots(&self) -> usize {
        self.total_slots
    }

    pub fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    /// Device byte footprint of the entire pool (`conv_pool` + `ssm_pool`).
    pub fn total_device_bytes(&self) -> usize {
        self.total_slots * TOTAL_BYTES_PER_SLOT
    }

    /// Byte offset of `(slot, kda_layer)` inside the flat `conv_pool` buffer.
    #[inline]
    pub const fn conv_layer_byte_offset(slot: usize, kda_layer: usize) -> usize {
        (slot * KDA_LAYERS + kda_layer) * CONV_BYTES_PER_LAYER
    }

    /// Byte offset of `(slot, kda_layer)` inside the flat `ssm_pool` buffer.
    #[inline]
    pub const fn ssm_layer_byte_offset(slot: usize, kda_layer: usize) -> usize {
        (slot * KDA_LAYERS + kda_layer) * SSM_BYTES_PER_LAYER
    }

    /// Allocate a fresh active slot for `req_id`. Caller must zero the slot on device.
    pub fn allocate(&mut self, req_id: u64) -> Result<i32> {
        if self.bindings.contains_key(&req_id) {
            return Err(Error::new(format!("kda_state: req {req_id} already allocated")));
        }
        let slot = self
            .free_slots
            .pop()
            .or_else(|| self.evict_one_prefix_snapshot())
            .ok_or_else(|| Error::new("kda_state: out of KDA state slots"))?;
        let pinned_prompt_snaps = self.pending_prompt_pins.remove(&req_id).unwrap_or_default();
        self.bindings.insert(
            req_id,
            ReqKdaBinding {
                active_slot: slot,
                rollback_slots: Vec::new(),
                lazy_verify_tokens: 0,
                lazy_verify_bos: 0,
                committed_tokens: 0,
                last_decode_snap: None,
                pinned_prompt_snaps,
            },
        );
        Ok(slot)
    }

    pub fn active_slot(&self, req_id: u64) -> Result<i32> {
        self.bindings
            .get(&req_id)
            .map(|b| b.active_slot)
            .ok_or_else(|| Error::new(format!("kda_state: req {req_id} not found")))
    }

    /// Borrow `steps` extra slots for an MTP verify step (`total_tokens = 1 + steps`).
    /// Returns the full `step_slots` slice of length `1 + steps`:
    /// - `step_slots[0] = active_slot` (base token writes in-place, or if `in_place_base=false`,
    ///   borrow `steps + 1` slots so even 0-accept preserves base).
    /// Here `step_slots[0..=steps]` has `steps + 1` distinct slots where slot 0 is a fresh copy
    /// target so rejecting all drafts (`accepted == 0`) still keeps `active_slot` untouched!
    pub fn begin_mtp_verify(&mut self, req_id: u64, verify_tokens: usize) -> Result<Vec<i32>> {
        if verify_tokens == 0 {
            return Err(Error::new("kda_state: verify_tokens must be >= 1"));
        }
        {
            let binding = self
                .bindings
                .get(&req_id)
                .ok_or_else(|| Error::new(format!("kda_state: req {req_id} not found")))?;
            if !binding.rollback_slots.is_empty() {
                return Err(Error::new(format!(
                    "kda_state: req {req_id} already has active MTP rollback slots"
                )));
            }
        }
        while self.free_slots.len() < verify_tokens {
            if let Some(evicted) = self.evict_one_prefix_snapshot() {
                self.free_slots.push(evicted);
            } else {
                break;
            }
        }
        if self.free_slots.len() < verify_tokens {
            return Err(Error::new(format!(
                "kda_state: need {verify_tokens} rollback slots, only {} free",
                self.free_slots.len()
            )));
        }
        let mut borrowed = Vec::with_capacity(verify_tokens);
        for _ in 0..verify_tokens {
            borrowed.push(self.free_slots.pop().expect("checked length"));
        }
        self.bindings
            .get_mut(&req_id)
            .expect("checked binding")
            .rollback_slots = borrowed.clone();
        Ok(borrowed)
    }

    /// Borrow a single output slot (`final_slot`) for a lazy 1-write MTP verify step
    /// (`save_every_step = false`). The forward pass leaves `active_slot` untouched and writes
    /// only the final verify token's state into `final_slot`, cutting SSM write traffic 4x.
    /// If `accepted < verify_tokens` (or an intermediate 128-token prefix boundary was crossed),
    /// [`Self::commit_mtp_verify_lazy`] returns a [`KdaLazyRepair`] descriptor for 1-launch replay.
    pub fn begin_mtp_verify_lazy(&mut self, req_id: u64, verify_tokens: usize, bos: i32) -> Result<i32> {
        if verify_tokens == 0 {
            return Err(Error::new("kda_state: verify_tokens must be >= 1"));
        }
        {
            let binding = self
                .bindings
                .get(&req_id)
                .ok_or_else(|| Error::new(format!("kda_state: req {req_id} not found")))?;
            if !binding.rollback_slots.is_empty() {
                return Err(Error::new(format!(
                    "kda_state: req {req_id} already has active MTP rollback slots"
                )));
            }
        }
        let slot = self
            .free_slots
            .pop()
            .or_else(|| self.evict_one_prefix_snapshot())
            .ok_or_else(|| Error::new("kda_state: out of KDA slots for lazy MTP verify"))?;
        let binding = self.bindings.get_mut(&req_id).expect("checked binding");
        binding.rollback_slots = vec![slot];
        binding.lazy_verify_tokens = verify_tokens;
        binding.lazy_verify_bos = bos;
        Ok(slot)
    }

    /// Commit a lazy 1-write MTP verify step. Caller must bracket all commits of one step with
    /// `begin_step()` / `end_step()` (with `end_step()` called after any returned repairs are
    /// enqueued) so `init_slot`s read by the replay kernel stay pinned and are never reused as
    /// snapshot targets in the same step.
    pub fn commit_mtp_verify_lazy(
        &mut self,
        req_id: u64,
        accepted: usize,
        boundary_blocks: &[(usize, u32, bool)],
    ) -> Result<(i32, Option<KdaLazyRepair>)> {
        let (old_active, final_slot, verify_tokens, bos) = {
            let binding = self
                .bindings
                .get_mut(&req_id)
                .ok_or_else(|| Error::new(format!("kda_state: req {req_id} not found")))?;
            if binding.rollback_slots.len() != 1 || binding.lazy_verify_tokens == 0 {
                return Err(Error::new(format!(
                    "kda_state: req {req_id} is not in lazy MTP verify state"
                )));
            }
            let verify_tokens = binding.lazy_verify_tokens;
            if accepted == 0 || accepted > verify_tokens {
                return Err(Error::new(format!(
                    "kda_state: invalid accepted={accepted} for verify_tokens={verify_tokens}"
                )));
            }
            let old_active = binding.active_slot;
            let final_slot = binding.rollback_slots.pop().expect("checked length");
            let bos = binding.lazy_verify_bos;
            binding.lazy_verify_tokens = 0;
            binding.lazy_verify_bos = 0;
            binding.active_slot = final_slot;
            binding.committed_tokens += accepted;
            (old_active, final_slot, verify_tokens, bos)
        };

        // Pin `old_active` for the duration of this commit/replay batch so no sibling sequence's
        // boundary snapshot can allocate or overwrite it while `kda_replay_all_layers` reads it.
        self.pin_step_slot(old_active);
        self.release_detached_slot(old_active);

        // At most one 128-token boundary can occur within a <= 4-token verify step.
        let boundary = if self.prefix_cache_enabled && self.max_prefix_slots > 0 {
            boundary_blocks
                .iter()
                .copied()
                .find(|&(idx, _, _)| idx < accepted)
        } else {
            None
        };

        // Helper to promote `final_slot` zero-copy into `prefix_snapshots` for `block_id`.
        let promote_final = |pool: &mut Self, block_id: u32, keep_prior: bool| {
            if !keep_prior {
                if let Some(prev) = pool.bindings.get(&req_id).and_then(|b| b.last_decode_snap) {
                    if prev != block_id {
                        pool.invalidate_block(prev);
                    }
                }
            }
            if pool.prefix_snapshots.contains_key(&block_id) {
                pool.invalidate_block(block_id);
            }
            let needs_evict = pool.prefix_snapshots.len() >= pool.max_prefix_slots
                || pool.free_slots.len() < 32;
            let mut installed = !needs_evict;
            if needs_evict {
                if let Some(evicted) = pool.evict_one_prefix_snapshot() {
                    pool.free_slots.push(evicted);
                    installed = true;
                }
            }
            if installed {
                pool.prefix_snapshots.insert(block_id, final_slot);
                pool.prefix_slot_set.insert(final_slot);
                pool.prefix_lru.push_back(block_id);
                if let Some(binding) = pool.bindings.get_mut(&req_id) {
                    binding.last_decode_snap = if keep_prior { None } else { Some(block_id) };
                }
            }
        };

        if accepted == verify_tokens {
            // `final_slot` already holds the exact FP32 state for all accepted tokens.
            let repair = match boundary {
                None => None,
                Some((idx, block_id, keep_prior)) if idx + 1 == accepted => {
                    promote_final(self, block_id, keep_prior);
                    None
                }
                Some((idx, block_id, keep_prior)) => self
                    .record_decode_prefix_snapshot(req_id, block_id, keep_prior)
                    .map(|snap_slot| KdaLazyRepair {
                        init_slot: old_active,
                        bos,
                        steps: (idx + 1) as i32,
                        dst_slot: -1,
                        snap_step: idx as i32,
                        snap_slot,
                    }),
            };
            return Ok((final_slot, repair));
        }

        // `accepted < verify_tokens`: replay `accepted` tokens from `old_active` into `final_slot`.
        let (snap_step, snap_slot) = match boundary {
            None => (-1, -1),
            Some((idx, block_id, keep_prior)) if idx + 1 == accepted => {
                promote_final(self, block_id, keep_prior);
                (-1, -1)
            }
            Some((idx, block_id, keep_prior)) => {
                match self.record_decode_prefix_snapshot(req_id, block_id, keep_prior) {
                    Some(ss) => (idx as i32, ss),
                    None => (-1, -1),
                }
            }
        };
        Ok((
            final_slot,
            Some(KdaLazyRepair {
                init_slot: old_active,
                bos,
                steps: accepted as i32,
                dst_slot: final_slot,
                snap_step,
                snap_slot,
            }),
        ))
    }

    /// Commit `accepted` tokens (`1 <= accepted <= verify_tokens`, where `accepted = 1` means
    /// only the base token was accepted and all drafts were rejected) in O(1) without copying
    /// any GPU state! Returns the new `active_slot`.
    pub fn commit_mtp_verify(&mut self, req_id: u64, accepted: usize) -> Result<i32> {
        self.commit_mtp_verify_with_snapshots(req_id, accepted, &[])
    }

    /// Like [`Self::commit_mtp_verify`], and when prefix caching is enabled, promotes any
    /// accepted 128-token boundary rollback slot `(token_idx, block_id, keep_prior)` zero-copy
    /// into `prefix_snapshots` so multi-turn agent conversations cache generated replies too.
    pub fn commit_mtp_verify_with_snapshots(
        &mut self,
        req_id: u64,
        accepted: usize,
        boundary_blocks: &[(usize, u32, bool)],
    ) -> Result<i32> {
        let (old_active, new_active, rollback_slots) = {
            let binding = self
                .bindings
                .get_mut(&req_id)
                .ok_or_else(|| Error::new(format!("kda_state: req {req_id} not found")))?;
            if accepted == 0 || accepted > binding.rollback_slots.len() {
                return Err(Error::new(format!(
                    "kda_state: invalid accepted={accepted} for {} rollback slots",
                    binding.rollback_slots.len()
                )));
            }
            let old_active = binding.active_slot;
            let new_active = binding.rollback_slots[accepted - 1];
            let rollback_slots = std::mem::take(&mut binding.rollback_slots);
            binding.active_slot = new_active;
            binding.committed_tokens += accepted;
            (old_active, new_active, rollback_slots)
        };
        self.release_detached_slot(old_active);
        let mut promoted: Vec<Option<(u32, bool)>> = vec![None; rollback_slots.len()];
        if self.prefix_cache_enabled && self.max_prefix_slots > 0 {
            for &(idx, block_id, keep_prior) in boundary_blocks {
                if idx < accepted && idx < promoted.len() {
                    promoted[idx] = Some((block_id, keep_prior));
                }
            }
        }
        // First return all unpromoted, non-active rollback slots so free_slots reflects true headroom.
        for (i, &s) in rollback_slots.iter().enumerate() {
            if promoted[i].is_none() && i != accepted - 1 {
                self.free_slots.push(s);
            }
        }
        for (i, &s) in rollback_slots.iter().enumerate() {
            let Some((block_id, keep_prior)) = promoted[i] else {
                continue;
            };
            if !keep_prior {
                if let Some(prev) = self.bindings.get(&req_id).and_then(|b| b.last_decode_snap) {
                    if prev != block_id {
                        self.invalidate_block(prev);
                    }
                }
            }
            if self.prefix_snapshots.contains_key(&block_id) {
                self.invalidate_block(block_id);
            }
            // Enforce max_prefix_slots and active/MTP free headroom before installing `s`.
            let needs_evict = self.prefix_snapshots.len() >= self.max_prefix_slots
                || self.free_slots.len() < 32;
            let mut installed = !needs_evict;
            if needs_evict {
                if let Some(evicted) = self.evict_one_prefix_snapshot() {
                    self.free_slots.push(evicted);
                    installed = true;
                }
            }
            if installed {
                self.prefix_snapshots.insert(block_id, s);
                self.prefix_slot_set.insert(s);
                self.prefix_lru.push_back(block_id);
                if let Some(binding) = self.bindings.get_mut(&req_id) {
                    binding.last_decode_snap = if keep_prior { None } else { Some(block_id) };
                }
            } else if i != accepted - 1 {
                self.free_slots.push(s);
            }
        }
        Ok(new_active)
    }

    /// Release all slots held by `req_id`.
    pub fn release(&mut self, req_id: u64) {
        self.request_junctions.remove(&req_id);
        self.request_prompt_boundaries.remove(&req_id);
        if let Some(pending) = self.pending_prompt_pins.remove(&req_id) {
            for slot in pending {
                self.release_detached_slot(slot);
            }
        }
        if let Some(admitted_slot) = self.admitted_prefix_init.remove(&req_id) {
            self.release_detached_slot(admitted_slot);
        }
        if let Some(binding) = self.bindings.remove(&req_id) {
            self.release_detached_slot(binding.active_slot);
            for slot in binding.rollback_slots {
                self.release_detached_slot(slot);
            }
            for slot in binding.pinned_prompt_snaps {
                self.release_detached_slot(slot);
            }
        }
    }
}

/// Device weight addresses for one KDA layer (packed fused input projection + low-rank gates + conv/norms).
#[derive(Debug, Clone, Copy)]
pub struct KdaLayerWeights {
    /// Fused BF16 `[24896, 4096]` = concat(`q_proj [8192]`, `k_proj [8192]`, `v_proj [8192]`,
    /// `b_proj [64]`, `f_a_proj [128]`, `g_a_proj [128]`).
    pub in_proj_qkvbfg_a: u64,
    /// BF16 `[8192, 128]`.
    pub f_b_proj: u64,
    /// BF16 `[8192, 128]`.
    pub g_b_proj: u64,
    /// BF16 `[4096, 8192]`.
    pub o_proj: u64,
    /// F32 `[24576, 4]` = concat(`q_conv1d`, `k_conv1d`, `v_conv1d`) promoted from BF16 `[8192, 1, 4]`.
    pub conv_w_f32: u64,
    /// F32 `[64]`.
    pub a_log_f32: u64,
    /// F32 `[8192]`.
    pub dt_bias_f32: u64,
    /// F32 `[128]` promoted from BF16 `o_norm.weight [128]`.
    pub o_norm_w_f32: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kda_slot_memory_budget_matches_phase0() {
        // 34 layers * (147,456 B conv + 4,194,304 B ssm) = 147,619,840 B (~140.78 MiB/slot)
        assert_eq!(TOTAL_BYTES_PER_SLOT, 147_619_840);
        let pool = KdaStatePool::new(40);
        // 40 slots ~ 5.50 GiB/GPU
        assert!(pool.total_device_bytes() < (6usize << 30));
    }

    #[test]
    fn mtp_zero_copy_rollback_preserves_slot_conservation() {
        let mut pool = KdaStatePool::new(16);
        let s0 = pool.allocate(42).unwrap();
        assert_eq!(pool.free_slot_count(), 15);
        let verify_slots = pool.begin_mtp_verify(42, 4).unwrap();
        assert_eq!(verify_slots.len(), 4);
        assert_eq!(pool.free_slot_count(), 11);
        let s_new = pool.commit_mtp_verify(42, 2).unwrap();
        assert_eq!(s_new, verify_slots[1]);
        assert_ne!(s_new, s0);
        assert_eq!(pool.free_slot_count(), 15);
        pool.release(42);
        assert_eq!(pool.free_slot_count(), 16);
    }

    #[test]
    fn prefix_cache_snapshots_protect_readonly_slots_and_evict_lru() {
        // 40 slots total; reserve 32 for active/MTP -> max 8 prefix snapshots.
        let mut pool = KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        assert!(pool.prefix_cache_enabled());

        // Req 1 prefills to 128-token boundary on block 10.
        let r1_priv = pool.allocate(1).unwrap();
        pool.begin_step();
        pool.pin_step_slot(r1_priv);
        let snap10 = pool.record_prefix_snapshot(10).unwrap();
        assert_ne!(snap10, r1_priv);
        pool.set_active_to_snapshot(1, snap10);
        // r1_priv is deferred until end_step because it was pinned in this step.
        assert_eq!(pool.free_slot_count(), 38);
        pool.end_step();
        assert_eq!(pool.free_slot_count(), 39);
        assert_eq!(pool.active_slot(1).unwrap(), snap10);

        // Next decode step on Req 1 must NOT mutate read-only snap10 in place.
        let writable = pool.ensure_writable_active(1).unwrap();
        assert_ne!(writable, snap10);
        assert_eq!(pool.snapshot_for_block(10), Some(snap10));

        // Req 2 hits block 10 prefix cache, gets snap10 as init_slot, and pins it during the step.
        pool.bind_admitted_prefix(2, snap10);
        let _r2_priv = pool.allocate(2).unwrap();
        pool.begin_step();
        let init2 = pool.take_admitted_prefix(2).unwrap();
        assert_eq!(init2, snap10);
        pool.pin_step_slot(init2);
        // Fill 3 more prefix blocks (20, 30, 40) to hit max_prefix_slots=4.
        let snap20 = pool.record_prefix_snapshot(20).unwrap();
        let snap30 = pool.record_prefix_snapshot(30).unwrap();
        let snap40 = pool.record_prefix_snapshot(40).unwrap();
        // Recording a 5th block must NOT evict pinned snap10; it evicts oldest unpinned (20).
        let snap50 = pool.record_prefix_snapshot(50).unwrap();
        assert_eq!(snap50, snap20);
        assert_eq!(pool.snapshot_for_block(10), Some(snap10));
        assert_eq!(pool.snapshot_for_block(20), None);
        assert_eq!(pool.snapshot_for_block(30), Some(snap30));
        assert_eq!(pool.snapshot_for_block(40), Some(snap40));
        pool.end_step();

        // Release both requests and flush cache: every slot returns to free_slots.
        pool.release(1);
        pool.release(2);
        pool.clear_prefix_snapshots();
        assert_eq!(pool.snapshot_for_block(10), None);
        assert_eq!(pool.free_slot_count(), 40);
    }

    #[test]
    fn a_step_never_writes_a_slot_it_reads() {
        // The pool without speculation: every active request decodes one row per step.
        let mut pool = KdaStatePool::new(192);
        for req in 0..32 {
            pool.allocate(req).unwrap();
        }
        for step in 0..100 {
            pool.begin_step();
            let (mut init, mut out) = (Vec::new(), Vec::new());
            for req in 0..32 {
                let active = pool.active_slot(req).unwrap();
                // A new request starts from zeros and writes the slot it was given.
                let from = if step == 0 { -1 } else { active };
                pool.pin_step_slot(from);
                init.push(from);
                out.push(pool.ensure_writable_active(req).unwrap());
                assert_eq!(pool.active_slot(req).unwrap(), out[req as usize]);
                assert_eq!(out[req as usize] == active, step == 0);
            }
            assert!(!step_slots_alias(&init, &out), "step {step}: {init:?} {out:?}");
            let mut written = out.clone();
            written.sort_unstable();
            written.dedup();
            assert_eq!(written.len(), 32, "two requests write one slot");
            pool.end_step();
            assert_eq!(pool.free_slot_count(), 192 - 32);
        }
        for req in 0..32 {
            pool.release(req);
        }
        assert_eq!(pool.free_slot_count(), 192);
    }

    #[test]
    fn a_prompt_s_next_piece_leaves_the_state_it_continues_from() {
        let mut pool = KdaStatePool::new(48);
        pool.enable_prefix_cache(8);
        let first = pool.allocate(1).unwrap();
        // The second piece reads the private slot of the first: written elsewhere, and the slot
        // read is not handed out before the step ends.
        pool.begin_step();
        pool.pin_step_slot(first);
        let second = pool.ensure_writable_active(1).unwrap();
        assert_ne!(second, first);
        for req in 2..40 {
            assert_ne!(pool.allocate(req).unwrap(), first);
        }
        for req in 2..40 {
            pool.release(req);
        }
        pool.end_step();
        assert_eq!(pool.free_slot_count(), 47);
        // A piece that continues from a snapshot leaves the snapshot in the cache.
        let snap = pool.record_prefix_snapshot(10).unwrap();
        pool.set_active_to_snapshot(1, snap);
        pool.begin_step();
        pool.pin_step_slot(snap);
        assert_ne!(pool.ensure_writable_active(1).unwrap(), snap);
        pool.end_step();
        assert_eq!(pool.snapshot_for_block(10), Some(snap));
        pool.release(1);
        pool.clear_prefix_snapshots();
        assert_eq!(pool.free_slot_count(), 48);
    }

    #[test]
    fn aliased_slots_are_found_per_sequence_and_per_row() {
        assert!(!step_slots_alias(&[], &[]));
        assert!(!step_slots_alias(&[-1, 4], &[3, 5]));
        assert!(step_slots_alias(&[3, 4], &[3, 5]));
        // One entry per row; -1 is a row whose state is not saved, never a slot.
        assert!(!step_slots_alias(&[-1, 4], &[-1, -1, 6, 7, 8]));
        assert!(step_slots_alias(&[2, 4], &[-1, -1, 6, 7, 2]));
        // Also across sequences.
        assert!(step_slots_alias(&[2, 4], &[4, 6]));
    }

    #[test]
    fn mtp_verify_zero_copy_promotes_decode_snapshots_and_conserves_slots() {
        let mut pool = KdaStatePool::new(48);
        pool.enable_prefix_cache(8);
        let _r1 = pool.allocate(7).unwrap();

        // Step 1: 4 verify tokens, 3 accepted, token idx 1 crosses block 100 (non-stride).
        let rb1 = pool.begin_mtp_verify(7, 4).unwrap();
        let active1 = pool
            .commit_mtp_verify_with_snapshots(7, 3, &[(1, 100, false)])
            .unwrap();
        assert_eq!(active1, rb1[2]);
        assert_eq!(pool.snapshot_for_block(100), Some(rb1[1]));
        // 1 active slot + 1 promoted snapshot = 2 in use -> 46 free.
        assert_eq!(pool.free_slot_count(), 46);

        // Step 2: token idx 2 (== accepted-1) crosses block 101 (non-stride); replaces block 100!
        let rb2 = pool.begin_mtp_verify(7, 4).unwrap();
        let active2 = pool
            .commit_mtp_verify_with_snapshots(7, 3, &[(2, 101, false)])
            .unwrap();
        assert_eq!(active2, rb2[2]);
        assert_eq!(pool.snapshot_for_block(100), None);
        assert_eq!(pool.snapshot_for_block(101), Some(rb2[2]));
        // active2 IS the promoted snapshot -> only 1 slot in use total -> 47 free!
        assert_eq!(pool.free_slot_count(), 47);

        // Step 3: next verify step must NOT free read-only active2 (block 101 stays cached).
        let rb3 = pool.begin_mtp_verify(7, 4).unwrap();
        let active3 = pool
            .commit_mtp_verify_with_snapshots(7, 2, &[])
            .unwrap();
        assert_eq!(active3, rb3[1]);
        assert_eq!(pool.snapshot_for_block(101), Some(rb2[2]));
        assert_eq!(pool.free_slot_count(), 46);

        // Invalidate block 101 and release req 7 -> all 48 slots returned.
        pool.invalidate_blocks(&[101]);
        assert_eq!(pool.snapshot_for_block(101), None);
        pool.release(7);
        assert_eq!(pool.free_slot_count(), 48);
    }

    #[test]
    fn lazy_mtp_verify_conserves_slots_and_emits_exact_repairs() {
        let mut pool = KdaStatePool::new(48);
        pool.enable_prefix_cache(8);
        let s0 = pool.allocate(10).unwrap();

        // Full accept (4/4) with no boundary -> zero replay, 1 slot borrowed!
        let f1 = pool.begin_mtp_verify_lazy(10, 4, 0).unwrap();
        assert_eq!(pool.free_slot_count(), 46);
        pool.begin_step();
        let (a1, rep1) = pool.commit_mtp_verify_lazy(10, 4, &[]).unwrap();
        assert_eq!(a1, f1);
        assert_eq!(rep1, None);
        pool.end_step();
        assert_eq!(pool.free_slot_count(), 47);

        // Partial accept (2/4) with boundary at idx 0 -> replay 2 steps + snap_step=0!
        let f2 = pool.begin_mtp_verify_lazy(10, 4, 4).unwrap();
        pool.begin_step();
        let (a2, rep2) = pool
            .commit_mtp_verify_lazy(10, 2, &[(0, 200, false)])
            .unwrap();
        assert_eq!(a2, f2);
        let rep2 = rep2.expect("partial accept needs replay");
        assert_eq!(rep2.init_slot, a1);
        assert_eq!(rep2.bos, 4);
        assert_eq!(rep2.steps, 2);
        assert_eq!(rep2.dst_slot, f2);
        assert_eq!(rep2.snap_step, 0);
        assert_ne!(rep2.snap_slot, a1);
        assert_ne!(rep2.snap_slot, f2);
        assert_eq!(pool.snapshot_for_block(200), Some(rep2.snap_slot));
        pool.end_step();
        // 1 active (f2) + 1 snapshot (block 200) -> 46 free.
        assert_eq!(pool.free_slot_count(), 46);

        // D2H pin protects slot across invalidation until unpin.
        let snap_slot = rep2.snap_slot;
        pool.pin_d2h_slot(snap_slot);
        pool.invalidate_blocks(&[200]);
        assert_eq!(pool.snapshot_for_block(200), None);
        assert_eq!(pool.free_slot_count(), 46); // still pinned!
        pool.unpin_d2h_slot(snap_slot);
        assert_eq!(pool.free_slot_count(), 47);

        pool.release(10);
        assert_eq!(pool.free_slot_count(), 48);
        let _ = s0;
    }

    #[test]
    fn invalidate_block_keeps_slot_protected_while_both_step_pinned_and_d2h_in_flight() {
        let mut pool = KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        let snap = pool.record_prefix_snapshot(77).unwrap();
        assert_eq!(pool.free_slot_count(), 39);

        pool.begin_step();
        pool.pin_step_slot(snap);
        pool.pin_d2h_slot(snap);
        // Invalidating while BOTH step_pinned and in_flight_d2h must NOT queue a premature free!
        pool.invalidate_block(77);
        assert_eq!(pool.snapshot_for_block(77), None);
        pool.end_step();
        assert_eq!(pool.free_slot_count(), 39, "slot must stay pinned until D2H completes");

        pool.unpin_d2h_slot(snap);
        assert_eq!(pool.free_slot_count(), 40, "slot returns cleanly once D2H unpins");
    }

    #[test]
    fn a_new_snapshot_never_overwrites_a_slot_a_host_copy_still_reads() {
        let mut pool = KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        let old = pool.record_prefix_snapshot(55).unwrap();
        // The owner of block 55 retires: its snapshot is copied to the host, the block goes back
        // to the pool and the next request writes its own snapshot for it.
        pool.pin_d2h_slot(old);
        let new = pool.record_prefix_snapshot(55).unwrap();
        assert_ne!(new, old, "the copy would read the next request's state under the old hash");
        assert_eq!(pool.snapshot_for_block(55), Some(new));
        assert_eq!(pool.free_slot_count(), 38);
        pool.unpin_d2h_slot(old);
        assert_eq!(pool.free_slot_count(), 39);
        // Without a copy in flight the block's slot is rewritten in place.
        assert_eq!(pool.record_prefix_snapshot(55), Some(new));
    }

    #[test]
    fn a_waiting_copy_keeps_its_slot_and_the_queue_is_bounded() {
        let mut pool = KdaStatePool::new(400);
        pool.enable_prefix_cache(300);
        let copy = |slot, hash: &str| WaitingCopy { slot, prefix_len: 128, hash: hash.into(), policy: () };
        let mut queue = CopyQueue::default();
        let slot = pool.record_prefix_snapshot(1).unwrap();
        assert!(queue.push(&mut pool, copy(slot, "a"), false));
        // Its block is evicted from the tree and handed out again before a stage is free, and
        // the pool turns over: no new snapshot takes the slot.
        pool.invalidate_blocks(&[1]);
        for block in 1..=800 {
            assert_ne!(pool.record_prefix_snapshot(block), Some(slot));
        }
        let started = queue.next().unwrap();
        assert_eq!(started, copy(slot, "a"));
        assert!(queue.is_empty());
        let before = pool.free_slot_count();
        pool.unpin_d2h_slot(started.slot);
        assert_eq!(pool.free_slot_count(), before + 1);

        // The ends of prompts go before interior anchors; an admission can move one ahead.
        for (slot, hash, anchor) in [(10, "x4k", true), (11, "x", false), (12, "y4k", true), (13, "y", false)] {
            assert!(queue.push(&mut pool, copy(slot, hash), anchor));
        }
        assert!(queue.promote("y4k") && !queue.promote("a"));
        let order: Vec<_> = std::iter::from_fn(|| queue.next()).map(|c| c.hash).collect();
        assert_eq!(order, ["y4k", "x", "y", "x4k"]);
        // Full: the copy is dropped, counted, and holds no pin.
        for n in 0..CopyQueue::<()>::MAX_ENDS {
            assert!(queue.push(&mut pool, copy(20, &n.to_string()), false));
        }
        let pins = pool.in_flight_d2h.clone();
        assert!(!queue.push(&mut pool, copy(21, "late"), false));
        assert_eq!(pool.in_flight_d2h, pins);
        assert!(queue.push(&mut pool, copy(21, "anchor"), true));
        // A small pool bounds it further: a running request still finds a slot.
        let mut small = KdaStatePool::new(48);
        small.enable_prefix_cache(16);
        let mut queue = CopyQueue::default();
        let slots: Vec<_> = (0..16).map(|b| small.record_prefix_snapshot(b).unwrap()).collect();
        let taken = slots.iter().filter(|&&s| queue.push(&mut small, copy(s, "s"), false)).count();
        assert_eq!(taken, 4);
        for req in 0..44 {
            small.allocate(req).unwrap();
        }
    }

    /// Strides between the copied anchors serve while there is room and never cost another
    /// snapshot its slot.
    #[test]
    fn spare_snapshots_go_before_any_other() {
        let mut pool = KdaStatePool::new(100);
        pool.enable_prefix_cache(6);
        for b in [1, 2] {
            pool.record_prefix_snapshot(b).unwrap();
        }
        for b in [50, 51, 52, 53] {
            pool.record_spare_snapshot(b).unwrap();
        }
        // In the step that writes the spares nothing takes their slots.
        pool.record_prefix_snapshot(99).unwrap();
        assert!((50..=53).all(|b| pool.snapshot_for_block(b).is_some()));
        assert_eq!(pool.snapshot_for_block(1), None);
        pool.invalidate_block(99);
        pool.record_prefix_snapshot(1).unwrap();
        pool.end_step();
        // Room for all six.
        assert!([1, 2, 50, 51, 52, 53].iter().all(|&b| pool.snapshot_for_block(b).is_some()));
        // Four more prompts' ends take the spares' slots, though 1 and 2 are older.
        for b in 3..=6 {
            pool.record_prefix_snapshot(b).unwrap();
        }
        assert!((1..=6).all(|b| pool.snapshot_for_block(b).is_some()));
        assert!((50..=53).all(|b| pool.snapshot_for_block(b).is_none()));
    }

    /// A request is cancelled and its pages go back while its copies wait: the copies still read
    /// its states, and every slot returns, whether the copies run or are given up at shutdown.
    #[test]
    fn waiting_copies_outlive_a_cancelled_request_and_leave_no_slot_behind() {
        for shutdown in [false, true] {
            let mut pool = KdaStatePool::new(200);
            pool.enable_prefix_cache(64);
            pool.allocate(1).unwrap();
            let mut queue = CopyQueue::default();
            let blocks = [10u32, 11, 12, 13, 14];
            let mut slots = Vec::new();
            for &block in &blocks {
                let slot = pool.record_prefix_snapshot(block).unwrap();
                let copy = WaitingCopy { slot, prefix_len: 128, hash: block.to_string(), policy: () };
                assert!(queue.push(&mut pool, copy, block == 10));
                slots.push(slot);
            }
            pool.pin_prompt_snapshot(1, slots[4]);
            // The last snapshot is also the state the cancelled request ran on.
            let private = pool.active_slot(1).unwrap();
            pool.set_active_to_snapshot(1, slots[4]);
            assert!(pool.free_slots.contains(&private));
            pool.release(1);
            pool.invalidate_blocks(&blocks);
            assert!(slots.iter().all(|s| !pool.free_slots.contains(s)));
            if shutdown {
                queue.clear(&mut pool);
            } else {
                // Two stages, as the device ring has.
                while !queue.is_empty() {
                    let started: Vec<_> = (0..2).filter_map(|_| queue.next()).collect();
                    for copy in started {
                        assert!(!pool.free_slots.contains(&copy.slot));
                        pool.unpin_d2h_slot(copy.slot);
                    }
                }
            }
            assert!(queue.is_empty());
            assert_eq!((pool.free_slot_count(), pool.in_flight_d2h.len()), (200, 0), "shutdown {shutdown}");
        }
    }

    #[test]
    fn transfer_prefix_snapshot_preserves_junction_when_duplicate_block_drops() {
        let mut pool = KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        let snap = pool.record_prefix_snapshot(101).unwrap();
        assert_eq!(pool.free_slot_count(), 39);
        assert!(pool.transfer_prefix_snapshot(101, 202));
        // Dropping the duplicate source block must not drop the transferred snapshot.
        pool.invalidate_blocks(&[101]);
        assert_eq!(pool.snapshot_for_block(101), None);
        assert_eq!(pool.snapshot_for_block(202), Some(snap));
        assert_eq!(pool.free_slot_count(), 39);
        // Dropping the tree's destination block frees the slot cleanly.
        pool.invalidate_blocks(&[202]);
        assert_eq!(pool.snapshot_for_block(202), None);
        assert_eq!(pool.free_slot_count(), 40);
    }

    #[test]
    fn active_request_prompt_boundary_snapshot_survives_lru_churn_until_retirement() {
        let mut pool = KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        // Request A finishes prefill and records + pins its prompt-boundary snapshot (block 10).
        let _active_a = pool.allocate(1).unwrap();
        let snap_a = pool.record_prefix_snapshot(10).unwrap();
        pool.pin_prompt_snapshot(1, snap_a);
        // Request B pins an existing GPU snapshot at admission (before `allocate(2)` runs).
        let snap_b = pool.record_prefix_snapshot(11).unwrap();
        pool.pin_prompt_block(2, 11);
        // Other requests churn far more snapshots than the 4-slot prefix cache holds.
        for b in 100u32..120 {
            let _ = pool.record_prefix_snapshot(b).expect("unpinned slots remain evictable");
        }
        // While A is generating and B is admitted, neither prompt boundary may be evicted.
        assert_eq!(
            pool.snapshot_for_block(10),
            Some(snap_a),
            "active request A's prompt boundary snapshot must survive LRU churn until retirement"
        );
        assert_eq!(
            pool.snapshot_for_block(11),
            Some(snap_b),
            "admitted request B's pinned prompt boundary must survive LRU churn before first step"
        );
        // B starts its first step (transfers pending pin into binding) and survives more churn.
        let _active_b = pool.allocate(2).unwrap();
        for b in 130u32..150 {
            let _ = pool.record_prefix_snapshot(b).unwrap();
        }
        assert_eq!(pool.snapshot_for_block(11), Some(snap_b));
        // A and B retire: snapshots stay available for mirroring before release, evictable after.
        pool.release(1);
        pool.release(2);
        assert_eq!(pool.snapshot_for_block(10), Some(snap_a));
        assert_eq!(pool.snapshot_for_block(11), Some(snap_b));
        for b in 200u32..210 {
            let _ = pool.record_prefix_snapshot(b).unwrap();
        }
        assert_eq!(pool.snapshot_for_block(10), None, "after A retires its snapshot becomes evictable");
        assert_eq!(pool.snapshot_for_block(11), None, "after B retires its snapshot becomes evictable");
        pool.clear_prefix_snapshots();
        assert_eq!(pool.free_slot_count(), 40, "no leaked KDA slots after release + clear");
    }

    #[test]
    fn invalidate_block_while_queued_in_admitted_prefix_does_not_leak_slot() {
        let mut pool = KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        let snap = pool.record_prefix_snapshot(88).unwrap();
        pool.bind_admitted_prefix(1, snap);
        // Evicted before req 1 runs its first step.
        pool.invalidate_block(88);
        assert_eq!(pool.free_slot_count(), 39, "slot must stay alive for queued admission");

        // Case A: req 1 runs its first step -> protected during step, freed on end_step.
        pool.begin_step();
        assert_eq!(pool.take_admitted_prefix(1), Some(snap));
        assert_eq!(pool.free_slot_count(), 39);
        pool.end_step();
        assert_eq!(pool.free_slot_count(), 40);

        // Case B: req 2 cancelled before its first step -> freed immediately on release.
        let snap2 = pool.record_prefix_snapshot(89).unwrap();
        pool.bind_admitted_prefix(2, snap2);
        pool.invalidate_block(89);
        assert_eq!(pool.free_slot_count(), 39);
        pool.release(2);
        assert_eq!(pool.free_slot_count(), 40);
    }
}
