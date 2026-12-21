//! Layered KV tier: the host slot table, LFRU eviction, the two mover guards
//! and the queue-integrity self-check.
//!
//! # What this module is (and is not)
//!
//! The device arena ([`mimo26f_kernels::kv_dev::KvDevice`]) and the host twin
//! ([`crate::kv::KvHost`]) already know how to move whole blocks; *when* to move
//! them belongs to Phase 5/6 (`kv_dev.rs:579-583`, U-W6-1). This module is that
//! policy layer.
//!
//! It is **not** a second address translation. A block's id, its logical -> physical
//! mapping and its byte offsets always come from [`KvTables`] through the mover; the
//! tables here are management bits only (`host_slot[p]`, the `resident` bitmap, the
//! LFRU clocks). Spilling changes *which layer holds the bytes* and never the block
//! number.
//!
//! # The guards
//!
//! Both live at the mover entry (`move_to_host` / `move_to_device`) and both are
//! named:
//!
//! 1. the **capture window** is checked explicitly with
//!    [`mimo26f_kernels::CaptureGuard::active`] -- never through the indirect refusal
//!    of `DeviceBuf::write`;
//! 2. the **step window** ([`StepWindow`]) refuses a move while a step is open
//!    (`in_step`) and refuses to open a step while a move is in flight (`moving`).
//!
//! # Authoritative swap, not a best-effort cache
//!
//! A spilled block may be the only copy, so a read of a spilled block is refused by
//! name ([`KvTier::guard_read`]) and the host tier **never drops a referenced block**:
//! with the host tier full and nothing evictable the spill fails with
//! `kv-tier: host tier full, <N> blocks pinned in-flight` and the block stays where
//! it was. Eviction is only allowed for a block the caller has explicitly retired
//! (`retire`), i.e. one that no request references any more: the evictable set is
//! exactly the retired blocks, and LFRU sorts inside it only.
//!
//! # Whole-block moves
//!
//! The MLA region and the indexer-K region of a block are one payload: a mover that
//! hands back only the MLA region is refused with
//! `kv-tier: indexer row missing for physical block <p>`, so "move only half" is
//! impossible even through a hand-built mover or a hand-built [`HostSlot`].

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

use mimo26f_kernels::kv_dev::KvTables;
use mimo26f_kernels::CaptureGuard;

use crate::kv::{KvConfig, KvHost};
use crate::{Error, Result};

// ---------------------------------------------------------------------------
// Named failures
// ---------------------------------------------------------------------------

/// A read (or a step that would touch the block) reached a spilled block.
fn spilled_error(physical: u32) -> Error {
    Error::new(format!(
        "kv: block {physical} is spilled, fill it before use"
    ))
}

/// A payload that is not a whole block: the indexer-K region is missing.
fn indexer_row_missing(physical: u32, got: usize, want: u64) -> Error {
    Error::new(format!(
        "kv-tier: indexer row missing for physical block {physical} (payload is {got} B, a whole \
         block is {want} B: the MLA region and the indexer-K region move in the same call)"
    ))
}

/// The host tier is full and no occupied block may be evicted.
fn host_full_error(pinned: u32) -> Error {
    Error::new(format!(
        "kv-tier: host tier full, {pinned} blocks pinned in-flight"
    ))
}

/// Guard 1: an explicit capture-window refusal at the mover entry.
fn capture_guard_error() -> Error {
    Error::new(
        "kv-tier: move refused: the capture window is active (CaptureGuard::active()); tier block \
         moves happen only at a step boundary (I-G3)",
    )
}

/// Guard 2a: a move while a step window is open.
fn in_step_error() -> Error {
    Error::new(
        "kv-tier: move refused: a step window is active (in_step); tier block moves happen only \
         at a step boundary",
    )
}

/// Guard 2b: opening a step while a move is in flight.
fn moving_error() -> Error {
    Error::new(
        "kv-tier: step window refused: a tier move is in flight (moving); opening a step while a \
         move is in flight is refused",
    )
}

// ---------------------------------------------------------------------------
// LFRU (ported from crates/inferground-engine/src/expert_swap.rs, read-only)
// ---------------------------------------------------------------------------

/// LFRU score `freq / age`, where `age = step - last_touch_step`.
///
/// `age == 0` (touched in the current step) scores `+inf`, so a block that is in
/// use right now is never chosen; pure LRU would let a shallow block hold a slot
/// forever, which is exactly what the frequency term corrects.
pub fn lfru_score(freq: u64, age: u64) -> f64 {
    if age == 0 {
        f64::INFINITY
    } else {
        freq as f64 / age as f64
    }
}

/// One block's LFRU state, as the victim selector sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LfruEntry {
    pub physical: u32,
    /// Times this block was touched (`KvTier::touch`).
    pub freq: u64,
    /// The step of the last touch.
    pub last_touch_step: u64,
}

/// The LFRU victim: the lowest `freq / age` among `entries`, ignoring every block
/// in `protected` and every block whose `age` is zero (touched this step). Ties
/// break towards the smaller physical block, so the answer is deterministic.
///
/// This is the pure policy the LFRU gate judges: handed a
/// candidate table it returns one block id, with no tier state involved.
///
/// `protected` is the complement of the caller's **evictable set**: only blocks the
/// caller has `retire()`d - declared unreferenced - are eligible, and LFRU sorts
/// **within that set only**. A
/// block that is still referenced, in flight, or expiry-pinned is therefore handed
/// in as protected and can never be chosen; an empty eligible set with a full host
/// tier is the named `kv-tier: host tier full, <N> blocks pinned in-flight` failure
/// instead of a dropped block (authoritative swap semantics).
pub fn select_lfru_victim(
    entries: &[LfruEntry],
    step: u64,
    protected: &BTreeSet<u32>,
) -> Option<u32> {
    entries
        .iter()
        .filter(|e| !protected.contains(&e.physical) && e.last_touch_step < step)
        .min_by(|a, b| {
            let sa = lfru_score(a.freq, step - a.last_touch_step);
            let sb = lfru_score(b.freq, step - b.last_touch_step);
            sa.total_cmp(&sb).then(a.physical.cmp(&b.physical))
        })
        .map(|e| e.physical)
}

// ---------------------------------------------------------------------------
// The host slot table
// ---------------------------------------------------------------------------

/// The two levels of the host tier (per-level free queues).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HostLevel {
    /// The first level; the blocks the next steps are most likely to want.
    Primary,
    /// The second level; evicted first.
    Secondary,
}

impl HostLevel {
    fn index(self) -> usize {
        self as usize
    }
}

/// Retention priority (ported from `RetentionPriority`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RetentionPriority {
    Low,
    Normal,
    High,
    /// Never evicted while the tier holds it.
    Pinned,
}

/// One occupied host slot: a whole block payload, keyed by its physical block.
///
/// The fields are public so a gate can hand-build a **half** slot and prove the
/// tier refuses it ([`KvTier::check_whole_block`]); the normal path can only build
/// one from a mover payload that is exactly `block_bytes` long.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSlot {
    pub physical: u32,
    /// Index into the per-level free queues.
    pub slot_index: u32,
    pub level: HostLevel,
    pub retention: RetentionPriority,
    /// The whole block: MLA region then indexer-K region.
    pub payload: Vec<u8>,
}

impl HostSlot {
    /// Build a slot from a whole-block payload. The length is checked by
    /// [`KvTier::check_whole_block`] before the slot is installed.
    pub fn new(
        physical: u32,
        slot_index: u32,
        level: HostLevel,
        retention: RetentionPriority,
        payload: Vec<u8>,
    ) -> Self {
        HostSlot {
            physical,
            slot_index,
            level,
            retention,
            payload,
        }
    }
}

/// The `resident` bitmap: one bit per physical block, `1` = the device arena holds
/// that block. It is the guard every read path consults.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResidentBitmap {
    words: Vec<u64>,
    bits: u32,
}

impl ResidentBitmap {
    /// Allocate a bitmap of `bits` blocks.
    pub fn new(bits: u32) -> Self {
        let words = (bits as usize).div_ceil(64);
        ResidentBitmap {
            words: vec![0; words],
            bits,
        }
    }

    /// Number of blocks the bitmap covers.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// True when `physical` is present in the device arena.
    pub fn is_set(&self, physical: u32) -> bool {
        if physical >= self.bits {
            return false;
        }
        let (word, bit) = (physical as usize / 64, physical as usize % 64);
        self.words[word] & (1u64 << bit) != 0
    }

    /// Set or clear one block. Returns the previous state.
    pub fn set(&mut self, physical: u32, resident: bool) -> Result<bool> {
        if physical >= self.bits {
            return Err(Error::new(format!(
                "kv-tier: physical block {physical} is outside the resident bitmap ({} blocks)",
                self.bits
            )));
        }
        let (word, bit) = (physical as usize / 64, physical as usize % 64);
        let mask = 1u64 << bit;
        let was = self.words[word] & mask != 0;
        if resident {
            self.words[word] |= mask;
        } else {
            self.words[word] &= !mask;
        }
        Ok(was)
    }

    /// Number of blocks currently marked resident.
    pub fn count(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }
}

// ---------------------------------------------------------------------------
// The mover: the only place a block is copied
// ---------------------------------------------------------------------------

/// Whole-block byte movement. The only production implementation is over the
/// existing primitives ([`KvHost::spill_blocks`] / [`KvHost::fill_blocks`] here;
/// `KvDevice::spill_blocks` / `KvDevice::fill_blocks` on the device path), so the
/// tier never re-implements a copy.
///
/// Implementing it is also what lets a gate hand the tier a **half** mover: the
/// tier validates every payload before it commits anything, so a mover that
/// returns only the MLA region is refused by name.
pub trait BlockMover {
    /// Logical -> physical for one request. [`KvTables`] owns this translation.
    fn physical_blocks(&self, req: u32, logical: &[u32]) -> Result<Vec<u32>>;
    /// Whole-block D2H: one `block_bytes` payload per logical block.
    fn spill_blocks(&mut self, req: u32, logical: &[u32]) -> Result<Vec<Vec<u8>>>;
    /// Whole-block H2D: one `block_bytes` payload per logical block.
    fn fill_blocks(&mut self, req: u32, logical: &[u32], payloads: &[Vec<u8>]) -> Result<()>;
}

/// The host-twin arena plus the block table it resolves through.
///
/// This is the sandbox and host-reference stand-in for the device arena: the byte
/// movement is [`KvHost::spill_blocks`] / [`KvHost::fill_blocks`], and the
/// logical -> physical resolution is the same [`KvTables`] discipline the device
/// path uses (`KvHost` already shares it, so the two cannot drift).
pub struct HostTwinArena {
    host: KvHost,
    tables: KvTables,
}

impl HostTwinArena {
    /// A host-twin arena of `blocks` physical blocks.
    pub fn new(cfg: KvConfig, blocks: u32) -> Result<Self> {
        let tables = KvTables::new(
            blocks.max(1),
            cfg.blocks_per_request().max(1),
            cfg.block_tokens,
        )
        .map_err(|e| Error::new(format!("kv-tier: {e}")))?;
        let host = KvHost::with_blocks(cfg, blocks)?;
        Ok(HostTwinArena { host, tables })
    }

    /// Attach a request whose logical blocks map to `table`, in order.
    pub fn attach_request(&mut self, table: &[u32]) -> Result<u32> {
        let req = self.tables.attach(table).map_err(|e| Error::new(format!("kv-tier: {e}")))?;
        let host_req = self.host.attach_request(table.to_vec())?;
        if host_req != req {
            return Err(Error::new(format!(
                "kv-tier: the arena's block tables disagree (host {host_req}, mirror {req})"
            )));
        }
        Ok(req)
    }

    pub fn host(&self) -> &KvHost {
        &self.host
    }

    pub fn host_mut(&mut self) -> &mut KvHost {
        &mut self.host
    }
}

impl BlockMover for HostTwinArena {
    fn physical_blocks(&self, req: u32, logical: &[u32]) -> Result<Vec<u32>> {
        self.tables
            .spill_list(req, logical)
            .map_err(|e| Error::new(format!("kv-tier: {e}")))
    }

    fn spill_blocks(&mut self, req: u32, logical: &[u32]) -> Result<Vec<Vec<u8>>> {
        self.host.spill_blocks(req, logical)
    }

    fn fill_blocks(&mut self, req: u32, logical: &[u32], payloads: &[Vec<u8>]) -> Result<()> {
        self.host.fill_blocks(req, logical, payloads)
    }
}

// ---------------------------------------------------------------------------
// The two guards' shared state
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct MoveState {
    /// A move batch is being executed.
    moving: bool,
    /// A step window is open.
    in_step: bool,
    /// Monotonic id, so a stale window cannot clear a newer one.
    window_id: u64,
}

/// A step window: while it lives, every mover entry refuses.
///
/// It holds only a handle into the shared move state, never a `&mut KvTier`, so
/// "a move inside a step" is a *runtime* named refusal instead of a compile error.
#[derive(Debug)]
pub struct StepWindow {
    state: Rc<RefCell<MoveState>>,
    id: u64,
}

impl Drop for StepWindow {
    fn drop(&mut self) {
        let mut state = self.state.borrow_mut();
        if state.in_step && state.window_id == self.id {
            state.in_step = false;
        }
    }
}

/// A move batch in flight. While it lives [`KvTier::begin_step`] refuses with the
/// `moving` error; it clears the flag on drop, so a failing move cannot wedge the
/// state machine.
#[derive(Debug)]
pub struct MoveBatch {
    state: Rc<RefCell<MoveState>>,
}

impl Drop for MoveBatch {
    fn drop(&mut self) {
        self.state.borrow_mut().moving = false;
    }
}

// ---------------------------------------------------------------------------
// Configuration and ledger
// ---------------------------------------------------------------------------

/// Geometry and capacity of the tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvTierConfig {
    /// Physical blocks in the arena (same index space as the device).
    pub physical_blocks: u32,
    /// Number of host slots.
    pub host_capacity: u32,
    /// How many of the host slots belong to [`HostLevel::Primary`].
    pub primary_capacity: u32,
    /// Whole-block payload length.
    pub block_bytes: u64,
    /// Length of the MLA region inside the payload.
    pub mla_region_bytes: u64,
}

impl KvTierConfig {
    /// Derive the tier geometry from a validated [`KvConfig`].
    pub fn for_kv(cfg: &KvConfig, physical_blocks: u32, host_capacity: u32) -> Result<Self> {
        cfg.validate()?;
        if physical_blocks == 0 {
            return Err(Error::new("kv-tier: the tier needs at least one physical block"));
        }
        if host_capacity == 0 {
            return Err(Error::new("kv-tier: the host tier needs at least one slot"));
        }
        let block_bytes = cfg.block_bytes();
        let mla_region_bytes = cfg.mla_region_bytes();
        if mla_region_bytes == 0 || mla_region_bytes >= block_bytes {
            return Err(Error::new(format!(
                "kv-tier: a block must carry a non-empty indexer region (block_bytes={block_bytes}, \
                 mla_region_bytes={mla_region_bytes})"
            )));
        }
        Ok(KvTierConfig {
            physical_blocks,
            host_capacity,
            primary_capacity: host_capacity.div_ceil(2),
            block_bytes,
            mla_region_bytes,
        })
    }

    fn validate(&self) -> Result<()> {
        if self.physical_blocks == 0 || self.host_capacity == 0 {
            return Err(Error::new("kv-tier: zero-sized tier geometry"));
        }
        if self.primary_capacity == 0 || self.primary_capacity > self.host_capacity {
            return Err(Error::new(format!(
                "kv-tier: primary_capacity={} is outside 1..={}",
                self.primary_capacity, self.host_capacity
            )));
        }
        if self.mla_region_bytes == 0 || self.mla_region_bytes >= self.block_bytes {
            return Err(Error::new(format!(
                "kv-tier: a block must carry a non-empty indexer region (block_bytes={}, \
                 mla_region_bytes={})",
                self.block_bytes, self.mla_region_bytes
            )));
        }
        Ok(())
    }

    fn level_of_slot(&self, slot_index: u32) -> HostLevel {
        if slot_index < self.primary_capacity {
            HostLevel::Primary
        } else {
            HostLevel::Secondary
        }
    }
}

/// Observability ledger: spills, fills, evictions, prefetch hits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KvTierLedger {
    pub spills: u64,
    pub fills: u64,
    pub evictions: u64,
    pub spill_bytes: u64,
    pub fill_bytes: u64,
    pub host_high_water: u32,
    pub prefetch_calls: u64,
    pub prefetch_hits: u64,
}

// ---------------------------------------------------------------------------
// The tier
// ---------------------------------------------------------------------------

/// The layered KV host tier.
pub struct KvTier {
    cfg: KvTierConfig,
    state: Rc<RefCell<MoveState>>,
    /// The guard bitmap.
    resident: ResidentBitmap,
    /// Host slots indexed by physical block number (management bits only).
    host_slot: Vec<Option<HostSlot>>,
    /// Host-resident blocks per level (the block queues).
    levels: [Vec<u32>; 2],
    /// Free host slot indices per level (the free queues).
    free_slots: [Vec<u32>; 2],
    /// Set when a block was evicted: it is then in no layer.
    retired: Vec<bool>,
    freq: Vec<u64>,
    last_touch: Vec<u64>,
    expires_at: Vec<u64>,
    in_flight: BTreeSet<u32>,
    prefetched: BTreeSet<u32>,
    /// A block may only be evicted after the caller retires it.
    reclaimable: Vec<bool>,
    step: u64,
    batch_this_step: bool,
    batch_log: Vec<Vec<u32>>,
    ledger: KvTierLedger,
}

impl KvTier {
    /// Build an empty tier: every block resident on the device, every host slot free.
    pub fn new(cfg: KvTierConfig) -> Result<Self> {
        cfg.validate()?;
        let n = cfg.physical_blocks as usize;
        let mut free_slots: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for slot_index in 0..cfg.host_capacity {
            free_slots[cfg.level_of_slot(slot_index).index()].push(slot_index);
        }
        // Nothing is spilled yet, so every block starts in the device arena.
        let mut resident = ResidentBitmap::new(cfg.physical_blocks);
        for physical in 0..cfg.physical_blocks {
            resident.set(physical, true)?;
        }
        Ok(KvTier {
            resident,
            cfg,
            state: Rc::new(RefCell::new(MoveState::default())),
            host_slot: vec![None; n],
            levels: [Vec::new(), Vec::new()],
            free_slots,
            retired: vec![false; n],
            freq: vec![0; n],
            last_touch: vec![0; n],
            expires_at: vec![0; n],
            in_flight: BTreeSet::new(),
            prefetched: BTreeSet::new(),
            reclaimable: vec![false; n],
            step: 0,
            batch_this_step: false,
            batch_log: Vec::new(),
            ledger: KvTierLedger::default(),
        })
    }

    pub fn config(&self) -> &KvTierConfig {
        &self.cfg
    }

    pub fn ledger(&self) -> &KvTierLedger {
        &self.ledger
    }

    /// The batch sequences this tier executed, in order (the same
    /// input must produce the same sequence twice).
    pub fn batch_log(&self) -> &[Vec<u32>] {
        &self.batch_log
    }

    /// The guard bitmap.
    pub fn resident_bitmap(&self) -> &ResidentBitmap {
        &self.resident
    }

    /// True when the device arena still holds `physical`.
    pub fn is_resident(&self, physical: u32) -> bool {
        self.resident.is_set(physical)
    }

    /// How many blocks are currently spilled into the host tier.
    pub fn host_blocks(&self) -> u32 {
        self.levels[0].len() as u32 + self.levels[1].len() as u32
    }

    /// The host-resident blocks of one level, in insertion order.
    pub fn host_queue(&self, level: HostLevel) -> &[u32] {
        &self.levels[level.index()]
    }

    /// The free host slot indices of one level.
    pub fn free_queue(&self, level: HostLevel) -> &[u32] {
        &self.free_slots[level.index()]
    }

    /// The host slot of a physical block, when it is spilled.
    pub fn host_slot(&self, physical: u32) -> Option<&HostSlot> {
        self.host_slot.get(physical as usize).and_then(|s| s.as_ref())
    }

    /// Sum of the payload bytes the host tier **currently retains**.
    ///
    /// This is the residency number, not the cumulative [`KvTierLedger::spill_bytes`]:
    /// a streaming caller that releases each verified spill holds at most one block
    /// here, while `spill_bytes` still accounts for every block that ever moved. A
    /// caller that wants to witness "the host tier is recycled, not accumulated" must
    /// read this, because the ledger alone cannot tell the two shapes apart.
    pub fn host_payload_bytes(&self) -> u64 {
        self.host_slot
            .iter()
            .flatten()
            .map(|slot| slot.payload.len() as u64)
            .sum()
    }

    /// The current step clock.
    pub fn step(&self) -> u64 {
        self.step
    }

    /// True when a batch already moved in the current step.
    ///
    /// The slot is reopened only by [`KvTier::refresh`], which is the "one batch per
    /// step" boundary: a caller that sees `true` must advance the step before its next
    /// move, and a second move without one is the named refusal of [`KvTier::plan_batch`].
    pub fn moved_this_step(&self) -> bool {
        self.batch_this_step
    }

    /// Advance the step clock and reopen the per-step batch slot.
    ///
    /// This is the "one batch per step" boundary: the first
    /// batch after a `refresh` is allowed, a second one in the same step is refused.
    pub fn refresh(&mut self) {
        self.step = self.step.wrapping_add(1);
        self.batch_this_step = false;
    }

    /// Account one access of `physical`: `freq += 1`, `age = 0` from now on.
    pub fn touch(&mut self, physical: u32) -> Result<()> {
        self.check_block(physical)?;
        self.freq[physical as usize] = self.freq[physical as usize].wrapping_add(1);
        self.last_touch[physical as usize] = self.step;
        Ok(())
    }

    /// The LFRU state of one block.
    pub fn lfru_entry(&self, physical: u32) -> Result<LfruEntry> {
        self.check_block(physical)?;
        Ok(LfruEntry {
            physical,
            freq: self.freq[physical as usize],
            last_touch_step: self.last_touch[physical as usize],
        })
    }

    /// Pin a block until `until_step` (expiry pinning).
    pub fn pin_until(&mut self, physical: u32, until_step: u64) -> Result<()> {
        self.check_block(physical)?;
        self.expires_at[physical as usize] = until_step;
        Ok(())
    }

    /// Mark a block as in flight: it may not be evicted.
    pub fn mark_in_flight(&mut self, physical: u32) -> Result<()> {
        self.check_block(physical)?;
        self.in_flight.insert(physical);
        Ok(())
    }

    /// Clear a block's in-flight mark.
    pub fn clear_in_flight(&mut self, physical: u32) -> Result<()> {
        self.check_block(physical)?;
        self.in_flight.remove(&physical);
        Ok(())
    }

    /// Declare that no live request references `physical` any more.
    ///
    /// This is the entrance of the **evictable set**: a block becomes evictable only
    /// after the caller (on request end / logical
    /// block release) declares it unreferenced. Only a retired block may be evicted
    /// from the host tier, and LFRU is applied inside the retired set alone - that
    /// is what makes "the tier never drops a referenced block" an executable rule
    /// (authoritative swap semantics: a spilled block may be the
    /// only copy, so "evict the lowest score" over referenced blocks would be data
    /// loss). A full host tier with an empty retired set is the named
    /// `kv-tier: host tier full, <N> blocks pinned in-flight`.
    pub fn retire(&mut self, physical: u32) -> Result<()> {
        self.check_block(physical)?;
        if !self.resident.is_set(physical) && self.host_slot[physical as usize].is_none() {
            return Err(Error::new(format!(
                "kv-tier: cannot retire physical block {physical}: it is neither resident nor in \
                 the host tier"
            )));
        }
        self.reclaimable[physical as usize] = true;
        Ok(())
    }

    /// Evict one **retired** host block now and hand its payload back.
    ///
    /// This is the same transition the spill's victim search performs (the slot returns
    /// to its level's free queue, the block leaves every layer, `evictions` grows), but
    /// named and callable: a streaming caller that has already verified a spill retires
    /// the block and releases it here instead of holding the payload until some later
    /// spill happens to need the slot. The payload comes back so the caller can reuse
    /// the one-block allocation.
    ///
    /// The entrance is gated on [`KvTier::retire`]: the evictable set is exactly the
    /// retired blocks, so a block that is still
    /// referenced is refused by name and this call can never be a data-loss path.
    pub fn evict_retired(&mut self, physical: u32) -> Result<Vec<u8>> {
        self.check_block(physical)?;
        let p = physical as usize;
        if !self.reclaimable[p] {
            return Err(Error::new(format!(
                "kv-tier: physical block {physical} is not retired; the evictable set is exactly \
                 the retired blocks (retire it before releasing its payload)"
            )));
        }
        let slot = self.host_slot[p].take().ok_or_else(|| {
            Error::new(format!(
                "kv-tier: physical block {physical} has no host slot to release"
            ))
        })?;
        self.levels[slot.level.index()].retain(|&x| x != physical);
        self.free_slots[slot.level.index()].push(slot.slot_index);
        self.prefetched.remove(&physical);
        self.expires_at[p] = 0;
        self.retired[p] = true;
        self.reclaimable[p] = false;
        self.ledger.evictions += 1;
        self.verify_queue_integrity()?;
        Ok(slot.payload)
    }

    /// Prefetch a host-resident block: raise its retention and count the call.
    ///
    /// A prefetch never makes correctness depend on it: a later
    /// [`KvTier::move_to_device`] of the same block counts a hit, and a miss is
    /// only a number.
    pub fn prefetch(&mut self, physical: u32) -> Result<()> {
        self.check_block(physical)?;
        let Some(slot) = self.host_slot[physical as usize].as_mut() else {
            return Err(Error::new(format!(
                "kv-tier: prefetch of physical block {physical} which is not in the host tier"
            )));
        };
        slot.retention = RetentionPriority::High;
        self.prefetched.insert(physical);
        self.ledger.prefetch_calls += 1;
        Ok(())
    }

    /// True when `physical` may be evicted right now.
    pub fn is_evictable(&self, physical: u32) -> bool {
        physical < self.cfg.physical_blocks
            && self.host_slot[physical as usize].is_some()
            && !self.protected_set().contains(&physical)
    }

    /// The LFRU victim among the host-resident blocks, or `None` when every
    /// occupied slot is pinned, in flight, un-retired or touched this step.
    pub fn evict_victim(&self) -> Option<u32> {
        let protected = self.protected_set();
        for level in [HostLevel::Secondary, HostLevel::Primary] {
            let entries: Vec<LfruEntry> = self.levels[level.index()]
                .iter()
                .map(|&p| LfruEntry {
                    physical: p,
                    freq: self.freq[p as usize],
                    last_touch_step: self.last_touch[p as usize],
                })
                .collect();
            if let Some(victim) = select_lfru_victim(&entries, self.step, &protected) {
                return Some(victim);
            }
        }
        None
    }

    /// Refuse a read of a spilled block, by name.
    pub fn guard_read(&self, physical: u32) -> Result<()> {
        self.check_block(physical)?;
        if !self.resident.is_set(physical) {
            return Err(spilled_error(physical));
        }
        Ok(())
    }

    /// Read the arena's current bytes for `physical` **without** the residency
    /// guard.
    ///
    /// This exists so the spilled-block gate can prove the guard is load-bearing:
    /// it is the read path with the guard removed, so after a spill it observes
    /// whatever stale (or sentinel) bytes the arena holds. It is a read-only
    /// diagnostic and is never used by the tier itself.
    pub fn read_arena_bypassing_guard<M: BlockMover>(
        &self,
        mover: &mut M,
        req: u32,
        logical: u32,
    ) -> Result<Vec<u8>> {
        let mut payloads = mover.spill_blocks(req, &[logical])?;
        payloads
            .pop()
            .ok_or_else(|| Error::new("kv-tier: the mover returned no payload"))
    }

    // -- the guards ---------------------------------------------------------

    fn check_move_entry(&self) -> Result<()> {
        // Guard 1 is explicit: the capture window is queried here, not inferred
        // from a later `DeviceBuf::write` refusal.
        if CaptureGuard::active() {
            return Err(capture_guard_error());
        }
        let state = self.state.borrow();
        if state.in_step {
            return Err(in_step_error());
        }
        if state.moving {
            return Err(moving_error());
        }
        Ok(())
    }

    /// Open a step window. Refused while a move is in flight (`moving`) or while a
    /// step window is already open.
    pub fn begin_step(&mut self) -> Result<StepWindow> {
        let state = Rc::clone(&self.state);
        let mut borrowed = state.borrow_mut();
        if borrowed.moving {
            return Err(moving_error());
        }
        if borrowed.in_step {
            return Err(Error::new(
                "kv-tier: step window refused: a step window is already active (in_step)",
            ));
        }
        borrowed.window_id += 1;
        borrowed.in_step = true;
        let id = borrowed.window_id;
        drop(borrowed);
        Ok(StepWindow { state, id })
    }

    /// Open a move batch explicitly. The mover entries open one themselves; this is
    /// public so the step-window gate can hold a move in flight while it probes
    /// [`KvTier::begin_step`].
    pub fn begin_move_batch(&mut self) -> Result<MoveBatch> {
        self.check_move_entry()?;
        self.state.borrow_mut().moving = true;
        Ok(MoveBatch {
            state: Rc::clone(&self.state),
        })
    }

    // -- block bookkeeping --------------------------------------------------

    fn check_block(&self, physical: u32) -> Result<()> {
        if physical >= self.cfg.physical_blocks {
            return Err(Error::new(format!(
                "kv-tier: physical block {physical} is outside the tier ({} blocks)",
                self.cfg.physical_blocks
            )));
        }
        Ok(())
    }

    /// A whole block: the payload length must be exactly `block_bytes`.
    pub fn check_whole_block(&self, slot: &HostSlot) -> Result<()> {
        if slot.payload.len() as u64 != self.cfg.block_bytes {
            return Err(indexer_row_missing(
                slot.physical,
                slot.payload.len(),
                self.cfg.block_bytes,
            ));
        }
        Ok(())
    }

    /// Install an externally built slot (the hand-built entrance the whole-block
    /// gate uses): the payload must be a whole block and the slot must be free.
    pub fn install_slot(&mut self, slot: HostSlot) -> Result<()> {
        self.check_whole_block(&slot)?;
        self.check_block(slot.physical)?;
        if self.resident.is_set(slot.physical) {
            return Err(Error::new(format!(
                "kv-tier: physical block {} is still resident; a host slot needs a spilled block",
                slot.physical
            )));
        }
        if slot.slot_index >= self.cfg.host_capacity {
            return Err(Error::new(format!(
                "kv-tier: host slot {} is outside the tier's {} slots",
                slot.slot_index, self.cfg.host_capacity
            )));
        }
        if self.cfg.level_of_slot(slot.slot_index) != slot.level {
            return Err(Error::new(format!(
                "kv-tier: host slot {} belongs to {:?}, not {:?}",
                slot.slot_index,
                self.cfg.level_of_slot(slot.slot_index),
                slot.level
            )));
        }
        let p = slot.physical as usize;
        if self.host_slot[p].is_some() {
            return Err(Error::new(format!(
                "kv-tier: physical block {} already occupies a host slot",
                slot.physical
            )));
        }
        let level = slot.level;
        self.free_slots[level.index()].retain(|&i| i != slot.slot_index);
        self.retired[p] = false;
        self.reclaimable[p] = false;
        self.levels[level.index()].push(slot.physical);
        self.resident.set(slot.physical, false)?;
        self.host_slot[p] = Some(slot);
        self.ledger.host_high_water = self.ledger.host_high_water.max(self.host_blocks());
        Ok(())
    }

    /// The complement of the evictable set: in-flight blocks, expiry-pinned blocks,
    /// `Pinned` retention, and every block the caller has not retired. The evictable
    /// set is exactly the retired blocks, so anything that is not retired is protected
    /// here by construction.
    fn protected_set(&self) -> BTreeSet<u32> {
        let mut protected = self.in_flight.clone();
        for p in 0..self.cfg.physical_blocks {
            let idx = p as usize;
            if self.expires_at[idx] > self.step {
                protected.insert(p);
            }
            if let Some(slot) = &self.host_slot[idx] {
                if slot.retention == RetentionPriority::Pinned {
                    protected.insert(p);
                }
            }
            if !self.reclaimable[idx] {
                // Not retired: the block is still referenced, so the tier may not
                // drop it (authoritative swap semantics).
                protected.insert(p);
            }
        }
        protected
    }

    /// Plan `n` host slots without mutating anything: which free indices to take
    /// and which victims to evict first. Fails by name when it cannot find enough.
    fn plan_slots(&self, n: usize) -> Result<(Vec<u32>, Vec<u32>)> {
        let mut free = self.free_slots.clone();
        let mut levels = self.levels.clone();
        let mut protected = self.protected_set();
        let mut used = Vec::with_capacity(n);
        let mut victims = Vec::with_capacity(n);
        while used.len() < n {
            if let Some(index) = free[HostLevel::Primary.index()].pop() {
                used.push(index);
                continue;
            }
            if let Some(index) = free[HostLevel::Secondary.index()].pop() {
                used.push(index);
                continue;
            }
            let mut evicted = None;
            for level in [HostLevel::Secondary, HostLevel::Primary] {
                let entries: Vec<LfruEntry> = levels[level.index()]
                    .iter()
                    .map(|&p| LfruEntry {
                        physical: p,
                        freq: self.freq[p as usize],
                        last_touch_step: self.last_touch[p as usize],
                    })
                    .collect();
                if let Some(victim) = select_lfru_victim(&entries, self.step, &protected) {
                    levels[level.index()].retain(|&p| p != victim);
                    let slot_index = self.host_slot[victim as usize]
                        .as_ref()
                        .map(|s| s.slot_index)
                        .ok_or_else(|| {
                            Error::new(format!(
                                "kv-tier: queue integrity: victim {victim} has no host slot"
                            ))
                        })?;
                    free[level.index()].push(slot_index);
                    protected.insert(victim);
                    victims.push(victim);
                    evicted = Some(victim);
                    break;
                }
            }
            if evicted.is_none() {
                return Err(host_full_error(self.host_blocks()));
            }
        }
        Ok((used, victims))
    }

    fn evict_commit(&mut self, victim: u32) -> Result<()> {
        let p = victim as usize;
        let slot = self.host_slot[p].take().ok_or_else(|| {
            Error::new(format!(
                "kv-tier: queue integrity: victim {victim} has no host slot"
            ))
        })?;
        let level = slot.level;
        self.levels[level.index()].retain(|&x| x != victim);
        self.free_slots[level.index()].push(slot.slot_index);
        self.prefetched.remove(&victim);
        self.expires_at[p] = 0;
        self.retired[p] = true;
        self.reclaimable[p] = false;
        self.ledger.evictions += 1;
        Ok(())
    }

    /// Resolve and order a batch: logical -> physical through the mover's
    /// [`KvTables`], ascending physical block order.
    fn plan_batch<M: BlockMover>(
        &self,
        mover: &M,
        req: u32,
        logical: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        if logical.is_empty() {
            return Err(Error::new("kv-tier: a move batch must not be empty"));
        }
        if self.batch_this_step {
            return Err(Error::new(format!(
                "kv-tier: step {} already moved a batch (one batch per step)",
                self.step
            )));
        }
        let physical = mover.physical_blocks(req, logical)?;
        if physical.len() != logical.len() {
            return Err(Error::new(format!(
                "kv-tier: the mover resolved {} of {} logical blocks",
                physical.len(),
                logical.len()
            )));
        }
        let mut pairs: Vec<(u32, u32)> = physical
            .iter()
            .copied()
            .zip(logical.iter().copied())
            .collect();
        pairs.sort_by_key(|(p, _)| *p);
        for pair in pairs.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(Error::new(format!(
                    "kv-tier: the batch lists physical block {} twice (one spill per block per \
                     step: a second spill of the same block within one step is the named upstream \
                     race)",
                    pair[0].0
                )));
            }
        }
        Ok((
            pairs.iter().map(|(p, _)| *p).collect(),
            pairs.iter().map(|(_, l)| *l).collect(),
        ))
    }

    /// Spill whole blocks into the host tier: MLA **and** indexer-K in one call.
    ///
    /// Returns the physical blocks of the batch in ascending order. The batch is
    /// validated completely before anything is mutated, so a refused move leaves the
    /// tier exactly as it was.
    pub fn move_to_host<M: BlockMover>(
        &mut self,
        mover: &mut M,
        req: u32,
        logical: &[u32],
    ) -> Result<Vec<u32>> {
        self.check_move_entry()?;
        let (batch, logical_sorted) = self.plan_batch(mover, req, logical)?;
        for &p in &batch {
            if !self.resident.is_set(p) {
                return Err(Error::new(format!(
                    "kv-tier: physical block {p} is already in the host tier (the batch lists an \
                     already-spilled block)"
                )));
            }
            self.check_block(p)?;
        }
        let payloads = mover.spill_blocks(req, &logical_sorted)?;
        if payloads.len() != batch.len() {
            return Err(Error::new(format!(
                "kv-tier: the mover returned {} payloads for {} blocks",
                payloads.len(),
                batch.len()
            )));
        }
        for (p, payload) in batch.iter().zip(&payloads) {
            if payload.len() as u64 != self.cfg.block_bytes {
                return Err(indexer_row_missing(
                    *p,
                    payload.len(),
                    self.cfg.block_bytes,
                ));
            }
        }
        let (used_slots, victims) = self.plan_slots(batch.len())?;

        let _in_flight = self.begin_move_batch()?;
        for victim in victims {
            self.evict_commit(victim)?;
        }
        for (i, (&p, payload)) in batch.iter().zip(payloads).enumerate() {
            let slot_index = used_slots[i];
            let level = self.cfg.level_of_slot(slot_index);
            self.free_slots[level.index()].retain(|&x| x != slot_index);
            self.retired[p as usize] = false;
            self.reclaimable[p as usize] = false;
            self.levels[level.index()].push(p);
            self.host_slot[p as usize] = Some(HostSlot::new(
                p,
                slot_index,
                level,
                RetentionPriority::Normal,
                payload,
            ));
            self.resident.set(p, false)?;
            self.last_touch[p as usize] = self.step;
            self.ledger.spills += 1;
            self.ledger.spill_bytes += self.cfg.block_bytes;
        }
        self.ledger.host_high_water = self.ledger.host_high_water.max(self.host_blocks());
        self.batch_this_step = true;
        self.batch_log.push(batch.clone());
        self.verify_queue_integrity()?;
        Ok(batch)
    }

    /// Fill whole blocks back into the arena: MLA **and** indexer-K in one call.
    ///
    /// Returns the physical blocks of the batch in ascending order.
    pub fn move_to_device<M: BlockMover>(
        &mut self,
        mover: &mut M,
        req: u32,
        logical: &[u32],
    ) -> Result<Vec<u32>> {
        self.check_move_entry()?;
        let (batch, logical_sorted) = self.plan_batch(mover, req, logical)?;
        let mut payloads = Vec::with_capacity(batch.len());
        for &p in &batch {
            let slot = self.host_slot[p as usize].as_ref().ok_or_else(|| {
                Error::new(format!(
                    "kv-tier: physical block {p} is not in the host tier (nothing to fill)"
                ))
            })?;
            self.check_whole_block(slot)?;
            payloads.push(slot.payload.clone());
        }

        let _in_flight = self.begin_move_batch()?;
        mover.fill_blocks(req, &logical_sorted, &payloads)?;
        for &p in &batch {
            let slot = self.host_slot[p as usize].take().ok_or_else(|| {
                Error::new(format!(
                    "kv-tier: queue integrity: physical block {p} lost its host slot"
                ))
            })?;
            self.levels[slot.level.index()].retain(|&x| x != p);
            self.free_slots[slot.level.index()].push(slot.slot_index);
            self.retired[p as usize] = false;
            self.reclaimable[p as usize] = false;
            self.resident.set(p, true)?;
            if self.prefetched.remove(&p) {
                self.ledger.prefetch_hits += 1;
            }
            self.last_touch[p as usize] = self.step;
            self.ledger.fills += 1;
            self.ledger.fill_bytes += self.cfg.block_bytes;
        }
        self.batch_this_step = true;
        self.batch_log.push(batch.clone());
        self.verify_queue_integrity()?;
        Ok(batch)
    }

    /// The `verifyQueueIntegrity()` analogue: after every batch
    /// every physical block is in exactly one place, no slot is shared, no free
    /// queue entry dangles.
    pub fn verify_queue_integrity(&self) -> Result<()> {
        let n = self.cfg.physical_blocks;
        let mut occupied_slots: BTreeSet<u32> = BTreeSet::new();
        let mut host_seen: BTreeSet<u32> = BTreeSet::new();
        for p in 0..n {
            let slot = self.host_slot[p as usize].as_ref();
            let resident = self.resident.is_set(p);
            let retired = self.retired[p as usize];
            let places = resident as u8 + slot.is_some() as u8 + retired as u8;
            if places > 1 {
                return Err(Error::new(format!(
                    "kv-tier: queue integrity: physical block {p} is in {places} queues at once"
                )));
            }
            let Some(slot) = slot else { continue };
            if slot.physical != p {
                return Err(Error::new(format!(
                    "kv-tier: queue integrity: host slot for physical block {p} names {}",
                    slot.physical
                )));
            }
            if slot.payload.len() as u64 != self.cfg.block_bytes {
                return Err(indexer_row_missing(
                    p,
                    slot.payload.len(),
                    self.cfg.block_bytes,
                ));
            }
            if slot.slot_index >= self.cfg.host_capacity {
                return Err(Error::new(format!(
                    "kv-tier: queue integrity: physical block {p} dangles at host slot {}",
                    slot.slot_index
                )));
            }
            if self.cfg.level_of_slot(slot.slot_index) != slot.level {
                return Err(Error::new(format!(
                    "kv-tier: queue integrity: physical block {p} is in {:?} but its slot {} \
                     belongs to {:?}",
                    slot.level,
                    slot.slot_index,
                    self.cfg.level_of_slot(slot.slot_index)
                )));
            }
            if !occupied_slots.insert(slot.slot_index) {
                return Err(Error::new(format!(
                    "kv-tier: queue integrity: host slot {} holds more than one block",
                    slot.slot_index
                )));
            }
            if !host_seen.insert(p) {
                return Err(Error::new(format!(
                    "kv-tier: queue integrity: physical block {p} appears twice"
                )));
            }
        }
        for level in [HostLevel::Primary, HostLevel::Secondary] {
            let mut seen: BTreeSet<u32> = BTreeSet::new();
            for &p in &self.levels[level.index()] {
                if !seen.insert(p) {
                    return Err(Error::new(format!(
                        "kv-tier: queue integrity: physical block {p} is queued twice on {level:?}"
                    )));
                }
                let slot = self.host_slot[p as usize].as_ref().ok_or_else(|| {
                    Error::new(format!(
                        "kv-tier: queue integrity: physical block {p} is queued on {level:?} but \
                         has no host slot"
                    ))
                })?;
                if slot.level != level {
                    return Err(Error::new(format!(
                        "kv-tier: queue integrity: physical block {p} is queued on {level:?} but \
                         its slot is {:?}",
                        slot.level
                    )));
                }
            }
        }
        for level in [HostLevel::Primary, HostLevel::Secondary] {
            let mut seen: BTreeSet<u32> = BTreeSet::new();
            for &i in &self.free_slots[level.index()] {
                if i >= self.cfg.host_capacity {
                    return Err(Error::new(format!(
                        "kv-tier: queue integrity: free slot {i} is outside the tier"
                    )));
                }
                if occupied_slots.contains(&i) {
                    return Err(Error::new(format!(
                        "kv-tier: queue integrity: host slot {i} is both free and occupied"
                    )));
                }
                if self.cfg.level_of_slot(i) != level {
                    return Err(Error::new(format!(
                        "kv-tier: queue integrity: free slot {i} is queued on {level:?} but \
                         belongs to {:?}",
                        self.cfg.level_of_slot(i)
                    )));
                }
                if !seen.insert(i) {
                    return Err(Error::new(format!(
                        "kv-tier: queue integrity: free slot {i} is queued twice on {level:?}"
                    )));
                }
            }
        }
        let free_total: usize = self.free_slots.iter().map(|q| q.len()).sum();
        if free_total + occupied_slots.len() != self.cfg.host_capacity as usize {
            return Err(Error::new(format!(
                "kv-tier: queue integrity: {} free + {} occupied host slots != {}",
                free_total,
                occupied_slots.len(),
                self.cfg.host_capacity
            )));
        }
        for &p in &self.in_flight {
            self.check_block(p)?;
        }
        Ok(())
    }

    /// The observation line: no thresholds, numbers only.
    pub fn named_line(&self) -> String {
        format!(
            "mimo26f-kv-tier detail resident_blocks={} host_blocks={} host_capacity={} \
             block_bytes={} step={} spills={} fills={} evictions={} prefetch_hits={}",
            self.resident.count(),
            self.host_blocks(),
            self.cfg.host_capacity,
            self.cfg.block_bytes,
            self.step,
            self.ledger.spills,
            self.ledger.fills,
            self.ledger.evictions,
            self.ledger.prefetch_hits
        )
    }
}
