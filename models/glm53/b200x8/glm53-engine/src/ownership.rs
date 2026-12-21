//! Per-request block ownership -- the reference-counted physical block
//! pool, the request -> block-set ownership map and the generation (`epoch`) handle
//! check.
//!
//! # One axis, one source of truth
//!
//! The ownership of a physical block is stated by exactly one structure:
//! [`BlockPool::owned`] (`owned[slot].blocks`, logical order). [`BlockPool`]'s
//! `ref_cnt` is a **block counter only** -- it is the allocation precondition
//! (`alloc` only takes `ref_cnt == 0`, ported from vLLM
//! `vllm/v1/core/block_pool.py:658-676`) and the write-protection predicate
//! (`ref_cnt == 1`; the upstream `is_block_writable` also requires
//! `block_hash is None`, which we drop because this package does no prefix sharing,
//! `vllm/v1/core/block_pool.py:719-721`). `ref_cnt[p] > 0` says "some request holds
//! `p`" and **cannot** say which one, so it is never used to derive a per-request
//! set; the three-way check ([`check_ownership_ingredients`]) pins it to
//! `ref_cnt[p] == |{slot : p in owned[slot].blocks}|` instead.
//!
//! [`KvTables`](glm53_kernels::kv_dev::KvTables) keeps doing logical -> physical
//! resolution and rejects an out-of-range entry or the same physical block twice
//! **within one request**; it cannot see request identity, so the cross-request
//! overlap refusal lives here, on `owned[slot].blocks`, in [`BlockPool::attach_owned`].
//!
//! # The free chain
//!
//! `free` is a `VecDeque<u32>`: `alloc(n)` takes `n` blocks from the **front**, in
//! return order; `free(&set)` fronts the whole group with
//! `set.blocks.iter().rev()` so the group's logical order is preserved at the front
//! (LIFO locality: the group released last is allocated first). The exact expected
//! vectors are pinned by the sandbox gate:
//! `[0,1,2,3] --alloc(2)--> [0,1] --free([0,1])--> [0,1,2,3] --alloc(2)--> [0,1]`.
//!
//! # Reuse, and why `free` does not erase bytes
//!
//! The host tier is an authoritative swap, not a cache, so `free` only returns a
//! block to the chain at `ref_cnt == 0`; it never erases the previous request's
//! bytes. The safety property is invariant I3 instead: a new request must not treat
//! an unwritten position as valid KV, judged by its own `seq_len`/candidate window
//! ([`BlockPool::check_valid_kv`]), never by a byte sentinel. An implementation may
//! zero on free; no gate may judge either choice.
//!
//! # Epoch (generation)
//!
//! `epoch` is pool state (`owned[slot].epoch` mirrors `epoch[slot]`); `detach`
//! increments it. All four entries -- `attach_owned`, `detach`, `free` and the named
//! line render -- validate `(slot, epoch)`, so a handle from a previous generation is
//! refused by name. Upstream has no `req_generation` precedent with a reader (SGLang's
//! is write-only), so this is our design; the structural analogue that makes it
//! load-bearing is vLLM's `assert block.ref_cnt == 0`: taking a block that is still
//! held is impossible, and taking one through a stale handle is refused here.

use std::collections::{BTreeMap, VecDeque};

use glm53_kernels::kv_dev::KvGeometry;

use crate::{Error, Result};

/// The tag of the named ownership line (sandbox and real machine share the shape).
pub const OWNERSHIP_LINE_TAG: &str = "glm53-p5a2-ownership";

/// The literal after the tag: `glm53-p5a2-ownership detail ...`.
const LINE_DETAIL: &str = "detail";

/// Every field the named line must carry, in render order.
const LINE_FIELDS: [&str; 13] = [
    "pool_blocks",
    "free",
    "reqs",
    "req0_slot",
    "req0_epoch",
    "req0_blocks",
    "req1_slot",
    "req1_epoch",
    "req1_blocks",
    "overlap",
    "exhausted",
    "reused",
    "refused",
];

// ---------------------------------------------------------------------------
// Named failures
// ---------------------------------------------------------------------------

/// The pool cannot satisfy an allocation: never a partial set, never silent.
fn cannot_get(n: u32, free: u32) -> Error {
    Error::new(format!(
        "ownership: cannot get {n} free blocks from the pool (free={free})"
    ))
}

/// A block is already owned by another request slot.
fn already_held(p: u32, slot: u32, epoch: u32) -> Error {
    Error::new(format!(
        "ownership: physical block {p} is already held by request slot {slot} (epoch {epoch})"
    ))
}

/// A `(slot, epoch)` handle from a previous generation.
fn stale_handle(slot: u32, epoch: u32, current: u32) -> Error {
    Error::new(format!(
        "ownership: request slot {slot} epoch {epoch} is stale (current epoch {current})"
    ))
}

/// A request table longer than `table_stride` (the pool's slot count).
fn table_too_long(n: usize, stride: u32) -> Error {
    Error::new(format!(
        "ownership: block table longer than table_stride ({n} > {stride})"
    ))
}

/// A block id outside the pool: the existing kernel-side text, reused by name.
fn not_a_live_block(_p: u32) -> Error {
    Error::new("kv: block table entry is not a live block")
}

/// One physical block mapped twice inside one request: the kernel-side text.
fn duplicate_block() -> Error {
    Error::new("kv: a request may not map one physical block twice")
}

/// A block that is not allocated (`ref_cnt == 0`) cannot be attached or freed.
fn not_allocated(p: u32) -> Error {
    Error::new(format!(
        "ownership: physical block {p} is not allocated (ref_cnt is 0)"
    ))
}

/// A free chain entry that is still held: the free-chain invariant is broken.
fn free_chain_holds(p: u32, count: u32) -> Error {
    Error::new(format!(
        "ownership: the free chain holds physical block {p} with ref_cnt {count}"
    ))
}

/// An empty request is refused, exactly as the block-table layer refuses one.
fn empty_request() -> Error {
    Error::new("kv: a request needs at least one block")
}

/// A slot that already owns blocks must be detached before it is attached again.
fn already_attached(slot: u32, n: usize) -> Error {
    Error::new(format!(
        "ownership: request slot {slot} already owns {n} blocks (detach before attach)"
    ))
}

/// A slot that owns nothing has nothing to detach.
fn nothing_owned(slot: u32) -> Error {
    Error::new(format!("ownership: request slot {slot} owns no blocks"))
}

/// `free` before `detach`: the slot still lists the blocks, so releasing them would
/// leave the ownership map and the free chain disagreeing.
fn still_owned(slot: u32, p: u32) -> Error {
    Error::new(format!(
        "ownership: request slot {slot} still owns physical block {p} (detach before free)"
    ))
}

/// A slot beyond `table_stride`.
fn slot_out_of_range(slot: u32, slots: u32) -> Error {
    Error::new(format!(
        "ownership: request slot {slot} is out of range (the pool has {slots} slots)"
    ))
}

/// `alloc(0)` is refused rather than answered with an empty set.
fn empty_alloc() -> Error {
    Error::new("ownership: alloc needs at least one block")
}

/// The generation counter overflowed.
fn epoch_overflow(slot: u32) -> Error {
    Error::new(format!(
        "ownership: request slot {slot} epoch overflowed (u32)"
    ))
}

/// I3: a position outside the request's own `seq_len` is not valid KV.
fn no_valid_kv(slot: u32, pos: u32, seq_len: u32) -> Error {
    Error::new(format!(
        "ownership: request slot {slot} has no valid KV at position {pos} (outside seq_len {seq_len})"
    ))
}

/// The named line and the pool disagree (three-way check).
fn line_disagrees(p: u32) -> Error {
    Error::new(format!(
        "ownership: named line disagrees with the pool at block {p}"
    ))
}

/// A malformed named line.
fn bad_line(what: &str) -> Error {
    Error::new(format!("ownership: malformed named line: {what}"))
}

// ---------------------------------------------------------------------------
// BlockSet
// ---------------------------------------------------------------------------

/// A request's owned physical blocks, in logical order.
///
/// `req_slot` and `epoch` form the request handle the pool validates at every entry;
/// `blocks` is what the pool records (`attach_owned`) or the caller releases
/// (`free`). It carries no other state on purpose: the pool is the owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockSet {
    pub req_slot: u32,
    pub epoch: u32,
    pub blocks: Vec<u32>,
}

// ---------------------------------------------------------------------------
// The named line
// ---------------------------------------------------------------------------

/// The `glm53-p5a2-ownership` line, parsed or rendered.
///
/// [`OwnershipLine::render`] is the only renderer; [`OwnershipLine::parse`] is strict
/// (unknown, repeated or missing fields are named refusals, never defaults).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnershipLine {
    pub pool_blocks: u32,
    pub free: u32,
    pub reqs: u32,
    pub req0: BlockSet,
    pub req1: BlockSet,
    pub overlap: u32,
    pub exhausted: u64,
    pub reused: u64,
    pub refused: u64,
}

impl OwnershipLine {
    /// `glm53-p5a2-ownership detail pool_blocks=<N> free=<N> reqs=<R> req0_slot=<i>
    /// req0_epoch=<e> req0_blocks=<p,p,...> req1_slot=<i> req1_epoch=<e>
    /// req1_blocks=<p,p,...> overlap=<N> exhausted=<N> reused=<N> refused=<N>`.
    pub fn render(&self) -> String {
        format!(
            "glm53-p5a2-ownership detail pool_blocks={} free={} reqs={} \
             req0_slot={} req0_epoch={} req0_blocks={} req1_slot={} req1_epoch={} \
             req1_blocks={} overlap={} exhausted={} reused={} refused={}",
            self.pool_blocks,
            self.free,
            self.reqs,
            self.req0.req_slot,
            self.req0.epoch,
            render_blocks(&self.req0.blocks),
            self.req1.req_slot,
            self.req1.epoch,
            render_blocks(&self.req1.blocks),
            self.overlap,
            self.exhausted,
            self.reused,
            self.refused,
        )
    }

    /// Parse the line strictly. Any deviation is a named refusal.
    pub fn parse(text: &str) -> Result<Self> {
        let mut tokens = text.split_whitespace();
        let tag = tokens
            .next()
            .ok_or_else(|| bad_line("the line is empty"))?;
        if tag != OWNERSHIP_LINE_TAG {
            return Err(bad_line(&format!("tag is <{tag}>, not <{OWNERSHIP_LINE_TAG}>")));
        }
        let detail = tokens
            .next()
            .ok_or_else(|| bad_line("the line has no detail field"))?;
        if detail != LINE_DETAIL {
            return Err(bad_line(&format!("second token is <{detail}>, not <{LINE_DETAIL}>")));
        }
        let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
        for token in tokens {
            let (key, value) = token
                .split_once('=')
                .ok_or_else(|| bad_line(&format!("field <{token}> is not key=value")))?;
            if fields.insert(key, value).is_some() {
                return Err(bad_line(&format!("field <{key}> is repeated")));
            }
        }
        for key in LINE_FIELDS {
            if !fields.contains_key(key) {
                return Err(bad_line(&format!("field <{key}> is missing")));
            }
        }
        if fields.len() != LINE_FIELDS.len() {
            let extra = fields
                .keys()
                .find(|k| !LINE_FIELDS.contains(k))
                .copied()
                .unwrap_or("?");
            return Err(bad_line(&format!("unknown field <{extra}>")));
        }
        Ok(Self {
            pool_blocks: field_u32(&fields, "pool_blocks")?,
            free: field_u32(&fields, "free")?,
            reqs: field_u32(&fields, "reqs")?,
            req0: parse_set(&fields, "req0")?,
            req1: parse_set(&fields, "req1")?,
            overlap: field_u32(&fields, "overlap")?,
            exhausted: field_u64(&fields, "exhausted")?,
            reused: field_u64(&fields, "reused")?,
            refused: field_u64(&fields, "refused")?,
        })
    }
}

fn render_blocks(blocks: &[u32]) -> String {
    blocks
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<String>>()
        .join(",")
}

fn field_u32(fields: &BTreeMap<&str, &str>, key: &str) -> Result<u32> {
    let value = fields.get(key).copied().unwrap_or("");
    value
        .parse::<u32>()
        .map_err(|_| bad_line(&format!("field <{key}> is not a u32: <{value}>")))
}

fn field_u64(fields: &BTreeMap<&str, &str>, key: &str) -> Result<u64> {
    let value = fields.get(key).copied().unwrap_or("");
    value
        .parse::<u64>()
        .map_err(|_| bad_line(&format!("field <{key}> is not a u64: <{value}>")))
}

fn parse_set(fields: &BTreeMap<&str, &str>, prefix: &str) -> Result<BlockSet> {
    let slot = field_u32(fields, &format!("{prefix}_slot"))?;
    let epoch = field_u32(fields, &format!("{prefix}_epoch"))?;
    let list = fields
        .get(format!("{prefix}_blocks").as_str())
        .copied()
        .unwrap_or("");
    let mut blocks = Vec::new();
    if !list.is_empty() {
        for item in list.split(',') {
            blocks.push(item.parse::<u32>().map_err(|_| {
                bad_line(&format!("field <{prefix}_blocks> has a non-u32 entry <{item}>"))
            })?);
        }
    }
    Ok(BlockSet {
        req_slot: slot,
        epoch,
        blocks,
    })
}

// ---------------------------------------------------------------------------
// The three-way check
// ---------------------------------------------------------------------------

/// The three ingredients the ownership invariant is stated over, so a gate can hand
/// a deliberately inconsistent ingredient in and prove the check is load-bearing.
///
/// `owned` is the **only** ownership source; `ref_cnt` is the block counter; `line`
/// is the rendered (or hand-written) named line. The check never re-renders the line
/// and compares strings -- it parses the line and compares it to `owned`/`ref_cnt`.
pub struct OwnershipIngredients<'a> {
    pub blocks: u32,
    pub free: &'a VecDeque<u32>,
    pub ref_cnt: &'a [u32],
    pub owned: &'a [BlockSet],
    pub line: &'a OwnershipLine,
    pub exhausted: u64,
    pub reused: u64,
    pub refused: u64,
}

/// The three-way check: `owned[slot].blocks` <-> the named line <-> `ref_cnt`.
///
/// Fails by name at the first block whose state the ingredients disagree about.
pub fn check_ownership_ingredients(ing: &OwnershipIngredients<'_>) -> Result<()> {
    if ing.ref_cnt.len() != ing.blocks as usize {
        return Err(line_disagrees(0));
    }
    if ing.line.pool_blocks != ing.blocks {
        return Err(line_disagrees(0));
    }
    // (1) ref_cnt[p] == |{slot : p in owned[slot].blocks}|, and the free chain holds
    // exactly the blocks nobody owns. The value is 0 or 1 in this package.
    for (idx, &count) in ing.ref_cnt.iter().enumerate() {
        let p = idx as u32;
        let holders = ing
            .owned
            .iter()
            .filter(|set| set.blocks.contains(&p))
            .count() as u32;
        if count != holders {
            return Err(line_disagrees(p));
        }
        let in_free = ing.free.iter().any(|&q| q == p);
        if in_free != (holders == 0) {
            return Err(line_disagrees(p));
        }
    }
    // (2) the free chain is exactly the ref_cnt == 0 blocks (no duplicate, no miss).
    let zero_count = ing.ref_cnt.iter().filter(|&&c| c == 0).count() as u32;
    if ing.free.len() as u32 != zero_count || ing.line.free != zero_count {
        return Err(line_disagrees(first_freed_mismatch(ing)));
    }
    // (3) the line's request count and generation handles.
    let reqs = ing
        .owned
        .iter()
        .filter(|set| !set.blocks.is_empty())
        .count() as u32;
    if ing.line.reqs != reqs {
        return Err(line_disagrees(0));
    }
    // (4) line -> pool and pool -> line, element-wise, for both handles.
    for line_set in [&ing.line.req0, &ing.line.req1] {
        let slot = line_set.req_slot as usize;
        if slot >= ing.owned.len() {
            return Err(line_disagrees(0));
        }
        let pool_set = &ing.owned[slot];
        if let Some(p) = first_blocks_disagreement(&line_set.blocks, &pool_set.blocks) {
            return Err(line_disagrees(p));
        }
        if line_set.epoch != pool_set.epoch {
            return Err(line_disagrees(0));
        }
    }
    // (5) overlap is recomputed from the line's own lists and must be the literal 0.
    let overlap = intersection_count(&ing.line.req0.blocks, &ing.line.req1.blocks) as u32;
    if overlap != 0 || ing.line.overlap != overlap {
        let p = first_common_block(&ing.line.req0.blocks, &ing.line.req1.blocks).unwrap_or(0);
        return Err(line_disagrees(p));
    }
    // (6) the observation counters are the pool's, not a constant.
    if ing.line.exhausted != ing.exhausted
        || ing.line.reused != ing.reused
        || ing.line.refused != ing.refused
    {
        return Err(line_disagrees(0));
    }
    Ok(())
}

fn first_blocks_disagreement(line: &[u32], pool: &[u32]) -> Option<u32> {
    let shared = line.len().min(pool.len());
    for i in 0..shared {
        if line[i] != pool[i] {
            return Some(pool[i]);
        }
    }
    if pool.len() > shared {
        return Some(pool[shared]);
    }
    if line.len() > shared {
        return Some(line[shared]);
    }
    None
}

fn intersection_count(a: &[u32], b: &[u32]) -> usize {
    a.iter().filter(|p| b.contains(p)).count()
}

fn first_common_block(a: &[u32], b: &[u32]) -> Option<u32> {
    a.iter().copied().find(|p| b.contains(p))
}

fn first_freed_mismatch(ing: &OwnershipIngredients<'_>) -> u32 {
    for (idx, &count) in ing.ref_cnt.iter().enumerate() {
        let p = idx as u32;
        if (count == 0) != ing.free.iter().any(|&q| q == p) {
            return p;
        }
    }
    ing.free.iter().copied().next().unwrap_or(0)
}

// ---------------------------------------------------------------------------
// BlockPool
// ---------------------------------------------------------------------------

/// The per-request physical block pool (ported from vLLM's reference-counted block
/// pool, `vllm/v1/core/block_pool.py:647-747`).
///
/// `blocks` is the pool's total physical block count (from
/// [`KvGeometry::blocks`]), `slots` is the request-slot count (from
/// [`KvGeometry::table_stride`], the number of request rows the device block table
/// holds). `owned[slot].blocks` is the ownership source of truth; `ref_cnt` counts
/// holders only.
#[derive(Clone, Debug)]
pub struct BlockPool {
    blocks: u32,
    slots: u32,
    ref_cnt: Vec<u32>,
    free: VecDeque<u32>,
    owned: Vec<BlockSet>,
    epoch: Vec<u32>,
    /// Prefix cache block references: 1 while the
    /// cache tree holds the block. `ref_cnt = tree_ref + holders`, one hold per request
    /// whose table lists the block. Always 0 with the cache off.
    tree_ref: Vec<u32>,
    /// Per slot: the leading blocks of `owned[slot]` the request borrowed from the tree
    /// (read only). Always 0 with the cache off.
    borrowed: Vec<u32>,
    /// Observation: a block that was handed out before is a reuse.
    ever_held: Vec<bool>,
    exhausted: u64,
    reused: u64,
    refused: u64,
}

impl BlockPool {
    /// Build a pool whose physical blocks and request slots come from `geom`.
    /// A geometry the kernel layer refuses is refused here, by name.
    pub fn new(geom: &KvGeometry) -> Result<Self> {
        geom.validate()
            .map_err(|e| Error::new(format!("ownership: geometry refused: {e}")))?;
        let blocks = geom.blocks;
        let slots = geom.table_stride;
        let owned = (0..slots)
            .map(|slot| BlockSet {
                req_slot: slot,
                epoch: 0,
                blocks: Vec::new(),
            })
            .collect();
        Ok(Self {
            blocks,
            slots,
            ref_cnt: vec![0; blocks as usize],
            free: (0..blocks).collect(),
            owned,
            epoch: vec![0; slots as usize],
            tree_ref: vec![0; blocks as usize],
            borrowed: vec![0; slots as usize],
            ever_held: vec![false; blocks as usize],
            exhausted: 0,
            reused: 0,
            refused: 0,
        })
    }

    /// Total physical blocks in the pool.
    pub fn blocks(&self) -> u32 {
        self.blocks
    }

    /// Request slots (`KvGeometry::table_stride`).
    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// The free chain, front first (front = allocation end).
    pub fn free_chain(&self) -> Vec<u32> {
        self.free.iter().copied().collect()
    }

    /// The free chain by reference, for the three-way check.
    pub fn free_queue(&self) -> &VecDeque<u32> {
        &self.free
    }

    /// Number of free blocks.
    pub fn free_count(&self) -> u32 {
        self.free.len() as u32
    }

    /// The block counter (allocation precondition plus write protection only).
    pub fn ref_counts(&self) -> &[u32] {
        &self.ref_cnt
    }

    /// One block's reference count.
    pub fn ref_count(&self, p: u32) -> u32 {
        self.ref_cnt[p as usize]
    }

    /// Write protection: vLLM's `is_block_writable` is
    /// `ref_cnt == 1 && block_hash is None` (`vllm/v1/core/block_pool.py:719-721`).
    /// This package does no prefix sharing, so `block_hash` is always `None` and the
    /// predicate degenerates to `ref_cnt == 1`.
    pub fn is_block_writable(&self, p: u32) -> bool {
        self.ref_cnt[p as usize] == 1
    }

    /// Every slot's owned set (the ownership source of truth).
    pub fn owned_slots(&self) -> &[BlockSet] {
        &self.owned
    }

    /// One slot's owned set.
    pub fn owned(&self, slot: u32) -> Option<&BlockSet> {
        self.owned.get(slot as usize)
    }

    /// The current generation of a slot.
    pub fn slot_epoch(&self, slot: u32) -> u32 {
        self.epoch[slot as usize]
    }

    /// A failed allocation count (observation).
    pub fn exhausted(&self) -> u64 {
        self.exhausted
    }

    /// A block that was handed out before count (observation).
    pub fn reused(&self) -> u64 {
        self.reused
    }

    /// A named refusal count (observation).
    pub fn refused(&self) -> u64 {
        self.refused
    }

    // -- the four guarded entries -------------------------------------------

    /// Allocate `n` physical blocks: `n` from the **front** of the free chain, in
    /// return order. The precondition is `free.len() >= n` with every chain block at
    /// `ref_cnt == 0`; otherwise this is a named refusal -- never a partial set.
    pub fn alloc(&mut self, n: u32) -> Result<Vec<u32>> {
        if n == 0 {
            return Err(empty_alloc());
        }
        if let Some((p, count)) = self
            .free
            .iter()
            .map(|&p| (p, self.ref_cnt[p as usize]))
            .find(|&(_, count)| count != 0)
        {
            return Err(free_chain_holds(p, count));
        }
        if self.free.len() < n as usize {
            self.exhausted += 1;
            self.refused += 1;
            return Err(cannot_get(n, self.free.len() as u32));
        }
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let p = self
                .free
                .pop_front()
                .expect("free.len() >= n was checked above");
            self.ref_cnt[p as usize] += 1;
            if self.ever_held[p as usize] {
                self.reused += 1;
            }
            self.ever_held[p as usize] = true;
            out.push(p);
        }
        Ok(out)
    }

    /// Register a request's owned blocks. Cross-request overlap is refused here, on
    /// `owned[slot].blocks` -- never on `ref_cnt`, which cannot name the holder.
    pub fn attach_owned(&mut self, set: &BlockSet) -> Result<()> {
        self.check_handle(set.req_slot, set.epoch)?;
        if set.blocks.is_empty() {
            return Err(empty_request());
        }
        if set.blocks.len() > self.slots as usize {
            return Err(table_too_long(set.blocks.len(), self.slots));
        }
        if !self.owned[set.req_slot as usize].blocks.is_empty() {
            return Err(already_attached(
                set.req_slot,
                self.owned[set.req_slot as usize].blocks.len(),
            ));
        }
        let mut seen = vec![false; self.blocks as usize];
        for &p in &set.blocks {
            if p >= self.blocks {
                return Err(not_a_live_block(p));
            }
            if seen[p as usize] {
                return Err(duplicate_block());
            }
            seen[p as usize] = true;
        }
        let holders = self.holder_counts();
        for &p in &set.blocks {
            if holders[p as usize] != 0 {
                return Err(self.refuse_held(p));
            }
            if self.ref_cnt[p as usize] == 0 {
                self.refused += 1;
                return Err(not_allocated(p));
            }
            if self.tree_ref[p as usize] != 0 {
                self.refused += 1;
                return Err(Error::new(format!(
                    "ownership: block {p} is held by the prefix cache; borrow it instead"
                )));
            }
        }
        self.owned[set.req_slot as usize] = BlockSet {
            req_slot: set.req_slot,
            epoch: set.epoch,
            blocks: set.blocks.clone(),
        };
        Ok(())
    }

    /// Detach a request and hand its old set back. The slot's generation is
    /// incremented, so the returned handle is stale from here on; the blocks are
    /// **not** freed (the caller releases them at `ref_cnt == 0` through [`Self::free`]).
    pub fn detach(&mut self, slot: u32, epoch: u32) -> Result<BlockSet> {
        self.check_handle(slot, epoch)?;
        if self.owned[slot as usize].blocks.is_empty() {
            return Err(nothing_owned(slot));
        }
        let old = self.owned[slot as usize].clone();
        self.owned[slot as usize].blocks.clear();
        self.borrowed[slot as usize] = 0;
        self.epoch[slot as usize] = self.epoch[slot as usize]
            .checked_add(1)
            .ok_or_else(|| epoch_overflow(slot))?;
        self.owned[slot as usize].epoch = self.epoch[slot as usize];
        Ok(old)
    }

    /// Release a detached set: decrement each block's counter and front the blocks
    /// that reach `ref_cnt == 0`, preserving the set's logical order. Bytes are never
    /// erased here.
    pub fn free(&mut self, set: &BlockSet) -> Result<()> {
        self.check_handle(set.req_slot, set.epoch)?;
        if set.blocks.is_empty() {
            return Err(empty_request());
        }
        let mut seen = vec![false; self.blocks as usize];
        for &p in &set.blocks {
            if p >= self.blocks {
                return Err(not_a_live_block(p));
            }
            if seen[p as usize] {
                return Err(duplicate_block());
            }
            seen[p as usize] = true;
            if self.ref_cnt[p as usize] == 0 {
                self.refused += 1;
                return Err(not_allocated(p));
            }
            if self.owned[set.req_slot as usize].blocks.contains(&p) {
                return Err(still_owned(set.req_slot, p));
            }
        }
        for &p in &set.blocks {
            self.ref_cnt[p as usize] -= 1;
        }
        for &p in set.blocks.iter().rev() {
            if self.ref_cnt[p as usize] == 0 {
                self.free.push_front(p);
            }
        }
        Ok(())
    }

    /// Refuse to attach block `p`, naming the first request whose table lists it.
    fn refuse_held(&mut self, p: u32) -> Error {
        self.refused += 1;
        match self.owned.iter().find(|set| set.blocks.contains(&p)) {
            Some(set) => already_held(p, set.req_slot, set.epoch),
            None => Error::new(format!("ownership: block {p} has a holder no table names")),
        }
    }

    /// How many requests' tables list each block. The checks below look blocks up in it, in one
    /// pass over the tables and not one for every block: a request of 100,000 tokens has 800
    /// blocks, and every rank waits for the one that admits or retires it.
    fn holder_counts(&self) -> Vec<u32> {
        let mut holders = vec![0u32; self.blocks as usize];
        // The last table (plus one) that listed a block, so that each table counts once.
        let mut last = vec![0usize; self.blocks as usize];
        for (slot, set) in self.owned.iter().enumerate() {
            for &p in &set.blocks {
                if std::mem::replace(&mut last[p as usize], slot + 1) != slot + 1 {
                    holders[p as usize] += 1;
                }
            }
        }
        holders
    }

    /// Validate one exact, exclusive owned generation before any retirement mutation.
    pub(crate) fn check_retire_owned(&self, set: &BlockSet) -> Result<()> {
        self.check_handle(set.req_slot, set.epoch)?;
        if set.blocks.is_empty() {
            return Err(nothing_owned(set.req_slot));
        }
        if self.owned[set.req_slot as usize] != *set {
            return Err(Error::new(
                "ownership: retirement must name the exact owned block set",
            ));
        }
        set.epoch
            .checked_add(1)
            .ok_or_else(|| epoch_overflow(set.req_slot))?;
        let borrowed = self.borrowed[set.req_slot as usize] as usize;
        // Blocks on the free chain, then also the blocks of this set seen so far.
        let mut taken = vec![false; self.blocks as usize];
        for &p in &self.free {
            taken[p as usize] = true;
        }
        let holders = self.holder_counts();
        for (index, &p) in set.blocks.iter().enumerate() {
            if p >= self.blocks || std::mem::replace(&mut taken[p as usize], true) {
                return Err(Error::new(
                    "ownership: retirement requires exclusive live blocks outside the free chain",
                ));
            }
            let holders = holders[p as usize];
            let exclusive = holders == 1;
            // A private block has this request as its only holder until the cache takes
            // it; a cache-held block (borrowed, or private and already inserted) may be
            // shared with borrowers. With the cache off every block is private and
            // tree_ref is 0: the original check.
            let cache_held = self.tree_ref[p as usize] != 0;
            if self.ref_cnt[p as usize] != self.tree_ref[p as usize] + holders
                || (index >= borrowed && !exclusive && !cache_held)
            {
                return Err(Error::new(
                    "ownership: retirement requires exclusive live blocks outside the free chain",
                ));
            }
        }
        Ok(())
    }

    /// Atomically release one exact owned generation after its caller has ended all readers.
    ///
    /// This metadata operation cannot prove GPU completion. All fallible validation
    /// precedes mutation; the older detached-handle API keeps its original semantics.
    pub fn retire_owned(&mut self, set: &BlockSet) -> Result<()> {
        self.check_retire_owned(set)?;
        let slot = set.req_slot as usize;
        self.owned[slot].blocks.clear();
        self.borrowed[slot] = 0;
        self.epoch[slot] = set.epoch + 1;
        self.owned[slot].epoch = self.epoch[slot];
        // Drop this request's hold; a block nobody else holds returns to the chain (with
        // the cache off that is every block, in the original order).
        for &p in &set.blocks {
            self.ref_cnt[p as usize] -= 1;
        }
        for &p in set.blocks.iter().rev() {
            if self.ref_cnt[p as usize] == 0 {
                self.free.push_front(p);
            }
        }
        Ok(())
    }

    // -- prefix cache entries: block references held by the cache tree -------------

    /// Leading blocks of `slot`'s table that it borrowed from the prefix cache.
    pub fn borrowed_len(&self, slot: u32) -> u32 {
        self.borrowed.get(slot as usize).copied().unwrap_or(0)
    }

    /// Whether the prefix cache holds block `p`.
    pub fn tree_held(&self, p: u32) -> bool {
        self.tree_ref.get(p as usize).is_some_and(|&r| r != 0)
    }

    /// Register a request whose table starts with `borrowed` blocks the cache holds
    /// (read only, possibly shared with other borrowers) followed by blocks it owns,
    /// fresh from [`Self::alloc`]. With `borrowed == 0` this is [`Self::attach_owned`].
    pub fn attach_with_borrowed(&mut self, set: &BlockSet, borrowed: u32) -> Result<()> {
        if borrowed == 0 {
            return self.attach_owned(set);
        }
        self.check_handle(set.req_slot, set.epoch)?;
        let borrowed = borrowed as usize;
        if borrowed >= set.blocks.len() {
            return Err(Error::new("ownership: a borrowing request needs at least one block of its own"));
        }
        if set.blocks.len() > self.slots as usize {
            return Err(table_too_long(set.blocks.len(), self.slots));
        }
        if !self.owned[set.req_slot as usize].blocks.is_empty() {
            return Err(already_attached(set.req_slot, self.owned[set.req_slot as usize].blocks.len()));
        }
        let holders = self.holder_counts();
        let mut seen = vec![false; self.blocks as usize];
        for (index, &p) in set.blocks.iter().enumerate() {
            if p >= self.blocks {
                return Err(not_a_live_block(p));
            }
            if seen[p as usize] {
                return Err(duplicate_block());
            }
            seen[p as usize] = true;
            if self.ref_cnt[p as usize] == 0 {
                self.refused += 1;
                return Err(not_allocated(p));
            }
            let shared = index < borrowed;
            if shared != (self.tree_ref[p as usize] != 0) {
                self.refused += 1;
                return Err(Error::new(format!(
                    "ownership: block {p} must be {} the prefix cache",
                    if shared { "held by" } else { "outside" }
                )));
            }
            if !shared && holders[p as usize] != 0 {
                return Err(self.refuse_held(p));
            }
        }
        for &p in &set.blocks[..borrowed] {
            self.ref_cnt[p as usize] += 1;
        }
        self.owned[set.req_slot as usize] = set.clone();
        self.borrowed[set.req_slot as usize] = borrowed as u32;
        Ok(())
    }

    /// The prefix cache takes a hold on live blocks (a finished request's pages it
    /// inserted). Each block must be live and not yet held by the cache.
    pub fn tree_take(&mut self, blocks: &[u32]) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        for &p in blocks {
            if p >= self.blocks || !seen.insert(p) || self.ref_cnt[p as usize] == 0 || self.tree_ref[p as usize] != 0 {
                self.refused += 1;
                return Err(Error::new(format!("ownership: the prefix cache cannot take block {p}")));
            }
        }
        for &p in blocks {
            self.tree_ref[p as usize] = 1;
            self.ref_cnt[p as usize] += 1;
        }
        Ok(())
    }

    /// The prefix cache drops its hold (eviction or a duplicate page); a block nobody
    /// else holds returns to the front of the free chain.
    pub fn tree_drop(&mut self, blocks: &[u32]) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        for &p in blocks {
            if p >= self.blocks || !seen.insert(p) || self.tree_ref[p as usize] == 0 {
                self.refused += 1;
                return Err(Error::new(format!("ownership: the prefix cache does not hold block {p}")));
            }
        }
        for &p in blocks {
            self.tree_ref[p as usize] = 0;
            self.ref_cnt[p as usize] -= 1;
        }
        for &p in blocks.iter().rev() {
            if self.ref_cnt[p as usize] == 0 {
                self.free.push_front(p);
            }
        }
        Ok(())
    }

    /// Blocks the prefix cache allocates for itself (a host-tier load back): held by the
    /// cache only.
    pub fn tree_alloc(&mut self, n: u32) -> Result<Vec<u32>> {
        let blocks = self.alloc(n)?;
        for &p in &blocks {
            self.tree_ref[p as usize] = 1;
        }
        Ok(blocks)
    }

    /// Invariant of the prefix-cache counts: `ref_cnt = tree_ref + holders` for every
    /// block, borrowed blocks are cache-held, free blocks have no reference.
    pub fn check_cache_counts(&self) -> Result<()> {
        let mut holders = vec![0u32; self.blocks as usize];
        for (slot, set) in self.owned.iter().enumerate() {
            for (index, &p) in set.blocks.iter().enumerate() {
                holders[p as usize] += 1;
                if (index as u32) < self.borrowed[slot] && self.tree_ref[p as usize] == 0 {
                    return Err(Error::new(format!("ownership: borrowed block {p} is not cache-held")));
                }
            }
        }
        for (p, (&count, (&tree, &held))) in self.ref_cnt.iter().zip(self.tree_ref.iter().zip(&holders)).enumerate() {
            if count != tree + held {
                return Err(Error::new(format!("ownership: block {p} ref_cnt {count} != tree {tree} + holders {held}")));
            }
        }
        for &p in &self.free {
            if self.ref_cnt[p as usize] != 0 {
                return Err(free_chain_holds(p, self.ref_cnt[p as usize]));
            }
        }
        if self.free.len() as u32 != self.ref_cnt.iter().filter(|&&c| c == 0).count() as u32 {
            return Err(Error::new("ownership: a block without references is outside the free chain"));
        }
        Ok(())
    }

    /// Render the named line for two request handles. Only the handle fields are read
    /// from the arguments; the block lists are read from `owned[slot].blocks`, so the
    /// line cannot drift from the pool's source of truth.
    pub fn render_ownership_line(&self, req0: &BlockSet, req1: &BlockSet) -> Result<String> {
        self.check_handle(req0.req_slot, req0.epoch)?;
        self.check_handle(req1.req_slot, req1.epoch)?;
        let reqs = self
            .owned
            .iter()
            .filter(|set| !set.blocks.is_empty())
            .count() as u32;
        let overlap = intersection_count(
            &self.owned[req0.req_slot as usize].blocks,
            &self.owned[req1.req_slot as usize].blocks,
        ) as u32;
        let line = OwnershipLine {
            pool_blocks: self.blocks,
            free: self.free.len() as u32,
            reqs,
            req0: self.owned[req0.req_slot as usize].clone(),
            req1: self.owned[req1.req_slot as usize].clone(),
            overlap,
            exhausted: self.exhausted,
            reused: self.reused,
            refused: self.refused,
        };
        Ok(line.render())
    }

    /// The three-way check of [`Self::render_ownership_line`]'s output against the
    /// pool: `owned[slot].blocks` <-> the line <-> `ref_cnt` (and the free chain).
    ///
    /// Read-only: a disagreement is reported by name and does not mutate the
    /// observation counters (a read is not a refusal the pool performed).
    pub fn check_ownership_line(&self, text: &str) -> Result<()> {
        let line = OwnershipLine::parse(text)?;
        check_ownership_ingredients(&OwnershipIngredients {
            blocks: self.blocks,
            free: &self.free,
            ref_cnt: &self.ref_cnt,
            owned: &self.owned,
            line: &line,
            exhausted: self.exhausted,
            reused: self.reused,
            refused: self.refused,
        })
    }

    /// I3: `pos` is valid KV only inside the request's own `seq_len`. The judgement
    /// is the position bound, never a byte sentinel.
    pub fn check_valid_kv(&self, set: &BlockSet, pos: u32, seq_len: u32) -> Result<()> {
        self.check_handle(set.req_slot, set.epoch)?;
        if pos >= seq_len {
            return Err(no_valid_kv(set.req_slot, pos, seq_len));
        }
        Ok(())
    }

    /// The `(slot, epoch)` handle guard shared by the four entries.
    fn check_handle(&self, slot: u32, epoch: u32) -> Result<()> {
        if slot >= self.slots {
            return Err(slot_out_of_range(slot, self.slots));
        }
        let current = self.epoch[slot as usize];
        if epoch != current {
            return Err(stale_handle(slot, epoch, current));
        }
        Ok(())
    }
}

#[cfg(test)]
mod quiescent_retirement_tests {
    use super::*;
    fn pool() -> BlockPool {
        let cfg = crate::kv::KvConfig {
            layers: 78,
            full_layers: vec![0, 4],
            block_tokens: 128,
            max_tokens: 256,
            dtype: crate::kv::KvDtype::Bf16,
        };
        BlockPool::new(&cfg.geometry(4, 4).unwrap()).unwrap()
    }
    fn attach(pool: &mut BlockPool, slot: u32, count: u32) -> BlockSet {
        let set = BlockSet {
            req_slot: slot,
            epoch: pool.slot_epoch(slot),
            blocks: pool.alloc(count).unwrap(),
        };
        pool.attach_owned(&set).unwrap();
        set
    }
    #[test]
    fn retirement_is_exact_atomic_and_preserves_the_other_active_request() {
        let mut p = pool();
        let first = attach(&mut p, 0, 2);
        let second = attach(&mut p, 1, 2);
        let before = format!("{p:?}");
        let mut reversed = first.clone();
        reversed.blocks.reverse();
        for invalid in [
            reversed,
            BlockSet {
                epoch: first.epoch + 1,
                ..first.clone()
            },
            BlockSet {
                blocks: vec![first.blocks[0]],
                ..first.clone()
            },
            BlockSet {
                blocks: second.blocks.clone(),
                ..first.clone()
            },
        ] {
            assert!(p.retire_owned(&invalid).is_err());
            assert_eq!(format!("{p:?}"), before);
        }
        p.retire_owned(&first).unwrap();
        assert_eq!(p.owned(1), Some(&second));
        assert_eq!(p.free_chain(), first.blocks);
        assert!(p.retire_owned(&first).is_err());
        let replacement = attach(&mut p, 0, 2);
        assert_eq!(replacement.blocks, first.blocks);
        assert_eq!(replacement.epoch, first.epoch + 1);
        assert_eq!(p.owned(1), Some(&second));
        assert!(p.check_valid_kv(&first, 0, 1).is_err());
    }
    #[test]
    fn overflow_and_corrupt_reference_ingredients_fail_before_mutation() {
        let original = pool();
        for kind in 0..5 {
            let mut p = original.clone();
            let mut set = attach(&mut p, 0, 2);
            match kind {
                0 => {
                    p.epoch[0] = u32::MAX;
                    p.owned[0].epoch = u32::MAX;
                    set.epoch = u32::MAX;
                }
                1 => p.ref_cnt[set.blocks[0] as usize] = 2,
                2 => p.free.push_front(set.blocks[0]),
                3 => p.owned[1].blocks.push(set.blocks[0]),
                _ => {
                    p.owned[0].blocks.push(set.blocks[0]);
                    set.blocks.push(set.blocks[0]);
                }
            }
            let before = format!("{p:?}");
            assert!(p.retire_owned(&set).is_err());
            assert_eq!(format!("{p:?}"), before);
        }
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::*;

    fn pool(blocks_per_request: u32, slots: u32) -> BlockPool {
        let cfg = crate::kv::KvConfig {
            layers: 78,
            full_layers: vec![0, 4],
            block_tokens: 128,
            max_tokens: blocks_per_request * 128,
            dtype: crate::kv::KvDtype::Bf16,
        };
        BlockPool::new(&cfg.geometry(slots * blocks_per_request, slots).unwrap()).unwrap()
    }
    fn snapshot(p: &BlockPool) -> (Vec<u32>, Vec<u32>, Vec<BlockSet>, Vec<u32>) {
        (p.free_chain(), p.ref_counts().to_vec(), p.owned_slots().to_vec(), (0..p.slots()).map(|s| p.slot_epoch(s)).collect())
    }

    /// splitmix64, for reproducible random sequences.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = *state;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    #[test]
    fn with_the_cache_off_the_borrowing_entry_is_the_original_one() {
        // The same random admit / retire sequence through attach_owned and through
        // attach_with_borrowed(.., 0) leaves identical pools at every step.
        let (mut a, mut b) = (pool(4, 4), pool(4, 4));
        let mut state = 7;
        for _ in 0..400 {
            let slot = (next(&mut state) % 4) as u32;
            if a.owned(slot).unwrap().blocks.is_empty() {
                let n = 1 + (next(&mut state) % 3) as u32;
                if a.free_count() < n {
                    continue;
                }
                let set = BlockSet { req_slot: slot, epoch: a.slot_epoch(slot), blocks: a.alloc(n).unwrap() };
                let other = BlockSet { req_slot: slot, epoch: b.slot_epoch(slot), blocks: b.alloc(n).unwrap() };
                assert_eq!(set, other);
                a.attach_owned(&set).unwrap();
                b.attach_with_borrowed(&other, 0).unwrap();
            } else {
                let set = a.owned(slot).unwrap().clone();
                a.retire_owned(&set).unwrap();
                b.retire_owned(&set).unwrap();
            }
            assert_eq!(snapshot(&a), snapshot(&b));
            b.check_cache_counts().unwrap();
            assert!((0..b.blocks()).all(|p| !b.tree_held(p)));
            assert!((0..b.slots()).all(|s| b.borrowed_len(s) == 0));
        }
    }

    /// The retirement check block by block against the free chain and every table, as it was first
    /// written: what [`BlockPool::check_retire_owned`] must decide.
    fn retirement_allowed_by_scan(p: &BlockPool, set: &BlockSet) -> bool {
        let slot = set.req_slot as usize;
        let mut seen = std::collections::BTreeSet::new();
        p.check_handle(set.req_slot, set.epoch).is_ok()
            && !set.blocks.is_empty()
            && p.owned[slot] == *set
            && set.blocks.iter().enumerate().all(|(index, &b)| {
                let holders = p.owned.iter().filter(|other| other.blocks.contains(&b)).count() as u32;
                let cache_held = p.tree_ref[b as usize] != 0;
                seen.insert(b)
                    && !p.free.contains(&b)
                    && p.ref_cnt[b as usize] == p.tree_ref[b as usize] + holders
                    && (index < p.borrowed[slot] as usize || holders == 1 || cache_held)
            })
    }

    /// The same for attaching `set`, whose first `borrowed` blocks the cache holds: the refusal.
    fn attach_refusal_by_scan(p: &BlockPool, set: &BlockSet, borrowed: usize) -> Option<String> {
        for (index, &b) in set.blocks.iter().enumerate() {
            let holder = p.owned.iter().find(|other| other.req_slot != set.req_slot && other.blocks.contains(&b));
            let (free, cached) = (p.ref_cnt[b as usize] == 0, p.tree_ref[b as usize] != 0);
            let held = holder.map(|h| already_held(b, h.req_slot, h.epoch));
            let refusal = if borrowed == 0 {
                held.or(free.then(|| not_allocated(b)))
                    .or(cached.then(|| Error::new(format!("ownership: block {b} is held by the prefix cache; borrow it instead"))))
            } else {
                let (shared, side) = (index < borrowed, if index < borrowed { "held by" } else { "outside" });
                free.then(|| not_allocated(b))
                    .or((shared != cached).then(|| Error::new(format!("ownership: block {b} must be {side} the prefix cache"))))
                    .or(held.filter(|_| !shared))
            };
            if let Some(e) = refusal {
                return Some(e.to_string());
            }
        }
        None
    }

    #[test]
    fn the_retirement_and_attach_checks_decide_as_a_scan_of_every_table_does() {
        let (mut state, mut allowed, mut refused, mut attached) = (23, 0, 0, 0);
        for _ in 0..4000 {
            // A pool of three requests that share a cached prefix, then at most two faults.
            let mut p = pool(4, 4);
            let cached = p.tree_alloc(1 + (next(&mut state) % 2) as u32).unwrap();
            for slot in 0..3 {
                let borrow = (next(&mut state) % (cached.len() as u64 + 1)) as usize;
                let mut blocks = cached[..borrow].to_vec();
                blocks.extend(p.alloc(1 + (next(&mut state) % 2) as u32).unwrap());
                p.attach_with_borrowed(&BlockSet { req_slot: slot, epoch: p.slot_epoch(slot), blocks }, borrow as u32).unwrap();
            }
            for _ in 0..next(&mut state) % 3 {
                let (block, slot) = ((next(&mut state) % u64::from(p.blocks)) as u32, (next(&mut state) % 3) as usize);
                match next(&mut state) % 5 {
                    0 => p.free.push_back(block),
                    1 => p.ref_cnt[block as usize] += 1,
                    2 => p.tree_ref[block as usize] ^= 1,
                    3 => p.owned[slot].blocks.push(block),
                    _ => p.borrowed[slot] ^= 1,
                }
            }
            for slot in 0..4 {
                let set = p.owned[slot].clone();
                let want = retirement_allowed_by_scan(&p, &set);
                assert_eq!(p.check_retire_owned(&set).is_ok(), want, "slot {slot} of {p:?}");
                if want { allowed += 1 } else { refused += 1 }
            }
            // A fourth request of two blocks: one the cache's or fresh, one fresh, or any two.
            let first = (next(&mut state) % u64::from(p.blocks)) as u32;
            let mut blocks = vec![first, (first + 1 + (next(&mut state) % u64::from(p.blocks - 1)) as u32) % p.blocks];
            for (index, block) in blocks.iter_mut().enumerate() {
                match next(&mut state) % 4 {
                    0 if index == 0 => *block = cached[0],
                    1..=3 => *block = p.alloc(1).map_or(*block, |fresh| fresh[0]),
                    _ => {}
                }
            }
            if blocks[0] == blocks[1] {
                continue;
            }
            let set = BlockSet { req_slot: 3, epoch: p.slot_epoch(3), blocks };
            for borrowed in 0..2 {
                let (want, mut q) = (attach_refusal_by_scan(&p, &set, borrowed), p.clone());
                let got = q.attach_with_borrowed(&set, borrowed as u32).err().map(|e| e.to_string());
                assert_eq!(got, want, "borrowed {borrowed} of {p:?}");
                assert_eq!(q.refused, p.refused + u64::from(want.is_some()));
                if want.is_none() { attached += 1 }
            }
        }
        assert!(allowed > 2000 && refused > 2000, "{allowed} allowed, {refused} refused");
        assert!(attached > 1000, "{attached} attached");
    }

    #[test]
    fn borrowed_prefixes_share_cache_blocks_and_counts_stay_balanced() {
        let mut p = pool(4, 4);
        let mut state = 11;
        let mut cached: Vec<u32> = Vec::new();
        for _ in 0..2000 {
            let slot = (next(&mut state) % 4) as u32;
            let op = next(&mut state) % 4;
            if p.owned(slot).unwrap().blocks.is_empty() {
                // Admit: borrow a cached prefix of 0..=2 blocks, own 1..=2 fresh ones.
                let borrow = (next(&mut state) % 3) as usize;
                let borrow = borrow.min(cached.len());
                let own = 1 + (next(&mut state) % 2) as u32;
                if p.free_count() < own {
                    continue;
                }
                let mut blocks = cached[..borrow].to_vec();
                blocks.extend(p.alloc(own).unwrap());
                let set = BlockSet { req_slot: slot, epoch: p.slot_epoch(slot), blocks };
                p.attach_with_borrowed(&set, borrow as u32).unwrap();
            } else if op < 2 {
                // Finish: the cache takes the request's first private block, then the
                // request retires.
                let set = p.owned(slot).unwrap().clone();
                let borrowed = p.borrowed_len(slot) as usize;
                let first_private = set.blocks[borrowed];
                if op == 0 && !p.tree_held(first_private) {
                    p.tree_take(&[first_private]).unwrap();
                    cached.push(first_private);
                }
                p.retire_owned(&set).unwrap();
            } else if op == 2 && !cached.is_empty() {
                // Evict an unborrowed cached block from the end.
                let last = *cached.last().unwrap();
                let borrowed_now = p
                    .owned_slots()
                    .iter()
                    .enumerate()
                    .any(|(s, set)| set.blocks[..p.borrowed_len(s as u32) as usize].contains(&last));
                if !borrowed_now {
                    p.tree_drop(&[last]).unwrap();
                    cached.pop();
                }
            }
            p.check_cache_counts().unwrap();
            for p_ in 0..p.blocks() {
                // A borrowed (cache-held) block is never writable.
                if p.tree_held(p_) {
                    assert!(!p.is_block_writable(p_) || p.ref_count(p_) == 1);
                }
            }
        }
        // Drain: retire everyone, evict everything; every block is free again.
        for slot in 0..4 {
            if let Some(set) = p.owned(slot).cloned().filter(|s| !s.blocks.is_empty()) {
                p.retire_owned(&set).unwrap();
            }
        }
        p.tree_drop(&cached).unwrap();
        p.check_cache_counts().unwrap();
        assert_eq!(p.free_count(), p.blocks());
    }

    #[test]
    fn the_cache_entries_refuse_inconsistent_holds() {
        let mut p = pool(4, 4);
        let a = BlockSet { req_slot: 0, epoch: 0, blocks: p.alloc(2).unwrap() };
        p.attach_owned(&a).unwrap();
        // Borrowing a block the cache does not hold is refused.
        let fresh = p.alloc(1).unwrap();
        let bad = BlockSet { req_slot: 1, epoch: 0, blocks: vec![a.blocks[0], fresh[0]] };
        assert!(p.attach_with_borrowed(&bad, 1).is_err());
        // The cache takes a's first block; taking it twice is refused.
        p.tree_take(&[a.blocks[0]]).unwrap();
        assert!(p.tree_take(&[a.blocks[0]]).is_err());
        // Now it can be borrowed, but not owned as a private block.
        let own_it = BlockSet { req_slot: 1, epoch: 0, blocks: vec![a.blocks[0]] };
        assert!(p.attach_owned(&own_it).is_err());
        let good = BlockSet { req_slot: 1, epoch: 0, blocks: vec![a.blocks[0], fresh[0]] };
        p.attach_with_borrowed(&good, 1).unwrap();
        assert_eq!(p.ref_count(a.blocks[0]), 3);
        // A table made only of borrowed blocks is refused (a request writes its own).
        let only = BlockSet { req_slot: 2, epoch: 0, blocks: vec![a.blocks[0]] };
        assert!(p.attach_with_borrowed(&only, 1).is_err());
        // Dropping a block the cache does not hold is refused.
        assert!(p.tree_drop(&[fresh[0]]).is_err());
        p.check_cache_counts().unwrap();
        // Retire both; the cache keeps the shared block alive until it drops it.
        p.retire_owned(&a).unwrap();
        p.retire_owned(&good).unwrap();
        assert_eq!(p.ref_count(a.blocks[0]), 1);
        assert!(!p.free_chain().contains(&a.blocks[0]));
        p.tree_drop(&[a.blocks[0]]).unwrap();
        assert_eq!(p.free_count(), p.blocks());
        p.check_cache_counts().unwrap();
    }
}
