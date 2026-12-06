// K2-5a F2 shipped with no callers (production wiring is F3: mount the pool on Model + switch writes +
// the three attention entry points). Remove this allow once F3 is wired.
#![allow(dead_code)]

//! K2-5a F2: DSV4 dual-pool paged KV management (engine-side host surface; device write bridge
//! `ig_kernels::paged_kv_store_bf16`).
//!
//! Design decision (paged KV and the FMHA replacement); where the three
//! open-source references land:
//! - **Physically separate dual pools** (same decision as the llama.cpp DSV4 specialization): SWA token pool (raw
//!   sliding window) and dense compressed pool have different layout semantics (ring-overwrite window vs appended compressed rows);
//!   both pools use the P1 row layout (tokens_per_page=1, one row = one block, `[heads_kv=1, 1,
//!   head_dim]` bf16 -- the vendored FMHA DynamicTokenSparse contract; MLA latent
//!   K==V, so the K/V page-table halves hold the same values).
//! - **Static SWA pool ranges**: seq i exclusively owns the row range `[i*window, (i+1)*window)`,
//!   written as a ring (`pos % window`) -- the simplest implementation of vLLM's "size the SWA pool by batch x window,
//!   not batch x ctx": rows that slide out are reclaimed immediately by the ring overwrite,
//!   with zero dynamic allocation and zero page tables.
//! - **Dynamic dense pool allocation**: compressed rows are appended per emit, and blocks of all seqs share one pool -- FMHA is a
//!   batched kernel (single kv_pool base address), so blocks of the multiple States in a batch must share a pool; the allocator
//!   is two-phase find_slots/apply_ubatch (llama.cpp semantics: plan the whole batch first, then
//!   commit at once, avoiding per-seq one-by-one allocation).
//! - **O4 reserved half**: `BlockMeta { hash, ref_cnt }` (the vLLM KVCacheBlock
//!   shape) -- never active in F2 (hash always 0, ref_cnt in {0,1}); when O4 starts it only adds
//!   the hash index and dedup logic, without changing the pool structure or the kernel interface.
//!
//! F2 scope: ships once the structures, the allocator and the write-bridge selftest are ready; **production wiring
//! (pool mounting, write switching, the three attention entry points) is F3** -- nothing constructs this module by default.

use super::{DeviceBuf, Result};

/// SWA window width (in tokens) -- the vendored FMHA DynamicTokenSparse
/// `attention_window` contract (= tileSizeKv=128; the value passed in DsFmhaParams.attention_window
/// must match this).
pub(super) const SWA_WINDOW: u32 = 128;

/// N1 (default off, `IG_KV_MLA584`): bytes per row of the fp8_ds_mla pool.
/// The row contract is frozen by `ig_kernels::mla584` (448 e4m3 NoPE + 64
/// bf16 RoPE + 7 ue8m0 + 1 B pad). The page/block layout on top of it
/// (SGLang V4: 64-token blocks, scale plane, `kScaleBase = 576 << page_bits`)
/// is N2, and no reader exists before N4.
pub(super) const MLA584_ROW_BYTES: usize = ig_kernels::mla584::TOKEN_ROW_BYTES;

/// Dense compressed block metadata. O4 (shared prefix) reserved half: vLLM KVCacheBlock shape,
/// inactive in F2 -- hash always 0, ref_cnt is just an occupancy flag (0=free, 1=held). When O4 starts
/// it fills in the chained prefix hash and lets same-prefix blocks share ref_cnt, without changing the pool structure.
#[derive(Clone, Copy)]
struct BlockMeta {
    hash: u64,
    /// O4-PR1: KV group (compression ratio). Same hash with a different group must **not** be shared --
    /// guards against same-block-id aliasing across S1 mixed compression ratios (CSA=4 / HCA=128).
    group: u32,
    ref_cnt: u32,
}

/// O4-PR1: block identity = (chained content hash, KV group).
/// Follows vLLM `BlockHashWithGroupId` (`kv_cache_utils.py`): identities are built only for **full blocks**,
/// and the hash includes the previous block's hash (chained) => monotonicity holds: "if block b hits, its whole prefix hits".
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct BlockIdentity {
    hash: u64,
    group: u32,
}

/// O4-PR2b: result of hit-aware two-phase planning (host equivalent of vLLM
/// `get_computed_blocks` + `allocate_slots`).
#[derive(Debug)]
struct ReusePlan {
    /// Already-cached donor physical block ids (in logical order). Only ref_cnt++, **takes no free blocks and touches no device bytes**.
    hit_blocks: Vec<u32>,
    /// Newly allocated block ids (free-stack preview; checked against stack-top order at apply time).
    fresh: Vec<u32>,
}

/// Dense pool block allocator (minimal subset of vLLM BlockPool: LIFO free stack + metadata;
/// no hash index -- added by O4). Pure host logic, no device dependency (fully unit-tested).
///
/// Two-phase interface semantics (aligned with llama.cpp find_slot / apply_ubatch):
/// - `find_slots`: plan without committing -- preview the top n block ids of the stack. The demand of all seqs in a batch
///   is planned at once; if the total is insufficient the whole plan fails (no half-allocated state);
/// - `apply_slots`: commit -- pop the stack and mark the blocks occupied. The plan must come from this allocator's
///   find_slots (stack-top consistency is checked, so an apply inserted in between invalidates the preview).
struct DenseAlloc {
    free: Vec<u32>,
    metas: Vec<BlockMeta>,
    /// O4: content hash index (hash -> physical block). A hit shares the block (ref_cnt++); hash==0 is not indexed
    /// (allocations with no hash / not wired keep the F2 exclusive semantics).
    index: std::collections::HashMap<BlockIdentity, u32>,
    /// Total allocated (for monitoring / unit-test asserts; equivalent to used = metas.len() - free.len())
    n_used: u32,
    /// O4-PR0 metric: content hash hit count (hash!=0 and index hit -> reuse an existing physical block).
    hash_hits: u64,
    /// O4-PR0 metric: count of misses that allocated a new block (including plain exclusive allocations with hash==0).
    hash_misses: u64,
    /// O4-PR2b: whether to keep cached blocks with "ref_cnt==0 but still an identity" (vLLM free-but-cached).
    /// `false` = F2 semantics (release clears the identity and returns to the free stack), bit-identical to the old path.
    retain_cache: bool,
    /// O4-PR2b: cached-block LRU queue (head is oldest, evicted first). Non-empty only with `retain_cache`.
    cached_lru: Vec<u32>,
}

impl DenseAlloc {
    /// F2 semantics (`retain_cache=false`): bit-identical to the historical behavior.
    fn new(cap: u32) -> Self {
        Self::new_with(cap, false)
    }

    /// O4-PR2b: allocator that retains cached identities. The wiring point (PR-4) selects it when `IG_PREFIX_KV=1`;
    /// until then it is reached only by unit tests.
    fn new_cached(cap: u32) -> Self {
        Self::new_with(cap, true)
    }

    fn new_with(cap: u32, retain_cache: bool) -> Self {
        // Stack top = block 0 (LIFO: the first allocations get low blocks, good locality; freed blocks go back on top
        // and are reused first -- hot blocks stay in cache).
        DenseAlloc {
            free: (0..cap).rev().collect(),
            metas: vec![
                BlockMeta {
                    hash: 0,
                    group: 0,
                    ref_cnt: 0
                };
                cap as usize
            ],
            index: std::collections::HashMap::new(),
            n_used: 0,
            hash_hits: 0,
            hash_misses: 0,
            retain_cache,
            cached_lru: Vec::new(),
        }
    }

    fn cap(&self) -> u32 {
        self.metas.len() as u32
    }

    fn used(&self) -> u32 {
        self.n_used
    }

    /// O4-PR1: single-block allocate/share. `hash != 0` and a **(hash, group)** hit -> reuse the same-content block
    /// (ref_cnt++); otherwise pop a new block off the stack top and register its identity. Returns None = pool exhausted.
    /// `hash == 0` (not wired / partial tail block) = F2 exclusive semantics, bit-identical to the old path.
    fn alloc_block(&mut self, hash: u64, group: u32) -> Option<u32> {
        let ident = BlockIdentity { hash, group };
        if hash != 0 {
            if let Some(&id) = self.index.get(&ident) {
                self.metas[id as usize].ref_cnt += 1;
                // O4-PR2b: hit a cached block -> leave the LRU (held again).
                if self.retain_cache {
                    if let Some(p) = self.cached_lru.iter().position(|&x| x == id) {
                        self.cached_lru.remove(p);
                    }
                }
                self.hash_hits += 1;
                return Some(id);
            }
        }
        let (id, from_free) = self.take_block()?;
        if from_free {
            self.n_used += 1;
        }
        let m = &mut self.metas[id as usize];
        m.hash = hash;
        m.group = group;
        m.ref_cnt = 1;
        if hash != 0 {
            self.index.insert(ident, id);
        }
        self.hash_misses += 1;
        Some(id)
    }

    /// O4-PR2b: take one usable physical block. Prefer the free stack; with `retain_cache`, if free is empty, evict
    /// the cached block at the LRU head (clearing its identity index). Returns `(id, came from the free stack)` -- blocks from
    /// eviction were already counted in `n_used`; the caller must not add them again.
    fn take_block(&mut self) -> Option<(u32, bool)> {
        if let Some(id) = self.free.pop() {
            return Some((id, true));
        }
        if self.retain_cache {
            while !self.cached_lru.is_empty() {
                let id = self.cached_lru.remove(0); // head = oldest
                let m = self.metas[id as usize];
                if m.ref_cnt == 0 && m.hash != 0 {
                    self.index
                        .remove(&BlockIdentity { hash: m.hash, group: m.group });
                    return Some((id, false));
                }
                // Already held again / identity already cleared: skip (defensive)
            }
        }
        None
    }

    /// O4-PR0 metric: `(hash_hits, hash_misses, shared_blocks, phys_in_use)`.
    /// `shared_blocks` = number of physical blocks currently with ref_cnt>1 (shared by several holders);
    /// `phys_in_use` = number of occupied physical blocks. Read-only; does not change allocation state.
    fn stats(&self) -> (u64, u64, u32, u32) {
        let shared = self.metas.iter().filter(|m| m.ref_cnt > 1).count() as u32;
        (self.hash_hits, self.hash_misses, shared, self.n_used)
    }

    /// O4-PR2: given a recipient's block identity chain (in logical order, **full blocks only**), return the number of cached
    /// **prefix blocks** -- host equivalent of vLLM `get_computed_blocks`.
    /// Monotonic: stops at the first miss (the chained hash guarantees "b hits => 0..b all hit").
    #[allow(dead_code)]
    fn cached_prefix_blocks(&self, chain: &[BlockIdentity]) -> u32 {
        let mut n = 0;
        for id in chain {
            if self.index.contains_key(id) {
                n += 1;
            } else {
                break;
            }
        }
        n
    }

    /// O4-PR2: donor physical block id for a hit identity (for block-id-level copying into the recipient table).
    #[allow(dead_code)]
    fn donor_of(&self, ident: &BlockIdentity) -> Option<u32> {
        self.index.get(ident).copied()
    }

    /// O4-PR4(P1): chained hit block count for a **single group**. `tokens` = full context (token ids),
    /// `ratio` = that group's compression ratio (tokens per block). Only **full blocks** take part (partial tail blocks get no
    /// identity); hits are monotonic -- stop at the first missing block (the chained hash guarantees the whole prefix hits).
    #[allow(dead_code)]
    fn probe_group_cached_blocks(&self, tokens: &[u32], ratio: u32) -> u32 {
        if ratio == 0 {
            return 0;
        }
        let r = ratio as usize;
        let mut prev = 0u64;
        let mut n = 0u32;
        let mut off = 0usize;
        while off + r <= tokens.len() {
            let h = block_content_hash(prev, &tokens[off..off + r], ratio);
            if !self
                .index
                .contains_key(&BlockIdentity { hash: h, group: ratio })
            {
                break;
            }
            n += 1;
            prev = h;
            off += r;
        }
        n
    }

    /// O4-PR4(P1): **KV-backed** hit token count (really looks up chained identities, not token-only).
    /// Every group must cover the prefix => take the **minimum** over groups of hit blocks converted to tokens,
    /// then align down to a full block boundary by `max_ratio`. Returns 0 = no KV-backed hit (must not skip
    /// prefill based on this).
    #[allow(dead_code)]
    fn probe_cached_prefix_tokens(&self, tokens: &[u32], ratios: &[u32]) -> u32 {
        if ratios.is_empty() {
            return 0;
        }
        let mut min_tok = u32::MAX;
        for &r in ratios {
            let n = self.probe_group_cached_blocks(tokens, r);
            min_tok = min_tok.min(n.saturating_mul(r));
        }
        let max_ratio = *ratios.iter().max().unwrap();
        reuse_prefix_len(min_tok, max_ratio)
    }

    /// O4-PR2b: hit-aware two-phase planning. `chain` = the recipient's full-block identity chain (logical order);
    /// `n_new` = number of blocks that must be **newly allocated** beyond the hit prefix.
    /// Key invariant: **hit blocks take no free blocks and are not popped**,
    /// so the stack-top check in `apply_plan` covers only the `fresh` part and cannot stale-plan fail-fast.
    #[allow(dead_code)]
    fn find_plan(&self, chain: &[BlockIdentity], n_new: u32) -> Option<ReusePlan> {
        let n_hit = self.cached_prefix_blocks(chain) as usize;
        let mut hit_blocks = Vec::with_capacity(n_hit);
        for id in &chain[..n_hit] {
            hit_blocks.push(*self.index.get(id).expect("cached_prefix_blocks checked"));
        }
        let fresh = self.find_slots(n_new)?;
        Some(ReusePlan { hit_blocks, fresh })
    }

    /// O4-PR2b: commit a hit plan. `fresh` goes through the usual stack-top check; `hit_blocks` only get ref_cnt++.
    /// If a hit block is no longer cached (ref_cnt==0 or identity cleared) -> fail-fast (plan invalidated).
    #[allow(dead_code)]
    fn apply_plan(&mut self, plan: &ReusePlan) -> Result {
        self.apply_slots(&plan.fresh)?;
        for &id in &plan.hit_blocks {
            let m = &mut self.metas[id as usize];
            if m.ref_cnt == 0 || m.hash == 0 {
                return Err(format!("paged_kv: reuse plan on non-cached block {id}").into());
            }
            m.ref_cnt += 1;
            if self.retain_cache {
                if let Some(p) = self.cached_lru.iter().position(|&x| x == id) {
                    self.cached_lru.remove(p);
                }
            }
            self.hash_hits += 1;
        }
        Ok(())
    }

    /// Plan: preview the top n block ids of the stack (the last n entries of free, in allocation order -- stack top first).
    /// Returns None if insufficient (the caller gives up entirely or shrinks the batch; no partial commit allowed).
    fn find_slots(&self, n: u32) -> Option<Vec<u32>> {
        if self.free.len() < n as usize {
            return None;
        }
        Some(self.free[self.free.len() - n as usize..].iter().rev().copied().collect())
    }

    /// Commit: pop and mark occupied. slots must be a recent output of this allocator's find_slots
    /// and the stack top must not have been consumed by another apply (check failure = race/misuse, fail-fast, and no
    /// half-committed state is left -- the stack is popped only after all checks pass).
    fn apply_slots(&mut self, slots: &[u32]) -> Result {
        if slots.len() > self.free.len() {
            return Err("paged_kv: apply exceeds free list".into());
        }
        // find returns allocation order [top, top-1, ...]: before apply the stack top must still be in that order.
        // base is fixed as the check origin -- popping shrinks free, so indexing while popping would misalign.
        let base = self.free.len();
        for (k, &id) in slots.iter().enumerate() {
            let top = self.free[base - 1 - k];
            if top != id {
                return Err(format!(
                    "paged_kv: stale slot plan (want {id}, top {top}) - re-find after interleaved apply"
                )
                .into());
            }
        }
        for _ in 0..slots.len() {
            let id = self.free.pop().expect("checked above");
            self.metas[id as usize].ref_cnt = 1;
        }
        self.n_used += slots.len() as u32;
        Ok(())
    }

    /// O4-PR3: batched allocate+commit "with identities" (hash-vector version of \`dense_grow_ubatch\` on the run/prefill path).
    /// \`reqs\` = identities of all **new blocks** in this batch, laid out contiguously in per-seq
    /// logical order; returns physical block ids of the same length as \`reqs\`. Semantics:
    /// - identical identities within one batch take only one physical block (later ones ref_cnt++, no free block taken);
    /// - \`hash != 0\` and already in the index -> reuse (hit, takes no free block, touches no device bytes);
    /// - \`hash == 0\` (no identity / partial tail block) -> F2 exclusive, each takes its own block and is not indexed.
    /// Hit blocks take no free blocks => \`apply_slots\` checks only the fresh part; no stale-plan risk.
    #[allow(dead_code)]
    fn alloc_batch_hashed(&mut self, reqs: &[BlockIdentity]) -> Result<Vec<u32>> {
        use std::collections::HashMap;
        // 1) Dedup in first-seen order + holder count (hash==0 is not merged).
        let mut order: Vec<BlockIdentity> = Vec::new();
        let mut holders: HashMap<BlockIdentity, u32> = HashMap::new();
        for r in reqs {
            if r.hash == 0 {
                order.push(*r);
            } else if let Some(c) = holders.get_mut(r) {
                *c += 1;
            } else {
                holders.insert(*r, 1);
                order.push(*r);
            }
        }
        // 2) fresh count: hash==0 is always fresh; otherwise check whether the index already caches it.
        let n_fresh = order
            .iter()
            .filter(|id| id.hash == 0 || !self.index.contains_key(id))
            .count() as u32;
        let slots = self.find_slots(n_fresh).ok_or_else(|| {
            format!(
                "paged_kv: dense pool exhausted (hashed batch need {n_fresh}, free {})",
                self.free.len()
            )
        })?;
        self.apply_slots(&slots)?;
        // 3) Commit: hits only ref_cnt++; fresh registers its identity (holder count within the batch = ref_cnt).
        let mut id_of: HashMap<BlockIdentity, u32> = HashMap::new();
        let mut excl_phys: Vec<u32> = Vec::new();
        let mut si = 0usize;
        for id in &order {
            if id.hash != 0 {
                if let Some(&phys) = self.index.get(id) {
                    self.metas[phys as usize].ref_cnt += holders[id];
                    if self.retain_cache {
                        if let Some(p) = self.cached_lru.iter().position(|&x| x == phys) {
                            self.cached_lru.remove(p);
                        }
                    }
                    self.hash_hits += holders[id] as u64;
                    id_of.insert(*id, phys);
                    continue;
                }
            }
            let phys = slots[si];
            si += 1;
            if id.hash == 0 {
                self.metas[phys as usize] = BlockMeta {
                    hash: 0,
                    group: id.group,
                    ref_cnt: 1,
                };
                excl_phys.push(phys);
            } else {
                self.metas[phys as usize] = BlockMeta {
                    hash: id.hash,
                    group: id.group,
                    ref_cnt: holders[id],
                };
                self.index.insert(*id, phys);
                self.hash_misses += 1;
                id_of.insert(*id, phys);
            }
        }
        // 4) Back-fill each request (hash==0 takes exclusive blocks in order of appearance).
        let mut out = Vec::with_capacity(reqs.len());
        let mut ei = 0usize;
        for r in reqs {
            if r.hash == 0 {
                out.push(excl_phys[ei]);
                ei += 1;
            } else {
                out.push(id_of[r]);
            }
        }
        Ok(out)
    }

    /// Release: ref_cnt reaching zero returns the block to the stack (with O4 shared prefixes this decrements instead of reclaiming directly; under F2
    /// single-holder semantics it is equivalent to reclaiming). Double release = logic bug, fail-fast.
    fn release(&mut self, id: u32) -> Result {
        let m = &mut self.metas[id as usize];
        if m.ref_cnt == 0 {
            return Err(format!("paged_kv: double release of block {id}").into());
        }
        m.ref_cnt -= 1;
        if m.ref_cnt == 0 {
            let (h, g) = (m.hash, m.group);
            if self.retain_cache && h != 0 {
                // O4-PR2b: keep the identity and enter the LRU (free-but-cached); still counted in `n_used`
                // (the physical block is not back on the free stack), and a hit can revive it.
                self.cached_lru.push(id);
            } else {
                if h != 0 {
                    self.index.remove(&BlockIdentity { hash: h, group: g });
                }
                m.hash = 0;
                m.group = 0;
                self.free.push(id);
                self.n_used -= 1;
            }
        }
        Ok(())
    }
}

/// Per-seq dense page table: logical emit row -> dense pool physical block id (host is authoritative).
/// The device mirror (FMHA page_idx format `[batch, 2, max_pages_per_seq]` i32,
/// K/V halves hold the same values -- MLA latent K==V) is built with the F3 wiring: its shape depends on the final FMHA
/// configuration (max_pages_per_seq=512 topK etc.), and the SWA pool has no page table (static ranges).
struct DenseTable {
    blocks: Vec<u32>,
    /// Round five (default off, `IG_PREFILL_PAGEROW_DEV` batch lane): content
    /// generation of this table. Bumped whenever the table is CLEARED (detach,
    /// pool reset) or its prefix is overwritten by a share, never when a block
    /// is appended -- appending cannot change the bytes of an existing prefix,
    /// which is exactly the invariant the device mirror caches on.
    gen: u64,
    /// O4 guard: whether this logical row was allocated by **this seq's grow/emit**.
    /// attach (prefix reuse mounts content-addressed blocks into this seq) => `false`, meaning **read-only**:
    /// emitting into that row again would write this seq's recomputed rows into device bytes **shared with other seqs**.
    ///
    /// Legality **cannot** be judged by comparing `logical` with `len()`: this table is **pre-grown**
    /// (`comp5b_prepare_serial` pushes it to `(pos+t)/min_ratio`, the batch path uses `dense_grow`),
    /// so `logical < len()` is the **normal case** (each layer's own row count <= table length), not an anomaly.
    /// The only valid criterion is the **origin**.
    owned: Vec<bool>,
}

/// O4 guard: writability check when an emit hits an **existing row** (`logical < len`).
///
/// - Legal: the row was allocated by this seq's grow/emit (pre-grown table lookup, or repeated consumption across layers)
///   => only return the existing block id; the caller writes into **this layer's own** device pool.
/// - Illegal: the row was mounted by attach (another seq's shared block) => continuing to emit would use this seq's rows
///   to **overwrite shared device bytes**. Typical cause: after an O4 attach, forgetting to initialize this layer's `n_comp`
///   to the number of attached rows (`n_comp` in `dsv4.rs` is zeroed by `reset()` and then accumulated).
///
/// Pure function, easy to unit-test on the host; the criterion is the origin `owned`, not how `logical` relates to `len`.
fn emit_lookup_ok(owned: bool, seq: u32, logical: u32, len: u32) -> Result<()> {
    if !owned {
        return Err(format!(
            "paged_kv: emit into attached (non-owned) block - seq {seq}, logical {logical}, len {len}; \
             block was attached by prefix reuse (read-only). Initialize the layer n_comp to the attached row count."
        )
        .into());
    }
    Ok(())
}

impl DenseTable {
    fn new() -> Self {
        DenseTable {
            blocks: Vec::new(),
            gen: 1,
            owned: Vec::new(),
        }
    }

    fn push(&mut self, id: u32) {
        self.blocks.push(id);
        self.owned.push(true);
    }

    /// attach form: the block was allocated by another seq (content-addressed sharing); this seq is read-only.
    #[allow(dead_code)]
    fn push_attached(&mut self, id: u32) {
        self.blocks.push(id);
        self.owned.push(false);
    }

    fn clear(&mut self) {
        self.blocks.clear();
        self.owned.clear();
        // A cleared table may be re-grown with different block numbers, so any
        // device mirror of its prefix is void.
        self.gen = self.gen.wrapping_add(1).max(1);
    }

    /// Whether this logical row was allocated by this seq (out of range => false, defensive).
    fn is_owned(&self, logical: u32) -> bool {
        self.owned.get(logical as usize).copied().unwrap_or(false)
    }

    fn len(&self) -> u32 {
        self.blocks.len() as u32
    }

    /// Logical row -> physical block id (None if out of range).
    fn block_of(&self, logical: u32) -> Option<u32> {
        self.blocks.get(logical as usize).copied()
    }

    /// FMHA page_idx row formatting: `[logical, logical+n)` is filled with physical block ids; positions beyond
    /// the available width are filled with -1 (kBadPageIndex, vendored semantics). Consumed by the F3 wiring; cross-checked by F2 unit tests.
    fn fill_page_row(&self, out: &mut [i32]) {
        for (l, slot) in out.iter_mut().enumerate() {
            *slot = match self.blocks.get(l) {
                Some(&id) => id as i32,
                None => -1,
            };
        }
    }
}

/// SWA pool row index (pure function): ring overwrite within the seq's exclusive range.
#[inline]
fn swa_row(seq: u32, pos: u32) -> u32 {
    swa_row_cap(seq, pos, SWA_WINDOW)
}

/// S4-lite-P2 (default off, IG_PREFILL_ATTN_BATCH): the same ring row
/// arithmetic with an explicit ring capacity. The eager batched prefill
/// enlarges the ring to SWA_WINDOW + t_max rows so a whole sub-chunk's stores
/// cannot overwrite the oldest visible window row of the earliest query row of
/// that same sub-chunk: with capacity == window, the store at pos+k lands on
/// the slot that still holds pos+k-cap, i.e. a row the first query rows of the
/// sub-chunk must still read.
#[inline]
fn swa_row_cap(seq: u32, pos: u32, cap: u32) -> u32 {
    seq * cap + pos % cap
}

/// S4-lite-P2: the eager batched-prefill gate, same env key as the dsv4.rs
/// `prefill_attn_batch()` seam. Resolved once at pool build time; default off,
/// so neither the enlarged ring nor any behaviour change appears by default.
fn prefill_attn_batch_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PREFILL_ATTN_BATCH").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Visible sliding-window rows in the SWA half: at pos = min(SWA_WINDOW, pos+1) (number of valid tokens
/// while the window is not yet full). Upper bound on visible rows when F3 fills the SWA half of the page table.
#[inline]
pub(super) fn swa_visible(pos: u32) -> u32 {
    SWA_WINDOW.min(pos + 1)
}

/// Effective width of the dense half (page-table dense capacity):
///   `max(indexer top-k budget, upper bound on dense rows of compressed layers without an indexer)`
///
/// Compressed layers without an indexer (DSV4 HCA, `ratio != 4` -- the indexer lane is built only for
/// `ratio==4`) do dense compressed attention over **all** compressed blocks by design; visible rows = `ctx/ratio`,
/// independent of `n_idx_topk`. Sizing only by the indexer budget overflows when `ctx > n_idx_topk * ratio`
/// (128K/ratio=128: `1024 > 512`). The `+2` matches the dense pool's
/// `cap_dense = ctx/min_ratio + 2` formula and covers the causal boundary row.
///
/// The return value is then rounded up to a multiple of 4: the total page-table width (= SWA_WINDOW + this value) is
/// `RunnerParams.mSparseTopK` / `max_pages_per_seq`, and on the kernel side
/// `checkFmhaOptions` hard-checks `mSparseAttnTopK % 4 == 0` (16-byte cp.async
/// page-offset loads, `trtllmGen_fmha_export/FmhaOptions.h:530`); if violated,
/// `fmha_run` throws (second B200 rerun). SWA_WINDOW=128 is already 4-aligned,
/// so only the dense half needs aligning; the extra 1-3 slots are filled with -1 by `build_page_row`, and each token's
/// `sparse_topk_lens` still uses the real dense count (active KV is not inflated).
pub(super) fn dense_half_width(n_idx_topk: u32, ratios: &[u32], ctx: u32) -> u32 {
    dense_half_width_with(
        n_idx_topk,
        ratios,
        ctx,
        dense_wide_enabled(std::env::var("IG_DENSE_WIDE").ok().as_deref()),
    )
}

/// `IG_DENSE_WIDE=1` opt-in: also size the page table for the full dense width
/// of ratio-4 layers. The prefill FMHA builders currently pass ALL compressed
/// rows for those layers without applying the indexer top-k (see the
/// dense_sel>512 ticket), so the indexer-sized table overflows and
/// `bound_dense_sel` silently truncates to the most recent cap. With this gate
/// on, the table holds every visible row and no truncation happens (full-dense
/// prefill attention). Default off keeps the historical geometry.
fn dense_wide_enabled(v: Option<&str>) -> bool {
    v == Some("1")
}

fn dense_half_width_with(n_idx_topk: u32, ratios: &[u32], ctx: u32, wide: bool) -> u32 {
    let non_idx = ratios
        .iter()
        .filter(|&&r| r > 0 && (wide || r != 4))
        .map(|&r| ctx / r + 2)
        .max()
        .unwrap_or(0);
    let w = n_idx_topk.max(non_idx);
    (w + 3) & !3
}

/// Last line of defense when the gate/geometry is wrong: truncate the visible dense-half block ids to capacity `cap` (keeping
/// the **newest** `cap` rows, the tail in logical order). Under normal geometry `cap` already holds all visible rows
/// (see [`dense_half_width`]), so this branch does not trigger; if it does, a warning is printed, and
/// `fill_page_row` still fails fast on overflow -- never a silent overflow.
#[track_caller]
pub(super) fn bound_dense_sel<'a>(
    sel: &'a [u32],
    cap: u32,
    n_comp: u32,
    seq: u32,
    pos: u32,
) -> &'a [u32] {
    let cap = cap as usize;
    if sel.len() <= cap {
        return sel;
    }
    // O4/RC2-B diagnosis: track_caller names the exact emit site so the
    // dense_sel>512 ticket can be fixed at the right branch (there are five
    // call sites with different masking behaviour).
    let loc = std::panic::Location::caller();
    eprintln!(
        "paged_kv: WARN dense_sel {} > dense capacity {} (n_comp {n_comp}, seq {seq}, pos {pos}) at {}:{} — truncating to the most recent {cap}",
        sel.len(),
        cap,
        loc.file(),
        loc.line()
    );
    &sel[sel.len() - cap..]
}

/// Pure page-table row builder (touches no device; called directly by unit tests). Returns
/// `SWA_WINDOW + dense_sel.len()` (= sparse_topk_lens).
///
/// `out.len()` is the total page-table width of this launch surface (`F3Ctx.sparse_topk`); dense capacity =
/// `out.len() - SWA_WINDOW`. If `dense_sel.len()` exceeds that capacity, returns Err (with
/// len/capacity/seq/pos), **no out-of-bounds write** -- also enforced in release (the former `debug_assert!`
/// was compiled out in release, which directly caused the silent overflow of 128K HCA full compressed rows).
pub(super) fn build_page_row(
    seq: u32,
    pos: u32,
    dense_sel: &[u32],
    out: &mut [i32],
) -> Result<u32> {
    build_page_row_cap(seq, pos, dense_sel, out, SWA_WINDOW)
}

/// S4-lite-P2: [`build_page_row`] with an explicit ring capacity (the eager
/// batched prefill's enlarged SWA ring). The SWA half still holds exactly
/// `SWA_WINDOW` entries (the vendored kernel contract); only the row numbers
/// change, from `seq*SWA_WINDOW + t%SWA_WINDOW` to `seq*cap + t%cap`.
pub(super) fn build_page_row_cap(
    seq: u32,
    pos: u32,
    dense_sel: &[u32],
    out: &mut [i32],
    ring_cap: u32,
) -> Result<u32> {
    let swa = SWA_WINDOW as usize;
    if out.len() < swa + dense_sel.len() {
        return Err(format!(
            "paged_kv: FMHA page row overflow: dense_sel len {} > dense capacity {} (out {} - SWA {}), seq {seq}, pos {pos}",
            dense_sel.len(),
            out.len().saturating_sub(swa),
            out.len(),
            SWA_WINDOW
        )
        .into());
    }
    let n_swa = swa_visible(pos) as usize;
    // SWA half [0, swa): visible sliding-window rows [pos+1-n_swa, pos] in time order (pool row =
    // seq*128 + t%128, ring overwrite with the newest last).
    for (k, t) in (pos + 1 - n_swa as u32..=pos).enumerate() {
        out[k] = swa_row_cap(seq, t, ring_cap) as i32;
    }
    for k in n_swa..swa {
        out[k] = -1;
    }
    // dense half [swa, out.len()): dense_sel block ids in order, remaining slots -1.
    for (k, &b) in dense_sel.iter().enumerate() {
        out[swa + k] = b as i32;
    }
    for k in swa + dense_sel.len()..out.len() {
        out[k] = -1;
    }
    // FlashInfer contract: the fixed 128 SWA entries are always counted (see the fill_page_row docstring).
    Ok(SWA_WINDOW + dense_sel.len() as u32)
}

/// S-1 4a (default off, `IG_PREFILL_PAGEROW_DEV`): fail-loud geometry guard for
/// the device-written per-token page row. The lane is entered only when every
/// bound the two kernels rely on is proven from live values; nothing here
/// clamps. `topk` is the page-row width (`F3Ctx::sparse_topk`), `swa` the fixed
/// SWA prefix, `top_k` the index-set width (`n_idx_topk`), `n_mask` the host
/// mask-read width (`n_comp`, which is also the dense writer's capacity),
/// `table_rows` the uploaded dense block-table entries and `mask_rows` the
/// device live indexer width (`n_idx_comp_tok`).
///
/// Refused rather than truncated:
///  * `top_k > topk - swa`: the page row has room for that many dense entries
///    only, and the lens value `swa + n_emit` must stay inside the row;
///  * `n_mask <= top_k`: a masked row is defined by a compressed width beyond
///    the top-k budget, and the dense writer refuses `top_k > cap`;
///  * `mask_rows < n_mask`: the device mask/read widths are desynced, so the
///    historical host read and the device index set would scan different rows;
///  * `table_rows < n_mask`: a selected logical row would read an unwritten
///    block table slot.
pub(super) fn pagerow_dev_geometry(
    topk: u32,
    swa: u32,
    top_k: u32,
    n_mask: u32,
    table_rows: u32,
    mask_rows: u32,
) -> Result {
    if swa == 0 || topk <= swa {
        return Err(format!(
            "IG_PREFILL_PAGEROW_DEV: page row width {topk} has no dense capacity (SWA {swa})"
        )
        .into());
    }
    if top_k == 0 || top_k > topk - swa {
        return Err(format!(
            "IG_PREFILL_PAGEROW_DEV: index width {top_k} > page-row dense capacity {} (topk {topk} - SWA {swa}): the lens upper bound cannot be represented; refusing instead of clamping",
            topk - swa
        )
        .into());
    }
    if n_mask <= top_k {
        return Err(format!(
            "IG_PREFILL_PAGEROW_DEV: host mask width {n_mask} <= index width {top_k} (a masked row must have a wider compressed set)"
        )
        .into());
    }
    if mask_rows < n_mask {
        return Err(format!(
            "IG_PREFILL_PAGEROW_DEV: device indexer width {mask_rows} < host mask width {n_mask} (selection/read width desync)"
        )
        .into());
    }
    if table_rows < n_mask {
        return Err(format!(
            "IG_PREFILL_PAGEROW_DEV: dense block table has {table_rows} rows < mask width {n_mask} (a selected logical row would read an unwritten block)"
        )
        .into());
    }
    Ok(())
}

/// Single-layer dual pool (device buffers). Constructed by the engine from the model shape when F3 is wired; the F2 selftest
/// constructs it directly for verification.
pub(super) struct PagedKvLayer {
    /// SWA pool `[cap_swa][head_dim]` bf16 (cap_swa = n_seq_slots x window)
    pub swa: DeviceBuf,
    /// dense compressed pool `[cap_dense][head_dim]` bf16
    pub dense: DeviceBuf,
    /// S4-lite-P2 (default off, IG_PREFILL_ATTN_BATCH): enlarged SWA ring for
    /// the eager batched prefill, `SWA_WINDOW + t_max` rows for the single
    /// serial sequence slot. None unless the gate is on at pool build time.
    pub swa_b: Option<DeviceBuf>,
    /// N1 (default off, `IG_KV_MLA584`): the single 584 B `fp8_ds_mla` pool of
    /// this layer, `cap_swa` rows at the packed stride. None unless the gate
    /// was on at pool build time, so a default build allocates nothing extra
    /// and nothing can reach the 584 B store. N1 scope: rows only, one layer,
    /// one pool -- no page table, no page alignment, no reader.
    pub mla584: Option<DeviceBuf>,
}

/// Dual-pool paged KV (per-layer pools + per-seq page tables). A seq slot carries the State <-> pool
/// mapping (attach allocates / detach reclaims dense blocks, and the SWA range is overwritten on reuse).
///
/// K2-5a F3 (2bis.4 defect fix): the dense block allocator is **a single copy shared across layers** -- block ids are
/// a pool-wide address space (one emit event of a seq writes one row per layer at the same block id),
/// and per-layer allocators would turn the page table into a cross-layer mixed sequence. Layers keep only their own swa/dense
/// device buffers; allocation and page tables are globally unique on the host side.
pub(super) struct Dsv4PagedKv {
    /// per-layer dual pools (F3 write/attention wiring gets device buffers through this)
    pub(super) layers: Vec<PagedKvLayer>,
    /// dense block allocator (single global copy; SWA needs no allocation -- static ranges)
    alloc: DenseAlloc,
    /// per-seq-slot dense page tables (same slot space as the SWA ranges)
    tables: Vec<DenseTable>,
    head_dim: u32,
    n_slots: u32,
    /// dense half width (= indexer top-k budget; total FMHA page-table width = SWA_WINDOW + this value)
    n_idx_topk: u32,
    /// Device staging of the emit block-id table `[emit_blocks_cap]` u32 (the bf16_blocks of
    /// dsv4_comp_step_run -- paged addressing for the B2 run form: per-emit row = dense pool +
    /// block x head_dim, block ids driven by an explicit table rather than a contiguous offset). Capacity grows on demand
    /// (upper bound = emits per run <= block size).
    pub(super) emit_blocks: DeviceBuf,
    emit_blocks_cap: u32,
    /// S4-lite-P2: ring capacity of the per-layer `swa_b` pools (0 when the
    /// batched-prefill gate is off / the pools are absent).
    swa_batch_cap: u32,
}

impl Dsv4PagedKv {
    /// Build the pools. `n_layers` = n_exec_layer; `n_idx_topk` = indexer top-k budget
    /// (Shape.n_idx_topk; FMHA max_pages_per_seq = SWA_WINDOW + this value);
    /// `cap_dense` = total compressed-row capacity (suggested `n_seq_slots x (ctx/min_ratio + 2)`,
    /// scaled by batch size with the same formula as LayerRt's max_ratio_cap); memory =
    /// n_layers x (n_seq_slots x window + cap_dense) x head_dim x 2B.
    pub(super) fn new(
        n_layers: u32,
        head_dim: u32,
        n_idx_topk: u32,
        n_seq_slots: u32,
        cap_dense: u32,
    ) -> Result<Dsv4PagedKv> {
        if n_layers == 0 || head_dim == 0 || head_dim > 512 || n_seq_slots == 0 {
            return Err("paged_kv: bad pool geometry".into());
        }
        let row = head_dim as usize * 2; // bf16
        let cap_swa = n_seq_slots * SWA_WINDOW;
        // S4-lite-P2 (default off): the eager batched prefill needs a ring with
        // more than one window of capacity. One serial sequence slot is enough
        // (eval_dsv4_layer always addresses seq slot 0); capacity =
        // SWA_WINDOW + t_max keeps t_max consecutive stores clear of every
        // window row the same sub-chunk's queries read.
        let swa_batch_cap = if prefill_attn_batch_env() {
            (SWA_WINDOW as usize + super::dsv4::t_max()) as u32
        } else {
            0
        };
        let mut layers = Vec::with_capacity(n_layers as usize);
        for _ in 0..n_layers {
            layers.push(PagedKvLayer {
                swa: DeviceBuf::alloc(cap_swa as usize * row)?,
                dense: DeviceBuf::alloc(cap_dense as usize * row)?,
                swa_b: if swa_batch_cap > 0 {
                    Some(DeviceBuf::alloc(swa_batch_cap as usize * row)?)
                } else {
                    None
                },
                // N1 (default off): with IG_KV_MLA584 unset there is no
                // allocation at all, so the default footprint and every
                // default byte stay what they were before this step.
                mla584: if ig_kernels::mla584::enabled() {
                    Some(DeviceBuf::alloc(cap_swa as usize * MLA584_ROW_BYTES)?)
                } else {
                    None
                },
            });
        }
        Ok(Dsv4PagedKv {
            layers,
            // O4-PR4: opt-in cached allocator. Behavior-neutral while emit
            // still passes hash 0 (hash 0 is always exclusive; see alloc_block).
            alloc: if prefix_kv_on() {
                DenseAlloc::new_cached(cap_dense)
            } else {
                DenseAlloc::new(cap_dense)
            },
            tables: (0..n_seq_slots).map(|_| DenseTable::new()).collect(),
            head_dim,
            n_slots: n_seq_slots,
            n_idx_topk,
            emit_blocks: DeviceBuf::alloc(512)?,
            emit_blocks_cap: 128,
            swa_batch_cap,
        })
    }

    /// N1 write slice (default off, `IG_KV_MLA584`): write `n_tok` rows of
    /// the f32 latent `kv_row` into `layer`'s 584 B `fp8_ds_mla` pool at
    /// positions `pos0..pos0+n_tok`.
    ///
    /// `kv_row` must be the *raw* f32 latent row (`[n_tok][head_dim]`, the 448
    /// NoPE dims first and the `head_dim - 448` RoPE dims after them) -- not a
    /// row that already went through the legacy fp8-sim / f16-round store,
    /// because the 584 B encoder does its own e4m3 quantization over the bf16
    /// input domain (N0 contract difference classes 1 and 2).
    ///
    /// Returns `Ok(false)` when the gate is off or the pool is absent, which is
    /// the default: the caller then takes the legacy route, so default builds
    /// keep their exact bytes. One layer, one pool, rows only (N2 owns the
    /// page/block layout, N4 the reader).
    #[allow(dead_code)] // wired by the N4 backend; exercised by the N1 host gate
    pub(super) fn store_mla584_rows(
        &mut self,
        layer: usize,
        kv_row: &DeviceBuf,
        pos0: u32,
        n_tok: u32,
        head_dim: u32,
    ) -> Result<bool> {
        let Some(pool) = self.layers.get_mut(layer).and_then(|l| l.mla584.as_mut()) else {
            return Ok(false);
        };
        if n_tok == 0 {
            return Ok(false);
        }
        let cap_rows = (pool.bytes() / MLA584_ROW_BYTES) as u32;
        ig_kernels::mla_store_compact_kv_584(
            pool,
            kv_row,
            pos0,
            n_tok,
            cap_rows,
            head_dim,
            ig_kernels::mla584::TOKEN_FP8_DIM as u32,
            ig_kernels::mla584::TOKEN_BF16_DIM as u32,
            MLA584_ROW_BYTES as u64,
        )?;
        Ok(true)
    }

    /// S4-lite-P2: enlarged-ring capacity (0 = the batched eager prefill is
    /// unavailable; the caller then keeps the historical per-row path).
    pub(super) fn swa_batch_cap(&self) -> u32 {
        self.swa_batch_cap
    }

    /// S4-lite-P2: the layer's enlarged SWA ring, if the gate built one.
    pub(super) fn swa_batch(&self, il: usize) -> Option<&DeviceBuf> {
        self.layers.get(il).and_then(|l| l.swa_b.as_ref())
    }

    /// S4-lite-P2: mutable handle for the per-token ring append.
    pub(super) fn swa_batch_mut(&mut self, il: usize) -> Option<&mut DeviceBuf> {
        self.layers.get_mut(il).and_then(|l| l.swa_b.as_mut())
    }

    /// Number of layers (geometry probe: the caller rebuilds on a geometry mismatch).
    pub(super) fn n_layers(&self) -> u32 {
        self.layers.len() as u32
    }

    /// Number of slots (capacity probe: the caller rebuilds when a batch has n_seq > slots).
    pub(super) fn n_slots(&self) -> u32 {
        self.n_slots
    }

    /// O4-PR0 metric: dense block pool counters `(hash_hits, hash_misses, shared_blocks, phys_in_use)`.
    /// Used by gates/logs to report "block hit rate and physical occupancy"; changes no allocation behavior.
    pub(super) fn dense_alloc_stats(&self) -> (u64, u64, u32, u32) {
        self.alloc.stats()
    }

    /// O4-PR2b: copy the first `n` block ids of the donor seq table into the recipient table (**block-id-level sharing**,
    /// device bytes untouched). The caller must first ref_cnt++ the same blocks via `find_plan/apply_plan`.
    #[allow(dead_code)]
    pub(super) fn dense_share_prefix(
        &mut self,
        donor: u32,
        recipient: u32,
        n: u32,
    ) -> Result<()> {
        if donor == recipient {
            return Err("paged_kv: share prefix donor == recipient".into());
        }
        let src = self
            .tables
            .get(donor as usize)
            .ok_or_else(|| format!("paged_kv: donor seq {donor} out of range"))?
            .blocks
            .clone();
        let dst = &mut self.tables[recipient as usize].blocks;
        share_prefix_blocks(dst, &src, n)?;
        // The prefix bytes changed without an append, so the mirror is void.
        let t = &mut self.tables[recipient as usize];
        t.gen = t.gen.wrapping_add(1).max(1);
        Ok(())
    }

    /// O4-PR4(P1): KV-backed hit token count (model-side probe). `ratios` = list of compression ratios of the KV groups
    /// that take part in compression in this model. Read-only, no side effects.
    #[allow(dead_code)]
    pub(super) fn probe_cached_prefix_tokens(&self, tokens: &[u32], ratios: &[u32]) -> u32 {
        self.alloc.probe_cached_prefix_tokens(tokens, ratios)
    }

    /// O4-PR3: copy the donor slot's **SWA window** to the recipient slot (same-buffer D2D, per layer).
    /// Legal only with a full window (`L_reuse >= SWA_WINDOW`): then the donor's row segment
    /// `[slot*128,(slot+1)*128)` is the whole ring, contiguous without wraparound.
    #[allow(dead_code)]
    pub(super) fn dense_share_swa_window(&mut self, donor: u32, recipient: u32) -> Result<()> {
        if donor == recipient {
            return Err("paged_kv: share swa donor == recipient".into());
        }
        let bytes = self.swa_slot_bytes();
        let (d, r) = (donor as usize * bytes, recipient as usize * bytes);
        for l in &mut self.layers {
            ig_kernels::copy_within(&mut l.swa, r, d, bytes)?;
        }
        Ok(())
    }

    /// Total FMHA page-table width (max_pages_per_seq / sparse_topk): SWA half + dense half.
    pub(super) fn sparse_topk(&self) -> u32 {
        SWA_WINDOW + self.n_idx_topk
    }

    /// dense pool row address (byte offset) -- write target of emitted compressed rows. The offset is layer-independent
    /// (each layer's dense pool is a separate DeviceBuf; the layer selects the buffer, the block id selects the row).
    pub(super) fn dense_off(&self, block: u32) -> usize {
        block as usize * self.head_dim as usize * 2
    }

    /// K2-5b F3 readback probe: `n` rows of the dense pool starting at block `block0` (bf16 -> f32).
    pub(super) fn probe_dense(&self, layer: u32, block0: u32, n: u32) -> Result<Vec<f32>> {
        let off = self.dense_off(block0);
        let mut b = vec![0u8; n as usize * self.head_dim as usize * 2];
        self.layers[layer as usize].dense.read(off, &mut b)?;
        Ok(b
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect())
    }

    /// F3 page-table row build (v1 full host, 2bis.5): the `[out.len()]` i32 row of a single token
    /// -- SWA half (visible sliding-window row ids, time order) + dense half (visible compressed
    /// block ids, logical row order), unused slots -1 (kBadPageIndex, vendored semantics). Returns
    /// the sparse_topk_lens value = **fixed SWA_WINDOW + visible dense count** -- FlashInfer
    /// contract "must include the fixed 128 SWA entries" (`_core.py` hard-checks
    /// min<128 and raises ValueError; the benchmark constructs `compressed_active + swa_topk` always
    /// with a full window): validity of unused SWA slots is expressed by -1 in the page table, **not by truncating
    /// topk_lens** -- passing the visible count for pos<128 makes the kernel's compressed-segment active count (topk_lens-128)
    /// negative / misaligns the page-table consumption width (root cause of the A/B divergence in the six k25af3 runs).
    ///
    /// `dense_sel` is the sequence of visible dense-half block ids (gate closed = block ids of all compressed rows in logical
    /// order; gate open = block ids of rows selected by indexer top-k). The width of `out` is the total page-table width of this
    /// launch surface (`F3Ctx.sparse_topk`, sized by [`dense_half_width`] per model/
    /// ctx, including HCA dense rows); overflow returns Err (also enforced in release).
    pub(super) fn fill_page_row(
        &self,
        seq: u32,
        pos: u32,
        dense_sel: &[u32],
        out: &mut [i32],
    ) -> Result<u32> {
        build_page_row(seq, pos, dense_sel, out)
    }

    /// S4-lite-P2: page row against the enlarged batched-prefill ring.
    pub(super) fn fill_page_row_cap(
        &self,
        seq: u32,
        pos: u32,
        dense_sel: &[u32],
        out: &mut [i32],
        ring_cap: u32,
    ) -> Result<u32> {
        build_page_row_cap(seq, pos, dense_sel, out, ring_cap)
    }

    /// Idempotent emit: returns the physical block id of the seq's logical row `logical`. When `logical == len`
    /// one block is appended (triggered by the first layer consumer of this emit event; later layers hit
    /// the existing block); `logical < len` returns the existing block (repeated consumption across layers); `logical >
    /// len` is a progress mismatch, fail-fast.
    pub(super) fn dense_emit_block(&mut self, seq: u32, logical: u32) -> Result<u32> {
        self.dense_emit_block_hashed(seq, logical, 0, 0)
    }

    /// O4 form: emit with a content hash -- when a same-content block exists for `(hash, group)` it is shared (ref_cnt++),
    /// with no new allocation and no device-byte rewrite. `dense_emit_block` = this function with (0, 0) (F2 exclusive semantics).
    /// `group` = compression ratio; same hash with a different group is not shared (S1 alias guard).
    pub(super) fn dense_emit_block_hashed(
        &mut self,
        seq: u32,
        logical: u32,
        hash: u64,
        group: u32,
    ) -> Result<u32> {
        let t = &mut self.tables[seq as usize];
        if logical < t.len() {
            // O4 guard: judge the origin explicitly instead of the former silent return.
            emit_lookup_ok(t.is_owned(logical), seq, logical, t.len())?;
            return Ok(t.blocks[logical as usize]);
        }
        if logical != t.len() {
            return Err(format!(
                "paged_kv: emit block ahead of table (logical {logical}, len {})",
                t.len()
            )
            .into());
        }
        let id = self
            .alloc
            .alloc_block(hash, group)
            .ok_or("paged_kv: dense pool exhausted")?;
        t.push(id);
        Ok(id)
    }

    /// Two-phase ubatch batch allocation: plan the compressed-block demand of all seqs in the batch at once, commit
    /// together and append to each page table (llama.cpp apply_ubatch semantics). Returns the physical block ids
    /// allocated on demand (per seq, for the caller to write immediately).
    pub(super) fn dense_grow_ubatch(
        &mut self,
        needs: &[(u32, u32)], /* (seq, n_new) */
    ) -> Result<Vec<Vec<u32>>> {
        // find: plan the total at once (insufficient = whole failure, no half allocation).
        let total: u32 = needs.iter().map(|&(_, n)| n).sum();
        let slots = self.alloc.find_slots(total).ok_or_else(|| {
            format!(
                "paged_kv: dense pool exhausted (need {total}, free {})",
                self.alloc.cap() - self.alloc.used()
            )
        })?;
        // apply: commit together.
        self.alloc.apply_slots(&slots)?;
        // Distribute into each seq's page table.
        let mut out = Vec::with_capacity(needs.len());
        let mut k = 0usize;
        for &(seq, n) in needs {
            let ids = slots[k..k + n as usize].to_vec();
            k += n as usize;
            let t = &mut self.tables[seq as usize];
            for &id in &ids {
                t.push(id);
            }
            out.push(ids);
        }
        Ok(out)
    }

    /// Single-seq convenience form (single decode step / non-batch path). Returns contiguous new block ids (source of
    /// bf16_base contiguity for the run form: the LIFO stack pops in increasing order when there is no interleaved reclaim).
    pub(super) fn dense_grow(&mut self, seq: u32, n_new: u32) -> Result<Vec<u32>> {
        let mut v = self.dense_grow_ubatch(&[(seq, n_new)])?;
        Ok(v.remove(0))
    }

    /// O4-PR3: hash-vector batch allocation for the run/prefill path (run goes through
    /// \`dense_grow\` rather than per-row \`dense_emit_block\`). \`needs\` = each seq's **new block identities**
    /// (logical order); per-block dedup, same-identity reuse, hits take no free blocks. Selected by the PR-4 wiring point
    /// when \`IG_PREFIX_KV=1\`; until then reached only by unit tests. Returns each seq's new physical block ids.
    #[allow(dead_code)]
    pub(super) fn dense_grow_ubatch_hashed(
        &mut self,
        needs: &[(u32, Vec<(u64, u32)>)],
    ) -> Result<Vec<Vec<u32>>> {
        let mut flat: Vec<BlockIdentity> = Vec::new();
        for (_, ids) in needs {
            for &(hash, group) in ids {
                flat.push(BlockIdentity { hash, group });
            }
        }
        let phys = self.alloc.alloc_batch_hashed(&flat)?;
        let mut out = Vec::with_capacity(needs.len());
        let mut k = 0usize;
        for &(seq, ref ids) in needs {
            let n = ids.len();
            let chunk = phys[k..k + n].to_vec();
            k += n;
            let t = &mut self.tables[seq as usize];
            for &p in &chunk {
                t.push(p);
            }
            out.push(chunk);
        }
        Ok(out)
    }

    /// Logical compressed row -> physical block id (page-table lookup; used by F3 attention to build page tables).
    pub(super) fn dense_block_of(&self, seq: u32, logical: u32) -> Option<u32> {
        self.tables[seq as usize].block_of(logical)
    }

    /// All dense block ids of the seq (logical row order) -- feeds the dense half of the F3 page table
    /// (all visible when the gate is closed; when open, the caller builds `dense_sel` from the top-k subset).
    pub(super) fn dense_blocks_of(&self, seq: u32) -> &[u32] {
        &self.tables[seq as usize].blocks
    }

    /// Dense row count of the seq (page-table-side mirror of the emit count).
    pub(super) fn dense_len(&self, seq: u32) -> u32 {
        self.tables[seq as usize].len()
    }

    /// Round five (batch page-row lane): content generation of seq's table.
    /// Changes only when the table is cleared or its prefix is overwritten, so
    /// "same (slot, gen) and a prefix at least as long" proves a device mirror
    /// of that prefix still holds the same bytes.
    pub(super) fn dense_gen_of(&self, seq: u32) -> u64 {
        self.tables[seq as usize].gen
    }

    /// seq detach (fresh): clear the page table + return dense blocks to the pool (SWA ranges need no reclaim -- when a static
    /// range is reused, ring overwrite automatically invalidates old data).
    pub(super) fn detach_seq(&mut self, seq: u32) -> Result {
        if kv_trace() {
            eprintln!(
                "kv_trace: detach_seq(slot={seq}) len={}",
                self.tables[seq as usize].len()
            );
        }
        for &id in self.tables[seq as usize].blocks.iter() {
            self.alloc.release(id)?;
        }
        self.tables[seq as usize].clear();
        Ok(())
    }

    /// v1 whole-pool reset (2bis.5: rebuild semantics on every generate -- no per-seq detach).
    /// Equivalent to returning the allocator and page tables to their initial state; device buffers are not cleared (SWA ring overwrite + dense
    /// rows are not read before being rewritten).
    pub(super) fn reset_all(&mut self) {
        if kv_trace() {
            eprintln!("kv_trace: reset_all (used={})", self.alloc.used());
        }
        // O4-PR0 metric output: report the **previous generation's** block hit rate and physical occupancy (reset is called at the start of each generation).
        // Diagnostic only, silent by default; enabled with IG_PREFIX_KV_STATS=1.
        if std::env::var_os("IG_PREFIX_KV_STATS").is_some() {
            let (h, m, shared, phys) = self.alloc.stats();
            let total = h + m;
            let rate = if total == 0 { 0.0 } else { h as f64 / total as f64 };
            eprintln!(
                "kv_blocks: hash_hits={h} hash_misses={m} hit_rate={rate:.4} shared_blocks={shared} phys_in_use={phys} pool_cap={}",
                self.alloc.cap()
            );
        }
        let cap = self.alloc.cap();
        self.alloc = DenseAlloc::new(cap);
        for t in &mut self.tables {
            t.clear();
        }
    }

    /// Allocator state (selftest/monitoring).
    pub(super) fn dense_stats(&self) -> (u32, u32) {
        (self.alloc.used(), self.alloc.cap())
    }

    /// Upload the emit block-id table (bf16_blocks of dsv4_comp_step_run: pool block ids of each emit event
    /// in this run for the B2 run form, logical row order). Rebuilt on demand when capacity is insufficient
    /// (max(128, n)); `DeviceBuf::write` uses the per-thread stream async + drain,
    /// FIFO-ordered on the same stream as the kernels (the following comp_step_run always sees the new table).
    pub(super) fn emit_blocks_upload(&mut self, blocks: &[u32]) -> Result {
        if blocks.is_empty() {
            return Ok(());
        }
        if blocks.len() as u32 > self.emit_blocks_cap {
            self.emit_blocks = DeviceBuf::alloc(blocks.len() * 4)?;
            self.emit_blocks_cap = blocks.len() as u32;
        }
        Ok(self.emit_blocks.write(0, ig_kernels::as_bytes(blocks))?)
    }
}

/* ---- F6 R-2: paged-slot encode/decode for payload round-trips -----------------------------
 *
 * Gap: save_prefix used to persist only State.kcache/vcache/idx_kcache, while the production
 * fmha path's attention reads the process-level PAGED_KV (pk.layers[il].swa + .dense +
 * tables[slot].blocks). This section writes the slot's SWA window, dense page table and dense
 * rows into the payload with a bit-exact reversible byte layout.
 *
 * Byte layout (LE; the outer header already gives n_exec_layer/head_dim, so lengths inside the segment are self-describing):
 *   u32 n_layers
 *   n_layers x { u64 swa_len(= SWA_WINDOW*head_dim*2); swa_len bytes }
 *   u64 n_dense
 *   n_dense x u32          // logical block table contents (length = number of logical rows)
 *   n_layers x { u64 dense_len(= n_dense*head_dim*2); dense_len bytes }
 *                          // dense rows of each layer, concatenated in logical row order
 *
 * The decoder does not trust saved physical block ids: after detach_seq(slot) clears the table it
 * reallocates with dense_emit_block in logical order, then writes the row bytes back into the new blocks. Pure host
 * structures, easy to unit-test under IG_NO_CUDA; device read/write happens only in save_slot/load_slot.
 */

/// Pure-host paged slot representation (encode/decode never touch CUDA; unit tests can cover them).
pub(super) struct PagedSlotData {
    pub n_layers: u32,
    /// SWA window bytes per layer (= SWA_WINDOW * head_dim * 2)
    pub swa: Vec<Vec<u8>>,
    /// Logical dense block table contents (length = number of logical rows; decoding reallocates by this length)
    pub table: Vec<u32>,
    /// dense rows per layer, in logical row order (= table.len() * head_dim * 2)
    pub dense: Vec<Vec<u8>>,
}

impl PagedSlotData {
    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.n_layers.to_le_bytes());
        for s in &self.swa {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s);
        }
        out.extend_from_slice(&(self.table.len() as u64).to_le_bytes());
        for &b in &self.table {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for d in &self.dense {
            out.extend_from_slice(&(d.len() as u64).to_le_bytes());
            out.extend_from_slice(d);
        }
    }

    pub(super) fn decode(inp: &mut &[u8]) -> Result<Self> {
        fn take<'a>(inp: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
            if inp.len() < n {
                return Err("prefix file: truncated paged slot".into());
            }
            let (a, b) = inp.split_at(n);
            *inp = b;
            Ok(a)
        }
        fn u64le(inp: &mut &[u8]) -> Result<u64> {
            Ok(u64::from_le_bytes(take(inp, 8)?.try_into().unwrap()))
        }
        let n_layers = u32::from_le_bytes(take(inp, 4)?.try_into().unwrap());
        let mut swa = Vec::with_capacity(n_layers as usize);
        for _ in 0..n_layers {
            let n = u64le(inp)? as usize;
            swa.push(take(inp, n)?.to_vec());
        }
        let nb = u64le(inp)? as usize;
        if inp.len() < nb.saturating_mul(4) {
            return Err("prefix file: truncated dense table".into());
        }
        let mut table = Vec::with_capacity(nb);
        for _ in 0..nb {
            table.push(u32::from_le_bytes(take(inp, 4)?.try_into().unwrap()));
        }
        let mut dense = Vec::with_capacity(n_layers as usize);
        for _ in 0..n_layers {
            let n = u64le(inp)? as usize;
            dense.push(take(inp, n)?.to_vec());
        }
        Ok(PagedSlotData {
            n_layers,
            swa,
            table,
            dense,
        })
    }
}

impl Dsv4PagedKv {
    /// Byte count of the SWA slot region (SWA_WINDOW rows x head_dim bf16).
    pub(super) fn swa_slot_bytes(&self) -> usize {
        SWA_WINDOW as usize * self.head_dim as usize * 2
    }

    /// Serialize a slot: SWA window + dense page table + dense rows. dense rows are read in logical order;
    /// runs of contiguous physical blocks are merged into one D2H (with LIFO ascending allocation a single sequence = one read per layer).
    pub(super) fn save_slot(&self, slot: u32, out: &mut Vec<u8>) -> Result {
        let row = self.head_dim as usize * 2;
        let swa_bytes = self.swa_slot_bytes();
        let swa_off = slot as usize * swa_bytes;
        let table = &self.tables[slot as usize].blocks;
        let mut data = PagedSlotData {
            n_layers: self.layers.len() as u32,
            swa: Vec::with_capacity(self.layers.len()),
            table: table.clone(),
            dense: Vec::with_capacity(self.layers.len()),
        };
        for l in &self.layers {
            let mut buf = vec![0u8; swa_bytes];
            l.swa.read(swa_off, &mut buf)?;
            data.swa.push(buf);
        }
        for l in &self.layers {
            let mut buf = vec![0u8; table.len() * row];
            let mut i = 0usize;
            while i < table.len() {
                let start = table[i];
                let mut j = i + 1;
                while j < table.len() && table[j] == table[j - 1] + 1 {
                    j += 1;
                }
                l.dense
                    .read(self.dense_off(start), &mut buf[i * row..j * row])?;
                i = j;
            }
            data.dense.push(buf);
        }
        data.encode(out);
        Ok(())
    }

    /// Rebuild a slot from a saved segment: first detach_seq to clear the old table, then dense_emit_block in logical order
    /// to reallocate physical blocks (independent of old block ids), and finally write the row bytes back into the new blocks.
    pub(super) fn load_slot(&mut self, slot: u32, inp: &mut &[u8]) -> Result {
        let row = self.head_dim as usize * 2;
        let swa_bytes = self.swa_slot_bytes();
        let swa_off = slot as usize * swa_bytes;
        let data = PagedSlotData::decode(inp)?;
        if data.n_layers as usize != self.layers.len() {
            return Err("prefix file: paged layer count mismatch".into());
        }
        if data.swa.len() != self.layers.len()
            || data.dense.len() != self.layers.len()
            || data.swa.iter().any(|s| s.len() != swa_bytes)
        {
            return Err("prefix file: paged slot geometry mismatch".into());
        }
        let nb = data.table.len();
        if data.dense.iter().any(|d| d.len() != nb * row) {
            return Err("prefix file: paged dense row size mismatch".into());
        }
        for (il, s) in data.swa.iter().enumerate() {
            self.layers[il].swa.write(swa_off, s)?;
        }
        self.detach_seq(slot)?;
        let mut new_blocks = Vec::with_capacity(nb);
        for logical in 0..nb as u32 {
            new_blocks.push(self.dense_emit_block(slot, logical)?);
        }
        for (il, d) in data.dense.iter().enumerate() {
            let mut i = 0usize;
            while i < nb {
                let start = new_blocks[i];
                let mut j = i + 1;
                while j < nb && new_blocks[j] == new_blocks[j - 1] + 1 {
                    j += 1;
                }
                let off = self.dense_off(start);
                self.layers[il].dense.write(off, &d[i * row..j * row])?;
                i = j;
            }
        }
        Ok(())
    }
}

/// Save the slot segment of the process-level PAGED_KV (writes the present flag first: an empty segment when the pool is absent).
pub(super) fn paged_save_slot(slot: u32, out: &mut Vec<u8>) -> Result {
    let g = paged_kv_lock()?;
    match g.as_ref() {
        Some(pk) => {
            out.push(1);
            pk.save_slot(slot, out)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

/// Read back the slot segment written by paged_save_slot; present=0 is skipped directly.
pub(super) fn paged_load_slot(slot: u32, inp: &mut &[u8]) -> Result {
    let present = *inp.first().ok_or("prefix file: truncated paged section")?;
    *inp = &inp[1..];
    if present == 0 {
        return Ok(());
    }
    let mut g = paged_kv_lock()?;
    g.as_mut()
        .ok_or("prefix file: paged pool not mounted on load")?
        .load_slot(slot, inp)
}

/* ---- K2-5a F3: static mount (dec_stage precedent: process-level Mutex + lazy allocation/
 * rebuild on geometry change). The engine forward pass is single-threaded; the lock only guards against future reentry. ---- */

/// Dual-pool paged KV ((13) R2a-2 step 6, 2026-09-19: storage moved from a static in this file to
/// `super::owner_ctx::OwnerStores.paged_kv`, per-owner, **keeping the same `Mutex<Option<..>>`**
/// shape). On a geometry mismatch (layers/head_dim/top-k/capacity) it is fully rebuilt (`paged_kv_ensure`) --
/// rebuild = v1 whole-pool reset semantics (every generate).
///
/// Lock-order/reentry evidence (before the migration): this file takes the lock at 6 sites -- `paged_kv_ensure`(1372)/
/// `paged_kv_lock`(1404)/`paged_kv_reset`(1414)/`paged_save_slot`(1076)/
/// `paged_load_slot`(1096)/`share_boundary_state`(1230); 4 call sites on the `dsv4.rs` side
/// (`1966` short scope / `2579` long borrow `pkd` / `5357` inside a loop / `6623` long borrow `pkd`).
/// **No reverse lock order exists**: wherever it co-occurs with `COMP5B` it is always PAGED_KV -> COMP5B
/// (`eval_dsv4_layer` 2579->2623, `forward_dsv4_batch_impl` 6623->7029,
/// `comp5b_prepare_serial` 1966->1974, inside the `dspark_rollback` loop 5355->5357;
/// 5331 in `dspark_rollback` is an **already-closed independent block**, not nested with 5357).
/// **No second** `paged_kv_lock`/`paged_kv_ensure` within the live range of `pkd`;
/// `dsv4.rs:6639-6651` calling `alloc_kv_slot(owner_stores().kv_slot_used())` while `pk` is live
/// borrows a **different field** (rule 1).

/// BF16x4 FMHA runner ((13) R2a-2 step 7, 2026-09-19: storage moved from a static in this file to
/// `super::owner_ctx::OwnerStores.fmha`, per-owner, **keeping the same `Mutex<Option<..>>`**).
/// The cubin is loaded once and `FmhaRunner::new` caches internally by dtype; if construction fails or
/// the `is_supported` probe does not pass -> legacy is forced (same as `IG_ATTN_LEGACY` false).
///
/// Reentry evidence (before the migration): the whole repo has **only 1 lock site** -- `fmha_runner`(1137). Call sites come in two kinds:
/// **probing** (`dsv4.rs:1887/1908/2571/6583`: `match fmha_runner() { Ok(r) =>
/// r.as_ref().is_some(), .. }`, the guard is a `match` temporary, released at the end of the expression) and
/// **long holding** (`runner = Some(..)` at `2578`/`6622`, used by `eval_dsv4_layer` and
/// `forward_dsv4_batch_impl` respectively). Within one function the probe is strictly **before** the hold (2571->2578,
/// 6583->6622), and **`fmha_runner()` is never called after the hold** (later code uses only the held `runner`)
/// => **no same-thread reentry**. `fmha_runner` touches no other pool => no lock-order cycle.

/// IG_ATTN_LEGACY=1 -> the old attention path (dual-write fallback, A/B lanes
/// on the same leg).
#[inline]
pub(super) fn attn_legacy() -> bool {
    let _ = decode_det_armed();
    std::env::var_os("IG_ATTN_LEGACY").is_some()
}

/// Stage-2 W5 (default off): `IG_DEC_DET=1` asks for the bit-reproducible decode
/// lane. The vendored trtllm-gen FMHA attention is run-to-run nondeterministic
/// (across runs; probes ruled out PDL, scratch and paged-pool zeroing, expert tiers,
/// async H2D and grouped MoE as causes), and the only
/// evidence-backed deterministic attention is the legacy path armed by
/// `IG_ATTN_LEGACY`. This switch therefore REUSES that path instead of adding
/// numeric code: it arms `IG_ATTN_LEGACY` (unless the caller set it) and forces
/// the whole-step EP graph off, because the deterministic lane is only verified
/// eager. The ig-ep-cli entry point refuses an explicit `IG_EP_CUDA_GRAPH=1`
/// fail-loud before any model work; this helper is the engine-side guarantee for
/// every other binary. Default off: without the env var this costs one cached
/// read and nothing else.
///
/// `pub` so the lane drivers can arm it before the first env snapshot.
pub fn decode_det_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("IG_DEC_DET").ok();
        let on = raw
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty() && s != "0");
        if !on {
            return false;
        }
        if std::env::var_os("IG_ATTN_LEGACY").is_none() {
            std::env::set_var("IG_ATTN_LEGACY", "1");
        }
        if std::env::var("IG_EP_CUDA_GRAPH").ok().as_deref() == Some("1") {
            eprintln!(
                "ds: IG_DEC_DET=1 overrides an explicit IG_EP_CUDA_GRAPH=1 (the deterministic decode lane is verified with the whole-step graph off)"
            );
        }
        std::env::set_var("IG_EP_CUDA_GRAPH", "0");
        eprintln!(
            "ds: IG_DEC_DET=1 armed: deterministic decode lane = legacy attention, EP whole-step graph off"
        );
        true
    })
}

/// Get the FMHA runner (lazily created on first use; failure -> None = legacy forced).
pub(super) fn fmha_runner(
) -> std::result::Result<std::sync::MutexGuard<'static, Option<ig_kernels::FmhaRunner>>, String> {
    let mut g = super::owner_ctx::owner_stores()
        .fmha
        .lock()
        .map_err(|_| "FMHA poisoned".to_string())?;
    if g.is_none() {
        *g = ig_kernels::FmhaRunner::new(
            ig_kernels::fmha_dtype::BF16,
            ig_kernels::fmha_dtype::BF16,
            ig_kernels::fmha_dtype::BF16,
            ig_kernels::fmha_dtype::BF16,
        )
        .ok();
    }
    Ok(g)
}

/// K2-5a F3 debugging: with `IG_KV_TRACE=1`, print pool lifecycle events and the per-step E1/E2
/// state (pos0/n_comp/dense_len) -- locates pool-rebuild / page-table misalignment issues in one run on real hardware.
/// O4-PR1: chained block content hash (FNV-1a 64 + avalanche). Algorithm ported equivalently from
/// `crates/inferground-kv/src/block_stripe.rs::content_hash` (kept per-model; crates untouched).
/// `prev` = previous block's hash (0 for the first block); `group` is mixed in => the same tokens with different compression ratios get different identities.
/// Deterministic, reproducible across runs (no random seed); chained => a hit on block b implies its whole prefix hits.
/// Used only by unit tests before the PR-2/PR-4 wiring, hence allow(dead_code).
#[allow(dead_code)]
pub(super) fn block_content_hash(prev: u64, tokens: &[u32], group: u32) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a 64 offset basis
    h ^= prev;
    h = h.wrapping_mul(0x0000_0100_0000_01B3);
    h ^= group as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01B3);
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// O4-PR1: only **full blocks** have an identity (partial tail blocks return 0 and are never shared) --
/// aligned with vLLM "hash only full blocks" (`kv_cache_utils.py`).
#[allow(dead_code)]
fn block_hash_if_full(prev: u64, tokens: &[u32], group: u32, is_full: bool) -> u64 {
    if is_full {
        block_content_hash(prev, tokens, group)
    } else {
        0
    }
}

/// O4-PR2: reusable prefix length. Aligned with vLLM "reuse only **complete blocks**":
/// `L_reuse = floor(common_tokens / max_ratio) * max_ratio` (`max_ratio` = maximum compression ratio over the
/// KV groups, CSA=4 / HCA=128). ratio==0 defensively returns 0.
#[allow(dead_code)]
pub(super) fn reuse_prefix_len(common_tokens: u32, max_ratio: u32) -> u32 {
    if max_ratio == 0 {
        0
    } else {
        (common_tokens / max_ratio) * max_ratio
    }
}

/// O4-PR2: reusable **block count** of a group = `L_reuse / ratio` (that group's block granularity).
#[allow(dead_code)]
pub(super) fn reuse_blocks_for_group(reuse_len: u32, ratio: u32) -> u32 {
    if ratio == 0 {
        0
    } else {
        reuse_len / ratio
    }
}

/// O4-PR2b: donor->recipient **block-id-level** prefix copy (device bytes are not copied).
/// The recipient must have an empty table (reuse semantics: the whole prefix comes from the donor); `n` must not exceed the donor's block count.
#[allow(dead_code)]
fn share_prefix_blocks(dst: &mut Vec<u32>, src: &[u32], n: u32) -> Result<()> {
    if n as usize > src.len() {
        return Err(format!("paged_kv: donor has {} blocks < {n}", src.len()).into());
    }
    if !dst.is_empty() {
        return Err("paged_kv: share prefix into non-empty recipient".into());
    }
    dst.extend_from_slice(&src[..n as usize]);
    Ok(())
}

/// O4-PR3(2b): COMP5B per-seq pool slot bytes = page*state_dim*4
/// (page=coff*ratio, state_dim=coff*head_dim). Pure host, unit-testable.
#[allow(dead_code)]
fn comp5b_slot_bytes(ratio: u32, head_dim: u32) -> usize {
    let coff = comp5b_coff(ratio);
    (coff * ratio) as usize * (coff * head_dim) as usize * 4
}

/// O4-PR3(2b): slot -> pool segment byte offset. Pure host, unit-testable.
#[allow(dead_code)]
fn comp5b_slot_off(slot: u32, slot_bytes: usize) -> usize {
    slot as usize * slot_bytes
}

/// O4-PR3: on a hit, write the donor's **complete boundary state** (SWA window + COMP5B pool segment) to the
/// recipient. SWA lives in `PAGED_KV` and COMP5B in a separate static, so the lock is taken twice;
/// the caller must already have ensured `L_reuse >= SWA_WINDOW` (`check_reuse_window`) and that the path allows it
/// (`check_reuse_path`). Returns an error as soon as any step fails (no rollback; the caller treats it as a failure).
#[allow(dead_code)]
pub(super) fn share_boundary_state(donor: u32, recipient: u32) -> Result {
    {
        let mut g = paged_kv_lock()?;
        let p = g
            .as_mut()
            .ok_or_else(|| "paged_kv: pool not mounted".to_string())?;
        p.dense_share_swa_window(donor, recipient)?;
    }
    let mut g = super::owner_ctx::owner_stores()
        .comp5b
        .lock()
        .map_err(|_| "comp5b: poisoned".to_string())?;
    if let Some(c) = g.as_mut() {
        c.share_slot(donor, recipient)?;
    }
    Ok(())
}

/// O4-PR3 guard: block reuse requires a **full window**. `max_ratio=128` => `L_reuse` is always a multiple of 128
/// => whenever there is reuse, `L_reuse >= SWA_WINDOW`, and the SWA row segment is the whole ring, contiguous without wraparound.
/// Violations are rejected (otherwise a partial window would be copied with wraparound, which is semantically wrong).
#[allow(dead_code)]
pub(super) fn check_reuse_window(l_reuse: u32) -> Result<()> {
    if l_reuse != 0 && l_reuse < SWA_WINDOW {
        return Err(
            format!("paged_kv: reuse length {l_reuse} < SWA_WINDOW {SWA_WINDOW} (partial window)")
                .into(),
        );
    }
    Ok(())
}

/// O4-PR3 guard: block reuse is allowed only on the **batched FMHA path** -- that path's `dense_sel` comes from
/// the dense block table and does not read `State.idx_kcache`; the `eval_layer` path (lib.rs:7569 ->
/// 8127/8206/8227) **does** read the indexer K cache, and a reuse hit would make the two inconsistent => fail-fast.
#[allow(dead_code)]
pub(super) fn check_reuse_path(is_eval_layer: bool) -> Result<()> {
    if is_eval_layer {
        return Err(
            "paged_kv: prefix reuse disabled on eval_layer path (idx_kcache not shared)"
                .into(),
        );
    }
    Ok(())
}

/// O4-PR4 **rule**: the SWA ring is a **per-seq scratch ring** -- its contents
/// are always the latest `SWA_WINDOW` rows at the **donor's current length** (write formula
/// `paged_kv_store_bf16_kernel`: `row = seq*n_swa + pos%n_swa`,
/// `dsv4_kernels.inc:2001`; host `swa_row` @:404; reads go through the SWA half of `build_page_row`
/// @:472-490). The recipient needs the latest window at the **prefix end `l_reuse`**;
/// => the two agree **if and only if** `donor_len == l_reuse`.
///
/// "Holding the same dense blocks" is **not a sufficient donor criterion**: same blocks != ring stopped at the same position.
/// Once the donor continues decoding (the normal serving case), the ring already holds new tokens, and copying is a **silent error**.
#[allow(dead_code)]
pub(super) fn swa_ring_shareable(donor_len: u32, l_reuse: u32) -> bool {
    l_reuse > 0 && donor_len == l_reuse
}

/// O4-PR4 route (iii'): **reusable dense prefix length**.
///
/// The tail is **recomputed by the recipient itself** to rebuild its own SWA ring and compressor ring; it does not depend on any
/// donor scratch (the donor ring is overwritten by its own decode; see `swa_ring_shareable`).
///
/// The margin must be >= `SWA_WINDOW + max_ratio` (not `SWA_WINDOW`): besides the SWA window,
/// the **coff==2 (ratio-4) compressor** also needs warm-up from **one previous compression window** -- it depends on the previous window's
/// **raw (uncompressed)** projections (the r==4 branch of `CompLane::pool` reads lane0 of rows0..r,
/// and `step` shifts this window's rows into the previous-window rows after the boundary). On a cold start that dependency is
/// wiped out entirely by `exp(NEG_INF - max) = 0`, so before the row we actually need
/// (covering `[l_reuse-128, l_reuse-128+ratio)`) there must **already be** one complete compression window.
///
/// The start must also fall on **every ratio's window boundary** => align to a multiple of `max_ratio`:
/// `dur = floor((l_reuse - (SWA_WINDOW + max_ratio)) / max_ratio) * max_ratio`.
/// The result is always a multiple of `max_ratio`; `max_ratio == 0` or insufficient margin => 0 (fall back to full recompute).
#[allow(dead_code)]
pub(super) fn dense_reuse_len_for_ring_scratch(l_reuse: u32, max_ratio: u32) -> u32 {
    if max_ratio == 0 {
        return 0;
    }
    let margin = SWA_WINDOW.saturating_add(max_ratio);
    l_reuse.saturating_sub(margin) / max_ratio * max_ratio
}

/// O4-PR4: derive the **set of groups taking part in compression** from per-layer compression ratios (drop 0, dedup, ascending).
/// Used for the `ratios` argument of `probe_cached_prefix_tokens` -- do not hard-code {4,128}.
#[allow(dead_code)]
pub(super) fn distinct_compress_ratios(ratios: &[u32]) -> Vec<u32> {
    let mut v: Vec<u32> = ratios.iter().copied().filter(|&r| r > 0).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// O4-PR1: master switch for O4 block reuse (off by default => hash always 0 => bit-identical to the current path).
/// Only an explicit `IG_PREFIX_KV=1` enables it; any other value (notably `0`)
/// keeps the legacy path, which is negative example ④ of the wiring ticket.
#[allow(dead_code)]
pub(super) fn prefix_kv_on() -> bool {
    prefix_kv_enabled(std::env::var("IG_PREFIX_KV").ok().as_deref())
}

/// Pure predicate so it can be unit-tested without mutating process-global env
/// (parallel tests must not race on `set_var`).
fn prefix_kv_enabled(v: Option<&str>) -> bool {
    v == Some("1")
}

pub(super) fn kv_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_KV_TRACE").ok().as_deref() == Some("1"))
}

/// O2 f2c-6: device geometry generation counter -- +1 whenever any of the three big pools (PAGED_KV/COMP5B/F3_BATCH) is
/// rebuilt. CUDA Graphs bake device addresses inside the pools into the exec; after a rebuild (grow-only
/// reallocation as conc grows, shape changes, multiple model instances clobbering each other) all old graphs are invalid. The dsv4 layer-loop graph dispatch
/// compares generations and, on a mismatch, clears the graph cache and recaptures -- the generation gate exactly covers the "graph cache lifetime < pool address
/// lifetime" contract, with zero change to pool semantics.
///
/// (13) R2a-2 step 2 (2026-09-19): storage moved from a static in this file to
/// `super::owner_ctx::OwnerStores.geo_epoch` (per-owner). This function is kept as a **forwarder**
/// so the 3 bump call sites and 1 read site need **zero changes**; switching to a per-owner handle only changes
/// `owner_stores()`, not the call sites.

/// O2 f2c-6: read the current geometry generation (Relaxed: ensure->dispatch is ordered within the single forward thread,
/// and across threads the pool Mutex serializes, so there is no data-race window).
pub(super) fn geo_epoch() -> u64 {
    super::owner_ctx::geo_epoch()
}

/// O2 f2c-6: called inside the pool-rebuild branch (see the `if rebuild` of paged_kv_ensure/comp5b_ensure/
/// f3_batch_ensure).
fn geo_epoch_bump() {
    super::owner_ctx::geo_epoch_bump();
}

/// Lock [`PAGED_KV`] and rebuild by geometry: if any of `n_layers`/`head_dim`/`n_idx_topk`/slot
/// count/capacity is not satisfied, the whole pool is rebuilt (rebuild = initial state, v1 generate semantics; slot count/
/// capacity only grow -- rebuild only when insufficient, avoiding per-step thrash in a conc sweep). Returns the
/// guard (the caller holds the guard and uses `Dsv4PagedKv` directly).
///
/// Root cause of the first k25af4 run (20260912-092041): cap_dense was originally not part of the check -- ig-bench
/// warmup built the global pool first with a small State of warm_ctx=512 (cap=130), and when the real run used ctx=4096
/// the geometry was identical so nothing was rebuilt -> pool capacity stayed at 130, and the c1 prefill of 512 blocks blew up
/// `dense pool exhausted (need 4, free 2)` (same signature in BENCH/FULL).
pub(super) fn paged_kv_ensure(
    n_layers: u32,
    head_dim: u32,
    n_idx_topk: u32,
    n_slots: u32,
    cap_dense: u32,
) -> Result<std::sync::MutexGuard<'static, Option<Dsv4PagedKv>>> {
    let mut g = super::owner_ctx::owner_stores()
        .paged_kv
        .lock()
        .map_err(|_| format!("PAGED_KV poisoned"))?;
    let rebuild = match g.as_ref() {
        None => true,
        Some(p) => {
            p.n_layers() != n_layers
                || p.head_dim != head_dim
                || p.n_idx_topk != n_idx_topk
                || p.n_slots() < n_slots
                || p.alloc.cap() < cap_dense
        }
    };
    if rebuild {
        // O2 f2c-6: reallocation generation +1 (invalidation gate for addresses baked into the graph cache).
        geo_epoch_bump();
        if kv_trace() {
            let old = g
                .as_ref()
                .map(|p| format!("old(layers={},hd={},topk={},slots={})", p.n_layers(), p.head_dim, p.n_idx_topk, p.n_slots()))
                .unwrap_or_else(|| "old(none)".into());
            eprintln!(
                "kv_trace: pool REBUILD {old} -> new(layers={n_layers},hd={head_dim},topk={n_idx_topk},slots={n_slots},cap={cap_dense})"
            );
        }
        *g = Some(Dsv4PagedKv::new(n_layers, head_dim, n_idx_topk, n_slots, cap_dense)?);
    }
    Ok(g)
}

/// Lock [`PAGED_KV`] and get the existing pool (no rebuild). Not mounted (None) fails fast -- mount
/// order contract: `Dsv4Rt::new` ensures first; forward only consumes.
pub(super) fn paged_kv_lock(
) -> Result<std::sync::MutexGuard<'static, Option<Dsv4PagedKv>>> {
    let g = super::owner_ctx::owner_stores()
        .paged_kv
        .lock()
        .map_err(|_| format!("PAGED_KV poisoned"))?;
    if g.is_none() {
        return Err("paged_kv: pool not mounted (Dsv4Rt::new must ensure first)".into());
    }
    Ok(g)
}

/// Whole-pool reset on every generate (pos0==0) (v1 semantics, no per-seq detach). Idempotent (no-op)
/// when the pool has not been constructed.
pub(super) fn paged_kv_reset() -> Result {
    let mut g = super::owner_ctx::owner_stores()
        .paged_kv
        .lock()
        .map_err(|_| format!("PAGED_KV poisoned"))?;
    if let Some(p) = g.as_mut() {
        p.reset_all();
    }
    Ok(())
}

/* ---- K2-5a F3: FMHA launch surface (v1 simplification: host page-table build + pinned h2d_async) ---- */

/// Device buffers + pinned staging of the FMHA launch surface (shared by E1/E2; held by `Dsv4Rt`).
/// Buffer shapes are fixed at `batch_max x geometry` and overwritten/reused across calls (FIFO-ordered on the same stream).
pub(super) struct F3Ctx {
    /// bf16 Q row staging `[batch_max][n_head*head_dim]` (pack target for f32 source rows)
    pub q_bf16: DeviceBuf,
    /// bf16 O row staging (fmha output, resident before unpacking into f32 heads)
    pub o_bf16: DeviceBuf,
    /// Page-table device buffer `[batch_max][sparse_topk]` i32 (single shared table; the non-graph path
    /// overwrites/reuses it serially across layers + with a tail sync barrier)
    pub page: DeviceBuf,
    /// `[batch_max]` i32 (shared by seq_lens_kv and sparse_topk_lens -- visible count per row)
    pub lens: DeviceBuf,
    /// `[batch_max+1]` i32
    pub cumq: DeviceBuf,
    /// `[batch_max+1]` i32 (sparse: heads_kv=1 -> prefix sum of per-row visible counts)
    pub cumkv: DeviceBuf,
    /// pinned staging (h2d_async source for the page-table K half + lens + cumq + cumkv)
    pub pin: DeviceBuf,
    /// O2 f2b-2: persistent per-layer page-table rows `[n_layers][batch_max][sparse_topk]`
    /// i32 -- pre-write target outside the graph (vLLM persistent block table + TRT-LLM fixed-width index
    /// buffer pattern); FMHA inside the graph reads the layer offset directly (`page_rows_layer_off`).
    /// Not used by the non-graph path (layers overwrite through `page`).
    pub page_rows: DeviceBuf,
    /// O2 f2b-2: persistent per-layer `sparse_topk_lens` `[n_layers][batch_max]` i32
    /// (same lifetime as `page_rows`; read directly by layer offset inside the graph).
    pub lens_rows: DeviceBuf,
    /// Layer dimension of the persistent per-layer buffers (graph-mode launch geometry check).
    pub n_layers: u32,
    /// multiCtasKv partial-reduction scratch (consumed by the kernel after the GmemReduction upgrade;
    /// layout in fmhaReduction.cu: [B, headCtas, ctasQ, ctasKv,
    /// tileQ, headDim] partialO + float2 stats——sparse MLA decode
    /// headCtas=2/tileQ=128/headDimPerCta=256, ctasKv padded to 8)
    pub mc_scratch: DeviceBuf,
    /// multiCtasKv counter (the kernel self-resets -- precedent: the two dense selftest runs share a single
    /// memset; zeroing once at construction is enough)
    pub mc_counter: DeviceBuf,
    pub batch_max: u32,
    pub sparse_topk: u32,
    /// Launch geometry (used by the ensure rebuild check; fixed per model)
    pub n_head: u32,
    pub head_dim: u32,
    /// pin layout offsets (stage_off of h2d_async)
    pub lens_off: usize,
    pub cumq_off: usize,
    pub cumkv_off: usize,
    /// SO-5 T2a (default off, `IG_HEAD_COMPACT=1`): whole-block page-table
    /// staging (host rows/lens + one pinned arena). `None` while the switch is
    /// off, so the shipped per-layer path keeps its footprint byte for byte.
    pub compact: Option<PageRowsCompact>,
    /// Round five (default off, `IG_PREFILL_PAGEROW_DEV` batch lane): per-row
    /// visible dense prefix length (u32) and per-row position (u32), the only
    /// per-call geometry the device page-table writer needs that is not already
    /// in `lens`/`cumkv`. Both are `batch_max` wide and allocated with the rest
    /// of the launch face, so arming the lane allocates nothing per call.
    pub batch_cnt: DeviceBuf,
    pub batch_pos: DeviceBuf,
    /// Device-resident mirror of the seq's dense block table (the page table's
    /// dense half reads it directly). `None` until the lane first runs, so the
    /// default footprint is unchanged. OWNERSHIP: one per F3Ctx (i.e. per
    /// runtime / per owner store), lifetime == the FMHA launch face it serves;
    /// REFRESH: written only when the (slot, generation, length) signature
    /// below says the mirror no longer provably holds a prefix at least as long
    /// as this call needs -- the table is append-only while a generation holds,
    /// so a longer prefix subsumes every shorter one and a layer with a smaller
    /// prefix copies nothing. A clear() of the slot's table bumps the
    /// generation, which is what makes a recycled slot safe.
    pub prefix_tab: Option<DeviceBuf>,
    /// Rows the mirror provably holds, and the (slot, gen) they belong to.
    pub prefix_tab_rows: u32,
    pub prefix_tab_slot: u32,
    pub prefix_tab_gen: u64,
    /// pinned-stage offsets of `batch_cnt`/`batch_pos` for the non-deferred
    /// (shipped) upload trail; unused by the deferred arena path.
    pub cnt_off: usize,
    pub pos_off: usize,
    /// Stage-2 round-2 A1 (`IG_BATCH_UPLOAD_BATCH`, default off): content
    /// signature of the meta the four buffers above provably hold, `0` =
    /// nothing provable (every other writer of them invalidates). The prefill
    /// page table depends only on (sequence slots, positions, visible dense
    /// selections, geometry) -- never on `il` -- so a chunk's 43 layers describe
    /// at most one table per distinct compress ratio and the re-uploads can be
    /// skipped once the bytes are resident.
    pub meta_sig: u64,
    /// Row count that signature was uploaded for (`meta_elide` also compares it).
    pub meta_b: usize,
}

/// SO-5 T2a: whole-block FMHA page-table staging. The per-layer prewrite
/// touches four device buffers (`page_rows`, `lens_rows`, `cumq`, `cumkv`)
/// with one copy per layer -- 172 tiny `cudaMemcpyAsync` calls plus 43
/// `cudaStreamSynchronize` calls per step, because the single pinned stage is
/// rewritten by the next layer before the copy can retire. With the whole
/// block contiguous (the batch graph lane always has `n_seq == batch_max`) the
/// same bytes can be built layer by layer into one host arena and uploaded
/// with FOUR stream-ordered copies followed by ONE drain. The device layout
/// and every consumed byte are identical: layer `il`'s row lands at
/// `il*batch_max*sparse_topk`, exactly the offset the recorded FMHA nodes
/// read.
pub(super) struct PageRowsCompact {
    /// `[n_layers][batch_max][sparse_topk]` i32, the source of `page_rows`.
    rows: Vec<i32>,
    /// `[n_layers][batch_max]` i32, the source of `lens_rows`.
    lens: Vec<i32>,
    /// `[batch_max+1]` i32 (step-level, rewritten by every layer).
    cumq: Vec<i32>,
    /// `[batch_max+1]` i32 (step-level visible lengths).
    cumkv: Vec<i32>,
    /// One pinned arena holding rows | lens | cumq | cumkv, so the four
    /// copies read disjoint regions and no per-layer drain is needed.
    pin: DeviceBuf,
    rows_off: usize,
    lens_off: usize,
    cumq_off: usize,
    cumkv_off: usize,
    /// Run positions of the step the arena is currently being built for.
    poss: Vec<u32>,
    cur_b: usize,
    /// The run positions the host arena currently describes, and whether it
    /// has been built (`false` = free for the next build).
    built_poss: Vec<u32>,
    built: bool,
}

impl PageRowsCompact {
    fn new(batch_max: u32, sparse_topk: u32, n_layers: u32) -> Result<PageRowsCompact> {
        let bm = batch_max as usize;
        let topk = sparse_topk as usize;
        let nl = n_layers as usize;
        let rows_off = 0usize;
        let lens_off = rows_off + nl * bm * topk * 4;
        let cumq_off = lens_off + nl * bm * 4;
        let cumkv_off = cumq_off + (bm + 1) * 4;
        let pin_bytes = cumkv_off + (bm + 1) * 4;
        Ok(PageRowsCompact {
            rows: vec![0i32; nl * bm * topk],
            lens: vec![0i32; nl * bm],
            cumq: vec![0i32; bm + 1],
            cumkv: vec![0i32; bm + 1],
            pin: DeviceBuf::alloc_pinned(pin_bytes)?,
            rows_off,
            lens_off,
            cumq_off,
            cumkv_off,
            poss: vec![0u32; bm],
            cur_b: 0,
            built_poss: vec![0u32; bm],
            built: false,
        })
    }
}

/// SO-5 T2a: pure core of the whole-block page-row fill. Layer `il`'s run `i`
/// row lands at `(il*batch_max + i)*topk`; the closure supplies the visible
/// dense selection and the row builder, exactly the legacy per-layer inputs.
/// The compact path and the byte-match host test share this function, so the
/// layout can never drift between the upload image and the shipped per-layer
/// buffers.
pub(super) fn page_rows_fill_layer<F>(
    rows: &mut [i32],
    lens: &mut [i32],
    il: usize,
    bm: usize,
    topk: usize,
    b: usize,
    mut fill: F,
) -> Result<()>
where
    F: FnMut(usize, &mut [i32]) -> Result<u32>,
{
    for i in 0..b {
        let off = (il * bm + i) * topk;
        let n_vis = fill(i, &mut rows[off..off + topk])?;
        lens[il * bm + i] = n_vis as i32;
    }
    Ok(())
}

impl F3Ctx {
    /// SO-5 T2a: fill one layer of the whole-block page-table arena from the
    /// run's dense rows. `fill` receives the row slot of run `i` (length
    /// `sparse_topk`) and returns the visible length; the closure keeps the
    /// dense-pool borrow and the `bound_dense_sel` truncation at the call
    /// site, exactly the legacy `fmha_prewrite_batch` inputs. No allocation:
    /// the row lands directly in the persistent host arena.
    pub(super) fn compact_fill_layer<F>(&mut self, il: usize, b: usize, fill: F) -> Result<()>
    where
        F: FnMut(usize, &mut [i32]) -> Result<u32>,
    {
        let bm = self.batch_max as usize;
        let topk = self.sparse_topk as usize;
        if b > bm || il >= self.n_layers as usize {
            return Err(format!(
                "compact page rows: layer {il} / rows {b} outside geometry (layers={}, batch_max={bm})",
                self.n_layers
            )
            .into());
        }
        let c = self
            .compact
            .as_mut()
            .ok_or("compact page rows: staging absent")?;
        page_rows_fill_layer(&mut c.rows, &mut c.lens, il, bm, topk, b, fill)
    }

    /// SO-5 T2a: record the run positions of the step being built (the same
    /// ordered runs the closure of [`Self::compact_fill_layer`] walks).
    pub(super) fn compact_set_runs<F>(&mut self, b: usize, pos: F) -> Result<()>
    where
        F: Fn(usize) -> u32,
    {
        let c = self
            .compact
            .as_mut()
            .ok_or("compact page rows: staging absent")?;
        if b >= c.cumq.len() {
            return Err(format!(
                "compact page rows: rows {b} outside cumq capacity {}",
                c.cumq.len()
            )
            .into());
        }
        for i in 0..b {
            c.poss[i] = pos(i);
        }
        c.cur_b = b;
        Ok(())
    }

    /// SO-5 T2a: build the step-level `cumq`/`cumkv` prefixes (identical to
    /// the per-layer values the legacy path rewrites 43 times) and mark the
    /// host arena as built. No device call: the caller decides whether this is
    /// the step's upload (T2a) or the next step's prefetch (T2b).
    pub(super) fn compact_finish(&mut self) -> Result<()> {
        let c = self
            .compact
            .as_mut()
            .ok_or("compact page rows: staging absent")?;
        let b = c.cur_b;
        if b == 0 || b >= c.cumq.len() {
            return Err(format!("compact page rows: bad row count {b}").into());
        }
        c.cumq[0] = 0;
        for i in 0..b {
            c.cumq[i + 1] = c.cumq[i] + 1;
            c.cumkv[i] = c.poss[i] as i32 + 1;
        }
        c.built_poss[..b].copy_from_slice(&c.poss[..b]);
        c.built_poss[b..].fill(0);
        c.built = true;
        Ok(())
    }

    /// SO-5 T2b: whether the host arena already describes the current run
    /// positions (a prefetch hit). The caller still owns the upload decision.
    pub(super) fn compact_ready_current(&self) -> bool {
        match self.compact.as_ref() {
            Some(c) => c.built && c.cur_b > 0 && c.built_poss[..c.cur_b] == c.poss[..c.cur_b],
            None => false,
        }
    }

    /// SO-5 T2a: upload the whole-block arena with stream-ordered copies + ONE
    /// drain. `b == batch_max` (the graph lane's steady shape) takes FOUR
    /// contiguous copies because layer `il`'s rows already sit at the final
    /// `il*batch_max*sparse_topk` offset. `b < batch_max` (a smaller live set)
    /// keeps the same device layout by copying each layer's `b*topk` rows at
    /// its segment offset -- still no per-layer drain and no allocation.
    /// `b > batch_max` is a geometry violation and refuses loudly.
    pub(super) fn compact_upload(&mut self, b: usize) -> Result<()> {
        let bm = self.batch_max as usize;
        let topk = self.sparse_topk as usize;
        let nl = self.n_layers as usize;
        if b == 0 || b > bm {
            return Err(format!("compact page rows: rows {b} outside batch_max {bm}").into());
        }
        // Stage-2 round-2 A1: writes the shared cumq/cumkv, so the batch
        // elision's resident proof is void.
        self.meta_sig = 0;
        self.meta_b = 0;
        {
            let c = self
                .compact
                .as_mut()
                .ok_or("compact page rows: staging absent")?;
            if !c.built {
                return Err("compact page rows: upload before build".into());
            }
            if b == bm {
                ig_kernels::h2d_async(
                    &mut self.page_rows,
                    0,
                    ig_kernels::as_bytes(&c.rows[..nl * b * topk]),
                    &c.pin,
                    c.rows_off,
                )?;
                ig_kernels::h2d_async(
                    &mut self.lens_rows,
                    0,
                    ig_kernels::as_bytes(&c.lens[..nl * b]),
                    &c.pin,
                    c.lens_off,
                )?;
            } else {
                // b < batch_max: keep the per-layer segment offsets by copying
                // each layer's b*topk rows (the rest of the segment is stale in
                // the shipped path too and is never read).
                let rows_per_layer = b * topk;
                for il in 0..nl {
                    let roff = il * bm * topk;
                    ig_kernels::h2d_async(
                        &mut self.page_rows,
                        roff * 4,
                        ig_kernels::as_bytes(&c.rows[roff..roff + rows_per_layer]),
                        &c.pin,
                        c.rows_off + roff * 4,
                    )?;
                    ig_kernels::h2d_async(
                        &mut self.lens_rows,
                        il * bm * 4,
                        ig_kernels::as_bytes(&c.lens[il * bm..il * bm + b]),
                        &c.pin,
                        c.lens_off + il * bm * 4,
                    )?;
                }
            }
            ig_kernels::h2d_async(
                &mut self.cumq,
                0,
                ig_kernels::as_bytes(&c.cumq[..b + 1]),
                &c.pin,
                c.cumq_off,
            )?;
            ig_kernels::h2d_async(
                &mut self.cumkv,
                0,
                ig_kernels::as_bytes(&c.cumkv[..b + 1]),
                &c.pin,
                c.cumkv_off,
            )?;
        }
        // One stream drain per step instead of 43: the pinned arena may be
        // rewritten by the next build, which is only safe once these copies
        // have retired. The stream was already drained by the step's head tail
        // (the previous graph is complete), so this is one stream round trip,
        // not a graph wait.
        ig_kernels::sync_per_thread()?;
        if let Some(c) = self.compact.as_mut() {
            c.built = false;
        }
        Ok(())
    }
}

impl F3Ctx {
    pub fn new(
        batch_max: u32,
        n_head: u32,
        head_dim: u32,
        sparse_topk: u32,
        n_layers: u32,
    ) -> Result<F3Ctx> {
        let bm = batch_max as usize;
        let topk = sparse_topk as usize;
        let nl = n_layers as usize;
        let q_elems = bm * (n_head * head_dim) as usize;
        // Single shared table layout `[batch_max][sparse_topk]` (uses_shared_paged_kv_idx=1).
        let page_bytes = bm * topk * 4;
        let lens_bytes = bm * 4;
        let cum_bytes = (bm + 1) * 4;
        // O2 f2b-2: persistent per-layer page-table rows/lens (pre-write target outside the graph).
        let rows_bytes = nl * bm * topk * 4;
        let lens_rows_bytes = nl * bm * 4;
        let lens_off = page_bytes;
        let cumq_off = lens_off + lens_bytes;
        let cumkv_off = cumq_off + cum_bytes;
        // Round five device page-row lane: its two geometry tables get their own
        // pinned regions, so the non-deferred trail needs no extra staging buffer
        // and the four shipped regions keep their offsets byte for byte.
        let cnt_off = cumkv_off + cum_bytes;
        let pos_off = cnt_off + bm * 4;
        let pin_bytes = pos_off + bm * 4;
        // multiCtasKv scratch: fmhaReduction.cu layout [B, headCtas, ctasQ,
        // ctasKv, tileQ] float2 stats + the same tile count x headDimPerCta(256) x 2B
        // partialO (fmha_glue.cpp F1 selftest comment). Extrapolating to this shape
        // (heads_kv=1 -> headCtas=1; ctasQ=ceil(Hq/64)=2; ctasKv=topk/128;
        // tileQ=64) gives ~1.1 MiB/seq -- the original formula 2*8*128*(256*2+8) is **right at the edge**
        // (E1 bm=1 1.11>1.06 overflowed and only passed by luck on cudaMalloc slack; E2 bm=3
        // 3.3>3.2 overflowed and corrupted adjacent memory, root cause of the A/B batch collapse in the seven k25af3 runs).
        // Aligned with the magnitude already verified in F1: a fixed 96 MiB (F1 batch 4/MTP2/2000kv measured as covered by 96MiB;
        // for this shape linear B is far below that, and 180GB of B200 memory has no pressure).
        let mc_scratch_bytes = 96usize << 20;
        // counter slots: max(B x heads_q, sm_count=148) rounded up to a multiple of 8 (FlashInfer
        // getTrtllmGenMultiCtasKvCounterBytes formula; 4096 minimum)
        let mc_counter_bytes = (((bm * n_head as usize).max(4096) + 7) & !7) * 4;
        let mut mc_counter = DeviceBuf::alloc(mc_counter_bytes)?;
        ig_kernels::zero(&mut mc_counter, mc_counter_bytes)?;
        Ok(F3Ctx {
            q_bf16: DeviceBuf::alloc(q_elems * 2)?,
            o_bf16: DeviceBuf::alloc(q_elems * 2)?,
            page: DeviceBuf::alloc(page_bytes)?,
            lens: DeviceBuf::alloc(lens_bytes)?,
            cumq: DeviceBuf::alloc(cum_bytes)?,
            cumkv: DeviceBuf::alloc(cum_bytes)?,
            pin: DeviceBuf::alloc_pinned(pin_bytes)?,
            page_rows: DeviceBuf::alloc(rows_bytes)?,
            lens_rows: DeviceBuf::alloc(lens_rows_bytes)?,
            n_layers,
            mc_scratch: DeviceBuf::alloc(mc_scratch_bytes)?,
            mc_counter,
            batch_max,
            sparse_topk,
            n_head,
            head_dim,
            lens_off,
            cumq_off,
            cumkv_off,
            batch_cnt: DeviceBuf::alloc(bm * 4)?,
            batch_pos: DeviceBuf::alloc(bm * 4)?,
            prefix_tab: None,
            prefix_tab_rows: 0,
            prefix_tab_slot: u32::MAX,
            prefix_tab_gen: 0,
            cnt_off,
            pos_off,
            // SO-5 T2a (default off): the whole-block page-table staging is
            // pool-resident, allocated once with the rest of the FMHA launch
            // face. Off => None and the shipped per-layer path is untouched.
            compact: if super::dsv4::head_compact() {
                Some(PageRowsCompact::new(batch_max, sparse_topk, n_layers)?)
            } else {
                None
            },
            // Stage-2 round-2 A1: a fresh ctx proves nothing about the four
            // meta buffers, so the first armed call always uploads.
            meta_sig: 0,
            meta_b: 0,
        })
    }

    /// dense half capacity (page buffer width - SWA_WINDOW) -- hard upper bound when the caller builds `dense_sel`
    /// (`bound_dense_sel`); determined by [`dense_half_width`],
    /// covering HCA dense rows without an indexer (otherwise the 128K tier overflows).
    pub fn dense_width(&self) -> u32 {
        self.sparse_topk.saturating_sub(SWA_WINDOW)
    }
}

/// E2 batch launch surface ((13) R2a-2 step 4, 2026-09-19: storage moved from a static in this file to
/// `super::owner_ctx::OwnerStores.f3_batch`, per-owner, **keeping the same `Mutex<Option<..>>`
/// shape**). Rebuilt on a geometry mismatch.
///
/// Reentry hazard evidence (requested by the parent session): this pool is locked **only** by `f3_batch_ensure` in this file,
/// and that function has **only 1 call site** in the whole repo (`dsv4.rs:7155`) -- the acquisition point of the long borrow `f3g`;
/// while `f3g` is alive (use sites `dsv4.rs:7190`/`8054`) **there is no path that acquires it again**, and
/// `f3_batch_ensure` does not touch `PAGED_KV` => no lock-order cycle => **no same-thread reentry hazard**.

/// Get the batch launch surface: `batch_max` is the required batch size (n_seq in the batch), `sparse_topk` is the total page-table
/// width (= `SWA_WINDOW + dense_half_width(...)`, including HCA dense rows; see the
/// two ensure sites in `dsv4.rs`). Rebuilt on a geometry mismatch (rebuild = full alloc, v1 semantics).
pub(super) fn f3_batch_ensure(
    batch_max: u32,
    n_head: u32,
    head_dim: u32,
    sparse_topk: u32,
    n_layers: u32,
) -> Result<std::sync::MutexGuard<'static, Option<F3Ctx>>> {
    // (13) R2a-2 step 4: take by field (rule 1) -- `owner_stores()` is `&'static` => the guard
    // is still `MutexGuard<'static, _>`, signature unchanged; a `PAGED_KV` guard may be alive on the same thread
    // (different field/different lock) => as long as the lock order is consistent (PAGED_KV -> F3_BATCH) there is no cycle; evidence collected.
    let mut g = super::owner_ctx::owner_stores()
        .f3_batch
        .lock()
        .map_err(|_| "F3_BATCH poisoned".to_string())?;
    let rebuild = match g.as_ref() {
        None => true,
        Some(f) => {
            f.batch_max < batch_max
                || f.n_head != n_head
                || f.head_dim != head_dim
                || f.sparse_topk != sparse_topk
                || f.n_layers != n_layers
        }
    };
    if rebuild {
        // O2 f2c-6: reallocation generation +1 (invalidation gate for addresses baked into the graph cache).
        geo_epoch_bump();
        *g = Some(F3Ctx::new(batch_max, n_head, head_dim, sparse_topk, n_layers)?);
    }
    Ok(g)
}

/// Common builder for FMHA launch parameters (shared after non-graph h2d / after pre-write outside the graph). Page-table and meta
/// data pointers differ by source: non-graph points to `f3.page/lens/cumq/cumkv` (launched
/// right after the inline H2D); O2 f2b-2 graph mode points to the persistent per-layer `page_rows/lens_rows`
/// layer offset + shared `cumq/cumkv` (pre-written outside the graph, read directly inside it). All sparse-MLA hard contracts
/// are concentrated here (per-item comments in the original step 5 of fmha_attend_row).
#[allow(clippy::too_many_arguments)]
fn fmha_launch(
    f3: &mut F3Ctx,
    runner: &ig_kernels::FmhaRunner,
    pk: &Dsv4PagedKv,
    il: usize,
    // S4-lite-P2: the SWA pool base for this launch. The historical callers
    // pass the canonical ring (pk.layers[il].swa); the eager batched prefill
    // passes its enlarged ring. Only the base pointer and the page-row row
    // numbers differ, so the kernel contract is unchanged.
    sliding_pool: &DeviceBuf,
    page_idx: *const i32,
    sparse_topk_lens: *const i32,
    seq_lens_kv: *const i32,
    cum_seq_lens_q: *const i32,
    batch: i32,
    n_head: u32,
    head_dim: u32,
    sinks: &DeviceBuf,
) -> Result {
    let topk = f3.sparse_topk as usize;
    let layer = &pk.layers[il];
    let mut p = ig_kernels::DsFmhaParams::new();
    p.q = f3.q_bf16.ptr();
    p.kv_pool = layer.dense.ptr();
    p.sliding_kv_pool = sliding_pool.ptr();
    p.page_idx = page_idx;
    p.seq_lens_kv = seq_lens_kv;
    p.cum_seq_lens_q = cum_seq_lens_q;
    // decode (Generation kernel) does not consume cumKv -- FlashInfer decode passes NULL.
    p.cum_seq_lens_kv = std::ptr::null();
    p.sparse_topk_lens = sparse_topk_lens;
    p.o = f3.o_bf16.ptr_mut();
    p.softmax_stats = std::ptr::null_mut();
    p.attention_sinks = sinks.ptr();
    p.mc_scratch = std::ptr::null_mut();
    p.mc_counter = std::ptr::null_mut();
    p.batch = batch;
    p.heads_q = n_head as i32;
    p.heads_kv = 1;
    p.head_dim_qk = head_dim as i32;
    p.head_dim_v = head_dim as i32;
    p.max_seq_q = 1;
    // FlashInfer DSV4 contract: max_kv_len = sparse_mla_top_k (total page-table width), not
    // pos+1 -- mMaxSeqLenKv drives the autotuner's kernel choice and the KV tile count of computeNumCtas
    // partitioning; passing pos+1 under-/over-reads KV tiles (root cause of the k25af3 A/B divergence).
    p.max_seq_kv = topk as i32;
    p.sum_seq_q = batch;
    // FlashInfer value-initializes RunnerParams without setting mSumOfSeqLensKv (=0); the decode
    // PagedKv kernel does not consume it; an explicit 0 is passed through by the glue (the >= 0 branch).
    p.sum_seq_kv = 0;
    p.max_pages_per_seq = topk as i32;
    p.tokens_per_page = 1;
    p.num_pages_in_pool = pk.dense_stats().1 as i32;
    // FlashInfer DSV4 sparse decode production combination: multiCtasKv on + Static
    // scheduler (when max_seq_kv=topk>tileKv=128 the autotuner forcibly upgrades to
    // GmemReduction, and the host must provide scratch/counter -- fmhaKernels.h:551
    // fail-fast, root cause of the A-side crash in k25af3).
    p.multi_ctas_kv = 1;
    p.kernel_type = 1;
    p.mask_type = 0;
    p.tile_scheduler = 0;
    p.sparse_type = 2;
    p.sparse_topk = topk as i32;
    // Single-table layout switch (page table [B, topk]; see the page-table build comment).
    p.uses_shared_paged_kv_idx = 1;
    p.attention_window = SWA_WINDOW as i32;
    p.chunked_size = 0;
    p.scale_q = 1.0;
    p.mc_scratch = f3.mc_scratch.ptr_mut();
    p.mc_counter = f3.mc_counter.ptr_mut();
    runner.run_spt(&p)?;
    Ok(())
}

/// S-1 4a (default off, `IG_PREFILL_PAGEROW_DEV`): where the per-token FMHA
/// page row comes from. `Host` is the historical path (host build + inline H2D,
/// byte-identical when the gate is off). `DevIndices` writes the same bytes on
/// the device: the dense half and the lens come from the routing-P1 merged
/// writer (`route_p1_write`, whose page-row/lens bytes the on-device A/B
/// selftest proves against the scatter + compact pair), and the SWA half plus
/// the -1 tail from `pagerow_dev_swa`. No host row build, no mask readback.
#[derive(Clone, Copy)]
pub(super) enum FmhaPageRowSrc<'a> {
    Host(&'a [u32]),
    DevIndices {
        /// Device top-k index set (`rt.idx_ix`), `top_k` slots.
        indices: &'a DeviceBuf,
        /// Shared logical-row -> physical-block table (`rt.dense_tab`).
        dense_tab: &'a DeviceBuf,
        /// Verified live indexer width device scalar (`rt.idx_rows`).
        rows_dev: &'a DeviceBuf,
        /// Host mask-read width (the historical `mask[..n_mask]` scan bound).
        n_mask: u32,
        /// Index-set width (`n_idx_topk`).
        top_k: u32,
    },
}

/// FMHA launch for a single token (shared by E1 per-token / E2 per-token fallback, batch=1).
/// Fully asynchronous on the per-thread stream: q pack / page-table upload / fmha / o unpack are FIFO-ordered
/// on the same stream as the upstream q write, SWA dual write and dense emit; no explicit sync is needed.
///
/// `dense_sel` = visible dense-half block ids (gate closed = all of
/// `pk.dense_blocks_of(seq)`; gate open = block ids of rows selected by indexer top-k, logical row order), length <= n_idx_topk.
/// The target row in `heads` is written as f32 O at `heads_off` (bytes).
///
/// S-1 4a: `page_src` carries either that host selection (`Host`) or the device
/// index set that replaces it (`DevIndices`). The gated lane is refused loudly
/// upstream by `pagerow_dev_geometry` unless every bound it relies on holds.
#[allow(clippy::too_many_arguments)]
pub(super) fn fmha_attend_row(
    f3: &mut F3Ctx,
    runner: &ig_kernels::FmhaRunner,
    pk: &Dsv4PagedKv,
    il: usize,
    q_src: &DeviceBuf,
    q_off: usize,
    heads: &mut DeviceBuf,
    heads_off: usize,
    seq: u32,
    pos: u32,
    page_src: FmhaPageRowSrc<'_>,
    sinks: &DeviceBuf,
    n_head: u32,
    head_dim: u32,
) -> Result {
    let topk = f3.sparse_topk as usize;
    let q_elems = (n_head * head_dim) as usize;
    // 1. Q pack: f32 source row -> q_bf16 row 0.
    ig_kernels::pack_bf16_at(&mut f3.q_bf16, 0, q_src, q_off, q_elems as u32)?;
    // 2. Host build of the page-table row: single shared table `[batch, topk]` (FlashInfer/vLLM layout,
    //    uses_shared_paged_kv_idx=1 -- the production layout consumed by the DSV4 sparse-MLA cubin:
    //    MLA latent K==V, K/V share one index, no mirrored double halves. Root cause of the E2
    //    batch collapse in the seventh/eighth k25af3 runs: the double-half `[B,2,topk]` was consumed by the cubin with a single-table batch stride
    //    of topk when batch>1 -- seq i read seq i-1's V half, a cascading misalignment).
    let mut row: Vec<i32> = Vec::new();
    let n_vis = match page_src {
        FmhaPageRowSrc::Host(dense_sel) => {
            row = vec![0i32; topk];
            Some(pk.fill_page_row(seq, pos, dense_sel, &mut row)?)
        }
        FmhaPageRowSrc::DevIndices {
            indices,
            dense_tab,
            rows_dev,
            n_mask,
            top_k,
        } => {
            // S-1 4a (default off): dense half + lens first (the proven
            // routing-P1 writer; `n_mask` is the host mask-read width, so its
            // min(live width, cap) filter reproduces the historical
            // `mask[..n_mask]` scan), then the SWA half and the -1 tail on the
            // same stream (it reads the lens just published).
            ig_kernels::route_p1_write(
                &mut f3.page,
                0,
                indices,
                dense_tab,
                rows_dev,
                n_mask,
                SWA_WINDOW,
                f3.sparse_topk,
                top_k,
                &mut f3.lens,
                0,
                None,
            )?;
            ig_kernels::pagerow_dev_swa(
                &mut f3.page,
                0,
                &f3.lens,
                seq,
                pos,
                SWA_WINDOW,
                SWA_WINDOW,
                f3.sparse_topk,
            )?;
            None
        }
    };
    // 3. meta and 4. upload: page-table K+V + lens/cumq/seq go through pinned staging
    //    asynchronously into the device by partition (h2d_async copies synchronously into the stage, then queues the async H2D; the four partitions
    //    do not overlap, and safe overwrite across calls is guaranteed by the drain barrier at the end of this function -- step 8).
    //    meta semantics (matching the FlashInfer trtllm_batch_decode_sparse_mla_dsv4
    //    docstring, SM100/103 path):
    //    - sparse_topk_lens = fixed SWA_WINDOW + valid dense count (FlashInfer
    //      contract "must include the fixed 128 SWA entries" -- unused SWA slots are
    //      expressed by -1 in the page table, not by truncating lens; return value of fill_page_row)
    //      -> lens partition;
    //    - seq_lens = **raw KV sequence length** (pos+1, used by the kernel to compute the
    //      valid SWA window) -> reuses the cumkv buffer/partition (decode does not consume cumKv; see below).
    // S-1 4a: on the gated lane the page row and the lens are already device
    // state (step 2), so only cumq / cumkv still ride the pinned staging.
    let pin = &f3.pin;
    if let Some(n_vis) = n_vis {
        ig_kernels::h2d_async(&mut f3.page, 0, ig_kernels::as_bytes(&row), pin, 0)?;
        let lens: [i32; 1] = [n_vis as i32];
        ig_kernels::h2d_async(&mut f3.lens, 0, ig_kernels::as_bytes(&lens), pin, f3.lens_off)?;
    }
    let cumq: [i32; 2] = [0, 1];
    let seq_lens: [i32; 1] = [pos as i32 + 1];
    ig_kernels::h2d_async(&mut f3.cumq, 0, ig_kernels::as_bytes(&cumq), pin, f3.cumq_off)?;
    ig_kernels::h2d_async(&mut f3.cumkv, 0, ig_kernels::as_bytes(&seq_lens), pin, f3.cumkv_off)?;
    // 5. FMHA launch (page table/meta already h2d'd in place; common parameter builder, sparse-MLA contract
    //    in [`fmha_launch`]).
    fmha_launch(
        f3,
        runner,
        pk,
        il,
        &pk.layers[il].swa,
        f3.page.ptr() as *const i32,
        f3.lens.ptr() as *const i32,
        f3.cumkv.ptr() as *const i32,
        f3.cumq.ptr() as *const i32,
        1,
        n_head,
        head_dim,
        sinks,
    )?;
    // 7. O unpack: bf16 -> f32 heads row.
    ig_kernels::unpack_bf16_at(heads, heads_off, &f3.o_bf16, 0, q_elems as u32)?;
    // 8. Drain the per-thread stream (pinned staging reuse barrier): only after this row's fmha and all
    //    h2d copies retire can the pin partitions be overwritten by the next row (h2d_async stage
    //    lifetime contract; the repo's established host-barrier pattern, same as DEC_STAGE).
    //    The per-token path is serial across layers anyway (the next layer's q depends on this layer's heads), so the sync
    //    cost is close to zero.
    ig_kernels::sync_per_thread()?;
    // Stage-2 round-2 A1: this row overwrote the four meta buffers (page row is
    // either the host row above or the device-side SWA fill), so any resident
    // proof the batch elision holds is void.
    f3.meta_sig = 0;
    f3.meta_b = 0;
    Ok(())
}

/// Batched FMHA launch (E2 B2' decode batch, batch = number of runs in the block; exactly 1 token per seq).
/// The page table [B, 2, topk] is built on the host as a whole and sent in one H2D (K/V halves mirrored with the same values before sending);
/// q pack / o unpack are expanded at per-seq offsets (same formula as [`fmha_attend_row`],
/// expanded only along the batch dimension). A tail drain barrier protects pinned staging reuse (same as [`fmha_attend_row`]).
///
/// Inputs are parallel arrays (length = batch): `q_off`/`heads_off` are source/target row byte offsets
/// (absolute rows within the block), `seq` is the slot in the batch (= the index in forward_dsv4_batch), `pos`
/// is the absolute position, and `dense_sel` is each seq's visible dense-half block ids.
/// Round five (default off, `IG_PREFILL_PAGEROW_DEV`, batch lane): the host
/// inputs the device page-table writer needs, and nothing else.
///
/// `cnt` is the RAW visible compressed prefix length of each row (the caller's
/// `blocks[..cnt]`), not a post-cap width: the kernel applies the same
/// `min(cnt, topk - swa)` cap the host `bound_dense_sel` applies and keeps the
/// LAST `cap` rows of the prefix, so the truncation branch is reproduced on the
/// device instead of being pre-computed on the host.
#[derive(Clone, Copy)]
pub(super) struct DevPrefixRows<'a> {
    pub cnt: &'a [u32],
    pub pos: &'a [u32],
    /// The seq slot's whole dense block table (host authority).
    pub blocks: &'a [u32],
    /// That table's content generation (`DenseTable::gen`).
    pub gen: u64,
}

/// Refresh the device mirror of the seq's dense block table when, and only
/// when, the (slot, generation, length) signature says it no longer provably
/// holds a prefix at least as long as `need` rows.
///
/// Append-only is the invariant that makes a shorter prefix free: within one
/// generation `blocks[0..k]` never changes, so a mirror that holds `rows >= k`
/// rows already holds the bytes of `blocks[0..k]`. `clear()` (detach / pool
/// reset) and a prefix share bump the generation, which is what makes a
/// recycled slot safe: the mirror can never be read through a stale generation.
/// Pure covering rule of the device block-table mirror (unit-tested): the
/// mirror is usable for this call exactly when it belongs to the same slot and
/// the same table generation and holds at least the rows the call reads. A
/// LONGER mirror covers a shorter prefix (the table is append-only inside a
/// generation); a different generation never does.
fn prefix_mirror_covers(
    mirror_slot: u32,
    mirror_gen: u64,
    mirror_rows: u32,
    slot: u32,
    gen: u64,
    need: u32,
) -> bool {
    mirror_slot == slot && mirror_gen == gen && mirror_rows >= need
}

fn prefix_tab_refresh(
    f3: &mut F3Ctx,
    slot: u32,
    gen: u64,
    blocks: &[u32],
    need: u32,
    defer: bool,
) -> Result {
    let covered = match f3.prefix_tab.as_ref() {
        Some(t) => {
            prefix_mirror_covers(
                f3.prefix_tab_slot,
                f3.prefix_tab_gen,
                f3.prefix_tab_rows,
                slot,
                gen,
                need,
            ) && (t.bytes() / 4) as u32 >= need
        }
        None => false,
    };
    if covered {
        return Ok(());
    }
    // Grow geometrically: the table only ever appends within a generation, so a
    // per-call reallocation would be pure churn. A fresh mirror starts at the
    // first call's need, rounded up.
    let want = need.max(1).next_power_of_two().max(64);
    let have = f3.prefix_tab.as_ref().map_or(0, |t| (t.bytes() / 4) as u32);
    if have < want {
        f3.prefix_tab = Some(DeviceBuf::alloc(want as usize * 4)?);
    }
    let tab = f3.prefix_tab.as_mut().expect("prefix mirror just allocated");
    if !blocks.is_empty() {
        if defer && crate::batch_upload::on() {
            // Same arena as the four meta tables: staged, no drain here, retired
            // by the chunk boundary the caller already owns.
            super::owner_ctx::OwnerStores::upload_stage_write(
                tab,
                0,
                ig_kernels::as_bytes(blocks),
            )?;
        } else {
            // The shipped trail: the single pinned stage, region 0. The page
            // table this lane removes used to live there, so the region is free
            // on every device-lane call and the trailing drain retires it.
            ig_kernels::h2d_async(tab, 0, ig_kernels::as_bytes(blocks), &f3.pin, 0)?;
        }
        crate::pagerow_dev::note_tab_upload(blocks.len() as u64);
    }
    f3.prefix_tab_rows = blocks.len() as u32;
    f3.prefix_tab_slot = slot;
    f3.prefix_tab_gen = gen;
    Ok(())
}

/// The device half of the batched page-row lane: stage the per-row geometry,
/// refresh the block-table mirror, and issue ONE `grid = b` launch that writes
/// the whole `[b][topk]` page table and the `[b]` lens.
///
/// Synchronisation: nothing added, nothing removed. The launch is queued on the
/// calling thread's stream behind its own input copies and ahead of the FMHA
/// launch that reads the table, i.e. exactly where the host build plus the
/// table's H2D used to be.
fn write_prefix_rows_dev(
    f3: &mut F3Ctx,
    b: usize,
    topk: usize,
    ring_cap: u32,
    seq: u32,
    dp: &DevPrefixRows<'_>,
    defer: bool,
) -> Result {
    let swa = SWA_WINDOW;
    if b == 0 || b > f3.batch_max as usize {
        return Err(format!(
            "paged_kv: device page-row batch {b} outside 1..={}",
            f3.batch_max
        )
        .into());
    }
    if dp.cnt.len() != b || dp.pos.len() != b {
        return Err(format!(
            "paged_kv: device page-row geometry len cnt={} pos={} != batch {b}",
            dp.cnt.len(),
            dp.pos.len()
        )
        .into());
    }
    let need = dp.cnt.iter().copied().max().unwrap_or(0);
    if need as usize > dp.blocks.len() {
        return Err(format!(
            "paged_kv: device page-row prefix {need} exceeds the dense table's {} rows (seq {seq})",
            dp.blocks.len()
        )
        .into());
    }
    let cnt_bytes = ig_kernels::as_bytes(dp.cnt);
    let pos_bytes = ig_kernels::as_bytes(dp.pos);
    if defer && crate::batch_upload::on() {
        super::owner_ctx::OwnerStores::upload_stage_write(&mut f3.batch_cnt, 0, cnt_bytes)?;
        super::owner_ctx::OwnerStores::upload_stage_write(&mut f3.batch_pos, 0, pos_bytes)?;
    } else {
        ig_kernels::h2d_async(&mut f3.batch_cnt, 0, cnt_bytes, &f3.pin, f3.cnt_off)?;
        ig_kernels::h2d_async(&mut f3.batch_pos, 0, pos_bytes, &f3.pin, f3.pos_off)?;
    }
    prefix_tab_refresh(f3, seq, dp.gen, &dp.blocks[..need as usize], need, defer)?;
    let tab = f3
        .prefix_tab
        .as_ref()
        .ok_or("paged_kv: device page-row mirror missing")?;
    let blk_rows = (tab.bytes() / 4) as u32;
    ig_kernels::pagerow_prefix_batch(
        &mut f3.page,
        &mut f3.lens,
        tab,
        &f3.batch_cnt,
        &f3.batch_pos,
        b as u32,
        seq,
        ring_cap,
        swa,
        topk as u32,
        blk_rows,
    )?;
    crate::pagerow_dev::note_dev(b as u64, 1);
    Ok(())
}

/// Round five: the on-device bit-exactness proof of the batched page-row writer.
///
/// It compares EVERY row of EVERY case against the SHIPPED host builder
/// (`build_page_row_cap`, the same function the host lane calls through
/// `fill_page_row_cap`), byte for byte over the whole `b x topk` table and the
/// `b` lens slots, and it counts what it compared before it says anything.
///
/// VERDICT DISCIPLINE (the two fixes the indexer line paid for, copied rather
/// than rediscovered):
///  1. the function returns `DidNotCompare` -- never `Exact` or `Differs` --
///     when its comparison count is zero, so "the harness compared nothing" can
///     never be printed as a pass OR as a refusal of the kernel;
///  2. the negative control re-runs the SAME launch with ONE visible block
///     perturbed and requires the SAME comparison to go red. The perturbed slot
///     is the last visible dense block of row 0, which the kernel must write and
///     the reference must read: a control that a correct kernel could also pass
///     is a dead control, and that is exactly how the indexer line's first
///     version mis-judged a correct kernel.
pub(super) enum PrefixSelftest {
    /// `rows`/`bytes` compared and equal, plus the negative control's failure size.
    Exact { rows: u64, bytes: u64, neg_bytes: u64 },
    /// Compared and different (`first_case`, `first_byte`).
    Differs {
        rows: u64,
        bytes: u64,
        first_case: usize,
        first_byte: usize,
    },
    /// The harness never compared (broken), so it has no verdict.
    DidNotCompare {
        rows: u64,
        bytes: u64,
        neg_bytes: u64,
    },
}

/// One selftest geometry.
struct PrefixCase {
    name: &'static str,
    b: usize,
    ring_cap: u32,
    cnt: Vec<u32>,
    pos: Vec<u32>,
}

/// The geometry matrix: the production shape plus every branch the writer has
/// (partial window, full window, dense-prefix truncation, empty prefix, ring
/// wrap, single row).
fn prefix_cases() -> Vec<PrefixCase> {
    let mut v = Vec::new();
    // [0] the production shape: b = 128, topk = 640 (swa 128 + dense cap 512),
    // ring cap 128, cnt sweeping 4..512 so the prefix grows across the batch.
    let b = 128usize;
    v.push(PrefixCase {
        name: "production_b128",
        b,
        ring_cap: 128,
        cnt: (0..b).map(|i| 4 + 4 * i as u32).collect(),
        pos: (0..b).map(|i| i as u32).collect(),
    });
    // [1] full window, positions past the ring: the SWA half is the whole window.
    v.push(PrefixCase {
        name: "full_window",
        b: 8,
        ring_cap: 128,
        cnt: vec![512; 8],
        pos: (200..208).collect(),
    });
    // [2] truncation: cnt 700 > cap 512, so the dense half is the LAST 512 rows.
    v.push(PrefixCase {
        name: "truncated_prefix",
        b: 8,
        ring_cap: 192,
        cnt: vec![700, 513, 512, 511, 1, 0, 640, 700],
        pos: (300..308).collect(),
    });
    // [3] empty prefix (ratio-0 style rows): dense half all -1, lens = swa.
    v.push(PrefixCase {
        name: "empty_prefix",
        b: 4,
        ring_cap: 128,
        cnt: vec![0; 4],
        pos: vec![0, 1, 2, 3],
    });
    // [4] ring wrap: positions straddle a non-power-of-two ring capacity.
    v.push(PrefixCase {
        name: "ring_wrap",
        b: 4,
        ring_cap: 160,
        cnt: vec![3, 5, 9, 17],
        pos: vec![159, 160, 161, 300],
    });
    // [5] single row, single visible block.
    v.push(PrefixCase {
        name: "single_row",
        b: 1,
        ring_cap: 128,
        cnt: vec![1],
        pos: vec![0],
    });
    v
}

pub(super) fn pagerow_prefix_selftest(
    swa: u32,
    topk: u32,
    batch_max: u32,
) -> Result<PrefixSelftest> {
    if swa == 0 || topk <= swa || batch_max == 0 {
        return Err(format!(
            "paged_kv: page-row selftest geometry swa {swa} topk {topk} batch_max {batch_max} has no dense capacity"
        )
        .into());
    }
    let cases = prefix_cases();
    let mut rows: u64 = 0;
    let mut bytes: u64 = 0;
    let mut first_case = usize::MAX;
    let mut first_byte = 0usize;
    let mut neg_bytes: u64 = 0;
    let seq = 0u32;
    let cap = (topk - swa) as usize;
    for (ci, c) in cases.iter().enumerate() {
        if c.b as u32 > batch_max {
            return Err(format!(
                "paged_kv: page-row selftest case {} needs batch {} > batch_max {batch_max}",
                c.name, c.b
            )
            .into());
        }
        let blk_rows = c.cnt.iter().copied().max().unwrap_or(0).max(1) as usize;
        // Injective block numbers: a value/index mixup cannot cancel.
        let blocks: Vec<u32> = (0..blk_rows).map(|i| (i as u32) * 7 + 13).collect();
        // The host authority: the SHIPPED builder, called exactly the way the
        // host lane wraps it, once per row.
        let mut want = vec![0i32; c.b * topk as usize];
        let mut want_lens = vec![0i32; c.b];
        for i in 0..c.b {
            let cnt = c.cnt[i] as usize;
            let sel = &blocks[cnt.saturating_sub(cap)..cnt];
            let row = &mut want[i * topk as usize..(i + 1) * topk as usize];
            want_lens[i] = build_page_row_cap(seq, c.pos[i], sel, row, c.ring_cap)? as i32;
        }
        let mut d_blocks = DeviceBuf::alloc(blk_rows * 4)?;
        let mut d_cnt = DeviceBuf::alloc(c.b * 4)?;
        let mut d_pos = DeviceBuf::alloc(c.b * 4)?;
        let mut d_rows = DeviceBuf::alloc(c.b * topk as usize * 4)?;
        let mut d_lens = DeviceBuf::alloc(c.b * 4)?;
        d_blocks.write(0, ig_kernels::as_bytes(&blocks))?;
        d_cnt.write(0, ig_kernels::as_bytes(&c.cnt))?;
        d_pos.write(0, ig_kernels::as_bytes(&c.pos))?;
        // Poison, so a slot the kernel forgets to write cannot read as equal to
        // a reference that also never wrote it (every slot is written in fact;
        // this makes the claim checkable).
        let poison = vec![0x5Ai32; c.b * topk as usize];
        d_rows.write(0, ig_kernels::as_bytes(&poison))?;
        ig_kernels::pagerow_prefix_batch(
            &mut d_rows,
            &mut d_lens,
            &d_blocks,
            &d_cnt,
            &d_pos,
            c.b as u32,
            seq,
            c.ring_cap,
            swa,
            topk,
            blk_rows as u32,
        )?;
        let got = d_rows.read_i32(c.b * topk as usize)?;
        let got_lens = d_lens.read_i32(c.b)?;
        // Every row, every byte: the full table plus the lens slot.
        rows += c.b as u64;
        bytes += (c.b * topk as usize * 4) as u64;
        for i in 0..c.b {
            let base = i * topk as usize;
            for k in 0..topk as usize {
                if got[base + k] != want[base + k] && first_case == usize::MAX {
                    first_case = ci;
                    first_byte = (base + k) * 4;
                }
            }
            if got_lens[i] != want_lens[i] && first_case == usize::MAX {
                first_case = ci;
                first_byte = c.b * topk as usize * 4 + i * 4;
            }
        }
        if c.b == 128 {
            // Negative control on the production case only: perturb the LAST
            // VISIBLE dense block of row 0 (guaranteed written and read), re-run
            // the SAME launch, and require the SAME comparison to differ.
            let cnt0 = c.cnt[0] as usize;
            let len0 = cnt0.min(cap);
            if len0 == 0 {
                return Err("paged_kv: page-row negative control has no visible block".into());
            }
            let mut bad = blocks.clone();
            bad[cnt0 - 1] = bad[cnt0 - 1].wrapping_add(1);
            d_blocks.write(0, ig_kernels::as_bytes(&bad))?;
            ig_kernels::pagerow_prefix_batch(
                &mut d_rows,
                &mut d_lens,
                &d_blocks,
                &d_cnt,
                &d_pos,
                c.b as u32,
                seq,
                c.ring_cap,
                swa,
                topk,
                blk_rows as u32,
            )?;
            let neg = d_rows.read_i32(c.b * topk as usize)?;
            for k in 0..topk as usize {
                if neg[k] != want[k] {
                    neg_bytes += 4;
                }
            }
            // Restore, so no later case can inherit the perturbation.
            d_blocks.write(0, ig_kernels::as_bytes(&blocks))?;
        }
        if first_case != usize::MAX {
            // Report the first difference but keep the rows/bytes that WERE
            // compared, so the caller can never print "0 compared" here.
            return Ok(PrefixSelftest::Differs {
                rows,
                bytes,
                first_case,
                first_byte,
            });
        }
    }
    if rows == 0 || neg_bytes == 0 {
        return Ok(PrefixSelftest::DidNotCompare {
            rows,
            bytes,
            neg_bytes,
        });
    }
    Ok(PrefixSelftest::Exact {
        rows,
        bytes,
        neg_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fmha_attend_batch(
    f3: &mut F3Ctx,
    runner: &ig_kernels::FmhaRunner,
    pk: &Dsv4PagedKv,
    il: usize,
    // S4-lite-P2: SWA pool base + ring capacity for this batch. The historical
    // cross-seq callers pass (pk.layers[il].swa, SWA_WINDOW); the eager
    // batched prefill passes its enlarged ring so that the deferred layout of
    // one sub-chunk stays exact.
    sliding_pool: &DeviceBuf,
    ring_cap: u32,
    q_src: &DeviceBuf,
    q_off: &[usize],
    heads: &mut DeviceBuf,
    heads_off: &[usize],
    seq: &[u32],
    pos: &[u32],
    // Round five (`IG_PREFILL_PAGEROW_DEV`, batch lane): when `Some`, the page
    // table and the lens are written by ONE device launch from these inputs
    // instead of being built and copied on the host; `dense_sel` must then be
    // empty (the caller never builds it) and the lane's bytes are proven by the
    // engine's selftest against the same `build_page_row_cap`. `None` keeps the
    // shipped host build bit for bit.
    dev_prefix: Option<DevPrefixRows<'_>>,
    dense_sel: &[&[u32]],
    sinks: &DeviceBuf,
    n_head: u32,
    head_dim: u32,
    // Stage-2 round-2 A1 (`IG_BATCH_UPLOAD_BATCH`): the caller guarantees ONE
    // stream drain at its chunk boundary and its page table is layer-invariant,
    // so (a) the four copies may stay in flight past this call and (b) a
    // re-upload whose bytes are provably still resident is skipped. `false`
    // keeps the shipped trail: four `h2d_async` through the single `f3.pin`
    // stage plus the trailing drain, byte for byte.
    defer_upload: bool,
    // Stage-2 round-2 Step 3 (`IG_PREFILL_ATTN_ROW_LANES`): does THIS call site
    // ask for the single-launch row fold of the Q pack and the O unpack? Only the
    // eager batched prefill (pfb) lane passes `crate::attn_row_lanes::on`; the
    // decode-batch lane and the deferred-batch lane pass `false` and keep their
    // shipped per-row launches. Even `true` here still needs the release-live
    // contiguity guard (`plan_row_lanes`) to agree, and a refusal falls back to
    // the per-row loop with one named note -- never an error.
    fold_rows: bool,
) -> Result {
    let b = seq.len();
    debug_assert!(b > 0 && b as u32 <= f3.batch_max);
    let topk = f3.sparse_topk as usize;
    let q_elems = (n_head * head_dim) as usize;
    let q_row = q_elems * 2;
    // 1. Q pack: per-row f32 source rows -> q_bf16 row i. Step 3
    //    (`IG_PREFILL_ATTN_ROW_LANES`): when this call site asks for the fold and
    //    `plan_row_lanes` proves the row offsets contiguous, the very same element
    //    mapping (`i * q_elems + k`, one 256-thread elementwise kernel, the same
    //    round-to-nearest-even) rides ONE launch. Any refusal -- the switch off, a
    //    lane that never asks, a strided caller -- keeps the shipped per-row
    //    launches and records one named note.
    let lanes = crate::attn_row_lanes::plan_row_lanes(
        fold_rows, b, q_elems, q_row, q_off, heads_off,
    );
    match lanes {
        crate::attn_row_lanes::RowLanes::Folded => {
            let c = crate::attn_row_lanes::folded_pack(b, q_elems, q_off);
            ig_kernels::pack_bf16_at(&mut f3.q_bf16, c.dst_off, q_src, c.src_off, c.n)?;
            crate::attn_row_lanes::note_folded(b, c.n);
        }
        crate::attn_row_lanes::RowLanes::PerRow(why) => {
            if fold_rows {
                crate::attn_row_lanes::note_fallback(why, b);
            }
            for c in crate::attn_row_lanes::per_row_pack(b, q_row, q_elems, q_off) {
                ig_kernels::pack_bf16_at(&mut f3.q_bf16, c.dst_off, q_src, c.src_off, c.n)?;
            }
        }
    }
    // 2. Page table: single shared table `[B, topk]` (uses_shared_paged_kv_idx=1, MLA latent
    //    K==V with no mirrored double halves -- FlashInfer DSV4 production layout; for the root cause of the batch collapse in the seventh/eighth k25af3 runs
    //    see the step 2 comment in fmha_attend_row); meta built on the host (same semantics as
    //    step 3 of fmha_attend_row: lens = fixed SWA_WINDOW + valid dense count,
    //    seq_lens = raw KV length).
    //
    //    Stage-2 round-2 A1: the table is a pure function of (sequence slots,
    //    positions, visible dense selections, ring capacity) and never of `il`,
    //    so a block's layers either describe the same table (a compress-ratio
    //    group) or one whose visible dense prefix differs. With the switch armed
    //    and the bytes provably resident, both the host build and the four
    //    copies are skipped -- identical bytes, one fewer drain per layer.
    // The device lane writes page+lens itself, so the resident-metadata elision
    // (which only ever covers what the HOST staged) cannot apply to it: every
    // device-lane call launches, and the signature is cleared so no later host
    // call can elide against kernel-written bytes.
    let elide = dev_prefix.is_none()
        && defer_upload
        && crate::batch_upload::on()
        && crate::batch_upload::meta_elide(
            true,
            f3.meta_sig,
            crate::batch_upload::meta_signature(b, topk, ring_cap, seq, pos, dense_sel),
            f3.meta_b,
            b,
        );
    if let Some(dp) = dev_prefix {
        debug_assert!(dense_sel.is_empty(), "device page row: the host selection must not be built");
        // Round five: the two meta tables the lane still needs are the tiny ones
        // (cumq = 0..b, cumkv = pos+1); the 320 KiB page table and the lens are
        // written by the kernel below.
        let mut cumq = vec![0i32; b + 1];
        let seq_lens: Vec<i32> = pos.iter().map(|&p| p as i32 + 1).collect();
        for i in 0..b {
            cumq[i + 1] = cumq[i] + 1;
        }
        if defer_upload && crate::batch_upload::on() {
            super::owner_ctx::OwnerStores::upload_stage_write(
                &mut f3.cumq,
                0,
                ig_kernels::as_bytes(&cumq),
            )?;
            super::owner_ctx::OwnerStores::upload_stage_write(
                &mut f3.cumkv,
                0,
                ig_kernels::as_bytes(&seq_lens),
            )?;
        } else {
            let pin = &f3.pin;
            ig_kernels::h2d_async(&mut f3.cumq, 0, ig_kernels::as_bytes(&cumq), pin, f3.cumq_off)?;
            ig_kernels::h2d_async(
                &mut f3.cumkv,
                0,
                ig_kernels::as_bytes(&seq_lens),
                pin,
                f3.cumkv_off,
            )?;
        }
        // The batch lane is single-sequence per call; a mixed-seq batch would
        // need one page table per sequence, so refuse instead of half-covering.
        if seq.windows(2).any(|w| w[0] != w[1]) {
            return Err(
                "IG_PREFILL_PAGEROW_DEV: the device page-row batch requires ONE seq slot for all rows"
                    .into(),
            );
        }
        write_prefix_rows_dev(f3, b, topk, ring_cap, seq[0], &dp, defer_upload)?;
        f3.meta_sig = 0;
        f3.meta_b = 0;
    } else if elide {
        crate::batch_upload::note_elided();
    } else {
        let mut rows = vec![0i32; b * topk];
        let mut lens = vec![0i32; b];
        for i in 0..b {
            let row = &mut rows[i * topk..(i + 1) * topk];
            let n_vis = pk.fill_page_row_cap(seq[i], pos[i], dense_sel[i], row, ring_cap)?;
            lens[i] = n_vis as i32;
        }
        let mut cumq = vec![0i32; b + 1];
        let seq_lens: Vec<i32> = pos.iter().map(|&p| p as i32 + 1).collect();
        for i in 0..b {
            cumq[i + 1] = cumq[i] + 1;
        }
        if defer_upload && crate::batch_upload::on() {
            // A1: stage into the owner's pinned arena (one disjoint region per
            // upload), so the next layer's copy cannot overwrite bytes still in
            // flight and no drain is needed here; the caller drains once at the
            // chunk boundary.
            super::owner_ctx::OwnerStores::upload_stage_write(
                &mut f3.page,
                0,
                ig_kernels::as_bytes(&rows),
            )?;
            super::owner_ctx::OwnerStores::upload_stage_write(
                &mut f3.lens,
                0,
                ig_kernels::as_bytes(&lens),
            )?;
            super::owner_ctx::OwnerStores::upload_stage_write(
                &mut f3.cumq,
                0,
                ig_kernels::as_bytes(&cumq),
            )?;
            super::owner_ctx::OwnerStores::upload_stage_write(
                &mut f3.cumkv,
                0,
                ig_kernels::as_bytes(&seq_lens),
            )?;
            f3.meta_sig = crate::batch_upload::meta_signature(b, topk, ring_cap, seq, pos, dense_sel);
            f3.meta_b = b;
        } else {
            // 3. Upload: the four partitions ride the single pinned stage
            //    (`h2d_async` copies into the stage first, then queues the async
            //    H2D); overwrite safety comes from the trailing stream drain.
            let pin = &f3.pin;
            ig_kernels::h2d_async(&mut f3.page, 0, ig_kernels::as_bytes(&rows), pin, 0)?;
            ig_kernels::h2d_async(
                &mut f3.lens,
                0,
                ig_kernels::as_bytes(&lens),
                pin,
                f3.lens_off,
            )?;
            ig_kernels::h2d_async(
                &mut f3.cumq,
                0,
                ig_kernels::as_bytes(&cumq),
                pin,
                f3.cumq_off,
            )?;
            ig_kernels::h2d_async(
                &mut f3.cumkv,
                0,
                ig_kernels::as_bytes(&seq_lens),
                pin,
                f3.cumkv_off,
            )?;
            // Any other uploader's bytes are now gone: the resident proof only
            // ever covers what THIS function staged.
            f3.meta_sig = 0;
            f3.meta_b = 0;
        }
    }
    // Round five (host-only, L1 only): the call bracket's head ends HERE, after
    // the Q pack, the page-row build and the four staged uploads and before the
    // FMHA launch; the tail is the launch + unpack, closed by the caller with the
    // bracket's own closing stamp. One clock read per call, no event, no device
    // mark; unarmed/at L0a/no recorder it is two cached bool loads and a return.
    // It also no-ops when no call bracket is open, so a decode-side invocation
    // can never invent a split.
    crate::prefill_stage::attn_call_head();
    // 4. FMHA launch (batch=b; common parameter builder, sparse-MLA contract in [`fmha_launch`]).
    fmha_launch(
        f3,
        runner,
        pk,
        il,
        sliding_pool,
        f3.page.ptr() as *const i32,
        f3.lens.ptr() as *const i32,
        f3.cumkv.ptr() as *const i32,
        f3.cumq.ptr() as *const i32,
        b as i32,
        n_head,
        head_dim,
        sinks,
    )?;
    // 5. O unpack: per-row bf16 -> f32 heads rows, folded by the SAME plan the
    //    Q pack used (both directions need the same contiguity, so one decision
    //    covers both and a partial fold cannot happen).
    match lanes {
        crate::attn_row_lanes::RowLanes::Folded => {
            let c = crate::attn_row_lanes::folded_unpack(b, q_elems, heads_off);
            ig_kernels::unpack_bf16_at(heads, c.dst_off, &f3.o_bf16, c.src_off, c.n)?;
        }
        crate::attn_row_lanes::RowLanes::PerRow(_) => {
            for c in crate::attn_row_lanes::per_row_unpack(b, q_row, q_elems, heads_off) {
                ig_kernels::unpack_bf16_at(heads, c.dst_off, &f3.o_bf16, c.src_off, c.n)?;
            }
        }
    }
    // 6. Drain the per-thread stream (the single pinned stage's reuse barrier,
    //    step 8 of `fmha_attend_row`). A1 moves this step to the chunk boundary:
    //    every arena upload owns its own region, so the layers no longer have to
    //    drain before the next overwrite.
    if !(defer_upload && crate::batch_upload::on()) {
        ig_kernels::sync_per_thread()?;
    }
    Ok(())
}


/* ---- O2 f2b-2: page-table rows pre-written outside the graph + direct-read launch inside the graph ----
 * Item 2 of the graph-hostile-point rework: DenseTable persistent fixed-width page-table buffer,
 * pre-written outside the graph (vLLM persistent block table + TRT-LLM fixed-width index buffer pattern).
 * One graph per bucket per whole decode step (f2c wiring): FMHA inside the graph reads the persistent per-layer
 * page-table rows/lens directly, with no h2d, no host build, no sync -- graph-capture compatible (sync primitives
 * lose their node semantics inside a graph; see the ig_kernels CAPTURING contract).
 * The non-graph path is unaffected (fmha_attend_row/batch unchanged, page table/meta via inline H2D). */

/// Layer offset of the persistent per-layer page-table rows (i32 elements): `il x batch_max x sparse_topk`.
#[inline]
pub(super) fn page_rows_layer_off(il: usize, batch_max: usize, topk: usize) -> usize {
    il * batch_max * topk
}

/// Layer offset of the persistent per-layer lens rows (i32 elements): `il x batch_max`.
#[inline]
pub(super) fn lens_rows_layer_off(il: usize, batch_max: usize) -> usize {
    il * batch_max
}

/// O2 f2b-2: pre-write page-table rows outside the graph (single layer, batch=1; used by the E1/fallback graph path). The host
/// builds this layer's `[sparse_topk]` page-table row + `sparse_topk_lens` and writes them asynchronously into the persistent
/// per-layer buffer (`f3.page_rows` layer offset / `f3.lens_rows` layer offset);
/// cumq/cumkv are shared per step (pos does not change across layers; idempotent overwrite). Drains the stream at the end
/// (pinned stage reuse barrier, same as step 8 of fmha_attend_row). The launch inside the graph is read directly by
/// [`fmha_emit_grabbed`].
pub(super) fn fmha_prewrite_layer(
    f3: &mut F3Ctx,
    pk: &Dsv4PagedKv,
    il: usize,
    seq: u32,
    pos: u32,
    dense_sel: &[u32],
) -> Result {
    // Stage-2 round-2 A1: this writer overwrites the shared step-level meta
    // buffers, so it voids any resident proof the batch elision holds. Clearing
    // up front is the conservative direction: a later error leaves the proof
    // void rather than stale.
    f3.meta_sig = 0;
    f3.meta_b = 0;
    debug_assert!(
        il < f3.n_layers as usize,
        "prewrite layer {il} >= {}",
        f3.n_layers
    );
    let topk = f3.sparse_topk as usize;
    let mut row = vec![0i32; topk];
    let n_vis = pk.fill_page_row(seq, pos, dense_sel, &mut row)?;
    let pin = &f3.pin;
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk);
    let llen = lens_rows_layer_off(il, f3.batch_max as usize);
    ig_kernels::h2d_async(
        &mut f3.page_rows,
        lrow * 4,
        ig_kernels::as_bytes(&row),
        pin,
        0,
    )?;
    let lens: [i32; 1] = [n_vis as i32];
    let cumq: [i32; 2] = [0, 1];
    let seq_lens: [i32; 1] = [pos as i32 + 1];
    ig_kernels::h2d_async(
        &mut f3.lens_rows,
        llen * 4,
        ig_kernels::as_bytes(&lens),
        pin,
        f3.lens_off,
    )?;
    ig_kernels::h2d_async(
        &mut f3.cumq,
        0,
        ig_kernels::as_bytes(&cumq),
        pin,
        f3.cumq_off,
    )?;
    ig_kernels::h2d_async(
        &mut f3.cumkv,
        0,
        ig_kernels::as_bytes(&seq_lens),
        pin,
        f3.cumkv_off,
    )?;
    ig_kernels::sync_per_thread()?;
    Ok(())
}

/// O2 f2b-2: pre-write page-table rows outside the graph (batch version, used by the E2 B2' graph path; batch = number of runs
/// in the block). The host builds the whole `[b][sparse_topk]` page-table rows + `[b]` lens +
/// cumq/cumkv and writes them asynchronously into the persistent per-layer buffer at the layer offset (b <= batch_max).
/// Drains the stream at the end (pinned stage reuse barrier).
pub(super) fn fmha_prewrite_batch(
    f3: &mut F3Ctx,
    pk: &Dsv4PagedKv,
    il: usize,
    seqs: &[u32],
    poss: &[u32],
    dense_sels: &[&[u32]],
) -> Result {
    // Stage-2 round-2 A1: this writer overwrites the shared step-level meta
    // buffers, so it voids any resident proof the batch elision holds. Clearing
    // up front is the conservative direction: a later error leaves the proof
    // void rather than stale.
    f3.meta_sig = 0;
    f3.meta_b = 0;
    debug_assert!(
        il < f3.n_layers as usize,
        "prewrite layer {il} >= {}",
        f3.n_layers
    );
    let b = seqs.len();
    debug_assert!(b > 0 && b as u32 <= f3.batch_max);
    let topk = f3.sparse_topk as usize;
    let mut rows = vec![0i32; b * topk];
    let mut lens = vec![0i32; b];
    for i in 0..b {
        let row = &mut rows[i * topk..(i + 1) * topk];
        let n_vis = pk.fill_page_row(seqs[i], poss[i], dense_sels[i], row)?;
        lens[i] = n_vis as i32;
    }
    let mut cumq = vec![0i32; b + 1];
    let seq_lens: Vec<i32> = poss.iter().map(|&p| p as i32 + 1).collect();
    for i in 0..b {
        cumq[i + 1] = cumq[i] + 1;
    }
    let pin = &f3.pin;
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk);
    let llen = lens_rows_layer_off(il, f3.batch_max as usize);
    ig_kernels::h2d_async(
        &mut f3.page_rows,
        lrow * 4,
        ig_kernels::as_bytes(&rows),
        pin,
        0,
    )?;
    ig_kernels::h2d_async(
        &mut f3.lens_rows,
        llen * 4,
        ig_kernels::as_bytes(&lens),
        pin,
        f3.lens_off,
    )?;
    ig_kernels::h2d_async(
        &mut f3.cumq,
        0,
        ig_kernels::as_bytes(&cumq),
        pin,
        f3.cumq_off,
    )?;
    ig_kernels::h2d_async(
        &mut f3.cumkv,
        0,
        ig_kernels::as_bytes(&seq_lens),
        pin,
        f3.cumkv_off,
    )?;
    ig_kernels::sync_per_thread()?;
    Ok(())
}

/// A10 (Stage-2 S-4): multi-row page-table prewrite for the prefill sub-chunk
/// graph -- the t-token generalisation of [`fmha_prewrite_layer`]. One call
/// per (layer, sub-chunk), outside the capture; the recorded body emits one
/// [`fmha_emit_grabbed`] per token with row = token index. Writes the same
/// persistent per-layer buffers (page_rows / lens_rows) the decode graph
/// prewrites, plus the shared [t+1] cumq / [t] seq_lens prefixes.
pub(super) fn fmha_prewrite_prefill(
    f3: &mut F3Ctx,
    pk: &Dsv4PagedKv,
    il: usize,
    pos0: u32,
    dense_sels: &[&[u32]],
) -> Result {
    // Stage-2 round-2 A1: this writer overwrites the shared step-level meta
    // buffers, so it voids any resident proof the batch elision holds. Clearing
    // up front is the conservative direction: a later error leaves the proof
    // void rather than stale.
    f3.meta_sig = 0;
    f3.meta_b = 0;
    debug_assert!(
        il < f3.n_layers as usize,
        "prewrite layer {il} >= {}",
        f3.n_layers
    );
    let t = dense_sels.len();
    debug_assert!(
        t > 0 && t as u32 <= f3.batch_max,
        "prefill prewrite t={t} batch_max={}",
        f3.batch_max
    );
    let topk = f3.sparse_topk as usize;
    let mut rows = vec![0i32; t * topk];
    let mut lens = vec![0i32; t];
    for (i, sel) in dense_sels.iter().enumerate() {
        let row = &mut rows[i * topk..(i + 1) * topk];
        let n_vis = pk.fill_page_row(0, pos0 + i as u32, sel, row)?;
        lens[i] = n_vis as i32;
    }
    let seq_lens: Vec<i32> = (0..t).map(|i| pos0 as i32 + i as i32 + 1).collect();
    let mut cumq = vec![0i32; t + 1];
    for i in 0..t {
        cumq[i + 1] = cumq[i] + 1;
    }
    let pin = &f3.pin;
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk);
    let llen = lens_rows_layer_off(il, f3.batch_max as usize);
    ig_kernels::h2d_async(
        &mut f3.page_rows,
        lrow * 4,
        ig_kernels::as_bytes(&rows),
        pin,
        0,
    )?;
    ig_kernels::h2d_async(
        &mut f3.lens_rows,
        llen * 4,
        ig_kernels::as_bytes(&lens),
        pin,
        f3.lens_off,
    )?;
    ig_kernels::h2d_async(&mut f3.cumq, 0, ig_kernels::as_bytes(&cumq), pin, f3.cumq_off)?;
    ig_kernels::h2d_async(
        &mut f3.cumkv,
        0,
        ig_kernels::as_bytes(&seq_lens),
        pin,
        f3.cumkv_off,
    )?;
    ig_kernels::sync_per_thread()?;
    Ok(())
}

/// O2 f2b-2: FMHA launch inside the graph (single-layer direct-read mode) -- the page table/meta have already been written by the pre-write outside the graph
/// ([`fmha_prewrite_layer`]) into the persistent per-layer buffer; this function only launches
/// Q pack -> fmha -> O unpack: no h2d, no host build, no sync -- graph-capture
/// compatible (sync primitives lose their node semantics inside a graph).
///
/// A10 (Stage-2 S-4): `row` selects the row inside the layer's persistent
/// slice. The decode graph passes 0 (one token); the prefill sub-chunk graph
/// passes the token index, whose page row / lens / seq_lens / cumq were
/// prewritten by [`fmha_prewrite_prefill`] outside the recorded region.
#[allow(clippy::too_many_arguments)]
pub(super) fn fmha_emit_grabbed(
    f3: &mut F3Ctx,
    runner: &ig_kernels::FmhaRunner,
    pk: &Dsv4PagedKv,
    il: usize,
    row: usize,
    q_src: &DeviceBuf,
    q_off: usize,
    heads: &mut DeviceBuf,
    heads_off: usize,
    sinks: &DeviceBuf,
    n_head: u32,
    head_dim: u32,
) -> Result {
    debug_assert!(
        il < f3.n_layers as usize,
        "grab layer {il} >= {}",
        f3.n_layers
    );
    debug_assert!(
        row < f3.batch_max as usize,
        "grab row {row} >= batch_max {}",
        f3.batch_max
    );
    let topk = f3.sparse_topk as usize;
    let q_elems = (n_head * head_dim) as usize;
    ig_kernels::pack_bf16_at(&mut f3.q_bf16, 0, q_src, q_off, q_elems as u32)?;
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk) + row * topk;
    let llen = lens_rows_layer_off(il, f3.batch_max as usize) + row;
    // A10: per-row meta pointers (batch = 1 per emitted token). The prefill
    // prewrite writes t rows plus a [t+1] cumq / [t] seq_lens prefix, so row r
    // reads its own slice at the same base offsets the decode path uses.
    let cumq_row = unsafe { (f3.cumq.ptr() as *const u8).add(row * 4) } as *const i32;
    let cumkv_row = unsafe { (f3.cumkv.ptr() as *const u8).add(row * 4) } as *const i32;
    fmha_launch(
        f3,
        runner,
        pk,
        il,
        &pk.layers[il].swa,
        unsafe { (f3.page_rows.ptr() as *const u8).add(lrow * 4) } as *const i32,
        unsafe { (f3.lens_rows.ptr() as *const u8).add(llen * 4) } as *const i32,
        cumkv_row,
        cumq_row,
        1,
        n_head,
        head_dim,
        sinks,
    )?;
    ig_kernels::unpack_bf16_at(heads, heads_off, &f3.o_bf16, 0, q_elems as u32)?;
    Ok(())
}

/// A2.10 5-4/5-5: emit the in-graph compaction of one layer's page-row dense
/// half against the device indexer mask (`rt.allowed`), then rewrite that
/// layer's `sparse_topk_lens` to `SWA_WINDOW + n_selected`. The kernel
/// reproduces the eager masked branch order (ascending logical row), so a
/// captured replay and the eager fallback build the same page row.
///
/// 5-5: the live mask width comes from the `rows` device scalar (written
/// outside the capture, so the recorded graph is width-independent) and the
/// scan is bounded by the constant `cap` (`rt.allowed` capacity); `dense_tab`
/// is the shared logical-row -> physical-block table uploaded by the prewrite.
pub(super) fn fmha_page_row_compact(
    f3: &mut F3Ctx,
    il: usize,
    allowed: &DeviceBuf,
    dense_tab: &DeviceBuf,
    rows: &DeviceBuf,
    cap: u32,
    // Long-context attribution (measurement only, default off): per-layer
    // [4] u64 accumulator (scanned rows / candidate rows / kernel ns /
    // launches) published by the kernel; None keeps the default launch.
    ctr: Option<(&mut DeviceBuf, usize)>,
    // S4-lite-C2 (default off): <= 1 launches the historical single-thread
    // kernel; > 1 launches the block-parallel kernel with that many threads.
    threads: u32,
) -> Result {
    debug_assert!(il < f3.n_layers as usize, "compact layer {il} >= {}", f3.n_layers);
    let topk = f3.sparse_topk;
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk as usize);
    let llen = lens_rows_layer_off(il, f3.batch_max as usize);
    ig_kernels::paged_row_mask_compact(
        &mut f3.page_rows,
        lrow * 4,
        allowed,
        dense_tab,
        rows,
        cap,
        SWA_WINDOW,
        topk,
        &mut f3.lens_rows,
        llen * 4,
        ctr,
        threads,
    )?;
    Ok(())
}

/// Cell-4 S1 (routing P1): merged topk-indices -> page-row dense-half write
/// for one layer, launched instead of the mask compaction on the
/// IG_ROUTE_P1=1 lane. Same preconditions and the same dense-half / lens /
/// counter side effects as [`fmha_page_row_compact`]; the u8 mask is never
/// built and the top-k index set is consumed directly (see
/// cuda/routing_p1.cu for the bitwise equivalence contract with the
/// scatter + compact pair).
pub(super) fn fmha_page_row_write_indices(
    f3: &mut F3Ctx,
    il: usize,
    indices: &DeviceBuf,
    dense_tab: &DeviceBuf,
    rows: &DeviceBuf,
    cap: u32,
    top_k: u32,
    // Long-context attribution (measurement only, default off): the same
    // per-layer [4] u64 accumulator the compaction kernel folds, so the
    // layer-table columns stay populated on the P1 lane.
    ctr: Option<(&mut DeviceBuf, usize)>,
) -> Result {
    debug_assert!(il < f3.n_layers as usize, "route p1 layer {il} >= {}", f3.n_layers);
    let topk = f3.sparse_topk;
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk as usize);
    let llen = lens_rows_layer_off(il, f3.batch_max as usize);
    ig_kernels::route_p1_write(
        &mut f3.page_rows,
        lrow * 4,
        indices,
        dense_tab,
        rows,
        cap,
        SWA_WINDOW,
        topk,
        top_k,
        &mut f3.lens_rows,
        llen * 4,
        ctr,
    )?;
    Ok(())
}

/// O2 f2b-2: FMHA launch inside the graph (batch direct-read mode, used by the E2 B2' graph path). Precondition:
/// [`fmha_prewrite_batch`] has written this layer's persistent rows. q pack / o unpack are expanded
/// per seq (same as [`fmha_attend_batch`]), no h2d/no sync.
#[allow(clippy::too_many_arguments)]
pub(super) fn fmha_emit_batch_grabbed(
    f3: &mut F3Ctx,
    runner: &ig_kernels::FmhaRunner,
    pk: &Dsv4PagedKv,
    il: usize,
    q_src: &DeviceBuf,
    q_off: &[usize],
    heads: &mut DeviceBuf,
    heads_off: &[usize],
    sinks: &DeviceBuf,
    n_head: u32,
    head_dim: u32,
) -> Result {
    debug_assert!(
        il < f3.n_layers as usize,
        "grab layer {il} >= {}",
        f3.n_layers
    );
    let b = q_off.len();
    debug_assert!(b > 0 && b as u32 <= f3.batch_max);
    let topk = f3.sparse_topk as usize;
    let q_elems = (n_head * head_dim) as usize;
    let q_row = q_elems * 2;
    for (i, &off) in q_off.iter().enumerate() {
        ig_kernels::pack_bf16_at(&mut f3.q_bf16, i * q_row, q_src, off, q_elems as u32)?;
    }
    let lrow = page_rows_layer_off(il, f3.batch_max as usize, topk);
    let llen = lens_rows_layer_off(il, f3.batch_max as usize);
    fmha_launch(
        f3,
        runner,
        pk,
        il,
        &pk.layers[il].swa,
        unsafe { (f3.page_rows.ptr() as *const u8).add(lrow * 4) } as *const i32,
        unsafe { (f3.lens_rows.ptr() as *const u8).add(llen * 4) } as *const i32,
        f3.cumkv.ptr() as *const i32,
        f3.cumq.ptr() as *const i32,
        b as i32,
        n_head,
        head_dim,
        sinks,
    )?;
    for (i, &off) in heads_off.iter().enumerate() {
        ig_kernels::unpack_bf16_at(heads, off, &f3.o_bf16, i * q_row, q_elems as u32)?;
    }
    Ok(())
}

/* ---- K2-5b F2: Comp5bCtx -- host-side context of the three vendored compression kernels --------
 * Porting discipline (dev rule: port whenever possible, do not hand-roll -- do not invent structures upstream does not have).
 * This structure is 100% ported; the blueprint is /tmp/tf/ (TRT-LLM DeepSeek-V4 backend), and each section
 * is annotated with its upstream source:
 *
 * | Component | Upstream blueprint | Ported surface |
 * | -- | -- | -- |
 * | Metadata buffer family | metadata.py __post_init__ L107-183 | Separate per-ratio buffers, names/shapes in one-to-one correspondence (new_comp_kv_lens / cu_new_comp_kv / past_kv_lens / compressed_position_ids / compressed_mask) -- no single blob split into segments |
 * | Batch-level buffers | metadata.py L94-104 (cu_seq_lens) + L273-282 (cached_token_lens) + L630-632 (kv_lens = cached + seq_lens) | Same as left; upstream device addition -> computed on our host + h2d |
 * | Per-step metadata | metadata.py prepare() L542-643 + prepare_compressed_kv_metadata L645-707 | prepare_step: called once per step outside the layer loop -- "one H2D per step, reused by all layers" is guaranteed by the call site (same structure as upstream), **no dedup cache structure** |
 * | kv_lens formula | _compute_per_ratio_kv_lens L752-778 | Formula identical line by line (compressed_kv_lens L766-767 is written but not consumed by forward -- indexer-only, outside the 5b scope, no buffer) |
 * | ctx position_ids | _compute_ctx_compressed_position_ids L876-907 | General searchsorted formula, ported to host element by element |
 * | gen position_ids | _compute_gen_compressed_position_ids L806-844 | General formula (output_offset = cu_new_comp_kv[num_ctx], L694-697; serial/decode batch = the num_ctx=0 special case, no separate specialized path) |
 * | mask | _compute_compressed_mask L846-874 | General searchsorted formula, ported to host element by element |
 * | dense block table | prepare_for_block_tables L311-327 (copy_batch_compress_block_tables copies everything every step) | upload_dense_bt uploads everything every step; row order = batch order (consistent with the kv_lens/cu_seq batch order, a precondition for postprocess batch_idx addressing); data source = 5a DenseTable (Q3.3 "reuse directly" decision), unallocated columns -1 (BAD_PAGE_INDEX semantics) |
 * | Pool geometry | cache_manager.py get_attn_dim/get_token_bytes L60-132 + _estimate_swa_cache_size L159-212 | COMPRESSOR_KV/SCORE: state_dim = coff*head_dim, f32 |
 * | Sliding-window block table | copy_batch_sliding_block_tables (cache_manager.py L1351-1366: dst.fill_(BAD_PAGE_INDEX) every step + per-batch-row copy) + forward L178-179/L209-210/L233-234 ([:nc]/[nc:] slices) | upload_sliding_bt uploads [max_seq, mb] in full every step; row = [slot; mb] (Q3.2 extreme form of one wrapping physical block per seq: slot id = physical block id, any absolute log block -> this seq's block, wrapping within the block by pos % page); row order = batch order. kv/score use the same table twice (upstream has two tables because block ids differ in the shared large pool; our independent pools use the same slot layout, so contents are identical) |
 * | cos_sin table | mla_kernels.inc mla_rope_yarn/ramp/corr_dims L29-58 (formula transcribed bit for bit, same source as S12 dsv4_rope_tail) + rotary_embedding.py L40-41 ([max_pos, 2, rot/2] layout) | build_cos_sin |
 * | Four-step launch flow | compressor.py forward L132-313 | dsv4.rs F2.2b wiring: fused GEMM (L197 F.linear) -> prefill_reduction (L203-221) / paged_kv_compress (L223-244) -> postprocess_scatter (L293-313), launch argument list aligned item by item with forward | */

/// `IG_COMP_LEGACY=1` -> B side (S12 comp_step + 5a bf16_row adapter).
/// Orthogonal to `IG_ATTN_LEGACY`.
pub(super) fn comp_legacy() -> bool {
    std::env::var_os("IG_COMP_LEGACY").is_some()
}

/// Per-layer compressor state pool pair (COMPRESSOR_KV | COMPRESSOR_SCORE).
/// Geometry copied from cache_manager.get_attn_dim (state_dim = coff*head_dim) +
/// _estimate_swa_cache_size (sliding-window span = coff*compress_ratio) +
/// test create_paged_cache ([blocks, page, state_dim]): page takes the whole window width
/// coff*cr, one physical block per seq -- the in-block offset pos % page of absolute position pos naturally
/// wraps around (the simplest equivalent of the upstream sliding-window pool allocating only window-span memory per request; the 1-block extreme form of the Q3.2
/// decision "a small fixed number of blocks per seq + ring reclaim").
struct Comp5bPool {
    kv: DeviceBuf,   // [max_seq, page, state_dim] f32
    score: DeviceBuf,
    /// Layer index of this pool (aligned with the dsv4.rs layer loop)
    layer: u32,
    ratio: u32,
}

/// pinned staging + dev single-buffer pair -- our counterpart of upstream metadata.py `get_empty` (dev) +
/// `torch.empty_like(..., pin_memory=prefer_pinned())` (host staging)
/// (h2d_async + pinned; same semantics as upstream `copy_(non_blocking=True)`,
/// following the host data-path primitive discipline).
pub(super) struct MdBuf {
    stage: DeviceBuf,
    pub(super) dev: DeviceBuf,
}

impl MdBuf {
    fn alloc(bytes: usize) -> Result<Self> {
        Ok(Self {
            stage: DeviceBuf::alloc_pinned(bytes)?,
            dev: DeviceBuf::alloc(bytes)?,
        })
    }

    /// Full upload (fixed-capacity buffer, per-step data <= capacity).
    fn upload(&mut self, bytes: &[u8]) -> Result {
        Ok(ig_kernels::h2d_async(
            &mut self.dev,
            0,
            bytes,
            &self.stage,
            0,
        )?)
    }

    /// Zero-copy view at a byte offset into the dev buffer -- our launch-surface counterpart of upstream tensor slicing
    /// (`buf[num_contexts:]` / `buf[:num_contexts]`, compressor.py
    /// forward L209-215/L224-238).
    fn view(&self, off: usize, len: usize) -> DeviceBuf {
        DeviceBuf::from_dev_ptr(
            unsafe { (self.dev.ptr() as *const u8).add(off) as *mut std::ffi::c_void },
            len,
        )
    }

    /// i32 prefix view (`buf[:n]` slice -- n is the number of i32 elements).
    fn view_to(&self, n: usize) -> DeviceBuf {
        self.view(0, n * 4)
    }

    /// i32 row-offset view (`buf[row:]` slice -- row is the i32 element offset, total
    /// is the total element count).
    fn view_from(&self, row: usize, total: usize) -> DeviceBuf {
        self.view(row * 4, (total - row) * 4)
    }
}

/// Per-ratio per-step compression metadata -- **the buffer family ports metadata.py __post_init__
/// L107-183** (names/shapes in one-to-one correspondence; i32 fixed capacity, only the prefix is used per step):
/// - `new_comp_kv_lens [max_seq]` ← new_comp_kv_lens_cuda L107-116
/// - `cu_new_comp_kv [max_seq+1]` ← cu_new_comp_kv_cuda L119-128
/// - `past_kv_lens [max_seq]` ← past_kv_lens_cuda L143-152
/// - `compressed_position_ids [max_comp]` ← compressed_position_ids_cuda
///   L155-164 (upstream lazily sizes by max_num_tokens; we use the tight upper bound
///   max_tok/r + max_seq + 1 = upper bound of total, same semantics)
/// - `compressed_mask [max_comp] u8` ← compressed_mask_cuda L168-183
/// (compressed_kv_lens L131-140 is not consumed by forward -- indexer-only, not allocated.)
/// Stage-2 S0: per-ratio capacity of the per-step compressed-row emitters
/// (`compressed_position_ids` / `compressed_mask` / `comp_out`), in rows.
///
/// Upper bound of `prepare_step`'s `total`: the ctx leg contributes at most
/// `ceil(chunk/r)` rows and the gen leg at most `max_seq` reserved rows, plus
/// one for the head. `max_tok` is the comp row basis (`comp5b_rows()` in
/// dsv4.rs), so this scales with the prefill step width -- that is the whole
/// point of S0. Regression-guarded by `comp5b_max_comp_covers_chunk_rows`.
pub fn comp5b_max_comp(max_tok: u32, max_seq: u32, r: u32) -> u32 {
    max_tok.div_ceil(r.max(1)) + max_seq + 1
}

pub(super) struct Comp5bMd {
    pub(super) new_comp_kv_lens: MdBuf,
    pub(super) cu_new_comp_kv: MdBuf,
    pub(super) past_kv_lens: MdBuf,
    pub(super) compressed_position_ids: MdBuf,
    pub(super) compressed_mask: MdBuf,
    /// host mirror: new_comp_kv_lens (filled by prepare_step -- same source as the wiring-side n_comp
    /// step / span n_new and the uploaded value; the only holder of the L604/L772 formula).
    pub(super) new_comp_host: Vec<i32>,
    /// host mirror: cu_new_comp_kv (output row offset of the span launch = cu_new[bi]).
    pub(super) cu_new_host: Vec<i32>,
    /// host int: num_total_compressed_tokens[r] (L611-623, number of kv_comp rows
    /// = ctx segment + reserved gen segment).
    pub(super) total: u32,
    /// host int: max_ctx_compressed_tokens[r] (L614-616, the max_outputs argument of prefill_
    /// reduction).
    pub(super) max_ctx: u32,
    /// F5.4-R4: batch size b of prepare_step (the bsz argument of postProcess).
    /// The per-req rescatter of rollback needs the whole-batch bsz.
    pub(super) bsz: u32,
    /// Stage-2 S0: capacity of `compressed_position_ids`/`compressed_mask`
    /// in rows (= `max_comp`). `prepare_step` asserts the emitted row count
    /// against it and fails loud with a named error instead of letting
    /// `h2d_async` abort on "async h2d out of range".
    pub(super) max_comp: u32,
}

impl Comp5bMd {
    fn alloc(max_seq: u32, max_comp: u32) -> Result<Self> {
        Ok(Self {
            new_comp_kv_lens: MdBuf::alloc(max_seq as usize * 4)?,
            cu_new_comp_kv: MdBuf::alloc((max_seq + 1) as usize * 4)?,
            past_kv_lens: MdBuf::alloc(max_seq as usize * 4)?,
            compressed_position_ids: MdBuf::alloc(max_comp as usize * 4)?,
            compressed_mask: MdBuf::alloc(max_comp as usize)?,
            new_comp_host: Vec::new(),
            cu_new_host: Vec::new(),
            total: 0,
            max_ctx: 0,
            bsz: 0,
            max_comp,
        })
    }

    /// cu_kv_comp prefix view for the ctx leg -- `cu_new_comp_kv[:num_contexts+1]`
    /// (forward L215).
    pub(super) fn cu_new_comp_to(&self, n_req: u32) -> DeviceBuf {
        self.cu_new_comp_kv.view_to(n_req as usize + 1)
    }

    /// cu_kv_comp row-offset view for the gen leg -- `cu_new_comp_kv[num_contexts:]`
    /// (forward L238; max_seq+1 elements in total).
    pub(super) fn cu_new_comp_from(&self, row: u32, max_seq: u32) -> DeviceBuf {
        self.cu_new_comp_kv.view_from(row as usize, max_seq as usize + 1)
    }
}

/// K2-5b vendored compression chain context (geometry + metadata + transfer buffers).
/// The three launch methods (paged_compress/prefill_reduction/postprocess) are assembled on the dsv4.rs
/// side (same structure as compressor.py forward: the module holds weights, metadata holds geometry).
pub(super) struct Comp5bCtx {
    /// Per-comp-layer state pool pairs (same structure as cache_manager.get_buffers(layer_idx,
    /// COMPRESSOR_KV/SCORE) -- independent pool arrays per layer, shared block-id mapping).
    pools: Vec<Comp5bPool>,
    /// Deduplicated ascending ratio set (same structure as metadata.py compress_ratio_set / _compress_
    /// ratios_sorted -- deterministic iteration order).
    ratios: Vec<u32>,
    /// Per-ratio sliding-window state block table [max_seq, mb] i32 (MdBuf: staging + dev)
    /// -- the per-step batch-layout upload form of upstream sliding_block_tables (metadata.py L229-241)
    /// (copy_batch_sliding_block_tables L1351-1366). Row = the sliding-window physical block ids of the
    /// seq in the batch; in our extreme form of one wrapping physical block per seq it is
    /// [slot; mb] (slot id = block id).
    sliding_bt: Vec<MdBuf>,
    max_blocks: Vec<u32>,
    /// yarn cos_sin table [max_kv, 2, rot_dim/2] f32 (rotary_embedding.py
    /// L40-41 layout; formula transcribed bit for bit from mla_rope_yarn -- see build_cos_sin).
    cos_sin: DeviceBuf,
    /// Per-ratio fused GEMM output [max_tok, 2*state_dim] f32
    /// (the single-GEMM surface of compressor.py L197 `F.linear(x, wkv_gate.weight)`).
    kv_score: Vec<DeviceBuf>,
    /// Per-ratio reduction output [max_comp, head_dim] bf16 (kv_comp,
    /// preallocated reuse of compressor.py L200 `torch.empty(total, head_dim)`).
    comp_out: Vec<DeviceBuf>,
    /// Per-ratio per-step metadata (Comp5bMd, the upstream L107-183 buffer family).
    meta: Vec<Comp5bMd>,
    /// cu_seq_lens [max_seq+1] i32 (metadata.py L94-104, batch-level, shared across
    /// ratios; the cu_seq_lens argument of prefill/paged). Contents by form:
    /// layout A (input rows contiguous in batch order): cumsum(seq_lens) (upstream L556-560);
    /// layout B (run form, input rows in original row order): decode-leg row-offset table =
    /// [gen run r0 sequence, tail] (marked by cu_starts=true).
    cu_seq_lens: MdBuf,
    /// Per-ctx-span small table pair [0, len, 0, n_new] 4 x i32 (in-segment offsets for the per-span
    /// launch of the prefill leg -- the span base is shifted by kv_score_off, so row addressing returns to an in-segment
    /// origin of 0: first half = cu_seq_lens [0,len], second half = cu_kv_comp [0,n_new]).
    cu2: MdBuf,
    /// Marks cu_seq_lens as currently being a row-start table (layout B) -- the basis for slicing the decode-leg view
    /// (layout A view_from(nc) / layout B whole table).
    cu_starts: bool,
    /// cached_token_lens [max_seq] i32 (metadata.py L273-282; the cached_tokens argument of prefill_
    /// reduction = length already cached before this step).
    cached_token_lens: MdBuf,
    /// kv_lens [max_seq] i32 (host-computed equivalent of metadata.py L630-632
    /// `cached + seq_lens`; full length after the step, argument of the gen leg).
    kv_lens: MdBuf,
    head_dim: u32,
    rot_dim: u32,
    /// Allocated capacities (used by the matches rebuild check).
    max_seq: u32,
    max_tok: u32,
    max_kv: u32,
    /// dense pool block table of postProcess `[max_seq, bt_cap] i32`
    /// (same structure as compress_block_tables, metadata.py L243-257: [max_seqs,
    /// max_blocks_per_seq]). tokens_per_block=1 (5a dense pool P1 row
    /// layout). **Fully uploaded every step** (same structure as upstream prepare_for_block_tables L311-327
    /// copy_batch_compress_block_tables); data source = 5a DenseTable,
    /// unallocated columns -1 (BAD_PAGE_INDEX).
    bt_dense: DeviceBuf,
    bt_stage: DeviceBuf,
    /// bt_dense row width = per-seq dense logical row capacity (ctx/min_ratio+2).
    bt_cap: u32,
}

/// state_dim = coff * head_dim (cache_manager.get_attn_dim: COMPRESSOR_KV/
/// SCORE row = state_factor * head_dim; coff = 2 if ratio==4, is_overlap_
/// compressor / params.py L53-54).
pub(super) fn comp5b_coff(ratio: u32) -> u32 {
    if ratio == 4 {
        2
    } else {
        1
    }
}

/// F5.4-R4: capture/snapshot D2D copy (same meaning as r4_copy in dsv4.rs). Defaults to
/// async (enqueue only, FIFO-ordered on the same stream as the kernels); `IG_R4_SYNCCOPY=1` falls back to the synchronous
/// `copy_d2d` -- the first version drained the pipeline per layer per seq, the root cause of the 15.5x verify regression.
fn r4_copy(
    dst: &mut DeviceBuf,
    dst_off: usize,
    src: &DeviceBuf,
    src_off: usize,
    bytes: usize,
) -> Result {
    if std::env::var("IG_R4_SYNCCOPY").ok().as_deref() == Some("1") {
        Ok(ig_kernels::copy_d2d(dst, dst_off, src, src_off, bytes)?)
    } else {
        Ok(ig_kernels::copy_d2d_async(dst, dst_off, src, src_off, bytes)?)
    }
}

impl Comp5bCtx {
    /// On-demand geometry rebuild check (same structure as paged_kv_ensure -- rebuild only when insufficient).
    fn matches(
        &self,
        max_seq: u32,
        max_tok: u32,
        max_kv: u32,
        layer_ratios: &[u32],
        head_dim: u32,
        rot_dim: u32,
        bt_cap: u32,
    ) -> bool {
        self.head_dim == head_dim
            && self.rot_dim == rot_dim
            && self.bt_cap >= bt_cap
            && self.max_seq >= max_seq
            && self.max_tok >= max_tok
            && self.max_kv >= max_kv
            && self.pools.len() == layer_ratios.iter().filter(|&&r| r != 0).count()
            && self.pools.iter().map(|p| (p.layer, p.ratio)).eq(
                layer_ratios
                    .iter()
                    .enumerate()
                    .filter(|(_, &r)| r != 0)
                    .map(|(il, &r)| (il as u32, r)),
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        max_seq: u32,
        max_tok: u32,
        max_kv: u32,
        layer_ratios: &[u32],
        head_dim: u32,
        rot_dim: u32,
        bt_cap: u32,
        rope: &ig_kernels::RopeCfg,
    ) -> Result<Self> {
        let mut ratios: Vec<u32> = layer_ratios
            .iter()
            .copied()
            .filter(|&r| r != 0)
            .collect::<std::collections::BTreeSet<u32>>()
            .into_iter()
            .collect();
        ratios.sort_unstable();
        let mut pools = Vec::new();
        let mut sliding_bt = Vec::new();
        let mut max_blocks_v = Vec::new();
        let mut kv_score = Vec::new();
        let mut comp_out = Vec::new();
        let mut meta = Vec::new();
        for &r in &ratios {
            let coff = comp5b_coff(r);
            let state_dim = coff * head_dim;
            let page = coff * r; // whole sliding-window width = page (single wrapping block)
            let mb = max_kv.div_ceil(page);
            // Sliding-window block table [max_seq, mb] i32 -- fully uploaded every step by upload_sliding_bt
            // (same structure as upstream copy_batch_sliding_block_tables); only allocated at construction.
            sliding_bt.push(MdBuf::alloc(max_seq as usize * mb as usize * 4)?);
            max_blocks_v.push(mb);
            // kv_score [max_tok, 2*state_dim] f32; comp_out [max_comp, hd]
            // bf16. max_comp = upper bound of total = ctx segment (<= max_tok/r) + gen
            // reserve (<= max_seq) + 1 leftover window (upper bound of upstream num_total_compressed_
            // tokens L599-624).
            let max_comp = comp5b_max_comp(max_tok, max_seq, r);
            kv_score.push(DeviceBuf::alloc(max_tok as usize * (2 * state_dim) as usize * 4)?);
            comp_out.push(DeviceBuf::alloc(max_comp as usize * head_dim as usize * 2)?);
            // Metadata buffer family (same structure as the separate upstream L107-183 buffers).
            meta.push(Comp5bMd::alloc(max_seq, max_comp)?);
        }
        // Per-layer state pools (independent arrays per layer, shared block-id mapping -- Q3.3).
        for (il, &r) in layer_ratios.iter().enumerate() {
            if r == 0 {
                continue;
            }
            let coff = comp5b_coff(r);
            let state_dim = coff * head_dim;
            let page = coff * r;
            let bytes = max_seq as usize * page as usize * state_dim as usize * 4;
            pools.push(Comp5bPool {
                kv: DeviceBuf::alloc(bytes)?,
                score: DeviceBuf::alloc(bytes)?,
                layer: il as u32,
                ratio: r,
            });
        }
        let cos_sin = Self::build_cos_sin(max_kv, rot_dim, rope)?;
        let bt_bytes = max_seq as usize * bt_cap as usize * 4;
        Ok(Self {
            pools,
            ratios,
            sliding_bt,
            max_blocks: max_blocks_v,
            cos_sin,
            kv_score,
            comp_out,
            meta,
            cu_seq_lens: MdBuf::alloc((max_seq + 1) as usize * 4)?,
            // F5.4-R4: cu2 extended to 6 x i32 -- after [0,len,cu_new_start,cu_new_end]
            // append [kv_len, cached] (explicit absolute window base for span replay; does not rewrite
            // the shared kv_lens/cached_token_lens).
            cu2: MdBuf::alloc(24)?,
            cu_starts: false,
            cached_token_lens: MdBuf::alloc(max_seq as usize * 4)?,
            kv_lens: MdBuf::alloc(max_seq as usize * 4)?,
            head_dim,
            rot_dim,
            max_seq,
            max_tok,
            max_kv,
            bt_dense: DeviceBuf::alloc(bt_bytes)?,
            // Full-upload staging = whole table size (whole table h2d every step, same as upstream copy_batch_
            // compress_block_tables full copy).
            bt_stage: DeviceBuf::alloc_pinned(bt_bytes)?,
            bt_cap,
        })
    }

    /// yarn cos_sin table [max_pos, 2, rot_dim/2] f32 -- **host transcribes bit for bit
    /// mla_rope_tail_kernel/rope_yarn/rope_ramp/
    /// rope_corr_dims of mla_kernels.inc (L29-58, L126-136)** (same formula as S12 dsv4_rope_tail;
    /// the only remaining cross-check difference is evaluation order of table lookup vs chained expansion -- the F1 P7 parity anchor
    /// quantified rel-angle < 1e-5). Table layout = rotary_embedding.py L40-41
    /// `reshape(max_positions, 2, -1)` (postProcess contract: row = [cos half |
    /// sin half], table lookup in compressorKernels postProcess L1438-1470).
    fn build_cos_sin(
        max_pos: u32,
        rot_dim: u32,
        r: &ig_kernels::RopeCfg,
    ) -> Result<DeviceBuf> {
        let half = (rot_dim / 2) as usize;
        let mut tbl = vec![0f32; max_pos as usize * 2 * half];
        // corr_dims (mla_rope_corr_dims L34-44):
        let (c0, c1) = if r.ext_factor != 0.0 {
            let denom = 2.0f32 * r.freq_base.ln();
            let f_fast = rot_dim as f32
                * (r.n_ctx_orig as f32 / (r.beta_fast * 2.0 * std::f32::consts::PI)).ln()
                / denom;
            let f_slow = rot_dim as f32
                * (r.n_ctx_orig as f32 / (r.beta_slow * 2.0 * std::f32::consts::PI)).ln()
                / denom;
            (
                f_fast.floor().max(0.0),
                f_slow.ceil().min(rot_dim as f32 - 1.0),
            )
        } else {
            (0.0, 0.0)
        };
        for pos in 0..max_pos as usize {
            for pair in 0..half {
                let i0 = 2 * pair; // dimension index (ramp uses i0/2, mla_rope_ramp L30)
                // theta_extrap (L131-132):
                let theta_extrap =
                    pos as f32 * r.freq_base.powf(-(i0 as f32) / rot_dim as f32);
                // mla_rope_yarn (L46-58):
                let theta_interp = r.freq_scale * theta_extrap;
                let mut theta = theta_interp;
                let mut mscale = r.attn_factor;
                if r.ext_factor != 0.0 {
                    let y = ((i0 as f32) / 2.0 - c0) / (c1 - c0).max(0.001);
                    let ramp = 1.0 - y.clamp(0.0, 1.0);
                    let mix = ramp * r.ext_factor;
                    theta = theta_interp * (1.0 - mix) + theta_extrap * mix;
                    mscale *= 1.0 + 0.1 * (1.0f32 / r.freq_scale).ln();
                }
                let base = pos * 2 * half;
                tbl[base + pair] = theta.cos() * mscale;
                tbl[base + half + pair] = theta.sin() * mscale;
            }
        }
        Ok(DeviceBuf::from_f32(&tbl)?)
    }

    fn ratio_idx(&self, ratio: u32) -> Result<usize> {
        self.ratios
            .iter()
            .position(|&r| r == ratio)
            .ok_or_else(|| format!("comp5b: ratio {ratio} not in ctx ratios").into())
    }

    /// State pool (addressed by layer).
    fn pool(&mut self, layer: u32) -> Result<&mut Comp5bPool> {
        self.pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool").into())
    }

    /// reset at the start of every generation: zero the state pools (the zeros initial state of upstream
    /// test create_paged_cache; score needs no -inf -- reduction happens only once the window is full, and it is skipped when the prev half window is insufficient,
    /// the prev_start>=0 gate in compressorKernels.cu L451). Metadata and the dense block table
    /// are fully rewritten every step (same structure as upstream prepare), so no cross-step state needs clearing.
    fn reset(&mut self) -> Result {
        for p in &mut self.pools {
            let (nk, ns) = (p.kv.bytes(), p.score.bytes());
            ig_kernels::zero(&mut p.kv, nk)?;
            ig_kernels::zero(&mut p.score, ns)?;
        }
        Ok(())
    }

    /// Per-step metadata preparation -- **ports the compression metadata section of metadata.py prepare()
    /// (L542-643) + prepare_compressed_kv_metadata (L645-707)**. Called once
    /// per step, **outside** the layer loop (same structure as the upstream batch-level prepare entry -- "one
    /// H2D per step, reused by all layers" is guaranteed by the call site; no dedup cache structure).
    ///
    /// Form mapping (our three forms -> upstream num_contexts/num_generations batch semantics,
    /// ctx requests first, gen after -- the upstream batch layout):
    /// - serial (B=1) / decode batch (B=n): num_ctx=0, ngt=1;
    /// - ctx run (B=1 prefill): single element, num_ctx=1, ngt=0 (gen segment skipped).
    ///
    /// Parameters (upstream L545-550/L587-590):
    /// - `kv_lens`: full length per seq after the step (upstream kv_lens = cached + seq_lens);
    /// - `cached`: length already cached before the step per seq (cached_token_lens);
    /// - `gen_starts`: kv_score input row starts of the gen runs (**layout B**, run
    ///   form -- input rows keep their original order, ctx/gen runs interleave within the block; decode-leg row
    ///   addressing = absolute r0, cu_seq_lens uploads [r0 sequence, tail]). Empty = layout A
    ///   (serial/decode batch -- input rows are contiguous in batch order, the upstream cumsum form).
    pub(super) fn prepare_step(
        &mut self,
        kv_lens: &[u32],
        cached: &[u32],
        num_ctx: u32,
        ngt: u32,
        gen_starts: &[u32],
    ) -> Result<()> {
        let b = kv_lens.len();
        let nc = num_ctx as usize;
        let ng = b - nc;
        assert_eq!(cached.len(), b, "comp5b: kv_lens/cached len mismatch");
        // cu_seq_lens:
        // - layout A (L556-560): seq_lens = kv_lens - cached, cumsum with a leading 0;
        // - layout B: decode-leg row-offset table = [gen run r0 sequence, tail] (tail =
        //   any monotonic value >= the end of the last row, consumed only by padding out-of-range blocks).
        if gen_starts.is_empty() {
            self.cu_starts = false;
            let mut cu_seq = vec![0i32; b + 1];
            let mut acc = 0i32;
            for i in 0..b {
                acc += (kv_lens[i] - cached[i]) as i32;
                cu_seq[i + 1] = acc;
            }
            self.cu_seq_lens.upload(ig_kernels::as_bytes(&cu_seq))?;
        } else {
            assert_eq!(gen_starts.len(), ng, "comp5b: gen_starts/ng mismatch");
            self.cu_starts = true;
            let mut cu_seq = vec![0i32; ng + 1];
            for (i, &s) in gen_starts.iter().enumerate() {
                cu_seq[i] = s as i32;
            }
            *cu_seq.last_mut().unwrap() = i32::MAX; // tail: padding out-of-range sentinel
            self.cu_seq_lens.upload(ig_kernels::as_bytes(&cu_seq))?;
        }
        // cached_token_lens (L552-554) + kv_lens (host-computed equivalent of L630-632).
        let cached_i32: Vec<i32> = cached.iter().map(|&x| x as i32).collect();
        let kv_lens_i32: Vec<i32> = kv_lens.iter().map(|&x| x as i32).collect();
        self.cached_token_lens
            .upload(ig_kernels::as_bytes(&cached_i32))?;
        self.kv_lens.upload(ig_kernels::as_bytes(&kv_lens_i32))?;
        // Per-ratio function family (upstream prepare_compressed_kv_metadata L669-707
        // order: per_ratio_kv_lens -> ctx position_ids -> gen position_ids ->
        // mask; upstream loops over ratio inside each function, here each section is inlined inside a loop over ratio -- equivalent).
        for (ri, &r) in self.ratios.iter().enumerate() {
            let cr = r as i64;
            // -- _compute_per_ratio_kv_lens (L765-778): past_kv =
            //    cached//cr; new_comp = kv_lens//cr - past_kv; cu_new =
            //    cumsum(new_comp) with a leading 0.
            let past_kv: Vec<i32> = cached_i32.iter().map(|&c| (c as i64 / cr) as i32).collect();
            let new_comp: Vec<i32> = kv_lens_i32
                .iter()
                .zip(cached_i32.iter())
                .map(|(&k, &c)| (k as i64 / cr - c as i64 / cr) as i32)
                .collect();
            let mut cu_new = vec![0i32; b + 1];
            let mut acc = 0i32;
            for i in 0..b {
                acc += new_comp[i];
                cu_new[i + 1] = acc;
            }
            // -- num_total / max_ctx (L599-624): ctx segment = cu_new[nc], gen
            //    segment = ng * ceil(ngt/cr) (reserved row budget); max_ctx = max
            //    (new_comp[:nc]) (nc=0 -> 0, the L617-624 decode-only branch).
            let ctx_total = cu_new[nc] as u32;
            let gen_total = (ng as u64 * ngt.div_ceil(r) as u64) as u32;
            let total = ctx_total + gen_total;
            let max_ctx = new_comp[..nc].iter().copied().max().unwrap_or(0).max(0) as u32;
            // -- compressed_position_ids [total] (compact row-index space).
            let mut pos_ids = vec![0i32; total as usize];
            // ctx segment (L896-906): ctx_req = searchsorted(ctx_cu[1:], idx,
            //    right) (the first segment whose prefix > idx); ctx_offset = idx -
            //    ctx_cu[req]; pos = (past_kv[req] + ctx_offset) * cr.
            for idx in 0..ctx_total as i32 {
                let mut req = 0usize;
                while req < nc && cu_new[req + 1] <= idx {
                    req += 1;
                }
                let off = idx - cu_new[req];
                pos_ids[idx as usize] = (past_kv[req] + off) * cr as i32;
            }
            // gen segment (L830-844): output_offset = cu_new[nc] (L694-697,
            //    decode-only = 0); req = searchsorted(cu_new, out_idx,
            //    right) - 1 clamp [nc, b-1] -- cu_new[0]=0 <= out_idx always holds,
            //    so the terminal req of the while loop is exactly searchsorted-1 (the req with the largest cu_new[req]
            //    <= out_idx), **no further subtraction**; in the reserved padding segment req overflows
            //    -> b-1, the position value is meaningless and masked out -- same formula upstream);
            //    pos = (past_kv[req] + off_in_req) * cr.
            if ngt > 0 && ng > 0 {
                let output_offset = cu_new[nc];
                for j in 0..gen_total as i32 {
                    let output_idx = output_offset + j;
                    let mut req = 0usize;
                    while req < b && cu_new[req + 1] <= output_idx {
                        req += 1;
                    }
                    let req = req.clamp(nc, b - 1);
                    let off = output_idx - cu_new[req];
                    pos_ids[(output_offset + j) as usize] =
                        (past_kv[req] + off) * cr as i32;
                }
            }
            // -- compressed_mask (L865-874): seq_idx = searchsorted(cu[1:],
            //    idx, right) clamp b-1; off = idx - cu[seq_idx]; mask =
            //    off < new_comp[seq_idx] (padding rows always have off >= new_comp --
            //    the compact layout is self-consistent).
            let mut mask = vec![0u8; total as usize];
            for idx in 0..total as i32 {
                let mut s = 0usize;
                while s < b && cu_new[s + 1] <= idx {
                    s += 1;
                }
                let s = s.min(b - 1);
                let off = idx - cu_new[s];
                mask[idx as usize] = u8::from(off < new_comp[s]);
            }
            // Stage-2 S0: the per-step comp row count is chunk-driven
            // (`total = (pos+t)/r - pos/r` for the ctx leg), so it grows with the
            // prefill step width, not with the batch. The capacity is sized by
            // `comp5b_rows()` (dsv4.rs); assert it here so a mis-sized knob fails
            // loud with a named error instead of aborting inside `h2d_async`
            // ("async h2d out of range") or writing past `kv_score` (device
            // out of bounds).
            if total > self.meta[ri].max_comp {
                return Err(format!(
                    "comp5b: ratio {r} needs {total} compressed rows per step but the lane is sized for {} (max_tok {} / r + max_seq {} + 1); raise the prefill row basis instead of overrunning it",
                    self.meta[ri].max_comp, self.max_tok, self.max_seq
                )
                .into());
            }
            let m = &mut self.meta[ri];
            m.new_comp_kv_lens
                .upload(ig_kernels::as_bytes(&new_comp))?;
            m.cu_new_comp_kv.upload(ig_kernels::as_bytes(&cu_new))?;
            m.past_kv_lens.upload(ig_kernels::as_bytes(&past_kv))?;
            m.compressed_position_ids
                .upload(ig_kernels::as_bytes(&pos_ids))?;
            m.compressed_mask.upload(&mask)?;
            // host mirrors (consumed by the wiring-side n_comp step / span output row offsets,
            // same source as the uploaded values -- the only holder of the L107/L119 formulas).
            m.new_comp_host = new_comp;
            m.cu_new_host = cu_new;
            m.total = total;
            m.max_ctx = max_ctx;
            m.bsz = b as u32; // F5.4-R4: whole-batch bsz for the rollback postprocess rescatter
        }
        Ok(())
    }

    /* ---- Launch-side accessors (consumed by the dsv4.rs wiring -- argument lists aligned item by item with compressor.py
     * forward: ctx leg prefill_reduction L203-221 / gen leg
     * paged_kv_compress L223-244 / postProcess L293-313). ---- */

    /// Per-layer state pool pair (COMPRESSOR_KV | SCORE) -- mutable launch surface.
    pub(super) fn pool_pair(&mut self, layer: u32) -> Result<(&mut DeviceBuf, &mut DeviceBuf)> {
        let p = self
            .pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        Ok((&mut p.kv, &mut p.score))
    }

    /// fused GEMM output surface (kv_score [max_tok, 2*state_dim] f32).
    pub(super) fn kv_score_mut(&mut self, ratio: u32) -> Result<&mut DeviceBuf> {
        let ri = self.ratio_idx(ratio)?;
        Ok(&mut self.kv_score[ri])
    }

    /// Reduction output (comp_out [max_comp, head_dim] bf16) -- postprocess input.
    pub(super) fn comp_out(&mut self, ratio: u32) -> Result<&mut DeviceBuf> {
        let ri = self.ratio_idx(ratio)?;
        Ok(&mut self.comp_out[ri])
    }

    /// Full per-step upload of the sliding-window state block table -- **ports copy_batch_sliding_block_tables
    /// (cache_manager.py L1351-1366: `dst.fill_(BAD_PAGE_INDEX)` + per-batch-row
    /// copy)**. `slots[seq]` = state pool slot id of the seq-th request in the batch (row order =
    /// batch order, consistent with kv_lens/cu_seq_lens); row contents = [slot; mb] --
    /// the extreme form of one wrapping physical block per seq (slot id = physical block id, any absolute log block ->
    /// this seq's block, wrapping within the block by pos % page). kv/score use the same table twice (upstream's two
    /// tables differ because physical block ids differ in the shared large pool; our independent pools use the same slot layout, so contents are identical).
    pub(super) fn upload_sliding_bt(&mut self, slots: &[u32]) -> Result {
        debug_assert!(slots.len() <= self.max_seq as usize, "comp5b: sliding bt overflow");
        // The table row *content* is the KV slot, which the compression kernel
        // uses as the compressor-pool block index; a slot past max_seq is a device
        // OOB. Fail fast here instead (Q4-715: a slot >= batch_max() overflowed a
        // pool sized by batch_max() while the slot space is IG_POOL_SLOTS).
        for &slot in slots {
            if slot >= self.max_seq {
                return Err(format!(
                    "comp5b: kv slot {slot} >= max_seq {} (comp5b slot space must cover IG_POOL_SLOTS; see comp5b_slot_space)",
                    self.max_seq
                )
                .into());
            }
        }
        for (ri, &mb) in self.max_blocks.iter().enumerate() {
            let w = mb as usize;
            let mut t = vec![-1i32; self.max_seq as usize * w];
            for (s, &slot) in slots.iter().enumerate() {
                t[s * w..(s + 1) * w].fill(slot as i32);
            }
            self.sliding_bt[ri].upload(ig_kernels::as_bytes(&t))?;
        }
        Ok(())
    }

    /// Sliding-window block table prefix view + block count -- ctx leg `block_table_kv_state
    /// [:num_contexts]` (forward L209-210; n rows = n*mb i32s).
    pub(super) fn block_table_prefix(&self, ratio: u32, n: u32) -> Result<(DeviceBuf, u32)> {
        let ri = self.ratio_idx(ratio)?;
        let mb = self.max_blocks[ri] as usize;
        Ok((self.sliding_bt[ri].view_to(n as usize * mb), self.max_blocks[ri]))
    }

    /// Sliding-window block table row-offset view + block count -- gen leg `block_table_kv_state
    /// [num_contexts:]` (forward L233-234; row offset = row x row width).
    pub(super) fn block_table_suffix(&self, ratio: u32, row: u32) -> Result<(DeviceBuf, u32)> {
        let ri = self.ratio_idx(ratio)?;
        let mb = self.max_blocks[ri] as usize;
        Ok((
            self.sliding_bt[ri].view_from(row as usize * mb, self.max_seq as usize * mb),
            self.max_blocks[ri],
        ))
    }

    /// cu_seq_lens (batch-level, L214 full; the gen leg's `[num_contexts:]` is sliced by
    /// `cu_seq_lens_from`).
    pub(super) fn cu_seq_lens(&self) -> &MdBuf {
        &self.cu_seq_lens
    }

    /// cu_seq_lens row-offset view -- gen leg `cu_seq_lens_cuda[num_contexts:]`
    /// (forward L237).
    pub(super) fn cu_seq_lens_from(&self, row: u32) -> DeviceBuf {
        self.cu_seq_lens.view_from(row as usize, self.max_seq as usize + 1)
    }

    /// cached_token_lens (L213 ctx leg `[:num_contexts]` prefix).
    pub(super) fn cached_token_lens_to(&self, n: u32) -> DeviceBuf {
        self.cached_token_lens.view_to(n as usize)
    }

    /// kv_lens prefix view -- ctx leg `kv_lens[:num_contexts]` (forward L212).
    pub(super) fn kv_lens_to(&self, n: u32) -> DeviceBuf {
        self.kv_lens.view_to(n as usize)
    }

    /// kv_lens row-offset view -- gen leg `kv_lens[num_contexts:]`
    /// (forward L224).
    pub(super) fn kv_lens_from(&self, row: u32) -> DeviceBuf {
        self.kv_lens.view_from(row as usize, self.max_seq as usize)
    }

    /// yarn cos_sin table (table-lookup input of postprocess).
    pub(super) fn cos_sin(&self) -> &DeviceBuf {
        &self.cos_sin
    }

    /// Full upload of the dense block table -- **ports prepare_for_block_tables (metadata.py
    /// L311-327: copy_batch_compress_block_tables copies everything every step)**.
    /// `rows[seq]` = that seq's dense logical block id sequence (data source = 5a
    /// DenseTable, Q3.3 "reuse directly" decision); unallocated columns -1 (BAD_PAGE_INDEX
    /// semantics -- postProcess only reads block ids of rows valid in compressed_mask).
    pub(super) fn upload_dense_bt(&mut self, rows: &[Vec<u32>]) -> Result {
        let w = self.bt_cap as usize;
        let mut t = vec![-1i32; self.max_seq as usize * w];
        for (s, row) in rows.iter().enumerate() {
            debug_assert!(row.len() <= w, "comp5b: dense block table row overflow");
            for (l, &blk) in row.iter().enumerate() {
                t[s * w + l] = blk as i32;
            }
        }
        Ok(ig_kernels::h2d_async(
            &mut self.bt_dense,
            0,
            ig_kernels::as_bytes(&t),
            &self.bt_stage,
            0,
        )?)
    }

    /// block_offsets of postProcess (whole dense block table surface) + row width
    /// (forward L306 block_table + max_blocks_per_seq).
    pub(super) fn bt_dense(&mut self) -> (&mut DeviceBuf, u32) {
        (&mut self.bt_dense, self.bt_cap)
    }

    /// Per-ratio metadata (launch-surface field access: md.new_comp_kv_lens.dev etc.;
    /// slice views in the Comp5bMd methods -- forward L188-192/L247/L274-275/L303-307).
    pub(super) fn md(&self, ratio: u32) -> Result<&Comp5bMd> {
        let ri = self.ratio_idx(ratio)?;
        Ok(&self.meta[ri])
    }

    /* ---- forward four-step launch flow (compressor.py L132-321 ported argument by argument).
     * fused GEMM (L197 `F.linear`) is on the dsv4.rs layer compute side (single GEMM over the concatenated kv_w/gate_w
     * weights, eval_dsv4_layer branch), output written to the kv_score_mut(ratio)
     * surface; the three methods below = ctx leg L203-221 / gen leg L223-244 / postProcess
     * L293-313 -- the argument slicing rules ([:nc] / [nc:] / full / [req] row) are concentrated
     * here, so the three form wirings pass only the per-form differences. ---- */

    /// ctx-leg batch form -- **ports forward L203-221** (`compressor_prefill_
    /// reduction`: nc ctx requests, kv_score input rows contiguous in batch order). Dedicated to the ctx run
    /// form (B=1 prefill): kv_score_off=0, nc=1. Argument list:
    /// kv_score[:num_ctx_tokens]->kv_score+off; paged_kv/score_state->pools;
    /// block_table[:nc]->sliding-window table prefix; kv_comp->comp_out; kv_lens[:nc]->
    /// prefix; cached_token_lens[:nc]->FFI start_pos; cu_seq_lens->whole table
    /// (L214 full); cu_new_comp_kv[:nc+1]->prefix; max_ctx_comp_kv_
    /// lens->md.max_ctx (L192).
    pub(super) fn emit_prefill_batch(
        &mut self,
        layer: u32,
        ratio: u32,
        ape: &DeviceBuf,
        kv_score_off: usize,
        nc: u32,
    ) -> Result {
        let ri = self.ratio_idx(ratio)?;
        let page = comp5b_coff(ratio) * ratio;
        let max_out = self.meta[ri].max_ctx as i32;
        // L209-215 slice views ([:num_contexts] prefix family) -- taken first (&self),
        // the pool borrow (&mut pools) comes after (field-level disjoint).
        let (bt, mb) = self.block_table_prefix(ratio, nc)?;
        let kvl = self.kv_lens_to(nc);
        let sp = self.cached_token_lens_to(nc);
        let cu_new = self.meta[ri].cu_new_comp_to(nc);
        let cu_seq = self.cu_seq_lens.view_to(self.max_seq as usize + 1);
        let p = self
            .pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        Ok(ig_kernels::comp_prefill_reduction(
            &self.kv_score[ri],
            kv_score_off,
            ape,
            &mut p.kv,
            &mut p.score,
            &bt,
            &mut self.comp_out[ri],
            &kvl,
            &sp,
            &cu_seq,
            &cu_new,
            nc as i32,
            page as i32,
            mb as i32,
            self.head_dim as i32,
            ratio as i32,
            max_out,
        )?)
    }

    /// ctx-leg run form per span -- **span adaptation of L203-221** (E1 whole-segment
    /// deviation: input rows keep their original order and ctx/gen runs interleave, so the batch-order contiguity assumption breaks ->
    /// launch per span. The span row segment start is shifted by `kv_score_off` + the cu2 in-segment small table
    /// + the req row slice, so row addressing returns to an in-segment origin of 0; the kernel formula surface matches the batch form parameter by parameter
    /// -- cu_seq_lens=[0,len], batch=1, max_outputs=n_new. Output row
    /// offset = **starting at cu_new[req] in compact space** (kernel L854 output_offset
    /// = cu_kv_comp[0]) -- multiple spans launched in sequence each write their cu_new segment of comp_out,
    /// and postProcess consumes the whole batch at once (L1340 binary search in the same space).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_prefill_span(
        &mut self,
        layer: u32,
        ratio: u32,
        ape: &DeviceBuf,
        kv_score_off: usize,
        req: u32,
        len: u32,
        n_new: u32,
    ) -> Result {
        let ri = self.ratio_idx(ratio)?;
        let mb = self.max_blocks[ri];
        let page = comp5b_coff(ratio) * ratio;
        // cu2 in-segment small table: first half = cu_seq_lens [0, len] (input row segment starts at 0,
        // base kv_score_off); second half = cu_kv_comp [cu_new[req],
        // cu_new[req]+n_new] (compact output row segment, same source as the prepare_step host
        // mirror).
        let out_off = self.meta[ri].cu_new_host[req as usize];
        let cu2 = [0i32, len as i32, out_off, out_off + n_new as i32];
        self.cu2.upload(ig_kernels::as_bytes(&cu2))?;
        let cu_seq = self.cu2.view(0, 8);
        let cu_new = self.cu2.view(8, 8);
        // req row slices (kv_lens[req] = that seq's full length after the step -- absolute window base;
        // cached_token_lens[req] = cached before the segment; req row of the sliding-window block table).
        let kvl = self.kv_lens.view(req as usize * 4, 4);
        let sp = self.cached_token_lens.view(req as usize * 4, 4);
        let bt = self.sliding_bt[ri].view(req as usize * mb as usize * 4, mb as usize * 4);
        let p = self
            .pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        Ok(ig_kernels::comp_prefill_reduction(
            &self.kv_score[ri],
            kv_score_off,
            ape,
            &mut p.kv,
            &mut p.score,
            &bt,
            &mut self.comp_out[ri],
            &kvl,
            &sp,
            &cu_seq,
            &cu_new,
            1,
            page as i32,
            mb as i32,
            self.head_dim as i32,
            ratio as i32,
            n_new as i32,
        )?)
    }

    /// gen leg -- **ports forward L223-244** (`compressor_paged_kv_compress`
    /// -- full kv_score (L226-227 not sliced, rows addressed through the cu table) + the [nc:] slice
    /// family; next_n = gen tokens in this step). The three forms are unified: serial/decode batch
    /// nc=0 layout A (cu_seq_lens = cumsum batch-order table); run form layout B
    /// (cu_seq_lens = gen_starts row-start table -- uploaded by prepare_step; the whole table
    /// is the gen-leg view, and the L237 slice semantics are implied by the row-start table).
    pub(super) fn emit_paged(
        &mut self,
        layer: u32,
        ratio: u32,
        ape: &DeviceBuf,
        nc: u32,
        ng: u32,
        next_n: u32,
    ) -> Result {
        let ri = self.ratio_idx(ratio)?;
        let page = comp5b_coff(ratio) * ratio;
        // [num_contexts:] row-offset slice family of L224/233-234/238:
        let (bt, mb) = self.block_table_suffix(ratio, nc)?;
        let kvl = self.kv_lens_from(nc);
        let cu_new = self.meta[ri].cu_new_comp_from(nc, self.max_seq);
        // L237 `cu_seq_lens_cuda[num_contexts:]` -- suffix slice for layout A;
        // whole table for layout B (gen_starts, ng+1 elements).
        let cu_seq = if self.cu_starts {
            self.cu_seq_lens.view_to(ng as usize + 1)
        } else {
            self.cu_seq_lens_from(nc)
        };
        let p = self
            .pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        Ok(ig_kernels::comp_paged_compress(
            &self.kv_score[ri],
            0,
            ape,
            &mut p.kv,
            &mut p.score,
            &bt,
            &mut self.comp_out[ri],
            &kvl,
            &cu_seq,
            &cu_new,
            ng as i32,
            page as i32,
            mb as i32,
            self.head_dim as i32,
            ratio as i32,
            next_n as i32,
        )?)
    }

    /// postProcess -- **ports forward L246-313** (`compressor_postprocess_
    /// scatter`: RMSNorm + table-lookup RoPE + dense pool scatter, once for the whole batch).
    /// rms_weight/rms_eps = compressor.norm (layer weights, passed in by the wiring side);
    /// kv_cache = 5a dense pool; start_pos = past_kv_lens[:bsz] (L247);
    /// position_ids/compressed_mask = [:total_tokens] prefix (L274-275);
    /// num_comp_tokens = new_comp_kv_lens[:bsz] (L191), cu_new_comp_kv
    /// full (L304); kv_out/quant/scale, footer-scale and Hadamard are all off
    /// (production form, pinned at the FFI surface).
    pub(super) fn emit_postprocess(
        &mut self,
        ratio: u32,
        rms_weight: &DeviceBuf,
        rms_eps: f32,
        kv_cache: &mut DeviceBuf,
        bsz: u32,
    ) -> Result {
        let ri = self.ratio_idx(ratio)?;
        let m = &self.meta[ri];
        let total = m.total as usize;
        // L274-275/L303-307 slice views:
        let pos_ids = m.compressed_position_ids.view_to(total);
        let mask = m.compressed_mask.view(0, total);
        let num_comp = m.new_comp_kv_lens.view_to(bsz as usize);
        let cu_new = m.cu_new_comp_kv.view_to(self.max_seq as usize + 1);
        let start_pos = m.past_kv_lens.view_to(bsz as usize);
        let (bt, cap) = (&self.bt_dense, self.bt_cap);
        Ok(ig_kernels::comp_postprocess_scatter(
            &self.comp_out[ri],
            rms_weight,
            rms_eps,
            &self.cos_sin,
            &pos_ids,
            (self.head_dim - self.rot_dim) as i32,
            self.rot_dim as i32,
            kv_cache,
            &num_comp,
            &cu_new,
            &start_pos,
            bt,
            &mask,
            bsz as i32,
            self.head_dim as i32,
            cap as i32,
            total as i32,
        )?)
    }

    /* ---- F5.4-R4 rollback O(1) (B2-single): per-seq pool snapshot/restore +
     * span/postprocess replay variants with len=a (O(1) rollback). ---- */

    /// Per-seq pool slot bytes = page*state_dim*4 (page=coff*ratio,
    /// state_dim=coff*head_dim).
    fn slot_bytes(p: &Comp5bPool, head_dim: u32) -> usize {
        comp5b_slot_bytes(p.ratio, head_dim)
    }

    /// pre-verify snapshot: copy the raw kv/score row blocks of slot in this layer's pool
    /// (one page*state_dim f32 each). After rollback restores, replay by a.
    pub(super) fn snapshot_slot(&self, layer: u32, slot: u32) -> Result<(DeviceBuf, DeviceBuf)> {
        let p = self
            .pools
            .iter()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        debug_assert!(slot < self.max_seq, "comp5b: snapshot slot out of range");
        let bytes = Self::slot_bytes(p, self.head_dim);
        let off = slot as usize * bytes;
        // Do not drain the stream: snapshots are taken in bulk in dspark_checkpoint (before the forward pass),
        // FIFO-ordered on the same stream as the following verify kernels; the sync_per_thread of copy_d2d
        // would drain the pipeline per layer per seq (root cause of the first version's 15.5x regression).
        let copy = |src: &DeviceBuf| -> Result<DeviceBuf> {
            let mut c = DeviceBuf::alloc(bytes)?;
            r4_copy(&mut c, 0, src, off, bytes)?;
            Ok(c)
        };
        Ok((copy(&p.kv)?, copy(&p.score)?))
    }

    /// O4-PR3(2b): copy the donor slot's KV/SCORE pool segments to the recipient slot (same-buffer D2D,
    /// per layer pool). `off = slot*slot_bytes` (same geometry as `snapshot_slot`).
    /// Called in the same batch as the SWA window, forming the complete boundary-state share.
    #[allow(dead_code)]
    pub(super) fn share_slot(&mut self, donor: u32, recipient: u32) -> Result {
        if donor == recipient {
            return Err("comp5b: share_slot donor == recipient".into());
        }
        debug_assert!(
            donor < self.max_seq && recipient < self.max_seq,
            "comp5b: share_slot slot out of range (donor {donor}, recipient {recipient}, max_seq {})",
            self.max_seq
        );
        for p in &mut self.pools {
            let bytes = Self::slot_bytes(p, self.head_dim);
            let (d, r) = (
                comp5b_slot_off(donor, bytes),
                comp5b_slot_off(recipient, bytes),
            );
            ig_kernels::copy_within(&mut p.kv, r, d, bytes)?;
            ig_kernels::copy_within(&mut p.score, r, d, bytes)?;
        }
        Ok(())
    }

    /// Restore the pre-verify pool slot (first step of rollback, before the len=a replay).
    pub(super) fn restore_slot(
        &mut self,
        layer: u32,
        slot: u32,
        kv: &DeviceBuf,
        sc: &DeviceBuf,
    ) -> Result {
        let head_dim = self.head_dim;
        let p = self
            .pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        debug_assert!(slot < self.max_seq, "comp5b: restore slot out of range");
        let bytes = Self::slot_bytes(p, head_dim);
        let off = slot as usize * bytes;
        // Enqueue only: the replay kernels follow on the same stream right after the restore, no host-visible sync needed.
        r4_copy(&mut p.kv, off, kv, 0, bytes)?;
        r4_copy(&mut p.score, off, sc, 0, bytes)?;
        Ok(())
    }

    /// ctx-leg span replay variant -- the same
    /// prefillReductionKernel as emit_prefill_span, but:
    /// - input projections come from an explicit kv_score buffer (the verify projection rows captured by rollback,
    ///   row 0 = start of the accepted prefix r0; emit_prefill_span reads the internal shared kv_score);
    /// - kv_len/cached are passed explicitly (rollback uses committed+a / committed,
    ///   without rewriting the shared kv_lens/cached_token_lens);
    /// - output rows are still written at cu_new_host[req] (compact space, same address as verify).
    /// The remaining arguments (cu_seq=[0,len], batch=1, max_outputs=n_new, sliding-window block table
    /// req row) match emit_prefill_span bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_prefill_span_prefix(
        &mut self,
        layer: u32,
        ratio: u32,
        ape: &DeviceBuf,
        kv_score: &DeviceBuf,
        kv_score_off: usize,
        req: u32,
        len: u32,
        n_new: u32,
        kv_len: i32,
        cached: i32,
    ) -> Result {
        let ri = self.ratio_idx(ratio)?;
        let mb = self.max_blocks[ri];
        let page = comp5b_coff(ratio) * ratio;
        let out_off = self.meta[ri].cu_new_host[req as usize];
        // cu2 = [cu_seq: 0,len | cu_new: out,out+n_new | kv_len,cached]
        let cu2 = [
            0i32,
            len as i32,
            out_off,
            out_off + n_new as i32,
            kv_len,
            cached,
        ];
        self.cu2.upload(ig_kernels::as_bytes(&cu2))?;
        let cu_seq = self.cu2.view(0, 8);
        let cu_new = self.cu2.view(8, 8);
        let kvl = self.cu2.view(16, 4);
        let sp = self.cu2.view(20, 4);
        let bt = self.sliding_bt[ri].view(req as usize * mb as usize * 4, mb as usize * 4);
        let p = self
            .pools
            .iter_mut()
            .find(|p| p.layer == layer)
            .ok_or_else(|| format!("comp5b: layer {layer} has no pool"))?;
        Ok(ig_kernels::comp_prefill_reduction(
            kv_score,
            kv_score_off,
            ape,
            &mut p.kv,
            &mut p.score,
            &bt,
            &mut self.comp_out[ri],
            &kvl,
            &sp,
            &cu_seq,
            &cu_new,
            1,
            page as i32,
            mb as i32,
            self.head_dim as i32,
            ratio as i32,
            n_new as i32,
        )?)
    }

    /// postProcess replay variant -- after truncating this req's new_comp_kv_lens to
    /// n_new(a), rescatter with the whole verify batch bsz (rows of the other seqs are rewritten idempotently,
    /// no side effects; windows of the restored seq beyond the prefix are truncated by the num_outputs gate
    /// and not treated as visible).
    pub(super) fn emit_postprocess_prefix(
        &mut self,
        ratio: u32,
        rms_weight: &DeviceBuf,
        rms_eps: f32,
        kv_cache: &mut DeviceBuf,
        req: u32,
        n_new: u32,
    ) -> Result {
        let ri = self.ratio_idx(ratio)?;
        {
            let md = &mut self.meta[ri];
            md.new_comp_host[req as usize] = n_new as i32;
            let bytes = n_new.to_le_bytes();
            ig_kernels::h2d_async(
                &mut md.new_comp_kv_lens.dev,
                req as usize * 4,
                &bytes,
                &md.new_comp_kv_lens.stage,
                0,
            )?;
        }
        let bsz = self.meta[ri].bsz;
        self.emit_postprocess(ratio, rms_weight, rms_eps, kv_cache, bsz)
    }

    /* ---- K2-5b F3 readback probes (k25bf@210734 K25BF_FAIL: wrong compressed row contents):
     * A/B in the same run dump the reduction output / postProcess output / state pools /
     * position_ids, and the diff structure separates the causes (diff in all dims = wrong reduction input / diff in the tail rot_dim =
     * wrong rope table / all zeros = wrong block-table addressing). Enabled by IG_COMP_PROBE=1, carried by the TF leg. ---- */

    /// probe: the first `rows` rows of comp_out (bf16 -> f32).
    pub(super) fn probe_comp_out(&self, ratio: u32, rows: u32) -> Result<Vec<f32>> {
        let ri = self.ratio_idx(ratio)?;
        let n = rows as usize * self.head_dim as usize;
        let mut b = vec![0u8; n * 2];
        self.comp_out[ri].read(0, &mut b)?;
        Ok(b
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect())
    }

    /// probe: the first `rows` rows of the state pools (one each for kv/score, f32; sliding-window page 0 = token 0..).
    pub(super) fn probe_pool(
        &self,
        layer: u32,
        ratio: u32,
        rows: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let p = self
            .pools
            .iter()
            .find(|p| p.layer == layer && p.ratio == ratio)
            .ok_or("comp5b: layer/ratio has no pool")?;
        let n = rows as usize * 2 * self.head_dim as usize;
        Ok((p.kv.read_f32(n)?, p.score.read_f32(n)?))
    }

    /// probe: the whole compressed_position_ids table (dev i32).
    pub(super) fn probe_posids(&self, ratio: u32) -> Result<Vec<i32>> {
        let ri = self.ratio_idx(ratio)?;
        Ok(self.meta[ri]
            .compressed_position_ids
            .dev
            .read_i32(self.meta[ri].total as usize)?)
    }

    /// probe: cos_sin table rows ([max_pos, 2, rot_dim/2] layout, row = [cos half |
    /// sin half] f32) -- CPR5B-G golden cross-check input surface (table ground truth recomputed with the fp64 upstream formula,
    /// the rows postProcess actually consumes).
    pub(super) fn probe_cos_sin_row(&self, pos: u32) -> Result<Vec<f32>> {
        let half = (self.rot_dim / 2) as usize;
        let mut b = vec![0u8; 2 * half * 4];
        self.cos_sin.read(pos as usize * 2 * half * 4, &mut b)?;
        Ok(b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// probe: chain rot_dim (postProcess nope/rope split -- CPR5B-G cfg row).
    pub(super) fn probe_rot_dim(&self) -> u32 {
        self.rot_dim
    }

    /// F6 R-2: serialize the slot's A-side compressor state pools (per comp-layer
    /// COMPRESSOR_KV/SCORE sliding-window pages). This is runtime state across forward passes: the A-side
    /// comp_new path writes raw projection rows into p.kv/p.score, and the next step's reduction reads from that window;
    /// LayerRt.comp (already covered by save_layers) is the B-side reference lane, which the A side does not write,
    /// so it must be listed separately. Byte layout:
    ///   u32 n_pools
    ///   n_pools x { u32 layer; u32 ratio;
    ///               u64 kv_len; kv_len bytes; u64 score_len; score_len bytes }
    pub(super) fn save_slot(&self, slot: u32, out: &mut Vec<u8>) -> Result {
        let mut data = CompSlotData {
            n_pools: self.pools.len() as u32,
            pools: Vec::with_capacity(self.pools.len()),
        };
        for p in &self.pools {
            let state_dim = comp5b_coff(p.ratio) * self.head_dim;
            let page = comp5b_coff(p.ratio) * p.ratio;
            let bytes = page as usize * state_dim as usize * 4;
            let off = slot as usize * bytes;
            let mut kv = vec![0u8; bytes];
            p.kv.read(off, &mut kv)?;
            let mut score = vec![0u8; bytes];
            p.score.read(off, &mut score)?;
            data.pools.push(CompSlotPool {
                layer: p.layer,
                ratio: p.ratio,
                kv,
                score,
            });
        }
        data.encode(out);
        Ok(())
    }

    /// Rebuild the slot's A-side compressor pools from a saved segment (geometry/pool order must match the saving side).
    pub(super) fn load_slot(&mut self, slot: u32, inp: &mut &[u8]) -> Result {
        let data = CompSlotData::decode(inp)?;
        if data.n_pools as usize != self.pools.len() {
            return Err("prefix file: comp5b pool count mismatch".into());
        }
        for (p, s) in self.pools.iter_mut().zip(&data.pools) {
            if p.layer != s.layer || p.ratio != s.ratio {
                return Err("prefix file: comp5b pool layout mismatch".into());
            }
            let state_dim = comp5b_coff(p.ratio) * self.head_dim;
            let page = comp5b_coff(p.ratio) * p.ratio;
            let bytes = page as usize * state_dim as usize * 4;
            if s.kv.len() != bytes || s.score.len() != bytes {
                return Err("prefix file: comp5b pool size mismatch".into());
            }
            let off = slot as usize * bytes;
            p.kv.write(off, &s.kv)?;
            p.score.write(off, &s.score)?;
        }
        Ok(())
    }
}

/// Pure-host comp5b slot representation (encode/decode never touch CUDA; unit tests can cover them).
pub(super) struct CompSlotData {
    pub n_pools: u32,
    pub pools: Vec<CompSlotPool>,
}

pub(super) struct CompSlotPool {
    pub layer: u32,
    pub ratio: u32,
    pub kv: Vec<u8>,
    pub score: Vec<u8>,
}

impl CompSlotData {
    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.n_pools.to_le_bytes());
        for p in &self.pools {
            out.extend_from_slice(&p.layer.to_le_bytes());
            out.extend_from_slice(&p.ratio.to_le_bytes());
            out.extend_from_slice(&(p.kv.len() as u64).to_le_bytes());
            out.extend_from_slice(&p.kv);
            out.extend_from_slice(&(p.score.len() as u64).to_le_bytes());
            out.extend_from_slice(&p.score);
        }
    }

    pub(super) fn decode(inp: &mut &[u8]) -> Result<Self> {
        fn take<'a>(inp: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
            if inp.len() < n {
                return Err("prefix file: truncated comp5b pool".into());
            }
            let (a, b) = inp.split_at(n);
            *inp = b;
            Ok(a)
        }
        fn u32le(inp: &mut &[u8]) -> Result<u32> {
            Ok(u32::from_le_bytes(take(inp, 4)?.try_into().unwrap()))
        }
        fn u64le(inp: &mut &[u8]) -> Result<u64> {
            Ok(u64::from_le_bytes(take(inp, 8)?.try_into().unwrap()))
        }
        let n_pools = u32le(inp)?;
        let mut pools = Vec::with_capacity(n_pools as usize);
        for _ in 0..n_pools {
            let layer = u32le(inp)?;
            let ratio = u32le(inp)?;
            let kn = u64le(inp)? as usize;
            let kv = take(inp, kn)?.to_vec();
            let sn = u64le(inp)? as usize;
            let score = take(inp, sn)?.to_vec();
            pools.push(CompSlotPool {
                layer,
                ratio,
                kv,
                score,
            });
        }
        Ok(CompSlotData { n_pools, pools })
    }
}

/// Save the slot segment of the process-level COMP5B (present flag; an empty segment when the pool is absent).
pub(super) fn comp5b_save_slot(slot: u32, out: &mut Vec<u8>) -> Result {
    let g = super::owner_ctx::owner_stores()
        .comp5b
        .lock()
        .map_err(|_| "COMP5B poisoned".to_string())?;
    match g.as_ref() {
        Some(c) => {
            out.push(1);
            c.save_slot(slot, out)
        }
        None => {
            out.push(0);
            Ok(())
        }
    }
}

/* ---- K2-5b F2: pool mount ((13) R2a-2 step 5, 2026-09-19: storage moved from a static in this file to
 * `super::owner_ctx::OwnerStores.comp5b`, per-owner, **keeping the same `Mutex<Option<..>>`**
 * shape; lazy allocation / on-demand geometry rebuild; reset at the start of generate).
 *
 * Reentry evidence (before the migration): `COMP5B` has 10 lock sites in total -- in this file `comp5b_ensure`(3439),
 * `comp5b_reset`(3465), `comp5b_save_slot`(3407), `share_boundary_state`(1236),
 * and in `dsv4.rs` `dspark_checkpoint`(5250) and `dspark_rollback`(5327/5357), three
 * **independent scopes**. The call site of `comp5b_save_slot` (`dsv4.rs:6101`) is inside `save_prefix_runtime`,
 * called by the serialization routine, **holding no pool guard**; `comp5b_reset` (`dsv4.rs:2029`)
 * is in the `pos0==0` branch, before the token loop. The three direct locks keep the same lock order as `PAGED_KV`
 * (PAGED_KV -> COMP5B, see the comment at `dsv4.rs:5354`) => **no same-thread reentry**.
 * After the migration this lock order and the "each entry locks independently" structure must be **kept as is**. ---- */

#[allow(clippy::too_many_arguments)]
pub(super) fn comp5b_ensure(
    max_seq: u32,
    max_tok: u32,
    max_kv: u32,
    layer_ratios: &[u32],
    head_dim: u32,
    rot_dim: u32,
    bt_cap: u32,
    rope: &ig_kernels::RopeCfg,
) -> Result<std::sync::MutexGuard<'static, Option<Comp5bCtx>>> {
    let mut g = super::owner_ctx::owner_stores()
        .comp5b
        .lock()
        .map_err(|_| "COMP5B poisoned".to_string())?;
    let rebuild = match g.as_ref() {
        None => true,
        Some(c) => !c.matches(max_seq, max_tok, max_kv, layer_ratios, head_dim, rot_dim, bt_cap),
    };
    if rebuild {
        // O2 f2c-6: reallocation generation +1 (invalidation gate for addresses baked into the graph cache).
        geo_epoch_bump();
        *g = Some(Comp5bCtx::new(
            max_seq,
            max_tok,
            max_kv,
            layer_ratios,
            head_dim,
            rot_dim,
            bt_cap,
            rope,
        )?);
    }
    Ok(g)
}

/// reset on every generate (pos0==0) (same structure as paged_kv_reset).
pub(super) fn comp5b_reset() -> Result {
    let mut g = super::owner_ctx::owner_stores()
        .comp5b
        .lock()
        .map_err(|_| "COMP5B poisoned".to_string())?;
    if let Some(c) = g.as_mut() {
        c.reset()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// N1: the engine-side row size is the frozen contract value, the NoPE and
    /// RoPE dims together are the DSV4 latent width, and the gate is opt-in --
    /// with the switch unset the pool is never built and the 584 B store is
    /// unreachable, so the legacy bytes are untouched by construction.
    #[test]
    fn mla584_pool_is_opt_in_and_row_size_is_frozen() {
        assert_eq!(MLA584_ROW_BYTES, 584);
        assert_eq!(
            ig_kernels::mla584::TOKEN_FP8_DIM + ig_kernels::mla584::TOKEN_BF16_DIM,
            512
        );
        assert!(!ig_kernels::mla584::enabled_from(None));
        assert!(!ig_kernels::mla584::enabled_from(Some("0")));
        assert!(ig_kernels::mla584::enabled_from(Some("1")));
    }

    /// Stage-2 S0 regression: the per-step compressed-row capacity must cover
    /// the rows a chunk-level prefill step emits. `prepare_step`'s ctx leg
    /// emits `(pos+t)/r - pos/r` rows for a chunk of `t` tokens, so with the
    /// S1 step of 512 and the tightest real ratio (4) it needs 128 rows. Before
    /// S0 the capacity used `t_max()` (64) and gave `64/4 + max_seq + 1`, which
    /// overran `compressed_position_ids` (host -> `h2d_async` abort) and
    /// `kv_score` (device out of bounds).
    #[test]
    fn comp5b_max_comp_covers_chunk_rows() {
        const STEP: u32 = 512;
        for r in [1u32, 2, 4, 8, 16, 32, 64] {
            for max_seq in [1u32, 8, 16, 128, 256] {
                let chunk_rows = STEP.div_ceil(r);
                let cap = comp5b_max_comp(STEP, max_seq, r);
                assert!(
                    cap >= chunk_rows + 1,
                    "r={r} max_seq={max_seq}: cap {cap} < chunk rows {chunk_rows}+1"
                );
            }
        }
        // The historical basis (t_max = 64) is exactly what S0 replaced; pin the
        // arithmetic so a revert is caught even if the guard is removed.
        let legacy = comp5b_max_comp(64, 16, 4);
        assert_eq!(legacy, 16 + 16 + 1);
        assert!(legacy < 512u32.div_ceil(4), "legacy basis must be short");
    }

    /// Round five (batch page-row lane): the device mirror's covering rule. A
    /// longer mirror covers a shorter prefix (the table is append-only inside a
    /// generation), a different generation never covers anything, and a
    /// different slot never covers anything -- the recycled-slot hazard.
    #[test]
    fn prefix_mirror_covering_rule_is_exact() {
        assert!(prefix_mirror_covers(3, 7, 512, 3, 7, 16), "shorter prefix is covered");
        assert!(prefix_mirror_covers(3, 7, 512, 3, 7, 512), "exact fit is covered");
        assert!(!prefix_mirror_covers(3, 7, 512, 3, 7, 513), "longer prefix is not covered");
        assert!(!prefix_mirror_covers(3, 8, 512, 3, 7, 16), "stale generation is not covered");
        assert!(!prefix_mirror_covers(4, 7, 512, 3, 7, 16), "another slot is not covered");
        assert!(!prefix_mirror_covers(3, 7, 0, 3, 7, 1), "empty mirror covers nothing");
    }

    /// The table generation must move on every mutation that can change the
    /// bytes of an existing prefix -- clear (detach / pool reset) and a prefix
    /// share -- and must NOT move on an append, because an append leaves every
    /// existing prefix byte identical (that is what makes the mirror reusable).
    #[test]
    fn dense_table_generation_tracks_prefix_mutations_not_appends() {
        let mut t = DenseTable::new();
        let g0 = t.gen;
        t.push(11);
        t.push(12);
        assert_eq!(t.gen, g0, "an append must not invalidate the mirror");
        t.clear();
        assert_ne!(t.gen, g0, "clear must invalidate the mirror");
        assert!(t.gen >= 1, "a generation of zero is the never-uploaded sentinel");
    }

    #[test]
    fn dense_hash_share_dedups_and_refcounts() {
        let mut a = DenseAlloc::new(8);
        let x = a.alloc_block(0xabc, 0).unwrap();
        let y = a.alloc_block(0xabc, 0).unwrap();
        assert_eq!(x, y, "same hash shares the same physical block");
        assert_eq!(a.used(), 1, "sharing does not increase occupancy");
        a.release(x).unwrap();
        assert_eq!(a.used(), 1, "still referenced");
        a.release(y).unwrap();
        assert_eq!(a.used(), 0, "zero references returns the block to the pool");
        assert!(a.index.is_empty(), "index is cleaned up on release");
    }

    #[test]
    fn dense_hash_zero_never_shared() {
        let mut a = DenseAlloc::new(8);
        let x = a.alloc_block(0, 0).unwrap();
        let y = a.alloc_block(0, 0).unwrap();
        assert_ne!(x, y, "hash=0 is not shared (F2 exclusive semantics)");
    }

    /// O4-PR3: same-identity dedup within a batch, cached hits, hash==0 exclusive; occupancy and ref_cnt are correct.
    #[test]
    fn pr3_alloc_batch_hashed_dedups_hits_and_exclusive() {
        let mut a = DenseAlloc::new(8);
        let cached = a.alloc_block(0x100, 0).unwrap(); // preset cached identity (1 holder)
        let reqs = [
            BlockIdentity { hash: 0x100, group: 0 }, // hit
            BlockIdentity { hash: 0x200, group: 0 }, // fresh, appears twice in the batch -> shared
            BlockIdentity { hash: 0x200, group: 0 },
            BlockIdentity { hash: 0, group: 4 },     // exclusive
            BlockIdentity { hash: 0, group: 4 },     // exclusive (not merged)
        ];
        let out = a.alloc_batch_hashed(&reqs).unwrap();
        assert_eq!(out[0], cached, "cached identity hits the existing block");
        assert_eq!(out[1], out[2], "same identity within a batch is deduplicated");
        assert_ne!(out[3], out[4], "hash==0 is not merged");
        assert_eq!(a.used(), 4, "cached + 0x200 + two exclusive");
        let phys = *a.index.get(&BlockIdentity { hash: 0x200, group: 0 }).unwrap();
        assert_eq!(a.metas[phys as usize].ref_cnt, 2, "2 holders within the batch");
        a.release(out[1]).unwrap();
        assert_eq!(a.used(), 4, "one holder remains");
        a.release(out[2]).unwrap();
        assert_eq!(a.used(), 3, "0x200 reclaimed at zero references");
    }

    /// O4-PR0: counters and physical-occupancy accounting (allocation semantics unchanged).
    #[test]
    fn pr0_stats_track_hits_misses_and_phys_use() {
        let mut a = DenseAlloc::new(8);
        assert_eq!(a.stats(), (0, 0, 0, 0), "all zero initially");
        let x = a.alloc_block(0x11, 0).unwrap(); // miss: new allocation
        assert_eq!(a.stats(), (0, 1, 0, 1));
        let y = a.alloc_block(0x11, 0).unwrap(); // hit: shares the same block
        assert_eq!(x, y);
        assert_eq!(a.stats(), (1, 1, 1, 1), "hits +1, shared blocks 1, physical occupancy still 1");
        let _z = a.alloc_block(0x22, 0).unwrap(); // another miss
        assert_eq!(a.stats(), (1, 2, 1, 2));
        let _w = a.alloc_block(0, 0).unwrap(); // hash=0: counts as a miss and is not shared
        assert_eq!(a.stats(), (1, 3, 1, 3));
        a.release(x).unwrap();
        assert_eq!(a.stats(), (1, 3, 0, 3), "only y remains as a holder, no longer counted as shared (occupancy unchanged)");
        a.release(y).unwrap();
        assert_eq!(a.stats(), (1, 3, 0, 2), "zero references returns to the pool: occupancy -1");
    }

    /// O4-PR2b: under `retain_cache`, release keeps the identity and can revive it; still counted in physical occupancy.
    #[test]
    fn pr2b_lru_retains_and_revives_identity() {
        let mut a = DenseAlloc::new_cached(2);
        let x = a.alloc_block(1, 4).unwrap();
        a.release(x).unwrap();
        assert_eq!(a.index.len(), 1, "cached identity is kept");
        assert_eq!(a.used(), 1, "cached block still counts toward occupancy (not back in free)");
        assert_eq!(a.donor_of(&BlockIdentity { hash: 1, group: 4 }), Some(x));
        let y = a.alloc_block(1, 4).unwrap();
        assert_eq!(y, x, "hit revives the cached block");
        assert_eq!(a.stats().0, 1, "hit count");
        assert!(a.cached_lru.is_empty(), "leaves the LRU after revival");
    }

    /// O4-PR2b: `DenseAlloc::new` (production default) semantics unchanged -- release clears the identity.
    #[test]
    fn pr2b_legacy_new_clears_identity_on_release() {
        let mut a = DenseAlloc::new(2);
        let x = a.alloc_block(1, 4).unwrap();
        a.release(x).unwrap();
        assert!(a.index.is_empty(), "F2 semantics: identity cleared immediately");
        assert!(a.cached_lru.is_empty());
        assert_eq!(a.used(), 0);
    }

    /// O4-PR2b: when free is exhausted, evict the LRU head (clearing its identity).
    #[test]
    fn pr2b_evicts_lru_under_pressure() {
        let mut a = DenseAlloc::new_cached(1);
        let x = a.alloc_block(7, 4).unwrap();
        a.release(x).unwrap();
        let y = a.alloc_block(8, 4).unwrap(); // free empty -> evict LRU(7)
        assert_eq!(y, x, "reuses the evicted physical block");
        assert_eq!(a.donor_of(&BlockIdentity { hash: 7, group: 4 }), None, "old identity cleared");
        assert!(a.donor_of(&BlockIdentity { hash: 8, group: 4 }).is_some());
        assert_eq!(a.used(), 1, "eviction swaps contents, occupancy unchanged");
    }

    /// O4-PR2b design gate: hit blocks take no free blocks and are not popped => the stack-top check covers only fresh.
    #[test]
    fn pr2b_hits_do_not_consume_free() {
        let mut a = DenseAlloc::new(8);
        let d = a.alloc_block(11, 4).unwrap(); // donor
        let chain = vec![
            BlockIdentity { hash: 11, group: 4 },
            BlockIdentity { hash: 12, group: 4 },
        ];
        let plan = a.find_plan(&chain, 1).unwrap();
        assert_eq!(plan.hit_blocks, vec![d]);
        assert_eq!(plan.fresh.len(), 1);
        let free_before = a.free.len();
        let used_before = a.used();
        a.apply_plan(&plan).unwrap();
        assert_eq!(a.metas[d as usize].ref_cnt, 2, "hit ref_cnt++");
        assert_eq!(a.free.len(), free_before - 1, "only fresh consumes free");
        assert_eq!(a.used(), used_before + 1);
        // Plan invalidated (donor released and identity cleared) => fail-fast
        let mut b = DenseAlloc::new_cached(8);
        let d2 = b.alloc_block(11, 4).unwrap();
        let plan2 = b.find_plan(&chain, 1).unwrap();
        b.cached_lru.clear();
        b.index.clear();
        b.metas[d2 as usize].ref_cnt = 0;
        assert!(b.apply_plan(&plan2).is_err(), "an invalidated plan must fail fast");
    }

    /// O4-PR2b: block-id-level prefix copy semantics (empty recipient, out of range, self copy).
    #[test]
    fn pr2b_share_prefix_blocks_semantics() {
        let src = vec![5u32, 6, 7];
        let mut dst: Vec<u32> = Vec::new();
        share_prefix_blocks(&mut dst, &src, 2).unwrap();
        assert_eq!(dst, vec![5, 6], "block-id-level copy (not device bytes)");
        assert!(share_prefix_blocks(&mut dst, &src, 1).is_err(), "non-empty recipient rejected");
        let mut e: Vec<u32> = Vec::new();
        assert!(share_prefix_blocks(&mut e, &src, 4).is_err(), "out of range rejected");
        assert!(e.is_empty(), "failure leaves no half state");
    }

    /// O4-PR3(2b): COMP5B pool geometry and slot offsets (pure host).
    #[test]
    fn pr3_comp5b_slot_geometry_and_offsets() {
        // coff: ratio4->2, others->1 (comp5b_coff)
        assert_eq!(comp5b_slot_bytes(4, 512), 8 * 1024 * 4, "32 KiB");
        assert_eq!(comp5b_slot_bytes(128, 512), 128 * 512 * 4, "256 KiB");
        assert_eq!(comp5b_slot_off(0, 32768), 0);
        assert_eq!(comp5b_slot_off(3, 32768), 98304);
        // No pool segment may exceed the pool capacity: slot_off(max_seq-1)+slot_bytes <= max_seq*slot_bytes
        let max_seq = 16u32;
        let b = comp5b_slot_bytes(128, 512);
        assert_eq!(comp5b_slot_off(max_seq - 1, b) + b, max_seq as usize * b);
    }

    /// O4-PR4: **constructive counterexample** -- the donor decoding just 1 more token pollutes the SWA ring.
    /// Pins down the criterion gap "SWA ring = per-seq scratch" (the basis of that rule).
    #[test]
    fn pr4_swa_ring_not_shareable_after_donor_decodes() {
        let seq = 0u32;
        // Host-simulated ring: row = swa_row(seq,pos) % SWA_WINDOW, contents = the written position
        let mut ring = vec![u32::MAX; SWA_WINDOW as usize];
        for p in 0..=256u32 {
            // donor decodes 1 more token after the 256-token prefix (L_reuse=256, n_hit=2)
            ring[(swa_row(seq, p) % SWA_WINDOW) as usize] = p;
        }
        // the recipient needs the window at the prefix end (positions 128..=255); the slot of position 128 is row0
        let row_pos128 = (swa_row(seq, 128) % SWA_WINDOW) as usize;
        assert_eq!(row_pos128, 0, "pos128 → row0");
        assert_eq!((swa_row(seq, 256) % SWA_WINDOW) as usize, 0, "pos256 -> row0 (same slot)");
        assert_eq!(ring[row_pos128], 256, "row0 already overwritten by pos256");
        assert_ne!(ring[row_pos128], 128, "recipient reading row0 gets a wrong value");
        // Criterion: shareable only when donor_len == l_reuse
        assert!(swa_ring_shareable(256, 256));
        assert!(!swa_ring_shareable(257, 256), "one extra decoded token makes it unshareable");
        assert!(!swa_ring_shareable(255, 256), "donor has not reached the prefix end");
        assert!(!swa_ring_shareable(0, 0), "l_reuse=0 means no reuse");
        // Route (iii'): dense prefix = aligned l_reuse - (SWA_WINDOW + max_ratio),
        // the tail (256 = 128 warm-up + 128 SWA window) is recomputed by the recipient itself.
        assert_eq!(dense_reuse_len_for_ring_scratch(0, 128), 0);
        assert_eq!(dense_reuse_len_for_ring_scratch(128, 128), 0);
        assert_eq!(dense_reuse_len_for_ring_scratch(256, 128), 0);
        assert_eq!(dense_reuse_len_for_ring_scratch(384, 128), 128);
        assert_eq!(dense_reuse_len_for_ring_scratch(4096, 128), 3840);
        assert_eq!(dense_reuse_len_for_ring_scratch(4096, 0), 0, "max_ratio=0 guard");
        // The result is always a multiple of max_ratio (the start must fall on every ratio's window boundary)
        for l in [0u32, 128, 256, 384, 512, 4096, 8192, 131_072] {
            for mr in [4u32, 128] {
                let d = dense_reuse_len_for_ring_scratch(l, mr);
                assert_eq!(d % mr, 0, "l={l} mr={mr} d={d} must be block-aligned");
                assert!(d <= l, "must not exceed l_reuse");
            }
        }
    }

    /// O4-PR4: ratios normalization (drop 0/dedup/ascending) -- independent of layer index.
    #[test]
    fn pr4_distinct_compress_ratios() {
        assert_eq!(distinct_compress_ratios(&[0, 4, 4, 128, 0, 4]), vec![4, 128]);
        assert_eq!(distinct_compress_ratios(&[]), Vec::<u32>::new());
        assert_eq!(distinct_compress_ratios(&[0, 0]), Vec::<u32>::new());
        assert_eq!(distinct_compress_ratios(&[128, 128]), vec![128]);
    }

    /// O4-PR4: `IG_PREFIX_KV` is on only for the exact value `1`; `0`/unset
    /// must keep the legacy path (negative example ④).
    #[test]
    fn pr4_prefix_kv_requires_explicit_one() {
        assert!(!prefix_kv_enabled(None), "unset = off");
        assert!(prefix_kv_enabled(Some("1")), "=1 = on");
        assert!(!prefix_kv_enabled(Some("0")), "=0 must be off");
        assert!(!prefix_kv_enabled(Some("")), "empty = off");
        assert!(!prefix_kv_enabled(Some("true")), "only =1 enables");
    }

    /// O4-PR4(P1): chained hit probe -- really looks up identities, only complete blocks, min over groups.
    #[test]
    fn pr4_probe_cached_prefix_tokens() {
        let toks: Vec<u32> = (1..=16).collect();
        let mut a = DenseAlloc::new_cached(64);
        assert_eq!(a.probe_cached_prefix_tokens(&toks, &[4]), 0, "empty pool has no hits");
        // Register ratio=4 identities block by block (4 full blocks) and release them into the cached state
        let mut prev = 0u64;
        for b in 0..4 {
            let h = block_content_hash(prev, &toks[b * 4..b * 4 + 4], 4);
            let id = a.alloc_block(h, 4).unwrap();
            a.release(id).unwrap(); // retain_cache: identity kept, reusable
            prev = h;
        }
        assert_eq!(a.probe_cached_prefix_tokens(&toks, &[4]), 16, "all 4 blocks hit");
        assert_eq!(a.probe_cached_prefix_tokens(&toks, &[128]), 0, "less than one full block");
        assert_eq!(
            a.probe_cached_prefix_tokens(&toks, &[4, 128]),
            0,
            "min over groups"
        );
        // Cache only the first 2 blocks -> 8 tokens (monotonic, stops at the first gap)
        let mut b2 = DenseAlloc::new_cached(64);
        let mut p2 = 0u64;
        for k in 0..2 {
            let h = block_content_hash(p2, &toks[k * 4..k * 4 + 4], 4);
            let id = b2.alloc_block(h, 4).unwrap();
            b2.release(id).unwrap();
            p2 = h;
        }
        assert_eq!(b2.probe_cached_prefix_tokens(&toks, &[4]), 8);
        // Default new (identity cleared immediately) => 0: the default path can never produce a hit
        let mut c = DenseAlloc::new(64);
        let mut p3 = 0u64;
        for k in 0..4 {
            let h = block_content_hash(p3, &toks[k * 4..k * 4 + 4], 4);
            let id = c.alloc_block(h, 4).unwrap();
            c.release(id).unwrap();
            p3 = h;
        }
        assert_eq!(c.probe_cached_prefix_tokens(&toks, &[4]), 0, "F2 semantics has no reuse");
        assert_eq!(a.probe_cached_prefix_tokens(&[], &[4]), 0, "empty input");
        assert_eq!(a.probe_cached_prefix_tokens(&toks, &[]), 0, "empty group");
    }

    /// O4-PR3: full-window guard -- a partial window must be rejected.
    #[test]
    fn pr3_reuse_requires_full_window() {
        assert!(check_reuse_window(0).is_ok(), "no reuse is allowed");
        assert!(check_reuse_window(128).is_ok());
        assert!(check_reuse_window(4096).is_ok());
        assert!(check_reuse_window(64).is_err(), "partial window rejected");
        // Consistent with reuse_prefix_len: whenever > 0 it is a multiple of 128
        for common in [0u32, 1, 127, 128, 4095, 8192] {
            let l = reuse_prefix_len(common, 128);
            assert!(check_reuse_window(l).is_ok(), "common={common} l={l}");
        }
    }

    /// O4-PR3: the eval_layer path must reject reuse (idx_kcache inconsistent).
    #[test]
    fn pr3_reuse_disabled_on_eval_layer_path() {
        assert!(check_reuse_path(false).is_ok(), "batched FMHA path allowed");
        assert!(check_reuse_path(true).is_err(), "eval_layer rejected");
    }

    /// O4-PR3: same-buffer copy range check (out of range/overlap/zero length) -- testable even without a device.
    #[test]
    fn pr3_copy_within_range_checks() {
        assert!(ig_kernels::copy_within_ok(1000, 0, 500, 500));
        assert!(ig_kernels::copy_within_ok(1000, 500, 0, 500));
        assert!(!ig_kernels::copy_within_ok(1000, 0, 400, 500), "overlap rejected");
        assert!(!ig_kernels::copy_within_ok(1000, 900, 0, 200), "out of range rejected");
        assert!(ig_kernels::copy_within_ok(1000, 0, 0, 0), "zero length allowed");
        assert!(!ig_kernels::copy_within_ok(0, 0, 0, 1), "empty buffer rejected");
    }

    /// O4-PR2: the reusable prefix takes only **complete block** boundaries; block counts per group are consistent.
    #[test]
    fn pr2_reuse_prefix_truncates_to_full_blocks() {
        assert_eq!(reuse_prefix_len(4095, 128), 3968); // 31×128
        assert_eq!(reuse_prefix_len(128, 128), 128);
        assert_eq!(reuse_prefix_len(127, 128), 0);
        assert_eq!(reuse_prefix_len(0, 128), 0);
        assert_eq!(reuse_prefix_len(4096, 0), 0, "ratio=0 guard");
        let l = reuse_prefix_len(4095, 128);
        assert_eq!(reuse_blocks_for_group(l, 128), 31);
        assert_eq!(reuse_blocks_for_group(l, 4), 992);
        // Tokens covered by each group must not exceed L_reuse
        for r in [4u32, 128] {
            assert!(reuse_blocks_for_group(l, r) * r <= l);
        }
    }

    /// O4-PR2: `cached_prefix_blocks` is monotonic -- stops at the first missing block (host-side expression of chaining).
    #[test]
    fn pr2_cached_prefix_blocks_is_monotone() {
        let mut a = DenseAlloc::new(8);
        let ids: Vec<BlockIdentity> = (1..=4)
            .map(|i| BlockIdentity { hash: i as u64, group: 4 })
            .collect();
        for (k, id) in ids.iter().enumerate().take(2) {
            let b = a.alloc_block(id.hash, id.group).unwrap();
            assert_eq!(a.donor_of(id), Some(b), "donor of block {k} can be looked up");
        }
        assert_eq!(a.cached_prefix_blocks(&ids), 2, "stops after hitting the first 2 blocks");
        assert_eq!(a.cached_prefix_blocks(&ids[..1]), 1);
        assert_eq!(a.cached_prefix_blocks(&[]), 0);
        // Missing block 1 (not in the index) => prefix 0 (chained semantics)
        let gap = vec![BlockIdentity { hash: 99, group: 4 }, ids[1]];
        assert_eq!(a.cached_prefix_blocks(&gap), 0);
    }

    /// O4-PR1: same hash with a different group is not shared (S1 mixed-compression-ratio alias guard).
    #[test]
    fn pr1_same_hash_different_group_not_shared() {
        let mut a = DenseAlloc::new(8);
        let csa = a.alloc_block(0xdead, 4).unwrap(); // CSA compression ratio 4
        let hca = a.alloc_block(0xdead, 128).unwrap(); // HCA compression ratio 128
        assert_ne!(csa, hca, "same hash with different groups must each be exclusive");
        assert_eq!(a.used(), 2);
        assert_eq!(a.alloc_block(0xdead, 4).unwrap(), csa, "only same hash and same group share");
        assert_eq!(a.stats().2, 1, "shared blocks count 1");
    }

    /// O4-PR1: chained hash determinism + chained prefix uniqueness + group mixing.
    #[test]
    fn pr1_content_hash_is_deterministic_and_chained() {
        let t = [1u32, 2, 3, 4];
        let h0 = block_content_hash(0, &t, 4);
        assert_eq!(h0, block_content_hash(0, &t, 4), "deterministic");
        assert_ne!(h0, 0, "full-block hash is non-zero");
        let h1 = block_content_hash(h0, &[5, 6, 7, 8], 4);
        let other = block_content_hash(block_content_hash(0, &[9, 9, 9, 9], 4), &[5, 6, 7, 8], 4);
        assert_ne!(h1, other, "different prefix -> different identity (chained)");
        assert_ne!(block_content_hash(0, &t, 4), block_content_hash(0, &t, 128), "group mixed in");
    }

    /// O4-PR1: partial tail blocks have no identity (not shareable); only full blocks do.
    #[test]
    fn pr1_partial_tail_block_gets_no_identity() {
        let t = [7u32, 8, 9];
        assert_eq!(block_hash_if_full(0, &t, 4, false), 0, "partial tail block hash=0");
        assert_ne!(block_hash_if_full(0, &t, 4, true), 0, "only full blocks have an identity");
        let mut a = DenseAlloc::new(4);
        let x = a.alloc_block(block_hash_if_full(0, &t, 4, false), 4).unwrap();
        let y = a.alloc_block(block_hash_if_full(0, &t, 4, false), 4).unwrap();
        assert_ne!(x, y, "no identity => exclusive");
    }

    /// O4-PR1: the hash=0 path is bit-identical to the old path (LIFO low blocks first, not indexed).
    #[test]
    fn pr1_identity_zero_is_bitwise_legacy() {
        let mut a = DenseAlloc::new(4);
        let s = a.find_slots(3).unwrap();
        assert_eq!(s, vec![0, 1, 2]);
        a.apply_slots(&s).unwrap();
        assert_eq!(a.used(), 3);
        assert_eq!(a.alloc_block(0, 0).unwrap(), 3);
        assert!(a.index.is_empty(), "hash=0 is not indexed");
    }

    #[test]
    fn alloc_basic_lifo() {
        let mut a = DenseAlloc::new(8);
        assert_eq!(a.used(), 0);
        let s = a.find_slots(3).unwrap();
        assert_eq!(s, vec![0, 1, 2]); // stack top first (low blocks first)
        a.apply_slots(&s).unwrap();
        assert_eq!(a.used(), 3);
        // Reuse: after release the block returns to the stack top and is taken first by the next allocation.
        a.release(1).unwrap();
        assert_eq!(a.used(), 2);
        let s2 = a.find_slots(1).unwrap();
        assert_eq!(s2, vec![1]);
        a.apply_slots(&s2).unwrap();
        assert_eq!(a.used(), 3);
    }

    #[test]
    fn alloc_exhaustion_is_atomic() {
        let mut a = DenseAlloc::new(4);
        let s = a.find_slots(4).unwrap();
        a.apply_slots(&s).unwrap();
        assert!(a.find_slots(1).is_none()); // exhausted
        a.release(3).unwrap();
        let too_big = a.find_slots(2); // insufficient -> whole failure
        assert!(too_big.is_none());
    }

    #[test]
    fn alloc_stale_plan_rejected() {
        let mut a = DenseAlloc::new(4);
        let s = a.find_slots(2).unwrap();
        let other = a.find_slots(1).unwrap();
        a.apply_slots(&other).unwrap(); // cut in line and consume the stack top
        assert!(a.apply_slots(&s).is_err()); // a stale plan must be rejected
    }

    #[test]
    fn alloc_double_release_rejected() {
        let mut a = DenseAlloc::new(2);
        let s = a.find_slots(1).unwrap();
        a.apply_slots(&s).unwrap();
        a.release(s[0]).unwrap();
        assert!(a.release(s[0]).is_err());
    }

    #[test]
    fn swa_ring_addressing() {
        // seq exclusive range + ring overwrite: two pos of the same seq that differ by window map to the same address.
        assert_eq!(swa_row(0, 0), 0);
        assert_eq!(swa_row(0, 127), 127);
        assert_eq!(swa_row(0, 128), 0); // wraparound
        assert_eq!(swa_row(0, 129), 1);
        assert_eq!(swa_row(1, 0), 128); // range isolation
        assert_eq!(swa_row(2, 300), 2 * 128 + 300 % 128);
    }

    /// S4-lite-P2: the enlarged ring is exactly what the deferred batched
    /// prefill needs, and capacity == window is not enough. Pure host
    /// simulation of one sub-chunk: append every row of [p0, p0+t) into the
    /// ring, then require that each query row's page row still lists the row
    /// holding ITS OWN position (the invariant the FMHA kernel consumes).
    #[test]
    fn p2_batched_ring_survives_deferred_subchunk_stores() {
        let t_max = 64usize;
        let cap = SWA_WINDOW as usize + t_max;
        let dense = [11u32, 12];
        for &p0 in &[0usize, 1, 63, 64, 127, 128, 129, 191, 192, 2048, 8000] {
            for &t in &[2usize, 8, 64] {
                // ring row -> position written (usize::MAX = never written).
                // History first (every earlier position was appended when it
                // was current), then this sub-chunk's rows: exactly the runtime
                // order.
                let mut ring = vec![usize::MAX; cap];
                for p in 0..p0 + t {
                    ring[p % cap] = p;
                }
                for q in p0..p0 + t {
                    let n_swa = swa_visible(q as u32) as usize;
                    let mut out = vec![-1i32; SWA_WINDOW as usize + dense.len()];
                    let n =
                        build_page_row_cap(0, q as u32, &dense, &mut out, cap as u32).unwrap();
                    assert_eq!(n as usize, SWA_WINDOW as usize + dense.len());
                    for (k, &slot) in out.iter().take(n_swa).enumerate() {
                        let want = (q + 1 - n_swa + k) as usize;
                        assert_eq!(
                            ring[slot as usize], want,
                            "p0={p0} t={t} q={q} k={k}: slot {slot} holds {} not {want}",
                            ring[slot as usize]
                        );
                    }
                    // The dense half is a separate pool: the ring capacity must
                    // not touch it.
                    assert_eq!(
                        &out[SWA_WINDOW as usize..SWA_WINDOW as usize + dense.len()],
                        &dense.map(|b| b as i32)
                    );
                }
            }
        }
        // Negative control: with the historical capacity == window the very
        // next store lands on the slot of the oldest window row of a full
        // window, which is what makes a deferred layout impossible there.
        let q = 200usize;
        let mut ring = vec![usize::MAX; SWA_WINDOW as usize];
        ring[q % SWA_WINDOW as usize] = q;
        ring[(q + 1) % SWA_WINDOW as usize] = q + 1;
        let mut out = vec![-1i32; SWA_WINDOW as usize];
        build_page_row_cap(0, q as u32, &[], &mut out, SWA_WINDOW).unwrap();
        let oldest = out[0] as usize;
        assert_eq!(
            ring[oldest],
            q + 1,
            "canonical ring: the oldest window row was overwritten by the next token"
        );
        assert_ne!(ring[oldest], q + 1 - SWA_WINDOW as usize);
    }

    /// O4 guard: writability check when an emit hits an **existing row**.
    /// Legal (allocated by this seq -- including pre-grow lookups and repeated consumption across layers) => Ok;
    /// illegal (shared block mounted by attach) => explicit error, and the error contains seq/logical/len.
    /// Key point: the criterion is the **origin**, not how `logical` relates to `len` --
    /// with a pre-grown table, `logical` far below `len` is also normal.
    #[test]
    fn pr4_emit_lookup_requires_owned_row() {
        // Pre-grow normal case: logical far below len, but allocated by this seq => legal
        assert!(emit_lookup_ok(true, 0, 3, 100).is_ok());
        // Repeated consumption across layers: logical == len-1 and allocated by this seq => legal
        assert!(emit_lookup_ok(true, 0, 99, 100).is_ok());
        // Illegal: shared block mounted by attach
        let e = emit_lookup_ok(false, 7, 3, 100).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("attached"), "{msg}");
        assert!(
            msg.contains("seq 7") && msg.contains("logical 3") && msg.contains("len 100"),
            "error must contain location info: {msg}"
        );
        // Counterexample guard: judging legality by "logical must == len-1" would misjudge the normal case as illegal
        assert!(emit_lookup_ok(true, 0, 0, 100).is_ok(), "the first pre-grown row must also be legal");
    }

    /// O4 guard: origin markers of DenseTable (push=this seq / push_attached=external / clear).
    #[test]
    fn pr4_dense_table_provenance() {
        let mut t = DenseTable::new();
        t.push(11);
        t.push(12);
        t.push_attached(13);
        assert_eq!(t.len(), 3);
        assert!(t.is_owned(0) && t.is_owned(1), "grow/emit allocation => owned");
        assert!(!t.is_owned(2), "attach row was not allocated by this seq");
        assert!(!t.is_owned(3), "out of range treated as not this seq's (defensive)");
        // Coexisting in one table: only owned rows may be emitted again
        assert!(emit_lookup_ok(t.is_owned(0), 0, 0, t.len()).is_ok());
        assert!(emit_lookup_ok(t.is_owned(1), 0, 1, t.len()).is_ok());
        assert!(emit_lookup_ok(t.is_owned(2), 0, 2, t.len()).is_err());
        t.clear();
        assert_eq!(t.len(), 0);
        assert!(!t.is_owned(0), "clear must also clear the origin markers");
    }

    #[test]
    fn ubatch_two_phase_semantics() {
        // Pure-logic end to end: interleaved grow across seqs, page-table mapping, detach reclaim and reuse.
        // (The device pool Dsv4PagedKv::new touches CUDA; real-hardware verification belongs to the selftest lane;
        // here only the pure logic of the allocator and page tables is tested -- directly with DenseAlloc + DenseTable.)
        let mut alloc = DenseAlloc::new(16);
        let mut t0 = DenseTable::new();
        let mut t1 = DenseTable::new();
        // ubatch: seq0 needs 3, seq1 needs 2 -> plan 5 at once, commit together.
        let need: u32 = 3 + 2;
        let slots = alloc.find_slots(need).unwrap();
        assert_eq!(slots.len(), 5);
        alloc.apply_slots(&slots).unwrap();
        for (t, ids) in [
            (&mut t0, &slots[0..3]),
            (&mut t1, &slots[3..5]),
        ] {
            for &id in ids {
                t.push(id);
            }
        }
        assert_eq!(t0.len(), 3);
        assert_eq!(t1.len(), 2);
        assert_eq!(t0.block_of(0), Some(0));
        assert_eq!(t0.block_of(2), Some(2));
        assert_eq!(t1.block_of(0), Some(3));
        // detach seq1: blocks 3/4 return to the pool.
        for &id in t1.blocks.iter() {
            alloc.release(id).unwrap();
        }
        t1.clear();
        assert_eq!(alloc.used(), 3);
        // A new seq reuses the reclaimed blocks (stack top = 4).
        let again = alloc.find_slots(2).unwrap();
        assert_eq!(again, vec![4, 3]);
    }

    #[test]
    fn page_row_fill_and_bad_index() {
        let mut t = DenseTable::new();
        for id in [7u32, 9, 2] {
            t.push(id);
        }
        let mut row = [-1i32; 5];
        t.fill_page_row(&mut row);
        assert_eq!(row, [7, 9, 2, -1, -1]); // unused slots kBadPageIndex
    }

    #[test]
    fn page_row_swa_and_dense_halves() {
        // fill_page_row: SWA half (sliding-window rows in time order) + dense half (selected block ids).
        // Verified through a pure-logic path independent of construction -- calling fill_page_row directly needs
        // Dsv4PagedKv (touches CUDA), so here only the swa_visible pure function and the decomposition logic of the page-table
        // layout are checked (real-hardware construction belongs to the selftest lane).
        assert_eq!(swa_visible(0), 1);
        assert_eq!(swa_visible(63), 64);
        assert_eq!(swa_visible(127), 128);
        assert_eq!(swa_visible(300), 128); // always 128 once the window is full
        // Sliding-window time order: pos=3 sees [0,3] -> rows 0,1,2,3 (no wraparound in the seq0 range).
        let swa = SWA_WINDOW as usize;
        let n_swa = swa_visible(3) as usize;
        let mut out = [-1i32; 640];
        for (k, t) in (4 - n_swa as u32..=3).enumerate() {
            out[k] = swa_row(0, t) as i32;
        }
        assert_eq!(&out[..4], &[0, 1, 2, 3]);
        assert_eq!(out[4], -1);
        // Wraparound: pos=128 sees [1,128] -> rows 1..127,0 (the newest pos%128=0 is last).
        let n_swa = swa_visible(128) as usize;
        let mut out = [-1i32; 640];
        for (k, t) in (129 - n_swa as u32..=128).enumerate() {
            out[k] = swa_row(0, t) as i32;
        }
        assert_eq!(out[0], 1); // oldest = pos-127 = 1
        assert_eq!(out[127], 0); // newest = pos wrapped to 0
    }

    #[test]
    fn o2_f2b2_persistent_rows_layer_offsets() {
        // O2 f2b-2: layer offsets of the persistent per-layer page-table rows/lens (i32 elements) --
        // the same addressing surface for pre-write outside the graph and direct read inside it (page_rows_layer_off /
        // lens_rows_layer_off); out-of-range must not spill into the next layer.
        let bm = 4usize;
        let topk = 192usize; // SWA_WINDOW=128 + n_idx_topk=64 (dsv4 shape)
        assert_eq!(page_rows_layer_off(0, bm, topk), 0);
        assert_eq!(page_rows_layer_off(1, bm, topk), 4 * 192);
        assert_eq!(page_rows_layer_off(42, bm, topk), 42 * 4 * 192);
        // No overlap across layers: start of il+1 == end of il.
        assert_eq!(
            page_rows_layer_off(1, bm, topk),
            page_rows_layer_off(0, bm, topk) + bm * topk
        );
        assert_eq!(lens_rows_layer_off(0, bm), 0);
        assert_eq!(lens_rows_layer_off(1, bm), 4);
        assert_eq!(lens_rows_layer_off(42, bm), 168);
        assert_eq!(
            lens_rows_layer_off(1, bm),
            lens_rows_layer_off(0, bm) + bm
        );
        // Byte offset conversion (h2d_async works in bytes): start byte of layer 1's page-table rows =
        // 4 rows x 192 x 4B (this layer's start is the previous layer's end).
        assert_eq!(page_rows_layer_off(1, bm, topk) * 4, 4 * 192 * 4);
    }

    /// F6 R-2: pure-host encode/decode round-trip of the paged slot segment (no CUDA).
    #[test]
    fn paged_slot_codec_roundtrip() {
        let n_layers = 3u32;
        let row = 4usize; // fake head_dim=2 bf16
        let swa_len = SWA_WINDOW as usize * row;
        let swa: Vec<Vec<u8>> = (0..n_layers)
            .map(|l| (0..swa_len).map(|i| (l as usize * 7 + i) as u8).collect())
            .collect();
        let table: Vec<u32> = vec![5, 6, 9, 10, 11];
        let dense: Vec<Vec<u8>> = (0..n_layers)
            .map(|l| {
                (0..table.len() * row)
                    .map(|i| (l as usize * 13 + i) as u8)
                    .collect()
            })
            .collect();
        let data = PagedSlotData {
            n_layers,
            swa,
            table,
            dense,
        };
        let mut buf = Vec::new();
        data.encode(&mut buf);
        let mut inp: &[u8] = &buf;
        let back = PagedSlotData::decode(&mut inp).unwrap();
        assert!(inp.is_empty(), "decoding consumes all bytes");
        assert_eq!(back.n_layers, data.n_layers);
        assert_eq!(back.swa, data.swa, "SWA bit-exact");
        assert_eq!(back.table, data.table, "page table bit-exact");
        assert_eq!(back.dense, data.dense, "dense rows bit-exact");
    }

    #[test]
    fn paged_slot_codec_rejects_truncation() {
        let data = PagedSlotData {
            n_layers: 1,
            swa: vec![vec![0u8; 8]],
            table: vec![1, 2],
            dense: vec![vec![0u8; 4]],
        };
        let mut buf = Vec::new();
        data.encode(&mut buf);
        let mut inp: &[u8] = &buf[..buf.len() - 1];
        assert!(PagedSlotData::decode(&mut inp).is_err(), "truncation must be rejected");
    }

    /// F6 R-2: pure-host encode/decode round-trip of the comp5b slot segment.
    #[test]
    fn comp_slot_codec_roundtrip() {
        let data = CompSlotData {
            n_pools: 2,
            pools: vec![
                CompSlotPool {
                    layer: 1,
                    ratio: 4,
                    kv: vec![1, 2, 3, 4, 5],
                    score: vec![9, 8, 7],
                },
                CompSlotPool {
                    layer: 3,
                    ratio: 8,
                    kv: vec![],
                    score: vec![42],
                },
            ],
        };
        let mut buf = Vec::new();
        data.encode(&mut buf);
        let mut inp: &[u8] = &buf;
        let back = CompSlotData::decode(&mut inp).unwrap();
        assert!(inp.is_empty(), "decoding consumes all bytes");
        assert_eq!(back.n_pools, 2);
        assert_eq!(back.pools.len(), 2);
        assert_eq!(back.pools[0].layer, 1);
        assert_eq!(back.pools[0].ratio, 4);
        assert_eq!(back.pools[0].kv, data.pools[0].kv);
        assert_eq!(back.pools[0].score, data.pools[0].score);
        assert_eq!(back.pools[1].kv, data.pools[1].kv);
        assert_eq!(back.pools[1].score, data.pools[1].score);
    }

    /// Regression: the dense half width must hold the dense compressed layers **without an indexer**
    /// (HCA ratio=128), not just the indexer top-k; otherwise at the 128K tier
    /// `n_comp = ctx/128 > 512` overflows.
    #[test]
    fn dense_half_width_covers_hca() {
        // Official DSV4 per-layer ratios (excerpt: 0/4/128 alternating).
        let ratios = [0u32, 0, 4, 128, 4, 128, 4, 128, 0];
        // Short context: the indexer budget 512 dominates (128/128=1 +2 is far below 512).
        assert_eq!(dense_half_width(512, &ratios, 8 * 1024), 512);
        // 64K: HCA rows = 65536/128 = 512, +2 = 514 -> rounded up to 4 = 516.
        assert_eq!(dense_half_width(512, &ratios, 65_536), 516);
        // 128K: HCA rows = 1024 > 512 -> the width must grow (the old implementation used only 512 -> overflow);
        // 1026 rounded up to a multiple of 4 = 1028.
        let w = dense_half_width(512, &ratios, 131_072);
        assert_eq!(w, 1028);
        assert!(w > 512, "128K must exceed the indexer top-k");
        // With only ratio==4 layers the width is exactly the indexer budget.
        assert_eq!(dense_half_width(512, &[0u32, 4, 4, 0], 1 << 20), 512);
        // Total page-table width = RunnerParams.mSparseTopK, the kernel hard-checks
        // mSparseAttnTopK % 4 == 0 (16B cp.async page-offset loads).
        for ctx in [8 * 1024u32, 65_536, 131_072, 1 << 20] {
            let total = SWA_WINDOW + dense_half_width(512, &ratios, ctx);
            assert_eq!(total % 4, 0, "ctx={ctx} page width {total} not %4");
        }
    }

    /// `IG_DENSE_WIDE=1`: ratio-4 layers are also sized for their full dense
    /// width (fixes the dense_sel>512 truncation experiment).
    #[test]
    fn dense_wide_includes_ratio4() {
        assert!(!dense_wide_enabled(None), "unset = off");
        assert!(dense_wide_enabled(Some("1")), "=1 = on");
        assert!(!dense_wide_enabled(Some("0")), "=0 = off");
        let ratios = [0u32, 4, 4, 0];
        // Narrow (historical): only the indexer budget.
        assert_eq!(dense_half_width_with(512, &ratios, 8 * 1024, false), 512);
        // Wide: ctx/4+2 = 2050 -> up to a multiple of 4 = 2052.
        assert_eq!(dense_half_width_with(512, &ratios, 8 * 1024, true), 2052);
        // 128K ratio-4: 32770 -> 32772.
        assert_eq!(dense_half_width_with(512, &ratios, 131_072, true), 32772);
    }

    /// Regression: boundaries of `dense_sel.len()` (== capacity / == capacity+1 /
    /// gate closed but compressed rows > topk). Asserts no out-of-bounds write; overflow must be Err.
    #[test]
    fn dense_sel_length_boundary_and_failfast() {
        let dense_w = 512usize; // indexer budget of the old implementation (128K HCA n_comp=1024)
        let page = SWA_WINDOW as usize + dense_w;
        let sel: Vec<u32> = (0..dense_w as u32).collect();

        // len == capacity: exactly full, the last row lands, returns SWA+dense.
        let mut out = vec![-9i32; page];
        let n = build_page_row(0, 3, &sel, &mut out).unwrap();
        assert_eq!(n, SWA_WINDOW + dense_w as u32);
        assert_eq!(out[SWA_WINDOW as usize + dense_w - 1], (dense_w - 1) as i32);
        // Everything outside the SWA half is filled by dense, no -1 holes.
        assert!(out[SWA_WINDOW as usize..].iter().all(|&v| v >= 0));

        // len == capacity + 1 (gate closed but compressed rows > topk): must be Err, no out-of-bounds write.
        let mut sel_over = sel.clone();
        sel_over.push(9999);
        let mut out_over = vec![-1i32; page];
        let e = build_page_row(0, 3, &sel_over, &mut out_over).unwrap_err();
        let msg = e.to_string();
        assert!(msg.contains("overflow"), "error message carries the overflow marker: {msg}");
        assert!(msg.contains("513"), "error message carries len=513: {msg}");
        assert!(out_over.iter().all(|&v| v == -1), "Err path does not write out of bounds");

        // Last line of defense: truncate to capacity (keep the newest), length back to == capacity.
        let bounded = bound_dense_sel(&sel_over, dense_w as u32, 513, 0, 3);
        assert_eq!(bounded.len(), dense_w);
        assert_eq!(bounded[bounded.len() - 1], 9999, "keeps the newest row");

        // bound changes nothing when exactly equal to capacity.
        assert_eq!(bound_dense_sel(&sel, dense_w as u32, 512, 0, 3).len(), dense_w);
    }

    /// SO-5 T2a byte-match: the compact whole-block page-row arena must equal
    /// the concatenation of the shipped per-layer buffers, byte for byte, for
    /// the graph lane's `n_seq == batch_max` layout. This exercises the real
    /// `page_rows_fill_layer` used by `F3Ctx::compact_fill_layer` against a
    /// per-layer build of the same rows (same `build_page_row`), so the
    /// compaction can never silently shift a layer or a row.
    #[test]
    fn so5_head_compact_page_rows_byte_match() {
        const BM: usize = 4;
        const NL: usize = 3;
        const TOPK: usize = SWA_WINDOW as usize + 6;
        const B: usize = BM;
        let poss = [5u32, 7, 9, 11];
        let seqs = [0u32, 1, 2, 3];
        // Per-seq dense block ids, long enough for every layer's visible
        // prefix (the test slices a different prefix per layer).
        let dense: Vec<Vec<u32>> = (0..B)
            .map(|s| (0..8u32).map(|i| (s as u32 * 10 + i) as u32).collect())
            .collect();
        let n_comp = |il: usize, i: usize| -> u32 { (poss[i] as usize / (il + 2) + 1) as u32 };

        // Shipped path: one b*topk buffer per layer, concatenated.
        let mut legacy_rows: Vec<i32> = Vec::new();
        let mut legacy_lens: Vec<i32> = Vec::new();
        for il in 0..NL {
            let mut rows = vec![0i32; B * TOPK];
            let mut lens = vec![0i32; B];
            for i in 0..B {
                let n = n_comp(il, i) as usize;
                let n_vis = build_page_row(
                    seqs[i],
                    poss[i],
                    &dense[i][..n],
                    &mut rows[i * TOPK..(i + 1) * TOPK],
                )
                .unwrap();
                lens[i] = n_vis as i32;
            }
            legacy_rows.extend_from_slice(&rows);
            legacy_lens.extend_from_slice(&lens);
        }

        // Compact path: one [nl][bm][topk] arena, layer il at il*bm*topk.
        let mut rows = vec![0i32; NL * BM * TOPK];
        let mut lens = vec![0i32; NL * BM];
        for il in 0..NL {
            page_rows_fill_layer(&mut rows, &mut lens, il, BM, TOPK, B, |i, row| {
                let n = n_comp(il, i) as usize;
                build_page_row(seqs[i], poss[i], &dense[i][..n], row)
            })
            .unwrap();
        }

        // Byte identity of the consumed region: with B == BM the compact
        // layer stride equals the shipped per-layer buffer stride.
        for il in 0..NL {
            assert_eq!(
                &rows[il * BM * TOPK..(il + 1) * BM * TOPK],
                &legacy_rows[il * B * TOPK..(il + 1) * B * TOPK],
                "layer {il} page rows must be byte identical"
            );
            assert_eq!(
                &lens[il * BM..(il + 1) * BM],
                &legacy_lens[il * B..(il + 1) * B],
                "layer {il} lens must be byte identical"
            );
        }

        // The rows are not trivially equal: a permutation of two sequences
        // must change at least one byte (negative control).
        let mut rows_perm = vec![0i32; NL * BM * TOPK];
        let mut lens_perm = vec![0i32; NL * BM];
        for il in 0..NL {
            page_rows_fill_layer(&mut rows_perm, &mut lens_perm, il, BM, TOPK, B, |i, row| {
                let j = if i == 0 { 1 } else if i == 1 { 0 } else { i };
                let n = n_comp(il, i) as usize;
                build_page_row(seqs[j], poss[j], &dense[j][..n], row)
            })
            .unwrap();
        }
        assert_ne!(rows, rows_perm, "the negative control must differ");
    }

    // ---- S-1 4a (IG_PREFILL_PAGEROW_DEV): device page-row CPU equivalence ----

    /// Pure host model of the two launches the gated lane issues, in issue
    /// order: (1) `ig_route_p1_write` (cuda/routing_p1.cu
    /// `route_p1_write_kernel`) writes the dense half and the lens; (2)
    /// `ig_pagerow_dev_swa` writes the SWA ring half, the not-yet-visible -1
    /// slots and the -1 tail from that lens. The loops are literal
    /// transliterations, so the byte compare below is the CPU side of the
    /// "same page row, same lens" judgment; the dense writer itself already has
    /// an on-device A/B (`ig_route_p1_selftest`), which the engine also runs
    /// when this gate arms.
    ///
    /// `out.len()` is the page-row width (topk), `indices.len()` the index-set
    /// width (top_k), `n_mask` the host mask-read width. Every bound is checked
    /// before any write: a violation returns Err and leaves `out` untouched
    /// (no clamp, no partial fill).
    #[allow(clippy::too_many_arguments)]
    fn page_row_dev_model(
        seq: u32,
        pos: u32,
        ring_cap: u32,
        indices: &[i32],
        n_mask: u32,
        dense_tab: &[u32],
        out: &mut [i32],
        swa: u32,
    ) -> Result<u32> {
        let swa = swa as usize;
        let topk = out.len();
        let top_k = indices.len();
        if swa == 0 || topk <= swa {
            return Err(format!(
                "page row width {topk} has no dense capacity (SWA {swa})"
            )
            .into());
        }
        if top_k == 0 || top_k > topk - swa {
            return Err(format!(
                "index width {top_k} > dense capacity {}",
                topk - swa
            )
            .into());
        }
        if ring_cap == 0 {
            return Err("ring capacity 0".into());
        }
        let n_mask = n_mask as usize;
        if n_mask > dense_tab.len() {
            return Err(format!(
                "mask width {n_mask} > dense table rows {}",
                dense_tab.len()
            )
            .into());
        }
        // (1) dense half + lens: route_p1_write_kernel's integer sequence.
        let limit = topk - swa;
        let mut val = vec![i32::MAX; top_k];
        for (i, &c) in indices.iter().enumerate() {
            val[i] = if c >= 0 && (c as usize) < n_mask {
                c
            } else {
                i32::MAX
            };
        }
        let mut first = vec![false; top_k];
        for i in 0..top_k {
            let v = val[i];
            let mut f = v != i32::MAX;
            if f {
                for &prev in val.iter().take(i) {
                    if prev == v {
                        f = false;
                        break;
                    }
                }
            }
            first[i] = f;
        }
        let mut n_emit = 0usize;
        for i in 0..top_k {
            if !first[i] {
                continue;
            }
            let v = val[i];
            let mut less = 0usize;
            for j in 0..top_k {
                if first[j] && val[j] < v {
                    less += 1;
                }
            }
            if less >= limit {
                continue;
            }
            out[swa + less] = dense_tab[v as usize] as i32;
            n_emit += 1;
        }
        let w = swa + n_emit;
        // (2) SWA half and tail padding: pagerow_dev_swa_kernel.
        let n_swa = swa.min(pos as usize + 1);
        for (k, slot) in out.iter_mut().enumerate().take(n_swa) {
            let t = pos + 1 - n_swa as u32 + k as u32;
            *slot = (seq * ring_cap + t % ring_cap) as i32;
        }
        for slot in out.iter_mut().take(swa).skip(n_swa) {
            *slot = -1;
        }
        for slot in out.iter_mut().take(topk).skip(w) {
            *slot = -1;
        }
        Ok((swa + n_emit) as u32)
    }

    /// S-1 4a byte-equivalence: for the same (dense table, index set, mask
    /// width, seq, pos) the device model produces exactly the page-row bytes
    /// and lens value of the host `fill_page_row` path it replaces. The cases
    /// cover the partial SWA window (pos 0/1/127), the ring wrap (128/129), a
    /// long-context width, duplicate/invalid index slots and the exact-capacity
    /// boundary (selected == topk - swa, lens == topk).
    #[test]
    fn s1_4a_pagerow_dev_bytes_equal_host_fill() {
        let swa = SWA_WINDOW;
        let dense_w = 512u32;
        let topk = swa + dense_w;
        // Injective block table: a value/index mixup cannot cancel.
        let tab: Vec<u32> = (0..4096u32).map(|i| 100_000 + i * 7 + 13).collect();
        let cases: &[(u32, u32, usize, u32)] = &[
            // (pos, n_mask, top_k, seed)
            (0, 8, 4, 1),
            (1, 8, 4, 2),
            (127, 4, 4, 3),
            (128, 64, 8, 4),
            (129, 64, 8, 5),
            (2048, 2048, 512, 6),
            (8191, 2050, 512, 7),
        ];
        for &(pos, n_mask, top_k, seed) in cases {
            let indices: Vec<i32> = (0..top_k)
                .map(|i| match (i + seed as usize) % 7 {
                    0 => -1,
                    1 => n_mask as i32,
                    2 => 0,
                    _ => ((i * 37 + seed as usize * 11) % n_mask as usize) as i32,
                })
                .collect();
            let mut mask = vec![false; n_mask as usize];
            for &c in &indices {
                if c >= 0 && (c as usize) < n_mask as usize {
                    mask[c as usize] = true;
                }
            }
            let sel: Vec<u32> = mask
                .iter()
                .enumerate()
                .filter(|(_, &m)| m)
                .map(|(k, _)| tab[k])
                .collect();
            let mut host_row = vec![0i32; topk as usize];
            let host_lens = build_page_row(0, pos, &sel, &mut host_row).unwrap();
            let mut dev_row = vec![0i32; topk as usize];
            let dev_lens =
                page_row_dev_model(0, pos, swa, &indices, n_mask, &tab, &mut dev_row, swa)
                    .unwrap();
            assert_eq!(
                dev_lens, host_lens,
                "lens pos={pos} n_mask={n_mask} top_k={top_k}"
            );
            assert!(
                dev_lens > swa && dev_lens <= topk,
                "non-vacuous dense half (lens {dev_lens} in (SWA {swa}, topk {topk}])"
            );
            assert_eq!(
                ig_kernels::as_bytes(&dev_row),
                ig_kernels::as_bytes(&host_row),
                "page row bytes pos={pos} n_mask={n_mask} top_k={top_k}"
            );
        }
        // Exact-capacity boundary: 512 distinct selections fill the dense half
        // and the lens reaches the full row width (no -1 tail).
        let indices: Vec<i32> = (0..dense_w as i32).collect();
        let tab_full: Vec<u32> = (0..2048u32).collect();
        let mut host_row = vec![0i32; topk as usize];
        let host_lens = build_page_row(0, 4096, &tab_full[..dense_w as usize], &mut host_row).unwrap();
        let mut dev_row = vec![0i32; topk as usize];
        let dev_lens =
            page_row_dev_model(0, 4096, swa, &indices, 2048, &tab_full, &mut dev_row, swa)
                .unwrap();
        assert_eq!(dev_lens, host_lens);
        assert_eq!(dev_lens, topk, "full row: lens == sparse_topk");
        assert_eq!(
            ig_kernels::as_bytes(&dev_row),
            ig_kernels::as_bytes(&host_row)
        );
        assert!(dev_row.iter().all(|&v| v >= 0), "no -1 tail on a full row");
    }

    /// S-1 4a negative cases: out-of-range row width and an unrepresentable
    /// lens bound are refused loudly, never clamped or partially written. The
    /// engine-side `pagerow_dev_geometry` guard is pinned on the same values
    /// plus the real long-grid geometry.
    #[test]
    fn s1_4a_pagerow_dev_refuses_out_of_range_geometry() {
        let swa = SWA_WINDOW;
        let topk = swa + 512;
        let tab: Vec<u32> = (0..4096u32).collect();
        let sentinel = 0x5a5a_5a5a_i32;
        let mut out = vec![sentinel; topk as usize];

        // (a) index width past the dense capacity: lens = swa + n_emit could
        // leave the row, so it is refused instead of truncated.
        let over = vec![0i32; 513];
        let e = page_row_dev_model(0, 2048, swa, &over, 2048, &tab, &mut out, swa).unwrap_err();
        assert!(e.to_string().contains("dense capacity"), "{e}");
        assert!(
            out.iter().all(|&v| v == sentinel),
            "refusal must not write"
        );

        // (b) mask width past the uploaded block table.
        let e = page_row_dev_model(0, 2048, swa, &[0, 1], 5000, &tab, &mut out, swa).unwrap_err();
        assert!(e.to_string().contains("dense table rows"), "{e}");
        assert!(out.iter().all(|&v| v == sentinel));

        // (c) no ring arithmetic / no dense capacity at all.
        let e = page_row_dev_model(0, 2048, 0, &[0], 2048, &tab, &mut out, swa).unwrap_err();
        assert!(e.to_string().contains("ring capacity"), "{e}");
        let e = page_row_dev_model(0, 2048, swa, &[0], 2048, &tab, &mut out, 0).unwrap_err();
        assert!(e.to_string().contains("dense capacity"), "{e}");
        assert!(out.iter().all(|&v| v == sentinel));

        // Engine guard: the real long-grid geometry (8192 ctx, ratio 4 ->
        // n_comp 2048; sparse_topk 640) is accepted.
        assert!(pagerow_dev_geometry(topk, swa, 512, 2048, 2050, 2048).is_ok());
        for (tk, s, idx_w, n_mask, table_rows, mask_rows, tag) in [
            (topk, swa, 513u32, 2048u32, 2048u32, 2048u32, "idx > capacity"),
            (topk, swa, 512, 512, 2048, 2048, "n_mask <= idx"),
            (topk, swa, 512, 2048, 2048, 2047, "mask_rows < n_mask"),
            (topk, swa, 512, 2048, 2047, 2048, "table_rows < n_mask"),
            (swa, swa, 512, 2048, 2048, 2048, "no dense capacity"),
            (topk, 0, 512, 2048, 2048, 2048, "no SWA prefix"),
            (topk, swa, 0, 2048, 2048, 2048, "zero index width"),
        ] {
            let e = pagerow_dev_geometry(tk, s, idx_w, n_mask, table_rows, mask_rows).unwrap_err();
            let msg = e.to_string();
            assert!(
                msg.contains("IG_PREFILL_PAGEROW_DEV"),
                "{tag}: {msg}"
            );
        }
    }
}
