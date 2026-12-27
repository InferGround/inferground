//! Actual rank-local placement and committed request state for capacity serving.
//! This adapter stores addressing metadata; it has no legacy KV payload surface.
use crate::dp_attn::ReqOwnership;
use crate::kv::{KvConfig, KvDtype};
use crate::ownership::BlockSet;
use crate::rank_arena::{ArenaDevice, RankArena, RankGeometry};
use crate::mrope::MropePositions;
use crate::serving_batch::{
    BatchLimits, CollectiveMode, ForeignInput, PackedBatch, PooledInputs, ReceivedInput, RANKS, RequestPhase, RopeInput,
    SequenceInput,
};
use crate::{Error, Result};
use hy4f_kernels::{Fp8Error, Fp8Result};
use std::collections::{BTreeMap, BTreeSet};

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-requests: {value}"))
}
pub struct PlacementRows {
    rows: BTreeMap<u32, Vec<u32>>,
    request_capacity: u32,
}
impl PlacementRows {
    fn new(request_capacity: u32) -> Self {
        Self {
            rows: BTreeMap::new(),
            request_capacity,
        }
    }
}
impl Default for PlacementRows {
    fn default() -> Self {
        Self::new(128)
    }
}
impl ArenaDevice for PlacementRows {
    fn attach_request_at(&mut self, row: u32, table: &[u32]) -> Fp8Result<()> {
        if row >= self.request_capacity || table.is_empty() {
            return Err(Fp8Error::InvalidArgument("invalid actual placement row"));
        }
        if let Some(old) = self.rows.get(&row) {
            if old != table {
                return Err(Fp8Error::InvalidArgument(
                    "actual placement row already differs",
                ));
            }
        } else {
            self.rows.insert(row, table.to_vec());
        }
        Ok(())
    }
    fn clear_request_at(&mut self, row: u32) -> Fp8Result<()> {
        if self.rows.remove(&row).is_none() {
            return Err(Fp8Error::InvalidArgument(
                "actual placement row is not installed",
            ));
        }
        Ok(())
    }
}
struct Request {
    handle: BlockSet,
    seq: u64,
    reserved: u32,
    prefix: u32,
    /// The committed prefix at admission: the prefix-cache hit, 0 without one.
    hit: u32,
    /// The request's mRoPE positions ([`Requests::set_rope`]); `None` (text) by default.
    rope: Option<Box<MropePositions>>,
}
/// A local request's (slot, generation, local block table), for the prefix ledgers.
pub type LocalTable = (u32, u32, Vec<u32>);
pub struct Chunk<'a> {
    pub request_id: u32,
    pub tokens: &'a [u32],
    pub phase: RequestPhase,
}
pub(super) struct PrefixCommit {
    pub request_id: u32,
    pub slot: u32,
    pub generation: u32,
    pub start: u32,
    pub end: u32,
}
/// Minted by the complete native forward only after actual final readers drain.
pub(super) struct Commit {
    pub owner: u64,
    pub(super) epoch: u64,
    pub(super) arena: usize,
    pub(super) ownership: usize,
    pub(super) prefixes: Vec<PrefixCommit>,
}
pub struct Requests {
    arena: Box<RankArena<PlacementRows>>,
    ownership: Box<ReqOwnership>,
    limits: BatchLimits,
    rank: u8,
    local: BTreeMap<u32, Request>,
    committed_epoch: u64,
    poisoned: bool,
    runtime_owner: Option<u64>,
}
impl Requests {
    pub fn new(rank: u8, pool_tokens: u32, limits: BatchLimits) -> Result<Self> {
        if usize::from(rank) >= RANKS
            || pool_tokens == 0
            || !pool_tokens.is_multiple_of(128)
            || pool_tokens > crate::serving_mla::MAX_POOL_TOKENS
            || limits.prefill_tokens_per_rank() as usize > crate::serving_batch::MAX_STEP_ROWS
        {
            return Err(error(
                "invalid rank, physical pool or initial NN chunk budget",
            ));
        }
        // Only the existing address geometry is used here. Actual FP8 raw576 and
        // index-K allocations/budgets belong to the serving GPU owners.
        let cfg = KvConfig {
            layers: 1,
            full_layers: vec![0],
            block_tokens: 128,
            max_tokens: limits.model_context(),
            dtype: KvDtype::Bf16,
        };
        let request_capacity = limits.request_capacity();
        let geometry = RankGeometry::derive(
            rank,
            RANKS as u8,
            pool_tokens / 128,
            cfg.blocks_per_request(),
            request_capacity,
        )
        .map_err(error)?;
        let arena = RankArena::new(
            rank,
            geometry.local_geometry(&cfg).map_err(error)?,
            PlacementRows::new(request_capacity),
        )
        .map_err(error)?;
        Ok(Self {
            arena: Box::new(arena),
            ownership: Box::new(ReqOwnership::new(RANKS as u8).map_err(error)?),
            limits,
            rank,
            local: BTreeMap::new(),
            committed_epoch: 0,
            poisoned: false,
            runtime_owner: None,
        })
    }
    pub fn check_admission(&self, request_id: u32, seq: u64, reserved_tokens: u32) -> Result<u8> {
        if self.poisoned
            || seq == u64::MAX
            || request_id >= self.limits.request_capacity()
            || reserved_tokens == 0
            || reserved_tokens > self.limits.model_context()
        {
            return Err(error(
                "admission id, total context or request owner refused",
            ));
        }
        let rank = self.ownership.owner_of_seq(seq);
        if self.ownership.owner_rank(request_id).is_ok() {
            return Err(error("request id is already admitted"));
        }
        let blocks = reserved_tokens.div_ceil(128);
        if rank == self.rank
            && (self.local.len() >= self.limits.active_per_rank() as usize
                || blocks > self.arena.pool().free_count())
        {
            return Err(error(
                "NOT_RESIDENT: actual local page or active request budget is exhausted",
            ));
        }
        let mut probe = self.ownership.clone();
        probe.admit(request_id, seq).map_err(error)?;
        Ok(rank)
    }
    pub fn admit(&mut self, request_id: u32, seq: u64, reserved_tokens: u32) -> Result<u8> {
        let rank = self.check_admission(request_id, seq, reserved_tokens)?;
        let blocks = reserved_tokens.div_ceil(128);
        self.ownership.admit(request_id, seq).map_err(error)?;
        if rank == self.rank {
            if let Err(e) = self.arena.alloc(request_id, blocks, &self.ownership) {
                // Device placement may have partly changed; never reuse this owner.
                self.poisoned = true;
                return Err(error(e));
            }
            let slot = self
                .arena
                .bridge()
                .slot_of(request_id)
                .ok_or_else(|| error("actual admitted slot is missing"))?;
            let handle = self
                .arena
                .pool()
                .owned(slot)
                .ok_or_else(|| error("actual owned block set is missing"))?
                .clone();
            self.local.insert(
                request_id,
                Request {
                    handle,
                    seq,
                    reserved: reserved_tokens,
                    prefix: 0,
                    hit: 0,
                    rope: None,
                },
            );
        }
        Ok(rank)
    }
    /// [`Self::admit`] for a request whose first `borrowed.len()` pages are a prefix-cache
    /// hit: the request's table starts
    /// with those cache-held local blocks, `reserved_tokens` is its whole extent (prompt
    /// plus output) and only the part past the hit is allocated. Its committed prefix
    /// starts at the hit. With no borrowed block this is [`Self::admit`]. Returns the
    /// owner rank, and for a local request its (slot, generation, table) for the ledgers.
    pub fn admit_with_prefix(
        &mut self,
        request_id: u32,
        seq: u64,
        reserved_tokens: u32,
        borrowed: &[u32],
    ) -> Result<(u8, Option<LocalTable>)> {
        if borrowed.is_empty() {
            let rank = self.admit(request_id, seq, reserved_tokens)?;
            return Ok((rank, None));
        }
        let hit = u32::try_from(borrowed.len()).map_err(error)? * 128;
        let blocks = reserved_tokens.div_ceil(128);
        if hit >= reserved_tokens || blocks <= borrowed.len() as u32 {
            return Err(error("a prefix hit must leave the request at least one page of its own"));
        }
        self.check_admission(request_id, seq, reserved_tokens - hit)?;
        let rank = self.ownership.owner_of_seq(seq);
        if rank != self.rank {
            return Err(error("a prefix hit is admitted on its own rank only"));
        }
        self.ownership.admit(request_id, seq).map_err(error)?;
        let fresh = blocks - borrowed.len() as u32;
        if let Err(e) = self.arena.alloc_with_borrowed(request_id, borrowed, fresh, &self.ownership) {
            self.poisoned = true;
            return Err(error(e));
        }
        let slot = self
            .arena
            .bridge()
            .slot_of(request_id)
            .ok_or_else(|| error("actual admitted slot is missing"))?;
        let handle = self
            .arena
            .pool()
            .owned(slot)
            .ok_or_else(|| error("actual owned block set is missing"))?
            .clone();
        let table = (slot, handle.epoch, handle.blocks.clone());
        self.local.insert(request_id, Request { handle, seq, reserved: reserved_tokens, prefix: hit, hit, rope: None });
        Ok((rank, Some(table)))
    }
    /// The prefix-cache count invariant of the arena pool (`BlockPool::check_cache_counts`).
    pub fn check_cache_counts(&self) -> Result<()> {
        self.arena.pool().check_cache_counts()
    }
    /// The arena pool, for the prefix cache's holds.
    pub(super) fn pool_mut(&mut self) -> &mut crate::ownership::BlockPool {
        self.arena.pool_mut()
    }
    /// The local request's table (local blocks), for handing its pages to the cache.
    pub fn table(&self, request_id: u32) -> Result<&[u32]> {
        self.local
            .get(&request_id)
            .map(|r| r.handle.blocks.as_slice())
            .ok_or_else(|| error("request is not local"))
    }
    pub fn plan(
        &self,
        chunks: &[Chunk<'_>],
        mode: CollectiveMode,
    ) -> Result<PackedBatch<'_, PlacementRows>> {
        self.plan_drafts(chunks, mode, 0)
    }
    /// As `plan`, with every `Draft` chunk's row `draft_offset` positions after the
    /// committed prefix: the draft after the second reads the MTP layer's
    /// speculative rows the earlier MTP-only steps of this step wrote before it. Only
    /// `Draft` chunks may be offset.
    pub fn plan_drafts(
        &self,
        chunks: &[Chunk<'_>],
        mode: CollectiveMode,
        draft_offset: u32,
    ) -> Result<PackedBatch<'_, PlacementRows>> {
        if self.poisoned {
            return Err(error("request owner is poisoned"));
        }
        if draft_offset != 0 && chunks.iter().any(|chunk| chunk.phase != RequestPhase::Draft) {
            return Err(error("only draft rows may start after the committed prefix"));
        }
        let inputs = self.inputs(chunks, draft_offset, &[])?;
        PackedBatch::build_rank(&self.ownership, &self.arena, self.limits, &inputs, mode)
    }
    /// As `plan`, for this rank's part of a pooled extend step (context-parallel prefill): its
    /// chunks, the rows it computes of other ranks' prompts (`foreign`, after its own sequences,
    /// in the scratch region of `scratch_tokens` slots), and `received`, rows other ranks compute
    /// of its prompts right after their committed prefixes, as (request, rows): a chunk of such a
    /// request starts after them.
    pub fn plan_pooled(
        &self,
        chunks: &[Chunk<'_>],
        foreign: &[ForeignInput<'_>],
        received: &[(u32, u32)],
        scratch_tokens: u32,
    ) -> Result<PackedBatch<'_, PlacementRows>> {
        if self.poisoned {
            return Err(error("request owner is poisoned"));
        }
        let inputs = self.inputs(chunks, 0, received)?;
        let received = received
            .iter()
            .map(|&(request_id, rows)| {
                let request = self.local.get(&request_id).ok_or_else(|| error("received rows have no actual local request"))?;
                let to = request.prefix.checked_add(rows).ok_or_else(|| error("received rows overflow"))?;
                if to > request.reserved {
                    return Err(error("received rows exceed the explicitly reserved input plus output capacity"));
                }
                Ok(ReceivedInput { request_id, handle: &request.handle, from: request.prefix, rows })
            })
            .collect::<Result<Vec<_>>>()?;
        let pooled = PooledInputs { foreign, received: &received, scratch_tokens };
        PackedBatch::build_rank_pooled(
            &self.ownership,
            &self.arena,
            self.limits,
            &inputs,
            CollectiveMode::Extend,
            Some(&pooled),
        )
    }
    /// The batch inputs of `chunks`: each from its request's committed prefix, plus `draft_offset`
    /// for a draft and the rows `received` lists for it in a pooled step.
    fn inputs<'s, 'c>(
        &'s self,
        chunks: &[Chunk<'c>],
        draft_offset: u32,
        received: &[(u32, u32)],
    ) -> Result<Vec<SequenceInput<'c>>>
    where
        's: 'c,
    {
        chunks
            .iter()
            .map(|chunk| {
                let request = self
                    .local
                    .get(&chunk.request_id)
                    .ok_or_else(|| error("chunk has no actual local request"))?;
                let before = received.iter().find(|&&(id, _)| id == chunk.request_id).map_or(0, |&(_, n)| n);
                let prefix = request
                    .prefix
                    .checked_add(draft_offset)
                    .and_then(|p| p.checked_add(before))
                    .ok_or_else(|| error("chunk position overflow"))?;
                // Rows are written from the committed prefix on; a borrowed (cache-held)
                // block lies wholly before it and is only read.
                let borrowed = self.arena.pool().borrowed_len(request.handle.req_slot);
                if u64::from(prefix) < u64::from(borrowed) * 128 {
                    return Err(error("a chunk would write a borrowed prefix-cache page"));
                }
                let end = prefix
                    .checked_add(u32::try_from(chunk.tokens.len()).map_err(error)?)
                    .ok_or_else(|| error("chunk position overflow"))?;
                if end > request.reserved {
                    return Err(error(
                        "chunk exceeds the explicitly reserved input plus output capacity",
                    ));
                }
                Ok(SequenceInput {
                    request_id: chunk.request_id,
                    rank: self.rank,
                    handle: &request.handle,
                    prefix_len: prefix,
                    token_ids: chunk.tokens,
                    phase: chunk.phase,
                    draft_offset: if chunk.phase == RequestPhase::Draft { draft_offset } else { 0 },
                    rope: request.rope.as_deref().map_or(RopeInput::Text, RopeInput::Mrope),
                })
            })
            .collect()
    }
    pub(super) fn commit(&mut self, receipt: Commit) -> Result<()> {
        if self.poisoned
            || self.runtime_owner != Some(receipt.owner)
            || receipt.epoch <= self.committed_epoch
            || (receipt.arena, receipt.ownership) != self.identity()
        {
            return Err(error("stale, foreign or poisoned completed epoch"));
        }
        let mut seen = BTreeSet::new();
        for row in &receipt.prefixes {
            let current = self
                .local
                .get(&row.request_id)
                .ok_or_else(|| error("completed request is not local"))?;
            if !seen.insert(row.request_id)
                || row.slot != current.handle.req_slot
                || row.generation != current.handle.epoch
                || row.start != current.prefix
                || row.end <= row.start
                || row.end > current.reserved
                || self.arena.pool().owned(row.slot) != Some(&current.handle)
            {
                return Err(error(
                    "completed prefix identity, generation, extent or actual pool disagrees",
                ));
            }
        }
        for row in receipt.prefixes {
            self.local
                .get_mut(&row.request_id)
                .expect("validated actual request")
                .prefix = row.end;
        }
        self.committed_epoch = receipt.epoch;
        Ok(())
    }
    /// # Safety
    /// The actual capacity runtime must have drained all readers of this arena.
    pub(super) unsafe fn retire_quiescent(&mut self, request_id: u32, seq: u64) -> Result<()> {
        if self.poisoned || self.ownership.admission_seq(request_id) != Some(seq) {
            return Err(error(
                "retirement admission sequence or request owner changed",
            ));
        }
        if self.ownership.owner_rank(request_id).map_err(error)? == self.rank {
            let request = self
                .local
                .get(&request_id)
                .ok_or_else(|| error("actual local retirement request missing"))?;
            if request.seq != seq {
                return Err(error("actual local retirement sequence changed"));
            }
            if let Err(e) = unsafe {
                self.arena
                    .retire_quiescent(request_id, &request.handle, &self.ownership)
            } {
                self.poisoned = true;
                return Err(error(e));
            }
            self.local.remove(&request_id);
        }
        self.ownership.retire(request_id, seq).map_err(error)
    }
    pub(super) fn validate_runtime(
        &self,
        rank: u8,
        tokens: u32,
        rows: usize,
        active_per_rank: u32,
    ) -> Result<()> {
        if self.poisoned
            || rank != self.rank
            || self.arena.geometry().blocks.checked_mul(128) != Some(tokens)
            || self.limits.prefill_tokens_per_rank() as usize > rows
            || self.limits.active_per_rank() != active_per_rank
        {
            return Err(error(
                "actual request rank, pool or chunk budget differs from runtime",
            ));
        }
        Ok(())
    }
    pub(super) fn check_retirement(&self, request_id: u32, seq: u64) -> Result<()> {
        if self.poisoned || self.ownership.admission_seq(request_id) != Some(seq) {
            return Err(error(
                "retirement admission sequence or request owner changed",
            ));
        }
        Ok(())
    }
    pub(super) fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    pub(super) fn bind_runtime(&mut self, owner: u64) -> Result<()> {
        if self.poisoned || owner == 0 || self.runtime_owner.is_some_and(|old| old != owner) {
            return Err(error(
                "request pool is already bound to another actual runtime",
            ));
        }
        self.runtime_owner = Some(owner);
        Ok(())
    }
    /// Give a local request with images its mRoPE positions: every later plan positions its rows
    /// by them ([`RopeInput::Mrope`]) instead of by the sequence position. Once, for its whole
    /// prompt, before any row past its admission is committed. A prefix-cache hit is allowed
    /// (requests with images are cached in their image's namespace): its rows are already in the
    /// cache, and every row planned after it takes the positions of its own sequence index, also
    /// when the hit ends inside the image's pads.
    pub fn set_rope(&mut self, request_id: u32, positions: MropePositions) -> Result<()> {
        if self.poisoned {
            return Err(error("request owner is poisoned"));
        }
        let request = self.local.get_mut(&request_id).ok_or_else(|| error("request is not local"))?;
        if request.rope.is_some() || request.prefix != request.hit {
            return Err(error("mRoPE positions are set once, before any row past the admission is committed"));
        }
        if positions.is_empty() || positions.len() > request.reserved {
            return Err(error("mRoPE positions must cover a prompt within the reserved context"));
        }
        request.rope = Some(Box::new(positions));
        Ok(())
    }
    pub fn prefix(&self, request_id: u32) -> Result<u32> {
        self.local
            .get(&request_id)
            .map(|r| r.prefix)
            .ok_or_else(|| error("request is not local"))
    }
    /// The local request's reserved extent (prompt plus output plus the speculative rows):
    /// no row of it is ever planned at or past this position.
    pub fn reserved(&self, request_id: u32) -> Result<u32> {
        self.local
            .get(&request_id)
            .map(|r| r.reserved)
            .ok_or_else(|| error("request is not local"))
    }
    /// The rank's KV pool, in tokens.
    pub fn pool_tokens(&self) -> u32 {
        self.arena.pool().blocks() * 128
    }
    pub fn available_tokens(&self) -> u32 {
        self.arena.pool().free_count() * 128
    }
    pub fn local_requests(&self) -> usize {
        self.local.len()
    }
    pub(super) fn identity(&self) -> (usize, usize) {
        (
            std::ptr::from_ref(self.arena.as_ref()) as usize,
            std::ptr::from_ref(self.ownership.as_ref()) as usize,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn limits() -> BatchLimits {
        limits_with_active(16)
    }
    fn limits_with_active(active: u32) -> BatchLimits {
        let raw = serde_json::json!({
            "num_hidden_layers":1,"num_nextn_predict_layers":1,
            "rope_parameters":{"rope_theta":8000000,"rope_type":"default"},
            "qk_rope_head_dim":64,"qk_nope_head_dim":192,"v_head_dim":256,
            "kv_lora_rank":512,"q_lora_rank":2048,"indexer_rope_interleave":true,
            "index_head_dim":128,"index_n_heads":32,"index_topk":2048,
            "indexer_types":["full"],"vocab_size":154880,"max_position_embeddings":1048576
        });
        let config =
            crate::config::Hy4fConfig::from_json(&serde_json::to_vec(&raw).unwrap()).unwrap();
        BatchLimits::from_config(&config, active, 64).unwrap()
    }
    #[test]
    fn wider_capacity_places_high_ids_and_keeps_the_full_context_budget() {
        let rank = (RANKS - 1) as u8;
        let pool = 1_048_576;
        let reserved = 9_216;
        for active in [24, 32] {
            let limits = limits_with_active(active);
            let capacity = limits.request_capacity();
            let mut requests = Requests::new(rank, pool, limits).unwrap();
            for id in 0..capacity {
                assert_eq!(
                    requests.admit(id, u64::from(id), reserved).unwrap(),
                    (id % RANKS as u32) as u8
                );
            }
            assert_eq!(requests.local_requests(), active as usize);
            assert_eq!(requests.available_tokens(), pool - active * reserved);
            let sequence = u64::from(capacity) + u64::from(rank);
            assert!(requests.check_admission(capacity, sequence, reserved).is_err());
            assert!(unsafe { requests.retire_quiescent(capacity - 1, sequence) }.is_err());
            unsafe { requests.retire_quiescent(0, 0) }.unwrap();
            assert!(requests.check_admission(0, sequence, reserved).is_err());
            for id in 1..capacity {
                unsafe { requests.retire_quiescent(id, u64::from(id)) }.unwrap();
            }
            assert_eq!(requests.available_tokens(), pool);
            let id = capacity - 1;
            assert_eq!(requests.admit(id, sequence, pool).unwrap(), rank);
            assert_eq!(requests.available_tokens(), 0);
            assert!(requests.check_admission(0, sequence + RANKS as u64, 1).is_err());
            unsafe { requests.retire_quiescent(id, sequence) }.unwrap();
            assert_eq!(requests.available_tokens(), pool);
        }
    }
    #[test]
    fn admission_preflight_does_not_consume_actual_pages_or_sequence() {
        let mut requests = Requests::new(0, 256, limits()).unwrap();
        for _ in 0..128 {
            assert_eq!(requests.check_admission(0, 0, 129).unwrap(), 0);
            assert_eq!(requests.available_tokens(), 256);
            assert_eq!(requests.local_requests(), 0);
        }
        requests.admit(0, 0, 129).unwrap();
        assert_eq!(requests.available_tokens(), 0);
        assert!(requests.check_admission(1, 8, 1).is_err());
        assert!(requests.check_admission(0, 8, 1).is_err());
        assert_eq!(requests.prefix(0).unwrap(), 0);
        assert_eq!(requests.local_requests(), 1);
        // Foreign admissions use no local pages but still obey the real sequence.
        assert_eq!(requests.check_admission(1, 9, 1).unwrap(), 1);
        requests.admit(1, 9, 1).unwrap();
        assert!(requests.check_admission(2, 1, 1).is_err());
        assert_eq!(requests.check_admission(2, 17, 1).unwrap(), 1);
        assert_eq!(requests.check_admission(2, 17, 1).unwrap(), 1);
        assert_eq!(requests.available_tokens(), 0);
        assert_eq!(requests.local_requests(), 1);
    }
    fn cpu_receipt(requests: &Requests, epoch: u64, chunks: &[Chunk<'_>]) -> Commit {
        let plan = requests.plan(chunks, CollectiveMode::Extend).unwrap();
        let prefixes = plan
            .sequences()
            .iter()
            .map(|s| PrefixCommit {
                request_id: s.request_id,
                slot: s.slot,
                generation: s.epoch,
                start: s.prefix_len,
                end: s.prefix_len + s.rows.len() as u32,
            })
            .collect();
        let (arena, ownership) = requests.identity();
        Commit {
            owner: 9,
            epoch,
            arena,
            ownership,
            prefixes,
        }
    }
    #[test]
    fn failed_actual_reservation_never_admits_or_shrinks_the_logical_context() {
        let mut requests = Requests::new(0, 512, limits()).unwrap();
        requests.admit(0, 0, 260).unwrap();
        assert_eq!(requests.available_tokens(), 128);
        assert!(
            requests
                .admit(8, 8, 256)
                .unwrap_err()
                .to_string()
                .contains("NOT_RESIDENT")
        );
        assert!(requests.ownership.owner_rank(8).is_err());
        assert_eq!(requests.available_tokens(), 128);
        requests.admit(1, 1, 1048576).unwrap();
        assert_eq!(requests.local_requests(), 1);
        assert!(requests.admit(2, u64::MAX, 1).is_err());
        assert!(requests.admit(8, 8, 1048577).is_err());
        assert_eq!(requests.limits.model_context(), 1048576);
        assert_eq!(requests.prefix(0).unwrap(), 0);
        assert!(requests.prefix(1).is_err());
    }
    /// The receipt of a pooled plan as the forward mints it: local sequences from their committed
    /// prefix, foreign ones skipped, received-only requests from their committed prefix.
    fn pooled_receipt(plan: &PackedBatch<'_, PlacementRows>, requests: &Requests, epoch: u64) -> Commit {
        let prefixes = plan
            .sequences()
            .iter()
            .filter(|s| s.foreign.is_none())
            .map(|s| PrefixCommit {
                request_id: s.request_id,
                slot: s.slot,
                generation: s.epoch,
                start: s.committed(),
                end: s.prefix_len + s.rows.len() as u32,
            })
            .chain(plan.received_only().iter().map(|r| PrefixCommit {
                request_id: r.request_id,
                slot: r.slot,
                generation: r.epoch,
                start: r.from,
                end: r.to,
            }))
            .collect();
        let (arena, ownership) = requests.identity();
        Commit { owner: 9, epoch, arena, ownership, prefixes }
    }
    #[test]
    fn a_pooled_plan_commits_received_rows_with_the_step_and_leaves_foreign_rows_alone() {
        let mut requests = Requests::new(0, 1024, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        requests.admit(0, 0, 512).unwrap();
        requests.admit(8, 8, 256).unwrap();
        let tokens: Vec<u32> = (0..32).collect();
        let chunks = [Chunk { request_id: 0, tokens: &tokens[..16], phase: RequestPhase::Extend }];
        let foreign = [ForeignInput { request_id: 5, owner: 5, slot: 0, epoch: 0, start: 0, token_ids: &tokens, region: 0 }];
        let received = [(0, 256), (8, 128)];
        let plan = requests.plan_pooled(&chunks, &foreign, &received, 256).unwrap();
        let seqs = plan.sequences();
        assert_eq!(seqs.len(), 2);
        assert_eq!((seqs[0].request_id, seqs[0].prefix_len, seqs[0].committed()), (0, 256, 0));
        assert!(seqs[1].foreign.is_some());
        assert_eq!(plan.received_only().len(), 1);
        assert_eq!((plan.received_only()[0].from, plan.received_only()[0].to), (0, 128));
        let receipt = pooled_receipt(&plan, &requests, 1);
        drop(plan);
        requests.commit(receipt).unwrap();
        assert_eq!((requests.prefix(0).unwrap(), requests.prefix(8).unwrap()), (256 + 16, 128));
        // Rows past the reservation, or for a request not local, are refused before any plan.
        assert!(requests.plan_pooled(&[], &[], &[(8, 129)], 256).is_err());
        assert!(requests.plan_pooled(&[], &[], &[(1, 128)], 256).is_err());
        // Without a pooled part the plan is the plain one.
        let plain = requests.plan_pooled(&chunks, &[], &[], 256).unwrap();
        assert_eq!(plain.sequences()[0].prefix_len, 272);
        assert!(plain.received_only().is_empty());
    }
    #[test]
    fn full_receipt_validation_precedes_all_prefix_mutation() {
        let mut requests = Requests::new(0, 512, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        requests.admit(0, 0, 256).unwrap();
        requests.admit(8, 8, 256).unwrap();
        let tokens = [3, 5, 7];
        let chunks = [
            Chunk {
                request_id: 0,
                tokens: &tokens,
                phase: RequestPhase::Extend,
            },
            Chunk {
                request_id: 8,
                tokens: &tokens[..2],
                phase: RequestPhase::Extend,
            },
        ];
        for kind in 0..6 {
            let mut receipt = cpu_receipt(&requests, 1, &chunks);
            match kind {
                0 => receipt.prefixes[1].generation += 1,
                1 => receipt.prefixes[1].start = 1,
                2 => receipt.prefixes[1].end = 257,
                3 => receipt.ownership += 1,
                4 => receipt.owner = 10,
                _ => receipt.prefixes[1].request_id = 0,
            }
            assert!(requests.commit(receipt).is_err());
            assert_eq!(requests.prefix(0).unwrap(), 0);
            assert_eq!(requests.prefix(8).unwrap(), 0);
        }
        requests.commit(cpu_receipt(&requests, 1, &chunks)).unwrap();
        assert_eq!(requests.prefix(0).unwrap(), 3);
        assert_eq!(requests.prefix(8).unwrap(), 2);
        assert!(requests.commit(cpu_receipt(&requests, 1, &chunks)).is_err());
        let plan = requests
            .plan(
                &[Chunk {
                    request_id: 8,
                    tokens: &[11],
                    phase: RequestPhase::Decode,
                }],
                CollectiveMode::Decode,
            )
            .unwrap();
        assert_eq!(plan.rows()[0].position, 2);
        assert_eq!(plan.rows()[0].token_id, 11);
    }
    /// A DFly draft block is planned at the committed prefix (the anchor, the position the
    /// next verify's first row takes): the bonus token there and its mask tokens after it, at
    /// most up to the reserved extent; only `Draft` rows may be offset past the prefix.
    #[test]
    fn a_draft_block_is_planned_at_the_anchor_within_the_reservation() {
        let mut requests = Requests::new(0, 512, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        requests.admit(0, 0, 70).unwrap();
        let prompt: Vec<u32> = (0..64).collect();
        let chunks = [Chunk { request_id: 0, tokens: &prompt, phase: RequestPhase::Extend }];
        requests.commit(cpu_receipt(&requests, 1, &chunks)).unwrap();
        assert_eq!((requests.prefix(0).unwrap(), requests.reserved(0).unwrap()), (64, 70));
        let block = [42, 120_009, 120_009, 120_009, 120_009, 120_009];
        let draft = [Chunk { request_id: 0, tokens: &block, phase: RequestPhase::DraftBlock }];
        let plan = requests.plan_drafts(&draft, CollectiveMode::Decode, 0).unwrap();
        // The block fills the reservation exactly (64..70).
        assert_eq!(plan.rows().iter().map(|r| r.position).collect::<Vec<_>>(), (64..70).collect::<Vec<_>>());
        assert_eq!(plan.rows()[0].token_id, 42);
        assert_eq!(plan.sequences()[0].phase, RequestPhase::DraftBlock);
        assert_eq!(plan.sequences()[0].draft_offset, 0);
        // A draft block is never offset; a block past the reservation is refused.
        assert!(requests.plan_drafts(&draft, CollectiveMode::Decode, 1).is_err());
        let long = [42; 7];
        let too_long = [Chunk { request_id: 0, tokens: &long, phase: RequestPhase::DraftBlock }];
        assert!(requests.plan_drafts(&too_long, CollectiveMode::Decode, 0).is_err());
        assert!(requests.reserved(8).is_err());
    }
    #[test]
    fn retired_page_reuse_refuses_the_previous_generation_receipt() {
        let mut requests = Requests::new(0, 256, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        for turn in 0..128u64 {
            requests.admit(0, turn * 8, 256).unwrap();
            let chunks = [Chunk {
                request_id: 0,
                tokens: &[3, 5],
                phase: RequestPhase::Extend,
            }];
            let old = cpu_receipt(&requests, turn * 2 + 1, &chunks);
            requests
                .commit(cpu_receipt(&requests, turn * 2 + 1, &chunks))
                .unwrap();
            assert_eq!(requests.prefix(0).unwrap(), 2);
            unsafe { requests.retire_quiescent(0, turn * 8) }.unwrap();
            assert_eq!(requests.available_tokens(), 256);
            requests.admit(0, turn * 8 + 1, 1).unwrap();
            // Foreign admission only; local metadata remains empty and no page is held.
            assert_eq!(requests.local_requests(), 0);
            unsafe { requests.retire_quiescent(0, turn * 8 + 1) }.unwrap();
            assert!(requests.commit(old).is_err());
        }
    }
    #[test]
    fn a_prefix_hit_borrows_cache_pages_and_resumes_after_them() {
        let mut requests = Requests::new(0, 512, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        // Request 0 (two pages) finishes; the cache takes its first page.
        requests.admit(0, 0, 256).unwrap();
        let first = requests.table(0).unwrap()[0];
        requests.pool_mut().tree_take(&[first]).unwrap();
        unsafe { requests.retire_quiescent(0, 0) }.unwrap();
        // The page outlives the request: the cache still holds it.
        assert_eq!(requests.available_tokens(), 512 - 128);
        // Request 1 hits that page: its table starts with it, its prefix is 128, and only
        // its own two pages (prompt + output = 300 tokens, three pages) are allocated.
        let (rank, local) = requests.admit_with_prefix(1, 8, 300, &[first]).unwrap();
        assert_eq!(rank, 0);
        let (_, _, table) = local.unwrap();
        assert_eq!((table.len(), table[0]), (3, first));
        assert_eq!(requests.prefix(1).unwrap(), 128);
        assert_eq!(requests.available_tokens(), 512 - 3 * 128);
        requests.arena.pool().check_cache_counts().unwrap();
        // A chunk resumes at the hit; the borrowed page is never a write target.
        let chunks = [Chunk { request_id: 1, tokens: &[3, 5], phase: RequestPhase::Extend }];
        let batch = requests.plan(&chunks, CollectiveMode::Extend).unwrap();
        assert!(batch.rows().iter().all(|row| row.position >= 128));
        // Retiring it frees its own pages; the cache's page stays until the cache drops it.
        unsafe { requests.retire_quiescent(1, 8) }.unwrap();
        assert_eq!(requests.available_tokens(), 512 - 128);
        requests.pool_mut().tree_drop(&[first]).unwrap();
        assert_eq!(requests.available_tokens(), 512);
        requests.arena.pool().check_cache_counts().unwrap();
        // Refusals: a hit that leaves no page of the request's own.
        requests.pool_mut().tree_take(&[first]).ok();
    }
    #[test]
    fn a_hit_must_leave_the_request_a_page_of_its_own() {
        let mut requests = Requests::new(0, 512, limits()).unwrap();
        requests.admit(0, 0, 128).unwrap();
        let first = requests.table(0).unwrap()[0];
        requests.pool_mut().tree_take(&[first]).unwrap();
        unsafe { requests.retire_quiescent(0, 0) }.unwrap();
        assert!(requests.admit_with_prefix(1, 8, 128, &[first]).is_err());
        assert_eq!(requests.local_requests(), 0);
    }
    #[test]
    fn actual_boxed_identity_and_single_runtime_binding_survive_container_moves() {
        let mut requests = Requests::new(7, 256, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        requests.admit(7, 7, 256).unwrap();
        let chunks = [Chunk {
            request_id: 7,
            tokens: &[3],
            phase: RequestPhase::Extend,
        }];
        let receipt = cpu_receipt(&requests, 1, &chunks);
        let identity = requests.identity();
        let mut moved = Box::new(requests);
        assert_eq!(moved.identity(), identity);
        assert!(moved.bind_runtime(10).is_err());
        moved.commit(receipt).unwrap();
        assert!(unsafe { moved.retire_quiescent(7, 15) }.is_err());
        assert_eq!(moved.prefix(7).unwrap(), 1);
        assert_eq!(moved.arena.witness().kv_rows(), 0);
        let mut metadata_only = PlacementRows::default();
        assert!(metadata_only.write_kv_row(7, 0, 0, 1).is_err());
        unsafe { moved.retire_quiescent(7, 7) }.unwrap();
        assert_eq!(moved.available_tokens(), 256);
    }
    #[test]
    fn million_token_reservation_is_actual_pool_capacity_not_a_logical_clamp() {
        let mut small = Requests::new(0, 8192, limits()).unwrap();
        assert!(small.admit(0, 0, 1048576).is_err());
        assert_eq!(small.available_tokens(), 8192);
        assert_eq!(small.limits.model_context(), 1048576);
        let mut large = Requests::new(0, 1048576, limits()).unwrap();
        large.admit(0, 0, 1048576).unwrap();
        assert_eq!(large.available_tokens(), 0);
        let plan = large
            .plan(
                &[Chunk {
                    request_id: 0,
                    tokens: &[3, 5, 7],
                    phase: RequestPhase::Extend,
                }],
                CollectiveMode::Extend,
            )
            .unwrap();
        assert_eq!(plan.rows().len(), 3);
        assert_eq!(
            large
                .arena
                .pool()
                .owned_slots()
                .iter()
                .map(|s| s.blocks.len())
                .sum::<usize>(),
            8192
        );
    }
    #[test]
    fn old_completed_generation_cannot_commit_into_a_reused_actual_slot() {
        let mut requests = Requests::new(0, 256, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        requests.admit(0, 0, 256).unwrap();
        let chunks = [Chunk {
            request_id: 0,
            tokens: &[3, 5],
            phase: RequestPhase::Extend,
        }];
        let mut stale = cpu_receipt(&requests, 1, &chunks);
        unsafe { requests.retire_quiescent(0, 0) }.unwrap();
        requests.admit(0, 8, 256).unwrap();
        stale.epoch = 2;
        assert!(requests.commit(stale).is_err());
        assert_eq!(requests.prefix(0).unwrap(), 0);
        requests.commit(cpu_receipt(&requests, 2, &chunks)).unwrap();
        assert_eq!(requests.prefix(0).unwrap(), 2);
        assert!(requests.validate_runtime(1, 256, 64, limits().active_per_rank()).is_err());
        assert!(requests.validate_runtime(0, 128, 64, limits().active_per_rank()).is_err());
        assert!(requests.validate_runtime(0, 256, 32, limits().active_per_rank()).is_err());
        requests.validate_runtime(0, 256, 64, limits().active_per_rank()).unwrap();
    }
    /// A request with images positions its rows by its mRoPE positions once they are set, before
    /// its first committed row; a text request (the default) keeps `[position; 3]`. Set once only,
    /// never after a committed row; on a prefix-cache hit, before the first row past the hit.
    #[test]
    fn image_requests_plan_their_mrope_positions_and_text_requests_do_not_change() {
        use crate::mrope::{ImageGrid, MropePositions, IMAGE_END, IMAGE_PAD, IMAGE_START};
        let mut requests = Requests::new(0, 1024, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        requests.admit(0, 0, 256).unwrap();
        requests.admit(1, 8, 256).unwrap();
        let mut prompt = vec![5, IMAGE_START];
        prompt.extend(std::iter::repeat_n(IMAGE_PAD, 2 * 3));
        prompt.extend([IMAGE_END, 6]);
        let mrope = MropePositions::prompt(&prompt, &[ImageGrid { rows: 2, cols: 3 }]).unwrap();
        requests.set_rope(1, mrope.clone()).unwrap();
        assert!(requests.set_rope(1, mrope.clone()).is_err(), "set once");
        assert!(requests.set_rope(5, mrope.clone()).is_err(), "local requests only");
        let text: Vec<u32> = (0..9).collect();
        let chunks = [
            Chunk { request_id: 0, tokens: &text, phase: RequestPhase::Extend },
            Chunk { request_id: 1, tokens: &prompt, phase: RequestPhase::Extend },
        ];
        let plan = requests.plan(&chunks, CollectiveMode::Extend).unwrap();
        for row in plan.rows() {
            if row.request_id == 0 {
                assert_eq!(row.rope, [row.position; 3]);
            } else {
                assert_eq!(row.rope, mrope.at(row.position).unwrap());
            }
        }
        drop(plan);
        let epoch = requests.committed_epoch + 1;
        let receipt = cpu_receipt(&requests, epoch, &chunks);
        requests.commit(receipt).unwrap();
        // After the prompt: the delta on all three axes for the image request, the sequence
        // position for the text request.
        let next = [
            Chunk { request_id: 0, tokens: &[1], phase: RequestPhase::Decode },
            Chunk { request_id: 1, tokens: &[2], phase: RequestPhase::Decode },
        ];
        let plan = requests.plan(&next, CollectiveMode::Extend).unwrap();
        let rope: Vec<_> = plan.rows().iter().map(|r| (r.request_id, r.position, r.rope)).collect();
        assert_eq!(rope, [(0, 9, [9; 3]), (1, 10, [10 - 3; 3])]);
        drop(plan);
        // Too late once a row is committed; with a borrowed prefix page, before the first row
        // past the hit (G2 12-03: the worker set them on a hit and died on the refusal).
        assert!(requests.set_rope(0, mrope.clone()).is_err());
        let first = requests.table(0).unwrap()[0];
        requests.pool_mut().tree_take(&[first]).unwrap();
        unsafe { requests.retire_quiescent(0, 0) }.unwrap();
        requests.admit_with_prefix(2, 16, 300, &[first]).unwrap();
        assert_eq!(requests.prefix(2).unwrap(), 128);
        requests.set_rope(2, mrope.clone()).unwrap();
        assert!(requests.set_rope(2, mrope).is_err(), "set once, also on a hit");
    }
    /// P6 end to end on the host, the service's path for one image request beside a text
    /// request: the prompt from hy4f-image's hook, the frame read and patched as the worker reads
    /// it, the mRoPE positions set at admission from the image's layout, the encode into the
    /// cache (host stand-in tower), then a prefill in chunks of 16 rows whose boundaries cut the
    /// pad span, each step's rows planned and packed as the forward packs them, the embedding
    /// replacement applied per step with the forward's own pieces (`step_sequences`,
    /// `embedding_pieces`, `apply_pieces`), and two decode steps.
    ///
    /// Checked against references built independently of those functions:
    /// - every step's embedding rows, bit for bit: an image pad at sequence index p holds the
    ///   tower's row p - first_pad, every other row its text embedding (here the token's row);
    /// - every row's rope position: text before the image its index; pad (r, c) of the image
    ///   `[s, s + r, s + c]` with s the index after the start token; the end token and the text
    ///   after it, and the decode rows, `index + delta` on all three axes with
    ///   `delta = max(rows, cols) - rows * cols`;
    /// - the text request's rows are `[position; 3]` and are never replaced.
    #[test]
    fn an_image_prefill_in_chunks_replaces_its_pad_rows_and_positions_them_by_mrope() {
        use crate::mrope::{MropePositions, IMAGE_PAD};
        use crate::serve_vision::test_support::{host_copy, image_prompt, job_of, vision_value, HostDevice};
        use crate::serve_vision::{apply_pieces, check_pieces, embedding_pieces, step_sequences, EncodeStage, VISION_ROW_ELEMS};
        let mut requests = Requests::new(0, 1024, limits()).unwrap();
        requests.bind_runtime(9).unwrap();
        // The image request: 5 text tokens, a 64 x 128 image (2 x 5 pads), 4 text tokens.
        let (prompt, layout, frame) = image_prompt(&[11, 12, 13, 14, 15], 64, 128, &[16, 17, 18, 19], 3);
        assert_eq!((layout.begin, layout.pads_begin(), layout.pads(), prompt.len()), (5, 6, 10, 21));
        let job = job_of(&frame, &prompt);
        let patches = job.patches.clone();
        let text: Vec<u32> = (100..120).collect();
        requests.admit(0, 0, 256).unwrap();
        requests.admit(1, 8, 256).unwrap();
        // Admission (capacity_service): the positions from the layout, then the encode.
        requests.set_rope(1, MropePositions::prompt(&prompt, &[layout.grid()]).unwrap()).unwrap();
        let mut stage = EncodeStage::new(HostDevice::new(4, 16)).unwrap();
        stage.submit(77, job).unwrap();
        stage.admitted(77, 1).unwrap();
        stage.encode_next().unwrap().unwrap();
        let spans = stage.spans();
        let (s, delta) = (layout.pads_begin(), 5i64 - 10);
        let rope_of = |p: u32| -> [u32; 3] {
            if p < s {
                [p; 3]
            } else if p < s + 10 {
                let k = p - s;
                [s, s + k / 5, s + k % 5]
            } else {
                [(i64::from(p) + delta) as u32; 3]
            }
        };
        let text_row = |t: u32, c: usize| (t as u16).wrapping_mul(3) ^ (c as u16);
        // Chunks of at most 16 rows: [0, 9) ends inside the pads (6..16), [9, 21) starts there.
        let mut done = [0usize; 2];
        let mut replaced = 0;
        for (epoch, (n_image, n_text)) in [(9usize, 7usize), (12, 13)].into_iter().enumerate() {
            let chunks = [
                Chunk { request_id: 0, tokens: &text[done[0]..done[0] + n_text], phase: RequestPhase::Extend },
                Chunk { request_id: 1, tokens: &prompt[done[1]..done[1] + n_image], phase: RequestPhase::Extend },
            ];
            let plan = requests.plan(&chunks, CollectiveMode::Extend).unwrap();
            let local = plan.rank_rows()[0].clone();
            let rows = &plan.rows()[local.clone()];
            let pieces = embedding_pieces(&step_sequences(&plan, 0), &spans);
            check_pieces(&pieces, rows.len()).unwrap();
            // The step's embedding: the text embedding of every row, then the replacement.
            let mut embedding: Vec<u16> =
                rows.iter().flat_map(|r| (0..VISION_ROW_ELEMS).map(move |c| text_row(r.token_id, c))).collect();
            apply_pieces(&pieces, |offset, src, bytes| {
                host_copy(&mut embedding, offset, src, bytes);
                Ok(())
            })
            .unwrap();
            for (i, row) in rows.iter().enumerate() {
                let got = &embedding[i * VISION_ROW_ELEMS..(i + 1) * VISION_ROW_ELEMS];
                let image_pad = row.request_id == 1 && (s..s + 10).contains(&row.position);
                for (c, &value) in got.iter().enumerate() {
                    let want = if image_pad {
                        vision_value(&patches, (row.position - s) as usize, c)
                    } else {
                        text_row(row.token_id, c)
                    };
                    assert_eq!(value, want, "epoch {epoch} row {i} (request {}, position {}) column {c}", row.request_id, row.position);
                }
                if image_pad {
                    assert_eq!(row.token_id, IMAGE_PAD);
                    replaced += 1;
                }
                let want_rope = if row.request_id == 1 { rope_of(row.position) } else { [row.position; 3] };
                assert_eq!(row.rope, want_rope, "epoch {epoch} request {} position {}", row.request_id, row.position);
            }
            drop(plan);
            let receipt = cpu_receipt(&requests, requests.committed_epoch + 1, &chunks);
            requests.commit(receipt).unwrap();
            done[0] += n_text;
            done[1] += n_image;
        }
        assert_eq!(replaced, 10, "every pad row replaced once, across the chunk boundary");
        assert_eq!(requests.prefix(1).unwrap(), 21);
        // The slot is free once the prefix passed the span.
        assert_eq!(stage.release_passed(|id| requests.prefix(id)).unwrap(), 1);
        // Decode: position = length + delta on all three axes; no replacement.
        for step in 0..2u32 {
            let chunks = [
                Chunk { request_id: 0, tokens: &[5], phase: RequestPhase::Decode },
                Chunk { request_id: 1, tokens: &[6], phase: RequestPhase::Decode },
            ];
            let plan = requests.plan(&chunks, CollectiveMode::Extend).unwrap();
            let rope: Vec<_> = plan.rows().iter().map(|r| (r.request_id, r.position, r.rope)).collect();
            assert_eq!(rope, [(0, 20 + step, [20 + step; 3]), (1, 21 + step, [(21 + i64::from(step) + delta) as u32; 3])]);
            assert!(embedding_pieces(&step_sequences(&plan, 0), &stage.spans()).is_empty());
            drop(plan);
            let receipt = cpu_receipt(&requests, requests.committed_epoch + 1, &chunks);
            requests.commit(receipt).unwrap();
        }
    }
}
