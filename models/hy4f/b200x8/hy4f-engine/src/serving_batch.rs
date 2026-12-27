//! Packed request metadata over the existing DP8 rank arenas.
//!
//! The layout follows SGLang's request-slot and packed token-location contract.
//! `BlockPool` remains the only allocator and `ArenaBridge` remains the only
//! global-request to local-slot translator. This module neither executes a
//! forward nor proves that a prefix has been written to KV. The serving owner
//! must supply committed prefix lengths and retain its asynchronous retire gate.

use std::collections::BTreeSet;
use std::ops::Range;

use crate::config::Hy4fConfig;
use crate::dp_attn::ReqOwnership;
use crate::ownership::BlockSet;
use crate::rank_arena::{ArenaDevice, RankArena};
use crate::{Error, Result};

pub const RANKS: usize = 8;
pub const MAX_ACTIVE_PER_RANK: u32 = 32;
/// Rows of one step on a rank: the prompt chunk and, in a mixed step, the verify rows
/// before it (raised from 1,024 in the capacity build). The native bundles state their own bound.
pub const MAX_STEP_ROWS: usize = 4096;
/// MTP drafts one verify step checks per request (raised first from two to three, then
/// to seven): a verify chunk is the bonus token and up to this many drafts.
pub const MAX_MTP_DRAFTS: usize = 7;
/// Rows of a decode-mode step on a rank: the input bound of the masked decode layer. A pure
/// verify step with more rows on some rank (more than three drafts for 32 requests) runs in
/// the extend collective mode instead, the path the verify rows of a mixed step take.
pub const MAX_DECODE_ROWS: usize = 128;
/// The fixed context bound of decode-step kernel parameters (DSA page-table width,
/// paged score and top-k strides, sparse decode `max_kv_len`). A decode step whose longest
/// context fits uses these fixed values, so a captured decode graph and eager share one
/// shape; the values only set strides and bounds (the kernels read the real lengths on
/// the device), and the sparse decode clamps its window to top-k 2048. Longer decode steps
/// and extend steps keep the per-step values.
pub const DECODE_CONTEXT_BOUND: u32 = 32_768;

/// `bound` for a decode step whose longest context fits it, else `longest`.
pub fn decode_context(mode: CollectiveMode, longest: u32) -> u32 {
    if mode == CollectiveMode::Decode && longest <= DECODE_CONTEXT_BOUND {
        DECODE_CONTEXT_BOUND
    } else {
        longest
    }
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serving-batch: {message}"))
}

/// Logical limits and per-step budgets. The resident page count is separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchLimits {
    model_context: u32,
    vocab_size: u32,
    index_topk: u32,
    active_per_rank: u32,
    prefill_tokens_per_rank: u32,
}

impl BatchLimits {
    pub fn from_config(
        config: &Hy4fConfig,
        active_per_rank: u32,
        prefill_tokens_per_rank: u32,
    ) -> Result<Self> {
        let limits = Self {
            model_context: config
                .max_position_embeddings
                .ok_or_else(|| error("checkpoint max_position_embeddings is required"))?,
            vocab_size: config
                .vocab_size
                .ok_or_else(|| error("checkpoint vocab_size is required"))?,
            index_topk: config.index_topk,
            active_per_rank,
            prefill_tokens_per_rank,
        };
        limits.validate()?;
        Ok(limits)
    }

    pub fn model_context(self) -> u32 {
        self.model_context
    }
    pub fn vocab_size(self) -> u32 {
        self.vocab_size
    }
    pub fn index_topk(self) -> u32 {
        self.index_topk
    }
    pub fn active_per_rank(self) -> u32 {
        self.active_per_rank
    }
    pub(crate) fn request_capacity(self) -> u32 {
        RANKS as u32 * self.active_per_rank
    }
    pub fn prefill_tokens_per_rank(self) -> u32 {
        self.prefill_tokens_per_rank
    }

    fn validate(self) -> Result<()> {
        if self.model_context == 0 || self.model_context > crate::lifecycle::MAX_CONTEXT_TOKENS {
            return Err(error(
                "model context must be within the qualified model contract",
            ));
        }
        if self.vocab_size == 0 || self.index_topk == 0 {
            return Err(error("vocab_size and index_topk must be nonzero"));
        }
        if self.active_per_rank == 0 || self.active_per_rank > MAX_ACTIVE_PER_RANK {
            return Err(error(format!(
                "active_per_rank must be within 1..={MAX_ACTIVE_PER_RANK}"
            )));
        }
        if self.prefill_tokens_per_rank == 0 {
            return Err(error("prefill_tokens_per_rank must be nonzero"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestPhase {
    Decode,
    Extend,
    /// MTP verify: the bonus token and one to `MAX_MTP_DRAFTS` drafts,
    /// causal rows in a decode epoch; the draft rows are speculative and may be rolled back.
    Verify,
    /// A further draft of the MTP layer: one speculative row for the MTP layer only,
    /// at the committed prefix for the second draft and one position later for each draft
    /// after it.
    Draft,
    /// A DFly2 draft block: the bonus token and its mask tokens, one to `1 + MAX_MTP_DRAFTS`
    /// rows from the committed prefix on, all speculative. Only the draft layers run them;
    /// they write the target caches of their KV layers past the committed prefix, which the
    /// next step overwrites, and commit nothing.
    DraftBlock,
}
impl RequestPhase {
    /// Rows of this phase a later step may roll back and overwrite.
    pub fn speculative_rows(self, rows: usize) -> u32 {
        match self {
            RequestPhase::Verify => rows.saturating_sub(1) as u32,
            RequestPhase::Draft => 1,
            RequestPhase::DraftBlock => rows as u32,
            RequestPhase::Decode | RequestPhase::Extend => 0,
        }
    }
    /// Whether `count` input rows are a valid chunk of this phase.
    pub fn admits_rows(self, count: u32) -> bool {
        match self {
            RequestPhase::Decode | RequestPhase::Draft => count == 1,
            RequestPhase::Verify => (2..=1 + MAX_MTP_DRAFTS as u32).contains(&count),
            RequestPhase::DraftBlock => (1..=1 + MAX_MTP_DRAFTS as u32).contains(&count),
            RequestPhase::Extend => count != 0,
        }
    }
}

/// Input from the serving owner's committed state, never a client KV claim.
#[derive(Clone, Copy, Debug)]
pub struct SequenceInput<'a> {
    pub request_id: u32,
    pub rank: u8,
    pub handle: &'a BlockSet,
    pub prefix_len: u32,
    pub token_ids: &'a [u32],
    pub phase: RequestPhase,
    /// Positions between the committed prefix and `prefix_len`: 0, or the speculative rows
    /// earlier MTP-only passes wrote before this `Draft` row.
    pub draft_offset: u32,
    /// How the request's tokens are positioned for RoPE: [`RopeInput::Text`] for every request
    /// without images.
    pub rope: RopeInput<'a>,
}

/// The RoPE positions of one request's rows ([`crate::mrope`]).
#[derive(Clone, Copy, Debug, Default)]
pub enum RopeInput<'a> {
    /// Each token's rope position is its sequence position on all three axes: the rows, and the
    /// bytes the runtimes stage for them, are what they were before mRoPE.
    #[default]
    Text,
    /// A prompt with images: its mRoPE positions and, after the prompt, its delta.
    Mrope(&'a crate::mrope::MropePositions),
}
impl RopeInput<'_> {
    /// `[t, h, w]` of the row at sequence position `position`.
    pub fn at(self, position: u32) -> Result<[u32; 3]> {
        match self {
            Self::Text => Ok([position; 3]),
            Self::Mrope(positions) => positions.at(position),
        }
    }
}

/// Rows of another rank's prompt this rank computes in a pooled extend step (context-parallel
/// prefill, `crate::cp_plan`). The prompt's KV lives in this rank's scratch region past the arena:
/// position `p` at slot `arena tokens + region + p`; the region receives the prompt's earlier
/// positions in every layer (`crate::cp_exchange`). Never in this rank's arena, ownership,
/// ledgers or outputs.
#[derive(Clone, Copy, Debug)]
pub struct ForeignInput<'a> {
    /// The owner's request id (machine-wide, so never one of this rank's).
    pub request_id: u32,
    pub owner: u8,
    /// The prompt's slot and generation on its owner: carried along, never looked up here.
    pub slot: u32,
    pub epoch: u32,
    /// The position of the first row.
    pub start: u32,
    pub token_ids: &'a [u32],
    /// The scratch slot of the prompt's position 0 (whole blocks; `crate::cp_plan::Pooled::regions`).
    pub region: u32,
}

/// Rows of this rank's own prompt that other ranks compute in a pooled extend step, at positions
/// `from..from + rows` right after its committed prefix `from`: the rank receives their KV into the
/// request's own pages in every layer and commits them with the step. With a chunk of the same
/// request in the step, that chunk starts at `from + rows`.
#[derive(Clone, Copy, Debug)]
pub struct ReceivedInput<'a> {
    pub request_id: u32,
    pub handle: &'a BlockSet,
    pub from: u32,
    pub rows: u32,
}

/// A rank's part of a pooled extend step beyond its own chunks.
#[derive(Clone, Copy, Debug)]
pub struct PooledInputs<'a> {
    pub foreign: &'a [ForeignInput<'a>],
    pub received: &'a [ReceivedInput<'a>],
    /// Slots of the scratch region past the arena (`capacity::Options::scratch_tokens`).
    pub scratch_tokens: u32,
}

/// A foreign sequence's owner and scratch region (see [`ForeignInput`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Foreign {
    pub owner: u8,
    pub region: u32,
}

/// Rows of a local request received in a pooled step without a chunk of it (see [`ReceivedInput`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReceivedSpan {
    pub request_id: u32,
    pub rank: u8,
    pub slot: u32,
    pub epoch: u32,
    pub from: u32,
    pub to: u32,
}

/// All ranks use one collective mode, including ranks without user rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollectiveMode {
    Decode,
    Extend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseSelection {
    AllSelected,
    RequiresIndexer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenRow {
    pub request_id: u32,
    pub rank: u8,
    pub slot: u32,
    pub epoch: u32,
    pub token_id: u32,
    /// The sequence position: the KV slot (`local_token_location`, `arena_token_location`), the
    /// causal length and the sampling offset follow it.
    pub position: u32,
    /// The RoPE position `[t, h, w]`: `[position; 3]` for text ([`RopeInput`]); after an image it
    /// is `position + delta`, and an image's pads have three distinct components.
    pub rope: [u32; 3],
    pub causal_len: u32,
    /// Address for a rank-local physical page allocation.
    pub local_token_location: u32,
    /// Address for the existing RankArena's global block-id domain.
    pub arena_token_location: u32,
    pub selection: SparseSelection,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceRows {
    pub request_id: u32,
    pub rank: u8,
    pub slot: u32,
    pub epoch: u32,
    pub prefix_len: u32,
    pub phase: RequestPhase,
    pub rows: Range<usize>,
    /// Speculative positions before `prefix_len` (see `SequenceInput::draft_offset`).
    pub draft_offset: u32,
    /// Rows of another rank's prompt ([`ForeignInput`]): its owner and scratch region. `None` for
    /// this rank's own requests.
    pub foreign: Option<Foreign>,
    /// Positions right before `prefix_len` other ranks computed in this pooled step
    /// ([`ReceivedInput`]): the committed prefix is `prefix_len - received`. 0 otherwise.
    pub received: u32,
}
impl SequenceRows {
    /// The prefix committed before this step: what the ledgers and the request owner hold.
    pub fn committed(&self) -> u32 {
        self.prefix_len - self.received
    }
    /// Rows a later step may roll back and overwrite, counted back from this sequence's
    /// last row: its own speculative rows and the speculative positions before it.
    pub fn speculative_rows(&self) -> u32 {
        self.phase.speculative_rows(self.rows.len()) + self.draft_offset
    }
}

#[derive(Debug)]
enum ArenaSet<'a, D> {
    All([&'a RankArena<D>; RANKS]),
    Local {
        rank: usize,
        arena: &'a RankArena<D>,
    },
}
impl<'a, D> ArenaSet<'a, D> {
    fn get(&self, rank: usize) -> Option<&'a RankArena<D>> {
        match self {
            Self::All(arenas) => arenas.get(rank).copied(),
            Self::Local {
                rank: actual,
                arena,
            } if *actual == rank => Some(*arena),
            Self::Local { .. } => None,
        }
    }
    fn present(&self) -> [Option<&'a RankArena<D>>; RANKS] {
        std::array::from_fn(|rank| self.get(rank))
    }
}
/// A read-only plan retaining borrows of the actual arenas and ownership map.
/// No device work, padding rows, graph capture or KV initialization is implied.
#[derive(Debug)]
pub struct PackedBatch<'a, D> {
    arenas: ArenaSet<'a, D>,
    ownership: &'a ReqOwnership,
    mode: CollectiveMode,
    rows: Vec<TokenRow>,
    sequences: Vec<SequenceRows>,
    rank_rows: [Range<usize>; RANKS],
    rank_sequences: [Range<usize>; RANKS],
    decode_buckets: [u32; RANKS],
    /// Local requests that receive rows in a pooled step without a chunk of their own.
    received_only: Vec<ReceivedSpan>,
}

impl<'a, D: ArenaDevice> PackedBatch<'a, D> {
    pub fn build(
        ownership: &'a ReqOwnership,
        arenas: [&'a RankArena<D>; RANKS],
        limits: BatchLimits,
        inputs: &[SequenceInput<'_>],
    ) -> Result<Self> {
        Self::build_impl(ownership, ArenaSet::All(arenas), limits, inputs, None, None)
    }
    /// Borrow only this worker's real pool; the coordinator supplies EP8 mode.
    /// This method neither owns foreign arenas nor proves group consensus.
    pub fn build_rank(
        ownership: &'a ReqOwnership,
        arena: &'a RankArena<D>,
        limits: BatchLimits,
        inputs: &[SequenceInput<'_>],
        group_mode: CollectiveMode,
    ) -> Result<Self> {
        Self::build_rank_pooled(ownership, arena, limits, inputs, group_mode, None)
    }
    /// [`Self::build_rank`] with this rank's part of a pooled extend step (`None`: exactly
    /// `build_rank`): the rows it computes of other ranks' prompts, after its own sequences, and its
    /// prompts' rows other ranks compute.
    pub fn build_rank_pooled(
        ownership: &'a ReqOwnership,
        arena: &'a RankArena<D>,
        limits: BatchLimits,
        inputs: &[SequenceInput<'_>],
        group_mode: CollectiveMode,
        pooled: Option<&PooledInputs<'_>>,
    ) -> Result<Self> {
        let rank = usize::from(arena.rank());
        if rank >= RANKS || inputs.iter().any(|input| usize::from(input.rank) != rank) {
            return Err(error(
                "rank-local plans cannot borrow foreign request arenas",
            ));
        }
        Self::build_impl(
            ownership,
            ArenaSet::Local { rank, arena },
            limits,
            inputs,
            Some(group_mode),
            pooled,
        )
    }
    fn build_impl(
        ownership: &'a ReqOwnership,
        arenas: ArenaSet<'a, D>,
        limits: BatchLimits,
        inputs: &[SequenceInput<'_>],
        group_mode: Option<CollectiveMode>,
        pooled: Option<&PooledInputs<'_>>,
    ) -> Result<Self> {
        limits.validate()?;
        if usize::from(ownership.cards()) != RANKS {
            return Err(error(
                "ownership must describe exactly eight attention ranks",
            ));
        }
        let present = arenas.present();
        let page_tokens = present
            .iter()
            .flatten()
            .next()
            .ok_or_else(|| error("plan has no actual arena"))?
            .geometry()
            .block_tokens;
        for (rank, entry) in present.into_iter().enumerate() {
            let Some(arena) = entry else { continue };
            if usize::from(arena.rank()) != rank || usize::from(arena.bridge().rank()) != rank {
                return Err(error(format!(
                    "arena at rank {rank} has a different rank binding"
                )));
            }
            if arena.geometry().block_tokens != page_tokens
                || arena.geometry().blocks != arena.pool().blocks()
                || arena.bridge().b_max() != arena.pool().blocks()
                || arena.bridge().table_stride() != arena.pool().slots()
            {
                return Err(error(format!(
                    "rank {rank} pool, bridge or page geometry differs"
                )));
            }
        }
        let mut requests = BTreeSet::new();
        let mut slots = BTreeSet::new();
        let mut active = [0_u32; RANKS];
        let mut token_counts = [0_u32; RANKS];
        let mut mode = CollectiveMode::Decode;
        // Validate the whole admission before producing rows. All borrowed state
        // is immutable, so any refusal leaves pool ownership and free queues intact.
        for input in inputs {
            let rank = usize::from(input.rank);
            let arena = arenas
                .get(rank)
                .ok_or_else(|| error("rank is outside DP8"))?;
            ownership
                .gate_read(input.request_id, input.rank)
                .map_err(error)?;
            if !requests.insert(input.request_id) {
                return Err(error(format!("duplicate request {}", input.request_id)));
            }
            if !slots.insert((input.rank, input.handle.req_slot)) {
                return Err(error("duplicate rank-local request slot"));
            }
            if arena.bridge().slot_of(input.request_id) != Some(input.handle.req_slot)
                || arena.bridge().request_of(input.handle.req_slot) != Some(input.request_id)
            {
                return Err(error(format!(
                    "request {} does not own this local slot",
                    input.request_id
                )));
            }
            let live = arena
                .pool()
                .owned(input.handle.req_slot)
                .ok_or_else(|| error("slot is outside the rank pool"))?;
            if live.epoch != input.handle.epoch {
                return Err(error(format!(
                    "request {} has a stale generation",
                    input.request_id
                )));
            }
            if live != input.handle || live.blocks.is_empty() {
                return Err(error("handle does not match the live owned block set"));
            }
            // A borrowed prefix page (prefix cache) is cache-held and only read; every
            // other page is the request's alone. With the cache off nothing is borrowed.
            let borrowed = arena.pool().borrowed_len(input.handle.req_slot) as usize;
            for (index, &block) in live.blocks.iter().enumerate() {
                let global = arena.bridge().global_block(block).map_err(error)?;
                let shared_ok = index < borrowed && block < arena.pool().blocks() && arena.pool().tree_held(block);
                if !shared_ok
                    && (block >= arena.pool().blocks()
                        || arena.pool().ref_count(block) != 1
                        || arena.bridge().block_owner(global) != Some(input.request_id))
                {
                    return Err(error(
                        "physical page is not exclusively owned by this request",
                    ));
                }
            }
            let count = u32::try_from(input.token_ids.len())
                .map_err(|_| error("input token count overflows u32"))?;
            if count == 0 || !input.phase.admits_rows(count) {
                return Err(error(
                    "each decode or draft requires one token, each verify its bonus and drafts; extend cannot be empty",
                ));
            }
            let end = input
                .prefix_len
                .checked_add(count)
                .ok_or_else(|| error("prefix plus input token count overflows"))?;
            if end > limits.model_context {
                return Err(error(format!(
                    "request {} exceeds checkpoint context {}",
                    input.request_id, limits.model_context
                )));
            }
            if end.div_ceil(page_tokens) as usize > live.blocks.len() {
                return Err(error(format!(
                    "request {} needs more resident pages; logical context is unchanged",
                    input.request_id
                )));
            }
            if input
                .token_ids
                .iter()
                .any(|&token| token >= limits.vocab_size)
            {
                return Err(error("token id is outside the checkpoint vocabulary"));
            }
            active[rank] = active[rank]
                .checked_add(1)
                .ok_or_else(|| error("active count overflows"))?;
            if active[rank] > limits.active_per_rank {
                return Err(error(format!(
                    "rank {rank} exceeds its active request budget"
                )));
            }
            token_counts[rank] = token_counts[rank]
                .checked_add(count)
                .ok_or_else(|| error("rank token count overflows"))?;
            if input.phase == RequestPhase::Extend {
                mode = CollectiveMode::Extend;
            }
        }
        if let Some(group) = group_mode {
            if mode == CollectiveMode::Extend && group == CollectiveMode::Decode {
                return Err(error("local extend cannot enter an EP8 decode epoch"));
            }
            mode = group;
        }
        if mode == CollectiveMode::Extend
            && token_counts
                .iter()
                .any(|&n| n > limits.prefill_tokens_per_rank)
        {
            return Err(error("packed extend exceeds the per-rank token budget"));
        }
        // A pooled step's foreign rows and received rows, validated as a whole before any row.
        let (foreign, received_only, received_rows) = match pooled {
            None => (&[][..], Vec::new(), Vec::new()),
            Some(p) => {
                let ArenaSet::Local { rank, arena } = &arenas else {
                    return Err(error("a pooled step's part is rank-local"));
                };
                let (rank, arena) = (*rank, *arena);
                let checked = check_pooled(p, rank, arena, ownership, limits, mode, page_tokens, inputs, &requests)?;
                token_counts[rank] = token_counts[rank]
                    .checked_add(checked.foreign_rows)
                    .ok_or_else(|| error("rank token count overflows"))?;
                if token_counts[rank] > limits.prefill_tokens_per_rank {
                    return Err(error("packed extend exceeds the per-rank token budget"));
                }
                if active[rank] as usize + p.foreign.len() > crate::cp_plan::CP_MAX_SEQUENCES {
                    return Err(error("a pooled step exceeds the per-rank sequence limit"));
                }
                (p.foreign, checked.received_only, checked.received_rows)
            }
        };
        let mut sorted: Vec<_> = inputs.iter().collect();
        sorted.sort_by_key(|input| (input.rank, input.handle.req_slot));
        let mut rows = Vec::new();
        let mut sequences = Vec::new();
        let mut rank_rows: [Range<usize>; RANKS] = std::array::from_fn(|_| 0..0);
        let mut rank_sequences: [Range<usize>; RANKS] = std::array::from_fn(|_| 0..0);
        for rank in 0..RANKS {
            let start = rows.len();
            let sequence_start = sequences.len();
            for input in sorted
                .iter()
                .filter(|input| usize::from(input.rank) == rank)
            {
                let row_start = rows.len();
                for (offset, &token_id) in input.token_ids.iter().enumerate() {
                    // Checked above as a whole sequence, so each position is in range.
                    let position = input.prefix_len + offset as u32;
                    let block = input.handle.blocks[(position / page_tokens) as usize];
                    let within = position % page_tokens;
                    let local = block
                        .checked_mul(page_tokens)
                        .and_then(|x| x.checked_add(within))
                        .ok_or_else(|| error("rank-local physical token address overflows"))?;
                    let global = arenas
                        .get(rank)
                        .ok_or_else(|| error("missing actual row arena"))?
                        .bridge()
                        .global_block(block)
                        .map_err(error)?;
                    let arena_token = global
                        .checked_mul(page_tokens)
                        .and_then(|x| x.checked_add(within))
                        .ok_or_else(|| error("arena physical token address overflows"))?;
                    let causal_len = position + 1;
                    let rope = input.rope.at(position)?;
                    if rope.iter().any(|&p| p >= limits.model_context) {
                        return Err(error("rope position exceeds checkpoint context"));
                    }
                    rows.push(TokenRow {
                        request_id: input.request_id,
                        rank: input.rank,
                        slot: input.handle.req_slot,
                        epoch: input.handle.epoch,
                        token_id,
                        position,
                        rope,
                        causal_len,
                        local_token_location: local,
                        arena_token_location: arena_token,
                        selection: if causal_len <= limits.index_topk {
                            SparseSelection::AllSelected
                        } else {
                            SparseSelection::RequiresIndexer
                        },
                    });
                }
                sequences.push(SequenceRows {
                    request_id: input.request_id,
                    rank: input.rank,
                    slot: input.handle.req_slot,
                    epoch: input.handle.epoch,
                    prefix_len: input.prefix_len,
                    phase: input.phase,
                    rows: row_start..rows.len(),
                    draft_offset: input.draft_offset,
                    foreign: None,
                    received: received_rows
                        .iter()
                        .find(|&&(id, _)| id == input.request_id)
                        .map_or(0, |&(_, n)| n),
                });
            }
            // A pooled step's foreign sequences follow the rank's own (only a rank-local plan has
            // any, so `rank` is the local rank here).
            if !foreign.is_empty() && arenas.get(rank).is_some() {
                let pool_tokens = arenas
                    .get(rank)
                    .expect("checked arena")
                    .geometry()
                    .blocks
                    * page_tokens;
                for f in foreign {
                    let row_start = rows.len();
                    for (offset, &token_id) in f.token_ids.iter().enumerate() {
                        // Checked whole in `check_pooled`: within the region and the context.
                        let position = f.start + offset as u32;
                        let causal_len = position + 1;
                        rows.push(TokenRow {
                            request_id: f.request_id,
                            rank: rank as u8,
                            slot: f.slot,
                            epoch: f.epoch,
                            token_id,
                            position,
                            rope: [position; 3],
                            causal_len,
                            local_token_location: pool_tokens + f.region + position,
                            // No arena block holds it.
                            arena_token_location: u32::MAX,
                            selection: if causal_len <= limits.index_topk {
                                SparseSelection::AllSelected
                            } else {
                                SparseSelection::RequiresIndexer
                            },
                        });
                    }
                    sequences.push(SequenceRows {
                        request_id: f.request_id,
                        rank: rank as u8,
                        slot: f.slot,
                        epoch: f.epoch,
                        prefix_len: f.start,
                        phase: RequestPhase::Extend,
                        rows: row_start..rows.len(),
                        draft_offset: 0,
                        foreign: Some(Foreign { owner: f.owner, region: f.region }),
                        received: 0,
                    });
                }
            }
            rank_rows[rank] = start..rows.len();
            rank_sequences[rank] = sequence_start..sequences.len();
        }
        let decode_buckets = if mode == CollectiveMode::Decode {
            active.map(|n| if n == 0 { 0 } else { n.next_power_of_two() })
        } else {
            [0; RANKS]
        };
        Ok(Self {
            arenas,
            ownership,
            mode,
            rows,
            sequences,
            rank_rows,
            rank_sequences,
            decode_buckets,
            received_only,
        })
    }

    pub fn mode(&self) -> CollectiveMode {
        self.mode
    }
    pub fn rows(&self) -> &[TokenRow] {
        &self.rows
    }
    pub fn sequences(&self) -> &[SequenceRows] {
        &self.sequences
    }
    pub fn rank_rows(&self) -> &[Range<usize>; RANKS] {
        &self.rank_rows
    }
    pub fn rank_sequences(&self) -> &[Range<usize>; RANKS] {
        &self.rank_sequences
    }
    pub fn decode_buckets(&self) -> &[u32; RANKS] {
        &self.decode_buckets
    }
    /// Local requests that receive rows in this pooled step without a chunk of their own (see
    /// [`ReceivedInput`]); empty outside a pooled step.
    pub fn received_only(&self) -> &[ReceivedSpan] {
        &self.received_only
    }
    /// All-rank compatibility view for the original build entry point.
    /// # Panics
    /// A rank-local plan has no foreign arenas; use the checked arena accessor instead.
    pub fn arenas(&self) -> &[&'a RankArena<D>; RANKS] {
        match &self.arenas {
            ArenaSet::All(arenas) => arenas,
            ArenaSet::Local { .. } => panic!("a rank-local plan exposes only its actual arena"),
        }
    }
    pub fn arena(&self, rank: usize) -> Result<&'a RankArena<D>> {
        self.arenas
            .get(rank)
            .ok_or_else(|| error(format!("no actual arena is borrowed for rank {rank}")))
    }
    pub fn ownership(&self) -> &'a ReqOwnership {
        self.ownership
    }
}

/// What [`check_pooled`] found: the foreign rows, the received spans without a chunk, and the
/// received rows of requests with a chunk.
struct CheckedPooled {
    foreign_rows: u32,
    received_only: Vec<ReceivedSpan>,
    received_rows: Vec<(u32, u32)>,
}

/// Validates a rank's part of a pooled extend step as a whole, before any row: foreign slices of
/// other owners, within the context and the vocabulary, in whole-block scratch regions inside the
/// scratch extent that do not overlap; received spans of live local requests, right after their
/// committed prefix, in exclusively owned pages, ending where the request's chunk starts if it has
/// one. `requests` holds the step's local request ids.
#[allow(clippy::too_many_arguments)]
fn check_pooled<D: ArenaDevice>(
    p: &PooledInputs<'_>,
    rank: usize,
    arena: &RankArena<D>,
    ownership: &ReqOwnership,
    limits: BatchLimits,
    mode: CollectiveMode,
    page_tokens: u32,
    inputs: &[SequenceInput<'_>],
    requests: &BTreeSet<u32>,
) -> Result<CheckedPooled> {
    if mode != CollectiveMode::Extend {
        return Err(error("a pooled step is an extend step"));
    }
    if page_tokens != 128 || !p.scratch_tokens.is_multiple_of(128) {
        return Err(error("a pooled step needs 128-token pages and a whole-block scratch region"));
    }
    let mut ids = requests.clone();
    let mut regions: Vec<(u32, u32)> = Vec::new();
    let mut foreign_rows = 0_u32;
    for f in p.foreign {
        let count = u32::try_from(f.token_ids.len()).map_err(|_| error("input token count overflows u32"))?;
        if usize::from(f.owner) >= RANKS || usize::from(f.owner) == rank || count == 0 {
            return Err(error("a foreign slice needs another rank's prompt and rows"));
        }
        if !ids.insert(f.request_id) {
            return Err(error(format!("duplicate request {}", f.request_id)));
        }
        let end = f.start.checked_add(count).ok_or_else(|| error("foreign slice position overflows"))?;
        if end > limits.model_context {
            return Err(error("a foreign slice exceeds the checkpoint context"));
        }
        if f.token_ids.iter().any(|&token| token >= limits.vocab_size) {
            return Err(error("token id is outside the checkpoint vocabulary"));
        }
        let region_end = f
            .region
            .checked_add(end.next_multiple_of(128))
            .filter(|_| f.region.is_multiple_of(128))
            .ok_or_else(|| error("a foreign scratch region must start on a block"))?;
        if region_end > p.scratch_tokens {
            return Err(error("a foreign slice exceeds the scratch region"));
        }
        regions.push((f.region, region_end));
        foreign_rows = foreign_rows.checked_add(count).ok_or_else(|| error("rank token count overflows"))?;
    }
    regions.sort_unstable();
    if regions.windows(2).any(|w| w[1].0 < w[0].1) {
        return Err(error("foreign scratch regions overlap"));
    }
    let mut received_only = Vec::new();
    let mut received_rows = Vec::new();
    let mut seen = BTreeSet::new();
    for r in p.received {
        let slot = r.handle.req_slot;
        let to = r.from.checked_add(r.rows).ok_or_else(|| error("received rows overflow"))?;
        if r.rows == 0 || !seen.insert(r.request_id) {
            return Err(error("a received span needs rows, once per request"));
        }
        if u64::from(r.from) < u64::from(arena.pool().borrowed_len(slot)) * 128 {
            return Err(error("received rows would write a borrowed prefix-cache page"));
        }
        if let Some(input) = inputs.iter().find(|input| input.request_id == r.request_id) {
            if input.phase != RequestPhase::Extend || input.prefix_len != to || input.handle != r.handle {
                return Err(error("a received span must end where its request's chunk starts"));
            }
            received_rows.push((r.request_id, r.rows));
            continue;
        }
        ownership.gate_read(r.request_id, rank as u8).map_err(error)?;
        if arena.bridge().slot_of(r.request_id) != Some(slot) || arena.bridge().request_of(slot) != Some(r.request_id) {
            return Err(error(format!("request {} does not own this local slot", r.request_id)));
        }
        let live = arena.pool().owned(slot).ok_or_else(|| error("slot is outside the rank pool"))?;
        if live != r.handle || live.blocks.is_empty() {
            return Err(error("handle does not match the live owned block set"));
        }
        if to > limits.model_context || to.div_ceil(page_tokens) as usize > live.blocks.len() {
            return Err(error(format!("request {} needs more resident pages for its received rows", r.request_id)));
        }
        for &block in &live.blocks[(r.from / page_tokens) as usize..to.div_ceil(page_tokens) as usize] {
            let global = arena.bridge().global_block(block).map_err(error)?;
            if block >= arena.pool().blocks()
                || arena.pool().ref_count(block) != 1
                || arena.bridge().block_owner(global) != Some(r.request_id)
            {
                return Err(error("physical page is not exclusively owned by this request"));
            }
        }
        received_only.push(ReceivedSpan {
            request_id: r.request_id,
            rank: rank as u8,
            slot,
            epoch: live.epoch,
            from: r.from,
            to,
        });
    }
    Ok(CheckedPooled { foreign_rows, received_only, received_rows })
}

/// Host metadata for the SGLang DSA paged and ragged scoring contracts.
///
/// This view borrows the validated plan and its live arenas. It neither writes
/// indexer K nor executes scoring, top-k, attention or asynchronous retirement.
/// Reference: SGLang DSAIndexerMetadata, _cal_indexer_k_start_end and
/// _transform_table_1_to_real (Apache-2.0), pinned in the capacity contract.
#[derive(Debug)]
pub struct DsaMetadata<'p, 'a, D> {
    batch: &'p PackedBatch<'a, D>,
    rank: usize,
    cu_query: Vec<i32>,
    cu_key: Vec<i32>,
    row_starts: Vec<i32>,
    row_ends: Vec<i32>,
    causal_lengths: Vec<i32>,
    token_to_sequence: Vec<i32>,
    page_table_64: Vec<i32>,
    page_table_stride: usize,
    /// Row -> request sequence and that sequence's pages (exact selection's view). They
    /// equal `token_to_sequence` and `page_table_64` unless a decode epoch has a verify
    /// request, whose two units share their request's pages.
    sequence_of_row: Vec<i32>,
    sequence_pages_64: Vec<i32>,
    logits_chunks: Vec<Range<usize>>,
    logits_stride: u32,
    logits_storage_bytes: Vec<u64>,
}

impl<'p, 'a, D: ArenaDevice> DsaMetadata<'p, 'a, D> {
    pub fn build(
        batch: &'p PackedBatch<'a, D>,
        rank: u8,
        logits_budget_bytes: u64,
    ) -> Result<Self> {
        Self::build_inner(batch, rank, logits_budget_bytes, false)
    }

    /// Build DSA step metadata for Hy4f paged Compressed IndexPool, which scores directly
    /// from the 4x-compressed paged arena without flat-gathering keys across sequences.
    pub fn build_paged(
        batch: &'p PackedBatch<'a, D>,
        rank: u8,
        logits_budget_bytes: u64,
    ) -> Result<Self> {
        Self::build_inner(batch, rank, logits_budget_bytes, true)
    }

    fn build_inner(
        batch: &'p PackedBatch<'a, D>,
        rank: u8,
        logits_budget_bytes: u64,
        paged: bool,
    ) -> Result<Self> {
        let rank = usize::from(rank);
        let arena = batch
            .arenas
            .get(rank)
            .ok_or_else(|| error("DSA rank is outside DP8"))?;
        if arena.geometry().block_tokens != 128 {
            return Err(error("DSA page view requires 128-token owner blocks"));
        }
        let sequences = &batch.sequences[batch.rank_sequences[rank].clone()];
        let rank_rows = &batch.rows[batch.rank_rows[rank].clone()];
        let mut cu_query = vec![0_i32];
        let mut cu_key = vec![0_i32];
        let mut row_starts = Vec::with_capacity(rank_rows.len());
        let mut row_ends = Vec::with_capacity(rank_rows.len());
        let mut causal_lengths = Vec::with_capacity(rank_rows.len());
        let mut token_to_sequence = Vec::with_capacity(rank_rows.len());
        let mut page_table_stride = 0;
        // A decode epoch scores every row as its own sequence over its own causal history
        // (a verify with one draft has two rows per request); with one row per request this is the
        // identity. Units are (owning sequence, rows).
        let units: Vec<(usize, Range<usize>)> = if batch.mode() == CollectiveMode::Decode {
            sequences
                .iter()
                .enumerate()
                .flat_map(|(index, sequence)| sequence.rows.clone().map(move |row| (index, row..row + 1)))
                .collect()
        } else {
            sequences
                .iter()
                .enumerate()
                .map(|(index, sequence)| (index, sequence.rows.clone()))
                .collect()
        };
        for (sequence_index, (_, unit_rows)) in units.iter().enumerate() {
            let rows = &batch.rows[unit_rows.clone()];
            let seq_len = rows
                .last()
                .ok_or_else(|| error("empty DSA sequence"))?
                .causal_len;
            let length = i32::try_from(seq_len).map_err(|_| error("DSA length exceeds int32"))?;
            let queries = i32::try_from(rows.len()).map_err(|_| error("DSA rows exceed int32"))?;
            let start = *cu_key.last().expect("initial key offset");
            cu_key.push(
                start
                    .checked_add(length)
                    .ok_or_else(|| error("DSA key sum exceeds int32"))?,
            );
            cu_query.push(
                cu_query
                    .last()
                    .expect("initial query offset")
                    .checked_add(queries)
                    .ok_or_else(|| error("DSA query sum exceeds int32"))?,
            );
            let owner_index =
                i32::try_from(sequence_index).map_err(|_| error("DSA batch exceeds int32"))?;
            for row in rows {
                let causal = i32::try_from(row.causal_len)
                    .map_err(|_| error("DSA causal length exceeds int32"))?;
                row_starts.push(start);
                row_ends.push(
                    start
                        .checked_add(causal)
                        .ok_or_else(|| error("DSA causal end exceeds int32"))?,
                );
                causal_lengths.push(causal);
                token_to_sequence.push(owner_index);
            }
            page_table_stride = page_table_stride.max(seq_len.div_ceil(64) as usize);
        }
        // Fixed width for a bounded decode step; trailing entries stay -1 below.
        let longest = u32::try_from(page_table_stride * 64).unwrap_or(u32::MAX);
        if decode_context(batch.mode(), longest) == DECODE_CONTEXT_BOUND {
            page_table_stride = (DECODE_CONTEXT_BOUND / 64) as usize;
        }
        // Invalid trailing pages never alias physical page zero.
        let pages_of = |spans: &mut dyn Iterator<Item = (usize, usize)>| -> Result<Vec<i32>> {
            let spans: Vec<_> = spans.collect();
            let elements = spans
                .len()
                .checked_mul(page_table_stride)
                .ok_or_else(|| error("DSA page table shape overflows"))?;
            let mut table = vec![-1_i32; elements];
            for (index, &(owner, last_row)) in spans.iter().enumerate() {
                let sequence = &sequences[owner];
                let seq_len = batch.rows[last_row].causal_len;
                // A foreign sequence's pages are its scratch region's, consecutive from its first.
                if let Some(f) = sequence.foreign {
                    let first = (arena.geometry().blocks * 128 + f.region) / 64;
                    for logical_page in 0..seq_len.div_ceil(64) {
                        table[index * page_table_stride + logical_page as usize] = i32::try_from(first + logical_page)
                            .map_err(|_| error("DSA physical page exceeds int32"))?;
                    }
                    continue;
                }
                let live = arena
                    .pool()
                    .owned(sequence.slot)
                    .ok_or_else(|| error("DSA slot is not live"))?;
                if live.epoch != sequence.epoch {
                    return Err(error("DSA generation changed"));
                }
                for logical_page in 0..seq_len.div_ceil(64) as usize {
                    let block = live.blocks[logical_page / 2];
                    let page = block
                        .checked_mul(2)
                        .and_then(|p| p.checked_add((logical_page % 2) as u32))
                        .ok_or_else(|| error("DSA physical page overflows"))?;
                    table[index * page_table_stride + logical_page] =
                        i32::try_from(page).map_err(|_| error("DSA physical page exceeds int32"))?;
                }
            }
            Ok(table)
        };
        let page_table_64 = if paged {
            Vec::new()
        } else {
            pages_of(&mut units.iter().map(|(owner, rows)| (*owner, rows.end - 1)))?
        };
        let sequence_pages_64 =
            pages_of(&mut sequences.iter().enumerate().map(|(index, s)| (index, s.rows.end - 1)))?;
        let mut sequence_of_row = Vec::with_capacity(rank_rows.len());
        for (index, sequence) in sequences.iter().enumerate() {
            let owner = i32::try_from(index).map_err(|_| error("DSA batch exceeds int32"))?;
            sequence_of_row.extend(std::iter::repeat_n(owner, sequence.rows.len()));
        }
        let columns = if paged {
            let max_seq = causal_lengths.iter().copied().max().unwrap_or(0).max(0) as u64;
            max_seq.div_ceil(4)
        } else {
            u64::try_from(*cu_key.last().expect("initial key offset"))
                .map_err(|_| error("DSA negative key sum"))?
        };
        // The upstream contiguous core stores whole query/K tiles. Keep a
        // guard K tile for non-aligned causal starts; publish only real rows.
        let stride = if columns == 0 {
            0
        } else {
            columns.div_ceil(128) * 128 + 128
        };
        let logits_stride =
            u32::try_from(stride).map_err(|_| error("DSA logits stride exceeds u32"))?;
        let bytes_per_row = stride
            .checked_mul(4)
            .ok_or_else(|| error("DSA logits row overflows"))?;
        let mut logits_storage_bytes = Vec::new();
        let mut logits_chunks = Vec::new();
        if !rank_rows.is_empty() {
            let rows_per_chunk = ((logits_budget_bytes / bytes_per_row) / 4 * 4).min(1024);
            if rows_per_chunk == 0 {
                return Err(error(
                    "DSA logits budget cannot hold one complete padded score tile",
                ));
            }
            let rows_per_chunk = usize::try_from(rows_per_chunk.min(rank_rows.len() as u64))
                .map_err(|_| error("DSA chunk rows overflow usize"))?;
            for start in (0..rank_rows.len()).step_by(rows_per_chunk) {
                let end = (start + rows_per_chunk).min(rank_rows.len());
                logits_chunks.push(start..end);
                logits_storage_bytes.push((end - start).next_multiple_of(4) as u64 * bytes_per_row);
            }
        }
        Ok(Self {
            batch,
            rank,
            cu_query,
            cu_key,
            row_starts,
            row_ends,
            causal_lengths,
            token_to_sequence,
            page_table_64,
            page_table_stride,
            sequence_of_row,
            sequence_pages_64,
            logits_chunks,
            logits_stride,
            logits_storage_bytes,
        })
    }

    pub fn cu_query(&self) -> &[i32] {
        &self.cu_query
    }
    pub fn cu_key(&self) -> &[i32] {
        &self.cu_key
    }
    pub fn row_starts(&self) -> &[i32] {
        &self.row_starts
    }
    pub fn row_ends(&self) -> &[i32] {
        &self.row_ends
    }
    pub fn causal_lengths(&self) -> &[i32] {
        &self.causal_lengths
    }
    pub fn token_to_sequence(&self) -> &[i32] {
        &self.token_to_sequence
    }
    pub fn page_table_64(&self) -> &[i32] {
        &self.page_table_64
    }
    pub fn page_table_stride(&self) -> usize {
        self.page_table_stride
    }
    pub fn sequence_of_row(&self) -> &[i32] {
        &self.sequence_of_row
    }
    pub fn sequence_pages_64(&self) -> &[i32] {
        &self.sequence_pages_64
    }
    pub fn logits_chunks(&self) -> &[Range<usize>] {
        &self.logits_chunks
    }

    pub fn logits_stride(&self) -> u32 {
        self.logits_stride
    }
    pub fn logits_storage_bytes(&self) -> &[u64] {
        &self.logits_storage_bytes
    }

    /// Convert a score column only inside this query's own causal K window.
    /// The return value addresses the rank-local physical cache, never the
    /// global arena or the contiguous gathered-K buffer.
    pub fn local_cache_token_for_ragged_column(
        &self,
        query_row: usize,
        column: i32,
    ) -> Result<u32> {
        let start = *self
            .row_starts
            .get(query_row)
            .ok_or_else(|| error("DSA query row is outside this rank"))?;
        let end = self.row_ends[query_row];
        if column < start || column >= end {
            return Err(error(
                "DSA score column is outside the request causal window",
            ));
        }
        let sequence_index = self.token_to_sequence[query_row] as usize;
        let logical_token = (column - start) as usize;
        let page = self.page_table_64[sequence_index * self.page_table_stride + logical_token / 64];
        let location = u32::try_from(page)
            .map_err(|_| error("DSA selected an invalid padding page"))?
            .checked_mul(64)
            .and_then(|p| p.checked_add((logical_token % 64) as u32))
            .ok_or_else(|| error("DSA cache location overflows"))?;
        let arena = self.batch.arena(self.rank)?;
        let capacity = arena
            .geometry()
            .blocks
            .checked_mul(128)
            .ok_or_else(|| error("DSA cache capacity overflows"))?;
        if location >= capacity {
            return Err(error("DSA location exceeds the resident pool"));
        }
        Ok(location)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::{KvConfig, KvDtype};
    use crate::rank_arena::RankGeometry;
    use hy4f_kernels::Fp8Result;

    #[derive(Debug)]
    struct MetadataDevice;
    impl ArenaDevice for MetadataDevice {
        fn attach_request_at(&mut self, _: u32, _: &[u32]) -> Fp8Result<()> {
            Ok(())
        }
    }

    fn limits() -> BatchLimits {
        BatchLimits {
            model_context: 1_048_576,
            vocab_size: 154_880,
            index_topk: 2048,
            active_per_rank: 16,
            prefill_tokens_per_rank: 1024,
        }
    }

    fn arenas(blocks: u32, max_tokens: u32) -> [RankArena<MetadataDevice>; RANKS] {
        let cfg = KvConfig {
            layers: 1,
            full_layers: vec![0],
            block_tokens: 128,
            max_tokens,
            dtype: KvDtype::Bf16,
        };
        std::array::from_fn(|rank| {
            let geometry =
                RankGeometry::derive(rank as u8, 8, blocks, cfg.blocks_per_request(), 128).unwrap();
            RankArena::new(
                rank as u8,
                geometry.local_geometry(&cfg).unwrap(),
                MetadataDevice,
            )
            .unwrap()
        })
    }

    fn attach(
        arena: &mut RankArena<MetadataDevice>,
        own: &mut ReqOwnership,
        req: u32,
        seq: u64,
        blocks: u32,
    ) -> BlockSet {
        own.admit(req, seq).unwrap();
        arena.alloc(req, blocks, own).unwrap();
        let slot = arena.bridge().slot_of(req).unwrap();
        arena.pool().owned(slot).unwrap().clone()
    }

    fn input<'a>(
        req: u32,
        rank: u8,
        handle: &'a BlockSet,
        prefix: u32,
        ids: &'a [u32],
        phase: RequestPhase,
    ) -> SequenceInput<'a> {
        SequenceInput {
            request_id: req,
            rank,
            handle,
            prefix_len: prefix,
            token_ids: ids,
            phase,
            draft_offset: 0,
            rope: RopeInput::Text,
        }
    }

    #[test]
    fn packs_128_requests_as_sixteen_per_rank_independent_of_input_order() {
        let mut arenas = arenas(16, 128);
        let mut own = ReqOwnership::new(8).unwrap();
        let mut handles = Vec::new();
        for req in 0..128 {
            handles.push(attach(
                &mut arenas[(req % 8) as usize],
                &mut own,
                req,
                u64::from(req),
                1,
            ));
        }
        let tokens: Vec<_> = (0..128).map(|r| r + 3).collect();
        let mut inputs: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(req, handle)| {
                input(
                    req as u32,
                    (req % 8) as u8,
                    handle,
                    31,
                    &tokens[req..req + 1],
                    RequestPhase::Decode,
                )
            })
            .collect();
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert_eq!(batch.rows().len(), 128);
        assert_eq!(*batch.decode_buckets(), [16; RANKS]);
        for rank in 0..RANKS {
            assert_eq!(batch.rank_rows()[rank].len(), 16);
            for row in &batch.rows()[batch.rank_rows()[rank].clone()] {
                assert_eq!(row.rank, rank as u8);
                assert_eq!(row.position, 31);
                assert_eq!(row.local_token_location, row.slot * 128 + 31);
                assert_eq!(
                    row.arena_token_location,
                    (rank as u32 * 16 + row.slot) * 128 + 31
                );
                assert_eq!(row.selection, SparseSelection::AllSelected);
            }
        }
        inputs.reverse();
        let reversed = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert_eq!(reversed.rows(), batch.rows());
        assert_eq!(reversed.sequences(), batch.sequences());
    }

    #[test]
    fn mixed_extend_keeps_causal_positions_dsa_boundary_and_idle_ranks() {
        let mut arenas = arenas(34, 4096);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[0], &mut own, 19, 0, 17);
        let b = attach(&mut arenas[0], &mut own, 3, 8, 17);
        let batch = PackedBatch::build(
            &own,
            arenas.each_ref(),
            limits(),
            &[
                input(3, 0, &b, 2048, &[5], RequestPhase::Decode),
                input(19, 0, &a, 2047, &[3, 4], RequestPhase::Extend),
            ],
        )
        .unwrap();
        assert_eq!(batch.mode(), CollectiveMode::Extend);
        assert_eq!(
            batch
                .rows()
                .iter()
                .map(|r| r.request_id)
                .collect::<Vec<_>>(),
            vec![19, 19, 3]
        );
        assert_eq!(
            batch
                .rows()
                .iter()
                .map(|r| r.causal_len)
                .collect::<Vec<_>>(),
            vec![2048, 2049, 2049]
        );
        assert_eq!(batch.rows()[0].selection, SparseSelection::AllSelected);
        assert_eq!(batch.rows()[1].selection, SparseSelection::RequiresIndexer);
        assert_eq!(batch.rows()[2].local_token_location, 33 * 128);
        assert!(batch.rank_rows()[1..].iter().all(Range::is_empty));
        assert_eq!(*batch.decode_buckets(), [0; RANKS]);
    }

    #[test]
    fn rejects_same_rank_handle_swap_stale_table_and_foreign_owner_without_mutating_pool() {
        let mut arenas = arenas(4, 256);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[0], &mut own, 8, 0, 2);
        let b = attach(&mut arenas[0], &mut own, 0, 8, 2);
        let original = arenas[0].pool().owned_slots().to_vec();
        let free = arenas[0].pool().free_chain();
        let mut stale = a.clone();
        stale.epoch += 1;
        let mut forged = a.clone();
        forged.blocks.reverse();
        let cases = [
            input(8, 0, &b, 0, &[3], RequestPhase::Decode),
            input(8, 0, &stale, 0, &[3], RequestPhase::Decode),
            input(8, 0, &forged, 0, &[3], RequestPhase::Decode),
            input(8, 1, &a, 0, &[3], RequestPhase::Decode),
            input(77, 0, &a, 0, &[3], RequestPhase::Decode),
            input(8, 8, &a, 0, &[3], RequestPhase::Decode),
        ];
        for bad in cases {
            assert!(PackedBatch::build(&own, arenas.each_ref(), limits(), &[bad]).is_err());
            assert_eq!(arenas[0].pool().owned_slots(), original);
            assert_eq!(arenas[0].pool().free_chain(), free);
        }
        let good = input(8, 0, &a, 127, &[3], RequestPhase::Decode);
        assert!(PackedBatch::build(&own, arenas.each_ref(), limits(), &[good, good]).is_err());
    }

    #[test]
    fn refuses_bad_tokens_empty_decode_multiple_decode_and_resource_exhaustion() {
        let mut arenas = arenas(9, 1152);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[0], &mut own, 0, 0, 9);
        let cases = [
            input(0, 0, &a, 0, &[], RequestPhase::Extend),
            input(0, 0, &a, 0, &[3, 4], RequestPhase::Decode),
            input(0, 0, &a, 0, &[154880], RequestPhase::Decode),
            input(0, 0, &a, 1152, &[3], RequestPhase::Decode),
            input(0, 0, &a, u32::MAX, &[3], RequestPhase::Decode),
        ];
        for bad in cases {
            assert!(PackedBatch::build(&own, arenas.each_ref(), limits(), &[bad]).is_err());
        }
        let ids = vec![3; 1025];
        let bad = input(0, 0, &a, 0, &ids, RequestPhase::Extend);
        assert!(PackedBatch::build(&own, arenas.each_ref(), limits(), &[bad]).is_err());
        // Resource refusal must not replace the model's logical 1M cap.
        let bad = input(0, 0, &a, 32768, &[3], RequestPhase::Decode);
        let message = PackedBatch::build(&own, arenas.each_ref(), limits(), &[bad])
            .unwrap_err()
            .to_string();
        assert!(message.contains("resident pages"));
        assert!(!message.contains("exceeds checkpoint context"));
    }

    #[test]
    fn admits_one_millionth_position_and_refuses_the_next_without_gpu_allocation() {
        let mut arenas = arenas(8192, 1_048_576);
        let mut own = ReqOwnership::new(8).unwrap();
        let handle = attach(&mut arenas[0], &mut own, 0, 0, 8192);
        let batch = PackedBatch::build(
            &own,
            arenas.each_ref(),
            limits(),
            &[input(0, 0, &handle, 1_048_575, &[7], RequestPhase::Decode)],
        )
        .unwrap();
        assert_eq!(batch.rows()[0].causal_len, 1_048_576);
        assert_eq!(batch.rows()[0].position, 1_048_575);
        assert_eq!(batch.rows()[0].local_token_location, 1_048_575);
        assert_eq!(batch.rows()[0].selection, SparseSelection::RequiresIndexer);
        let beyond = input(0, 0, &handle, 1_048_576, &[7], RequestPhase::Decode);
        assert!(
            PackedBatch::build(&own, arenas.each_ref(), limits(), &[beyond])
                .unwrap_err()
                .to_string()
                .contains("exceeds checkpoint context")
        );
    }

    #[test]
    fn reads_context_from_checkpoint_and_refuses_missing_or_invalid_limits() {
        let mut value = serde_json::json!({
            "num_hidden_layers": 1, "num_nextn_predict_layers": 1,
            "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
            "qk_rope_head_dim": 64, "qk_nope_head_dim": 192, "v_head_dim": 256,
            "kv_lora_rank": 512, "q_lora_rank": 2048,
            "indexer_rope_interleave": true, "index_head_dim": 128,
            "index_n_heads": 32, "index_topk": 2048, "indexer_types": ["full"],
            "vocab_size": 154880, "max_position_embeddings": 1048576
        });
        let config = Hy4fConfig::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
        let parsed = BatchLimits::from_config(&config, 16, 1024).unwrap();
        assert_eq!(parsed.model_context(), 1048576);
        assert_eq!(parsed.index_topk(), 2048);
        assert_eq!(parsed.vocab_size(), 154880);
        for active in [24, 32] {
            let wider = BatchLimits::from_config(&config, active, 1024).unwrap();
            assert_eq!(wider.request_capacity(), active * RANKS as u32);
        }
        assert!(BatchLimits::from_config(&config, MAX_ACTIVE_PER_RANK + 1, 1024).is_err());
        assert!(BatchLimits::from_config(&config, 16, 0).is_err());
        value["max_position_embeddings"] = serde_json::json!(65536);
        let config = Hy4fConfig::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert_eq!(
            BatchLimits::from_config(&config, 16, 1024)
                .unwrap()
                .model_context(),
            65536
        );
        value
            .as_object_mut()
            .unwrap()
            .remove("max_position_embeddings");
        let config = Hy4fConfig::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(BatchLimits::from_config(&config, 16, 1024)
            .unwrap_err()
            .to_string()
            .contains("max_position_embeddings is required"));
    }

    #[test]
    fn actual_active_budget_and_mixed_token_budget_are_independent() {
        let mut arenas = arenas(3, 128);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[0], &mut own, 0, 0, 1);
        let b = attach(&mut arenas[0], &mut own, 8, 8, 1);
        let c = attach(&mut arenas[0], &mut own, 16, 16, 1);
        let inputs = [
            input(0, 0, &a, 0, &[3], RequestPhase::Decode),
            input(8, 0, &b, 0, &[4], RequestPhase::Decode),
            input(16, 0, &c, 0, &[5], RequestPhase::Decode),
        ];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert_eq!(batch.decode_buckets()[0], 4);
        assert_eq!(batch.rows().len(), 3);
        let small = BatchLimits {
            active_per_rank: 2,
            ..limits()
        };
        assert!(PackedBatch::build(&own, arenas.each_ref(), small, &inputs)
            .unwrap_err()
            .to_string()
            .contains("active request budget"));
        let mut mixed = inputs;
        mixed[0].phase = RequestPhase::Extend;
        let small = BatchLimits {
            prefill_tokens_per_rank: 2,
            ..limits()
        };
        assert!(PackedBatch::build(&own, arenas.each_ref(), small, &mixed)
            .unwrap_err()
            .to_string()
            .contains("token budget"));
        let mut wrong_arenas = arenas.each_ref();
        wrong_arenas.swap(0, 1);
        assert!(PackedBatch::build(&own, wrong_arenas, limits(), &inputs)
            .unwrap_err()
            .to_string()
            .contains("rank binding"));
    }

    #[test]
    fn all_idle_has_no_dummy_user_rows() {
        let arenas = arenas(1, 128);
        let own = ReqOwnership::new(8).unwrap();
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &[]).unwrap();
        assert!(batch.rows().is_empty());
        assert!(batch.sequences().is_empty());
        assert!(batch.rank_rows().iter().all(Range::is_empty));
        assert_eq!(*batch.decode_buckets(), [0; RANKS]);
    }
    #[test]
    fn dsa_matches_upstream_two_request_causal_window_example() {
        let mut arenas = arenas(3, 256);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[0], &mut own, 0, 0, 1);
        let b = attach(&mut arenas[0], &mut own, 8, 8, 1);
        let inputs = [
            input(8, 0, &b, 2, &[6, 7], RequestPhase::Extend),
            input(0, 0, &a, 7, &[3, 4, 5], RequestPhase::Extend),
        ];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        let dsa = DsaMetadata::build(&batch, 0, 4096).unwrap();
        assert_eq!(dsa.cu_query(), &[0, 3, 5]);
        assert_eq!(dsa.cu_key(), &[0, 10, 14]);
        assert_eq!(dsa.row_starts(), &[0, 0, 0, 10, 10]);
        assert_eq!(dsa.row_ends(), &[8, 9, 10, 13, 14]);
        assert_eq!(dsa.causal_lengths(), &[8, 9, 10, 3, 4]);
        assert_eq!(dsa.token_to_sequence(), &[0, 0, 0, 1, 1]);
        assert_eq!(dsa.logits_chunks(), &[0..4, 4..5]);
        for row in 0..5 {
            let current = &batch.rows()[row];
            assert_eq!(
                dsa.local_cache_token_for_ragged_column(row, dsa.row_ends()[row] - 1)
                    .unwrap(),
                current.local_token_location
            );
            assert!(dsa
                .local_cache_token_for_ragged_column(row, dsa.row_starts()[row] - 1)
                .is_err());
            assert!(dsa
                .local_cache_token_for_ragged_column(row, dsa.row_ends()[row])
                .is_err());
        }
        assert!(dsa.local_cache_token_for_ragged_column(5, 0).is_err());
        assert!(DsaMetadata::build(&batch, 0, 4095)
            .unwrap_err()
            .to_string()
            .contains("one complete padded score tile"));
        assert!(DsaMetadata::build(&batch, 8, 4096).is_err());
        let mut reversed = inputs;
        reversed.reverse();
        let reversed = PackedBatch::build(&own, arenas.each_ref(), limits(), &reversed).unwrap();
        let stable = DsaMetadata::build(&reversed, 0, 4096).unwrap();
        assert_eq!(stable.page_table_64(), dsa.page_table_64());
        assert_eq!(stable.row_ends(), dsa.row_ends());
    }

    #[test]
    fn dsa_page64_split_padding_and_rank_local_addresses_match_real_pool() {
        let mut arenas = arenas(4, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[3], &mut own, 3, 3, 2);
        let b = attach(&mut arenas[3], &mut own, 11, 11, 1);
        let inputs = [
            input(3, 3, &a, 127, &[3, 4], RequestPhase::Extend),
            input(11, 3, &b, 63, &[5], RequestPhase::Decode),
        ];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        let dsa = DsaMetadata::build(&batch, 3, 8192).unwrap();
        assert_eq!(dsa.page_table_stride(), 3);
        assert_eq!(dsa.page_table_64(), &[0, 1, 2, 4, -1, -1]);
        for (row, current) in batch.rows().iter().enumerate() {
            assert_ne!(current.local_token_location, current.arena_token_location);
            assert_eq!(
                dsa.local_cache_token_for_ragged_column(row, dsa.row_ends()[row] - 1)
                    .unwrap(),
                current.local_token_location
            );
        }
        assert_eq!(dsa.local_cache_token_for_ragged_column(1, 63).unwrap(), 63);
        assert_eq!(dsa.local_cache_token_for_ragged_column(1, 64).unwrap(), 64);
        assert_eq!(
            dsa.local_cache_token_for_ragged_column(1, 127).unwrap(),
            127
        );
        assert_eq!(
            dsa.local_cache_token_for_ragged_column(1, 128).unwrap(),
            128
        );
        assert!(dsa.local_cache_token_for_ragged_column(2, 128).is_err());
    }

    #[test]
    fn bounded_decode_steps_use_the_fixed_page_table_width() {
        assert_eq!(decode_context(CollectiveMode::Decode, 1), DECODE_CONTEXT_BOUND);
        assert_eq!(decode_context(CollectiveMode::Decode, DECODE_CONTEXT_BOUND), DECODE_CONTEXT_BOUND);
        assert_eq!(decode_context(CollectiveMode::Decode, DECODE_CONTEXT_BOUND + 1), DECODE_CONTEXT_BOUND + 1);
        assert_eq!(decode_context(CollectiveMode::Extend, 100), 100);
        let mut arenas = arenas(4, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let b = attach(&mut arenas[3], &mut own, 11, 11, 1);
        let inputs = [input(11, 3, &b, 63, &[5], RequestPhase::Decode)];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert_eq!(batch.mode(), CollectiveMode::Decode);
        let dsa = DsaMetadata::build(&batch, 3, 8192).unwrap();
        let width = (DECODE_CONTEXT_BOUND / 64) as usize;
        assert_eq!(dsa.page_table_stride(), width);
        assert_eq!(dsa.page_table_64().len(), width);
        assert!(dsa.page_table_64()[0] >= 0);
        assert!(dsa.page_table_64()[1..].iter().all(|&page| page == -1));
    }

    #[test]
    fn verify_rows_score_as_their_own_sequences_in_a_decode_epoch() {
        let mut arenas = arenas(4, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[3], &mut own, 11, 11, 1);
        let b = attach(&mut arenas[3], &mut own, 19, 19, 1);
        // Request 11 verifies [bonus, draft] at positions 63 and 64; request 19 decodes.
        let inputs = [
            input(11, 3, &a, 63, &[5, 6], RequestPhase::Verify),
            input(19, 3, &b, 40, &[7], RequestPhase::Decode),
        ];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert_eq!(batch.mode(), CollectiveMode::Decode);
        let dsa = DsaMetadata::build(&batch, 3, 8192).unwrap();
        let lengths = dsa.causal_lengths().to_vec();
        let mut sorted = lengths.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![41, 64, 65]);
        // Three units, one row each, each over its own whole causal history.
        assert_eq!(dsa.token_to_sequence(), &[0, 1, 2]);
        let cu = dsa.cu_key();
        assert_eq!(cu.len(), 4);
        for (i, length) in lengths.iter().enumerate() {
            assert_eq!(cu[i + 1] - cu[i], *length);
            assert_eq!(dsa.row_starts()[i], cu[i]);
            assert_eq!(dsa.row_ends()[i], cu[i + 1]);
        }
        // The two verify rows read the same request pages.
        let width = dsa.page_table_stride();
        let verify: Vec<_> = (0..3).filter(|&i| lengths[i] >= 64).collect();
        assert_eq!(verify.len(), 2);
        assert_eq!(dsa.page_table_64()[verify[0] * width], dsa.page_table_64()[verify[1] * width]);
        assert_eq!(dsa.page_table_64()[verify[0] * width + 1], -1);
        assert!(dsa.page_table_64()[verify[1] * width + 1] >= 0);
        // Exact selection sees two request sequences; the verify rows share one, whose
        // pages are those of its longer (draft) row.
        let owners = dsa.sequence_of_row();
        assert_eq!(owners[verify[0]], owners[verify[1]]);
        assert_eq!(dsa.sequence_pages_64().len(), 2 * width);
        let mine = owners[verify[0]] as usize;
        assert_eq!(
            &dsa.sequence_pages_64()[mine * width..(mine + 1) * width],
            &dsa.page_table_64()[verify[1] * width..(verify[1] + 1) * width]
        );
        // Verify takes exactly two tokens.
        assert!(PackedBatch::build(
            &own,
            arenas.each_ref(),
            limits(),
            &[input(11, 3, &a, 63, &[5], RequestPhase::Verify)],
        )
        .is_err());
    }

    /// A DFly draft block: one to eight rows from the committed prefix on, every one
    /// speculative, each at its own position and the physical slot of that position.
    #[test]
    fn a_draft_block_takes_one_to_eight_speculative_rows_at_consecutive_positions() {
        let mut arenas = arenas(4, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[3], &mut own, 11, 11, 2);
        let block = [7, 120_009, 120_009, 120_009, 120_009, 120_009];
        // Anchor 125: the block crosses the first 128-token page.
        let batch = PackedBatch::build(
            &own,
            arenas.each_ref(),
            limits(),
            &[input(11, 3, &a, 125, &block, RequestPhase::DraftBlock)],
        )
        .unwrap();
        assert_eq!(batch.mode(), CollectiveMode::Decode);
        let rows = &batch.rows()[batch.rank_rows()[3].clone()];
        assert_eq!(rows.iter().map(|r| r.position).collect::<Vec<_>>(), (125..131).collect::<Vec<_>>());
        assert_eq!(rows.iter().map(|r| r.causal_len).collect::<Vec<_>>(), (126..132).collect::<Vec<_>>());
        for row in rows {
            let page = a.blocks[(row.position / 128) as usize];
            assert_eq!(row.local_token_location, page * 128 + row.position % 128);
            assert_eq!(row.rope, [row.position; 3]);
        }
        let sequence = &batch.sequences()[batch.rank_sequences()[3].clone()][0];
        assert_eq!((sequence.phase, sequence.rows.len()), (RequestPhase::DraftBlock, 6));
        assert_eq!(sequence.speculative_rows(), 6);
        // One to 1 + MAX_MTP_DRAFTS rows; never empty, never more.
        for count in [1, 8] {
            let ids = vec![7; count];
            PackedBatch::build(&own, arenas.each_ref(), limits(), &[input(11, 3, &a, 100, &ids, RequestPhase::DraftBlock)])
                .unwrap();
        }
        for count in [0, 9] {
            let ids = vec![7; count];
            assert!(PackedBatch::build(
                &own,
                arenas.each_ref(),
                limits(),
                &[input(11, 3, &a, 100, &ids, RequestPhase::DraftBlock)]
            )
            .is_err());
        }
        // A block past the request's pages is refused (two pages: 256 positions).
        assert!(PackedBatch::build(
            &own,
            arenas.each_ref(),
            limits(),
            &[input(11, 3, &a, 251, &block, RequestPhase::DraftBlock)]
        )
        .is_err());
        // The phase table of the other phases is unchanged.
        assert!(RequestPhase::Decode.admits_rows(1) && !RequestPhase::Decode.admits_rows(2));
        assert!(RequestPhase::Draft.admits_rows(1) && !RequestPhase::Draft.admits_rows(2));
        assert!(!RequestPhase::Verify.admits_rows(1) && RequestPhase::Verify.admits_rows(8));
        assert!(!RequestPhase::Verify.admits_rows(9) && RequestPhase::Extend.admits_rows(4096));
        assert_eq!(RequestPhase::DraftBlock.speculative_rows(6), 6);
    }

    #[test]
    fn dsa_million_token_boundary_uses_page_view_and_bounded_query_chunks() {
        let mut arenas = arenas(8192, 1_048_576);
        let mut own = ReqOwnership::new(8).unwrap();
        let handle = attach(&mut arenas[7], &mut own, 7, 7, 8192);
        let tokens = vec![3; 1024];
        let inputs = [input(
            7,
            7,
            &handle,
            1_048_576 - 1024,
            &tokens,
            RequestPhase::Extend,
        )];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        let budget = 128_u64 << 20;
        let dsa = DsaMetadata::build(&batch, 7, budget).unwrap();
        assert_eq!(dsa.cu_key(), &[0, 1_048_576]);
        assert_eq!(dsa.page_table_stride(), 16384);
        assert_eq!(dsa.page_table_64().last(), Some(&16383));
        assert_eq!(dsa.logits_chunks().len(), 37);
        assert_eq!(dsa.logits_stride(), 1_048_704);
        assert_eq!(dsa.logits_chunks().first(), Some(&(0..28)));
        assert_eq!(dsa.logits_chunks().last(), Some(&(1008..1024)));
        for chunk in dsa.logits_chunks() {
            assert!(
                (chunk.len().next_multiple_of(4) as u64) * u64::from(dsa.logits_stride()) * 4
                    <= budget
            );
        }
        assert_eq!(
            dsa.local_cache_token_for_ragged_column(1023, 1_048_575)
                .unwrap(),
            1_048_575
        );
        assert!(dsa
            .local_cache_token_for_ragged_column(1023, 1_048_576)
            .is_err());
    }

    #[test]
    fn dsa_sixteen_requests_per_rank_and_idle_have_separate_windows() {
        let mut arenas = arenas(16, 128);
        let mut own = ReqOwnership::new(8).unwrap();
        let handles: Vec<_> = (0..128)
            .map(|req| {
                attach(
                    &mut arenas[(req % 8) as usize],
                    &mut own,
                    req,
                    req as u64,
                    1,
                )
            })
            .collect();
        let inputs: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(req, h)| {
                input(
                    req as u32,
                    (req % 8) as u8,
                    h,
                    63,
                    &[3],
                    RequestPhase::Decode,
                )
            })
            .collect();
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        for rank in 0..8 {
            let dsa = DsaMetadata::build(&batch, rank, 131072).unwrap();
            assert_eq!(dsa.cu_key().last(), Some(&1024));
            assert_eq!(dsa.token_to_sequence(), &(0..16).collect::<Vec<i32>>());
            for row in 0..16 {
                assert_eq!(
                    dsa.local_cache_token_for_ragged_column(row, (row as i32) * 64 + 63)
                        .unwrap(),
                    (row as u32) * 128 + 63
                );
                assert!(dsa
                    .local_cache_token_for_ragged_column(row, (row as i32) * 64 + 64)
                    .is_err());
            }
        }
        let empty = PackedBatch::build(&own, arenas.each_ref(), limits(), &[]).unwrap();
        for rank in 0..8 {
            let dsa = DsaMetadata::build(&empty, rank, 0).unwrap();
            assert_eq!(dsa.cu_key(), &[0]);
            assert!(dsa.page_table_64().is_empty());
            assert!(dsa.logits_chunks().is_empty());
        }
    }
    #[test]
    fn dsa_refuses_a_different_owner_page_geometry() {
        let cfg = KvConfig {
            layers: 1,
            full_layers: vec![0],
            block_tokens: 256,
            max_tokens: 512,
            dtype: KvDtype::Bf16,
        };
        let mut arenas: [RankArena<MetadataDevice>; RANKS] = std::array::from_fn(|rank| {
            let geometry = RankGeometry::derive(rank as u8, 8, 2, 2, 128).unwrap();
            RankArena::new(
                rank as u8,
                geometry.local_geometry(&cfg).unwrap(),
                MetadataDevice,
            )
            .unwrap()
        });
        let mut own = ReqOwnership::new(8).unwrap();
        let handle = attach(&mut arenas[0], &mut own, 0, 0, 2);
        let inputs = [input(0, 0, &handle, 63, &[3, 4], RequestPhase::Extend)];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert!(DsaMetadata::build(&batch, 0, 4096)
            .unwrap_err()
            .to_string()
            .contains("128-token owner blocks"));
    }
    #[test]
    fn a_pooled_step_puts_foreign_rows_in_the_scratch_region_and_counts_received_rows() {
        let mut arenas = arenas(8, 1024);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[3], &mut own, 3, 3, 4);
        let b = attach(&mut arenas[3], &mut own, 11, 11, 2);
        let pool = arenas[3].geometry().blocks * 128;
        let ids: Vec<u32> = (0..128).collect();
        // Request 3: rows 0..256 computed elsewhere, its own chunk 256..384. Request 11: rows
        // 0..128 computed elsewhere, no chunk.
        let inputs = [input(3, 3, &a, 256, &ids, RequestPhase::Extend)];
        let received = [
            ReceivedInput { request_id: 3, handle: &a, from: 0, rows: 256 },
            ReceivedInput { request_id: 11, handle: &b, from: 0, rows: 128 },
        ];
        // Rank 5's prompts: request 5 rows 128..256 (region 0..256), request 13 rows 0..64
        // (region 256..384).
        let foreign = [
            ForeignInput { request_id: 5, owner: 5, slot: 0, epoch: 0, start: 128, token_ids: &ids, region: 0 },
            ForeignInput { request_id: 13, owner: 5, slot: 1, epoch: 0, start: 0, token_ids: &ids[..64], region: 256 },
        ];
        let pooled = PooledInputs { foreign: &foreign, received: &received, scratch_tokens: 512 };
        let build = |inputs: &[SequenceInput<'_>], pooled: &PooledInputs<'_>, mode| {
            PackedBatch::build_rank_pooled(&own, &arenas[3], limits(), inputs, mode, Some(pooled))
        };
        let batch = build(&inputs, &pooled, CollectiveMode::Extend).unwrap();
        let seqs = batch.sequences();
        assert_eq!(seqs.len(), 3);
        assert_eq!((seqs[0].request_id, seqs[0].received, seqs[0].committed(), seqs[0].foreign), (3, 256, 0, None));
        assert_eq!(seqs[1].foreign, Some(Foreign { owner: 5, region: 0 }));
        assert_eq!((seqs[1].prefix_len, seqs[1].rank, seqs[1].received), (128, 3, 0));
        let rows = batch.rows();
        let foreign_rows = &rows[seqs[1].rows.clone()];
        assert_eq!(foreign_rows.len(), 128);
        assert!(foreign_rows.iter().enumerate().all(|(k, r)| {
            let p = 128 + k as u32;
            r.position == p && r.causal_len == p + 1 && r.rope == [p; 3] && r.local_token_location == pool + p
        }));
        assert!(rows[seqs[2].rows.clone()].iter().enumerate().all(|(k, r)| r.local_token_location == pool + 256 + k as u32));
        assert_eq!(
            batch.received_only(),
            &[ReceivedSpan { request_id: 11, rank: 3, slot: b.req_slot, epoch: b.epoch, from: 0, to: 128 }]
        );
        // The DSA page tables: the local request's own pages, the foreign ones' consecutive scratch
        // pages from the region's first.
        let m = DsaMetadata::build(&batch, 3, 64 << 20).unwrap();
        let stride = m.page_table_stride();
        assert_eq!(stride, 6);
        let pages = m.sequence_pages_64();
        let first = pool / 64;
        assert_eq!(&pages[stride..2 * stride], &[first as i32, first as i32 + 1, first as i32 + 2, first as i32 + 3, -1, -1]);
        assert_eq!(&pages[2 * stride..3 * stride], &[first as i32 + 4, -1, -1, -1, -1, -1]);
        assert_eq!(pages[0], (a.blocks[0] * 2) as i32);
        assert_eq!(m.cu_key(), &[0, 384, 384 + 256, 384 + 256 + 64]);
        // Without the pooled part the same inputs are refused (the chunk does not start at the
        // committed prefix only because of the ledgers, so here only the foreign rows differ).
        let plain = PackedBatch::build_rank(&own, &arenas[3], limits(), &inputs, CollectiveMode::Extend).unwrap();
        assert_eq!(plain.sequences().len(), 1);
        assert!(plain.received_only().is_empty() && plain.sequences()[0].received == 0);
        // Refusals.
        assert!(build(&inputs, &pooled, CollectiveMode::Decode).is_err(), "decode");
        let overlap = [foreign[0], ForeignInput { region: 128, ..foreign[1] }];
        assert!(build(&inputs, &PooledInputs { foreign: &overlap, ..pooled }, CollectiveMode::Extend).is_err(), "overlap");
        let past = [ForeignInput { region: 512, ..foreign[1] }];
        assert!(build(&inputs, &PooledInputs { foreign: &past, ..pooled }, CollectiveMode::Extend).is_err(), "past the region");
        let own_rank = [ForeignInput { owner: 3, ..foreign[1] }];
        assert!(build(&inputs, &PooledInputs { foreign: &own_rank, ..pooled }, CollectiveMode::Extend).is_err(), "own rank");
        let duplicate = [ForeignInput { request_id: 3, ..foreign[1] }];
        assert!(build(&inputs, &PooledInputs { foreign: &duplicate, ..pooled }, CollectiveMode::Extend).is_err(), "duplicate");
        let unaligned = [ForeignInput { region: 64, ..foreign[1] }];
        assert!(build(&inputs, &PooledInputs { foreign: &unaligned, ..pooled }, CollectiveMode::Extend).is_err(), "unaligned");
        let short = [ReceivedInput { rows: 128, ..received[0] }];
        assert!(build(&inputs, &PooledInputs { received: &short, ..pooled }, CollectiveMode::Extend).is_err(), "gap");
        let long = [ReceivedInput { rows: 257, ..received[1] }];
        assert!(build(&inputs, &PooledInputs { received: &long, ..pooled }, CollectiveMode::Extend).is_err(), "pages");
    }

    #[test]
    fn local_plan_matches_full_metadata_and_borrows_only_the_actual_arena() {
        let mut arenas = arenas(6, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[3], &mut own, 3, 3, 2);
        let b = attach(&mut arenas[3], &mut own, 11, 11, 1);
        let inputs = [
            input(3, 3, &a, 127, &[3, 5], RequestPhase::Extend),
            input(11, 3, &b, 0, &[7], RequestPhase::Decode),
        ];
        let full = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        let local =
            PackedBatch::build_rank(&own, &arenas[3], limits(), &inputs, CollectiveMode::Extend)
                .unwrap();
        assert_eq!(local.rows(), full.rows());
        assert_eq!(local.sequences(), full.sequences());
        assert_eq!(local.rank_rows(), full.rank_rows());
        assert_eq!(local.rank_sequences(), full.rank_sequences());
        assert_eq!(local.mode(), full.mode());
        assert_eq!(local.decode_buckets(), full.decode_buckets());
        assert!(std::ptr::eq(local.arena(3).unwrap(), &arenas[3]));
        assert!(std::ptr::eq(full.arenas()[3], &arenas[3]));
        for rank in 0..8 {
            if rank != 3 {
                assert!(local.arena(rank).is_err());
            }
        }
        let left = DsaMetadata::build(&local, 3, 1 << 20).unwrap();
        let right = DsaMetadata::build(&full, 3, 1 << 20).unwrap();
        assert_eq!(left.cu_query, right.cu_query);
        assert_eq!(left.cu_key, right.cu_key);
        assert_eq!(left.row_starts, right.row_starts);
        assert_eq!(left.row_ends, right.row_ends);
        assert_eq!(left.causal_lengths, right.causal_lengths);
        assert_eq!(left.page_table_64, right.page_table_64);
        assert!(DsaMetadata::build(&local, 2, 1 << 20).is_err());
    }
    #[test]
    fn single_idle_arena_keeps_the_group_mode_without_foreign_pool_objects() {
        let arena = arenas(1, 128).into_iter().nth(6).unwrap();
        let own = ReqOwnership::new(8).unwrap();
        for mode in [CollectiveMode::Decode, CollectiveMode::Extend] {
            let plan = PackedBatch::build_rank(&own, &arena, limits(), &[], mode).unwrap();
            assert_eq!(plan.mode(), mode);
            assert!(plan.rows().is_empty());
            assert!(plan.sequences().is_empty());
            assert_eq!(plan.decode_buckets(), &[0; 8]);
            assert!(std::ptr::eq(plan.arena(6).unwrap(), &arena));
            assert!(plan.arena(5).is_err());
            let metadata = DsaMetadata::build(&plan, 6, 4096).unwrap();
            assert_eq!(metadata.cu_query, vec![0]);
            assert_eq!(metadata.cu_key, vec![0]);
        }
    }
    #[test]
    fn local_admission_refuses_foreign_stale_and_wrong_mode_without_pool_mutation() {
        let mut arena = arenas(3, 256).into_iter().nth(3).unwrap();
        let mut own = ReqOwnership::new(8).unwrap();
        let handle = attach(&mut arena, &mut own, 3, 3, 2);
        let before = arena.pool().owned_slots().to_vec();
        let free = arena.pool().free_chain();
        let extend = input(3, 3, &handle, 127, &[3, 5], RequestPhase::Extend);
        assert!(
            PackedBatch::build_rank(&own, &arena, limits(), &[extend], CollectiveMode::Decode)
                .is_err()
        );
        let foreign = SequenceInput { rank: 2, ..extend };
        assert!(PackedBatch::build_rank(
            &own,
            &arena,
            limits(),
            &[foreign],
            CollectiveMode::Extend
        )
        .is_err());
        let mut stale = handle.clone();
        stale.epoch += 1;
        let bad = SequenceInput {
            handle: &stale,
            ..extend
        };
        assert!(
            PackedBatch::build_rank(&own, &arena, limits(), &[bad], CollectiveMode::Extend)
                .is_err()
        );
        let bad_ids = [limits().vocab_size()];
        let bad = SequenceInput {
            token_ids: &bad_ids,
            ..extend
        };
        assert!(
            PackedBatch::build_rank(&own, &arena, limits(), &[bad], CollectiveMode::Extend)
                .is_err()
        );
        let decode = input(3, 3, &handle, 127, &[3], RequestPhase::Decode);
        let plan =
            PackedBatch::build_rank(&own, &arena, limits(), &[decode], CollectiveMode::Extend)
                .unwrap();
        assert_eq!(plan.mode(), CollectiveMode::Extend);
        assert_eq!(plan.rows().len(), 1);
        assert_eq!(plan.decode_buckets(), &[0; 8]);
        drop(plan);
        assert_eq!(arena.pool().owned_slots(), before);
        assert_eq!(arena.pool().free_chain(), free);
    }

    /// A text request's rows keep `rope == [position; 3]`, and the position bytes staged from them
    /// (`mrope::step_positions`) are the bytes the runtimes staged from `position` before mRoPE,
    /// for an extend chunk, a decode row and a batch that also holds an image request.
    #[test]
    fn text_rows_keep_their_sequence_position_as_rope_position() {
        use crate::mrope::{step_positions, ImageGrid, MropePositions, IMAGE_END, IMAGE_PAD, IMAGE_START};
        let mut arenas = arenas(64, 1024);
        let mut own = ReqOwnership::new(8).unwrap();
        let text = attach(&mut arenas[0], &mut own, 0, 0, 2);
        let image = attach(&mut arenas[0], &mut own, 8, 8, 2);
        let legacy = |rows: &[TokenRow]| -> Vec<u8> {
            rows.iter().flat_map(|r| i64::from(r.position).to_le_bytes()).collect()
        };
        let ids: Vec<u32> = (0..40).map(|i| 3 + i).collect();
        let mut prompt = vec![7, 7, IMAGE_START];
        prompt.extend(std::iter::repeat_n(IMAGE_PAD, 4 * 5));
        prompt.extend([IMAGE_END, 9, 9]);
        let mrope = MropePositions::prompt(&prompt, &[ImageGrid { rows: 4, cols: 5 }]).unwrap();
        for (text_prefix, text_ids, phase) in [
            (0, &ids[..], RequestPhase::Extend),
            (100, &ids[..1], RequestPhase::Decode),
            (129, &ids[..7], RequestPhase::Extend),
        ] {
            let alone = input(0, 0, &text, text_prefix, text_ids, phase);
            let plan = PackedBatch::build(&own, arenas.each_ref(), limits(), &[alone]).unwrap();
            assert!(plan.rows().iter().all(|r| r.rope == [r.position; 3]));
            assert_eq!(step_positions(plan.rows().iter().map(|r| r.rope)).unwrap(), legacy(plan.rows()));
            // With an image request in the same step the text rows are the same rows.
            let with_image = SequenceInput { rope: RopeInput::Mrope(&mrope), ..input(8, 0, &image, 0, &prompt, RequestPhase::Extend) };
            let mixed = PackedBatch::build(&own, arenas.each_ref(), limits(), &[with_image, alone]).unwrap();
            let text_rows: Vec<_> = mixed.rows().iter().filter(|r| r.request_id == 0).cloned().collect();
            assert_eq!(text_rows, plan.rows());
        }
    }

    /// An image request's rows: the prompt's from the mRoPE positions, a decode row's
    /// `position + delta` on all three axes; KV locations and causal lengths still follow the
    /// sequence position. A chunked prompt's rows equal the unchunked prompt's.
    #[test]
    fn image_rows_take_mrope_positions_and_decode_takes_the_delta() {
        use crate::mrope::{step_positions, ImageGrid, MropePositions, IMAGE_END, IMAGE_PAD, IMAGE_START};
        let mut arenas = arenas(64, 1024);
        let mut own = ReqOwnership::new(8).unwrap();
        let handle = attach(&mut arenas[0], &mut own, 0, 0, 2);
        let mut prompt = vec![7, 7, 7, IMAGE_START];
        prompt.extend(std::iter::repeat_n(IMAGE_PAD, 3 * 6));
        prompt.extend([IMAGE_END, 9, 9, 9, 9]);
        let len = prompt.len() as u32;
        let mrope = MropePositions::prompt(&prompt, &[ImageGrid { rows: 3, cols: 6 }]).unwrap();
        assert_eq!(mrope.delta(), 6 - 18);
        let at = |prefix: u32, ids: &[u32], phase| {
            let one = SequenceInput { rope: RopeInput::Mrope(&mrope), ..input(0, 0, &handle, prefix, ids, phase) };
            PackedBatch::build(&own, arenas.each_ref(), limits(), &[one]).unwrap().rows().to_vec()
        };
        let whole = at(0, &prompt, RequestPhase::Extend);
        for (i, row) in whole.iter().enumerate() {
            assert_eq!(row.position, i as u32);
            assert_eq!(row.causal_len, i as u32 + 1);
            assert_eq!(row.local_token_location, handle.blocks[0] * 128 + i as u32);
            assert_eq!(row.rope, mrope.at(i as u32).unwrap());
        }
        // The first pad (row 0, column 0) and the newline column of the last row.
        assert_eq!(whole[4].rope, [4, 4, 4]);
        assert_eq!(whole[4 + 17].rope, [4, 6, 9]);
        assert_eq!(whole[len as usize - 1].rope, [len - 1 - 12; 3]);
        // Two chunks, the split inside the image.
        let mut chunked = at(0, &prompt[..10], RequestPhase::Extend);
        chunked.extend(at(10, &prompt[10..], RequestPhase::Extend));
        assert_eq!(chunked, whole);
        // Decode: the sequence position for KV, the delta for RoPE.
        let decode = at(len, &[11], RequestPhase::Decode);
        assert_eq!((decode[0].position, decode[0].causal_len), (len, len + 1));
        assert_eq!(decode[0].rope, [len - 12; 3]);
        assert_eq!(step_positions(decode.iter().map(|r| r.rope)).unwrap(), i64::from(len - 12).to_le_bytes());
        // A step with image pads cannot be staged as scalar positions.
        assert!(step_positions(whole.iter().map(|r| r.rope)).is_err());
        assert!(step_positions(whole[..4].iter().chain(&whole[22..]).map(|r| r.rope)).is_ok());
    }

    #[test]
    fn dsa_build_paged_allows_large_logical_key_sum_under_prefix_sharing() {
        let mut arenas = arenas(2048, 262_144);
        let mut own = ReqOwnership::new(8).unwrap();
        let handles: Vec<_> = (0..16_u32)
            .map(|i| attach(&mut arenas[0], &mut own, i * 8, (i as u64) * 8, 128))
            .collect();
        let draft_tokens = [1_u32; 6];
        let inputs: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(i, h)| {
                // 16 requests x 6 rows x 16,384 causal tokens = 1,572,864 logical keys
                // > 4 MiB flat budget, easily handled by paged IndexPool (max_groups = 4096).
                input((i as u32) * 8, 0, h, 16_378, &draft_tokens, RequestPhase::Verify)
            })
            .collect();
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        let tight_budget = 4 << 20;
        assert!(DsaMetadata::build(&batch, 0, tight_budget).is_err());
        let paged = DsaMetadata::build_paged(&batch, 0, tight_budget).unwrap();
        assert!(paged.page_table_64().is_empty());
        assert!(!paged.sequence_pages_64().is_empty());
        assert!(!paged.logits_chunks().is_empty());
        assert_eq!(paged.causal_lengths().len(), 96);
    }
}
