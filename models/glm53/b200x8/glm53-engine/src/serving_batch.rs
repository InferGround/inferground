//! Packed request metadata over the existing DP8 rank arenas.
//!
//! The layout follows SGLang's request-slot and packed token-location contract.
//! `BlockPool` remains the only allocator and `ArenaBridge` remains the only
//! global-request to local-slot translator. This module neither executes a
//! forward nor proves that a prefix has been written to KV. The serving owner
//! must supply committed prefix lengths and retain its asynchronous retire gate.

use std::collections::BTreeSet;
use std::ops::Range;

use crate::config::Glm53Config;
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
/// The context bounds of decode-step kernel parameters (DSA page-table width, paged score and
/// top-k strides, sparse decode `max_kv_len`), the largest the model's context. A decode step
/// uses the smallest that holds its rank's longest context, so its captured graph and the eager
/// step share one shape per bound; the values only set strides and bounds (the kernels read the
/// real lengths on the device), and the sparse decode clamps its window to top-k 2048. Few
/// bounds: every one needs its own graphs, and in a step of eight ranks the slowest decides.
/// Extend steps keep the per-step values.
pub const DECODE_CONTEXTS: [u32; 3] = [32_768, 131_072, 1_048_576];
/// The largest KV pool per rank the row addressing takes, the bound of the cache kernels' own
/// argument checks. A pool may hold more than one request's context
/// (`serve_scheduler::MODEL_CONTEXT`); device memory decides far below this.
pub const MAX_RESIDENT_TOKENS: u32 = 16 * 1_048_576;

/// The decode context bound that holds `longest`; `longest` itself in an extend step.
pub fn decode_context(mode: CollectiveMode, longest: u32) -> u32 {
    if mode != CollectiveMode::Decode {
        return longest;
    }
    DECODE_CONTEXTS.into_iter().find(|&bound| longest <= bound).unwrap_or(longest)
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
        config: &Glm53Config,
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
}
impl RequestPhase {
    /// Rows of this phase a later step may roll back and overwrite.
    pub fn speculative_rows(self, rows: usize) -> u32 {
        match self {
            RequestPhase::Verify => rows.saturating_sub(1) as u32,
            RequestPhase::Draft => 1,
            RequestPhase::Decode | RequestPhase::Extend => 0,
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
    pub position: u32,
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
}
impl SequenceRows {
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
}

impl<'a, D: ArenaDevice> PackedBatch<'a, D> {
    pub fn build(
        ownership: &'a ReqOwnership,
        arenas: [&'a RankArena<D>; RANKS],
        limits: BatchLimits,
        inputs: &[SequenceInput<'_>],
    ) -> Result<Self> {
        Self::build_impl(ownership, ArenaSet::All(arenas), limits, inputs, None)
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
        )
    }
    fn build_impl(
        ownership: &'a ReqOwnership,
        arenas: ArenaSet<'a, D>,
        limits: BatchLimits,
        inputs: &[SequenceInput<'_>],
        group_mode: Option<CollectiveMode>,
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
            if count == 0
                || (matches!(input.phase, RequestPhase::Decode | RequestPhase::Draft) && count != 1)
                || (input.phase == RequestPhase::Verify
                    && !(2..=1 + MAX_MTP_DRAFTS as u32).contains(&count))
            {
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
                    rows.push(TokenRow {
                        request_id: input.request_id,
                        rank: input.rank,
                        slot: input.handle.req_slot,
                        epoch: input.handle.epoch,
                        token_id,
                        position,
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
                });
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
    /// Rows that share one pass over their request's keys in the paged decode score
    /// (`Self::scan_rows`).
    scan_rows: usize,
    /// Row -> request sequence and that sequence's pages (exact selection's view). They
    /// equal `token_to_sequence` and `page_table_64` unless a decode epoch has a verify
    /// request, whose two units share their request's pages.
    sequence_of_row: Vec<i32>,
    sequence_pages_64: Vec<i32>,
    /// Score chunks: their rows, their key windows in gathered-key columns, their logits row
    /// strides and storage bytes.
    logits_chunks: Vec<Range<usize>>,
    logits_keys: Vec<Range<i32>>,
    logits_strides: Vec<u32>,
    logits_storage_bytes: Vec<u64>,
    /// Every row's `[row_start, row_end)` relative to its chunk's key window start: the bounds
    /// the score and selection kernels read.
    window_starts: Vec<i32>,
    window_ends: Vec<i32>,
}

/// Rows the score and selection wrappers take in one call.
const MAX_SCORE_ROWS: usize = 1024;
/// Rows of one request that one pass of the paged score takes (`GLM53_MQA_PAGED_SCAN_ROWS`).
const MAX_SCAN_ROWS: usize = 8;
/// Key window starts are multiples of this, a whole number of the score kernel's KV tiles
/// (128 keys, or 256 in the reference build): rebasing then keeps every tile's keys.
const SCORE_KEY_TILE: i32 = 256;

/// The score kernel's logits row stride for `columns` keys
/// (`glm53_capacity_mqa_logits_stride`). The upstream contiguous core stores whole query/K
/// tiles; a guard K tile covers non-aligned causal starts, and only real rows are published.
fn score_stride(columns: u64) -> u64 {
    if columns == 0 {
        0
    } else {
        columns.div_ceil(128) * 128 + 128
    }
}

impl<'p, 'a, D: ArenaDevice> DsaMetadata<'p, 'a, D> {
    pub fn build(
        batch: &'p PackedBatch<'a, D>,
        rank: u8,
        logits_budget_bytes: u64,
    ) -> Result<Self> {
        Self::build_for(batch, rank, logits_budget_bytes, false)
    }

    /// `paged`: a decode step scores straight from the paged cache. If every request then has the
    /// same number of rows, those rows share one pass over their request's keys, as SGLang's
    /// target verify does, and the score reads the request's pages: `page_table_64` stays empty.
    pub fn build_for(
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
        // A decode step's width is its context bound's; trailing entries stay -1 below.
        let longest = u32::try_from(page_table_stride * 64).map_err(|_| error("DSA page table is too wide"))?;
        page_table_stride = (decode_context(batch.mode(), longest) / 64) as usize;
        let request_rows = sequences.first().map_or(1, |s| s.rows.len());
        let shared = paged
            && batch.mode() == CollectiveMode::Decode
            && request_rows <= MAX_SCAN_ROWS
            && sequences.iter().all(|s| s.rows.len() == request_rows);
        let scan_rows = if shared { request_rows } else { 1 };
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
                let live = arena
                    .pool()
                    .owned(sequence.slot)
                    .ok_or_else(|| error("DSA slot is not live"))?;
                if live.epoch != sequence.epoch {
                    return Err(error("DSA generation changed"));
                }
                let seq_len = batch.rows[last_row].causal_len;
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
        let page_table_64 = if shared {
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
        // Each chunk scores only its own key window: [its lowest row start, rounded down to
        // `SCORE_KEY_TILE`, its highest row end). Later sequences' keys do not widen an earlier
        // chunk's logits rows, so a prompt's rows chunk by the row limit, not by the sum of the
        // rank's keys. Chunks grow one score query block (4 rows) at a time, up to
        // `MAX_SCORE_ROWS`, while the padded rows of the window's stride fit in the budget.
        let rows = row_starts.len();
        let mut logits_chunks = Vec::new();
        let mut logits_keys = Vec::new();
        let mut logits_strides = Vec::new();
        let mut logits_storage_bytes = Vec::new();
        let mut window_starts = Vec::with_capacity(rows);
        let mut window_ends = Vec::with_capacity(rows);
        let mut first = 0;
        while first < rows {
            let (mut end, mut low, mut high, mut stride) = (first, i32::MAX, 0_i32, 0_u64);
            while end < rows {
                let next = (end + 4).min(rows);
                let group_low = row_starts[end..next].iter().copied().min().expect("rows");
                let group_high = row_ends[end..next].iter().copied().max().expect("rows");
                let window_low = low.min(group_low / SCORE_KEY_TILE * SCORE_KEY_TILE);
                let window_high = high.max(group_high);
                let window_stride = score_stride(
                    u64::try_from(window_high - window_low)
                        .map_err(|_| error("DSA negative key window"))?,
                );
                let padded = (next - first).next_multiple_of(4) as u64;
                if next - first > MAX_SCORE_ROWS
                    || padded.saturating_mul(window_stride).saturating_mul(4) > logits_budget_bytes
                {
                    break;
                }
                (end, low, high, stride) = (next, window_low, window_high, window_stride);
            }
            if end == first {
                return Err(error(
                    "DSA logits budget cannot hold one complete padded score tile",
                ));
            }
            for row in first..end {
                window_starts.push(row_starts[row] - low);
                window_ends.push(row_ends[row] - low);
            }
            logits_chunks.push(first..end);
            logits_keys.push(low..high);
            logits_strides
                .push(u32::try_from(stride).map_err(|_| error("DSA logits stride exceeds u32"))?);
            logits_storage_bytes.push((end - first).next_multiple_of(4) as u64 * stride * 4);
            first = end;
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
            scan_rows,
            sequence_of_row,
            sequence_pages_64,
            logits_chunks,
            logits_keys,
            logits_strides,
            logits_storage_bytes,
            window_starts,
            window_ends,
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
    /// Consecutive rows of one request that the paged score takes in one pass: all of a
    /// request's, over its row of `sequence_pages_64`, when `page_table_64` is empty; else 1.
    pub fn scan_rows(&self) -> usize {
        self.scan_rows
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
    pub fn logits_keys(&self) -> &[Range<i32>] {
        &self.logits_keys
    }
    pub fn logits_strides(&self) -> &[u32] {
        &self.logits_strides
    }
    pub fn logits_storage_bytes(&self) -> &[u64] {
        &self.logits_storage_bytes
    }
    pub fn window_starts(&self) -> &[i32] {
        &self.window_starts
    }
    pub fn window_ends(&self) -> &[i32] {
        &self.window_ends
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
        let sequence_index = self.sequence_of_row[query_row] as usize;
        let logical_token = (column - start) as usize;
        let page = self.sequence_pages_64[sequence_index * self.page_table_stride + logical_token / 64];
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
    use glm53_kernels::Fp8Result;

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
        let config = Glm53Config::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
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
        let config = Glm53Config::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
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
        let config = Glm53Config::from_json(&serde_json::to_vec(&value).unwrap()).unwrap();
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
        assert_eq!(dsa.logits_keys(), &[0..13, 0..14]);
        assert_eq!(dsa.logits_strides(), &[256, 256]);
        assert_eq!(dsa.window_starts(), dsa.row_starts());
        assert_eq!(dsa.window_ends(), dsa.row_ends());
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
        let bound = |longest| decode_context(CollectiveMode::Decode, longest);
        assert_eq!([1, 32_768, 32_769, 131_072, 131_073, 1_048_576].map(bound), [32_768, 32_768, 131_072, 131_072, 1_048_576, 1_048_576]);
        assert_eq!(decode_context(CollectiveMode::Extend, 100), 100);
        let mut arenas = arenas(4, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let b = attach(&mut arenas[3], &mut own, 11, 11, 1);
        let inputs = [input(11, 3, &b, 63, &[5], RequestPhase::Decode)];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        assert_eq!(batch.mode(), CollectiveMode::Decode);
        let dsa = DsaMetadata::build(&batch, 3, 8192).unwrap();
        let width = (DECODE_CONTEXTS[0] / 64) as usize;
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

    #[test]
    fn verify_rows_of_a_request_share_one_scan_and_its_page_table() {
        let mut arenas = arenas(4, 384);
        let mut own = ReqOwnership::new(8).unwrap();
        let a = attach(&mut arenas[3], &mut own, 11, 11, 1);
        let b = attach(&mut arenas[3], &mut own, 19, 19, 1);
        let verify = [
            input(11, 3, &a, 62, &[5, 6, 7], RequestPhase::Verify),
            input(19, 3, &b, 40, &[7, 8, 9], RequestPhase::Verify),
        ];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &verify).unwrap();
        let rows = DsaMetadata::build(&batch, 3, 8192).unwrap();
        let shared = DsaMetadata::build_for(&batch, 3, 8192, true).unwrap();
        assert_eq!((rows.scan_rows(), shared.scan_rows()), (1, 3));
        assert_eq!(rows.page_table_64().len(), 6 * rows.page_table_stride());
        assert!(shared.page_table_64().is_empty());
        // The request's table is its longest, last row's; everything else is the same.
        assert_eq!(shared.sequence_pages_64(), rows.sequence_pages_64());
        assert_eq!(shared.causal_lengths(), rows.causal_lengths());
        let width = shared.page_table_stride();
        for (request, last_row) in [(0, 2), (1, 5)] {
            let lengths = &shared.causal_lengths()[last_row - 2..=last_row];
            assert!(lengths.windows(2).all(|l| l[0] < l[1]), "{lengths:?}");
            assert_eq!(
                &shared.sequence_pages_64()[request * width..(request + 1) * width],
                &rows.page_table_64()[last_row * width..(last_row + 1) * width]
            );
        }
        // One row a request: its scan and its row of the one table.
        let single = [input(11, 3, &a, 62, &[5], RequestPhase::Decode), input(19, 3, &b, 40, &[7], RequestPhase::Decode)];
        let decode = PackedBatch::build(&own, arenas.each_ref(), limits(), &single).unwrap();
        let dsa = DsaMetadata::build_for(&decode, 3, 8192, true).unwrap();
        assert_eq!((dsa.scan_rows(), dsa.page_table_64().len(), dsa.sequence_pages_64().len()), (1, 0, 2 * dsa.page_table_stride()));
        // Requests with different numbers of rows keep a scan a row.
        let mixed = [input(11, 3, &a, 62, &[5, 6], RequestPhase::Verify), input(19, 3, &b, 40, &[7], RequestPhase::Decode)];
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &mixed).unwrap();
        let dsa = DsaMetadata::build_for(&batch, 3, 8192, true).unwrap();
        assert_eq!((dsa.scan_rows(), dsa.page_table_64().len()), (1, 3 * dsa.page_table_stride()));
    }

    #[test]
    fn page_tables_of_a_very_long_request_beside_many_short_ones_fit_the_stage() {
        // 32 requests of four verify rows on one rank, one of them with 900,000 tokens of context.
        let mut arenas = arenas(8192, 1_048_576);
        let mut own = ReqOwnership::new(8).unwrap();
        let handles: Vec<_> = (0..32)
            .map(|i| attach(&mut arenas[0], &mut own, i * 8, u64::from(i * 8), if i == 0 { 7040 } else { 32 }))
            .collect();
        let inputs: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(i, handle)| {
                let prefix = if i == 0 { 900_000 } else { 4_000 };
                input(i as u32 * 8, 0, handle, prefix, &[5, 6, 7, 8], RequestPhase::Verify)
            })
            .collect();
        let limits = BatchLimits { active_per_rank: 32, ..limits() };
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits, &inputs).unwrap();
        assert_eq!(batch.mode(), CollectiveMode::Decode);
        let dsa = DsaMetadata::build(&batch, 0, 512 << 20).unwrap();
        let tables = (dsa.page_table_64().len() + dsa.sequence_pages_64().len()) * 4;
        assert!(tables + batch.rows().len() * 40 < crate::serving_dsa::STAGE_BYTES, "{tables} bytes of page tables");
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
        // Each chunk's window ends at its own last row (37 chunks over the whole history).
        assert_eq!(dsa.logits_chunks().len(), 33);
        assert_eq!(dsa.logits_chunks().first(), Some(&(0..32)));
        assert_eq!(dsa.logits_keys().first(), Some(&(0..1_047_584)));
        assert_eq!(dsa.logits_strides().first(), Some(&1_047_808));
        assert_eq!(dsa.logits_chunks().last(), Some(&(1008..1024)));
        assert_eq!(dsa.logits_keys().last(), Some(&(0..1_048_576)));
        assert_eq!(dsa.logits_strides().last(), Some(&1_048_704));
        for (chunk, &stride) in dsa.logits_chunks().iter().zip(dsa.logits_strides()) {
            assert!((chunk.len().next_multiple_of(4) as u64) * u64::from(stride) * 4 <= budget);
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
    fn dsa_score_chunks_read_only_their_own_key_windows() {
        // One rank: a 3,000-token history with 1,000 new rows, then three one-row sequences
        // over 10,000-token histories. Over all 34,000 keys a logits row is 34,176 columns and
        // 64 MiB holds 488 such rows (3 chunks); the prompt's own window takes all 1,000 rows.
        let mut arenas = arenas(1024, 16_384);
        let mut own = ReqOwnership::new(8).unwrap();
        let prompt = attach(&mut arenas[0], &mut own, 0, 0, 32);
        let decodes: Vec<_> = (1..4)
            .map(|req| attach(&mut arenas[0], &mut own, req * 8, u64::from(req * 8), 79))
            .collect();
        let tokens = vec![3; 1000];
        let mut inputs = vec![input(0, 0, &prompt, 3000, &tokens, RequestPhase::Extend)];
        for (i, h) in decodes.iter().enumerate() {
            inputs.push(input(
                (i as u32 + 1) * 8,
                0,
                h,
                9999,
                &[5],
                RequestPhase::Extend,
            ));
        }
        let batch = PackedBatch::build(&own, arenas.each_ref(), limits(), &inputs).unwrap();
        let budget = 64_u64 << 20;
        let dsa = DsaMetadata::build(&batch, 0, budget).unwrap();
        assert_eq!(dsa.cu_key().last(), Some(&34_000));
        assert_eq!(dsa.logits_chunks(), &[0..1000, 1000..1003]);
        assert_eq!(dsa.logits_keys(), &[0..4000, 3840..34_000]);
        assert_eq!(dsa.logits_strides(), &[4224, 30_336]);
        let mut next = 0;
        for (i, chunk) in dsa.logits_chunks().iter().enumerate() {
            assert_eq!(chunk.start, next);
            assert!(chunk.start % 4 == 0 && chunk.len() <= MAX_SCORE_ROWS);
            next = chunk.end;
            let keys = &dsa.logits_keys()[i];
            assert_eq!(keys.start % SCORE_KEY_TILE, 0);
            assert_eq!(
                u64::from(dsa.logits_strides()[i]),
                score_stride((keys.end - keys.start) as u64)
            );
            assert!(dsa.logits_storage_bytes()[i] <= budget);
            for row in chunk.clone() {
                assert_eq!(dsa.window_starts()[row], dsa.row_starts()[row] - keys.start);
                assert_eq!(dsa.window_ends()[row], dsa.row_ends()[row] - keys.start);
                assert!(dsa.window_starts()[row] >= 0 && dsa.row_ends()[row] <= keys.end);
            }
        }
        assert_eq!(next, 1003);
        // A budget of exactly one padded 4-row tile of the widest window still works.
        let tight = 4 * 30_336 * 4;
        let dsa = DsaMetadata::build(&batch, 0, tight).unwrap();
        assert_eq!(dsa.logits_chunks().last(), Some(&(1000..1003)));
        assert!(dsa.logits_storage_bytes().iter().all(|&b| b <= tight));
        assert!(DsaMetadata::build(&batch, 0, tight - 1).is_err());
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
}
