//! Typed Pro slot execution using a single layer loop and shared EP.

use super::{
    packed_slots::{
        packed_attend, page_plan, validate_packed_commit, AttendedRows, PackedEpoch, PAGED_EAGER_ATTENTION,
    },
    *,
};
use super::decode_timing::{DecodePhase, DecodeTiming};
use super::super::{
    pro_crash_diag as crash,
    pro_f32_ops::{big_packed_ffn_aggregate_admitted, long_packed_ffn_aggregate_admitted, packed_ffn_aggregate_admitted, packed_ffn_rows},
    pro_padding_dump as dump,
    pro_parity_trace as trace,
};
use crate::pro_overlap::DecodeFuture;
use crate::pro_paged_kv::{CachePool, CompressionResumeRow, PagedKv};
use crate::pro_schedule::{
    Phase, RankBatch, RankCompletion, RankLocalMode, RankLocalStepPlan, RequestId, SequenceCompletion, SlotId, StepId, StepPlan, DP_OWNERS,
    packed_prefill_span_supported, BIG_VARLEN_PREFILL_ROWS, FULL_PREFILL_PROMPT, LONG_VARLEN_PREFILL_ROWS, MAX_PACKED_BF16_PREFILL_ROWS, MAX_SLOTS_PER_OWNER,
    WIDE_PACKED_BF16_PREFILL_ROWS,
};

use std::ops::Range;

#[path = "pro_model_verify_live.rs"]
mod verify_live;

const HC_COLS: usize = 28672;
const HC_ROW_BYTES: usize = HC_COLS * 2;

/// H6: `IG_PRO_SLOT_STEP_POOL=1` opens the device block cache's step scope for every eager
/// slot step, not only the M8192 full prefill (read once per process).
fn slot_step_pool() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_SLOT_STEP_POOL").as_deref() == Ok("1"))
}

/// The token rows of each span in the owner's flat token array: non-empty, in order,
/// without overlap and inside the array (the varlen prefill embeds the array once and splits it).
fn span_token_rows(tokens: usize, spans: &[crate::pro_schedule::SequenceSpan]) -> Result<Vec<Range<usize>>> {
    let mut next = 0;
    spans.iter().map(|span| {
        let range = span.tokens.clone();
        if range.is_empty() || range.start < next || range.end > tokens {
            return Err("Pro varlen embedding spans overlap, are empty or leave the token array".into());
        }
        next = range.end;
        Ok(range)
    }).collect()
}

/// Compute the exact packed byte ranges once for this rank-local phase.
fn packed_residual_copy_ranges(
    rows: usize,
    spans: impl IntoIterator<Item = Range<usize>>,
) -> Result<(usize, Vec<Range<usize>>)> {
    let total_bytes = rows
        .checked_mul(HC_ROW_BYTES)
        .ok_or("Pro packed FFN residual extent overflow")?;
    let mut next_row = 0;
    let mut byte_ranges = Vec::new();
    for span in spans {
        if span.start != next_row || span.end <= span.start || span.end > rows {
            return Err("Pro packed FFN residual spans must partition the local rows".into());
        }
        // The bounded row endpoints also fit the checked total byte extent.
        byte_ranges.push(span.start * HC_ROW_BYTES..span.end * HC_ROW_BYTES);
        next_row = span.end;
    }
    if next_row != rows {
        return Err("Pro packed FFN residual spans do not cover the local rows".into());
    }
    Ok((total_bytes, byte_ranges))
}

/// The packed FFN takes at most 128 rows or exactly 1024, so a variable
/// prefill aggregate of 129..=1023 rows (several chunks) runs as 1024 rows: these are
/// its tokens, the tail rows token 0 (zero residual rows that route nothing). Varlen
/// 2048: an aggregate of 1025..=2047 rows runs as 2048 rows the same way.
fn packed_ffn_tokens(tokens: &[i32], buckets: bool) -> std::borrow::Cow<'_, [i32]> {
    let rows = packed_ffn_rows(tokens.len(), buckets);
    if rows == tokens.len() {
        std::borrow::Cow::Borrowed(tokens)
    } else {
        let mut padded = tokens.to_vec();
        padded.resize(rows, 0);
        std::borrow::Cow::Owned(padded)
    }
}

/// V8 phase 1 (V5b, `[scheduler] variable_packed_prepare`,
/// `IG_PRO_VARIABLE_PACKED_PREPARE=1`): one rank's variable prefill spans run the dense
/// attention operators once over their packed aggregate, and the packed FFN takes the
/// 256 / 512 buckets. Unset: unchanged.
pub(super) fn variable_packed_prepare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_VARIABLE_PACKED_PREPARE").as_deref() == Ok("1"))
        && !V8_STEP_OFF.load(std::sync::atomic::Ordering::Relaxed)
}

/// `IG_PRO_V8_DIAG_TOGGLE` names a file each worker
/// reads at the start of every step; "off" turns `variable_packed_prepare` off for that
/// whole step, anything else (or no file) leaves the configured switch. Unset: no read.
pub(super) const V8_DIAG_ENV: &str = "IG_PRO_V8_DIAG_TOGGLE";
static V8_STEP_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn refresh_v8_diag_toggle() {
    static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    if let Some(path) = PATH.get_or_init(|| std::env::var_os(V8_DIAG_ENV).map(std::path::PathBuf::from)) {
        let off = std::fs::read_to_string(path).is_ok_and(|text| text.trim() == "off");
        V8_STEP_OFF.store(off, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The packed FFN rows that route nothing: each padded tail's padding rows (V6) and
/// the rows past the aggregate up to `ffn_rows` (V5).
fn packed_ffn_padding_rows(sequences: &[crate::pro_schedule::SequenceSpan], ffn_rows: usize) -> Vec<Range<usize>> {
    let rows = sequences.last().map_or(0, |span| span.tokens.end);
    sequences.iter()
        .filter(|span| span.positions.len() < span.tokens.len())
        .map(|span| span.tokens.start + span.positions.len()..span.tokens.end)
        .chain((ffn_rows > rows).then_some(rows..ffn_rows))
        .collect()
}

fn check_packed_residual_buffer(
    owner: &ProOperatorOwner,
    activation: &ProBf16Activation,
    bytes: usize,
) -> Result<()> {
    if activation.rows != bytes / HC_ROW_BYTES
        || activation.cols != HC_COLS
        || activation.buffer().bytes() != bytes
        || activation.buffer().device() != owner.device
        || activation.buffer().is_pinned()
    {
        return Err("Pro packed FFN residual does not match its local span or device".into());
    }
    Ok(())
}
#[derive(Clone, Copy, Default)]
struct SlotCursor {
    generation: u64,
    request: Option<RequestId>,
    position: usize,
}

impl SlotCursor {
    fn check(
        &self,
        request: RequestId,
        slot: SlotId,
        position: usize,
        phase: Phase,
    ) -> Result<bool> {
        self.check_with_prefix(request, slot, position, phase, 0)
    }

    /// Form B: a fresh slot's first prefill starts at the prefix its request
    /// adopted from the prefix-cache tree (0 without one).
    fn check_with_prefix(
        &self,
        request: RequestId,
        slot: SlotId,
        position: usize,
        phase: Phase,
        adopted: usize,
    ) -> Result<bool> {
        if let Some(active) = self.request {
            if active == request && self.generation == slot.generation && self.position == position
            {
                return Ok(false);
            }
        } else if phase == Phase::Prefill && (position == 0 || position == adopted) && slot.generation > self.generation {
            return Ok(true);
        }
        Err("Pro slot request, generation or position differs".into())
    }
}

/// Every `(request, slot)` to retire names, once, the generation this owner's cursor for
/// that slot runs: a step of that request at that generation ran here.
fn check_retirement(slots: &[SlotCursor], owner: usize, retiring: &[(RequestId, SlotId)]) -> Result<()> {
    let mut indices = [false; MAX_PLANNER_SLOTS_PER_OWNER];
    for (request, slot) in retiring {
        let cursor = slots
            .get(slot.index)
            .ok_or("Pro slot retirement index invalid")?;
        if slot.owner != owner
            || indices[slot.index]
            || cursor.generation != slot.generation
            || cursor.request != Some(*request)
        {
            return Err("Pro slot retirement identity differs".into());
        }
        indices[slot.index] = true;
    }
    Ok(())
}

/// Prefix cache: release this owner's matches of `requests`, each cancelled before a step of
/// it ran here (see [`PackedEpoch::release_unstarted`]): of this epoch, and named by no slot
/// cursor.
fn release_unstarted(
    slots: &[SlotCursor], packed: Option<&mut PackedEpoch>, epoch: u64, requests: &[RequestId],
) -> Result<()> {
    if requests.iter().any(|request| request.epoch != epoch || slots.iter().any(|cursor| cursor.request == Some(*request))) {
        return Err("Pro prefix release names a request that ran here".into());
    }
    if let Some(packed) = packed {
        for request in requests {
            packed.release_unstarted(*request)?;
        }
    }
    Ok(())
}

struct PreparedStep {
    plan: Arc<RankLocalStepPlan>,
    sizes: [usize; DP_OWNERS],
    rank_local: bool,
    head_rows: Option<tp_head::HeadRows>,
    /// Form B: the prefixes this step's fresh slots adopted, with each slot's generation
    /// before, so a discard gives them back ([`ProModel::discard_prepared_slot_step`]).
    adopted: Vec<(RequestId, SlotId, crate::pro_paged_kv::AdoptedPrefix, u64)>,
}

pub(super) struct SlotEpoch {
    slots: Vec<SlotCursor>,
    last_step: u64,
    prepared: Option<PreparedStep>,
    pub(super) sample_pairs: DeviceBuf,
    pub(super) packed: Option<PackedEpoch>,
    graph_owns_compression: bool,
}

/// A resident FULL witness exchanges each step with the eight-rank coordinator.
pub enum B32WitnessEvent<'a> {
    Armed(StepId),
    Completed(&'a RankCompletion),
    CompletedWithOverlap { completion: &'a RankCompletion, wait: &'a super::b32_graph::B32OverlapWait },
    Committed(StepId),
    CommittedWithFuture { producer: StepId, next: &'a RankLocalStepPlan },
    Prepared(StepId),
    PreparedWithFuture { step: StepId, future: &'a DecodeFuture, fits: bool },
    /// R2 D-3e: report this completion now and answer `Pending`; the commit
    /// is read later by `AwaitCommit` (the MTP verify early commit).
    Drained(&'a RankCompletion),
    /// R2 D-3e: read the commit of the drained step without reporting.
    AwaitCommit(StepId),
    /// R2 D-5 O-5b: read the coordinator's receipt of the verify step this
    /// rank continued into on its own; `batch` is this rank's part of it.
    AwaitReceipt { step: StepId, batch: &'a RankBatch },
    /// R2 E-4 F5a: this rank retired finished spans of the committed step
    /// inside the live verify episode; report it and read the next command.
    Retired(StepId),
}

pub enum B32WitnessCommand {
    Commit(Box<[RankCompletion; DP_OWNERS]>),
    Prepare(Arc<RankLocalStepPlan>),
    PrepareOverlap(Arc<RankLocalStepPlan>, Box<DecodeFuture>),
    Launch(StepId),
    LaunchWithFuture(StepId, Box<DecodeFuture>),
    CollectFuture(StepId),
    PrepareFutureContinuation(StepId, Box<DecodeFuture>),
    ContinueFuture(StepId, Box<DecodeFuture>),
    Finish,
    FinishWithEagerHandoff,
    /// The answer to `Drained`: nothing was read yet.
    Pending,
    /// R2 D-3e: commit this rank's own drained completion; the coordinator
    /// sent only the step receipt (MTP verify episodes).
    CommitOwn,
    /// R2 D-5 O-5b: launch the prepared step; after its commit this rank
    /// continues into the next verify step without a plan. step 2b: the
    /// (owner, slot) pairs that continuation vacates (finishing requests).
    LaunchContinuing(StepId, Vec<(usize, SlotId)>),
    /// R2 D-5 O-5b: the coordinator's plan matches the continued step;
    /// `continue_next` lets this rank continue once more. step 2b / 2a:
    /// `vacate`, the (owner, slot) pairs that next continuation leaves out;
    /// `retire`, this rank's finished spans to retire now (they were vacated).
    /// D3: `masks`, the continued step's token masks for this rank, one entry per entry
    /// of its batch's `sampling` (empty without a grammar span).
    Receipt {
        continue_next: bool,
        vacate: Vec<(usize, SlotId)>,
        retire: Vec<(RequestId, SlotId)>,
        masks: Vec<Option<String>>,
    },
    /// R2 E-4 F5a: retire these finished spans of the committed step and
    /// keep the live verify episode (`R2_PRO_EPISODE_RETIRE=1`).
    Retire(Vec<(RequestId, SlotId)>),
}

/// R2 E-4 F5a (`R2_PRO_EPISODE_RETIRE=1`): a request finishing inside a live
/// MTP verify episode retires there; only admissions and the replay limit end
/// the episode.
pub fn episode_retire_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("R2_PRO_EPISODE_RETIRE").as_deref() == Ok("1"))
}

const MIXED_WITNESS_REPLAYS: usize = 5;
const MIXED_WITNESS_END: usize = FULL_PREFILL_PROMPT + MIXED_WITNESS_REPLAYS;

struct B32EagerHandoff {
    step: StepId,
    rows: Vec<[Vec<CompressionResumeRow>; 2]>,
    c4_index: Vec<Option<DeviceBuf>>,
}

impl B32EagerHandoff {
    fn committed_rows(
        pages: &PagedKv, step: StepId, required_end: Option<usize>,
    ) -> Result<Vec<[Vec<CompressionResumeRow>; 2]>> {
        pages.b32_decode_rows(step)?.map(|(span, map)| {
            if required_end.is_some_and(|end| span.positions.end != end) {
                return Err("Pro B32 eager handoff cursor differs".into());
            }
            let collect = |pool| -> Result<Vec<_>> {
                Ok(map.b32_compression_commit_rows(pool)?.collect::<std::result::Result<_, _>>()?)
            };
            Ok([collect(CachePool::C4)?, collect(CachePool::C128)?])
        }).collect()
    }

    fn restore(self, model: &mut ProModel) -> Result<()> {
        let backend = model.packed_backend.as_mut().ok_or("Pro B32 handoff needs its packed cache")?;
        if !backend.graph_raw_state || self.rows.len() != MAX_PLANNER_SLOTS_PER_OWNER
            || self.c4_index.len() != model.blocks.len() || backend.layers.len() != model.blocks.len()
        {
            return Err("Pro B32 eager handoff geometry differs".into());
        }
        for ((block, layer), (ratio, pooled)) in model.blocks.iter_mut().zip(&mut backend.layers)
            .zip(model.source.config.compress_ratios.iter().copied().zip(self.c4_index))
        {
            let window = match (ratio, &pooled) {
                (4, Some(_)) => 0,
                (128, None) => 1,
                _ => return Err("Pro B32 eager handoff layer role differs".into()),
            };
            for (slot, rows) in self.rows.iter().enumerate() {
                let attention = block.wide_packed_slot_mut(slot)?;
                attention.restore_b32_eager_compressors(
                    layer, FULL_PREFILL_PROMPT, MIXED_WITNESS_END, &rows[window],
                )?;
                if let Some(pooled) = &pooled {
                    // R2 E-5: paged-scored layers keep no BF16 shadow.
                    if crate::real::pro_block_attention::c4_no_shadow() && layer.has_c4_score() {
                        attention.mark_index_shadow_stale();
                    } else {
                        attention.append_b32_index_shadow(FULL_PREFILL_PROMPT / 4, pooled, slot)?;
                    }
                }
            }
            layer.publish_b32_eager_step(self.step)?;
        }
        backend.graph_raw_state = false;
        Ok(())
    }
}

// The live worker admits fixed full prompts at context 9472. One graph can
// cover the entire decode suffix without recapturing for a journal limit.
pub const B32_LIVE_MAX_REPLAYS: usize = 9472 - FULL_PREFILL_PROMPT;
const LIVE_C4_WINDOWS: usize = B32_LIVE_MAX_REPLAYS / 4;

#[derive(Clone)]
struct B32LiveSlot {
    request: RequestId,
    slot: SlotId,
    first: usize,
    cursor: usize,
}

/// R2 E-4 F1 (`IG_PRO_JOURNAL_RESIDENT=1`): keep the journal buffers between
/// graph episodes. Every handoff reads only rows its own episode wrote, so the
/// buffers need no clearing.
fn journal_resident() -> bool {
    static RESIDENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RESIDENT.get_or_init(|| std::env::var("IG_PRO_JOURNAL_RESIDENT").as_deref() == Ok("1"))
}

/// R2 E-4 F3 (`IG_PRO_BATCHED_RESTORE=1`): restore every eager compressor of
/// a live handoff with one segment copy and one drain.
fn batched_restore() -> bool {
    static BATCHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *BATCHED.get_or_init(|| std::env::var("IG_PRO_BATCHED_RESTORE").as_deref() == Ok("1"))
}

/// The journal's device history (per C4 layer) and its two pinned tables.
pub(super) struct B32JournalBuffers {
    index: Vec<Option<DeviceBuf>>,
    tables: [DeviceBuf; 2],
}

struct B32LiveJournal {
    slots: Vec<B32LiveSlot>,
    index: Vec<Option<DeviceBuf>>,
    /// Two mapped pinned descriptor tables for queued overlap journal copies.
    /// A table is rewritten only two queued appends later, by which time the
    /// host has waited for a readback queued after its copy.
    tables: [DeviceBuf; 2],
    next_table: usize,
    queued: bool,
}

impl B32LiveJournal {
    /// `reuse`: the buffers a previous episode kept (`IG_PRO_JOURNAL_RESIDENT=1`).
    fn new(model: &ProModel, plan: &RankLocalStepPlan, owner: usize, reuse: Option<B32JournalBuffers>) -> Result<Self> {
        let slots = plan.ranks[owner].sequences.iter().map(|span| B32LiveSlot {
            request: span.request,
            slot: span.slot,
            first: span.positions.start,
            cursor: span.positions.start,
        }).collect();
        let bytes = MAX_PLANNER_SLOTS_PER_OWNER * LIVE_C4_WINDOWS * 128 * size_of::<f32>();
        let roles = super::b32_graph::full_b32_layer_roles(&model.source.config.compress_ratios)?;
        let c4 = |ratio| ratio == crate::pro_flashmla_v4::Compression::C4;
        let layers = roles.iter().filter(|&&ratio| c4(ratio)).count().max(1);
        // R2 D-4a-4: an MTP verify step appends up to one row per verify lane and slot.
        let table_bytes = layers * crate::pro_schedule::MTP_VERIFY_LANES * MAX_PLANNER_SLOTS_PER_OWNER
            * size_of::<ig_kernels::CopySeg>();
        if let Some(kept) = reuse.filter(|kept| kept.index.len() == roles.len()
            && kept.index.iter().zip(&roles).all(|(buffer, &ratio)| match buffer {
                Some(buffer) => c4(ratio) && buffer.bytes() == bytes,
                None => !c4(ratio),
            })
            && kept.tables.iter().all(|table| table.bytes() == table_bytes && table.is_pinned()))
        {
            return Ok(Self { slots, index: kept.index, tables: kept.tables, next_table: 0, queued: false });
        }
        let index = roles.into_iter().map(|ratio| c4(ratio).then(|| allocate(&model.owner, bytes)).transpose())
            .collect::<Result<Vec<_>>>()?;
        let tables = [DeviceBuf::alloc_pinned(table_bytes)?, DeviceBuf::alloc_pinned(table_bytes)?];
        Ok(Self { slots, index, tables, next_table: 0, queued: false })
    }

    /// Queue this producer's journal rows behind its successor (overlap path).
    fn append_queued(&mut self, graph: &mut super::b32_graph::B32Graph<'_>, step: StepId,
                     lane_rows: &[(usize, usize)]) -> Result<()> {
        let table = &mut self.tables[self.next_table];
        if unsafe { graph.append_c4_journal_queued(step, &mut self.index, lane_rows, table)? } {
            self.next_table ^= 1;
            self.queued = true;
            Ok(())
        } else {
            self.drain(graph)?;
            graph.append_c4_journal(step, &mut self.index, lane_rows)
        }
    }

    /// Make queued journal copies complete before a drained append, a handoff
    /// or a drop reads the history.
    fn drain(&mut self, graph: &super::b32_graph::B32Graph<'_>) -> Result<()> {
        if self.queued {
            graph.drain_origin()?;
            self.queued = false;
        }
        Ok(())
    }

    fn stage(&mut self, completion: &RankCompletion) -> Result<Vec<(usize, usize)>> {
        stage_b32_live_index_rows(&mut self.slots, &completion.sequences)
    }

    /// `split` (profiling, `IG_PRO_EPISODE_TIMING=1`): host wall ms of the
    /// [compressor restore, index shadow rebuild, publish + history free]
    /// parts; each shadow rebuild is drained so its device time stays in it.
    fn restore(self, model: &mut ProModel, step: StepId, rows: Vec<[Vec<CompressionResumeRow>; 2]>,
               mut split: Option<&mut [f64; 3]>) -> Result<()> {
        let mut clock = split.is_some().then(std::time::Instant::now);
        let mut lap = |split: &mut Option<&mut [f64; 3]>, part: usize| {
            if let (Some(split), Some(clock)) = (split.as_deref_mut(), clock.as_mut()) {
                let now = std::time::Instant::now();
                split[part] += (now - *clock).as_secs_f64() * 1e3;
                *clock = now;
            }
        };
        let backend = model.packed_backend.as_mut().ok_or("Pro B32 live handoff needs packed caches")?;
        if !backend.graph_raw_state || !backend.graph_raw_tracking
            || self.slots.len() != rows.len()
            || model.blocks.len() != backend.layers.len() || model.blocks.len() != self.index.len()
        {
            return Err("Pro B32 live handoff geometry differs".into());
        }
        let pool_of = |ratio: u32, history: &Option<DeviceBuf>| match (ratio, history) {
            (4, Some(_)) => Ok(0),
            (128, None) => Ok(1),
            _ => Err("Pro B32 live handoff layer role differs"),
        };
        let batched = batched_restore();
        if batched {
            // R2 E-4 F3: every layer's and slot's compressor restore as one
            // segment copy and one drain (same bytes and APE adds as per call).
            let mut segments = Vec::new();
            let mut plans = Vec::with_capacity(model.blocks.len() * self.slots.len());
            for ((block, layer), (ratio, history)) in model.blocks.iter_mut().zip(&backend.layers)
                .zip(model.source.config.compress_ratios.iter().copied().zip(&self.index))
            {
                let pool = pool_of(ratio, history)?;
                for (row, slot) in rows.iter().zip(&self.slots) {
                    plans.push(block.wide_packed_slot_mut(slot.slot.index)?
                        .plan_b32_eager_restore(layer, slot.first, slot.cursor, &row[pool], &mut segments)?);
                }
            }
            ig_kernels::copy_segments_now(&segments)?;
            let mut plans = plans.into_iter();
            let applied = (|| -> Result<()> {
                for block in model.blocks.iter_mut() {
                    for slot in &self.slots {
                        let plan = plans.next().ok_or("Pro B32 live handoff lost a restore plan")?;
                        block.wide_packed_slot_mut(slot.slot.index)?.finish_b32_eager_restore(plan, slot.first, slot.cursor)?;
                    }
                }
                Ok(())
            })();
            if let Err(error) = ig_kernels::sync_per_thread() {
                eprintln!("Pro B32 batched raw handoff could not drain: {error}");
                std::process::abort();
            }
            applied?;
            lap(&mut split, 0);
        }
        for ((block, layer), (ratio, history)) in model.blocks.iter_mut().zip(&mut backend.layers)
            .zip(model.source.config.compress_ratios.iter().copied().zip(&self.index))
        {
            let pool = match (ratio, history) {
                (4, Some(_)) => 0,
                (128, None) => 1,
                _ => return Err("Pro B32 live handoff layer role differs".into()),
            };
            for (row, slot) in rows.iter().zip(&self.slots) {
                let attention = block.wide_packed_slot_mut(slot.slot.index)?;
                if !batched {
                    attention.restore_b32_eager_compressors(layer, slot.first, slot.cursor, &row[pool])?;
                    lap(&mut split, 0);
                }
                // R2 E-5: paged-scored layers keep no BF16 shadow, so the
                // episode kept no journal rows for them either.
                if history.is_some() && crate::real::pro_block_attention::c4_no_shadow() {
                    if !layer.has_c4_score() {
                        return Err("Pro B32 live handoff needs the C4 journal (IG_PRO_C4_NO_SHADOW=1 without score assets)".into());
                    }
                    attention.mark_index_shadow_stale();
                } else if let Some(pooled) = history {
                    let first = slot.first / 4;
                    let count = slot.cursor / 4 - first;
                    for offset in (0..count).step_by(128) {
                        attention.append_b32_index_shadow_rows(
                            first + offset,
                            pooled,
                            slot.slot.index * LIVE_C4_WINDOWS + offset,
                            (count - offset).min(128),
                        )?;
                    }
                    if split.is_some() {
                        ig_kernels::sync_per_thread()?;
                    }
                    lap(&mut split, 1);
                }
            }
            layer.publish_b32_eager_step(step)?;
            lap(&mut split, 2);
        }
        backend.graph_raw_state = false;
        if journal_resident() {
            model.b32_journal_buffers = Some(B32JournalBuffers { index: self.index, tables: self.tables });
        }
        Ok(())
    }
}

fn stage_b32_live_index_rows(
    slots: &mut [B32LiveSlot], completion: &[SequenceCompletion],
) -> Result<Vec<(usize, usize)>> {
    if slots.len() != completion.len() {
        return Err("Pro B32 live journal cohort differs".into());
    }
    if slots.iter().zip(completion).any(|(slot, done)| {
        done.request != slot.request || done.slot != slot.slot
            || done.positions != (slot.cursor..slot.cursor + 1)
            || done.positions.end - slot.first > B32_LIVE_MAX_REPLAYS
    }) {
        return Err("Pro B32 live journal request, generation or cursor differs".into());
    }
    let mut index_rows = Vec::new();
    for (lane, (slot, done)) in slots.iter_mut().zip(completion).enumerate() {
        slot.cursor = done.positions.end;
        if slot.cursor.is_multiple_of(4) {
            let index = slot.cursor / 4 - slot.first / 4 - 1;
            index_rows.push((lane, slot.slot.index * LIVE_C4_WINDOWS + index));
        }
    }
    Ok(index_rows)
}

impl SlotEpoch {
    pub(super) fn packed_in_flight(&self) -> bool {
        self.packed.as_ref().is_some_and(|packed| {
            self.prepared.is_some() || packed.pending.is_some()
        })
    }

    fn packed_waiting_for_commit(&self) -> bool {
        self.packed.as_ref().is_some_and(|packed| packed.pending.is_some())
    }
}

fn graph_slot_completion(
    plan: &RankLocalStepPlan,
    owner: usize,
    samples: [Option<i32>; MAX_PLANNER_SLOTS_PER_OWNER],
) -> Result<RankCompletion> {
    let batch = &plan.ranks[owner].sequences;
    if batch.len() > samples.len() || samples[batch.len()..].iter().any(Option::is_some) {
        return Err("Pro B32 graph published a padded lane".into());
    }
    let sequences = batch.iter().zip(samples)
        .map(|(span, token)| {
            Ok(SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                request: span.request,
                slot: span.slot,
                positions: span.positions.clone(),
                sampled_token: Some(token.ok_or("Pro B32 graph sample was absent")?),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(RankCompletion { step: plan.id, owner, sequences })
}

fn advance_graph_slot_cursors(slots: &mut [SlotCursor], completion: &RankCompletion) {
    for sequence in &completion.sequences {
        slots[sequence.slot.index] = SlotCursor {
            generation: sequence.slot.generation,
            request: Some(sequence.request),
            position: sequence.positions.end,
        };
    }
}

fn prepare_graph_replay(
    slots: &[SlotCursor],
    pages: &mut crate::pro_paged_kv::PagedKv,
    cache: Option<&mut crate::pro_prefix_cache::ProPrefixCache>,
    committed: &RankLocalStepPlan,
    done: &[RankCompletion; DP_OWNERS],
    next: &RankLocalStepPlan,
    owner: usize,
    context: usize,
) -> Result<()> {
    let eligible = if pages.b32_padding_swa_page().is_some() {
        next.decode_graph_bucket(context).is_some()
            && next.decode_graph_bucket(context) == committed.decode_graph_bucket(context)
    } else {
        next.full_decode_b32(context)
    };
    if !eligible
        || next.id.epoch != committed.id.epoch
        || next.id.ordinal <= committed.id.ordinal
        || next.ranks.iter().zip(done).any(|(batch, completed)| {
            batch.sequences.len() != completed.sequences.len()
                || batch.sequences.iter().zip(&batch.tokens).zip(&completed.sequences).any(
                |((span, &token), prev)| {
                    span.request != prev.request || span.slot != prev.slot
                        || span.positions.start != prev.positions.end || Some(token) != prev.sampled_token
                },
            )
        })
    {
        return Err("Pro resident FULL requires the same requests, contiguous positions and committed tokens at every rank".into());
    }
    rank_local_sizes(next, committed.id.epoch, context, MAX_PLANNER_SLOTS_PER_OWNER,
        MAX_PLANNER_SLOTS_PER_OWNER, FULL_PREFILL_PROMPT)?;
    for span in &next.ranks[owner].sequences {
        if slots[span.slot.index].check(span.request, span.slot, span.positions.start, Phase::Decode)? {
            return Err("Pro resident FULL cannot open a fresh slot".into());
        }
    }
    super::packed_slots::prepare_continuation(pages, cache, next)
}

fn slot_step_sizes(
    plan: &StepPlan,
    epoch: u64,
    context: usize,
    slot_limit: usize,
) -> Result<[usize; DP_OWNERS]> {
    if !matches!(slot_limit, MAX_SLOTS_PER_OWNER | PRO_PACKED_MASKED_SLOTS_PER_OWNER | MAX_PLANNER_SLOTS_PER_OWNER) {
        return Err("Pro slot plan capacity differs".into());
    }
    if plan.id.epoch != epoch || epoch == 0 || plan.id.ordinal == 0 {
        return Err("Pro slot step belongs to another epoch".into());
    }
    let mut sizes = [0; DP_OWNERS];
    let mut offset = 0;
    let mut requests = Vec::with_capacity(DP_OWNERS * slot_limit);
    for (owner, batch) in plan.ranks.iter().enumerate() {
        if plan.global_token_offsets[owner] != offset
            || batch.tokens.len() > slot_limit
            || batch.tokens.len() != batch.sequences.len()
            || batch
                .tokens
                .iter()
                .any(|&token| !(0..129280).contains(&token))
        {
            return Err("Pro slot step rank offsets or token domain differ".into());
        }
        let mut seen_slots = [false; MAX_PLANNER_SLOTS_PER_OWNER];
        for (row, span) in batch.sequences.iter().enumerate() {
            if span.slot.owner != owner
                || span.slot.index >= slot_limit
                || span.slot.generation == 0
                || span.request.epoch != epoch
                || span.request.ordinal == 0
                || requests.contains(&span.request)
                || seen_slots[span.slot.index]
                || span.tokens != (row..row + 1)
                || span.positions.start.checked_add(1) != Some(span.positions.end)
                || span.positions.end > crate::pro_geometry::span_limit(context)
                || (plan.phase == Phase::Decode && (!span.sample || span.positions.start == 0))
            {
                return Err("Pro slot step needs one valid row per distinct request slot".into());
            }
            seen_slots[span.slot.index] = true;
            requests.push(span.request);
        }
        sizes[owner] = batch.tokens.len();
        offset += sizes[owner];
    }
    if offset == 0 || plan.global_token_offsets[DP_OWNERS] != offset {
        return Err("Pro slot step global token count differs".into());
    }
    Ok(sizes)
}

fn rank_local_sizes(
    plan: &RankLocalStepPlan,
    epoch: u64,
    context: usize,
    slots: usize,
    decode_row_capacity: usize,
    prefill_row_capacity: usize,
) -> Result<[usize; DP_OWNERS]> {
    rank_local_sizes_with_variable(plan, epoch, context, slots, decode_row_capacity, prefill_row_capacity, None, false, false, false, None)
}

fn rank_local_sizes_with_variable(
    plan: &RankLocalStepPlan,
    epoch: u64,
    context: usize,
    slots: usize,
    decode_row_capacity: usize,
    prefill_row_capacity: usize,
    // The variable chunks' row capacity (128 or 1024; 2048, the varlen block of whole
    // spans) in the M8192 arena.
    variable_rows: Option<usize>,
    // Padded variable tails are accepted (IG_PRO_VARIABLE_TAIL_PADDING).
    tail_padding: bool,
    // Tails padded to the 256 / 512 span buckets are accepted too.
    span_buckets: bool,
    // Varlen prefill (IG_PRO_VARLEN_PREFILL): a rank's prefill spans run as one packed
    // block, so an unpadded variable span may take any width up to the rank's rows
    // (the planner's `variable_whole_spans`); padded spans keep their buckets.
    varlen_spans: bool,
    // Long prefill blocks: the long instance's varlen row capacity (8192), which an owner's
    // long-geometry prefill step (a span past the short context) takes instead of
    // `variable_rows`; such a step is a varlen block of whole spans, never the M8192 prompt.
    long_rows: Option<usize>,
) -> Result<[usize; DP_OWNERS]> {
    let variable = variable_rows.is_some();
    if long_rows.is_some_and(|rows| rows != LONG_VARLEN_PREFILL_ROWS || variable_rows != Some(BIG_VARLEN_PREFILL_ROWS)
        || !varlen_spans)
    {
        return Err("Pro long prefill blocks need 8192 rows beside 2048 variable rows under varlen prefill".into());
    }
    if plan.id.epoch != epoch || epoch == 0 || plan.id.ordinal == 0
        || slots > MAX_PLANNER_SLOTS_PER_OWNER || decode_row_capacity > MAX_PLANNER_SLOTS_PER_OWNER
        || (prefill_row_capacity > MAX_PLANNER_SLOTS_PER_OWNER
            && !matches!(prefill_row_capacity, MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS | FULL_PREFILL_PROMPT))
    {
        return Err("Pro rank-local chunk plan epoch or capacity differs".into());
    }
    if variable && prefill_row_capacity != FULL_PREFILL_PROMPT {
        return Err("Pro short variable spans require the M8192 packed arena".into());
    }
    if variable_rows.is_some_and(|rows| !matches!(rows,
        MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS | BIG_VARLEN_PREFILL_ROWS))
        || (variable_rows == Some(BIG_VARLEN_PREFILL_ROWS) && !varlen_spans)
    {
        return Err("Pro variable rows need 128 or 1024, or 2048 under varlen prefill".into());
    }
    // Positions a span may reach: the long context with a long region (the long blocks exist only
    // with one), else the engine's own bound.
    let position_limit = if long_rows.is_some() && context == crate::pro_geometry::SHORT_MAX_CONTEXT {
        crate::pro_geometry::LONG_MAX_CONTEXT
    } else {
        crate::pro_geometry::span_limit(context)
    };
    let mut sizes = [0; DP_OWNERS];
    let mut offset = 0;
    let mut requests = Vec::with_capacity(DP_OWNERS * slots);
    // R2 D: MTP decode spans verify [bonus, draft ..], one row per verify lane at most.
    let mtp = super::nextn::mtp_enabled();
    let lanes = crate::pro_schedule::MTP_VERIFY_LANES;
    for (owner, (batch, mode)) in plan.ranks.iter().zip(plan.rank_modes).enumerate() {
        let rows = batch.tokens.len();
        // A long-geometry prefill step takes the long block's capacity (routed by geometry, not
        // by its rows: its 8192 rows are no M8192 prompt).
        let long_block = mode == Some(Phase::Prefill) && long_rows.is_some()
            && crate::pro_geometry::long_geometry_step(&batch.sequences);
        let row_capacity = if mode != Some(Phase::Prefill) {
            decode_row_capacity * if mtp { lanes } else { 1 }
        } else if let Some(long) = long_rows.filter(|_| long_block) {
            long
        } else if variable && rows != FULL_PREFILL_PROMPT {
            variable_rows.unwrap_or(MAX_PACKED_BF16_PREFILL_ROWS)
        } else {
            prefill_row_capacity
        };
        let full = mode == Some(Phase::Prefill) && !long_block && row_capacity == FULL_PREFILL_PROMPT;
        if full && (context != 9472 || slots != MAX_PLANNER_SLOTS_PER_OWNER
            || rows != FULL_PREFILL_PROMPT || batch.sequences.len() != 1)
        {
            return Err("Pro M8192 extends one fresh sequence with the complete prompt".into());
        }
        if mode == Some(Phase::Prefill) && row_capacity == WIDE_PACKED_BF16_PREFILL_ROWS
            && !packed_ffn_aggregate_admitted(rows)
        {
            return Err("Pro wide prefill rank aggregate cannot feed the packed FFN".into());
        }
        // Varlen 2048: the FFN runs an aggregate of 1025..=2048 rows as 2048 rows.
        if mode == Some(Phase::Prefill) && row_capacity == BIG_VARLEN_PREFILL_ROWS
            && !big_packed_ffn_aggregate_admitted(rows)
        {
            return Err("Pro 2048-row prefill rank aggregate cannot feed the packed FFN".into());
        }
        // Long prefill blocks: an aggregate of up to 8192 rows, padded to its 2048 / 4096 / 8192
        // bucket.
        if long_block && !long_packed_ffn_aggregate_admitted(rows) {
            return Err("Pro long prefill block aggregate cannot feed the packed FFN".into());
        }
        if plan.global_token_offsets[owner] != offset
            || batch.sequences.len() > slots || rows > row_capacity
            || mode.is_none() != batch.sequences.is_empty()
            || batch.tokens.iter().any(|&token| !(0..129280).contains(&token))
        {
            return Err("Pro rank-local offsets, phase, or token extent differs".into());
        }
        let mut local = 0;
        let mut seen_slots = [false; MAX_PLANNER_SLOTS_PER_OWNER];
        for span in &batch.sequences {
            let width = span.tokens.len();
            let verify = mtp && mode == Some(Phase::Decode);
            if span.slot.owner != owner || span.slot.index >= slots || seen_slots[span.slot.index]
                || span.slot.generation == 0 || span.request.epoch != epoch
                || span.request.ordinal == 0 || requests.contains(&span.request)
                || span.tokens.start != local || span.tokens.end > rows
                || (!full && !packed_prefill_span_supported(width, row_capacity)
                    && !(verify && (2..=lanes).contains(&width))
                    && !(varlen_spans && variable && mode == Some(Phase::Prefill)
                        && span.positions.len() == width && (1..=row_capacity).contains(&width)))
                || (full && (span.positions.start != 0 || !span.sample))
                || (span.positions.len() != width
                    && !padded_variable_tail(variable && tail_padding, span_buckets, mode, width, span))
                || span.positions.end > position_limit
                || (mode == Some(Phase::Decode) && ((width != 1 && !(verify && (2..=lanes).contains(&width)))
                    || !span.sample || span.positions.start == 0))
            {
                return Err("Pro rank-local chunk span differs from its owner or phase".into());
            }
            local = span.tokens.end;
            seen_slots[span.slot.index] = true;
            requests.push(span.request);
        }
        if local != rows {
            return Err("Pro rank-local chunk tokens have uncovered rows".into());
        }
        sizes[owner] = rows;
        offset += rows;
    }
    let prefill = plan.rank_modes.contains(&Some(Phase::Prefill));
    let decode = plan.rank_modes.contains(&Some(Phase::Decode));
    let mode = match (prefill, decode) {
        (true, true) => RankLocalMode::Mixed,
        (true, false) => RankLocalMode::Prefill,
        (false, true) => RankLocalMode::Decode,
        (false, false) => return Err("Pro rank-local step has no work".into()),
    };
    if plan.mode != mode || plan.global_token_offsets[DP_OWNERS] != offset {
        return Err("Pro rank-local combined phase or final offset differs".into());
    }
    Ok(sizes)
}

/// Whether an owner's step of this phase and batch is the official M8192 full prefill: a prefill
/// of exactly 8192 rows that binds the short instance (no span past the short context). Before
/// the long prefill blocks every 8192-row prefill step was that prompt; a long block of 8192 rows
/// is a varlen step of the long instance and stays off the M8192 path (and off the W4A4 hybrid
/// step, which needs every rank on it).
fn official_full_prefill_rank(phase: Option<Phase>, batch: &RankBatch) -> bool {
    phase == Some(Phase::Prefill) && batch.tokens.len() == FULL_PREFILL_PROMPT
        && !crate::pro_geometry::long_geometry_step(&batch.sequences)
}

/// A variable prompt's last
/// chunk padded up to the smallest row bucket covering its real rows
/// (`positions`); the planner zero-pads the tokens past them.
fn padded_variable_tail(variable: bool, span_buckets: bool, mode: Option<Phase>, width: usize, span: &crate::pro_schedule::SequenceSpan) -> bool {
    let real = span.positions.len();
    // A tail's last chunk samples; a long tail's first padded wide chunk carries exactly
    // the real rows that complete 128 C4 windows (pro_schedule::padded_wide_real_rows).
    let first_of_long_tail = width == WIDE_PACKED_BF16_PREFILL_ROWS
        && real == crate::pro_schedule::padded_wide_real_rows(span.positions.start);
    // With the span buckets (whose planner toggle may turn them off per step)
    // a tail pads to the smallest of 256 / 512 instead of 1024.
    let bucket = |buckets: &[usize]| buckets.iter().copied().find(|&rows| rows >= real) == Some(width);
    variable && mode == Some(Phase::Prefill) && (span.sample || first_of_long_tail) && real > 0 && real < width
        && (bucket(&[1, 8, 64, MAX_PACKED_BF16_PREFILL_ROWS, WIDE_PACKED_BF16_PREFILL_ROWS])
            || (span_buckets && bucket(&[1, 8, 64, MAX_PACKED_BF16_PREFILL_ROWS,
                crate::pro_schedule::SPAN_BUCKET_ROWS_256, crate::pro_schedule::SPAN_BUCKET_ROWS_512])))
}

/// The planner may plan 256 / 512-row
/// variable chunks; the workers run them through the V8 packed aggregate.
pub(crate) fn variable_span_buckets_enabled() -> bool {
    crate::pro_host::settings::on("IG_PRO_VARIABLE_SPAN_BUCKETS")
}

pub(crate) fn variable_tail_padding_enabled() -> bool {
    crate::pro_host::settings::on("IG_PRO_VARIABLE_TAIL_PADDING")
}

fn b32_attention_eligible(
    batch: &RankBatch,
    phase: Option<Phase>,
    rank_local: bool,
    timed: bool,
    mode: packed_slots::B32AttentionMode,
) -> bool {
    phase == Some(Phase::Decode)
        && batch.tokens.len() == MAX_PLANNER_SLOTS_PER_OWNER
        && batch.sequences.len() == MAX_PLANNER_SLOTS_PER_OWNER
        && batch.sequences.iter().all(|span| span.positions.len() == 1 && span.tokens.len() == 1)
        && (mode == packed_slots::B32AttentionMode::Batched || (!rank_local && timed))
}

/// `IG_PRO_PREBUILD_SLOTS=1` (off when unset; `inferground serve` sets it from `[scheduler]
/// prebuild_slots`, on by default): a wide epoch (more than [`MAX_SLOTS_PER_OWNER`]
/// slots) builds every slot's per-layer packed attention state when it starts, instead of on the
/// slot's first prepare. Building a slot allocates a buffer per C4 layer, each with a budget read,
/// an allocation, a zero fill and a drain of the worker's stream; between two steps on a fresh
/// slot that drain waits for the step in flight, so the next step is issued late. The state is the
/// same either way (built zeroed, never freed, reset on reuse); only when it is built changes.
/// The model keeps slots across epochs, so later epochs find them built and build nothing.
fn prebuild_slots_requested() -> Result<bool> {
    static SWITCH: std::sync::OnceLock<std::result::Result<bool, &'static str>> =
        std::sync::OnceLock::new();
    let parsed = *SWITCH
        .get_or_init(|| parse_prebuild_slots(std::env::var("IG_PRO_PREBUILD_SLOTS").ok().as_deref()));
    parsed.map_err(Into::into)
}

fn parse_prebuild_slots(value: Option<&str>) -> std::result::Result<bool, &'static str> {
    match value {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(_) => Err("IG_PRO_PREBUILD_SLOTS must be 0 or 1"),
    }
}

/// The slots an epoch of `slot_limit` slots builds up front: the wide slots past slot 0 (slot 0
/// is the block's own attention state; [`MAX_SLOTS_PER_OWNER`] epochs reserve their extra slot
/// themselves), none with the switch off.
fn prebuild_slot_range(slot_limit: usize, on: bool) -> Range<usize> {
    if on && slot_limit > MAX_SLOTS_PER_OWNER { 1..slot_limit } else { 0..0 }
}

impl ProModel {
    /// Start the typed slot path. Prefill and decode both use M1 per sequence.
    /// The caller must start all eight owners with the same epoch before use.
    pub fn begin_slot_epoch(&mut self, epoch: u64) -> Result<()> {
        self.owner.check()?;
        if epoch <= self.epoch || !self.healthy {
            return Err("Pro slot epoch must increase on a healthy model".into());
        }
        if self.slot_epoch.as_ref().is_some_and(SlotEpoch::packed_in_flight) {
            return Err("Pro packed slot epoch has an unfinished step".into());
        }
        if self.epoch != 0 && self.packed_backend.as_ref().is_some_and(|backend| backend.graph_raw_state) {
            return Err("B32 graph witness owns one fresh slot epoch".into());
        }
        let slot_limit = self.slot_capacity();
        let prefill_rows = self.packed_prefill_rows(slot_limit);
        let (rank, max_context) = (self.rank.rank(), self.max_context);
        let packed = self.packed_backend.as_mut()
            .map(|backend| -> Result<PackedEpoch> {
                let cached = super::packed_slots::prefix_cache_requested();
                let mut packed = PackedEpoch::new(rank, epoch, max_context, slot_limit, prefill_rows)?
                    .with_prefix_cache(cached)?;
                // A host tier behind the tree when asked for. The first epoch pins it: a failed pin
                // tries half and a quarter of the share, and after those the rank serves without
                // the host tier (and the disk tier behind it); the rank logs one `HOST_TIER` line
                // either way. Later epochs keep the size the first one pinned.
                if let (true, Some(requested)) = (cached, super::packed_slots::host_cache_bytes()?) {
                    let disk = super::packed_slots::disk_cache()?;
                    let tier = match backend.host_pinned {
                        Some(0) => None,
                        Some(pinned) => Some(backend.host_tier(&packed.pages, pinned, disk)?),
                        None => {
                            use inferground_cache::host_size::{host_tier_log_line, pin_attempts, HostTierPlan};
                            let (source, available, reserve) = super::packed_slots::host_tier_origin();
                            let total = requested * crate::pro_schedule::DP_OWNERS as u64;
                            let mut plan = HostTierPlan { total, per_rank: requested, available, off_reason: None };
                            let (mut pinned, mut tier) = (0, None);
                            let started = std::time::Instant::now();
                            for size in pin_attempts(requested, 0) {
                                match backend.host_tier(&packed.pages, size, disk.clone()) {
                                    Ok(built) => {
                                        (pinned, tier) = (size, Some(built));
                                        break;
                                    }
                                    Err(error) => eprintln!("PRO_HOST_TIER_PIN_FAILED rank={rank} bytes={size}: {error}"),
                                }
                            }
                            if pinned == 0 {
                                plan.off_reason = Some(format!("pinning host memory failed at {requested} B, half and a quarter"));
                            }
                            eprintln!("{}", host_tier_log_line(rank as u32, &plan, &source, reserve, pinned,
                                                               started.elapsed().as_millis() as u64));
                            backend.host_pinned = Some(pinned);
                            tier
                        }
                    };
                    if let Some(tier) = tier {
                        packed = packed.with_host_tier(tier)?;
                    }
                }
                packed.with_b32_padding(backend.b32_padding)
            })
            .transpose()?;
        if slot_limit == MAX_SLOTS_PER_OWNER {
            self.reserve_additional_attention_slot()?;
        }
        // `IG_PRO_PREBUILD_SLOTS=1`: build every wide slot's packed attention state now instead of
        // on the slot's first prepare (see `prebuild_slots_requested`).
        // The line's `ms` is the time the build adds to the epoch's start (each layer's build
        // drains the stream, so it is wall time of finished work).
        let prebuild = prebuild_slot_range(slot_limit, prebuild_slots_requested()?);
        let built = prebuild.len();
        let started = std::time::Instant::now();
        for slot in prebuild {
            self.reserve_wide_packed_attention_slot(slot)?;
        }
        if built > 0 {
            eprintln!(
                "PRO_PREBUILD_SLOTS rank={} epoch={epoch} slots={built} ms={:.1}",
                self.rank.rank(),
                started.elapsed().as_secs_f64() * 1e3
            );
        }
        let sample_pairs = allocate(&self.owner, slot_limit * 8)?;
        self.reset(epoch)?;
        self.slot_epoch = Some(SlotEpoch {
            slots: vec![SlotCursor::default(); slot_limit],
            last_step: 0,
            prepared: None,
            sample_pairs,
            packed,
            graph_owns_compression: false,
        });
        Ok(())
    }

    /// Stage and validate a common plan before any rank starts NCCL.
    pub fn prepare_slot_step(&mut self, plan: Arc<StepPlan>) -> Result<()> {
        let sizes = slot_step_sizes(&plan, self.epoch, self.max_context, self.slot_capacity())?;
        self.stage_slot_plan(Arc::new(page_plan(&plan)), sizes, false)
    }

    /// Stage configured prefill spans and independent M1 decode ranks.
    pub fn prepare_rank_local_slot_step(&mut self, plan: Arc<RankLocalStepPlan>) -> Result<()> {
        let runtime = self.packed_experts.as_ref().ok_or("Pro rank-local chunks require MegaMoE")?;
        if self.packed_backend.is_none() {
            return Err("Pro rank-local chunks require packed attention".into());
        }
        let slots = self.slot_capacity();
        let decode_rows = runtime.max_rows().min(MAX_PLANNER_SLOTS_PER_OWNER);
        let prefill_rows = self.packed_prefill_rows(slots);
        let sizes = if self.variable_full_prefill_enabled() {
            rank_local_sizes_with_variable(&plan, self.epoch, self.max_context, slots, decode_rows, prefill_rows,
                                           Some(self.variable_prefill_rows()), variable_tail_padding_enabled(),
                                           variable_span_buckets_enabled(),
                                           crate::real::pro_packed_attention::varlen::varlen_prefill(),
                                           self.long_prefill_rows())?
        } else {
            rank_local_sizes(&plan, self.epoch, self.max_context, slots, decode_rows, prefill_rows)?
        };
        self.stage_slot_plan(plan, sizes, true)
    }

    fn stage_slot_plan(&mut self, plan: Arc<RankLocalStepPlan>,
                       sizes: [usize; DP_OWNERS], rank_local: bool) -> Result<()> {
        self.owner.check()?;
        let state = self
            .slot_epoch
            .as_ref()
            .ok_or("Pro slot epoch is inactive")?;
        if !self.healthy || state.prepared.is_some() || state.packed_waiting_for_commit()
            || plan.id.ordinal <= state.last_step
        {
            return Err("Pro slot epoch is poisoned, busy or stale".into());
        }
        if state.graph_owns_compression {
            return Err("Pro graph compressor state requires the resident FULL command loop".into());
        }
        if self.packed_backend.as_ref().is_some_and(|backend| backend.graph_raw_state)
            && (!rank_local
                || !matches!(plan.mode, RankLocalMode::Prefill | RankLocalMode::Decode)
                || (plan.mode == RankLocalMode::Decode && !plan.full_decode_b32(self.max_context)))
        {
            return Err("Pro graph epoch requires full rank-local prefill or FULL B32 decode".into());
        }
        let slot_limit = state.slots.len();
        let wide_packed = slot_limit > MAX_SLOTS_PER_OWNER;
        let owner = self.rank.rank();
        let spans = &plan.ranks[owner].sequences;
        let mut fresh = [false; MAX_PLANNER_SLOTS_PER_OWNER];
        let cache = state.packed.as_ref().and_then(|packed| packed.prefix_cache.as_ref());
        for span in spans {
            let index = span.slot.index;
            let adopted = cache.map_or(0, |cache| cache.adoption_length(span.request.ordinal));
            fresh[index] = state.slots[index].check_with_prefix(
                span.request,
                span.slot,
                span.positions.start,
                plan.rank_modes[owner].ok_or("Pro active slot rank has no phase")?,
                adopted,
            )?;
        }
        // The long prefix cache: refuse the step before anything of it is staged when the long
        // region cannot hold its pages even after the tree's eviction; the serving layer then
        // retracts a request instead of this worker failing (nothing without the long cache).
        if let Some(packed) = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut()) {
            packed.check_eager_long_room(spans)?;
            // The same for the short region and the SWA pool, whose tree pages a host
            // write-through in flight keeps locked (nothing without the prefix cache).
            packed.check_eager_short_room(spans)?;
        }
        // Form B: the fresh slots that start from an adopted prefix (none
        // with the cache off).
        let mut adoptions: Vec<(usize, RequestId, SlotId, crate::pro_paged_kv::AdoptedPrefix)> = Vec::new();
        if let Some(packed) = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut()) {
            if let Some(cache) = packed.prefix_cache.as_mut() {
                for span in spans.iter().filter(|span| fresh[span.slot.index]) {
                    if span.positions.start == 0 {
                        // The scheduler recomputes this request (e.g. a full
                        // 8192-row prefill): a pending hit is dropped.
                        if cache.adoption_length(span.request.ordinal) > 0 {
                            cache.decline_adoption(span.request.ordinal, &mut packed.pages)?;
                        }
                        continue;
                    }
                    let prefix = cache.take_adoption(span.request.ordinal)
                        .ok_or("Pro fresh slot starts past 0 without an adopted prefix")?;
                    adoptions.push((span.slot.index, span.request, span.slot, prefix));
                }
            }
        }
        let head_rows = if self.tp_head_enabled() {
            let rows = tp_head::HeadRows::from_plan(&plan, self.rank)?;
            TpHead::prepare(&rows)?;
            Some(rows)
        } else {
            None
        };
        if wide_packed {
            for span in spans {
                let slot = span.slot.index;
                if slot > 0 && fresh[slot] {
                    self.reserve_wide_packed_attention_slot(slot)?;
                }
            }
        }
        let retain_graph_raw = self.packed_backend.as_ref().is_some_and(|backend| backend.graph_raw_tracking);
        self.healthy = false;
        // R2 E-18 (`IG_PRO_RESET_RELAXED=1`): a fresh slot's 61-layer reset is ~200 tiny
        // memsets / fills, each followed by a drain that only attributes errors; queue them
        // in stream order and drain once after the loop.
        let reset_relaxed = (std::env::var("IG_PRO_RESET_RELAXED").as_deref() == Ok("1")
            && fresh.iter().any(|&fresh| fresh))
            .then(ig_kernels::device_pool::relaxed);
        for (layer_index, block) in self.blocks.iter_mut().enumerate() {
            for span in spans {
                let attention = if wide_packed {
                    block.wide_packed_slot_mut(span.slot.index)?
                } else {
                    block.attention_slot_mut(span.slot.index)?
                };
                if fresh[span.slot.index] {
                    attention.reset()?;
                    if retain_graph_raw {
                        attention.enable_b32_raw_tracking()?;
                    }
                    if let Some((_, _, _, prefix)) = adoptions.iter().find(|entry| entry.0 == span.slot.index) {
                        let layer = self.packed_backend.as_ref().and_then(|backend| backend.layers.get(layer_index))
                            .ok_or("Pro cached prefix needs the packed attention layer")?;
                        attention.adopt_cached_prefix(layer, prefix.length, &prefix.c4_restore_rows())?;
                    }
                }
                if attention.next_position() != span.positions.start {
                    return Err("Pro attention slot cursor differs before launch".into());
                }
            }
        }
        if let Some(relaxed) = reset_relaxed {
            relaxed.finish()?;
            ig_kernels::sync_per_thread()?;
        }
        if wide_packed {
            // R2 D-1b: the NextN cursor only advances in its prefill side pass.
            self.reset_nextn_slots(spans.iter().map(|span| span.slot.index).filter(|&slot| fresh[slot]))?;
        }
        let state = self.slot_epoch.as_mut().expect("validated slot epoch");
        let mut adopted = Vec::new();
        if let Some(packed) = &mut state.packed {
            // The long prefix cache: an owner's refusal discards this step on every owner, which
            // gives the adoptions back (nothing recorded without the long prefix cache).
            let undoable = packed.pages.long_prefix_cache();
            for (_, request, slot, prefix) in &adoptions {
                let generation = packed.pages.slot_generation(slot.index).ok_or("Pro adopted slot index invalid")?;
                packed.pages.adopt(*request, *slot, prefix)?;
                if undoable {
                    adopted.push((*request, *slot, prefix.clone(), generation));
                }
            }
            if let Some(cache) = packed.prefix_cache.as_mut() {
                // Host tier: submit queued write-through backups and retire
                // finished copies (nothing without a host tier).
                cache.check_events(&mut packed.pages)?;
                // SGLang checkpoint_kv_cache: prompts whose prefill finished go
                // into the tree now, before decode moves their window on.
                cache.checkpoint_ready(&mut packed.pages)?;
                // Form B: no step is in flight here; evict so every resident
                // and the cold requests this step starts keep their room (with the
                // long prefix cache, the long region's room for this step's spans too).
                let cold = spans.iter().filter(|span| fresh[span.slot.index] && span.positions.start == 0).count();
                cache.ensure_room_for(&mut packed.pages, cold, spans)?;
            }
            packed.pages.prepare(&plan)?;
        }
        // Form B: with the prefix cache and raw tracking on, every span's
        // eager compressors write the page-scoped rows of the boundaries it
        // reaches (a B32 graph writes them anyway), so the step marks them.
        let mut armed: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        if let Some(packed) = state.packed.as_mut().filter(|packed| packed.prefix_cache.is_some() && retain_graph_raw) {
            for span in spans {
                let pages = packed.pages.span_pages(plan.id, span.request, span.slot)?;
                let mut boundaries = Vec::new();
                let first = span.positions.start / 256 + 1;
                for boundary in (first..=span.positions.end / 256).map(|page| page * 256) {
                    if let (_, Some(swa)) = pages.full_and_swa_page(boundary / 256 - 1)? {
                        boundaries.push((boundary, swa as usize * crate::pro_paged_kv::B32_C4_RING));
                    }
                }
                if !boundaries.is_empty() {
                    armed.push((span.slot.index, boundaries));
                }
            }
            packed.pages.set_page_scoped(plan.id)?;
        }
        state.last_step = plan.id.ordinal;
        state.prepared = Some(PreparedStep { plan, sizes, rank_local, head_rows, adopted });
        if !armed.is_empty() {
            let backend = self.packed_backend.as_mut().ok_or("Pro page-tail snapshots need packed attention")?;
            for (block, layer) in self.blocks.iter_mut().zip(backend.layers.iter_mut()) {
                for (slot, boundaries) in &armed {
                    let attention = if wide_packed { block.wide_packed_slot_mut(*slot)? } else { block.attention_slot_mut(*slot)? };
                    attention.arm_page_tail_snapshots(layer, boundaries)?;
                }
            }
        }
        self.healthy = true;
        Ok(())
    }

    /// Stage the raw compressor rings from the exact prepared, still-eager
    /// B32 cohort. No cursor changes or cache authority switch occur here.
    /// The coordinator chooses a graph only after all ranks acknowledge this.
    pub fn reseed_prepared_b32_raw(&mut self, id: StepId) -> Result<()> {
        self.owner.check()?;
        let state = self.slot_epoch.as_ref().ok_or("Pro slot epoch is inactive")?;
        let padded = self.packed_backend.as_ref().is_some_and(|backend| backend.b32_padding);
        let prepared = state.prepared.as_ref().filter(|step| self.healthy && step.rank_local
            && step.plan.id == id
            && (if padded { self.live_decode_bucket(&step.plan).is_some() } else { step.plan.full_decode_b32(self.max_context) })
            && !state.graph_owns_compression && !state.packed_waiting_for_commit())
            .ok_or("Pro B32 reseed needs a drained eager epoch and prepared FULL decode")?;
        let packed = state.packed.as_ref().ok_or("Pro B32 reseed needs packed pages")?;
        let backend = self.packed_backend.as_mut()
            .filter(|backend| backend.graph_raw_tracking && !backend.graph_raw_state
                && backend.layers.len() == self.blocks.len())
            .ok_or("Pro B32 reseed needs reserved arenas and tracked eager scores")?;
        self.healthy = false;
        // R2 D-3c: an MTP verify plan reseeds from its bonus rows (view 0).
        let viewed = packed.pages.select_verify_subpass(prepared.plan.id, Some(0)).is_ok();
        let queued = (|| -> Result<()> {
            for (block, layer) in self.blocks.iter_mut().zip(&mut backend.layers) {
                for (span, mapped) in packed.pages.b32_decode_rows(prepared.plan.id)? {
                    block.wide_packed_slot_mut(span.slot.index)?
                        .enqueue_b32_raw_reseed(layer, span.positions.start, &mapped)?;
                }
            }
            Ok(())
        })();
        if viewed {
            packed.pages.select_verify_subpass(prepared.plan.id, None)?;
        }
        let drained = ig_kernels::sync_per_thread();
        queued?;
        drained?;
        crate::real::pro_compressor::log_handoff("reseed");
        self.healthy = true;
        Ok(())
    }

    /// Read-only eligibility after local page reservation and before dispatch.
    pub fn prepared_full_decode_b32(&self, id: StepId) -> Result<Option<Value>> {
        self.prepared_b32_bucket(id, false)
    }

    pub fn prepared_padded_decode_b32(&self, id: StepId) -> Result<Option<Value>> {
        self.prepared_b32_bucket(id, true)
    }

    /// Why this prepared step's
    /// padded B32 / verify graph vote is null: the first condition of
    /// `prepared_b32_bucket` that fails, or "voted".
    pub fn prepared_b32_vote_reason(&self, id: StepId) -> String {
        let Some(state) = self.slot_epoch.as_ref() else { return "no_slot_epoch".into() };
        let Some(step) = state.prepared.as_ref().filter(|step| self.healthy && step.plan.id == id && step.rank_local) else {
            return "not_prepared".into();
        };
        if self.megamoe_mode().is_none() {
            return "megamoe_mode".into();
        }
        let (Some(packed), Some(backend)) = (&state.packed, &self.packed_backend) else {
            return "packed_backend".into();
        };
        if !(backend.b32_padding && backend.graph_raw_tracking) {
            return "padding_or_raw_tracking".into();
        }
        if self.live_decode_bucket(&step.plan).is_none() {
            if !self.verify_graph_resident() {
                return "live_decode_bucket".into();
            }
            // verify_plan_eligible's conditions, the first that fails.
            let plan = &step.plan;
            if plan.mode != crate::pro_schedule::RankLocalMode::Decode {
                return "plan_not_decode".into();
            }
            for (batch, phase) in plan.ranks.iter().zip(&plan.rank_modes) {
                if !matches!(phase, None | Some(Phase::Decode)) {
                    return "rank_not_decode".into();
                }
                if batch.sequences.len() > MAX_PLANNER_SLOTS_PER_OWNER {
                    return "too_many_sequences".into();
                }
                for span in &batch.sequences {
                    let reason = if !(1..=crate::pro_schedule::MTP_VERIFY_LANES).contains(&span.tokens.len()) {
                        "span_width"
                    } else if span.positions.len() != span.tokens.len() {
                        "span_padded"
                    } else if !span.sample {
                        "span_not_sampled"
                    } else if span.positions.start == 0 {
                        "span_at_position_0"
                    } else if span.positions.end > self.geometry_context(super::b32_graph::plan_geometry(plan)) {
                        "span_past_context"
                    } else {
                        continue;
                    };
                    return format!("verify_plan:{reason}");
                }
            }
            if super::b32_graph::plan_geometry(plan) == crate::real::pro_packed_attention::AttentionGeometry::Long
                && !self.long_verify_graph_resident()
            {
                return "long_verify_graph_not_resident".into();
            }
            return "verify_plan".into();
        }
        let cfg = packed.pages.config();
        if cfg.max_context != 9472 || cfg.slots != MAX_PLANNER_SLOTS_PER_OWNER {
            return "geometry".into();
        }
        if !self.tp_head_enabled() {
            return "tp_head".into();
        }
        if !backend.runtime.full_decode_c4_ready() {
            return "c4_not_ready".into();
        }
        match self.prepared_b32_bucket(id, true) {
            Ok(Some(_)) => "voted".into(),
            Ok(None) => "bucket_none".into(),
            Err(error) => format!("metadata: {error}"),
        }
    }

    fn prepared_b32_bucket(&self, id: StepId, padded: bool) -> Result<Option<Value>> {
        use crate::pro_flashmla_v4::FULL_PAGE_TOKENS;
        use crate::pro_paged_kv::CachePool;

        const CONTEXT: usize = 9472;
        const ROWS: usize = MAX_PLANNER_SLOTS_PER_OWNER;
        const PAGES: usize = CONTEXT.div_ceil(FULL_PAGE_TOKENS);
        use crate::real::pro_packed_attention::AttentionGeometry;
        self.owner.check()?;
        let state = self.slot_epoch.as_ref().ok_or("Pro slot epoch is inactive")?;
        let step = state.prepared.as_ref()
            .filter(|step| self.healthy && step.plan.id == id && step.rank_local)
            .ok_or("Pro FULL decode vote requires its prepared rank-local step")?;
        let Some(precision) = self.megamoe_mode() else { return Ok(None) };
        let (Some(packed), Some(backend)) = (&state.packed, &self.packed_backend) else {
            return Ok(None);
        };
        let cfg = packed.pages.config();
        let physical = if padded && backend.b32_padding && backend.graph_raw_tracking {
            self.live_decode_bucket(&step.plan)
        } else if !padded && step.sizes == [ROWS; DP_OWNERS] && step.plan.full_decode_b32(CONTEXT) {
            Some(ROWS)
        } else {
            None
        };
        let Some(physical) = physical else { return Ok(None) };
        if cfg.max_context != CONTEXT || cfg.slots != ROWS || !self.tp_head_enabled()
            || (!backend.graph_raw_tracking
                && (backend.b32_attention_prepare != Some(packed_slots::B32AttentionMode::Batched)
                    || backend.b32_attention_finish != Some(packed_slots::B32AttentionMode::Batched)))
            || !backend.runtime.full_decode_c4_ready()
        {
            return Ok(None);
        }

        // A long plan (the long verify graph) votes the long geometry; its rows' tables are
        // checked at the long width (the C128 table shares the C4 page book).
        let geometry = super::b32_graph::plan_geometry(&step.plan);
        let (context, table_words) = super::b32_graph::vote_geometry(geometry);
        let mut swa = [-1; 4];
        let mut c4_table = vec![-1; table_words];
        let mut c128_table = [-1; PAGES];
        // R2 D-3c: an MTP verify plan is checked on its bonus rows (view 0).
        let viewed = packed.pages.select_verify_subpass(id, Some(0)).is_ok();
        let checked = (|| -> Result<()> {
        for (_, mapped) in packed.pages.b32_decode_rows(id)? {
            if geometry == AttentionGeometry::Long {
                mapped.swa_decode_graph_row()?;
            } else {
                mapped.copy_decode_graph_metadata(&mut swa, &mut c128_table)?;
            }
            mapped.copy_c4_index_table(&mut c4_table)?;
            for pool in [CachePool::C4, CachePool::C128] {
                for raw in mapped.b32_compression_resume_rows(pool)? {
                    raw?;
                }
            }
            for pool in [CachePool::Swa, CachePool::C4, CachePool::C128] {
                if let Some(row) = mapped.writes(pool).next() {
                    mapped.row_id(pool, row)?;
                }
            }
        }
        Ok(())
        })();
        if viewed {
            packed.pages.select_verify_subpass(id, None)?;
        }
        checked?;

        Ok(Some(json!({
            "schema": 1, "rows": physical, "owners": DP_OWNERS, "context": context,
            "swa_row_words": swa.len(), "compressed_table_words": table_words,
            "row_order": if padded { "active_prefix" } else { "slot_index" }, "moe": precision.name(), "head": tp_head::HEAD_BACKEND,
            "c4_index": "paged-f32",
        })))
    }

    pub fn discard_prepared_slot_step(&mut self, id: StepId) -> Result<()> {
        self.owner.check()?;
        let state = self
            .slot_epoch
            .as_mut()
            .ok_or("Pro slot epoch is inactive")?;
        if !self.healthy
            || state
                .prepared
                .as_ref()
                .is_none_or(|step| step.plan.id != id)
        {
            return Err("Pro slot step is not prepared for discard".into());
        }
        let adopted = state.prepared.take().map(|step| step.adopted).unwrap_or_default();
        if let Some(packed) = &mut state.packed {
            packed.pages.discard_prepared(id)?;
            // Form B: the adopted prefixes go back to their matches, as before this step.
            for (request, slot, prefix, generation) in adopted.into_iter().rev() {
                packed.pages.unadopt(request, slot, generation)?;
                packed.prefix_cache.as_mut().ok_or("Pro adopted prefix lost its cache")?
                    .restore_adoption(request.ordinal, prefix)?;
            }
        }
        Ok(())
    }

    /// The coordinator sends all eight actual drained completions before any
    /// rank publishes packed cache pages or permits retirement and reuse.
    pub fn commit_packed_slot_step(
        &mut self,
        id: StepId,
        done: &[RankCompletion; DP_OWNERS],
    ) -> Result<()> {
        self.commit_packed_slot_step_checked(id, Some(done))
    }

    /// R2 E-19: commit this rank's own drained completion of `id`; the
    /// coordinator's planner checks all eight against the plan (as the
    /// receipt-only graph commit, `CommitOwn`).
    pub fn commit_packed_slot_step_own(&mut self, id: StepId) -> Result<()> {
        self.commit_packed_slot_step_checked(id, None)
    }

    fn commit_packed_slot_step_checked(
        &mut self,
        id: StepId,
        done: Option<&[RankCompletion; DP_OWNERS]>,
    ) -> Result<()> {
        self.owner.check()?;
        let state = self.slot_epoch.as_mut().ok_or("Pro packed slot epoch is inactive")?;
        let packed = state.packed.as_mut().ok_or("Pro packed slot epoch is inactive")?;
        let (plan, local) = packed.pending.as_ref()
            .filter(|(plan, _)| self.healthy && plan.id == id)
            .ok_or("Pro packed slot step has no local drained completion")?;
        if let Some(done) = done {
            validate_packed_commit(plan, local, done)?;
        }
        self.healthy = false;
        packed.pages.commit_drained(local)?;
        if state.graph_owns_compression {
            advance_graph_slot_cursors(&mut state.slots, local);
        }
        packed.pending = None;
        self.healthy = true;
        Ok(())
    }

    pub fn retire_slot_requests(
        &mut self,
        step: StepId,
        retiring: &[(RequestId, SlotId)],
    ) -> Result<()> {
        self.owner.check()?;
        let state = self
            .slot_epoch
            .as_mut()
            .ok_or("Pro slot epoch is inactive")?;
        if !self.healthy
            || self.packed_backend.as_ref().is_some_and(|backend| backend.graph_raw_state)
            || state.prepared.is_some()
            || state.packed_waiting_for_commit()
            || step.epoch != self.epoch
            || step.ordinal != state.last_step
            || retiring.is_empty()
            || retiring.len() > state.slots.len()
        {
            return Err("Pro slot retirement requires a drained local epoch".into());
        }
        check_retirement(&state.slots, self.rank.rank(), retiring)?;
        if let Some(packed) = &mut state.packed {
            self.healthy = false;
            for (request, slot) in retiring {
                packed.retire_request(*request, *slot)?;
            }
            self.healthy = true;
        }
        for (_, slot) in retiring {
            state.slots[slot.index].request = None;
        }
        Ok(())
    }

    /// Prefix cache: release the matches of `requests`, cancelled before their first prefill
    /// step ran on this owner (so no slot retirement reaches it). Call between steps, as
    /// [`Self::match_prefix`]; nothing to do with the cache off.
    pub fn release_prefix_matches(&mut self, requests: &[RequestId]) -> Result<()> {
        self.owner.check()?;
        let epoch = self.epoch;
        let state = self.slot_epoch.as_mut().ok_or("Pro slot epoch is inactive")?;
        release_unstarted(&state.slots, state.packed.as_mut(), epoch, requests)
    }

    /// Prefix cache: match a request's prompt in this owner's
    /// prefix-cache tree and lock the hit before the request is admitted.
    /// Returns the 256-aligned hit length (0 on a miss or with the cache off) and its last part
    /// that came from the host tier.
    pub fn match_prefix(&mut self, request: RequestId, salt: Option<&str>, prompt: &[u32]) -> Result<(usize, usize)> {
        self.owner.check()?;
        let packed = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut())
            .ok_or("Pro prefix match needs a packed slot epoch")?;
        let Some(cache) = packed.prefix_cache.as_mut() else {
            return Ok((0, 0));
        };
        if request.epoch != self.epoch {
            return Err("Pro prefix match for another epoch".into());
        }
        // A host-tier hit is loaded back before the prefill,
        // so it counts like a device hit.
        let hit = cache.admit(request.ordinal, salt, prompt, &mut packed.pages)?;
        Ok(((hit.device_len + hit.host_len) as usize, hit.host_len as usize))
    }

    /// Prefix cache: the hit [`Self::match_prefix`] would give each waiting request's prompt
    /// now (0 with the cache off), refreshing its recency; nothing is locked or loaded.
    pub fn look_up_prefixes<'a>(&mut self, waiting: impl IntoIterator<Item = (Option<&'a str>, &'a [u32])>) -> Result<Vec<usize>> {
        self.owner.check()?;
        let packed = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut())
            .ok_or("Pro prefix lookup needs a packed slot epoch")?;
        match packed.prefix_cache.as_mut() {
            Some(cache) => Ok(cache.look_up(waiting, &mut packed.pages)?),
            None => Ok(waiting.into_iter().map(|_| 0).collect()),
        }
    }

    /// Prefix cache: open a wave of [`Self::match_prefix`] calls whose host-tier load-backs
    /// [`Self::finish_prefix_match_wave`] issues together.
    pub fn begin_prefix_match_wave(&mut self) {
        if let Some(cache) = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut()).and_then(|packed| packed.prefix_cache.as_mut()) {
            cache.begin_match_wave();
        }
    }

    /// Prefix cache: issue the load-backs of the wave [`Self::begin_prefix_match_wave`] opened.
    pub fn finish_prefix_match_wave(&mut self) -> Result<()> {
        match self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut()).and_then(|packed| packed.prefix_cache.as_mut()) {
            Some(cache) => cache.finish_match_wave(),
            None => Ok(()),
        }
    }

    /// `/flush_cache` on this owner's tree (no request live): `device`,
    /// `host` or `all` (the disk tier is never flushed). `Busy` when copies
    /// were still in flight after the wait (nothing evicted).
    pub fn flush_prefix_cache(&mut self, tier: &str) -> Result<crate::pro_prefix_cache::FlushOutcome> {
        self.owner.check()?;
        let packed = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut())
            .ok_or("Pro flush_cache needs a packed slot epoch")?;
        let cache = packed.prefix_cache.as_mut().ok_or("Pro flush_cache needs the prefix cache (IG_PRO_PREFIX_CACHE=1)")?;
        let (device, host) = match tier {
            "device" => (true, false),
            "host" => (false, true),
            "all" => (true, true),
            other => return Err(format!("Pro has no {other} cache tier to flush").into()),
        };
        Ok(cache.flush(device, host, &mut packed.pages)?)
    }

    /// This owner's write-throughs and disk backups in flight, advanced for
    /// at most `wait` with no request live (see
    /// [`crate::pro_prefix_cache::ProPrefixCache::settle_backups`]). Returns
    /// the write-throughs and disk backups still in flight; `(0, 0)` with the
    /// cache off or without a host tier.
    pub fn settle_prefix_backups(&mut self, wait: std::time::Duration) -> Result<(usize, usize)> {
        self.owner.check()?;
        let Some(packed) = self.slot_epoch.as_mut().and_then(|state| state.packed.as_mut()) else {
            return Ok((0, 0));
        };
        let Some(cache) = packed.prefix_cache.as_mut() else {
            return Ok((0, 0));
        };
        Ok(cache.settle_backups(&mut packed.pages, wait)?)
    }

    /// Form B: where the worker notes what a request committed before its
    /// retirement (also inside a B32 episode), so the retirement inserts it
    /// into the tree. `None` with the cache off.
    pub fn prefix_finished_sink(&self) -> Option<super::packed_slots::FinishedSink> {
        let packed = self.slot_epoch.as_ref()?.packed.as_ref()?;
        packed.prefix_cache.is_some().then(|| std::sync::Arc::clone(&packed.finished))
    }

    /// The long prefix cache: where each completed step of a graph or verify episode notes
    /// whether the long region holds every resident's next steps (also inside a B32 episode),
    /// for the worker to report with the completion. `None` without the long prefix cache.
    pub fn long_room_flag(&self) -> Option<super::packed_slots::LongRoomFlag> {
        let packed = self.slot_epoch.as_ref()?.packed.as_ref()?;
        (packed.prefix_cache.is_some() && packed.pages.long_prefix_cache())
            .then(|| std::sync::Arc::clone(&packed.long_room))
    }

    /// Where each completed step of a graph or verify episode notes the owner's KV pages in use
    /// (also inside a B32 episode), for the worker to report with the completion.
    pub fn kv_used_note(&self) -> Option<super::packed_slots::KvUsed> {
        Some(std::sync::Arc::clone(&self.slot_epoch.as_ref()?.packed.as_ref()?.kv_used))
    }

    /// This owner's KV pages in use by requests and in total, now; `None` outside a packed epoch.
    pub fn kv_pages(&self) -> Option<(usize, usize)> {
        let packed = self.slot_epoch.as_ref()?.packed.as_ref()?;
        Some((super::packed_slots::kv_pages_used(&packed.pages, packed.prefix_cache.as_ref()), packed.pages.kv_pages()))
    }

    /// Form B: note a finished request's committed tokens (see
    /// [`Self::prefix_finished_sink`]). Ignored with the cache off.
    pub fn note_finished_tokens(
        &mut self, request: RequestId, salt: Option<String>, tokens: Vec<u32>, prompt_len: usize,
    ) -> Result<()> {
        if let Some(sink) = self.prefix_finished_sink() {
            Self::note_finished(&sink, request, salt, tokens, prompt_len)?;
        }
        Ok(())
    }

    /// Form B: the owner's prefix-cache counters (cumulative), for the
    /// serving front end; `None` with the cache off.
    pub fn prefix_cache_stats(&mut self) -> Option<serde_json::Value> {
        let packed = self.slot_epoch.as_mut()?.packed.as_mut()?;
        let held_locks = packed.prefix_cache.as_mut()?.held_locks();
        let cache = packed.prefix_cache.as_ref()?;
        let stats = cache.stats();
        let (tree_full, tree_swa) = cache.tree_tokens();
        let (host_hit_tokens, backup_tokens, backup_bytes, load_back_bytes) = cache.host_counters();
        let (disk_prefetched, disk_unfulfilled, disk_backup_pages) = cache.disk_counters();
        let mut json = serde_json::json!({
            "host_hit_tokens": host_hit_tokens, "host_backup_tokens": backup_tokens,
            "host_backup_bytes": backup_bytes, "host_load_back_bytes": load_back_bytes,
            "disk_prefetched_tokens": disk_prefetched, "disk_prefetch_unfulfilled_tokens": disk_unfulfilled,
            "disk_backup_pages": disk_backup_pages,
            "evictions": stats.evictions, "evicted_full_tokens": stats.evicted_full_tokens,
            "evicted_swa_tokens": stats.evicted_swa_tokens, "evict_ns": stats.evict_ns,
            "finish_skips": stats.finish_skips,
            "checkpoints": stats.checkpoints.checkpoints,
            "checkpoint_page_skips": stats.checkpoints.checkpoint_page_skips,
            "checkpoint_window_skips": stats.checkpoints.checkpoint_window_skips,
            "checkpoint_state_skips": stats.checkpoints.checkpoint_state_skips,
            "finish_tombstone_skips": stats.checkpoints.finish_tombstone_skips,
            "finish_tombstone_lost": stats.checkpoints.finish_tombstone_lost,
            "finish_skip_cursor_ahead": stats.checkpoints.finish_skip_cursor_ahead,
            "finish_skip_cursor_behind": stats.checkpoints.finish_skip_cursor_behind,
            "finish_skip_pages": stats.checkpoints.finish_skip_pages,
            "finish_skip_protected": stats.checkpoints.finish_skip_protected,
            "finish_skip_ahead_rows": stats.checkpoints.finish_skip_ahead_rows,
            "finish_skip_ahead_max": stats.checkpoints.finish_skip_ahead_max,
            "finish_ahead_inserts": stats.checkpoints.finish_ahead_inserts,
            "admit_ns": stats.admit_ns, "finish_ns": stats.finish_ns, "release_ns": stats.release_ns,
            "checkpoint_ns": stats.checkpoint_ns, "check_events_ns": stats.check_events_ns,
            "ensure_room_ns": stats.ensure_room_ns,
            "long_evictions": stats.long_evictions, "long_evicted_full_tokens": stats.long_evicted_full_tokens,
            "long_free_pages": packed.pages.long_available(),
            "extra_swa_reclaims": packed.pages.extra_reclaims(),
            "tree_full_tokens": tree_full, "tree_swa_tokens": tree_swa,
            "held_locks": held_locks, "waiting_pins": packed.pages.waiting_pins(),
        });
        // A second object: one `json!` of every counter passes the macro's recursion limit.
        let loads = serde_json::json!({
            "host_load_starts": stats.loads.load_starts,
            "host_load_wait_ns": stats.loads.load_wait_ns,
            "host_load_no_slot_matches": stats.loads.no_slot_matches,
            "host_load_probes": stats.loads.probes,
            "host_load_lent_short_pages": stats.loads.lent_short_pages,
            "host_load_lent_long_pages": stats.loads.lent_long_pages,
            "host_load_room_evicted_full_tokens": stats.loads.room_evicted_full_tokens,
            "host_load_no_room": stats.loads.no_room,
            "host_load_probe_mismatches": stats.loads.probe_mismatches,
            "host_load_start_probes": stats.loads.start_probes,
            "host_load_late_starts": stats.loads.late_starts,
            "host_load_room_ns": stats.loads.room_ns,
            "host_load_room_wait_ns": stats.loads.room_wait_ns,
        });
        if let (Some(all), serde_json::Value::Object(loads)) = (json.as_object_mut(), loads) {
            all.extend(loads);
        }
        Some(json)
    }

    /// Form B: the prefix-cache tree's locks (0 when every request retired).
    pub fn prefix_cache_locks(&mut self) -> Option<usize> {
        let packed = self.slot_epoch.as_mut()?.packed.as_mut()?;
        packed.prefix_cache.as_mut().map(|cache| cache.held_locks())
    }

    /// Form B: record one finished request in a [`super::packed_slots::FinishedSink`].
pub fn note_finished(
    sink: &super::packed_slots::FinishedSink, request: RequestId, salt: Option<String>, tokens: Vec<u32>, prompt_len: usize,
) -> Result<()> {
    if prompt_len == 0 || prompt_len > tokens.len() {
        return Err("Pro finished tokens do not hold their prompt".into());
    }
    sink.lock().unwrap_or_else(|e| e.into_inner())
        .insert(request.ordinal, super::packed_slots::FinishedTokens { tokens, prompt_len, salt });
    Ok(())
}

/// The caller launches only after all eight owners prepared the same plan.
    /// Any failure after launch poisons this cohort. A completion is drained.
    fn embed_packed_decode_residuals(
        &self,
        tokens: &[i32],
        rows: &[Range<usize>],
    ) -> Result<Vec<ProBf16Activation>> {
        let count = MAX_PLANNER_SLOTS_PER_OWNER;
        if tokens.len() != count || rows.len() != count
            || rows.iter().enumerate().any(|(index, range)| {
                *range != (index * HC_ROW_BYTES..(index + 1) * HC_ROW_BYTES)
            })
        {
            return Err("Pro packed embedding requires one row per B32 decode slot".into());
        }
        let packed = self.embed_residual(tokens)?;
        check_packed_residual_buffer(&self.owner, &packed, count * HC_ROW_BYTES)?;
        let mut result = (0..count)
            .map(|_| Ok(ProBf16Activation {
                data: allocate(&self.owner, HC_ROW_BYTES)?,
                rows: 1,
                cols: HC_COLS,
                owner: self.owner.child(),
            }))
            .collect::<Result<Vec<_>>>()?;
        let copied = result.iter_mut().zip(rows).try_for_each(|(output, range)| {
            ig_kernels::copy_d2d_async(&mut output.data, 0, packed.buffer(), range.start, HC_ROW_BYTES)
        });
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;
        Ok(result)
    }

    /// Varlen prefill: embed every span's tokens with one gather and one HC4
    /// broadcast over the rank's whole token array, then give each span its rows.
    fn embed_spans_once(&self, tokens: &[i32], ranges: &[Range<usize>]) -> Result<Vec<ProBf16Activation>> {
        let packed = self.embed_residual(tokens)?;
        let mut result = ranges.iter()
            .map(|range| Ok(ProBf16Activation {
                data: allocate(&self.owner, range.len() * HC_ROW_BYTES)?,
                rows: range.len(),
                cols: HC_COLS,
                owner: self.owner.child(),
            }))
            .collect::<Result<Vec<_>>>()?;
        let copied = result.iter_mut().zip(ranges).try_for_each(|(output, range)| {
            ig_kernels::copy_d2d_async(&mut output.data, 0, packed.buffer(), range.start * HC_ROW_BYTES,
                range.len() * HC_ROW_BYTES)
        });
        // The packed owner drops below: drain the copies first (one drain a step, not a span).
        let drained = ig_kernels::sync_per_thread();
        copied?;
        drained?;
        Ok(result)
    }

    pub fn launch_slot_step(
        &mut self,
        id: StepId,
        witness: bool,
    ) -> Result<(RankCompletion, Option<Value>)> {
        let (completion, witness, _) = self.launch_slot_step_with_timing(id, witness, false)?;
        Ok((completion, witness))
    }

    pub fn launch_slot_step_with_timing(
        &mut self,
        id: StepId,
        witness: bool,
        timing: bool,
    ) -> Result<(RankCompletion, Option<Value>, Option<Value>)> {
        self.launch_slot_step_impl(id, witness, timing, None)
    }

    pub fn launch_slot_step_for_quality(
        &mut self,
        id: StepId,
        target: i32,
    ) -> Result<(RankCompletion, Value)> {
        let mut evidence = Value::Null;
        let (completion, _, _) =
            self.launch_slot_step_impl(id, false, false, Some((target, &mut evidence)))?;
        Ok((completion, evidence))
    }

    fn begin_b32_graph_witness(&mut self, id: StepId, live: bool) -> Result<(SlotEpoch, Arc<RankLocalStepPlan>)> {
        self.owner.check()?;
        let state = self.slot_epoch.as_ref().ok_or("Pro slot epoch is inactive")?;
        let padded = live && self.packed_backend.as_ref().is_some_and(|backend| backend.b32_padding);
        let prepared = state.prepared.as_ref().filter(|step| {
            self.healthy && step.rank_local && step.plan.id == id
                && (if padded { self.live_decode_bucket(&step.plan).is_some() } else { step.plan.full_decode_b32(self.max_context) })
        }).ok_or("Pro B32 full graph requires a prepared rank-local decode")?;
        if state.graph_owns_compression || state.packed.is_none() || !self.packed_backend.as_ref()
            .is_some_and(|backend| backend.graph_raw_state)
        {
            return Err("Pro B32 graph requires its dedicated prefill epoch".into());
        }
        let plan = Arc::clone(&prepared.plan);
        let mut state = self.slot_epoch.take().expect("validated graph witness epoch");
        self.healthy = false;
        state.graph_owns_compression = true;
        state.prepared = None;
        Ok((state, plan))
    }

    /// Capture the padded B32 executable before accepting any slot traffic.
    pub fn prime_b32_slot_graph(&mut self, assets: super::b32_graph::B32GraphAssets<'_>) -> Result<StepId> {
        self.owner.check()?;
        let state = self.slot_epoch.take().ok_or("Pro B32 startup capture needs a slot epoch")?;
        let step = StepId { epoch: self.epoch, ordinal: 0 };
        let result = (|| {
            if !self.healthy || state.last_step != 0 || state.prepared.is_some()
                || state.graph_owns_compression || state.packed_in_flight()
            {
                return Err("Pro B32 startup capture cannot follow a request plan".into());
            }
            let packed = state.packed.as_ref().ok_or("Pro B32 startup capture needs empty packed pages")?;
            self.capture_empty_b32_graph(&packed.pages, step, &assets)
        })();
        self.slot_epoch = Some(state);
        self.healthy = result.is_ok();
        result?;
        Ok(step)
    }

    /// A bounded witness for the aligned first decode after C256 prefill.
    pub fn launch_slot_b32_graph_witness(
        &mut self,
        id: StepId,
        assets: super::b32_graph::B32GraphAssets<'_>,
    ) -> Result<RankCompletion> {
        let (mut state, plan) = self.begin_b32_graph_witness(id, false)?;
        let packed = state.packed.as_mut().expect("validated graph witness pages");
        let owner = self.rank.rank();
        let result = (|| {
            packed.pages.mark_dispatched(id)?;
            let completion = self.with_b32_graph_witness(&mut packed.pages, &plan, assets, false,
                |graph, _| {
                    crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
                    let tokens = unsafe { graph.replay(None)? };
                    graph_slot_completion(&plan, owner, tokens)
                })?;
            let retained = RankCompletion { sequences: completion.sequences.clone(), ..completion };
            packed.pending = Some((plan, retained));
            Ok(completion)
        })();
        self.slot_epoch = Some(state);
        self.healthy = result.is_ok();
        result
    }

    /// Keep one capture bound until the coordinator commits the last FULL step.
    /// Cache writes and graph metadata are scoped to the worker thread.
    pub fn run_slot_b32_graph_epoch(
        &mut self,
        id: StepId,
        assets: super::b32_graph::B32GraphAssets<'_>,
        arm_before_replay: bool,
        exchange: impl FnMut(B32WitnessEvent<'_>) -> Result<B32WitnessCommand>,
    ) -> Result<()> {
        self.run_slot_b32_graph_loop(id, assets, false, arm_before_replay, None, exchange)
    }

    pub fn run_slot_b32_mixed_epoch(
        &mut self,
        id: StepId,
        assets: super::b32_graph::B32GraphAssets<'_>,
        exchange: impl FnMut(B32WitnessEvent<'_>) -> Result<B32WitnessCommand>,
    ) -> Result<()> {
        self.run_slot_b32_graph_loop(id, assets, true, false, None, exchange)
    }

    /// Begin one live FULL episode from a fully prepared eager plan. The
    /// worker restores eager authority on a digest-bound finish after commit.
    pub fn run_slot_b32_live_epoch(
        &mut self,
        id: StepId,
        assets: super::b32_graph::B32GraphAssets<'_>,
        arm_before_replay: bool,
        exchange: impl FnMut(B32WitnessEvent<'_>) -> Result<B32WitnessCommand>,
    ) -> Result<()> {
        // R2 D-3b: the MTP verify graph replaces the B32 buckets when resident.
        if self.b32_verify_bucket.is_some() {
            return self.run_slot_verify_live_epoch(id, arm_before_replay, exchange);
        }
        self.reseed_prepared_b32_raw(id)?;
        let first = self.slot_epoch.as_ref().and_then(|state| state.prepared.as_ref())
            .ok_or("Pro B32 live start lost its prepared plan")?;
        let reuse = self.b32_journal_buffers.take();
        let journal = B32LiveJournal::new(self, &first.plan, self.rank.rank(), reuse)?;
        self.packed_backend.as_mut().ok_or("Pro B32 live packed backend is absent")?.graph_raw_state = true;
        self.run_slot_b32_graph_loop(id, assets, false, arm_before_replay, Some(journal), exchange)
    }

    fn run_slot_b32_graph_loop(
        &mut self,
        id: StepId,
        assets: super::b32_graph::B32GraphAssets<'_>,
        eager_handoff: bool,
        arm_before_replay: bool,
        mut live: Option<B32LiveJournal>,
        mut exchange: impl FnMut(B32WitnessEvent<'_>) -> Result<B32WitnessCommand>,
    ) -> Result<()> {
        let (mut state, first) = self.begin_b32_graph_witness(id, live.is_some())?;
        let packed = state.packed.as_mut().expect("validated graph witness pages");
        let super::packed_slots::PackedEpoch { pages: packed_pages, prefix_cache, long_room, kv_used, .. } = packed;
        let owner = self.rank.rank();
        let context = self.max_context;
        let result = (|| {
            packed_pages.mark_dispatched(id)?;
            self.with_b32_graph_witness(packed_pages, &first, assets, live.is_some(),
                |graph, pages| {
                    let mut plan = Arc::clone(&first);
                    let mut replays = 1;
                    let mut index_history = None;
                    let mut private_future: Option<Box<DecodeFuture>> = None;
                    if arm_before_replay
                        && !matches!(exchange(B32WitnessEvent::Armed(id))?,
                                    B32WitnessCommand::Launch(step) if step == id)
                    {
                        return Err("Pro resident FULL release differs from its captured step".into());
                    }
                    crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
                    let mut tokens = unsafe { graph.replay(None)? };
                    loop {
                        let local = graph_slot_completion(&plan, owner, tokens)?;
                        super::packed_slots::note_long_room(pages, prefix_cache.as_mut(), long_room)?;
                        kv_used.store(super::packed_slots::kv_pages_used(pages, prefix_cache.as_ref()), std::sync::atomic::Ordering::SeqCst);
                        let wait = graph.take_overlap_wait();
                        let completed = if let Some(wait) = wait.as_ref() {
                            B32WitnessEvent::CompletedWithOverlap { completion: &local, wait }
                        } else {
                            B32WitnessEvent::Completed(&local)
                        };
                        let B32WitnessCommand::Commit(done) = exchange(completed)? else {
                            return Err("Pro resident FULL requires eight completions before the next step".into());
                        };
                        validate_packed_commit(&plan, &local, &done)?;
                        if let Some(future) = private_future.take() {
                            // Both launches are already ordered on device. Do
                            // not advance the worker cursor until all ranks
                            // submitted validated producer completions.
                            let next = Arc::new(future.resolve(&plan, &done, context)?);
                            let journal = live.as_mut().ok_or("Pro overlap has no live C4 journal")?;
                            let lane_rows = journal.stage(&local)?;
                            if !lane_rows.is_empty() {
                                journal.append_queued(graph, plan.id, &lane_rows)?;
                            }
                            pages.commit_prior_decode(&local)?;
                            advance_graph_slot_cursors(&mut state.slots, &local);
                            let mut launch = exchange(B32WitnessEvent::CommittedWithFuture {
                                producer: plan.id, next: &next,
                            })?;
                            let mut allowed = None;
                            if let B32WitnessCommand::PrepareFutureContinuation(id, proposed) = launch {
                                if id != next.id || replays + 2 > B32_LIVE_MAX_REPLAYS {
                                    return Err("Pro overlap continuation exceeds its dispatched successor".into());
                                }
                                let fits = pages.decode_future_fits(&next, &proposed)?;
                                launch = exchange(B32WitnessEvent::PreparedWithFuture {
                                    step: next.id, future: &proposed, fits,
                                })?;
                                if fits {
                                    allowed = Some(proposed);
                                }
                            }
                            tokens = match launch {
                                B32WitnessCommand::CollectFuture(id) if id == next.id =>
                                    graph.finish_future(next.id, next.ranks[owner].sequences.len())?,
                                B32WitnessCommand::ContinueFuture(id, future) if id == next.id
                                    && allowed.as_deref() == Some(&*future) =>
                                {
                                    crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
                                    let tokens = unsafe { graph.extend_future(&next, &future, pages)? };
                                    private_future = Some(future);
                                    tokens
                                }
                                _ => return Err("Pro overlap successor delivery is out of order".into()),
                            };
                            state.last_step = next.id.ordinal;
                            replays += 1;
                            plan = next;
                            continue;
                        }
                        if eager_handoff && replays == 4 {
                            for (_, map) in pages.b32_decode_rows(plan.id)? {
                                if map.writes(CachePool::C4) != (FULL_PREFILL_PROMPT / 4..FULL_PREFILL_PROMPT / 4 + 1) {
                                    return Err("Pro B32 eager witness did not complete its index window".into());
                                }
                            }
                            index_history = Some(graph.snapshot_c4_index()?);
                        }
                        if let Some(journal) = live.as_mut() {
                            journal.drain(graph)?;
                            let lane_rows = journal.stage(&local)?;
                            if !lane_rows.is_empty() {
                                graph.append_c4_journal(plan.id, &mut journal.index, &lane_rows)?;
                            }
                        }
                        let rows = (eager_handoff && replays == MIXED_WITNESS_REPLAYS)
                            .then(|| B32EagerHandoff::committed_rows(pages, plan.id, Some(MIXED_WITNESS_END)))
                            .transpose()?;
                        let live_rows = live.is_some()
                            .then(|| B32EagerHandoff::committed_rows(pages, plan.id, None))
                            .transpose()?;
                        pages.commit_drained(&local)?;
                        advance_graph_slot_cursors(&mut state.slots, &local);
                        let (next, proposed) = match exchange(B32WitnessEvent::Committed(plan.id))? {
                            B32WitnessCommand::Prepare(next)
                                if (!eager_handoff || replays < MIXED_WITNESS_REPLAYS)
                                    && (live.is_none() || replays < B32_LIVE_MAX_REPLAYS) => (next, None),
                            B32WitnessCommand::PrepareOverlap(next, future)
                                if live.is_some() && replays + 2 <= B32_LIVE_MAX_REPLAYS =>
                                (next, Some(future)),
                            B32WitnessCommand::Finish if !eager_handoff && live.is_none() => return Ok((None, None)),
                            B32WitnessCommand::FinishWithEagerHandoff if live.is_some() => {
                                let rows = live_rows.ok_or("Pro B32 live handoff page rows are absent")?;
                                return Ok((None, Some((plan.id, rows))));
                            }
                            B32WitnessCommand::FinishWithEagerHandoff if eager_handoff => {
                                let rows = rows.ok_or("Pro B32 eager witness requires five committed replays")?;
                                let c4_index = index_history.take().ok_or("Pro B32 eager index history is absent")?;
                                return Ok((Some(B32EagerHandoff { step: plan.id, rows, c4_index }), None));
                            }
                            _ => return Err("Pro resident FULL expects a fresh plan or finish".into()),
                        };
                        prepare_graph_replay(&state.slots, pages, prefix_cache.as_mut(), &plan, &done, &next, owner, context)?;
                        state.last_step = next.id.ordinal;
                        let permit = if let Some(future) = proposed.as_ref() {
                            pages.decode_future_fits(&next, future)?
                        } else {
                            false
                        };
                        let prepared = if let Some(future) = proposed.as_deref() {
                            B32WitnessEvent::PreparedWithFuture { step: next.id, future, fits: permit }
                        } else {
                            B32WitnessEvent::Prepared(next.id)
                        };
                        let launch = exchange(prepared)?;
                        pages.mark_dispatched(next.id)?;
                        tokens = match launch {
                            B32WitnessCommand::Launch(id) if id == next.id =>
                                { crate::real::pro_megamoe_runtime::ensure_decode_layout()?; unsafe { graph.replay(Some((pages, &next)))? } },
                            B32WitnessCommand::LaunchWithFuture(id, future) if id == next.id
                                && permit && proposed.as_deref() == Some(&*future) =>
                            {
                                crate::real::pro_megamoe_runtime::ensure_decode_layout()?;
                                let tokens = unsafe { graph.enqueue_pair(&next, &future, pages, false)? };
                                private_future = Some(future);
                                tokens
                            }
                            _ => return Err("Pro resident FULL launch differs from the prepared step".into()),
                        };
                        replays += 1;
                        plan = next;
                    }
                })
        })().and_then(|(handoff, live_rows)| {
            if let Some(handoff) = handoff {
                handoff.restore(self)?;
                state.graph_owns_compression = false;
            }
            if let Some((step, rows)) = live_rows {
                // B-1: the eager handoff restores 61 layers x 32 slots of
                // compressor and BF16 index state with many small eager ops on
                // this thread's stream; recycle their temporaries and drain once.
                let journal = live.take().ok_or("Pro B32 live index journal is absent")?;
                let pool = (std::env::var("IG_PRO_EAGER_POOL").as_deref() != Ok("0"))
                    .then(ig_kernels::device_pool::enter);
                let relaxed = pool.is_some().then(ig_kernels::device_pool::relaxed);
                journal.restore(self, step, rows, None)?;
                crate::real::pro_compressor::log_handoff("restore");
                if let Some(relaxed) = relaxed {
                    relaxed.finish()?;
                }
                drop(pool);
                state.graph_owns_compression = false;
                self.park_b32_live_graph(step)?;
            }
            Ok(())
        });
        self.slot_epoch = Some(state);
        self.healthy = result.is_ok();
        result
    }

    fn launch_slot_step_impl(
        &mut self,
        id: StepId,
        witness: bool,
        timing: bool,
        quality: Option<(i32, &mut Value)>,
    ) -> Result<(RankCompletion, Option<Value>, Option<Value>)> {
        self.owner.check()?;
        refresh_v8_diag_toggle();
        let prefill_backend = self.packed_bf16_prefill_backend();
        let variable = self.variable_full_prefill_enabled();
        let state = self
            .slot_epoch
            .as_mut()
            .ok_or("Pro slot epoch is inactive")?;
        if !self.healthy
            || state
                .prepared
                .as_ref()
                .is_none_or(|step| step.plan.id != id)
        {
            return Err("Pro slot step is not prepared for launch".into());
        }
        if self.packed_backend.as_ref().is_some_and(|backend| backend.graph_raw_state)
            && state.prepared.as_ref().expect("validated slot step").plan.mode == RankLocalMode::Decode
        {
            return Err("Pro graph epoch must launch FULL decode through its graph inlet".into());
        }
        // Long geometry: this owner's eager step binds the long instances when one of its spans
        // ends past the short context, the short ones otherwise.
        if let Some(backend) = self.packed_backend.as_ref().filter(|backend| backend.runtime.long_geometry_loaded()) {
            let plan = &state.prepared.as_ref().expect("validated slot step").plan;
            let long = plan.ranks[self.rank.rank()].sequences.iter()
                .any(|span| span.positions.end > crate::pro_geometry::SHORT_MAX_CONTEXT);
            backend.runtime.set_step_geometry(if long {
                crate::real::pro_packed_attention::AttentionGeometry::Long
            } else {
                crate::real::pro_packed_attention::AttentionGeometry::Short
            })?;
        }
        if timing {
            let step = state.prepared.as_ref().expect("validated slot step");
            let regular_decode = !step.rank_local && step.plan.mode == RankLocalMode::Decode;
            let wide_prefill = step.rank_local && prefill_backend.is_some()
                && step.plan.rank_modes.iter().zip(&step.plan.ranks).any(|(phase, rank)| {
                    *phase == Some(Phase::Prefill) && (matches!(rank.tokens.len(), MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS | FULL_PREFILL_PROMPT)
                        || (variable && (packed_ffn_aggregate_admitted(rank.tokens.len())
                            || big_packed_ffn_aggregate_admitted(rank.tokens.len())
                            || long_packed_ffn_aggregate_admitted(rank.tokens.len()))))
                });
            if witness || state.packed.is_none() || self.packed_experts.is_none()
                || !(regular_decode || wide_prefill)
            {
                return Err("Pro timing requires packed MegaMoE decode or wide prefill without KV witnesses".into());
            }
        }
        if let Some((target, _)) = &quality {
            let step = state.prepared.as_ref().expect("validated slot step");
            let mut local = step.plan.ranks[self.rank.rank()].sequences.iter();
            let span = local.next().ok_or("Pro quality target has no local request")?;
            let expected_phase = match span.positions.end {
                8192 => step.rank_local && step.plan.mode == RankLocalMode::Prefill
                    && ((span.positions.start == 8064 && prefill_backend.is_some())
                        || (span.positions.start == 0 && prefill_backend == Some(full_prefill::BACKEND))),
                8193..=8194 => !step.rank_local && step.plan.mode == RankLocalMode::Decode,
                _ => false,
            };
            if !expected_phase || self.max_context != 9472
                || state.packed.is_none() || self.packed_experts.is_none()
                || local.next().is_some() || !span.sample || span.slot.index != 0
                || !(0..129280).contains(target)
            {
                return Err("Pro quality trace requires one sampled packed 8K request per owner".into());
            }
        }
        if self.packed_backend.as_ref().is_some_and(|backend| backend.graph_raw_state) {
            let plan = &state.prepared.as_ref().expect("validated graph witness step").plan;
            let owner = self.rank.rank();
            let spans = &plan.ranks[owner].sequences;
            if plan.rank_modes[owner] == Some(Phase::Decode)
                || spans.iter().any(|span| span.positions != (0..FULL_PREFILL_PROMPT))
            {
                return Err("B32 graph witness requires aligned eager prefill before graph-only decode".into());
            }
        }
        let mut timing = timing.then(DecodeTiming::new).transpose()?;
        let PreparedStep { plan, sizes, rank_local, head_rows, .. } =
            state.prepared.take().expect("validated slot step");
        self.healthy = false;
        if let Some(packed) = &mut state.packed {
            packed.pages.mark_dispatched(id)?;
        }
        let wide_packed = state.slots.len() > MAX_SLOTS_PER_OWNER;
        let owner = self.rank.rank();
        let batch = &plan.ranks[owner];
        let batch_rows = batch.tokens.len();
        let local_phase = plan.rank_modes[owner];
        trace::begin(id, &batch.tokens, batch.sequences.first(),
            !rank_local && timing.is_none() && local_phase == Some(Phase::Prefill))?;
        let sparse_prefill = rank_local && local_phase == Some(Phase::Prefill);
        // The M8192 full prefill takes the official prompt's 8192 rows, never a long prefill
        // block's (a long-geometry step of 8192 rows runs the varlen block on the long instance).
        let full_prefill_rank = sparse_prefill && official_full_prefill_rank(local_phase, batch)
            && prefill_backend == Some(full_prefill::BACKEND);
        // R3 hybrid prefill: MegaMoE is one collective over the eight ranks, so the W4A4 session
        // serves a step only when every rank runs the M8192 full prefill in it; mixed steps (idle
        // or decoding peers on the W4A8 packed path) keep W4A8 everywhere. Every rank derives
        // the same answer from the global plan.
        let all_full_prefill = rank_local && prefill_backend == Some(full_prefill::BACKEND)
            && plan.rank_modes.iter().zip(&plan.ranks).all(|(phase, rank)| official_full_prefill_rank(*phase, rank));
        if let Some(runtime) = self.packed_experts.as_mut() {
            runtime.set_hybrid_step(all_full_prefill);
            // R3 online expert balance: every rank is at this step boundary with the same plan.
            runtime.balance_step(all_full_prefill, &self.transport)?;
        }
        // R3 9.25: the same steps run the FlashMLA fused attention (WQ_B / WoA switched in
        // place); every other eager step restores the natural layout first.
        // With the faster layout switch, the routed gate/up layout this step needs (W4A4 for an
        // all-full-prefill step, W4A8 otherwise) switches here too, inside the same drains;
        // the legacy switch converts it lazily at the first MegaMoE call.
        if crate::real::pro_layout_switch::fast()? {
            use crate::real::pro_megamoe_runtime::ProMegaMoeMode;
            let hybrid = if all_full_prefill { ProMegaMoeMode::W4A4 } else { ProMegaMoeMode::W4A8 };
            crate::real::pro_megamoe_runtime::switch_layouts(all_full_prefill && full_prefill_rank, hybrid)?;
        } else {
            crate::real::pro_r3_mega::set_step(all_full_prefill && full_prefill_rank)?;
        }
        crate::real::pro_r3_fp4_sim::set_act_step(all_full_prefill && full_prefill_rank);
        let attention_backend = local_phase.map(|_| {
            if full_prefill_rank {
                full_prefill::BACKEND
            } else if sparse_prefill && variable {
                packed_slots::BF16_SPARSE_PREFILL
            } else if sparse_prefill {
                prefill_backend.unwrap_or(PAGED_EAGER_ATTENTION)
            } else {
                PAGED_EAGER_ATTENTION
            }
        });
        let mut packed_witness = (witness && state.packed.is_some() && !rank_local)
            .then(|| vec![Vec::with_capacity(self.blocks.len()); batch.sequences.len()]);
        let packed_residual_layout = self
            .packed_experts
            .as_ref()
            .map(|_| packed_residual_copy_ranges(
                batch.tokens.len(),
                batch.sequences.iter().map(|span| span.tokens.clone()),
            ))
            .transpose()?;
        // R2 E-13 (`IG_PRO_PREFILL_STEP_POOL=1`): the block cache below covers only the
        // 61 layers, so the step's metadata staging, embedding, head chains and final
        // drops still pay cudaMalloc / cudaFree (which drains the device) and a
        // cudaMemGetInfo per budget check (CUPTI: ~14 ms of host API per prefill step,
        // much of it in GPU-idle gaps). One outer scope spans the whole full-prefill
        // step; the layer scope nests inside it. Every op of the head chains drains its
        // stream, so recycled blocks keep stream order.
        // H6 (`IG_PRO_SLOT_STEP_POOL=1`): the same outer scope for every eager slot step
        // (varlen prefill, mixed, tails, eager decode). Without it the embedding's gather,
        // round and broadcast blocks, the per-span residual copies and the step's last
        // residual are allocated or dropped outside the layer scope: a cudaMalloc each, and a
        // cudaFree each (a device drain) on the host's critical path. Everything the scope
        // recycles runs on this thread's stream and drains before the step's completion.
        let _step_pool = ((full_prefill_rank
            && std::env::var("IG_PRO_PREFILL_STEP_POOL").as_deref() == Ok("1"))
            || slot_step_pool())
            .then(ig_kernels::device_pool::enter);
        let full_prefill = full_prefill_rank
            .then(|| {
                let pages = &state.packed.as_ref().ok_or("Full prefill pages are absent")?.pages;
                let backend = self.packed_backend.as_mut().ok_or("Full prefill attention is absent")?;
                let full = backend.full_prefill.as_mut().ok_or("Full prefill assets are absent")?;
                full.stage_sparse_metadata(&backend.runtime, pages, id)?;
                self.packed_experts.as_ref().ok_or("Full prefill MegaMoE is absent")?
                    .upload_full_prefill_tokens(&batch.tokens)
            })
            .transpose()?;
        let mut prefill_layers = (quality.is_some() && full_prefill.is_some())
            .then(full_prefill::PrefillTrace::default);
        let mut packed_ffn_input = None;
        let b32_ffn = self.packed_experts.is_some()
            && local_phase == Some(Phase::Decode)
            && batch_rows == super::super::pro_control_ops::FFN_RMS_B32_ROWS;
        if b32_ffn && self.b32_ffn_rms.is_none() {
            self.b32_ffn_rms = Some(ProFfnRmsB32::new(&self.owner)?);
        }
        DecodeTiming::mark(&mut timing, DecodePhase::Setup);
        let batched_embedding = self.packed_backend.as_ref().is_some_and(|backend| {
            backend.b32_attention_prepare == Some(packed_slots::B32AttentionMode::Batched)
                && b32_attention_eligible(
                    batch, local_phase, rank_local, timing.is_some(), packed_slots::B32AttentionMode::Batched,
                )
        });
        // Varlen prefill: the rank's prefill spans embed in one gather and one HC4
        // broadcast (each row is computed as before), not one gather, broadcast and drain a span.
        // Spans out of token order keep the per-span path.
        let varlen_embedding = (local_phase == Some(Phase::Prefill) && batch.sequences.len() > 1
            && crate::real::pro_packed_attention::varlen::varlen_prefill())
            .then(|| span_token_rows(batch.tokens.len(), &batch.sequences).ok())
            .flatten();
        let mut residual = if batched_embedding {
            let (_, ranges) = packed_residual_layout.as_ref()
                .ok_or("Pro B32 embedding requires the packed FFN residual layout")?;
            self.embed_packed_decode_residuals(&batch.tokens, ranges)?
        } else if let Some(ranges) = varlen_embedding {
            self.embed_spans_once(&batch.tokens, &ranges)?
        } else {
            batch.sequences.iter()
                .map(|span| self.embed_residual(&batch.tokens[span.tokens.clone()]))
                .collect::<Result<Vec<_>>>()?
        };
        // R2 D-2: a local decode batch with verify spans runs at row granularity.
        let mtp = super::nextn::mtp_enabled() && self.nextn.is_some();
        let mut verify_rows = (mtp && local_phase == Some(Phase::Decode)
            && batch.sequences.iter().any(|span| span.tokens.len() >= 2))
            .then(|| super::verify::VerifyRows::new(batch, local_phase))
            .transpose()?;
        if verify_rows.is_some() {
            if timing.is_some() || witness || quality.is_some() || head_rows.is_none() {
                return Err("Pro MTP verify runs untimed through the TP head".into());
            }
            residual = super::verify::split_rows(&self.owner, std::mem::take(&mut residual))?;
        }
        let mut full_prefill_drain = full_prefill::WaveDrain::new(full_prefill_rank);
        DecodeTiming::mark(&mut timing, DecodePhase::Embedding);
        let global_rows = plan.global_token_offsets[DP_OWNERS];
        let legacy_ep = self.packed_experts.is_none().then(|| {
            ProCollectivePlan::new(sizes, self.rank, 7168, ProCollectiveDtype::Bf16)
        }).transpose()?;
        let mut owned_pairs = 0;
        let mut megamoe_calls = 0;
        let mut layers = 0;
        let before = (self.transport.dispatch_calls, self.transport.combine_calls);
        let packed_epoch = self.slot_epoch.as_ref().and_then(|state| state.packed.as_ref());
        let select = |mode: &packed_slots::B32AttentionMode| {
            b32_attention_eligible(batch, local_phase, rank_local, timing.is_some(), *mode)
        };
        let finish_mode = self.packed_backend.as_ref().and_then(|backend| backend.b32_attention_finish).filter(select);
        let prepare_mode = self.packed_backend.as_ref().and_then(|backend| backend.b32_attention_prepare).filter(select);
        if prepare_mode.is_some() || finish_mode.is_some() {
            let positions = batch.sequences.iter()
                .map(|span| u32::try_from(span.positions.start))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let backend = self.packed_backend.as_mut().expect("B32 mode requires a packed backend");
            let prep = &self.blocks[0].attention;
            for (index, ratio) in [0, 4].into_iter().enumerate() {
                prep.stage_b32_rotary(&mut backend.b32_rotary[index], ratio, &positions)?;
            }
        }
        let mut finish_proof = Vec::new();
        let mut prepare_proof = Vec::new();
        // Full M8192 prefill: recycle per-layer device temporaries in stream
        // order instead of cudaMalloc/cudaFree (cudaFree drains the device).
        // IG_PRO_PREFILL_POOL=0 restores plain allocation.
        // C1-5: every eager slot step (decode, mixed, tails) runs on this
        // thread's stream too; IG_PRO_EAGER_POOL=0 keeps the cache to full prefill.
        let eager_pool = std::env::var("IG_PRO_EAGER_POOL").as_deref() != Ok("0");
        let prefill_pool = ((full_prefill.is_some() || eager_pool)
            && std::env::var("IG_PRO_PREFILL_POOL").as_deref() != Ok("0"))
            .then(ig_kernels::device_pool::enter);
        // Within the cached prefill, drains that only protect temporaries are
        // skipped and validation flags are checked once after the 61 layers.
        // Host reads still drain. IG_PRO_PREFILL_RELAXED=0 restores them.
        let prefill_relaxed = (prefill_pool.is_some()
            && std::env::var("IG_PRO_PREFILL_RELAXED").as_deref() != Ok("0"))
            .then(ig_kernels::device_pool::relaxed);
        // H2a: a varlen prefill step's layers keep the drains that only protect owners of
        // queued work queued (`varlen::layer_drain`); every other step drains them as before.
        let queued_layers = crate::real::pro_packed_attention::varlen::queues_layers(
            prefill_relaxed.is_some(),
            sparse_prefill,
            full_prefill.is_some(),
            verify_rows.is_some() || prepare_mode.is_some() || finish_mode.is_some(),
            packed_epoch.is_some() && self.packed_experts.is_some()
                && self.packed_backend.as_ref().is_some_and(|backend| backend.bf16_prefill.is_some())
                && crate::real::pro_packed_attention::varlen::varlen_prefill(),
            crate::real::pro_packed_attention::varlen::queued_layers_requested(),
        ).then(crate::real::pro_packed_attention::varlen::QueuedLayers::enter);
        // H1: a prefill step's rotary rows (main and compressed, per exact positions),
        // gathered and uploaded by the first layer that needs them and shared by the
        // step's later layers. Declared after the block cache scopes, so on any exit it
        // drops first and its device rows go back to the cache in stream order.
        let mut step_rotary = sparse_prefill.then(crate::real::pro_prep::ProStepRotaryRows::default);
        for (layer, block) in self.blocks.iter_mut().enumerate() {
            trace::layer(layer);
            if let Some(tokens) = &full_prefill {
                let backend = self.packed_backend.as_mut().ok_or("Full prefill attention is absent")?;
                let pages = &packed_epoch.ok_or("Full prefill pages are absent")?.pages;
                let full = backend.full_prefill.as_mut().ok_or("Full prefill assets are absent")?;
                let experts = self.packed_experts.as_mut().ok_or("Full prefill MegaMoE is absent")?;
                let [span] = batch.sequences.as_slice() else {
                    return Err("Full prefill requires one local sequence".into());
                };
                let [input] = residual.as_mut_slice() else {
                    return Err("Full prefill requires one local residual slab".into());
                };
                full.layer(layer, block, span.slot.index, &self.context, &backend.runtime,
                    &mut backend.layers[layer], pages, id, experts, tokens, input, &mut timing,
                    prefill_layers.as_mut())?;

                megamoe_calls += 1;
                layers += 1;
                continue;
            }
            if let Some(rows) = &verify_rows {
                let backend = self.packed_backend.as_mut().ok_or("Pro MTP verify requires packed attention")?;
                let packed_slots::PackedSlotBackend { runtime, layers: packed_layers, .. } = backend;
                let pages = &packed_epoch.ok_or("Pro MTP verify pages are absent")?.pages;
                let experts = self.packed_experts.as_mut().ok_or("Pro MTP verify requires MegaMoE")?;
                super::verify::rows_layer(block, &mut packed_layers[layer], layer, runtime, &self.context,
                    &self.owner, pages, id, experts, rows, &batch.tokens, &mut residual)?;
                megamoe_calls += 1;
                layers += 1;
                continue;
            }
            if let Some(input) = residual.first() {
                trace::row("layer_in", input.buffer(), 28672 * 2, false)?;
            }
            if dump::enabled() {
                let values: Vec<_> = residual.iter().map(|value| value.buffer()).collect();
                dump::spans(id, layer, "layer_in", &batch.sequences, &values, HC_ROW_BYTES)?;
            }
            if crash::enabled() {
                crash::mark(&format!("step={} layer={layer} op=attention rows={} spans={} widths={:?}", id.ordinal,
                    batch.tokens.len(), batch.sequences.len(),
                    batch.sequences.iter().map(|span| (span.tokens.len(), span.positions.len())).collect::<Vec<_>>()));
            }
            let attended = if let (Some(backend), Some(packed)) =
                (&mut self.packed_backend, packed_epoch)
            {
                packed_attend(
                    block,
                    &mut backend.layers[layer],
                    &backend.runtime,
                    &self.context,
                    &self.owner,
                    &packed.pages,
                    id,
                    layer,
                    &batch.sequences,
                    &residual,
                    // Long geometry: a long step binds the long instance's workspace.
                    if backend.runtime.step_geometry() == crate::real::pro_packed_attention::AttentionGeometry::Long {
                        backend.bf16_prefill_long.as_mut()
                    } else {
                        backend.bf16_prefill.as_mut()
                    }.filter(|_| sparse_prefill),
                    &mut packed_witness,
                    &mut timing,
                    finish_mode,
                    &mut finish_proof,
                    prepare_mode,
                    &mut prepare_proof,
                    backend.b32_rotary[usize::from(self.source.config.compress_ratios[layer] != 0)].as_ref(),
                    step_rotary.as_mut(),
                    backend.full_prefill.as_ref().map(|full| full.query_for_b32()),
                )?
            } else {
                AttendedRows::Sequences(residual
                    .iter()
                    .zip(&batch.sequences)
                    .map(|(input, span)| {
                        let attention = block.attention_slot_mut(span.slot.index)?;
                        let output = attention.run(&self.context, input, span.positions.start)?;
                        if attention.next_position() != span.positions.end {
                            return Err("Pro attention slot cursor differs after launch".into());
                        }
                        Ok(output)
                    })
                    .collect::<Result<Vec<_>>>()?)
            };
            let first_attended = match &attended {
                AttendedRows::Sequences(values) => values.first(),
                AttendedRows::CompactB32(values) => Some(values),
            };
            if let Some(input) = first_attended {
                // In either layout the first planner row starts at byte zero.
                trace::row("attention_residual", input.buffer(), HC_ROW_BYTES, true)?;
            }
            if crash::enabled() {
                crash::mark(&format!("step={} layer={layer} op=ffn_prepare rows={}", id.ordinal, batch.tokens.len()));
            }
            if let (true, AttendedRows::Sequences(values)) = (dump::enabled(), &attended) {
                let values: Vec<_> = values.iter().map(|value| value.buffer()).collect();
                dump::spans(id, layer, "attention_residual", &batch.sequences, &values, HC_ROW_BYTES)?;
            }
            if let Some(runtime) = self.packed_experts.as_mut() {
                let weights = block.packed_experts.as_ref().ok_or("Pro MegaMoE layer absent")?;
                let rows = batch.tokens.len();
                if rows == 0 {
                    DecodeTiming::mark(&mut timing, DecodePhase::FfnPrepare);
                    block.ffn.run_packed_idle(|input, output| {
                        DecodeTiming::enqueue(&mut timing, || {
                            // The packed boundary drains this stream before returning.
                            unsafe { runtime.enqueue_packed(weights, input, output) }
                        })
                    })?;
                    DecodeTiming::after_ffn_drain(&mut timing)?;
                    DecodeTiming::mark(&mut timing, DecodePhase::FfnOperator);
                    residual.clear();
                } else {
                    let (packed_bytes, spans) = packed_residual_layout
                        .as_ref()
                        .expect("packed FFN has a validated residual layout");
                    if residual.len() != spans.len() {
                        return Err("Pro packed FFN residual count differs from its local spans".into());
                    }
                    let ffn_tokens = packed_ffn_tokens(&batch.tokens, variable_packed_prepare());
                    let ffn_bytes = ffn_tokens.len() * HC_ROW_BYTES;
                    let packed = match &attended {
                        AttendedRows::CompactB32(slab) => {
                            if rows != MAX_PLANNER_SLOTS_PER_OWNER
                                || spans.len() != rows
                                || spans.iter().any(|span| span.len() != HC_ROW_BYTES)
                            {
                                return Err("Pro compact attention handoff requires B32 single-token spans".into());
                            }
                            check_packed_residual_buffer(&self.owner, slab, *packed_bytes)?;
                            slab
                        }
                        AttendedRows::Sequences(values) => {
                            if values.len() != spans.len() {
                                return Err("Pro packed FFN residual count differs from its local spans".into());
                            }
                            if packed_ffn_input.is_none() {
                                let mut data = allocate(&self.owner, ffn_bytes)?;
                                // The tail rows of an aggregate padded to 1024 rows
                                // stay zero for the whole step; every layer rewrites the spans only.
                                if ffn_bytes > *packed_bytes {
                                    ig_kernels::zero_async_at(&mut data, *packed_bytes, ffn_bytes - *packed_bytes)?;
                                }
                                packed_ffn_input = Some(ProBf16Activation {
                                    data,
                                    rows: ffn_tokens.len(),
                                    cols: HC_COLS,
                                    owner: self.owner.child(),
                                });
                            }
                            let staging = packed_ffn_input.as_mut().expect("packed FFN input allocated");
                            let copied = values.iter().zip(spans).try_for_each(|(input, span)| -> Result<()> {
                                check_packed_residual_buffer(&self.owner, input, span.len())?;
                                ig_kernels::copy_d2d_async(
                                    &mut staging.data, span.start, input.buffer(), 0, span.len(),
                                )?;
                                Ok(())
                            });
                            // H2a: the span sources go back to the stream-ordered pool and the
                            // staging's next writer (the next layer's copies) queues behind this
                            // layer's readers, so a queued varlen layer needs no drain here.
                            let drained = crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err());
                            copied?;
                            drained?;
                            staging
                        }
                    };
                    let mut prepared = match self.b32_ffn_rms.as_mut().filter(|_| b32_ffn) {
                        Some(rms) => block.ffn.prepare_packed_b32(packed, &ffn_tokens, rms)?,
                        None => block.ffn.prepare_packed(packed, &ffn_tokens)?,
                    };
                    // Padded prefill tails route nothing for their padding rows,
                    // nor do the rows that pad a V5 aggregate to 1024.
                    prepared.mask_padding_rows(packed_ffn_padding_rows(&batch.sequences, ffn_tokens.len()))?;
                    DecodeTiming::mark(&mut timing, DecodePhase::FfnPrepare);
                    if crash::enabled() {
                        crash::mark(&format!("step={} layer={layer} op=megamoe rows={rows}", id.ordinal));
                    }
                    let output = block.ffn.run_packed(&self.context, &prepared, runtime.output_kind(), |input, output| {
                        DecodeTiming::enqueue(&mut timing, || {
                            // The packed boundary drains this stream before returning.
                            unsafe { runtime.enqueue_packed(weights, input, output) }
                        })
                    })?;
                    DecodeTiming::after_ffn_drain(&mut timing)?;
                    DecodeTiming::mark(&mut timing, DecodePhase::FfnOperator);
                    // Attention has finished reading the original, disjoint
                    // sequence owners, so FFN can replace them in planner order.
                    check_packed_residual_buffer(&self.owner, &output.residual, ffn_bytes)?;
                    let copied = residual.iter_mut().zip(spans).try_for_each(|(dest, span)| -> Result<()> {
                        check_packed_residual_buffer(&self.owner, dest, span.len())?;
                        ig_kernels::copy_d2d_async(
                            &mut dest.data, 0, output.residual.buffer(), span.start, span.len(),
                        )?;
                        Ok(())
                    });
                    // Drain even after a partial enqueue failure before any
                    // source or destination owner can be dropped. H2a: a queued varlen
                    // layer skips a complete enqueue's drain; the FFN output goes back to the
                    // stream-ordered pool and the next layer reads the rows on this stream.
                    let drained = crate::real::pro_packed_attention::varlen::layer_drain(copied.is_err());
                    copied?;
                    drained?;
                }
                DecodeTiming::mark(&mut timing, DecodePhase::FfnSplit);
                megamoe_calls += 1;
            } else {
                let AttendedRows::Sequences(attended) = attended else {
                    return Err("Pro compact attention handoff requires packed MegaMoE".into());
                };
                let prepared = attended
                    .iter()
                    .zip(&batch.sequences)
                    .map(|(input, span)| block.ffn.prepare(input, &batch.tokens[span.tokens.clone()]))
                    .collect::<Result<Vec<_>>>()?;
                let shared = prepared
                    .iter()
                    .map(|input| block.ffn.shared(&self.context, input))
                    .collect::<Result<Vec<_>>>()?;
                let (global, pairs) = run_slot_ep(
                    &self.owner,
                    &mut self.transport,
                    &self.context,
                    &block.ffn,
                    legacy_ep.as_ref().expect("validated legacy slot collective"),
                    &prepared,
                    wide_packed,
                )?;
                owned_pairs += pairs;
                residual = prepared
                    .iter()
                    .zip(&shared)
                    .enumerate()
                    .map(|(row, (input, shared))| {
                        let routed = ProF32Activation {
                            data: slice_copy(&self.owner, &global, row * 7168 * 4, 7168 * 4)?,
                            rows: 1,
                            cols: 7168,
                            owner: self.owner.child(),
                        };
                        Ok(block.ffn.finish_native(input, &routed, shared)?.residual)
                    })
                    .collect::<Result<Vec<_>>>()?;
            }
            if let Some(output) = residual.first() {
                trace::row("layer_out", output.buffer(), 28672 * 2, false)?;
            }
            if dump::enabled() {
                let values: Vec<_> = residual.iter().map(|value| value.buffer()).collect();
                dump::spans(id, layer, "layer_out", &batch.sequences, &values, HC_ROW_BYTES)?;
            }
            if crash::enabled() {
                crash::mark(&format!("step={} layer={layer} op=layer_done", id.ordinal));
            }
            layers += 1;
        }
        // H2a: the drains after the layer loop are not the loop's; the finish below drains
        // every queued layer and surfaces any fault of the skipped drains' work.
        drop(queued_layers);
        drop(step_rotary);
        if let Some(relaxed) = prefill_relaxed {
            relaxed.finish()?;
        }
        drop(prefill_pool);
        trace::layer(self.blocks.len());
        dump::flush()?;
        let prefill_trace = prefill_layers.map(|layers| -> Result<Value> {
            let [last] = residual.as_slice() else {
                return Err("Full prefill quality trace requires one residual slab".into());
            };
            let layer0_attention_count = if owner == 0 { 12 } else { 0 };
            let (c4_inputs, c4_samples) = if owner == 0 { (5, 3) } else { (0, 0) };
            if layers.layers.len() != self.blocks.len() || layers.layer1_attention.len() != 7
                || layers.layer0_ffn.len() != 3 || layers.layer0_attention.len() != layer0_attention_count
                || layers.layer2_flashmla_inputs.len() != c4_inputs
                || layers.layer2_flashmla_indices.len() != c4_samples
                || layers.layer2_flashmla_c4_membership.is_some() != (owner == 0)
                || layers.layer2_flashmla_output.len() != c4_samples
            {
                return Err("Full prefill quality trace missed a model layer".into());
            }
            Ok(serde_json::json!({
                "layers": layers.layers,
                "layer1_attention": layers.layer1_attention,
                "layer0_ffn": layers.layer0_ffn,
                "layer0_attention": layers.layer0_attention,
                "layer2_flashmla_inputs": layers.layer2_flashmla_inputs,
                "layer2_flashmla_indices": layers.layer2_flashmla_indices,
                "layer2_flashmla_c4_membership": layers.layer2_flashmla_c4_membership,
                "layer2_flashmla_output": layers.layer2_flashmla_output,
                "dp_token_counts": sizes,
                "head_residual": full_prefill::tail_sha256(last, HC_COLS)?,
            }))
        }).transpose()?;
        // A padded prefill tail keeps its real rows only from here
        // on, so the head and the NextN draft read its last real row.
        if residual.len() == batch.sequences.len() {
            for (input, span) in residual.iter_mut().zip(&batch.sequences) {
                let real = span.positions.len();
                if real < span.tokens.len() && input.rows == span.tokens.len() {
                    let bytes = real * input.cols * 2;
                    *input = ProBf16Activation {
                        data: slice_copy(&self.owner, &input.data, 0, bytes)?,
                        rows: real,
                        cols: input.cols,
                        owner: self.owner.child(),
                    };
                }
            }
        }
        let mut tokens = vec![None; batch.tokens.len()];
        let mut head_proof = None;
        // R2 D-2: verify spans also sample their draft row (a second head pass,
        // taken by every owner when any owner verifies).
        let global_verify = mtp && plan.ranks.iter().zip(&plan.rank_modes).any(|(rank, phase)| {
            *phase == Some(Phase::Decode) && rank.sequences.iter().any(|span| span.tokens.len() >= 2)
        });
        let mut verify_tokens = None;
        let mut drafts: Vec<Option<i32>> = Vec::new();
        // P2.1: per span, the logprobs of its committed token when asked for.
        let mut span_logprobs: Vec<Vec<crate::pro_schedule::TokenLogprob>> = vec![Vec::new(); batch.sequences.len()];
        // P2.1c: the draft row's logprobs of a sampled verify span (committed when accepted).
        let mut span_logprobs_draft: Vec<Option<crate::pro_schedule::TokenLogprob>> = vec![None; batch.sequences.len()];
        if head_rows.is_none() && batch.has_sampling() {
            return Err("Pro device sampling needs the TP8 head (--tp-bf16-head)".into());
        }
        if let Some(rows) = head_rows.as_ref() {
            let sampled: Vec<_> = match &verify_rows {
                Some(verify) => verify.spans.iter().zip(&batch.sequences)
                    .filter_map(|(&(first, _), span)| span.sample.then_some(first)).collect(),
                None => batch.sequences.iter().enumerate()
                    .filter_map(|(row, span)| span.sample.then_some(row)).collect(),
            };
            self.launch_tp_head(&rows, &residual, &sampled)?;
            DecodeTiming::mark(&mut timing, DecodePhase::Logits);
            tokens = self.sample_tp_head(&rows, &sampled, residual.len().max(batch.sequences.len()))?;
            // Device sampling: rows sampled with parameters replace their argmax
            // (and report logprobs when asked), before a second head pass
            // overwrites the logits.
            let picks = super::device_sampling::head_picks(batch, local_phase, false, |row| tokens[sampled[row]])?;
            for (pick, drawn) in picks.iter().zip(self.sample_tp_head_picks(&rows, &picks)?) {
                tokens[sampled[pick.row]] = Some(drawn.token);
                span_logprobs[pick.span].extend(drawn.logprob);
            }
            if global_verify {
                let last: Vec<_> = match &verify_rows {
                    Some(verify) => verify.spans.iter().zip(&batch.sequences)
                        .filter_map(|(&(first, width), span)| span.sample.then_some(first + width - 1)).collect(),
                    None => sampled.clone(),
                };
                self.launch_tp_head(&rows, &residual, &last)?;
                let mut second = self.sample_tp_head(&rows, &last, residual.len().max(batch.sequences.len()))?;
                // P2.1c: sampled verify spans draw their draft row too (accepted
                // while the bonus row's draw equals the draft).
                let picks = super::device_sampling::head_picks(batch, local_phase, true, |row| second[last[row]])?;
                for (pick, drawn) in picks.iter().zip(self.sample_tp_head_picks(&rows, &picks)?) {
                    second[last[pick.row]] = Some(drawn.token);
                    span_logprobs_draft[pick.span] = drawn.logprob;
                }
                verify_tokens = Some(second);
            }
            if let Some((target, output)) = quality {
                let [row] = sampled.as_slice() else {
                    return Err("Pro TP8 quality did not produce exactly one row".into());
                };
                let mut evidence = self.summarize_tp_head(&rows, target)?;
                if evidence["argmax"].as_i64() != tokens[*row].map(i64::from) {
                    return Err("Pro TP8 quality argmax differs from the device sample".into());
                }
                if let Some(trace) = prefill_trace {
                    evidence["prefill_trace"] = trace;
                }
                *output = evidence;
            }
        } else if let Some(head) = self.b32_sampled_head.as_mut().filter(|head| {
            quality.is_none() && local_phase == Some(Phase::Decode)
                && (!head.verify_enabled() || timing.is_some())
                && sampled_head::eligible(&batch.sequences, batch_rows)
        }) {
            head.enqueue(&self.head_hc, &self.head_norm, self.head.as_ref().ok_or("Pro F32 head is not resident")?, &residual)?;
            DecodeTiming::mark(&mut timing, DecodePhase::Logits);
            head.read(&mut tokens)?;
            if head.verify_enabled() {
                let mut head = self.b32_sampled_head.take().expect("validated resident sampled head");
                let proof = head.verify_logits(&tokens, &residual, |row| self.last_logits_device(row));
                self.b32_sampled_head = Some(head);
                head_proof = Some(proof?);
            }
        } else {
            let mut sampled = Vec::with_capacity(batch.sequences.len());
            for (row, (input, span)) in residual.iter().zip(&batch.sequences).enumerate() {
                if span.sample {
                    trace::select_row(row);
                    let logits = self.last_logits_device(input)?;
                    if row == 0 {
                        trace::row("logits", logits.buffer(), 129280 * 4, false)?;
                    }
                    if dump::enabled() {
                        // The sampled row is the span's last real position.
                        let last = span.positions.end - 1;
                        let mut sampled_span = span.clone();
                        sampled_span.positions = last..last + 1;
                        dump::span_rows(id, self.blocks.len(), "logits", &sampled_span, logits.buffer(), 1, 129280 * 4)?;
                    }
                    sampled.push((row, logits));
                }
            }
            dump::flush()?;
            DecodeTiming::mark(&mut timing, DecodePhase::Logits);
            if !sampled.is_empty() {
                let vocab = u32::try_from(self.head.as_ref().ok_or("Pro F32 head is not resident")?.n())?;
                let pairs = &mut self.slot_epoch.as_mut().expect("validated slot epoch").sample_pairs;
                let launch = sampled.iter().enumerate().try_for_each(|(index, (_, logits))| {
                    ig_kernels::argmax_finite_row_into(pairs, index, logits.buffer(), vocab)
                });
                let drained = ig_kernels::sync_per_thread();
                launch?;
                drained?;
                for ((row, _), (value, token)) in sampled.iter().zip(ig_kernels::argmax_pairs_read(
                    pairs,
                    u32::try_from(sampled.len())?,
                )?) {
                    if token >= vocab || !value.is_finite() {
                        return Err("Pro full-model logits extent/nonfinite failure".into());
                    }
                    tokens[*row] = Some(i32::try_from(token)?);
                }
            } else {
                ig_kernels::sync_per_thread()?;
            }
            if let Some((target, output)) = quality {
                let [(row, logits)] = sampled.as_slice() else {
                    return Err("Pro quality trace did not produce exactly one row".into());
                };
                let evidence = super::super::pro_quality_logits::summarize(&logits.read_bits()?, target)?;
                if evidence["argmax"].as_i64() != tokens[*row].map(i64::from) {
                    return Err("Pro quality argmax differs from the drained device result".into());
                }
                *output = evidence;
            }
        }
        // R2 D-1b: NextN side pass on all-owner full prefill steps. Its MegaMoE
        // layer and TP head are collectives, so the decision uses the common plan.
        if full_prefill.is_some() && rank_local
            && self.packed_backend.as_ref().is_some_and(|backend| backend.nextn_layer.is_some())
            && super::nextn::all_owner_full_prefill(&plan)
        {
            let rows = head_rows.as_ref().ok_or("Pro NextN prefill requires the TP head")?;
            let ([span], [input]) = (batch.sequences.as_slice(), residual.as_mut_slice()) else {
                return Err("Pro NextN prefill requires one local sequence and residual".into());
            };
            let first = tokens.first().copied().flatten().ok_or("Pro NextN prefill requires the sampled token")?;
            let draft = self.nextn_full_prefill_draft(id, span.slot.index, &batch.tokens, first, input, rows)?;
            if mtp {
                drafts = vec![Some(draft)];
            }
        }
        // R2 D-2: greedy acceptance per span. A verify span keeps the draft
        // when the bonus row's argmax equals it, then its draft row's argmax.
        let mut accepted: Vec<Vec<i32>> = vec![Vec::new(); batch.sequences.len()];
        let mut sampled_tokens: Vec<Option<i32>> = batch.sequences.iter().enumerate()
            .map(|(index, _)| tokens.get(index).copied().flatten()).collect();
        if let Some(verify) = &verify_rows {
            let second = verify_tokens.as_ref().ok_or("Pro MTP verify lost its draft-row head pass")?;
            for (index, &(first, width)) in verify.spans.iter().enumerate() {
                if width > 2 {
                    // R3 9.38: spans with lookup drafts are verified by the graph only.
                    return Err("Pro MTP eager verify takes two-row spans; wider spans need the verify graph".into());
                }
                let bonus = tokens.get(first).copied().flatten().ok_or("Pro MTP bonus row was not sampled")?;
                sampled_tokens[index] = Some(bonus);
                if width == 2 && bonus == batch.tokens[first + 1] {
                    accepted[index].push(bonus);
                    sampled_tokens[index] = Some(second.get(first + 1).copied().flatten()
                        .ok_or("Pro MTP draft row was not sampled")?);
                }
            }
            // P2.1d: an accepted draft row's token joins its slot's penalty state
            // now (the draw left it out; the bonus row's token joined at its draw).
            let commits: Vec<(i32, i32, f32, f32, f32)> = batch.sequences.iter().enumerate()
                .filter(|(index, _)| !accepted[*index].is_empty())
                .filter_map(|(index, span)| {
                    let s = batch.span_sampling(index).filter(|s| s.penalizes())?;
                    Some((span.slot.index as i32, sampled_tokens[index]?, s.frequency_penalty, s.presence_penalty,
                          s.repetition_penalty))
                })
                .collect();
            if !commits.is_empty() {
                self.tp_head.as_mut().ok_or("Pro device sampling needs the TP8 head")?.commit_penalties(&commits)?;
            }
        }
        // R2 D-2 draft-extend: every owner runs NextN in decode-mode steps.
        if mtp && plan.mode == RankLocalMode::Decode {
            let head = head_rows.as_ref().ok_or("Pro MTP draft-extend requires the TP head")?;
            let rows = match verify_rows.take() {
                Some(rows) => rows,
                None => super::verify::VerifyRows::new(batch, Some(Phase::Decode))?,
            };
            let mut argmax = vec![0; rows.rows()];
            for (index, &(first, width)) in rows.spans.iter().enumerate() {
                argmax[first] = tokens.get(first).copied().flatten().ok_or("Pro MTP row was not sampled")?;
                if width == 2 {
                    argmax[first + 1] = verify_tokens.as_ref().and_then(|second| second.get(first + 1).copied().flatten())
                        .ok_or("Pro MTP draft row was not sampled")?;
                }
            }
            let accept: Vec<_> = accepted.iter().map(|prefix| prefix.len() + 1).collect();
            let mut rows_residual = std::mem::take(&mut residual);
            if rows_residual.iter().any(|row| row.rows != 1) {
                rows_residual = super::verify::split_rows(&self.owner, rows_residual)?;
            }
            // The slot epoch lends its pages and sample pairs for the pass.
            let mut epoch = self.slot_epoch.take().ok_or("Pro MTP draft-extend lost its slot epoch")?;
            let extended = match epoch.packed.as_ref() {
                Some(packed) => self.nextn_decode_drafts(
                    id, &rows, &argmax, &mut rows_residual, &accept, head, &packed.pages, &mut epoch.sample_pairs,
                ),
                None => Err("Pro MTP draft-extend pages are absent".into()),
            };
            self.slot_epoch = Some(epoch);
            drafts = extended?.into_iter().map(Some).collect();
            residual = rows_residual;
        }
        // Rejected draft rows: rewind the main layers and NextN to the bonus.
        for (span, prefix) in batch.sequences.iter().zip(&accepted) {
            if !span.verify(local_phase) || !prefix.is_empty() {
                continue;
            }
            let end = span.positions.start + 1;
            for block in self.blocks.iter_mut() {
                block.wide_packed_slot_mut(span.slot.index)?.rewind_to(end)?;
            }
            if let Some(nextn) = self.nextn.as_mut() {
                let attention = nextn.block.wide_packed_slot_mut(span.slot.index)?;
                if attention.next_position() == span.positions.end {
                    attention.rewind_to(end)?;
                }
            }
        }
        full_prefill_drain.finish();
        if full_prefill_rank {
            // R2 E-3: gathers report invalid physical rows after the drain.
            let backend = self.packed_backend.as_ref().ok_or("Full prefill attention is absent")?;
            backend.full_prefill.as_ref().ok_or("Full prefill assets are absent")?.check_gather_status()?;
        }
        DecodeTiming::mark(&mut timing, DecodePhase::SampleDrain);
        let sequences: Vec<_> = batch.sequences.iter().zip(sampled_tokens).zip(accepted).enumerate()
            .map(|(index, ((span, sampled_token), accepted))| SequenceCompletion {
                logprobs: {
                    let mut logprobs = std::mem::take(&mut span_logprobs[index]);
                    if !accepted.is_empty() {
                        logprobs.extend(span_logprobs_draft[index].take());
                    }
                    logprobs
                },
                request: span.request,
                slot: span.slot,
                positions: span.positions.clone(),
                sampled_token,
                accepted,
                draft: drafts.get(index).copied().flatten(),
            }).collect();
        let witness = if witness {
            let ep_layers = self
                .transport
                .combine_calls
                .checked_sub(before.1)
                .ok_or("Pro slot combine count moved backwards")?;
            let dispatch_calls = self
                .transport
                .dispatch_calls
                .checked_sub(before.0)
                .ok_or("Pro slot dispatch count moved backwards")?;
            let megamoe = self.packed_experts.as_ref();
            if megamoe.is_some() {
                if megamoe_calls != layers || ep_layers != 0 || dispatch_calls != 0 {
                    return Err("Pro slot MegaMoE calls differ from executed layers".into());
                }
            } else if ep_layers != layers || dispatch_calls != 3 * layers {
                return Err("Pro slot EP calls differ from executed layers".into());
            }
            if rank_local {
                let spans: Vec<_> = batch.sequences.iter().map(|span|
                    json!({"request":span.request,"slot":span.slot,"positions":span.positions,"tokens":span.tokens})
                ).collect();
                Some(json!({"schema":3,"backend":"native_cuda_packed_rank_local","drained":true,
                    "local_phase":local_phase,"local_rows":batch.tokens.len(),
                    "attention_backend":attention_backend,"global_rows":global_rows,"layers":layers,"megamoe_calls":megamoe_calls,
                    "flashmla_calls":if batch.tokens.is_empty() { 0 } else { layers },"spans":spans}))
            } else if let Some(packed) = packed_witness {
                if packed.iter().any(|cache| cache.len() as u64 != layers) {
                    return Err("Pro packed witness missed an executed attention layer".into());
                }
                let kv: Vec<_> = sequences.iter().zip(packed).map(|(done, caches)| {
                    json!({"request":done.request,"slot":done.slot,"layers":caches})
                }).collect();
                let mut receipt = json!({"schema":2,"backend":"native_cuda_packed","drained":true,
                    "local_rows":batch.tokens.len(),"global_rows":global_rows,"layers":layers,
                    "flashmla_calls":if batch.tokens.is_empty() { 0 } else { layers },
                    "ep_layers":ep_layers,"dispatch_calls":dispatch_calls,"owned_pairs":owned_pairs,
                    "kv":kv});
                if let Some(runtime) = megamoe {
                    receipt["expert_backend"] = json!(runtime.mode().name());
                    receipt["megamoe_calls"] = json!(megamoe_calls);
                    receipt["owned_pairs"] = serde_json::Value::Null;
                }
                Some(receipt)
            } else {
                let mut kv = Vec::with_capacity(sequences.len());
                for done in &sequences {
                    let mut caches = Vec::with_capacity(self.blocks.len());
                    for (layer, block) in self.blocks.iter_mut().enumerate() {
                        let mut cache = block
                            .attention_slot_mut(done.slot.index)?
                            .slot_cache_witness()?;
                        if cache["position"].as_u64() != Some(done.positions.end as u64) {
                            return Err("Pro witness cursor differs from drained completion".into());
                        }
                        cache["layer"] = json!(layer);
                        caches.push(cache);
                    }
                    kv.push(json!({"request":done.request,"slot":done.slot,"layers":caches}));
                }
                Some(json!({"schema":1,"backend":"native_cuda","drained":true,
                    "local_rows":batch.tokens.len(),"global_rows":global_rows,"layers":layers,
                    "ep_layers":ep_layers,"dispatch_calls":dispatch_calls,"owned_pairs":owned_pairs,
                    "kv":kv}))
            }
        } else {
            None
        };
        let state = self.slot_epoch.as_mut().expect("validated slot epoch");
        for (done, span) in sequences.iter().zip(&batch.sequences) {
            state.slots[done.slot.index] = SlotCursor {
                generation: done.slot.generation,
                request: Some(done.request),
                // R2 D-2: a verify span commits its bonus and accepted rows.
                position: done.committed_end(span, local_phase),
            };
        }
        if let Some(packed) = &mut state.packed {
            packed.pending = Some((plan, RankCompletion {
                step: id,
                owner,
                sequences: sequences.clone(),
            }));
        }
        if rank_local {
            if let Some(backend) = &mut self.packed_backend {
                if prepare_mode.is_some() {
                    backend.rank_local_b32_prepare_launches += 1;
                }
                if finish_mode.is_some() {
                    backend.rank_local_b32_finish_launches += 1;
                }
            }
        }
        self.total_owned_pairs += owned_pairs as u64;
        self.healthy = true;
        DecodeTiming::mark(&mut timing, DecodePhase::Completion);
        let timing = timing.as_ref().map(|value| {
            let mut receipt = value.receipt(batch_rows, global_rows);
            if let Some(proof) = head_proof {
                receipt["b32_sampled_head"] = proof;
            }
            if let Some(mode) = finish_mode {
                receipt["b32_attention_finish"] = json!({"mode":mode.name(), "layers":finish_proof});
            }
            if let Some(mode) = prepare_mode {
                receipt["b32_attention_prepare"] = json!({"mode":mode.name(), "layers":prepare_proof});
            }
            receipt
        });
        Ok((RankCompletion { step: id, owner, sequences }, witness, timing))
    }
}

fn run_slot_ep(
    owner: &ProOperatorOwner,
    transport: &mut ProNccl,
    context: &ProDeepGemmContext,
    ffn: &ProFfnBoundary,
    plan: &ProCollectivePlan,
    local: &[super::super::ProFfnPrepared<'_>],
    wide_packed: bool,
) -> Result<(DeviceBuf, usize)> {
    let m = local.len();
    let mut hidden = allocate(owner, m * 7168 * 2)?;
    let mut ids = allocate(owner, m * 6 * 4)?;
    let mut weights = allocate(owner, m * 6 * 4)?;
    let copy = (|| -> Result<()> {
        for (row, input) in local.iter().enumerate() {
            ig_kernels::copy_d2d_async(
                &mut hidden,
                row * 7168 * 2,
                input.hidden().buffer(),
                0,
                7168 * 2,
            )?;
            ig_kernels::copy_d2d_async(&mut ids, row * 6 * 4, input.routing().ids(), 0, 6 * 4)?;
            ig_kernels::copy_d2d_async(
                &mut weights,
                row * 6 * 4,
                input.routing().weights().buffer(),
                0,
                6 * 4,
            )?;
        }
        Ok(())
    })();
    let done = ig_kernels::sync_per_thread();
    copy?;
    done?;
    let mut hidden_all = allocate(owner, plan.total * 7168 * 2)?;
    let mut ids_all = allocate(owner, plan.total * 6 * 4)?;
    let mut weights_all = allocate(owner, plan.total * 6 * 4)?;
    transport.all_gatherv(
        &hidden,
        &mut hidden_all,
        plan.sizes,
        7168,
        ProCollectiveDtype::Bf16,
    )?;
    transport.all_gatherv(&ids, &mut ids_all, plan.sizes, 6, ProCollectiveDtype::I32)?;
    transport.all_gatherv(
        &weights,
        &mut weights_all,
        plan.sizes,
        6,
        ProCollectiveDtype::F32,
    )?;
    let hidden = ProBf16Activation {
        data: hidden_all,
        rows: plan.total,
        cols: 7168,
        owner: owner.child(),
    };
    let weights = ProF32Activation {
        data: weights_all,
        rows: plan.total,
        cols: 6,
        owner: owner.child(),
    };
    let partial = ffn.local_native_slot_step(
        context, &hidden, &ids_all, &weights, wide_packed,
    )?;
    let mut out = allocate(owner, m * 7168 * 4)?;
    transport.reduce_scatter_f32(partial.routed.buffer(), &mut out, plan.sizes, 7168)?;
    Ok((out, partial.plan.rows.len()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn b32_live_journals_independent_completed_windows_and_rejects_stale_slots() {
        let make_slot = |index, first| B32LiveSlot {
            request: RequestId { epoch: 3, ordinal: 100 + index as u64 },
            slot: SlotId { owner: 7, index, generation: 2 },
            first,
            cursor: first,
        };
        let mut slots = [make_slot(2, 8192), make_slot(5, 8195)];
        let completion = |slots: &[B32LiveSlot]| slots.iter().map(|state| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
            request: state.request, slot: state.slot, positions: state.cursor..state.cursor + 1,
            sampled_token: Some(17),
        }).collect::<Vec<_>>();
        let mut done = completion(&slots);
        done[1].slot.generation = 1;
        assert!(stage_b32_live_index_rows(&mut slots, &done).is_err());
        assert_eq!([slots[0].cursor, slots[1].cursor], [8192, 8195]);

        let mut lanes = Vec::new();
        for _ in 0..5 {
            let done = completion(&slots);
            lanes.push(stage_b32_live_index_rows(&mut slots, &done).unwrap());
        }
        assert_eq!(lanes, [
            vec![(1, 5 * LIVE_C4_WINDOWS)], vec![], vec![],
            vec![(0, 2 * LIVE_C4_WINDOWS)], vec![(1, 5 * LIVE_C4_WINDOWS + 1)],
        ]);
        assert_eq!([slots[0].cursor, slots[1].cursor], [8197, 8200]);
    }

    use super::*;
    use crate::pro_schedule::{Config, ProScheduler};

    #[test]
    fn prebuild_slots_switch_parses_only_zero_and_one() {
        assert_eq!(parse_prebuild_slots(None), Ok(false));
        assert_eq!(parse_prebuild_slots(Some("")), Ok(false));
        assert_eq!(parse_prebuild_slots(Some("0")), Ok(false));
        assert_eq!(parse_prebuild_slots(Some("1")), Ok(true));
        for bad in ["2", "on", "true", " 1", "1 "] {
            assert!(parse_prebuild_slots(Some(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn prebuild_covers_every_wide_slot_past_the_first_and_nothing_else() {
        // The range must match what a step's prepare would reserve: the slots in
        // `1..slot_capacity()` (`reserve_wide_packed_attention_slot` refuses the rest) of a wide
        // epoch (`stage_slot_plan` reserves only when `slot_limit > MAX_SLOTS_PER_OWNER`).
        for limit in [PRO_PACKED_MASKED_SLOTS_PER_OWNER, MAX_PLANNER_SLOTS_PER_OWNER] {
            assert!(limit > MAX_SLOTS_PER_OWNER);
            assert_eq!(prebuild_slot_range(limit, true), 1..limit);
            assert!(prebuild_slot_range(limit, false).is_empty());
        }
        for limit in [1, MAX_SLOTS_PER_OWNER] {
            assert!(prebuild_slot_range(limit, true).is_empty());
            assert!(prebuild_slot_range(limit, false).is_empty());
        }
    }

    #[test]
    fn resident_b32_advances_only_the_committed_cohort() {
        let mut packed = PackedEpoch::new(0, 1, 9472, 32, 128).unwrap();
        let mut scheduler = ProScheduler::new(Config {
            slots_per_owner: 32,
            max_waiting_per_owner: 32,
            max_context: 9472,
            prefill_tokens_per_owner: 128,
        }, 1).unwrap();
        for owner in 0..DP_OWNERS {
            for _ in 0..32 {
                scheduler.submit(owner, vec![13; 128], 8).unwrap();
            }
        }
        for _ in 0..32 {
            let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            packed.pages.prepare(&plan).unwrap();
            packed.pages.mark_dispatched(plan.id).unwrap();
            let done: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| {
                let sequences = plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request,
                    slot: span.slot,
                    positions: span.positions.clone(),
                    sampled_token: span.sample.then_some(17),
                }).collect();
                RankCompletion { step: plan.id, owner, sequences }
            });
            packed.pages.commit_drained(&done[0]).unwrap();
            scheduler.mark_dispatched(plan.id).unwrap();
            scheduler.complete_step(plan.id, &done).unwrap();
        }
        let first = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
        packed.pages.prepare(&first).unwrap();
        packed.pages.mark_dispatched(first.id).unwrap();
        let done = std::array::from_fn(|owner| graph_slot_completion(&first, owner, [Some(37); 32]).unwrap());
        validate_packed_commit(&first, &done[0], &done).unwrap();
        packed.pages.commit_drained(&done[0]).unwrap();
        scheduler.mark_dispatched(first.id).unwrap();
        scheduler.complete_step(first.id, &done).unwrap();
        let mut slots = [SlotCursor::default(); 32];
        advance_graph_slot_cursors(&mut slots, &done[0]);
        let next = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();

        let mut next: RankLocalStepPlan = serde_json::from_value(serde_json::to_value(&*next).unwrap()).unwrap();
        next.ranks[7].tokens[0] = 38;
        assert!(prepare_graph_replay(&slots, &mut packed.pages, None, &first, &done, &next, 0, 9472).is_err());
        next.ranks[7].tokens[0] = 37;
        next.ranks[7].sequences[0].slot.generation += 1;
        assert!(prepare_graph_replay(&slots, &mut packed.pages, None, &first, &done, &next, 0, 9472).is_err());
        next.ranks[7].sequences[0].slot.generation -= 1;
        assert!(prepare_graph_replay(&slots, &mut packed.pages, None, &first, &done, &first, 0, 9472).is_err());
        prepare_graph_replay(&slots, &mut packed.pages, None, &first, &done, &next, 0, 9472).unwrap();
        packed.pages.mark_dispatched(next.id).unwrap();
        assert_eq!(packed.pages.b32_decode_rows(next.id).unwrap().len(), 32);
    }

    #[test]
    fn packed_residual_ranges_partition_decode_and_prefill() {
        assert_eq!(packed_residual_copy_ranges(0, []).unwrap(), (0, Vec::new()));
        let (bytes, decode) = packed_residual_copy_ranges(32, (0..32).map(|row| row..row + 1)).unwrap();
        assert_eq!(bytes, 32 * HC_ROW_BYTES);
        assert_eq!(decode.len(), 32);
        assert_eq!(decode[31], 31 * HC_ROW_BYTES..32 * HC_ROW_BYTES);
        assert_eq!(
            packed_residual_copy_ranges(128, [0..64, 64..96, 96..128]).unwrap(),
            (128 * HC_ROW_BYTES, vec![
                0..64 * HC_ROW_BYTES,
                64 * HC_ROW_BYTES..96 * HC_ROW_BYTES,
                96 * HC_ROW_BYTES..128 * HC_ROW_BYTES,
            ]),
        );
    }

    #[test]
    fn packed_residual_ranges_reject_invalid_copy_extents() {
        assert!(packed_residual_copy_ranges(0, [0..1]).is_err());
        assert!(packed_residual_copy_ranges(2, [0..0, 0..2]).is_err());
        assert!(packed_residual_copy_ranges(2, [0..1, Range { start: 1, end: 0 }]).is_err());
        assert!(packed_residual_copy_ranges(3, [0..1, 2..3]).is_err());
        assert!(packed_residual_copy_ranges(3, [0..2, 1..3]).is_err());
        assert!(packed_residual_copy_ranges(2, [0..3]).is_err());
        assert!(packed_residual_copy_ranges(2, [0..1]).is_err());
        assert!(packed_residual_copy_ranges(usize::MAX, []).is_err());
    }

    fn decode_plan() -> Arc<StepPlan> {
        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: 2,
                max_waiting_per_owner: 2,
                max_context: 128,
                prefill_tokens_per_owner: 1,
            },
            1,
        )
        .unwrap();
        for owner in 0..DP_OWNERS {
            for token in [10, 20] {
                scheduler.submit(owner, vec![token], 3).unwrap();
            }
        }
        for _ in 0..2 {
            let step = scheduler.prepare_step().unwrap().unwrap();
            assert_eq!(slot_step_sizes(&step, 1, 128, MAX_SLOTS_PER_OWNER).unwrap(), [1; DP_OWNERS]);
            scheduler.mark_dispatched(step.id).unwrap();
            let receipts = std::array::from_fn(|owner| RankCompletion {
                step: step.id,
                owner,
                sequences: step.ranks[owner]
                    .sequences
                    .iter()
                    .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                        request: span.request,
                        slot: span.slot,
                        positions: span.positions.clone(),
                        sampled_token: Some(30 + span.slot.index as i32),
                    })
                    .collect(),
            });
            scheduler.complete_step(step.id, &receipts).unwrap();
        }
        scheduler.prepare_step().unwrap().unwrap()
    }

    #[test]
    fn packed_slot_pages_wait_for_matching_eight_owner_receipts() {
        use crate::pro_paged_kv::CachePool;

        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: 2,
                max_waiting_per_owner: 2,
                max_context: 128,
                prefill_tokens_per_owner: 1,
            },
            7,
        ).unwrap();
        scheduler.submit(3, vec![19], 2).unwrap();
        let plan = scheduler.prepare_step().unwrap().unwrap();
        let local = page_plan(&plan);
        assert_eq!(local.rank_modes[3], Some(Phase::Prefill));
        assert!(local.rank_modes[4].is_none());
        let mut packed = PackedEpoch::new(3, 7, 128, MAX_SLOTS_PER_OWNER, MAX_SLOTS_PER_OWNER).unwrap();
        packed.pages.prepare(&local).unwrap();
        let span = &plan.ranks[3].sequences[0];
        let page = packed.pages.span_pages(plan.id, span.request, span.slot).unwrap();
        assert_eq!(page.swa_window(0).unwrap(), [page.row_id(CachePool::Swa, 0).unwrap()]);
        packed.pages.mark_dispatched(plan.id).unwrap();
        assert!(packed.pages.retire(span.request, span.slot).is_err());

        let mut receipts: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| {
            RankCompletion {
                step: plan.id,
                owner,
                sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request,
                    slot: span.slot,
                    positions: span.positions.clone(),
                    sampled_token: Some(31),
                }).collect(),
            }
        });
        let local = RankCompletion {
            step: plan.id,
            owner: 3,
            sequences: receipts[3].sequences.clone(),
        };
        receipts[4].owner = 3;
        assert!(validate_packed_commit(&page_plan(&plan), &local, &receipts).is_err());
        receipts[4].owner = 4;
        receipts[3].sequences[0].sampled_token = Some(32);
        assert!(validate_packed_commit(&page_plan(&plan), &local, &receipts).is_err());
        receipts[3].sequences[0].sampled_token = Some(31);
        validate_packed_commit(&page_plan(&plan), &local, &receipts).unwrap();
        packed.pages.commit_drained(&local).unwrap();
        packed.pages.retire(span.request, span.slot).unwrap();
    }

    #[test]
    fn scheduler_c16_decode_feeds_real_collective_counts_and_offsets() {
        let step = decode_plan();
        assert_eq!(step.phase, Phase::Decode);
        assert_eq!(slot_step_sizes(&step, 1, 128, MAX_SLOTS_PER_OWNER).unwrap(), [2; DP_OWNERS]);
        assert_eq!(step.global_token_offsets, [0, 2, 4, 6, 8, 10, 12, 14, 16]);
        for owner in 0..DP_OWNERS {
            let rank = ProRank::new(owner, DP_OWNERS).unwrap();
            let collective =
                ProCollectivePlan::new([2; DP_OWNERS], rank, 7168, ProCollectiveDtype::Bf16)
                    .unwrap();
            assert_eq!(collective.total, 16);
            assert_eq!(collective.send_bytes, 2 * 7168 * 2);
            assert_eq!(collective.offsets[owner], owner * 2);
            assert_eq!(step.ranks[owner].tokens, [30, 31]);
        }
    }

    #[test]
    fn rank_local_m8_prefill_and_peer_decode_keep_flat_ep_offsets() {
        use crate::pro_schedule::{RankBatch, SequenceSpan};

        let epoch = 9;
        let step = StepId { epoch, ordinal: 1 };
        let span = |owner, positions: std::ops::Range<usize>, sample| SequenceSpan {
            request: RequestId { epoch, ordinal: owner as u64 + 1 },
            slot: SlotId { owner, index: 0, generation: 1 },
            tokens: 0..positions.len(),
            positions,
            sample,
        };
        let mut ranks: [RankBatch; DP_OWNERS] = std::array::from_fn(|_| RankBatch::default());
        ranks[0].tokens = vec![11; 8];
        ranks[0].sequences.push(span(0, 0..8, false));
        ranks[7].tokens.push(22);
        ranks[7].sequences.push(span(7, 5..6, true));
        let mut plan = RankLocalStepPlan {
            id: step,
            mode: RankLocalMode::Mixed,
            rank_modes: [Some(Phase::Prefill), None, None, None, None, None, None, Some(Phase::Decode)],
            ranks,
            global_token_offsets: [0, 8, 8, 8, 8, 8, 8, 8, 9],
        };
        assert_eq!(rank_local_sizes(&plan, epoch, 256, 2, 32, 32).unwrap(), [8, 0, 0, 0, 0, 0, 0, 1]);
        assert!(rank_local_sizes(&plan, epoch, 256, 2, 32, 7).is_err());
        let wire = serde_json::to_value(&plan).unwrap();
        assert_eq!(serde_json::from_value::<RankLocalStepPlan>(wire).unwrap(), plan);
        let mut pages = PackedEpoch::new(0, epoch, 256, 2, 32).unwrap().pages;
        pages.prepare(&plan).unwrap();
        pages.mark_dispatched(step).unwrap();
        let mut writes = pages.dispatched_rows(step).unwrap();
        assert_eq!(writes.next().unwrap().0.positions, 0..8);

        for width in [64, 128] {
            plan.ranks[0].tokens.resize(width, 11);
            plan.ranks[0].sequences[0] = span(0, 0..width, false);
            plan.global_token_offsets[1..8].fill(width);
            plan.global_token_offsets[8] = width + 1;
            assert_eq!(
                rank_local_sizes(&plan, epoch, 256, 2, 32, 128).unwrap(),
                [width, 0, 0, 0, 0, 0, 0, 1],
            );
            assert!(rank_local_sizes(&plan, epoch, 256, 2, 32, 32).is_err());
            assert!(rank_local_sizes(&plan, epoch, 256, 2, 32, 64).is_err());
        }
        plan.rank_modes[0] = Some(Phase::Decode);
        plan.mode = RankLocalMode::Decode;
        assert!(rank_local_sizes(&plan, epoch, 256, 2, 32, 128).is_err());
        plan.rank_modes[0] = Some(Phase::Prefill);
        plan.mode = RankLocalMode::Prefill;
        assert!(rank_local_sizes(&plan, epoch, 256, 2, 32, 128).is_err());
        plan.mode = RankLocalMode::Mixed;
        plan.ranks[7].sequences[0].sample = false;
        assert!(rank_local_sizes(&plan, epoch, 256, 2, 32, 128).is_err());
    }

    #[test]
    fn rank_local_full_prefill_keeps_decode_and_idle_peers_compact() {
        use crate::pro_schedule::SequenceSpan;

        let epoch = 3;
        let mut ordinal = 0;
        let mut batch = |owner, widths: &[usize], start| {
            let mut offset = 0;
            let sequences = widths.iter().enumerate().map(|(index, &width)| {
                ordinal += 1;
                let tokens = offset..offset + width;
                offset += width;
                SequenceSpan {
                    request: RequestId { epoch, ordinal },
                    slot: SlotId { owner, index, generation: 1 },
                    tokens,
                    positions: start..start + width,
                    sample: true,
                }
            }).collect();
            RankBatch { sequences, tokens: vec![19; offset], sampling: Vec::new() }
        };
        let ranks = std::array::from_fn(|owner| match owner {
            0 => batch(owner, &[8192], 0),
            1 => batch(owner, &[1; 32], 8192),
            2 => batch(owner, &[1], 8207),
            _ => RankBatch::default(),
        });
        let mut plan = RankLocalStepPlan {
            id: StepId { epoch, ordinal: 77 },
            mode: RankLocalMode::Mixed,
            rank_modes: [
                Some(Phase::Prefill), Some(Phase::Decode), Some(Phase::Decode),
                None, None, None, None, None,
            ],
            ranks,
            global_token_offsets: [0, 8192, 8224, 8225, 8225, 8225, 8225, 8225, 8225],
        };
        let sizes = |plan: &RankLocalStepPlan| rank_local_sizes(plan, epoch, 9472, 32, 32, FULL_PREFILL_PROMPT);
        assert_eq!(sizes(&plan).unwrap(), [8192, 32, 1, 0, 0, 0, 0, 0]);
        assert!(rank_local_sizes(&plan, epoch, 9472, 32, 32, 1024).is_err());

        plan.ranks[0].sequences[0].positions = 1..8193;
        assert!(sizes(&plan).is_err());
        plan.ranks[0].sequences[0].positions = 0..8192;
        plan.ranks[0].sequences[0].sample = false;
        assert!(sizes(&plan).is_err());
    }

    #[test]
    fn rank_local_wide_prefill_rejects_unsupported_rank_aggregates() {
        use crate::pro_schedule::SequenceSpan;

        let epoch = 9;
        let mut ranks: [RankBatch; DP_OWNERS] = std::array::from_fn(|_| RankBatch::default());
        let span = |owner, index, tokens: Range<usize>, sample| SequenceSpan {
            request: RequestId { epoch, ordinal: index as u64 + owner as u64 * 32 + 1 },
            slot: SlotId { owner, index, generation: 1 },
            positions: 128..128 + tokens.len(),
            tokens,
            sample,
        };
        ranks[0].tokens = vec![11; 256];
        ranks[0].sequences = vec![span(0, 0, 0..128, true), span(0, 1, 128..256, true)];
        ranks[1].tokens = vec![22; 1024];
        ranks[1].sequences = vec![span(1, 0, 0..1024, false)];
        ranks[7].tokens = vec![33];
        ranks[7].sequences = vec![span(7, 0, 0..1, true)];
        let mut plan = RankLocalStepPlan {
            id: StepId { epoch, ordinal: 2 },
            mode: RankLocalMode::Mixed,
            rank_modes: [Some(Phase::Prefill), Some(Phase::Prefill), None, None, None, None, None,
                Some(Phase::Decode)],
            ranks,
            global_token_offsets: [0, 256, 1280, 1280, 1280, 1280, 1280, 1280, 1281],
        };
        let sizes = |plan: &RankLocalStepPlan| rank_local_sizes(plan, epoch, 9472, 32, 32, 1024);
        // A 256-row aggregate of two chunks feeds the packed FFN now;
        // an aggregate above the 1024-row capacity still does not.
        assert_eq!(sizes(&plan).unwrap(), [256, 1024, 0, 0, 0, 0, 0, 1]);
        plan.ranks[1].tokens = vec![22; 1152];
        plan.ranks[1].sequences = vec![span(1, 0, 0..1024, false), span(1, 1, 1024..1152, true)];
        plan.global_token_offsets = [0, 256, 1408, 1408, 1408, 1408, 1408, 1408, 1409];
        assert!(sizes(&plan).is_err());
        plan.ranks[1].tokens = vec![22; 1024];
        plan.ranks[1].sequences = vec![span(1, 0, 0..1024, false)];

        plan.ranks[0].tokens.truncate(128);
        plan.ranks[0].sequences = vec![span(0, 0, 0..64, true), span(0, 1, 64..128, true)];
        plan.global_token_offsets = [0, 128, 1152, 1152, 1152, 1152, 1152, 1152, 1153];
        assert_eq!(sizes(&plan).unwrap(), [128, 1024, 0, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn rank_local_b32_batched_attention_admits_mixed_and_idle_peers() {
        use crate::pro_schedule::SequenceSpan;
        use packed_slots::B32AttentionMode::{Batched, Verify};

        let epoch = 9;
        let step = StepId { epoch, ordinal: 1 };
        let mut ranks: [RankBatch; DP_OWNERS] = std::array::from_fn(|_| RankBatch::default());
        ranks[0].tokens = vec![11; 128];
        ranks[0].sequences.push(SequenceSpan {
            request: RequestId { epoch, ordinal: 1 },
            slot: SlotId { owner: 0, index: 0, generation: 1 },
            tokens: 0..128,
            positions: 0..128,
            sample: false,
        });
        ranks[7].tokens = vec![22; 32];
        ranks[7].sequences = (0..32).map(|index| SequenceSpan {
            request: RequestId { epoch, ordinal: index as u64 + 2 },
            slot: SlotId { owner: 7, index, generation: 1 },
            tokens: index..index + 1,
            positions: index + 1..index + 2,
            sample: true,
        }).collect();
        let mut plan = RankLocalStepPlan {
            id: step,
            mode: RankLocalMode::Mixed,
            rank_modes: [Some(Phase::Prefill), None, None, None, None, None, None, Some(Phase::Decode)],
            ranks,
            global_token_offsets: [0, 128, 128, 128, 128, 128, 128, 128, 160],
        };
        assert_eq!(rank_local_sizes(&plan, epoch, 256, 32, 32, 128).unwrap(), [128, 0, 0, 0, 0, 0, 0, 32]);
        let eligible = |owner, plan: &RankLocalStepPlan, mode| {
            b32_attention_eligible(&plan.ranks[owner], plan.rank_modes[owner], true, true, mode)
        };
        assert!(eligible(7, &plan, Batched));
        assert!(!eligible(7, &plan, Verify));
        assert!((0..7).all(|owner| !eligible(owner, &plan, Batched)));
        assert!(b32_attention_eligible(&plan.ranks[7], Some(Phase::Decode), false, true, Verify));
        assert!(!b32_attention_eligible(&plan.ranks[7], Some(Phase::Decode), false, false, Verify));
        plan.ranks[7].sequences[0].positions.end += 1;
        assert!(!eligible(7, &plan, Batched));
        plan.ranks[7].sequences[0].positions.end -= 1;
        plan.ranks[7].sequences.pop();
        plan.ranks[7].tokens.pop();
        plan.global_token_offsets[8] -= 1;
        assert_eq!(rank_local_sizes(&plan, epoch, 256, 32, 32, 128).unwrap(), [128, 0, 0, 0, 0, 0, 0, 31]);
        assert!(!eligible(7, &plan, Batched));
    }

    #[test]
    fn packed_c64_uses_eight_real_rows_per_rank_without_widening_the_legacy_worker() {
        packed_capacity(PRO_PACKED_MASKED_SLOTS_PER_OWNER);
    }

    #[test]
    fn megamoe_c256_plans_thirty_two_real_rows_per_rank() {
        packed_capacity(MAX_PLANNER_SLOTS_PER_OWNER);
    }

    fn packed_capacity(limit: usize) {
        use crate::pro_paged_kv::CachePool;

        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: limit,
                max_waiting_per_owner: limit,
                max_context: 256,
                prefill_tokens_per_owner: limit,
            },
            9,
        )
        .unwrap();
        for owner in 0..DP_OWNERS {
            for slot in 0..limit {
                scheduler.submit(owner, vec![10 + slot as i32], 2).unwrap();
            }
        }
        assert!(scheduler.prepare_step().is_err());
        let ready = [true; DP_OWNERS];
        let prefill = scheduler.prepare_rank_local_step(ready).unwrap().unwrap();
        let mut pages = PackedEpoch::new(7, 9, 256, limit, limit).unwrap().pages;
        pages.prepare(&prefill).unwrap();
        pages.mark_dispatched(prefill.id).unwrap();
        scheduler.mark_dispatched(prefill.id).unwrap();
        let receipts = std::array::from_fn(|owner| RankCompletion {
            step: prefill.id,
            owner,
            sequences: prefill.ranks[owner]
                .sequences
                .iter()
                .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request,
                    slot: span.slot,
                    positions: span.positions.clone(),
                    sampled_token: Some(30 + span.slot.index as i32),
                })
                .collect(),
        });
        scheduler.complete_step(prefill.id, &receipts).unwrap();
        pages.commit_drained(&receipts[7]).unwrap();
        let decode = scheduler.prepare_rank_local_step(ready).unwrap().unwrap();
        assert_eq!(decode.rank_modes, [Some(Phase::Decode); DP_OWNERS]);
        let step = StepPlan {
            id: decode.id,
            phase: Phase::Decode,
            ranks: std::array::from_fn(|owner| crate::pro_schedule::RankBatch {
                tokens: decode.ranks[owner].tokens.clone(),
                sequences: decode.ranks[owner].sequences.clone(),
                sampling: decode.ranks[owner].sampling.clone(),
            }),
            global_token_offsets: decode.global_token_offsets,
        };
        assert!(slot_step_sizes(&step, 9, 256, MAX_SLOTS_PER_OWNER).is_err());
        assert!(slot_step_sizes(&step, 9, 256, MAX_PLANNER_SLOTS_PER_OWNER + 1).is_err());
        let sizes = slot_step_sizes(&step, 9, 256, limit).unwrap();
        assert_eq!(sizes, [limit; DP_OWNERS]);
        let rank = ProRank::new(7, DP_OWNERS).unwrap();
        let collective = ProCollectivePlan::new(sizes, rank, 7168, ProCollectiveDtype::Bf16).unwrap();
        assert_eq!(collective.total, limit * DP_OWNERS);
        assert_eq!(collective.offsets[7], 7 * limit);
        assert_eq!(collective.send_bytes, limit * 7168 * 2);
        pages.prepare(&page_plan(&step)).unwrap();
        pages.mark_dispatched(step.id).unwrap();
        let mut physical = std::collections::HashSet::new();
        for (span, reserved) in pages.dispatched_rows(step.id).unwrap() {
            assert_eq!(span.positions, 1..2);
            assert!(physical.insert(reserved.row_id(CachePool::Swa, 1).unwrap()));
        }
        assert_eq!(physical.len(), limit);
    }

    #[test]
    fn slot_steps_reject_duplicate_span_and_corrupt_global_offset() {
        let mut step = Arc::into_inner(decode_plan()).unwrap();
        step.global_token_offsets[1] = 1;
        assert!(slot_step_sizes(&step, 1, 128, MAX_SLOTS_PER_OWNER).is_err());
        step.global_token_offsets[1] = 2;
        step.ranks[7].sequences[1].slot = step.ranks[7].sequences[0].slot;
        assert!(slot_step_sizes(&step, 1, 128, MAX_SLOTS_PER_OWNER).is_err());
    }

    #[test]
    fn cursor_requires_exact_identity_and_explicit_retirement_before_reuse() {
        let id = RequestId {
            epoch: 1,
            ordinal: 1,
        };
        let old = SlotId {
            owner: 0,
            index: 0,
            generation: 1,
        };
        let new = SlotId {
            generation: 2,
            ..old
        };
        let mut cursor = SlotCursor {
            generation: 1,
            request: Some(id),
            position: 9,
        };
        assert!(!cursor.check(id, old, 9, Phase::Decode).unwrap());
        assert!(cursor.check(id, old, 8, Phase::Decode).is_err());
        assert!(cursor.check(id, new, 0, Phase::Prefill).is_err());
        cursor.request = None;
        assert!(cursor.check(id, old, 0, Phase::Prefill).is_err());
        assert!(cursor.check(id, new, 0, Phase::Decode).is_err());
        assert!(cursor.check(id, new, 0, Phase::Prefill).unwrap());
    }

    /// Every device operator one rank's variable prefill step
    /// passes, in execution order, against that operator's OWN row admission (the op's
    /// predicate or geometry check, never the planner's). Per span: `w` token rows (a padded
    /// span's padding included), `r` real rows from position `s`. Aggregate: the rank's
    /// `R` rows, the FFN's `F` = R padded as the worker pads it. The aggregate's packed
    /// layer plan, BF16 sparse prefill gather and C4 index writer / raw score are replayed
    /// by `replay_packed_plan`.
    ///
    /// A rank's two or more
    /// spans run the dense attention operators (1, 3–9, 11, 13–15) once over their packed
    /// aggregate at its bucket `M` (`PackedSpanLayout`), the state operators (2, 10, 16)
    /// per span, and the FFN chain at the 256 / 512 / 1024 buckets.
    ///
    /// Varlen 2048 (`variable_rows` 2048): a 2048-row block runs the operators that take at
    /// most 1024 rows over its 1024-row pieces (`varlen_pieces`; checked at the piece's
    /// rows) and the row-tiled ones (Q LoRA norm, index head weights, rotary rows, routing
    /// gate, MegaMoE under its 1024-row tile hint) over the whole block.
    ///
    /// Long prefill blocks (`variable_rows` 8192, a long-geometry step): the same with the
    /// 4096 / 8192 buckets, positions up to the long context, MegaMoE under the long hint.
    /// The CPU geometry checks of the operations a varlen block of `rows` rows (above 1024: the
    /// 2048 / 4096 / 8192 buckets) runs over the whole block rather than its 1024-row pieces, each
    /// with the block's real shapes: the fused WQKV split, the compressors' rows linear and its
    /// [kv | score] split, the paged reduce's joined rows, the native-tile projection the rows
    /// linear falls back to, the Q LoRA norm, the rotary rows, the 128-row tiled index head weights
    /// and FFN gate, the routing, the FFN block, SwiGLU (the separate shared experts' activation),
    /// the embedding's HC4 broadcast and MegaMoE (the session's rows, the long blocks' hint).
    fn whole_block_geometries(rows: usize) -> Vec<(&'static str, bool)> {
        use ig_kernels::pro_copy_ops::ProF32RowCopy;
        let copy = |shape: ProF32RowCopy| shape.bytes().is_ok();
        // Joined (wkv | wgate) columns of the three compressor roles (C4 main and indexer, C128),
        // and their paged state widths (half of each).
        let joined = [2048, 512, 1024];
        let tokens = vec![100; rows];
        vec![
            ("fused WQKV split", crate::real::pro_gemm::fused_wqkv_windows(rows).iter().all(|&window| copy(window))),
            ("compressor rows linear", crate::real::pro_compressor::rows_linear_admitted(rows)),
            ("compressor rows linear split", joined.iter().all(|&cols| [0, cols / 2].iter().all(|&column| copy(ProF32RowCopy {
                rows, width: cols / 2, src_pitch: cols, dst_pitch: cols / 2, src_column: column,
            })))),
            ("compressor paged [kv | score]", joined.iter().all(|&cols| copy(ProF32RowCopy {
                rows, width: cols / 2, src_pitch: cols / 2, dst_pitch: cols, src_column: 0,
            }))),
            ("compressor native tiles", [256u32, 512, 1024].iter().all(|&n| (ig_kernels::pro_native_ops::ProBf16Geometry {
                m: rows as u32, n, k: 7168, groups: 1,
            }).compressor_prefill_bytes().is_ok())),
            ("Q LoRA norm", crate::real::pro_control_ops::packed_attention_norm_role("layers.1.attn.q_norm.weight", 1536, rows)),
            ("rotary rows", crate::real::pro_rotary_cache::wide_rows_admitted(rows)),
            ("index head weights / FFN gate tiles", crate::real::pro_f32_ops::big_packed_rows(rows) && rows.is_multiple_of(128)),
            ("routing", crate::real::pro_routing::valid_token_rows(&tokens, rows, true).is_ok()),
            ("FFN block", crate::real::pro_f32_ops::packed_ffn_block_rows_supported(rows)),
            ("SwiGLU", crate::real::pro_control_ops::swiglu_geometry_admitted(rows, 6144)),
            ("HC4 broadcast", (1..=8192).contains(&rows)),
            ("MegaMoE", rows <= crate::real::pro_megamoe_runtime::FULL_PREFILL_ROWS
                && (crate::real::pro_megamoe_runtime::big_varlen_hinted(rows)
                    || crate::real::pro_megamoe_runtime::long_varlen_hinted(rows))),
        ]
    }

    /// Every whole-block operation of a 2048 / 4096 / 8192-row varlen block admits the block's
    /// rows (an 8192-row long block once hit the row copy's old 6144-row bound on the GPU), and
    /// the bounded ones refuse 8193 rows.
    #[test]
    fn every_whole_block_operation_admits_the_8192_row_block() {
        for rows in [2048, 4096, 8192] {
            let refused: Vec<_> = whole_block_geometries(rows).into_iter().filter(|(_, ok)| !ok).map(|(name, _)| name).collect();
            assert!(refused.is_empty(), "{rows} rows: {refused:?}");
        }
        let over: Vec<_> = whole_block_geometries(8193).into_iter().filter(|(_, ok)| *ok).map(|(name, _)| name).collect();
        assert!(over.is_empty(), "8193 rows admitted by {over:?}");
    }

    fn replay_rank_operator_admissions(rank: &crate::pro_schedule::RankBatch, v8: bool, varlen: bool, variable_rows: usize) -> std::result::Result<(), String> {
        use crate::real::pro_block_attention::PackedSpanLayout;
        use crate::real::pro_control_ops::packed_attention_norm_role;
        use crate::real::pro_f32_ops::{hc_pre_rows_admitted, packed_ffn_rows_supported, ProHcPrePath};
        use crate::real::pro_gemm::ProGemmGeometry;
        use crate::real::pro_native::{PRO_WQKV_HIDDEN, PRO_WQKV_ROWS};
        use ig_kernels::pro_fp8_quant::ProFp8QuantGeometry;
        use ig_kernels::pro_native_ops::ProBf16Geometry;
        use ig_kernels::pro_prep_ops::ProPrepGeometry;
        let fail = |op: &str, detail: String| Err(format!("{op}: {detail}"));
        let quant = |rows: usize, cols: usize| ProFp8QuantGeometry { groups: 1, rows: rows as u32, cols: cols as u32 }.bytes().is_ok();
        let gemm = |m: usize, n: usize, k: usize| ProGemmGeometry { groups: 1, m, n, k, fp4: false }.bytes().is_ok();
        let bf16_gemm = |m: usize, n: usize| ProBf16Geometry { m: m as u32, n: n as u32, k: 7168, groups: 1 }.bytes().is_ok();
        let bf16_norm = |rows: usize| (1..=128).contains(&rows); // ProRmsNorm::apply_bf16
        // The wide packed operators (above 128 rows): the 1024-row chunk, and with V8 the
        // aggregate's 256 / 512 buckets.
        let wide_query = |m: usize| ig_kernels::pro_query_norm_ops::packed_query_norm_bytes(m as u32, 1e-6).is_ok();
        let wide_rope = |m: usize| (ProPrepGeometry::Rope { tokens: m as u32, heads: 128, dim: 512, inverse: false })
            .packed_attention_bytes().is_ok()
            && (ProPrepGeometry::Rope { tokens: m as u32, heads: 128, dim: 512, inverse: true }).packed_attention_bytes().is_ok();
        let layout = v8.then(|| PackedSpanLayout::new(rank.sequences.iter()
            .map(|span| (span.tokens.clone(), span.positions.clone())))).flatten();
        // Varlen prefill: the dense chain runs once over the varlen block's bucket rows.
        let varlen_rows = varlen.then(|| crate::real::pro_packed_attention::varlen::VarlenLayout::new(&rank.sequences)
            .map(|block| block.rows())).transpose().map_err(|refusal| format!("varlen layout: {refusal}"))?;
        let dense_rows: Vec<usize> = match (varlen_rows, &layout) {
            (Some(rows), _) => vec![rows],
            (None, Some(layout)) => vec![layout.rows()],
            (None, None) => rank.sequences.iter().map(|span| span.tokens.len()).collect(),
        };
        // The dense attention operators: per span, or once over the V8 aggregate.
        for block in dense_rows {
            // The rows each operator below sees: the block's, or (2048) a 1024-row piece's.
            let pieces = crate::real::pro_packed_attention::varlen::varlen_pieces(block)
                .ok_or_else(|| format!("dense block of {block} rows has no pieces"))?;
            let w = pieces[0].len();
            if block > WIDE_PACKED_BF16_PREFILL_ROWS {
                // Run whole: every operation over the block's rows (`whole_block_geometries`).
                if let Some((name, _)) = whole_block_geometries(block).into_iter().find(|(_, ok)| !ok) {
                    return fail(name, format!("{block} rows"));
                }
            }
            let wide = w > MAX_PACKED_BF16_PREFILL_ROWS;
            // 1 HC pre (attention): hc.pre (Regular) or hc.pre_packed_attention (wide).
            let path = if wide { ProHcPrePath::PackedAttention } else { ProHcPrePath::Regular };
            if !hc_pre_rows_admitted(path, w, true) { return fail("attention HC pre", format!("{w} rows")); }
            // 3 attn_norm: apply_bf16 at <= 128 rows, the wide role above.
            if !(if wide { packed_attention_norm_role("layers.1.attn_norm.weight", 7168, w) } else { bf16_norm(w) }) {
                return fail("attn_norm", format!("{w} rows"));
            }
            // 4 FP8 activation quantization of the normed hidden rows.
            if !quant(w, 7168) { return fail("FP8 quant (hidden)", format!("{w} rows")); }
            // 5 WQ_A + WKV (narrow) or the fused WQKV (wide).
            if !(if wide { gemm(w, PRO_WQKV_ROWS, PRO_WQKV_HIDDEN) } else { gemm(w, 1536, 7168) && gemm(w, 512, 7168) }) {
                return fail("WQ_A/WKV GEMM", format!("M{w}"));
            }
            // 6 q_norm (the Q LoRA rows).
            if !(if wide { packed_attention_norm_role("layers.1.attn.q_norm.weight", 1536, w) } else { bf16_norm(w) }) {
                return fail("q_norm", format!("{w} rows"));
            }
            // 7 FP8 quant of the Q LoRA rows, WQ_B and the C4 index query projection.
            if !quant(w, 1536) || !gemm(w, 65536, 1536) || !gemm(w, 8192, 1536) {
                return fail("WQ_B / index Q GEMM", format!("M{w}"));
            }
            // 8 per-head query norm (ProQueryNorm: <= 128 rows or the wide kernel).
            if !(bf16_norm(w) || wide_query(w)) { return fail("query norm", format!("{w} rows")); }
            // 9 RoPE of the queries (and 15, the inverse RoPE of the output): the narrow
            // path at <= 128 rows, the wide path above; the frequency gather alike.
            if !(bf16_norm(w) || wide_rope(w)) { return fail("query/output RoPE", format!("{w} rows")); }
            // 11 C4 index head weights: the BF16 GEMM at <= 128 rows, the wide role above
            // (whole 128-row tiles: 256 / 512 / 1024, and the 2048-row block whole).
            if !(if wide { matches!(block, 256 | 512 | 1024) || crate::real::pro_f32_ops::big_packed_rows(block) } else { bf16_gemm(w, 64) }) {
                return fail("index head weights", format!("{block} rows"));
            }
            // 13 WoA (FP8 einsum), 14 FP8 quant of its output and WO_B.
            if crate::real::pro_woa_fp8::extents(w).is_err() { return fail("WoA", format!("{w} rows")); }
            if !quant(w, 16384) || !gemm(w, 7168, 16384) { return fail("WO_B GEMM", format!("M{w}")); }
        }
        // The state operators, per span; a long block's positions reach the long context.
        let long_block = variable_rows == LONG_VARLEN_PREFILL_ROWS && crate::pro_geometry::long_geometry_step(&rank.sequences);
        let position_limit = if long_block { crate::pro_geometry::LONG_MAX_CONTEXT } else { 9472 };
        for span in &rank.sequences {
            let (w, r, s) = (span.tokens.len(), span.positions.len(), span.positions.start);
            // 2 attention slot prepare (prepare_rows; with V8 prepare_slot_state over the
            // span's views and its rotary row view of the aggregate): rows, real rows, context.
            let rows = if layout.is_some() || varlen {
                (1..=variable_rows.max(WIDE_PACKED_BF16_PREFILL_ROWS)).contains(&w)
            } else {
                crate::real::pro_block_attention::attention_rows_admitted(w, true)
            };
            if !rows || r == 0 || r > w || s + w > position_limit {
                return fail("attention prepare", format!("{w} rows, {r} real from {s}"));
            }
            // 10 compressors (C4 main + indexer, C128): projection, windows completed over
            // the real rows, their norm, key RoPE and index key append.
            // Varlen prefill: one batched compressor plan per ratio over the block
            // (`replay_varlen_compression`, checked by the caller), not these per-span windows.
            if varlen {
                continue;
            }
            if (ProBf16Geometry { m: w as u32, n: 1024, k: 7168, groups: 1 }).compressor_prefill_bytes().is_err() {
                return fail("compressor projection", format!("M{w}"));
            }
            for ratio in [4usize, 128] {
                let windows = span.positions.end / ratio - s / ratio;
                if windows == 0 { continue; }
                if !crate::real::pro_rotary_cache::compressed_rows_admitted(ratio, windows) {
                    return fail("compressed rows (rotary gather)", format!("C{ratio} {windows} windows"));
                }
                let norm = bf16_norm(windows) || (ratio == 4
                    && packed_attention_norm_role("layers.2.attn.compressor.norm.weight", 512, windows)
                    && packed_attention_norm_role("layers.2.attn.indexer.compressor.norm.weight", 128, windows));
                let rope = bf16_norm(windows) || (ratio == 4 && windows == 256);
                if !norm || !rope || (ratio == 4 && windows > 256) {
                    return fail("compressor norm / key RoPE / index keys", format!("C{ratio} {windows} windows"));
                }
            }
            // 16 HC post (mHC) takes the span's rows as they are.
        }
        // 18 FFN chain over the aggregate as the worker pads it.
        let aggregate = rank.tokens.len();
        let big = varlen && variable_rows == BIG_VARLEN_PREFILL_ROWS;
        let long = varlen && long_block;
        if !(packed_ffn_aggregate_admitted(aggregate) || (big && big_packed_ffn_aggregate_admitted(aggregate))
            || (long && long_packed_ffn_aggregate_admitted(aggregate)))
        {
            return fail("FFN aggregate", format!("{aggregate} rows"));
        }
        let tokens = packed_ffn_tokens(&rank.tokens, v8);
        let block = tokens.len();
        // The FFN pre (mHC plan and norm) and the routing per 1024-row piece of a 2048 block.
        let f = crate::real::pro_packed_attention::varlen::varlen_pieces(block)
            .ok_or_else(|| format!("FFN block of {block} rows has no pieces"))?[0].len();
        let wide_ffn = matches!(f, 256 | 512 | 1024);
        if !hc_pre_rows_admitted(ProHcPrePath::PackedFfn, f, false) { return fail("FFN HC pre", format!("{f} rows")); }
        if !(bf16_norm(f) || wide_ffn) { return fail("ffn_norm", format!("{f} rows")); }
        if !(if wide_ffn { true } else { bf16_gemm(f, 384) }) { return fail("router gate", format!("{f} rows")); }
        crate::real::pro_routing::valid_token_rows(&tokens, block, true).map_err(|e| format!("routing: {e}"))?;
        if packed_ffn_padding_rows(&rank.sequences, block).iter().any(|range| range.end > block) {
            return fail("padding route mask", format!("{block} rows"));
        }
        // MegaMoE (W4A8 packed session, 1024 requested rows): <= 128 rows take BLOCK_M 32
        // through the R3 hint, the wide rows the precompiled BLOCK_M table; varlen 2048's
        // 2048 rows the 1024-row call's tile through the varlen 2048 hint.
        let megamoe = (packed_ffn_rows_supported(block) && block <= 1024)
            || ((big || long) && block == BIG_VARLEN_PREFILL_ROWS && crate::real::pro_megamoe_runtime::big_varlen_hinted(block))
            || (long && crate::real::pro_megamoe_runtime::long_varlen_hinted(block));
        if !megamoe { return fail("MegaMoE", format!("{block} rows")); }
        Ok(())
    }

    /// The mix loads' request sequences (token lengths from
    /// scripts/dsv4/r2/pro_mix_workload.py; a small built-in sample unless
    /// PRO_PLAN_REPLAY_WORKLOAD names the full file) run closed loop through the
    /// real planner and prefill delayer, each owner's paged KV (with the B32 SWA
    /// sentinel page), the workers' plan validation, the packed layer plans of every
    /// compression (V6 padding and its sentinel rows) and the row admissions of
    /// attention, WoA, MegaMoE and the packed spans, under each configuration.
    /// Every planned step must pass all of them.
    #[test]
    fn mix_workload_replays_through_the_real_planner_and_packed_plans() {
        use crate::pro_paged_kv::{Config as KvConfig, PagedKv};
        use crate::pro_schedule::{prefill_delayer::ProPrefillDelayer, SequenceCompletion};
        use crate::pro_flashmla_v4::Compression;
        let workload: serde_json::Value = match std::env::var_os("PRO_PLAN_REPLAY_WORKLOAD") {
            Some(path) => serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap(),
            None => {
                // Built-in sample: prompt lengths around the measured mix (p50 ~40, p90 ~240, long docs).
                let lengths = [9, 36, 37, 44, 55, 21, 128, 129, 231, 246, 396, 694, 1500, 852, 3, 64, 65, 300, 6000, 8191];
                let clients: Vec<serde_json::Value> = (0..24).map(|client| serde_json::json!((0..4).map(|n| {
                    let len = lengths[(client * 7 + n * 3) % lengths.len()];
                    let max = [64, 256, 1024][(client + n) % 3];
                    serde_json::json!(["sharegpt", len, max, 0])
                }).collect::<Vec<_>>())).collect();
                serde_json::json!({"phases": {"sample": clients}})
            }
        };
        // The official shape's full 8192-token waves too (R2 E-19 prefill futures).
        let mut workload = workload;
        workload["phases"]["official_waves"] = serde_json::json!((0..64).map(|_| serde_json::json!([["full", 8192, 24, 0], ["full", 8192, 24, 0]])).collect::<Vec<_>>());
        let workload = workload;
        // "+V8": the same planner, the worker's V8 phase 1 (`variable_packed_prepare`).
        let configs: [(&str, fn(&mut ProScheduler)); 11] = [
            ("B", |s| s.enable_variable_tail_padding().unwrap()),
            ("A", |s| s.enable_no_mixed_steps().unwrap()),
            ("A+B+V5", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
            }),
            ("B+V5", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
            }),
            // A + V5 without tail padding (tails split down).
            ("A+V5", |s| {
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
            }),
            ("A+B+V5+V8", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
            }),
            // The 256 / 512 span buckets (with V8 on the workers).
            ("A+B+V5+V8+P2f", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
                s.enable_variable_span_buckets_with_diag(None).unwrap();
            }),
            // Varlen prefill (`[scheduler] varlen_prefill`): the same planner; every prefill
            // step of a rank is one varlen block with one batched compressor plan per ratio.
            ("A+B+V5+V8+P2f+varlen", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
                s.enable_variable_span_buckets_with_diag(None).unwrap();
            }),
            // Whole variable spans (`[scheduler] variable_whole_spans`) over varlen: a chunk
            // takes the remaining rows up to the budget, unpadded.
            ("A+B+V5+V8+P2f+varlen+whole", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
                s.enable_variable_span_buckets_with_diag(None).unwrap();
                s.enable_variable_whole_spans().unwrap();
            }),
            // D5a, unpadded tails (`[scheduler] variable_unpadded_tails`) over varlen: the padded
            // tails' cuts, without their padding rows.
            ("A+B+V5+V8+P2f+varlen+unpadded", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
                s.enable_variable_span_buckets_with_diag(None).unwrap();
                s.enable_variable_unpadded_tails().unwrap();
            }),
            // Varlen 2048 (soak ledger Q2.6 16.76): 2048 variable rows of whole spans, no span
            // buckets or unpadded tails; a rank's block takes up to 2048 rows.
            ("A+B+V8+varlen+2048+whole", |s| {
                s.enable_variable_tail_padding().unwrap();
                s.enable_no_mixed_steps().unwrap();
                s.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
                s.enable_variable_whole_spans().unwrap();
            }),
        ];
        const EPOCH: u64 = 71;
        let mut dump = std::env::var_os("PRO_PLAN_REPLAY_DUMP")
            .map(|path| std::io::BufWriter::new(std::fs::File::create(path).unwrap()));
        // PRO_PLAN_REPLAY_CONFIGS ("A+V5,B"): replay only these configurations.
        let only = std::env::var("PRO_PLAN_REPLAY_CONFIGS").ok();
        for (name, configure) in configs {
            if only.as_deref().is_some_and(|only| !only.split(',').any(|n| n == name)) {
                continue;
            }
            for (phase, clients) in workload["phases"].as_object().unwrap() {
                let clients: Vec<Vec<(usize, usize)>> = clients.as_array().unwrap().iter().map(|seq| seq.as_array().unwrap().iter()
                    .map(|request| (request[1].as_u64().unwrap() as usize, request[2].as_u64().unwrap() as usize))
                    // The server refuses prompts that do not fit the context with their output.
                    .filter(|&(prompt, max)| prompt >= 1 && prompt + max <= 9472)
                    .collect()).collect();
                let mut scheduler = ProScheduler::new_full_prefill_8192(EPOCH, 64).unwrap();
                scheduler.enable_variable_full_prefill().unwrap();
                configure(&mut scheduler);
                let variable_rows = if name.contains("2048") {
                    BIG_VARLEN_PREFILL_ROWS
                } else if name.contains("V5") {
                    WIDE_PACKED_BF16_PREFILL_ROWS
                } else {
                    MAX_PACKED_BF16_PREFILL_ROWS
                };
                let mut delayer = ProPrefillDelayer::default();
                let mut pages: Vec<PagedKv> = (0..DP_OWNERS).map(|owner| PagedKv::new(KvConfig {
                    owner, epoch: EPOCH, slots: 32, max_context: 9472, prefill_tokens_per_owner: FULL_PREFILL_PROMPT,
                }).unwrap().with_b32_padding().unwrap()).collect();
                let mut next = vec![0usize; clients.len()];
                let mut backlog: Vec<usize> = (0..clients.len()).collect();
                let mut owner_of = std::collections::HashMap::new();
                let (mut steps, mut done, mut prefill_steps, mut max_padding) = (0usize, 0usize, 0usize, 0usize);
                let mut padded_aggregates = 0usize;
                // V8: owner steps whose spans run as one packed aggregate, per dense-chain bucket.
                let mut packed_spans = std::collections::BTreeMap::<usize, usize>::new();
                // Varlen: owner steps replayed and their batched (compress, write) plan rows.
                let (mut varlen_steps, mut varlen_plan_rows) = (0usize, [0usize; 2]);
                // Varlen 2048: owner steps whose block takes the 2048 bucket.
                let mut big_blocks = 0usize;
                let mut chained: Option<std::sync::Arc<RankLocalStepPlan>> = None;
                let mut futures = 0usize;
                let mut idle = 0usize;
                let total: usize = clients.iter().map(Vec::len).sum();
                while done < total && steps < 200_000 {
                    // Arrivals: a client's next request goes to the least loaded owner.
                    backlog.retain(|&client| {
                        let Some(&(prompt, max)) = clients[client].get(next[client]) else { return false };
                        let load: Vec<usize> = scheduler.resident_counts().iter().zip(scheduler.waiting_counts())
                            .map(|(r, w)| r + w).collect();
                        let owner = (0..DP_OWNERS).min_by_key(|&o| load[o]).unwrap();
                        let tokens: Vec<i32> = (0..prompt).map(|t| 100 + ((t * 31 + client) % 5000) as i32).collect();
                        match scheduler.submit(owner, tokens, max) {
                            Ok(id) => { owner_of.insert(id.ordinal, client); next[client] += 1; false }
                            Err(_) => true,
                        }
                    });
                    let plan = match chained.take() {
                        Some(plan) => plan,
                        None => {
                            let (_, plan) = delayer.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
                            // The delayer may hold admissions back for up to 30 passes with
                            // nothing resident; more idle passes in a row are a stall.
                            let Some(plan) = plan else {
                                idle += 1;
                                assert!(idle <= 64, "{name}/{phase}: {idle} idle passes in a row with work left");
                                continue;
                            };
                            idle = 0;
                            scheduler.mark_dispatched(plan.id).unwrap();
                            plan
                        }
                    };
                    steps += 1;
                    // PRO_PLAN_REPLAY_DUMP=<file>: each prefill step's spans per rank, as
                    // [token rows, real rows, first position].
                    if plan.rank_modes.contains(&Some(Phase::Prefill)) {
                        if let Some(out) = dump.as_mut() {
                            use std::io::Write;
                            let ranks: Vec<Vec<[usize; 3]>> = plan.ranks.iter().zip(&plan.rank_modes).map(|(rank, mode)| {
                                if *mode != Some(Phase::Prefill) { return Vec::new(); }
                                rank.sequences.iter().map(|span| [span.tokens.len(), span.positions.len(), span.positions.start]).collect()
                            }).collect();
                            writeln!(out, "{}", serde_json::json!({"config": name, "phase": phase, "step": steps, "ranks": ranks})).unwrap();
                        }
                    }
                    rank_local_sizes_with_variable(&plan, EPOCH, 9472, 32, 32, FULL_PREFILL_PROMPT, Some(variable_rows), name.contains('B'), name.contains("P2f"),
                                                   name.contains("+varlen"), None)
                        .unwrap_or_else(|error| panic!("{name}/{phase} step {steps}: worker plan validation: {error}"));
                    if plan.rank_modes.contains(&Some(Phase::Prefill)) {
                        prefill_steps += 1;
                    }
                    for (owner, book) in pages.iter_mut().enumerate() {
                        book.prepare(&plan).unwrap_or_else(|error| panic!("{name}/{phase} step {steps} owner {owner}: paged KV: {error:?}"));
                        book.mark_dispatched(plan.id).unwrap();
                        let rank = &plan.ranks[owner];
                        if plan.rank_modes[owner] != Some(Phase::Prefill) || rank.tokens.len() == FULL_PREFILL_PROMPT {
                            continue;
                        }
                        let v8 = name.contains("+V8");
                        if let Err(error) = replay_rank_operator_admissions(rank, v8, name.contains("+varlen"), variable_rows) {
                            panic!("{name}/{phase} step {steps} owner {owner}: {error}");
                        }
                        if packed_ffn_tokens(&rank.tokens, v8).len() != rank.tokens.len() {
                            padded_aggregates += 1;
                        }
                        if let Some(layout) = v8.then(|| crate::real::pro_block_attention::PackedSpanLayout::new(
                            rank.sequences.iter().map(|span| (span.tokens.clone(), span.positions.clone())))).flatten()
                        {
                            *packed_spans.entry(layout.rows()).or_default() += 1;
                        }
                        if name.contains("+varlen") {
                            let [c4, c128] = crate::real::pro_compressor::replay_varlen_compression(book, plan.id, &rank.sequences)
                                .unwrap_or_else(|error| panic!("{name}/{phase} step {steps} owner {owner}: varlen: {error}"));
                            varlen_plan_rows[0] += c4.0 + c128.0;
                            varlen_plan_rows[1] += c4.1 + c128.1;
                            varlen_steps += 1;
                            let block = crate::real::pro_packed_attention::varlen::VarlenLayout::new(&rank.sequences).unwrap();
                            assert!(block.rows() <= variable_rows.max(WIDE_PACKED_BF16_PREFILL_ROWS),
                                    "{name}/{phase}: a {}-row block", block.rows());
                            big_blocks += usize::from(block.rows() > WIDE_PACKED_BF16_PREFILL_ROWS);
                        }
                        let padding: usize = rank.sequences.iter().map(|span| span.tokens.len() - span.positions.len()).sum();
                        max_padding = max_padding.max(padding);
                        for span in &rank.sequences {
                            // Whole spans and unpadded tails: any unpadded width up to the rank's rows.
                            let unpadded_widths = name.ends_with("+whole") || name.ends_with("+unpadded");
                            let any_width = unpadded_widths && span.tokens.len() == span.positions.len()
                                && span.tokens.len() <= variable_rows;
                            assert!(any_width || packed_prefill_span_supported(span.tokens.len(), variable_rows),
                                    "{name}/{phase}: span rows {}", span.tokens.len());
                            if unpadded_widths {
                                assert_eq!(span.tokens.len(), span.positions.len(), "{name}/{phase}: a span is padded");
                            }
                        }
                        // The aggregate's packed layer plan, BF16 sparse prefill gather and
                        // (C4) index writer / raw score, each against its own admission.
                        for compression in [Compression::None, Compression::C4, Compression::C128] {
                            crate::real::pro_packed_attention::replay_packed_plan(book, plan.id, owner, compression, variable_rows, &rank.sequences,
                                                                                  name.contains("+varlen"))
                                .unwrap_or_else(|error| panic!("{name}/{phase} step {steps} owner {owner} {compression:?}: packed plan: {error}"));
                        }
                    }
                    let acks: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                        step: plan.id, owner,
                        sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
                            logprobs: Vec::new(), accepted: Vec::new(), draft: None, request: span.request, slot: span.slot,
                            positions: span.positions.clone(), sampled_token: span.sample.then_some(11),
                        }).collect(),
                    });
                    // R2 E-19: the serving planner plans the pass after a dispatched full
                    // prefill before it completes; its future is then the next step.
                    let events = match delayer.prefill_future(&mut scheduler, plan.id).unwrap() {
                        Some(_) => {
                            futures += 1;
                            let (events, next) = scheduler.complete_with_prefill_future(plan.id, &acks).unwrap();
                            chained = Some(next);
                            events
                        }
                        None => scheduler.complete_step(plan.id, &acks).unwrap(),
                    };
                    for (owner, book) in pages.iter_mut().enumerate() {
                        book.validate_drained(&acks[owner]).unwrap();
                        book.commit_drained(&acks[owner]).unwrap();
                    }
                    for event in events {
                        if event.finish.is_some() {
                            if let Some(slot) = event.slot {
                                pages[slot.owner].retire(event.request, slot).unwrap();
                            }
                            done += 1;
                            backlog.push(owner_of.remove(&event.request.ordinal).unwrap());
                        }
                    }
                }
                assert_eq!(done, total, "{name}/{phase}: {done} of {total} finished in {steps} steps");
                eprintln!("REPLAY {name} {phase}: {total} requests, {steps} steps, {prefill_steps} with prefill, {futures} prefill futures, max padding rows per owner step {max_padding}, {padded_aggregates} FFN aggregates padded, packed span aggregates by bucket {packed_spans:?}, varlen owner steps {varlen_steps} (batched plan rows compress / write {varlen_plan_rows:?}), 2048-row blocks {big_blocks}");
                // The official waves are full 8192-token prompts (their own path).
                if name.contains("+varlen") && phase != "official_waves" {
                    assert!(varlen_steps > 0, "{name}/{phase}: no varlen step replayed");
                    assert_eq!(big_blocks > 0, name.contains("2048"), "{name}/{phase}: {big_blocks} 2048-row blocks");
                }
            }
        }
    }

    /// An unpadded variable span of a non-bucket width (the planner's whole spans) passes
    /// the workers' plan check only under varlen prefill; without it the plan is refused,
    /// never run on the per-span path.
    #[test]
    fn whole_variable_spans_pass_the_worker_check_only_with_varlen() {
        let mut scheduler = ProScheduler::new_full_prefill_8192(73, 8).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        scheduler.enable_variable_whole_spans().unwrap();
        scheduler.submit(0, vec![7; 77], 3).unwrap();
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        let span = &plan.ranks[0].sequences[0];
        assert_eq!((span.tokens.len(), span.positions.len()), (77, 77));
        let check = |varlen| rank_local_sizes_with_variable(&plan, 73, 9472, 32, 32, FULL_PREFILL_PROMPT,
                                                           Some(1024), true, true, varlen, None);
        assert_eq!(check(true).unwrap()[0], 77);
        assert!(check(false).is_err());
    }

    /// Varlen 2048: a 2048-row whole span passes the workers' plan check at the 2048-row
    /// capacity under varlen prefill only; 2049 rows, the 1024-row capacity, and other
    /// capacities are refused.
    #[test]
    fn a_2048_row_whole_span_passes_the_worker_check_at_capacity_2048() {
        let mut scheduler = ProScheduler::new_full_prefill_8192(74, 8).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
        scheduler.enable_variable_whole_spans().unwrap();
        scheduler.submit(0, vec![7; 8191], 3).unwrap();
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        let span = &plan.ranks[0].sequences[0];
        assert_eq!((span.tokens.len(), span.positions.len()), (2048, 2048));
        let check = |plan: &RankLocalStepPlan, rows: usize, varlen: bool| rank_local_sizes_with_variable(
            plan, 74, 9472, 32, 32, FULL_PREFILL_PROMPT, Some(rows), true, false, varlen, None);
        assert_eq!(check(&plan, BIG_VARLEN_PREFILL_ROWS, true).unwrap()[0], 2048);
        assert!(check(&plan, BIG_VARLEN_PREFILL_ROWS, false).is_err(), "2048 rows need varlen prefill");
        assert!(check(&plan, WIDE_PACKED_BF16_PREFILL_ROWS, true).is_err(), "the 1024-row capacity");
        assert!(check(&plan, 1536, true).is_err(), "no other capacity");
        // The same step one row wider (2049 rows on owner 0) is refused.
        let mut wider: RankLocalStepPlan = serde_json::from_value(serde_json::to_value(&*plan).unwrap()).unwrap();
        wider.ranks[0].tokens.push(7);
        let last = wider.ranks[0].sequences.last_mut().unwrap();
        last.tokens.end += 1;
        last.positions.end += 1;
        for offset in &mut wider.global_token_offsets[1..] {
            *offset += 1;
        }
        assert_eq!(wider.ranks[0].tokens.len(), 2049);
        assert!(check(&wider, BIG_VARLEN_PREFILL_ROWS, true).is_err());
    }

    /// The release planner with a long region and the long prefill blocks (2048 variable rows of
    /// whole spans, no mixed steps, the long prefill limit at `interval`).
    fn long_block_scheduler(epoch: u64, long_pages: usize, interval: usize) -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(epoch, 8).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
        scheduler.enable_variable_whole_spans().unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler.enable_long_requests(long_pages).unwrap();
        if interval > 0 {
            scheduler.enable_long_prefill_interval(interval).unwrap();
        }
        scheduler.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS).unwrap();
        scheduler
    }

    /// Long prefill blocks: the workers' plan check gives an owner's long-geometry prefill step
    /// the 8192-row capacity and keeps it off the M8192 path (an 8192-row long block is no
    /// official prompt), while a short-geometry step keeps 2048 rows and the official prompt
    /// keeps its M8192 step; without the long capacity the same long block is refused.
    #[test]
    fn a_long_block_passes_the_worker_check_and_keeps_off_the_m8192_path() {
        let mut scheduler = long_block_scheduler(75, 100, 0);
        // 30,000 tokens asking for 16 more: a long request (the region holds its 82 pages).
        let long = scheduler.submit(0, vec![7; 30_000], 16).unwrap();
        let official = scheduler.submit(1, vec![9; FULL_PREFILL_PROMPT], 3).unwrap();
        let check = |plan: &RankLocalStepPlan, long_rows: Option<usize>| rank_local_sizes_with_variable(
            plan, 75, 9472, 32, 32, FULL_PREFILL_PROMPT, Some(BIG_VARLEN_PREFILL_ROWS), true, false, true, long_rows);
        let mut chunks = Vec::new();
        for _ in 0..16 {
            let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            assert!(check(&plan, Some(LONG_VARLEN_PREFILL_ROWS)).is_ok());
            if plan.rank_modes[0] != Some(Phase::Prefill) {
                // A decode pass (owner 1's official request decodes between the prefill steps).
                scheduler.mark_dispatched(plan.id).unwrap();
                let acks: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                    step: plan.id, owner,
                    sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
                        logprobs: Vec::new(), accepted: Vec::new(), draft: None, request: span.request, slot: span.slot,
                        positions: span.positions.clone(), sampled_token: span.sample.then_some(11),
                    }).collect(),
                });
                scheduler.complete_step(plan.id, &acks).unwrap();
                if chunks.last().is_some_and(|range: &std::ops::Range<usize>| range.end == 30_000) {
                    break;
                }
                continue;
            }
            let rank = &plan.ranks[0];
            let span = &rank.sequences[0];
            assert_eq!(span.request, long);
            chunks.push(span.positions.clone());
            assert_eq!(check(&plan, Some(LONG_VARLEN_PREFILL_ROWS)).unwrap()[0], rank.tokens.len());
            let long_geometry = crate::pro_geometry::long_geometry_step(&rank.sequences);
            assert!(!official_full_prefill_rank(plan.rank_modes[0], rank));
            if rank.tokens.len() > BIG_VARLEN_PREFILL_ROWS {
                assert!(long_geometry, "only a long-geometry step takes more than 2048 rows");
                assert!(check(&plan, None).is_err(), "the 2048-row capacity refuses a long block");
            }
            // The official prompt on owner 1 keeps its M8192 step in the first pass.
            if plan.rank_modes[1] == Some(Phase::Prefill) {
                assert_eq!(plan.ranks[1].sequences[0].request, official);
                assert!(official_full_prefill_rank(plan.rank_modes[1], &plan.ranks[1]));
            }
            scheduler.mark_dispatched(plan.id).unwrap();
            let acks: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                step: plan.id, owner,
                sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
                    logprobs: Vec::new(), accepted: Vec::new(), draft: None, request: span.request, slot: span.slot,
                    positions: span.positions.clone(), sampled_token: span.sample.then_some(11),
                }).collect(),
            });
            scheduler.complete_step(plan.id, &acks).unwrap();
        }
        // 2048 rows while a chunk ends within the short context, then 8192-row blocks across it.
        assert_eq!(chunks, [0..2048, 2048..10_240, 10_240..18_432, 18_432..26_624, 26_624..30_000]);
        // A long capacity beside other variable rows is refused.
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        assert!(rank_local_sizes_with_variable(&plan, 75, 9472, 32, 32, FULL_PREFILL_PROMPT, Some(1024), true, false, true,
                                               Some(LONG_VARLEN_PREFILL_ROWS)).is_err());
        assert!(rank_local_sizes_with_variable(&plan, 75, 9472, 32, 32, FULL_PREFILL_PROMPT, Some(BIG_VARLEN_PREFILL_ROWS),
                                               true, false, true, Some(4096)).is_err());
    }

    /// End to end on the CPU: a 1M request (1,048,559 tokens) with the long prefill blocks and
    /// short requests arriving next to it and on other owners run closed loop through the real
    /// planner, every owner's paged KV with its long region, the workers' plan check, the routing
    /// rule (no step reaches the M8192 path), the varlen block layout, every operator's own row
    /// admission and, on each long block, the long workspace's admissions (fused C4 writer,
    /// device score, nonpaged indexer calls, long gather against the long FlashMLA bridge). The
    /// long request's chunks are 2048 rows while they end within the short context, then 8192 a
    /// step; short requests keep 2048-row steps (at most 2048 rows beside a long block); and the
    /// long chunks wait the long block wait (4 decode passes after each).
    #[test]
    fn long_prefill_blocks_replay_through_the_planner_page_books_and_worker_checks() {
        use crate::pro_paged_kv::{Config as KvConfig, PagedKv};
        use crate::real::pro_packed_attention::varlen::VarlenLayout;
        const EPOCH: u64 = 77;
        let long_pages = crate::pro_geometry::long_pool_min_pages(crate::pro_geometry::LONG_MAX_CONTEXT);
        let mut scheduler = long_block_scheduler(EPOCH, long_pages, 16);
        let mut pages: Vec<PagedKv> = (0..DP_OWNERS).map(|owner| PagedKv::new(KvConfig {
            owner, epoch: EPOCH, slots: 32, max_context: 9472, prefill_tokens_per_owner: FULL_PREFILL_PROMPT,
        }).unwrap().with_b32_padding().unwrap().with_long_region(long_pages).unwrap()).collect();
        let prompt = crate::pro_geometry::LONG_MAX_CONTEXT - 17;
        let long = scheduler.submit(0, (0..prompt).map(|t| 100 + (t % 5000) as i32).collect(), 16).unwrap();
        // Decode work on owner 1 from the start to past the long prefill (about 520 decode
        // passes), so the long prefill limit acts throughout.
        scheduler.submit(1, vec![50; 64], 9300).unwrap();
        let (mut steps, mut long_rows, mut long_blocks, mut shared_blocks) = (0usize, Vec::new(), 0usize, 0usize);
        let (mut decode_passes, mut waits) = (0usize, Vec::new());
        let (mut c128_device_blocks, mut widest) = (0usize, 0usize);
        let mut long_done = false;
        while !long_done && steps < 40_000 {
            steps += 1;
            // Short prompts arrive now and then, on the long request's owner and elsewhere.
            if steps % 37 == 0 {
                let _ = scheduler.submit(0, vec![60; 1 + steps % 3000], 4);
                let _ = scheduler.submit(2, vec![61; 2048 + steps % 5000], 4);
            }
            let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { continue };
            scheduler.mark_dispatched(plan.id).unwrap();
            rank_local_sizes_with_variable(&plan, EPOCH, 9472, 32, 32, FULL_PREFILL_PROMPT, Some(BIG_VARLEN_PREFILL_ROWS), true,
                                           false, true, Some(LONG_VARLEN_PREFILL_ROWS))
                .unwrap_or_else(|error| panic!("step {steps}: worker plan validation: {error}"));
            if plan.mode == RankLocalMode::Decode {
                decode_passes += 1;
            }
            for (owner, book) in pages.iter_mut().enumerate() {
                book.prepare(&plan).unwrap_or_else(|error| panic!("step {steps} owner {owner}: paged KV: {error:?}"));
                book.mark_dispatched(plan.id).unwrap();
                let rank = &plan.ranks[owner];
                if plan.rank_modes[owner] != Some(Phase::Prefill) {
                    continue;
                }
                assert!(!official_full_prefill_rank(plan.rank_modes[owner], rank), "step {steps}: no official prompt here");
                let long_geometry = crate::pro_geometry::long_geometry_step(&rank.sequences);
                let capacity = if long_geometry { LONG_VARLEN_PREFILL_ROWS } else { BIG_VARLEN_PREFILL_ROWS };
                let block = VarlenLayout::new(&rank.sequences).unwrap();
                assert!(rank.tokens.len() <= capacity && block.rows() <= capacity, "step {steps} owner {owner}");
                replay_rank_operator_admissions(rank, true, true, capacity)
                    .unwrap_or_else(|error| panic!("step {steps} owner {owner}: {error}"));
                crate::real::pro_compressor::replay_varlen_compression(book, plan.id, &rank.sequences)
                    .unwrap_or_else(|error| panic!("step {steps} owner {owner}: varlen: {error}"));
                let chunk: usize = rank.sequences.iter().filter(|span| span.request == long).map(|span| span.tokens.len()).sum();
                let others = rank.tokens.len() - chunk;
                assert!(others <= BIG_VARLEN_PREFILL_ROWS, "step {steps}: {others} rows beside the long chunk");
                if chunk > 0 {
                    let span = rank.sequences.iter().find(|span| span.request == long).unwrap();
                    long_rows.push((span.positions.clone(), others));
                    waits.push(decode_passes);
                    decode_passes = 0;
                }
                if long_geometry {
                    // The C128 device combine against the host plan on the first long blocks, every
                    // 32nd and the last (the host plan at 1M is 8192 x 8320 entries).
                    let compare = long_blocks < 2 || long_blocks % 32 == 0 || rank.sequences.iter()
                        .any(|span| span.request == long && span.positions.end == prompt);
                    let (_, width, takes) = crate::real::pro_packed_attention::replay_long_block(
                        book, plan.id, &rank.sequences, block.rows(), compare,
                    ).unwrap_or_else(|error| panic!("step {steps} owner {owner}: long block: {error}"));
                    c128_device_blocks += usize::from(takes && rank.tokens.len() > BIG_VARLEN_PREFILL_ROWS);
                    widest = widest.max(width);
                    long_blocks += usize::from(rank.tokens.len() > BIG_VARLEN_PREFILL_ROWS);
                    shared_blocks += usize::from(chunk > 0 && others > 0);
                } else {
                    assert!(rank.tokens.len() <= BIG_VARLEN_PREFILL_ROWS);
                }
            }
            let acks: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                step: plan.id, owner,
                sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
                    logprobs: Vec::new(), accepted: Vec::new(), draft: None, request: span.request, slot: span.slot,
                    positions: span.positions.clone(), sampled_token: span.sample.then_some(11),
                }).collect(),
            });
            let events = scheduler.complete_step(plan.id, &acks).unwrap();
            for (owner, book) in pages.iter_mut().enumerate() {
                book.validate_drained(&acks[owner]).unwrap();
                book.commit_drained(&acks[owner]).unwrap();
            }
            for event in events {
                if let (Some(_), Some(slot)) = (event.finish, event.slot) {
                    pages[slot.owner].retire(event.request, slot).unwrap();
                    long_done |= event.request == long;
                }
            }
        }
        assert!(long_done, "the 1M request finishes within {steps} steps");
        // The chunks tile the prompt: four 2048-row chunks within the short context, then 8192
        // rows a step (rows beside a chunk come out of the block's 8192 only at its tail).
        let positions: Vec<_> = long_rows.iter().map(|(range, _)| range.clone()).collect();
        assert_eq!(positions.first(), Some(&(0..2048)));
        assert_eq!(positions[1], 2048..10_240, "the first long block crosses the short context");
        assert!(positions.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert_eq!(positions.last().map(|range| range.end), Some(prompt));
        assert!(positions[1..positions.len() - 1].iter().all(|range| range.len() == LONG_VARLEN_PREFILL_ROWS));
        assert_eq!(positions.len(), 1 + (prompt - 2048).div_ceil(LONG_VARLEN_PREFILL_ROWS));
        assert!(long_blocks >= 127 && shared_blocks <= 1, "{long_blocks} long blocks, {shared_blocks} shared");
        // The 8192-row blocks whose C128 plan leaves the resident workspace (rows past 128K,
        // width above 1152) take the device combine, up to the widest rows (8320 at 1M).
        assert!((110..=115).contains(&c128_device_blocks) && widest == 8320,
                "{c128_device_blocks} device C128 blocks, widest {widest}");
        // The limit: 4 decode passes after the 2048-row chunk and after each 8192-row block
        // (decode work never stops on owner 1 while the request prefills).
        assert!(waits[1..].iter().all(|&wait| wait == crate::pro_schedule::LONG_BLOCK_WAIT), "{waits:?}");
        eprintln!("LONG REPLAY: {steps} steps, {} long chunks, {long_blocks} blocks above 2048 rows, {shared_blocks} shared, \
                   {c128_device_blocks} through the C128 device combine", positions.len());
    }

    /// A variable prefill aggregate of 129..=1023 rows reaches the
    /// packed FFN operators as 1024 rows whose tail is token 0 and routes nothing; the
    /// aggregates the operators take (at most 128, exactly 1024, the B32 decode) are unchanged.
    #[test]
    fn packed_ffn_pads_a_wide_variable_aggregate_to_1024_rows() {
        use crate::pro_schedule::{RequestId, SequenceSpan, SlotId};
        use crate::real::pro_f32_ops::packed_ffn_rows_supported;
        let span = |index: usize, tokens: Range<usize>, real: usize| SequenceSpan {
            request: RequestId { epoch: 1, ordinal: index as u64 },
            slot: SlotId { owner: 0, index, generation: 1 },
            positions: 0..real,
            tokens,
            sample: true,
        };
        for rows in [1usize, 8, 32, 64, 128, 1024] {
            let tokens = vec![7; rows];
            assert!(matches!(packed_ffn_tokens(&tokens, false), std::borrow::Cow::Borrowed(t) if t.len() == rows));
            assert!(packed_ffn_padding_rows(&[span(0, 0..rows, rows)], rows).is_empty());
        }
        for rows in [129usize, 256, 300, 1023] {
            let tokens: Vec<i32> = (0..rows as i32).map(|t| 100 + t).collect();
            let padded = packed_ffn_tokens(&tokens, false);
            assert_eq!(padded.len(), 1024);
            assert!(packed_ffn_rows_supported(padded.len()));
            assert_eq!(&padded[..rows], &tokens[..]);
            assert!(padded[rows..].iter().all(|&t| t == 0));
        }
        // The step that failed: two 128-row chunks; the second a padded tail of 100 real rows.
        let spans = [span(0, 0..128, 128), span(1, 128..256, 100)];
        assert_eq!(packed_ffn_padding_rows(&spans, 1024), vec![228..256, 256..1024]);
        assert_eq!(packed_ffn_padding_rows(&spans, 256), vec![228..256]);
        assert!(packed_ffn_padding_rows(&[], 0).is_empty());
        assert!(!packed_ffn_aggregate_admitted(0) && !packed_ffn_aggregate_admitted(1025));
        assert!(packed_ffn_aggregate_admitted(256));
        // Varlen 2048: an aggregate of 1025..=2047 rows runs as 2048 rows the same way.
        for rows in [1025usize, 1500, 2047, 2048] {
            let tokens: Vec<i32> = (0..rows as i32).map(|t| 100 + t).collect();
            let padded = packed_ffn_tokens(&tokens, false);
            assert_eq!(padded.len(), 2048);
            assert_eq!(packed_ffn_tokens(&tokens, true).len(), 2048);
            assert!(crate::real::pro_f32_ops::packed_ffn_block_rows_supported(padded.len()));
            assert!(!packed_ffn_rows_supported(padded.len()), "no operator takes 2048 rows whole");
            assert_eq!(&padded[..rows], &tokens[..]);
            assert!(padded[rows..].iter().all(|&t| t == 0));
            assert!(big_packed_ffn_aggregate_admitted(rows));
        }
        assert_eq!(packed_ffn_padding_rows(&[span(0, 0..1500, 1500)], 2048), vec![1500..2048]);
        assert!(!big_packed_ffn_aggregate_admitted(2049) && !big_packed_ffn_aggregate_admitted(0));
        // Long prefill blocks: an aggregate of 2049..=8192 rows runs as its 4096 / 8192 bucket
        // (the varlen block's own rows), padded the same way.
        for (rows, bucket) in [(2049usize, 4096), (4096, 4096), (4097, 8192), (6000, 8192), (8192, 8192)] {
            let tokens: Vec<i32> = (0..rows as i32).map(|t| 100 + t % 50).collect();
            let padded = packed_ffn_tokens(&tokens, true);
            assert_eq!(padded.len(), bucket);
            assert!(crate::real::pro_f32_ops::packed_ffn_block_rows_supported(bucket));
            assert!(padded[rows..].iter().all(|&t| t == 0));
            assert!(long_packed_ffn_aggregate_admitted(rows) && !big_packed_ffn_aggregate_admitted(rows));
        }
        assert!(!long_packed_ffn_aggregate_admitted(8193) && !long_packed_ffn_aggregate_admitted(0));
        // Above 8192 nothing is cut: the rows stay, and no packed FFN takes them.
        assert_eq!(packed_ffn_tokens(&[7; 8193], false).len(), 8193);
        assert!(!crate::real::pro_f32_ops::packed_ffn_block_rows_supported(8193));
        assert!(!crate::real::pro_f32_ops::packed_ffn_block_rows_supported(3072));
    }

}

#[cfg(test)]
mod varlen_embedding_tests {
    use super::span_token_rows;
    use crate::pro_schedule::{RequestId, SequenceSpan, SlotId};

    fn span(tokens: std::ops::Range<usize>) -> SequenceSpan {
        SequenceSpan {
            request: RequestId { epoch: 1, ordinal: 1 }, slot: SlotId { owner: 0, index: 0, generation: 0 },
            positions: 0..tokens.len(), tokens, sample: false,
        }
    }

    #[test]
    fn varlen_embedding_rows_follow_the_spans() {
        // Item B3: one embedding over the token array, each span gets its own rows.
        let spans = [span(0..5), span(5..9), span(12..20)];
        assert_eq!(span_token_rows(20, &spans).unwrap(), vec![0..5, 5..9, 12..20]);
        // Out of order, overlapping, empty or past the array: the per-span path stays.
        assert!(span_token_rows(20, &[span(5..9), span(0..5)]).is_err());
        assert!(span_token_rows(20, &[span(0..6), span(5..9)]).is_err());
        assert!(span_token_rows(20, &[span(0..5), span(5..5)]).is_err());
        assert!(span_token_rows(8, &[span(0..5), span(5..9)]).is_err());
    }
}

/// Cancellation as the owner workers see it, on the CPU: the planner, owner 0's page books
/// and slot cursors as the slot steps move them, and the identity check `retire_slots` runs.
#[cfg(test)]
mod cancel_tests {
    use super::*;
    use crate::pro_schedule::{Cancellation, Finish, ProScheduler, RequestEvent};

    const EPOCH: u64 = 41;

    /// How a test prepares an episode's next step on owner 0 ([`Owner::pass_with`]).
    type Continuation = dyn Fn(&mut PackedEpoch, &RankLocalStepPlan) -> Result<()>;

    /// Owner 0's worker: its page books (and prefix-cache tree) and its slot cursors.
    struct Owner {
        packed: PackedEpoch,
        cursors: Vec<SlotCursor>,
        /// With [`Self::note_finished`]: each matched request's prompt and output so far, which
        /// its finish hands to the tree as the batcher's `retire_slots` does.
        texts: Option<std::collections::HashMap<u64, (Vec<u32>, usize)>>,
    }

    impl Owner {
        fn new(prefix_cache: bool) -> Self {
            let packed = PackedEpoch::new(0, EPOCH, 9472, MAX_PLANNER_SLOTS_PER_OWNER, FULL_PREFILL_PROMPT).unwrap()
                .with_prefix_cache(prefix_cache).unwrap();
            Self { packed, cursors: vec![SlotCursor::default(); MAX_PLANNER_SLOTS_PER_OWNER], texts: None }
        }

        /// A long region of `long_pages` book pages and the long prefix cache (the tree keeps
        /// long-region pages), as `IG_PRO_LONG_POOL_PAGES` and `IG_PRO_LONG_PREFIX_CACHE=1` set up.
        fn with_long_cache(long_pages: usize) -> Self {
            let pages = crate::pro_paged_kv::PagedKv::new(crate::pro_paged_kv::Config {
                owner: 0, epoch: EPOCH, slots: MAX_PLANNER_SLOTS_PER_OWNER, max_context: 9472,
                prefill_tokens_per_owner: FULL_PREFILL_PROMPT,
            }).unwrap()
                .with_long_region(long_pages).unwrap()
                .with_prefix_cache().unwrap()
                .with_long_prefix_cache().unwrap();
            let packed = PackedEpoch {
                pages, pending: None, finished: Default::default(),
                prefix_cache: Some(crate::pro_prefix_cache::ProPrefixCache::new(false).unwrap()),
                long_room: super::super::packed_slots::long_room_flag(),
                kv_used: Default::default(),
            };
            Self { packed, cursors: vec![SlotCursor::default(); MAX_PLANNER_SLOTS_PER_OWNER], texts: None }
        }

        /// One planned pass, owner 0's part run as `stage_slot_plan` and the slot step run it:
        /// the cursor checks, a fresh slot adopting its prefix-cache hit, the page books, and the
        /// cursors once the step ran. Every owner's spans complete; the step's events are
        /// applied as the batcher sends them (`apply`).
        fn pass(&mut self, scheduler: &mut ProScheduler) -> Option<(Arc<RankLocalStepPlan>, Vec<RequestEvent>)> {
            self.pass_with(scheduler, None).unwrap()
        }

        /// [`Self::pass`]; with `continuation`, the step as the next step of a graph or verify
        /// episode prepares it instead (no eager stage: no tree checkpoint, no eviction ahead
        /// of it), when no slot opens in it. A preparation that fails is returned.
        fn pass_with(
            &mut self, scheduler: &mut ProScheduler, continuation: Option<&Continuation>,
        ) -> Result<Option<(Arc<RankLocalStepPlan>, Vec<RequestEvent>)>> {
            let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { return Ok(None) };
            self.run_planned(scheduler, plan, continuation).map(Some)
        }

        /// [`Self::pass_with`] of the step `plan` the scheduler just planned.
        fn run_planned(
            &mut self, scheduler: &mut ProScheduler, plan: Arc<RankLocalStepPlan>, continuation: Option<&Continuation>,
        ) -> Result<(Arc<RankLocalStepPlan>, Vec<RequestEvent>)> {
            let opens = plan.ranks[0].sequences.iter().any(|span| self.cursors[span.slot.index].request != Some(span.request));
            let continuation = continuation.filter(|_| !opens);
            let mut cold = 0;
            if let Some(phase) = plan.rank_modes[0] {
                for span in &plan.ranks[0].sequences {
                    let adopted = self.packed.prefix_cache.as_ref()
                        .map_or(0, |cache| cache.adoption_length(span.request.ordinal));
                    let fresh = self.cursors[span.slot.index]
                        .check_with_prefix(span.request, span.slot, span.positions.start, phase, adopted)
                        .unwrap();
                    if !fresh {
                        continue;
                    }
                    let Some(cache) = self.packed.prefix_cache.as_mut() else { continue };
                    if span.positions.start == 0 {
                        cold += 1;
                        if adopted > 0 {
                            cache.decline_adoption(span.request.ordinal, &mut self.packed.pages).unwrap();
                        }
                    } else {
                        let prefix = cache.take_adoption(span.request.ordinal).unwrap();
                        self.packed.pages.adopt(span.request, span.slot, &prefix).unwrap();
                    }
                }
            }
            match continuation {
                Some(prepare) => prepare(&mut self.packed, &plan)?,
                None => {
                    if let Some(cache) = self.packed.prefix_cache.as_mut() {
                        cache.checkpoint_ready(&mut self.packed.pages).unwrap();
                        cache.ensure_room_for(&mut self.packed.pages, cold, &plan.ranks[0].sequences).unwrap();
                    }
                    self.packed.pages.prepare(&plan).unwrap();
                }
            }
            if self.packed.prefix_cache.is_some() && continuation.is_none() {
                // The eager compressors leave the page-scoped state rows of every boundary; a
                // continuation marks its own step.
                self.packed.pages.set_page_scoped(plan.id).unwrap();
            }
            self.packed.pages.mark_dispatched(plan.id).unwrap();
            let done: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
                step: plan.id,
                owner,
                sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
                    logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: span.sample.then_some(17),
                }).collect(),
            });
            self.packed.pages.commit_drained(&done[0]).unwrap();
            advance_graph_slot_cursors(&mut self.cursors, &done[0]);
            scheduler.mark_dispatched(plan.id).unwrap();
            let events = scheduler.complete_step(plan.id, &done).unwrap();
            if let Some(texts) = self.texts.as_mut() {
                for event in &events {
                    if let (Some(token), Some((text, _))) = (event.token, texts.get_mut(&event.request.ordinal)) {
                        text.push(token as u32);
                    }
                }
            }
            self.apply(&events).unwrap();
            Ok((plan, events))
        }

        /// What owner 0 is sent for planner `events`: a `retire_slots` entry for each finished
        /// or cancelled request of its slots (the identity check, then its pages). Returns the
        /// slots it retired.
        fn apply(&mut self, events: &[RequestEvent]) -> Result<Vec<SlotId>> {
            let mut retired = Vec::new();
            for event in events.iter().filter(|event| event.finish.is_some()) {
                if let Some(slot) = event.slot.filter(|slot| slot.owner == 0) {
                    check_retirement(&self.cursors, 0, &[(event.request, slot)])?;
                    // Its committed tokens: the prompt and every output but the last.
                    let finished = self.texts.as_mut().filter(|_| event.finish != Some(Finish::Cancelled))
                        .and_then(|texts| texts.remove(&event.request.ordinal));
                    if let Some((mut text, prompt_len)) = finished {
                        text.pop();
                        ProModel::note_finished(&self.packed.finished, event.request, None, text, prompt_len)?;
                    }
                    self.packed.retire_request(event.request, slot)?;
                    self.cursors[slot.index].request = None;
                    retired.push(slot);
                }
            }
            Ok(retired)
        }

        /// The batcher's prefix match of a waiting request, as `match_prefix` and
        /// `set_cached_prefix` run it. Returns the hit.
        fn match_prefix(&mut self, scheduler: &mut ProScheduler, request: RequestId, prompt: &[i32]) -> usize {
            let prompt: Vec<u32> = prompt.iter().map(|&token| token as u32).collect();
            if let Some(texts) = self.texts.as_mut() {
                texts.insert(request.ordinal, (prompt.clone(), prompt.len()));
            }
            let cache = self.packed.prefix_cache.as_mut().unwrap();
            let hit = cache.admit(request.ordinal, None, &prompt, &mut self.packed.pages).unwrap();
            let cached = (hit.device_len + hit.host_len) as usize;
            scheduler.set_cached_prefix(0, request, cached).unwrap();
            cached
        }

        fn cancel(&mut self, scheduler: &mut ProScheduler, request: RequestId) -> Result<(RequestEvent, Vec<SlotId>)> {
            let Cancellation::Retired(event) = scheduler.cancel(request).unwrap() else {
                panic!("cancelled between steps");
            };
            assert_eq!(event.finish, Some(Finish::Cancelled));
            let retired = self.apply(&[event])?;
            Ok((event, retired))
        }
    }

    /// The release planner's shape with the prefix cache off: variable prompts in whole spans of
    /// up to 2048 rows, no mixed steps, late binding.
    fn release_scheduler() -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(EPOCH, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(2048).unwrap();
        scheduler.enable_variable_whole_spans().unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler.enable_late_binding();
        scheduler
    }

    fn prompt(seed: i32, len: usize) -> Vec<i32> {
        (0..len as i32).map(|i| 1000 + (seed * 7919 + i * 31) % 50_000).collect()
    }

    /// With the release defaults (prefix cache off), a request that arrives while another
    /// decodes is admitted at a decode pass (prefill and decode steps alternate) and holds its
    /// slot before its first prefill chunk runs. Cancelling it then must not retire that slot on
    /// its owner, which has never seen this generation.
    #[test]
    fn a_request_cancelled_before_its_first_chunk_retires_no_slot() {
        let mut scheduler = release_scheduler();
        let mut owner = Owner::new(false);
        let decoding = scheduler.submit(0, prompt(1, 300), 500).unwrap();
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        assert_eq!(plan.rank_modes[0], Some(Phase::Prefill));
        let late = scheduler.submit(0, prompt(2, 300), 500).unwrap();
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        assert_eq!(plan.rank_modes[0], Some(Phase::Decode), "prefill and decode steps alternate");
        assert_eq!(scheduler.resident_counts()[0], 2, "admitted at the decode pass");
        assert!(plan.ranks[0].sequences.iter().all(|span| span.request == decoding));

        let (event, retired) = owner.cancel(&mut scheduler, late).unwrap();
        assert_eq!((event.slot, retired), (None, Vec::new()), "nothing ran on its slot");
        assert_eq!(scheduler.resident_counts()[0], 1, "its slot is free again");
        // Nothing to release with the cache off.
        release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &[late]).unwrap();
        // The decoding request goes on.
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        assert_eq!(plan.ranks[0].sequences.iter().map(|span| span.request).collect::<Vec<_>>(), [decoding]);
    }

    /// A request cancelled after its first prefill chunk ran (here: while it decodes, and
    /// between two of its prefill chunks) still retires its slot on its owner, which then takes
    /// the slot's next generation.
    #[test]
    fn a_started_request_still_retires_its_slot() {
        let mut scheduler = release_scheduler();
        let mut owner = Owner::new(false);
        let decoding = scheduler.submit(0, prompt(1, 300), 500).unwrap();
        owner.pass(&mut scheduler).unwrap();
        owner.pass(&mut scheduler).unwrap();
        let (event, retired) = owner.cancel(&mut scheduler, decoding).unwrap();
        let slot = event.slot.expect("it ran on its slot");
        assert_eq!(retired, [slot]);

        // A 5000-token prompt takes three 2048-row chunks; cancel it after the first.
        let long = scheduler.submit(0, prompt(3, 5000), 8).unwrap();
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        let span = &plan.ranks[0].sequences[0];
        assert_eq!((span.request, span.positions.clone()), (long, 0..2048));
        assert_eq!(span.slot.index, slot.index, "the vacant slot again");
        assert!(span.slot.generation > slot.generation);
        let (event, retired) = owner.cancel(&mut scheduler, long).unwrap();
        assert_eq!((event.slot, retired), (Some(span.slot), vec![span.slot]));
        assert_eq!(scheduler.resident_counts()[0], 0);
        assert!(release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &[long]).is_ok(),
                "retired: no cursor names it");
        let ran = scheduler.submit(0, prompt(4, 300), 8).unwrap();
        owner.pass(&mut scheduler).unwrap();
        assert!(release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &[ran]).is_err(),
                "a release never names a request that ran here");
    }

    /// The release planner's shape with the prefix cache on: the cuts a prefix hit keeps
    /// (1024 rows, span buckets, unpadded tails), no mixed steps, no late binding.
    /// A long region two 12,000-token prompts and their outputs fill.
    const REGION_TIGHT: usize = 30;

    fn cache_scheduler() -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(EPOCH, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        scheduler.enable_variable_span_buckets_with_diag(None).unwrap();
        scheduler.enable_variable_unpadded_tails().unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler
    }

    /// With the prefix cache on, admission counts each prompt's next 128-row share of the
    /// owner's 1024 rows while the plan gives the oldest a whole 1024-row chunk, so one pass
    /// admits eight and runs one. Cancelling the seven others retires no slot; their owner
    /// releases their matches (tree locks, branch-point pins), and their slots take new
    /// requests. The running one still retires its slot when cancelled.
    #[test]
    fn eight_admitted_one_running_cancel_the_seven_others() {
        let mut scheduler = cache_scheduler();
        let mut owner = Owner::new(true);
        // A prompt that goes into the tree after its prefill (checkpoint), then finishes.
        let first = prompt(10, 2000);
        let id = scheduler.submit(0, first.clone(), 4).unwrap();
        assert_eq!(owner.match_prefix(&mut scheduler, id, &first), 0);
        for _ in 0..8 {
            owner.pass(&mut scheduler);
        }
        assert_eq!(scheduler.resident_counts()[0], 0, "it finished");
        let cache = |owner: &mut Owner| owner.packed.prefix_cache.as_mut().unwrap().held_locks();
        assert_eq!(cache(&mut owner), 0);

        // Six prompts that continue it (hits) and two that leave it inside its tombstoned
        // window (a branch-point pin each), each with 1,300 more tokens of its own.
        let mut ids = Vec::new();
        for seed in 0..8 {
            let mut text = if seed < 6 { first.clone() } else { first[..1600].to_vec() };
            text.extend(prompt(20 + seed, 1300));
            let id = scheduler.submit(0, text.clone(), 64).unwrap();
            let hit = owner.match_prefix(&mut scheduler, id, &text);
            assert_eq!(hit > 0, seed < 6, "request {seed}: hit {hit}");
            ids.push(id);
        }
        assert_eq!(cache(&mut owner), 8, "a lock per match");
        assert_eq!(owner.packed.pages.waiting_pins(), 2, "a pin per branch");
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        assert_eq!(scheduler.resident_counts()[0], 8, "eight admitted");
        let spans = &plan.ranks[0].sequences;
        assert_eq!(spans.len(), 1, "one runs");
        assert_eq!((spans[0].request, spans[0].positions.len()), (ids[0], 1024));
        let running = spans[0].slot;

        let mut vacated = Vec::new();
        for &id in &ids[1..] {
            let (event, retired) = owner.cancel(&mut scheduler, id).unwrap();
            assert_eq!((event.slot, retired), (None, Vec::new()), "no retirement for {id:?}");
            vacated.push(id);
        }
        assert_eq!(scheduler.resident_counts()[0], 1);
        // What the batcher sends the owner for them.
        release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &vacated).unwrap();
        assert_eq!(cache(&mut owner), 1, "only the running request's lock");
        assert_eq!(owner.packed.pages.waiting_pins(), 0);

        // A new request takes a vacated slot at its next generation and runs there.
        let mut text = first.clone();
        text.extend(prompt(40, 300));
        let new = scheduler.submit(0, text.clone(), 64).unwrap();
        assert!(owner.match_prefix(&mut scheduler, new, &text) > 0);
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        let span = plan.ranks[0].sequences.iter().find(|span| span.request == new).expect("the new request runs");
        assert_eq!((span.slot.index, span.slot.generation), (1, 2), "the first vacated slot, next generation");
        assert_eq!(scheduler.resident_counts()[0], 2);

        // The running request has run its chunks: cancelling it retires its slot as before.
        let (event, retired) = owner.cancel(&mut scheduler, ids[0]).unwrap();
        assert_eq!((event.slot, retired), (Some(running), vec![running]));
        assert_eq!(cache(&mut owner), 1, "the new request's lock");
    }

    /// What [`episode_with_a_retirement`] saw: the preparation that failed (its pass and error),
    /// each request's output tokens, the passes after which the long-room flag was down, the
    /// tree's long pages when the shorter request had retired, and the evictions for long pages.
    struct EpisodeRun {
        failure: Option<(usize, String)>,
        tokens: [usize; 2],
        no_room: Vec<usize>,
        tree_after_retirement: usize,
        long_evictions: u64,
    }

    /// The long prefix cache, a graph or verify episode with a retirement inside it: two long
    /// requests (12,000-token prompts, 2,400 and 900 output tokens) fill the owner's long region
    /// ([`REGION_TIGHT`]); eager steps run until both decode, then every step is the episode's
    /// next one, prepared by `continuation` (no eager stage), and with `note` the long-room flag
    /// is noted after each ([`super::super::packed_slots::note_long_room`], as the worker now
    /// does at each completion, evicting ahead for the next steps). The shorter one finishes inside the episode and its retirement hands its pages
    /// to the tree, not to the free lists, while the planner counts them free. With `lock`, a
    /// match of the retired request's tokens (a request the planner has not admitted) then
    /// locks its tree pages.
    fn episode_with_a_retirement(continuation: &Continuation, note: bool, lock: bool) -> EpisodeRun {
        let mut scheduler = cache_scheduler();
        scheduler.enable_long_requests(REGION_TIGHT).unwrap();
        scheduler.enable_rematch_after_retract();
        let mut owner = Owner::with_long_cache(REGION_TIGHT);
        owner.texts = Some(Default::default());
        let flag = super::super::packed_slots::long_room_flag();
        let mut ids = Vec::new();
        for (seed, output) in [(30, 2400), (31, 900)] {
            let text = prompt(seed, 12_000);
            let id = scheduler.submit(0, text.clone(), output).unwrap();
            assert_eq!(owner.match_prefix(&mut scheduler, id, &text), 0);
            ids.push(id);
        }
        let mut run = EpisodeRun { failure: None, tokens: [0; 2], no_room: Vec::new(), tree_after_retirement: 0, long_evictions: 0 };
        let mut episode = false;
        for pass in 0..4000 {
            let step = owner.pass_with(&mut scheduler, episode.then_some(continuation));
            let (plan, events) = match step {
                Ok(Some(step)) => step,
                Ok(None) => break,
                Err(error) => {
                    run.failure = Some((pass, error.to_string()));
                    break;
                }
            };
            for event in events.iter().filter(|event| event.token.is_some()) {
                run.tokens[ids.iter().position(|&id| id == event.request).unwrap()] += 1;
            }
            if run.tokens[1] == 900 && run.tree_after_retirement == 0 {
                run.tree_after_retirement = owner.packed.pages.long_tree_pages();
                if lock {
                    let mut text: Vec<u32> = prompt(31, 12_000).iter().map(|&token| token as u32).collect();
                    text.extend(std::iter::repeat_n(17, 899));
                    let cache = owner.packed.prefix_cache.as_mut().unwrap();
                    let hit = cache.admit(1 << 40, None, &text, &mut owner.packed.pages).unwrap();
                    assert!(hit.device_len as usize > crate::pro_geometry::SHORT_MAX_CONTEXT, "the retired request's long pages");
                }
            }
            episode |= plan.rank_modes[0] == Some(Phase::Decode) && plan.ranks[0].sequences.len() == 2;
            if episode && note {
                let packed = &mut owner.packed;
                super::super::packed_slots::note_long_room(&mut packed.pages, packed.prefix_cache.as_mut(), &flag).unwrap();
                if !flag.load(std::sync::atomic::Ordering::SeqCst) {
                    run.no_room.push(pass);
                }
            }
        }
        run.long_evictions = owner.packed.prefix_cache.as_ref().unwrap().stats().long_evictions;
        run
    }

    /// A reply decoded inside a graph or verify episode enters the tree when its request
    /// finishes, as one decoded by eager steps does: the next turn, the same text and more, hits
    /// the prompt and the reply up to its last whole page.
    #[test]
    fn a_reply_decoded_inside_an_episode_is_a_hit_for_the_next_turn() {
        let evicting: &Continuation = &|packed, plan| {
            super::super::packed_slots::prepare_continuation(&mut packed.pages, packed.prefix_cache.as_mut(), plan)
        };
        for continuation in [None, Some(evicting)] {
            let mut scheduler = cache_scheduler();
            let mut owner = Owner::new(true);
            owner.texts = Some(Default::default());
            let mut text = prompt(50, 600);
            let id = scheduler.submit(0, text.clone(), 500).unwrap();
            assert_eq!(owner.match_prefix(&mut scheduler, id, &text), 0);
            let mut episode = false;
            while let Some((plan, events)) = owner.pass_with(&mut scheduler, continuation.filter(|_| episode)).unwrap() {
                text.extend(events.iter().filter_map(|event| event.token));
                episode |= plan.rank_modes[0] == Some(Phase::Decode);
            }
            assert_eq!(text.len(), 1100);
            text.extend(prompt(51, 40));
            let next = scheduler.submit(0, text.clone(), 1).unwrap();
            assert_eq!(owner.match_prefix(&mut scheduler, next, &text), 1024, "episode {}", continuation.is_some());
        }
    }

    /// The episode with a retirement inside it ([`episode_with_a_retirement`]): the free lists
    /// alone (the episode's step preparation as it was) run out while the planner still counts
    /// room (`Exhausted(C4)`, the worker failing); the episode's preparation now evicts the
    /// retired request's tree pages first, as SGLang evicts for each allocation, and both
    /// requests finish with every output token, the long-room flag up throughout.
    #[test]
    fn an_episode_step_after_a_retirement_inside_it_evicts_the_tree_for_its_long_pages() {
        let free_lists_only: &Continuation = &|packed, plan| {
            packed.pages.prepare(plan)?;
            Ok(packed.pages.set_page_scoped(plan.id)?)
        };
        let before = episode_with_a_retirement(free_lists_only, false, false);
        let (pass, error) = before.failure.expect("the free lists alone run out");
        assert!(error.contains("Exhausted(C4)"), "pass {pass}: {error}");
        assert!(before.tree_after_retirement > 0, "the retirement handed its long pages to the tree");
        assert!(before.tokens[0] < 2400 && before.tokens[1] == 900, "{:?}", before.tokens);

        let evicting: &Continuation = &|packed, plan| {
            super::super::packed_slots::prepare_continuation(&mut packed.pages, packed.prefix_cache.as_mut(), plan)
        };
        for note in [false, true] {
            let after = episode_with_a_retirement(evicting, note, false);
            assert_eq!(after.failure, None, "note {note}");
            assert_eq!(after.tokens, [2400, 900], "note {note}: every output token");
            assert!(after.long_evictions > 0, "note {note}: the tree gave its long pages back");
            assert_eq!(after.no_room, Vec::<usize>::new(), "note {note}: room for the next steps throughout");
        }
    }

    /// The episode with a retirement inside it, the retired request's tree pages then locked by
    /// a match the planner does not count: nothing is evictable, so the episode's step would
    /// fail. The long-room flag goes down first, a step ahead and more, which ends the episode
    /// before that step (the serving layer then retracts a request on the owner instead).
    #[test]
    fn the_long_room_flag_goes_down_before_an_episode_step_finds_no_long_pages() {
        let evicting: &Continuation = &|packed, plan| {
            super::super::packed_slots::prepare_continuation(&mut packed.pages, packed.prefix_cache.as_mut(), plan)
        };
        let run = episode_with_a_retirement(evicting, true, true);
        let (pass, error) = run.failure.expect("locked tree pages cannot be evicted");
        assert!(error.contains("Exhausted(C4)"), "pass {pass}: {error}");
        let first = *run.no_room.first().expect("the flag went down");
        assert!(first + 1 < pass, "flag down after pass {first}, the step of pass {pass} failed");
        assert!(run.no_room.windows(2).all(|pair| pair[1] == pair[0] + 1) && *run.no_room.last().unwrap() + 1 == pass,
                "down from then on: {:?}", run.no_room);
    }

    /// The long prefix cache's last line of defence at an eager stage: a finished request's long
    /// pages sit in the tree, locked by a match the planner does not count, so the region holds
    /// less than the planner admits for two long prompts. The owner refuses the step that would
    /// run out before staging anything of it ([`PackedEpoch::check_eager_long_room`]); the
    /// planner drops the step and retracts the newer prompt (SGLang's `retract_decode`), whose
    /// slot retires; it is prefilled again once the other finished, and both get every output
    /// token. No request ends and the worker goes on.
    #[test]
    fn an_eager_step_the_long_region_cannot_hold_is_refused_and_a_request_retracted() {
        const REGION: usize = 26;
        let mut scheduler = cache_scheduler();
        scheduler.enable_long_requests(REGION).unwrap();
        scheduler.enable_rematch_after_retract();
        let mut owner = Owner::with_long_cache(REGION);
        owner.texts = Some(Default::default());
        let done = prompt(40, 12_000);
        let id = scheduler.submit(0, done.clone(), 4).unwrap();
        owner.match_prefix(&mut scheduler, id, &done);
        while owner.pass(&mut scheduler).is_some() {}
        let mut text: Vec<u32> = done.iter().map(|&token| token as u32).collect();
        text.extend([17; 3]);
        let cache = owner.packed.prefix_cache.as_mut().unwrap();
        let locked = cache.admit(1 << 40, None, &text, &mut owner.packed.pages).unwrap();
        assert!(locked.device_len as usize > crate::pro_geometry::SHORT_MAX_CONTEXT);

        let mut ids = Vec::new();
        for seed in [41, 42] {
            let text = prompt(seed, 12_000);
            let id = scheduler.submit(0, text.clone(), 32).unwrap();
            owner.match_prefix(&mut scheduler, id, &text);
            ids.push(id);
        }
        let (mut tokens, mut refusals, mut retracted) = ([0usize; 2], Vec::new(), Vec::new());
        for _ in 0..4000 {
            let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { break };
            let free = owner.packed.pages.long_available();
            let error = match owner.packed.check_eager_long_room(&plan.ranks[0].sequences) {
                Ok(()) => {
                    let (_, events) = owner.run_planned(&mut scheduler, plan, None).unwrap();
                    for event in events.iter().filter(|event| event.token.is_some()) {
                        tokens[ids.iter().position(|&id| id == event.request).unwrap()] += 1;
                    }
                    continue;
                }
                Err(error) => error,
            };
            let short = error.downcast_ref::<crate::pro_paged_kv::LongRoomShort>().expect("a long-room refusal").clone();
            assert_eq!(short.owner, 0);
            assert!(!short.requests.is_empty() && short.requests.iter().all(|request| ids.contains(request)), "{short:?}");
            assert!(owner.packed.pages.long_available() <= free, "nothing staged, only evicted");
            refusals.push(short);
            let outcome = scheduler.retract_for_long_room(Some(plan.id), &[0]).unwrap();
            assert_eq!(outcome.aborts, Vec::new(), "two holders: a retraction, no request ends");
            retracted.extend(outcome.retracted);
            // What the batcher sends the owner with the next pass.
            let events = scheduler.take_long_room_events();
            assert!(events.iter().all(|event| event.release && event.finish == Some(Finish::Cancelled)), "{events:?}");
            owner.apply(&events).unwrap();
            let unstarted: Vec<RequestId> = events.iter().filter(|event| event.slot.is_none()).map(|event| event.request).collect();
            release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &unstarted).unwrap();
        }
        assert!(!refusals.is_empty(), "the locked pages leave the region short");
        assert!(retracted.iter().all(|&request| request == ids[1]), "the newer prompt: {retracted:?}");
        assert_eq!(tokens, [32, 32], "every output token once");
        assert_eq!(scheduler.resident_counts()[0] + scheduler.waiting_counts()[0], 0);
    }

    /// A request requeued for the long region before its first chunk ran gives its match back
    /// on its owner: its event names no slot and releases the match (the lock on the tree's
    /// long pages, which nothing counts once the request is back in its queue), so the tree can
    /// evict them; matched again, it hits again and runs from its hit to its last token.
    #[test]
    fn a_long_request_requeued_before_its_first_chunk_releases_its_match() {
        const REGION: usize = 60;
        let mut scheduler = cache_scheduler();
        scheduler.enable_long_requests(REGION).unwrap();
        scheduler.enable_rematch_after_retract();
        let mut owner = Owner::with_long_cache(REGION);
        owner.texts = Some(Default::default());
        let first = prompt(60, 12_000);
        let id = scheduler.submit(0, first.clone(), 4).unwrap();
        owner.match_prefix(&mut scheduler, id, &first);
        while owner.pass(&mut scheduler).is_some() {}
        // A long request with more positions decodes (the cheaper victim is the matched one).
        let running_text = prompt(62, 13_000);
        let running = scheduler.submit(0, running_text.clone(), 400).unwrap();
        owner.match_prefix(&mut scheduler, running, &running_text);
        for _ in 0..40 {
            owner.pass(&mut scheduler);
        }
        let locks = |owner: &mut Owner| owner.packed.prefix_cache.as_mut().unwrap().held_locks();
        let before = locks(&mut owner);
        let mut text = first.clone();
        text.extend(prompt(61, 600));
        let id = scheduler.submit(0, text.clone(), 8).unwrap();
        scheduler.defer_to_match(0, id).unwrap();
        let hit = owner.match_prefix(&mut scheduler, id, &text);
        assert!(hit > crate::pro_geometry::SHORT_MAX_CONTEXT);
        assert_eq!(locks(&mut owner), before + 1);
        // Its owner refuses the step that admitted it; the long room requeues it.
        let plan = loop {
            let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            if plan.ranks[0].sequences.iter().any(|span| span.request == id) {
                break plan;
            }
            owner.run_planned(&mut scheduler, plan, None).unwrap();
        };
        let outcome = scheduler.retract_for_long_room(Some(plan.id), &[0]).unwrap();
        assert_eq!(outcome.retracted, vec![id]);
        let events = scheduler.take_long_room_events();
        assert_eq!(events.iter().map(|event| (event.request, event.slot, event.release)).collect::<Vec<_>>(), vec![(id, None, true)]);
        // What the batcher sends the owner for it (`release_prefix_matches`).
        owner.apply(&events).unwrap();
        release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &[id]).unwrap();
        assert_eq!(locks(&mut owner), before, "its lock is gone");
        // It waits for a match again: the planner asks for one once the region admits it.
        for _ in 0..2000 {
            if scheduler.pending_admissions([true; DP_OWNERS]).contains(&(0, id)) {
                break;
            }
            assert!(owner.pass(&mut scheduler).is_some(), "the running request goes on");
        }
        assert_eq!(scheduler.pending_admissions([true; DP_OWNERS]), vec![(0, id)]);
        assert_eq!(owner.match_prefix(&mut scheduler, id, &text), hit, "and hits again");
        let mut tokens = 0;
        while let Some((_, events)) = owner.pass(&mut scheduler) {
            tokens += events.iter().filter(|event| event.request == id && event.token.is_some()).count();
        }
        assert_eq!(tokens, 8);
        assert_eq!(locks(&mut owner), 0);
    }

    /// A discarded eager step gives its adoptions back: the fresh slot's resident leaves its page
    /// books (the tree keeps the pages, the lock stays with the match), the match gets its
    /// prefix again, and the step planned again in its place stages as the first one did.
    #[test]
    fn a_discarded_step_gives_its_adoption_back_and_stages_again() {
        const REGION: usize = 60;
        let mut scheduler = cache_scheduler();
        scheduler.enable_long_requests(REGION).unwrap();
        let mut owner = Owner::with_long_cache(REGION);
        owner.texts = Some(Default::default());
        let first = prompt(50, 12_000);
        let id = scheduler.submit(0, first.clone(), 4).unwrap();
        owner.match_prefix(&mut scheduler, id, &first);
        while owner.pass(&mut scheduler).is_some() {}
        let mut text = first.clone();
        text.extend(prompt(51, 600));
        let id = scheduler.submit(0, text.clone(), 8).unwrap();
        let hit = owner.match_prefix(&mut scheduler, id, &text);
        assert!(hit > crate::pro_geometry::SHORT_MAX_CONTEXT);
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        let span = plan.ranks[0].sequences[0].clone();
        assert_eq!((span.request, span.positions.start), (id, hit));
        let (locks, free) = (owner.packed.prefix_cache.as_mut().unwrap().held_locks(), owner.packed.pages.long_available());
        let stage = |owner: &mut Owner, plan: &RankLocalStepPlan| {
            let cache = owner.packed.prefix_cache.as_mut().unwrap();
            let prefix = cache.take_adoption(id.ordinal).unwrap();
            let generation = owner.packed.pages.slot_generation(span.slot.index).unwrap();
            owner.packed.pages.adopt(id, span.slot, &prefix).unwrap();
            owner.packed.pages.prepare(plan).unwrap();
            (prefix, generation)
        };
        let (prefix, generation) = stage(&mut owner, &plan);
        assert!(owner.packed.pages.resident(id));
        // The discard, as `discard_prepared_slot_step` runs it.
        owner.packed.pages.discard_prepared(plan.id).unwrap();
        owner.packed.pages.unadopt(id, span.slot, generation).unwrap();
        let cache = owner.packed.prefix_cache.as_mut().unwrap();
        cache.restore_adoption(id.ordinal, prefix).unwrap();
        assert!(!owner.packed.pages.resident(id));
        assert_eq!(cache.adoption_length(id.ordinal), hit);
        assert_eq!((cache.held_locks(), owner.packed.pages.long_available()), (locks, free), "as before the stage");
        assert!(owner.packed.pages.unadopt(id, span.slot, generation).is_err(), "once");
        scheduler.abandon_prepared(plan.id).unwrap();
        let again = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(again.ranks[0].sequences[0].slot, span.slot, "the same slot and generation");
        stage(&mut owner, &again);
        assert!(owner.packed.pages.resident(id));
    }

    /// The long prefix cache, the same eight with long prompts: a 12,000-token prompt goes into
    /// the tree whole (its long-region pages too); six prompts that continue it hit past the
    /// short context, two that leave it inside its tombstoned window pin the branch point.
    /// Cancelling the ones admitted that have not started retires no slot; their owner releases
    /// their locks and pins as the batcher asks (`release_prefix_matches`), and once the running
    /// one is cancelled too (a retirement), the tree holds no lock: a flush gives the whole long
    /// region back.
    #[test]
    fn long_prompts_cancelled_before_their_first_chunk_release_long_region_matches() {
        const REGION: usize = 200;
        let mut scheduler = cache_scheduler();
        scheduler.enable_long_requests(REGION).unwrap();
        scheduler.enable_rematch_after_retract();
        let mut owner = Owner::with_long_cache(REGION);
        let first = prompt(10, 12_000);
        let id = scheduler.submit(0, first.clone(), 4).unwrap();
        assert_eq!(owner.match_prefix(&mut scheduler, id, &first), 0);
        for _ in 0..64 {
            if scheduler.resident_counts()[0] + scheduler.waiting_counts()[0] == 0 {
                break;
            }
            owner.pass(&mut scheduler);
        }
        assert_eq!(scheduler.resident_counts()[0] + scheduler.waiting_counts()[0], 0, "it finished");
        let cache = |owner: &mut Owner| owner.packed.prefix_cache.as_mut().unwrap().held_locks();
        assert_eq!(cache(&mut owner), 0);
        assert!(owner.packed.pages.long_available() < REGION, "the tree holds long-region pages");

        let mut ids = Vec::new();
        for seed in 0..8 {
            let mut text = if seed < 6 { first.clone() } else { first[..11_600].to_vec() };
            text.extend(prompt(20 + seed, 1300));
            let id = scheduler.submit(0, text.clone(), 64).unwrap();
            let hit = owner.match_prefix(&mut scheduler, id, &text);
            if seed < 6 {
                assert!(hit > crate::pro_geometry::SHORT_MAX_CONTEXT, "request {seed}: hit {hit} past the short context");
            } else {
                assert_eq!(hit, 0, "request {seed}");
            }
            ids.push(id);
        }
        let (locks, pins) = (cache(&mut owner), owner.packed.pages.waiting_pins());
        assert_eq!((locks >= 6, pins), (true, 2), "a lock per hit, a pin per branch");
        let (plan, _) = owner.pass(&mut scheduler).unwrap();
        let spans = &plan.ranks[0].sequences;
        assert_eq!(spans.len(), 1, "one runs");
        assert_eq!(spans[0].request, ids[0]);
        assert!(spans[0].positions.start > crate::pro_geometry::SHORT_MAX_CONTEXT, "from its hit");
        let running = spans[0].slot;
        assert!(scheduler.resident_counts()[0] >= 2, "others admitted with it");

        let mut vacated = Vec::new();
        for &id in &ids[1..] {
            let (event, retired) = owner.cancel(&mut scheduler, id).unwrap();
            assert_eq!((event.slot, retired), (None, Vec::new()), "no retirement for {id:?}");
            vacated.push(id);
        }
        assert_eq!(scheduler.resident_counts()[0], 1);
        release_unstarted(&owner.cursors, Some(&mut owner.packed), EPOCH, &vacated).unwrap();
        assert_eq!((cache(&mut owner), owner.packed.pages.waiting_pins()), (1, 0), "only the running request's lock");

        let (event, retired) = owner.cancel(&mut scheduler, ids[0]).unwrap();
        assert_eq!((event.slot, retired), (Some(running), vec![running]));
        assert_eq!(cache(&mut owner), 0);
        let tree = owner.packed.prefix_cache.as_mut().unwrap();
        tree.flush(true, false, &mut owner.packed.pages).unwrap();
        assert_eq!(owner.packed.pages.long_available(), REGION, "no lock left on a long-region page");
    }
}
