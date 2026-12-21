//! The sampler of the rows a serving step samples: requests with a temperature, and greedy requests whose logits
//! are edited first (penalties, a `min_new_tokens` stop mask, a grammar bitmask, `logit_bias`). Plain greedy rows
//! never come here: the torch shim keeps their argmax and logprobs bitwise equal to SGLang's all-greedy batch.
//!
//! SGLang's order (`srt/layers/sampler.py` `Sampler.forward` with the FlashInfer backend, after
//! `SamplingBatchInfo.apply_logits_bias`): on the FP32 logits of the row, the frequency, presence and repetition
//! penalties of the output so far, the `min_new_tokens` stop mask, the grammar bitmask, then `logit_bias`;
//! `probs = softmax(logits / T)` (`logits.div_(temperatures)`, then `sampler_softmax`, which is `torch.softmax` on
//! a B200); with `min_p`, top-k then top-p renormalization (`top_k_renorm_prob`, `top_p_renorm_prob`) and
//! `min_p_sampling_from_probs`;
//! without, `top_k_top_p_sampling_from_probs` on `probs` (joint filter). Log probabilities come from `probs`
//! (before any renormalization, SGLang's default). A greedy request with edits arrives as temperature 1 and top-k
//! 1: the argmax of its edited logits.
//!
//! The draws use the request's seed with the Philox offset of the token's absolute position
//! ([`mimo26f_sampling_cuda::position_offset`]), so a seeded request's tokens depend on its seed and positions,
//! not on the batch it shares a step with.
//!
//! [`DeviceSampler`] runs the `mimo26f-sampling-cuda` kernels (FlashInfer 0.7.1 sampling and deterministic radix
//! top-k; SGLang's penalizers, logit edits and the xgrammar bitmask kernel) on the engine stream, the tempered
//! softmax through the caller's [`TemperatureSoftmax`] (the torch sampler shim's ATen ops on the same stream, so
//! the probabilities are the competitor's bit for bit), and the top-p renormalization of the `min_p` rows
//! through the caller's [`TopPRenorm`] (the competitor's own FlashInfer 0.7.2 AIR top-p, deterministic, the
//! same call as the MTP verify's); [`host_sample`] is the same order on the host
//! (the fake device, and the reference of the CPU tests), with a deterministic draw from (seed, position) in
//! place of Philox.
//!
//! The device structure (pinned stage, packed edit sections, overflow guard, decision decoding) is adapted from
//! this crate's `capacity_sampler.rs`, single output rows only. The MTP verify takes the edits alone
//! ([`DeviceSampler::edit`]): its rows are edited in place before the accept kernels, each row's penalties
//! counting the drafts before it ([`DraftPenalties`]).
use crate::{Error, Result};
use mimo26f_kernels::host::{d2d_2d_async, d2h_async, h2d_async, DeviceBuf, Event, Stream};
use crate::mimo::device::accept::fi_top_p_workspace_bytes;
use mimo26f_sampling_cuda as ds;
use std::sync::Arc;

/// The model's vocabulary (logits row width).
pub const VOCAB: u32 = crate::mimo::layer0::VOCAB as u32;

/// The tempered softmax a [`DeviceSampler`] calls: `(logits, temperatures, rows, probs)`, device addresses of
/// fp32 `[rows, VOCAB]` logits, fp32 `[rows]` temperatures and the fp32 `[rows, VOCAB]` output, enqueued on the
/// sampler's stream.
pub type TemperatureSoftmax<'f> = dyn FnMut(u64, u64, usize, u64) -> Result<()> + 'f;
/// The top-p renormalization a [`DeviceSampler`] calls on its `min_p` rows: the competitor's FlashInfer 0.7.2
/// `top_p_renorm_probs` with `is_deterministic` true (the kit's `flashinfer_sampling`), `(probs, top_p, rows,
/// out, workspace, workspace_bytes)`: device addresses of fp32 `[rows, VOCAB]` probabilities, fp32 `[rows]`
/// top-p, the fp32 `[rows, VOCAB]` output and the AIR workspace
/// ([`crate::mimo::device::accept::fi_top_p_workspace_bytes`] of `rows`), enqueued on the sampler's stream.
pub type TopPRenorm<'f> = dyn FnMut(u64, u64, usize, u64, u64, usize) -> Result<()> + 'f;
/// `is_deterministic` of the [`TopPRenorm`] call.
pub const TOP_P_DETERMINISTIC: bool = true;
/// Words of one grammar bitmask row (xgrammar layout: bit `t % 32` of word `t / 32` set = token `t` allowed).
pub const MASK_WORDS: usize = (VOCAB as usize).div_ceil(32);
/// Top alternatives returned with a sampled row's logprob (the shim's count).
pub const TOP: usize = super::device::TOP_LOGPROBS;

/// Block the host until `stream`'s queued work completes (an event, so other streams are not waited for).
fn drain(stream: &Stream) -> Result<()> {
    let ev = Event::new_disable_timing().map_err(error)?;
    ev.record(stream).map_err(error)?;
    ev.sync().map_err(error)
}

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("sampler: {value}"))
}
fn check(r: std::result::Result<(), ds::Error>) -> Result<()> {
    r.map_err(error)
}

/// A request's distribution parameters (SGLang's `SamplingParams` after normalization: temperature above 0;
/// `top_k <= 0` means none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: u64,
}

/// A request's logit edits and whether it wants logprobs.
#[derive(Clone, Debug, PartialEq)]
pub struct RowExtras {
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub logprobs: bool,
}

impl Default for RowExtras {
    fn default() -> Self {
        RowExtras { frequency_penalty: 0.0, presence_penalty: 0.0, repetition_penalty: 1.0, logit_bias: Vec::new(), logprobs: false }
    }
}

impl RowExtras {
    pub fn penalized(&self) -> bool {
        self.frequency_penalty != 0.0 || self.presence_penalty != 0.0 || self.repetition_penalty != 1.0
    }
}

/// The penalty state step of a penalized request: its slot, whether the slot starts over (the request's first
/// sampled row), and the output tokens not yet recorded in it, in order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PenaltyStep {
    pub slot: u32,
    pub reset: bool,
    pub committed: Vec<u32>,
}

/// MTP: the penalties of a request's verify rows after the first. A row samples the token after the drafts before
/// it, so its penalties count them as committed: its state is the request's slot (`from`, after the first row
/// recorded the committed tokens) with those drafts recorded on top. The device copies `from` into a scratch slot
/// of the step (`scratch`), then for each row in order records the draft before it and applies the state to it;
/// the request's own slot never holds a draft.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftPenalties {
    pub from: u32,
    pub scratch: u32,
    pub extras: Arc<RowExtras>,
    /// (logits row, the draft recorded just before it), in the chain's order.
    pub rows: Vec<(u32, u32)>,
}

/// One sampled row of a step.
#[derive(Clone, Debug, PartialEq)]
pub struct RowRequest {
    /// The row in the step's logits.
    pub row: u32,
    pub sampling: RowSampling,
    /// Absolute position of the token this row samples (its Philox offset).
    pub position: u64,
    pub extras: Arc<RowExtras>,
    pub penalty: Option<PenaltyStep>,
    /// Stop ids set to -inf (`min_new_tokens` not reached).
    pub masked: Vec<u32>,
    /// The allowed-token bitmask of this row ([`MASK_WORDS`] words).
    pub grammar: Option<Arc<[u32]>>,
}

/// What the sampler decided for one row.
#[derive(Clone, Debug, PartialEq)]
pub struct RowDecision {
    pub token: u32,
    /// (log probability of the token, the [`TOP`] most likely (id, log probability)) when asked.
    pub logprob: Option<(f32, Vec<(u32, f32)>)>,
    /// The row could not be sampled (why): the request ends with this error, `token` is a placeholder.
    pub failed: Option<String>,
}

impl RowDecision {
    fn failed(reason: impl Into<String>) -> Self {
        RowDecision { token: 0, logprob: None, failed: Some(reason.into()) }
    }
}

/// A bound on every logit the model produces plus the largest penalty: what a logit may reach before its bias.
const LOGIT_BOUND: f32 = 1.0e7;

/// Why a row's logits would leave finite values: `(logit + bias) / T` overflows for a huge `logit_bias` at a tiny
/// temperature (a +inf logit makes the row's softmax NaN). `None`: every value stays finite.
pub fn overflow(r: &RowRequest) -> Option<String> {
    let bias = r.extras.logit_bias.iter().fold(0f32, |m, &(_, b)| m.max(b.abs()));
    let worst = (LOGIT_BOUND + bias) / r.sampling.temperature;
    (!worst.is_finite()).then(|| format!("logit_bias {bias:e} at temperature {:e} overflows the logits", r.sampling.temperature))
}

/// The rows as the device samples them, and per row why it fails before sampling: a row [`overflow`] refuses runs
/// at temperature 1 without its biases, so its values stay finite, and its decision is dropped.
fn guarded(requests: &[RowRequest]) -> (Vec<RowRequest>, Vec<Option<String>>) {
    let mut effective = requests.to_vec();
    let mut failed = vec![None; requests.len()];
    for (r, failed) in effective.iter_mut().zip(&mut failed) {
        if let Some(reason) = overflow(r) {
            r.sampling.temperature = 1.0;
            r.extras = Arc::new(RowExtras { logit_bias: Vec::new(), ..(*r.extras).clone() });
            *failed = Some(reason);
        }
    }
    (effective, failed)
}

/// Checks a step's rows: inside the `n` logits rows, one request per row, valid parameters and masks.
pub fn validate(n: usize, requests: &[RowRequest], slots: u32) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    for r in requests {
        if r.row as usize >= n || !seen.insert(r.row) {
            return Err(error(format!("row {} is outside the step's {n} rows or sampled twice", r.row)));
        }
        let s = &r.sampling;
        if !(s.temperature > 0.0 && s.temperature.is_finite()) || !(s.top_p > 0.0 && s.top_p <= 1.0) || !(0.0..=1.0).contains(&s.min_p) {
            return Err(error(format!("row {}: invalid sampling parameters {s:?}", r.row)));
        }
        if r.grammar.as_ref().is_some_and(|g| g.len() != MASK_WORDS) {
            return Err(error(format!("row {}: a grammar mask of the wrong width", r.row)));
        }
        if r.penalty.as_ref().is_some_and(|p| p.slot >= slots) {
            return Err(error(format!("row {}: penalty slot outside the sampler's {slots}", r.row)));
        }
        if r.extras.logit_bias.iter().any(|&(t, _)| t >= VOCAB) || r.masked.iter().chain(r.penalty.iter().flat_map(|p| &p.committed)).any(|&t| t >= VOCAB) {
            return Err(error(format!("row {}: a token outside the vocabulary", r.row)));
        }
    }
    Ok(())
}

/// Checks a verify's draft penalties against its rows: slots inside the sampler, a scratch slot of its own per
/// chain that is no request's slot, rows inside the `n` logits rows that no row request penalizes and no other
/// chain takes, drafts inside the vocabulary.
pub fn validate_chains(n: usize, requests: &[RowRequest], chains: &[DraftPenalties], slots: u32) -> Result<()> {
    let penalized: std::collections::HashSet<u32> = requests.iter().filter(|r| r.penalty.is_some()).map(|r| r.row).collect();
    let own: std::collections::HashSet<u32> = requests.iter().filter_map(|r| r.penalty.as_ref().map(|p| p.slot)).collect();
    let mut scratch = std::collections::HashSet::new();
    let mut rows = std::collections::HashSet::new();
    for c in chains {
        if c.from >= slots || c.scratch >= slots || c.from == c.scratch || own.contains(&c.scratch) || !scratch.insert(c.scratch) {
            return Err(error(format!("draft penalties from slot {} in scratch slot {}: outside the sampler's {slots} slots, or not its own", c.from, c.scratch)));
        }
        for &(row, t) in &c.rows {
            if row as usize >= n || penalized.contains(&row) || !rows.insert(row) || t >= VOCAB {
                return Err(error(format!("draft penalty row {row} (draft {t}): outside the step's {n} rows, penalized twice, or outside the vocabulary")));
            }
        }
    }
    Ok(())
}

/// One position along a verify's draft penalty chains: the records of the drafts at that position in their chains'
/// scratch slots (slot, token, frequency, presence, repetition), and each logits row's scratch slot (-1 where none
/// applies).
pub type ChainPhase = (Vec<(i32, i32, f32, f32, f32)>, Vec<i32>);

/// The phases of `chains` over `n` logits rows, one per position along the longest chain.
pub fn chain_phases(n: usize, chains: &[DraftPenalties]) -> Vec<ChainPhase> {
    let depth = chains.iter().map(|c| c.rows.len()).max().unwrap_or(0);
    (0..depth)
        .map(|k| {
            let mut slot_of_row = vec![-1; n];
            let records = chains
                .iter()
                .filter_map(|c| {
                    c.rows.get(k).map(|&(row, t)| {
                        slot_of_row[row as usize] = c.scratch as i32;
                        let e = &c.extras;
                        (c.scratch as i32, t as i32, e.frequency_penalty, e.presence_penalty, e.repetition_penalty)
                    })
                })
                .collect();
            (records, slot_of_row)
        })
        .collect()
}

/// `top_k` as FlashInfer's radix top-k takes it: "no top-k" is the whole vocabulary, as SGLang passes it.
fn effective_top_k(s: &RowSampling) -> i32 {
    if s.top_k > 0 {
        s.top_k.min(VOCAB as i32)
    } else {
        VOCAB as i32
    }
}

// ------------------------------------------------------------------------------------------------ edit plan

/// Host side of the logit edits of one step: penalty records, the penalty slot of every row, the stop masks,
/// the grammar rows and the biases.
#[derive(Debug, Default, PartialEq)]
pub struct EditPlan {
    pub resets: Vec<i32>,
    /// (slot, token, frequency, presence, repetition) per recorded output token.
    pub records: Vec<(i32, i32, f32, f32, f32)>,
    /// Penalty slot of each logits row; -1 where none applies. Empty: no penalties this step.
    pub slot_of_row: Vec<i32>,
    pub masks: Vec<ds::LogitEdit>,
    pub biases: Vec<ds::LogitEdit>,
    pub bitmask_rows: Vec<i32>,
    pub bitmask: Vec<u32>,
}

impl EditPlan {
    pub fn build(n: usize, requests: &[RowRequest]) -> EditPlan {
        let mut plan = EditPlan::default();
        for r in requests {
            let row = r.row as i32;
            if let Some(p) = &r.penalty {
                if plan.slot_of_row.is_empty() {
                    plan.slot_of_row = vec![-1; n];
                }
                let slot = p.slot as i32;
                if p.reset {
                    plan.resets.push(slot);
                }
                let e = &r.extras;
                plan.records.extend(p.committed.iter().map(|&t| (slot, t as i32, e.frequency_penalty, e.presence_penalty, e.repetition_penalty)));
                plan.slot_of_row[r.row as usize] = slot;
            }
            plan.masks.extend(r.masked.iter().map(|&t| ds::LogitEdit { row, token: t as i32, value: 0.0 }));
            if let Some(g) = &r.grammar {
                plan.bitmask_rows.push(row);
                plan.bitmask.extend_from_slice(g);
            }
            plan.biases.extend(r.extras.logit_bias.iter().map(|&(t, v)| ds::LogitEdit { row, token: t as i32, value: v }));
        }
        plan
    }

    fn is_empty(&self) -> bool {
        self.slot_of_row.is_empty() && self.masks.is_empty() && self.biases.is_empty() && self.bitmask_rows.is_empty()
    }
}

fn edit_words(edits: &[ds::LogitEdit]) -> impl Iterator<Item = [u8; 4]> + '_ {
    edits.iter().flat_map(|e| [e.row.to_le_bytes(), e.token.to_le_bytes(), e.value.to_le_bytes()])
}

/// Byte sections of one upload, each 16-byte aligned.
#[derive(Default)]
struct Packed {
    bytes: Vec<u8>,
}

impl Packed {
    fn section(&mut self, data: impl IntoIterator<Item = [u8; 4]>) -> usize {
        let at = self.bytes.len();
        for word in data {
            self.bytes.extend_from_slice(&word);
        }
        while !self.bytes.len().is_multiple_of(16) {
            self.bytes.push(0);
        }
        at
    }
}

/// A device buffer and its pinned stage, grown on demand between steps.
struct Staged {
    dev: DeviceBuf,
    stage: DeviceBuf,
}

impl Staged {
    fn new(bytes: usize) -> Result<Staged> {
        Ok(Staged { dev: DeviceBuf::alloc(bytes.max(256)).map_err(error)?, stage: DeviceBuf::alloc_pinned(bytes.max(256)).map_err(error)? })
    }

    fn upload(&mut self, data: &[u8], stream: &Stream) -> Result<()> {
        if data.len() > self.dev.bytes() {
            let cap = data.len().max(2 * self.dev.bytes());
            self.dev = DeviceBuf::alloc(cap).map_err(error)?;
            self.stage = DeviceBuf::alloc_pinned(cap).map_err(error)?;
        }
        if !data.is_empty() {
            h2d_async(&mut self.dev, 0, data, &self.stage, 0, stream).map_err(error)?;
        }
        Ok(())
    }

    fn at<T>(&self, off: usize) -> *const T {
        unsafe { self.dev.ptr().cast::<u8>().add(off).cast() }
    }
}

// ------------------------------------------------------------------------------------------------ device

/// The device buffers of the sampler, for steps of up to `rows` logits rows and `slots` penalized requests.
pub struct DeviceSampler {
    rows: usize,
    slots: u32,
    /// The step's logits widened to FP32 (edited in place).
    logits: DeviceBuf,
    /// `softmax(logits / T)` (the caller's [`TemperatureSoftmax`]): the draws without `min_p`, and the logprobs.
    probs: DeviceBuf,
    /// After the top-k renormalization (`min_p` rows).
    renormed: DeviceBuf,
    /// After the top-p renormalization: what `min_p` draws from.
    nucleus: DeviceBuf,
    row_states: DeviceBuf,
    /// The AIR workspace of the [`TopPRenorm`] call (sized for `rows`).
    top_p_workspace: DeviceBuf,
    params: DeviceBuf,
    params_stage: DeviceBuf,
    samples: DeviceBuf,
    valid: DeviceBuf,
    out_stage: DeviceBuf,
    penalties: DeviceBuf,
    edits: Staged,
    lp_in: Staged,
    lp_chosen: DeviceBuf,
    lp_ids: DeviceBuf,
    lp_values: DeviceBuf,
    lp_stage: DeviceBuf,
    bytes: usize,
}

// Per-row parameter block: temperature, top_k, top_p, min_p (4 bytes each), seed, offset (8 bytes each).
const PARAM_ROW: usize = 4 * 4 + 2 * 8;

impl DeviceSampler {
    /// Allocates every buffer once (the service does this before it reports ready).
    pub fn new(rows: usize, slots: u32) -> Result<DeviceSampler> {
        if rows == 0 || slots == 0 {
            return Err(error("a sampler needs rows and penalty slots"));
        }
        let vocab = VOCAB as usize;
        let mut bytes = 0usize;
        let mut alloc = |b: usize| -> Result<DeviceBuf> {
            bytes += b.max(16);
            DeviceBuf::alloc(b.max(16)).map_err(error)
        };
        let state_bytes = ds::row_states_bytes(rows as u32).map_err(error)?;
        let logits = alloc(rows * vocab * 4)?;
        let probs = alloc(rows * vocab * 4)?;
        let renormed = alloc(rows * vocab * 4)?;
        let nucleus = alloc(rows * vocab * 4)?;
        let mut row_states = alloc(state_bytes)?;
        row_states.write(0, &vec![0u8; state_bytes]).map_err(error)?;
        let top_p_workspace = alloc(fi_top_p_workspace_bytes(rows, vocab, TOP_P_DETERMINISTIC))?;
        let params = alloc(rows * PARAM_ROW)?;
        let samples = alloc(rows * 4)?;
        let valid = alloc(rows)?;
        let penalties = alloc(ds::Penalties::bytes(slots, VOCAB))?;
        let lp_chosen = alloc(rows * 4)?;
        let lp_ids = alloc(rows * TOP * 4)?;
        let lp_values = alloc(rows * TOP * 4)?;
        let edits = Staged::new(1 << 20)?;
        let lp_in = Staged::new(rows * 16)?;
        bytes += edits.dev.bytes() + lp_in.dev.bytes();
        Ok(DeviceSampler {
            rows,
            slots,
            logits,
            probs,
            renormed,
            nucleus,
            row_states,
            top_p_workspace,
            params,
            params_stage: DeviceBuf::alloc_pinned(rows * PARAM_ROW).map_err(error)?,
            samples,
            valid,
            out_stage: DeviceBuf::alloc_pinned(rows * 5 + 64).map_err(error)?,
            penalties,
            edits,
            lp_in,
            lp_chosen,
            lp_ids,
            lp_values,
            lp_stage: DeviceBuf::alloc_pinned(rows * 4 + 2 * rows * TOP * 4 + 64).map_err(error)?,
            bytes,
        })
    }

    /// Device bytes held.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn slots(&self) -> u32 {
        self.slots
    }

    fn penalty_state(&self) -> ds::Penalties {
        let base = self.penalties.ptr().cast::<f32>().cast_mut();
        let plane = self.slots as usize * VOCAB as usize;
        ds::Penalties { frequency: base, presence: unsafe { base.add(plane) }, repetition: unsafe { base.add(2 * plane) }, slots: self.slots, vocab: VOCAB }
    }

    fn enqueue_edits(&mut self, stream: &Stream, logits: ds::Logits, requests: &[RowRequest], chains: &[DraftPenalties]) -> Result<()> {
        let plan = EditPlan::build(logits.rows as usize, requests);
        if plan.is_empty() && chains.is_empty() {
            return Ok(());
        }
        let phases = chain_phases(logits.rows as usize, chains);
        let mut packed = Packed::default();
        let resets = packed.section(plan.resets.iter().map(|s| s.to_le_bytes()));
        let rec_slot = packed.section(plan.records.iter().map(|r| r.0.to_le_bytes()));
        let rec_token = packed.section(plan.records.iter().map(|r| r.1.to_le_bytes()));
        let rec_f = packed.section(plan.records.iter().map(|r| r.2.to_le_bytes()));
        let rec_p = packed.section(plan.records.iter().map(|r| r.3.to_le_bytes()));
        let rec_r = packed.section(plan.records.iter().map(|r| r.4.to_le_bytes()));
        let slot_of_row = packed.section(plan.slot_of_row.iter().map(|s| s.to_le_bytes()));
        let masks = packed.section(edit_words(&plan.masks));
        let biases = packed.section(edit_words(&plan.biases));
        let bitmask_rows = packed.section(plan.bitmask_rows.iter().map(|r| r.to_le_bytes()));
        let bitmask = packed.section(plan.bitmask.iter().map(|w| w.to_le_bytes()));
        // Per phase of the draft penalties: its records' five sections and its rows' scratch slots.
        let phase_at: Vec<[usize; 6]> = phases
            .iter()
            .map(|(records, slot_of_row)| {
                [
                    packed.section(records.iter().map(|r| r.0.to_le_bytes())),
                    packed.section(records.iter().map(|r| r.1.to_le_bytes())),
                    packed.section(records.iter().map(|r| r.2.to_le_bytes())),
                    packed.section(records.iter().map(|r| r.3.to_le_bytes())),
                    packed.section(records.iter().map(|r| r.4.to_le_bytes())),
                    packed.section(slot_of_row.iter().map(|s| s.to_le_bytes())),
                ]
            })
            .collect();
        self.edits.upload(&packed.bytes, stream)?;
        let raw = stream.as_raw();
        unsafe {
            if !plan.slot_of_row.is_empty() {
                let state = self.penalty_state();
                if !plan.resets.is_empty() {
                    check(state.reset(raw, self.edits.at(resets), plan.resets.len() as u32))?;
                }
                if !plan.records.is_empty() {
                    check(state.accumulate(
                        raw,
                        self.edits.at(rec_slot),
                        self.edits.at(rec_token),
                        self.edits.at(rec_f),
                        self.edits.at(rec_p),
                        self.edits.at(rec_r),
                        plan.records.len() as u32,
                    ))?;
                }
                check(state.apply(raw, logits, self.edits.at(slot_of_row)))?;
            }
            if !chains.is_empty() {
                // Each chain's scratch slot starts as its request's slot (the three planes, one row of each);
                // then each phase records its drafts and applies the scratch states to its rows.
                let state = self.penalty_state();
                let row_bytes = VOCAB as usize * 4;
                let plane = self.slots as usize * row_bytes;
                let base = self.penalties.ptr().cast::<u8>();
                for c in chains {
                    let dst = base.add(c.scratch as usize * row_bytes).cast_mut().cast::<std::ffi::c_void>();
                    let src = base.add(c.from as usize * row_bytes).cast::<std::ffi::c_void>();
                    d2d_2d_async(stream, dst, plane, src, plane, row_bytes, 3).map_err(error)?;
                }
                for ((records, _), at) in phases.iter().zip(&phase_at) {
                    check(state.accumulate(
                        raw,
                        self.edits.at(at[0]),
                        self.edits.at(at[1]),
                        self.edits.at(at[2]),
                        self.edits.at(at[3]),
                        self.edits.at(at[4]),
                        records.len() as u32,
                    ))?;
                    check(state.apply(raw, logits, self.edits.at(at[5])))?;
                }
            }
            if !plan.masks.is_empty() {
                check(ds::mask_tokens(raw, logits, self.edits.at(masks), plan.masks.len() as u32))?;
            }
            if !plan.bitmask_rows.is_empty() {
                check(ds::apply_token_bitmask(raw, logits, self.edits.at(bitmask), self.edits.at(bitmask_rows), plan.bitmask_rows.len() as u32))?;
            }
            if !plan.biases.is_empty() {
                check(ds::apply_logit_bias(raw, logits, self.edits.at(biases), plan.biases.len() as u32))?;
            }
        }
        Ok(())
    }

    /// The penalty state of `slot` (frequency, presence and repetition rows), read once the stream is idle: the
    /// verify edit check's start and end points.
    pub fn read_slot(&self, slot: u32) -> Result<HostState> {
        if slot >= self.slots {
            return Err(error(format!("penalty slot {slot} of {}", self.slots)));
        }
        let vocab = VOCAB as usize;
        let plane = self.slots as usize * vocab;
        let at = slot as usize * vocab;
        let row = |k: usize| self.penalties.read_f32_at(k * plane + at, vocab).map_err(error);
        Ok((row(0)?, row(1)?, row(2)?))
    }

    /// MTP: the logit edits of a verify, in place on its `n` fp32 logits rows at `logits` (device address), on
    /// `stream`, with no sampling and no synchronization: the requests' penalties, the draft rows' penalties of
    /// `chains` (after the first rows recorded the committed tokens), then every row's stop mask, grammar mask
    /// and logit bias, as [`DeviceSampler::sample`] edits a row.
    pub fn edit(&mut self, stream: &Stream, logits: u64, n: usize, requests: &[RowRequest], chains: &[DraftPenalties]) -> Result<()> {
        let rows = u32::try_from(n).map_err(|_| error("too many logits rows"))?;
        validate(n, requests, self.slots)?;
        validate_chains(n, requests, chains, self.slots)?;
        let logits = ds::Logits { data: logits as *mut std::ffi::c_void, dtype: ds::Dtype::F32, rows, vocab: VOCAB, row_stride: VOCAB };
        self.enqueue_edits(stream, logits, requests, chains)
    }

    /// Samples `requests` from the step's `n` contiguous BF16 logits rows at `logits` (device address), on
    /// `stream`, and synchronizes it (the decisions are read back). Only the requests' rows are widened and
    /// sampled: they are gathered into the sampler's own rows first, in the requests' order.
    /// Samples `requests` from the `n` bf16 logits rows at `logits` on `stream`, the tempered softmax by `softmax`
    /// and the `min_p` rows' top-p renormalization by `top_p`; synchronizes the stream.
    pub fn sample(
        &mut self,
        stream: &Stream,
        logits: u64,
        n: usize,
        requests: &[RowRequest],
        softmax: &mut TemperatureSoftmax,
        top_p: &mut TopPRenorm,
    ) -> Result<Vec<RowDecision>> {
        let m = requests.len();
        if m == 0 || m > self.rows {
            return Err(error(format!("{m} rows to sample for a sampler of {} rows", self.rows)));
        }
        validate(n, requests, self.slots)?;
        let raw = stream.as_raw();
        let vocab = VOCAB as usize;
        for (j, r) in requests.iter().enumerate() {
            unsafe {
                check(ds::bf16_to_f32(
                    raw,
                    ds::Logits { data: (logits + (r.row as usize * vocab * 2) as u64) as *mut std::ffi::c_void, dtype: ds::Dtype::Bf16, rows: 1, vocab: VOCAB, row_stride: VOCAB },
                    ds::Probs { data: self.logits.ptr().cast::<f32>().cast_mut().add(j * vocab), rows: 1, vocab: VOCAB },
                ))?;
            }
        }
        let compact: Vec<RowRequest> = requests.iter().enumerate().map(|(j, r)| RowRequest { row: j as u32, ..r.clone() }).collect();
        let (compact, failed) = guarded(&compact);
        let rows = m as u32;
        let f32_rows = |buf: &DeviceBuf| ds::Probs { data: buf.ptr().cast::<f32>().cast_mut(), rows, vocab: VOCAB };
        let row_of = |buf: &DeviceBuf, row: usize| ds::Probs { data: unsafe { buf.ptr().cast::<f32>().cast_mut().add(row * vocab) }, rows: 1, vocab: VOCAB };
        let logits_f32 = ds::Logits { data: self.logits.ptr().cast_mut(), dtype: ds::Dtype::F32, rows, vocab: VOCAB, row_stride: VOCAB };
        self.enqueue_edits(stream, logits_f32, &compact, &[])?;
        let mut block = Vec::with_capacity(m * PARAM_ROW);
        block.extend(compact.iter().flat_map(|r| r.sampling.temperature.to_le_bytes()));
        block.extend(compact.iter().flat_map(|r| effective_top_k(&r.sampling).to_le_bytes()));
        block.extend(compact.iter().flat_map(|r| r.sampling.top_p.to_le_bytes()));
        block.extend(compact.iter().flat_map(|r| r.sampling.min_p.to_le_bytes()));
        block.extend(compact.iter().flat_map(|r| r.sampling.seed.to_le_bytes()));
        block.extend(compact.iter().flat_map(|r| ds::position_offset(r.position).to_le_bytes()));
        h2d_async(&mut self.params, 0, &block, &self.params_stage, 0, stream).map_err(error)?;
        let base = self.params.ptr().cast::<u8>();
        let (t_at, k_at, p_at, mp_at, s_at, o_at) = (0, 4 * m, 8 * m, 12 * m, 16 * m, 24 * m);
        let at = |off: usize, i: usize, w: usize| unsafe { base.add(off + i * w) };
        softmax(self.logits.ptr() as u64, at(t_at, 0, 4) as u64, m, self.probs.ptr() as u64)?;
        if compact.iter().any(|r| r.sampling.min_p > 0.0) {
            unsafe { check(ds::top_k_renorm_probs(raw, f32_rows(&self.probs), at(k_at, 0, 4).cast(), f32_rows(&self.renormed), self.row_states.ptr_mut()))? };
            let workspace_bytes = fi_top_p_workspace_bytes(m, vocab, TOP_P_DETERMINISTIC);
            top_p(self.renormed.ptr() as u64, at(p_at, 0, 4) as u64, m, self.nucleus.ptr() as u64, self.top_p_workspace.ptr() as u64, workspace_bytes)?;
        }
        unsafe {
            for (j, r) in compact.iter().enumerate() {
                let random = ds::RowRandom { seed: at(s_at, j, 8).cast(), offset: at(o_at, j, 8).cast() };
                let sample = self.samples.ptr_mut().cast::<i32>().add(j);
                let valid = self.valid.ptr_mut().cast::<u8>().add(j);
                if r.sampling.min_p > 0.0 {
                    check(ds::min_p_sampling_from_probs(raw, row_of(&self.nucleus, j), at(mp_at, j, 4).cast(), random, sample, valid))?;
                } else {
                    check(ds::top_k_top_p_sampling_from_probs(raw, row_of(&self.probs, j), at(k_at, j, 4).cast(), at(p_at, j, 4).cast(), random, sample, valid))?;
                }
            }
        }
        d2h_async(&self.out_stage, 0, &self.samples, 0, m * 4, stream).map_err(error)?;
        d2h_async(&self.out_stage, m * 4, &self.valid, 0, m, stream).map_err(error)?;
        drain(stream)?;
        let mut out = vec![0u8; m * 5];
        self.out_stage.read(0, &mut out).map_err(error)?;
        let mut decisions: Vec<RowDecision> = failed
            .into_iter()
            .enumerate()
            .map(|(j, failed)| {
                if let Some(reason) = failed {
                    return RowDecision::failed(reason);
                }
                if out[m * 4 + j] == 0 {
                    return RowDecision::failed("a sampled row had no admissible token");
                }
                let t = i32::from_le_bytes(out[j * 4..j * 4 + 4].try_into().expect("word"));
                match u32::try_from(t).ok().filter(|&t| t < VOCAB) {
                    Some(token) => RowDecision { token, logprob: None, failed: None },
                    None => RowDecision::failed("a sampled token outside the vocabulary"),
                }
            })
            .collect();
        self.logprobs(stream, &compact, &mut decisions)?;
        Ok(decisions)
    }

    /// The logprob pass over `probs` for the rows that asked (and did not fail); synchronizes when it runs.
    fn logprobs(&mut self, stream: &Stream, requests: &[RowRequest], decisions: &mut [RowDecision]) -> Result<()> {
        let want: Vec<usize> = (0..requests.len()).filter(|&k| requests[k].extras.logprobs && decisions[k].failed.is_none()).collect();
        if want.is_empty() {
            return Ok(());
        }
        let mut packed = Packed::default();
        // Each call sees one probs row, so every chosen row is 0 relative to it.
        let rows_at = packed.section(want.iter().map(|_| 0i32.to_le_bytes()));
        let tokens_at = packed.section(want.iter().map(|&k| (decisions[k].token as i32).to_le_bytes()));
        self.lp_in.upload(&packed.bytes, stream)?;
        let raw = stream.as_raw();
        let vocab = VOCAB as usize;
        for (j, &k) in want.iter().enumerate() {
            let row = requests[k].row as usize;
            unsafe {
                let probs = ds::Probs { data: self.probs.ptr().cast::<f32>().cast_mut().add(row * vocab), rows: 1, vocab: VOCAB };
                check(ds::logprobs(
                    raw,
                    probs,
                    self.lp_in.at::<i32>(rows_at).add(j),
                    self.lp_in.at::<i32>(tokens_at).add(j),
                    self.lp_chosen.ptr_mut().cast::<f32>().add(j),
                    1,
                    TOP as u32,
                    self.lp_ids.ptr_mut().cast::<i32>().add(j * TOP),
                    self.lp_values.ptr_mut().cast::<f32>().add(j * TOP),
                    self.row_states.ptr_mut(),
                ))?;
            }
        }
        let m = want.len();
        d2h_async(&self.lp_stage, 0, &self.lp_chosen, 0, m * 4, stream).map_err(error)?;
        d2h_async(&self.lp_stage, m * 4, &self.lp_ids, 0, m * TOP * 4, stream).map_err(error)?;
        d2h_async(&self.lp_stage, m * 4 + m * TOP * 4, &self.lp_values, 0, m * TOP * 4, stream).map_err(error)?;
        drain(stream)?;
        let mut bytes = vec![0u8; m * 4 + 2 * m * TOP * 4];
        self.lp_stage.read(0, &mut bytes).map_err(error)?;
        let f = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
        let w = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
        for (j, &k) in want.iter().enumerate() {
            let top = (0..TOP)
                .map(|a| {
                    let id = w(m * 4 + (j * TOP + a) * 4);
                    let v = f(m * 4 + m * TOP * 4 + (j * TOP + a) * 4);
                    u32::try_from(id).ok().filter(|&t| t < VOCAB).map(|t| (t, v)).ok_or_else(|| error("a top logprob id outside the vocabulary"))
                })
                .collect::<Result<Vec<_>>>()?;
            decisions[k].logprob = Some((f(j * 4), top));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------ host

/// Penalty state of the host sampler: per slot, frequency, presence and repetition rows.
#[derive(Clone, Debug, Default)]
pub struct HostPenalties {
    slots: std::collections::HashMap<u32, (Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl HostPenalties {
    /// The state of `slot`, if it was ever written.
    pub fn slot(&self, slot: u32) -> Option<&HostState> {
        self.slots.get(&slot)
    }

    /// Sets the state of `slot` (the verify edit check starts from the device's slots).
    pub fn set_slot(&mut self, slot: u32, state: HostState) {
        self.slots.insert(slot, state);
    }
}

/// A deterministic uniform in [0, 1) of (seed, position): the host stand-in for the device's Philox draw.
pub fn host_uniform(seed: u64, position: u64) -> f64 {
    let mut z = seed ^ position.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// A slot's penalty state on the host: frequency, presence and repetition rows.
pub type HostState = (Vec<f32>, Vec<f32>, Vec<f32>);

pub fn host_fresh(vocab: usize) -> HostState {
    (vec![0.0; vocab], vec![0.0; vocab], vec![1.0; vocab])
}

/// Records output token `t` in `state`, as the device's accumulate kernel does.
fn host_record(state: &mut HostState, t: u32, e: &RowExtras) {
    state.0[t as usize] += e.frequency_penalty;
    state.1[t as usize] = e.presence_penalty;
    state.2[t as usize] = e.repetition_penalty;
}

/// Applies `state` to a row, as the device's apply kernel does.
fn host_apply(row: &mut [f32], state: &HostState) {
    for (c, v) in row.iter_mut().enumerate() {
        let x = *v - state.0[c] - state.1[c];
        *v = if x > 0.0 { x / state.2[c] } else { x * state.2[c] };
    }
}

/// Applies the logit edits of `r` to its FP32 row, as the device kernels do.
pub fn host_edit(row: &mut [f32], r: &RowRequest, pen: &mut HostPenalties) {
    host_penalize(row, r, pen);
    host_mask_bias(row, r);
}

/// The penalty part of [`host_edit`].
fn host_penalize(row: &mut [f32], r: &RowRequest, pen: &mut HostPenalties) {
    let vocab = row.len();
    if let Some(p) = &r.penalty {
        let state = pen.slots.entry(p.slot).or_insert_with(|| host_fresh(vocab));
        if p.reset {
            *state = host_fresh(vocab);
        }
        for &t in &p.committed {
            host_record(state, t, &r.extras);
        }
        host_apply(row, state);
    }
}

/// The draft rows' penalties of `chain` on their rows of `logits` (`vocab` wide), as the device applies them: the
/// scratch slot starts as a copy of `from`; each row records the draft before it, then takes the state.
pub fn host_draft_penalties(logits: &mut [f32], vocab: usize, chain: &DraftPenalties, pen: &mut HostPenalties) {
    let mut state = pen.slots.get(&chain.from).cloned().unwrap_or_else(|| host_fresh(vocab));
    for &(row, t) in &chain.rows {
        host_record(&mut state, t, &chain.extras);
        host_apply(&mut logits[row as usize * vocab..(row as usize + 1) * vocab], &state);
    }
    pen.slots.insert(chain.scratch, state);
}

/// The verify's logit edits on the host ([`DeviceSampler::edit`]), in the device's order: the requests'
/// penalties, the draft rows' penalties, then every row's stop mask, grammar mask and logit bias.
pub fn host_verify_edits(logits: &mut [f32], vocab: usize, requests: &[RowRequest], chains: &[DraftPenalties], pen: &mut HostPenalties) {
    let at = |r: &RowRequest| r.row as usize * vocab..(r.row as usize + 1) * vocab;
    for r in requests {
        host_penalize(&mut logits[at(r)], r, pen);
    }
    for c in chains {
        host_draft_penalties(logits, vocab, c, pen);
    }
    for r in requests {
        host_mask_bias(&mut logits[at(r)], r);
    }
}

/// `log_softmax(row / temperature)` in f64 accumulation, as f32 values clamped below at the lowest finite f32: the
/// verify's logprobs (`compute_spec_logprobs`).
pub fn host_log_softmax(row: &[f32], temperature: f32) -> Vec<f32> {
    let x: Vec<f32> = row.iter().map(|&v| v / temperature).collect();
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    if !m.is_finite() {
        return vec![f32::MIN; row.len()];
    }
    let log_sum = x.iter().map(|&v| f64::from(v - m).exp()).sum::<f64>().ln();
    x.iter().map(|&v| ((f64::from(v - m) - log_sum) as f32).max(f32::MIN)).collect()
}

/// The stop mask, grammar mask and logit bias part of [`host_edit`].
fn host_mask_bias(row: &mut [f32], r: &RowRequest) {
    for &t in &r.masked {
        row[t as usize] = f32::NEG_INFINITY;
    }
    if let Some(g) = &r.grammar {
        for (c, v) in row.iter_mut().enumerate() {
            if g[c / 32] >> (c % 32) & 1 == 0 {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    for &(t, b) in &r.extras.logit_bias {
        row[t as usize] += b;
    }
}

/// `softmax(row / temperature)` in f64 accumulation, as f32 values.
pub fn host_softmax(row: &[f32], temperature: f32) -> Vec<f32> {
    let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b / temperature));
    if !m.is_finite() {
        return vec![0.0; row.len()];
    }
    let e: Vec<f64> = row.iter().map(|&v| f64::from(v / temperature - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|&x| (x / s) as f32).collect()
}

/// Keeps the `k` largest (ties by lower id) and the smallest prefix of them (by descending probability) whose mass
/// reaches `top_p`, then the tokens at or above `min_p` times the largest; renormalized. Empty support: none.
pub fn host_filter(probs: &[f32], s: &RowSampling) -> Vec<f32> {
    let mut order: Vec<usize> = (0..probs.len()).filter(|&i| probs[i] > 0.0).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    order.truncate(effective_top_k(s) as usize);
    let mut kept = Vec::new();
    let mut mass = 0.0f64;
    let total: f64 = order.iter().map(|&i| f64::from(probs[i])).sum();
    for &i in &order {
        kept.push(i);
        mass += f64::from(probs[i]);
        if mass >= f64::from(s.top_p) * total {
            break;
        }
    }
    if s.min_p > 0.0 {
        let pivot = s.min_p * kept.iter().map(|&i| probs[i]).fold(0.0f32, f32::max);
        kept.retain(|&i| probs[i] >= pivot);
    }
    let mut out = vec![0.0f32; probs.len()];
    let sum: f64 = kept.iter().map(|&i| f64::from(probs[i])).sum();
    if sum > 0.0 {
        for &i in &kept {
            out[i] = (f64::from(probs[i]) / sum) as f32;
        }
    }
    out
}

/// The host sampler: `logits` holds `n` rows of `vocab` FP32 values (widened from BF16), edited in place.
pub fn host_sample(logits: &mut [f32], vocab: usize, requests: &[RowRequest], pen: &mut HostPenalties) -> Vec<RowDecision> {
    let (requests, failed) = guarded(requests);
    requests
        .iter()
        .zip(failed)
        .map(|(r, failed)| {
            let row = &mut logits[r.row as usize * vocab..(r.row as usize + 1) * vocab];
            host_edit(row, r, pen);
            if let Some(reason) = failed {
                return RowDecision::failed(reason);
            }
            let probs = host_softmax(row, r.sampling.temperature);
            let dist = host_filter(&probs, &r.sampling);
            let u = host_uniform(r.sampling.seed, r.position);
            let mut acc = 0.0f64;
            let mut token = None;
            let mut last = None;
            for (i, &p) in dist.iter().enumerate() {
                if p > 0.0 {
                    acc += f64::from(p);
                    last = Some(i);
                    if token.is_none() && u < acc {
                        token = Some(i);
                    }
                }
            }
            let Some(token) = token.or(last) else { return RowDecision::failed("a sampled row had no admissible token") };
            let logprob = r.extras.logprobs.then(|| {
                let mut order: Vec<usize> = (0..probs.len()).collect();
                order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                (probs[token].ln(), order.iter().take(TOP).map(|&i| (i as u32, probs[i].ln())).collect())
            });
            RowDecision { token: token as u32, logprob, failed: None }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampling(t: f32) -> RowSampling {
        RowSampling { temperature: t, top_p: 1.0, top_k: -1, min_p: 0.0, seed: 7 }
    }

    fn req(row: u32, s: RowSampling) -> RowRequest {
        RowRequest { row, sampling: s, position: 100, extras: Arc::new(RowExtras::default()), penalty: None, masked: Vec::new(), grammar: None }
    }

    /// Logits rows of a small vocabulary: row r has its peak at token r.
    fn rows(n: usize, vocab: usize) -> Vec<f32> {
        (0..n * vocab).map(|i| if i % vocab == i / vocab { 8.0 } else { (i % 7) as f32 * 0.1 }).collect()
    }

    #[test]
    fn top_k_one_is_the_argmax_of_the_edited_logits() {
        let vocab = 64;
        let mut l = rows(2, vocab);
        let mut r = req(1, RowSampling { top_k: 1, ..sampling(1.0) });
        r.extras = Arc::new(RowExtras { logit_bias: vec![(9, 20.0)], ..RowExtras::default() });
        let d = host_sample(&mut l, vocab, &[r.clone()], &mut HostPenalties::default());
        assert_eq!(d[0].token, 9, "the bias moved the argmax");
        // Masked: the stop id cannot be drawn while min_new_tokens is not reached.
        let mut l = rows(2, vocab);
        let r2 = RowRequest { masked: vec![1], ..req(1, RowSampling { top_k: 1, ..sampling(1.0) }) };
        let d = host_sample(&mut l, vocab, &[r2], &mut HostPenalties::default());
        assert_ne!(d[0].token, 1);
    }

    #[test]
    fn a_grammar_mask_limits_the_draw_to_its_tokens() {
        let vocab: usize = 64;
        let mut mask = vec![0u32; vocab.div_ceil(32)];
        mask[1] |= 1 << 3; // token 35 only
        let l = rows(1, vocab);
        let r = RowRequest { grammar: Some(Arc::from(mask)), ..req(0, sampling(1.0)) };
        for position in 0..50 {
            let d = host_sample(&mut l.clone(), vocab, &[RowRequest { position, ..r.clone() }], &mut HostPenalties::default());
            assert_eq!(d[0].token, 35);
        }
    }

    #[test]
    fn penalties_follow_the_device_kernels() {
        let vocab = 8;
        let mut row = vec![2.0, -1.0, 0.5, 0.0, 1.0, -2.0, 3.0, 0.25];
        let r = RowRequest {
            extras: Arc::new(RowExtras { frequency_penalty: 0.5, presence_penalty: 0.25, repetition_penalty: 2.0, ..RowExtras::default() }),
            penalty: Some(PenaltyStep { slot: 0, reset: true, committed: vec![0, 0, 1, 6] }),
            ..req(0, sampling(1.0))
        };
        let mut pen = HostPenalties::default();
        host_edit(&mut row, &r, &mut pen);
        // token 0: 2 - 2 * 0.5 - 0.25 = 0.75 > 0 -> / 2; token 1: -1 - 0.5 - 0.25 = -1.75 -> * 2; token 6: 3 - 0.75 = 2.25 / 2.
        assert_eq!(row[0], 0.375);
        assert_eq!(row[1], -3.5);
        assert_eq!(row[6], 1.125);
        assert_eq!(row[2], 0.5, "tokens not in the output keep their logit");
        // The next step records one more token on the same slot (no reset).
        let mut row2 = vec![2.0, -1.0, 0.5, 0.0, 1.0, -2.0, 3.0, 0.25];
        let r2 = RowRequest { penalty: Some(PenaltyStep { slot: 0, reset: false, committed: vec![2] }), ..r };
        host_edit(&mut row2, &r2, &mut pen);
        assert_eq!(row2[0], 0.375);
        assert_eq!(row2[2], (0.5 - 0.5 - 0.25) * 2.0);
        assert_eq!(vocab, row2.len());
    }

    #[test]
    fn filters_keep_top_k_then_top_p_then_min_p() {
        let probs = vec![0.4, 0.3, 0.2, 0.05, 0.05];
        let k2 = host_filter(&probs, &RowSampling { top_k: 2, ..sampling(1.0) });
        assert!((k2[0] - 0.4 / 0.7).abs() < 1e-6 && (k2[1] - 0.3 / 0.7).abs() < 1e-6 && k2[2] == 0.0);
        let p = host_filter(&probs, &RowSampling { top_p: 0.65, ..sampling(1.0) });
        assert!(p[0] > 0.0 && p[1] > 0.0 && p[2] == 0.0);
        let m = host_filter(&probs, &RowSampling { min_p: 0.6, ..sampling(1.0) });
        assert!(m[0] > 0.0 && m[1] > 0.0 && m[2] == 0.0, "0.2 < 0.6 * 0.4");
    }

    #[test]
    fn a_seeded_draw_depends_on_seed_and_position_only() {
        let vocab = 64;
        let flat = vec![0.0f32; vocab];
        let mut one = flat.clone();
        let a = host_sample(&mut one, vocab, &[RowRequest { position: 9, ..req(0, sampling(1.0)) }], &mut HostPenalties::default());
        // The same request as row 2 of a batch of three.
        let mut three: Vec<f32> = rows(3, vocab);
        three[2 * vocab..].copy_from_slice(&flat);
        let others = [req(0, RowSampling { seed: 1, ..sampling(0.7) }), RowRequest { position: 9, ..req(2, sampling(1.0)) }];
        let b = host_sample(&mut three, vocab, &others, &mut HostPenalties::default());
        assert_eq!(a[0].token, b[1].token);
        let draws: std::collections::BTreeSet<u32> = (0..64u64)
            .map(|p| host_sample(&mut flat.clone(), vocab, &[RowRequest { position: p, ..req(0, sampling(1.0)) }], &mut HostPenalties::default())[0].token)
            .collect();
        assert!(draws.len() > 20, "positions draw different tokens");
    }

    #[test]
    fn logprobs_come_from_the_tempered_softmax_before_filtering() {
        let vocab = 32;
        let l = rows(1, vocab);
        let r = RowRequest { extras: Arc::new(RowExtras { logprobs: true, ..RowExtras::default() }), ..req(0, RowSampling { top_k: 1, ..sampling(0.5) }) };
        let d = host_sample(&mut l.clone(), vocab, &[r], &mut HostPenalties::default());
        let probs = host_softmax(&l, 0.5);
        let (lp, top) = d[0].logprob.clone().unwrap();
        assert_eq!(d[0].token, 0);
        assert_eq!(lp, probs[0].ln());
        assert_eq!(top.len(), TOP);
        assert_eq!(top[0], (0, probs[0].ln()));
    }

    #[test]
    fn an_overflowing_bias_fails_its_row_alone() {
        let vocab = 16;
        let mut l = rows(2, vocab);
        let bad = RowRequest { extras: Arc::new(RowExtras { logit_bias: vec![(3, 3.0e38)], ..RowExtras::default() }), ..req(0, sampling(1.0e-30)) };
        let good = req(1, RowSampling { top_k: 1, ..sampling(1.0) });
        let d = host_sample(&mut l, vocab, &[bad, good], &mut HostPenalties::default());
        assert!(d[0].failed.as_deref().unwrap().contains("overflows"));
        assert_eq!((d[1].token, d[1].failed.clone()), (1, None));
    }

    #[test]
    fn edit_plans_name_rows_slots_and_masks() {
        let r = RowRequest {
            extras: Arc::new(RowExtras { repetition_penalty: 1.1, logit_bias: vec![(5, 1.5)], ..RowExtras::default() }),
            penalty: Some(PenaltyStep { slot: 3, reset: true, committed: vec![7, 8] }),
            masked: vec![2],
            grammar: Some(Arc::from(vec![u32::MAX; MASK_WORDS])),
            ..req(1, sampling(1.0))
        };
        let plan = EditPlan::build(3, &[r]);
        assert_eq!(plan.resets, vec![3]);
        assert_eq!(plan.records, vec![(3, 7, 0.0, 0.0, 1.1), (3, 8, 0.0, 0.0, 1.1)]);
        assert_eq!(plan.slot_of_row, vec![-1, 3, -1]);
        assert_eq!(plan.masks, vec![ds::LogitEdit { row: 1, token: 2, value: 0.0 }]);
        assert_eq!(plan.biases, vec![ds::LogitEdit { row: 1, token: 5, value: 1.5 }]);
        assert_eq!((plan.bitmask_rows.clone(), plan.bitmask.len()), (vec![1], MASK_WORDS));
        assert!(EditPlan::build(3, &[req(0, sampling(1.0))]).is_empty());
        assert!(validate(3, &[req(3, sampling(1.0))], 4).is_err());
        assert!(validate(3, &[req(0, sampling(1.0)), req(0, sampling(1.0))], 4).is_err());
        assert!(validate(3, &[req(0, sampling(0.0))], 4).is_err());
    }

    /// A verify row's penalties are those of the request with the drafts before it committed: row j of the chain
    /// equals a fresh slot that recorded the committed tokens and the first j drafts, bit for bit, and the
    /// request's own slot ends with the committed tokens only.
    #[test]
    fn draft_penalties_count_the_drafts_before_the_row_as_committed() {
        let vocab = 16;
        let extras = Arc::new(RowExtras { frequency_penalty: 0.3, presence_penalty: 0.41, repetition_penalty: 1.3, ..RowExtras::default() });
        let base: Vec<f32> = (0..vocab).map(|t| (t as f32 - 5.0) * 0.375).collect();
        let committed = vec![2, 9, 2];
        let drafts = [9u32, 4, 2];
        // A verify of rows 0..4: row 0 records the committed tokens in slot 1; rows 1..4 by the chain in scratch slot 6.
        let row0 = RowRequest { extras: extras.clone(), penalty: Some(PenaltyStep { slot: 1, reset: true, committed: committed.clone() }), ..req(0, sampling(1.0)) };
        let chain = DraftPenalties { from: 1, scratch: 6, extras: extras.clone(), rows: (1..4).map(|j| (j as u32, drafts[j - 1])).collect() };
        let mut logits: Vec<f32> = base.iter().cycle().take(4 * vocab).copied().collect();
        let mut pen = HostPenalties::default();
        host_verify_edits(&mut logits, vocab, &[row0], std::slice::from_ref(&chain), &mut pen);
        for j in 0..4 {
            let mut want = base.clone();
            let seen: Vec<u32> = committed.iter().copied().chain(drafts[..j].iter().copied()).collect();
            let r = RowRequest { extras: extras.clone(), penalty: Some(PenaltyStep { slot: 0, reset: true, committed: seen }), ..req(0, sampling(1.0)) };
            host_edit(&mut want, &r, &mut HostPenalties::default());
            let got: Vec<u32> = logits[j * vocab..(j + 1) * vocab].iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "row {j}");
        }
        // The next verify's row 0 adds one token to slot 1: the drafts never reached it.
        let mut next = base.clone();
        let r = RowRequest { extras: extras.clone(), penalty: Some(PenaltyStep { slot: 1, reset: false, committed: vec![4] }), ..req(0, sampling(1.0)) };
        host_edit(&mut next, &r, &mut pen);
        let mut want = base.clone();
        let fresh = RowRequest { extras, penalty: Some(PenaltyStep { slot: 0, reset: true, committed: vec![2, 9, 2, 4] }), ..req(0, sampling(1.0)) };
        host_edit(&mut want, &fresh, &mut HostPenalties::default());
        assert_eq!(next, want);
        // The device's phases: one per chain position, each row in its chain's scratch slot.
        let phases = chain_phases(4, &[chain.clone()]);
        assert_eq!(phases.len(), 3);
        assert_eq!(phases[1].0, vec![(6, 4, 0.3, 0.41, 1.3)]);
        assert_eq!(phases[1].1, vec![-1, -1, 6, -1]);
        let row0 = RowRequest { penalty: Some(PenaltyStep { slot: 1, reset: false, committed: vec![] }), ..req(0, sampling(1.0)) };
        assert!(validate_chains(4, std::slice::from_ref(&row0), std::slice::from_ref(&chain), 8).is_ok());
        assert!(validate_chains(4, std::slice::from_ref(&row0), &[DraftPenalties { scratch: 1, ..chain.clone() }], 8).is_err(), "a request's own slot");
        assert!(validate_chains(4, std::slice::from_ref(&row0), &[DraftPenalties { rows: vec![(0, 3)], ..chain.clone() }], 8).is_err(), "row 0 is penalized by its request");
        assert!(validate_chains(4, &[], &[chain.clone(), DraftPenalties { from: 2, ..chain.clone() }], 8).is_err(), "a shared scratch slot");
        assert!(validate_chains(4, &[], &[DraftPenalties { scratch: 8, ..chain }], 8).is_err(), "outside the slots");
    }

    #[test]
    fn the_verify_logprobs_are_a_clamped_log_softmax() {
        let row = [1.0f32, 2.0, f32::NEG_INFINITY, 0.5];
        let lp = host_log_softmax(&row, 0.5);
        let z: f64 = row.iter().map(|&v| f64::from(v / 0.5 - 4.0).exp()).sum();
        assert!((f64::from(lp[1]) - (0.0 - z.ln())).abs() < 1e-6);
        assert_eq!(lp[2], f32::MIN, "a masked token's logprob is the lowest finite value");
        assert_eq!(host_log_softmax(&[f32::NEG_INFINITY; 3], 1.0), vec![f32::MIN; 3]);
    }
}
