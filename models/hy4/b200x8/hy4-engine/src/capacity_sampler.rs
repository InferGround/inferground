//! Device sampling of the capacity worker, over the shared
//! `inferground-sampling-cuda` kernels (FlashInfer 0.7.1 softmax / renorm / sampling / radix
//! top-k, SGLang v0.5.22 target-only speculative sampling and penalizers).
//!
//! The greedy path is untouched: a step whose output requests are all greedy never reaches
//! this module. A step with a sampling request runs eager (no verify graph) and, after the
//! heads and the greedy reductions, this module edits the step's FP32 output logits of the
//! sampling requests in SGLang's `apply_logits_bias` order (frequency / presence /
//! repetition penalties of the output so far, the `min_new_tokens` stop mask, the grammar
//! bitmask, then `logit_bias`), turns them into probabilities (`softmax(logits / T)`, then top-k and
//! top-p renormalization, SGLang's verify order), and for each sampling request:
//!   * a verify chain (bonus row and drafts) is accepted by target-only rejection sampling
//!     with one-hot drafts (MTP top-1 and history-lookup drafts alike);
//!   * a single output row (a prompt's last row) is sampled with top-k / top-p, or with
//!     min-p when set (SGLang's non-speculative sampler).
//!
//! A greedy request that needs any of these items (penalties, bias, a `min_new_tokens`
//! mask, logprobs) is sent here by the front end as temperature 1 with top-k 1: the argmax
//! of its edited logits, accepted against the drafts like the greedy path.
//!
//! Log probabilities come from `softmax(logits / T)` before the top-k / top-p
//! renormalization (SGLang's default), in a second pass after the step's decisions are read.
//!
//! The MTP layer still reads each row's argmax token, so a sampled request's next MTP draft
//! is conditioned on the argmax rather than the sampled token: verification stays unbiased
//! (any draft is), only its acceptance rate may drop.
//!
//! Results are copied to a pinned stage on the same stream; the caller reads them after
//! its step synchronization.
use crate::{Error, Result};
use inferground_sampling_cuda as ds;
use hy4_kernels::host::{d2h_async, h2d_async, DeviceBuf, Stream};
use std::sync::Arc;

pub(crate) const VOCAB: u32 = crate::hy4_contract::VOCAB as u32;
/// Most alternatives a request may ask for (OpenAI `top_logprobs`).
pub const MAX_TOP_LOGPROBS: u8 = crate::serve_front::MAX_TOP_LOGPROBS;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-sampler: {value}"))
}
fn check(r: std::result::Result<(), ds::Error>) -> Result<()> {
    r.map_err(error)
}

pub use crate::serve_scheduler::{RequestSampling, SamplingExtras, TokenLogprob};

/// One step's state of a request's extras, prepared by the service.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepExtras {
    pub extras: Arc<SamplingExtras>,
    /// The request's rank-local slot (its penalty state).
    pub slot: u32,
    /// Clear the slot before recording `committed` (the request's first penalized step).
    pub reset: bool,
    /// Output tokens not yet recorded in the slot, in order.
    pub committed: Vec<u32>,
    /// Stop ids set to -inf on the first `masked_rows` rows of the request
    /// (`min_new_tokens`: row `j` is output `produced + j`).
    pub masked: Vec<u32>,
    pub masked_rows: u32,
    /// Constrained decoding: the allowed-token bitmask of each row (`bitmask_words(VOCAB)`
    /// words; a chain shorter than the span repeats its last row).
    pub grammar: Vec<Arc<[u32]>>,
}

/// A request's sampling of one step, as the service hands it to the forward pass.
#[derive(Clone, Debug, PartialEq)]
pub struct StepSampling {
    pub sampling: RequestSampling,
    pub extras: Option<StepExtras>,
}

/// One sampling request of a step: its rows in the step's output logits.
#[derive(Clone, Debug)]
pub(crate) struct StepRequest {
    /// First row of the request in the output logits block.
    pub row: u32,
    /// Rows: 1 for a single output, 1 + drafts for a verify chain.
    pub span: u32,
    pub sampling: RequestSampling,
    /// Position of the first row (the Philox offset of its draws).
    pub position: u64,
    pub extras: Option<StepExtras>,
}

/// What the device decided for one sampling request.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Decision {
    /// Accepted drafts (0 for a single output row).
    pub accepted: u32,
    /// The emitted tokens: the accepted drafts, then the token sampled after them.
    pub tokens: Vec<u32>,
    /// The chain row each token was drawn from (relative to the request's first row).
    pub rows: Vec<u32>,
    /// One per token when the request asked for logprobs (after [`Sampler::read_logprobs`]).
    pub logprobs: Option<Vec<TokenLogprob>>,
    /// The request could not be sampled this step (why): `tokens` is one placeholder, which
    /// the service drops before it ends the request alone with this error.
    pub failed: Option<String>,
}

impl Decision {
    fn failed(reason: impl Into<String>) -> Self {
        Self { accepted: 0, tokens: vec![0], rows: vec![0], logprobs: None, failed: Some(reason.into()) }
    }
}

/// A bound on every logit the model produces (they are tens) plus the largest penalty
/// (frequency 2 times a million-token output): what a logit may reach before its bias.
const LOGIT_BOUND: f32 = 1.0e7;

/// Why a request's sampling would leave the device non-finite values: `(logit + bias) / T`
/// overflows for a huge `logit_bias` at a tiny temperature (a +inf logit makes its row's
/// softmax NaN, a row of -inf leaves nothing to draw). `None`: every value stays finite.
pub(crate) fn overflow(r: &StepRequest) -> Option<String> {
    let bias = r.extras.as_ref().map_or(0.0, |x| x.extras.logit_bias.iter().fold(0f32, |m, &(_, b)| m.max(b.abs())));
    let worst = (LOGIT_BOUND + bias) / r.sampling.temperature;
    (!worst.is_finite()).then(|| {
        format!("logit_bias {bias:e} at temperature {:e} overflows the logits", r.sampling.temperature)
    })
}

/// Debug-only negative control (`HY4_DEBUG_SAMPLING_UNGUARDED=1`): requests that
/// [`overflow`] would fail reach the device unchanged.
fn unguarded() -> bool {
    static UNGUARDED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *UNGUARDED.get_or_init(|| std::env::var_os("HY4_DEBUG_SAMPLING_UNGUARDED").is_some_and(|v| v == "1"))
}

/// The step's requests as the device samples them, and per request why it fails before
/// sampling: a request that [`overflow`] refuses runs at temperature 1 without its biases,
/// so its rows stay finite, and its decision is dropped.
fn guarded(requests: &[StepRequest]) -> (Vec<StepRequest>, Vec<Option<String>>) {
    let mut effective = requests.to_vec();
    let mut failed = vec![None; requests.len()];
    if unguarded() {
        return (effective, failed);
    }
    for (r, failed) in effective.iter_mut().zip(&mut failed) {
        if let Some(reason) = overflow(r) {
            r.sampling.temperature = 1.0;
            if let Some(x) = &mut r.extras {
                x.extras = Arc::new(SamplingExtras { logit_bias: Vec::new(), ..(*x.extras).clone() });
            }
            *failed = Some(reason);
        }
    }
    (effective, failed)
}

// Pinned stage layout (bytes): per-row inputs, then per-row outputs.
struct Layout {
    rows: usize,
}
impl Layout {
    const IN_ROW: usize = 4 + 4 + 4 + 4 + 8 + 8; // temperature, top_k, top_p, min_p, seed, offset
    const TREE_ROW: usize = 8 * 4; // candidates, index, next_token, next_sibling (i64)
    const OUT_ROW: usize = 4 + 4 + 4 + 4 + 1; // predicts, accept_index, samples, accept_count, valid
    fn bytes(&self) -> usize {
        self.rows * (Self::IN_ROW + Self::TREE_ROW + Self::OUT_ROW) + 64
    }
}

/// A device buffer and its pinned stage, grown on demand (only between steps: nothing of
/// the previous step is in flight then).
struct Staged {
    dev: DeviceBuf,
    stage: DeviceBuf,
}
impl Staged {
    fn new() -> Result<Self> {
        Ok(Self { dev: DeviceBuf::alloc(256).map_err(error)?, stage: DeviceBuf::alloc_pinned(256).map_err(error)? })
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

/// Host side of the logit edits of one step: penalty records, the penalty slot of every
/// row, the `min_new_tokens` masks and the logit biases.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct EditPlan {
    pub resets: Vec<i32>,
    /// (slot, token, frequency, presence, repetition) per recorded output token.
    pub records: Vec<(i32, i32, f32, f32, f32)>,
    /// Penalty slot of each output row; -1 where none applies. Empty: no penalties.
    pub slot_of_row: Vec<i32>,
    pub masks: Vec<ds::LogitEdit>,
    pub biases: Vec<ds::LogitEdit>,
    /// Grammar bitmask rows (compact) and the logits row of each.
    pub bitmask_rows: Vec<i32>,
    pub bitmask: Vec<u32>,
}

impl EditPlan {
    pub(crate) fn build(rows: usize, requests: &[StepRequest], slots: u32) -> Result<Self> {
        let mut plan = Self::default();
        for r in requests {
            let Some(x) = &r.extras else { continue };
            if x.extras.penalized() {
                if x.slot >= slots {
                    return Err(error("a penalty slot exceeds the sampler's slots"));
                }
                if plan.slot_of_row.is_empty() {
                    plan.slot_of_row = vec![-1; rows];
                }
                let slot = x.slot as i32;
                if x.reset {
                    plan.resets.push(slot);
                }
                let e = &x.extras;
                plan.records.extend(
                    x.committed.iter().map(|&t| (slot, t as i32, e.frequency_penalty, e.presence_penalty, e.repetition_penalty)),
                );
                for i in 0..r.span as usize {
                    plan.slot_of_row[r.row as usize + i] = slot;
                }
            }
            for i in 0..x.masked_rows.min(r.span) {
                let row = (r.row + i) as i32;
                plan.masks.extend(x.masked.iter().map(|&t| ds::LogitEdit { row, token: t as i32, value: 0.0 }));
            }
            if let Some(last) = x.grammar.last() {
                let words = ds::bitmask_words(VOCAB) as usize;
                for i in 0..r.span {
                    let mask = x.grammar.get(i as usize).unwrap_or(last);
                    if mask.len() != words {
                        return Err(error("a grammar mask has the wrong width"));
                    }
                    plan.bitmask_rows.push((r.row + i) as i32);
                    plan.bitmask.extend_from_slice(mask);
                }
            }
            for i in 0..r.span {
                let row = (r.row + i) as i32;
                plan.biases.extend(x.extras.logit_bias.iter().map(|&(t, v)| ds::LogitEdit { row, token: t as i32, value: v }));
            }
        }
        Ok(plan)
    }
}

fn edit_words(edits: &[ds::LogitEdit]) -> impl Iterator<Item = [u8; 4]> + '_ {
    edits.iter().flat_map(|e| [e.row.to_le_bytes(), e.token.to_le_bytes(), e.value.to_le_bytes()])
}

/// Device buffers of the sampler, sized for `rows` output rows of one step.
pub(crate) struct Sampler {
    rows: usize,
    /// Rank-local request slots (penalty state).
    slots: u32,
    /// `softmax(logits / T)`, kept for the logprobs.
    probs: DeviceBuf,
    /// After the top-k renormalization.
    renormed: DeviceBuf,
    /// After the top-p renormalization: the distribution the draws use.
    nucleus: DeviceBuf,
    draft: DeviceBuf,
    softmax_workspace: DeviceBuf,
    row_states: DeviceBuf,
    temperature: DeviceBuf,
    top_k: DeviceBuf,
    top_p: DeviceBuf,
    min_p: DeviceBuf,
    seed: DeviceBuf,
    offset: DeviceBuf,
    tree: DeviceBuf,
    coins: DeviceBuf,
    final_coins: DeviceBuf,
    predicts: DeviceBuf,
    accept_index: DeviceBuf,
    accept_count: DeviceBuf,
    samples: DeviceBuf,
    valid: DeviceBuf,
    stage: DeviceBuf,
    /// Penalty state, allocated at the first penalized request.
    penalties: Option<DeviceBuf>,
    edits: Staged,
    /// Logprob pass: chosen rows and tokens in, chosen and top values out.
    logprob_in: Staged,
    logprob_chosen: DeviceBuf,
    logprob_ids: DeviceBuf,
    logprob_values: DeviceBuf,
    logprob_stage: DeviceBuf,
    /// The step in flight: its requests, read back after the caller's synchronization.
    pending: Vec<StepRequest>,
    /// Per pending request: why it fails before sampling ([`guarded`]).
    pending_failed: Vec<Option<String>>,
    /// The last step's requests, for its logprob pass.
    last: Vec<StepRequest>,
    /// The logprob pass in flight: (decision index, chosen offset, top offset, k) per request.
    logprob_pending: Vec<(usize, usize, usize, u32)>,
}

const SOFTMAX_WORKSPACE: usize = 32 << 20;

impl Sampler {
    pub(crate) fn new(rows: usize, slots: u32) -> Result<Self> {
        let alloc = |bytes: usize| DeviceBuf::alloc(bytes.max(16)).map_err(error);
        let vocab = VOCAB as usize;
        // States plus the logprobs collect scratch for launches of up to `rows` rows.
        let state_bytes = ds::row_states_bytes(rows as u32).map_err(error)?;
        let top = rows * usize::from(MAX_TOP_LOGPROBS);
        Ok(Self {
            rows,
            slots,
            probs: alloc(rows * vocab * 4)?,
            renormed: alloc(rows * vocab * 4)?,
            nucleus: alloc(rows * vocab * 4)?,
            draft: alloc(rows * vocab * 4)?,
            softmax_workspace: alloc(SOFTMAX_WORKSPACE)?,
            row_states: {
                let mut b = alloc(state_bytes)?;
                b.write(0, &vec![0u8; state_bytes]).map_err(error)?;
                b
            },
            temperature: alloc(rows * 4)?,
            top_k: alloc(rows * 4)?,
            top_p: alloc(rows * 4)?,
            min_p: alloc(rows * 4)?,
            seed: alloc(rows * 8)?,
            offset: alloc(rows * 8)?,
            tree: alloc(rows * Layout::TREE_ROW)?,
            coins: alloc(rows * 4)?,
            final_coins: alloc(rows * 8)?,
            predicts: alloc(rows * 4)?,
            accept_index: alloc(rows * 4)?,
            accept_count: alloc(rows * 4)?,
            samples: alloc(rows * 4)?,
            valid: alloc(rows)?,
            stage: DeviceBuf::alloc_pinned(Layout { rows }.bytes()).map_err(error)?,
            penalties: None,
            edits: Staged::new()?,
            logprob_in: Staged::new()?,
            logprob_chosen: alloc(rows * 4)?,
            logprob_ids: alloc(top * 4)?,
            logprob_values: alloc(top * 4)?,
            logprob_stage: DeviceBuf::alloc_pinned((rows + 2 * top) * 4 + 64).map_err(error)?,
            pending: Vec::new(),
            pending_failed: Vec::new(),
            last: Vec::new(),
            logprob_pending: Vec::new(),
        })
    }

    fn penalty_state(&mut self) -> Result<ds::Penalties> {
        if self.penalties.is_none() {
            let bytes = ds::Penalties::bytes(self.slots, VOCAB);
            self.penalties = Some(DeviceBuf::alloc(bytes.max(16)).map_err(error)?);
        }
        let base = self.penalties.as_ref().expect("allocated above").ptr().cast::<f32>().cast_mut();
        let plane = self.slots as usize * VOCAB as usize;
        Ok(ds::Penalties {
            frequency: base,
            presence: unsafe { base.add(plane) },
            repetition: unsafe { base.add(2 * plane) },
            slots: self.slots,
            vocab: VOCAB,
        })
    }

    /// Apply the step's logit edits (penalties, masks, biases) to the output logits.
    fn enqueue_edits(&mut self, stream: &Stream, logits: ds::Logits, requests: &[StepRequest]) -> Result<()> {
        let plan = EditPlan::build(logits.rows as usize, requests, self.slots)?;
        if plan.slot_of_row.is_empty() && plan.masks.is_empty() && plan.biases.is_empty() && plan.bitmask_rows.is_empty() {
            return Ok(());
        }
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
        self.edits.upload(&packed.bytes, stream)?;
        let raw = stream.as_raw();
        unsafe {
            if !plan.slot_of_row.is_empty() {
                let state = self.penalty_state()?;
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
            if !plan.masks.is_empty() {
                check(ds::mask_tokens(raw, logits, self.edits.at(masks), plan.masks.len() as u32))?;
            }
            if !plan.bitmask_rows.is_empty() {
                check(ds::apply_token_bitmask(
                    raw,
                    logits,
                    self.edits.at(bitmask),
                    self.edits.at(bitmask_rows),
                    plan.bitmask_rows.len() as u32,
                ))?;
            }
            if !plan.biases.is_empty() {
                check(ds::apply_logit_bias(raw, logits, self.edits.at(biases), plan.biases.len() as u32))?;
            }
        }
        Ok(())
    }

    /// Enqueue the step's sampling on `stream`. `logits` holds `rows` contiguous FP32 output
    /// rows of `VOCAB` values; `row_tokens[r]` is the input token of output row `r` (the
    /// bonus token, then the drafts, for a verify chain).
    pub(crate) fn enqueue(
        &mut self,
        stream: &Stream,
        logits: *mut f32,
        rows: usize,
        row_tokens: &[u32],
        requests: &[StepRequest],
    ) -> Result<()> {
        if !self.pending.is_empty() || !self.logprob_pending.is_empty() {
            return Err(error("the previous step's sampling was not read back"));
        }
        if rows == 0 || rows > self.rows || row_tokens.len() != rows || requests.is_empty() {
            return Err(error("sampling rows exceed the sampler or the step"));
        }
        for r in requests {
            if r.span == 0 || (r.row + r.span) as usize > rows || r.sampling.temperature <= 0.0 {
                return Err(error("a sampling request's rows or temperature are invalid"));
            }
        }
        let (requests, failed) = guarded(requests);
        let requests = &requests[..];
        let raw = stream.as_raw();
        let n = rows as u32;
        let logits_all = ds::Logits { data: logits.cast(), dtype: ds::Dtype::F32, rows: n, vocab: VOCAB, row_stride: VOCAB };
        self.enqueue_edits(stream, logits_all, requests)?;
        // Per-row parameters: rows of greedy requests get a neutral distribution, unused.
        let mut temperature = vec![1.0f32; rows];
        // FlashInfer's radix top-k keeps k tokens: "no top-k" is the whole vocabulary, as
        // SGLang passes it.
        let mut top_k = vec![VOCAB as i32; rows];
        let mut top_p = vec![1.0f32; rows];
        let mut min_p = vec![0.0f32; rows];
        let mut seed = vec![0u64; rows];
        let mut offset = vec![0u64; rows];
        for r in requests {
            for i in 0..r.span as usize {
                let row = r.row as usize + i;
                temperature[row] = r.sampling.temperature;
                top_k[row] = if r.sampling.top_k > 0 { r.sampling.top_k.min(VOCAB as i32) } else { VOCAB as i32 };
                top_p[row] = r.sampling.top_p;
                min_p[row] = r.sampling.min_p;
                seed[row] = r.sampling.seed;
                offset[row] = ds::position_offset(r.position + i as u64);
            }
        }
        let mut at = 0;
        let mut put = |dst: &mut DeviceBuf, data: Vec<u8>, stage: &DeviceBuf| -> Result<()> {
            h2d_async(dst, 0, &data, stage, at, stream).map_err(error)?;
            at += data.len();
            Ok(())
        };
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let i32s = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u64s = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        put(&mut self.temperature, f32s(&temperature), &self.stage)?;
        put(&mut self.top_k, i32s(&top_k), &self.stage)?;
        put(&mut self.top_p, f32s(&top_p), &self.stage)?;
        put(&mut self.min_p, f32s(&min_p), &self.stage)?;
        put(&mut self.seed, u64s(&seed), &self.stage)?;
        put(&mut self.offset, u64s(&offset), &self.stage)?;
        // Draft trees of the verify chains, one request after another (row-major).
        let mut tree = Vec::with_capacity(rows * 4);
        for r in requests.iter().filter(|r| r.span > 1) {
            for i in 0..r.span as usize {
                tree.push(row_tokens[r.row as usize + i] as i64);
            }
        }
        let verify_rows = tree.len();
        let mut index = Vec::with_capacity(verify_rows);
        let mut next = Vec::with_capacity(verify_rows);
        for r in requests.iter().filter(|r| r.span > 1) {
            for i in 0..r.span as i64 {
                index.push(i);
                next.push(if i + 1 < r.span as i64 { i + 1 } else { -1 });
            }
        }
        let i64s = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut packed = i64s(&tree);
        packed.extend(i64s(&index));
        packed.extend(i64s(&next));
        packed.extend(i64s(&vec![-1i64; verify_rows]));
        if !packed.is_empty() {
            put(&mut self.tree, packed, &self.stage)?;
        }

        let random = |me: &Self, row: u32| ds::RowRandom {
            seed: unsafe { me.seed.ptr().cast::<u64>().add(row as usize) },
            offset: unsafe { me.offset.ptr().cast::<u64>().add(row as usize) },
        };
        let probs = |buf: &DeviceBuf, row: u32, count: u32| ds::Probs {
            data: unsafe { buf.ptr().cast::<f32>().cast_mut().add(row as usize * VOCAB as usize) },
            rows: count,
            vocab: VOCAB,
        };
        unsafe {
            check(ds::softmax(
                raw,
                logits_all,
                self.temperature.ptr().cast(),
                probs(&self.probs, 0, n),
                self.softmax_workspace.ptr_mut(),
                SOFTMAX_WORKSPACE,
            ))?;
            // SGLang's verify order: top-k, then top-p renormalization.
            check(ds::top_k_renorm_probs(
                raw,
                probs(&self.probs, 0, n),
                self.top_k.ptr().cast(),
                probs(&self.renormed, 0, n),
                self.row_states.ptr_mut(),
            ))?;
            check(ds::top_p_renorm_probs(raw, probs(&self.renormed, 0, n), self.top_p.ptr().cast(), probs(&self.nucleus, 0, n)))?;
            // min_p on the verify rows. SGLang v0.5.22 skips it there (EAGLE verify does
            // softmax, top-k and top-p renormalization, then tree sampling), so accepted drafts
            // would ignore a request's min_p; InferGround deliberately departs from it and
            // renormalizes those rows to the min_p support first, as min_p sampling of a single
            // row does. Only requests with min_p > 0 launch: the default path is unchanged.
            for r in requests.iter().filter(|r| r.span > 1 && r.sampling.min_p > 0.0) {
                check(ds::min_p_renorm_probs(
                    raw,
                    probs(&self.nucleus, r.row, r.span),
                    self.min_p.ptr().cast::<f32>().add(r.row as usize),
                ))?;
            }
            // Coins: one per row for the draft tests (Philox subsequence 0) and, at the last
            // row of each request, one for the final draw (subsequence 1 of that row).
            check(ds::uniform_samples(raw, n, 1, random(self, 0), self.coins.ptr_mut().cast()))?;
            check(ds::uniform_samples(raw, n, 2, random(self, 0), self.final_coins.ptr_mut().cast()))?;
            let mut chain = 0u32;
            for (k, r) in requests.iter().enumerate() {
                if r.span > 1 {
                    let tree_at = |part: usize| self.tree.ptr().cast::<i64>().add(part * verify_rows + chain as usize);
                    let one = probs(&self.nucleus, r.row, r.span);
                    let scratch = probs(&self.draft, r.row, r.span);
                    let final_coin = self.final_coins.ptr().cast::<f32>().add(2 * (r.row + r.span - 1) as usize + 1);
                    check(ds::tree_speculative_sampling_target_only(
                        raw,
                        ds::DraftTree {
                            candidates: tree_at(0),
                            index: tree_at(1),
                            next_token: tree_at(2),
                            next_sibling: tree_at(3),
                            batch: 1,
                            num_draft: r.span,
                            num_speculative: r.span,
                        },
                        one,
                        scratch,
                        self.coins.ptr().cast::<f32>().add(r.row as usize),
                        final_coin,
                        1.0,
                        1.0,
                        self.predicts.ptr_mut().cast::<i32>().add(r.row as usize),
                        self.accept_index.ptr_mut().cast::<i32>().add(r.row as usize),
                        self.accept_count.ptr_mut().cast::<i32>().add(k),
                    ))?;
                    chain += r.span;
                } else if r.sampling.min_p > 0.0 {
                    check(ds::min_p_sampling_from_probs(
                        raw,
                        probs(&self.nucleus, r.row, 1),
                        self.min_p.ptr().cast::<f32>().add(r.row as usize),
                        random(self, r.row),
                        self.samples.ptr_mut().cast::<i32>().add(r.row as usize),
                        self.valid.ptr_mut().cast::<u8>().add(r.row as usize),
                    ))?;
                } else {
                    check(ds::top_k_top_p_sampling_from_probs(
                        raw,
                        probs(&self.nucleus, r.row, 1),
                        self.top_k.ptr().cast::<i32>().add(r.row as usize),
                        self.top_p.ptr().cast::<f32>().add(r.row as usize),
                        random(self, r.row),
                        self.samples.ptr_mut().cast::<i32>().add(r.row as usize),
                        self.valid.ptr_mut().cast::<u8>().add(r.row as usize),
                    ))?;
                }
            }
        }
        // Results to the pinned stage, after the inputs.
        let out = rows * (Layout::IN_ROW + Layout::TREE_ROW);
        d2h_async(&self.stage, out, &self.predicts, 0, rows * 4, stream).map_err(error)?;
        d2h_async(&self.stage, out + rows * 4, &self.accept_index, 0, rows * 4, stream).map_err(error)?;
        d2h_async(&self.stage, out + rows * 8, &self.samples, 0, rows * 4, stream).map_err(error)?;
        d2h_async(&self.stage, out + rows * 12, &self.accept_count, 0, requests.len() * 4, stream).map_err(error)?;
        d2h_async(&self.stage, out + rows * 16, &self.valid, 0, rows, stream).map_err(error)?;
        self.pending = requests.to_vec();
        self.pending_failed = failed;
        Ok(())
    }

    /// The step's decisions, in request order, after the caller synchronized its stream.
    pub(crate) fn read_after_sync(&mut self, rows: usize) -> Result<Vec<Decision>> {
        let requests = std::mem::take(&mut self.pending);
        let failed = std::mem::take(&mut self.pending_failed);
        let out = rows * (Layout::IN_ROW + Layout::TREE_ROW);
        let mut bytes = vec![0u8; rows * 17];
        self.stage.read(out, &mut bytes).map_err(error)?;
        let mut decisions = decode(&bytes, rows, &requests);
        for (d, reason) in decisions.iter_mut().zip(failed) {
            if let Some(reason) = reason {
                *d = Decision::failed(reason);
            }
        }
        self.last = requests;
        Ok(decisions)
    }

    /// Enqueue the logprob pass of the step just read (requests with logprobs only);
    /// false when there is none. The caller synchronizes the stream, then calls
    /// [`Self::read_logprobs`].
    pub(crate) fn enqueue_logprobs(&mut self, stream: &Stream, decisions: &[Decision]) -> Result<bool> {
        if !self.logprob_pending.is_empty() || decisions.len() != self.last.len() {
            return Err(error("a logprob pass without its step"));
        }
        let mut chosen_rows = Vec::new();
        let mut chosen_tokens = Vec::new();
        let mut calls = Vec::new();
        for (i, (r, d)) in self.last.iter().zip(decisions).enumerate() {
            let Some(k) = r.extras.as_ref().and_then(|x| x.extras.logprobs) else { continue };
            let start = chosen_rows.len();
            chosen_rows.extend(d.rows.iter().map(|&row| row as i32));
            chosen_tokens.extend(d.tokens.iter().map(|&t| t as i32));
            calls.push((i, start, r.row as usize * usize::from(MAX_TOP_LOGPROBS), u32::from(k.min(MAX_TOP_LOGPROBS))));
        }
        if calls.is_empty() {
            return Ok(false);
        }
        let mut packed = Packed::default();
        let rows_at = packed.section(chosen_rows.iter().map(|x| x.to_le_bytes()));
        let tokens_at = packed.section(chosen_tokens.iter().map(|x| x.to_le_bytes()));
        self.logprob_in.upload(&packed.bytes, stream)?;
        let raw = stream.as_raw();
        for &(i, start, top, k) in &calls {
            let r = &self.last[i];
            let count = decisions[i].tokens.len();
            unsafe {
                let probs = ds::Probs {
                    data: self.probs.ptr().cast::<f32>().cast_mut().add(r.row as usize * VOCAB as usize),
                    rows: r.span,
                    vocab: VOCAB,
                };
                check(ds::logprobs(
                    raw,
                    probs,
                    self.logprob_in.at::<i32>(rows_at).add(start),
                    self.logprob_in.at::<i32>(tokens_at).add(start),
                    self.logprob_chosen.ptr_mut().cast::<f32>().add(start),
                    count as u32,
                    k,
                    self.logprob_ids.ptr_mut().cast::<i32>().add(top),
                    self.logprob_values.ptr_mut().cast::<f32>().add(top),
                    self.row_states.ptr_mut(),
                ))?;
            }
        }
        let top_bytes = self.rows * usize::from(MAX_TOP_LOGPROBS) * 4;
        d2h_async(&self.logprob_stage, 0, &self.logprob_chosen, 0, chosen_rows.len() * 4, stream).map_err(error)?;
        d2h_async(&self.logprob_stage, self.rows * 4, &self.logprob_ids, 0, top_bytes, stream).map_err(error)?;
        d2h_async(&self.logprob_stage, self.rows * 4 + top_bytes, &self.logprob_values, 0, top_bytes, stream).map_err(error)?;
        self.logprob_pending = calls;
        Ok(true)
    }

    /// Fill the decisions' logprobs after the caller synchronized the logprob pass.
    pub(crate) fn read_logprobs(&mut self, decisions: &mut [Decision]) -> Result<()> {
        let calls = std::mem::take(&mut self.logprob_pending);
        let top_bytes = self.rows * usize::from(MAX_TOP_LOGPROBS) * 4;
        let mut bytes = vec![0u8; self.rows * 4 + 2 * top_bytes];
        self.logprob_stage.read(0, &mut bytes).map_err(error)?;
        fill_logprobs(&bytes, self.rows, &calls, decisions)
    }
}

/// Decode the logprob stage (`rows` chosen values, then `rows * MAX_TOP_LOGPROBS` top ids
/// and values) into the decisions named by `calls`.
fn fill_logprobs(bytes: &[u8], rows: usize, calls: &[(usize, usize, usize, u32)], decisions: &mut [Decision]) -> Result<()> {
    let top_bytes = rows * usize::from(MAX_TOP_LOGPROBS) * 4;
    let f = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
    let w = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().expect("word"));
    for &(i, start, top, k) in calls {
        let d = decisions.get_mut(i).ok_or_else(|| error("a logprob pass without its decision"))?;
        let mut out = Vec::with_capacity(d.tokens.len());
        for (j, &row) in d.rows.iter().enumerate() {
            let logprob = f((start + j) * 4);
            let base = top + row as usize * k as usize;
            let alternatives = (0..k as usize)
                .map(|a| {
                    let id = w(rows * 4 + (base + a) * 4);
                    let value = f(rows * 4 + top_bytes + (base + a) * 4);
                    u32::try_from(id)
                        .ok()
                        .filter(|&t| t < VOCAB)
                        .map(|t| (t, value))
                        .ok_or_else(|| error("a top logprob id outside the vocabulary"))
                })
                .collect::<Result<Vec<_>>>()?;
            out.push(TokenLogprob { logprob, top: alternatives });
        }
        d.logprobs = Some(out);
    }
    Ok(())
}

/// Decode the stage's output words (`rows` rows: predicts, accept_index, samples,
/// accept_count, valid) into one decision per request. What the device left for one
/// request that is not a decision (no admissible token, a token outside the vocabulary, an
/// acceptance outside its chain: non-finite probabilities do this) fails that request alone.
fn decode(bytes: &[u8], rows: usize, requests: &[StepRequest]) -> Vec<Decision> {
    let word = |base: usize, i: usize| i32::from_le_bytes(bytes[base + 4 * i..base + 4 * i + 4].try_into().expect("word"));
    let token = |t: i32| u32::try_from(t).ok().filter(|&t| t < VOCAB).ok_or("sampled token outside the vocabulary");
    let one = |k: usize, r: &StepRequest| -> std::result::Result<Decision, &'static str> {
        let row = r.row as usize;
        if r.span > 1 {
            let accepted = word(rows * 12, k);
            if accepted < 0 || accepted as u32 >= r.span {
                return Err("the device accepted more drafts than the chain holds");
            }
            // accept_index lists the accepted nodes from the root; predicts at a node is
            // the token after it (an accepted draft, or the final draw), drawn from that
            // node's row.
            let mut tokens = Vec::with_capacity(accepted as usize + 1);
            let mut from = Vec::with_capacity(accepted as usize + 1);
            for j in 0..=accepted as usize {
                let node = word(rows * 4, row + j);
                if node < 0 || node as u32 >= r.span {
                    return Err("an accepted node is outside its chain");
                }
                tokens.push(token(word(0, row + node as usize))?);
                from.push(node as u32);
            }
            Ok(Decision { accepted: accepted as u32, tokens, rows: from, logprobs: None, failed: None })
        } else {
            if bytes[rows * 16 + row] == 0 {
                return Err("a sampled row had no admissible token");
            }
            Ok(Decision { accepted: 0, tokens: vec![token(word(rows * 8, row))?], rows: vec![0], logprobs: None, failed: None })
        }
    };
    requests.iter().enumerate().map(|(k, r)| one(k, r).unwrap_or_else(Decision::failed)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampling() -> RequestSampling {
        RequestSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 3 }
    }
    fn request(row: u32, span: u32, extras: Option<StepExtras>) -> StepRequest {
        StepRequest { row, span, sampling: sampling(), position: 10, extras }
    }

    #[test]
    fn edit_plans_follow_the_request_rows() {
        let penalized = Arc::new(SamplingExtras {
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            logit_bias: vec![(7, 2.0)],
            ..Default::default()
        });
        let a = StepExtras { extras: penalized, slot: 3, reset: true, committed: vec![11, 12], ..Default::default() };
        let b = StepExtras {
            extras: Arc::new(SamplingExtras::default()),
            slot: 1,
            masked: vec![5, 6],
            masked_rows: 2,
            ..Default::default()
        };
        let requests = [request(0, 1, None), request(1, 3, Some(a)), request(4, 4, Some(b))];
        let plan = EditPlan::build(8, &requests, 4).unwrap();
        assert_eq!(plan.resets, vec![3]);
        assert_eq!(plan.records, vec![(3, 11, 0.5, 0.25, 1.0), (3, 12, 0.5, 0.25, 1.0)]);
        assert_eq!(plan.slot_of_row, vec![-1, 3, 3, 3, -1, -1, -1, -1]);
        let masks: Vec<(i32, i32)> = plan.masks.iter().map(|e| (e.row, e.token)).collect();
        assert_eq!(masks, vec![(4, 5), (4, 6), (5, 5), (5, 6)]);
        let biases: Vec<(i32, i32, f32)> = plan.biases.iter().map(|e| (e.row, e.token, e.value)).collect();
        assert_eq!(biases, vec![(1, 7, 2.0), (2, 7, 2.0), (3, 7, 2.0)]);
        // A slot past the sampler's is refused.
        let far = StepExtras {
            extras: Arc::new(SamplingExtras { repetition_penalty: 1.2, ..Default::default() }),
            slot: 4,
            ..Default::default()
        };
        assert!(EditPlan::build(8, &[request(0, 1, Some(far))], 4).is_err());
        // Grammar masks: one per row, the last one repeated past a short chain.
        let words = ds::bitmask_words(VOCAB) as usize;
        let (m0, m1): (Arc<[u32]>, Arc<[u32]>) = (vec![1u32; words].into(), vec![2u32; words].into());
        let g = StepExtras { extras: Arc::new(SamplingExtras::default()), grammar: vec![m0, m1], ..Default::default() };
        let plan = EditPlan::build(8, &[request(2, 3, Some(g))], 4).unwrap();
        assert_eq!(plan.bitmask_rows, vec![2, 3, 4]);
        assert_eq!((plan.bitmask.len(), plan.bitmask[0], plan.bitmask[words], plan.bitmask[2 * words]), (3 * words, 1, 2, 2));
        let narrow = StepExtras { extras: Arc::new(SamplingExtras::default()), grammar: vec![vec![0u32; 3].into()], ..Default::default() };
        assert!(EditPlan::build(8, &[request(0, 1, Some(narrow))], 4).is_err());
        // Neutral extras edit nothing.
        let plain = StepExtras { extras: Arc::new(SamplingExtras::default()), ..Default::default() };
        assert_eq!(EditPlan::build(8, &[request(0, 2, Some(plain))], 4).unwrap(), EditPlan::default());
    }

    fn put(bytes: &mut [u8], at: usize, word: [u8; 4]) {
        bytes[at..at + 4].copy_from_slice(&word);
    }

    #[test]
    fn decisions_name_the_rows_their_tokens_were_drawn_from() {
        let rows = 5;
        let mut bytes = vec![0u8; rows * 17];
        // Request 0: one row (row 0), sampled 42. Request 1: chain rows 1..5, two accepted.
        put(&mut bytes, rows * 8, 42i32.to_le_bytes());
        bytes[rows * 16] = 1;
        for (node, token) in [(0usize, 100i32), (1, 101), (2, 102), (3, 103)] {
            put(&mut bytes, 4 * (1 + node), token.to_le_bytes());
        }
        for j in 0..3usize {
            put(&mut bytes, rows * 4 + 4 * (1 + j), (j as i32).to_le_bytes());
        }
        put(&mut bytes, rows * 12 + 4, 2i32.to_le_bytes());
        let requests = [request(0, 1, None), request(1, 4, None)];
        let decided = decode(&bytes, rows, &requests);
        let good = |d: &[Decision]| d[0] == Decision { accepted: 0, tokens: vec![42], rows: vec![0], logprobs: None, failed: None };
        assert!(good(&decided));
        assert_eq!(decided[1], Decision { accepted: 2, tokens: vec![100, 101, 102], rows: vec![0, 1, 2], logprobs: None, failed: None });
        // What is not a decision fails its request alone, the other one keeps its decision.
        // Accepting the whole chain is impossible (the bonus row has no draft after it).
        put(&mut bytes, rows * 12 + 4, 4i32.to_le_bytes());
        let decided = decode(&bytes, rows, &requests);
        assert!(good(&decided));
        assert_eq!(decided[1], Decision::failed("the device accepted more drafts than the chain holds"));
        // A token outside the vocabulary (an accepted node that holds one).
        put(&mut bytes, rows * 12 + 4, 2i32.to_le_bytes());
        put(&mut bytes, 4 * 3, (VOCAB as i32).to_le_bytes());
        assert_eq!(decode(&bytes, rows, &requests)[1], Decision::failed("sampled token outside the vocabulary"));
        put(&mut bytes, 4 * 3, 102i32.to_le_bytes());
        // A single row without an admissible token fails, it is not a token.
        bytes[rows * 16] = 0;
        let decided = decode(&bytes, rows, &requests);
        assert_eq!(decided[0], Decision::failed("a sampled row had no admissible token"));
        assert!(decided[1].failed.is_none());
    }

    /// `(logit + bias) / T` must stay finite: a huge bias at a tiny temperature fails its
    /// request before the device sees it, and the device runs that request at temperature 1
    /// without biases (finite rows); every other request is sampled unchanged.
    #[test]
    fn sampling_that_would_overflow_the_logits_fails_its_request_alone() {
        let with_bias = |t: f32, bias: f32| {
            let extras = Arc::new(SamplingExtras { logit_bias: vec![(5, bias), (6, 1.0)], ..SamplingExtras::default() });
            let mut r = request(0, 1, Some(StepExtras { extras, ..Default::default() }));
            r.sampling.temperature = t;
            r
        };
        assert_eq!(overflow(&with_bias(1.0, 3.0e38)), None);
        assert_eq!(overflow(&with_bias(1.0e-6, 100.0)), None);
        assert_eq!(overflow(&with_bias(1.0e-6, -3.0e31)), None);
        assert!(overflow(&with_bias(1.0e-6, 1.0e38)).is_some());
        assert!(overflow(&with_bias(1.0e-6, -1.0e38)).is_some(), "a row of -inf has nothing to draw");
        let mut tiny = request(1, 1, None);
        tiny.sampling.temperature = 1.0e-36;
        assert!(overflow(&tiny).is_some());
        let plain = request(2, 1, None);
        let (effective, failed) = guarded(&[with_bias(1.0e-6, 1.0e38), plain.clone()]);
        assert!(failed[0].as_deref().is_some_and(|f| f.contains("overflows the logits")), "{failed:?}");
        assert_eq!(failed[1], None);
        assert_eq!(effective[0].sampling.temperature, 1.0);
        assert!(effective[0].extras.as_ref().unwrap().extras.logit_bias.is_empty());
        assert_eq!((effective[1].sampling, effective[1].row), (plain.sampling, plain.row));
        assert!(effective.iter().all(|r| overflow(r).is_none()));
    }

    #[test]
    fn logprobs_are_read_per_token_row() {
        let rows = 4;
        let top_words = rows * usize::from(MAX_TOP_LOGPROBS);
        let mut bytes = vec![0u8; (rows + 2 * top_words) * 4];
        // One request at row 1 with k = 2 and two tokens drawn from chain rows 0 and 1.
        put(&mut bytes, 0, (-0.5f32).to_le_bytes());
        put(&mut bytes, 4, (-1.5f32).to_le_bytes());
        let top = usize::from(MAX_TOP_LOGPROBS);
        for (a, (id, v)) in [(9i32, -0.1f32), (8, -2.0), (7, -0.2), (6, -1.9)].into_iter().enumerate() {
            put(&mut bytes, (rows + top + a) * 4, id.to_le_bytes());
            put(&mut bytes, (rows + top_words + top + a) * 4, v.to_le_bytes());
        }
        let mut decisions = vec![Decision { accepted: 1, tokens: vec![3, 4], rows: vec![0, 1], logprobs: None, failed: None }];
        fill_logprobs(&bytes, rows, &[(0, 0, top, 2)], &mut decisions).unwrap();
        assert_eq!(
            decisions[0].logprobs,
            Some(vec![
                TokenLogprob { logprob: -0.5, top: vec![(9, -0.1), (8, -2.0)] },
                TokenLogprob { logprob: -1.5, top: vec![(7, -0.2), (6, -1.9)] },
            ])
        );
    }
}
