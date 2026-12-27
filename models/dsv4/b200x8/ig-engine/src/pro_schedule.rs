//! CPU request planning for the native DeepSeek-V4-Pro DP8 owner group.
//!
//! The consumer owns device state. A completion is accepted only after the
//! consumer has drained the step's GPU work and copied its sampled tokens.

use crate::pro_overlap::DecodeFuture;
use crate::pro_starvation_lane::{Admission, OwnerLane, PrefillRows, StarvationLane};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, fmt, ops::Range, path::PathBuf, sync::Arc};

pub const DP_OWNERS: usize = 8;
/// Capacity of the legacy homogeneous M1 worker protocol.
pub const MAX_SLOTS_PER_OWNER: usize = 2;
/// Logical scheduler capacity for the opt-in rank-local plan.
pub const MAX_PLANNER_SLOTS_PER_OWNER: usize = 32;
pub(crate) const DECODE_GRAPH_BUCKETS: [usize; 8] = [1, 2, 4, 8, 12, 16, 24, 32];
/// R3 9.38: rows of one MTP verify span, `[bonus, draft ..]`, and 32-row lanes
/// of the verify graph: 2 (EAGLE 1-1-2: the NextN draft), or 4 in a build with
/// `IG_PRO_VERIFY_LANES=4` (the NextN draft and two lookup drafts).
pub const MTP_VERIFY_LANES: usize = if cfg!(ig_verify_lanes4) { 4 } else { 2 };
/// Long geometry: SGLang's estimate of the output a request still decodes, for admission into
/// the long region: `min(remaining max_tokens, 4096) * new_token_ratio`, the ratio starting at
/// 0.7 and falling by equal steps to 0.7 * 0.14 over 600 passes, and set after a retraction
/// from the residents' decoded share (20 more steps each).
const NEW_TOKEN_RATIO_INIT: f64 = 0.7;
const NEW_TOKEN_RATIO_MIN: f64 = NEW_TOKEN_RATIO_INIT * 0.14;
const NEW_TOKEN_RATIO_DECAY: f64 = (NEW_TOKEN_RATIO_INIT - NEW_TOKEN_RATIO_MIN) / 600.0;
const NEW_TOKEN_CLIP: usize = 4096;
const RETRACT_DECODE_STEPS: usize = 20;
/// R2 D-3: an MTP verify graph runs its FFN over [bonus rows | draft rows ..]
/// of the 32-row bucket in one MegaMoE call.
pub(crate) const MTP_VERIFY_GRAPH_ROWS: usize = 32 * MTP_VERIFY_LANES;

/// Row counts a captured FFN tail and MegaMoE call accept.
pub(crate) fn graph_ffn_rows_supported(rows: usize) -> bool {
    DECODE_GRAPH_BUCKETS.contains(&rows) || rows == MTP_VERIFY_GRAPH_ROWS
}

/// R2 D-4a-3: row counts a captured attention accepts. The 64-row verify
/// attention runs the 32-row R1 bridges as two halves (bonus, then draft).
pub(crate) fn graph_attention_rows_supported(rows: usize) -> bool {
    DECODE_GRAPH_BUCKETS.contains(&rows) || rows == MTP_VERIFY_GRAPH_ROWS
}

/// The number of 32-row halves a captured attention of `rows` runs its
/// 32-row-limited bridges in (1 for the decode buckets).
pub(crate) fn graph_attention_halves(rows: usize) -> usize {
    if rows == MTP_VERIFY_GRAPH_ROWS { MTP_VERIFY_LANES } else { 1 }
}
pub const MAX_PACKED_BF16_PREFILL_ROWS: usize = 128;
pub const WIDE_PACKED_BF16_PREFILL_ROWS: usize = 1024;
/// Soak ledger (Q2.6 16.76): variable-length prompts take up to 2048 rows per owner and
/// step, cut as whole spans only (`variable_whole_spans`, no 256 / 512 buckets, no padded
/// or unpadded tails): the varlen block runs 2048 rows in one step, so the step's fixed
/// cost is paid once for a long prompt's 2048 rows instead of twice.
pub const BIG_VARLEN_PREFILL_ROWS: usize = 2048;
/// Long prefill blocks ([`crate::pro_geometry::LONG_BLOCK_ROWS`]): an owner step that prefills a
/// long request past the short context takes up to 8192 rows (the request's chunk, then what the
/// other spans of the step may take, at most 2048 of them); see
/// [`ProScheduler::enable_long_prefill_rows`].
pub const LONG_VARLEN_PREFILL_ROWS: usize = crate::pro_geometry::LONG_BLOCK_ROWS;
/// `[scheduler] long_block_wait`'s default: with the long prefill blocks under the long prefill
/// limit, the next long chunk waits 4 decode passes after any long chunk
/// ([`ProScheduler::enable_long_block_wait`] sets another count).
pub const LONG_BLOCK_WAIT: usize = 4;
/// `[scheduler] defer_cap_passes`'s default: continued chunks wait at most 15 decode passes
/// (about 0.5 s of graph decode) for the next wave ([`ProScheduler::enable_defer_continued_chunks`]).
pub const DEFAULT_DEFER_CAP_PASSES: usize = 15;

pub(crate) fn packed_prefill_span_supported(rows: usize, query_cap: usize) -> bool {
    matches!(rows, 1 | 8)
        || (query_cap >= MAX_PACKED_BF16_PREFILL_ROWS && matches!(rows, 64 | 128))
        || (query_cap == WIDE_PACKED_BF16_PREFILL_ROWS && rows == WIDE_PACKED_BF16_PREFILL_ROWS)
        // The 256 / 512 span buckets in the 1024-row
        // arena (the workers run them through the V8 packed aggregate).
        || (query_cap == WIDE_PACKED_BF16_PREFILL_ROWS && matches!(rows, SPAN_BUCKET_ROWS_256 | SPAN_BUCKET_ROWS_512))
}

/// The span buckets between the narrow 128 rows and the wide 1024.
pub(crate) const SPAN_BUCKET_ROWS_256: usize = 256;
pub(crate) const SPAN_BUCKET_ROWS_512: usize = 512;

/// The planner's span-bucket toggle file.
pub const SPAN_BUCKETS_DIAG_ENV: &str = "IG_PRO_SPAN_BUCKETS_DIAG_TOGGLE";
const VOCAB_SIZE: i32 = 129_280;
pub(crate) const FULL_PREFILL_PROMPT: usize = 8192;
const FULL_PREFILL_CONTEXT: usize = 9472;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RequestId {
    pub epoch: u64,
    pub ordinal: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StepId {
    pub epoch: u64,
    pub ordinal: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SlotId {
    pub owner: usize,
    pub index: usize,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Length,
    Stop,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleError {
    InvalidConfig,
    InvalidRequest,
    QueueFull,
    UnknownRequest,
    InFlight,
    WrongStep,
    AlreadyDispatched,
    NotDispatched,
    InvalidCompletion,
    CounterExhausted,
    Poisoned,
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Pro request scheduler: {self:?}")
    }
}

impl std::error::Error for ScheduleError {}

type Result<T> = std::result::Result<T, ScheduleError>;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub slots_per_owner: usize,
    pub max_waiting_per_owner: usize,
    pub max_context: usize,
    pub prefill_tokens_per_owner: usize,
}

/// What [`ProScheduler::retract_for_long_room`] did: the requests it retracted and the
/// owners' last long-page holders the serving layer ends.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LongRoomRetraction {
    pub retracted: Vec<RequestId>,
    pub aborts: Vec<RequestId>,
}

/// One owner's load as admission weighs it ([`ProScheduler::owner_loads`], step traces), in this
/// order: its residents, the residents still prefilling, the long pages admission counts for the
/// residents (each its prompt's reach plus its output estimate), and the same count for the
/// waiting queue's front (0 without one). Without a long region both page counts are 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct OwnerLoad(pub usize, pub usize, pub usize, pub usize);

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceSpan {
    pub request: RequestId,
    pub slot: SlotId,
    /// Offset into this owner's flat token array.
    pub tokens: Range<usize>,
    /// Committed input positions before and after this span.
    pub positions: Range<usize>,
    pub sample: bool,
}

impl SequenceSpan {
    /// R2 D (MTP): a decode span `[bonus, draft ..]` of two or more rows
    /// (positions p, p+1, ..). Each row's argmax verifies the next row's draft
    /// greedily. Plain decode spans are one row, so the owner's phase and
    /// width identify it.
    pub fn verify(&self, phase: Option<Phase>) -> bool {
        phase == Some(Phase::Decode) && self.tokens.len() >= 2
    }
}

/// One request's device sampling: the values of
/// `inferground_backend::Sampling` the TP8 head applies, and its logprobs. A
/// request without it takes the argmax path. `seed` is the request's, or one
/// drawn at admission: a row's draw is a function of (seed, the produced
/// token's position).
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SpanSampling {
    /// 0: the argmax token (only with `top_logprobs`); otherwise a draw.
    pub temperature: f32,
    /// `<= 0` or `>= vocab`: no top-k.
    pub top_k: i32,
    /// In (0, 1]; 1: no top-p.
    pub top_p: f32,
    /// In [0, 1); 0: no min-p.
    pub min_p: f32,
    pub seed: u64,
    /// Logprobs of each committed token and this many most likely tokens
    /// (`None`: no logprobs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
    /// P2.1d: SGLang's penalizers over the request's output tokens:
    /// `logit -= frequency * count + presence * seen`, then
    /// `logit = logit < 0 ? logit * repetition : logit / repetition` for seen
    /// tokens. Defaults 0, 0, 1 (off).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub presence_penalty: f32,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub frequency_penalty: f32,
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub repetition_penalty: f32,
    /// P2.1d: added to the logits after the penalties (SGLang's order), one
    /// entry per token id.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logit_bias: Vec<(i32, f32)>,
    /// P2.2: the request decodes under a grammar (its matcher lives in the
    /// serving process); `mask` carries this step's allowed tokens, filled by
    /// the batcher after planning ([`encode_mask`]: `ceil(vocab / 32)`
    /// little-endian `u32` words, bit `t` = token `t` allowed).
    #[serde(default, skip_serializing_if = "is_false")]
    pub grammar: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// P2.2: words of one token bitmask (`ceil(VOCAB / 32)`).
pub const MASK_WORDS: usize = (VOCAB_SIZE as usize).div_ceil(32);

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// P2.2: a token bitmask's wire form (standard base64 of the little-endian words).
pub fn encode_mask(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        for (index, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if index <= chunk.len() { BASE64[(n >> shift & 63) as usize] as char } else { '=' });
        }
    }
    out
}

/// P2.2: [`encode_mask`] back to exactly [`MASK_WORDS`] words.
pub fn decode_mask(text: &str) -> std::result::Result<Vec<u32>, &'static str> {
    let value = |byte: u8| BASE64.iter().position(|&c| c == byte).map(|index| index as u32);
    let text = text.as_bytes();
    if text.len() % 4 != 0 {
        return Err("token mask is not base64");
    }
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    for chunk in text.chunks(4) {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        let mut n = 0u32;
        for &c in &chunk[..4 - pad] {
            n = n << 6 | value(c).ok_or("token mask is not base64")?;
        }
        n <<= 6 * pad as u32;
        bytes.extend([(n >> 16) as u8, (n >> 8) as u8, n as u8].into_iter().take(3 - pad));
    }
    if bytes.len() != MASK_WORDS * 4 {
        return Err("token mask has another length than the vocabulary");
    }
    Ok(bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))).collect())
}

/// Tests and builders: temperature 0 with nothing else (not valid alone).
impl Default for SpanSampling {
    fn default() -> Self {
        Self {
            temperature: 0.0, top_k: -1, top_p: 1.0, min_p: 0.0, seed: 0, top_logprobs: None,
            presence_penalty: 0.0, frequency_penalty: 0.0, repetition_penalty: 1.0, logit_bias: Vec::new(),
            grammar: false, mask: None,
        }
    }
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn is_one(value: &f32) -> bool {
    *value == 1.0
}

fn one() -> f32 {
    1.0
}

/// P2.1d: the most logit bias entries one request may carry.
pub const MAX_LOGIT_BIAS: usize = 1024;

// `SpanSampling::valid` admits finite values only.
impl Eq for SpanSampling {}

/// P2.3 (E2 comparison): the planner's stop-id continuation toggle file
/// (diagnostic recipes only).
pub const STOP_IDS_DIAG_ENV: &str = "IG_PRO_STOP_IDS_DIAG_TOGGLE";

/// The planner's sampled-continuation toggle file
/// (diagnostic recipes only).
pub const SAMPLED_CONT_DIAG_ENV: &str = "IG_PRO_SAMPLED_CONT_DIAG_TOGGLE";

/// One toggle file for `verify_continue_held` and
/// `verify_continue_near_max` (diagnostic recipes only).
pub const CONT_EXT_DIAG_ENV: &str = "IG_PRO_CONT_EXT_DIAG_TOGGLE";

/// C4 windows (one per 4 positions) a padded wide chunk may complete over its real
/// rows: the narrow packed path's 128 (`compressed_rows_admitted` in the worker's
/// rotary cache; an unpadded wide chunk completes exactly 256).
pub const PADDED_WIDE_C4_WINDOWS: usize = 128;

/// The most real rows a padded wide chunk starting at `position` may carry so that
/// it completes at most `PADDED_WIDE_C4_WINDOWS` C4 windows (`end / 4 - start / 4`).
pub fn padded_wide_real_rows(position: usize) -> usize {
    (position / 4 + PADDED_WIDE_C4_WINDOWS + 1) * 4 - 1 - position
}

/// The planner's tail padding toggle file (diagnostic recipes only).
pub const PADDING_DIAG_ENV: &str = "IG_PRO_PADDING_DIAG_TOGGLE";

/// P2.1: the most `top_logprobs` the workers report (the backend's `max_top_logprobs`).
pub const MAX_TOP_LOGPROBS: u8 = 20;

impl SpanSampling {
    pub fn valid(&self) -> bool {
        let mut seen = std::collections::BTreeSet::new();
        self.temperature.is_finite() && self.temperature >= 0.0
            && (self.temperature > 0.0 || self.top_logprobs.is_some() || self.edits_logits())
            && self.top_p.is_finite() && self.top_p > 0.0 && self.top_p <= 1.0
            && self.min_p.is_finite() && (0.0..1.0).contains(&self.min_p)
            && self.top_logprobs.is_none_or(|k| k <= MAX_TOP_LOGPROBS)
            && (-2.0..=2.0).contains(&self.presence_penalty) && (-2.0..=2.0).contains(&self.frequency_penalty)
            && self.repetition_penalty > 0.0 && self.repetition_penalty <= 2.0
            && self.logit_bias.len() <= MAX_LOGIT_BIAS
            && self.logit_bias.iter().all(|&(token, bias)| valid_token(token) && bias.is_finite() && seen.insert(token))
    }

    /// The token is a draw (not the argmax).
    pub fn draws(&self) -> bool {
        self.temperature > 0.0
    }

    /// P2.1d: the request's penalizers are on (they need its slot's state).
    pub fn penalizes(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repetition_penalty != 1.0
    }

    /// P2.1d / P2.2: the logits change before the draw (penalties, logit bias
    /// or a grammar mask), so even a greedy row's token is the argmax of the
    /// edited logits.
    pub fn edits_logits(&self) -> bool {
        self.penalizes() || !self.logit_bias.is_empty() || self.grammar
    }

    /// D3: a grammar draw whose only logit edit is its mask (no penalties, logit bias
    /// or logprobs): with `verify_continue_grammar` its decode span carries a placeholder
    /// draft the workers always reject, and it takes part in the verify continuation.
    pub fn grammar_only(&self) -> bool {
        self.grammar && !self.penalizes() && self.logit_bias.is_empty() && self.top_logprobs.is_none()
    }
}

#[derive(Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RankBatch {
    pub tokens: Vec<i32>,
    pub sequences: Vec<SequenceSpan>,
    /// P2.1: per span, the device sampling of its sampled row (`None`: the
    /// argmax). Empty when no span of the batch samples with parameters, so a
    /// greedy plan keeps its wire form.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sampling: Vec<Option<SpanSampling>>,
}

impl RankBatch {
    /// P2.1: the device sampling of span `index`, if any.
    pub fn span_sampling(&self, index: usize) -> Option<&SpanSampling> {
        self.sampling.get(index).and_then(Option::as_ref)
    }

    /// P2.1: whether any span samples with parameters.
    pub fn has_sampling(&self) -> bool {
        self.sampling.iter().any(Option::is_some)
    }
}

#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StepPlan {
    pub id: StepId,
    pub phase: Phase,
    pub ranks: [RankBatch; DP_OWNERS],
    /// Concatenated EP token offsets. An idle rank repeats the preceding offset.
    pub global_token_offsets: [usize; DP_OWNERS + 1],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RankLocalMode {
    Prefill,
    Decode,
    Mixed,
}

/// Rank-local wire plan. Each active rank declares its own phase.
#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RankLocalStepPlan {
    pub id: StepId,
    pub mode: RankLocalMode,
    /// An idle owner has no local phase.
    pub rank_modes: [Option<Phase>; DP_OWNERS],
    pub ranks: [RankBatch; DP_OWNERS],
    pub global_token_offsets: [usize; DP_OWNERS + 1],
}

impl RankLocalStepPlan {
    /// Select the smallest physical bucket covering the largest true DP count.
    /// Each owner must be decode-only or idle, and offsets remain logical.
    pub(crate) fn decode_graph_bucket(&self, max_context: usize) -> Option<usize> {
        let mut offset = 0;
        let mut maximum = 0;
        if self.mode != RankLocalMode::Decode || self.global_token_offsets[0] != 0 {
            return None;
        }
        for (owner, batch) in self.ranks.iter().enumerate() {
            let count = batch.tokens.len();
            if count > MAX_PLANNER_SLOTS_PER_OWNER
                || batch.sequences.len() != count
                || self.rank_modes[owner] != (count != 0).then_some(Phase::Decode)
                || batch.sequences.iter().enumerate().any(|(row, span)| {
                    span.slot.owner != owner
                        || span.slot.index >= MAX_PLANNER_SLOTS_PER_OWNER
                        || span.tokens != (row..row + 1)
                        || !span.sample
                        || span.positions.start == 0
                        || span.positions.end > max_context
                        || span.positions.len() != 1
                })
                || batch.sequences.windows(2).any(|pair| pair[0].slot.index >= pair[1].slot.index)
            {
                return None;
            }
            offset += count;
            maximum = maximum.max(count);
            if self.global_token_offsets[owner + 1] != offset {
                return None;
            }
        }
        if maximum == 0 {
            return None;
        }
        DECODE_GRAPH_BUCKETS.into_iter()
            .find(|&bucket| bucket >= maximum)
    }

    pub(crate) fn padded_decode_b32(&self, max_context: usize) -> bool {
        self.decode_graph_bucket(max_context) == Some(32)
    }

    /// The fixed B32 bucket binds every graph row to its ordinal slot.
    pub(crate) fn full_decode_b32(&self, max_context: usize) -> bool {
        const ROWS: usize = MAX_PLANNER_SLOTS_PER_OWNER;
        self.mode == RankLocalMode::Decode
            && self.rank_modes == [Some(Phase::Decode); DP_OWNERS]
            && self.global_token_offsets == std::array::from_fn(|owner| owner * ROWS)
            && self.ranks.iter().enumerate().all(|(owner, batch)| {
                batch.tokens.len() == ROWS
                    && batch.sequences.len() == ROWS
                    && batch.sequences.iter().enumerate().all(|(row, span)| {
                        span.slot.owner == owner
                            && span.slot.index == row
                            && span.tokens == (row..row + 1)
                            && span.sample
                            && span.positions.start != 0
                            && span.positions.end <= max_context
                            && span.positions.len() == 1
                    })
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SequenceCompletion {
    pub request: RequestId,
    pub slot: SlotId,
    pub positions: Range<usize>,
    pub sampled_token: Option<i32>,
    /// R2 D (MTP): draft tokens a verify span accepted, in order, before
    /// `sampled_token`. The span commits `positions.start + accepted + 1`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub accepted: Vec<i32>,
    /// R2 D (MTP): the NextN draft for this request's next verify span.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<i32>,
    /// P2.1: for a span whose request asked for logprobs, one entry per
    /// committed token (`accepted`, then `sampled_token`); empty otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub logprobs: Vec<TokenLogprob>,
}

/// P2.1: one committed token's log probability (from the distribution it was
/// drawn from, as SGLang reports it) and the most likely tokens, most likely
/// first.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TokenLogprob {
    pub token: i32,
    pub logprob: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top: Vec<(i32, f32)>,
}

// The worker reports no NaN (log probabilities are clamped like SGLang's).
impl Eq for TokenLogprob {}

impl SequenceCompletion {
    /// End of the committed positions: a verify span keeps its bonus row and
    /// each accepted draft row; the other spans commit all their rows.
    pub fn committed_end(&self, span: &SequenceSpan, phase: Option<Phase>) -> usize {
        if span.verify(phase) {
            span.positions.start + self.accepted.len() + 1
        } else {
            span.positions.end
        }
    }
}

/// The worker provides one drained completion, including for an idle rank.
#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RankCompletion {
    pub step: StepId,
    pub owner: usize,
    pub sequences: Vec<SequenceCompletion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestEvent {
    pub request: RequestId,
    /// The request's slot; with `finish`, the slot its owner retires. None for a request that
    /// leaves before any step of it ran there (still waiting, or admitted but its first prefill
    /// chunk not run): no worker holds it.
    pub slot: Option<SlotId>,
    pub token: Option<i32>,
    pub finish: Option<Finish>,
    /// P2.3 (E2): only releases the slot of a request whose finish was
    /// published a step earlier (it finished in a step the workers continued
    /// past): retire the slot, publish nothing.
    pub release: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cancellation {
    Retired(RequestEvent),
    AfterStep,
}

struct Request {
    id: RequestId,
    prompt: Vec<i32>,
    max_output: usize,
    /// The furthest position the request may reach: its submitted prompt plus `max_output`
    /// (a retraction keeps it).
    limit: usize,
    /// Long geometry: the output tokens committed since its prompt was last set (a retraction
    /// appends them to the prompt and prefills it again); empty without a long region.
    outputs: Vec<i32>,
    /// Long geometry: the slot a retracted request held, which its admission takes again while
    /// it is vacant (the request's penalty state there is still its own).
    preferred_slot: Option<usize>,
    /// The request's stop ids and the output length before
    /// which they are ordinary tokens (`crate::pro_stop`).
    stops: crate::pro_stop::StopSet,
    min_output: usize,
    /// P2.1: device sampling; `None` takes the argmax path. A sampled request
    /// joins no device-resolved successor (decode future, verify continuation)
    /// and verifies drafts only with `sampled_drafts` and without a grammar (P2.1c).
    sampling: Option<SpanSampling>,
    position: usize,
    /// The position its prefill starts at: 0, or the cached prefix
    /// ([`ProScheduler::set_cached_prefix`]). A prefilling request still there has run no
    /// chunk yet ([`unstarted`]).
    prefill_start: usize,
    generated: usize,
    next_input: Option<i32>,
    /// R2 D (MTP): the NextN draft verified with `next_input` in the next decode.
    draft: Option<i32>,
    /// R3 9.36: the request's text for lookup drafts (prompt, then every
    /// committed output token), when lookup drafts are on. Built at its first
    /// committed token, not on submission: the index takes about 80 bytes of host
    /// memory per token of text, and a request still waiting for its prefill has
    /// no use for it (the drafts come from the same text either way).
    lookup: Option<crate::pro_lookup_draft::LookupHistory>,
    cancelled: bool,
    /// P2.3 (E2): finished (this way) in a step whose verify continuation the
    /// workers already run; the slot stays for that one continuation step,
    /// whose results for it are dropped, and is released when it completes.
    finishing: Option<Finish>,
    /// Prefix cache: submitted without its owner's prefix-cache match, which the
    /// serving layer runs when the pass that admits it is about to be planned
    /// ([`ProScheduler::pending_admissions`]); never admitted while set.
    match_pending: bool,
    /// Shortest prefill first with `match_pending`: the hit the owner's tree last reported for
    /// the waiting request ([`ProScheduler::set_waiting_prefixes`]), for the queue order only.
    waiting_hit: usize,
    /// Prefix cache: the request waited for a match ([`ProScheduler::defer_to_match`]); with
    /// [`ProScheduler::enable_rematch_after_retract`] a retraction has it matched again.
    deferred_match: bool,
    /// Its owner's prefilled prompt rows when it was submitted: the aging of shortest prefill
    /// first ([`ProScheduler::enable_shortest_prefill_aging`]) counts the rows prefilled since.
    prefilled_at_arrival: u64,
    /// [`ProScheduler::set_clock`]'s time when the request entered its queue (again, when it was
    /// retracted).
    queued_ns: u64,
}

#[derive(Default)]
struct Slot {
    generation: u64,
    request: Option<Request>,
}

struct Rank {
    waiting: VecDeque<Request>,
    slots: Vec<Slot>,
}

enum PreparedPlan {
    Legacy(Arc<StepPlan>),
    RankLocal(Arc<RankLocalStepPlan>),
}

impl PreparedPlan {
    fn phase(&self, owner: usize) -> Option<Phase> {
        match self {
            Self::Legacy(plan) => Some(plan.phase),
            Self::RankLocal(plan) => plan.rank_modes[owner],
        }
    }

    fn id(&self) -> StepId {
        match self {
            Self::Legacy(plan) => plan.id,
            Self::RankLocal(plan) => plan.id,
        }
    }

    fn ranks(&self) -> &[RankBatch; DP_OWNERS] {
        match self {
            Self::Legacy(plan) => &plan.ranks,
            Self::RankLocal(plan) => &plan.ranks,
        }
    }
}

struct InFlight {
    plan: PreparedPlan,
    dispatched: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrefillShape {
    General,
    Packed,
    Full8192,
    Full8192WithPacked,
}

/// P2.1: a completion carries one logprob per committed token, in commit
/// order with matching tokens, exactly when its request asked for logprobs.
fn logprobs_match(done: &SequenceCompletion, sampling: Option<&SpanSampling>) -> bool {
    let tokens: Vec<i32> = done.accepted.iter().copied().chain(done.sampled_token).collect();
    match sampling.and_then(|sampling| sampling.top_logprobs) {
        None => done.logprobs.is_empty(),
        Some(k) => done.logprobs.len() == tokens.len()
            && done.logprobs.iter().zip(&tokens).all(|(logprob, &token)| {
                logprob.token == token && logprob.top.len() == usize::from(k) && !logprob.logprob.is_nan()
            }),
    }
}

/// One coordinator owns this planner and shares only immutable plans with peers.
pub struct ProScheduler {
    config: Config,
    epoch: u64,
    request_ordinal: u64,
    step_ordinal: u64,
    prefill_shape: PrefillShape,
    ranks: [Rank; DP_OWNERS],
    pending: Option<InFlight>,
    /// R2 E-19: the dispatched successor planned before `pending` completed
    /// (`plan_prefill_future`); it becomes `pending` on that completion.
    future: Option<InFlight>,
    poisoned: bool,
    /// R2 D (MTP): decode spans verify `[next_input, draft]` when a draft exists.
    mtp: bool,
    /// P2.1c: sampled requests verify drafts too: the workers' verify graph
    /// replaces each sampled row's argmax by a draw.
    sampled_drafts: bool,
    /// P2.1c: requests with penalties verify drafts too (per-position
    /// penalties on the verify rows); a separate switch on top of `sampled_drafts`.
    penalty_drafts: bool,
    /// The last chunk of a variable-length prompt takes the smallest
    /// row bucket covering it ({8, 64, 128}) instead of splitting down: its span
    /// carries bucket rows of tokens (zero padded) but positions over the real
    /// rows only (`positions.len() < tokens.len()` marks the padding).
    tail_padding: bool,
    /// A file read before each plan
    /// that turns `tail_padding` off ("off") or pads with another token ("token=N");
    /// `None` (no `IG_PRO_PADDING_DIAG_TOGGLE`) leaves planning untouched.
    padding_diag: Option<PathBuf>,
    tail_padding_configured: bool,
    padding_token: i32,
    /// P2-f (`[scheduler] variable_span_buckets`, default off; needs V5's 1024
    /// variable rows): variable chunks also take 256 / 512 rows. A tail of 129..=512 rows
    /// pads to the smallest of 256 / 512 instead of 1024 (also beside other prefilling
    /// requests), a longer tail splits a 512-row chunk off instead of padding to 1024, and
    /// an unpadded chunk takes the largest of 1024 / 512 / 256 / 128 / 64 / 8 / 1 that fits.
    span_buckets: bool,
    span_buckets_configured: bool,
    span_buckets_diag: Option<PathBuf>,
    /// `[scheduler] variable_whole_spans` (default off; needs the 1024 variable rows and
    /// the workers' varlen prefill): a variable chunk takes the prompt's remaining rows up to
    /// the owner's budget, whatever their count, and pads nothing. The varlen block packs a
    /// rank's spans and pads once at its end, so the per-span row buckets (and the tail
    /// padding that keeps a chunk on them) only cost rows there. Admission keeps the
    /// 128-row share of a long prompt and counts a tail at its real rows.
    whole_spans: bool,
    /// D5a, `[scheduler] variable_unpadded_tails` (default off; needs the tail padding, the 1024
    /// variable rows and the workers' varlen prefill; not with `whole_spans`): the chunks
    /// end where the padded tails end, but a padded tail carries no padding rows. A prompt
    /// is cut at the same positions as with the padding (1024, then 512, then the tail), so
    /// a prefix hit on one of those positions computes its rows exactly as the cold prompt
    /// does; the varlen block pads once at its end, so the padding rows only cost there.
    unpadded_tails: bool,
    /// No mixed steps. A step either prefills (the owners with prefill
    /// work; the others sit idle) or decodes (every owner's decoding requests,
    /// skipping requests still in prefill); with both kinds of work they
    /// alternate. A mixed step runs eager with one row per decode request and
    /// cost about 1.2 s against 0.24 s for a prefill step and 35 ms for a graph
    /// decode step (measured 2026-11-22).
    no_mixed_steps: bool,
    /// The kind the last planned rank-local step took under `no_mixed_steps`.
    last_planned_prefill: bool,
    /// `[scheduler] defer_continued_chunks` (default off; under `no_mixed_steps`), the
    /// pass count of `defer_cap_passes`: when the only prefill work is continued chunks (the
    /// second and later chunks of prompts already started), a pass with decode work decodes
    /// instead of alternating with a prefill step. The chunks prefill with the next wave (a
    /// resident prompt that has not started: the prefill delayer admitted it), or once
    /// that many passes in a row decoded while they waited. The verify continuation runs past
    /// them ([`Self::continuation_defers_chunks`]). `None`: off.
    defer_cap: Option<usize>,
    /// Rank-local passes in a row that decoded while continued chunks waited.
    deferred_passes: usize,
    /// `[scheduler] full_wave_decode_every` (default 0: off; under `no_mixed_steps`): a wave of
    /// whole 8192-token prompts prefills back to back, but after this many prefill passes in a
    /// row a pass with decode work decodes once ([`Self::full_wave_yields`]). The requests of a
    /// wave then start decoding while the rest of it still prefills, and finish at different
    /// times, so the requests that replace them do not arrive as one burst. 0 keeps the wave
    /// back to back.
    full_wave_decode_every: usize,
    /// `[scheduler] full_wave_decode_passes` (default 1; with `full_wave_decode_every`): the
    /// decode passes a whole-prompt wave yields each time, while decode work waits. More
    /// than one spaces the groups of a wave apart by longer than the requests that replace a
    /// group take to reach the planner, so the groups stay apart.
    full_wave_decode_passes: usize,
    /// Rank-local passes in a row that prefilled under `no_mixed_steps`.
    prefill_run: usize,
    /// Decode passes still owed to the current yield of a whole-prompt wave.
    full_wave_gap_left: usize,
    /// An owner's prefill rows per step for variable-length prompts
    /// (128, or 1024: one 1024-row chunk, or chunks of at most 128 rows sharing
    /// the 1024 rows).
    variable_rows: usize,
    /// R2 D-3e: false while planning a mixed step (see `prepare_rank_local_step`).
    verify_drafts: bool,
    /// P2.3 (E2): the dispatched step whose verify continuation was granted
    /// (`verify_continuation` answered true for it).
    continuation_granted: Option<StepId>,
    /// R3 9.36: rows of a verify span, 2 or more. Above 2 the rows after the
    /// NextN draft are lookup drafts from the request's own text.
    verify_rows: usize,
    /// P2.3 (E2, `[scheduler] verify_continue_stop_ids`, default off): requests
    /// with stop ids (every chat request: EOS) take part in the verify
    /// continuation; off, they end it as before E2.
    continue_stop_ids: bool,
    continue_stop_ids_configured: bool,
    /// Plain sampled requests take part in the verify continuation.
    continue_sampled: bool,
    continue_sampled_configured: bool,
    sampled_diag: Option<PathBuf>,
    /// D3 (`[scheduler] verify_continue_grammar`, default off): grammar requests
    /// ([`SpanSampling::grammar_only`]) take two-row decode spans with a placeholder
    /// draft and take part in the verify continuation.
    continue_grammar: bool,
    /// H7 (`[scheduler] late_binding`, default off): at an admission step the oldest waiting
    /// requests over every owner fill the admitting owners' vacant slots, longest prompt
    /// first to the owner with the fewest unprefilled rows ([`ProScheduler::rebind`]).
    late_binding: bool,
    /// `[scheduler] shortest_prefill_first` (default off): waiting requests and residents'
    /// prefill in order of uncached work ([`Self::enable_shortest_prefill_first`]).
    shortest_prefill_first: bool,
    /// `[scheduler] prefill_chunk_sharing` ([`Self::enable_prefill_chunk_sharing`]).
    prefill_chunk_sharing: bool,
    /// `[scheduler] shortest_prefill_aging_factor` (0 by default: none): SGLang's aging of that
    /// order ([`Self::enable_shortest_prefill_aging`]).
    prefill_aging: Option<f64>,
    /// `[scheduler] shortest_prefill_aging_grace_tokens` (0 by default, as SGLang): the rows an
    /// owner prefills after a request arrives before its aging starts
    /// ([`Self::set_shortest_prefill_aging_grace`]).
    prefill_aging_grace: u64,
    /// Prompt rows each owner's steps have prefilled so far (SGLang's processed prefill tokens,
    /// the clock of the aging).
    prefilled: [u64; DP_OWNERS],
    /// The starvation lane of shortest prefill first ([`Self::enable_starvation_lane`]).
    lane: Option<StarvationLane>,
    lanes: [OwnerLane; DP_OWNERS],
    /// The caller's monotonic clock ([`Self::set_clock`]): when requests entered their queues,
    /// and the lane's waits.
    clock_ns: u64,
    /// The admissions of the last planned pass ([`Self::take_admissions`]).
    admissions: Vec<Admission>,
    /// The last planned pass's prompt rows, when it prefilled ([`Self::take_prefill_rows`]).
    prefill_rows: Option<PrefillRows>,
    /// Requests [`ProScheduler::rebind`] moved to another owner so far.
    late_bound: u64,
    /// Long geometry: book pages of each owner's long region; 0 admits no request past the
    /// short context ([`Self::enable_long_requests`]).
    long_region_pages: usize,
    /// The long prefix cache ([`Self::enable_rematch_after_retract`]): a retracted request that
    /// was matched is matched again before its new prefill.
    rematch_retracted: bool,
    /// Long geometry: the current `new_token_ratio` of admission's output estimate.
    new_token_ratio: f64,
    /// Long geometry: requests retracted so far ([`Self::retract_over_owners`]).
    retractions: u64,
    /// Requests cancelled after their admission to a slot and before their first prefill
    /// chunk ran (they retire no slot), so far.
    unstarted_cancellations: u64,
    /// Long geometry: residents whose first prefill chunk had not run, taken out of their slot
    /// for the long region and put back in their queue as before their admission, so far
    /// ([`Self::retract_over_owners`]).
    requeued_unstarted: u64,
    /// The long prefix cache: the events of retractions an owner's long region asked for
    /// ([`Self::retract_for_long_room`]), for the next pass to report.
    long_room_events: Vec<RequestEvent>,
    /// `[scheduler] long_prefill_interval` ([`Self::enable_long_prefill_interval`]): while decode
    /// work waits, a long request's prefill chunk goes in only after this many decode passes
    /// since the last one (with long blocks, `long_block_wait` of them); 0: no limit.
    long_prefill_interval: usize,
    /// Decode passes planned since the last pass that prefilled a long request's chunk.
    decode_since_long_prefill: usize,
    /// With long blocks, the decode passes the next long chunk waits after any long chunk under
    /// the long prefill limit ([`LONG_BLOCK_WAIT`] unless [`Self::enable_long_block_wait`] sets
    /// another count); 0 without long blocks.
    long_block_wait: usize,
    /// True while planning a pass whose long prefill chunks wait (read by `plan_rank`).
    long_prefill_held: bool,
    /// Long prefill blocks ([`Self::enable_long_prefill_rows`]): the rows an owner step that
    /// prefills a long request past the short context takes; 0: every step keeps
    /// `variable_rows`.
    long_rows: usize,
    /// A vacant slot with waiting requests no longer ends the continuation
    /// while the prefill delayer holds new prefill back.
    continue_held: bool,
    /// A request near its length limit verifies its draft while the context
    /// allows (the commit stops at the limit) and no longer ends the continuation.
    continue_near_max: bool,
    /// The configured 5c / 5d switches and the diagnostic toggle (`CONT_EXT_DIAG_ENV`)
    /// read before each continuation decision ("off" turns both off until the next).
    continue_ext_configured: (bool, bool),
    cont_ext_diag: Option<PathBuf>,
    /// P2.3 (E2 comparison, diagnostic recipes only): a file read before each
    /// continuation decision; "off" turns `continue_stop_ids` off for it.
    stop_ids_diag: Option<PathBuf>,
    /// A step carrying finishing
    /// requests (E2's extra step) still continues; their slots are vacated in the
    /// continuation the workers build (`continuation_vacate`).
    continue_finishing: bool,
    /// The (owner, slot) pairs the granted continuation vacates (empty otherwise).
    continuation_vacate: Vec<(usize, SlotId)>,
}

impl ProScheduler {
    pub fn new(config: Config, epoch: u64) -> Result<Self> {
        if epoch == 0
            || !(1..=MAX_PLANNER_SLOTS_PER_OWNER).contains(&config.slots_per_owner)
            || config.max_waiting_per_owner == 0
            || !(2..=i32::MAX as usize).contains(&config.max_context)
            || !(1..=config.max_context).contains(&config.prefill_tokens_per_owner)
            || config
                .prefill_tokens_per_owner
                .checked_mul(DP_OWNERS)
                .is_none()
        {
            return Err(ScheduleError::InvalidConfig);
        }
        Ok(Self {
            config,
            epoch,
            request_ordinal: 0,
            step_ordinal: 0,
            prefill_shape: PrefillShape::General,
            ranks: std::array::from_fn(|_| Rank {
                waiting: VecDeque::new(),
                slots: (0..config.slots_per_owner)
                    .map(|_| Slot::default())
                    .collect(),
            }),
            pending: None,
            future: None,
            poisoned: false,
            mtp: false,
            sampled_drafts: false,
            penalty_drafts: false,
            tail_padding: false,
            padding_diag: None,
            tail_padding_configured: false,
            span_buckets: false,
            span_buckets_configured: false,
            span_buckets_diag: None,
            whole_spans: false,
            unpadded_tails: false,
            padding_token: 0,
            no_mixed_steps: false,
            last_planned_prefill: false,
            defer_cap: None,
            deferred_passes: 0,
            full_wave_decode_every: 0,
            full_wave_decode_passes: 1,
            prefill_run: 0,
            full_wave_gap_left: 0,
            variable_rows: MAX_PACKED_BF16_PREFILL_ROWS,
            verify_drafts: true,
            continuation_granted: None,
            verify_rows: 2,
            continue_stop_ids: false,
            continue_stop_ids_configured: false,
            continue_sampled: false,
            continue_sampled_configured: false,
            sampled_diag: None,
            continue_grammar: false,
            late_binding: false,
            shortest_prefill_first: false,
            prefill_chunk_sharing: false,
            prefill_aging: None,
            prefill_aging_grace: 0,
            prefilled: [0; DP_OWNERS],
            lane: None,
            lanes: Default::default(),
            clock_ns: 0,
            admissions: Vec::new(),
            prefill_rows: None,
            late_bound: 0,
            long_region_pages: 0,
            rematch_retracted: false,
            new_token_ratio: NEW_TOKEN_RATIO_INIT,
            retractions: 0,
            unstarted_cancellations: 0,
            requeued_unstarted: 0,
            long_room_events: Vec::new(),
            long_prefill_interval: 0,
            decode_since_long_prefill: 0,
            long_block_wait: 0,
            long_prefill_held: false,
            long_rows: 0,
            continue_held: false,
            continue_near_max: false,
            continue_ext_configured: (false, false),
            cont_ext_diag: std::env::var_os(CONT_EXT_DIAG_ENV).map(PathBuf::from),
            stop_ids_diag: None,
            continue_finishing: false,
            continuation_vacate: Vec::new(),
        })
    }

    /// R3 9.36: verify spans of up to `rows` rows, `[bonus, NextN draft,
    /// lookup drafts ..]`. Needs MTP; set before any request. The consumer's
    /// verify graph must take that many rows per span.
    pub fn enable_lookup_drafts(&mut self, rows: usize) -> Result<()> {
        if self.request_ordinal != 0 || !self.mtp || !(2..=8).contains(&rows) {
            return Err(ScheduleError::InvalidConfig);
        }
        self.verify_rows = rows;
        Ok(())
    }

    pub fn verify_rows(&self) -> usize {
        self.verify_rows
    }

    /// R2 D (MTP, EAGLE 1-1-2): completions may carry NextN drafts; decode
    /// spans then verify two rows and commit one or two tokens. Set before
    /// any request. Decode futures stay off: positions depend on acceptance.
    pub fn enable_mtp(&mut self) -> Result<()> {
        if self.request_ordinal != 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.mtp = true;
        Ok(())
    }

    pub fn mtp_enabled(&self) -> bool {
        self.mtp
    }

    /// P2.1c: sampled requests without a grammar verify NextN drafts (the
    /// workers capture the verify graph in two parts with the sampling stage
    /// between them). Needs MTP.
    pub fn enable_sampled_drafts(&mut self) -> Result<()> {
        if !self.mtp {
            return Err(ScheduleError::InvalidConfig);
        }
        self.sampled_drafts = true;
        Ok(())
    }

    /// P2.1c: requests with penalties verify drafts too (on top of
    /// [`Self::enable_sampled_drafts`]); without it they commit one token per step.
    /// P2.3 (E2): requests with stop ids take part in the verify continuation
    /// (`[scheduler] verify_continue_stop_ids`). With `STOP_IDS_DIAG_ENV` set, a
    /// diagnostic recipe can turn it off per decision (see `stop_ids_diag`).
    pub fn enable_verify_continue_stop_ids(&mut self) -> Result<()> {
        self.enable_verify_continue_stop_ids_with_diag(std::env::var_os(STOP_IDS_DIAG_ENV).map(PathBuf::from))
    }

    pub fn enable_verify_continue_stop_ids_with_diag(&mut self, diag: Option<PathBuf>) -> Result<()> {
        self.continue_stop_ids = true;
        self.continue_stop_ids_configured = true;
        self.stop_ids_diag = diag;
        Ok(())
    }

    /// A sampled request without a
    /// grammar, penalties, logit bias or logprobs takes part in the verify continuation.
    /// Its draws are the verify graph's (P2.1c, `sampled_drafts`), each row's Philox
    /// stream a function of (seed, position) only, so a continued step draws what the
    /// planned step would. Needs MTP and `sampled_drafts`.
    pub fn enable_verify_continue_sampled(&mut self) -> Result<()> {
        self.enable_verify_continue_sampled_with_diag(std::env::var_os(SAMPLED_CONT_DIAG_ENV).map(PathBuf::from))
    }

    /// As [`Self::enable_verify_continue_sampled`]; `diag` (`SAMPLED_CONT_DIAG_ENV`, a
    /// diagnostic recipe's file) turns it off per decision when it reads "off".
    pub fn enable_verify_continue_sampled_with_diag(&mut self, diag: Option<PathBuf>) -> Result<()> {
        if !self.mtp || !self.sampled_drafts {
            return Err(ScheduleError::InvalidConfig);
        }
        self.continue_sampled = true;
        self.continue_sampled_configured = true;
        self.sampled_diag = diag;
        Ok(())
    }

    /// D3 (`[scheduler] verify_continue_grammar`): a grammar request whose mask is its
    /// only logit edit ([`SpanSampling::grammar_only`]) decodes on two-row spans
    /// `[bonus, placeholder]`. The workers always reject the placeholder (their
    /// completion carries no accepted draft and repeats the bonus as the next draft), so
    /// the request still commits one token a step; the span keeps the shape a verify
    /// continuation needs, so such a request no longer ends it. In a continued step the
    /// batcher sends the step's masks with its receipt (each computed after the producer's
    /// tokens reached the matcher) and the workers draw these rows after the replay.
    /// Needs MTP.
    pub fn enable_verify_continue_grammar(&mut self) -> Result<()> {
        if !self.mtp {
            return Err(ScheduleError::InvalidConfig);
        }
        self.continue_grammar = true;
        Ok(())
    }

    /// H7 (`[scheduler] late_binding`): bind waiting requests to owners at admission by
    /// prompt length (see [`Self::rebind`]). The owner a request was submitted to stays its
    /// label outside the planner (the batcher's and backend's counts); without the prefix
    /// cache nothing else depends on it, so the serving layer allows it only with the cache off.
    pub fn enable_late_binding(&mut self) {
        self.late_binding = true;
    }

    /// `[scheduler] shortest_prefill_first`, SGLang's shortest-prefill-first policy: each
    /// owner's waiting queue is kept in order of uncached work (the prompt rows past the
    /// matched prefix, at least 1; then arrival), and a prefill pass plans its residents'
    /// chunks in order of the rows they still have to prefill, except that the oldest started
    /// prefill keeps one chunk of the pass ([`keep_started_chunk`]; with
    /// [`Self::enable_prefill_chunk_sharing`] up to 128 rows and what the shorter prompts leave,
    /// [`started_chunk_reserve`]), as SGLang caps its chunked request at the budget the shorter
    /// waiting requests leave. Needs the prefix cache in SGLang, so late binding
    /// (off with the prefix cache) is refused with it. Set before any request.
    pub fn enable_shortest_prefill_first(&mut self) -> Result<()> {
        if self.request_ordinal != 0 || self.late_binding {
            return Err(ScheduleError::InvalidConfig);
        }
        self.shortest_prefill_first = true;
        Ok(())
    }

    /// `[scheduler] prefill_chunk_sharing`, two rules for prompts that arrive beside a long prefill.
    /// Under shortest prefill first, shorter prompts that do not fit a prefill pass whole take
    /// chunks of it, and the started prompt keeps up to 128 rows and what they leave; without it
    /// they wait until the started one ends. With the prefix cache, a release of the prefill
    /// delayer that no waiting request could use yet is kept until one can; without it, it is
    /// spent. Short prompts get their first token sooner, prompts with much uncached work later.
    /// Set before any request.
    pub fn enable_prefill_chunk_sharing(&mut self) -> Result<()> {
        if self.request_ordinal != 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.prefill_chunk_sharing = true;
        Ok(())
    }

    /// `[scheduler] shortest_prefill_aging_factor`, SGLang's `--shortest-prefill-aging-factor`:
    /// each prompt row an owner prefills while a request waits for its prefill lowers that
    /// request's place in shortest prefill first's order by `factor` rows ([`aged_order`]), so
    /// shorter prompts pass it over for at most about its uncached rows divided by `factor`, in
    /// rows its owner prefills; without it, a steady supply of shorter prompts holds it back
    /// for good. Needs shortest prefill first; a finite factor above 0. Set before any request.
    pub fn enable_shortest_prefill_aging(&mut self, factor: f64) -> Result<()> {
        if self.request_ordinal != 0 || !self.shortest_prefill_first || !factor.is_finite() || factor <= 0.0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.prefill_aging = Some(factor);
        Ok(())
    }

    /// `[scheduler] shortest_prefill_aging_grace_tokens`: with aging
    /// ([`Self::enable_shortest_prefill_aging`]), the prompt rows an owner prefills after a
    /// request arrives before its aging starts (0, the default: at once, as SGLang). Within the
    /// grace the order is shortest prefill first's own, so only a request that has waited longer
    /// than that moves ahead of shorter ones. Set before any request.
    pub fn set_shortest_prefill_aging_grace(&mut self, rows: u64) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_aging.is_none() {
            return Err(ScheduleError::InvalidConfig);
        }
        self.prefill_aging_grace = rows;
        Ok(())
    }

    /// Shortest prefill first: `owner`'s waiting queue in order of [`prefill_work`], aged with
    /// [`Self::enable_shortest_prefill_aging`], behind the request the starvation lane promoted.
    fn order_waiting(&mut self, owner: usize) {
        if !self.shortest_prefill_first {
            return;
        }
        let promoted = self.lanes[owner].promoted;
        let (prefilled, grace) = (self.prefilled[owner], self.prefill_aging_grace);
        let queue = self.ranks[owner].waiting.make_contiguous();
        match self.prefill_aging {
            None => queue.sort_by_key(|request| (promoted != Some(request.id), prefill_work(request))),
            Some(factor) => queue.sort_by(|a, b| {
                (promoted != Some(a.id)).cmp(&(promoted != Some(b.id)))
                    .then_with(|| aged_order(a, b, prefilled, factor, grace))
            }),
        }
    }

    /// `[scheduler] starvation_lane_wait_s`, `starvation_lane_share`: see
    /// [`crate::pro_starvation_lane`]. Needs shortest prefill first and
    /// [`Self::enable_prefill_chunk_sharing`]; the caller reports the time ([`Self::set_clock`]).
    /// Set before any request.
    pub fn enable_starvation_lane(&mut self, lane: StarvationLane) -> Result<()> {
        if self.request_ordinal != 0 || !self.shortest_prefill_first || !self.prefill_chunk_sharing {
            return Err(ScheduleError::InvalidConfig);
        }
        self.lane = Some(lane);
        Ok(())
    }

    /// The caller's monotonic clock: requests submitted after this enter their queues at it.
    pub fn set_clock(&mut self, now_ns: u64) {
        self.clock_ns = self.clock_ns.max(now_ns);
    }

    /// The starvation lane, before a pass that may admit: each owner keeps its promoted request
    /// while that waits and fits or still has prompt rows, else promotes its longest waiter past
    /// the lane's wait that fits.
    pub fn promote_waiting(&mut self) {
        let Some(lane) = self.lane else { return };
        for owner in 0..DP_OWNERS {
            let rank = &self.ranks[owner];
            let before = self.lanes[owner].promoted;
            let kept = before.filter(|id| match rank.waiting.iter().find(|request| request.id == *id) {
                Some(request) => self.fits_now(owner, request),
                None => rank.slots.iter().filter_map(|slot| slot.request.as_ref())
                    .any(|request| request.id == *id && needs_prefill(request)),
            });
            let promoted = kept.or_else(|| rank.waiting.iter()
                .filter(|request| self.lanes[owner].rows_ahead() > 0
                    && self.clock_ns.saturating_sub(request.queued_ns) >= lane.wait_ns()
                    && self.fits_now(owner, request))
                .min_by_key(|request| (request.queued_ns, request.id.ordinal))
                .map(|request| request.id));
            self.lanes[owner].promoted = promoted;
            if promoted != before {
                self.order_waiting(owner);
            }
        }
    }

    /// Whether `owner` could admit `request`, one of its waiting requests, now if it were the
    /// queue's front: a slot is vacant, and the long region holds its pages and output estimate
    /// beside the residents'. A whole 8192-token prompt also needs residents without prompt rows.
    fn fits_now(&self, owner: usize, request: &Request) -> bool {
        let slots = &self.ranks[owner].slots;
        let residents = || slots.iter().filter_map(|slot| slot.request.as_ref());
        slots.iter().any(|slot| slot.request.is_none())
            && residents().chain([request]).map(|request| self.long_need(request)).sum::<usize>() <= self.long_region_pages
            && !(request.prompt.len() == FULL_PREFILL_PROMPT && residents().any(needs_prefill))
    }

    /// The long pages admission counts for `request`: its prompt's reach and its output estimate.
    fn long_need(&self, request: &Request) -> usize {
        self.long_held(request) + self.long_growth_estimate(request)
    }

    /// The promoted request of `owner` that shares its prefill passes' rows with other prompts.
    fn lane_request(&self, owner: usize) -> Option<RequestId> {
        self.lanes[owner].promoted.filter(|id| {
            let rank = &self.ranks[owner];
            rank.waiting.iter().chain(rank.slots.iter().filter_map(|slot| slot.request.as_ref()))
                .any(|request| request.id == *id && request.prompt.len() != FULL_PREFILL_PROMPT)
        })
    }

    /// The requests the last planned pass admitted (step traces).
    pub fn take_admissions(&mut self) -> Vec<Admission> {
        std::mem::take(&mut self.admissions)
    }

    /// The last planned pass's prompt rows by owner, when it prefilled (step traces).
    pub fn take_prefill_rows(&mut self) -> Option<PrefillRows> {
        self.prefill_rows.take()
    }

    /// The planned pass's prompt rows by owner, and the starvation lane's balances after it.
    fn count_prefill_rows(&mut self, plan: &RankLocalStepPlan) {
        let mut counted = PrefillRows::default();
        for (owner, batch) in plan.ranks.iter().enumerate() {
            if plan.rank_modes[owner] != Some(Phase::Prefill) {
                continue;
            }
            let rows = |of: Option<RequestId>| batch.sequences.iter()
                .filter(|span| of.is_none_or(|id| span.request == id))
                .map(|span| span.positions.len()).sum::<usize>();
            counted.prefill_rows[owner] = rows(None);
            if let Some(lane) = self.lane {
                let promoted = self.lanes[owner].promoted.map_or(0, |id| rows(Some(id)));
                counted.lane_rows[owner] = self.lanes[owner].account(lane, rows(None), promoted, self.variable_rows);
            }
        }
        self.prefill_rows = counted.prefill_rows.iter().any(|&rows| rows > 0).then_some(counted);
    }

    /// Requests moved to another owner at admission so far (H7).
    pub fn late_bound(&self) -> u64 {
        self.late_bound
    }

    /// Long geometry (`crate::pro_geometry`): accept requests whose prompt plus `max_tokens`
    /// pass the short context, up to the long context. Each owner's workers have a long region
    /// of `pages` book pages, which a request's page book draws on past its first 37 pages as
    /// its positions reach them. Admission looks at the prompt: a request waits at the front of
    /// its queue while the owner's region cannot hold the long pages its prompt reaches beside
    /// the residents' (plus SGLang's estimate of what each still decodes); its output then
    /// grows its pages, and an owner whose residents could outgrow the region retracts some of
    /// them ([`Self::retract_over_owners`]). A request that could not run alone in the region
    /// is refused at submit. Requests that stay within the short context are planned exactly
    /// as without it. Needs the short geometry (32 slots, the short context).
    pub fn enable_long_requests(&mut self, pages: usize) -> Result<()> {
        if self.config.slots_per_owner != crate::pro_geometry::SHORT_SLOTS
            || self.config.max_context != crate::pro_geometry::SHORT_MAX_CONTEXT
        {
            return Err(ScheduleError::InvalidConfig);
        }
        self.long_region_pages = pages;
        Ok(())
    }

    /// The long prefix cache (`[scheduler] long_prefix_cache`): a request retracted for the long
    /// region ([`Self::retract_over_owners`]) that waited for a prefix-cache match on submit
    /// ([`Self::defer_to_match`]) waits for one again at the front of its queue, so its new
    /// prefill starts at the hit its owner's tree has for it (the workers' trees keep long
    /// pages then); [`Self::set_cached_prefix`] takes the hit although the request has output.
    /// Without it a retracted request prefills its prompt and output from position 0.
    pub fn enable_rematch_after_retract(&mut self) {
        self.rematch_retracted = true;
    }

    /// Long prefill limit (`[scheduler] long_prefill_interval`): while any owner has decode
    /// work, a pass prefills a long request's chunk only after `passes` decode passes since the
    /// last such pass; the other prefill work and the decode passes in between are planned as
    /// without it, and with no decode work the long chunks go back to back. The decode passes in
    /// between may run as verify continuations (`prefill_takes_next_pass`); the pass whose chunk
    /// is due is planned. Needs `no_mixed_steps`; 0 turns it off.
    pub fn enable_long_prefill_interval(&mut self, passes: usize) -> Result<()> {
        if !self.no_mixed_steps {
            return Err(ScheduleError::InvalidConfig);
        }
        self.long_prefill_interval = passes;
        Ok(())
    }

    /// Long prefill blocks (`IG_PRO_LONG_PREFILL_8192`, on unless `0`): an owner step that
    /// prefills a long request's chunk ending past the short context takes up to `rows` (8192)
    /// rows instead of `variable_rows`. That chunk is the oldest such long request's next
    /// `min(remaining, rows)` rows; the step's other spans (short requests, other long requests,
    /// in arrival order around it) share what is left, at most the 2048 they would take without
    /// it. A chunk that would end within the short context keeps the 2048 rows, so every short
    /// geometry step (and the official M8192 prompt) is planned exactly as before, and the
    /// workers' long instance alone sees the larger blocks. With the long prefill limit the next
    /// long chunk then waits [`LONG_BLOCK_WAIT`] decode passes after any long chunk (2048-row
    /// chunks included), whatever `long_prefill_interval`'s count.
    /// Needs the 2048 variable rows of whole spans and a long region; set before any request.
    pub fn enable_long_prefill_rows(&mut self, rows: usize) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192WithPacked
            || self.variable_rows != BIG_VARLEN_PREFILL_ROWS || !self.whole_spans
            || self.long_region_pages == 0 || rows != LONG_VARLEN_PREFILL_ROWS
        {
            return Err(ScheduleError::InvalidConfig);
        }
        self.long_rows = rows;
        self.long_block_wait = LONG_BLOCK_WAIT;
        Ok(())
    }

    /// The rows of a long prefill block ([`Self::enable_long_prefill_rows`]); 0 when off.
    pub fn long_prefill_rows(&self) -> usize {
        self.long_rows
    }

    /// `[scheduler] long_block_wait`: with long blocks under the long prefill limit, the next long
    /// chunk waits exactly `passes` decode passes after any long chunk (at least 1) instead of
    /// [`LONG_BLOCK_WAIT`]. Set after [`Self::enable_long_prefill_rows`], before any request.
    pub fn enable_long_block_wait(&mut self, passes: usize) -> Result<()> {
        if passes == 0 || self.long_rows == 0 || self.request_ordinal != 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.long_block_wait = passes;
        Ok(())
    }

    /// Decode passes the next long chunk waits under the long prefill limit: with long blocks,
    /// the long block wait after any long chunk; without them, the configured count after every
    /// chunk, as before.
    fn long_prefill_wait(&self) -> usize {
        if self.long_rows == 0 {
            return self.long_prefill_interval;
        }
        self.long_block_wait
    }

    /// With long blocks, the long request on `owner` whose chunk this pass takes as the step's
    /// long block, and that chunk's rows: the oldest ready long request (by arrival) whose next
    /// `min(remaining, long_rows)` rows end past the short context. `None` without long blocks,
    /// outside a varlen pass, or when no chunk would end past it (those keep 2048 rows).
    fn long_block(&self, active: &[(SlotId, &Request)], ready: impl Fn(&Request) -> bool) -> Option<(RequestId, usize)> {
        if self.long_rows == 0 {
            return None;
        }
        active.iter()
            .filter(|(_, req)| long_prompt(req) && ready(req) && req.position < req.prompt.len())
            .map(|(_, req)| (req.id, (req.prompt.len() - req.position).min(self.long_rows), req.position))
            .find(|&(_, rows, position)| position + rows > crate::pro_geometry::SHORT_MAX_CONTEXT)
            .map(|(id, rows, _)| (id, rows))
    }

    /// The furthest position `req` may reach: with a long region the long context (its pages
    /// grow into the region), else the configured context.
    fn context_limit(&self, _req: &Request) -> usize {
        if self.long_region_pages > 0 { crate::pro_geometry::LONG_MAX_CONTEXT } else { self.config.max_context }
    }

    /// Long geometry: the positions `request` may reach with `extra` more output rows: from its
    /// prompt (admitted or waiting) or its committed position, the in-flight margin and `extra`
    /// further, never past its own limit plus the verify rows.
    fn long_reach(request: &Request, extra: usize) -> usize {
        request.prompt.len().max(request.position)
            .saturating_add(crate::pro_geometry::LONG_LEDGER_MARGIN)
            .saturating_add(extra)
            .min(request.limit.saturating_add(MTP_VERIFY_LANES))
    }

    /// Long geometry: the long-region pages `request` may hold on its owner's workers (0 without
    /// a long region). Their page books grow with the planned spans' ends and give long pages
    /// back only at retirement, and no step runs more than the in-flight margin past the
    /// commits, so this bound never falls below what they hold.
    fn long_held(&self, request: &Request) -> usize {
        if self.long_region_pages == 0 {
            return 0;
        }
        crate::pro_geometry::long_pages_at(Self::long_reach(request, 0))
    }

    /// Long geometry: admission's estimate of the long pages `request` still adds as it decodes
    /// (SGLang's `min(remaining max_tokens, 4096) * new_token_ratio` output rows).
    fn long_growth_estimate(&self, request: &Request) -> usize {
        if self.long_region_pages == 0 {
            return 0;
        }
        let remaining = request.max_output.saturating_sub(request.generated).min(NEW_TOKEN_CLIP);
        let extra = (remaining as f64 * self.new_token_ratio).ceil() as usize;
        crate::pro_geometry::long_pages_at(Self::long_reach(request, extra))
            - crate::pro_geometry::long_pages_at(Self::long_reach(request, 0))
    }

    /// Long geometry: the long pages `owner`'s residents may hold.
    fn long_used(&self, owner: usize) -> usize {
        self.ranks[owner].slots.iter()
            .filter_map(|slot| slot.request.as_ref())
            .map(|request| self.long_held(request))
            .sum()
    }

    /// Long geometry: whether some owner's residents may hold more long pages than its region
    /// has. No step then runs ahead of the commits (no continuation, decode or prefill future)
    /// until a completion retracts some of them ([`Self::retract_over_owners`]).
    fn long_over(&self) -> bool {
        self.long_region_pages > 0 && (0..DP_OWNERS).any(|owner| self.long_used(owner) > self.long_region_pages)
    }

    /// Long geometry: requests retracted so far.
    pub fn retractions(&self) -> u64 {
        self.retractions
    }

    /// Requests cancelled after their admission to a slot and before their first prefill
    /// chunk ran, so far: their cancellations name no slot.
    pub fn unstarted_cancellations(&self) -> u64 {
        self.unstarted_cancellations
    }

    /// Long geometry: residents taken out of their slot for the long region before their first
    /// prefill chunk ran and put back in their queue (no retirement, no recomputation), so far.
    pub fn requeued_unstarted(&self) -> u64 {
        self.requeued_unstarted
    }

    /// Long geometry: per owner, the long-region pages its residents may hold (the planner's
    /// bound; 0 without a long region).
    pub fn long_used_pages(&self) -> [usize; DP_OWNERS] {
        std::array::from_fn(|owner| self.long_used(owner))
    }

    /// Long geometry (SGLang `retract_decode`): on each owner whose residents may hold more long
    /// pages than its region has, retract residents until they fit, the cheapest to prefill
    /// again first (fewest positions, the newest on a tie; requests with penalties last, whose
    /// counts stay with their slot), never the owner's last long-page holder (a request runs
    /// alone in the region). A retracted request leaves its slot (an event that retires the
    /// slot on the workers and publishes nothing) and returns to the front of its owner's
    /// queue with its committed output appended to its prompt: its next prefill samples its
    /// next output token. A victim admitted whose first prefill chunk has not run holds no slot
    /// on the workers (none of them ran a step of it at this slot generation; a retirement
    /// naming it would be refused there), only its prefix match: its event names no slot and
    /// releases the match, and it goes back to its queue unmatched ([`Self::retract_slot`]).
    /// Only while no step is in flight; a completion with a continuation granted or a future
    /// dispatched leaves it to the next completion, which [`Self::long_over`] keeps free of both.
    fn retract_over_owners(&mut self) -> Vec<RequestEvent> {
        let mut events = Vec::new();
        if self.long_region_pages == 0 || self.pending.is_some() || self.future.is_some() {
            return events;
        }
        let mut requeued = 0;
        for owner in 0..DP_OWNERS {
            let mut retracted = Vec::new();
            while self.long_used(owner) > self.long_region_pages {
                let Some(index) = self.long_victim(owner).filter(|_| self.long_holders(owner) > 1) else { break };
                let (request, event) = self.retract_slot(owner, index);
                match event {
                    Some(event) if event.slot.is_some() => events.push(event),
                    Some(event) => {
                        requeued += 1;
                        events.push(event);
                    }
                    None => {}
                }
                retracted.push(request);
            }
            // Back at the queue's front in arrival order.
            retracted.sort_by_key(|request| std::cmp::Reverse(request.id.ordinal));
            for request in retracted {
                self.ranks[owner].waiting.push_front(request);
            }
            self.order_waiting(owner);
        }
        self.note_retractions(&events, requeued);
        events
    }

    /// Long geometry: the requests on `owner` that may hold long-region pages.
    fn long_holders(&self, owner: usize) -> usize {
        self.ranks[owner].slots.iter()
            .filter_map(|slot| slot.request.as_ref())
            .filter(|request| self.long_held(request) > 0)
            .count()
    }

    /// Long geometry: the slot of the long-page holder on `owner` a retraction takes first, the
    /// cheapest to prefill again (fewest positions, the newest on a tie; requests with
    /// penalties last, whose counts stay with their slot); none cancelled or finishing.
    fn long_victim(&self, owner: usize) -> Option<usize> {
        self.ranks[owner].slots.iter().enumerate()
            .filter_map(|(index, slot)| slot.request.as_ref().map(|request| (index, request)))
            .filter(|(_, request)| self.long_held(request) > 0 && !request.cancelled && request.finishing.is_none())
            .min_by_key(|(_, request)| (
                request.sampling.as_ref().is_some_and(|sampling| sampling.penalizes()),
                request.prompt.len().max(request.position),
                std::cmp::Reverse(request.id.ordinal),
            ))
            .map(|(index, _)| index)
    }

    /// Long geometry: take the resident of `owner`'s slot `index` out for a retraction, as it
    /// goes back to its queue (the caller puts it there) and the event that frees what it holds
    /// on the workers. One that ran a step retires its slot (and is prefilled again from 0 with
    /// its output appended, [`Self::reset_for_retract`]). One whose first prefill chunk has not
    /// run holds no slot there, only its prefix match (lock and pin): the event names no slot
    /// and releases that match (SGLang's `release_req` frees what the request holds either way),
    /// and the request goes back to its queue unmatched ([`Self::reset_unstarted`]).
    fn retract_slot(&mut self, owner: usize, index: usize) -> (Request, Option<RequestEvent>) {
        let rematch = self.rematch_retracted;
        let slot = &mut self.ranks[owner].slots[index];
        let request = slot.request.take().expect("the victim is resident");
        if unstarted(&request) {
            let event = RequestEvent {
                request: request.id, slot: None, token: None, finish: Some(Finish::Cancelled), release: true,
            };
            return (Self::reset_unstarted(request, rematch), Some(event));
        }
        let key = slot.key(owner, index);
        let event = RequestEvent {
            request: request.id, slot: Some(key), token: None, finish: Some(Finish::Cancelled), release: true,
        };
        let mut request = Self::reset_for_retract(request, index, rematch);
        request.queued_ns = self.clock_ns;
        (request, Some(event))
    }

    /// Long geometry: count retractions (`events` that name a slot) and requeued unstarted
    /// residents, and recompute `new_token_ratio` from the residents left (SGLang's
    /// `retract_decode`).
    fn note_retractions(&mut self, events: &[RequestEvent], requeued: usize) {
        let retracted = events.iter().filter(|event| event.slot.is_some()).count();
        self.requeued_unstarted += requeued as u64;
        if retracted > 0 || requeued > 0 {
            self.retractions += retracted as u64;
            let (decoded, max_new, count) = self.ranks.iter().flat_map(|rank| &rank.slots)
                .filter_map(|slot| slot.request.as_ref())
                .fold((0usize, 0usize, 0usize), |(decoded, max_new, count), request| {
                    (decoded + request.generated, max_new + request.max_output, count + 1)
                });
            self.new_token_ratio = ((decoded + RETRACT_DECODE_STEPS * count) as f64 / (max_new + 1) as f64).min(1.0);
        }
    }

    /// The long prefix cache's last line of defence (SGLang's `retract_decode` when
    /// `check_decode_mem` fails, then `FINISH_ABORT` of the last request): the workers of
    /// `owners` found their long region short of what their residents' next steps take, even
    /// after their trees' eviction. `refused`: the dispatched step one of them refused before it
    /// launched anywhere (every owner discarded it); it is dropped as if never planned, its
    /// requests staying in their slots where they were. Then on each of `owners` one long-page
    /// holder is retracted ([`Self::retract_slot`]; its event comes with the next pass); an
    /// owner with a single holder left names it under `aborts` instead, for the serving layer
    /// to end (as a cancellation). Nothing while another step is in flight.
    pub fn retract_for_long_room(&mut self, refused: Option<StepId>, owners: &[usize]) -> Result<LongRoomRetraction> {
        self.retract_for_room(refused, owners, &[])
    }

    /// [`Self::retract_for_long_room`] for `owners`, and the prefix cache's last line of defence
    /// for the short region and the SWA pool on `short_owners`: their free lists lacked the
    /// refused step's pages even after their trees' eviction (tree pages a host write-through in
    /// flight keeps locked, which the budget does not count). On each of those one resident is
    /// retracted, the cheapest to prefill again ([`Self::room_victim`]); none is ended, since a
    /// request alone always fits once the tree gives its pages back. An owner in both lists
    /// gets one retraction.
    pub fn retract_for_room(
        &mut self, refused: Option<StepId>, owners: &[usize], short_owners: &[usize],
    ) -> Result<LongRoomRetraction> {
        self.check_healthy()?;
        let mut outcome = LongRoomRetraction::default();
        let owners = if self.long_region_pages == 0 { &[][..] } else { owners };
        if owners.is_empty() && short_owners.is_empty() {
            return Ok(outcome);
        }
        if let Some(step) = refused {
            if self.future.is_some() || self.pending.as_ref().is_none_or(|pending| pending.plan.id() != step) {
                return Err(ScheduleError::WrongStep);
            }
            self.pending = None;
            let cancelled = self.retire_cancelled();
            self.long_room_events.extend(cancelled);
        } else if self.pending.is_some() || self.future.is_some() {
            return Ok(outcome);
        }
        let mut events = Vec::new();
        let mut requeued = 0;
        let mut seen = [false; DP_OWNERS];
        for &owner in owners {
            if owner >= DP_OWNERS || std::mem::replace(&mut seen[owner], true) {
                continue;
            }
            let Some(index) = self.long_victim(owner) else { continue };
            if self.long_holders(owner) == 1 {
                let request = self.ranks[owner].slots[index].request.as_ref().expect("the holder is resident");
                outcome.aborts.push(request.id);
                continue;
            }
            let (request, event) = self.retract_slot(owner, index);
            outcome.retracted.push(request.id);
            if let Some(event) = event {
                requeued += usize::from(event.slot.is_none());
                events.push(event);
            }
            self.ranks[owner].waiting.push_front(request);
            self.order_waiting(owner);
        }
        for &owner in short_owners {
            if owner >= DP_OWNERS || std::mem::replace(&mut seen[owner], true) {
                continue;
            }
            let Some(index) = self.room_victim(owner) else { continue };
            let (request, event) = self.retract_slot(owner, index);
            outcome.retracted.push(request.id);
            if let Some(event) = event {
                requeued += usize::from(event.slot.is_none());
                events.push(event);
            }
            self.ranks[owner].waiting.push_front(request);
        }
        self.note_retractions(&events, requeued);
        self.long_room_events.extend(events);
        Ok(outcome)
    }

    /// The slot of the resident on `owner` a short-region retraction takes, the cheapest to
    /// prefill again (as [`Self::long_victim`], over every resident).
    fn room_victim(&self, owner: usize) -> Option<usize> {
        self.ranks[owner].slots.iter().enumerate()
            .filter_map(|(index, slot)| slot.request.as_ref().map(|request| (index, request)))
            .filter(|(_, request)| !request.cancelled && request.finishing.is_none())
            .min_by_key(|(_, request)| (
                request.sampling.as_ref().is_some_and(|sampling| sampling.penalizes()),
                request.prompt.len().max(request.position),
                std::cmp::Reverse(request.id.ordinal),
            ))
            .map(|(index, _)| index)
    }

    /// The events of [`Self::retract_for_long_room`] not reported yet.
    pub fn take_long_room_events(&mut self) -> Vec<RequestEvent> {
        std::mem::take(&mut self.long_room_events)
    }

    /// A retracted request as it returns to its queue: its committed output appended to its
    /// prompt, its prefill from position 0, no input or draft pending; its length limit, output
    /// count, stops, sampling and id stay. `slot` is the slot it left. With `rematch` a request
    /// that waited for a prefix-cache match on submit waits for one again.
    fn reset_for_retract(mut request: Request, slot: usize, rematch: bool) -> Request {
        let outputs = std::mem::take(&mut request.outputs);
        request.prompt.extend(outputs);
        request.position = 0;
        request.prefill_start = 0;
        request.next_input = None;
        request.draft = None;
        request.match_pending = rematch && request.deferred_match;
        request.waiting_hit = 0;
        request.preferred_slot = Some(slot);
        request
    }

    /// An unstarted resident retracted (its first prefill chunk never ran) as it returns to its
    /// queue: its prefix match released, so it starts from 0, or with `rematch` waits for a
    /// match again when it waited for one on submit.
    fn reset_unstarted(mut request: Request, rematch: bool) -> Request {
        request.position = 0;
        request.prefill_start = 0;
        request.match_pending = rematch && request.deferred_match;
        request.waiting_hit = 0;
        request
    }


    /// Whether `rebind` may move a waiting request: not a whole 8192-token prompt (its own
    /// admission rule) and not one starting at a cached prefix (its pages are its owner's).
    fn rebindable(request: &Request) -> bool {
        // A long prompt stays with the owner it was submitted to (the long region its admission
        // waits for); so does a retracted request (its penalty counts stay with its slot).
        request.position == 0 && request.prompt.len() != FULL_PREFILL_PROMPT && !long_prompt(request)
            && request.preferred_slot.is_none()
    }

    /// H7: before an admission step's limits, the oldest rebindable waiting requests over
    /// every owner (as many as the admitting owners have vacant slots, in arrival order) are
    /// taken from their queues and placed longest prompt first on the admitting owner with a
    /// vacant slot left and the fewest unprefilled prompt rows (its own owner on a tie), at the
    /// front of that owner's queue in arrival order. The set admitted is the global FIFO's
    /// head; only its placement changes, so the prefill steps of the cycle are bounded by the
    /// busiest owner's rows instead of where the long prompts happened to arrive. An owner
    /// whose queue front a whole 8192-token prompt holds is not a target.
    fn rebind(&mut self, allow_new_prefill: [bool; DP_OWNERS]) {
        if !self.late_binding || self.shortest_prefill_first {
            return;
        }
        let mut vacant = [0usize; DP_OWNERS];
        let mut rows = [0usize; DP_OWNERS];
        for (owner, rank) in self.ranks.iter().enumerate() {
            rows[owner] = rank.slots.iter()
                .filter_map(|slot| slot.request.as_ref())
                .map(|request| request.prompt.len().saturating_sub(request.position))
                .sum();
            if allow_new_prefill[owner] && rank.waiting.front().is_none_or(Self::rebindable) {
                vacant[owner] = rank.slots.iter().filter(|slot| slot.request.is_none()).count();
            }
        }
        let room: usize = vacant.iter().sum();
        if room == 0 {
            return;
        }
        let mut oldest: Vec<(u64, usize, usize)> = self.ranks.iter().enumerate()
            .flat_map(|(owner, rank)| rank.waiting.iter().enumerate()
                .filter(|(_, request)| Self::rebindable(request))
                .map(move |(index, request)| (request.id.ordinal, owner, index)))
            .collect();
        oldest.sort_unstable();
        oldest.truncate(room);
        if oldest.is_empty() {
            return;
        }
        let mut taken: Vec<(usize, Request)> = Vec::with_capacity(oldest.len());
        let mut by_queue = oldest.iter().map(|&(_, owner, index)| (owner, index)).collect::<Vec<_>>();
        by_queue.sort_unstable_by(|a, b| b.cmp(a));
        for (owner, index) in by_queue {
            let request = self.ranks[owner].waiting.remove(index).expect("indexed waiting request");
            taken.push((owner, request));
        }
        taken.sort_unstable_by(|(_, a), (_, b)| b.prompt.len().cmp(&a.prompt.len()).then(a.id.ordinal.cmp(&b.id.ordinal)));
        let mut placed: [Vec<Request>; DP_OWNERS] = std::array::from_fn(|_| Vec::new());
        for (from, request) in taken {
            let to = (0..DP_OWNERS)
                .filter(|&owner| vacant[owner] > 0)
                .min_by_key(|&owner| (rows[owner], owner != from, owner))
                .expect("room for every taken request");
            vacant[to] -= 1;
            rows[to] += request.prompt.len();
            if to != from {
                self.late_bound += 1;
            }
            placed[to].push(request);
        }
        for (rank, mut requests) in self.ranks.iter_mut().zip(placed) {
            requests.sort_unstable_by_key(|request| std::cmp::Reverse(request.id.ordinal));
            for request in requests {
                rank.waiting.push_front(request);
            }
        }
    }

    /// Whether `sampling` takes the D3 placeholder span.
    fn grammar_placeholder(&self, sampling: &SpanSampling) -> bool {
        self.continue_grammar && sampling.grammar_only()
    }

    /// See [`Self::verify_continuation_held`].
    /// Needs MTP.
    pub fn enable_verify_continue_held(&mut self) -> Result<()> {
        if !self.mtp {
            return Err(ScheduleError::InvalidConfig);
        }
        self.continue_held = true;
        self.continue_ext_configured.0 = true;
        Ok(())
    }

    /// A decode span verifies its NextN
    /// draft whenever the context allows, also when the length limit leaves room for one
    /// token only (the commit stops at the limit: the drafts accepted first, then the bonus,
    /// up to `max_output`), so a request near its limit keeps the two-row span a verify
    /// continuation needs and no longer ends it. One that reaches its limit inside a
    /// continued step leaves through the finishing path (its extra step dropped). Needs MTP.
    pub fn enable_verify_continue_near_max(&mut self) -> Result<()> {
        if !self.mtp {
            return Err(ScheduleError::InvalidConfig);
        }
        self.continue_near_max = true;
        self.continue_ext_configured.1 = true;
        Ok(())
    }

    /// A verify step carrying finishing
    /// requests (E2 / 5d: a request that finished in a continued producer stays in the
    /// step the workers already run, its extra step dropped) no longer ends the
    /// continuation. The grant vacates those requests' slots
    /// ([`Self::continuation_vacate`]): the workers' continuation leaves them out (padded
    /// rows of the graph), and [`Self::complete_step`] releases them, so the planner's own
    /// successor is that continuation. Needs MTP.
    pub fn enable_verify_continue_finishing(&mut self) -> Result<()> {
        if !self.mtp {
            return Err(ScheduleError::InvalidConfig);
        }
        self.continue_finishing = true;
        Ok(())
    }

    /// The (owner, slot) pairs the continuation of `producer` vacates: its finishing
    /// requests' slots, when `producer`'s continuation was granted (empty otherwise).
    pub fn continuation_vacate(&self, producer: StepId) -> Vec<(usize, SlotId)> {
        if self.continuation_granted == Some(producer) { self.continuation_vacate.clone() } else { Vec::new() }
    }

    /// Whether `request`'s sampling ends a verify continuation (5b: a plain draw
    /// continues with `verify_continue_sampled`).
    fn sampling_blocks_continuation(&self, request: &Request) -> bool {
        request.sampling.as_ref().is_some_and(|sampling| {
            !(self.continue_sampled && sampling.top_logprobs.is_none() && !sampling.edits_logits())
                && !self.grammar_placeholder(sampling)
        })
    }

    pub fn enable_penalty_drafts(&mut self) -> Result<()> {
        if !self.sampled_drafts {
            return Err(ScheduleError::InvalidConfig);
        }
        self.penalty_drafts = true;
        Ok(())
    }

    /// Build the CPU planner for fresh full-prompt rank-local prefill.
    ///
    /// Consumers must supply their own M8192 operator and mixed-mode support.
    pub fn new_full_prefill_8192(epoch: u64, max_waiting_per_owner: usize) -> Result<Self> {
        let mut scheduler = Self::new(
            Config {
                slots_per_owner: MAX_PLANNER_SLOTS_PER_OWNER,
                max_waiting_per_owner,
                max_context: FULL_PREFILL_CONTEXT,
                prefill_tokens_per_owner: FULL_PREFILL_PROMPT,
            },
            epoch,
        )?;
        scheduler.prefill_shape = PrefillShape::Full8192;
        Ok(scheduler)
    }

    /// Enable shorter packed chunks while retaining exact M8192 prefill.
    pub fn enable_variable_full_prefill(&mut self) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.prefill_shape = PrefillShape::Full8192WithPacked;
        Ok(())
    }

    /// Variable-length prompts take up to `rows` (128, 1024 or 2048) prefill
    /// rows per owner and step; needs the variable full prefill. 2048 rows plan whole
    /// spans only (`enable_variable_whole_spans` next, before any request is taken; the
    /// 256 / 512 buckets and the unpadded tails keep the 1024 rows).
    pub fn enable_variable_prefill_rows(&mut self, rows: usize) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192WithPacked
            || !matches!(rows, MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS | BIG_VARLEN_PREFILL_ROWS)
            || (rows == BIG_VARLEN_PREFILL_ROWS && (self.span_buckets_configured || self.unpadded_tails))
        {
            return Err(ScheduleError::InvalidConfig);
        }
        self.variable_rows = rows;
        Ok(())
    }

    /// The 256 / 512 span buckets (see `span_buckets`); needs the 1024
    /// variable rows (`enable_variable_prefill_rows(1024)` first).
    pub fn enable_variable_span_buckets(&mut self) -> Result<()> {
        self.enable_variable_span_buckets_with_diag(std::env::var_os(SPAN_BUCKETS_DIAG_ENV).map(PathBuf::from))
    }

    /// `enable_variable_span_buckets` with the diagnostic toggle file (read before each
    /// plan: "off" turns the buckets off for that plan).
    pub fn enable_variable_span_buckets_with_diag(&mut self, diag: Option<PathBuf>) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192WithPacked
            || self.variable_rows != WIDE_PACKED_BF16_PREFILL_ROWS
        {
            return Err(ScheduleError::InvalidConfig);
        }
        self.span_buckets = true;
        self.span_buckets_configured = true;
        self.span_buckets_diag = diag;
        Ok(())
    }

    /// Whole variable spans (see `whole_spans`); needs the 1024 or 2048 variable rows
    /// (`enable_variable_prefill_rows` first). The caller checks the workers run
    /// varlen prefill: the per-span paths still need the row buckets.
    pub fn enable_variable_whole_spans(&mut self) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192WithPacked
            || !matches!(self.variable_rows, WIDE_PACKED_BF16_PREFILL_ROWS | BIG_VARLEN_PREFILL_ROWS)
            || self.unpadded_tails || self.span_buckets
                && self.variable_rows == BIG_VARLEN_PREFILL_ROWS
        {
            return Err(ScheduleError::InvalidConfig);
        }
        self.whole_spans = true;
        Ok(())
    }

    /// Unpadded tails (see `unpadded_tails`); needs the tail padding and the 1024
    /// variable rows first, and not the whole spans. The caller checks the workers run
    /// varlen prefill: the per-span paths still need the row buckets.
    pub fn enable_variable_unpadded_tails(&mut self) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192WithPacked
            || self.variable_rows != WIDE_PACKED_BF16_PREFILL_ROWS || !self.tail_padding_configured
            || self.whole_spans
        {
            return Err(ScheduleError::InvalidConfig);
        }
        self.unpadded_tails = true;
        Ok(())
    }

    /// Plan no mixed steps (see `no_mixed_steps`).
    pub fn enable_no_mixed_steps(&mut self) -> Result<()> {
        if self.request_ordinal != 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.no_mixed_steps = true;
        Ok(())
    }

    /// Defer continued chunks to the next wave, at most `cap` passes (see `defer_cap`).
    /// Needs `no_mixed_steps`; set before any request.
    pub fn enable_defer_continued_chunks(&mut self, cap: usize) -> Result<()> {
        if self.request_ordinal != 0 || !self.no_mixed_steps || cap == 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.defer_cap = Some(cap);
        Ok(())
    }

    /// Decode once after `passes` prefill passes in a row of a whole-prompt wave (see
    /// `full_wave_decode_every`). Needs `no_mixed_steps`; set before any request; 0 is refused
    /// (leave it unset to keep the wave back to back).
    pub fn enable_full_wave_decode_every(&mut self, passes: usize) -> Result<()> {
        if self.request_ordinal != 0 || !self.no_mixed_steps || passes == 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.full_wave_decode_every = passes;
        Ok(())
    }

    /// Yield `passes` decode passes (instead of one) each time a whole-prompt wave yields (see
    /// `full_wave_decode_passes`). Needs `full_wave_decode_every`; set before any request;
    /// 0 is refused (1 is the default).
    pub fn enable_full_wave_decode_passes(&mut self, passes: usize) -> Result<()> {
        if self.request_ordinal != 0 || self.full_wave_decode_every == 0 || passes == 0 {
            return Err(ScheduleError::InvalidConfig);
        }
        self.full_wave_decode_passes = passes;
        Ok(())
    }

    /// With `full_wave_decode_every`: that many prefill passes ran in a row, or a yield still
    /// owes decode passes, so the next rank-local pass decodes when some owner has decode
    /// work, even in a whole-prompt wave.
    fn full_wave_yields(&self) -> bool {
        self.full_wave_decode_every > 0
            && (self.prefill_run >= self.full_wave_decode_every || self.full_wave_gap_left > 0)
    }

    /// Whether a prefilling request of a resident slot has not started (see `defer_cap`).
    fn any_unstarted(&self) -> bool {
        self.ranks.iter().flat_map(|rank| &rank.slots).filter_map(|slot| slot.request.as_ref()).any(unstarted)
    }

    /// With `defer_cap`: the next rank-local pass without admission would decode while the
    /// resident continued chunks wait (no resident prompt unstarted, the cap not reached),
    /// so they do not end a verify continuation.
    fn continuation_defers_chunks(&self) -> bool {
        self.defer_cap.is_some_and(|cap| self.deferred_passes < cap) && !self.any_unstarted()
    }

    /// Whether the resident `request`, still in prefill, takes the pass after a decode pass:
    /// not when that pass holds it back, which the long prefill limit does to a long request's
    /// chunk until `long_prefill_interval` decode passes have gone by (the continuation keeps
    /// decode work going). The pass whose chunk is due is planned, so the chunk goes in then.
    fn prefill_takes_next_pass(&self, request: &Request) -> bool {
        needs_prefill(request)
            && !(long_prompt(request) && self.long_prefill_interval > 0
                && self.decode_since_long_prefill < self.long_prefill_wait())
    }

    /// Pad the last chunk of a variable-length prompt up to its row
    /// bucket (see `tail_padding`); needs the variable full prefill.
    pub fn enable_variable_tail_padding(&mut self) -> Result<()> {
        self.enable_variable_tail_padding_with_diag(std::env::var_os(PADDING_DIAG_ENV).map(PathBuf::from))
    }

    /// `enable_variable_tail_padding` with the V6 diagnostic toggle file (see
    /// `padding_diag`); `None` is the plain switch.
    pub fn enable_variable_tail_padding_with_diag(&mut self, diag: Option<PathBuf>) -> Result<()> {
        if self.request_ordinal != 0 || self.prefill_shape != PrefillShape::Full8192WithPacked {
            return Err(ScheduleError::InvalidConfig);
        }
        self.tail_padding = true;
        self.tail_padding_configured = true;
        self.padding_diag = diag;
        Ok(())
    }

    /// Apply the toggle file before planning a step.
    fn refresh_padding_diag(&mut self) {
        if let Some(path) = &self.span_buckets_diag {
            let off = std::fs::read_to_string(path).is_ok_and(|text| text.trim() == "off");
            self.span_buckets = self.span_buckets_configured && !off;
        }
        let Some(path) = &self.padding_diag else {
            return;
        };
        let text = std::fs::read_to_string(path).unwrap_or_default();
        let text = text.trim();
        self.tail_padding = self.tail_padding_configured && text != "off";
        self.padding_token = text.strip_prefix("token=").and_then(|token| token.parse().ok())
            .filter(|&token| valid_token(token)).unwrap_or(0);
    }

    pub fn submit(
        &mut self,
        owner: usize,
        prompt: Vec<i32>,
        max_output: usize,
    ) -> Result<RequestId> {
        self.submit_with_eos(owner, prompt, max_output, None)
    }

    pub fn enable_packed_prefill_chunks(&mut self) -> Result<()> {
        if self.request_ordinal != 0 || !matches!(self.config.prefill_tokens_per_owner,
            8 | MAX_PACKED_BF16_PREFILL_ROWS | WIDE_PACKED_BF16_PREFILL_ROWS) {
            return Err(ScheduleError::InvalidConfig);
        }
        self.prefill_shape = PrefillShape::Packed;
        Ok(())
    }

    pub fn submit_with_eos(
        &mut self, owner: usize, prompt: Vec<i32>, max_output: usize, eos: Option<i32>,
    ) -> Result<RequestId> {
        self.submit_with_stops(owner, prompt, max_output, eos.as_slice(), 0)
    }

    /// A request that ends at the first of `stops` sampled once
    /// it has at least `min_output` tokens (that token is its last, reported as
    /// a stop finish), or at `max_output` tokens.
    pub fn submit_with_stops(
        &mut self, owner: usize, prompt: Vec<i32>, max_output: usize, stops: &[i32], min_output: usize,
    ) -> Result<RequestId> {
        self.submit_sampled(owner, prompt, max_output, stops, min_output, None)
    }

    /// P2.1: as [`Self::submit_with_stops`], sampled on the device with
    /// `sampling` (`None`: the argmax).
    pub fn submit_sampled(
        &mut self, owner: usize, prompt: Vec<i32>, max_output: usize, stops: &[i32], min_output: usize,
        sampling: Option<SpanSampling>,
    ) -> Result<RequestId> {
        self.check_healthy()?;
        // 2048 variable rows plan whole spans only (the varlen block's 2048 rows take no
        // padded tails or 256 / 512 buckets): refused until `enable_variable_whole_spans`.
        if self.variable_rows == BIG_VARLEN_PREFILL_ROWS && !self.whole_spans {
            return Err(ScheduleError::InvalidConfig);
        }
        if !stops.iter().copied().all(valid_token)
            || sampling.as_ref().is_some_and(|sampling| !sampling.valid())
            || min_output > max_output
            || owner >= DP_OWNERS
            || prompt.is_empty()
            || (self.prefill_shape == PrefillShape::Full8192 && prompt.len() != FULL_PREFILL_PROMPT)
            || max_output == 0
            || prompt
                .len()
                .checked_add(max_output)
                .is_none_or(|n| n > self.config.max_context
                    && (self.long_region_pages == 0 || n > crate::pro_geometry::LONG_MAX_CONTEXT))
            || !prompt.iter().copied().all(valid_token)
        {
            return Err(ScheduleError::InvalidRequest);
        }
        let limit = prompt.len() + max_output;
        if self.long_region_pages > 0
            && crate::pro_geometry::long_pages_at(limit.saturating_add(MTP_VERIFY_LANES)) > self.long_region_pages
        {
            // It could not run even alone in the long region (the serving layer sizes the
            // region for its context limit).
            return Err(ScheduleError::InvalidRequest);
        }
        let queue = &mut self.ranks[owner].waiting;
        // Retracted requests return to the queue's front, past this limit if need be.
        if queue.len() >= self.config.max_waiting_per_owner {
            return Err(ScheduleError::QueueFull);
        }
        self.request_ordinal = next_counter(self.request_ordinal)?;
        let id = RequestId {
            epoch: self.epoch,
            ordinal: self.request_ordinal,
        };
        queue.push_back(Request {
            id,
            prompt,
            max_output,
            stops: crate::pro_stop::StopSet::new(stops.iter().map(|&token| token as u32)),
            min_output,
            limit,
            outputs: Vec::new(),
            preferred_slot: None,
            sampling,
            position: 0,
            prefill_start: 0,
            generated: 0,
            next_input: None,
            draft: None,
            lookup: None,
            cancelled: false,
            finishing: None,
            match_pending: false,
            waiting_hit: 0,
            deferred_match: false,
            prefilled_at_arrival: self.prefilled[owner],
            queued_ns: self.clock_ns,
        });
        self.order_waiting(owner);
        Ok(id)
    }

    /// Prefix cache: hold a waiting request out of admission until its owner's prefix-cache
    /// match is in ([`Self::set_cached_prefix`], a miss included). The serving layer matches
    /// it when the pass that would admit it comes ([`Self::pending_admissions`]) instead of
    /// on arrival, so an arrival no longer ends the running graph episode.
    /// Refused while late binding is on: the admission could then move a matched request to
    /// another owner (`rebind`), away from the prefix its owner locked for it (the serving layer
    /// turns late binding off with the prefix cache).
    pub fn defer_to_match(&mut self, owner: usize, request: RequestId) -> Result<()> {
        if self.late_binding {
            return Err(ScheduleError::InvalidConfig);
        }
        let queue = &mut self.ranks.get_mut(owner).ok_or(ScheduleError::InvalidRequest)?.waiting;
        let req = queue.iter_mut().find(|req| req.id == request).ok_or(ScheduleError::UnknownRequest)?;
        if req.position != 0 || req.generated != 0 || req.cancelled {
            return Err(ScheduleError::InvalidRequest);
        }
        req.match_pending = true;
        req.deferred_match = true;
        Ok(())
    }

    /// Prefix cache: the requests still waiting for their match ([`Self::defer_to_match`])
    /// that a pass with `allow_new_prefill` would admit, by owner in queue order: the same
    /// selection as the admission itself ([`Self::admissible`]), so a front request the long
    /// region cannot hold yet, and everything behind it, is not matched before its turn.
    pub fn pending_admissions(&self, allow_new_prefill: [bool; DP_OWNERS]) -> Vec<(usize, RequestId)> {
        let pending = self.admissions_to_match(allow_new_prefill);
        if pending.is_empty() || self.pending_admission_prefills(&pending) {
            pending
        } else {
            // A decode pass: they wait for the next prefill turn (the admission never takes them
            // unmatched), where they are matched and admitted, and prefill as they would have.
            Vec::new()
        }
    }

    /// Prefix cache: whether a pass with `allow_new_prefill` would admit requests still waiting
    /// for their match but is not their prefill turn, so it leaves them waiting
    /// ([`Self::pending_admissions`] is empty for it). Only with
    /// [`Self::enable_prefill_chunk_sharing`].
    pub fn admissions_wait_for_prefill_turn(&self, allow_new_prefill: [bool; DP_OWNERS]) -> bool {
        if !self.prefill_chunk_sharing {
            return false;
        }
        let pending = self.admissions_to_match(allow_new_prefill);
        !pending.is_empty() && !self.pending_admission_prefills(&pending)
    }

    /// [`Self::pending_admissions`] before the prefill-turn check.
    fn admissions_to_match(&self, allow_new_prefill: [bool; DP_OWNERS]) -> Vec<(usize, RequestId)> {
        let mut pending = Vec::new();
        for (owner, allowed) in allow_new_prefill.into_iter().enumerate() {
            if !allowed {
                continue;
            }
            let count = self.admissible(owner, self.prefill_admission_limit(owner), false);
            pending.extend(self.ranks[owner].waiting.iter().take(count)
                .filter(|request| request.match_pending)
                .map(|request| (owner, request.id)));
        }
        pending
    }

    /// Shortest prefill first: the requests to look up in their owners' trees before a pass that
    /// would admit `pending` picks its admissions: every request of those owners still waiting
    /// for its match, the queue's last first, so that a lookup that refreshes recency leaves the
    /// front's prefix the most recent (SGLang matches its whole waiting queue each pass to sort
    /// it, which also keeps those prefixes from eviction). Empty without the policy.
    pub fn waiting_to_look_up(&self, pending: &[(usize, RequestId)]) -> Vec<(usize, RequestId)> {
        if !self.shortest_prefill_first {
            return Vec::new();
        }
        (0..DP_OWNERS).filter(|owner| pending.iter().any(|(o, _)| o == owner))
            .flat_map(|owner| self.ranks[owner].waiting.iter().rev()
                .filter(|request| request.match_pending)
                .map(move |request| (owner, request.id)))
            .collect()
    }

    /// Shortest prefill first: what the owners' trees hold now of waiting requests' prompts
    /// ([`Self::waiting_to_look_up`]); orders those owners' queues by the work left. The requests
    /// still wait for their match, which takes the hit and its lock.
    pub fn set_waiting_prefixes(&mut self, hits: &[(usize, RequestId, usize)]) -> Result<()> {
        if !self.shortest_prefill_first {
            return Err(ScheduleError::InvalidConfig);
        }
        for &(owner, id, hit) in hits {
            let queue = &mut self.ranks.get_mut(owner).ok_or(ScheduleError::InvalidRequest)?.waiting;
            let request = queue.iter_mut().find(|request| request.id == id).ok_or(ScheduleError::UnknownRequest)?;
            if !request.match_pending || hit > request.prompt.len() {
                return Err(ScheduleError::InvalidRequest);
            }
            request.waiting_hit = hit;
        }
        for owner in 0..DP_OWNERS {
            if hits.iter().any(|hit| hit.0 == owner) {
                self.order_waiting(owner);
            }
        }
        Ok(())
    }

    /// Whether a pass that admits `pending` (waiting requests) also prefills, so that matching
    /// them first ends no graph episode the pass would have kept. Without `no_mixed_steps` any
    /// prefill does. With it, as [`Self::prepare_rank_local_step`] decides its turn with these
    /// unstarted prompts admitted: a prefill turn unless decode work waits and the last planned
    /// pass prefilled. A long request the long prefill limit holds is no prefill work.
    fn pending_admission_prefills(&self, pending: &[(usize, RequestId)]) -> bool {
        if !self.no_mixed_steps {
            return true;
        }
        let decode = self.ranks.iter().flat_map(|rank| &rank.slots)
            .filter_map(|slot| slot.request.as_ref())
            .any(|request| !needs_prefill(request) && request.next_input.is_some());
        // The same wait as the planned pass's (`long_prefill_wait`), so that a request this
        // check holds is one the pass would hold (they differ only with long blocks).
        let wait = if self.prefill_chunk_sharing { self.long_prefill_wait() } else { self.long_prefill_interval };
        let long_held = self.long_prefill_interval > 0 && decode && self.decode_since_long_prefill < wait;
        let ready = pending.iter().any(|(owner, id)| self.ranks[*owner].waiting.iter()
            .find(|request| request.id == *id)
            .is_some_and(|request| !(long_held && long_prompt(request))));
        ready && (!decode || !self.last_planned_prefill)
    }

    /// Prefix cache: start a waiting request's prefill at the
    /// 256-aligned prefix its owner's prefix cache matched. Returns whether
    /// the hit is used; a prompt that takes the full 8192-row prefill (or a
    /// Full8192 scheduler) recomputes from 0, as a miss. Call after submit and
    /// before the request is admitted to a slot. With
    /// [`Self::enable_rematch_after_retract`], also for a retracted request
    /// waiting for its new match (it has output then).
    pub fn set_cached_prefix(&mut self, owner: usize, request: RequestId, cached: usize) -> Result<bool> {
        let full_shape = matches!(self.prefill_shape, PrefillShape::Full8192);
        let rematch = self.rematch_retracted;
        let queue = &mut self.ranks.get_mut(owner).ok_or(ScheduleError::InvalidRequest)?.waiting;
        let req = queue.iter_mut().find(|req| req.id == request).ok_or(ScheduleError::UnknownRequest)?;
        let retracted = rematch && req.match_pending && req.preferred_slot.is_some();
        if req.position != 0 || (req.generated != 0 && !retracted) || req.cancelled {
            return Err(ScheduleError::InvalidRequest);
        }
        // The match is in, hit or miss: the request may be admitted.
        req.match_pending = false;
        if cached == 0 || full_shape || req.prompt.len() == FULL_PREFILL_PROMPT {
            return Ok(false);
        }
        if !cached.is_multiple_of(256) || cached >= req.prompt.len() {
            return Err(ScheduleError::InvalidRequest);
        }
        req.position = cached;
        req.prefill_start = cached;
        // A request matched at the pass that admits it keeps its place: the pass picked its
        // admissions in the order of the lookup, and a match shorter than that (no room for a
        // host-tier load) must not put an unmatched request before it.
        if !req.deferred_match {
            self.order_waiting(owner);
        }
        Ok(true)
    }

    pub fn resident_counts(&self) -> [usize; DP_OWNERS] {
        std::array::from_fn(|owner| {
            self.ranks[owner]
                .slots
                .iter()
                .filter(|s| s.request.is_some())
                .count()
        })
    }

    pub fn waiting_counts(&self) -> [usize; DP_OWNERS] {
        std::array::from_fn(|owner| self.ranks[owner].waiting.len())
    }

    /// Diagnosis (step traces): each owner's [`OwnerLoad`], what admission weighs.
    pub fn owner_loads(&self) -> [OwnerLoad; DP_OWNERS] {
        let need = |request: &Request| self.long_need(request);
        std::array::from_fn(|owner| {
            let rank = &self.ranks[owner];
            let residents: Vec<&Request> = rank.slots.iter().filter_map(|slot| slot.request.as_ref()).collect();
            OwnerLoad(
                residents.len(),
                residents.iter().filter(|request| needs_prefill(request)).count(),
                residents.iter().map(|request| need(request)).sum(),
                rank.waiting.front().map_or(0, need),
            )
        })
    }

    pub fn cancel(&mut self, id: RequestId) -> Result<Cancellation> {
        self.check_healthy()?;
        // R2 E-19: the future's admissions are already issued to the workers.
        if self.future.is_some() {
            return Err(ScheduleError::InFlight);
        }
        for (owner, rank) in self.ranks.iter_mut().enumerate() {
            if let Some(index) = rank.waiting.iter().position(|r| r.id == id) {
                rank.waiting.remove(index);
                return Ok(Cancellation::Retired(cancel_event(id, None)));
            }
            for (index, slot) in rank.slots.iter_mut().enumerate() {
                if let Some(request) = slot.request.as_mut().filter(|r| r.id == id) {
                    if self.pending.is_some() {
                        request.cancelled = true;
                        return Ok(Cancellation::AfterStep);
                    }
                    let request = slot.request.take().expect("the request is resident");
                    // None when it was admitted but its first prefill chunk has not run.
                    let key = slot.retired_key(owner, index, &request);
                    self.unstarted_cancellations += u64::from(key.is_none());
                    return Ok(Cancellation::Retired(cancel_event(id, key)));
                }
            }
        }
        Err(ScheduleError::UnknownRequest)
    }

    pub fn prepare_step(&mut self) -> Result<Option<Arc<StepPlan>>> {
        let id = self.next_step_id()?;
        self.refresh_padding_diag();
        if self.config.slots_per_owner > MAX_SLOTS_PER_OWNER {
            return Err(ScheduleError::InvalidConfig);
        }
        self.admit([usize::MAX; DP_OWNERS])?;
        let mut requests = self
            .ranks
            .iter()
            .flat_map(|rank| &rank.slots)
            .filter_map(|slot| slot.request.as_ref())
            .peekable();
        if requests.peek().is_none() {
            return Ok(None);
        }
        let phase = if requests.any(needs_prefill) {
            Phase::Prefill
        } else {
            Phase::Decode
        };
        let ranks = std::array::from_fn(|owner| self.plan_rank(owner, phase));
        let plan = Arc::new(StepPlan {
            id,
            phase,
            global_token_offsets: global_token_offsets(&ranks),
            ranks,
        });
        self.set_pending(PreparedPlan::Legacy(Arc::clone(&plan)));
        Ok(Some(plan))
    }

    /// Choose prefill, decode or idle independently per owner. A false gate
    /// keeps new requests queued while admitted chunks and decodes can progress.
    /// The caller owns the refill policy and may reopen a gate on a later step.
    pub fn prepare_rank_local_step(
        &mut self,
        allow_new_prefill: [bool; DP_OWNERS],
    ) -> Result<Option<Arc<RankLocalStepPlan>>> {
        let id = self.next_step_id()?;
        self.refresh_padding_diag();
        if allow_new_prefill.iter().any(|&allow| allow) {
            self.rebind(allow_new_prefill);
        }
        let limits = std::array::from_fn(|owner| {
            if allow_new_prefill[owner] {
                self.prefill_admission_limit(owner)
            } else {
                0
            }
        });
        self.admit(limits)?;

        let mut rank_modes = std::array::from_fn(|owner| {
            let mut requests = self.ranks[owner]
                .slots
                .iter()
                .filter_map(|slot| slot.request.as_ref())
                .peekable();
            if requests.peek().is_none() {
                None
            } else if requests.any(needs_prefill) {
                Some(Phase::Prefill)
            } else {
                Some(Phase::Decode)
            }
        });
        if self.no_mixed_steps {
            let requests = |owner: usize| self.ranks[owner].slots.iter().filter_map(|slot| slot.request.as_ref());
            // Decode work: requests with their first token. A request whose last
            // chunk is in flight sits at its prompt end without one (R2 E-19 plans
            // the pass after a dispatched full prefill that way).
            let decode: [bool; DP_OWNERS] = std::array::from_fn(|owner| requests(owner)
                .any(|request| !needs_prefill(request) && request.next_input.is_some()));
            // Long prefill limit: long requests' chunks wait while decode work does and too
            // few decode passes went by since the last one.
            let long_held = self.long_prefill_interval > 0 && decode.contains(&true)
                && self.decode_since_long_prefill < self.long_prefill_wait();
            let ready = |request: &Request| needs_prefill(request) && !(long_held && long_prompt(request));
            let prefill: [bool; DP_OWNERS] = std::array::from_fn(|owner| requests(owner).any(ready));
            // While decode work waits, prefill and decode steps alternate. Waves of
            // whole 8192-token prompts (each prefilled in one step) prefill back to
            // back as before, which keeps the R2 E-19 prefill futures; with
            // `full_wave_decode_every` such a wave decodes once after that many passes.
            let full_wave = self.ranks.iter().flat_map(|rank| &rank.slots)
                .filter_map(|slot| slot.request.as_ref())
                .filter(|request| ready(request))
                .all(|request| request.prompt.len() == FULL_PREFILL_PROMPT && request.position == 0);
            // With `defer_cap`, a prefill turn needs a wave: a resident prompt that has
            // not started (admitted by this pass or waiting since), or the cap reached.
            let wave = self.defer_cap.is_none_or(|cap| self.deferred_passes >= cap || self.any_unstarted());
            // A yield of a whole-prompt wave that still owes decode passes holds the wave's
            // prefill even after a decode pass (`full_wave_decode_passes`).
            let gap_held = full_wave && self.full_wave_gap_left > 0;
            let full_wave = full_wave && !self.full_wave_yields();
            let prefill_turn = prefill.contains(&true)
                && (!decode.contains(&true) || full_wave || (!self.last_planned_prefill && wave && !gap_held));
            rank_modes = std::array::from_fn(|owner| if prefill_turn {
                prefill[owner].then_some(Phase::Prefill)
            } else {
                decode[owner].then_some(Phase::Decode)
            });
            if rank_modes.iter().any(Option::is_some) {
                self.last_planned_prefill = prefill_turn;
                // A decode pass that starts a yield owes the rest of `full_wave_decode_passes`.
                self.full_wave_gap_left = if prefill_turn {
                    0
                } else if self.full_wave_decode_every > 0 && self.prefill_run >= self.full_wave_decode_every {
                    self.full_wave_decode_passes - 1
                } else {
                    self.full_wave_gap_left.saturating_sub(1)
                };
                self.prefill_run = if prefill_turn { self.prefill_run.saturating_add(1) } else { 0 };
                let waited = !prefill_turn && prefill.contains(&true);
                self.deferred_passes = if waited && self.defer_cap.is_some() { self.deferred_passes + 1 } else { 0 };
                if !prefill_turn {
                    self.decode_since_long_prefill = self.decode_since_long_prefill.saturating_add(1);
                }
            }
            self.long_prefill_held = long_held;
        }
        let mode = match (
            rank_modes.contains(&Some(Phase::Prefill)),
            rank_modes.contains(&Some(Phase::Decode)),
        ) {
            (true, true) => RankLocalMode::Mixed,
            (true, false) => RankLocalMode::Prefill,
            (false, true) => RankLocalMode::Decode,
            (false, false) => return Ok(None),
        };
        // R2 D-3e: a mixed step runs eager, where verifying a draft costs about
        // four seconds per step; its decode owners take one row (the draft is
        // dropped, which greedy decoding always allows).
        self.verify_drafts = mode != RankLocalMode::Mixed;
        let ranks: [RankBatch; DP_OWNERS] = std::array::from_fn(|owner| {
            rank_modes[owner].map_or_else(RankBatch::default, |phase| self.plan_rank(owner, phase))
        });
        self.verify_drafts = true;
        self.long_prefill_held = false;
        let long_chunk = ranks.iter().zip(&rank_modes).enumerate().any(|(owner, (batch, phase))| {
            *phase == Some(Phase::Prefill) && batch.sequences.iter().any(|span| self.ranks[owner].slots[span.slot.index]
                .request.as_ref().is_some_and(|request| long_prompt(request)))
        });
        if long_chunk {
            self.decode_since_long_prefill = 0;
        }
        let plan = Arc::new(RankLocalStepPlan {
            id,
            mode,
            rank_modes,
            global_token_offsets: global_token_offsets(&ranks),
            ranks,
        });
        self.count_prefill_rows(&plan);
        self.set_pending(PreparedPlan::RankLocal(Arc::clone(&plan)));
        Ok(Some(plan))
    }

    /// Mark the step before issuing any work to the owner workers.
    pub fn mark_dispatched(&mut self, id: StepId) -> Result<()> {
        let pending = self.step(id)?;
        if pending.dispatched {
            return Err(ScheduleError::AlreadyDispatched);
        }
        self.pending.as_mut().expect("step was checked").dispatched = true;
        Ok(())
    }

    pub fn abandon_prepared(&mut self, id: StepId) -> Result<Vec<RequestEvent>> {
        if self.step(id)?.dispatched {
            return Err(ScheduleError::AlreadyDispatched);
        }
        self.pending = None;
        Ok(self.retire_cancelled())
    }

    /// Use after a dispatch failure when a complete and drained result is unavailable.
    pub fn poison_dispatched(&mut self, id: StepId) -> Result<()> {
        if !self.step(id)?.dispatched {
            return Err(ScheduleError::NotDispatched);
        }
        self.poisoned = true;
        Ok(())
    }

    /// Forecast one eligible successor without publishing the producer.
    pub fn decode_future(&self, producer: StepId) -> Result<Option<DecodeFuture>> {
        let pending = self.step(producer)?;
        if !pending.dispatched {
            return Err(ScheduleError::NotDispatched);
        }
        if self.mtp || self.long_over() {
            return Ok(None);
        }
        let PreparedPlan::RankLocal(plan) = &pending.plan else {
            return Ok(None);
        };
        if !plan.padded_decode_b32(self.config.max_context) {
            return Ok(None);
        }
        for (rank, batch) in self.ranks.iter().zip(&plan.ranks) {
            // New admission or an EOS may change the current cohort.
            if !rank.waiting.is_empty() {
                return Ok(None);
            }
            for span in &batch.sequences {
                let request = rank.slots[span.slot.index]
                    .request.as_ref().expect("pending step retains its slot");
                if request.cancelled || !request.stops.is_empty() || request.sampling.is_some()
                    || request.generated + 1 >= request.max_output
                    || span.positions.end >= self.config.max_context
                {
                    return Ok(None);
                }
            }
        }
        DecodeFuture::reserve(plan, self.config.max_context).map(Some)
    }

    /// R2 D-5 O-5b: whether the verify step after the dispatched `producer`
    /// is its continuation on every rank whatever `producer` accepts: the
    /// same spans at their committed ends, two rows each (`[bonus, draft]`),
    /// with no admission or cancellation. Each request keeps room for two
    /// more tokens after the up to two `producer` adds. P2.3 (E2): requests
    /// with stop ids qualify too: one that stops in `producer` stays in the
    /// continuation step as `finishing`, whose extra step is dropped. A
    /// `true` answer is the grant the caller acts on (it is recorded).
    pub fn verify_continuation(&mut self, producer: StepId) -> Result<bool> {
        self.verify_continuation_held(producer, false)
    }

    /// As [`Self::verify_continuation`]; `prefill_held` (5c, the prefill delayer's
    /// [`prefill_delayer::ProPrefillDelayer::holds_next_admission`]): the next ordinary
    /// pass would admit no new prefill, so with `verify_continue_held` a vacant slot with
    /// waiting requests no longer ends the continuation.
    pub fn verify_continuation_held(&mut self, producer: StepId, prefill_held: bool) -> Result<bool> {
        if let Some(path) = &self.stop_ids_diag {
            let off = std::fs::read_to_string(path).is_ok_and(|text| text.trim() == "off");
            self.continue_stop_ids = self.continue_stop_ids_configured && !off;
        }
        if let Some(path) = &self.sampled_diag {
            let off = std::fs::read_to_string(path).is_ok_and(|text| text.trim() == "off");
            self.continue_sampled = self.continue_sampled_configured && !off;
        }
        if let Some(path) = &self.cont_ext_diag {
            let off = std::fs::read_to_string(path).is_ok_and(|text| text.trim() == "off");
            self.continue_held = self.continue_ext_configured.0 && !off;
            self.continue_near_max = self.continue_ext_configured.1 && !off;
        }
        let granted = self.continuation_allowed(producer, prefill_held)?;
        self.continuation_vacate.clear();
        if granted {
            self.continuation_granted = Some(producer);
            if self.continue_finishing {
                self.continuation_vacate = self.finishing_spans(producer)?;
            }
        } else if self.continuation_granted == Some(producer) {
            self.continuation_granted = None;
        }
        Ok(granted)
    }

    /// (owner, slot) of every span of `producer` whose request is finishing.
    fn finishing_spans(&self, producer: StepId) -> Result<Vec<(usize, SlotId)>> {
        let PreparedPlan::RankLocal(plan) = &self.step(producer)?.plan else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for (owner, (rank, batch)) in self.ranks.iter().zip(&plan.ranks).enumerate() {
            for span in &batch.sequences {
                if rank.slots[span.slot.index].request.as_ref().is_some_and(|request| request.finishing.is_some()) {
                    out.push((owner, span.slot));
                }
            }
        }
        Ok(out)
    }

    /// Whether the continuation of `plan` keeps its graph geometry (long while some span ends
    /// past the short context). The workers replay a continuation in its producer's graph
    /// episode, which keeps one geometry, and build it from the producer: their own rank's
    /// spans at their committed ends (ending at most four positions past the producer span's
    /// start), the other ranks' as they were, the vacated (finishing) spans dropped everywhere. So a long
    /// producer needs a surviving span already past the short context (vacating its last
    /// long request would leave a short plan), and a short producer must have no surviving
    /// span that two more positions could take past it. Only this check sees every rank's
    /// current positions: a worker's copy of the other ranks' is as old as the last plan it
    /// was sent, so it checks its own spans alone.
    fn continuation_keeps_geometry(&self, plan: &RankLocalStepPlan) -> bool {
        let short = crate::pro_geometry::SHORT_MAX_CONTEXT;
        let (mut producer_long, mut kept_long, mut may_cross) = (false, false, false);
        for (rank, batch) in self.ranks.iter().zip(&plan.ranks) {
            for span in &batch.sequences {
                producer_long |= span.positions.end > short;
                let vacated = self.continue_finishing && rank.slots[span.slot.index].request.as_ref()
                    .is_some_and(|request| request.finishing.is_some());
                if !vacated {
                    kept_long |= span.positions.end > short;
                    may_cross |= span.positions.start + 4 > short;
                }
            }
        }
        if producer_long { kept_long } else { !may_cross }
    }

    fn continuation_allowed(&self, producer: StepId, prefill_held: bool) -> Result<bool> {
        let held = self.continue_held && prefill_held;
        let pending = self.step(producer)?;
        if !pending.dispatched {
            return Err(ScheduleError::NotDispatched);
        }
        let PreparedPlan::RankLocal(plan) = &pending.plan else {
            return Ok(false);
        };
        if !self.mtp || plan.mode != RankLocalMode::Decode {
            return Ok(false);
        }
        // The spans that stay in the continuation (not vacated).
        let mut survivors = 0;
        let deferring = self.continuation_defers_chunks();
        for ((rank, batch), phase) in self.ranks.iter().zip(&plan.ranks).zip(&plan.rank_modes) {
            let vacant = rank.slots.iter().any(|slot| slot.request.is_none());
            // A resident request still in prefill takes the next step, unless the next
            // pass defers its continued chunk or holds a long request's chunk back.
            let prefilling = rank.slots.iter().filter_map(|slot| slot.request.as_ref())
                .any(|request| self.prefill_takes_next_pass(request));
            if (vacant && !rank.waiting.is_empty() && !held) || (prefilling && !deferring)
                || matches!(phase, Some(Phase::Prefill))
            {
                return Ok(false);
            }
            for span in &batch.sequences {
                let request = rank.slots[span.slot.index]
                    .request.as_ref().expect("pending step retains its slot");
                // A finishing request leaves the continuation (vacated):
                // nothing it would need there (rows, room, sampling) can end it.
                if self.continue_finishing && request.finishing.is_some() && !request.cancelled {
                    continue;
                }
                survivors += 1;
                // R3 9.36: wider spans are host-staged for now (their lookup drafts
                // depend on what the producer commits).
                if self.verify_rows != 2
                    || span.tokens.len() != 2 || !span.sample || request.cancelled || request.finishing.is_some()
                    // P2.3 (E2): without verify_continue_stop_ids a request with stop
                    // ids ends the continuation, as before E2.
                    || (!self.continue_stop_ids && !request.stops.is_empty())
                    || self.sampling_blocks_continuation(request)
                    || needs_prefill(request)
                    || (!self.continue_near_max && request.generated + 4 > request.max_output)
                    || span.positions.start + 4 > self.context_limit(request)
                {
                    return Ok(false);
                }
            }
        }
        // A continuation that would vacate every span is an empty step;
        // the planner plans none, so nothing is granted. Nor while some owner's residents may
        // outgrow its long region: the next completion retracts some of them first.
        Ok(survivors > 0 && self.continuation_keeps_geometry(plan) && !self.long_over())
    }

    /// Every condition
    /// that keeps `continuation_allowed` from granting `producer`, without stopping at
    /// the first (empty exactly when it grants). Read-only; nothing calls it unless the
    /// diagnostic asks.
    pub fn continuation_blockers(&self, producer: StepId) -> Result<Vec<&'static str>> {
        self.continuation_blockers_held(producer, false)
    }

    /// As [`Self::continuation_blockers`] for [`Self::verify_continuation_held`].
    pub fn continuation_blockers_held(&self, producer: StepId, prefill_held: bool) -> Result<Vec<&'static str>> {
        let held = self.continue_held && prefill_held;
        let pending = self.step(producer)?;
        if !pending.dispatched {
            return Err(ScheduleError::NotDispatched);
        }
        let mut found = std::collections::BTreeSet::new();
        let PreparedPlan::RankLocal(plan) = &pending.plan else {
            return Ok(vec!["not_rank_local"]);
        };
        if !self.mtp {
            found.insert("no_mtp");
        }
        if plan.mode != RankLocalMode::Decode {
            found.insert("not_decode");
        }
        if !found.is_empty() {
            return Ok(found.into_iter().collect());
        }
        let mut survivors = 0;
        let deferring = self.continuation_defers_chunks();
        for ((rank, batch), phase) in self.ranks.iter().zip(&plan.ranks).zip(&plan.rank_modes) {
            let vacant = rank.slots.iter().any(|slot| slot.request.is_none());
            if vacant && !rank.waiting.is_empty() && !held {
                found.insert("vacant_slot_with_waiting");
            }
            if !deferring && rank.slots.iter().filter_map(|slot| slot.request.as_ref())
                .any(|request| self.prefill_takes_next_pass(request))
            {
                found.insert("resident_prefilling");
            }
            if matches!(phase, Some(Phase::Prefill)) {
                found.insert("prefill_rank");
            }
            for span in &batch.sequences {
                let request = rank.slots[span.slot.index]
                    .request.as_ref().expect("pending step retains its slot");
                if self.continue_finishing && request.finishing.is_some() && !request.cancelled {
                    continue;
                }
                survivors += 1;
                for (blocked, reason) in [
                    (self.verify_rows != 2, "verify_rows"),
                    (span.tokens.len() != 2 || !span.sample, "span_shape"),
                    (request.cancelled, "cancelled"),
                    (request.finishing.is_some(), "finishing"),
                    (!self.continue_stop_ids && !request.stops.is_empty(), "stop_ids"),
                    (self.sampling_blocks_continuation(request), "sampling"),
                    (needs_prefill(request), "span_needs_prefill"),
                    (!self.continue_near_max && request.generated + 4 > request.max_output, "near_max_output"),
                    (span.positions.start + 4 > self.context_limit(request), "near_max_context"),
                ] {
                    if blocked {
                        found.insert(reason);
                    }
                }
            }
        }
        if survivors == 0 {
            found.insert("all_finishing");
        }
        if !self.continuation_keeps_geometry(plan) {
            found.insert("geometry_change");
        }
        if self.long_over() {
            found.insert("long_region");
        }
        Ok(found.into_iter().collect())
    }

    /// The caller has issued the successor to all eight ranks. Validate and
    /// publish the producer before installing that still-private successor.
    pub fn complete_with_decode_future(
        &mut self, future: &DecodeFuture, ranks: &[RankCompletion; DP_OWNERS],
    ) -> Result<(Vec<RequestEvent>, Arc<RankLocalStepPlan>)> {
        if self.decode_future(future.producer)?.as_ref() != Some(future) {
            return Err(ScheduleError::WrongStep);
        }
        let PreparedPlan::RankLocal(producer) = &self.step(future.producer)?.plan else {
            return Err(ScheduleError::WrongStep);
        };
        let next = Arc::new(future.resolve(producer, ranks, self.config.max_context)?);
        let events = self.complete_step_at(future.producer, ranks, false)?;
        self.set_pending(PreparedPlan::RankLocal(Arc::clone(&next)));
        self.mark_dispatched(future.step)?;
        Ok((events, next))
    }

    pub fn complete_step(
        &mut self,
        id: StepId,
        ranks: &[RankCompletion; DP_OWNERS],
    ) -> Result<Vec<RequestEvent>> {
        self.complete_step_at(id, ranks, true)
    }

    /// [`Self::complete_step`]; without `may_retract` (a completion whose successor the workers
    /// already run: a decode or prefill future) the long-region retraction waits for the next
    /// completion, as with a continuation granted.
    fn complete_step_at(
        &mut self,
        id: StepId,
        ranks: &[RankCompletion; DP_OWNERS],
        may_retract: bool,
    ) -> Result<Vec<RequestEvent>> {
        let pending = self.step(id)?;
        // R2 E-19: a producer with a future completes only through
        // `complete_with_prefill_future`.
        if self.future.is_some() {
            return Err(ScheduleError::WrongStep);
        }
        if !pending.dispatched {
            return Err(ScheduleError::NotDispatched);
        }
        // Check all owners before changing any cursor or releasing any slot.
        for (owner, (rank, batch)) in ranks.iter().zip(pending.plan.ranks()).enumerate() {
            if rank.step != id
                || rank.owner != owner
                || rank.sequences.len() != batch.sequences.len()
            {
                return Err(ScheduleError::InvalidCompletion);
            }
            let phase = pending.plan.phase(owner);
            for (index, (done, span)) in rank.sequences.iter().zip(&batch.sequences).enumerate() {
                let verify = span.verify(phase);
                if done.request != span.request
                    || done.slot != span.slot
                    || done.positions != span.positions
                    || done.sampled_token.is_some() != span.sample
                    || done.sampled_token.is_some_and(|token| !valid_token(token))
                    || (verify && !self.mtp)
                    || done.accepted.len() > if verify { span.tokens.len() - 1 } else { 0 }
                    || done.accepted.iter().zip(&batch.tokens[span.tokens.start..span.tokens.end][1..])
                        .any(|(accepted, draft)| accepted != draft)
                    || done.draft.is_some_and(|token| !self.mtp || !span.sample || !valid_token(token))
                    || !logprobs_match(done, batch.span_sampling(index))
                    // D3: a grammar request's verify span (only `verify_continue_grammar`
                    // plans one) rejects its placeholder and repeats the bonus as the next one.
                    || (verify && batch.span_sampling(index).is_some_and(|sampling| sampling.grammar)
                        && (!done.accepted.is_empty() || done.draft != done.sampled_token))
                {
                    return Err(ScheduleError::InvalidCompletion);
                }
            }
        }
        let plan = self.pending.take().expect("step was checked").plan;
        // P2.3 (E2): the workers already run this step's continuation; a request
        // that finishes here keeps its slot through it.
        let continued = self.continuation_granted == Some(id);
        if continued {
            self.continuation_granted = None;
        }
        let (continue_grammar, sampled_drafts, penalty_drafts) = (self.continue_grammar, self.sampled_drafts, self.penalty_drafts);
        let keep_outputs = self.long_region_pages > 0;
        let lookup_drafts = self.verify_rows > 2;
        let mut events = Vec::new();
        for (owner, (rank, batch)) in ranks.iter().zip(plan.ranks()).enumerate() {
            let phase = plan.phase(owner);
            for (done, span) in rank.sequences.iter().zip(&batch.sequences) {
                let slot = &mut self.ranks[owner].slots[span.slot.index];
                let request = slot
                    .request
                    .as_mut()
                    .expect("pending step retains its slot");
                if let Some(finish) = request.finishing {
                    // The continuation's extra step for a request that already
                    // finished: drop its tokens and release the slot now.
                    events.push(RequestEvent {
                        request: request.id, slot: Some(span.slot), token: None, finish: Some(finish), release: true,
                    });
                    slot.request = None;
                    continue;
                }
                let end = done.committed_end(span, phase);
                let prompt = request.prompt.len();
                self.prefilled[owner] += end.min(prompt).saturating_sub(request.position.min(prompt)) as u64;
                request.position = end;
                if request.cancelled {
                    continue;
                }
                // P2.1c: a sampled request's NextN draft continues its draws only when
                // the workers' verify graph draws them (`sampled_drafts`; logit bias too;
                // penalties per position with `penalty_drafts`; a grammar's mask follows
                // commits only). D3: a grammar request keeps its placeholder draft (the
                // workers reject it) with `verify_continue_grammar`.
                let drafts = request.sampling.as_ref().is_none_or(|sampling| {
                    (continue_grammar && sampling.grammar_only())
                        || (sampled_drafts && !sampling.grammar && (penalty_drafts || !sampling.penalizes()))
                });
                request.draft = done.draft.filter(|_| drafts);
                // Accepted drafts first, then the bonus token; stop at a finish.
                let mut finished = false;
                for token in done.accepted.iter().copied().chain(done.sampled_token) {
                    // The `pro_stop::Progress::commit` rule: a stop id once the
                    // minimum is met, before the length limit.
                    let stop = request.generated >= request.min_output && request.stops.contains(token as u32);
                    request.generated += 1;
                    request.next_input = Some(token);
                    if keep_outputs {
                        request.outputs.push(token);
                    }
                    // Before its first commit the prompt is still the one submitted (a
                    // retraction appends committed tokens only).
                    if lookup_drafts && request.lookup.is_none() {
                        request.lookup = Some(crate::pro_lookup_draft::LookupHistory::new(&request.prompt));
                    }
                    if let Some(lookup) = request.lookup.as_mut() {
                        lookup.push(token);
                    }
                    let finish = if stop {
                        Some(Finish::Stop)
                    } else if request.generated == request.max_output {
                        Some(Finish::Length)
                    } else {
                        None
                    };
                    events.push(RequestEvent {
                        request: request.id,
                        // P2.3 (E2): a finish inside a continued step keeps its slot
                        // (released by the continuation's completion).
                        slot: if finish.is_some() && continued { None } else { Some(span.slot) },
                        token: Some(token),
                        finish,
                        release: false,
                    });
                    if finish.is_some() {
                        finished = true;
                        break;
                    }
                }
                if finished && continued {
                    // The workers' continuation feeds the device's bonus and draft.
                    request.finishing = events.last().and_then(|event| event.finish);
                    request.next_input = done.sampled_token;
                } else if finished {
                    slot.request = None;
                }
            }
        }
        if self.prefill_aging.is_some() {
            // The aged order moves with every prefilled row.
            for owner in 0..DP_OWNERS {
                self.order_waiting(owner);
            }
        }
        events.extend(self.retire_cancelled());
        if !continued && may_retract {
            events.extend(self.retract_over_owners());
        }
        Ok(events)
    }

    /// R2 E-19: whether the successor of the dispatched full-prefill
    /// `producer` can be planned before `producer` completes. On every rank
    /// `producer` prefills one whole 8192 prompt, nothing else on that rank
    /// still needs prefill or is cancelled, and a queued 8192 prompt meets a
    /// vacant slot: the next pass then admits that prompt into the same slot
    /// and prefills it whatever `producer` samples (a finish in `producer`
    /// frees a slot only after this successor was planned).
    pub(crate) fn prefill_future_eligible(&self, producer: StepId) -> Result<bool> {
        let pending = self.step(producer)?;
        if !pending.dispatched {
            return Err(ScheduleError::NotDispatched);
        }
        // With `full_wave_decode_every` the pass after enough prefill passes in a row decodes:
        // it is planned after the producer completes, as an ordinary pass.
        if self.future.is_some() || self.long_over() || self.full_wave_yields()
            || !matches!(self.prefill_shape, PrefillShape::Full8192 | PrefillShape::Full8192WithPacked)
        {
            return Ok(false);
        }
        let PreparedPlan::RankLocal(plan) = &pending.plan else {
            return Ok(false);
        };
        if plan.mode != RankLocalMode::Prefill {
            return Ok(false);
        }
        for ((rank, batch), phase) in self.ranks.iter().zip(&plan.ranks).zip(&plan.rank_modes) {
            let [span] = batch.sequences.as_slice() else {
                return Ok(false);
            };
            if *phase != Some(Phase::Prefill) || span.positions != (0..FULL_PREFILL_PROMPT) || !span.sample
                || !rank.waiting.front().is_some_and(|request| request.prompt.len() == FULL_PREFILL_PROMPT)
            {
                return Ok(false);
            }
            let mut vacant = false;
            for (index, slot) in rank.slots.iter().enumerate() {
                match &slot.request {
                    None => vacant = true,
                    Some(request) if request.cancelled || (index != span.slot.index && needs_prefill(request)) => {
                        return Ok(false);
                    }
                    Some(_) => {}
                }
            }
            if !vacant {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// R2 E-19: run one planning pass (`plan`) as if the dispatched
    /// `producer` had completed its prefill: its requests sit at their prompt
    /// ends while `plan` runs, which is all a prefill pass reads of them. The
    /// step `plan` prepares must prefill a whole 8192 prompt on every rank; it
    /// becomes the dispatched private future of `producer`. `plan` returns
    /// `None` without changing anything when it would not plan that step.
    pub(crate) fn plan_prefill_future(
        &mut self,
        producer: StepId,
        plan: impl FnOnce(&mut Self) -> Result<Option<Arc<RankLocalStepPlan>>>,
    ) -> Result<Option<Arc<RankLocalStepPlan>>> {
        if !self.prefill_future_eligible(producer)? {
            return Ok(None);
        }
        let pending = self.pending.take().expect("producer was checked");
        let spans: Vec<(usize, usize, Range<usize>)> = pending.plan.ranks().iter().enumerate()
            .flat_map(|(owner, batch)| batch.sequences.iter().map(move |span| (owner, span.slot.index, span.positions.clone())))
            .collect();
        for (owner, index, positions) in &spans {
            self.ranks[*owner].slots[*index].request.as_mut().expect("pending step retains its slot").position = positions.end;
        }
        let planned = plan(self);
        for (owner, index, positions) in &spans {
            self.ranks[*owner].slots[*index].request.as_mut().expect("pending step retains its slot").position = positions.start;
        }
        let future = std::mem::replace(&mut self.pending, Some(pending));
        match (planned, future) {
            (Ok(None), None) => Ok(None),
            (Ok(Some(next)), Some(mut future)) if future.plan.id() == next.id && full_prefill_successor(&next) => {
                future.dispatched = true;
                self.future = Some(future);
                Ok(Some(next))
            }
            // Admission already moved queued requests into slots.
            (planned, _) => {
                self.poisoned = true;
                planned.and(Err(ScheduleError::WrongStep))
            }
        }
    }

    /// R2 E-19: complete `producer` and install its future, which the caller
    /// has already issued to all eight ranks, as the dispatched pending step.
    pub fn complete_with_prefill_future(
        &mut self,
        producer: StepId,
        ranks: &[RankCompletion; DP_OWNERS],
    ) -> Result<(Vec<RequestEvent>, Arc<RankLocalStepPlan>)> {
        self.check_healthy()?;
        let future = self.future.take().ok_or(ScheduleError::WrongStep)?;
        let PreparedPlan::RankLocal(next) = &future.plan else {
            unreachable!("a prefill future is rank-local");
        };
        let next = Arc::clone(next);
        match self.complete_step_at(producer, ranks, false) {
            Ok(events) => {
                self.pending = Some(future);
                Ok((events, next))
            }
            Err(error) => {
                self.future = Some(future);
                Err(error)
            }
        }
    }

    fn check_healthy(&self) -> Result<()> {
        if self.poisoned {
            Err(ScheduleError::Poisoned)
        } else {
            Ok(())
        }
    }

    fn step(&self, id: StepId) -> Result<&InFlight> {
        self.check_healthy()?;
        self.pending
            .as_ref()
            .filter(|pending| pending.plan.id() == id)
            .ok_or(ScheduleError::WrongStep)
    }

    fn next_step_id(&self) -> Result<StepId> {
        self.check_healthy()?;
        if self.pending.is_some() {
            return Err(ScheduleError::InFlight);
        }
        Ok(StepId {
            epoch: self.epoch,
            ordinal: next_counter(self.step_ordinal)?,
        })
    }

    fn set_pending(&mut self, plan: PreparedPlan) {
        self.step_ordinal = plan.id().ordinal;
        self.pending = Some(InFlight {
            plan,
            dispatched: false,
        });
    }

    fn prefill_admission_limit(&self, owner: usize) -> usize {
        let rank = &self.ranks[owner];
        // The starvation lane's promoted request takes a slot and none of the rows the others'
        // admission counts, whether it waits at the front or its prompt runs.
        let lane = self.lane_request(owner);
        let ahead = usize::from(lane.is_some() && rank.waiting.front().map(|req| req.id) == lane);
        let mut budget = if self.prefill_shape == PrefillShape::Full8192WithPacked
            && rank.waiting.get(ahead).is_some_and(|req| req.prompt.len() != FULL_PREFILL_PROMPT)
        {
            self.variable_rows
        } else {
            self.config.prefill_tokens_per_owner
        };
        let mut vacant = 0;
        for slot in &rank.slots {
            if let Some(req) = &slot.request {
                if lane != Some(req.id) {
                    budget = budget.saturating_sub(self.chunk_rows(req.prompt.len().saturating_sub(req.position)));
                }
            } else {
                vacant += 1;
            }
        }
        if vacant < ahead {
            return 0;
        }
        ahead + rank.waiting
            .iter()
            .skip(ahead)
            .take(vacant - ahead)
            .take_while(|request| {
                if budget == 0 || (self.prefill_shape == PrefillShape::Full8192WithPacked
                    && request.prompt.len() == FULL_PREFILL_PROMPT && budget != FULL_PREFILL_PROMPT)
                {
                    return false;
                }
                budget = budget.saturating_sub(self.chunk_rows(request.prompt.len()));
                true
            })
            .count()
    }

    /// Rows `remaining` prompt tokens take in the variable chunks: a last
    /// chunk is padded up to its bucket with `tail_padding`.
    fn chunk_rows(&self, remaining: usize) -> usize {
        if self.whole_spans || self.unpadded_tails {
            // P1's 128-row share of a longer prompt; a tail at its real rows.
            return remaining.min(MAX_PACKED_BF16_PREFILL_ROWS);
        }
        if self.tail_padding && self.variable_rows > MAX_PACKED_BF16_PREFILL_ROWS
            && remaining > MAX_PACKED_BF16_PREFILL_ROWS
        {
            // P1: a longer prompt shares an owner's 1024 rows one 128-row chunk at a time.
            MAX_PACKED_BF16_PREFILL_ROWS
        } else if self.tail_padding && (1..self.variable_rows).contains(&remaining) {
            self.tail_buckets().find(|&rows| rows >= remaining).unwrap_or(remaining)
        } else {
            remaining
        }
    }

    /// Row buckets a padded tail may take: {1, 8, 64, 128}, plus 1024 with
    /// 1024 variable rows (V5).
    fn tail_buckets(&self) -> impl Iterator<Item = usize> + use<> {
        let limit = self.variable_rows;
        // With the span buckets a tail pads to at most 512 rows (a longer one
        // splits a 512-row chunk off), never to 1024.
        let buckets = self.span_buckets;
        [1, 8, 64, MAX_PACKED_BF16_PREFILL_ROWS, SPAN_BUCKET_ROWS_256, SPAN_BUCKET_ROWS_512, WIDE_PACKED_BF16_PREFILL_ROWS]
            .into_iter()
            .filter(move |&rows| rows <= limit)
            .filter(move |&rows| if buckets {
                rows <= SPAN_BUCKET_ROWS_512
            } else {
                !matches!(rows, SPAN_BUCKET_ROWS_256 | SPAN_BUCKET_ROWS_512)
            })
    }

    /// Row counts an unpadded variable chunk may take, largest first.
    fn chunk_buckets(&self) -> &'static [usize] {
        if self.span_buckets {
            &[WIDE_PACKED_BF16_PREFILL_ROWS, SPAN_BUCKET_ROWS_512, SPAN_BUCKET_ROWS_256, MAX_PACKED_BF16_PREFILL_ROWS, 64, 8, 1]
        } else {
            &[WIDE_PACKED_BF16_PREFILL_ROWS, MAX_PACKED_BF16_PREFILL_ROWS, 64, 8, 1]
        }
    }

    fn admit(&mut self, limits: [usize; DP_OWNERS]) -> Result<()> {
        for (rank, limit) in self.ranks.iter().zip(limits) {
            if rank
                .slots
                .iter()
                .filter(|slot| slot.request.is_none())
                .take(rank.waiting.len().min(limit))
                .any(|slot| slot.generation == u64::MAX)
            {
                return Err(ScheduleError::CounterExhausted);
            }
        }
        self.admissions.clear();
        self.new_token_ratio = (self.new_token_ratio - NEW_TOKEN_RATIO_DECAY).max(NEW_TOKEN_RATIO_MIN);
        let counts: [usize; DP_OWNERS] = std::array::from_fn(|owner| self.admissible(owner, limits[owner], true));
        for (owner, (rank, count)) in self.ranks.iter_mut().zip(counts).enumerate() {
            for _ in 0..count {
                let request = rank.waiting.pop_front().ok_or(ScheduleError::UnknownRequest)?;
                self.admissions.push(Admission {
                    owner,
                    request: request.id,
                    wait_ms: self.clock_ns.saturating_sub(request.queued_ns) / 1_000_000,
                    uncached_rows: request.prompt.len() - request.position,
                    lane: self.lanes[owner].promoted == Some(request.id),
                });
                // The first vacant slot, or a retracted request's own while it is vacant.
                let index = request.preferred_slot
                    .filter(|&index| rank.slots.get(index).is_some_and(|slot| slot.request.is_none()))
                    .or_else(|| rank.slots.iter().position(|slot| slot.request.is_none()))
                    .ok_or(ScheduleError::UnknownRequest)?;
                let slot = &mut rank.slots[index];
                slot.generation += 1;
                slot.request = Some(request);
            }
        }
        Ok(())
    }

    /// How many requests at the front of `owner`'s queue an admission with `limit` takes, in
    /// queue order: at most its free slots and `limit`. Long geometry: the queue front waits
    /// while the owner's long region cannot hold the long pages its prompt reaches plus the
    /// estimate of what it decodes, beside the residents' pages and estimates (the queue keeps
    /// its order); a request within the short context needs none. With `stop_at_pending`,
    /// also a front request still waiting for its prefix-cache match ([`Self::defer_to_match`]).
    fn admissible(&self, owner: usize, limit: usize, stop_at_pending: bool) -> usize {
        let rank = &self.ranks[owner];
        let need = |request: &Request| self.long_need(request);
        let mut reserved: usize = rank.slots.iter()
            .filter_map(|slot| slot.request.as_ref())
            .map(need)
            .sum();
        let free = rank.slots.iter().filter(|slot| slot.request.is_none()).count();
        let mut count = 0;
        for request in rank.waiting.iter().take(free.min(limit)) {
            if reserved + need(request) > self.long_region_pages || (stop_at_pending && request.match_pending) {
                break;
            }
            reserved += need(request);
            count += 1;
        }
        count
    }

    fn plan_rank(&self, owner: usize, phase: Phase) -> RankBatch {
        let mut batch = RankBatch::default();
        let mut budget = self.config.prefill_tokens_per_owner;
        // The starvation lane's promoted request is planned last: the others take what it does
        // not keep ahead of them, and it takes what they leave.
        let lane = self.lane_request(owner).filter(|_| phase == Phase::Prefill);
        let mut active: Vec<_> = self.ranks[owner]
            .slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                slot.request
                    .as_ref()
                    .map(|req| (slot.key(owner, index), req))
            })
            .collect();
        if phase == Phase::Prefill {
            if self.shortest_prefill_first {
                match self.prefill_aging {
                    None => active.sort_by_key(|(_, req)| (lane == Some(req.id), prefill_work(req))),
                    Some(factor) => {
                        let (prefilled, grace) = (self.prefilled[owner], self.prefill_aging_grace);
                        active.sort_by(|(_, a), (_, b)| {
                            (lane == Some(a.id)).cmp(&(lane == Some(b.id)))
                                .then_with(|| aged_order(a, b, prefilled, factor, grace))
                        });
                    }
                }
            } else {
                active.sort_by_key(|(_, req)| req.id.ordinal);
            }
        }
        // Long prefill limit: a held long request takes no chunk in this pass.
        let ready = |req: &Request| needs_prefill(req) && !(self.long_prefill_held && long_prompt(req));
        if self.prefill_shape == PrefillShape::Full8192WithPacked && phase == Phase::Prefill
            && active.iter().find(|(_, req)| ready(req))
                .is_some_and(|(_, req)| req.prompt.len() != FULL_PREFILL_PROMPT)
        {
            budget = self.variable_rows;
        }
        // With 1024 variable rows a tail of 129-1023 rows pads to a whole
        // 1024-row chunk only when no other prompt on this owner needs prefill;
        // otherwise it takes a 128-row chunk and leaves the rest of the budget to them.
        let prefilling = active.iter().filter(|(_, req)| ready(req)).count();
        // Long prefill blocks: in a varlen pass the step's long block takes its chunk's rows
        // whatever the 2048-row budget, and the other spans share what the block leaves, at most
        // that budget.
        let long_block = (phase == Phase::Prefill && self.prefill_shape == PrefillShape::Full8192WithPacked
            && budget == self.variable_rows)
            .then(|| self.long_block(&active, ready))
            .flatten();
        if let Some((_, rows)) = long_block {
            budget = budget.min(self.long_rows - rows);
        }
        let shortest_first = phase == Phase::Prefill && self.shortest_prefill_first;
        if shortest_first && !self.prefill_chunk_sharing {
            keep_started_chunk(&mut active, budget, |req| ready(req) && long_block.is_none_or(|(id, _)| id != req.id));
        }
        // Chunk sharing: the rows the oldest started prefill keeps from the shorter prompts
        // planned before it, until it is planned.
        let mut reserve = (shortest_first && self.prefill_chunk_sharing)
            .then(|| started_chunk_reserve(&active, |req| ready(req) && lane != Some(req.id)
                && long_block.is_none_or(|(id, _)| id != req.id)))
            .flatten();
        let mut lane_reserve = active.iter()
            .find(|(_, req)| lane == Some(req.id) && ready(req) && long_block.is_none_or(|(id, _)| id != req.id))
            .map_or(0, |(_, req)| (req.prompt.len() - req.position).min(self.lanes[owner].rows_ahead()));
        for (slot, req) in active {
            let position = req.position;
            let mut verify_span = Vec::new();
            let mut pad = 0;
            if reserve.is_some_and(|(id, _)| id == req.id) {
                reserve = None;
            }
            if lane == Some(req.id) {
                lane_reserve = 0;
            }
            // What this request may take of the pass's budget: all of it, but for a prompt
            // planned before the started one, the budget less that prompt's reserve, and before
            // the starvation lane's, less the rows that one takes ahead.
            let cap = budget.saturating_sub(lane_reserve + reserve.map_or(0, |(_, rows)| rows));
            let (tokens, sample) = match phase {
                Phase::Prefill if long_block.is_some_and(|(id, _)| id == req.id) => {
                    // Whole span, unpadded: the varlen block takes any width.
                    let (_, count) = long_block.expect("matched above");
                    (&req.prompt[position..position + count], position + count == req.prompt.len())
                }
                Phase::Prefill if position < req.prompt.len() && cap > 0 && ready(req) => {
                    let count = (req.prompt.len() - position).min(cap);
                    let pack_variable = self.prefill_shape == PrefillShape::Full8192WithPacked
                        && budget <= self.variable_rows;
                    if pack_variable && req.prompt.len() == FULL_PREFILL_PROMPT {
                        break;
                    }
                    // The prompt's last chunk takes the smallest bucket that
                    // covers it, when the budget and the context leave room for it.
                    let remaining = req.prompt.len() - position;
                    // With 1024 variable rows a longer tail takes a whole 1024-row chunk
                    // when the owner's budget is still untouched (V5).
                    let padded = (self.tail_padding && !self.whole_spans && pack_variable && remaining < self.variable_rows)
                        .then(|| self.tail_buckets().find(|&rows| rows >= remaining))
                        .flatten()
                        .filter(|&rows| rows <= MAX_PACKED_BF16_PREFILL_ROWS || prefilling == 1 || self.span_buckets)
                        .filter(|&rows| rows > remaining && rows <= cap && position + rows <= self.context_limit(req));
                    let count = if self.whole_spans && pack_variable {
                        // The varlen block takes any span width: the remaining rows, unpadded.
                        count
                    } else if let Some(rows) = padded {
                        // A padded wide chunk's compressors finish C4 windows over its real
                        // rows only; the wide packed path takes up to 128 of them or exactly
                        // 256, so a longer tail goes in two padded chunks.
                        let real = if rows == WIDE_PACKED_BF16_PREFILL_ROWS {
                            remaining.min(padded_wide_real_rows(position))
                        } else {
                            remaining
                        };
                        // D5a: the same real rows (so the same cut), no padding rows.
                        pad = if self.unpadded_tails { 0 } else { rows - real };
                        real
                    } else if self.prefill_shape == PrefillShape::Packed || pack_variable {
                        self.chunk_buckets().iter().copied()
                            .find(|&rows| rows <= count && packed_prefill_span_supported(rows, if pack_variable {
                                self.variable_rows
                            } else {
                                self.config.prefill_tokens_per_owner
                            }))
                            .expect("eligible prefill has at least one row")
                    } else {
                        count
                    };
                    // A wide rank can feed the packed FFN either one M1024 span
                    // or a smaller aggregate of at most 128 rows.
                    if self.prefill_shape == PrefillShape::Packed
                        && budget == WIDE_PACKED_BF16_PREFILL_ROWS
                        && count < WIDE_PACKED_BF16_PREFILL_ROWS
                    {
                        budget = MAX_PACKED_BF16_PREFILL_ROWS;
                    }
                    budget -= count + pad;
                    (
                        &req.prompt[position..position + count],
                        position + count == req.prompt.len(),
                    )
                }
                Phase::Prefill => continue,
                // A decode step skips requests still in prefill or
                // without their first token yet.
                Phase::Decode if needs_prefill(req) || req.next_input.is_none() => continue,
                Phase::Decode => {
                    let next = req.next_input.as_ref().expect("prefill sampled a token");
                    // R2 D: verify the NextN draft when both tokens fit.
                    // With `continue_near_max` also when one token fits only.
                    // Long geometry: a long request verifies its draft in the long verify graph too.
                    match req.draft.filter(|_| self.mtp && self.verify_drafts
                        && (self.continue_near_max || req.generated + 2 <= req.max_output)
                        && position + 2 <= self.context_limit(req))
                    {
                        Some(draft) => {
                            verify_span.extend([*next, draft]);
                            // R3 9.36: lookup drafts fill the rows that still fit.
                            let room = self.verify_rows
                                .min(req.max_output - req.generated)
                                .min(self.context_limit(req) - position);
                            if let Some(lookup) = req.lookup.as_ref().filter(|_| room > 2) {
                                verify_span.extend(lookup.drafts(&[draft], room - 2));
                            }
                            (&verify_span[..], true)
                        }
                        None => (std::slice::from_ref(next), true),
                    }
                }
            };
            let offset = batch.tokens.len();
            batch.tokens.extend_from_slice(tokens);
            // Padding rows (token 0) past the real ones; positions
            // cover the real rows only.
            batch.tokens.resize(batch.tokens.len() + pad, self.padding_token);
            batch.sequences.push(SequenceSpan {
                request: req.id,
                slot,
                tokens: offset..batch.tokens.len(),
                positions: position..position + tokens.len(),
                sample,
            });
            batch.sampling.push(req.sampling.clone().filter(|_| sample));
        }
        if !batch.has_sampling() {
            batch.sampling.clear();
        }
        batch
    }

    fn retire_cancelled(&mut self) -> Vec<RequestEvent> {
        let mut events = Vec::new();
        for (owner, rank) in self.ranks.iter_mut().enumerate() {
            for (index, slot) in rank.slots.iter_mut().enumerate() {
                if slot.request.as_ref().is_some_and(|req| req.cancelled) {
                    let request = slot.request.take().expect("cancelled request was present");
                    let key = slot.retired_key(owner, index, &request);
                    self.unstarted_cancellations += u64::from(key.is_none());
                    events.push(cancel_event(request.id, key));
                }
            }
        }
        events
    }
}

impl Slot {
    fn key(&self, owner: usize, index: usize) -> SlotId {
        SlotId {
            owner,
            index,
            generation: self.generation,
        }
    }

    /// The slot the workers retire when `request` leaves this one: none while the request
    /// has run no step here (admitted, its first prefill chunk not committed yet), since no
    /// worker holds this generation then. The slot is free either way; its next admission
    /// takes a higher generation.
    fn retired_key(&self, owner: usize, index: usize, request: &Request) -> Option<SlotId> {
        (!unstarted(request)).then(|| self.key(owner, index))
    }
}

/// R2 E-19: the shape of a prefill future: one whole 8192 prompt per rank.
fn full_prefill_successor(plan: &RankLocalStepPlan) -> bool {
    plan.mode == RankLocalMode::Prefill
        && plan.rank_modes.iter().all(|phase| *phase == Some(Phase::Prefill))
        && plan.ranks.iter().all(|batch| matches!(batch.sequences.as_slice(),
            [span] if span.positions == (0..FULL_PREFILL_PROMPT) && span.sample))
}

fn needs_prefill(request: &Request) -> bool {
    request.position < request.prompt.len()
}

/// Shortest prefill first's order: the prompt rows still to prefill (past the matched prefix
/// while waiting, or past what the owner's tree last reported for a request still waiting for
/// its match; past the prefilled position when resident; at least 1), then arrival.
fn prefill_work(request: &Request) -> (usize, u64) {
    let done = if request.match_pending { request.waiting_hit } else { request.position };
    (request.prompt.len().saturating_sub(done).max(1), request.id.ordinal)
}

/// [`prefill_work`] aged as SGLang's `_prefill_rank`: the rows still to prefill less `factor`
/// times the rows the owner prefilled since the request arrived (the owner's count is
/// `prefilled` now) beyond the first `grace`, then arrival.
fn aged_order(a: &Request, b: &Request, prefilled: u64, factor: f64, grace: u64) -> std::cmp::Ordering {
    let rank = |request: &Request| {
        let (work, ordinal) = prefill_work(request);
        let waited = prefilled.saturating_sub(request.prefilled_at_arrival).saturating_sub(grace);
        (work as f64 - factor * waited as f64, ordinal)
    };
    let ((x, i), (y, j)) = (rank(a), rank(b));
    x.total_cmp(&y).then(i.cmp(&j))
}

/// Shortest prefill first without [`ProScheduler::enable_prefill_chunk_sharing`], on a prefill
/// pass's residents in [`prefill_work`] order: the oldest started prefill (a chunk of it ran) that
/// `planned` takes from the pass's `budget` moves ahead of the shorter prompts that would leave it
/// fewer than `min(its remaining rows, 128)` rows, so it keeps one chunk a pass.
fn keep_started_chunk(active: &mut Vec<(SlotId, &Request)>, budget: usize, planned: impl Fn(&Request) -> bool) {
    let Some(from) = active.iter().enumerate()
        .filter(|(_, (_, req))| planned(req) && needs_prefill(req) && req.position > req.prefill_start)
        .min_by_key(|(_, (_, req))| req.id.ordinal)
        .map(|(index, _)| index)
    else {
        return;
    };
    let started = active[from].1;
    let keep = (started.prompt.len() - started.position).min(MAX_PACKED_BF16_PREFILL_ROWS);
    let mut used = 0usize;
    let mut to = from;
    for (index, (_, req)) in active[..from].iter().enumerate() {
        if !planned(req) || !needs_prefill(req) {
            continue;
        }
        used += req.prompt.len() - req.position;
        if used + keep > budget {
            to = index;
            break;
        }
    }
    let entry = active.remove(from);
    active.insert(to, entry);
}

/// With [`ProScheduler::enable_prefill_chunk_sharing`], on a prefill pass's residents in
/// [`prefill_work`] order: the oldest started prefill (a chunk of it ran) that `planned` takes
/// from the pass, and the rows it keeps from the shorter prompts planned before it, `min(its
/// remaining rows, 128)`. Those prompts take the rest of the budget, in chunks when they do not
/// fit whole, and the started one what they leave. SGLang's chunked request keeps what the shorter
/// waiting requests leave of its 8192-row chunk (at least a page), and those fit whole up to 7936
/// rows; in a 1024-row pass most shorter prompts do not fit whole, so they take chunks rather than
/// wait behind the started prompt until it ends.
fn started_chunk_reserve(active: &[(SlotId, &Request)], planned: impl Fn(&Request) -> bool) -> Option<(RequestId, usize)> {
    active.iter()
        .map(|(_, req)| *req)
        .filter(|req| planned(req) && needs_prefill(req) && req.position > req.prefill_start)
        .min_by_key(|req| req.id.ordinal)
        .map(|req| (req.id, (req.prompt.len() - req.position).min(MAX_PACKED_BF16_PREFILL_ROWS)))
}

/// Long geometry: a prompt past the short context (its prefill reaches the long region; the long
/// prefill limit and long blocks pace its chunks, and it stays with its owner).
fn long_prompt(request: &Request) -> bool {
    request.prompt.len() > crate::pro_geometry::SHORT_MAX_CONTEXT
}

/// A prefilling request that has run no chunk yet (its prefill still at its start).
fn unstarted(request: &Request) -> bool {
    needs_prefill(request) && request.position == request.prefill_start
}

pub(crate) fn global_token_offsets(ranks: &[RankBatch; DP_OWNERS]) -> [usize; DP_OWNERS + 1] {
    let mut offsets = [0; DP_OWNERS + 1];
    for (owner, rank) in ranks.iter().enumerate() {
        offsets[owner + 1] = offsets[owner] + rank.tokens.len();
    }
    offsets
}

fn next_counter(value: u64) -> Result<u64> {
    value.checked_add(1).ok_or(ScheduleError::CounterExhausted)
}

pub(crate) fn valid_token(token: i32) -> bool {
    (0..VOCAB_SIZE).contains(&token)
}

/// How many slot retirements among `events` (wire rows with `request`, `slot` and `finish`) name
/// no span of the committed step `plan` (its wire form): the same request at the same slot and
/// generation on the slot's owner. Inside a live verify episode the workers retire only spans of
/// the step they just committed (their episode cohort), so any other retirement has to wait until
/// the episode ends. A long-region retraction of a resident between its prefill chunks is one: it
/// holds a slot and pages on its owner but runs in no decode step of the episode.
pub fn retirements_outside_step(plan: &serde_json::Value, events: &[serde_json::Value]) -> usize {
    events.iter()
        .filter(|row| !row["slot"].is_null() && !row["finish"].is_null())
        .filter(|row| {
            let spans = row["slot"]["owner"].as_u64()
                .and_then(|owner| plan["ranks"].get(usize::try_from(owner).ok()?))
                .and_then(|batch| batch["sequences"].as_array());
            !spans.is_some_and(|spans| spans.iter().any(|span| span["request"] == row["request"] && span["slot"] == row["slot"]))
        })
        .count()
}

fn cancel_event(request: RequestId, slot: Option<SlotId>) -> RequestEvent {
    RequestEvent {
        request,
        slot,
        token: None,
        finish: Some(Finish::Cancelled),
        release: false,
    }
}

/// Fixed-recipe DP8 prefill admission layered on the rank-local planner.
#[path = "pro_prefill_delayer.rs"]
pub mod prefill_delayer;

#[cfg(test)]
#[path = "pro_schedule_tests.rs"]
mod tests;
