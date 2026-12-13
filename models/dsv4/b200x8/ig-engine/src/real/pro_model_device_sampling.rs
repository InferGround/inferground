//! Device sampling of TP8 head rows.
//!
//! The TP8 head leaves the BF16 logits of every global row in
//! `gathered_logits`, rank-major by vocabulary shard: shard `s` of global row
//! `g` starts at element `(s * global + g) * SHARD`. Rows a request samples
//! with parameters are drawn here with the shared kernels of
//! `dsv4pro-sampling-cuda` (FlashInfer 0.7.1), in SGLang `Sampler.forward`
//! order for the flashinfer backend: softmax with the row's temperature, then
//! joint top-k/top-p sampling, or top-k renorm -> top-p renorm -> min-p
//! sampling when a row of the window needs min-p. Every other row keeps the
//! head's argmax (the caller's), so a greedy row is unchanged in any step.
//! A request that asks for logprobs gets, for its committed token, the log
//! probability under the distribution it was drawn from and the most likely
//! tokens (SGLang: `log(probs)` after the transforms; a greedy request's
//! distribution is the plain softmax), clamped to the least finite float.
//!
//! A window of up to [`WINDOW`] consecutive local rows is gathered into one
//! contiguous BF16 block (one strided copy per shard), widened to FP32 and
//! sampled; the window's other rows are drawn too (as greedy rows of SGLang:
//! temperature 1, top-k 1) and ignored. Each row's Philox stream is a function
//! of (its seed, the produced token's position) only (`position_offset`).
//! Everything runs on the sampler's own stream after the logits are complete
//! on the device and returns once the samples are on the host.
use super::{DeviceBuf, ProOperatorOwner, Result, allocate};
use crate::pro_schedule::{
    DP_OWNERS, MASK_WORDS, MAX_LOGIT_BIAS, MAX_PLANNER_SLOTS_PER_OWNER, MAX_TOP_LOGPROBS, Phase, RankBatch, RequestId,
    SequenceSpan, SpanSampling, TokenLogprob,
};

pub(super) const VOCAB: usize = 129_280;
const SHARD: usize = VOCAB / DP_OWNERS;
/// Local rows one pass gathers and samples.
pub(super) const WINDOW: usize = 16;
const TOP: usize = MAX_TOP_LOGPROBS as usize;

/// One local head row to draw (or to keep, with its logprobs).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SampledRow {
    /// Local head row (rank-local order of the head pass).
    pub row: usize,
    /// The span of the rank's batch the row belongs to.
    pub span: usize,
    /// P2.1d: the span's slot and request (the slot's penalty state follows
    /// its request; a new request in the slot starts from zero).
    pub slot: usize,
    pub request: RequestId,
    pub sampling: SpanSampling,
    /// Absolute position of the token the row produces.
    pub position: u64,
    /// The head's argmax of the row: the token when the sampling does not draw.
    pub argmax: i32,
    /// P2.1d: the drawn token is committed (joins the slot's penalty state at
    /// once). An eager verify span's draft row is not: its token is committed
    /// only when the draft is accepted, and the caller then adds it
    /// ([`DeviceSampler::commit_penalties`]).
    pub commit: bool,
}

/// The committed token of one [`SampledRow`] and its logprobs when asked for.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DrawnRow {
    pub token: i32,
    pub logprob: Option<TokenLogprob>,
}

/// Position of the token a span's sampled row produces: an MTP verify span
/// samples its first row (the bonus, verified against the next row's draft);
/// a prefill or plain decode span its last.
fn produced_position(span: &SequenceSpan, phase: Option<Phase>) -> u64 {
    if span.verify(phase) { span.positions.start as u64 + 1 } else { span.positions.end as u64 }
}

/// The eager head's rows of `batch` to draw: the j-th span that samples is
/// head row j (`launch_tp_head` order); `argmax(j)` is that row's argmax.
/// `draft_rows`: the second head pass of an MTP step, over each span's last
/// row: only verify spans' draft rows are drawn (their token follows the
/// draft, at `positions.end`).
pub(super) fn head_picks(
    batch: &RankBatch, phase: Option<Phase>, draft_rows: bool, argmax: impl Fn(usize) -> Option<i32>,
) -> Result<Vec<SampledRow>> {
    batch.sequences.iter().enumerate()
        .filter(|(_, span)| span.sample)
        .enumerate()
        .filter(|(_, (_, span))| !draft_rows || span.verify(phase))
        .filter_map(|(row, (index, span))| batch.span_sampling(index).map(|sampling| (row, index, span, sampling)))
        .map(|(row, index, span, sampling)| {
            if draft_rows && span.tokens.len() != 2 {
                return Err("Pro eager verify samples two-row spans only".into());
            }
            Ok(SampledRow {
                row, span: index, slot: span.slot.index, request: span.request, sampling: sampling.clone(),
                position: if draft_rows { span.positions.end as u64 } else { produced_position(span, phase) },
                argmax: argmax(row).ok_or("Pro device sampling row has no head argmax")?,
                commit: !draft_rows,
            })
        })
        .collect()
}

/// The verify graph's lane-0 rows of `batch` to draw after the replay: span
/// i's bonus row is lane-0 row i, `lane` its argmax. Without the graph's
/// sampling stage every sampled span, with it (`graph_sampled`) the spans under
/// a grammar only; such a span is a single row (the planner gives it no draft), or with
/// `verify_continue_grammar` (D3) a grammar span `[bonus, placeholder]` that draws its
/// bonus row.
pub(super) fn lane_picks(batch: &RankBatch, lane: &[Option<i32>], graph_sampled: bool) -> Result<Vec<SampledRow>> {
    batch.sequences.iter().enumerate()
        .filter_map(|(index, span)| batch.span_sampling(index).map(|sampling| (index, span, sampling)))
        .filter(|(_, _, sampling)| !graph_sampled || !graph_handles(sampling))
        .map(|(index, span, sampling)| {
            // D3: a grammar request's verify span `[bonus, placeholder]` draws its bonus
            // row only (the placeholder never accepts), at the position after the bonus.
            let pair = span.tokens.len() == 2 && sampling.grammar;
            if (span.tokens.len() != 1 && !pair) || !span.sample {
                return Err("Pro verify graph samples a request with parameters only on a single-row span".into());
            }
            Ok(SampledRow {
                row: index, span: index, slot: span.slot.index, request: span.request, sampling: sampling.clone(),
                position: if pair { span.positions.start as u64 + 1 } else { span.positions.end as u64 },
                argmax: lane.get(index).copied().flatten().ok_or("Pro verify graph bonus argmax is absent")?,
                commit: true,
            })
        })
        .collect()
}

/// Per-row kernel parameters of one window, structure of arrays.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct WindowParams {
    pub temperature: [f32; WINDOW],
    pub top_k: [i32; WINDOW],
    pub top_p: [f32; WINDOW],
    pub min_p: [f32; WINDOW],
    pub seed: [u64; WINDOW],
    pub offset: [u64; WINDOW],
    /// Some drawing row of the window needs min-p (the renorm chain).
    pub min_p_chain: bool,
}

impl WindowParams {
    const TEMPERATURE: usize = 0;
    const TOP_K: usize = Self::TEMPERATURE + WINDOW * 4;
    const TOP_P: usize = Self::TOP_K + WINDOW * 4;
    const MIN_P: usize = Self::TOP_P + WINDOW * 4;
    const SEED: usize = Self::MIN_P + WINDOW * 4;
    const OFFSET: usize = Self::SEED + WINDOW * 8;
    pub const BYTES: usize = Self::OFFSET + WINDOW * 8;

    /// Rows `first..first + WINDOW` with `members` (rows inside the window,
    /// ascending) drawn with their parameters. A member that keeps its argmax
    /// takes the plain softmax (its logprobs' distribution); every other row
    /// is SGLang's greedy row in a sampled batch (temperature 1, top-k 1).
    pub fn new(first: usize, members: &[SampledRow]) -> Self {
        let mut params = Self {
            temperature: [1.0; WINDOW],
            top_k: [1; WINDOW],
            top_p: [1.0; WINDOW],
            min_p: [0.0; WINDOW],
            seed: [0; WINDOW],
            offset: [0; WINDOW],
            min_p_chain: false,
        };
        for member in members {
            let index = member.row - first;
            let s = &member.sampling;
            if !s.draws() {
                params.top_k[index] = VOCAB as i32;
                continue;
            }
            params.temperature[index] = s.temperature;
            // FlashInfer reads `top_k <= 0` or `>= vocab` as "no top-k".
            params.top_k[index] = if s.top_k <= 0 || s.top_k as usize >= VOCAB { VOCAB as i32 } else { s.top_k };
            params.top_p[index] = s.top_p;
            params.min_p[index] = s.min_p;
            params.seed[index] = s.seed;
            params.offset[index] = inferground_sampling_offset(member.position);
            params.min_p_chain |= s.min_p > 0.0;
        }
        params
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        self.temperature.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.top_k.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.top_p.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.min_p.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.seed.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.offset.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        out
    }
}

/// `dsv4pro_sampling_cuda::position_offset`, kept here for builds without
/// the kernels (the CPU tests).
fn inferground_sampling_offset(position: u64) -> u64 {
    position << 32
}

/// The windows of `rows` (ascending local rows below `local`): each starts at
/// its first member and spans up to [`WINDOW`] rows.
pub(super) fn windows(rows: &[SampledRow], local: usize) -> Result<Vec<(usize, usize, std::ops::Range<usize>)>> {
    if rows.windows(2).any(|pair| pair[0].row >= pair[1].row) || rows.last().is_some_and(|row| row.row >= local) {
        return Err("Pro device sampling rows must ascend within the local head rows".into());
    }
    let mut out = Vec::new();
    let mut next = 0;
    while next < rows.len() {
        let first = rows[next].row;
        let end = (first + WINDOW).min(local);
        let members = next..next + rows[next..].iter().take_while(|row| row.row < end).count();
        next = members.end;
        out.push((first, end - first, members));
    }
    Ok(out)
}

/// The logprobs of one member from the kernel's outputs: its chosen value and
/// its row's `k` most likely tokens (most likely first), clamped like SGLang.
fn member_logprob(token: i32, chosen: f32, ids: &[i32], values: &[f32], wanted: u8) -> Result<TokenLogprob> {
    let top = ids.iter().zip(values).take(usize::from(wanted))
        .map(|(&id, &value)| {
            if !(0..VOCAB as i32).contains(&id) {
                return Err(format!("Pro device logprobs reported token {id}").into());
            }
            Ok((id, value.max(f32::MIN)))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(TokenLogprob { token, logprob: chosen.max(f32::MIN), top })
}

/// Device buffers of one window and the sampler's stream.
pub(super) struct DeviceSampler {
    #[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
    stream: ig_kernels::SideStream,
    staging: DeviceBuf,
    logits: DeviceBuf,
    probs: DeviceBuf,
    params: DeviceBuf,
    outputs: DeviceBuf,
    chosen: DeviceBuf,
    logprobs: DeviceBuf,
    row_states: DeviceBuf,
    workspace: DeviceBuf,
    host: DeviceBuf,
    /// P2.1d: SGLang's penalizer state, shared with the verify graph's sampling stage.
    penalty: PenaltyState,
    /// Per window: slot of each row (-1: none), slots to reset, then the
    /// accumulate arrays (slot, token, frequency, presence, repetition).
    penalty_args: DeviceBuf,
    edits: DeviceBuf,
    edits_host: DeviceBuf,
    argmax: DeviceBuf,
    /// P2.2: one window's grammar rows and bitmasks, and their pinned stage.
    mask_rows: DeviceBuf,
    masks: DeviceBuf,
    masks_host: DeviceBuf,
    /// The per-row draws' side streams (`IG_PRO_SAMPLING_FANOUT`; `None`: off).
    fanout: Option<DrawFanout>,
    pub(super) draws: u64,
}

/// Where a sampling window's logits come from.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
pub(super) enum WindowSource<'a> {
    /// The TP head's gathered BF16 logits: `global` rows per vocabulary shard,
    /// the window's first row at `first_global`.
    Gathered { gathered: &'a DeviceBuf, global: usize, first_global: usize },
    /// FP32 logits of this rank's head rows (row `r` at `r * VOCAB`), the
    /// window's first row at `first`.
    F32Rows { logits: &'a DeviceBuf, first: usize },
}

/// A window's `width` rows from `source` as contiguous FP32 vocabulary rows
/// in `logits` (on `stream`; `staging` holds the BF16 rows of a gathered source).
#[cfg(feature = "device-sampling")]
fn stage_window(
    staging: &mut DeviceBuf, logits: &mut DeviceBuf, stream: &ig_kernels::SideStream, source: WindowSource<'_>,
    width: usize,
) -> Result<()> {
    use dsv4pro_sampling_cuda as kernels;
    if width > WINDOW {
        return Err("Pro device sampling window exceeds its rows".into());
    }
    match source {
        WindowSource::Gathered { gathered, global, first_global } => {
            // Rows `first_global .. + width` of every shard into contiguous vocabulary rows.
            for shard in 0..DP_OWNERS {
                ig_kernels::copy_2d_async_on(
                    staging, shard * SHARD * 2, VOCAB * 2,
                    gathered, (shard * global + first_global) * SHARD * 2, SHARD * 2,
                    SHARD * 2, width, stream,
                )?;
            }
            let rows = width as u32;
            let vocab = VOCAB as u32;
            let staged = kernels::Logits { data: staging.ptr_mut(), dtype: kernels::Dtype::Bf16, rows, vocab, row_stride: vocab };
            let wide = kernels::Probs { data: logits.ptr_mut().cast(), rows, vocab };
            unsafe { kernels::bf16_to_f32(stream.raw(), staged, wide) }
                .map_err(|error| -> Box<dyn std::error::Error> { format!("Pro device sampling: {error}").into() })?;
        }
        WindowSource::F32Rows { logits: rows, first } => {
            ig_kernels::copy_2d_async_on(logits, 0, VOCAB * 4, rows, first * VOCAB * 4, VOCAB * 4, VOCAB * 4, width, stream)?;
        }
    }
    Ok(())
}

#[cfg(not(feature = "device-sampling"))]
fn stage_window(_: &mut DeviceBuf, _: &mut DeviceBuf, _: &ig_kernels::SideStream, _: WindowSource<'_>, _: usize) -> Result<()> {
    Err("this build has no device sampling (ig-engine feature `device-sampling`)".into())
}

const SLOTS: usize = MAX_PLANNER_SLOTS_PER_OWNER;
/// P2.1c: the rank's slots, then one scratch slot per slot (a verify draft row's state).
const PENALTY_SLOTS: usize = 2 * SLOTS;

/// P2.1d: SGLang's penalizer state per slot (frequency, presence and
/// repetition, `PENALTY_SLOTS x vocab` FP32 each) and the request each slot's
/// state belongs to. P2.1c: slot `SLOTS + s` is scratch for the verify graph's
/// draft row of the span in slot `s`: slot `s`'s state plus the span's draft
/// token (the row after a draft counts that draft; a rejected draft never
/// reaches slot `s`).
pub(super) struct PenaltyState {
    buffers: [DeviceBuf; 3],
    owners: [Option<RequestId>; SLOTS],
}

impl PenaltyState {
    fn new(owner: &ProOperatorOwner) -> Result<Self> {
        Ok(Self {
            buffers: [allocate(owner, PENALTY_SLOTS * VOCAB * 4)?, allocate(owner, PENALTY_SLOTS * VOCAB * 4)?,
                      allocate(owner, PENALTY_SLOTS * VOCAB * 4)?],
            owners: [None; SLOTS],
        })
    }

    /// Non-owning views of the three state arrays (the TP head's sampler owns
    /// them for the model's life).
    fn views(&self) -> [DeviceBuf; 3] {
        std::array::from_fn(|index| {
            DeviceBuf::from_dev_ptr(self.buffers[index].ptr_at(0).cast_mut(), self.buffers[index].bytes())
        })
    }
}

#[cfg(feature = "device-sampling")]
fn penalty_kernels(buffers: &[DeviceBuf; 3]) -> dsv4pro_sampling_cuda::Penalties {
    dsv4pro_sampling_cuda::Penalties {
        frequency: buffers[0].ptr_at(0).cast_mut().cast(), presence: buffers[1].ptr_at(0).cast_mut().cast(),
        repetition: buffers[2].ptr_at(0).cast_mut().cast(), slots: PENALTY_SLOTS as u32, vocab: VOCAB as u32,
    }
}
/// `LogitEdit` (row i32, token i32, value f32) bytes.
const EDIT_BYTES: usize = 12;
const MAX_EDITS: usize = WINDOW * MAX_LOGIT_BIAS;
const PENALTY_ARG_BYTES: usize = 7 * WINDOW * 4;

/// P2.1d: one window's penalty and logit bias arguments.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct WindowEdits {
    /// Window row -> slot, -1 when the row's request has no penalties.
    pub slot_of_row: Vec<i32>,
    /// Slots whose state starts over (a new request in the slot).
    pub resets: Vec<i32>,
    /// (window row, token, bias).
    pub bias: Vec<(i32, i32, f32)>,
    /// P2.2: (window row, allowed-token bitmask) of each grammar row.
    pub masks: Vec<(i32, Vec<u32>)>,
}

impl WindowEdits {
    /// The window's edits; `owners` learns each penalized slot's request.
    pub fn new(first: usize, width: usize, members: &[SampledRow], owners: &mut [Option<RequestId>; SLOTS]) -> Result<Self> {
        let mut edits = Self { slot_of_row: vec![-1; width], ..Self::default() };
        for member in members {
            let row = member.row - first;
            let s = &member.sampling;
            if s.penalizes() {
                if member.slot >= SLOTS {
                    return Err("Pro device sampling penalty slot is outside the rank's slots".into());
                }
                if owners[member.slot] != Some(member.request) {
                    owners[member.slot] = Some(member.request);
                    edits.resets.push(member.slot as i32);
                }
                edits.slot_of_row[row] = member.slot as i32;
            }
            edits.bias.extend(s.logit_bias.iter().map(|&(token, value)| (row as i32, token, value)));
            if s.grammar {
                let mask = s.mask.as_deref().ok_or("Pro device sampling grammar row lacks its token mask")?;
                edits.masks.push((row as i32, crate::pro_schedule::decode_mask(mask)?));
            }
        }
        Ok(edits)
    }

    /// The grammar rows (`i32`) and their bitmasks (`MASK_WORDS` words each).
    pub fn mask_bytes(&self) -> (Vec<u8>, Vec<u8>) {
        let rows = self.masks.iter().flat_map(|(row, _)| row.to_ne_bytes()).collect();
        let words = self.masks.iter().flat_map(|(_, mask)| mask.iter().flat_map(|word| word.to_ne_bytes())).collect();
        (rows, words)
    }

    pub fn arg_bytes(&self, accumulate: &[(i32, i32, f32, f32, f32)]) -> Vec<u8> {
        let mut out = vec![0u8; PENALTY_ARG_BYTES];
        let mut put = |block: usize, index: usize, bytes: [u8; 4]| {
            let at = (block * WINDOW + index) * 4;
            out[at..at + 4].copy_from_slice(&bytes);
        };
        for (index, &slot) in self.slot_of_row.iter().enumerate() {
            put(0, index, slot.to_ne_bytes());
        }
        for (index, &slot) in self.resets.iter().enumerate() {
            put(1, index, slot.to_ne_bytes());
        }
        for (index, &(slot, token, frequency, presence, repetition)) in accumulate.iter().enumerate() {
            put(2, index, slot.to_ne_bytes());
            put(3, index, token.to_ne_bytes());
            put(4, index, frequency.to_ne_bytes());
            put(5, index, presence.to_ne_bytes());
            put(6, index, repetition.to_ne_bytes());
        }
        out
    }

    pub fn bias_bytes(&self) -> Vec<u8> {
        self.bias.iter().flat_map(|&(row, token, value)| {
            row.to_ne_bytes().into_iter().chain(token.to_ne_bytes()).chain(value.to_ne_bytes())
        }).collect()
    }
}

/// Diagnostics of an edited greedy row without a finite argmax (window row
/// `index`, after the edits): its request and edits, the tokens its grammar
/// mask allows and their edited logits, and the row's non-finite counts.
#[cfg(feature = "device-sampling")]
fn edited_row_report(logits: &DeviceBuf, index: usize, member: &SampledRow, edits: &WindowEdits) -> String {
    let s = &member.sampling;
    let mut report = format!(
        "request {}.{} slot {} position {} penalties ({}, {}, {}) bias entries {} grammar {}",
        member.request.epoch, member.request.ordinal, member.slot, member.position, s.frequency_penalty,
        s.presence_penalty, s.repetition_penalty, s.logit_bias.len(), s.grammar,
    );
    let mut row = vec![0u8; VOCAB * 4];
    if logits.read(index * VOCAB * 4, &mut row).is_err() {
        return report + "; the row could not be read";
    }
    let logit = |token: usize| f32::from_ne_bytes(row[token * 4..token * 4 + 4].try_into().expect("four bytes"));
    let (mut nan, mut neg_inf, mut finite) = (0usize, 0usize, 0usize);
    for token in 0..VOCAB {
        let value = logit(token);
        if value.is_nan() {
            nan += 1;
        } else if value.is_finite() {
            finite += 1;
        } else if value < 0.0 {
            neg_inf += 1;
        }
    }
    report += &format!("; logits: {finite} finite, {neg_inf} -inf, {nan} NaN");
    if let Some((_, words)) = edits.masks.iter().find(|(row, _)| *row as usize == index) {
        let allowed: Vec<usize> = (0..VOCAB).filter(|&token| words[token / 32] >> (token % 32) & 1 == 1).collect();
        let sample: Vec<String> = allowed.iter().take(4).map(|&token| format!("{token}:{}", logit(token))).collect();
        report += &format!("; mask allows {} tokens (first: {})", allowed.len(), sample.join(", "));
    }
    report
}

/// Lanes of `IG_PRO_SAMPLING_FANOUT=1`.
const FANOUT_LANES: usize = 16;

/// `IG_PRO_SAMPLING_FANOUT` (off when unset; `inferground serve` sets it from `[scheduler]
/// sampling_fanout`, on by default): the per-row draws of a sampling pass
/// run on side streams in parallel instead of one after another on the pass's
/// stream. Unset, empty or `0`: off. `1`: [`FANOUT_LANES`] lanes. `2` up to
/// [`GRAPH_ROWS`]: that many lanes. Anything else is refused.
fn parse_fanout(value: Option<&str>) -> std::result::Result<usize, String> {
    match value {
        None | Some("") | Some("0") => Ok(0),
        Some("1") => Ok(FANOUT_LANES),
        Some(text) => match text.parse::<usize>() {
            Ok(lanes) if (2..=GRAPH_ROWS).contains(&lanes) => Ok(lanes),
            _ => Err(format!("IG_PRO_SAMPLING_FANOUT={text}: expected 0, 1 or a lane count from 2 to {GRAPH_ROWS}")),
        },
    }
}

/// The rows lane `lane` of `lanes` draws: `lane`, `lane + lanes`, ... below `rows`.
#[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
fn lane_rows(rows: usize, lanes: usize, lane: usize) -> impl Iterator<Item = usize> {
    (lane..rows).step_by(lanes.max(1))
}

/// `IG_PRO_SAMPLING_FANOUT_CHECK` (diagnostic, default off; with the fan-out
/// only): unset, empty or `0`: off; `N` >= 1: every Nth pass is checked.
fn parse_fanout_check(value: Option<&str>) -> std::result::Result<u64, String> {
    match value {
        None | Some("") => Ok(0),
        Some(text) => text.parse::<u64>().map_err(|_| format!("IG_PRO_SAMPLING_FANOUT_CHECK={text}: expected 0 or N >= 1")),
    }
}

/// Host stage bytes of one side of a check: samples (`i32`) then validity (`u8`) of up to `GRAPH_ROWS` rows.
const CHECK_HALF: usize = GRAPH_ROWS * 5;

/// Side streams of the per-row draws (`IG_PRO_SAMPLING_FANOUT`) and the events
/// that fork them from, and join them back to, the sampling pass's stream.
#[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
pub(super) struct DrawFanout {
    lanes: Vec<ig_kernels::SideStream>,
    fork: ig_kernels::XEvent,
    joins: Vec<ig_kernels::XEvent>,
    check: Option<FanoutCheck>,
}

/// `IG_PRO_SAMPLING_FANOUT_CHECK=N`: every Nth fanned-out pass also draws its
/// rows the switch-off way (one library call, rows one after another) into a
/// shadow; once the pass has drained, the fanned-out tokens and validity are
/// compared with the shadow's bit for bit. The fanned-out outputs are copied
/// right after the join, where the pass's next work reads them. A
/// `PRO_SAMPLING_FANOUT_CHECK` line with the running counts goes to stderr every
/// 32 checks and after a mismatch; each of the first 8 mismatched rows gets a
/// `PRO_SAMPLING_FANOUT_MISMATCH` line.
#[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
struct FanoutCheck {
    every: u64,
    passes: u64,
    /// The shadow draw's samples then validity.
    shadow: DeviceBuf,
    /// Pinned: the fanned-out half, then the shadow half ([`CHECK_HALF`] each).
    host: DeviceBuf,
    /// Rows of a checked pass not compared yet (0: none).
    pending: usize,
    checked: u64,
    rows: u64,
    mismatched: u64,
}

#[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
impl FanoutCheck {
    /// Compare the pending pass (its stream has drained); no-op without one.
    fn settle(&mut self) -> Result<()> {
        if self.pending == 0 {
            return Ok(());
        }
        let rows = std::mem::take(&mut self.pending);
        let bytes = self.host.host_bytes(2 * CHECK_HALF).ok_or("Pro sampling fan-out check stage is not pinned")?;
        let (fanned, shadow) = bytes.split_at(CHECK_HALF);
        let token = |half: &[u8], row: usize| i32::from_ne_bytes(half[row * 4..row * 4 + 4].try_into().expect("four bytes"));
        let valid = |half: &[u8], row: usize| half[GRAPH_ROWS * 4 + row];
        let mut bad = 0;
        for row in 0..rows {
            if token(fanned, row) != token(shadow, row) || valid(fanned, row) != valid(shadow, row) {
                if self.mismatched + bad < 8 {
                    eprintln!("PRO_SAMPLING_FANOUT_MISMATCH pass {} row {row}: fanned ({}, {}) serial ({}, {})",
                              self.passes, token(fanned, row), valid(fanned, row), token(shadow, row), valid(shadow, row));
                }
                bad += 1;
            }
        }
        self.checked += 1;
        self.rows += rows as u64;
        self.mismatched += bad;
        if bad > 0 || self.checked % 32 == 0 {
            eprintln!("PRO_SAMPLING_FANOUT_CHECK {{\"passes\":{},\"checked\":{},\"rows\":{},\"mismatched_rows\":{}}}",
                      self.passes, self.checked, self.rows, self.mismatched);
        }
        Ok(())
    }
}

impl DrawFanout {
    /// The fan-out the switch asks for (`None`: off).
    pub(super) fn from_env(owner: &ProOperatorOwner) -> Result<Option<Self>> {
        let lanes = parse_fanout(std::env::var("IG_PRO_SAMPLING_FANOUT").ok().as_deref())?;
        if lanes == 0 {
            return Ok(None);
        }
        let every = parse_fanout_check(std::env::var("IG_PRO_SAMPLING_FANOUT_CHECK").ok().as_deref())?;
        let check = if every == 0 {
            None
        } else {
            Some(FanoutCheck {
                every, passes: 0, shadow: allocate(owner, CHECK_HALF)?, host: DeviceBuf::alloc_pinned(2 * CHECK_HALF)?,
                pending: 0, checked: 0, rows: 0, mismatched: 0,
            })
        };
        let streams = (0..lanes).map(|_| ig_kernels::SideStream::new()).collect::<std::result::Result<Vec<_>, _>>()?;
        let joins = (0..lanes).map(|_| ig_kernels::XEvent::new()).collect::<std::result::Result<Vec<_>, _>>()?;
        // One line per sampler, so that a run's logs show the switch reached the worker.
        eprintln!("PRO_SAMPLING_FANOUT lanes={lanes} check_every={every}");
        Ok(Some(Self { lanes: streams, fork: ig_kernels::XEvent::new()?, joins, check }))
    }

    /// The check's comparison of the last checked pass, once its stream has drained.
    pub(super) fn settle(&mut self) -> Result<()> {
        self.check.as_mut().map_or(Ok(()), FanoutCheck::settle)
    }
}

/// The draw kernel of a sampling pass and its per-row arguments (device arrays
/// of `probs.rows` entries).
#[cfg(feature = "device-sampling")]
#[derive(Clone, Copy)]
enum Draw {
    /// Joint top-k/top-p sampling: `top_k` (`i32`) and `top_p` (`f32`) per row.
    TopKTopP(*const i32, *const f32),
    /// Min-p sampling: `min_p` (`f32`) per row.
    MinP(*const f32),
}

/// One library call for all rows of `probs` on `stream`: the library launches
/// each row on its own, one after another, so that a row's random stream
/// depends on its seed and offset only (FlashInfer 0.7.1 reads the first seed
/// of a launch and takes the row index as the Philox subsequence).
///
/// # Safety
/// As [`draw_rows`].
#[cfg(feature = "device-sampling")]
unsafe fn draw_serial(
    stream: &ig_kernels::SideStream, probs: dsv4pro_sampling_cuda::Probs, draw: Draw,
    random: dsv4pro_sampling_cuda::RowRandom, samples: *mut i32, valid: *mut u8,
) -> Result<()> {
    use dsv4pro_sampling_cuda as kernels;
    let result = unsafe {
        match draw {
            Draw::TopKTopP(top_k, top_p) => kernels::top_k_top_p_sampling_from_probs(
                stream.raw(), probs, top_k, top_p, random, samples, valid),
            Draw::MinP(min_p) => kernels::min_p_sampling_from_probs(stream.raw(), probs, min_p, random, samples, valid),
        }
    };
    result.map_err(|error| format!("Pro device sampling draw: {error}").into())
}

/// One token per row of `probs` with the shared kernels, on `stream`.
///
/// Without a fan-out: [`draw_serial`]. With one: the same single-row calls the
/// library makes, row `r` on lane `r % lanes`, forked from `stream` after the
/// probabilities and joined back to it before anything later on `stream`. Each
/// row's launch is the one the library makes for it (same kernel, same
/// pointers, a batch of one), so its token and validity do not depend on the lane.
///
/// # Safety
/// Per-row arrays have `probs.rows` entries; `samples` and `valid` are device
/// outputs; every pointer outlives the enqueued work.
#[cfg(feature = "device-sampling")]
unsafe fn draw_rows(
    fanout: Option<&mut DrawFanout>, stream: &ig_kernels::SideStream, probs: dsv4pro_sampling_cuda::Probs,
    draw: Draw, random: dsv4pro_sampling_cuda::RowRandom, samples: *mut i32, valid: *mut u8,
) -> Result<()> {
    use dsv4pro_sampling_cuda as kernels;
    let Some(fanout) = fanout else {
        return unsafe { draw_serial(stream, probs, draw, random, samples, valid) };
    };
    let rows = probs.rows as usize;
    let vocab = probs.vocab as usize;
    if rows > GRAPH_ROWS {
        return Err("Pro device sampling fan-out draws at most 64 rows".into());
    }
    let launch = |on: &ig_kernels::SideStream, row: usize| -> Result<()> {
        let result = unsafe {
            let one = kernels::Probs { data: probs.data.add(row * vocab), rows: 1, vocab: probs.vocab };
            let random = kernels::RowRandom { seed: random.seed.add(row), offset: random.offset.add(row) };
            match draw {
                Draw::TopKTopP(top_k, top_p) => kernels::top_k_top_p_sampling_from_probs(
                    on.raw(), one, top_k.add(row), top_p.add(row), random, samples.add(row), valid.add(row)),
                Draw::MinP(min_p) => kernels::min_p_sampling_from_probs(
                    on.raw(), one, min_p.add(row), random, samples.add(row), valid.add(row)),
            }
        };
        result.map_err(|error| format!("Pro device sampling draw: {error}").into())
    };
    let lanes = fanout.lanes.len().min(rows);
    fanout.fork.record_on(stream)?;
    let mut forked = 0;
    let enqueued = (|| -> Result<()> {
        for (lane, (side, join)) in fanout.lanes.iter().zip(&fanout.joins).take(lanes).enumerate() {
            fanout.fork.wait_on(side)?;
            forked += 1;
            for row in lane_rows(rows, lanes, lane) {
                launch(side, row)?;
            }
            join.record_on(side)?;
            join.wait_on(stream)?;
        }
        Ok(())
    })();
    if enqueued.is_err() {
        // Leave no draw of this pass running on a lane the stream no longer waits for.
        for side in &fanout.lanes[..forked] {
            if let Err(error) = side.synchronize() {
                eprintln!("Pro device sampling could not drain a draw lane: {error}");
                std::process::abort();
            }
        }
        return enqueued;
    }
    let Some(check) = fanout.check.as_mut() else {
        return Ok(());
    };
    check.passes += 1;
    if check.pending != 0 || check.passes % check.every != 0 {
        return Ok(());
    }
    // The fanned-out outputs as the pass's later work sees them, then the shadow draw.
    let fanned_samples = DeviceBuf::from_dev_ptr(samples.cast(), rows * 4);
    let fanned_valid = DeviceBuf::from_dev_ptr(valid.cast(), rows);
    unsafe {
        ig_kernels::d2h_async_on(&check.host, 0, &fanned_samples, 0, rows * 4, stream)?;
        ig_kernels::d2h_async_on(&check.host, GRAPH_ROWS * 4, &fanned_valid, 0, rows, stream)?;
        let shadow_samples = check.shadow.ptr_mut().cast::<i32>();
        let shadow_valid = check.shadow.ptr_mut().cast::<u8>().add(GRAPH_ROWS * 4);
        draw_serial(stream, probs, draw, random, shadow_samples, shadow_valid)?;
        ig_kernels::d2h_async_on(&check.host, CHECK_HALF, &check.shadow, 0, CHECK_HALF, stream)?;
    }
    check.pending = rows;
    Ok(())
}


/// FlashInfer's softmax workspace (16 vocabulary slices per row; generous).
const WORKSPACE_BYTES: usize = 1 << 20;
/// Samples (`i32`) then validity (`u8`) of one window.
const OUTPUT_BYTES: usize = WINDOW * 4 + WINDOW;
/// Logprob inputs: window rows (`i32`) then tokens (`i32`) of the members.
const CHOSEN_BYTES: usize = WINDOW * 8;
/// Logprob outputs: chosen values (`f32`), then top ids (`i32`) and values
/// (`f32`) of every window row.
const LOGPROB_BYTES: usize = WINDOW * 4 + 2 * WINDOW * TOP * 4;
/// Pinned stage regions (parameters, samples, logprob inputs, logprob outputs).
const HOST_PARAMS: usize = 0;
const HOST_OUTPUTS: usize = 1024;
const HOST_CHOSEN: usize = 2048;
const HOST_LOGPROBS: usize = 4096;
const HOST_BYTES: usize = HOST_LOGPROBS + LOGPROB_BYTES;
const _: () = assert!(WindowParams::BYTES <= HOST_OUTPUTS && HOST_OUTPUTS + OUTPUT_BYTES <= HOST_CHOSEN
    && HOST_CHOSEN + CHOSEN_BYTES <= HOST_LOGPROBS);

impl DeviceSampler {
    pub(super) const DEVICE_BYTES: usize = WINDOW * VOCAB * (2 + 4 + 4) + WindowParams::BYTES + OUTPUT_BYTES
        + CHOSEN_BYTES + LOGPROB_BYTES + WORKSPACE_BYTES + RADIX_STATE_BYTES * WINDOW
        + 3 * PENALTY_SLOTS * VOCAB * 4 + PENALTY_ARG_BYTES + MAX_EDITS * EDIT_BYTES + WINDOW * 8
        + WINDOW * 4 + WINDOW * MASK_WORDS * 4;

    pub(super) fn new(owner: &ProOperatorOwner) -> Result<Self> {
        let row_states = allocate(owner, RADIX_STATE_BYTES * WINDOW)?;
        let mut sampler = Self {
            stream: ig_kernels::SideStream::new()?,
            staging: allocate(owner, WINDOW * VOCAB * 2)?,
            logits: allocate(owner, WINDOW * VOCAB * 4)?,
            probs: allocate(owner, WINDOW * VOCAB * 4)?,
            params: allocate(owner, WindowParams::BYTES)?,
            outputs: allocate(owner, OUTPUT_BYTES)?,
            chosen: allocate(owner, CHOSEN_BYTES)?,
            logprobs: allocate(owner, LOGPROB_BYTES)?,
            row_states,
            workspace: allocate(owner, WORKSPACE_BYTES)?,
            host: DeviceBuf::alloc_pinned(HOST_BYTES)?,
            penalty: PenaltyState::new(owner)?,
            penalty_args: allocate(owner, PENALTY_ARG_BYTES)?,
            edits: allocate(owner, MAX_EDITS * EDIT_BYTES)?,
            edits_host: DeviceBuf::alloc_pinned(MAX_EDITS * EDIT_BYTES + PENALTY_ARG_BYTES)?,
            argmax: allocate(owner, WINDOW * 8)?,
            mask_rows: allocate(owner, WINDOW * 4)?,
            masks: allocate(owner, WINDOW * MASK_WORDS * 4)?,
            masks_host: DeviceBuf::alloc_pinned(WINDOW * 4 + WINDOW * MASK_WORDS * 4)?,
            fanout: DrawFanout::from_env(owner)?,
            draws: 0,
        };
        // FlashInfer's radix kernels take zeroed row states and reset them after use.
        let bytes = sampler.row_states.bytes();
        ig_kernels::zero_async(&mut sampler.row_states, bytes)?;
        ig_kernels::sync_per_thread()?;
        Ok(sampler)
    }

    /// P2.1c: the penalty state, for the verify graph's sampling stage.
    pub(super) fn penalty_state(&mut self) -> &mut PenaltyState {
        &mut self.penalty
    }

    /// P2.1d: tokens committed after their draw, `(slot, token, frequency,
    /// presence, repetition)` (an eager verify span's accepted draft row), join
    /// their slots' state; returns once applied.
    #[cfg(feature = "device-sampling")]
    pub(super) fn commit_penalties(&mut self, commits: &[(i32, i32, f32, f32, f32)]) -> Result<()> {
        use dsv4pro_sampling_cuda as kernels;
        if commits.iter().any(|&(slot, ..)| !(0..SLOTS as i32).contains(&slot)) {
            return Err("Pro device sampling penalty commits exceed the rank's slots".into());
        }
        let fail = |error: kernels::Error| -> Box<dyn std::error::Error> { format!("Pro device sampling: {error}").into() };
        let penalty = penalty_kernels(&self.penalty.buffers);
        let base = self.penalty_args.ptr().cast::<u8>();
        let arg = |block: usize| unsafe { base.add(block * WINDOW * 4) };
        for chunk in commits.chunks(WINDOW) {
            unsafe {
                ig_kernels::h2d_async_on(&mut self.penalty_args, 0, &WindowEdits::default().arg_bytes(chunk),
                                         &self.edits_host, MAX_EDITS * EDIT_BYTES, &self.stream)?;
                penalty.accumulate(self.stream.raw(), arg(2).cast(), arg(3).cast(), arg(4).cast(), arg(5).cast(),
                                   arg(6).cast(), chunk.len() as u32).map_err(fail)?;
            }
            // The pinned stage is reused by the next chunk.
            self.stream.synchronize()?;
        }
        Ok(())
    }

    #[cfg(not(feature = "device-sampling"))]
    pub(super) fn commit_penalties(&mut self, _: &[(i32, i32, f32, f32, f32)]) -> Result<()> {
        Err("this build has no device sampling (ig-engine feature `device-sampling`)".into())
    }

    /// Draw `rows` from complete logits (`global` rows, this rank's rows at
    /// `offset .. offset + local`): the committed token of each row, in order.
    pub(super) fn sample(
        &mut self, gathered: &DeviceBuf, global: usize, offset: usize, local: usize, rows: &[SampledRow],
    ) -> Result<Vec<DrawnRow>> {
        if offset + local > global || gathered.bytes() < global * VOCAB * 2 {
            return Err("Pro device sampling needs the complete gathered logits".into());
        }
        let mut drawn = Vec::with_capacity(rows.len());
        for (first, width, members) in windows(rows, local)? {
            let source = WindowSource::Gathered { gathered, global, first_global: offset + first };
            drawn.extend(self.sample_window(source, width, first, &rows[members])?);
        }
        self.draws += rows.len() as u64;
        Ok(drawn)
    }

    /// Draw `rows` from FP32 logits of this rank's `local` head rows (row `r`
    /// at `r * VOCAB`), as [`Self::sample`] draws them after its BF16 to FP32
    /// conversion: same windows, edits and draws.
    pub(super) fn sample_f32_rows(&mut self, logits: &DeviceBuf, local: usize, rows: &[SampledRow]) -> Result<Vec<DrawnRow>> {
        if logits.bytes() < local * VOCAB * 4 {
            return Err("Pro device sampling needs the head pass's FP32 rows".into());
        }
        let mut drawn = Vec::with_capacity(rows.len());
        for (first, width, members) in windows(rows, local)? {
            drawn.extend(self.sample_window(WindowSource::F32Rows { logits, first }, width, first, &rows[members])?);
        }
        self.draws += rows.len() as u64;
        Ok(drawn)
    }

    /// Check of the bonus draw from the head pass: per window of `rows`, the
    /// FP32 logits [`Self::sample`] stages from the gathered BF16 logits
    /// (`global` rows, this rank's at `offset`) and those
    /// [`Self::sample_f32_rows`] stages from `logits` (this rank's `local`
    /// FP32 head rows), read back. Returns the rows (local head rows) whose
    /// staged logits differ in any byte. Only `rows` are compared: the verify
    /// graph's stage edits its own rows in place.
    pub(super) fn compare_rows(
        &mut self, gathered: &DeviceBuf, global: usize, offset: usize, logits: &DeviceBuf, local: usize,
        rows: &[SampledRow],
    ) -> Result<Vec<usize>> {
        if offset + local > global || gathered.bytes() < global * VOCAB * 2 || logits.bytes() < local * VOCAB * 4 {
            return Err("Pro device sampling check needs the gathered logits and the head pass's FP32 rows".into());
        }
        let row_bytes = VOCAB * 4;
        let mut differ = Vec::new();
        for (first, width, members) in windows(rows, local)? {
            let mut staged = |source: WindowSource<'_>| -> Result<Vec<u8>> {
                let done = stage_window(&mut self.staging, &mut self.logits, &self.stream, source, width)
                    .and_then(|()| Ok(self.stream.synchronize()?));
                if let Err(error) = done {
                    // Leave no launch of this window behind on the buffers.
                    let _ = self.stream.synchronize();
                    return Err(error);
                }
                let mut out = vec![0u8; width * row_bytes];
                self.logits.read(0, &mut out)?;
                Ok(out)
            };
            let projected = staged(WindowSource::Gathered { gathered, global, first_global: offset + first })?;
            let graph = staged(WindowSource::F32Rows { logits, first })?;
            for member in &rows[members] {
                let at = (member.row - first) * row_bytes;
                if projected[at..at + row_bytes] != graph[at..at + row_bytes] {
                    differ.push(member.row);
                }
            }
        }
        Ok(differ)
    }

    #[cfg(feature = "device-sampling")]
    fn sample_window(
        &mut self, source: WindowSource<'_>, width: usize, first: usize, members: &[SampledRow],
    ) -> Result<Vec<DrawnRow>> {
        use dsv4pro_sampling_cuda as kernels;
        let params = WindowParams::new(first, members);
        let stream = &self.stream;
        let raw = stream.raw();
        let fail = |error: kernels::Error| -> Box<dyn std::error::Error> { format!("Pro device sampling: {error}").into() };
        let drained = (|| -> Result<Vec<DrawnRow>> {
            // The window's rows as contiguous FP32 vocabulary rows in `logits`.
            stage_window(&mut self.staging, &mut self.logits, stream, source, width)?;
            unsafe { ig_kernels::h2d_async_on(&mut self.params, 0, &params.bytes(), &self.host, HOST_PARAMS, stream)? };
            let rows = width as u32;
            let vocab = VOCAB as u32;
            let logits = kernels::Probs { data: self.logits.ptr_mut().cast(), rows, vocab };
            let probs = kernels::Probs { data: self.probs.ptr_mut().cast(), rows, vocab };
            let at = |offset: usize| unsafe { self.params.ptr().cast::<u8>().add(offset) };
            let random = kernels::RowRandom {
                seed: at(WindowParams::SEED).cast(), offset: at(WindowParams::OFFSET).cast(),
            };
            let samples = self.outputs.ptr_mut().cast::<i32>();
            let valid = unsafe { self.outputs.ptr_mut().cast::<u8>().add(WINDOW * 4) };
            let edits = WindowEdits::new(first, width, members, &mut self.penalty.owners)?;
            let penalized = edits.slot_of_row.iter().any(|&slot| slot >= 0);
            let penalty = penalty_kernels(&self.penalty.buffers);
            let args_base = self.penalty_args.ptr().cast::<u8>();
            let args = |block: usize| unsafe { args_base.add(block * WINDOW * 4) };
            unsafe {
                let wide = kernels::Logits {
                    data: logits.data.cast(), dtype: kernels::Dtype::F32, rows, vocab, row_stride: vocab,
                };
                // P2.1d, SGLang's order: penalties (additive, then repetition), then the logit bias.
                if penalized {
                    ig_kernels::h2d_async_on(&mut self.penalty_args, 0, &edits.arg_bytes(&[]), &self.edits_host,
                                             MAX_EDITS * EDIT_BYTES, stream)?;
                    if !edits.resets.is_empty() {
                        penalty.reset(raw, args(1).cast(), edits.resets.len() as u32).map_err(fail)?;
                    }
                    penalty.apply(raw, wide, args(0).cast()).map_err(fail)?;
                }
                // P2.2: the grammar mask between the penalties and the bias (SGLang's order).
                if !edits.masks.is_empty() {
                    let (rows_bytes, words) = edits.mask_bytes();
                    ig_kernels::h2d_async_on(&mut self.mask_rows, 0, &rows_bytes, &self.masks_host, 0, stream)?;
                    ig_kernels::h2d_async_on(&mut self.masks, 0, &words, &self.masks_host, WINDOW * 4, stream)?;
                    kernels::apply_token_bitmask(raw, wide, self.masks.ptr().cast(), self.mask_rows.ptr().cast(),
                                                 edits.masks.len() as u32).map_err(fail)?;
                }
                if !edits.bias.is_empty() {
                    ig_kernels::h2d_async_on(&mut self.edits, 0, &edits.bias_bytes(), &self.edits_host, 0, stream)?;
                    kernels::apply_logit_bias(raw, wide, self.edits.ptr().cast(), edits.bias.len() as u32).map_err(fail)?;
                }
            }
            // A greedy row whose logits changed takes the argmax of the edited
            // logits (SGLang's argmax; first index on ties).
            let mut edited_argmax = [None; WINDOW];
            if members.iter().any(|member| !member.sampling.draws() && member.sampling.edits_logits()) {
                // P2.2: a grammar mask writes -inf, so the argmax skips non-finite
                // values (the finite-row argmax of the head would reject the row).
                unsafe { ig_kernels::argmax_rows_on(&mut self.argmax, &self.logits, vocab, width as u32, stream)? };
                stream.synchronize()?;
                let pairs = ig_kernels::argmax_pairs_read(&self.argmax, WINDOW as u32)?;
                for member in members.iter().filter(|member| !member.sampling.draws() && member.sampling.edits_logits()) {
                    let (value, token) = pairs[member.row - first];
                    if token >= vocab || !value.is_finite() {
                        let report = edited_row_report(&self.logits, member.row - first, member, &edits);
                        return Err(format!("Pro device sampling edited logits have no finite argmax: {report}").into());
                    }
                    edited_argmax[member.row - first] = Some(token as i32);
                }
            }
            unsafe {
                let wide = kernels::Logits {
                    data: logits.data.cast(), dtype: kernels::Dtype::F32, rows, vocab, row_stride: vocab,
                };
                kernels::softmax(raw, wide, at(WindowParams::TEMPERATURE).cast(), probs,
                                 self.workspace.ptr_mut(), self.workspace.bytes()).map_err(fail)?;
                if params.min_p_chain {
                    // SGLang: top-k renorm, top-p renorm, then min-p sampling.
                    kernels::top_k_renorm_probs(raw, probs, at(WindowParams::TOP_K).cast(), logits,
                                                self.row_states.ptr_mut()).map_err(fail)?;
                    kernels::top_p_renorm_probs(raw, logits, at(WindowParams::TOP_P).cast(), probs).map_err(fail)?;
                    draw_rows(self.fanout.as_mut(), stream, probs, Draw::MinP(at(WindowParams::MIN_P).cast()), random,
                              samples, valid)?;
                } else {
                    draw_rows(self.fanout.as_mut(), stream, probs,
                              Draw::TopKTopP(at(WindowParams::TOP_K).cast(), at(WindowParams::TOP_P).cast()), random,
                              samples, valid)?;
                }
                ig_kernels::d2h_async_on(&self.host, HOST_OUTPUTS, &self.outputs, 0, OUTPUT_BYTES, stream)?;
            }
            stream.synchronize()?;
            if let Some(fanout) = self.fanout.as_mut() {
                fanout.settle()?;
            }
            let bytes = &self.host.host_bytes(HOST_BYTES).ok_or("Pro device sampling stage is not pinned")?
                [HOST_OUTPUTS..HOST_OUTPUTS + OUTPUT_BYTES];
            let mut drawn: Vec<DrawnRow> = Vec::with_capacity(members.len());
            for member in members {
                let index = member.row - first;
                let token = if member.sampling.draws() {
                    let token = i32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().expect("four bytes"));
                    if bytes[WINDOW * 4 + index] == 0 || !(0..VOCAB as i32).contains(&token) {
                        return Err(format!("Pro device sampling found no admissible token at window row {index}").into());
                    }
                    token
                } else if let Some(token) = edited_argmax[index] {
                    token
                } else {
                    member.argmax
                };
                drawn.push(DrawnRow { token, logprob: None });
            }
            // P2.1d: each committed token joins its request's penalty state; an
            // eager verify draft row waits for its acceptance (`commit`).
            let accumulate: Vec<(i32, i32, f32, f32, f32)> = members.iter().zip(&drawn)
                .filter(|(member, _)| member.sampling.penalizes() && member.commit)
                .map(|(member, row)| (member.slot as i32, row.token, member.sampling.frequency_penalty,
                                      member.sampling.presence_penalty, member.sampling.repetition_penalty))
                .collect();
            if !accumulate.is_empty() {
                unsafe {
                    ig_kernels::h2d_async_on(&mut self.penalty_args, 0, &edits.arg_bytes(&accumulate), &self.edits_host,
                                             MAX_EDITS * EDIT_BYTES, stream)?;
                    penalty.accumulate(raw, args(2).cast(), args(3).cast(), args(4).cast(), args(5).cast(), args(6).cast(),
                                       accumulate.len() as u32).map_err(fail)?;
                }
                stream.synchronize()?;
            }
            // Logprobs of the committed tokens, from the distribution they were drawn from.
            let wanted: Vec<usize> = (0..members.len()).filter(|&i| members[i].sampling.top_logprobs.is_some()).collect();
            if wanted.is_empty() {
                return Ok(drawn);
            }
            let k = wanted.iter().map(|&i| members[i].sampling.top_logprobs.unwrap_or(0)).max().unwrap_or(0) as usize;
            let mut chosen = Vec::with_capacity(CHOSEN_BYTES);
            for &i in &wanted {
                chosen.extend(((members[i].row - first) as i32).to_ne_bytes());
            }
            chosen.resize(WINDOW * 4, 0);
            for &i in &wanted {
                chosen.extend(drawn[i].token.to_ne_bytes());
            }
            let n = wanted.len() as u32;
            unsafe {
                ig_kernels::h2d_async_on(&mut self.chosen, 0, &chosen, &self.host, HOST_CHOSEN, stream)?;
                let base = self.logprobs.ptr_mut().cast::<u8>();
                kernels::logprobs(
                    raw, probs, self.chosen.ptr().cast(), self.chosen.ptr().cast::<u8>().add(WINDOW * 4).cast(),
                    base.cast(), n, k as u32, base.add(WINDOW * 4).cast(), base.add(WINDOW * 4 + WINDOW * TOP * 4).cast(),
                    self.row_states.ptr_mut(),
                ).map_err(fail)?;
                ig_kernels::d2h_async_on(&self.host, HOST_LOGPROBS, &self.logprobs, 0, LOGPROB_BYTES, stream)?;
            }
            stream.synchronize()?;
            let bytes = &self.host.host_bytes(HOST_BYTES).ok_or("Pro device sampling stage is not pinned")?
                [HOST_LOGPROBS..HOST_LOGPROBS + LOGPROB_BYTES];
            let f32_at = |offset: usize| f32::from_ne_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
            let i32_at = |offset: usize| i32::from_ne_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
            for (slot, &i) in wanted.iter().enumerate() {
                let row = members[i].row - first;
                let ids: Vec<i32> = (0..k).map(|j| i32_at(WINDOW * 4 + (row * k + j) * 4)).collect();
                let values: Vec<f32> = (0..k).map(|j| f32_at(WINDOW * 4 + WINDOW * TOP * 4 + (row * k + j) * 4)).collect();
                let wanted = members[i].sampling.top_logprobs.unwrap_or(0);
                drawn[i].logprob = Some(member_logprob(drawn[i].token, f32_at(slot * 4), &ids, &values, wanted)?);
            }
            Ok(drawn)
        })();
        if drained.is_err() {
            // Leave no launch of this window behind on the buffers.
            if let Err(error) = self.stream.synchronize() {
                eprintln!("Pro device sampler could not drain its failed window: {error}");
                std::process::abort();
            }
        }
        drained
    }

    #[cfg(not(feature = "device-sampling"))]
    fn sample_window(&mut self, _: WindowSource<'_>, _: usize, _: usize, _: &[SampledRow]) -> Result<Vec<DrawnRow>> {
        let _ = (&self.staging, &self.logits, &self.probs, &self.params, &self.outputs, &self.chosen, &self.logprobs,
                 &self.row_states, &self.workspace, &self.host, &self.penalty.buffers, &self.penalty.owners, &self.penalty_args,
                 &self.edits, &self.edits_host, &self.argmax, &self.mask_rows, &self.masks, &self.masks_host, &self.fanout);
        Err("this build has no device sampling (ig-engine feature `device-sampling`)".into())
    }
}

/// Sampled drafts: local rows of the verify graph's 64-row head pass.
pub(super) const GRAPH_ROWS: usize = 64;

/// One verify-graph row to draw or to give logprobs for: `row` is the local
/// head row (lane * 32 + lane row), `position` the absolute position of the
/// token it produces, `slot` and `request` the span's (penalty state), `draft`
/// the draft token a draft row reads (counted in that row's penalties).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct GraphRow {
    pub row: usize,
    pub sampling: SpanSampling,
    pub position: u64,
    pub slot: usize,
    pub request: RequestId,
    pub draft: Option<i32>,
}

/// Rows the verify graph's sampling stage handles: drawing rows (min-p too),
/// argmax rows with logprobs, and rows whose logits the request edits with
/// penalties or a logit bias (P2.1d). Rows under a grammar (P2.2) keep the
/// P2.1b path: their masks follow the committed tokens only.
pub(super) fn graph_handles(sampling: &SpanSampling) -> bool {
    !sampling.grammar
}

/// P2.1c: the penalty and logit bias arguments of one verify step's graph rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct GraphEdits {
    /// Row -> penalty slot: the span's slot for a bonus row, its scratch slot
    /// (`SLOTS + slot`) for a draft row, -1 for a row without penalties.
    pub slot_of_row: Vec<i32>,
    /// Slots whose request changed, reset before use.
    pub resets: Vec<i32>,
    /// (scratch slot, draft token, frequency, presence, repetition) per draft row.
    pub scratch: Vec<(i32, i32, f32, f32, f32)>,
    /// (row, token, value) logit bias entries.
    pub bias: Vec<(i32, i32, f32)>,
    /// Some greedy row's logits change: the stage takes the edited argmax.
    pub edited_argmax: bool,
}

impl GraphEdits {
    /// The rows' edits; `owners` learns each penalized slot's request.
    pub fn new(rows: &[GraphRow], owners: &mut [Option<RequestId>; SLOTS]) -> Result<Self> {
        let mut edits = Self { slot_of_row: vec![-1; GRAPH_ROWS], ..Self::default() };
        for row in rows {
            let s = &row.sampling;
            if row.row >= GRAPH_ROWS || !graph_handles(s) {
                return Err("Pro verify graph edit row is outside its rows or under a grammar".into());
            }
            if s.penalizes() {
                if row.slot >= SLOTS {
                    return Err("Pro verify graph penalty slot is outside the rank's slots".into());
                }
                if owners[row.slot] != Some(row.request) {
                    owners[row.slot] = Some(row.request);
                    edits.resets.push(row.slot as i32);
                }
                edits.slot_of_row[row.row] = match row.draft {
                    None => row.slot as i32,
                    Some(token) => {
                        let scratch = (SLOTS + row.slot) as i32;
                        edits.scratch.push((scratch, token, s.frequency_penalty, s.presence_penalty, s.repetition_penalty));
                        scratch
                    }
                };
            }
            edits.bias.extend(s.logit_bias.iter().map(|&(token, value)| (row.row as i32, token, value)));
            edits.edited_argmax |= !s.draws() && s.edits_logits();
        }
        if edits.bias.len() > GRAPH_MAX_EDITS {
            return Err("Pro verify graph logit bias exceeds its stage".into());
        }
        Ok(edits)
    }

    pub fn penalized(&self) -> bool {
        self.slot_of_row.iter().any(|&slot| slot >= 0)
    }

    /// Argument blocks of `GRAPH_ROWS` 4-byte entries: rows' slots, resets,
    /// then the scratch accumulate arrays (slot, token, frequency, presence, repetition).
    pub fn arg_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; GRAPH_STAGE_ARG_BYTES];
        let mut put = |block: usize, index: usize, bytes: [u8; 4]| {
            let at = (block * GRAPH_ROWS + index) * 4;
            out[at..at + 4].copy_from_slice(&bytes);
        };
        for (index, &slot) in self.slot_of_row.iter().enumerate() {
            put(0, index, slot.to_ne_bytes());
        }
        for (index, &slot) in self.resets.iter().enumerate() {
            put(1, index, slot.to_ne_bytes());
        }
        for (index, &(slot, token, frequency, presence, repetition)) in self.scratch.iter().enumerate() {
            put(2, index, slot.to_ne_bytes());
            put(3, index, token.to_ne_bytes());
            put(4, index, frequency.to_ne_bytes());
            put(5, index, presence.to_ne_bytes());
            put(6, index, repetition.to_ne_bytes());
        }
        out
    }

    pub fn bias_bytes(&self) -> Vec<u8> {
        self.bias.iter().flat_map(|&(row, token, value)| {
            row.to_ne_bytes().into_iter().chain(token.to_ne_bytes()).chain(value.to_ne_bytes())
        }).collect()
    }
}

/// (slot, token, frequency, presence, repetition) arrays of up to `GRAPH_ROWS` commits.
fn commit_arg_bytes(commits: &[(i32, i32, f32, f32, f32)]) -> Vec<u8> {
    let mut out = vec![0u8; GRAPH_COMMIT_ARG_BYTES];
    for (index, &(slot, token, frequency, presence, repetition)) in commits.iter().enumerate() {
        for (block, bytes) in [slot.to_ne_bytes(), token.to_ne_bytes(), frequency.to_ne_bytes(),
                               presence.to_ne_bytes(), repetition.to_ne_bytes()].into_iter().enumerate() {
            let at = (block * GRAPH_ROWS + index) * 4;
            out[at..at + 4].copy_from_slice(&bytes);
        }
    }
    out
}

const GRAPH_STAGE_ARG_BYTES: usize = 7 * GRAPH_ROWS * 4;
/// Bytes of one merge record (the NextN row select copies multiples of 16 bytes).
const MERGE_RECORD: usize = 16;
/// Rows of one NextN row select launch.
const SELECT_ROWS: usize = 32;
const GRAPH_COMMIT_ARG_BYTES: usize = 5 * GRAPH_ROWS * 4;
const GRAPH_MAX_EDITS: usize = GRAPH_ROWS * MAX_LOGIT_BIAS;
/// Pinned stage of the edits: stage arguments, commit arguments, bias entries.
const GRAPH_EDITS_HOST_COMMIT: usize = GRAPH_STAGE_ARG_BYTES;
const GRAPH_EDITS_HOST_BIAS: usize = GRAPH_STAGE_ARG_BYTES + GRAPH_COMMIT_ARG_BYTES;
const GRAPH_EDITS_HOST_BYTES: usize = GRAPH_EDITS_HOST_BIAS + GRAPH_MAX_EDITS * EDIT_BYTES;

/// Sampled drafts: target sampling inside the verify graph's sampling variant.
///
/// With deterministic drafts (q one-hot) the target-only rejection sampler is
/// a per-row draw: row k's token t_k ~ p_k (after the transforms), a draft is
/// accepted while it equals the previous row's token. So the variant draws
/// every local row after the head's argmax, writes the draws into a copy of
/// the argmax pairs and gathers, row by row, either the argmax pair or the
/// draw (`index`, staged per step) into the pairs the accept chain, the NextN
/// input and the readback read. A greedy row keeps its argmax pair bit for
/// bit. The probabilities stay in `probs` after the replay (logprobs).
/// Penalties and the logit bias edit the FP32 logits first (SGLang's order);
/// a draft row's penalties read its scratch slot (the slot's state plus the
/// draft), and a greedy row with edited logits gathers their argmax.
/// Kernels: dsv4pro-sampling-cuda (FlashInfer softmax and joint top-k/top-p
/// sampling, SGLang's penalizers and logit bias), the finite argmax of
/// ig-kernels, the 2D copies of the CUDA runtime and the NextN row select.
pub(super) struct VerifyGraphSampler {
    logits: DeviceBuf,
    /// FP32 probabilities; before the softmax its first half holds the BF16
    /// staging of the rank's rows.
    probs: DeviceBuf,
    params: DeviceBuf,
    index: DeviceBuf,
    outputs: DeviceBuf,
    /// `[argmax pairs | drawn pairs | edited argmax pairs]`, 192 records of 16
    /// bytes (a (f32, u32) pair, then padding: the row select copies 16-byte
    /// rows, 32 at a time), and the 64 gathered records.
    merged: DeviceBuf,
    gathered: DeviceBuf,
    /// P2.1c edits: argument blocks (stage, then commit), the logit bias
    /// entries, their pinned stage and the edited rows' argmax pairs.
    edit_args: DeviceBuf,
    edits: DeviceBuf,
    edits_host: DeviceBuf,
    edited_pairs: DeviceBuf,
    /// The staged step's edits and views of the penalty state they use.
    staged_edits: GraphEdits,
    penalty: Option<[DeviceBuf; 3]>,
    chosen: DeviceBuf,
    logprobs: DeviceBuf,
    row_states: DeviceBuf,
    workspace: DeviceBuf,
    host: DeviceBuf,
    /// Rows of the staged step (host), for the post-replay checks.
    staged: Vec<GraphRow>,
    /// The staged step needs the min-p chain.
    min_p_chain: bool,
    /// The per-row draws' side streams (`IG_PRO_SAMPLING_FANOUT`; `None`: off).
    #[cfg_attr(not(feature = "device-sampling"), allow(dead_code))]
    fanout: Option<DrawFanout>,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct GraphParams {
    pub temperature: [f32; GRAPH_ROWS],
    pub top_k: [i32; GRAPH_ROWS],
    pub top_p: [f32; GRAPH_ROWS],
    pub min_p: [f32; GRAPH_ROWS],
    pub seed: [u64; GRAPH_ROWS],
    pub offset: [u64; GRAPH_ROWS],
    pub index: [i32; GRAPH_ROWS],
    /// Some drawing row needs min-p: the step takes SGLang's renorm chain.
    pub min_p_chain: bool,
}

impl GraphParams {
    const TEMPERATURE: usize = 0;
    const TOP_K: usize = GRAPH_ROWS * 4;
    const TOP_P: usize = GRAPH_ROWS * 8;
    const MIN_P: usize = GRAPH_ROWS * 12;
    const SEED: usize = GRAPH_ROWS * 16;
    const OFFSET: usize = GRAPH_ROWS * 24;
    const BYTES: usize = GRAPH_ROWS * 32;

    /// Every row greedy (argmax kept, the draw a cheap top-k 1), then `rows`.
    pub fn new(rows: &[GraphRow]) -> Result<Self> {
        let mut params = Self {
            temperature: [1.0; GRAPH_ROWS], top_k: [1; GRAPH_ROWS], top_p: [1.0; GRAPH_ROWS], min_p: [0.0; GRAPH_ROWS],
            seed: [0; GRAPH_ROWS], offset: [0; GRAPH_ROWS], index: std::array::from_fn(|row| row as i32),
            min_p_chain: false,
        };
        for row in rows {
            let s = &row.sampling;
            if row.row >= GRAPH_ROWS || !graph_handles(s) {
                return Err("Pro verify graph sampling row is outside its rows or under a grammar".into());
            }
            if !s.draws() {
                if s.edits_logits() {
                    // P2.1d: the argmax of the edited logits.
                    params.index[row.row] = (2 * GRAPH_ROWS + row.row) as i32;
                }
                if s.top_logprobs.is_some() {
                    // Logprobs of the argmax under the plain softmax.
                    params.top_k[row.row] = VOCAB as i32;
                }
                continue;
            }
            params.temperature[row.row] = s.temperature;
            params.top_k[row.row] = if s.top_k <= 0 || s.top_k as usize >= VOCAB { VOCAB as i32 } else { s.top_k };
            params.top_p[row.row] = s.top_p;
            params.min_p[row.row] = s.min_p;
            params.min_p_chain |= s.min_p > 0.0;
            params.seed[row.row] = s.seed;
            params.offset[row.row] = inferground_sampling_offset(row.position);
            params.index[row.row] = (GRAPH_ROWS + row.row) as i32;
        }
        Ok(params)
    }

    pub fn param_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::BYTES);
        self.temperature.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.top_k.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.top_p.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.min_p.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.seed.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        self.offset.iter().for_each(|v| out.extend(v.to_ne_bytes()));
        out
    }

    pub fn index_bytes(&self) -> Vec<u8> {
        self.index.iter().flat_map(|v| v.to_ne_bytes()).collect()
    }
}

const GRAPH_OUTPUT_BYTES: usize = GRAPH_ROWS * 4 + GRAPH_ROWS;
const GRAPH_CHOSEN_BYTES: usize = GRAPH_ROWS * 8;
const GRAPH_LOGPROB_BYTES: usize = GRAPH_ROWS * 4 + 2 * GRAPH_ROWS * TOP * 4;
const GRAPH_HOST_PARAMS: usize = 0;
const GRAPH_HOST_INDEX: usize = 2048;
const GRAPH_HOST_OUTPUTS: usize = 2560;
const GRAPH_HOST_CHOSEN: usize = 3072;
const GRAPH_HOST_LOGPROBS: usize = 4096;
const _: () = assert!(GraphParams::BYTES <= GRAPH_HOST_INDEX);
const GRAPH_HOST_BYTES: usize = GRAPH_HOST_LOGPROBS + GRAPH_LOGPROB_BYTES;
const _: () = assert!(GraphParams::BYTES <= GRAPH_HOST_INDEX && GRAPH_HOST_INDEX + GRAPH_ROWS * 4 <= GRAPH_HOST_OUTPUTS
    && GRAPH_HOST_OUTPUTS + GRAPH_OUTPUT_BYTES <= GRAPH_HOST_CHOSEN && GRAPH_HOST_CHOSEN + GRAPH_CHOSEN_BYTES <= GRAPH_HOST_LOGPROBS);

impl VerifyGraphSampler {
    pub(super) fn new(owner: &ProOperatorOwner) -> Result<Self> {
        let mut sampler = Self {
            logits: allocate(owner, GRAPH_ROWS * VOCAB * 4)?,
            probs: allocate(owner, GRAPH_ROWS * VOCAB * 4)?,
            params: allocate(owner, GraphParams::BYTES)?,
            index: allocate(owner, GRAPH_ROWS * 4)?,
            outputs: allocate(owner, GRAPH_OUTPUT_BYTES)?,
            merged: allocate(owner, 3 * GRAPH_ROWS * MERGE_RECORD)?,
            gathered: allocate(owner, GRAPH_ROWS * MERGE_RECORD)?,
            edit_args: allocate(owner, GRAPH_STAGE_ARG_BYTES + GRAPH_COMMIT_ARG_BYTES)?,
            edits: allocate(owner, GRAPH_MAX_EDITS * EDIT_BYTES)?,
            edits_host: DeviceBuf::alloc_pinned(GRAPH_EDITS_HOST_BYTES)?,
            edited_pairs: allocate(owner, GRAPH_ROWS * 8)?,
            staged_edits: GraphEdits::default(),
            penalty: None,
            chosen: allocate(owner, GRAPH_CHOSEN_BYTES)?,
            logprobs: allocate(owner, GRAPH_LOGPROB_BYTES)?,
            row_states: allocate(owner, RADIX_STATE_BYTES * GRAPH_ROWS)?,
            workspace: allocate(owner, WORKSPACE_BYTES)?,
            host: DeviceBuf::alloc_pinned(GRAPH_HOST_BYTES)?,
            staged: Vec::new(),
            min_p_chain: false,
            fanout: DrawFanout::from_env(owner)?,
        };
        let bytes = sampler.row_states.bytes();
        ig_kernels::zero_async(&mut sampler.row_states, bytes)?;
        // Greedy defaults until the first staged step (the capture's warm-ups run them).
        let params = GraphParams::new(&[])?;
        sampler.params.write(0, &params.param_bytes())?;
        sampler.index.write(0, &params.index_bytes())?;
        ig_kernels::sync_per_thread()?;
        Ok(sampler)
    }

    /// Stage one step's rows (every rank calls it: the variant runs on all).
    /// `penalty` is the TP head sampler's state (needed when a row penalizes).
    ///
    /// # Safety
    /// The previous replay has drained; stage on the replay stream.
    pub(super) unsafe fn stage(
        &mut self, rows: &[GraphRow], penalty: Option<&mut PenaltyState>, stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        // The previous replay has drained: compare its checked draw, if any.
        if let Some(fanout) = self.fanout.as_mut() {
            fanout.settle()?;
        }
        let params = GraphParams::new(rows)?;
        let (edits, views) = match penalty {
            Some(state) => (GraphEdits::new(rows, &mut state.owners)?, Some(state.views())),
            None if rows.iter().any(|row| row.sampling.penalizes()) => {
                return Err("Pro verify graph penalties need the TP head's penalty state".into());
            }
            None => (GraphEdits::new(rows, &mut [None; SLOTS])?, None),
        };
        unsafe {
            ig_kernels::h2d_async_on(&mut self.params, 0, &params.param_bytes(), &self.host, GRAPH_HOST_PARAMS, stream)?;
            ig_kernels::h2d_async_on(&mut self.index, 0, &params.index_bytes(), &self.host, GRAPH_HOST_INDEX, stream)?;
            if edits.penalized() {
                ig_kernels::h2d_async_on(&mut self.edit_args, 0, &edits.arg_bytes(), &self.edits_host, 0, stream)?;
            }
            if !edits.bias.is_empty() {
                ig_kernels::h2d_async_on(&mut self.edits, 0, &edits.bias_bytes(), &self.edits_host,
                                         GRAPH_EDITS_HOST_BIAS, stream)?;
            }
        }
        self.staged = rows.to_vec();
        self.min_p_chain = params.min_p_chain;
        self.staged_edits = edits;
        self.penalty = views;
        Ok(())
    }

    /// After a drained sampling replay: the head pass's FP32 logits of this
    /// rank's [`GRAPH_ROWS`] rows (row `r` at `r * VOCAB`), the BF16 to FP32
    /// conversion of the same gathered rows the TP head would project again.
    /// Rows the stage handles carry its penalty and bias edits; rows it leaves
    /// alone (grammar rows) are as converted. A step that took the min-p chain
    /// used the buffer as scratch and has none.
    pub(super) fn head_logits(&self) -> Result<&DeviceBuf> {
        if self.min_p_chain {
            return Err("Pro verify graph head logits were overwritten by the min-p chain".into());
        }
        Ok(&self.logits)
    }

    /// P2.1d after the replay: the committed tokens of the staged step's
    /// penalized spans, `(slot, token, frequency, presence, repetition)` in
    /// commit order, join their slots' state; returns once applied.
    #[cfg(feature = "device-sampling")]
    pub(super) fn commit_penalties(
        &mut self, commits: &[(i32, i32, f32, f32, f32)], stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        use dsv4pro_sampling_cuda as kernels;
        if commits.is_empty() {
            return Ok(());
        }
        if commits.len() > GRAPH_ROWS || commits.iter().any(|&(slot, ..)| !(0..SLOTS as i32).contains(&slot)) {
            return Err("Pro verify graph penalty commits exceed the rank's slots".into());
        }
        let penalty = penalty_kernels(self.penalty.as_ref().ok_or("Pro verify graph commits penalties it never staged")?);
        let fail = |error: kernels::Error| -> Box<dyn std::error::Error> { format!("Pro verify graph penalties: {error}").into() };
        let base = self.edit_args.ptr().cast::<u8>();
        let arg = |block: usize| unsafe { base.add(GRAPH_STAGE_ARG_BYTES + block * GRAPH_ROWS * 4) };
        unsafe {
            ig_kernels::h2d_async_on(&mut self.edit_args, GRAPH_STAGE_ARG_BYTES, &commit_arg_bytes(commits),
                                     &self.edits_host, GRAPH_EDITS_HOST_COMMIT, stream)?;
            penalty.accumulate(stream.raw(), arg(0).cast(), arg(1).cast(), arg(2).cast(), arg(3).cast(), arg(4).cast(),
                               commits.len() as u32).map_err(fail)?;
        }
        // The TP head's sampler reads and writes the same state on its own stream.
        stream.synchronize()?;
        Ok(())
    }

    #[cfg(not(feature = "device-sampling"))]
    pub(super) fn commit_penalties(&mut self, _: &[(i32, i32, f32, f32, f32)], _: &ig_kernels::SideStream) -> Result<()> {
        Err("this build has no device sampling (ig-engine feature `device-sampling`)".into())
    }

    /// Enqueue the draw and the merge after the head pass (inside the capture
    /// of the sampling variant): `gathered` holds `global` rows, this rank's
    /// 64 at `offset`; `pairs` are the head pass's argmax pairs, merged in place.
    ///
    /// # Safety
    /// Same-stream producers; every owner outlives the graph.
    #[cfg(feature = "device-sampling")]
    pub(super) unsafe fn enqueue(
        &mut self, gathered: &DeviceBuf, global: usize, offset: usize, pairs: &mut DeviceBuf,
        stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        use dsv4pro_sampling_cuda as kernels;
        let fail = |error: kernels::Error| -> Box<dyn std::error::Error> { format!("Pro verify graph sampling: {error}").into() };
        if offset + GRAPH_ROWS > global || gathered.bytes() < global * VOCAB * 2 || pairs.bytes() != GRAPH_ROWS * 8 {
            return Err("Pro verify graph sampling needs the 64-row head pass".into());
        }
        let raw = stream.raw();
        let rows = GRAPH_ROWS as u32;
        let vocab = VOCAB as u32;
        for shard in 0..DP_OWNERS {
            ig_kernels::copy_2d_async_on(
                &mut self.probs, shard * SHARD * 2, VOCAB * 2,
                gathered, (shard * global + offset) * SHARD * 2, SHARD * 2, SHARD * 2, GRAPH_ROWS, stream,
            )?;
        }
        let staged = kernels::Logits { data: self.probs.ptr_mut(), dtype: kernels::Dtype::Bf16, rows, vocab, row_stride: vocab };
        let logits = kernels::Probs { data: self.logits.ptr_mut().cast(), rows, vocab };
        let probs = kernels::Probs { data: self.probs.ptr_mut().cast(), rows, vocab };
        let at = |offset: usize| unsafe { self.params.ptr().cast::<u8>().add(offset) };
        let random = kernels::RowRandom { seed: at(GraphParams::SEED).cast(), offset: at(GraphParams::OFFSET).cast() };
        let samples = self.outputs.ptr_mut().cast::<i32>();
        let valid = unsafe { self.outputs.ptr_mut().cast::<u8>().add(GRAPH_ROWS * 4) };
        unsafe {
            kernels::bf16_to_f32(raw, staged, logits).map_err(fail)?;
            let wide = kernels::Logits { data: logits.data.cast(), dtype: kernels::Dtype::F32, rows, vocab, row_stride: vocab };
            // P2.1d, SGLang's order: penalties (additive, then repetition), then the logit bias.
            let edits = &self.staged_edits;
            if edits.penalized() {
                let views = self.penalty.as_mut().ok_or("Pro verify graph penalties lack their state")?;
                let penalty = penalty_kernels(views);
                let base = self.edit_args.ptr().cast::<u8>();
                let arg = |block: usize| base.add(block * GRAPH_ROWS * 4);
                if !edits.resets.is_empty() {
                    penalty.reset(raw, arg(1).cast(), edits.resets.len() as u32).map_err(fail)?;
                }
                if !edits.scratch.is_empty() {
                    // Scratch slots: every slot's state, then each draft row's draft token.
                    let half = SLOTS * VOCAB * 4;
                    for view in views.iter_mut() {
                        let source = DeviceBuf::from_dev_ptr(view.ptr_at(0).cast_mut(), half);
                        ig_kernels::copy_2d_async_on(view, half, half, &source, 0, half, half, 1, stream)?;
                    }
                    penalty.accumulate(raw, arg(2).cast(), arg(3).cast(), arg(4).cast(), arg(5).cast(), arg(6).cast(),
                                       edits.scratch.len() as u32).map_err(fail)?;
                }
                penalty.apply(raw, wide, arg(0).cast()).map_err(fail)?;
            }
            if !edits.bias.is_empty() {
                kernels::apply_logit_bias(raw, wide, self.edits.ptr().cast(), edits.bias.len() as u32).map_err(fail)?;
            }
            if edits.edited_argmax {
                // SGLang's greedy argmax (first index on ties) of the edited logits.
                ig_kernels::argmax_rows_on(&mut self.edited_pairs, &self.logits, vocab, rows, stream)?;
            }
            kernels::softmax(raw, wide, at(GraphParams::TEMPERATURE).cast(), probs, self.workspace.ptr_mut(),
                             self.workspace.bytes()).map_err(fail)?;
            if self.min_p_chain {
                // SGLang: top-k renorm, top-p renorm, then min-p sampling.
                kernels::top_k_renorm_probs(raw, probs, at(GraphParams::TOP_K).cast(), logits,
                                            self.row_states.ptr_mut()).map_err(fail)?;
                kernels::top_p_renorm_probs(raw, logits, at(GraphParams::TOP_P).cast(), probs).map_err(fail)?;
                draw_rows(self.fanout.as_mut(), stream, probs, Draw::MinP(at(GraphParams::MIN_P).cast()), random,
                          samples, valid)?;
            } else {
                draw_rows(self.fanout.as_mut(), stream, probs,
                          Draw::TopKTopP(at(GraphParams::TOP_K).cast(), at(GraphParams::TOP_P).cast()), random,
                          samples, valid)?;
            }
        }
        // [argmax | argmax with the drawn tokens | edited argmax] as 16-byte
        // records, the per-row gather (32 rows per launch), then the pairs back
        // into `pairs`.
        let block = GRAPH_ROWS * MERGE_RECORD;
        ig_kernels::copy_2d_async_on(&mut self.merged, 0, MERGE_RECORD, pairs, 0, 8, 8, GRAPH_ROWS, stream)?;
        ig_kernels::copy_2d_async_on(&mut self.merged, block, MERGE_RECORD, pairs, 0, 8, 8, GRAPH_ROWS, stream)?;
        ig_kernels::copy_2d_async_on(&mut self.merged, block + 4, MERGE_RECORD, &self.outputs, 0, 4, 4, GRAPH_ROWS, stream)?;
        if self.staged_edits.edited_argmax {
            ig_kernels::copy_2d_async_on(&mut self.merged, 2 * block, MERGE_RECORD, &self.edited_pairs, 0, 8, 8,
                                         GRAPH_ROWS, stream)?;
        }
        for first in (0..GRAPH_ROWS).step_by(SELECT_ROWS) {
            let select = DeviceBuf::from_dev_ptr(self.index.ptr_at(first * 4).cast_mut(), SELECT_ROWS * 4);
            let mut output = DeviceBuf::from_dev_ptr(self.gathered.ptr_at(first * MERGE_RECORD).cast_mut(),
                                                     SELECT_ROWS * MERGE_RECORD);
            unsafe {
                ig_kernels::pro_nextn_ops::select_rows_on(&self.merged, 3 * GRAPH_ROWS, &mut output, &select, SELECT_ROWS,
                                                          MERGE_RECORD, stream)?;
            }
        }
        ig_kernels::copy_2d_async_on(pairs, 0, 8, &self.gathered, 0, MERGE_RECORD, 8, GRAPH_ROWS, stream)?;
        Ok(())
    }

    #[cfg(not(feature = "device-sampling"))]
    pub(super) unsafe fn enqueue(
        &mut self, _: &DeviceBuf, _: usize, _: usize, _: &mut DeviceBuf, _: &ig_kernels::SideStream,
    ) -> Result<()> {
        let _ = (&self.logits, &self.probs, &self.params, &self.index, &self.outputs, &self.merged, &self.chosen,
                 &self.logprobs, &self.row_states, &self.workspace, &self.host, &self.staged, &self.edit_args,
                 &self.edits, &self.edited_pairs, &self.gathered);
        Err("this build has no device sampling (ig-engine feature `device-sampling`)".into())
    }

    /// After the drained replay: every drawn row found an admissible token,
    /// and `wanted` (local row, committed token, top count) get their logprobs
    /// from the replay's probabilities.
    #[cfg(feature = "device-sampling")]
    pub(super) fn after_replay(
        &mut self, wanted: &[(usize, i32, u8)], stream: &ig_kernels::SideStream,
    ) -> Result<Vec<TokenLogprob>> {
        use dsv4pro_sampling_cuda as kernels;
        let fail = |error: kernels::Error| -> Box<dyn std::error::Error> { format!("Pro verify graph logprobs: {error}").into() };
        unsafe { ig_kernels::d2h_async_on(&self.host, GRAPH_HOST_OUTPUTS, &self.outputs, 0, GRAPH_OUTPUT_BYTES, stream)? };
        stream.synchronize()?;
        {
            let bytes = &self.host.host_bytes(GRAPH_HOST_BYTES).ok_or("Pro verify graph sampling stage is not pinned")?
                [GRAPH_HOST_OUTPUTS..GRAPH_HOST_OUTPUTS + GRAPH_OUTPUT_BYTES];
            for row in self.staged.iter().filter(|row| row.sampling.draws()) {
                if bytes[GRAPH_ROWS * 4 + row.row] == 0 {
                    return Err(format!("Pro verify graph sampling found no admissible token at row {}", row.row).into());
                }
            }
        }
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        if wanted.len() > GRAPH_ROWS || wanted.iter().any(|&(row, _, k)| row >= GRAPH_ROWS || usize::from(k) > TOP) {
            return Err("Pro verify graph logprob rows exceed the head pass".into());
        }
        let k = wanted.iter().map(|&(_, _, k)| usize::from(k)).max().unwrap_or(0);
        let mut chosen = Vec::with_capacity(GRAPH_CHOSEN_BYTES);
        wanted.iter().for_each(|&(row, _, _)| chosen.extend((row as i32).to_ne_bytes()));
        chosen.resize(GRAPH_ROWS * 4, 0);
        wanted.iter().for_each(|&(_, token, _)| chosen.extend(token.to_ne_bytes()));
        let probs = kernels::Probs { data: self.probs.ptr_mut().cast(), rows: GRAPH_ROWS as u32, vocab: VOCAB as u32 };
        unsafe {
            ig_kernels::h2d_async_on(&mut self.chosen, 0, &chosen, &self.host, GRAPH_HOST_CHOSEN, stream)?;
            let base = self.logprobs.ptr_mut().cast::<u8>();
            kernels::logprobs(
                stream.raw(), probs, self.chosen.ptr().cast(), self.chosen.ptr().cast::<u8>().add(GRAPH_ROWS * 4).cast(),
                base.cast(), wanted.len() as u32, k as u32, base.add(GRAPH_ROWS * 4).cast(),
                base.add(GRAPH_ROWS * 4 + GRAPH_ROWS * TOP * 4).cast(), self.row_states.ptr_mut(),
            ).map_err(fail)?;
            ig_kernels::d2h_async_on(&self.host, GRAPH_HOST_LOGPROBS, &self.logprobs, 0, GRAPH_LOGPROB_BYTES, stream)?;
        }
        stream.synchronize()?;
        let bytes = &self.host.host_bytes(GRAPH_HOST_BYTES).ok_or("Pro verify graph sampling stage is not pinned")?
            [GRAPH_HOST_LOGPROBS..GRAPH_HOST_LOGPROBS + GRAPH_LOGPROB_BYTES];
        let f32_at = |offset: usize| f32::from_ne_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
        let i32_at = |offset: usize| i32::from_ne_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"));
        wanted.iter().enumerate().map(|(slot, &(row, token, top))| {
            let ids: Vec<i32> = (0..k).map(|j| i32_at(GRAPH_ROWS * 4 + (row * k + j) * 4)).collect();
            let values: Vec<f32> = (0..k).map(|j| f32_at(GRAPH_ROWS * 4 + GRAPH_ROWS * TOP * 4 + (row * k + j) * 4)).collect();
            member_logprob(token, f32_at(slot * 4), &ids, &values, top)
        }).collect()
    }

    #[cfg(not(feature = "device-sampling"))]
    pub(super) fn after_replay(&mut self, _: &[(usize, i32, u8)], _: &ig_kernels::SideStream) -> Result<Vec<TokenLogprob>> {
        Err("this build has no device sampling (ig-engine feature `device-sampling`)".into())
    }
}

/// Row-state bytes per sampled row: a FlashInfer `RadixRowState` and the deterministic
/// top-k collect scratch the logprobs kernel puts after the states, checked against the
/// kernels at load (`row_states_bytes`).
const RADIX_STATE_BYTES: usize = 8192;

/// The built kernels' row states of [`WINDOW`] and [`GRAPH_ROWS`] rows fit [`RADIX_STATE_BYTES`] per row.
pub(super) fn check_kernels() -> Result<()> {
    #[cfg(feature = "device-sampling")]
    {
        for rows in [WINDOW, GRAPH_ROWS] {
            let bytes = dsv4pro_sampling_cuda::row_states_bytes(rows as u32)
                .map_err(|error| format!("Pro device sampling: {error}"))?;
            if bytes > RADIX_STATE_BYTES * rows {
                return Err(format!("Pro device sampling row states of {rows} rows need {bytes} bytes (> {})",
                    RADIX_STATE_BYTES * rows).into());
            }
        }
        if dsv4pro_sampling_cuda::position_offset(3) != inferground_sampling_offset(3) {
            return Err("Pro device sampling position offsets differ from the kernels'".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(row: usize, temperature: f32, top_k: i32, min_p: f32) -> SampledRow {
        SampledRow {
            row, span: row, position: 9, argmax: 5, slot: row, request: RequestId { epoch: 1, ordinal: row as u64 + 1 },
            sampling: SpanSampling { temperature, top_k, top_p: 0.9, min_p, seed: 11, top_logprobs: None, ..SpanSampling::default() },
            commit: true,
        }
    }

    #[test]
    fn sampling_fanout_switch_is_off_by_default_and_refuses_unknown_values() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(parse_fanout(off), Ok(0));
        }
        assert_eq!(parse_fanout(Some("1")), Ok(FANOUT_LANES));
        assert_eq!(parse_fanout(Some("2")), Ok(2));
        assert_eq!(parse_fanout(Some("64")), Ok(GRAPH_ROWS));
        for refused in ["65", "-1", "on", "16 ", "1.0"] {
            assert!(parse_fanout(Some(refused)).is_err(), "{refused}");
        }
        assert_eq!(parse_fanout_check(None), Ok(0));
        assert_eq!(parse_fanout_check(Some("")), Ok(0));
        assert_eq!(parse_fanout_check(Some("0")), Ok(0));
        assert_eq!(parse_fanout_check(Some("32")), Ok(32));
        assert!(parse_fanout_check(Some("x")).is_err());
    }

    #[test]
    fn fanout_lanes_draw_every_row_exactly_once() {
        assert_eq!(lane_rows(GRAPH_ROWS, FANOUT_LANES, 3).collect::<Vec<_>>(), [3, 19, 35, 51]);
        for rows in [1, 5, WINDOW, 17, GRAPH_ROWS] {
            for lanes in [2, FANOUT_LANES, GRAPH_ROWS] {
                // `draw_rows` uses no more lanes than rows.
                let lanes = lanes.min(rows);
                let mut seen = vec![0u32; rows];
                for lane in 0..lanes {
                    for row in lane_rows(rows, lanes, lane) {
                        assert_eq!(row % lanes, lane);
                        seen[row] += 1;
                    }
                }
                assert!(seen.iter().all(|&count| count == 1), "rows {rows} lanes {lanes}");
            }
        }
    }

    #[test]
    fn windows_start_at_members_and_cover_at_most_sixteen_rows() {
        let rows = [row(0, 0.7, 40, 0.0), row(15, 1.0, 0, 0.0), row(16, 1.0, 0, 0.0), row(40, 1.0, 0, 0.0)];
        let got = windows(&rows, 64).unwrap();
        assert_eq!(got, vec![(0, 16, 0..2), (16, 16, 2..3), (40, 16, 3..4)]);
        // A window ends at the last local row.
        assert_eq!(windows(&[row(60, 1.0, 0, 0.0)], 64).unwrap(), vec![(60, 4, 0..1)]);
        assert!(windows(&[row(3, 1.0, 0, 0.0), row(3, 1.0, 0, 0.0)], 64).is_err());
        assert!(windows(&[row(64, 1.0, 0, 0.0)], 64).is_err());
        assert!(windows(&[], 64).unwrap().is_empty());
    }

    #[test]
    fn window_params_follow_flashinfer_conventions() {
        let params = WindowParams::new(4, &[row(5, 0.7, 40, 0.0), row(7, 1.3, 0, 0.05)]);
        assert_eq!(params.temperature[..4], [1.0, 0.7, 1.0, 1.3]);
        // Other rows are greedy (top-k 1); top-k 0 means the whole vocabulary.
        assert_eq!(params.top_k[..4], [1, 40, 1, VOCAB as i32]);
        assert_eq!(params.min_p[3], 0.05);
        assert!(params.min_p_chain);
        assert_eq!(params.offset[1], 9 << 32);
        assert_eq!(params.seed[3], 11);
        let bytes = params.bytes();
        assert_eq!(bytes.len(), WindowParams::BYTES);
        assert_eq!(f32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 0.7);
        assert_eq!(i32::from_ne_bytes(bytes[WindowParams::TOP_K + 4..WindowParams::TOP_K + 8].try_into().unwrap()), 40);
        assert_eq!(u64::from_ne_bytes(bytes[WindowParams::OFFSET + 8..WindowParams::OFFSET + 16].try_into().unwrap()), 9 << 32);
        assert!(!WindowParams::new(0, &[row(0, 1.0, 0, 0.0)]).min_p_chain);
        // An argmax row with logprobs takes the plain softmax and never starts the min-p chain.
        let mut kept = row(2, 0.0, 40, 0.05);
        kept.sampling.top_logprobs = Some(3);
        let params = WindowParams::new(0, &[kept]);
        assert_eq!((params.temperature[2], params.top_k[2], params.top_p[2], params.min_p[2]), (1.0, VOCAB as i32, 1.0, 0.0));
        assert!(!params.min_p_chain);
    }

    fn graph_row(row: usize, sampling: SpanSampling, position: u64) -> GraphRow {
        GraphRow { row, sampling, position, slot: row % SLOTS, request: RequestId { epoch: 1, ordinal: row as u64 }, draft: None }
    }

    #[test]
    fn graph_params_draw_sampled_rows_and_keep_every_other_argmax() {
        let hot = SpanSampling { temperature: 0.7, top_k: 0, top_p: 0.9, min_p: 0.0, seed: 9, top_logprobs: None, ..SpanSampling::default() };
        let kept = SpanSampling { temperature: 0.0, top_logprobs: Some(2), ..hot.clone() };
        let params = GraphParams::new(&[
            graph_row(3, hot.clone(), 40),
            graph_row(35, hot.clone(), 41),
            graph_row(7, kept, 12),
        ]).unwrap();
        // Drawn rows gather from the drawn half; every other row keeps its argmax pair.
        assert_eq!((params.index[3], params.index[35], params.index[7], params.index[0]), (67, 99, 7, 0));
        assert_eq!((params.temperature[3], params.top_k[3], params.top_p[3]), (0.7, VOCAB as i32, 0.9));
        assert_eq!((params.seed[35], params.offset[35]), (9, 41 << 32));
        // A logprobs-only row takes the plain softmax; idle rows a cheap top-k 1.
        assert_eq!((params.temperature[7], params.top_k[7], params.top_k[0]), (1.0, VOCAB as i32, 1));
        assert_eq!(params.param_bytes().len(), GraphParams::BYTES);
        assert_eq!(params.index_bytes().len(), GRAPH_ROWS * 4);
        // Min-p rows take the renorm chain; rows beyond the head pass are refused.
        let chain = GraphParams::new(&[graph_row(1, SpanSampling { min_p: 0.1, ..hot.clone() }, 2)]).unwrap();
        assert!(chain.min_p_chain && chain.min_p[1] == 0.1);
        // A drawing row with edited logits draws as usual; a greedy one gathers the
        // edited argmax (third block) and draws nothing without logprobs.
        let penalized = SpanSampling { repetition_penalty: 1.2, ..hot.clone() };
        let greedy = SpanSampling { temperature: 0.0, frequency_penalty: 0.5, ..SpanSampling::default() };
        let edited = GraphParams::new(&[graph_row(1, penalized, 2), graph_row(33, greedy, 3)]).unwrap();
        assert_eq!((edited.index[1], edited.index[33], edited.top_k[33]), (65, 2 * GRAPH_ROWS as i32 + 33, 1));
        // Rows under a grammar (P2.2) stay on the P2.1b path.
        let grammar = SpanSampling { grammar: true, ..SpanSampling::default() };
        assert!(GraphParams::new(&[graph_row(1, grammar, 2)]).is_err());
        assert!(GraphParams::new(&[graph_row(GRAPH_ROWS, hot, 2)]).is_err());
    }

    #[test]
    fn graph_edits_give_draft_rows_scratch_slots_with_their_draft() {
        let hot = SpanSampling {
            temperature: 0.8, frequency_penalty: 0.25, presence_penalty: 0.5, repetition_penalty: 1.1,
            logit_bias: vec![(9, 3.0)], ..SpanSampling::default()
        };
        let request = RequestId { epoch: 2, ordinal: 7 };
        let bonus = GraphRow { row: 4, sampling: hot.clone(), position: 20, slot: 6, request, draft: None };
        let draft = GraphRow { row: 32, sampling: hot.clone(), position: 21, slot: 6, request, draft: Some(77) };
        let plain = SpanSampling { temperature: 0.7, ..SpanSampling::default() };
        let other = graph_row(5, plain, 9);
        let mut owners = [None; SLOTS];
        let edits = GraphEdits::new(&[bonus.clone(), other.clone(), draft.clone()], &mut owners).unwrap();
        // The bonus row reads slot 6, the draft row its scratch slot (slot 6 plus token 77).
        assert_eq!((edits.slot_of_row[4], edits.slot_of_row[32], edits.slot_of_row[5]), (6, (SLOTS + 6) as i32, -1));
        assert_eq!(edits.scratch, [((SLOTS + 6) as i32, 77, 0.25, 0.5, 1.1)]);
        // A new request in slot 6 resets it once; the bias applies to both rows.
        assert_eq!((edits.resets.clone(), owners[6]), (vec![6], Some(request)));
        assert_eq!(edits.bias, [(4, 9, 3.0), (32, 9, 3.0)]);
        assert!(edits.penalized() && !edits.edited_argmax);
        assert!(GraphEdits::new(&[bonus.clone(), draft.clone()], &mut owners).unwrap().resets.is_empty());
        let bytes = edits.arg_bytes();
        assert_eq!(bytes.len(), GRAPH_STAGE_ARG_BYTES);
        let entry = |block: usize, index: usize| {
            let at = (block * GRAPH_ROWS + index) * 4;
            i32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap())
        };
        assert_eq!((entry(0, 32), entry(1, 0), entry(2, 0), entry(3, 0)), ((SLOTS + 6) as i32, 6, (SLOTS + 6) as i32, 77));
        // A greedy row with a bias takes the edited argmax; slots beyond the rank are refused.
        let greedy = graph_row(8, SpanSampling { logit_bias: vec![(1, -5.0)], ..SpanSampling::default() }, 3);
        assert!(GraphEdits::new(&[greedy], &mut owners).unwrap().edited_argmax);
        let far = GraphRow { slot: SLOTS, ..bonus };
        assert!(GraphEdits::new(&[far], &mut owners).is_err());
        let commits = commit_arg_bytes(&[(6, 77, 0.25, 0.5, 1.1), (6, 78, 0.25, 0.5, 1.1)]);
        assert_eq!(commits.len(), GRAPH_COMMIT_ARG_BYTES);
        assert_eq!(i32::from_ne_bytes(commits[(GRAPH_ROWS + 1) * 4..(GRAPH_ROWS + 1) * 4 + 4].try_into().unwrap()), 78);
    }

    #[test]
    fn window_edits_reset_new_requests_and_place_the_bias() {
        let penalized = SpanSampling {
            temperature: 0.8, presence_penalty: 0.5, frequency_penalty: 0.2, logit_bias: vec![(9, 3.0), (11, -100.0)],
            ..SpanSampling::default()
        };
        let mut owners = [None; SLOTS];
        let mut a = row(5, 0.8, 0, 0.0);
        a.sampling = penalized.clone();
        a.slot = 7;
        let mut plain = row(6, 0.8, 0, 0.0);
        plain.slot = 8;
        let edits = WindowEdits::new(4, 16, &[a.clone(), plain.clone()], &mut owners).unwrap();
        // Window row 1 is slot 7 (new request: reset); row 2 has no penalties.
        assert_eq!(edits.slot_of_row[..3], [-1, 7, -1]);
        assert_eq!(edits.resets, [7]);
        assert_eq!(edits.bias, [(1, 9, 3.0), (1, 11, -100.0)]);
        assert_eq!(owners[7], Some(a.request));
        // The same request again: no reset; another request in the slot: reset.
        assert!(WindowEdits::new(4, 16, &[a.clone()], &mut owners).unwrap().resets.is_empty());
        a.request.ordinal += 100;
        assert_eq!(WindowEdits::new(4, 16, &[a.clone()], &mut owners).unwrap().resets, [7]);
        // Arguments land in their blocks; edits are (row, token, value) triples.
        let bytes = edits.arg_bytes(&[(7, 42, 0.2, 0.5, 1.0)]);
        assert_eq!(bytes.len(), PENALTY_ARG_BYTES);
        assert_eq!(i32::from_ne_bytes(bytes[4..8].try_into().unwrap()), 7);
        assert_eq!(i32::from_ne_bytes(bytes[WINDOW * 4..WINDOW * 4 + 4].try_into().unwrap()), 7);
        assert_eq!(i32::from_ne_bytes(bytes[3 * WINDOW * 4..3 * WINDOW * 4 + 4].try_into().unwrap()), 42);
        assert_eq!(edits.bias_bytes().len(), 2 * EDIT_BYTES);
        a.slot = SLOTS;
        assert!(WindowEdits::new(4, 16, &[a], &mut owners).is_err());
        // P2.2: a grammar row carries its decoded mask; one without a mask is refused.
        let mut words = vec![0u32; MASK_WORDS];
        words[3] = 0x10;
        let mut g = row(9, 0.0, 0, 0.0);
        g.sampling = SpanSampling {
            grammar: true, mask: Some(crate::pro_schedule::encode_mask(&words)), ..SpanSampling::default()
        };
        let edits = WindowEdits::new(4, 16, &[g.clone()], &mut owners).unwrap();
        assert_eq!(edits.masks, [(5, words.clone())]);
        let (rows, bitmask) = edits.mask_bytes();
        assert_eq!((rows.len(), bitmask.len()), (4, MASK_WORDS * 4));
        g.sampling.mask = None;
        assert!(WindowEdits::new(4, 16, &[g], &mut owners).is_err());
        // An edited greedy row takes the plain softmax (its logprobs) and keeps
        // out of the min-p chain; its token is the edited argmax.
        let greedy = SpanSampling { temperature: 0.0, repetition_penalty: 1.3, ..SpanSampling::default() };
        let mut g = row(4, 0.0, 0, 0.0);
        g.sampling = greedy;
        let params = WindowParams::new(4, &[g]);
        assert_eq!((params.temperature[0], params.top_k[0]), (1.0, VOCAB as i32));
        assert!(!params.min_p_chain);
    }

    #[test]
    fn logprobs_keep_the_wanted_count_and_stay_finite() {
        let got = member_logprob(7, f32::NEG_INFINITY, &[7, 9, 11], &[-0.1, -2.0, f32::NEG_INFINITY], 2).unwrap();
        assert_eq!(got, TokenLogprob { token: 7, logprob: f32::MIN, top: vec![(7, -0.1), (9, -2.0)] });
        assert_eq!(member_logprob(7, -0.5, &[7, 9], &[-0.5, f32::NEG_INFINITY], 2).unwrap().top[1], (9, f32::MIN));
        assert!(member_logprob(7, -0.5, &[-1], &[-0.5], 1).is_err());
        assert!(member_logprob(7, -0.5, &[], &[], 0).unwrap().top.is_empty());
    }

    #[test]
    fn picks_map_spans_to_head_and_lane_rows() {
        use crate::pro_schedule::{RequestId, SlotId};
        let hot = SpanSampling { temperature: 0.7, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 1, top_logprobs: None, ..SpanSampling::default() };
        let span = |index: usize, tokens: std::ops::Range<usize>, positions: std::ops::Range<usize>, sample| SequenceSpan {
            request: RequestId { epoch: 1, ordinal: index as u64 + 1 }, slot: SlotId { owner: 0, index, generation: 1 },
            tokens, positions, sample,
        };
        // A prefill chunk that does not sample, then a sampled final chunk and a greedy one.
        let batch = RankBatch {
            tokens: vec![1; 6],
            sequences: vec![span(0, 0..2, 0..2, false), span(1, 2..5, 4..7, true), span(2, 5..6, 3..4, true)],
            sampling: vec![None, Some(hot.clone()), None],
        };
        let picks = head_picks(&batch, Some(Phase::Prefill), false, |row| Some(100 + row as i32)).unwrap();
        assert_eq!(picks, vec![SampledRow {
            row: 0, span: 1, slot: 1, request: RequestId { epoch: 1, ordinal: 2 }, sampling: hot.clone(), position: 7,
            argmax: 100, commit: true,
        }]);
        // The verify graph reads span i's bonus at lane-0 row i.
        let decode = RankBatch {
            tokens: vec![1; 2],
            sequences: vec![span(0, 0..1, 9..10, true), span(1, 1..2, 5..6, true)],
            sampling: vec![None, Some(hot.clone())],
        };
        let picks = lane_picks(&decode, &[Some(3), Some(4)], false).unwrap();
        assert_eq!(picks, vec![SampledRow {
            row: 1, span: 1, slot: 1, request: RequestId { epoch: 1, ordinal: 2 }, sampling: hot.clone(), position: 6,
            argmax: 4, commit: true,
        }]);
        // With the graph's sampling stage only spans under a grammar (P2.2) are
        // left for the post-replay draw; min-p, penalties and bias are drawn in it.
        assert!(lane_picks(&decode, &[Some(3), Some(4)], true).unwrap().is_empty());
        let chain = RankBatch {
            tokens: decode.tokens.clone(), sequences: decode.sequences.clone(),
            sampling: vec![None, Some(SpanSampling { min_p: 0.1, ..hot.clone() })],
        };
        assert!(lane_picks(&chain, &[Some(3), Some(4)], true).unwrap().is_empty());
        let penalized = SpanSampling { frequency_penalty: 1.0, ..hot.clone() };
        let edited = RankBatch {
            tokens: decode.tokens.clone(), sequences: decode.sequences.clone(), sampling: vec![None, Some(penalized.clone())],
        };
        assert!(lane_picks(&edited, &[Some(3), Some(4)], true).unwrap().is_empty());
        assert_eq!(lane_picks(&edited, &[Some(3), Some(4)], false).unwrap()[0].sampling, penalized);
        let grammar = SpanSampling { grammar: true, ..SpanSampling::default() };
        let masked = RankBatch {
            tokens: decode.tokens.clone(), sequences: decode.sequences.clone(), sampling: vec![None, Some(grammar.clone())],
        };
        assert_eq!(lane_picks(&masked, &[Some(3), Some(4)], true).unwrap()[0].sampling, grammar);
        let wide = RankBatch { tokens: vec![1; 2], sequences: vec![span(0, 0..2, 9..11, true)], sampling: vec![Some(hot.clone())] };
        assert!(lane_picks(&wide, &[Some(3)], false).is_err());
        assert!(lane_picks(&wide, &[Some(3)], true).unwrap().is_empty());
        // The second eager head pass draws verify spans' draft rows, at the span end.
        let picks = head_picks(&wide, Some(Phase::Decode), true, |_| Some(8)).unwrap();
        assert_eq!(picks, vec![SampledRow {
            row: 0, span: 0, slot: 0, request: RequestId { epoch: 1, ordinal: 1 }, sampling: hot.clone(), position: 11,
            argmax: 8, commit: false,
        }]);
        assert_eq!(head_picks(&wide, Some(Phase::Decode), false, |_| Some(8)).unwrap()[0].position, 10);
    }
}
