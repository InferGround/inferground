//! Per-rank scheduler of the Rust capacity service, compatible policy.
//!
//! It reproduces the internal Python scheduler (phase-isolated, as the service runs
//! it) with the central loop split by rank. Every decision of the Python scheduler is
//! rank-local except two, which become explicit inputs here:
//! - the step phase depends on whether any rank has extend-ready or decode-ready work
//!   (`Readiness` of all ranks, exchanged by the step synchronization before planning);
//! - the rank of a request without `routed_dp_rank` is chosen by the front end when the
//!   request is submitted (Python chooses at admission time from the then-current load).
//!
//! Identity: requests are named by an opaque `key` the front end assigns; admission order
//! (`order`) is per rank and only orders this rank's requests, like the Python admission
//! sequence restricted to one rank.
use std::collections::VecDeque;

/// Per-step DSA sequence limit (`serving_dsa::MAX_DSA_SEQUENCES_PER_STEP`).
pub const MAX_SEQUENCES_PER_STEP: usize = 32;
pub const MAX_ACTIVE_PER_RANK: usize = 32;
pub const MODEL_CONTEXT: u64 = 1_048_576;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Decode,
    Extend,
}

/// Step policy. `Compatible` reproduces the Python scheduler (alternate phases under
/// contention, rotate prompts). `PrefillFirst` is SGLang's with speculative decoding and DP
/// attention: any rank with prefill work makes the step a prefill step (the other
/// ranks run idle), and prompts are chunked first come first served, packed to the row
/// budget, so a partly prefilled prompt continues first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    #[default]
    Compatible,
    PrefillFirst,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Readiness {
    pub decode: bool,
    pub extend: bool,
}
impl Readiness {
    pub fn any(self) -> bool {
        self.decode || self.extend
    }
    pub fn union(self, other: Readiness) -> Readiness {
        Readiness { decode: self.decode || other.decode, extend: self.extend || other.extend }
    }
}

/// Every rank's prefill state at a step boundary: how many ranks there are, how
/// many have prefill work, and whether any of them is in the middle of a prompt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub ranks: usize,
    pub extend_ranks: usize,
    pub partial: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub active_per_rank: usize,
    pub chunk_rows: usize,
    pub resident_tokens: u64,
}
impl Limits {
    pub fn validate(self) -> Result<(), &'static str> {
        if !(1..=MAX_ACTIVE_PER_RANK).contains(&self.active_per_rank)
            || self.active_per_rank > self.chunk_rows
            || self.chunk_rows > crate::serving_batch::MAX_STEP_ROWS
            || self.resident_tokens < 128
            || !self.resident_tokens.is_multiple_of(128)
            || self.resident_tokens > u64::from(crate::serving_mla::MAX_POOL_TOKENS)
        {
            return Err("Invalid native row or activity budget");
        }
        Ok(())
    }
}

/// Expert-aligned rows of one rank's prefill MoE workspace: what the prefill layer runs a DeepEP
/// round in (`native/r5_moe/prefill_layer.c` `workspace_rows()`, the bundle's
/// `normal_grouped_capacity`, `scripts/hy4f/build-moe-layers.py` `GROUPED_ROWS`). A round with
/// more rows takes the layer's overflow allocation: never at the default 8,192 machine step rows;
/// a launch of more ([`overflow_rows`]) holds the largest such block in its startup bound, so the
/// allocation fits whatever the routing.
pub const PREFILL_WORKSPACE_ROWS: usize = 139_264;
/// The expert-parallel geometry of DeepEP's prefill round (`native/r5_deepep/transport.cc`:
/// `ranks`, `experts / ranks`, `topk`, and the per-expert `alignment` of the received counts).
pub const EP_RANKS: usize = 8;
pub const EP_LOCAL_EXPERTS: usize = 64;
pub const EP_TOP_K: usize = 16;
pub const EP_ALIGNMENT: usize = 128;
/// The most rows all ranks together put into one step (decodes and prompt chunks; a rank without
/// rows sends the extend pass's one dummy row) by default, DFly2 off: 8 x 1,024. Whatever the
/// routing, no rank's local experts then receive more expert-aligned rows than the workspace holds
/// ([`worst_grouped_rows`]: 69,632 at most by its bound, 69,504 exactly). A launch sets its own
/// (`[scheduler] step_rows`, [`RankScheduler::set_step_rows`]); above this one it reserves the
/// prefill layer's overflow block ([`overflow_rows`]).
pub const MACHINE_STEP_ROWS: usize = 8192;
const _: () = assert!(worst_grouped_rows(MACHINE_STEP_ROWS) <= PREFILL_WORKSPACE_ROWS);
/// The machine step rows by default with DFly2 on: 17,920 (8 x 2,240, DFly2's default
/// `chunk_rows` on every rank), whose worst routing (147,456 expert-aligned rows) takes the
/// overflow block.
pub const DFLY_MACHINE_STEP_ROWS: usize = 17_920;
/// The most machine step rows a launch takes: 8 x 4,096, what DeepEP's prefill buffers receive at
/// most per rank (`native/r5_deepep/transport.cc`: `capacity * ranks` rows of the 4,096-row
/// capacity build) and the torch cache's reserve counts (`capacity::TORCH_RESERVE_BASE_BI_ON`:
/// 32,768 received rows). No launch puts more than its ranks' chunk rows into a step anyway.
pub const MAX_MACHINE_STEP_ROWS: usize = EP_RANKS * 4096;
/// Bytes per expert-aligned row of the prefill layer's overflow block, which a round with more
/// rows than the workspace allocates for the whole round (`native/r5_moe/prefill_layer.c`
/// `allocate_rows`): the FP8 input (6,144), its scales (48), the gate/up result (8,192), the
/// activation (2,048) and its scales (16), the down result (12,288) and the expert of each row (4).
/// Each slot is rounded up to 256 B, which an expert-aligned total (a multiple of 128 rows) always
/// is: 28,740 B a row.
pub const OVERFLOW_ROW_BYTES: u64 = {
    let (hidden, intermediate) =
        (crate::hy4f_contract::ROUTED_EXPERT_HIDDEN as u64, crate::hy4f_contract::MOE_INTERMEDIATE as u64);
    hidden + (hidden / 512) * 4 + 2 * intermediate * 2 + intermediate + (intermediate / 512) * 4 + hidden * 2 + 4
};
const _: () = assert!(OVERFLOW_ROW_BYTES == 12_316 && (EP_ALIGNMENT as u64 * 4).is_multiple_of(256));

/// The expert-aligned rows of the overflow block a launch of `step_rows` machine step rows
/// reserves: [`worst_grouped_rows`] of them when that exceeds the workspace
/// ([`PREFILL_WORKSPACE_ROWS`]), else none. With the block in the startup bound (and so out of the
/// KV pool) the prefill layer's allocation for any round fits whatever the routing.
pub const fn overflow_rows(step_rows: usize) -> usize {
    let rows = worst_grouped_rows(step_rows);
    if rows > PREFILL_WORKSPACE_ROWS { rows } else { 0 }
}

/// The bytes of [`overflow_rows`]: 4,237,885,440 B at 17,920 step rows, none at 8,192.
pub const fn overflow_reserve_bytes(step_rows: usize) -> u64 {
    overflow_rows(step_rows) as u64 * OVERFLOW_ROW_BYTES
}
const _: () = assert!(overflow_reserve_bytes(DFLY_MACHINE_STEP_ROWS) > 0 && overflow_reserve_bytes(MACHINE_STEP_ROWS) == 0);

/// The most expert-aligned rows one rank's local experts can receive in one DeepEP prefill round
/// when all ranks send `rows` rows in all, under any routing: every row reaches the rank (DeepEP
/// sends a row to a rank once), each row takes at most min(top-k, local experts) of its experts,
/// and each local expert's count is padded up to the alignment. The same bound as the
/// transport's `aligned_expert_rows` and the prefill layer's `worst_grouped`
/// (`8 * 4096` rows: 266,240; `8 * 1024`: 69,632).
pub const fn worst_grouped_rows(rows: usize) -> usize {
    let per_row = if EP_TOP_K < EP_LOCAL_EXPERTS { EP_TOP_K } else { EP_LOCAL_EXPERTS };
    (rows * per_row + EP_LOCAL_EXPERTS * (EP_ALIGNMENT - 1)).div_ceil(EP_ALIGNMENT) * EP_ALIGNMENT
}

/// The rows one rank may plan in an extend step, its decodes and prompt chunks together:
/// `chunk_rows`, lowered while several ranks have prompts so that all ranks' rows stay within
/// [`MACHINE_STEP_ROWS`]. The `census.extend_ranks` ranks with prompts share what the other ranks
/// leave; each of those plans at most `decode_rows` (its decodes, at least the dummy row). Every
/// rank computes it from the same census, so every rank has the same budget: 1,024 when all eight
/// ranks have prompts, `chunk_rows` (4,096) when one has.
pub fn extend_rows(chunk_rows: usize, decode_rows: usize, census: Census) -> usize {
    extend_rows_within(chunk_rows, decode_rows, census, MACHINE_STEP_ROWS)
}

/// [`extend_rows`] with `machine_rows` in place of [`MACHINE_STEP_ROWS`].
pub fn extend_rows_within(chunk_rows: usize, decode_rows: usize, census: Census, machine_rows: usize) -> usize {
    let ranks = census.ranks.max(1);
    let prompts = census.extend_ranks.clamp(1, ranks);
    let others = (ranks - prompts) * decode_rows.max(1);
    chunk_rows.min(machine_rows.saturating_sub(others) / prompts)
}

/// The `[scheduler]` settings that decide how many rows one step can hold, under their names in
/// the serve configuration file and `--print-config` (hy4f-serve `defaults_with`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowConfig {
    pub chunk_rows: usize,
    pub active_per_rank: usize,
    pub mtp_drafts: usize,
}
impl RowConfig {
    /// The most rows a rank without prompts of its own puts into a step: its decodes, at most
    /// [`MAX_SEQUENCES_PER_STEP`] requests of `1 + mtp_drafts` rows each.
    pub fn decode_rows(self) -> usize {
        self.active_per_rank.min(MAX_SEQUENCES_PER_STEP) * (1 + self.mtp_drafts)
    }
}

/// The worst case of a row configuration over every census: the smallest extend budget a rank
/// with prompts gets, the most rows of one step on all ranks, and the expert-aligned rows that
/// puts on one rank in the worst routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillBound {
    pub least_extend_rows: usize,
    pub step_rows: usize,
    pub grouped_rows: usize,
}

/// Why a row configuration does not fit.
enum Overflow {
    /// A rank with prompts could not plan its own decodes beside the other ranks' decodes.
    Decodes { decode_rows: usize, budget: usize },
    /// The worst routing of a step's rows exceeds one rank's workspace.
    Workspace { step_rows: usize, grouped_rows: usize },
}

/// [`PrefillBound`] of `config` on `ranks` ranks with `machine_rows` rows of one step on all
/// ranks (`None`: no step budget, every rank up to `chunk_rows`), whose prefill rounds fit
/// `capacity` expert-aligned rows.
fn bound_of(config: RowConfig, ranks: usize, machine_rows: Option<usize>, capacity: usize) -> Result<PrefillBound, Overflow> {
    let chunk_rows = config.chunk_rows;
    let decode_rows = config.decode_rows().max(1);
    let machine_rows = machine_rows.unwrap_or(ranks * chunk_rows.max(decode_rows));
    let mut bound = PrefillBound { least_extend_rows: chunk_rows, step_rows: ranks * decode_rows, grouped_rows: 0 };
    for prompts in 1..=ranks {
        let census = Census { ranks, extend_ranks: prompts, partial: false };
        let each = extend_rows_within(chunk_rows, decode_rows, census, machine_rows);
        if each < decode_rows.min(chunk_rows) {
            return Err(Overflow::Decodes { decode_rows, budget: machine_rows });
        }
        bound.least_extend_rows = bound.least_extend_rows.min(each);
        bound.step_rows = bound.step_rows.max(prompts * each + (ranks - prompts) * decode_rows);
    }
    bound.grouped_rows = worst_grouped_rows(bound.step_rows);
    if bound.grouped_rows > capacity {
        return Err(Overflow::Workspace { step_rows: bound.step_rows, grouped_rows: bound.grouped_rows });
    }
    Ok(bound)
}

/// [`PrefillBound`] of `config` on `ranks` ranks within [`MACHINE_STEP_ROWS`]. A configuration
/// whose worst case does not fit is refused with the `[scheduler]` key to lower and the largest
/// value of it that fits (by this same bound).
pub fn prefill_bound(config: RowConfig, ranks: usize) -> Result<PrefillBound, String> {
    prefill_bound_within(config, ranks, Some(MACHINE_STEP_ROWS))
}

/// [`prefill_bound`] with `machine_rows` rows of one step on all ranks in place of
/// [`MACHINE_STEP_ROWS`] (`None`: no step budget, the planning before 2026-11-28).
pub fn prefill_bound_within(config: RowConfig, ranks: usize, machine_rows: Option<usize>) -> Result<PrefillBound, String> {
    prefill_bound_reserved(config, ranks, machine_rows, 0)
}

/// [`prefill_bound_within`] for a launch whose startup bound holds an overflow block of
/// `reserved_rows` expert-aligned rows ([`overflow_rows`]; 0: none): a prefill round then fits up
/// to the larger of the workspace and that block. Without the block a configuration whose worst
/// routing exceeds the workspace is refused as before.
pub fn prefill_bound_reserved(
    config: RowConfig,
    ranks: usize,
    machine_rows: Option<usize>,
    reserved_rows: usize,
) -> Result<PrefillBound, String> {
    let capacity = PREFILL_WORKSPACE_ROWS.max(reserved_rows);
    if !(1..=EP_RANKS).contains(&ranks) || config.chunk_rows == 0 || config.active_per_rank == 0 {
        return Err(format!(
            "[scheduler] chunk_rows = {} and active_per_rank = {} on {ranks} GPUs: a step needs at least one row \
             and one request on at most {EP_RANKS} GPUs",
            config.chunk_rows, config.active_per_rank
        ));
    }
    let why = match bound_of(config, ranks, machine_rows, capacity) {
        Ok(bound) => return Ok(bound),
        Err(why) => why,
    };
    let fits = |c: &RowConfig| bound_of(*c, ranks, machine_rows, capacity).is_ok();
    let chunk = || (1..config.chunk_rows).rev().map(|v| RowConfig { chunk_rows: v, ..config }).find(fits).map(|c| ("chunk_rows", config.chunk_rows, c.chunk_rows));
    let active = || {
        (1..config.active_per_rank.min(MAX_SEQUENCES_PER_STEP))
            .rev()
            .map(|v| RowConfig { active_per_rank: v, ..config })
            .find(fits)
            .map(|c| ("active_per_rank", config.active_per_rank, c.active_per_rank))
    };
    let drafts = || (0..config.mtp_drafts).rev().map(|v| RowConfig { mtp_drafts: v, ..config }).find(fits).map(|c| ("mtp_drafts", config.mtp_drafts, c.mtp_drafts));
    let (problem, fix) = match why {
        Overflow::Workspace { step_rows, grouped_rows } => (
            format!(
                "one step can hold {step_rows} rows on {ranks} GPUs, which the routing can turn into {grouped_rows} \
                 expert-aligned rows on one GPU, more than its {capacity}-row MoE workspace{}",
                if reserved_rows > 0 { " and overflow reserve" } else { "" }
            ),
            chunk().or_else(active).or_else(drafts),
        ),
        Overflow::Decodes { decode_rows, budget } => (
            format!(
                "each GPU can put {decode_rows} decode rows into one step, too many to leave a prefilling GPU \
                 its own decodes within the {budget}-row step budget across {ranks} GPUs"
            ),
            active().or_else(drafts),
        ),
    };
    let setting = format!(
        "[scheduler] chunk_rows = {}, active_per_rank = {}, mtp_drafts = {}",
        config.chunk_rows, config.active_per_rank, config.mtp_drafts
    );
    Err(match fix {
        Some((key, value, largest)) => format!("[scheduler] {key} = {value}: {problem}; set {key} to at most {largest}"),
        None => format!("{setting}: {problem}; no smaller chunk_rows, active_per_rank or mtp_drafts fits"),
    })
}

/// Positions a request reserves past `prompt + count` with `drafts` MTP drafts and
/// `unverified` debug-only further drafts: `2 * drafts - 2 + unverified` (see
/// [`RankScheduler::reservation_for`]). Every worker reports it in its ready event and the
/// front end admits with it, so a request the worker would refuse never reaches it.
pub fn reservation_extra(drafts: usize, unverified: u32) -> u32 {
    ((2 * drafts).saturating_sub(2) as u32).saturating_add(unverified)
}

/// Positions a request reserves past `prompt + count` with a DFly2 draft block of `drafts` (K)
/// drafts and `unverified` debug-only further drafts: `2 * drafts + unverified`. After the last
/// verify step the committed prefix reaches `prompt + count - 1 + k` (as with MTP); the draft block
/// the same step runs then writes its K + 1 rows from the next position (the anchor), up to
/// position `prompt + count + 2k - 1`: `2k` past the base reservation, two more than MTP's
/// `2k - 2` ([`reservation_extra`]).
pub fn reservation_extra_dfly(drafts: usize, unverified: u32) -> u32 {
    ((2 * drafts) as u32).saturating_add(unverified)
}

/// `ceil((prompt + count) / 128) * 128`, the base per-request reservation; with MTP drafts
/// a request reserves more, see [`RankScheduler::reservation_for`].
pub fn reservation(prompt_tokens: usize, count: u32) -> u64 {
    (prompt_tokens as u64 + u64::from(count)).div_ceil(128) * 128
}

/// How a request may end before `count` tokens: the token ids that end it
/// (the model's EOS set merged in by the front end unless `ignore_eos`) and the tokens it must
/// produce before one of them may end it. The stop token itself is not delivered.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stops {
    /// Sorted and deduplicated.
    ids: Vec<u32>,
    min_new: u32,
}
impl Stops {
    pub fn new(mut ids: Vec<u32>, min_new: u32) -> Self {
        ids.sort_unstable();
        ids.dedup();
        Self { ids, min_new }
    }
    pub fn none() -> Self {
        Self::default()
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn min_new(&self) -> u32 {
        self.min_new
    }
    /// Whether `token`, produced after `produced` earlier tokens, ends the request.
    fn ends(&self, produced: u32, token: u32) -> bool {
        produced >= self.min_new && self.ids.binary_search(&token).is_ok()
    }
}

/// One request's sampling parameters (temperature > 0); a greedy request has none and
/// takes the measured argmax path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequestSampling {
    pub temperature: f32,
    pub top_p: f32,
    /// `<= 0`: no top-k.
    pub top_k: i32,
    /// 0: no min-p.
    pub min_p: f32,
    /// Philox seed of the request (the client's, or one the front end drew).
    pub seed: u64,
}

/// A request's sampling items beyond the distribution parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingExtras {
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
    /// OpenAI `logit_bias`, token ids below the vocabulary.
    pub logit_bias: Vec<(u32, f32)>,
    /// `Some(k)`: the chosen tokens' log probabilities and the `k` most likely each.
    pub logprobs: Option<u8>,
}
impl Default for SamplingExtras {
    fn default() -> Self {
        Self { frequency_penalty: 0.0, presence_penalty: 0.0, repetition_penalty: 1.0, logit_bias: Vec::new(), logprobs: None }
    }
}
impl SamplingExtras {
    pub fn penalized(&self) -> bool {
        self.frequency_penalty != 0.0 || self.presence_penalty != 0.0 || self.repetition_penalty != 1.0
    }
}

/// A chosen token's log probability and the most likely alternatives, most likely first.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone, Debug)]
struct Pending {
    key: u64,
    prompt: Vec<u32>,
    count: u32,
    reservation: u64,
    stops: Stops,
    sampling: Option<RequestSampling>,
}

#[derive(Clone, Debug)]
struct Active {
    key: u64,
    order: u64,
    prompt: Vec<u32>,
    count: u32,
    reservation: u64,
    prefix: usize,
    produced: u32,
    stops: Stops,
    sampling: Option<RequestSampling>,
    /// The stop token that ended the request; it then retires at the next step boundary.
    stopped: Option<u32>,
    /// Every token the verify and output rows emitted, delivered or not: position
    /// `prompt.len() + i` holds `emitted[i]`, so `prompt ++ emitted` names the tokens whose
    /// KV the request wrote (the prefix cache inserts `[..prefix]` of it).
    emitted: Vec<u32>,
    last_token: Option<u32>,
    /// The drafts of the next positions, from the step that emitted `last_token`:
    /// the MTP layer's, or the history lookup's when that has done better.
    drafts: Vec<u32>,
    /// Lookup drafts: the request's two draft sources and their scores.
    sources: Sources,
    /// Adaptive depth: moving averages of the drafts a verify step accepted and of the steps that
    /// ended on a rejected draft; their ratio estimates the acceptance of one draft
    /// whatever the depth verified.
    hit: f32,
    miss: f32,
    cancelled: bool,
    /// Constrained decoding: the request waits for its next position's grammar mask.
    held: bool,
}
impl Active {
    /// Tokens a verify step of `drafts` drafts is expected to emit: the bonus token and each
    /// draft while every draft before it was accepted.
    fn expect(&self, drafts: usize) -> f32 {
        let total = self.hit + self.miss;
        let rate = if total > 0.0 { (self.hit / total).clamp(0.0, 0.9999) } else { 0.0 };
        (1.0 - rate.powi(drafts as i32 + 1)) / (1.0 - rate)
    }
    fn ready(&self) -> bool {
        !self.cancelled && !self.held && self.stopped.is_none() && self.produced < self.count
    }
    fn finished(&self) -> bool {
        self.cancelled || self.stopped.is_some() || self.produced == self.count
    }
    fn decoding(&self) -> bool {
        self.prefix >= self.prompt.len()
    }
}

/// Adaptive depth: drafts per request of the shallow step, the adopted configuration. With adaptive
/// depth every step of the machine verifies this many drafts or the configured maximum.
pub const BASE_DRAFTS: usize = 3;
/// Weight of the past in a request's estimate of its draft acceptance.
const ACCEPT_DECAY: f32 = 0.9;
/// The draft acceptance a rank's first requests start from.
const ACCEPT_START: f32 = 0.75;
/// Deep steps start when the requests of the machine expect at least `DEEP_ENTER` times the
/// tokens of a shallow step from a deep one, and stop below `DEEP_LEAVE`: about 98% of the
/// drafts accepted. A deep step of seven drafts costs about 1.5 times a shallow step, and a
/// machine whose requests finish at scattered times fills its prefill steps badly, so the bar
/// keeps every workload with less predictable outputs on the shallow step.
const DEEP_ENTER: f32 = 1.90;
const DEEP_LEAVE: f32 = 1.80;
/// Deep steps need more decoding requests on the machine than one rank holds: with a few
/// requests left the sums are those few requests' own estimates, which cross the bar by
/// chance, and a deep step does not pay in the tail anyway.
const DEEP_REQUESTS: u64 = 33;
/// Fixed-point scale of the expected-token sums a rank publishes in its step word.
const DEPTH_SCALE: f32 = 256.0;

/// Output tokens a request keeps for the history lookup.
const LOOKUP_WINDOW: usize = 256;
/// The longest suffix the lookup matches; it tries shorter ones down to one token.
const LOOKUP_MATCH: usize = 8;
/// Weight of the past in each source's moving average of accepted drafts.
const LOOKUP_DECAY: f32 = 0.75;

/// Lookup drafts: a request's draft sources. A draft is only a verify row's input token and the
/// worker accepts it when it equals the token of the row before, so the source of the drafts
/// changes how many tokens a step emits, never which. The MTP layer mispredicts outputs that
/// loop (one token repeated, short cycles), where copying the continuation of the last
/// occurrence of the recent tokens is right; elsewhere the MTP drafts are. After every step
/// both sources are scored on the tokens the step revealed, and the next step verifies the
/// drafts of the source with the higher moving average.
#[derive(Clone, Debug, Default)]
struct Sources {
    /// The request's most recent output tokens, oldest first, at most `LOOKUP_WINDOW`.
    recent: Vec<u32>,
    /// The MTP drafts for the step in flight, whichever source that step verifies.
    mtp: Vec<u32>,
    /// The lookup's drafts for the step in flight, when the history has a match.
    lookup: Option<Vec<u32>>,
    /// Moving averages of the drafts each source would have had accepted.
    mtp_score: f32,
    lookup_score: f32,
    /// Whether the step in flight verifies the lookup's drafts.
    using_lookup: bool,
}
impl Sources {
    /// `count` drafts copied from after the most recent earlier occurrence of the longest
    /// matching suffix of `recent`. The copy runs on into the drafts themselves, which
    /// continues a cycle shorter than `count`.
    fn propose(recent: &[u32], count: usize) -> Option<Vec<u32>> {
        let end = recent.len();
        for length in (1..=LOOKUP_MATCH.min(end.saturating_sub(1))).rev() {
            let suffix = &recent[end - length..];
            for start in (0..end - length).rev() {
                if &recent[start..start + length] == suffix {
                    let source = start + length;
                    let mut drafts = Vec::with_capacity(count);
                    for index in 0..count {
                        let at = source + index;
                        drafts.push(if at < end { recent[at] } else { drafts[at - end] });
                    }
                    return Some(drafts);
                }
            }
        }
        None
    }
    /// A step emitted `tokens` and the worker returned `mtp` drafts for the next one: score
    /// both sources of the finished step, extend the history and choose the next drafts.
    fn advance(&mut self, tokens: &[u32], mtp: &[u32]) -> Vec<u32> {
        // Draft `i` is accepted while it equals emitted token `i`; the step revealed
        // `tokens.len()` of them, so a source is scored on at most that many drafts.
        let accepted = |drafts: &[u32]| drafts.iter().zip(tokens).take_while(|(d, t)| d == t).count() as f32;
        if !self.mtp.is_empty() {
            let lookup = self.lookup.as_deref().map_or(0.0, accepted);
            self.mtp_score = LOOKUP_DECAY * self.mtp_score + (1.0 - LOOKUP_DECAY) * accepted(&self.mtp);
            self.lookup_score = LOOKUP_DECAY * self.lookup_score + (1.0 - LOOKUP_DECAY) * lookup;
        } else {
            // The first drafts of a request: the MTP layer starts with full credit.
            self.mtp_score = mtp.len() as f32;
            self.lookup_score = 0.0;
        }
        self.recent.extend_from_slice(tokens);
        if self.recent.len() > LOOKUP_WINDOW {
            let excess = self.recent.len() - LOOKUP_WINDOW;
            self.recent.drain(..excess);
        }
        self.mtp = mtp.to_vec();
        self.lookup = Self::propose(&self.recent, mtp.len());
        self.using_lookup = self.lookup.is_some() && self.lookup_score > self.mtp_score;
        match (&self.lookup, self.using_lookup) {
            (Some(drafts), true) => drafts.clone(),
            _ => self.mtp.clone(),
        }
    }
}

/// A decode-phase chunk of two tokens is an MTP verify `[bonus, draft]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub key: u64,
    pub tokens: Vec<u32>,
    pub phase: Phase,
    /// With MTP, the prompt token after a non-final extend chunk.
    pub next: Option<u32>,
}

/// One rank's part of a step. `outputs` lists the keys that receive a token, in the
/// order the worker returns predictions (decodes, then a prompt that completes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub epoch: u64,
    pub phase: Phase,
    pub chunks: Vec<Chunk>,
    pub outputs: Vec<u64>,
    /// (key, rows, emits, verify): a verify advances by its emitted tokens instead.
    scheduled: Vec<(u64, usize, bool, bool)>,
    /// Verify chunks whose drafts come from the history lookup.
    pub lookups: usize,
    /// Drafts per output request this step produces (adaptive depth: fewer than configured on a
    /// shallow step).
    pub drafts: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub key: u64,
    pub token: u32,
    pub done: bool,
    /// `token` is the stop token that ended the request (`done` is set); it is not output.
    pub stop: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cancelled {
    /// Still pending: removed and retired at once (Python `_cancel_locked`).
    Retired,
    /// Admitted: excluded from plans, retired at the next step boundary.
    Deferred,
    Unknown,
}

pub struct RankScheduler {
    limits: Limits,
    pending: VecDeque<Pending>,
    active: Vec<Active>,
    reserved: u64,
    next_order: u64,
    rotation: usize,
    decode_rotation: usize,
    contended: Phase,
    epoch: u64,
    /// MTP drafts each decode step verifies per request: 0 without MTP, else the configured count.
    drafts: usize,
    policy: Policy,
    /// With `PrefillFirst`: after this many extend steps in a row while decode work waits,
    /// one decode step runs (the decode margin; `None` is SGLang's strict prefill priority).
    decode_after: Option<u32>,
    /// Extend steps in a row so far while decode work waited.
    starved: u32,
    /// With `PrefillFirst`: SGLang's `PrefillDelayer` `max_delay_passes`. While only
    /// some ranks have new prompts, none is mid-prompt and decode work waits, run decode
    /// instead, at most this many passes minus one in a row, so the ranks prefill together.
    prefill_delay: Option<u32>,
    /// Decode steps in a row so far that delayed a prefill.
    delayed: u32,
    /// With `PrefillFirst` (mixed steps): the decoding requests of a rank ride its extend steps.
    /// Their rows come first in the row budget and the prompt chunk takes the rest, so a
    /// verify pass shares the extend pass instead of reading every weight a second time.
    mixed: bool,
    /// Lookup drafts: a request's drafts come from the MTP layer or from its history, whichever has
    /// done better (see `Sources`).
    lookup: bool,
    /// Adaptive depth: the machine verifies `BASE_DRAFTS` or `drafts` drafts per step, by the draft
    /// acceptance its requests have had (`decide_drafts`).
    adaptive: bool,
    /// The machine is on deep steps (every rank holds the same state).
    deep: bool,
    /// Drafts per request the step being planned produces.
    step_drafts: usize,
    /// Debug-only: further draft positions per request to reserve (`set_unverified_drafts`).
    unverified: u32,
    /// DFly2: the drafts come from a draft block after each step, which reserves two positions
    /// more per request than MTP's further drafts ([`reservation_extra_dfly`], `set_dfly`).
    dfly: bool,
    /// Drafts a decoding request verifies at most in a step planned while this rank's queued
    /// prompt tokens exceed `backlog_tokens` (`set_backlog_drafts`; the configured count unless
    /// set, which caps nothing).
    prefill_drafts: usize,
    backlog_tokens: u64,
    /// The most rows all ranks put into one step (`set_step_rows`; [`MACHINE_STEP_ROWS`] unless set).
    step_rows: usize,
    /// A step completed by [`Self::complete_emitted_first`] whose drafts [`Self::set_drafts`] has
    /// not set yet: its epoch, and per output request that continues its key and the tokens it
    /// emitted (the lookup drafts score them). No step is planned meanwhile.
    awaiting: Option<Awaiting>,
    /// Debug-only: the share of drafts, in thousandths, that reach verification unchanged
    /// (`set_draft_accept`).
    draft_accept: Option<u16>,
    /// Debug-only: a request's first prompt chunk ends at this position (`set_first_chunk`).
    first_chunk: Option<usize>,
    /// A prompt chunk that does not finish its prompt ends on a multiple of this (`set_prompt_multiple`).
    prompt_multiple: usize,
    /// Prefix cache is active on this rank: [`Self::admit`] hands pending requests up to
    /// `active_per_rank` to the prefix cache so `make_room` evaluates only unborrowed own
    /// pages (and [`Self::set_cached_prefix`] drops borrowed pages from `reserved`).
    prefix_cache: bool,
    /// The requests the last [`Self::admit`] took, in admission order, each with its position in
    /// `pending` when it was taken: [`Self::unadmit`] puts them back where they were.
    last_admitted: Vec<(u64, usize)>,
}

impl RankScheduler {
    pub fn new(limits: Limits) -> Result<Self, &'static str> {
        Self::new_with_mtp(limits, false)
    }
    pub fn new_with_mtp(limits: Limits, mtp: bool) -> Result<Self, &'static str> {
        Self::new_with(limits, usize::from(mtp), Policy::Compatible)
    }
    /// `drafts` per decode step and request: 0 (no MTP), or 1 to `MAX_MTP_DRAFTS`.
    pub fn new_with(limits: Limits, drafts: usize, policy: Policy) -> Result<Self, &'static str> {
        limits.validate()?;
        if drafts > crate::serving_batch::MAX_MTP_DRAFTS {
            return Err("More MTP drafts per request than the engine verifies");
        }
        Ok(Self {
            limits,
            pending: VecDeque::new(),
            active: Vec::new(),
            reserved: 0,
            next_order: 0,
            rotation: 0,
            decode_rotation: 0,
            contended: Phase::Decode,
            epoch: 0,
            drafts,
            policy,
            decode_after: None,
            starved: 0,
            prefill_delay: None,
            delayed: 0,
            mixed: false,
            lookup: false,
            adaptive: false,
            deep: false,
            step_drafts: drafts,
            unverified: 0,
            dfly: false,
            prefill_drafts: drafts,
            backlog_tokens: 0,
            step_rows: MACHINE_STEP_ROWS,
            awaiting: None,
            draft_accept: None,
            first_chunk: None,
            prompt_multiple: 1,
            prefix_cache: false,
            last_admitted: Vec::new(),
        })
    }

    /// Enable cache-aware admission: borrowed prefix-cache pages are excluded from `reserved`
    /// and physical placement is gated by the prefix cache's `make_room` check.
    pub fn set_prefix_cache(&mut self, on: bool) {
        self.prefix_cache = on;
    }

    /// Choose each request's drafts between the MTP layer's and its history's (see `Sources`).
    pub fn set_lookup_drafts(&mut self, lookup: bool) -> Result<(), &'static str> {
        if lookup && self.drafts == 0 {
            return Err("History-lookup drafts need MTP verify steps");
        }
        self.lookup = lookup;
        Ok(())
    }

    /// Delay prefill while only some ranks have new prompts (see `prefill_delay`).
    pub fn set_prefill_delay(&mut self, passes: Option<u32>) -> Result<(), &'static str> {
        if passes.is_some() && self.policy != Policy::PrefillFirst {
            return Err("A prefill delay needs the prefill-first policy");
        }
        if passes == Some(0) {
            return Err("A prefill delay must be at least one pass");
        }
        self.prefill_delay = passes;
        Ok(())
    }

    /// Whether this rank holds a prompt that is partly prefilled.
    /// Mixed steps: decoding requests ride extend steps (`PrefillFirst` only).
    pub fn set_mixed(&mut self, mixed: bool) -> Result<(), &'static str> {
        if mixed && self.policy != Policy::PrefillFirst {
            return Err("Mixed steps need the prefill-first policy");
        }
        self.mixed = mixed;
        Ok(())
    }

    pub fn partial(&self) -> bool {
        self.active.iter().any(|a| a.ready() && a.prefix > 0 && !a.decoding())
    }

    /// Whether a pure verify step of this rank's decoding requests has more rows than a
    /// decode-mode step takes (`MAX_DECODE_ROWS`; a wide verify).
    pub fn wide_decode(&self) -> bool {
        let cap = self.verify_cap();
        let rows: usize = self
            .active
            .iter()
            .filter(|a| a.ready() && a.decoding())
            .take(MAX_SEQUENCES_PER_STEP)
            .map(|a| 1 + cap.map_or(a.drafts.len(), |most| a.drafts.len().min(most)))
            .sum();
        rows > crate::serving_batch::MAX_DECODE_ROWS
    }

    /// Bound decode starvation under `PrefillFirst` (see `decode_after`).
    pub fn set_decode_after(&mut self, steps: Option<u32>) -> Result<(), &'static str> {
        if steps == Some(0) {
            return Err("A decode starvation bound must be at least one step");
        }
        self.decode_after = steps;
        Ok(())
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
    pub fn active_len(&self) -> usize {
        self.active.len()
    }
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    /// Queue a validated request. The caller has checked the reservation against the
    /// pool (NOT_RESIDENT) and the queue capacity.
    /// The reservation of a request here, for `k = drafts` MTP drafts. A verify step runs
    /// while `produced < count` from `prefix = prompt + produced - 1` and commits every row it
    /// accepted, even past `count` (the forward pass does not know `count`): after the last
    /// one the committed prefix reaches `prompt + count - 1 + k`. That step's further drafts
    /// then write `k - 1` rows from it, at offsets `0..=k-2`, so a request writes up to
    /// position `prompt + count + 2k - 3`: `2k - 2` past the base reservation.
    /// (Reserving only `k - 1` past it took the worker down when a re-tokenized prompt left
    /// no slack in a client A/B run: "chunk exceeds the explicitly reserved
    /// input plus output capacity".)
    ///
    /// With DFly2 (`set_dfly`) the draft block after that step writes K + 1 rows from the next
    /// position: `2k` past the base reservation ([`reservation_extra_dfly`]).
    pub fn reservation_for(&self, prompt_tokens: usize, count: u32) -> u64 {
        let extra = if self.dfly {
            reservation_extra_dfly(self.drafts, self.unverified)
        } else {
            reservation_extra(self.drafts, self.unverified)
        };
        reservation(prompt_tokens, count.saturating_add(extra))
    }

    /// DFly2's reservation ([`reservation_extra_dfly`]) for a scheduler of DFly2's K drafts per
    /// request (1 to `DFLY_DRAFTS`); off, MTP's. Before the first request is queued.
    pub fn set_dfly(&mut self, on: bool) -> Result<(), &'static str> {
        if on && !(1..=crate::forward_device::capacity_dfly_weights::DFLY_DRAFTS).contains(&self.drafts) {
            return Err("DFly2 verifies one to five drafts per request");
        }
        if !self.pending.is_empty() || !self.active.is_empty() {
            return Err("the DFly2 reservation is set before the first request");
        }
        self.dfly = on;
        Ok(())
    }

    /// Adaptive depth: steps verify `BASE_DRAFTS` drafts unless the machine's
    /// requests accept nearly every draft, then the configured maximum.
    pub fn set_adaptive_drafts(&mut self, adaptive: bool) -> Result<(), &'static str> {
        if adaptive && self.drafts <= BASE_DRAFTS {
            return Err("Adaptive depth needs more than three MTP drafts configured");
        }
        self.adaptive = adaptive;
        self.step_drafts = if adaptive { BASE_DRAFTS } else { self.drafts };
        Ok(())
    }

    /// This rank's part of the depth decision, for its step word: the tokens its decoding
    /// requests expect from a shallow and from a deep verify step, in fixed point, and the
    /// number of those requests.
    pub fn depth_sums(&self) -> [u32; 3] {
        if !self.adaptive {
            return [0, 0, 0];
        }
        let mut sums = [0.0f32; 2];
        let mut requests = 0;
        for a in self.active.iter().filter(|a| a.ready() && a.decoding()) {
            sums[0] += a.expect(BASE_DRAFTS);
            sums[1] += a.expect(self.drafts);
            requests += 1;
        }
        [(sums[0] * DEPTH_SCALE).round() as u32, (sums[1] * DEPTH_SCALE).round() as u32, requests]
    }

    /// The drafts per request this step produces, from the sums of every rank's
    /// `depth_sums` (expected tokens of a shallow and of a deep step, decoding requests). Every rank calls this once per step with the same sums, so every rank
    /// keeps the same state. Without adaptive depth it is the configured count.
    pub fn decide_drafts(&mut self, shallow: u64, deep: u64, requests: u64) -> usize {
        if self.adaptive {
            if requests < DEEP_REQUESTS {
                self.deep = false;
            } else if shallow > 0 {
                let ratio = deep as f32 / shallow as f32;
                if ratio >= DEEP_ENTER {
                    self.deep = true;
                } else if ratio < DEEP_LEAVE {
                    self.deep = false;
                }
            }
            self.step_drafts = if self.deep { self.drafts } else { BASE_DRAFTS };
        }
        self.step_drafts
    }

    /// Debug-only measurement (`HY4F_DEBUG_DRAFT_ACCEPT`): every draft reaches verification
    /// unchanged with probability `permille / 1000` and is otherwise replaced by another
    /// token, which the verify row rejects. It emulates a workload whose drafts are accepted
    /// less often; the emitted tokens do not change, only how many a step emits.
    pub fn set_draft_accept(&mut self, permille: Option<u16>) {
        self.draft_accept = permille.filter(|&p| p < 1000);
    }
    fn spoil(&self, key: u64, produced: u32, index: usize, draft: u32) -> u32 {
        let Some(permille) = self.draft_accept else {
            return draft;
        };
        // splitmix64 of (request, step, draft).
        let mut x = key.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (u64::from(produced) << 20) ^ index as u64;
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        if x % 1000 < u64::from(permille) {
            draft
        } else if draft == 0 {
            1
        } else {
            draft - 1
        }
    }

    /// Backlog-gated draft depth: in a step planned while this rank's queued prompt tokens
    /// ([`Self::queued_prompt_tokens`]) exceed `backlog` tokens, each decoding request verifies at
    /// most `drafts` of its drafts (0: its last token alone, one row), in extend and decode steps
    /// alike, so the prompts get the rows; at or below it, all of them. A backlog of 0 caps the
    /// drafts whenever any prompt token waits. The drafts a step produces stay the configured
    /// count. `drafts` at most the configured count (which it is unless set: no cap).
    pub fn set_backlog_drafts(&mut self, drafts: usize, backlog: u64) -> Result<(), &'static str> {
        if drafts > self.drafts {
            return Err("Backlog drafts exceed the configured draft count");
        }
        self.prefill_drafts = drafts;
        self.backlog_tokens = backlog;
        Ok(())
    }

    /// The most rows all ranks put into one step, which [`Self::plan_in`] keeps every extend step
    /// within ([`extend_rows_within`]): [`MACHINE_STEP_ROWS`] unless set; at most
    /// [`MAX_MACHINE_STEP_ROWS`], at least one row per rank. Above [`MACHINE_STEP_ROWS`] the
    /// launch must hold the overflow block ([`overflow_rows`]) in its startup bound
    /// (`capacity::cache_upper_bound` does) and check the configuration with
    /// [`prefill_bound_reserved`].
    pub fn set_step_rows(&mut self, rows: usize) -> Result<(), &'static str> {
        if !(EP_RANKS..=MAX_MACHINE_STEP_ROWS).contains(&rows) {
            return Err("Machine step rows outside one row per rank to 8 x 4,096");
        }
        self.step_rows = rows;
        Ok(())
    }

    /// The machine step rows ([`Self::set_step_rows`]).
    pub fn step_rows(&self) -> usize {
        self.step_rows
    }

    /// This rank's queued prompt tokens: what its admitted requests have left to prefill. Pending
    /// requests do not count: the service admits before it plans, so a request still pending when
    /// a step is planned waits for a slot or for pool room, which drafting less would not give it
    /// (finishing requests sooner does).
    pub fn queued_prompt_tokens(&self) -> u64 {
        self.active.iter().filter(|a| !a.finished()).map(|a| a.prompt.len().saturating_sub(a.prefix)).sum::<usize>() as u64
    }

    /// The drafts a decoding request verifies at most in the step planned now: the backlog
    /// drafts while the queued prompt tokens exceed the backlog, else no cap.
    fn verify_cap(&self) -> Option<usize> {
        (self.drafts > 0 && self.prefill_drafts < self.drafts && self.queued_prompt_tokens() > self.backlog_tokens)
            .then_some(self.prefill_drafts)
    }

    /// Debug-only: reserve the positions of `count` more draft rows per request, which the
    /// worker runs without verifying them (`HY4F_DEBUG_EXTRA_DRAFTS`).
    pub fn set_unverified_drafts(&mut self, count: u32) {
        self.unverified = count;
    }

    /// Debug-only measurement (`HY4F_DEBUG_FIRST_CHUNK`): every prompt longer than
    /// `tokens` is prefilled in a first chunk of exactly `tokens` tokens and the rest in
    /// later steps, as a request whose first `tokens` tokens hit the prefix cache would
    /// continue. `tokens` must be a whole number of pages.
    pub fn set_first_chunk(&mut self, tokens: Option<usize>) -> Result<(), &'static str> {
        if tokens.is_some_and(|t| t == 0 || !t.is_multiple_of(128)) {
            return Err("A first chunk must be a whole number of pages");
        }
        self.first_chunk = tokens;
        Ok(())
    }

    /// Pooled prefill: a prompt chunk of a per-rank step ([`Self::plan_in`]) that does not finish its
    /// prompt ends on a multiple of `tokens` positions (1, the default: wherever the row budget ends),
    /// so that a later step may pool the rest (`crate::cp_plan`: other ranks compute whole indexer
    /// groups only).
    pub fn set_prompt_multiple(&mut self, tokens: usize) -> Result<(), &'static str> {
        if tokens == 0 {
            return Err("A prompt chunk's multiple is at least one position");
        }
        self.prompt_multiple = tokens;
        Ok(())
    }

    /// Queue a request that ends only after `count` tokens.
    pub fn submit(&mut self, key: u64, prompt: Vec<u32>, count: u32) {
        self.submit_with(key, prompt, count, Stops::none());
    }

    /// Queue a request that ends after `count` tokens or at its first stop token.
    pub fn submit_with(&mut self, key: u64, prompt: Vec<u32>, count: u32, stops: Stops) {
        self.submit_sampled(key, prompt, count, stops, None);
    }

    /// [`Self::submit_with`] for a request that samples (`None`: greedy).
    pub fn submit_sampled(&mut self, key: u64, prompt: Vec<u32>, count: u32, stops: Stops, sampling: Option<RequestSampling>) {
        let reservation = self.reservation_for(prompt.len(), count);
        self.pending.push_back(Pending { key, prompt, count, reservation, stops, sampling });
    }

    /// Hold an active request out of the plans (`true`) or release it: a constrained request
    /// waits for its next position's grammar mask. False when the key is not active.
    pub fn set_held(&mut self, key: u64, held: bool) -> bool {
        match self.active.iter_mut().find(|a| a.key == key) {
            Some(a) => {
                a.held = held;
                true
            }
            None => false,
        }
    }

    /// The drafts an active request's next verify step checks (empty without drafts), or
    /// `None` when it is finished or not active.
    pub fn next_drafts(&self, key: u64) -> Option<&[u32]> {
        self.active.iter().find(|a| a.key == key && !a.finished()).map(|a| a.drafts.as_slice())
    }

    /// An active request's stop ids and `min_new_tokens`, and the tokens it output so far.
    pub fn output_of(&self, key: u64) -> Option<(&Stops, &[u32])> {
        self.active.iter().find(|a| a.key == key).map(|a| (&a.stops, &a.emitted[..(a.produced as usize).min(a.emitted.len())]))
    }

    /// The sampling parameters of an active request (`None`: greedy or unknown).
    pub fn sampling_of(&self, key: u64) -> Option<RequestSampling> {
        self.active.iter().find(|a| a.key == key).and_then(|a| a.sampling)
    }

    pub fn cancel(&mut self, key: u64) -> Cancelled {
        if let Some(i) = self.pending.iter().position(|p| p.key == key) {
            self.pending.remove(i);
            return Cancelled::Retired;
        }
        match self.active.iter_mut().find(|a| a.key == key) {
            Some(a) if !a.finished() => {
                a.cancelled = true;
                Cancelled::Deferred
            }
            Some(_) | None => Cancelled::Unknown,
        }
    }

    /// Prefix cache: an admitted request whose first `tokens` prompt tokens are a cache
    /// hit resumes its prefill there (a page multiple, below the prompt length). Borrowed
    /// pages are backed by the prefix-cache tree rather than newly allocated from the pool,
    /// so they are deducted from the scheduler's own-token reservation.
    pub fn set_cached_prefix(&mut self, key: u64, tokens: usize) -> Result<(), &'static str> {
        let a = self.active.iter_mut().find(|a| a.key == key).ok_or("Cached prefix for an unknown request")?;
        if a.prefix != 0 || !tokens.is_multiple_of(128) || tokens >= a.prompt.len() {
            return Err("A cached prefix must be whole pages below the prompt of a new request");
        }
        let borrowed = (tokens as u64).min(a.reservation);
        a.reservation -= borrowed;
        self.reserved -= borrowed;
        a.prefix = tokens;
        Ok(())
    }

    /// The prompt of a request that is pending or active.
    pub fn prompt(&self, key: u64) -> Option<&[u32]> {
        self.active
            .iter()
            .find(|a| a.key == key)
            .map(|a| a.prompt.as_slice())
            .or_else(|| self.pending.iter().find(|p| p.key == key).map(|p| p.prompt.as_slice()))
    }

    /// [`Self::retire_finished`] with, for each retired request, the tokens whose KV it
    /// wrote (`(prompt ++ emitted)[..prefix]`) and its prompt length, for the prefix cache.
    pub fn retire_finished_with_tokens(&mut self) -> Vec<(u64, Vec<u32>, usize)> {
        let mut retired = Vec::new();
        let mut kept = Vec::with_capacity(self.active.len());
        for a in self.active.drain(..) {
            if a.finished() {
                self.reserved -= a.reservation;
                let mut tokens = a.prompt;
                let prompt_len = tokens.len();
                tokens.extend_from_slice(&a.emitted);
                tokens.truncate(a.prefix);
                retired.push((a.key, tokens, prompt_len));
            } else {
                kept.push(a);
            }
        }
        self.active = kept;
        retired
    }

    /// Step boundary, first: requests that finished or were cancelled leave, in
    /// admission order. The caller retires them from the worker ledger.
    pub fn retire_finished(&mut self) -> Vec<u64> {
        let mut retired = Vec::new();
        let mut kept = Vec::with_capacity(self.active.len());
        for a in self.active.drain(..) {
            if a.finished() {
                self.reserved -= a.reservation;
                retired.push(a.key);
            } else {
                kept.push(a);
            }
        }
        self.active = kept;
        retired
    }

    /// Step boundary, second: admit pending requests first-come first-served, skipping
    /// any that do not fit, while the rank has room. The caller admits them into the
    /// worker ledger in the returned order.
    pub fn admit(&mut self) -> Vec<u64> {
        let mut admitted = Vec::new();
        self.last_admitted.clear();
        let mut i = 0;
        while i < self.pending.len() && self.active.len() < self.limits.active_per_rank {
            let fits = self.prefix_cache
                || self.reserved + self.pending[i].reservation <= self.limits.resident_tokens;
            if !fits {
                i += 1;
                continue;
            }
            let p = self.pending.remove(i).expect("indexed pending request");
            self.reserved += p.reservation;
            self.active.push(Active {
                key: p.key,
                order: self.next_order,
                prompt: p.prompt,
                count: p.count,
                reservation: p.reservation,
                prefix: 0,
                produced: 0,
                stops: p.stops,
                sampling: p.sampling,
                stopped: None,
                emitted: Vec::new(),
                last_token: None,
                drafts: Vec::new(),
                sources: Sources::default(),
                hit: 0.0,
                miss: 0.0,
                cancelled: false,
                held: false,
            });
            self.next_order += 1;
            self.last_admitted.push((p.key, i));
            admitted.push(p.key);
        }
        admitted
    }

    /// Undo the end of the last [`Self::admit`]: `keys`, the last ones it returned and in that
    /// order, go back to the queue at the positions they had, as if never taken (the worker
    /// could not place the first of them, SGLang's `NO_TOKEN`: the request and every later one
    /// wait for the next step boundary). Call before anything else changes the queue or the
    /// active requests.
    pub fn unadmit(&mut self, keys: &[u64]) -> Result<(), &'static str> {
        let n = keys.len();
        let tail_ok = n <= self.last_admitted.len()
            && n <= self.active.len()
            && self.last_admitted[self.last_admitted.len() - n..].iter().map(|x| x.0).eq(keys.iter().copied())
            && self.active[self.active.len() - n..].iter().map(|a| a.key).eq(keys.iter().copied());
        if !tail_ok {
            return Err("Only the last requests of the last admission can go back to the queue");
        }
        if self.active[self.active.len() - n..].iter().any(|a| a.prefix != 0 || a.produced != 0 || a.held || a.cancelled) {
            return Err("A request that went back to the queue has already changed");
        }
        for _ in 0..n {
            let (key, at) = self.last_admitted.pop().expect("checked tail");
            let a = self.active.pop().expect("checked tail");
            debug_assert_eq!(a.key, key);
            self.reserved -= a.reservation;
            self.next_order -= 1;
            let p = Pending {
                key: a.key,
                prompt: a.prompt,
                count: a.count,
                reservation: a.reservation,
                stops: a.stops,
                sampling: a.sampling,
            };
            self.pending.insert(at.min(self.pending.len()), p);
        }
        Ok(())
    }

    /// What this rank could run; every rank's value is exchanged before planning.
    pub fn readiness(&self) -> Readiness {
        let mut r = Readiness::default();
        for a in self.active.iter().filter(|a| a.ready()) {
            if a.decoding() {
                r.decode = true;
            } else {
                r.extend = true;
            }
        }
        r
    }

    /// The step phase from the union of all ranks' readiness, alternating under
    /// contention starting with decode. Every rank calls this once per step boundary
    /// with the same union, so every rank keeps the same alternation state. `None`
    /// means no rank has work and no step runs.
    pub fn decide(&mut self, all: Readiness) -> Option<Phase> {
        if self.policy == Policy::PrefillFirst {
            return match (all.decode, all.extend) {
                (true, true) if self.decode_after.is_some_and(|n| self.starved >= n) => {
                    self.starved = 0;
                    Some(Phase::Decode)
                }
                (true, true) => {
                    self.starved += 1;
                    Some(Phase::Extend)
                }
                (false, true) => {
                    self.starved = 0;
                    Some(Phase::Extend)
                }
                (true, false) => {
                    self.starved = 0;
                    Some(Phase::Decode)
                }
                (false, false) => None,
            };
        }
        match (all.decode, all.extend) {
            (true, true) => {
                let phase = self.contended;
                self.contended = match phase {
                    Phase::Decode => Phase::Extend,
                    Phase::Extend => Phase::Decode,
                };
                Some(phase)
            }
            (true, false) => Some(Phase::Decode),
            (false, true) => Some(Phase::Extend),
            (false, false) => None,
        }
    }

    /// [`Self::decide`] with SGLang's prefill delay (`PrefillDelayer`'s mixed case):
    /// while decode work waits, no rank is mid-prompt and only some ranks have new prompts,
    /// the step decodes, at most `prefill_delay - 1` times in a row. A mid-prompt rank
    /// prefills regardless, as in SGLang; unlike SGLang, the ranks with new prompts join
    /// that step instead of idling through it. Every rank calls this with the same inputs.
    pub fn decide_with(&mut self, all: Readiness, census: Census) -> Option<Phase> {
        let mixed = census.extend_ranks > 0 && census.extend_ranks < census.ranks;
        if let Some(passes) = self.prefill_delay {
            if all.decode && all.extend && mixed && !census.partial && self.delayed + 1 < passes {
                self.delayed += 1;
                self.starved = 0;
                return Some(Phase::Decode);
            }
        }
        self.delayed = 0;
        self.decide(all)
    }

    /// The most rows this rank plans in a step without prompts of its own: its decodes, at most
    /// [`MAX_SEQUENCES_PER_STEP`] requests of `1 + drafts` rows each.
    pub fn decode_rows(&self) -> usize {
        self.row_config().decode_rows()
    }

    /// This scheduler's [`RowConfig`] (its MTP drafts as `mtp_drafts`).
    pub fn row_config(&self) -> RowConfig {
        RowConfig { chunk_rows: self.limits.chunk_rows, active_per_rank: self.limits.active_per_rank, mtp_drafts: self.drafts }
    }

    /// [`Self::plan`] for a step of every rank, with the step's `census` (the same on every
    /// rank): an extend step plans at most [`extend_rows_within`] the machine step rows
    /// ([`Self::set_step_rows`]), so the rows of all ranks stay within them and no rank's MoE round
    /// outgrows its workspace (or, above [`MACHINE_STEP_ROWS`], the reserved overflow block). The
    /// service plans every step with this.
    pub fn plan_in(&mut self, phase: Phase, census: Census) -> Result<Plan, &'static str> {
        let rows = match phase {
            Phase::Extend => {
                if census.extend_ranks == 0 && self.readiness().extend {
                    return Err("A rank with prompts is missing from the step census");
                }
                extend_rows_within(self.limits.chunk_rows, self.decode_rows(), census, self.step_rows)
            }
            Phase::Decode => self.limits.chunk_rows,
        };
        self.plan_rows(phase, rows, None)
    }

    /// This rank's part of a pooled extend step (context-parallel prefill, `crate::cp_plan`): its
    /// decoding requests as [`Self::plan_in`] takes them in an extend step (the rows [`Self::pool_view`]
    /// published), and of its ready prompts exactly `takes`, each (key, received, own): `received`
    /// rows right after the prompt's prefix that other ranks compute and send, then `own` rows this
    /// rank computes. A prompt advances by both; one whose last row falls to another rank, or a
    /// prompt `takes` does not name, is refused. Prompts not in `takes` wait.
    pub fn plan_pooled(&mut self, takes: &[(u64, usize, usize)]) -> Result<Plan, &'static str> {
        if self.policy != Policy::PrefillFirst {
            return Err("A pooled step needs the prefill-first policy");
        }
        self.plan_rows(Phase::Extend, usize::MAX, Some(takes))
    }

    /// This rank's part of a pooled extend step's descriptors (context-parallel prefill, `crate::cp_plan`):
    /// the rows and the number of its decoding requests that ride the step, taken as [`Self::plan_in`]
    /// takes them in a mixed extend step (none without mixed steps), and its ready prompts with rows left,
    /// in admission order, as (key, prefix, prompt length). Changes nothing.
    pub fn pool_view(&self) -> (usize, usize, Vec<(u64, usize, usize)>) {
        let mut local: Vec<&Active> = self.active.iter().filter(|a| a.ready()).collect();
        local.sort_by_key(|a| a.order);
        let mut decodes: Vec<&Active> = if self.mixed { local.iter().copied().filter(|a| a.decoding()).collect() } else { Vec::new() };
        if decodes.len() > MAX_SEQUENCES_PER_STEP {
            let offset = self.decode_rotation % decodes.len();
            decodes.rotate_left(offset);
            decodes.truncate(MAX_SEQUENCES_PER_STEP);
        }
        let cap = self.verify_cap();
        let rows = decodes
            .iter()
            .map(|a| if self.drafts > 0 { 1 + cap.map_or(a.drafts.len(), |most| a.drafts.len().min(most)) } else { 1 })
            .sum();
        let prompts = local.iter().filter(|a| !a.decoding()).map(|a| (a.key, a.prefix, a.prompt.len())).collect();
        (rows, decodes.len(), prompts)
    }

    /// This rank's part of a step in `phase` (possibly empty: the rank still joins
    /// every collective of the step), within `chunk_rows` alone; see [`Self::plan_in`].
    pub fn plan(&mut self, phase: Phase) -> Result<Plan, &'static str> {
        self.plan_rows(phase, self.limits.chunk_rows, None)
    }

    fn plan_rows(&mut self, phase: Phase, rows: usize, takes: Option<&[(u64, usize, usize)]>) -> Result<Plan, &'static str> {
        if self.awaiting.is_some() {
            return Err("The drafts of the last step are not set");
        }
        let mut local: Vec<usize> = (0..self.active.len()).filter(|&i| self.active[i].ready()).collect();
        local.sort_by_key(|&i| self.active[i].order);
        let mut decodes: Vec<usize> = match phase {
            Phase::Decode => local.iter().copied().filter(|&i| self.active[i].decoding()).collect(),
            Phase::Extend if self.mixed => {
                local.iter().copied().filter(|&i| self.active[i].decoding()).collect()
            }
            Phase::Extend => Vec::new(),
        };
        let mut prefills: Vec<usize> = match phase {
            Phase::Extend => local.iter().copied().filter(|&i| !self.active[i].decoding()).collect(),
            Phase::Decode => Vec::new(),
        };
        if decodes.len() > MAX_SEQUENCES_PER_STEP {
            let offset = self.decode_rotation % decodes.len();
            decodes.rotate_left(offset);
            decodes.truncate(MAX_SEQUENCES_PER_STEP);
            self.decode_rotation = offset + decodes.len();
        }
        let mut plan = Plan {
            epoch: 0,
            phase,
            chunks: Vec::new(),
            outputs: Vec::new(),
            scheduled: Vec::new(),
            lookups: 0,
            drafts: self.step_drafts,
        };
        // Backlog-gated depth: with more queued prompt tokens than the backlog, each decoding
        // request verifies at most the backlog drafts (extend and decode steps alike).
        let cap = self.verify_cap();
        let mut remaining = rows;
        for &i in &decodes {
            let a = &self.active[i];
            let token = a.last_token.ok_or("Decode has no committed sampling result")?;
            let tokens = if self.drafts > 0 {
                // The drafts of the step before: the configured count, or with adaptive depth
                // the count that step produced.
                if a.drafts.is_empty()
                    || a.drafts.len() > self.drafts
                    || (!self.adaptive && a.drafts.len() != self.drafts)
                {
                    return Err("Verify has no drafts");
                }
                plan.lookups += usize::from(self.lookup && a.sources.using_lookup);
                let verified = cap.map_or(a.drafts.len(), |most| a.drafts.len().min(most));
                std::iter::once(token)
                    .chain(a.drafts[..verified].iter().enumerate().map(|(j, &draft)| self.spoil(a.key, a.produced, j, draft)))
                    .collect()
            } else {
                vec![token]
            };
            remaining = remaining.checked_sub(tokens.len()).ok_or("Decode rows exceed the chunk budget")?;
            plan.scheduled.push((a.key, tokens.len(), true, self.drafts > 0));
            plan.chunks.push(Chunk { key: a.key, tokens, phase: Phase::Decode, next: None });
            plan.outputs.push(a.key);
        }
        if !prefills.is_empty() && self.policy == Policy::Compatible {
            let offset = self.rotation % prefills.len();
            prefills.rotate_left(offset);
            self.rotation += 1;
        }
        // The compatible policy admits one prompt chunk per rank per step; PrefillFirst packs
        // prompts in admission order up to the row budget and the DSA sequence limit.
        // A mixed step's decoding requests count against the same sequence limit.
        let packed = match self.policy {
            Policy::Compatible => 1,
            Policy::PrefillFirst => MAX_SEQUENCES_PER_STEP - decodes.len(),
        };
        if let Some(takes) = takes {
            for (n, &(key, received, own)) in takes.iter().enumerate() {
                if takes[..n].iter().any(|t| t.0 == key) {
                    return Err("A pooled step names a prompt twice");
                }
                let &i = prefills
                    .iter()
                    .find(|&&i| self.active[i].key == key)
                    .ok_or("A pooled prompt is not a ready prompt of this rank")?;
                let a = &self.active[i];
                let start = a.prefix + received;
                let end = start + own;
                if end > a.prompt.len() {
                    return Err("A pooled prompt's rows exceed its length");
                }
                let emits = end == a.prompt.len();
                if emits && own == 0 {
                    return Err("A pooled prompt's last row falls to another rank");
                }
                if own > 0 {
                    plan.chunks.push(Chunk {
                        key,
                        tokens: a.prompt[start..end].to_vec(),
                        phase: Phase::Extend,
                        next: (self.drafts > 0 && !emits).then(|| a.prompt[end]),
                    });
                }
                if emits {
                    plan.outputs.push(key);
                }
                plan.scheduled.push((key, received + own, emits, false));
            }
            prefills.clear();
        }
        let mut prompted = false;
        for &i in prefills.iter().take(packed) {
            if remaining == 0 {
                break;
            }
            let a = &self.active[i];
            let mut count = remaining.min(a.prompt.len() - a.prefix);
            if let Some(first) = self.first_chunk {
                if a.prefix < first && first < a.prompt.len() {
                    count = count.min(first - a.prefix);
                }
            }
            let over = (a.prefix + count) % self.prompt_multiple;
            if over > 0 && a.prefix + count < a.prompt.len() {
                // The rows past the multiple stay out of the step: another prompt's chunk of them would
                // end off the multiple too. The step's first prompt chunk always advances.
                if over < count {
                    count -= over;
                } else if prompted {
                    break;
                }
                remaining = count;
            }
            prompted = true;
            let emits = a.prefix + count == a.prompt.len();
            plan.chunks.push(Chunk {
                key: a.key,
                tokens: a.prompt[a.prefix..a.prefix + count].to_vec(),
                phase: Phase::Extend,
                next: (self.drafts > 0 && !emits).then(|| a.prompt[a.prefix + count]),
            });
            if emits {
                plan.outputs.push(a.key);
            }
            plan.scheduled.push((a.key, count, emits, false));
            remaining -= count;
        }
        self.epoch += 1;
        plan.epoch = self.epoch;
        Ok(plan)
    }

    /// Apply a completed step: `tokens[i]` is the prediction for `plan.outputs[i]`.
    /// Returns the tokens to stream, in plan order, skipping cancelled requests.
    pub fn complete(&mut self, plan: &Plan, tokens: &[u32]) -> Result<Vec<Delivery>, &'static str> {
        let emitted: Vec<Vec<u32>> = tokens.iter().map(|&t| vec![t]).collect();
        self.complete_emitted(plan, &emitted, None)
    }

    /// Apply a completed step with MTP: `emitted[i]` holds the tokens
    /// `plan.outputs[i]` emitted (up to one more than its drafts) and `drafts[i]` its next
    /// drafts. A verify advances its prefix by the emitted count; tokens beyond `count`
    /// are not delivered.
    pub fn complete_emitted(
        &mut self,
        plan: &Plan,
        emitted: &[Vec<u32>],
        drafts: Option<&[Vec<u32>]>,
    ) -> Result<Vec<Delivery>, &'static str> {
        if drafts.is_some() != (self.drafts > 0) {
            return Err("Stale or mismatched step completion");
        }
        self.apply_emitted(plan, emitted, drafts.map(StepDrafts::Given).unwrap_or(StepDrafts::None))
    }

    /// The first half of a step completion whose drafts come after its tokens (DFly2: the
    /// draft pass runs once the step's tokens are out): applies `emitted` as
    /// [`Self::complete_emitted`] does and returns the deliveries, while every output request that
    /// continues (not finished, stopped or cancelled) waits for its next drafts
    /// ([`Self::awaiting_drafts`]). [`Self::set_drafts`] gives them; no step is planned before.
    pub fn complete_emitted_first(&mut self, plan: &Plan, emitted: &[Vec<u32>]) -> Result<Vec<Delivery>, &'static str> {
        if self.drafts == 0 {
            return Err("Drafts after the tokens need verify steps");
        }
        self.apply_emitted(plan, emitted, StepDrafts::After)
    }

    /// The output requests of the step [`Self::complete_emitted_first`] applied that wait for
    /// their next drafts, in plan order (empty when none waits).
    pub fn awaiting_drafts(&self) -> Vec<u64> {
        self.awaiting.as_ref().map(|(_, keys)| keys.iter().map(|(key, _)| *key).collect()).unwrap_or_default()
    }

    /// The second half of a step completion begun by [`Self::complete_emitted_first`]:
    /// `drafts[i]` are `plan.outputs[i]`'s next drafts (`plan.drafts` each, as
    /// [`Self::complete_emitted`] takes them). Only the requests that wait for them take them; a
    /// request that finished, stopped, failed or was cancelled takes none.
    pub fn set_drafts(&mut self, plan: &Plan, drafts: &[Vec<u32>]) -> Result<(), &'static str> {
        match &self.awaiting {
            Some((epoch, _)) if *epoch == plan.epoch => {}
            _ => return Err("Drafts for a step that does not wait for them"),
        }
        if drafts.len() != plan.outputs.len() || drafts.iter().any(|d| d.len() != plan.drafts) {
            return Err("Drafts differ from the step's outputs");
        }
        let (_, waiting) = self.awaiting.take().expect("checked above");
        for (key, tokens) in waiting {
            let index = plan.outputs.iter().position(|&k| k == key).ok_or("A waiting request is not an output")?;
            // Cancelled meanwhile: no drafts (it retires at the next step boundary).
            let Some(a) = self.active.iter_mut().find(|a| a.key == key && !a.finished()) else { continue };
            a.drafts = if self.lookup { a.sources.advance(&tokens, &drafts[index]) } else { drafts[index].clone() };
        }
        Ok(())
    }

    fn apply_emitted(&mut self, plan: &Plan, emitted: &[Vec<u32>], drafts: StepDrafts<'_>) -> Result<Vec<Delivery>, &'static str> {
        if plan.epoch != self.epoch
            || self.awaiting.is_some()
            || emitted.len() != plan.outputs.len()
            || matches!(drafts, StepDrafts::Given(d) if d.len() != emitted.len() || d.iter().any(|x| x.len() != plan.drafts))
        {
            return Err("Stale or mismatched step completion");
        }
        let mut waiting = Vec::new();
        let mut next = emitted.iter().zip(0..);
        let mut deliveries = Vec::new();
        // The draft acceptance a request that starts decoding in this step begins with.
        let (hit, miss) = self
            .active
            .iter()
            .filter(|a| a.decoding())
            .fold((0.0f32, 0.0f32), |sum, a| (sum.0 + a.hit, sum.1 + a.miss));
        let start = if hit + miss > 0.0 { hit / (hit + miss) } else { ACCEPT_START };
        for &(key, count, emits, verify) in &plan.scheduled {
            let a = self
                .active
                .iter_mut()
                .find(|a| a.key == key)
                .ok_or("Completed request is not active")?;
            if !emits {
                a.prefix += count;
                continue;
            }
            let (tokens, index) = next.next().ok_or("Missing prediction")?;
            // A verify emits its bonus token and at most the drafts it verified.
            if tokens.is_empty() || tokens.len() > if verify { count } else { 1 } {
                return Err("Emitted token count differs from the plan");
            }
            if verify && count > 1 {
                let accepted = tokens.len() - 1;
                a.hit = ACCEPT_DECAY * a.hit + (1.0 - ACCEPT_DECAY) * accepted as f32;
                a.miss = ACCEPT_DECAY * a.miss + (1.0 - ACCEPT_DECAY) * f32::from(u8::from(accepted + 1 < count));
            } else if !verify {
                // The request starts decoding from the estimate of the rank's requests.
                a.hit = BASE_DRAFTS as f32 * start;
                a.miss = BASE_DRAFTS as f32 * (1.0 - start);
            }
            a.prefix += if verify { tokens.len() } else { count };
            a.emitted.extend_from_slice(tokens);
            for &token in tokens {
                if a.produced == a.count {
                    break;
                }
                if a.stops.ends(a.produced, token) {
                    // The step that produced the stop token ends the request;
                    // the token is reported, not output, and later tokens are dropped.
                    a.stopped = Some(token);
                    if !a.cancelled {
                        deliveries.push(Delivery { key, token, done: true, stop: true });
                    }
                    break;
                }
                a.produced += 1;
                if !a.cancelled {
                    deliveries.push(Delivery { key, token, done: a.produced == a.count, stop: false });
                }
            }
            a.last_token = tokens.last().copied();
            a.drafts = match drafts {
                StepDrafts::Given(drafts) if self.lookup => a.sources.advance(tokens, &drafts[index]),
                StepDrafts::Given(drafts) => drafts[index].clone(),
                StepDrafts::None => Vec::new(),
                StepDrafts::After => {
                    if !a.finished() {
                        waiting.push((key, tokens.clone()));
                    }
                    Vec::new()
                }
            };
        }
        if matches!(drafts, StepDrafts::After) {
            self.awaiting = Some((plan.epoch, waiting));
        }
        Ok(deliveries)
    }
}

/// The drafts of a step completion: none (no drafts), given with the tokens, or set after them
/// ([`RankScheduler::set_drafts`]).
#[derive(Clone, Copy)]
enum StepDrafts<'a> {
    None,
    Given(&'a [Vec<u32>]),
    After,
}

/// A step whose drafts come after its tokens: its epoch, and per output request that continues
/// its key and the tokens it emitted.
type Awaiting = (u64, Vec<(u64, Vec<u32>)>);

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;
