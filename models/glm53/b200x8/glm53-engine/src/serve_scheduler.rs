//! Per-rank scheduler of the Rust capacity service, compatible policy.
//!
//! It reproduces `scripts/glm53/capacity_scheduler.py` (phase-isolated, as the service runs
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
/// many have prefill work, whether any of them is in the middle of a prompt, how many
/// prompt rows wait, how many requests decode, and whether the waiting prompts are long or
/// short.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub ranks: usize,
    pub extend_ranks: usize,
    pub partial: bool,
    /// Prompt rows the ranks could run in an extend step now, each rank's at most its chunk
    /// budget (`RankScheduler::waiting_rows`).
    pub waiting_rows: u64,
    /// Requests the ranks decode (`RankScheduler::decoding_len`).
    pub decoding: u64,
    /// Some rank has a ready prompt longer than the interval's long-prompt length (any ready
    /// prompt, without that length), and some rank has one no longer than it
    /// (`RankScheduler::extend_lengths`).
    pub long_extend: bool,
    pub short_extend: bool,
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
            || self.resident_tokens > u64::from(crate::serving_batch::MAX_RESIDENT_TOKENS)
        {
            return Err("active_per_rank, chunk_rows or resident_tokens is out of range");
        }
        Ok(())
    }
}

/// The most positions one request may reserve on a rank with a pool of `resident_tokens`: the pool,
/// and the model's context where the pool holds more.
pub fn request_limit(resident_tokens: u64) -> u64 {
    resident_tokens.min(MODEL_CONTEXT)
}

/// Positions a request reserves past `prompt + count` with `drafts` MTP drafts and
/// `unverified` debug-only further drafts: `2 * drafts - 2 + unverified` (see
/// [`RankScheduler::reservation_for`]). Every worker reports it in its ready event and the
/// front end admits with it, so a request the worker would refuse never reaches it.
pub fn reservation_extra(drafts: usize, unverified: u32) -> u32 {
    ((2 * drafts).saturating_sub(2) as u32).saturating_add(unverified)
}

/// SGLang's `--shortest-prefill-aging-factor` (`[scheduler] shortest_prefill_aging_factor`):
/// under shortest prefill first, each prompt token the rank prefills while a request waits
/// lowers that request's rank by this many tokens. A request is then passed over by shorter
/// ones for at most about its uncached tokens divided by the factor, in tokens the rank
/// prefills; without aging, a steady supply of shorter prompts holds it back for good.
/// Finite and positive, so it compares as a number. A grace
/// ([`RankScheduler::set_shortest_prefill_aging_grace`]) starts the aging only after the rank
/// has prefilled that many tokens since the request arrived.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AgingFactor(f64);

impl Eq for AgingFactor {}

impl AgingFactor {
    /// `None` for 0 (no aging, SGLang's default); an error for a negative or non-finite factor.
    pub fn new(factor: f64) -> Result<Option<Self>, &'static str> {
        if !factor.is_finite() || factor < 0.0 {
            return Err("shortest_prefill_aging_factor must be a finite number of at least 0");
        }
        Ok((factor > 0.0).then_some(Self(factor)))
    }

    pub fn get(self) -> f64 {
        self.0
    }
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
    /// Submission order, the tie-break of [`RankScheduler::order_pending`].
    arrival: u64,
    prompt: Vec<u32>,
    /// Prompt tokens left to compute when [`RankScheduler::order_pending`] last looked it up;
    /// the whole prompt before that.
    work: usize,
    looked_up: bool,
    /// [`RankScheduler::prefilled`] when the request arrived: the aging of
    /// [`RankScheduler::order_pending`] counts the prompt tokens prefilled since.
    prefilled_at_arrival: u64,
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
    /// [`Self::order_pending`]'s pass over the queue: the requests still to look up (the next
    /// one last), the prompt tokens one call looks up, and those the calls so far have left.
    lookups: Vec<u64>,
    lookup_share: usize,
    lookup_credit: i64,
    active: Vec<Active>,
    reserved: u64,
    next_order: u64,
    next_arrival: u64,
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
    /// With `PrefillFirst`: SGLang's `prefill_decode_interval`. After every extend step the next
    /// this many steps decode while any rank has decode work, so a prefill runs at most once per
    /// that many decode steps; `None` keeps strict prefill priority.
    prefill_decode_interval: Option<u32>,
    /// With `prefill_decode_interval`: an extend step that the waiting prompts fill to at least
    /// this percent of all ranks' chunk budgets does not wait for the interval. `None` applies
    /// the interval to every extend step, as SGLang's does.
    ///
    /// The rule is that of the queue trigger of SGLang's `PrefillDelayer`
    /// (`prefill_delayer_queue_min_ratio`): prefill waits until enough work has queued, and no
    /// longer than a bound, here the interval's steps (there `max_delay_passes`). Two things
    /// differ. SGLang counts requests against min(running requests * ratio, the largest recent
    /// prefill batch); this counts prompt rows against the rows the step can take, because a
    /// step's fill is what decides whether waiting pays (an extend step costs almost the same
    /// however few rows it has) and, with the prefix cache, requests bring anything from a few
    /// rows to more than a whole step. And SGLang evaluates its trigger only when every rank
    /// has prompts waiting; the sum over the ranks covers the uneven case as well.
    interval_fill: Option<u32>,
    /// With `prefill_decode_interval`: only prompts longer than this many tokens (the whole
    /// prompt, its cached prefix included) wait for the interval, and only an extend step that
    /// runs them starts it; shorter prompts prefill at once. `None`: every prompt waits, as in
    /// SGLang. A load of long conversations brings mostly long prompts with a small uncached
    /// part, whose extend steps cost almost the same however few rows they hold; a load of
    /// short prompts (the official C256 method's 8,192 tokens) then never waits.
    interval_long_prompt: Option<usize>,
    /// With `prefill_decode_interval`: the interval holds prefill only while the ranks decode
    /// at least this many requests per rank on average, so a long prompt that arrives while
    /// few requests decode is not held for them. SGLang's `prefill_decode_interval_min_bs`
    /// counts a rank's own running batch; the average keeps the decision the same on every
    /// rank. `None`: it holds while any rank decodes.
    interval_min_decode: Option<u32>,
    /// Set by `decide_with` for an extend step that the interval holds the long prompts out of.
    hold_long: bool,
    /// Decode steps still owed after the last extend step.
    deferred: u32,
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
    /// Debug-only: the share of drafts, in thousandths, that reach verification unchanged
    /// (`set_draft_accept`).
    draft_accept: Option<u16>,
    /// Debug-only: a request's first prompt chunk ends at this position (`set_first_chunk`).
    first_chunk: Option<usize>,
    /// With `PrefillFirst`: aligned prompt phases (`set_aligned_prefill`). On every other extend
    /// step the prompts not yet started go first, so the ranks start their prompts in the same
    /// steps and the cheap rows (the first positions of a prompt, whose attention reaches fewer
    /// keys) fall on the same steps on every rank.
    aligned: bool,
    /// Extend steps planned so far: the same count on every rank, as the step phase is collective.
    extend_steps: u64,
    /// Admit a request only when the next extend step has rows for it (`set_admit_to_prefill`).
    admit_to_prefill: bool,
    /// Prompt tokens this rank's extend steps have prefilled so far (SGLang's processed prefill
    /// tokens, the clock of [`AgingFactor`]).
    prefilled: u64,
    /// Aging of the shortest-prefill-first order (`set_shortest_prefill_aging`).
    aging: Option<AgingFactor>,
    /// Prompt tokens the rank prefills after a request arrives before its aging starts
    /// (`set_shortest_prefill_aging_grace`).
    aging_grace: u64,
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
            return Err("mtp_drafts is more than the engine verifies");
        }
        Ok(Self {
            limits,
            pending: VecDeque::new(),
            lookups: Vec::new(),
            lookup_share: 0,
            lookup_credit: 0,
            active: Vec::new(),
            reserved: 0,
            next_order: 0,
            next_arrival: 0,
            rotation: 0,
            decode_rotation: 0,
            contended: Phase::Decode,
            epoch: 0,
            drafts,
            policy,
            decode_after: None,
            starved: 0,
            prefill_decode_interval: None,
            interval_fill: None,
            interval_long_prompt: None,
            interval_min_decode: None,
            hold_long: false,
            deferred: 0,
            prefill_delay: None,
            delayed: 0,
            mixed: false,
            lookup: false,
            adaptive: false,
            deep: false,
            step_drafts: drafts,
            unverified: 0,
            draft_accept: None,
            first_chunk: None,
            aligned: false,
            extend_steps: 0,
            admit_to_prefill: false,
            prefilled: 0,
            aging: None,
            aging_grace: 0,
        })
    }

    /// Choose each request's drafts between the MTP layer's and its history's (see `Sources`).
    pub fn set_lookup_drafts(&mut self, lookup: bool) -> Result<(), &'static str> {
        if lookup && self.drafts == 0 {
            return Err("lookup_drafts = true needs mtp_drafts of 1 or more");
        }
        self.lookup = lookup;
        Ok(())
    }

    /// Delay prefill while only some ranks have new prompts (see `prefill_delay`).
    pub fn set_prefill_delay(&mut self, passes: Option<u32>) -> Result<(), &'static str> {
        if passes.is_some() && self.policy != Policy::PrefillFirst {
            return Err("prefill_delay needs policy = \"prefill_first\"");
        }
        if passes == Some(0) {
            return Err("prefill_delay must be at least 1; leave the key out for no delay");
        }
        self.prefill_delay = passes;
        Ok(())
    }

    /// Aligned prompt phases (see `aligned`): on even extend steps this rank's prompts that have
    /// not started yet are chunked before its partly prefilled ones. Row counts are unchanged; only
    /// which prompt rows a step takes changes. `PrefillFirst` only.
    pub fn set_aligned_prefill(&mut self, aligned: bool) -> Result<(), &'static str> {
        if aligned && self.policy != Policy::PrefillFirst {
            return Err("aligned_prefill needs policy = \"prefill_first\"");
        }
        self.aligned = aligned;
        Ok(())
    }

    /// Admission as in SGLang, whose prefill adder takes a request out of the waiting queue only
    /// for the pass that prefills it: a request is admitted while the prompts admitted before it
    /// leave rows in the next extend step, and the first one whose reservation does not fit stops
    /// admission instead of being passed over. An admitted request holds the KV of its whole
    /// prompt; without this, requests that only wait for their prefill fill the rank's KV while
    /// shorter work stays queued, and a long prompt is overtaken for as long as shorter ones fit.
    pub fn set_admit_to_prefill(&mut self, on: bool) {
        self.admit_to_prefill = on;
    }

    /// Age the order of [`Self::order_pending`] by the prompt tokens prefilled while a request
    /// waits (see [`AgingFactor`]); `None` orders by the uncached prompt alone.
    pub fn set_shortest_prefill_aging(&mut self, aging: Option<AgingFactor>) {
        self.aging = aging;
    }

    /// With aging: the prompt tokens this rank prefills after a request arrives before its
    /// aging starts (`[scheduler] shortest_prefill_aging_grace_tokens`, 0 by default: at once,
    /// as SGLang). Within the grace the order is shortest prefill first's own, so only a request
    /// that has waited longer than that moves ahead of shorter ones.
    pub fn set_shortest_prefill_aging_grace(&mut self, tokens: u64) {
        self.aging_grace = tokens;
    }

    /// Mixed steps: decoding requests ride extend steps (`PrefillFirst` only).
    pub fn set_mixed(&mut self, mixed: bool) -> Result<(), &'static str> {
        if mixed && self.policy != Policy::PrefillFirst {
            return Err("mixed_steps needs policy = \"prefill_first\"");
        }
        self.mixed = mixed;
        Ok(())
    }

    /// Whether this rank holds a prompt that is partly prefilled.
    pub fn partial(&self) -> bool {
        self.active.iter().any(|a| a.ready() && a.prefix > 0 && !a.decoding())
    }

    /// Whether a pure verify step of this rank's decoding requests has more rows than a
    /// decode-mode step takes (`MAX_DECODE_ROWS`; a wide verify).
    pub fn wide_decode(&self) -> bool {
        let rows: usize = self
            .active
            .iter()
            .filter(|a| a.ready() && a.decoding())
            .take(MAX_SEQUENCES_PER_STEP)
            .map(|a| 1 + a.drafts.len())
            .sum();
        rows > crate::serving_batch::MAX_DECODE_ROWS
    }

    /// Decode steps after every extend step under `PrefillFirst` (see `prefill_decode_interval`).
    pub fn set_prefill_decode_interval(&mut self, steps: Option<u32>) -> Result<(), &'static str> {
        if steps.is_some() && self.policy != Policy::PrefillFirst {
            return Err("prefill_decode_interval needs policy = \"prefill_first\"");
        }
        if steps == Some(0) {
            return Err("prefill_decode_interval must be at least 1");
        }
        self.prefill_decode_interval = steps;
        self.deferred = 0;
        Ok(())
    }

    /// The fill, in percent of all ranks' chunk budgets, from which an extend step does not wait
    /// for the prefill-decode interval (see `interval_fill`).
    pub fn set_interval_fill(&mut self, percent: Option<u32>) -> Result<(), &'static str> {
        if percent.is_some_and(|p| !(1..=100).contains(&p)) {
            return Err("prefill_interval_fill must be 1 to 100");
        }
        if percent.is_some() && self.prefill_decode_interval.is_none() {
            return Err("prefill_interval_fill needs prefill_decode_interval");
        }
        self.interval_fill = percent;
        Ok(())
    }

    /// The prompt length above which a prompt waits for the prefill-decode interval (see
    /// `interval_long_prompt`).
    pub fn set_interval_long_prompt(&mut self, tokens: Option<usize>) -> Result<(), &'static str> {
        if tokens == Some(0) {
            return Err("prefill_interval_long_prompt must be at least 1");
        }
        if tokens.is_some() && self.prefill_decode_interval.is_none() {
            return Err("prefill_interval_long_prompt needs prefill_decode_interval");
        }
        self.interval_long_prompt = tokens;
        Ok(())
    }

    /// The decoding requests per rank below which the prefill-decode interval holds nothing
    /// (see `interval_min_decode`).
    pub fn set_interval_min_decode(&mut self, per_rank: Option<u32>) -> Result<(), &'static str> {
        if per_rank == Some(0) {
            return Err("prefill_interval_min_decode must be at least 1");
        }
        if per_rank.is_some() && self.prefill_decode_interval.is_none() {
            return Err("prefill_interval_min_decode needs prefill_decode_interval");
        }
        self.interval_min_decode = per_rank;
        Ok(())
    }

    /// Requests of this rank that the next decode step runs.
    pub fn decoding_len(&self) -> u32 {
        self.active.iter().filter(|a| a.ready() && a.decoding()).count() as u32
    }

    /// Whether this rank has a ready prompt no longer than the interval's long-prompt length,
    /// and whether it has a longer one (without that length every prompt is long).
    pub fn extend_lengths(&self) -> (bool, bool) {
        let mut lengths = (false, false);
        for a in self.active.iter().filter(|a| a.ready() && !a.decoding()) {
            if self.long(a.prompt.len()) {
                lengths.1 = true;
            } else {
                lengths.0 = true;
            }
        }
        lengths
    }

    fn long(&self, prompt: usize) -> bool {
        self.interval_long_prompt.is_none_or(|tokens| prompt > tokens)
    }

    /// Prompt rows this rank could run in an extend step now, at most its chunk budget.
    pub fn waiting_rows(&self) -> u32 {
        let rows: usize =
            self.active.iter().filter(|a| a.ready() && !a.decoding()).map(|a| a.prompt.len() - a.prefix).sum();
        rows.min(self.limits.chunk_rows) as u32
    }

    /// Bound decode starvation under `PrefillFirst` (see `decode_after`).
    pub fn set_decode_after(&mut self, steps: Option<u32>) -> Result<(), &'static str> {
        if steps == Some(0) {
            return Err("decode_after must be at least 1");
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
    /// Prompt tokens this rank still has to prefill: the rest of its admitted requests'
    /// prompts past their cached or computed prefix, and its queued requests' uncached part as
    /// the last prefix lookup found it (the whole prompt before one). A router sends a request
    /// with no cached prefix to the rank with the least of it.
    pub fn prefill_backlog(&self) -> u64 {
        let admitted: usize =
            self.active.iter().filter(|a| a.ready() && !a.decoding()).map(|a| a.prompt.len() - a.prefix).sum();
        let queued: usize = self.pending.iter().map(|p| p.work).sum();
        (admitted + queued) as u64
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
    pub fn reservation_for(&self, prompt_tokens: usize, count: u32) -> u64 {
        reservation(prompt_tokens, count.saturating_add(reservation_extra(self.drafts, self.unverified)))
    }

    /// Adaptive depth: steps verify `BASE_DRAFTS` drafts unless the machine's
    /// requests accept nearly every draft, then the configured maximum.
    pub fn set_adaptive_drafts(&mut self, adaptive: bool) -> Result<(), &'static str> {
        if adaptive && self.drafts <= BASE_DRAFTS {
            return Err("adaptive_drafts needs mtp_drafts above 3");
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

    /// Debug-only measurement (`GLM53_DEBUG_DRAFT_ACCEPT`): every draft reaches verification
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

    /// Debug-only: reserve the positions of `count` more draft rows per request, which the
    /// worker runs without verifying them (`GLM53_DEBUG_EXTRA_DRAFTS`).
    pub fn set_unverified_drafts(&mut self, count: u32) {
        self.unverified = count;
    }

    /// Debug-only measurement (`GLM53_DEBUG_FIRST_CHUNK`): every prompt longer than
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
        let work = prompt.len();
        self.pending.push_back(Pending {
            key,
            arrival: self.next_arrival,
            prompt,
            work,
            looked_up: false,
            prefilled_at_arrival: self.prefilled,
            count,
            reservation,
            stops,
            sampling,
        });
        self.next_arrival += 1;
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
    /// hit resumes its prefill there (a page multiple, below the prompt length).
    pub fn set_cached_prefix(&mut self, key: u64, tokens: usize) -> Result<(), &'static str> {
        let a = self.active.iter_mut().find(|a| a.key == key).ok_or("Cached prefix for an unknown request")?;
        if a.prefix != 0 || !tokens.is_multiple_of(128) || tokens >= a.prompt.len() {
            return Err("A cached prefix must be whole pages below the prompt of a new request");
        }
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
        match self.admit_placed(|_, _| Ok::<bool, std::convert::Infallible>(true)) {
            Ok(admitted) => admitted,
            Err(never) => match never {},
        }
    }

    /// Shortest prefill first, as SGLang's schedule policy of that name: order the pending
    /// requests by the prompt tokens they still have to compute, `prompt - cached(key, prompt)`
    /// and at least 1, then by arrival.
    ///
    /// A lookup reads the whole prompt, so a call runs it for the requests it has not seen yet
    /// and for a share of the others: `calls` calls take one pass over the queue (0: this call
    /// takes no share). The last of the queue goes first: a lookup that marks the prefix as used
    /// then leaves the head's the most recent, so a cache eviction takes the prefixes of the
    /// queue's tail before the head's.
    ///
    /// With aging ([`Self::set_shortest_prefill_aging`]) the order key is SGLang's
    /// `work - factor * waited` instead, `waited` being the prompt tokens this rank prefilled
    /// since the request arrived (SGLang's `_prefill_rank`) less the grace
    /// ([`Self::set_shortest_prefill_aging_grace`]), then arrival; the queue is ordered on every
    /// call, as that key changes with every extend step.
    pub fn order_pending<E>(&mut self, calls: usize, mut cached: impl FnMut(u64, &[u32]) -> Result<usize, E>) -> Result<(), E> {
        let mut look_up = |p: &mut Pending| -> Result<(), E> {
            p.work = p.prompt.len().saturating_sub(cached(p.key, &p.prompt)?).max(1);
            p.looked_up = true;
            Ok(())
        };
        let mut changed = false;
        if calls > 0 {
            if self.lookups.is_empty() {
                self.lookups = self.pending.iter().map(|p| p.key).collect();
                self.lookup_share = self.pending.iter().map(|p| p.prompt.len()).sum::<usize>().div_ceil(calls);
                self.lookup_credit = self.lookup_credit.min(0);
            }
            self.lookup_credit += self.lookup_share as i64;
            while self.lookup_credit > 0 {
                let Some(key) = self.lookups.pop() else { break };
                // Admitted or cancelled since the pass began.
                let Some(p) = self.pending.iter_mut().find(|p| p.key == key) else { continue };
                look_up(p)?;
                self.lookup_credit -= p.prompt.len() as i64;
                changed = true;
            }
        }
        for p in self.pending.iter_mut().rev().filter(|p| !p.looked_up) {
            look_up(p)?;
            changed = true;
        }
        if let Some(aging) = self.aging {
            let (prefilled, grace) = (self.prefilled, self.aging_grace);
            let rank = |p: &Pending| {
                let waited = prefilled.saturating_sub(p.prefilled_at_arrival).saturating_sub(grace);
                p.work as f64 - aging.get() * waited as f64
            };
            self.pending.make_contiguous().sort_by(|a, b| rank(a).total_cmp(&rank(b)).then(a.arrival.cmp(&b.arrival)));
        } else if changed {
            self.pending.make_contiguous().sort_by_key(|p| (p.work, p.arrival));
        }
        Ok(())
    }

    /// [`Self::admit`] with a placement step: `place(key, prompt)` runs, in admission
    /// order, for each request that fits the reservation budget, and the request is admitted
    /// only on `Ok(true)`. On `Ok(false)` the worker has no room for it yet (pages the prefix
    /// cache holds locked, such as those of a host write-through still in flight, are
    /// neither free nor evictable): it and every later request stay pending, in order, for
    /// a later step boundary, as upstream's prefill adder stops on NO_TOKEN and leaves the
    /// rest of the waiting queue. An error stops admission and is returned as is. See
    /// [`Self::set_admit_to_prefill`] for the admission that also stops there for a reservation.
    pub fn admit_placed<E>(
        &mut self,
        mut place: impl FnMut(u64, &[u32]) -> Result<bool, E>,
    ) -> Result<Vec<u64>, E> {
        let mut admitted = Vec::new();
        let mut i = 0;
        // Prompt tokens the admitted requests still have to compute.
        let mut queued: usize =
            self.active.iter().filter(|a| a.ready() && !a.decoding()).map(|a| a.prompt.len() - a.prefix).sum();
        while i < self.pending.len() && self.active.len() < self.limits.active_per_rank {
            if self.admit_to_prefill && queued >= self.limits.chunk_rows {
                break;
            }
            let fits = self.reserved + self.pending[i].reservation <= self.limits.resident_tokens;
            if !fits {
                if self.admit_to_prefill {
                    break;
                }
                i += 1;
                continue;
            }
            if !place(self.pending[i].key, &self.pending[i].prompt)? {
                break;
            }
            let p = self.pending.remove(i).expect("indexed pending request");
            self.reserved += p.reservation;
            queued += p.work;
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
            admitted.push(p.key);
        }
        Ok(admitted)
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
        self.hold_long = false;
        if self.policy == Policy::PrefillFirst {
            // The interval holds prefill back only while there is decode work to protect;
            // with none, waiting would only idle the machine.
            if all.decode && all.extend && self.deferred > 0 {
                self.deferred -= 1;
                self.starved = 0;
                return Some(Phase::Decode);
            }
            let phase = match (all.decode, all.extend) {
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
            self.deferred = match phase {
                Some(Phase::Extend) => self.prefill_decode_interval.unwrap_or(0),
                _ => self.deferred.saturating_sub(1),
            };
            return phase;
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
        self.hold_long = false;
        let mixed = census.extend_ranks > 0 && census.extend_ranks < census.ranks;
        if let Some(passes) = self.prefill_delay {
            if all.decode && all.extend && mixed && !census.partial && self.delayed + 1 < passes {
                self.delayed += 1;
                self.starved = 0;
                return Some(Phase::Decode);
            }
        }
        self.delayed = 0;
        if let Some(percent) = self.interval_fill {
            let full = (census.ranks * self.limits.chunk_rows) as u64;
            if census.waiting_rows * 100 >= u64::from(percent) * full {
                self.deferred = 0;
            }
        }
        if let Some(per_rank) = self.interval_min_decode {
            if census.decoding < u64::from(per_rank) * census.ranks as u64 {
                self.deferred = 0;
            }
        }
        if self.interval_long_prompt.is_some() && self.policy == Policy::PrefillFirst {
            return self.decide_long(all, census);
        }
        self.decide(all)
    }

    /// `decide` with a long-prompt length (`interval_long_prompt`): the interval holds only the
    /// long prompts, and only an extend step that runs them starts it again.
    fn decide_long(&mut self, all: Readiness, census: Census) -> Option<Phase> {
        if all.decode && census.long_extend && self.deferred > 0 {
            self.deferred -= 1;
            // The short prompts prefill meanwhile, without the long ones (`plan`), as an extend
            // step would beside waiting decode work under `decide`, decode margin included.
            if census.short_extend && !self.decode_after.is_some_and(|n| self.starved >= n) {
                self.starved += 1;
                self.hold_long = true;
                return Some(Phase::Extend);
            }
            self.starved = 0;
            self.hold_long = false;
            return Some(Phase::Decode);
        }
        let owed = self.deferred;
        self.deferred = 0;
        let phase = self.decide(all);
        self.deferred = match phase {
            Some(Phase::Extend) if census.long_extend => self.prefill_decode_interval.unwrap_or(0),
            _ => owed.saturating_sub(1),
        };
        phase
    }

    /// This rank's part of a step in `phase` (possibly empty: the rank still joins
    /// every collective of the step).
    pub fn plan(&mut self, phase: Phase) -> Result<Plan, &'static str> {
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
            // An extend step that the interval holds the long prompts out of runs the short ones.
            Phase::Extend => local
                .iter()
                .copied()
                .filter(|&i| !self.active[i].decoding())
                .filter(|&i| !(self.hold_long && self.long(self.active[i].prompt.len())))
                .collect(),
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
        let mut remaining = self.limits.chunk_rows;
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
                std::iter::once(token)
                    .chain(a.drafts.iter().enumerate().map(|(j, &draft)| self.spoil(a.key, a.produced, j, draft)))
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
        if phase == Phase::Extend {
            if self.aligned && self.extend_steps.is_multiple_of(2) {
                // Stable: admission order within the prompts not started and within the rest.
                prefills.sort_by_key(|&i| self.active[i].prefix > 0);
            }
            self.extend_steps += 1;
        }
        // The compatible policy admits one prompt chunk per rank per step; PrefillFirst packs
        // prompts in admission order up to the row budget and the DSA sequence limit.
        // A mixed step's decoding requests count against the same sequence limit.
        let packed = match self.policy {
            Policy::Compatible => 1,
            Policy::PrefillFirst => MAX_SEQUENCES_PER_STEP - decodes.len(),
        };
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
            self.prefilled += count as u64;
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
        if plan.epoch != self.epoch
            || emitted.len() != plan.outputs.len()
            || drafts.is_some_and(|d| d.len() != emitted.len() || d.iter().any(|x| x.len() != plan.drafts))
            || drafts.is_some() != (self.drafts > 0)
        {
            return Err("Stale or mismatched step completion");
        }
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
            if verify {
                let accepted = tokens.len() - 1;
                a.hit = ACCEPT_DECAY * a.hit + (1.0 - ACCEPT_DECAY) * accepted as f32;
                a.miss = ACCEPT_DECAY * a.miss + (1.0 - ACCEPT_DECAY) * f32::from(u8::from(accepted + 1 < count));
            } else {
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
                Some(drafts) if self.lookup => a.sources.advance(tokens, &drafts[index]),
                Some(drafts) => drafts[index].clone(),
                None => Vec::new(),
            };
        }
        Ok(deliveries)
    }
}

#[cfg(test)]
mod golden;
#[cfg(test)]
mod tests;
