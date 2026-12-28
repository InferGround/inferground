//! The serving worker's scheduler of one rank: SGLang 0.5.23's scheduler of one DP rank, as the harness's
//! [`super::s5::RankSched`], over requests that come and go, and the rank's KV placement.
//!
//! Scheduling is the harness's: prefill first (the chunked request's next piece, then waiting requests in
//! arrival order, each charged its length rounded up to a page, the first that does not fit cut to the
//! budget and kept as the chunked request), else the running batch decodes; a request that sampled a stop
//! id is decoded once more when the next step is a decode (its token dropped), one that reached its cap is
//! not. Added for live requests: a cancelled request leaves at the next plan; a request joins a batch only
//! while the rank runs fewer than `max_running` requests and its full-attention pages can be placed.
//!
//! Placement: a request's pages are single pages of the two pools, kept by logical page (page 0 of a pool
//! is reserved): the full-attention pages of its prompt and output cap when it joins, a sliding-window
//! page when a step first writes it, freed once no later query can see it (a query at position p reads
//! keys p - 128 ..= p by default, p - 127 ..= p with 128 keys, [`ServeSched::with_swa_keys`]). Every kernel
//! reads the pools through the page tables and `seqused_k`, so the placement changes no value.
//!
//! Prefix cache ([`ServeSched::with_prefix_cache`]; off unless asked for): a request that joins reads the
//! pages of its longest cached prefix ([`super::prefix`]) and prefills the rest, starting at that page
//! boundary; only the rest counts against the step's budget. Its prompt is cached when its prefill ends
//! and what it wrote when it finishes, in the namespace of its cache salt. The pages are then the cache's;
//! pages no request reads are evicted, least recently used first, when a placement needs them. The rows of
//! a step differ from a cold prefill's, and a kernel's last bits depend on the rows of its call, so a hit
//! may give other last bits than a miss.
//!
//! Sampling: the greedy sampler (the torch shim, SGLang's all-greedy path) takes every logits row; the rows
//! of requests with a distribution (temperature, top-k other than 1, top-p, min-p) or with logit edits
//! (penalties, `logit_bias`, a `min_new_tokens` stop mask, a grammar mask) are then taken by the row sampler
//! ([`crate::mimo::sampler`]) in their place. A constrained request's next row needs its next mask, which
//! the front end computes from the step's token: the step event lists it in `drafts_of`, and the request
//! leaves the decode batch until the `mask` line for that step arrives (the loop waits up to
//! [`LoopConfig::grammar_wait`] for it before planning).
//!
//! MTP ([`ServeSched::with_mtp`]; off unless asked for): SGLang 0.5.23's multi-layer EAGLE with 3 steps, top-k 1
//! and 4 draft tokens. A decode step is a verify step: each running request feeds its last token and the three
//! draft tokens of its last draft extend ([`ServeSched::verify_reqs`]), the accept kernels take the run of
//! tokens the target agrees with plus its next token, and the request keeps that run up to and including its
//! first stop id and up to its output cap ([`ServeSched::apply_verify`]; the tokens after are dropped, as
//! SGLang's `output_ids_through_stop`, and the stop id counts in the output as without MTP). Every extend and
//! verify step is followed by the draft heads' extend over the same rows ([`ServeSched::set_drafts`]). The
//! draft heads' KV pools are indexed by the sliding-window pages (SGLang's draft pools go through the target
//! allocator's `full_to_swa_index_mapping`), so a request's draft keys are placed, cached and freed with its
//! sliding-window pages. A request's full-attention pages cover its prompt, its output cap and
//! [`MTP_EXTRA_POSITIONS`] more (a verify writes four positions from the last token); a request is refused
//! when its prompt, its output cap and [`MTP_RESERVED_TOKENS`] exceed the positions served (SGLang's context
//! check with `compute_num_reserved_tokens`). The prefix cache keys pages by token pairs (SGLang's bigram keys
//! with EAGLE), since a page's draft keys depend on the token after each position.
//!
//! MTP is lossless: a verify row's logit edits are those of the token it samples with the drafts before it
//! committed ([`ServeSched::accept_reqs`]), so a greedy request commits the tokens it commits without MTP. Its
//! penalties count those drafts (through a scratch copy of the request's penalty slot, which itself only ever
//! records committed tokens), its `min_new_tokens` stop mask counts them, its grammar mask is the matcher's after
//! them (the front end's mask line has a row per verify row, from the drafts listed in `drafts_of`), and its
//! `logit_bias` is the same on every row. SGLang instead edits the four rows alike, with the penalties and the
//! `min_new_tokens` count of the last committed token. A row after drafts that admits no token (a grammar that
//! allows only stop ids before `min_new_tokens`) comes with a `cut`: the verify keeps at most the drafts before
//! it, and the request ends at its next mask where it ends without MTP. The logprobs are the verify's (SGLang's
//! `compute_spec_logprobs`) on the accepted rows.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use super::backend::PAGE;
use super::delayer::{Ask, DelayStats, PrefillDelayer};
use super::prefix::{Flushed, Kept, Lease, RankCache, TierCounts, FLUSH_WAIT};
use super::s4::CHUNK;
use super::mtp::MTP_HEADS;
use super::s5::{Finish, Placement, Plan, Seq, VerifyReq, DRAFT_TOKENS, MAX_PREFILL_TOKENS};
use super::Sampled;
use crate::mimo::sampler::{DraftPenalties, PenaltyStep, RowDecision, RowExtras, RowRequest, RowSampling, MASK_WORDS};
use crate::{Error, Result};

/// Keys a sliding-window query reads by default: itself and the 128 before it (`window_left` 128);
/// [`ServeSched::with_swa_keys`] sets the other accepted value.
pub const SWA_KEYS: usize = 129;
/// MTP: positions past its prompt and output cap that a request's full-attention pages cover. A request
/// whose last token is at position `p` verifies rows `p ..= p + 3`; one that stopped on the last token its cap
/// allows is verified once more when the next step decodes (its tokens dropped), so the last row written is
/// three past the cap.
pub const MTP_EXTRA_POSITIONS: usize = DRAFT_TOKENS - 1;
/// MTP: the tokens SGLang reserves past prompt plus output cap in its context check
/// (`compute_num_reserved_tokens`: `max(topk * num_steps, num_draft_tokens)` = 4).
pub const MTP_RESERVED_TOKENS: usize = DRAFT_TOKENS;
/// MTP: the finished requests whose counts the report lists one by one.
pub const MTP_REQUESTS_LISTED: usize = 4096;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("serve: {}", m.into()))
}

fn ceil_page(n: usize) -> usize {
    n.div_ceil(PAGE) * PAGE
}

/// Single pages `1..pages`, the lowest first.
#[derive(Clone, Debug)]
pub struct PageAlloc {
    pages: usize,
    free: BTreeSet<usize>,
}

impl PageAlloc {
    pub fn new(pages: usize) -> PageAlloc {
        PageAlloc { pages, free: (1..pages.max(1)).collect() }
    }

    pub fn alloc(&mut self) -> Option<usize> {
        self.free.pop_first()
    }

    /// Returns page `p` (0: no page, ignored). A page freed twice could be written by two requests: that
    /// stops the worker.
    pub fn free(&mut self, p: usize) {
        if p != 0 {
            assert!(self.free.insert(p), "page {p} is freed twice");
        }
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// Pages the allocator manages (page 0 aside).
    pub fn capacity(&self) -> usize {
        self.pages.saturating_sub(1)
    }
}

/// The order in which a rank takes its waiting requests (SGLang's `--schedule-policy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QueuePolicy {
    /// First come, first served.
    #[default]
    Fcfs,
    /// `shortest-prefill-first`: the request with the fewest prompt tokens that are in no cache tier first, and
    /// short requests beside the pieces of a chunked prompt ([`ServeSched::with_queue_policy`]).
    ShortestPrefill,
}

impl QueuePolicy {
    pub const NAMES: [&str; 2] = ["fcfs", "shortest-prefill-first"];

    /// The policy SGLang calls `name`.
    pub fn of(name: &str) -> Option<QueuePolicy> {
        match name {
            "fcfs" => Some(QueuePolicy::Fcfs),
            "shortest-prefill-first" => Some(QueuePolicy::ShortestPrefill),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// SGLang's `IN_BATCH_PREFIX_CACHING_*_THRESHOLD`: waiting requests with at most this many cached tokens on the
/// device that share their first this many tokens go one at a time, so that the others hit what it caches.
const SHARED_PREFIX_TOKENS: usize = 32;

/// What the shortest-prefill-first order did on a rank (the worker's report).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OrderStats {
    /// Pieces of a chunked prompt cut to leave room for shorter requests.
    pub cut_pieces: usize,
    /// Requests that prefilled beside a piece of an unfinished chunked prompt.
    pub beside: usize,
    /// Requests put back into the queue: less of their prefix could be used than was matched.
    pub put_back: usize,
}

impl OrderStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"cut_pieces": self.cut_pieces, "beside": self.beside, "put_back": self.put_back})
    }
}

/// A request as the front end submits it.
#[derive(Clone, Debug, PartialEq)]
pub struct NewReq {
    pub key: u64,
    pub ids: Vec<i64>,
    pub max_out: usize,
    /// Ids that end the request (EOS merged in by the front end).
    pub stop: Vec<i64>,
    /// Send each token's logprob and top logprobs.
    pub logprobs: bool,
    /// The row sampler takes the request's rows (a distribution, or greedy with logit edits); `None`: the
    /// greedy sampler does.
    pub sampled: Option<Sampling>,
    /// The prefix-cache namespace it shares pages in (`cache_salt`); `None`: the default one.
    pub salt: Option<String>,
}

/// What a request's cache salt asks of the prefix cache's GPU checks, only with
/// [`ServeSched::with_test_hooks`]: `mimo26f-test/split=L/..` ends a prefill piece at position L, so that a
/// cold prefill runs the rows a hit at L runs, and `mimo26f-test/swa-fault/..` gives a hit a wrong
/// sliding-window page, which the check must notice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TestHooks {
    split: usize,
    swa_fault: bool,
}

impl TestHooks {
    fn of(salt: &str) -> TestHooks {
        let hook = salt.strip_prefix("mimo26f-test/").and_then(|s| s.split('/').next()).unwrap_or("");
        TestHooks {
            split: hook.strip_prefix("split=").and_then(|l| l.parse().ok()).unwrap_or(0),
            swa_fault: hook == "swa-fault",
        }
    }
}

/// What the row sampler needs of a request.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    pub params: RowSampling,
    pub extras: Arc<RowExtras>,
    /// The stop ids are masked while fewer than this many tokens are out (`min_new_tokens`).
    pub min_new: usize,
    /// Constrained decoding: the allowed tokens of the first output row (each later row's mask comes in a
    /// `mask` line after the step that produced the token before it).
    pub grammar: Option<Arc<[u32]>>,
}

impl Sampling {
    /// The request edits its logits (penalties, logit bias, a stop mask, a grammar).
    pub fn edits(&self) -> bool {
        self.extras.penalized() || !self.extras.logit_bias.is_empty() || self.min_new > 0 || self.grammar.is_some()
    }
}

/// One request of the rank.
#[derive(Debug)]
pub struct ServeReq {
    pub new: NewReq,
    /// Prompt tokens prefilled so far.
    pub done: usize,
    /// Output tokens kept so far (a sampled stop id included).
    pub out: Vec<i64>,
    pub finish: Option<Finish>,
    pub cancelled: bool,
    /// Logical page -> full-attention page, for its prompt and output cap (empty: not placed yet).
    pub ga: Vec<usize>,
    /// Logical page → sliding-window page (0: not placed, or freed).
    pub swa: Vec<usize>,
    /// Its first this many logical pages are the prefix cache's: it reads them and does not free them.
    pub cached_pages: usize,
    /// The prompt tokens its placement found on the device (a load-back's are not among them).
    device_hit: usize,
    /// Its hold on those pages, from its placement on.
    lease: Option<Lease>,
    /// The logical page whose sliding-window page it keeps past the window, until its prompt is cached.
    keep: Option<usize>,
    hooks: TestHooks,
    /// A constrained request's mask for its next output row; `None` while it waits for it.
    pub mask: Option<Arc<[u32]>>,
    /// MTP: the masks of its next verify's rows after the drafts (rows 1 to 3), with its mask.
    pub draft_masks: Vec<Arc<[u32]>>,
    /// MTP: the verify row from which no token is admissible (its mask line's `cut`): the verify keeps at
    /// most the tokens before it.
    pub cut: Option<usize>,
    /// Its place in the order of submission.
    arrival: u64,
    /// The pages of its cached prefix while it waits (on the device, further on the host), and the cache version
    /// they were matched at.
    matched: Option<(u64, usize, usize)>,
    /// The step whose `drafts_of` listed the request: it waits for the mask answering that step.
    pub awaiting: Option<usize>,
    /// The row sampler's penalty slot of a penalized request, and the output tokens recorded in it.
    pub penalty_slot: Option<u32>,
    pub recorded: usize,
    /// MTP: the draft tokens its next verify feeds after its last token (from the last draft extend).
    pub drafts: [i64; MTP_HEADS],
    /// MTP: the verify steps whose tokens it kept, and the draft tokens they accepted.
    pub verifies: usize,
    pub correct: usize,
    /// MTP: those verify steps by the accept kernels' run length (1 to 4 tokens).
    pub accept_hist: [usize; DRAFT_TOKENS],
}

impl ServeReq {
    fn n(&self) -> usize {
        self.new.ids.len()
    }

    /// The next prefill piece of at most `take` tokens, ending at the test hook's split if it passes it.
    fn piece(&self, take: usize) -> usize {
        match self.hooks.split {
            l if l > self.done && l < self.done + take => l - self.done,
            _ => take,
        }
    }
}

/// What a step sends for one of its logits rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub key: u64,
    pub token: i64,
    /// The request ended with this token.
    pub done: bool,
    /// The token is a stop id (it ends the request).
    pub stop: bool,
    /// (chosen logprob bits, top (id, logprob bits)) when the request asked for logprobs.
    pub logprob: Option<(u32, Vec<(i64, u32)>)>,
}

/// The scheduler of one rank.
#[derive(Debug)]
pub struct ServeSched {
    pub reqs: Vec<Option<ServeReq>>,
    by_key: HashMap<u64, usize>,
    free_slots: Vec<usize>,
    queue: VecDeque<usize>,
    chunked: Option<usize>,
    running: Vec<usize>,
    ga: PageAlloc,
    swa: PageAlloc,
    cache: Option<RankCache>,
    test_hooks: bool,
    /// Requests placed on a cached prefix since the last [`ServeSched::take_hits`]: (key, tokens).
    hits: Vec<(u64, usize)>,
    /// The prefix-cache lookups of the requests placed so far, as vLLM counts them: each whole prompt once,
    /// and of it the tokens found in the device's pages.
    lookups: Lookups,
    hit_count: usize,
    hit_tokens: usize,
    pub max_running: usize,
    /// The longest prompt plus output cap a request may have (the RoPE tables' rows).
    pub max_positions: usize,
    /// Requests that left the rank since the last [`ServeSched::take_retired`].
    retired: Vec<u64>,
    /// Free penalty slots of the row sampler ([`ServeSched::penalty_slots`] of them).
    penalty_free: Vec<u32>,
    /// Constrained requests that started waiting for a mask since the last [`ServeSched::take_awaiting`].
    awaiting: Vec<u64>,
    /// MTP decoding ([`ServeSched::with_mtp`]).
    mtp: bool,
    /// Keys a sliding-window query reads, itself included ([`ServeSched::with_swa_keys`]).
    swa_keys: usize,
    pub mtp_stats: MtpStats,
    /// With the test hooks: what every finished request output ([`OutputLog`]).
    outputs: Option<Vec<OutputLog>>,
    /// SGLang's `--prefill-decode-interval` ([`ServeSched::with_prefill_interval`]): after a step in which
    /// any rank extended, the plans of this many steps take no prompt piece; 0 never defers.
    prefill_interval: usize,
    /// Plans left to defer (SGLang's `_prefill_decode_interval_remaining`), armed by
    /// [`ServeSched::arm_prefill_interval`] with every rank's step headers, so the same on every rank.
    defer_left: usize,
    /// What the interval deferred on this rank (the worker's report).
    pub defer_stats: DeferStats,
    /// The order of the queue ([`ServeSched::with_queue_policy`]).
    policy: QueuePolicy,
    pub order_stats: OrderStats,
    /// Requests submitted so far.
    arrivals: u64,
    /// SGLang's prefill delayer ([`ServeSched::with_prefill_delayer`]).
    delayer: Option<PrefillDelayer>,
    /// The next plan takes no new prompt (the delayer's verdict); a chunked prompt goes on.
    hold_new: bool,
    /// The rank said it could take a prompt in the last [`ServeSched::prefill_ask`].
    able: bool,
    /// The step [`ServeSched::open`] prepared and no plan was made for yet.
    opened: Option<usize>,
}

/// What the prefill-decode interval deferred on a rank: the plans that held back a prompt piece, the request
/// slots left empty by them (per plan, the fewer of the free slots and the requests waiting), and those of
/// them that idled (the rank had nothing to decode).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeferStats {
    pub plans: usize,
    pub empty_slots: usize,
    pub idle: usize,
}

impl DeferStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"plans": self.plans, "empty_slots": self.empty_slots, "idle": self.idle})
    }
}

/// A finished request's output, for the GPU checks (the HTTP answers carry text, not token ids): its key, its
/// prompt (length, and the first 16 hex digits of the sha256 of its ids as little-endian u32), its output ids
/// and how it ended; with MTP its verify steps, accepted drafts and verify steps by run length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputLog {
    pub key: u64,
    pub prompt_len: usize,
    pub prompt_sha: String,
    pub out: Vec<i64>,
    pub finish: &'static str,
    pub mtp: Option<(usize, usize, [usize; DRAFT_TOKENS])>,
}

/// The test hooks' prompt digest of [`OutputLog`].
pub fn prompt_digest(ids: &[i64]) -> String {
    let mut h = crate::mimo::num::Sha256::new();
    h.update(&ids.iter().flat_map(|&t| (t as u32).to_le_bytes()).collect::<Vec<u8>>());
    h.finish_hex()[..16].to_string()
}

/// What MTP decoding did on a rank (the worker's report).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MtpStats {
    /// Verify request-steps whose tokens were kept, by the accept kernels' run length (1 to 4 tokens: the
    /// accepted drafts and the target's next token).
    pub accept_hist: [u64; DRAFT_TOKENS],
    /// Tokens kept from verify steps (after the stop and cap cuts).
    pub committed: u64,
    /// Finished requests: their output tokens, verify steps and accepted drafts, summed.
    pub finished: u64,
    pub completion_tokens: u64,
    pub verify_ct: u64,
    pub correct_drafts: u64,
    /// The first [`MTP_REQUESTS_LISTED`] finished requests: (key, output tokens, verify steps, accepted drafts).
    pub requests: Vec<(u64, usize, usize, usize)>,
}

impl MtpStats {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"accept_hist": self.accept_hist, "committed": self.committed, "finished": self.finished,
                           "completion_tokens": self.completion_tokens, "verify_ct": self.verify_ct,
                           "correct_drafts": self.correct_drafts, "requests": self.requests})
    }
}

impl ServeSched {
    pub fn new(ga_pages: usize, swa_pages: usize, max_running: usize) -> ServeSched {
        let slots = Self::penalty_slots(max_running) as u32;
        ServeSched {
            reqs: Vec::new(),
            by_key: HashMap::new(),
            free_slots: Vec::new(),
            queue: VecDeque::new(),
            chunked: None,
            running: Vec::new(),
            ga: PageAlloc::new(ga_pages),
            swa: PageAlloc::new(swa_pages),
            cache: None,
            test_hooks: false,
            hits: Vec::new(),
            lookups: Lookups::default(),
            hit_count: 0,
            hit_tokens: 0,
            max_running: max_running.max(1),
            max_positions: usize::MAX,
            retired: Vec::new(),
            penalty_free: (0..slots).rev().collect(),
            awaiting: Vec::new(),
            mtp: false,
            swa_keys: SWA_KEYS,
            mtp_stats: MtpStats::default(),
            outputs: None,
            prefill_interval: 0,
            defer_left: 0,
            defer_stats: DeferStats::default(),
            policy: QueuePolicy::Fcfs,
            order_stats: OrderStats::default(),
            arrivals: 0,
            delayer: None,
            hold_new: false,
            able: false,
            opened: None,
        }
    }

    /// The order in which waiting requests are taken. As SGLang's `shortest-prefill-first`, the shortest prefill
    /// goes first, by the prompt tokens in no cache tier; ties go by arrival. A chunked prompt goes on every
    /// step, its piece cut to leave room for the shorter requests that fit beside it whole. A long prompt has no
    /// bound on its wait: while shorter ones keep coming, they go first. Without the prefix cache the order stays
    /// first come, first served, as in SGLang.
    pub fn with_queue_policy(self, policy: QueuePolicy) -> ServeSched {
        ServeSched { policy, ..self }
    }

    fn shortest_first(&self) -> bool {
        self.policy == QueuePolicy::ShortestPrefill && self.cache.is_some()
    }

    /// The pages of the cached prefix of the waiting request in `slot` (on the device, further on the host). Kept
    /// between plans, as a queue of long prompts takes milliseconds to match: a longer match comes only from a
    /// prompt cached meanwhile ([`ServeSched::forget_matches`]), a shorter one only within the last match.
    fn matched(&mut self, slot: usize) -> Result<(usize, usize)> {
        let Some(c) = self.cache.as_mut() else { return Ok((0, 0)) };
        let r = self.reqs[slot].as_mut().ok_or_else(|| err("a queued slot is empty"))?;
        if let Some((at, device, host)) = r.matched {
            if at == c.version() || device + host == 0 {
                return Ok((device, host));
            }
        }
        // The tokens that give a key of the last match's pages (one is left to prefill, one more ends a pair).
        let known = r.matched.map_or(usize::MAX, |(_, device, host)| (device + host) * PAGE + 2);
        let (device, host) = c.peek(&r.new.ids[..r.new.ids.len().min(known)], r.new.salt.as_deref())?;
        r.matched = Some((c.version(), device, host));
        Ok((device, host))
    }

    /// After `ids` were cached in the namespace of `salt`: the waiting requests that share more of them than they
    /// matched are matched anew.
    fn forget_matches(&mut self, ids: &[i64], salt: Option<&str>) {
        if !self.shortest_first() && self.delayer.is_none() {
            return;
        }
        for &q in &self.queue {
            let Some(r) = self.reqs[q].as_mut() else { continue };
            let Some((_, device, host)) = r.matched else { continue };
            let known = (device + host) * PAGE;
            // An empty salt names the default namespace too.
            let same = r.new.salt.as_deref().unwrap_or("") == salt.unwrap_or("");
            let grew = same
                && known + PAGE <= ids.len().min(r.new.ids.len())
                && r.new.ids[..known + PAGE] == ids[..known + PAGE];
            if grew {
                r.matched = None;
            }
        }
    }

    /// The prompt tokens of the waiting request in `slot` that are in no cache tier (`_shortest_prefill_work`).
    fn prefill_work(&mut self, slot: usize) -> Result<usize> {
        let (device, host) = self.matched(slot)?;
        Ok(self.req(slot)?.n().saturating_sub((device + host) * PAGE).max(1))
    }

    /// Sorts the queue for [`QueuePolicy::ShortestPrefill`] (`_sort_by_shortest_prefill`, with the requests
    /// `_compute_prefix_matches` puts last: those that would prefill what a request before them is to cache).
    fn order_queue(&mut self) -> Result<()> {
        if !self.shortest_first() || self.queue.len() < 2 {
            return Ok(());
        }
        let queue: Vec<usize> = self.queue.iter().copied().collect();
        let mut keys = Vec::with_capacity(queue.len());
        for &q in &queue {
            keys.push((self.matched(q)?.0 * PAGE <= SHARED_PREFIX_TOKENS, self.prefill_work(q)?));
        }
        let mut first: std::collections::HashSet<(Option<&str>, &[i64])> = std::collections::HashSet::new();
        let mut order = Vec::with_capacity(queue.len());
        for (&q, &(uncached, work)) in queue.iter().zip(&keys) {
            let r = self.req(q)?;
            let shares = match r.new.ids.get(..SHARED_PREFIX_TOKENS) {
                Some(head) if uncached => !first.insert((r.new.salt.as_deref(), head)),
                _ => false,
            };
            order.push((shares, work, r.arrival, q));
        }
        order.sort_unstable();
        self.queue = order.into_iter().map(|x| x.3).collect();
        Ok(())
    }

    /// The tokens the next piece of a chunked prompt with `left` tokens to go may take of a step's budget
    /// (`shortest_prefill_chunk_limit`): the budget less the shorter requests at the front of the queue, a page
    /// kept for the piece at least.
    fn chunk_limit(&mut self, left: usize) -> Result<usize> {
        if !self.shortest_first() {
            return Ok(CHUNK);
        }
        let mut reserved = 0;
        for i in 0..self.queue.len() {
            let work = self.prefill_work(self.queue[i])?;
            if work >= left || reserved + ceil_page(work) > CHUNK - PAGE {
                break;
            }
            reserved += ceil_page(work);
        }
        Ok(CHUNK - reserved)
    }

    /// Undoes [`ServeSched::place`] of the request in `slot`, before any of its prompt ran.
    fn put_back(&mut self, slot: usize) -> Result<()> {
        let r = self.reqs[slot].as_mut().ok_or_else(|| err("a placed slot is empty"))?;
        let cached = std::mem::take(&mut r.cached_pages);
        r.ga.drain(..).skip(cached).for_each(|p| self.ga.free(p));
        r.swa.clear();
        (r.keep, r.done) = (None, 0);
        if self.cache.is_some() {
            // Its next placement looks it up again.
            self.lookups.queried_tokens -= r.new.ids.len();
            self.lookups.hit_tokens -= std::mem::take(&mut r.device_hit);
        }
        if cached > 0 {
            self.hits.pop();
            self.hit_count -= 1;
            self.hit_tokens -= cached * PAGE;
        }
        if let (Some(c), Some(lease)) = (self.cache.as_mut(), r.lease.take()) {
            c.end(lease)?;
        }
        self.settle();
        self.order_stats.put_back += 1;
        Ok(())
    }

    /// SGLang's prefill delayer ([`super::delayer`]): before a plan that may prefill the ranks exchange their
    /// [`ServeSched::prefill_ask`]s, and a rank takes new prompts only as [`ServeSched::prefill_verdict`] allows.
    /// `max_delay_passes` 0 (the default) leaves it out, and the plans are those without it.
    pub fn with_prefill_delayer(self, max_delay_passes: usize, low_watermark: Option<f64>) -> ServeSched {
        let delayer = (max_delay_passes > 0).then(|| PrefillDelayer::new(max_delay_passes, low_watermark));
        ServeSched { delayer, ..self }
    }

    /// What the delayer decided so far, when it is on.
    pub fn delay_stats(&self) -> Option<&DelayStats> {
        self.delayer.as_ref().map(|d| &d.stats)
    }

    /// With the delayer, what this rank tells the others before the plan of `step`; `None` when that plan takes
    /// no prompt anyway (the delayer is off, or the prefill-decode interval runs), which is so on every rank or
    /// on none.
    pub fn prefill_ask(&mut self, step: usize) -> Result<Option<Ask>> {
        if self.delayer.is_none() || self.defer_left > 0 {
            return Ok(None);
        }
        self.open(step)?;
        let prefillable = self.could_prefill()?;
        self.able = prefillable;
        let share = |a: &PageAlloc, evictable: usize| 1.0 - (a.free_pages() + evictable) as f64 / a.capacity().max(1) as f64;
        let usage = share(&self.ga, self.cache.as_ref().map_or(0, RankCache::evictable))
            .max(share(&self.swa, self.cache.as_ref().map_or(0, RankCache::evictable_swa)));
        Ok(self.delayer.as_ref().map(|d| d.ask(prefillable, usage, self.running.len())))
    }

    /// The verdict on the next plan from every rank's ask, `rank` being this one.
    pub fn prefill_verdict(&mut self, asks: &[Ask], rank: usize) {
        if let Some(d) = self.delayer.as_mut() {
            self.hold_new = !d.decide(asks, rank, self.max_running);
        }
    }

    /// Whether the rank could prefill: a chunked prompt goes on, or the first request of the queue has a free
    /// slot and room for its pages. Changes nothing on the pools; an eviction that a request's own cached prefix
    /// keeps from freeing enough shows only when the request is placed.
    fn could_prefill(&mut self) -> Result<bool> {
        if self.chunked.is_some() {
            return Ok(true);
        }
        if self.running.len() >= self.max_running {
            return Ok(false);
        }
        self.order_queue()?;
        let Some(&q) = self.queue.front() else { return Ok(false) };
        let (cached, _) = self.matched(q)?;
        let extra = self.extra_positions();
        let r = self.reqs[q].as_ref().ok_or_else(|| err("a queued slot is empty"))?;
        let total = (r.n() + r.new.max_out + extra).div_ceil(PAGE);
        Ok(total.saturating_sub(cached) <= self.ga.free_pages() + self.cache.as_ref().map_or(0, RankCache::evictable))
    }

    /// SGLang's `--prefill-decode-interval` (`Scheduler._should_defer_prefill` and
    /// `_arm_prefill_decode_interval`, `srt/managers/scheduler.py`): every step in which some rank extended
    /// arms the interval on every rank, and the next `interval` plans take no prompt piece (a chunked prompt's
    /// next piece included); they decode the running requests, or idle. 0 (the default) never defers, and the
    /// plans are those without the interval. SGLang's `prefill_decode_interval_min_bs` is its default, 0.
    pub fn with_prefill_interval(self, interval: usize) -> ServeSched {
        ServeSched { prefill_interval: interval, ..self }
    }

    /// After the step's headers are exchanged: `any_extend` tells whether some rank's plan of the step was an
    /// extend. Every rank calls it with the same value, so their deferrals stay equal.
    pub fn arm_prefill_interval(&mut self, any_extend: bool) {
        if self.prefill_interval > 0 && any_extend {
            self.defer_left = self.prefill_interval;
        }
    }

    /// Plans this rank has still to defer.
    pub fn deferring(&self) -> usize {
        self.defer_left
    }

    /// The row sampler's rows per step and penalty slots for `max_running`: the running requests and the
    /// chunked one (the most logits rows a step has, and the most requests that sample at once).
    pub fn penalty_slots(max_running: usize) -> usize {
        max_running.max(1) + 1
    }

    /// The row sampler's penalty slots: [`ServeSched::penalty_slots`], and with MTP as many again, a scratch slot
    /// per verifying request for the penalties of its rows after the drafts ([`DraftPenalties`]).
    pub fn sampler_slots(max_running: usize, mtp: bool) -> usize {
        Self::penalty_slots(max_running) * if mtp { 2 } else { 1 }
    }

    pub fn with_max_positions(self, max_positions: usize) -> ServeSched {
        ServeSched { max_positions, ..self }
    }

    /// Keys a sliding-window query reads, itself included: [`SWA_KEYS`] or one less
    /// ([`crate::mimo::layer0::check_swa_keys`]). Set before [`ServeSched::with_prefix_cache`], whose tree keeps
    /// the window's positions before a hit.
    pub fn with_swa_keys(self, swa_keys: usize) -> Result<ServeSched> {
        let swa_keys = crate::mimo::layer0::check_swa_keys(swa_keys).map_err(err)?;
        if self.cache.is_some() && swa_keys != self.swa_keys {
            return Err(err("swa_keys changed after the prefix cache was made"));
        }
        Ok(ServeSched { swa_keys, ..self })
    }

    pub fn swa_keys(&self) -> usize {
        self.swa_keys
    }

    /// Requests share the pages of their cached prefixes.
    pub fn with_prefix_cache(self) -> Result<ServeSched> {
        Ok(ServeSched { cache: Some(RankCache::new(self.mtp, self.swa_keys - 1)?), ..self })
    }

    /// MTP decoding (see the module documentation); a prefix cache made before keys pages by token pairs
    /// from here on. Set before [`ServeSched::with_host_tier`], whose units carry the draft heads' pages.
    pub fn with_mtp(self) -> Result<ServeSched> {
        if self.cache.as_ref().is_some_and(RankCache::has_host) {
            return Err(err("MTP turned on after the host tier was made"));
        }
        let cache = match self.cache {
            Some(_) => Some(RankCache::new(true, self.swa_keys - 1)?),
            None => None,
        };
        Ok(ServeSched { mtp: true, cache, ..self })
    }

    /// The prefix cache's host tier ([`super::host_tier`]): evicted prefixes stay in host memory and a hit on
    /// them loads them back. After [`ServeSched::with_prefix_cache`] (and [`ServeSched::with_mtp`]), whose
    /// cache it replaces with one, empty, behind the tier.
    pub fn with_host_tier(self, tier: super::host_tier::HostTier) -> Result<ServeSched> {
        if self.cache.is_none() {
            return Err(err("a host tier needs the prefix cache"));
        }
        if tier.mtp != self.mtp {
            return Err(err(format!("a host tier made for MTP {} on a rank with MTP {}", tier.mtp, self.mtp)));
        }
        Ok(ServeSched { cache: Some(RankCache::with_host(self.mtp, self.swa_keys - 1, tier)?), ..self })
    }

    /// Whether a host tier is behind the prefix cache.
    pub fn has_host_tier(&self) -> bool {
        self.cache.as_ref().is_some_and(RankCache::has_host)
    }

    pub fn mtp(&self) -> bool {
        self.mtp
    }

    /// Positions past prompt plus output cap that a request's full-attention pages cover.
    fn extra_positions(&self) -> usize {
        if self.mtp {
            MTP_EXTRA_POSITIONS
        } else {
            0
        }
    }

    /// Cache salts name test hooks (see [`TestHooks`]); without this a salt is only a salt. Every finished
    /// request's output is logged ([`ServeSched::outputs_json`]).
    pub fn with_test_hooks(self) -> ServeSched {
        ServeSched { test_hooks: true, outputs: Some(Vec::new()), ..self }
    }

    /// The finished requests' outputs for the worker's report (null without the test hooks).
    pub fn outputs_json(&self) -> serde_json::Value {
        self.outputs.as_ref().map_or(serde_json::Value::Null, |o| {
            o.iter()
                .map(|x| {
                    let mut v = serde_json::json!({"key": x.key, "prompt_len": x.prompt_len, "prompt_sha": x.prompt_sha, "out": x.out, "finish": x.finish});
                    if let Some((verifies, correct, hist)) = x.mtp {
                        v["verifies"] = serde_json::json!(verifies);
                        v["correct"] = serde_json::json!(correct);
                        v["accept_hist"] = serde_json::json!(hist);
                    }
                    v
                })
                .collect()
        })
    }

    pub fn req(&self, slot: usize) -> Result<&ServeReq> {
        self.reqs.get(slot).and_then(Option::as_ref).ok_or_else(|| err(format!("no request in slot {slot}")))
    }

    pub fn free_pages(&self) -> (usize, usize) {
        (self.ga.free_pages(), self.swa.free_pages())
    }

    /// True while the rank holds a request that is not finished.
    pub fn busy(&self) -> bool {
        self.chunked.is_some() || !self.queue.is_empty() || self.running.iter().any(|&r| self.reqs[r].as_ref().is_some_and(|q| q.finish.is_none()))
    }

    /// The keys held.
    pub fn keys(&self) -> Vec<u64> {
        self.by_key.keys().copied().collect()
    }

    /// Requests held (queued, chunked, running), finished ones not yet retired included.
    pub fn held(&self) -> usize {
        self.by_key.len()
    }

    /// Queues a request.
    pub fn submit(&mut self, new: NewReq) -> Result<()> {
        if new.ids.is_empty() || new.max_out == 0 {
            return Err(err("a request needs a prompt and an output cap"));
        }
        if new.ids.len() + new.max_out > self.max_positions {
            return Err(err(format!("{} prompt tokens plus {} output tokens exceed the {} positions served", new.ids.len(), new.max_out, self.max_positions)));
        }
        if self.mtp && new.ids.len() + new.max_out + MTP_RESERVED_TOKENS > self.max_positions {
            return Err(err(format!(
                "{} prompt tokens plus {} output tokens plus the {MTP_RESERVED_TOKENS} MTP reserves exceed the {} positions served",
                new.ids.len(),
                new.max_out,
                self.max_positions
            )));
        }
        if new.ids.len() + new.max_out + self.extra_positions() > self.ga.capacity() * PAGE {
            return Err(err("the request does not fit this rank's full-attention pool"));
        }
        if self.by_key.contains_key(&new.key) {
            return Err(err(format!("key {} is held already", new.key)));
        }
        let key = new.key;
        let mask = new.sampled.as_ref().and_then(|s| s.grammar.clone());
        let hooks = new.salt.as_deref().filter(|_| self.test_hooks).map(TestHooks::of).unwrap_or_default();
        let r = ServeReq {
            new,
            done: 0,
            out: Vec::new(),
            finish: None,
            cancelled: false,
            ga: Vec::new(),
            swa: Vec::new(),
            cached_pages: 0,
            device_hit: 0,
            lease: None,
            keep: None,
            hooks,
            mask,
            draft_masks: Vec::new(),
            cut: None,
            awaiting: None,
            penalty_slot: None,
            recorded: 0,
            drafts: [0; MTP_HEADS],
            verifies: 0,
            correct: 0,
            accept_hist: [0; DRAFT_TOKENS],
            arrival: self.arrivals,
            matched: None,
        };
        self.arrivals += 1;
        let slot = match self.free_slots.pop() {
            Some(s) => {
                self.reqs[s] = Some(r);
                s
            }
            None => {
                self.reqs.push(Some(r));
                self.reqs.len() - 1
            }
        };
        self.by_key.insert(key, slot);
        self.queue.push_back(slot);
        Ok(())
    }

    /// Marks a request cancelled (it leaves at the next plan); unknown keys are ignored.
    pub fn cancel(&mut self, key: u64) {
        if let Some(&s) = self.by_key.get(&key) {
            if let Some(r) = self.reqs[s].as_mut() {
                r.cancelled = true;
            }
        }
    }

    /// The keys that left the rank since the last call.
    pub fn take_retired(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.retired)
    }

    /// The constrained requests that started waiting for their next mask since the last call (the step
    /// event's `drafts_of`).
    pub fn take_awaiting(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.awaiting)
    }

    /// Constrained requests that wait for a mask (cancelled ones not counted: they leave without it).
    pub fn awaiting_masks(&self) -> usize {
        self.running.iter().filter(|&&r| self.reqs[r].as_ref().is_some_and(|q| q.awaiting.is_some() && !q.cancelled)).count()
    }

    /// The masks of `key`'s next rows, answering the `drafts_of` of step `epoch` (one row; with MTP one per
    /// verify row, and the row `cut` from which none admits a token, if any): taken when the request waits on
    /// that step, else dropped (false: the request is gone, or the line is stale). A line with another number
    /// of rows is an error.
    pub fn mask(&mut self, key: u64, epoch: usize, rows: Vec<Arc<[u32]>>, cut: Option<usize>) -> Result<bool> {
        let want = if self.mtp { DRAFT_TOKENS } else { 1 };
        if rows.len() != want || cut.is_some_and(|c| c == 0 || c >= rows.len()) {
            return Err(err(format!("a mask line of {} rows (cut {cut:?}) for request {key}: {want} rows expected", rows.len())));
        }
        let Some(q) = self.by_key.get(&key).and_then(|&s| self.reqs[s].as_mut()) else { return Ok(false) };
        if q.awaiting != Some(epoch) || q.cancelled {
            return Ok(false);
        }
        let mut rows = rows.into_iter();
        q.mask = rows.next();
        q.draft_masks = rows.collect();
        q.cut = cut;
        q.awaiting = None;
        Ok(true)
    }

    /// The drafts the mask line of a constrained request that waits answers with rows for (the step event's
    /// `drafts_of`): with MTP its next verify's drafts, else none.
    pub fn drafts_of(&self, key: u64) -> Vec<i64> {
        match self.by_key.get(&key).and_then(|&s| self.reqs[s].as_ref()) {
            Some(q) if self.mtp => q.drafts.to_vec(),
            _ => Vec::new(),
        }
    }

    /// Takes back the pages the prefix cache has freed.
    fn settle(&mut self) {
        if let Some(c) = self.cache.as_mut() {
            let (ga, swa) = c.take_freed();
            ga.into_iter().for_each(|p| self.ga.free(p));
            swa.into_iter().for_each(|p| self.swa.free(p));
        }
    }

    /// Evicts cached prefixes until `ga` full-attention and `swa` sliding-window pages are free (or no
    /// prefix is left that no request reads).
    fn make_room(&mut self, ga: usize, swa: usize) -> Result<()> {
        if let Some(c) = self.cache.as_mut() {
            c.make_room((self.ga.free_pages(), self.swa.free_pages()), ga, swa)?;
        }
        self.settle();
        Ok(())
    }

    /// Places the request in `slot`, the first in the queue: on the pages of its cached prefix, and on new
    /// full-attention pages for the rest of its prompt and output cap. False, with nothing held, while there
    /// are not that many.
    fn place(&mut self, slot: usize) -> Result<bool> {
        let r = self.reqs[slot].as_ref().ok_or_else(|| err("a queued slot is empty"))?;
        if self.has_host_tier() {
            // As the competitor's admission (`PrefillAdder.add_one_req`: `prepare_load_back` before
            // `init_load_back`): when the device cannot hold the host part's load-back and the rest of the request
            // even after evicting all it may, the request waits, and the match (whose load-back would evict device
            // prefixes and then give the load up) is not made.
            let total = (r.n() + r.new.max_out + self.extra_positions()).div_ceil(PAGE);
            let free = self.ga.free_pages();
            let (device, host) = if self.shortest_first() {
                self.matched(slot)?
            } else {
                self.cache.as_mut().expect("a host tier is behind a prefix cache").peek(&r.new.ids, r.new.salt.as_deref())?
            };
            let c = self.cache.as_mut().expect("a host tier is behind a prefix cache");
            if host > 0 && total.saturating_sub(device) > free + c.evictable() {
                c.note_wait_for_room();
                return Ok(false);
            }
        }
        let r = self.reqs[slot].as_ref().expect("checked");
        // With a host tier the match may load part of the prefix back, into pages of the free lists it is lent.
        let mut hit = match self.cache.as_mut() {
            Some(c) => Some(c.admit(&r.new.ids, r.new.salt.as_deref(), &mut self.ga, &mut self.swa)?),
            None => None,
        };
        if self.has_host_tier() {
            // What the load-back's eviction freed and it did not take.
            self.settle();
        }
        let r = self.reqs[slot].as_ref().expect("checked");
        let cached = hit.as_ref().map_or(0, |h| h.ga.len());
        let own = (r.n() + r.new.max_out + self.extra_positions()).div_ceil(PAGE) - cached;
        if own <= self.ga.free_pages() + self.cache.as_ref().map_or(0, RankCache::evictable) {
            self.make_room(own, 0)?;
        }
        if own > self.ga.free_pages() {
            if let (Some(c), Some(h)) = (self.cache.as_mut(), hit) {
                c.end(h.lease)?;
            }
            return Ok(false);
        }
        let r = self.reqs[slot].as_mut().expect("checked");
        if let Some(h) = hit.as_mut() {
            r.ga = std::mem::take(&mut h.ga);
            r.swa = vec![0; cached];
            if let Some(last) = r.swa.last_mut() {
                // The test hook's wrong page is another page of the pool.
                *last = match (r.hooks.swa_fault, h.swa) {
                    (false, p) => p,
                    (true, 1) => 2,
                    (true, p) => p - 1,
                };
            }
            r.keep = h.lease.branch().map(|b| b / PAGE - 1).filter(|&p| p >= cached);
        }
        let loaded = hit.as_ref().map_or(0, |h| h.loaded);
        r.lease = hit.map(|h| h.lease);
        r.cached_pages = cached;
        r.done = cached * PAGE;
        for _ in 0..own {
            r.ga.push(self.ga.alloc().ok_or_else(|| err("the full-attention pool is full"))?);
        }
        if self.cache.is_some() {
            // What the host tier supplied is not a hit on the device.
            r.device_hit = cached * PAGE - loaded;
            self.lookups.queried_tokens += r.new.ids.len();
            self.lookups.hit_tokens += r.device_hit;
        }
        if cached > 0 {
            self.hits.push((r.new.key, cached * PAGE));
            self.hit_count += 1;
            self.hit_tokens += cached * PAGE;
        }
        Ok(true)
    }

    /// Caches the prompt of the request in `slot`, whose prefill just ended; it reads the cache's pages
    /// from now on.
    fn publish(&mut self, slot: usize) -> Result<()> {
        let Some(c) = self.cache.as_mut() else { return Ok(()) };
        let r = self.reqs[slot].as_mut().ok_or_else(|| err("caching the prompt of an empty slot"))?;
        let lease = r.lease.as_mut().ok_or_else(|| err("caching the prompt of a request that was not placed"))?;
        r.keep = None;
        if let Some((kept, pages)) = c.publish(&r.new.ids, r.new.salt.as_deref(), &r.ga, &r.swa, lease)? {
            for p in r.swa[r.cached_pages..kept.swa_from].iter_mut() {
                self.swa.free(std::mem::take(p));
            }
            for (p, (ga, swa)) in pages.into_iter().enumerate().skip(r.cached_pages) {
                (r.ga[p], r.swa[p]) = (ga, swa);
            }
            r.cached_pages = kept.pages;
            let (ids, salt) = (std::mem::take(&mut r.new.ids), r.new.salt.clone());
            self.forget_matches(&ids, salt.as_deref());
            self.reqs[slot].as_mut().expect("checked").new.ids = ids;
        }
        self.settle();
        Ok(())
    }

    /// Takes the request in `slot` off the rank; a finished one leaves what it wrote in the prefix cache.
    fn release(&mut self, slot: usize) -> Result<()> {
        let Some(mut r) = self.reqs[slot].take() else { return Ok(()) };
        // A finished request is logged even when a cancel reached it before it left (the service stopping,
        // or the client going, during the step a stopped request stays for): its output is complete.
        if let (Some(o), Some(f)) = (self.outputs.as_mut(), r.finish) {
            let finish = match f {
                Finish::Stop(_) => "stop",
                Finish::Length(_) => "length",
            };
            let mtp = self.mtp.then_some((r.verifies, r.correct, r.accept_hist));
            o.push(OutputLog { key: r.new.key, prompt_len: r.new.ids.len(), prompt_sha: prompt_digest(&r.new.ids), out: r.out.clone(), finish, mtp });
        }
        let mut kept = Kept { pages: r.cached_pages, swa_from: r.cached_pages };
        if let (Some(c), Some(lease)) = (self.cache.as_mut(), r.lease.take()) {
            if r.finish.is_some() {
                // The last token is not fed (or fed once more and dropped): its position is not cached.
                let n = r.new.ids.len();
                let mut tokens = std::mem::take(&mut r.new.ids);
                tokens.extend_from_slice(&r.out[..r.out.len().saturating_sub(1)]);
                kept = c.finish(&tokens, n, r.new.salt.as_deref(), &r.ga, &r.swa, lease)?;
                self.forget_matches(&tokens, r.new.salt.as_deref());
            } else {
                c.end(lease)?;
            }
        }
        r.ga.iter().skip(kept.pages).for_each(|&p| self.ga.free(p));
        for (p, &page) in r.swa.iter().enumerate() {
            if p >= r.cached_pages && !(kept.swa_from..kept.pages).contains(&p) {
                self.swa.free(page);
            }
        }
        if let Some(p) = r.penalty_slot {
            self.penalty_free.push(p);
        }
        if self.mtp && r.finish.is_some() && !r.cancelled {
            let m = &mut self.mtp_stats;
            m.finished += 1;
            m.completion_tokens += r.out.len() as u64;
            m.verify_ct += r.verifies as u64;
            m.correct_drafts += r.correct as u64;
            if m.requests.len() < MTP_REQUESTS_LISTED {
                m.requests.push((r.new.key, r.out.len(), r.verifies, r.correct));
            }
        }
        self.by_key.remove(&r.new.key);
        self.retired.push(r.new.key);
        self.free_slots.push(slot);
        self.settle();
        Ok(())
    }

    /// The rank's load line for the front end: the requests it has placed (running, or in a chunked prefill),
    /// its full-attention pages in use, as vLLM's KV cache usage counts them (neither free nor cached with no
    /// request reading them), and its lookups so far.
    pub fn load_line(&self) -> LoadLine {
        let held = self.ga.capacity() - self.ga.free_pages();
        let running = self.running.len() + usize::from(self.chunked.is_some());
        LoadLine { running, kv_used: held.saturating_sub(self.cache.as_ref().map_or(0, RankCache::evictable)), lookups: self.lookups }
    }

    /// The requests placed on a cached prefix since the last call: (key, tokens).
    pub fn take_hits(&mut self) -> Vec<(u64, usize)> {
        std::mem::take(&mut self.hits)
    }

    /// Drops every cached prefix from the device tier: the tokens dropped, or `None` while a request is held
    /// (or, with a host tier, while its copies are in flight).
    pub fn flush(&mut self) -> Result<Option<usize>> {
        Ok(match self.flush_tiers(true, false)? {
            Some(Flushed::Tokens(n)) => Some(n),
            _ => None,
        })
    }

    /// Drops every cached prefix no request reads from the device tier (with `device`; with a host tier a
    /// prefix written through stays on the host) and from the host tier (with `host`). `None` while a request
    /// is held; [`Flushed::Copies`] while host-tier copies are in flight after [`FLUSH_WAIT`].
    pub fn flush_tiers(&mut self, device: bool, host: bool) -> Result<Option<Flushed>> {
        if self.held() != 0 {
            return Ok(None);
        }
        let done = match self.cache.as_mut() {
            Some(c) => c.flush_tiers(device, host, FLUSH_WAIT)?,
            None => Flushed::Tokens(0),
        };
        self.settle();
        Ok(Some(done))
    }

    /// The pools' pages for the worker's report: [free, managed] of each. Every page is free once no
    /// request is held and no prefix is cached.
    pub fn pages_json(&self) -> serde_json::Value {
        serde_json::json!({"full_attention": [self.ga.free_pages(), self.ga.capacity()],
                           "sliding_window": [self.swa.free_pages(), self.swa.capacity()]})
    }

    /// The prefix cache's counts for the worker's report (null without one; `host` only with a host tier).
    pub fn cache_json(&self) -> serde_json::Value {
        self.cache.as_ref().map_or(serde_json::Value::Null, |c| {
            let (full, window) = c.tokens();
            let mut j = serde_json::json!({"hits": self.hit_count, "hit_tokens": self.hit_tokens, "inserts": c.counts.inserts,
                                           "window_gone": c.counts.window_gone, "evictions": c.counts.evictions,
                                           "evicted_tokens": c.counts.evicted_tokens, "evicted_window_tokens": c.counts.evicted_window_tokens,
                                           "tokens": full, "window_tokens": window});
            if let Some(t) = c.tier_counts() {
                j["host"] = t.json();
            }
            j
        })
    }

    /// The host tier's counts (`None` without one): the worker's `tiers` events.
    pub fn tier_counts(&self) -> Option<TierCounts> {
        self.cache.as_ref().and_then(RankCache::tier_counts)
    }

    /// Places the sliding-window pages of logical pages `first..=last` of `slot`.
    fn place_swa(&mut self, slot: usize, first: usize, last: usize) -> Result<()> {
        let r = self.reqs[slot].as_mut().ok_or_else(|| err("placing an empty slot"))?;
        if r.swa.len() <= last {
            r.swa.resize(last + 1, 0);
        }
        let missing = r.swa[first..=last].iter().filter(|&&p| p == 0).count();
        if missing > self.swa.free_pages() {
            self.make_room(0, missing)?;
        }
        let r = self.reqs[slot].as_mut().expect("checked");
        for p in first..=last {
            if r.swa[p] == 0 {
                r.swa[p] = self.swa.alloc().ok_or_else(|| err("the sliding-window pool is full"))?;
            }
        }
        Ok(())
    }

    /// Frees the sliding-window pages of `slot` that no query from position `next_q` on can read.
    fn trim_swa(&mut self, slot: usize, next_q: usize) {
        let keep_from = next_q.saturating_sub(self.swa_keys - 1) / PAGE;
        if let Some(r) = self.reqs[slot].as_mut() {
            let (cached, keep) = (r.cached_pages, r.keep);
            for (i, p) in r.swa.iter_mut().enumerate().take(keep_from) {
                if *p != 0 && keep != Some(i) {
                    if i >= cached {
                        self.swa.free(*p);
                    }
                    *p = 0;
                }
            }
        }
    }

    /// The batch of step `step` (prefill progress committed; the caller runs it). Cancelled requests leave
    /// first.
    ///
    /// With a host tier the plan first retires the tier's finished copies and submits the write-throughs the
    /// last plans queued, and last issues the load-backs its admissions queued: the engine stream waits for
    /// them, so the step's launches, which come after, read the loaded pages.
    pub fn next(&mut self, step: usize) -> Result<Plan> {
        self.open(step)?;
        self.opened = None;
        let plan = self.plan_step()?;
        if let Some(c) = self.cache.as_mut() {
            c.start_loading()?;
        }
        Ok(plan)
    }

    /// What comes before the plan of `step`: the tier's finished copies, then the requests that leave. Once a
    /// step, by [`ServeSched::prefill_ask`] or by the plan.
    fn open(&mut self, step: usize) -> Result<()> {
        if self.opened == Some(step) {
            return Ok(());
        }
        if self.has_host_tier() {
            if let Some(c) = self.cache.as_mut() {
                c.tick()?;
            }
            self.settle();
        }
        let cancelled = |s: &ServeSched, i: usize| s.reqs[i].as_ref().is_some_and(|r| r.cancelled);
        let gone: Vec<usize> = self.queue.iter().copied().filter(|&i| cancelled(self, i)).collect();
        self.queue.retain(|&i| !gone.contains(&i));
        let mut leave = gone;
        if let Some(c) = self.chunked.filter(|&c| cancelled(self, c)) {
            self.chunked = None;
            leave.push(c);
        }
        // Running requests leave when cancelled, or finished: one that sampled a stop id at step t stays
        // for step t + 1 only (decoded once more when that step decodes, its token dropped); one that
        // reached its cap leaves at once.
        let mut stay = Vec::with_capacity(self.running.len());
        for &r in &self.running {
            let q = self.reqs[r].as_ref().ok_or_else(|| err("a running slot is empty"))?;
            match q.finish {
                _ if q.cancelled => leave.push(r),
                None => stay.push(r),
                Some(Finish::Stop(t)) if step == t + 1 => stay.push(r),
                Some(_) => leave.push(r),
            }
        }
        self.running = stay;
        for i in leave {
            self.release(i)?;
        }
        self.opened = Some(step);
        Ok(())
    }

    fn plan_step(&mut self) -> Result<Plan> {
        let (hold_new, able) = (std::mem::take(&mut self.hold_new), std::mem::take(&mut self.able));
        // SGLang's `_should_defer_prefill`: each plan while the interval runs counts one down and takes no
        // prompt piece.
        let defer = self.defer_left > 0;
        let waiting = self.queue.len() + usize::from(self.chunked.is_some());
        if defer {
            self.defer_left -= 1;
            if waiting > 0 {
                self.defer_stats.plans += 1;
                self.defer_stats.empty_slots += waiting.min(self.max_running.saturating_sub(self.running.len()));
            }
        }
        if !defer && waiting > 0 {
            let (queued, free_slots) = (self.queue.len(), self.max_running.saturating_sub(self.running.len()));
            let mut rem = CHUNK;
            let mut input_rem = MAX_PREFILL_TOKENS;
            let mut seqs = Vec::new();
            if free_slots > 0 || self.chunked.is_some() {
                self.order_queue()?;
            }
            if let Some(c) = self.chunked {
                let left = self.req(c)?.n() - self.req(c)?.done;
                let limit = self.chunk_limit(left)?;
                self.order_stats.cut_pieces += usize::from(limit < left.min(rem));
                let r = self.reqs[c].as_mut().ok_or_else(|| err("the chunked slot is empty"))?;
                let take = r.piece(left.min(rem).min(limit));
                seqs.push(Seq { req: c, start: r.done, len: take });
                r.done += take;
                rem = rem.saturating_sub(ceil_page(take));
                input_rem = input_rem.saturating_sub(ceil_page(take));
                if take == left {
                    self.chunked = None;
                    self.running.push(c);
                }
            }
            // A request joins while the rank decodes fewer than `max_running` rows (a request that stopped
            // at the previous step counts: it may decode once more). One prompt is chunked at a time: beside it,
            // with the shortest prefill first, only requests that fit whole join.
            while !hold_new
                && (self.chunked.is_none() || self.shortest_first())
                && rem > 0
                && input_rem > 0
                && self.running.len() + usize::from(self.chunked.is_some()) < self.max_running
            {
                let Some(&q) = self.queue.front() else { break };
                let beside = self.chunked.is_some();
                // The budget left is whole pages, so a request's first piece is never empty.
                if rem < PAGE || (beside && ceil_page(self.prefill_work(q)?) > rem) || !self.place(q)? {
                    break;
                }
                let r = self.reqs[q].as_mut().expect("placed");
                let (start, left) = (r.done, r.n() - r.done);
                let take = r.piece(if ceil_page(left) <= rem { left } else { rem / PAGE * PAGE });
                if beside && take < left {
                    // Its host prefix was not loaded back after all (or a test hook splits it).
                    self.put_back(q)?;
                    break;
                }
                self.order_stats.beside += usize::from(beside);
                r.done += take;
                seqs.push(Seq { req: q, start, len: take });
                self.queue.pop_front();
                // A chunked piece spends its tokens too (`_update_prefill_budget`), or one that fits would join.
                rem = rem.saturating_sub(ceil_page(take));
                input_rem = input_rem.saturating_sub(ceil_page(take));
                if take == left {
                    self.running.push(q);
                } else {
                    self.chunked = Some(q);
                }
            }
            if let Some(d) = self.delayer.as_mut() {
                d.observe(hold_new && able, seqs.len(), queued, free_slots);
            }
            if !seqs.is_empty() {
                for s in &seqs {
                    self.place_swa(s.req, s.start / PAGE, (s.start + s.len - 1) / PAGE)?;
                }
                return Ok(Plan::Extend(seqs));
            }
        }
        // The running batch (filtered above), less the constrained requests that wait for their next mask.
        let out: Vec<usize> = self.running.iter().copied().filter(|&r| self.reqs[r].as_ref().is_some_and(|q| q.awaiting.is_none())).collect();
        if out.is_empty() {
            if defer && waiting > 0 {
                self.defer_stats.idle += 1;
            }
            return Ok(Plan::Idle);
        }
        let extra = self.extra_positions();
        for &r in &out {
            let q = self.reqs[r].as_ref().expect("running");
            let pos = q.n() + q.out.len() - 1;
            self.place_swa(r, pos / PAGE, (pos + extra) / PAGE)?;
        }
        Ok(Plan::Decode(out))
    }

    /// The (request slot, token, position) each decode row of `plan` feeds.
    pub fn decode_rows(&self, plan: &Plan) -> Result<Vec<(usize, i64, usize)>> {
        let Plan::Decode(r) = plan else { return Ok(Vec::new()) };
        r.iter()
            .map(|&s| {
                let q = self.req(s)?;
                let last = *q.out.last().ok_or_else(|| err("a decoding request without a token"))?;
                Ok((s, last, q.n() + q.out.len() - 1))
            })
            .collect()
    }

    /// MTP: the requests of a verify step `plan`, in order: each feeds its last token and its drafts from its
    /// last position on.
    pub fn verify_reqs(&self, plan: &Plan) -> Result<Vec<VerifyReq>> {
        let Plan::Decode(r) = plan else { return Ok(Vec::new()) };
        r.iter()
            .map(|&s| {
                let q = self.req(s)?;
                let last = *q.out.last().ok_or_else(|| err("a verifying request without a token"))?;
                let mut tokens = [last; DRAFT_TOKENS];
                tokens[1..].copy_from_slice(&q.drafts);
                Ok(VerifyReq { tokens, position: q.n() + q.out.len() - 1, base_page: 0, req: s })
            })
            .collect()
    }

    /// MTP: the draft tokens the draft extend gave the request in `slot` (its next verify feeds them).
    pub fn set_drafts(&mut self, slot: usize, drafts: [i64; MTP_HEADS]) -> Result<()> {
        self.reqs.get_mut(slot).and_then(Option::as_mut).ok_or_else(|| err(format!("no request in slot {slot}")))?.drafts = drafts;
        Ok(())
    }

    /// MTP: the draft extend's input over an extend step's `pieces` (`sampled` holds one row per piece, in
    /// order): each piece's prompt ids one row left, its last row taking the token after the piece. A piece that
    /// ends inside its prompt (a chunk of a longer prefill, or a prefill cut by the test hook's split) takes the
    /// prompt's next token, so that the draft KV at its last position is the one an unchunked prefill computes,
    /// as the prefix cache's pair key of that position says (SGLang's `_eagle_prefill_tail_tokens` for its
    /// chunked request); the piece that ends the prompt takes the token sampled at its last row. Returns the ids
    /// and, per piece, the row its drafts are read at (its last).
    pub fn draft_extend_input(&self, pieces: &[Seq], sampled: &[Sampled]) -> Result<(Vec<i64>, Vec<usize>)> {
        if sampled.len() < pieces.len() {
            return Err(err(format!("{} extend pieces, {} sampled rows", pieces.len(), sampled.len())));
        }
        let mut ids = Vec::new();
        let mut select = Vec::with_capacity(pieces.len());
        for (x, s) in pieces.iter().zip(sampled) {
            let prompt = &self.req(x.req)?.new.ids;
            let end = x.start + x.len;
            if x.len == 0 || end > prompt.len() {
                return Err(err(format!("an extend piece of positions {}..{end} in a prompt of {}", x.start, prompt.len())));
            }
            ids.extend_from_slice(&prompt[x.start + 1..end]);
            ids.push(prompt.get(end).copied().unwrap_or(s.id));
            select.push(ids.len() - 1);
        }
        Ok((ids, select))
    }

    /// Per logits row of `plan`, in order: the request's slot and whether the row's token is kept (the last
    /// row of a prompt, or the decode row of a request that has not finished).
    fn kept_rows(&self, plan: &Plan) -> Result<Vec<(usize, bool)>> {
        match plan {
            Plan::Idle => Ok(Vec::new()),
            Plan::Extend(s) => s.iter().map(|x| Ok((x.req, x.start + x.len == self.req(x.req)?.n()))).collect(),
            Plan::Decode(r) => r.iter().map(|&x| Ok((x, self.req(x)?.finish.is_none()))).collect(),
        }
    }

    /// The row sampler's rows of `plan` (key, request), in the plan's row order: the kept rows of requests
    /// with [`NewReq::sampled`]. A penalized request gets its penalty slot at its first row (cleared then),
    /// and each row records in it the output tokens the slot does not hold yet.
    ///
    /// MTP: a verify step has no row of the row sampler (the accept kernels sample, [`ServeSched::accept_reqs`]);
    /// in an extend step every piece of a request with a distribution or logit edits is sampled, its unfinished
    /// prompt's pieces included (their tokens are dropped, as SGLang samples every row of its batch; the draft
    /// extend takes the prompt's next token there, [`ServeSched::draft_extend_input`]), with the edits of an
    /// empty output (no penalty recorded, the stop mask, the first row's grammar mask, the bias), as SGLang's.
    pub fn row_requests(&mut self, plan: &Plan) -> Result<Vec<(u64, RowRequest)>> {
        let mut out = Vec::new();
        if self.mtp && matches!(plan, Plan::Decode(_)) {
            return Ok(out);
        }
        let mtp = self.mtp;
        for (row, (slot, keep)) in self.kept_rows(plan)?.into_iter().enumerate() {
            let q = self.reqs[slot].as_mut().ok_or_else(|| err("a row of an empty slot"))?;
            let Some(s) = q.new.sampled.as_ref().filter(|_| (keep || mtp) && !q.cancelled) else { continue };
            let penalty = if s.extras.penalized() {
                let reset = q.penalty_slot.is_none();
                let p = match q.penalty_slot {
                    Some(p) => p,
                    None => self.penalty_free.pop().ok_or_else(|| err("no free penalty slot"))?,
                };
                q.penalty_slot = Some(p);
                let committed = q.out[q.recorded..].iter().map(|&t| t as u32).collect();
                q.recorded = q.out.len();
                Some(PenaltyStep { slot: p, reset, committed })
            } else {
                None
            };
            let grammar = match &s.grammar {
                None => None,
                Some(_) => Some(q.mask.clone().ok_or_else(|| err(format!("constrained request {} planned without its mask", q.new.key)))?),
            };
            let masked = if q.out.len() < s.min_new { q.new.stop.iter().map(|&t| t as u32).collect() } else { Vec::new() };
            // The tokens before the row's token: the prompt and the output so far (a prompt piece: up to its end).
            let position = match plan {
                Plan::Extend(p) => p[row].start + p[row].len,
                _ => q.new.ids.len() + q.out.len(),
            };
            let r = RowRequest {
                row: row as u32,
                sampling: s.params,
                position: position as u64,
                extras: s.extras.clone(),
                penalty,
                masked,
                grammar,
            };
            out.push((q.new.key, r));
        }
        Ok(out)
    }

    /// Ends the request of `key` after a row the row sampler could not sample: it leaves at the next plan,
    /// as a cancelled one (its row's token is not applied).
    pub fn fail(&mut self, key: u64) {
        self.cancel(key);
    }

    /// Applies the tokens sampled at `step` (one per logits row of `plan`, in order): the items to send. A
    /// constrained request that goes on waits for its next mask from here (see [`ServeSched::take_awaiting`]).
    pub fn apply(&mut self, step: usize, plan: &Plan, sampled: &[Sampled]) -> Result<Vec<Item>> {
        if self.mtp && matches!(plan, Plan::Decode(_)) {
            return Err(err(format!("step {step}: an MTP verify step is applied by apply_verify")));
        }
        let rows = self.kept_rows(plan)?;
        if rows.len() != sampled.len() {
            return Err(err(format!("step {step}: {} tokens for {} logits rows", sampled.len(), rows.len())));
        }
        let mut items = Vec::new();
        for ((slot, keep), s) in rows.into_iter().zip(sampled) {
            let q = self.reqs[slot].as_mut().ok_or_else(|| err("a row of an empty slot"))?;
            if keep && !q.cancelled {
                q.out.push(s.id);
                let stop = q.new.stop.contains(&s.id);
                if stop {
                    q.finish = Some(Finish::Stop(step));
                } else if q.out.len() >= q.new.max_out {
                    q.finish = Some(Finish::Length(step));
                }
                let logprob = q.new.logprobs.then(|| (s.chosen_bits, s.top.clone()));
                items.push(Item { key: q.new.key, token: s.id, done: q.finish.is_some(), stop, logprob });
                if q.finish.is_none() && q.new.sampled.as_ref().is_some_and(|x| x.grammar.is_some()) {
                    q.mask = None;
                    q.awaiting = Some(step);
                    self.awaiting.push(q.new.key);
                }
            }
            let next_q = match plan {
                Plan::Extend(_) if q.done < q.new.ids.len() => q.done,
                _ => (q.new.ids.len() + q.out.len()).saturating_sub(1),
            };
            if keep && !q.cancelled && matches!(plan, Plan::Extend(_)) {
                self.publish(slot)?;
            }
            self.trim_swa(slot, next_q);
        }
        Ok(items)
    }

    /// MTP: applies verify step `step` (`plan` a decode plan): per request, in order, the run of tokens the
    /// accept kernels gave (the accepted drafts, then the target's next token). A request that has not finished
    /// keeps the run up to and including its first stop id and up to its output cap, one item per token kept;
    /// the rest of the run is dropped. Then its sliding-window pages before the next query's window are freed.
    pub fn apply_verify(&mut self, step: usize, plan: &Plan, accepted: &[Vec<i64>]) -> Result<Vec<Item>> {
        self.apply_verify_logprobs(step, plan, accepted, &[])
    }

    /// [`ServeSched::apply_verify`] with the logprobs of each request's run (per request, per token of its run;
    /// none for a request that did not ask). A request whose mask line cut its rows keeps at most the tokens
    /// before the cut (the drafts it accepted there); a constrained request that goes on waits for its next masks.
    pub fn apply_verify_logprobs(&mut self, step: usize, plan: &Plan, accepted: &[Vec<i64>], logprobs: &[Vec<(u32, Vec<(i64, u32)>)>]) -> Result<Vec<Item>> {
        let Plan::Decode(reqs) = plan else { return Err(err(format!("step {step}: apply_verify of a step that does not decode"))) };
        if !self.mtp || accepted.len() != reqs.len() {
            return Err(err(format!("step {step}: {} accepted runs for {} verifying requests", accepted.len(), reqs.len())));
        }
        let mut items = Vec::new();
        for (i, (&slot, run)) in reqs.iter().zip(accepted).enumerate() {
            if run.is_empty() || run.len() > DRAFT_TOKENS {
                return Err(err(format!("step {step}: an accepted run of {} tokens", run.len())));
            }
            let q = self.reqs[slot].as_mut().ok_or_else(|| err("a verify row of an empty slot"))?;
            if q.finish.is_none() && !q.cancelled {
                q.verifies += 1;
                q.correct += run.len() - 1;
                q.accept_hist[run.len() - 1] += 1;
                self.mtp_stats.accept_hist[run.len() - 1] += 1;
                let kept = q.cut.map_or(run.len(), |c| c.min(run.len()));
                let lps = logprobs.get(i).map(Vec::as_slice).unwrap_or(&[]);
                for (k, &t) in run[..kept].iter().enumerate() {
                    let logprob = match q.new.logprobs {
                        true => Some(lps.get(k).cloned().ok_or_else(|| err(format!("step {step}: request {} without the logprob of its token {k}", q.new.key)))?),
                        false => None,
                    };
                    q.out.push(t);
                    self.mtp_stats.committed += 1;
                    let stop = q.new.stop.contains(&t);
                    if stop {
                        q.finish = Some(Finish::Stop(step));
                    } else if q.out.len() >= q.new.max_out {
                        q.finish = Some(Finish::Length(step));
                    }
                    items.push(Item { key: q.new.key, token: t, done: q.finish.is_some(), stop, logprob });
                    if q.finish.is_some() {
                        break;
                    }
                }
                q.cut = None;
                if q.finish.is_none() && q.new.sampled.as_ref().is_some_and(|x| x.grammar.is_some()) {
                    q.mask = None;
                    q.draft_masks.clear();
                    q.awaiting = Some(step);
                    self.awaiting.push(q.new.key);
                }
            }
            let next_q = (q.new.ids.len() + q.out.len()).saturating_sub(1);
            self.trim_swa(slot, next_q);
        }
        Ok(items)
    }

    /// The step's plan for the harness's simulation check: the requests' keys instead of slots.
    pub fn plan_keys(&self, plan: &Plan) -> Vec<u64> {
        let key = |s: usize| self.reqs[s].as_ref().map_or(u64::MAX, |r| r.new.key);
        match plan {
            Plan::Idle => Vec::new(),
            Plan::Extend(s) => s.iter().map(|x| key(x.req)).collect(),
            Plan::Decode(r) => r.iter().map(|&x| key(x)).collect(),
        }
    }
}

impl Placement for ServeSched {
    fn pages(&self, slot: usize) -> (&[usize], &[usize]) {
        self.reqs.get(slot).and_then(Option::as_ref).map_or((&[], &[]), |r| (&r.ga, &r.swa))
    }
}

// ------------------------------------------------------------------------------------------------ worker loop

/// One line the front end sends a rank.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Submit(NewReq),
    /// A submission this worker does not take: the key and why (answered with a `refused` event).
    Refuse(u64, String),
    Cancel(u64),
    /// A constrained request's masks for its next rows (one; with MTP one per verify row), answering the
    /// `drafts_of` of step `epoch`; `cut`: the first row that admits no token, if any.
    Mask { key: u64, epoch: u64, rows: Vec<Arc<[u32]>>, cut: Option<usize> },
    Stop,
    /// The front end released a held wave: every submission before this line belongs to it.
    Release,
    /// Drop the prefix cache's device tier (`tier` absent or `device`; the rank answers with a `flushed` event).
    Flush,
    /// Drop the host tier (`tier: "host"`), or both tiers (`tier: "all"`); only sent to a rank with a host tier.
    FlushTiers { device: bool, host: bool },
}

/// A submit line's `sampling` object (five fields; SGLang's ranges). A temperature below SGLang's epsilon
/// is greedy: temperature 1, top-k 1, as SGLang normalizes it.
fn parse_sampling(v: &serde_json::Value) -> std::result::Result<RowSampling, String> {
    let m = v.as_object().filter(|m| m.len() == 5).ok_or("sampling must have exactly five fields")?;
    let f = |k: &str| m.get(k).and_then(serde_json::Value::as_f64).map(|x| x as f32).ok_or(format!("sampling {k} must be a number"));
    let top_k = m.get("top_k").and_then(serde_json::Value::as_i64).and_then(|k| i32::try_from(k).ok()).ok_or("sampling top_k must be an integer")?;
    let seed = m.get("seed").and_then(serde_json::Value::as_u64).ok_or("sampling seed must be an unsigned integer")?;
    let (temperature, top_p, min_p) = (f("temperature")?, f("top_p")?, f("min_p")?);
    if !(temperature >= 0.0 && temperature.is_finite()) || !(top_p > 0.0 && top_p <= 1.0) || !(0.0..=1.0).contains(&min_p) || top_k == 0 {
        return Err("sampling temperature, top_p, top_k or min_p out of range".into());
    }
    if temperature < 1e-6 {
        return Ok(RowSampling { temperature: 1.0, top_p, top_k: 1, min_p, seed });
    }
    Ok(RowSampling { temperature, top_p, top_k, min_p, seed })
}

/// A submit line's `extras` object: known fields only, each optional, SGLang's ranges.
fn parse_extras(v: &serde_json::Value, vocab: usize) -> std::result::Result<RowExtras, String> {
    let m = v.as_object().ok_or("extras must be an object")?;
    let known = ["frequency_penalty", "presence_penalty", "repetition_penalty", "logit_bias", "logprobs"];
    if let Some(k) = m.keys().find(|k| !known.contains(&k.as_str())) {
        return Err(format!("unknown extras field {k}"));
    }
    let f = |k: &str, default: f32| match m.get(k) {
        None => Ok(default),
        Some(v) => v.as_f64().map(|x| x as f32).filter(|x| x.is_finite()).ok_or(format!("extras {k} must be a number")),
    };
    let mut x = RowExtras {
        frequency_penalty: f("frequency_penalty", 0.0)?,
        presence_penalty: f("presence_penalty", 0.0)?,
        repetition_penalty: f("repetition_penalty", 1.0)?,
        ..RowExtras::default()
    };
    if !(-2.0..=2.0).contains(&x.frequency_penalty) || !(-2.0..=2.0).contains(&x.presence_penalty) || !(x.repetition_penalty > 0.0 && x.repetition_penalty <= 2.0) {
        return Err("extras penalties out of range".into());
    }
    if let Some(bias) = m.get("logit_bias") {
        for pair in bias.as_array().ok_or("logit_bias must be a list")? {
            match pair.as_array().map(Vec::as_slice) {
                Some([t, b]) => {
                    let t = t.as_u64().filter(|&t| (t as usize) < vocab).ok_or("a logit_bias id outside the vocabulary")?;
                    let b = b.as_f64().filter(|b| b.is_finite()).ok_or("a logit_bias value must be a number")?;
                    x.logit_bias.push((t as u32, b as f32));
                }
                _ => return Err("logit_bias entries are [id, bias]".into()),
            }
        }
    }
    if let Some(k) = m.get("logprobs") {
        k.as_u64().filter(|&k| k as usize <= super::TOP_LOGPROBS).ok_or("extras logprobs must be at most 20")?;
        x.logprobs = true;
    }
    Ok(x)
}

/// One base64 bitmask row (little-endian u32 words, [`MASK_WORDS`] of them; xgrammar's layout).
fn parse_mask(v: &serde_json::Value) -> std::result::Result<Arc<[u32]>, String> {
    use base64::Engine;
    let text = v.as_str().ok_or("a mask row is a base64 string")?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(text).map_err(|_| "a mask row is not base64")?;
    if bytes.len() != MASK_WORDS * 4 {
        return Err("a mask row has the wrong width".into());
    }
    Ok(bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("word"))).collect())
}

/// Parses one front-end line. A malformed line is an error (the loop stops); a submission whose values this
/// worker does not serve is refused alone ([`Op::Refuse`]).
///
/// A request takes the greedy sampler when it has no `sampling` object, or top-k 1 and no logit edits (its
/// logprobs, if asked, are then the greedy sampler's, as in SGLang's all-greedy batch); every other request
/// takes the row sampler. `extras`, `min_new_tokens` and `grammar` without a `sampling` object are served as
/// the front end's greedy form (temperature 1, top-k 1).
pub fn parse_op(line: &str, vocab: usize) -> std::result::Result<Op, String> {
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("front-end line: {e}"))?;
    let key = || v["key"].as_u64().ok_or_else(|| "a line without its key".to_string());
    match v["op"].as_str() {
        Some("submit") => {
            let key = key()?;
            let refuse = |why: String| Ok(Op::Refuse(key, why));
            let tokens = |ids: &serde_json::Value| {
                ids.as_array()?.iter().map(|t| t.as_i64().filter(|&t| t >= 0 && (t as usize) < vocab)).collect::<Option<Vec<i64>>>()
            };
            let Some(ids) = tokens(&v["input_ids"]).filter(|ids| !ids.is_empty()) else {
                return refuse("input_ids must be ids of the vocabulary".into());
            };
            let Some(max_out) = v["max_new_tokens"].as_u64().filter(|&m| m >= 1) else {
                return refuse("max_new_tokens must be at least 1".into());
            };
            let max_out = max_out as usize;
            let stop = match v.get("stop_token_ids") {
                None => Vec::new(),
                Some(s) => match tokens(s) {
                    Some(stop) => stop,
                    None => return refuse("a stop id outside the vocabulary".into()),
                },
            };
            // The prefix-cache namespace the request shares pages in.
            let salt = match v.get("cache_salt") {
                None => None,
                Some(serde_json::Value::String(s)) => Some(s.clone()).filter(|s| !s.is_empty()),
                Some(_) => return refuse("cache_salt must be text".into()),
            };
            let min_new = match v.get("min_new_tokens") {
                None => 0,
                Some(m) => match m.as_u64().filter(|&m| m as usize <= max_out) {
                    Some(m) => m as usize,
                    None => return refuse("min_new_tokens must be at most max_new_tokens".into()),
                },
            };
            let params = match v.get("sampling").map(parse_sampling).transpose() {
                Ok(p) => p,
                Err(why) => return refuse(why),
            };
            let extras = match v.get("extras").map(|x| parse_extras(x, vocab)).transpose() {
                Ok(x) => x.unwrap_or_default(),
                Err(why) => return refuse(why),
            };
            let grammar = match v.get("grammar").map(parse_mask).transpose() {
                Ok(g) => g,
                Err(why) => return refuse(why),
            };
            let logprobs = extras.logprobs;
            let edits = extras.penalized() || !extras.logit_bias.is_empty() || min_new > 0 || grammar.is_some();
            let greedy = RowSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 0 };
            let sampled = match params {
                None if !edits => None,
                Some(p) if p.top_k == 1 && !edits => None,
                p => Some(Sampling { params: p.unwrap_or(greedy), extras: Arc::new(extras), min_new, grammar }),
            };
            Ok(Op::Submit(NewReq { key, ids, max_out, stop, logprobs, sampled, salt }))
        }
        Some("cancel") => Ok(Op::Cancel(key()?)),
        Some("stop") => Ok(Op::Stop),
        Some("release") => Ok(Op::Release),
        Some("mask") => {
            let key = key()?;
            let epoch = v["epoch"].as_u64().ok_or("a mask line without its epoch")?;
            let cut = match v.get("cut") {
                None => None,
                Some(c) => Some(c.as_u64().ok_or("a mask line's cut is a row number")? as usize),
            };
            match v["rows"].as_array() {
                // One row: the request's next token; with MTP a row per verify row.
                Some(rows) if (1..=DRAFT_TOKENS).contains(&rows.len()) => {
                    Ok(Op::Mask { key, epoch, rows: rows.iter().map(parse_mask).collect::<std::result::Result<_, _>>()?, cut })
                }
                _ => Err(format!("a mask line has one row, or {DRAFT_TOKENS} with MTP")),
            }
        }
        Some("flush") => match v.get("tier").and_then(|t| t.as_str()) {
            None | Some("device") => Ok(Op::Flush),
            Some("host") => Ok(Op::FlushTiers { device: false, host: true }),
            Some("all") => Ok(Op::FlushTiers { device: true, host: true }),
            Some(other) => Err(format!("a flush of tier {other:?}: device, host or all")),
        },
        other => Err(format!("unknown front-end op {other:?}")),
    }
}

impl ServeSched {
    /// MTP: what the accept step takes of each request of a verify (`verify`, in order): its chain and
    /// distribution ([`accept_req`]), whether it wants logprobs, and its logit edits row by row as if the drafts
    /// before the row were committed: row `j`'s stop mask while the output so far plus `j` is below
    /// `min_new_tokens`, its grammar mask from the request's mask line, the bias on every row, and the penalties
    /// (row 0 records the committed tokens not yet recorded in the request's slot; the rows after record the
    /// drafts in the scratch slot of the request's place among the step's penalized requests). Called once per
    /// verify step (it records the committed tokens).
    pub fn accept_reqs(&mut self, verify: &[VerifyReq]) -> Result<Vec<super::accept::AcceptReq>> {
        let scratch_base = Self::penalty_slots(self.max_running) as u32;
        let mut scratch = 0u32;
        let mut out = Vec::with_capacity(verify.len());
        for v in verify {
            let mut a = accept_req(self.req(v.req)?, v);
            let q = self.reqs[v.req].as_mut().ok_or_else(|| err("a verify row of an empty slot"))?;
            // A finished or cancelled request's rows are dropped: no edits, no logprobs.
            if q.finish.is_some() || q.cancelled {
                out.push(a);
                continue;
            }
            a.logprobs = q.new.logprobs;
            let Some(s) = q.new.sampled.as_ref().filter(|s| s.edits()) else {
                out.push(a);
                continue;
            };
            let penalty = if s.extras.penalized() {
                let reset = q.penalty_slot.is_none();
                let p = match q.penalty_slot {
                    Some(p) => p,
                    None => self.penalty_free.pop().ok_or_else(|| err("no free penalty slot"))?,
                };
                q.penalty_slot = Some(p);
                let committed = q.out[q.recorded..].iter().map(|&t| t as u32).collect();
                q.recorded = q.out.len();
                Some(PenaltyStep { slot: p, reset, committed })
            } else {
                None
            };
            let stops: Vec<u32> = q.new.stop.iter().map(|&t| t as u32).collect();
            for j in 0..DRAFT_TOKENS {
                let grammar = match &s.grammar {
                    None => None,
                    Some(_) => Some(
                        if j == 0 { q.mask.clone() } else { q.draft_masks.get(j - 1).cloned() }
                            .ok_or_else(|| err(format!("constrained request {} verified without the mask of its row {j}", q.new.key)))?,
                    ),
                };
                a.edits.push(RowRequest {
                    row: j as u32,
                    sampling: s.params,
                    position: (v.position + 1 + j) as u64,
                    extras: s.extras.clone(),
                    penalty: if j == 0 { penalty.clone() } else { None },
                    masked: if q.out.len() + j < s.min_new { stops.clone() } else { Vec::new() },
                    grammar,
                });
            }
            if let Some(p) = &penalty {
                let rows = (1..DRAFT_TOKENS).map(|j| (j as u32, v.tokens[j] as u32)).collect();
                a.draft_penalties = Some(DraftPenalties { from: p.slot, scratch: scratch_base + scratch, extras: s.extras.clone(), rows });
                scratch += 1;
            }
            out.push(a);
        }
        Ok(out)
    }
}

/// The greedy sampler's form of a row sampler decision (logprob bits, top ids and bits; none when not asked).
/// MTP: what the accept step takes of a verifying request: its chain, and for a request with a distribution
/// its temperature, top-k (none: SGLang's `TOP_K_ALL`), top-p and min-p with its seeded coins at the verified
/// position.
fn accept_req(q: &ServeReq, v: &VerifyReq) -> super::accept::AcceptReq {
    use super::accept::{seeded_coins, AcceptSampling, TOP_K_ALL};
    let sampling = q.new.sampled.as_ref().map(|s| {
        let (coins, final_coin) = seeded_coins(s.params.seed, v.position as u64);
        let top_k = if s.params.top_k <= 0 { TOP_K_ALL } else { s.params.top_k };
        AcceptSampling { temperature: s.params.temperature, top_k, top_p: s.params.top_p, min_p: s.params.min_p, coins, final_coin }
    });
    super::accept::AcceptReq { candidates: v.tokens, sampling, ..super::accept::AcceptReq::default() }
}

fn sampled_of(d: &RowDecision) -> Sampled {
    match &d.logprob {
        Some((lp, top)) => Sampled { id: i64::from(d.token), chosen_bits: lp.to_bits(), top: top.iter().map(|&(t, v)| (i64::from(t), v.to_bits())).collect() },
        None => Sampled { id: i64::from(d.token), chosen_bits: 0, top: Vec::new() },
    }
}

/// The JSON of one item: `[key, token, done]`, `[key, token, done, [lp, [[id, lp], ..]]]`, or for a stop
/// id `[key, token, true, "stop"]` / `[key, token, true, "stop", [lp, ..]]`. Logprobs are the f32 values
/// written as JSON doubles (exact); the -inf of a token a mask removed, which JSON cannot hold, is the lowest
/// finite f32, as SGLang clamps it.
pub fn item_json(i: &Item) -> serde_json::Value {
    use serde_json::json;
    let lp = |bits: u32| match f32::from_bits(bits) {
        f32::NEG_INFINITY => f64::from(f32::MIN),
        v => f64::from(v),
    };
    let tail = i.logprob.as_ref().map(|(c, top)| json!([lp(*c), top.iter().map(|&(id, b)| json!([id, lp(b)])).collect::<Vec<_>>()]));
    match (i.stop, tail) {
        (true, None) => json!([i.key, i.token, true, "stop"]),
        (true, Some(t)) => json!([i.key, i.token, true, "stop", t]),
        (false, None) => json!([i.key, i.token, i.done]),
        (false, Some(t)) => json!([i.key, i.token, i.done, t]),
    }
}

/// Submissions held in waves: each waits until every rank has its wave's `release` line.
#[derive(Clone, Debug, Default)]
pub struct Waves {
    released: u64,
    /// (wave: the release lines before it, the submission), in arrival order.
    waiting: VecDeque<(u64, NewReq)>,
}

impl Waves {
    /// Holds a submission in the current wave.
    pub fn hold(&mut self, r: NewReq) {
        self.waiting.push_back((self.released, r));
    }

    /// A `release` line: the current wave is complete.
    pub fn release(&mut self) {
        self.released += 1;
    }

    /// The release lines received.
    pub fn released(&self) -> u64 {
        self.released
    }

    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    /// The held submissions of the waves every rank has released (`everywhere`: the least release count
    /// over the ranks), in arrival order.
    pub fn due(&mut self, everywhere: u64) -> Vec<NewReq> {
        let n = self.waiting.iter().take_while(|(w, _)| *w < everywhere).count();
        self.waiting.drain(..n).map(|(_, r)| r).collect()
    }

    /// Drops the held submission of `key`; false when none is held.
    pub fn cancel(&mut self, key: u64) -> bool {
        let before = self.waiting.len();
        self.waiting.retain(|(_, r)| r.key != key);
        self.waiting.len() != before
    }

    /// Every held submission (the service stops).
    pub fn drain(&mut self) -> Vec<NewReq> {
        self.waiting.drain(..).map(|(_, r)| r).collect()
    }
}

/// The worker's settings.
#[derive(Clone, Debug)]
pub struct LoopConfig {
    /// Sleep between rounds in which no rank has work.
    pub idle_sleep: std::time::Duration,
    /// How long a rank with constrained requests waiting for their next mask waits for the masks before it
    /// plans without them (a late mask joins a later step).
    pub grammar_wait: std::time::Duration,
    /// The front end holds submissions in waves (`release` ends each): a submission waits until every rank
    /// has its wave's release, so every rank queues the wave at the same step and the plans do not depend
    /// on when the lines arrived.
    pub hold: bool,
    /// The steps timed part by part ([`LoopReport::step_log`]), from the first on; 0: none.
    pub step_log: usize,
    /// The rank has a host tier: it sends a `tiers` event with the tier's counts whenever they changed.
    pub tiers: bool,
}

/// What the loop did.
#[derive(Clone, Debug, Default)]
pub struct LoopReport {
    pub rounds: usize,
    pub steps: usize,
    pub served: usize,
    pub refused: usize,
    /// Logits rows with a non-finite value (counted by the step).
    pub nonfinite: usize,
    /// The steps' wall time on this rank, from the exchange to the applied results, by kind: `extend`,
    /// `eager decode bN` and `idle eager` (a step some rank extends in), `graph bK` (a decode step on the
    /// graph of key K, this rank's rows or none).
    pub step_ms: BTreeMap<String, StepTime>,
    /// The steps that took longer than [`SLOW_STEP_MS`]: (wall-clock end in Unix seconds, kind, ms), the
    /// first [`SLOW_STEPS_KEPT`] of them (a host stall shows up here next to the host's own samples).
    pub slow_steps: Vec<(f64, String, f64)>,
    /// The first [`LoopConfig::step_log`] steps, one entry each: the kind, this rank's rows and every rank's,
    /// the milliseconds since the step before ended and of the step, its parts ([`super::s5::StepClock`]),
    /// the CUDA runtime calls this thread made in it by name (calls, milliseconds) and the environment
    /// allocator's (allocations, their milliseconds, the frees').
    pub step_log: Vec<serde_json::Value>,
    /// Rows the row sampler took, and the rows it could not sample (their requests failed).
    pub rows_sampled: usize,
    pub row_failures: usize,
    /// Rounds that waited for grammar masks, their total wait, the waits that ran out, and mask lines
    /// dropped (the request was gone or the line stale).
    pub grammar_waits: usize,
    pub grammar_wait_ms: f64,
    pub grammar_late: usize,
    pub masks_dropped: usize,
}

/// A step slower than this is listed in [`LoopReport::slow_steps`] (the longest extend step of a clean
/// run takes about 2.5 s).
pub const SLOW_STEP_MS: f64 = 5000.0;
/// At most this many slow steps are listed.
pub const SLOW_STEPS_KEPT: usize = 256;

impl LoopReport {
    fn step_done(&mut self, kind: String, ms: f64) {
        if ms > SLOW_STEP_MS && self.slow_steps.len() < SLOW_STEPS_KEPT {
            let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
            self.slow_steps.push(((now * 1000.0).round() / 1000.0, kind.clone(), ms.round()));
        }
        self.step_ms.entry(kind).or_default().add(ms);
    }
}

/// The wall time of one kind of step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StepTime {
    pub n: u64,
    pub sum_ms: f64,
    pub max_ms: f64,
}

impl StepTime {
    fn add(&mut self, ms: f64) {
        self.n += 1;
        self.sum_ms += ms;
        self.max_ms = self.max_ms.max(ms);
    }

    pub fn json(&self) -> serde_json::Value {
        let mean = if self.n == 0 { 0.0 } else { self.sum_ms / self.n as f64 };
        serde_json::json!({"n": self.n, "mean_ms": (mean * 1000.0).round() / 1000.0, "max_ms": (self.max_ms * 1000.0).round() / 1000.0,
               "sum_ms": self.sum_ms.round()})
    }
}

/// What the loop keeps between front-end lines.
struct Inbox<'a> {
    hold: bool,
    sched: &'a mut ServeSched,
    waves: &'a mut Waves,
    /// Requests that end without entering the rank, retired at once: (key, why).
    failed: &'a mut Vec<(u64, String)>,
    /// Submissions this rank did not take ([`Op::Refuse`]): each gets a `refused` event.
    refused: &'a mut Vec<(u64, String)>,
    rep: &'a mut LoopReport,
    stopping: &'a mut bool,
    /// A `flush` line came, for (the device tier, the host tier): the rank answers it.
    flush: &'a mut Option<(bool, bool)>,
}

impl Inbox<'_> {
    fn take(&mut self, line: &str, vocab: usize) -> Result<()> {
        match parse_op(line, vocab).map_err(err)? {
            Op::Submit(r) if self.hold => self.waves.hold(r),
            Op::Submit(r) => {
                let key = r.key;
                if let Err(e) = self.sched.submit(r) {
                    self.failed.push((key, e.to_string()));
                }
            }
            Op::Release => self.waves.release(),
            Op::Refuse(key, why) => {
                self.rep.refused += 1;
                self.refused.push((key, why));
            }
            Op::Cancel(key) if self.waves.cancel(key) => self.failed.push((key, "cancelled before its wave was released".into())),
            Op::Cancel(key) => self.sched.cancel(key),
            Op::Mask { key, epoch, rows, cut } => {
                if !self.sched.mask(key, epoch as usize, rows, cut)? {
                    self.rep.masks_dropped += 1;
                }
            }
            Op::Stop => *self.stopping = true,
            Op::Flush => *self.flush = Some((true, false)),
            Op::FlushTiers { device, host } => *self.flush = Some((device, host)),
        }
        Ok(())
    }
}

fn emit(out: &mut dyn std::io::Write, v: &serde_json::Value) -> Result<()> {
    let mut line = serde_json::to_vec(v).map_err(|e| err(format!("event json: {e}")))?;
    line.push(b'\n');
    out.write_all(&line).and_then(|_| out.flush()).map_err(|e| err(format!("write an event: {e}")))
}

/// [`ServeSched::load_line`]'s lookups: prompt tokens looked up, and of them those found on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lookups {
    pub queried_tokens: usize,
    pub hit_tokens: usize,
}

/// See [`ServeSched::load_line`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadLine {
    pub running: usize,
    pub kv_used: usize,
    pub lookups: Lookups,
}

/// The CUDA calls of one logged step.
struct StepWatch {
    calls: mimo26f_kernels::host::observation::Observation,
    env: (u64, u64, u64),
    between_ms: f64,
}

impl StepWatch {
    fn start(between_ms: f64) -> Result<StepWatch> {
        let calls = mimo26f_kernels::host::observation::Observation::begin().map_err(|e| err(e.to_string()))?;
        Ok(StepWatch { calls, env: super::cuda::env_allocations(), between_ms })
    }

    fn finish(self, ms: f64) -> Result<serde_json::Value> {
        let round = |ms: f64| (ms * 1000.0).round() / 1000.0;
        let seen = self.calls.finish().map_err(|e| err(e.to_string()))?;
        let cuda: serde_json::Map<String, serde_json::Value> = seen
            .entries()
            .filter(|(_, e)| e.calls > 0)
            .map(|(name, e)| (name.to_string(), serde_json::json!([e.calls, round(e.total_ns as f64 / 1e6)])))
            .collect();
        let env = super::cuda::env_allocations();
        Ok(serde_json::json!({"between_ms": round(self.between_ms), "ms": round(ms), "cuda": cuda,
                              "env": [env.0 - self.env.0, round((env.1 - self.env.1) as f64 / 1e6), round((env.2 - self.env.2) as f64 / 1e6)]}))
    }
}

/// The mode word of a prefill delayer's round ([`Ask`]), none of a step's.
const MODE_ASK: u64 = u64::from_le_bytes(*b"prefill?");

fn ask_header(step: usize, a: Ask) -> super::s5::Header {
    super::s5::Header {
        workload: 0,
        step: step as u64,
        mode: MODE_ASK,
        rows: u64::from(a.prefillable) | u64::from(a.below_watermark) << 1,
        bs: a.running as u64,
        seqs: a.max_prefill as u64,
        released: 0,
    }
}

fn ask_of(h: &super::s5::Header) -> Ask {
    Ask { prefillable: h.rows & 1 != 0, below_watermark: h.rows & 2 != 0, running: h.bs as usize, max_prefill: h.seqs as usize }
}

/// The serving loop of one rank: front-end lines from `ops`, events to `out`, every round in lockstep
/// with the other ranks through `ex`. Ends when every rank has been told to stop and holds no request.
///
/// With [`LoopConfig::hold`], submissions wait in arrival order with their wave (the number of `release`
/// lines before them). Each round's header carries the rank's release count; after the exchange every rank
/// queues the waves all ranks have released, in the same round, so the next plan sees them everywhere.
pub fn serve_loop<D: super::Device + super::Comm>(
    s5: &mut super::s5::S5Rank<'_, D>,
    ex: &mut super::s5::Exchange,
    sched: &mut ServeSched,
    ops: &std::sync::mpsc::Receiver<String>,
    out: &mut dyn std::io::Write,
    cfg: &LoopConfig,
) -> Result<LoopReport> {
    use super::s2::WORLD;
    use super::s5::{graph_key, host_meta_paged, Header, Row, MODE_DECODE, MODE_EXTEND, MODE_IDLE};
    use serde_json::json;
    let vocab = crate::mimo::layer0::VOCAB;
    let mtp = sched.mtp();
    if mtp != s5.mtp_on() {
        return Err(err("the scheduler and the rank disagree on MTP"));
    }
    let mut rep = LoopReport::default();
    let mut stopping = false;
    let mut failed: Vec<(u64, String)> = Vec::new();
    // The load line the front end has.
    let mut told = LoadLine::default();
    // Requests the row sampler failed this step: reported in the step event, retired when they leave.
    let mut row_failed: Vec<(u64, String)> = Vec::new();
    let mut waves = Waves::default();
    let mut step = 0usize;
    let mut step_end = std::time::Instant::now();
    // The last `tiers` event sent.
    let mut last_tiers: Option<serde_json::Value> = None;
    loop {
        let mut flush = None;
        let mut refused: Vec<(u64, String)> = Vec::new();
        {
            let mut inbox = Inbox {
                hold: cfg.hold,
                sched: &mut *sched,
                waves: &mut waves,
                failed: &mut failed,
                refused: &mut refused,
                rep: &mut rep,
                stopping: &mut stopping,
                flush: &mut flush,
            };
            loop {
                match ops.try_recv() {
                    Ok(line) => inbox.take(&line, vocab)?,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        *inbox.stopping = true;
                        break;
                    }
                }
            }
            // Constrained requests whose next mask has not come: wait for the masks up to the bound.
            if inbox.sched.awaiting_masks() > 0 && !*inbox.stopping {
                let t = std::time::Instant::now();
                let deadline = t + cfg.grammar_wait;
                while inbox.sched.awaiting_masks() > 0 {
                    let left = deadline.saturating_duration_since(std::time::Instant::now());
                    match ops.recv_timeout(left) {
                        Ok(line) => inbox.take(&line, vocab)?,
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            inbox.rep.grammar_late += 1;
                            break;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                            *inbox.stopping = true;
                            break;
                        }
                    }
                }
                inbox.rep.grammar_waits += 1;
                inbox.rep.grammar_wait_ms += t.elapsed().as_secs_f64() * 1000.0;
            }
        }
        for (key, why) in refused {
            emit(out, &json!({"event": "refused", "keys": [key], "reason": why}))?;
        }
        if let Some((device, host)) = flush {
            let done = if waves.is_empty() { sched.flush_tiers(device, host)? } else { None };
            emit(out, &match done {
                None => json!({"event": "flushed", "busy": true}),
                Some(Flushed::Copies(n)) => json!({"event": "flushed", "copies": n}),
                Some(Flushed::Tokens(n)) => json!({"event": "flushed", "tokens": n}),
            })?;
        }
        // The host tier's counts, when they changed (the first round: once the cache is built).
        if cfg.tiers {
            if let Some(t) = sched.tier_counts() {
                let ev = json!({"event": "tiers", "host": true, "disk": false,
                                "host_hit_tokens": t.host_hit_tokens, "host_backup_tokens": t.backup_tokens,
                                "disk_prefetched_tokens": 0, "disk_prefetch_unfulfilled_tokens": 0, "disk_backup_pages": 0,
                                "host_load_slot_full": t.skipped_no_slot});
                if last_tiers.as_ref() != Some(&ev) {
                    emit(out, &ev)?;
                    last_tiers = Some(ev);
                }
            }
        }
        if stopping {
            for k in sched.keys() {
                sched.cancel(k);
            }
            for r in waves.drain() {
                failed.push((r.key, "the service stopped before the request's wave was released".into()));
            }
        }
        // With the prefill delayer, a round of its own before the plan: may the ranks take new prompts?
        if let Some(ask) = sched.prefill_ask(step)? {
            let asks = ex.exchange(ask_header(step, ask))?;
            rep.rounds += 1;
            sched.prefill_verdict(&asks.iter().map(ask_of).collect::<Vec<_>>(), ex.rank());
        }
        let plan = sched.next(step)?;
        let (mode, rows, bs, seqs) = plan.header();
        // An MTP decode is a verify of four rows per request.
        let rows = if mtp && mode == MODE_DECODE { rows * super::s5::DRAFT_TOKENS } else { rows };
        let stop_flag = u64::from(stopping && mode == MODE_IDLE && sched.held() == 0 && waves.is_empty());
        let h = Header {
            workload: 0,
            step: step as u64,
            mode,
            rows: rows as u64,
            bs: bs as u64,
            seqs: if mode == MODE_IDLE { stop_flag } else { seqs as u64 },
            released: waves.released(),
        };
        let all = ex.exchange(h)?;
        rep.rounds += 1;
        // The waves every rank has released join the queue now (after this round's plan), on every rank.
        for r in waves.due(all.iter().map(|x| x.released).min().unwrap_or(0)) {
            let key = r.key;
            if let Err(e) = sched.submit(r) {
                failed.push((key, e.to_string()));
            }
        }
        let any_extend = all.iter().any(|x| x.mode == MODE_EXTEND);
        let any_decode = all.iter().any(|x| x.mode == MODE_DECODE);
        sched.arm_prefill_interval(any_extend);
        let mut items = Vec::new();
        if any_extend || any_decode {
            let t_step = std::time::Instant::now();
            let watch = if rep.step_log.len() < cfg.step_log {
                s5.clock.start();
                Some(StepWatch::start((t_step - step_end).as_secs_f64() * 1000.0)?)
            } else {
                None
            };
            let row_requests = sched.row_requests(&plan)?;
            s5.row_requests = row_requests.iter().map(|(_, r)| r.clone()).collect();
            s5.row_decisions.clear();
            let mark = s5.s2.l0.dev.alloc_mark();
            let sizes: [usize; WORLD] = std::array::from_fn(|r| all[r].rows as usize);
            let key = if any_extend { None } else { Some(graph_key(all.iter().map(|x| x.bs as usize).max().unwrap_or(0))?) };
            let rows_of = |s: &ServeSched| -> Result<Vec<Row>> {
                Ok(s.decode_rows(&plan)?
                    .into_iter()
                    .map(|(slot, token, position)| Row { token, position, base_page: 0, real: true, req: slot })
                    .collect())
            };
            let raw: [usize; WORLD] = std::array::from_fn(|i| all[i].bs as usize);
            let kind = match (&plan, key) {
                (Plan::Extend(_), _) => "extend".to_string(),
                (Plan::Decode(d), None) if mtp => format!("eager verify b{}", d.len()),
                (Plan::Decode(d), None) => format!("eager decode b{}", d.len()),
                (Plan::Idle, None) => "idle eager".to_string(),
                (_, Some(k)) if mtp => format!("verify graph b{k}"),
                (_, Some(k)) => format!("graph b{k}"),
            };
            let verify = if mtp { sched.verify_reqs(&plan)? } else { Vec::new() };
            // A graph verify with the draft graph: the verify, the accept step and the draft extend run chained,
            // read back once (their accepted runs and drafts).
            let mut chained = None;
            let (sampled, bad) = match (&plan, key) {
                (Plan::Decode(_), None) if mtp => {
                    s5.eager_verify_step(&verify, &sizes, &*sched)?;
                    (Vec::new(), 0)
                }
                (Plan::Decode(_), Some(k)) if mtp && s5.draft_graph_on() && !verify.is_empty() => {
                    let reqs = sched.accept_reqs(&verify)?;
                    chained = Some(s5.mtp_decode_graph(&verify, &reqs, k, &*sched)?);
                    (Vec::new(), 0)
                }
                (Plan::Decode(_), Some(k)) if mtp => {
                    s5.verify_graph_step(&verify, k, Some(&*sched))?;
                    (Vec::new(), 0)
                }
                (Plan::Idle, Some(k)) if mtp => {
                    s5.verify_graph_step(&[], k, Some(&*sched))?;
                    (Vec::new(), 0)
                }
                (Plan::Extend(s), None) => {
                    let mut ids = Vec::new();
                    let mut pieces = Vec::new();
                    for x in s {
                        let q = sched.req(x.req)?;
                        ids.extend_from_slice(&q.new.ids[x.start..x.start + x.len]);
                        pieces.push((x.req, x.start, x.len));
                    }
                    let meta = host_meta_paged(&pieces, 0, sched)?;
                    s5.extend_step(&ids, &meta, &sizes)?
                }
                (Plan::Decode(_), None) => {
                    let rows = rows_of(sched)?;
                    s5.eager_decode_step(&rows, &sizes, Some(sched))?
                }
                (Plan::Idle, None) => {
                    s5.idle_step(&sizes)?;
                    (Vec::new(), 0)
                }
                (Plan::Decode(_), Some(k)) => {
                    let rows = rows_of(sched)?;
                    s5.graph_step(&rows, k, &raw, Some(sched))?
                }
                (Plan::Idle, Some(k)) => s5.graph_step(&[], k, &raw, Some(sched))?,
                (Plan::Extend(_), Some(_)) => return Err(err("an extending rank in a graph step")),
            };
            rep.nonfinite += bad;
            let mut sampled = sampled;
            if !row_requests.is_empty() {
                let decisions = std::mem::take(&mut s5.row_decisions);
                if decisions.len() != row_requests.len() || !s5.row_requests.is_empty() {
                    return Err(err(format!("step {step}: the row sampler did not take its {} rows", row_requests.len())));
                }
                rep.rows_sampled += decisions.len();
                for ((key, r), d) in row_requests.iter().zip(decisions) {
                    match &d.failed {
                        Some(reason) => {
                            rep.row_failures += 1;
                            sched.fail(*key);
                            row_failed.push((*key, reason.clone()));
                        }
                        None => sampled[r.row as usize] = sampled_of(&d),
                    }
                }
            }
            items = match &plan {
                Plan::Extend(pieces) if mtp => {
                    // The draft extend over the step's prompt pieces: each piece's ids one row left, the prompt's
                    // next token last, or the token sampled at its last row for the piece that ends the prompt.
                    let (ids, select) = sched.draft_extend_input(pieces, &sampled)?;
                    let spans: Vec<(usize, usize, usize)> = pieces.iter().map(|x| (x.req, x.start, x.len)).collect();
                    let drafts = s5.draft_extend(&spans, ids, &select, &*sched)?;
                    for (x, d) in pieces.iter().zip(drafts) {
                        sched.set_drafts(x.req, d)?;
                    }
                    sched.apply(step, &plan, &sampled)?
                }
                Plan::Decode(_) if mtp => {
                    let (accepted, drafts) = match chained.take() {
                        Some(x) => x,
                        None => {
                            let reqs = sched.accept_reqs(&verify)?;
                            let accepted = s5.mtp_accept(&reqs)?;
                            // The draft extend over the verified rows: the accept step's predict, the logits at
                            // each request's last accepted row.
                            let ids: Vec<i64> = accepted.iter().flat_map(|a| a.predict.map(i64::from)).collect();
                            let select: Vec<usize> = accepted.iter().enumerate().map(|(i, a)| i * super::s5::DRAFT_TOKENS + a.correct).collect();
                            let spans: Vec<(usize, usize, usize)> = verify.iter().map(|v| (v.req, v.position, super::s5::DRAFT_TOKENS)).collect();
                            let drafts = s5.draft_extend(&spans, ids, &select, &*sched)?;
                            (accepted, drafts)
                        }
                    };
                    for (v, d) in verify.iter().zip(drafts) {
                        sched.set_drafts(v.req, d)?;
                    }
                    let (runs, logprobs): (Vec<Vec<i64>>, Vec<_>) = accepted.into_iter().map(|a| (a.tokens, a.logprobs)).unzip();
                    sched.apply_verify_logprobs(step, &plan, &runs, &logprobs)?
                }
                _ => sched.apply(step, &plan, &sampled)?,
            };
            s5.clock.lap("apply");
            s5.drain("eager");
            s5.s2.l0.dev.release_to(mark)?;
            s5.clock.lap("release");
            step_end = std::time::Instant::now();
            if let Some(w) = watch {
                let mut v = w.finish((step_end - t_step).as_secs_f64() * 1000.0)?;
                v["step"] = json!(step);
                v["kind"] = json!(kind);
                v["rows"] = json!(rows);
                v["all_rows"] = json!(sizes.iter().sum::<usize>());
                v["parts"] = s5.clock.finish().into();
                rep.step_log.push(v);
            }
            rep.steps += 1;
            rep.step_done(kind, t_step.elapsed().as_secs_f64() * 1000.0);
        }
        rep.served += items.iter().filter(|i| i.done).count();
        let retired = sched.take_retired();
        let awaiting = sched.take_awaiting();
        // The requests that joined on a cached prefix, before their first tokens.
        let hits = sched.take_hits();
        if !hits.is_empty() {
            emit(out, &json!({"event": "admitted", "keys": [], "cached": hits}))?;
        }
        if !items.is_empty() || !failed.is_empty() || !row_failed.is_empty() {
            let mut ev = json!({"event": "step", "epoch": step, "items": items.iter().map(item_json).collect::<Vec<_>>()});
            if !failed.is_empty() || !row_failed.is_empty() {
                ev["failed"] = json!(failed.iter().chain(&row_failed).map(|(k, w)| json!([k, w])).collect::<Vec<_>>());
            }
            if !awaiting.is_empty() {
                ev["drafts_of"] = json!(awaiting.iter().map(|k| json!([k, sched.drafts_of(*k)])).collect::<Vec<_>>());
            }
            emit(out, &ev)?;
        }
        row_failed.clear();
        let mut gone: Vec<u64> = retired;
        gone.extend(failed.drain(..).map(|(k, _)| k));
        if !gone.is_empty() {
            emit(out, &json!({"event": "retired", "keys": gone}))?;
        }
        // The rank's requests, pages in use and lookups, when requests joined or left or the cache changed.
        let line = sched.load_line();
        if line != told {
            emit(out, &json!({"event": "load", "running": line.running, "kv_used": line.kv_used, "queried_tokens": line.lookups.queried_tokens,
                              "hit_tokens": line.lookups.hit_tokens}))?;
            told = line;
        }
        if !any_extend && !any_decode {
            if all.iter().all(|x| x.mode == MODE_IDLE && x.seqs == 1) {
                emit(out, &json!({"event": "stopped"}))?;
                return Ok(rep);
            }
            std::thread::sleep(cfg.idle_sleep);
        }
        step += 1;
    }
}

#[cfg(test)]
#[path = "serve_cache_tests.rs"]
mod cache_tests;

#[cfg(test)]
#[path = "serve_mtp_tests.rs"]
mod mtp_tests;

#[cfg(test)]
#[path = "serve_interval_tests.rs"]
mod interval_tests;

#[cfg(test)]
#[path = "serve_delayer_tests.rs"]
mod delayer_tests;

#[cfg(test)]
#[path = "serve_order_tests.rs"]
mod order_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(id: i64) -> Sampled {
        Sampled { id, chosen_bits: 0, top: Vec::new() }
    }

    fn req(key: u64, n: usize, max_out: usize) -> NewReq {
        NewReq { key, ids: vec![5; n], max_out, stop: vec![7], logprobs: false, sampled: None, salt: None }
    }

    #[test]
    fn a_wave_joins_once_every_rank_has_its_release() {
        let mut w = Waves::default();
        w.hold(req(1, 5, 4));
        w.hold(req(2, 5, 4));
        w.release();
        w.hold(req(3, 5, 4));
        assert_eq!(w.released(), 1);
        assert!(w.due(0).is_empty(), "another rank has not seen the first release");
        assert_eq!(w.due(1).iter().map(|r| r.key).collect::<Vec<_>>(), vec![1, 2]);
        assert!(w.due(1).is_empty(), "the second wave is open");
        w.release();
        assert_eq!(w.due(2).iter().map(|r| r.key).collect::<Vec<_>>(), vec![3]);
        assert!(w.is_empty());
        w.hold(req(4, 5, 4));
        w.hold(req(5, 5, 4));
        assert!(w.cancel(4) && !w.cancel(4) && !w.cancel(9));
        assert_eq!(w.drain().iter().map(|r| r.key).collect::<Vec<_>>(), vec![5]);
        assert!(w.is_empty());
        assert_eq!(parse_op(r#"{"op":"release"}"#, 100), Ok(Op::Release));
    }

    #[test]
    fn a_cache_salt_names_the_requests_namespace() {
        let line = |salt: &str| format!(r#"{{"op":"submit","key":7,"input_ids":[1,2],"max_new_tokens":3{salt}}}"#);
        assert_eq!(submitted(&line(r#","cache_salt":"9f2c""#)).salt.as_deref(), Some("9f2c"));
        assert_eq!(submitted(&line(",\"cache_salt\":\"\"")), submitted(&line("")), "an empty salt is none");
        assert_eq!(parse_op(r#"{"op":"flush","tier":"device"}"#, 100), Ok(Op::Flush));
        assert_eq!(parse_op(r#"{"op":"flush"}"#, 100), Ok(Op::Flush));
        assert_eq!(parse_op(r#"{"op":"flush","tier":"host"}"#, 100), Ok(Op::FlushTiers { device: false, host: true }));
        assert_eq!(parse_op(r#"{"op":"flush","tier":"all"}"#, 100), Ok(Op::FlushTiers { device: true, host: true }));
        assert!(parse_op(r#"{"op":"flush","tier":"disk"}"#, 100).is_err());
        assert_eq!(parse_op(&line(r#","cache_salt":1"#), 100), Ok(Op::Refuse(7, "cache_salt must be text".into())));
    }

    const GREEDY_FORM: &str = r#""sampling":{"temperature":1.0,"top_p":1.0,"top_k":1,"min_p":0.0,"seed":0}"#;
    const SAMPLED: &str = r#""sampling":{"temperature":0.7,"top_p":0.9,"top_k":-1,"min_p":0.0,"seed":5}"#;

    fn submit(fields: &[&str]) -> String {
        let mut line = r#"{"op":"submit","key":7,"input_ids":[1,2],"max_new_tokens":3,"stop_token_ids":[9]"#.to_string();
        for f in fields {
            line.push(',');
            line.push_str(f);
        }
        line.push('}');
        line
    }

    fn submitted(line: &str) -> NewReq {
        match parse_op(line, 100) {
            Ok(Op::Submit(r)) => r,
            other => panic!("{line}: {other:?}"),
        }
    }

    fn mask_b64(words: &[u32]) -> String {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// Greedy requests stay on the greedy sampler (logprobs included); a distribution or any logit edit
    /// takes the row sampler; values outside SGLang's ranges refuse the request alone.
    #[test]
    fn requests_take_the_row_sampler_when_they_sample_or_edit_logits() {
        assert_eq!(submitted(&submit(&[])).sampled, None);
        let r = submitted(&submit(&[GREEDY_FORM, r#""extras":{"logprobs":3}"#]));
        assert_eq!((r.sampled, r.logprobs), (None, true));
        let zero = r#""sampling":{"temperature":0.0,"top_p":1.0,"top_k":-1,"min_p":0.0,"seed":4}"#;
        assert_eq!(submitted(&submit(&[zero])).sampled, None, "temperature 0 is greedy");
        let r = submitted(&submit(&[SAMPLED])).sampled.unwrap();
        assert_eq!((r.params.temperature, r.params.top_p, r.params.top_k, r.params.seed), (0.7, 0.9, -1, 5));
        assert_eq!((*r.extras == RowExtras::default(), r.min_new, r.grammar.is_none()), (true, 0, true));
        let r = submitted(&submit(&[GREEDY_FORM, r#""extras":{"frequency_penalty":0.5,"logit_bias":[[3,-1.5]],"logprobs":2}"#])).sampled.unwrap();
        assert_eq!((r.params.top_k, r.extras.frequency_penalty, r.extras.logit_bias.clone(), r.extras.logprobs), (1, 0.5, vec![(3, -1.5)], true));
        let r = submitted(&submit(&[r#""min_new_tokens":2"#])).sampled.unwrap();
        assert_eq!((r.params.temperature, r.params.top_k, r.min_new), (1.0, 1, 2), "min_new_tokens alone: the greedy form");
        let full = vec![u32::MAX; MASK_WORDS];
        let r = submitted(&submit(&[GREEDY_FORM, &format!(r#""grammar":"{}""#, mask_b64(&full))])).sampled.unwrap();
        assert_eq!(r.grammar.as_deref(), Some(&full[..]));
        for bad in [
            submit(&[r#""min_new_tokens":4"#]),
            submit(&[r#""sampling":{"temperature":0.7,"top_p":0.0,"top_k":-1,"min_p":0.0,"seed":5}"#]),
            submit(&[r#""sampling":{"temperature":0.7,"top_p":1.0,"top_k":0,"min_p":0.0,"seed":5}"#]),
            submit(&[r#""sampling":{"temperature":0.7,"top_p":1.0,"top_k":-1,"min_p":0.0}"#]),
            submit(&[SAMPLED, r#""extras":{"frequency_penalty":3.0}"#]),
            submit(&[SAMPLED, r#""extras":{"logit_bias":[[100,1.0]]}"#]),
            submit(&[SAMPLED, r#""extras":{"logprobs":21}"#]),
            submit(&[SAMPLED, r#""extras":{"top_logprobs":2}"#]),
            submit(&[SAMPLED, &format!(r#""grammar":"{}""#, mask_b64(&full[1..]))]),
            r#"{"op":"submit","key":7,"input_ids":[1,2],"max_new_tokens":3,"stop_token_ids":[100]}"#.to_string(),
        ] {
            assert!(matches!(parse_op(&bad, 100), Ok(Op::Refuse(7, _))), "{bad}");
        }
        let line = format!(r#"{{"op":"mask","key":7,"epoch":4,"rows":["{}"]}}"#, mask_b64(&full));
        assert_eq!(parse_op(&line, 100), Ok(Op::Mask { key: 7, epoch: 4, rows: vec![Arc::from(full.clone())], cut: None }));
        let four = format!(r#"{{"op":"mask","key":7,"epoch":4,"rows":["{0}","{0}","{0}","{0}"],"cut":2}}"#, mask_b64(&full));
        assert_eq!(parse_op(&four, 100), Ok(Op::Mask { key: 7, epoch: 4, rows: vec![Arc::from(full.clone()); 4], cut: Some(2) }), "with MTP a row per verify row");
        let five = format!(r#"{{"op":"mask","key":7,"epoch":4,"rows":["{0}","{0}","{0}","{0}","{0}"]}}"#, mask_b64(&full));
        assert!(parse_op(&five, 100).is_err());
    }

    fn sampling(extras: RowExtras, min_new: usize, grammar: Option<Arc<[u32]>>) -> Sampling {
        Sampling { params: RowSampling { temperature: 0.8, top_p: 1.0, top_k: -1, min_p: 0.0, seed: 3 }, extras: Arc::new(extras), min_new, grammar }
    }

    fn sampled_req(key: u64, n: usize, max_out: usize, s: Sampling) -> NewReq {
        NewReq { sampled: Some(s), ..req(key, n, max_out) }
    }

    #[test]
    fn row_requests_carry_positions_penalty_records_and_stop_masks() {
        let mut s = ServeSched::new(1000, 1000, 8);
        let pen = RowExtras { repetition_penalty: 1.2, ..RowExtras::default() };
        s.submit(req(1, 10, 4)).unwrap();
        s.submit(sampled_req(2, 6, 4, sampling(pen.clone(), 2, None))).unwrap();
        let p0 = s.next(0).unwrap();
        let rows = s.row_requests(&p0).unwrap();
        assert_eq!(rows.len(), 1, "the greedy request stays on the greedy sampler");
        let (key, r) = &rows[0];
        assert_eq!((*key, r.row, r.position), (2, 1, 6));
        assert_eq!(r.penalty, Some(PenaltyStep { slot: 0, reset: true, committed: vec![] }));
        assert_eq!(r.masked, vec![7], "no token out, two required");
        s.apply(0, &p0, &[tok(11), tok(12)]).unwrap();
        let p1 = s.next(1).unwrap();
        let rows = s.row_requests(&p1).unwrap();
        assert_eq!((rows[0].1.row, rows[0].1.position), (1, 7));
        assert_eq!(rows[0].1.penalty, Some(PenaltyStep { slot: 0, reset: false, committed: vec![12] }));
        assert_eq!(rows[0].1.masked, vec![7], "one token out");
        s.apply(1, &p1, &[tok(13), tok(14)]).unwrap();
        let p2 = s.next(2).unwrap();
        let rows = s.row_requests(&p2).unwrap();
        assert!(rows[0].1.masked.is_empty(), "two tokens out");
        assert_eq!(rows[0].1.penalty.as_ref().unwrap().committed, vec![14]);
        // The slot is free again once the request leaves, and cleared for the next one.
        s.cancel(2);
        s.apply(2, &p2, &[tok(15), tok(16)]).unwrap();
        s.submit(sampled_req(3, 6, 4, sampling(pen, 0, None))).unwrap();
        let p3 = s.next(3).unwrap();
        assert_eq!(s.take_retired(), vec![2]);
        let rows = s.row_requests(&p3).unwrap();
        assert_eq!((rows[0].0, rows[0].1.penalty.clone()), (3, Some(PenaltyStep { slot: 0, reset: true, committed: vec![] })));
        assert_eq!(ServeSched::penalty_slots(8), 9);
    }

    #[test]
    fn a_constrained_request_waits_for_its_next_mask() {
        let full: Arc<[u32]> = Arc::from(vec![u32::MAX; MASK_WORDS]);
        let mut s = ServeSched::new(1000, 1000, 8);
        s.submit(req(1, 10, 4)).unwrap();
        s.submit(sampled_req(2, 6, 4, sampling(RowExtras::default(), 0, Some(full.clone())))).unwrap();
        let p0 = s.next(0).unwrap();
        let rows = s.row_requests(&p0).unwrap();
        assert_eq!(rows[0].1.grammar.as_deref(), Some(&full[..]));
        s.apply(0, &p0, &[tok(11), tok(12)]).unwrap();
        assert_eq!(s.take_awaiting(), vec![2]);
        assert_eq!(s.awaiting_masks(), 1);
        // Without its mask the request is left out of the decode.
        let p1 = s.next(1).unwrap();
        assert_eq!(s.plan_keys(&p1), vec![1]);
        s.apply(1, &p1, &[tok(13)]).unwrap();
        // A stale or unknown mask is dropped; the mask answering step 0 is taken once.
        assert!(!s.mask(2, 1, vec![full.clone()], None).unwrap());
        assert!(!s.mask(9, 0, vec![full.clone()], None).unwrap());
        let next: Arc<[u32]> = Arc::from(vec![1u32; MASK_WORDS]);
        assert!(s.mask(2, 0, vec![next.clone(); 4], None).is_err(), "four rows without MTP");
        assert!(s.mask(2, 0, vec![next.clone()], None).unwrap());
        assert!(!s.mask(2, 0, vec![next.clone()], None).unwrap());
        assert_eq!(s.awaiting_masks(), 0);
        let p2 = s.next(2).unwrap();
        assert_eq!(s.plan_keys(&p2), vec![1, 2]);
        let rows = s.row_requests(&p2).unwrap();
        assert_eq!((rows[0].1.row, rows[0].1.grammar.as_deref()), (1, Some(&next[..])));
        // The last token ends the request: it waits for nothing; a cancelled one does not hold the wait.
        let items = s.apply(2, &p2, &[tok(15), tok(16)]).unwrap();
        assert_eq!(items.iter().map(|i| (i.key, i.done)).collect::<Vec<_>>(), vec![(1, false), (2, false)]);
        assert_eq!(s.take_awaiting(), vec![2]);
        s.cancel(2);
        assert_eq!(s.awaiting_masks(), 0);
        assert!(!s.mask(2, 2, vec![next], None).unwrap(), "a cancelled request takes no mask");
    }

    #[test]
    fn a_failed_row_ends_its_request_alone() {
        let mut s = ServeSched::new(1000, 1000, 8);
        s.submit(req(1, 10, 4)).unwrap();
        s.submit(sampled_req(2, 6, 4, sampling(RowExtras::default(), 0, None))).unwrap();
        let p0 = s.next(0).unwrap();
        assert_eq!(s.row_requests(&p0).unwrap().len(), 1);
        s.fail(2);
        let items = s.apply(0, &p0, &[tok(11), tok(12)]).unwrap();
        assert_eq!(items.iter().map(|i| i.key).collect::<Vec<_>>(), vec![1]);
        let p1 = s.next(1).unwrap();
        assert_eq!(s.plan_keys(&p1), vec![1]);
        assert_eq!(s.take_retired(), vec![2]);
        assert!(s.row_requests(&p1).unwrap().is_empty());
    }

    #[test]
    fn row_decisions_take_the_greedy_samplers_form() {
        let d = RowDecision { token: 9, logprob: Some((-0.5, vec![(9, -0.5), (4, -1.25)])), failed: None };
        assert_eq!(sampled_of(&d), Sampled { id: 9, chosen_bits: (-0.5f32).to_bits(), top: vec![(9, (-0.5f32).to_bits()), (4, (-1.25f32).to_bits())] });
        let d = RowDecision { token: 3, logprob: None, failed: None };
        assert_eq!(sampled_of(&d), Sampled { id: 3, chosen_bits: 0, top: Vec::new() });
        // A masked token's -inf alternative stays a number the front end reads.
        let top = vec![(9, (-0.5f32).to_bits()), (4, f32::NEG_INFINITY.to_bits())];
        let item = Item { key: 7, token: 9, done: false, stop: false, logprob: Some(((-0.5f32).to_bits(), top)) };
        assert_eq!(item_json(&item), serde_json::json!([7, 9, false, [-0.5, [[9, -0.5], [4, f64::from(f32::MIN)]]]]));
    }

    #[test]
    fn pages_are_taken_lowest_first() {
        let mut a = PageAlloc::new(5);
        assert_eq!((a.capacity(), a.alloc(), a.alloc(), a.alloc()), (4, Some(1), Some(2), Some(3)));
        a.free(2);
        a.free(0);
        assert_eq!((a.free_pages(), a.alloc(), a.alloc(), a.alloc()), (2, Some(2), Some(4), None));
    }

    #[test]
    #[should_panic(expected = "freed twice")]
    fn a_page_is_freed_once() {
        let mut a = PageAlloc::new(5);
        let p = a.alloc().unwrap();
        a.free(p);
        a.free(p);
    }

    #[test]
    fn step_times_count_sum_and_keep_the_longest() {
        let mut rep = LoopReport::default();
        rep.step_done("extend".into(), 2400.0);
        rep.step_done("extend".into(), 25_000.4);
        assert_eq!(rep.step_ms["extend"].n, 2);
        assert_eq!(rep.slow_steps.len(), 1);
        assert_eq!((rep.slow_steps[0].1.as_str(), rep.slow_steps[0].2), ("extend", 25_000.0));
        assert!(rep.slow_steps[0].0 > 1.7e9);
        let mut t = StepTime::default();
        assert_eq!(t.json(), serde_json::json!({"n": 0, "mean_ms": 0.0, "max_ms": 0.0, "sum_ms": 0.0}));
        t.add(2.5);
        t.add(10.0);
        t.add(0.5);
        assert_eq!(t, StepTime { n: 3, sum_ms: 13.0, max_ms: 10.0 });
        assert_eq!(t.json(), serde_json::json!({"n": 3, "mean_ms": 4.333, "max_ms": 10.0, "sum_ms": 13.0}));
    }

    #[test]
    fn the_prefill_adder_matches_the_harness_on_one_rank() {
        // The harness's case: 100 and 3000 tokens; the second is cut at 1920 and continues next step.
        let mut s = ServeSched::new(1000, 1000, 8);
        s.submit(req(10, 100, 4)).unwrap();
        s.submit(req(11, 3000, 4)).unwrap();
        let p = s.next(0).unwrap();
        assert_eq!(p, Plan::Extend(vec![Seq { req: 0, start: 0, len: 100 }, Seq { req: 1, start: 0, len: 1920 }]));
        let items = s.apply(0, &p, &[tok(7), tok(1)]).unwrap();
        assert_eq!(items.len(), 1, "the cut request's row is dropped");
        assert!(items[0].stop && items[0].done);
        let p = s.next(1).unwrap();
        assert_eq!(p, Plan::Extend(vec![Seq { req: 1, start: 1920, len: 1080 }]));
        s.apply(1, &p, &[tok(1)]).unwrap();
        assert_eq!(s.next(2).unwrap(), Plan::Decode(vec![1]), "request 0 stopped at step 0; step 1 was a prefill");
        assert_eq!(s.take_retired(), vec![10]);
    }

    #[test]
    fn a_stop_lags_one_decode_and_a_cap_does_not() {
        let mut s = ServeSched::new(100, 100, 8);
        s.submit(req(1, 10, 2)).unwrap();
        s.submit(req(2, 10, 9)).unwrap();
        let p = s.next(0).unwrap();
        s.apply(0, &p, &[tok(3), tok(3)]).unwrap();
        let p = s.next(1).unwrap();
        assert_eq!(p, Plan::Decode(vec![0, 1]));
        let items = s.apply(1, &p, &[tok(3), tok(7)]).unwrap();
        assert_eq!(items.iter().map(|i| (i.key, i.done, i.stop)).collect::<Vec<_>>(), vec![(1, true, false), (2, true, true)]);
        let p = s.next(2).unwrap();
        assert_eq!(p, Plan::Decode(vec![1]), "the capped request left, the stopped one lags once");
        assert!(s.apply(2, &p, &[tok(3)]).unwrap().is_empty(), "the lagging row sends nothing");
        assert_eq!(s.next(3).unwrap(), Plan::Idle);
        let mut r = s.take_retired();
        r.sort();
        assert_eq!(r, vec![1, 2]);
        assert_eq!(s.free_pages(), (99, 99), "every page came back");
    }

    #[test]
    fn a_cancelled_request_leaves_at_the_next_plan_from_any_state() {
        let mut s = ServeSched::new(100, 100, 8);
        s.submit(req(1, 3000, 4)).unwrap();
        s.submit(req(2, 10, 4)).unwrap();
        let p = s.next(0).unwrap();
        s.apply(0, &p, &[tok(1)]).unwrap();
        s.cancel(1);
        s.cancel(2);
        assert_eq!(s.next(1).unwrap(), Plan::Idle);
        let mut r = s.take_retired();
        r.sort();
        assert_eq!(r, vec![1, 2]);
        assert_eq!(s.free_pages(), (99, 99));
        assert!(!s.busy());
    }

    #[test]
    fn the_running_limit_keeps_requests_queued() {
        let mut s = ServeSched::new(1000, 1000, 2);
        for k in 0..3 {
            s.submit(req(k, 10, 4)).unwrap();
        }
        let p = s.next(0).unwrap();
        assert_eq!(s.plan_keys(&p), vec![0, 1]);
    }

    #[test]
    fn a_request_waits_while_its_pages_do_not_fit() {
        let mut s = ServeSched::new(4, 100, 8);
        s.submit(req(1, 200, 56)).unwrap();
        s.submit(req(2, 200, 56)).unwrap();
        let p = s.next(0).unwrap();
        assert_eq!(s.plan_keys(&p), vec![1], "two pages each; the pool holds three");
    }

    /// The harness's scheduler and this one, rank by rank, on one workload with arrivals, chunked prompts
    /// and stops (request i stops after `stops[i]` tokens, 0: runs to its cap): every step's plan must be
    /// the same, and so must the kept tokens.
    fn cross_check(lens: &[usize], caps: &[usize], stops: &[usize], arrive: &[usize]) -> usize {
        use super::super::s2::WORLD;
        use super::super::s4::{Prompt, S4Inputs};
        use super::super::s5::{Arrivals, RankSched, Workload};
        let n = lens.len();
        let inputs = S4Inputs {
            prompts: lens.iter().enumerate().map(|(i, &l)| Prompt { id: format!("p{i}"), owner: i % WORLD, ids: vec![5; l] }).collect(),
            stop_ids: vec![7],
            chunk: CHUNK,
            max_new_tokens: 256,
            prompts_sha256: String::new(),
        };
        let wl = Workload {
            name: "x".into(),
            serial: false,
            prompts: (0..n).collect(),
            max_out: caps.to_vec(),
            owner: (0..n).map(|i| (i * 3) % WORLD).collect(),
            arrive: arrive.to_vec(),
            need_eager: Vec::new(),
            need_graph: Vec::new(),
        };
        let mut harness: Vec<RankSched> = (0..WORLD).map(|r| RankSched::new(r, &wl, &inputs)).collect();
        let mut serve: Vec<ServeSched> = (0..WORLD).map(|_| ServeSched::new(4000, 4000, 8)).collect();
        let mut arrivals = Arrivals::new(&wl);
        let mut produced = vec![0usize; n];
        let token = |i: usize, produced: &[usize]| if stops[i] != 0 && produced[i] + 1 == stops[i] { 7 } else { 3 };
        let mut step = 0usize;
        let mut steps = 0usize;
        loop {
            for i in arrivals.due(step) {
                harness.iter_mut().for_each(|h| h.arrive(i));
                let owner = wl.owner[i];
                serve[owner].submit(NewReq { key: i as u64, ids: vec![5; lens[i]], max_out: caps[i], stop: vec![7], logprobs: false, sampled: None, salt: None }).unwrap();
            }
            let plans: Vec<Plan> = harness.iter_mut().map(|h| h.next(step)).collect();
            let mine: Vec<Plan> = serve.iter_mut().map(|s| s.next(step).unwrap()).collect();
            for r in 0..WORLD {
                let theirs: Vec<(u64, usize, usize)> = match &plans[r] {
                    Plan::Idle => Vec::new(),
                    Plan::Extend(s) => s.iter().map(|x| (x.req as u64, x.start, x.len)).collect(),
                    Plan::Decode(d) => d.iter().map(|&x| (x as u64, usize::MAX, 0)).collect(),
                };
                let ours: Vec<(u64, usize, usize)> = match &mine[r] {
                    Plan::Idle => Vec::new(),
                    Plan::Extend(s) => s.iter().map(|x| (serve[r].reqs[x.req].as_ref().unwrap().new.key, x.start, x.len)).collect(),
                    Plan::Decode(d) => d.iter().map(|&x| (serve[r].reqs[x].as_ref().unwrap().new.key, usize::MAX, 0)).collect(),
                };
                assert_eq!(ours, theirs, "step {step} rank {r}");
                assert_eq!(std::mem::discriminant(&mine[r]), std::mem::discriminant(&plans[r]), "step {step} rank {r}");
            }
            if plans.iter().all(|p| *p == Plan::Idle) {
                match arrivals.on_idle(step) {
                    Some(next) => {
                        step = next;
                        continue;
                    }
                    None => break,
                }
            }
            for r in 0..WORLD {
                let rows: Vec<usize> = match &plans[r] {
                    Plan::Idle => Vec::new(),
                    Plan::Extend(s) => s.iter().map(|x| x.req).collect(),
                    Plan::Decode(d) => d.clone(),
                };
                let toks: Vec<i64> = rows.iter().map(|&i| token(i, &produced)).collect();
                let kept = harness[r].apply(step, &plans[r], &toks, &|t| t == 7).unwrap();
                let sampled: Vec<Sampled> = toks.iter().map(|&t| tok(t)).collect();
                let items = serve[r].apply(step, &mine[r], &sampled).unwrap();
                let kept_keys: Vec<u64> = rows.iter().zip(&kept).filter(|(_, k)| **k).map(|(&i, _)| i as u64).collect();
                assert_eq!(items.iter().map(|i| i.key).collect::<Vec<_>>(), kept_keys, "step {step} rank {r}");
                for i in &items {
                    produced[i.key as usize] += 1;
                }
            }
            step += 1;
            steps += 1;
            assert!(steps < 100_000);
        }
        for (i, &p) in produced.iter().enumerate() {
            assert_eq!(p, if stops[i] != 0 { stops[i].min(caps[i]) } else { caps[i] }, "request {i}");
        }
        for s in &mut serve {
            let _ = s.next(step + 2).unwrap();
            assert_eq!(s.held(), 0);
            assert_eq!(s.free_pages(), (3999, 3999), "every page came back");
        }
        steps
    }

    #[test]
    fn plans_match_the_harness_scheduler() {
        // 24 requests on 8 ranks (3 each): short and chunked prompts, stops at the first token, later, or
        // none, arrivals spread out and bunched.
        let lens = [100, 3000, 5000, 200, 2048, 129, 4100, 700, 1, 2049, 127, 6000, 300, 300, 2200, 50, 8000, 900, 128, 1500, 2047, 64, 3333, 10];
        let caps = [20, 30, 8, 40, 16, 33, 25, 5, 12, 18, 9, 22, 30, 30, 14, 7, 11, 19, 28, 13, 21, 6, 17, 24];
        let stops = [0, 1, 3, 0, 16, 2, 0, 5, 1, 0, 4, 9, 0, 30, 2, 7, 0, 3, 1, 0, 6, 0, 8, 0];
        let arrive = [0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 5, 9, 9, 12, 12, 20, 20, 20, 40, 41, 42, 60, 200];
        assert!(cross_check(&lens, &caps, &stops, &arrive) > 50);
        // All at once.
        assert!(cross_check(&lens, &caps, &stops, &[0; 24]) > 20);
    }

    #[test]
    fn a_lagging_stop_keeps_the_decode_within_the_running_limit() {
        let mut s = ServeSched::new(1000, 1000, 2);
        s.submit(req(1, 10, 9)).unwrap();
        s.submit(req(2, 10, 9)).unwrap();
        let p = s.next(0).unwrap();
        s.apply(0, &p, &[tok(3), tok(3)]).unwrap();
        let p = s.next(1).unwrap();
        s.apply(1, &p, &[tok(7), tok(3)]).unwrap();
        s.submit(req(3, 10, 9)).unwrap();
        // Step 2: the stopped request may decode once more, so the new one waits.
        let p = s.next(2).unwrap();
        assert_eq!(s.plan_keys(&p), vec![1, 2]);
        let p = Plan::Decode(vec![0, 1]);
        s.apply(2, &p, &[tok(3), tok(3)]).unwrap();
        let p = s.next(3).unwrap();
        assert_eq!(s.plan_keys(&p), vec![3], "then it joins");
    }

    #[test]
    fn sliding_window_pages_follow_the_window() {
        let mut s = ServeSched::new(100, 100, 8);
        s.submit(req(1, 300, 300)).unwrap();
        let p = s.next(0).unwrap();
        assert_eq!(s.pages(0).1, [1, 2, 3]);
        s.apply(0, &p, &[tok(3)]).unwrap();
        // The next query is at 300: keys 172..=300, logical pages 1 and 2; page 0 is freed.
        assert_eq!(s.pages(0).1, [0, 2, 3]);
        for step in 1..90 {
            let p = s.next(step).unwrap();
            s.apply(step, &p, &[tok(3)]).unwrap();
        }
        // 300 + 89 tokens: the next query at 389 reads keys 261..=389, pages 2 and 3.
        let live: Vec<usize> = (0..4).filter(|&i| s.pages(0).1[i] != 0).collect();
        assert_eq!(live, vec![2, 3]);
        assert_eq!(s.free_pages().1, 97);
    }

    /// With the test hooks the report lists every finished request's output by key and prompt digest; a
    /// request cancelled before it finished is not listed.
    #[test]
    fn the_test_hooks_log_every_finished_output() {
        let mut s = ServeSched::new(100, 100, 8).with_test_hooks();
        s.submit(req(1, 10, 2)).unwrap();
        s.submit(req(2, 3, 9)).unwrap();
        s.submit(req(3, 4, 9)).unwrap();
        let p = s.next(0).unwrap();
        s.apply(0, &p, &[tok(3), tok(7), tok(4)]).unwrap();
        s.cancel(3);
        let p = s.next(1).unwrap();
        assert_eq!(p, Plan::Decode(vec![0, 1]), "the stopped request decodes once more");
        s.apply(1, &p, &[tok(5), tok(6)]).unwrap();
        assert_eq!(s.next(2).unwrap(), Plan::Idle);
        let o = s.outputs_json();
        let got: Vec<(u64, usize, String, Vec<i64>, String)> = o
            .as_array()
            .unwrap()
            .iter()
            .map(|x| (x["key"].as_u64().unwrap(), x["prompt_len"].as_u64().unwrap() as usize, x["prompt_sha"].as_str().unwrap().to_string(),
                      serde_json::from_value(x["out"].clone()).unwrap(), x["finish"].as_str().unwrap().to_string()))
            .collect();
        assert_eq!(got.len(), 2, "{o}");
        assert!(got.contains(&(1, 10, prompt_digest(&[5; 10]), vec![3, 5], "length".into())));
        assert!(got.contains(&(2, 3, prompt_digest(&[5; 3]), vec![7], "stop".into())));
        // The judge (p5d-serve-judge.py) computes the same digest: sha256 over the ids as little-endian u32.
        assert_eq!(prompt_digest(&[5; 10]), "14c3647e6bb009f0");
        assert_eq!(prompt_digest(&[151644, 8948, 198]), "8e688a942e681135");
        assert!(ServeSched::new(1, 1, 1).outputs_json().is_null());
        assert!(o[0].get("verifies").is_none(), "no MTP fields without MTP");
    }

    /// A request that finished is logged even when a cancel reaches it before it leaves (the service stops
    /// during the step a stopped request stays for); a cancelled request that did not finish is not.
    #[test]
    fn the_test_hooks_log_a_finished_output_cancelled_before_it_leaves() {
        let mut s = ServeSched::new(100, 100, 8).with_test_hooks();
        s.submit(req(2, 3, 9)).unwrap();
        s.submit(req(3, 4, 9)).unwrap();
        let p = s.next(0).unwrap();
        s.apply(0, &p, &[tok(7), tok(4)]).unwrap();
        s.cancel(2);
        s.cancel(3);
        assert_eq!(s.next(1).unwrap(), Plan::Idle, "both leave at once");
        assert_eq!(s.held(), 0);
        let o = s.outputs_json();
        let got: Vec<(u64, Vec<i64>, String)> = o
            .as_array()
            .unwrap()
            .iter()
            .map(|x| (x["key"].as_u64().unwrap(), serde_json::from_value(x["out"].clone()).unwrap(), x["finish"].as_str().unwrap().to_string()))
            .collect();
        assert_eq!(got, vec![(2, vec![7], "stop".to_string())], "{o}");
    }

    fn mtp(ga: usize, swa: usize, max_running: usize) -> ServeSched {
        ServeSched::new(ga, swa, max_running).with_mtp().unwrap()
    }

    /// SGLang's context check with MTP: prompt + max_new_tokens + 4 reserved tokens within the context; the
    /// full-attention pages cover 3 positions past prompt plus cap (the last verify, after a stop at the cap).
    #[test]
    fn mtp_requests_reserve_four_positions_and_pages_for_three() {
        let mut s = mtp(100, 100, 8).with_max_positions(1000);
        s.submit(req(1, 900, 96)).unwrap();
        let e = s.submit(req(2, 900, 97)).unwrap_err().to_string();
        assert!(e.contains("900 prompt tokens plus 97 output tokens plus the 4 MTP reserves exceed the 1000 positions served"), "{e}");
        let mut off = ServeSched::new(100, 100, 8).with_max_positions(1000);
        off.submit(req(2, 900, 100)).unwrap();
        s.next(0).unwrap();
        assert_eq!(s.req(0).unwrap().ga.len(), 8, "900 + 96 + 3 positions");
        let mut s = mtp(100, 100, 8);
        s.submit(req(1, 100, 26)).unwrap();
        s.next(0).unwrap();
        assert_eq!(s.req(0).unwrap().ga.len(), 2, "100 + 26 + 3 positions");
        let mut off = ServeSched::new(100, 100, 8);
        off.submit(req(1, 100, 26)).unwrap();
        off.next(0).unwrap();
        assert_eq!(off.req(0).unwrap().ga.len(), 1, "100 + 26 positions");
        // The served model: 1M positions.
        let all = crate::mimo::launch::MAX_POSITIONS;
        let mut s = mtp(all / PAGE + 1, 100, 8).with_max_positions(all);
        assert!(s.submit(req(1, all - 4 - 1, 2)).is_err());
        s.submit(req(1, all - 4 - 1, 1)).unwrap();
        s.next(0).unwrap();
        assert_eq!(s.req(0).unwrap().ga.len(), all / PAGE, "every page of the pool");
    }

    /// A verify keeps its run up to its first stop id (counted, as without MTP) and up to its cap; what follows
    /// is dropped. A stopped request is verified once more, its run dropped; a capped one leaves at once.
    #[test]
    fn a_verify_keeps_its_run_up_to_the_stop_or_the_cap() {
        let mut s = mtp(100, 100, 8).with_test_hooks();
        s.submit(req(1, 10, 9)).unwrap();
        s.submit(req(2, 10, 3)).unwrap();
        let p = s.next(0).unwrap();
        s.apply(0, &p, &[tok(3), tok(4)]).unwrap();
        s.set_drafts(0, [5, 7, 8]).unwrap();
        s.set_drafts(1, [5, 6, 8]).unwrap();
        let p = s.next(1).unwrap();
        assert_eq!(p, Plan::Decode(vec![0, 1]));
        let v = s.verify_reqs(&p).unwrap();
        assert_eq!((v[0].tokens, v[0].position, v[1].tokens, v[1].position), ([3, 5, 7, 8], 10, [4, 5, 6, 8], 10));
        assert!(s.row_requests(&p).unwrap().is_empty());
        assert!(s.apply(1, &p, &[tok(1), tok(1)]).is_err(), "a verify step is applied by apply_verify");
        let items = s.apply_verify(1, &p, &[vec![5, 7, 8], vec![5, 6, 8, 9]]).unwrap();
        let got: Vec<(u64, i64, bool, bool)> = items.iter().map(|i| (i.key, i.token, i.done, i.stop)).collect();
        assert_eq!(got, vec![(1, 5, false, false), (1, 7, true, true), (2, 5, false, false), (2, 6, true, false)]);
        assert_eq!((s.req(0).unwrap().out.clone(), s.req(1).unwrap().out.clone()), (vec![3, 5, 7], vec![4, 5, 6]));
        let p = s.next(2).unwrap();
        assert_eq!(p, Plan::Decode(vec![0]), "the capped request left, the stopped one is verified once more");
        assert_eq!(s.verify_reqs(&p).unwrap()[0].position, 12);
        assert!(s.apply_verify(2, &p, &[vec![1, 2]]).unwrap().is_empty());
        assert_eq!(s.next(3).unwrap(), Plan::Idle);
        assert_eq!(s.free_pages(), (99, 99));
        let m = s.mtp_stats.json();
        assert_eq!(m["accept_hist"], serde_json::json!([0, 0, 1, 1]));
        assert_eq!((m["finished"].as_u64(), m["completion_tokens"].as_u64(), m["verify_ct"].as_u64(), m["correct_drafts"].as_u64()), (Some(2), Some(6), Some(2), Some(5)));
        assert_eq!(m["committed"], 4, "kept tokens of verify steps");
        // The test hooks' log: the stop id is the last output id and counted; the dropped run is not listed.
        let o = s.outputs_json();
        let by_key = |k: u64| o.as_array().unwrap().iter().find(|x| x["key"] == k).unwrap().clone();
        let (a, b) = (by_key(1), by_key(2));
        assert_eq!((a["out"].clone(), a["finish"].clone(), a["verifies"].clone(), a["correct"].clone(), a["accept_hist"].clone()),
                   (serde_json::json!([3, 5, 7]), serde_json::json!("stop"), serde_json::json!(1), serde_json::json!(2), serde_json::json!([0, 0, 1, 0])));
        assert_eq!((b["out"].clone(), b["finish"].clone(), b["verifies"].clone(), b["correct"].clone(), b["accept_hist"].clone()),
                   (serde_json::json!([4, 5, 6]), serde_json::json!("length"), serde_json::json!(1), serde_json::json!(3), serde_json::json!([0, 0, 0, 1])));
        // Without MTP neither call applies.
        let mut off = ServeSched::new(100, 100, 8);
        assert!(off.apply_verify(0, &Plan::Decode(vec![]), &[]).is_err());
    }

    /// With MTP every prompt piece of a request with a distribution or logit edits has a row of the row sampler
    /// (as SGLang samples every row of its batch), an unfinished piece with the edits of an empty output.
    #[test]
    fn mtp_samples_every_prompt_piece_of_a_sampled_request() {
        let mut s = mtp(1000, 1000, 8);
        s.submit(sampled_req(1, 5000, 4, sampling(RowExtras::default(), 0, None))).unwrap();
        let p = s.next(0).unwrap();
        let rows = s.row_requests(&p).unwrap();
        assert_eq!(rows.len(), 1, "the unfinished prompt's piece");
        assert_eq!((rows[0].1.row, rows[0].1.position), (0, CHUNK as u64));
        let mut s = mtp(1000, 1000, 8);
        s.submit(sampled_req(1, 5000, 4, sampling(RowExtras { presence_penalty: 0.5, ..RowExtras::default() }, 2, None))).unwrap();
        let p = s.next(0).unwrap();
        let rows = s.row_requests(&p).unwrap();
        let pen = rows[0].1.penalty.clone().unwrap();
        assert!(pen.reset && pen.committed.is_empty(), "no output recorded yet");
        assert_eq!(rows[0].1.masked, vec![7], "the stop ids are masked before min_new_tokens");
        let mut off = ServeSched::new(1000, 1000, 8);
        off.submit(sampled_req(1, 5000, 4, sampling(RowExtras::default(), 0, None))).unwrap();
        let p = off.next(0).unwrap();
        assert!(off.row_requests(&p).unwrap().is_empty(), "without MTP the dropped token is not sampled");
    }

    /// MTP: at a prompt piece's last row the draft extend takes the token after the piece. A piece that ends
    /// inside its prompt (cut by the test hook's split, or a chunk of a long prompt) takes the prompt's next
    /// token, not the token sampled there, so that the draft KV at its last position is the one an unchunked
    /// prefill computes (and a hit reads from a cached page keyed by that token pair); the piece that ends the
    /// prompt takes the sampled token.
    #[test]
    fn a_piece_inside_its_prompt_gives_the_draft_extend_the_prompts_next_token() {
        // One request's prefill: per piece, its end and the draft extend's token at its last row. The sampled
        // token is 90 (no prompt's) inside the prompt and the stop id at its end.
        let prefill = |new: NewReq| -> Vec<(usize, i64)> {
            let mut s = mtp(1000, 1000, 8).with_test_hooks();
            let prompt = new.ids.clone();
            s.submit(new).unwrap();
            let mut tails = Vec::new();
            for step in 0..64 {
                let plan = s.next(step).unwrap();
                let Plan::Extend(pieces) = &plan else { panic!("step {step}: {plan:?} before the prompt's end") };
                assert_eq!(pieces.len(), 1);
                let x = pieces[0];
                let end = x.start + x.len;
                let sampled = [tok(if end == prompt.len() { 7 } else { 90 })];
                let (got, select) = s.draft_extend_input(pieces, &sampled).unwrap();
                assert_eq!(&got[..x.len - 1], &prompt[x.start + 1..end], "the piece's ids one row left");
                assert_eq!((got.len(), select), (x.len, vec![x.len - 1]), "the drafts are read at the last row");
                tails.push((end, got[x.len - 1]));
                s.apply(step, &plan, &sampled).unwrap();
                if end == prompt.len() {
                    return tails;
                }
            }
            panic!("the prefill did not end: {tails:?}")
        };
        let doc = |base: i64, n: i64| (base..base + n).collect::<Vec<i64>>();
        // A 385-token prompt cut at 384, as the prefix check's cold run cut at a hit's length.
        let p = doc(1000, 385);
        let cut = prefill(NewReq { ids: p.clone(), salt: Some("mimo26f-test/split=384/a".into()), ..req(1, 385, 4) });
        assert_eq!(cut, vec![(384, p[384]), (385, 7)], "inside: the prompt's next token, not the sampled 90");
        // A long prompt in chunks.
        let p = doc(5000, 5000);
        let chunks = prefill(NewReq { ids: p.clone(), ..req(2, 5000, 4) });
        assert!(chunks.len() >= 2, "{chunks:?}");
        for &(end, t) in &chunks[..chunks.len() - 1] {
            assert_eq!(t, p[end], "the chunk ending at {end}");
        }
        assert_eq!(chunks.last(), Some(&(5000, 7)));
        // A piece without its sampled row, or past its prompt, is refused.
        let mut s = mtp(100, 100, 8);
        s.submit(NewReq { ids: doc(1000, 10), ..req(3, 10, 4) }).unwrap();
        let Plan::Extend(pieces) = s.next(0).unwrap() else { panic!("a prefill step") };
        assert!(s.draft_extend_input(&pieces, &[]).is_err(), "no sampled row");
        assert!(s.draft_extend_input(&[Seq { req: pieces[0].req, start: 5, len: 6 }], &[tok(7)]).is_err(), "past the prompt");
    }
}

#[cfg(test)]
#[path = "request_bounds_tests.rs"]
mod request_bounds_tests;
