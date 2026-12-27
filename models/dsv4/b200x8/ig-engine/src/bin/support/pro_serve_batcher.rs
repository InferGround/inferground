//! Line-by-line port of scripts/dsv4/pro-continuous-slots.py `ContinuousBatcher`
//! (live padded B32 mode with rolling device-token overlap), R2 A1.
//!
//! Every decision that changes batch composition or worker commands follows the Python
//! source: owner selection, per-iteration submission batches, plan-call timing, the
//! forecast gate (bucket 32, replays + 2 <= max, empty submission queue, no
//! cancellation), graph/eager choice, physical bucket, episode boundaries, retire-before-
//! prepare. Evidence-only bookkeeping of the Python batcher is not ported.
//!
//! Two sources feed the scheduler: `Source::Live` (HTTP submissions) and
//! `Source::Replay` (a recording of every plan call's submissions and every forecast's
//! queue-empty observation), so the A1 gate can compare a Python run and a Rust run on
//! the same plan-call input sequence.
use super::wire::{
    canonical_digest, discard, identity, merge, monotonic_ns, object, receipt_fields, step_receipt, OWNERS,
    R, SLOTS, WIRE, DECODE_GRAPH_BUCKETS,
};
use super::workers::{PlannerLink, ProcessSpec, WorkerGroup};
use ig_engine::pro_token_wire::{pack, FinishedTokens, SentPrompts};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const EXCHANGE_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug)]
pub enum Event {
    /// `logprob`: P2.1, when the request asked for logprobs.
    Token { rank: usize, token: i64, done: bool, finish: Option<String>, logprob: Option<ig_engine::pro_schedule::TokenLogprob> },
    /// Form B: the request's prefix-cache hit at admission (0 on a miss),
    /// before its first token.
    Cached { tokens: u32 },
    /// The planner refused this request on its own (its reason): it never ran, nothing else
    /// failed; `End` follows. `Error` fails every request of the batcher.
    Refused(String),
    Error(String),
    End,
}

pub enum Sink {
    Channel(Sender<Event>),
    Discard,
    /// With the `dsv4pro-serve` step engine, every request's events go to
    /// one handler with the engine's key, called synchronously on the batcher thread
    /// as each event happens (an external source has no publisher thread), so a
    /// token reaches its client inside a pass (e.g. each step of a prefill chain).
    Keyed(u64, KeyedHandler),
}

/// The handler of [`Sink::Keyed`] events.
pub type KeyedHandler = Arc<dyn Fn(u64, Event) + Send + Sync>;

/// Rows by DP owner, `(owner, rows)`, each owner once.
type ByOwner = Vec<(usize, Vec<Value>)>;

pub struct Submission {
    pub request: Value,
    pub sink: Sink,
    pub cancelled: Arc<AtomicBool>,
    pub rid: String,
    pub key: String,
    pub ids: Arc<Vec<i64>>,
    pub tokens: Vec<i64>,
}

impl Submission {
    fn owner(&self) -> usize {
        self.request["owner"].as_u64().unwrap_or(0) as usize
    }

    fn deliver(&self, event: Event) {
        match &self.sink {
            Sink::Channel(sender) => {
                let _ = sender.send(event);
            }
            Sink::Keyed(key, handler) => handler(*key, event),
            Sink::Discard => {}
        }
    }

    /// Queue `event` for the publisher thread (see `Batcher::publisher`).
    fn queue(&self, batch: &mut Vec<(Sender<Event>, Event)>, event: Event) {
        match &self.sink {
            Sink::Channel(sender) => batch.push((sender.clone(), event)),
            // No publisher thread with an external source: deliver now.
            Sink::Keyed(..) => self.deliver(event),
            Sink::Discard => {}
        }
    }
}

/// R2 D-3e: hand each step's token events to one thread, so waking the HTTP
/// streams (one channel send each) stays off the step's critical path. One
/// thread keeps every request's event order.
fn spawn_publisher() -> R<Sender<Vec<(Sender<Event>, Event)>>> {
    let (sender, batches) = std::sync::mpsc::channel::<Vec<(Sender<Event>, Event)>>();
    std::thread::Builder::new()
        .name("pro-serve-publisher".into())
        .spawn(move || {
            for batch in batches {
                for (sink, event) in batch {
                    let _ = sink.send(event);
                }
            }
        })
        .map_err(|e| format!("publisher thread: {e}"))?;
    Ok(sender)
}

/// The `request` of a [`Submission`]: what the planner's submission holds besides the prompt.
pub fn native_request(owner: usize, max_tokens: u64, eos: Option<i64>) -> Value {
    json!({"owner": owner, "max_tokens": max_tokens, "eos": eos})
}

/// The planner submission of `item`: its request with the prompt.
fn planner_request(item: &Submission) -> Value {
    let mut request = item.request.clone();
    request["input_ids"] = pack(&item.ids);
    request
}

/// A request the planner ends at any of `stops` once it has
/// `min_new_tokens` tokens (the planner's `submit_with_stops`).
pub fn native_request_with_stops(owner: usize, max_tokens: u64, stops: &[u32], min_new_tokens: u32) -> Value {
    native_request_sampled(owner, max_tokens, stops, min_new_tokens, None)
}

/// P2.1: as [`native_request_with_stops`], sampled on the device with `sampling`
/// (`None`: the argmax; the planner's `submit_sampled`).
pub fn native_request_sampled(
    owner: usize, max_tokens: u64, stops: &[u32], min_new_tokens: u32,
    sampling: Option<&ig_engine::pro_schedule::SpanSampling>,
) -> Value {
    let mut request = native_request(owner, max_tokens, None);
    if !stops.is_empty() {
        request["stop_ids"] = json!(stops);
    }
    if min_new_tokens > 0 {
        request["min_new_tokens"] = json!(min_new_tokens);
    }
    if let Some(sampling) = sampling {
        request["sampling"] = json!(sampling);
    }
    request
}

/// Submission queue and owner counters shared with the HTTP threads (`self.queue`,
/// `self.counts`, `self.failure`, `self.closed` in Python).
pub struct Shared {
    queue: Mutex<VecDeque<Option<Submission>>>,
    ready: Condvar,
    pub counts: Mutex<[usize; OWNERS]>,
    pub failure: Mutex<Option<String>>,
    closed: AtomicBool,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            counts: Mutex::new([0; OWNERS]),
            failure: Mutex::new(None),
            closed: AtomicBool::new(false),
        }
    }
}

impl Shared {
    /// `ContinuousBatcher.submit` minus the packet validation done by the HTTP layer.
    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &self,
        routed: Option<usize>,
        ids: Arc<Vec<i64>>,
        max_tokens: u64,
        eos: Option<i64>,
        rid: String,
        key: String,
        sink: Sink,
        prefill_rows: usize,
    ) -> R<Arc<AtomicBool>> {
        let mut counts = self.counts.lock().unwrap();
        if let Some(failure) = self.failure.lock().unwrap().clone() {
            return Err(failure);
        }
        if self.closed.load(Ordering::SeqCst) {
            return Err("Continuous Pro is closing".into());
        }
        let owner = match routed {
            Some(owner) => owner,
            None => (0..OWNERS).min_by_key(|&owner| (counts[owner], owner)).unwrap(),
        };
        if counts[owner] >= 2 * SLOTS {
            return Err("Continuous Pro DP owner queue is full".into());
        }
        if ids.len() != prefill_rows {
            return Err("Live B32 HTTP accepts one full 8192-token prompt per owner".into());
        }
        if rid.is_empty() {
            return Err("Native live graph requests require an HTTP request ID".into());
        }
        counts[owner] += 1;
        let cancelled = Arc::new(AtomicBool::new(false));
        let request = native_request(owner, max_tokens, eos);
        self.queue.lock().unwrap().push_back(Some(Submission {
            request,
            sink,
            cancelled: cancelled.clone(),
            rid,
            key,
            ids,
            tokens: Vec::new(),
        }));
        self.ready.notify_all();
        Ok(cancelled)
    }

    pub fn close(&self) {
        let _counts = self.counts.lock().unwrap();
        if !self.closed.swap(true, Ordering::SeqCst) {
            self.queue.lock().unwrap().push_back(None);
            self.ready.notify_all();
        }
    }

    fn get_blocking(&self) -> Option<Submission> {
        let mut queue = self.queue.lock().unwrap();
        loop {
            if let Some(item) = queue.pop_front() {
                return item;
            }
            queue = self.ready.wait(queue).unwrap();
        }
    }

    fn get_nowait(&self) -> Result<Option<Submission>, ()> {
        self.queue.lock().unwrap().pop_front().ok_or(())
    }

    /// R2 E-19: the queued submissions before any close mark, which stays.
    fn take_ready(&self) -> Vec<Submission> {
        let mut queue = self.queue.lock().unwrap();
        let mut taken = Vec::new();
        while let Some(Some(_)) = queue.front() {
            taken.push(queue.pop_front().flatten().expect("front was a submission"));
        }
        taken
    }

    /// `get_nowait` after waiting up to `timeout` for a submission.
    fn get_timeout(&self, timeout: Duration) -> Result<Option<Submission>, ()> {
        let queue = self.queue.lock().unwrap();
        let (mut queue, _) = self.ready.wait_timeout_while(queue, timeout, |queue| queue.is_empty()).unwrap();
        queue.pop_front().ok_or(())
    }

    fn empty(&self) -> bool {
        self.queue.lock().unwrap().is_empty()
    }
}

/// One recorded scheduler input: a plan call (its submissions and cancel list) or the
/// submission-queue emptiness seen by one forecast gate.
pub enum ReplayEvent {
    Plan { submissions: Vec<Submission>, cancel: Vec<(u64, u64)> },
    QueueEmpty(bool),
}

pub enum Source {
    Live(Arc<Shared>),
    Replay(VecDeque<ReplayEvent>),
    /// Determinism probe: each batch is one plan call's submissions; once they
    /// are used up the scheduler plans with no submissions until nothing is
    /// live, and every forecast gate sees an empty submission queue.
    Probe(VecDeque<Vec<Submission>>),
    /// A step engine owns the queue. Each pass gets its
    /// submissions from the caller (`Batcher::pass`); inside a pass the forecast
    /// gate and the prefill chain look at and take what arrived since through
    /// the intake, as they do with `Live`.
    External(Box<dyn Intake>),
}

/// The step engine's submission queue as the batcher sees it inside a pass.
pub trait Intake: Send {
    /// Whether no submission is waiting (the decode-overlap forecast gate).
    fn empty(&mut self) -> bool;
    /// Every waiting submission (the prefill chain's next plan call).
    fn take_ready(&mut self) -> Vec<Submission>;
    /// One step's (or one retirement's) events have all gone to their sinks.
    fn published(&mut self) {}
    /// P2.2: the allowed tokens of the grammar request `key` (its `Submission.key`)
    /// for the step being planned, after every token it committed so far:
    /// `ceil(vocab / 32)` words, bit `t` = token `t` allowed. `None`: no grammar.
    fn token_mask(&mut self, _key: &str) -> Option<Vec<u32>> {
        None
    }
}

/// D3: a continued step's token masks for its receipt, per rank one entry per entry of
/// the rank's `sampling` (the mask or null); `None` when no span carries one.
fn receipt_masks(plan: &Value) -> Option<Value> {
    let ranks = plan.get("ranks")?.as_array()?;
    let mut any = false;
    let masks: Vec<Value> = ranks.iter().map(|batch| {
        Value::Array(batch.get("sampling").and_then(Value::as_array).into_iter().flatten().map(|entry| {
            let mask = entry.get("mask").cloned().unwrap_or(Value::Null);
            any |= !mask.is_null();
            mask
        }).collect())
    }).collect();
    any.then_some(Value::Array(masks))
}

/// P2.2: a plan without its spans' token masks (they are filled per dispatch, so a
/// plan the planner repeats compares equal to the one sent).
fn without_masks(plan: &Value) -> Value {
    let mut plan = plan.clone();
    if let Some(ranks) = plan.get_mut("ranks").and_then(Value::as_array_mut) {
        for batch in ranks {
            if let Some(sampling) = batch.get_mut("sampling").and_then(Value::as_array_mut) {
                for entry in sampling.iter_mut().filter_map(Value::as_object_mut) {
                    entry.remove("mask");
                }
            }
        }
    }
    plan
}

#[derive(Default)]
pub struct Observe {
    pub step_trace: Option<BufWriter<File>>,
    pub record: Option<BufWriter<File>>,
    pub record_ids: Option<BufWriter<File>>,
    pub recorded_keys: HashSet<String>,
    pub identity_tokens: Option<BufWriter<File>>,
    /// Profile only: request the worker's phase timing (`launch_slots` with
    /// `"timing": true`, which drains at phase boundaries) on full M8192 prefill steps
    /// number `skip + 1 ..= skip + count`, and log each rank's receipt here.
    pub prefill_timing: Option<(BufWriter<File>, u64, u64)>,
    /// Time variable prefill steps (a prefill rank below
    /// the full prompt rows) instead of the full M8192 ones.
    pub prefill_timing_variable: bool,
    pub prefill_steps: u64,
    /// Probe pass number written into identity token rows.
    pub pass: Option<u64>,
}

impl Observe {
    pub fn flush(&mut self) {
        for out in [&mut self.step_trace, &mut self.record, &mut self.record_ids, &mut self.identity_tokens]
            .into_iter().flatten() {
            let _ = out.flush();
        }
        if let Some((out, _, _)) = self.prefill_timing.as_mut() {
            let _ = out.flush();
        }
    }
}

pub struct Config {
    pub max_context: u64,
    pub prefill_rows: usize,
    pub padded_live: bool,
    pub overlap_decode: bool,
    pub assets: Value,
    pub physical_buckets: Vec<usize>,
}

/// One owner's KV pages and prefix-cache lookups, for `/metrics` ([`Batcher::owner_caches`]). As
/// vLLM counts them: a request is looked up once, when it is admitted (a request matched again
/// after a retraction, or one that skips the match, adds nothing), with its whole prompt, and
/// hits on the device only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnerCache {
    /// KV pages, short and long region (0: the worker reports none).
    pub kv_pages: u64,
    /// Of those, in use by requests, as of the owner's last completed step.
    pub kv_used: u64,
    pub queried_tokens: u64,
    pub hit_tokens: u64,
}

/// Count request `key`'s prefix lookup on its owner, unless an earlier one of it is counted.
fn count_lookup(owner: &mut OwnerCache, counted: &mut HashSet<(u64, u64)>, key: (u64, u64), prompt: usize, device_hit: u64) {
    if counted.insert(key) {
        owner.queried_tokens += prompt as u64;
        owner.hit_tokens += device_hit;
    }
}

/// The part of an owner's match (`hit`) found on the device: its length less the host tier's.
fn device_hit(hit: &Value) -> u64 {
    hit["cached_tokens"].as_u64().unwrap_or(0).saturating_sub(hit["host_tokens"].as_u64().unwrap_or(0))
}

pub struct Batcher {
    workers: WorkerGroup,
    /// Each owner's KV pages and counted lookups, and the live requests whose lookup is counted.
    owner_caches: [OwnerCache; OWNERS],
    lookup_counted: HashSet<(u64, u64)>,
    /// Form B: each owner's latest cumulative prefix-cache counters.
    prefix_stats: Vec<Value>,
    planner: PlannerLink,
    cfg: Config,
    /// R2 D-3e: start of the previous replay broadcast in this graph episode.
    replay_started: Option<u128>,
    /// R2 D-3e (`R2_PRO_FUSED_STEP=1`): hold a graph step's commit until the
    /// next broadcast; an active-graph successor sends it with its plan as one
    /// `commit_prepare_replay` packet, any other broadcast flushes it first.
    fused_step: bool,
    /// R2 D-3e (`R2_PRO_IDLE_DELAY_MS`): the last plan call returned no step
    /// although requests are live (the prefill delayer held them). The next
    /// call then waits that long for more arrivals, so the delayer's pass
    /// budget is not spent in a busy loop while a burst of requests lands.
    idle_delayed: bool,
    idle_delay: Option<Duration>,
    /// R2 D-3e profiling: last lap stamp of the active graph step and its laps
    /// so far; they count (`t_*`, `t_cycles`) only when the fused cycle ends.
    lap_at: Option<u128>,
    laps: Vec<(&'static str, u64)>,
    deferred_commit: Option<(Map<String, Value>, Value, String)>,
    /// R2 D-5 O-5b (`R2_PRO_VERIFY_CONTINUE=1`): the step whose packet let the
    /// workers continue into its successor without waiting for this coordinator.
    continue_granted: Option<Value>,
    /// Retirements waiting to ride the next
    /// verify receipt or merged step: (committed step, per-owner slot lists).
    pending_retire: Option<(Value, Vec<(usize, Vec<Value>)>)>,
    /// The step engine forbids granting a new continuation
    /// while a cancellation waits (its next pass must be able to carry it).
    continuation_blocked: bool,
    /// The long prefix cache: the owners whose last graph or verify completion found their long
    /// region short of their residents' next steps. No episode continues while any did, and the
    /// next pass retracts a request on each ([`Batcher::retract_for_long_room`]).
    long_room_short: Vec<usize>,
    /// R2 D-3e (`R2_PRO_ASYNC_PUBLISH=1`): the publisher thread's queue, and
    /// the events held until the next step's packets are written.
    publisher: Option<Sender<Vec<(Sender<Event>, Event)>>>,
    held: Vec<(Sender<Event>, Event)>,
    /// Form B: arrivals that came while a verify continuation was granted, held unmatched
    /// (the owners' trees answer match_prefix only between steps) until a pass without one
    /// matches them; no continuation is granted while any waits.
    deferred_arrivals: Vec<Submission>,
    source: Source,
    pub observe: Observe,
    graph_receipt: Option<(Value, String)>,
    graph_episode_replays: u64,
    // Positions the episode may have advanced a slot by: the sum of each replay's widest span.
    // The workers' C4 journal window holds `graph_max_replays` positions per slot, so a verify
    // episode (up to `MTP_VERIFY_LANES` positions a replay) ends on this, not on the replay count.
    graph_episode_positions: u64,
    graph_max_replays: u64,
    capture_step: Option<Value>,
    graph_start: Option<Map<String, Value>>,
    live: BTreeMap<(u64, u64), Submission>,
    /// Form B: the owner whose tree holds each live request's prefix match, until the request
    /// retires there or a match release reaches it (`release_unstarted_matches`).
    prefix_matched: HashMap<(u64, u64), usize>,
    /// The prompts each owner has: a prompt goes to it once.
    sent_prompts: SentPrompts,
    /// Form B: the committed tokens of finishes published before their slots retire, for
    /// that retirement ([`retirements`]).
    finished_held: HashMap<(u64, u64), Finished>,
    last_step: Value,
    pub stats: Map<String, Value>,
    counters: HashMap<&'static str, u64>,
}

fn verify_step(replies: &[Value], step: &Value, digest: &str) -> R<()> {
    if replies.len() != OWNERS {
        return Err("Native worker step lacks eight acknowledgements".into());
    }
    for (owner, reply) in replies.iter().enumerate() {
        if reply["owner"].as_u64() != Some(owner as u64) || reply["step"] != *step
            || reply["plan_sha256"].as_str() != Some(digest)
        {
            return Err("Native worker step receipt differs".into());
        }
    }
    Ok(())
}

/// R2 E-19 (`R2_PRO_PREFILL_CHAIN=1`): chain consecutive full prefills
/// (`Batcher::run_prefill_chain`); the workers need the same binary.
fn prefill_chain() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ig_engine::pro_host::settings::on("R2_PRO_PREFILL_CHAIN"))
}

/// Form B (`IG_PRO_PREFIX_CACHE=1`, set for the workers as well): the owners
/// keep prefix-cache trees. The batcher then submits, has the owners match
/// the new requests' prefixes and starts each hit at its cached length before
/// it plans, and hands every finished request's committed tokens to the
/// retirement.
fn prefix_cache() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ig_engine::pro_host::settings::on("IG_PRO_PREFIX_CACHE"))
}

/// Prefix-cache diagnostic (`IG_PRO_PREFIX_MATCH_BROADCAST=1`): send every prefix
/// match to all eight workers (the dispatch before matches went to the owning
/// worker only); by default each
/// query goes only to the rank that runs the request. Same hits either way
/// (a worker matches only its own requests).
/// Overlap and forecast counters `/metrics` exports next to the `prefix_*`
/// ones: how often the next step was planned ahead and why it was not.
pub const SCHEDULER_COUNTERS: [&str; 14] = [
    "forecast_requests", "forecast_hits", "capacity_fallbacks", "prefill_chained", "chain_extensions",
    "continued_steps", "continue_grants", "graph_episodes", "mixed_steps", SETTLED_CONTINUATIONS, "retractions",
    "unstarted_cancellations", "requeued_unstarted", "outside_retirement_episode_ends",
];

/// Passes a cache flush or the end of a drain ran to settle a verify
/// continuation still in flight on the workers. The front end flushes and
/// drains only with no continuation running, so a nonzero count means the
/// batcher had to cover for it. Exported from the first round on, zero
/// included, so a scrape tells zero apart from a counter that is not exported.
pub const SETTLED_CONTINUATIONS: &str = "settled_continuations";

/// [`Batcher::prefix_counters`] over the batcher's counter map: the `prefix_*`
/// and [`SCHEDULER_COUNTERS`] entries, sorted, with [`SETTLED_CONTINUATIONS`]
/// present (zero until a flush or drain settles a continuation).
/// Form B ([`Batcher::arrivals_to_submit`]): the arrivals a pass submits and how many it holds.
/// Without a granted continuation the held ones go first, then this pass's; with one and the
/// prefix cache on, this pass's arrivals that need a prefix match are held too, and the others
/// (whole prompts, which never start at a hit) are submitted.
fn hold_arrivals<T>(prefix_cache: bool, continuing: bool, held: &mut Vec<T>, arrivals: Vec<T>,
                    needs_match: impl Fn(&T) -> bool) -> (Vec<T>, usize) {
    let mut arrivals = arrivals;
    if !continuing && !held.is_empty() {
        let mut all = std::mem::take(held);
        all.extend(arrivals);
        arrivals = all;
    }
    if prefix_cache && continuing && !arrivals.is_empty() {
        let (wait, now): (Vec<T>, Vec<T>) = arrivals.into_iter().partition(|arrival| needs_match(arrival));
        let count = wait.len();
        held.extend(wait);
        return (now, count);
    }
    (arrivals, 0)
}

/// Form B: whether a submission goes through the owners' prefix match. A whole prompt
/// (`FULL_PREFILL_PROMPT` tokens) never starts at a hit (the planner's `set_cached_prefix`
/// recomputes it from 0), so it is not matched: no running episode or prefill chain ends for it,
/// and its owner's tree takes it in when it finishes, as a request no match saw.
fn needs_prefix_match(item: &Submission) -> bool {
    item.ids.len() != ig_engine::pro_schedule::FULL_PREFILL_PROMPT
}

/// Form B: the prefix matches to release for planner `events`, per owner, in event order: each
/// cancelled request without a slot whose match `matched` names, taken out of it. That is a
/// request cancelled before its first prefill chunk ran, or one the long region requeued then
/// (a release without a slot: it waits for a new match).
fn unstarted_releases(events: &[Value], matched: &mut HashMap<(u64, u64), usize>) -> R<Vec<(usize, Vec<Value>)>> {
    let mut owners: Vec<(usize, Vec<Value>)> = Vec::new();
    for row in events {
        if !row["slot"].is_null() || row["finish"] != "cancelled" {
            continue;
        }
        let Some(owner) = matched.remove(&identity(&row["request"])?) else { continue };
        match owners.iter_mut().find(|(o, _)| *o == owner) {
            Some((_, requests)) => requests.push(row["request"].clone()),
            None => owners.push((owner, vec![row["request"].clone()])),
        }
    }
    Ok(owners)
}

/// The long prefix cache: the owners whose completion (`done`, one reply per owner in order)
/// reports its long region short of its residents' next steps; a reply without the report (the
/// long prefix cache off) has room.
fn long_room_short(done: &[Value]) -> Vec<usize> {
    done.iter().enumerate()
        .filter(|(_, reply)| reply.get("long_room").and_then(Value::as_bool) == Some(false))
        .map(|(owner, _)| owner)
        .collect()
}

fn exported_counters(counters: &HashMap<&'static str, u64>) -> Vec<(&'static str, u64)> {
    let mut exported: Vec<(&'static str, u64)> = counters.iter()
        .filter(|(key, _)| key.starts_with("prefix_") || SCHEDULER_COUNTERS.contains(key))
        .map(|(key, value)| (*key, *value)).collect();
    if !counters.contains_key(SETTLED_CONTINUATIONS) {
        exported.push((SETTLED_CONTINUATIONS, 0));
    }
    exported.sort_unstable();
    exported
}

/// Record `passes` settling passes under [`SETTLED_CONTINUATIONS`] (none: nothing
/// recorded), the key [`exported_counters`] reports.
fn record_settled(counters: &mut HashMap<&'static str, u64>, passes: u64) {
    if passes > 0 {
        *counters.entry(SETTLED_CONTINUATIONS).or_insert(0) += passes;
    }
}

/// `/flush_cache` with the prefix cache off: nothing is cached, so the device tier (`device`, `all`)
/// flushes evicting nothing, as SGLang with `--disable-radix-cache`; there is no host tier to name
/// (refused, as the GLM and V4.1-Flash backends refuse it; the front end refuses `storage` first).
fn flush_with_cache_off(tier: &str) -> R<(u64, u64)> {
    match tier {
        "device" | "all" => Ok((0, 0)),
        _ => Err(format!("DeepSeek-V4-Pro has no host or storage cache tier with the prefix cache off (tier {tier})").into()),
    }
}

/// The owners' `prefix_flushed` replies: the evicted device and host tokens, or a `busy: ..` error
/// when an owner still had copies in flight after its wait (it evicted nothing; the front end asks
/// again until the request's timeout, then answers 400 with this text).
fn flush_replies(replies: &[Value]) -> R<(u64, u64)> {
    let busy: Vec<String> = replies.iter()
        .filter(|reply| reply["busy"].is_object())
        .map(|reply| format!("owner {} ({} write-throughs, {} disk backups)", reply["owner"],
                             reply["busy"]["write_throughs"], reply["busy"]["backups"]))
        .collect();
    if !busy.is_empty() {
        return Err(format!("busy: cache copies still in flight after {} s on {}",
                           ig_engine::pro_prefix_cache::FLUSH_WAIT.as_secs(), busy.join(", ")).into());
    }
    let sum = |key: &str| replies.iter().filter_map(|reply| reply[key].as_u64()).sum::<u64>();
    Ok((sum("device_tokens"), sum("host_tokens")))
}

/// The owners' `prefix_backups_settled` replies: true when none has a write-through or disk
/// backup left in flight (a reply without the counts counts as not settled).
fn backups_settled(replies: &[Value]) -> bool {
    replies.iter().all(|reply| reply["write_throughs"].as_u64() == Some(0) && reply["backups"].as_u64() == Some(0))
}

/// `IG_PRO_PREFIX_MATCH_AT_ARRIVAL=1` (A/B): match a request's prefix when it arrives, ending
/// the running graph episode, instead of in the pass that admits it (`match_wave`).
fn match_at_arrival() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ig_engine::pro_host::settings::on("IG_PRO_PREFIX_MATCH_AT_ARRIVAL"))
}

/// The planner submissions of `submitted` (`requests`, aligned with it), each one that needs a
/// prefix-cache match flagged `match_prefix`: the planner holds it out of admission until the
/// pass that admits it, which answers `match` first.
fn flag_for_match(mut requests: Vec<Value>, submitted: &[Submission]) -> Vec<Value> {
    for (request, item) in requests.iter_mut().zip(submitted) {
        if needs_prefix_match(item) {
            request["match_prefix"] = json!(true);
        }
    }
    requests
}

/// The packet entry that names `item`'s request `id` to its `owner` for a lookup or a match, with
/// its prompt and namespace when it `sends` them: the owner has them from then on.
fn prefix_query(owner: usize, id: &Value, item: &Submission, sends: bool) -> Value {
    let mut query = json!({"owner": owner, "request": id});
    if sends {
        query["prompt"] = pack(&item.ids);
        query["cache_salt"] = salt(item);
    }
    query
}

/// The time the slowest owner spent on the lookup or the matches it answers in `replies`; the
/// rest of the exchange is the pipes and the packets.
fn slowest_owner(replies: &[Value]) -> u64 {
    replies.iter().filter_map(|reply| reply["busy_ns"].as_u64()).max().unwrap_or(0)
}

/// The request's prefix-cache namespace on the wire.
fn salt(item: &Submission) -> Value {
    item.request.get("cache_salt").cloned().unwrap_or(Value::Null)
}

/// Shortest prefill first: each owner's lookup of its `waiting` requests, in order, with the
/// prompts it does not have (`sent`); a long queue's prompts are millions of tokens.
fn lookup_queries(waiting: &[Value], live: &BTreeMap<(u64, u64), Submission>, sent: &mut SentPrompts)
    -> R<Vec<(usize, Vec<Value>)>> {
    let mut owners: Vec<(usize, Vec<(u64, u64)>)> = Vec::new();
    for entry in waiting {
        let owner = entry["owner"].as_u64().map(|owner| owner as usize).filter(|&owner| owner < OWNERS)
            .ok_or("prefix lookup owner absent")?;
        let key = identity(&entry["request"])?;
        if !live.contains_key(&key) {
            return Err("the planner asked to look up a request that is not live".into());
        }
        match owners.iter_mut().find(|(o, _)| *o == owner) {
            Some((_, named)) => named.push(key),
            None => owners.push((owner, vec![key])),
        }
    }
    Ok(owners.into_iter().map(|(owner, named)| {
        let queries = sent.look_up(owner, &named).into_iter().zip(&named)
            .map(|(sends, key)| prefix_query(owner, &json!({"epoch": key.0, "ordinal": key.1}), &live[key], sends)).collect();
        (owner, queries)
    }).collect())
}

fn prefix_match_broadcast() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ig_engine::pro_host::settings::on("IG_PRO_PREFIX_MATCH_BROADCAST"))
}

/// R2 E-4 F5a (`R2_PRO_EPISODE_RETIRE=1`): a request finishing inside a live
/// graph episode retires there; only admissions and the replay limit end it.
fn episode_retire() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ig_engine::pro_host::settings::on("R2_PRO_EPISODE_RETIRE"))
}

/// Whether retiring the slots `events` end (after the committed step whose plan is `committed`,
/// when the caller has it) must first end the live verify episode (`live`). The workers of an
/// episode retire only spans of the step they just committed, their cohort, whichever packet
/// carries the retirement (its own exchange, a merged step, a continuation's receipt). Any other
/// retirement, such as a long-region retraction of a resident between its prefill chunks (it
/// holds a slot and pages but runs in no decode step), ends the episode first and goes out on
/// its own, where the workers check it against their slot cursors; so does any retirement when
/// the plan is not at hand. The planner retracts nothing while a continuation runs
/// (`continuing`), and a continuation cannot be ended here, so such a retirement is refused.
fn retirement_ends_episode(live: bool, continuing: bool, committed: Option<&Value>, events: &[Value]) -> R<bool> {
    let retiring = events.iter().any(|row| !row["slot"].is_null() && !row["finish"].is_null());
    if !live || !retiring
        || committed.is_some_and(|plan| ig_engine::pro_schedule::retirements_outside_step(plan, events) == 0)
    {
        return Ok(false);
    }
    if continuing {
        return Err("Native retirement outside the committed step while a verify continuation runs".into());
    }
    Ok(true)
}

/// step 2 (`[scheduler] episode_free_decode`, `IG_PRO_EPISODE_FREE_DECODE=1`):
/// 2a, retirements inside a live verify episode ride the next receipt or merged
/// step instead of flushing the deferred commit; 2b, a granted continuation may
/// vacate finishing requests' slots (the planner's `vacate`).
fn episode_free() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ig_engine::pro_host::settings::on("IG_PRO_EPISODE_FREE_DECODE"))
}

/// `padded_decode_bucket`: smallest pinned physical key covering every DP owner.
/// The widest span (positions one slot advances) of a decode step's plan; 1 for a plan without spans.
pub fn step_width(plan: &Value) -> u64 {
    plan["ranks"].as_array().into_iter().flatten()
        .flat_map(|batch| batch["sequences"].as_array().into_iter().flatten())
        .filter_map(|span| Some(span["tokens"]["end"].as_u64()?.saturating_sub(span["tokens"]["start"].as_u64()?)))
        .max().unwrap_or(1).max(1)
}

/// The widest span a later graph step can take: the verify lanes with the verify graph, else one row.
fn next_step_width() -> u64 {
    if ig_engine::pro_host::settings::on("IG_PRO_VERIFY_GRAPH") { ig_engine::pro_schedule::MTP_VERIFY_LANES as u64 } else { 1 }
}

/// Room for `steps` more replays of at most `width` positions each in an episode that has run
/// `replays` replays advancing a slot by at most `positions`, under the workers' `limit` (their
/// replay limit and C4 journal window, both B32_LIVE_MAX_REPLAYS).
fn episode_room(replays: u64, positions: u64, steps: u64, width: u64, limit: u64) -> bool {
    replays + steps <= limit && positions + steps * width <= limit
}

/// Whether a plan is a long one: some owner's span ends past the short context. Its graph steps
/// run the workers' long verify graph; every worker sees the same plan and decides alike.
pub fn plan_long(plan: &Value) -> bool {
    plan["ranks"].as_array().into_iter().flatten()
        .flat_map(|batch| batch["sequences"].as_array().into_iter().flatten())
        .any(|span| span["positions"]["end"].as_u64()
            .is_some_and(|end| end > ig_engine::pro_geometry::SHORT_MAX_CONTEXT as u64))
}

/// Every owner's graph vote for a padded step of `rows` physical rows: the short geometry's
/// (9,472 positions, 37-page tables), or the long one's on a long plan (the long verify graph).
fn expected_vote(rows: usize, mode: &Value, long: bool) -> Value {
    let (context, table_words) = if long {
        (ig_engine::pro_geometry::LONG_MAX_CONTEXT, ig_engine::pro_geometry::LONG_TABLE_PAGES)
    } else {
        (9472, 37)
    };
    json!({"schema": 1, "rows": rows, "owners": OWNERS, "context": context,
           "swa_row_words": 4, "compressed_table_words": table_words, "row_order": "active_prefix",
           "moe": mode, "head": "native_bf16_tp8", "c4_index": "paged-f32"})
}

pub fn padded_decode_bucket(plan: &Value, context: u64) -> Option<usize> {
    if plan.is_null() || plan["mode"] != "decode" {
        return None;
    }
    let ranks = plan["ranks"].as_array()?;
    let offsets = plan["global_token_offsets"].as_array()?;
    let modes = plan["rank_modes"].as_array()?;
    if ranks.len() != OWNERS || offsets.len() != OWNERS + 1 || offsets[0] != 0 || modes.len() != OWNERS {
        return None;
    }
    // R2 D-3: the MTP verify graph also takes [bonus, draft ..] spans (R3 9.36: up to
    // eight rows; the workers check the span against their graph's lanes).
    let verify = ig_engine::pro_host::settings::on("IG_PRO_VERIFY_GRAPH");
    // Device sampling: only the verify graph draws sampled spans (after its
    // replay); the plain decode graphs keep the in-graph argmax, so a sampled
    // step without the verify graph runs eager.
    if !verify && ranks.iter().any(|batch| batch["sampling"].as_array().is_some_and(|rows| !rows.is_empty())) {
        return None;
    }
    let mut maximum = 0usize;
    for (owner, (phase, batch)) in modes.iter().zip(ranks).enumerate() {
        let rows = batch["tokens"].as_array()?.len();
        let sequences = batch["sequences"].as_array()?;
        let expected_phase = if rows > 0 { json!("decode") } else { Value::Null };
        let span_rows = offsets[owner + 1].as_u64()? as i64 - offsets[owner].as_u64()? as i64;
        if (!verify && rows != sequences.len()) || sequences.len() > SLOTS || *phase != expected_phase
            || span_rows != rows as i64
        {
            return None;
        }
        let mut previous: i64 = -1;
        let mut row = 0;
        for span in sequences {
            let slot = &span["slot"];
            let index = slot["index"].as_i64()?;
            let start = span["positions"]["start"].as_u64()?;
            let width = (span["tokens"]["end"].as_u64()? as usize).checked_sub(row)?;
            if slot["owner"].as_u64()? != owner as u64
                || !(previous < index && index < SLOTS as i64)
                || !(width == 1 || (verify && (2..=8).contains(&width)))
                || span["tokens"] != json!({"start": row, "end": row + width})
                || !(0 < start && start < context)
                || span["positions"]["end"].as_u64()? != start + width as u64
                || span["sample"] != json!(true)
            {
                return None;
            }
            previous = index;
            row += width;
        }
        if row != rows {
            return None;
        }
        maximum = maximum.max(sequences.len());
    }
    if verify {
        // The verify graph has one shape: 32-row lanes with padded rows.
        return (maximum > 0).then_some(SLOTS);
    }
    DECODE_GRAPH_BUCKETS.iter().copied().find(|&key| 0 < maximum && maximum <= key)
}

impl Batcher {
    pub fn new(mut workers: WorkerGroup, cfg: Config, source: Source, observe: Observe,
               planner_spec: &ProcessSpec, epoch: u64) -> R<Self> {
        if !cfg.padded_live || !cfg.assets.is_object() || cfg.prefill_rows != 8192 || cfg.max_context != 9472 {
            return Err("the Rust serve front end ports the live padded B32 service only".into());
        }
        let wire = object(vec![("wire_schema", json!(WIRE))]);
        let live = workers.broadcast("enable_b32_graph_live", "enable_b32_graph_live", wire.clone(), EXCHANGE_TIMEOUT)?;
        let limits: Vec<u64> = live.iter().filter_map(|reply| reply["max_replays"].as_u64()).collect();
        if limits.len() != OWNERS || limits.iter().any(|&limit| limit != limits[0] || limit < 1) {
            return Err("Native live graph replay limit differs by owner".into());
        }
        let begun = workers.broadcast(
            "begin_slots", "slots_begun", merge(wire.clone(), &object(vec![("epoch", json!(epoch))])), EXCHANGE_TIMEOUT)?;
        for (owner, reply) in begun.iter().enumerate() {
            if (reply["owner"].as_u64(), reply["epoch"].as_u64(), reply["slots_per_owner"].as_u64(),
                reply["max_context"].as_u64(), reply["attention_backend"].as_str())
                != (Some(owner as u64), Some(epoch), Some(SLOTS as u64), Some(cfg.max_context),
                    Some("packed_flashmla_v4_eager"))
            {
                return Err("Continuous Pro worker slot geometry differs".into());
            }
        }
        let owner_caches = std::array::from_fn(|owner| OwnerCache {
            kv_pages: begun[owner]["kv_pages"].as_u64().unwrap_or(0), ..OwnerCache::default()
        });
        let started = monotonic_ns();
        let capture = workers.broadcast(
            "prime_b32_slot_graph", "prime_b32_slot_graph",
            merge(wire, &object(vec![("assets", cfg.assets.clone())])), EXCHANGE_TIMEOUT)?;
        let finished = monotonic_ns();
        let capture_step = json!({"epoch": epoch, "ordinal": 0});
        for (owner, row) in capture.iter().enumerate() {
            let buckets: Vec<usize> = row["physical_buckets"].as_array()
                .map(|items| items.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_else(|| vec![SLOTS]);
            if row["rank"].as_u64() != Some(owner as u64) || row["owner"].as_u64() != Some(owner as u64)
                || row["rows"].as_u64() != Some(SLOTS as u64)
                || row["captures"].as_u64() != Some(cfg.physical_buckets.len() as u64)
                || row["capture_step"] != capture_step || buckets != cfg.physical_buckets
            {
                return Err("Native B32 startup capture lacks eight agreeing owners".into());
            }
        }
        // Retirements ride receipts and merged steps only inside live verify
        // episodes with in-episode retirement, the continuation and receipt-only commits.
        if episode_free() && !(episode_retire() && ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE")
            && ig_engine::pro_host::settings::on("R2_PRO_COMMIT_RECEIPT_ONLY")
            && ig_engine::pro_host::settings::on("R2_PRO_FUSED_STEP"))
        {
            return Err("episode_free_decode needs episode_retire, verify_continue, receipt-only commits \
                        and fused steps".into());
        }
        let planner = PlannerLink::start(planner_spec, epoch)?;
        // An external source handles each event itself (`Sink::Keyed`).
        let publisher = if ig_engine::pro_host::settings::on("R2_PRO_ASYNC_PUBLISH")
            && !matches!(source, Source::External(_))
        {
            Some(spawn_publisher()?)
        } else {
            None
        };
        let mut stats = Map::new();
        stats.insert("planner_in_process".into(), json!(planner.in_process()));
        stats.insert("fused_step".into(), json!(ig_engine::pro_host::settings::on("R2_PRO_FUSED_STEP")));
        stats.insert("startup_capture_ns".into(), json!((finished - started) as u64));
        Ok(Self {
            workers, owner_caches, lookup_counted: HashSet::new(), planner, replay_started: None, prefix_stats: vec![Value::Null; OWNERS],
            fused_step: ig_engine::pro_host::settings::on("R2_PRO_FUSED_STEP"), lap_at: None,
            idle_delayed: false,
            idle_delay: ig_engine::pro_host::settings::var("R2_PRO_IDLE_DELAY_MS").and_then(|ms| ms.parse().ok()).map(Duration::from_millis), laps: Vec::new(), deferred_commit: None, continue_granted: None, pending_retire: None, continuation_blocked: false, long_room_short: Vec::new(), publisher, held: Vec::new(), deferred_arrivals: Vec::new(),
            graph_max_replays: limits[0], cfg, source, observe,
            graph_receipt: None, graph_episode_replays: 0, graph_episode_positions: 0, capture_step: Some(capture_step),
            graph_start: None, live: BTreeMap::new(), prefix_matched: HashMap::new(), sent_prompts: SentPrompts::default(), finished_held: HashMap::new(), last_step: Value::Null, stats,
            counters: HashMap::new(),
        })
    }

    pub fn into_workers(self) -> WorkerGroup {
        let Self { mut planner, workers, .. } = self;
        planner.close();
        workers
    }

    fn bump(&mut self, key: &'static str, by: u64) {
        *self.counters.entry(key).or_insert(0) += by;
    }

    /// Time since the previous lap of this graph step into `key`.
    fn lap(&mut self, key: &'static str) {
        if let Some(previous) = self.lap_at {
            let now = monotonic_ns();
            self.laps.push((key, (now - previous) as u64));
            self.lap_at = Some(now);
        }
    }

    /// End the fused cycle's laps; `keep` counts them.
    fn end_laps(&mut self, keep: bool) {
        self.lap_at = None;
        let laps = std::mem::take(&mut self.laps);
        if keep && !laps.is_empty() {
            for (key, ns) in laps {
                self.bump(key, ns);
            }
            self.bump("t_cycles", 1);
        }
    }

    /// Each rank's prepare reply carries its cumulative serving-time HBM
    /// budget dips; the counter holds their sum.
    fn note_hbm_reserve_dips(&mut self, replies: &[Value]) {
        let total: u64 = replies.iter().filter_map(|reply| reply["hbm_reserve_dips"].as_u64()).sum();
        let counter = self.counters.entry("hbm_reserve_dips").or_insert(0);
        *counter = (*counter).max(total);
    }

    /// The counters `/metrics` exports: the prefix-cache ones (`prefix_*`, the
    /// batcher's own and the owners' tree counters it last collected) and
    /// [`SCHEDULER_COUNTERS`].
    pub fn prefix_counters(&self) -> Vec<(&'static str, u64)> {
        exported_counters(&self.counters)
    }

    /// Each owner's KV pages and prefix-cache lookups, for `/metrics`.
    pub fn owner_caches(&self) -> [OwnerCache; OWNERS] {
        self.owner_caches
    }

    /// Serving-time HBM budget dips over all ranks so far.
    pub fn hbm_reserve_dips(&self) -> Option<u64> {
        self.counters.get("hbm_reserve_dips").copied()
    }

    pub fn counters(&self) -> Value {
        let mut counters: Map<String, Value> = self.counters.iter().map(|(k, v)| ((*k).to_string(), json!(v))).collect();
        for (op, [serialize, write, wait, count, skew, transport, queue, turnaround]) in &self.workers.io {
            counters.insert(format!("io.{op}"), json!({"serialize_ns": serialize, "write_ns": write,
                "wait_ns": wait, "count": count, "emit_skew_ns": skew, "transport_ns": transport,
                "queue_ns": queue, "turnaround_ns": turnaround}));
        }
        Value::Object(counters)
    }

    fn trace(&mut self, phase: &str, plan: &Value) {
        let graph = self.graph_receipt.is_some();
        if let Some(out) = self.observe.step_trace.as_mut() {
            let tokens: Vec<usize> = plan["ranks"].as_array().map(|ranks| ranks.iter()
                .map(|rank| rank["tokens"].as_array().map_or(0, Vec::len)).collect()).unwrap_or_default();
            let row = json!({"t": monotonic_ns() as u64, "phase": phase, "step": plan["id"]["ordinal"],
                             "epoch": plan["id"]["epoch"], "mode": plan["mode"],
                             "rank_modes": plan["rank_modes"], "tokens": tokens, "graph": graph});
            let _ = writeln!(out, "{row}");
        }
    }

    fn broadcast(&mut self, operation: &str, response: &str, fields: Map<String, Value>) -> R<Vec<Value>> {
        self.end_laps(false);
        self.release_held(false)?;
        self.flush_commit()?;
        self.workers.broadcast(operation, response, fields, EXCHANGE_TIMEOUT)
    }

    /// Send a deferred graph commit on its own (see `deferred_commit`).
    fn flush_commit(&mut self) -> R<()> {
        if let Some((fields, step, digest)) = self.deferred_commit.take() {
            let started = monotonic_ns();
            let committed = self.workers.broadcast("commit_slots", "slots_committed", fields, EXCHANGE_TIMEOUT)?;
            self.bump("commit_broadcast_ns", (monotonic_ns() - started) as u64);
            self.bump("flushed_commits", 1);
            verify_step(&committed, &step, &digest)?;
        }
        self.flush_retire()
    }

    /// Send retirements that waited for a merged packet on their own,
    /// as `retire` does without `episode_free_decode` (after the commit they follow).
    fn flush_retire(&mut self) -> R<()> {
        let Some((step, owners)) = self.pending_retire.take() else { return Ok(()) };
        self.bump("flushed_retirements", 1);
        self.exchange_retire(&step, &owners)
    }

    /// The `retire_slots` exchange with the owners in `owners`; each echoes its slots.
    fn exchange_retire(&mut self, step: &Value, owners: &[(usize, Vec<Value>)]) -> R<()> {
        let fields: Vec<(usize, Map<String, Value>)> = owners.iter()
            .map(|(owner, owned)| (*owner, object(vec![("wire_schema", json!(WIRE)), ("step", step.clone()),
                                                       ("slots", json!(owned))])))
            .collect();
        let replies = self.workers.exchange("retire_slots", "slots_retired", fields, EXCHANGE_TIMEOUT)?;
        for ((owner, owned), reply) in owners.iter().zip(&replies) {
            if reply["owner"].as_u64() != Some(*owner as u64) || reply["step"] != *step || reply["slots"] != json!(owned) {
                return Err("Native worker retired a different slot".into());
            }
        }
        Ok(())
    }

    /// The retirements riding a merged packet for committed `step`
    /// (`retire` field), taken from `pending_retire`; none: `None`.
    fn take_merged_retire(&mut self, step: &Value) -> R<Option<Value>> {
        let Some((pending, owners)) = self.pending_retire.take() else { return Ok(None) };
        if pending != *step {
            return Err("Native merged retirement does not follow its committed step".into());
        }
        self.bump("merged_retirements", 1);
        Ok(Some(json!({"step": pending, "owners": owners.iter().map(|(owner, owned)| json!([owner, owned])).collect::<Vec<_>>()})))
    }

    fn wants_prefill_timing(&mut self, plan: &Value) -> bool {
        let Some((_, skip, count)) = self.observe.prefill_timing.as_ref().map(|(_, s, c)| ((), *s, *c)) else {
            return false;
        };
        let variable = self.observe.prefill_timing_variable;
        let full = plan["rank_modes"].as_array().zip(plan["ranks"].as_array()).is_some_and(|(modes, ranks)| {
            modes.iter().zip(ranks).any(|(mode, rank)| {
                *mode == "prefill" && rank["tokens"].as_array().is_some_and(|tokens| if variable {
                    !tokens.is_empty() && tokens.len() < self.cfg.prefill_rows
                } else {
                    tokens.len() == self.cfg.prefill_rows
                })
            })
        });
        if !full {
            return false;
        }
        self.observe.prefill_steps += 1;
        (skip + 1..=skip + count).contains(&self.observe.prefill_steps)
    }

    fn graph_key(&self, plan: &Value) -> Option<usize> {
        // Long geometry: a long plan's spans reach past the short context; its bucket is the long
        // verify graph's, bounded by the long context.
        let context = if plan_long(plan) { ig_engine::pro_geometry::LONG_MAX_CONTEXT as u64 } else { self.cfg.max_context };
        padded_decode_bucket(plan, context).filter(|key| self.cfg.physical_buckets.contains(key))
    }

    fn b32_plan(&self, plan: &Value) -> bool {
        match self.graph_key(plan) {
            None => false,
            Some(key) => match &self.graph_start {
                None => true,
                // An episode keeps its geometry: a plan of the other one ends it.
                Some(start) => key as u64 == start.get("physical_rows").and_then(Value::as_u64).unwrap_or(SLOTS as u64)
                    && start.get("long").and_then(Value::as_bool).unwrap_or(false) == plan_long(plan),
            },
        }
    }

    fn any_cancelled(&self) -> bool {
        self.live.values().any(|item| item.cancelled.load(Ordering::SeqCst))
    }

    fn queue_empty(&mut self) -> R<bool> {
        let value = match &mut self.source {
            Source::Live(shared) => shared.empty(),
            Source::Replay(events) => match events.pop_front() {
                Some(ReplayEvent::QueueEmpty(value)) => value,
                _ => return Err("replay diverged: the recording has no forecast gate here".into()),
            },
            Source::Probe(_) => true,
            Source::External(intake) => intake.empty(),
        };
        if let Some(out) = self.observe.record.as_mut() {
            let _ = writeln!(out, "{}", json!({"t": "qe", "v": value}));
        }
        Ok(value)
    }

    /// Whether the graph episode has room for `steps` more replays: within the replay count and,
    /// at the widest span the next replays can take, within the journal window of each slot.
    fn episode_room(&self, steps: u64) -> bool {
        episode_room(self.graph_episode_replays, self.graph_episode_positions, steps, next_step_width(),
                     self.graph_max_replays)
    }

    fn overlap_forecast(&mut self, plan: &Value) -> R<Option<Value>> {
        if !self.cfg.overlap_decode || self.graph_key(plan) != Some(SLOTS) || self.graph_receipt.is_none()
            || !self.episode_room(2)
        {
            return Ok(None);
        }
        if !self.queue_empty()? || self.any_cancelled() {
            return Ok(None);
        }
        self.bump("forecast_requests", 1);
        let started = monotonic_ns();
        let proposed = self.planner.exchange("decode_future", object(vec![("step", plan["id"].clone())]))?;
        self.bump("forecast_host_ns", (monotonic_ns() - started) as u64);
        let future = proposed["future"].clone();
        let mut successor = plan["id"].clone();
        successor["ordinal"] = json!(plan["id"]["ordinal"].as_u64().unwrap_or(0) + 1);
        if proposed["step"] != plan["id"]
            || (!future.is_null() && (future["producer"] != plan["id"] || future["step"] != successor))
        {
            return Err("Native planner future does not identify the immediate producer".into());
        }
        if !future.is_null() {
            self.bump("forecast_hits", 1);
            return Ok(Some(future));
        }
        Ok(None)
    }

    fn future_fields(future: &Option<Value>) -> Map<String, Value> {
        match future {
            None => Map::new(),
            Some(future) => object(vec![("future", future.clone()), ("future_sha256", json!(canonical_digest(future)))]),
        }
    }

    fn prepare_future_vote(&mut self, future: Option<Value>, fields: Map<String, Value>, prepared: &[Value])
        -> R<(Option<Value>, Map<String, Value>)> {
        if future.is_none() {
            return Ok((None, Map::new()));
        }
        if prepared.iter().any(|reply| reply.get("future_sha256") != fields.get("future_sha256")
                               || !reply["future_capacity"].is_boolean()) {
            return Err("Native future reservation vote differs across ranks".into());
        }
        if !prepared.iter().all(|reply| reply["future_capacity"] == json!(true)) {
            self.bump("capacity_fallbacks", 1);
            return Ok((None, Map::new()));
        }
        Ok((future, fields))
    }

    /// `agreed_full_decode_b32_vote` with padded=True. A long plan expects every owner's vote for
    /// the long geometry (the long verify graph); a short plan today's.
    fn agreed_vote(&self, replies: &[Value], physical: Option<usize>, long: bool) -> R<bool> {
        if replies.len() != OWNERS || replies.iter().any(|reply| reply.get("full_decode_b32_vote").is_none()) {
            return Err("Native FULL decode requires eight explicit prepared votes".into());
        }
        let non_null: Vec<&Value> = replies.iter().map(|reply| &reply["full_decode_b32_vote"])
            .filter(|vote| !vote.is_null()).collect();
        if non_null.is_empty() {
            return Ok(false);
        }
        let vote = non_null[0];
        let mode = vote.get("moe").cloned().unwrap_or(Value::Null);
        let Some(rows) = physical else {
            return Err("Native FULL decode prepared graph geometry differs by rank".into());
        };
        let expected = expected_vote(rows, &mode, long);
        if self.cfg.max_context != 9472 || !DECODE_GRAPH_BUCKETS.contains(&rows)
            || !(mode == "w4a8" || mode == "w4a4")
            || non_null.iter().any(|candidate| **candidate != expected)
        {
            return Err("Native FULL decode prepared graph geometry differs by rank".into());
        }
        Ok(non_null.len() == OWNERS)
    }

    fn check_graph_replies(&self, plan: &Value, done: &[Value]) -> R<()> {
        let key = self.graph_key(plan);
        for (rank, reply) in plan["ranks"].as_array().ok_or("plan ranks absent")?.iter().zip(done) {
            let proof = json!({"layers": 61, "rows": key, "replays": 1,
                               "real_rows": rank["sequences"].as_array().map_or(0, Vec::len),
                               "padded_routes_checked": true});
            if reply["decode_graph"] != proof || reply.get("capture_step") != self.capture_step.as_ref() {
                return Err("Native live graph epoch, geometry or padded routes differ".into());
            }
        }
        Ok(())
    }

    /// The graph episode start (`record_native_launch` graph branch).
    fn mark_graph_start(&mut self, plan: &Value, digest: &str, graph: bool) {
        if graph && self.graph_receipt.is_none() {
            self.graph_start = Some(object(vec![
                ("first_step", plan["id"].clone()), ("first_plan_sha256", json!(digest)),
                ("long", json!(plan_long(plan))),
            ]));
        }
    }

    /// The long prefix cache: note the owners whose completion `done` found their long region
    /// short of their residents' next steps (a completion without the field, as without the long
    /// prefix cache, has room).
    fn note_long_room(&mut self, done: &[Value]) {
        self.long_room_short = long_room_short(done);
        if !self.long_room_short.is_empty() {
            self.bump("prefix_long_room_short", 1);
        }
    }

    /// The long prefix cache: one or more owners refused the eager step `plan` before it
    /// launched anywhere, their long region unable to hold it even after their trees' eviction
    /// (`prepared`: every owner's reply). Every owner discards it (giving back what it staged)
    /// and the planner drops it and retracts a request on each refusing owner, SGLang's
    /// `retract_decode`; the next pass plans again. No request fails for it unless it is the
    /// last one on its owner ([`Self::retract_for_long_room`]). The same for owners whose short
    /// region or SWA pool ran short (`short_room`: tree pages a host write-through in flight
    /// keeps locked): a request is retracted there too, never ended.
    fn refuse_for_long_room(&mut self, plan: &Value, step: &Value, digest: &str, prepared: &[Value]) -> R<()> {
        let refusing = |key: &str| -> Vec<usize> {
            prepared.iter().enumerate()
                .filter(|(_, reply)| reply.get(key).is_some())
                .map(|(owner, _)| owner)
                .collect()
        };
        let (owners, short_owners) = (refusing("long_short"), refusing("short_room"));
        let fields = merge(object(vec![("wire_schema", json!(WIRE))]), &receipt_fields(step, digest));
        if !owners.is_empty() {
            self.trace("long_room_refused", plan);
            self.bump("prefix_long_room_refusals", 1);
        }
        if !short_owners.is_empty() {
            self.trace("short_room_refused", plan);
            self.bump("prefix_short_room_refusals", 1);
        }
        let discarded = self.broadcast("discard_prepared_slots", "slots_discarded", fields)?;
        verify_step(&discarded, step, digest)?;
        self.retract_for_room(Some(step), &owners, &short_owners)
    }

    /// The long prefix cache's last line of defence: have the planner retract one request on
    /// each of `owners`, whose long region ran short (`step`: the dispatched step they refused,
    /// already discarded). An owner with a single long-page holder left ends that request
    /// instead (SGLang's `FINISH_ABORT` of the last request): its client gets the reason, the
    /// next pass cancels it, a counter and one log line record it, and the workers go on.
    fn retract_for_long_room(&mut self, step: Option<&Value>, owners: &[usize]) -> R<()> {
        self.retract_for_room(step, owners, &[])
    }

    /// [`Self::retract_for_long_room`] for `owners`, and one retraction on each of
    /// `short_owners`, whose short region ran short (never an end of a request there).
    fn retract_for_room(&mut self, step: Option<&Value>, owners: &[usize], short_owners: &[usize]) -> R<()> {
        let mut fields = vec![("step", step.cloned().unwrap_or(Value::Null)), ("owners", json!(owners))];
        if !short_owners.is_empty() {
            fields.push(("short_owners", json!(short_owners)));
        }
        let reply = self.planner.exchange("retract_for_long_room", object(fields))?;
        if let Some(count) = reply["requeued_unstarted"].as_u64() {
            self.counters.insert("requeued_unstarted", count);
        }
        let retracted = reply["retracted"].as_array().map_or(0, Vec::len);
        self.bump("prefix_long_room_retractions", retracted as u64);
        for request in reply["aborts"].as_array().into_iter().flatten() {
            let key = identity(request)?;
            // Ended once: the next pass's cancellation retires it.
            if !self.live.get(&key).is_some_and(|item| !item.cancelled.swap(true, Ordering::SeqCst)) {
                continue;
            }
            self.bump("prefix_long_room_aborts", 1);
            let reason = "the request alone needs more long-context KV pages than its owner can hold".to_string();
            let item = self.live.get(&key).expect("a live request");
            eprintln!("PRO_LONG_ROOM_ABORT {}", json!({"request": request, "owner": item.owner(), "reason": reason}));
            if self.publisher.is_some() {
                item.queue(&mut self.held, Event::Refused(reason));
            } else {
                item.deliver(Event::Refused(reason));
            }
        }
        Ok(())
    }

    fn finish_graph(&mut self) -> R<()> {
        let Some((step, digest)) = self.graph_receipt.clone() else { return Ok(()) };
        let fields = merge(object(vec![("wire_schema", json!(WIRE))]), &receipt_fields(&step, &digest));
        let replies = self.broadcast("finish_b32_graph_live_epoch", "b32_graph_live_epoch_finished", fields)?;
        verify_step(&replies, &step, &digest)?;
        let start = self.graph_start.as_ref().ok_or("Native live graph finished without its first actual launch")?;
        let captures = u64::from(self.capture_step.as_ref() == start.get("first_step"));
        for reply in &replies {
            if reply["captures"].as_u64() != Some(captures)
                || reply["replays"].as_u64() != Some(self.graph_episode_replays)
                || reply.get("capture_step") != self.capture_step.as_ref()
                || (self.cfg.physical_buckets.len() > 1 && reply.get("physical_rows") != start.get("physical_rows"))
            {
                return Err("Native live graph finish counters or capture identity differ".into());
            }
        }
        self.bump("graph_episodes", 1);
        self.replay_started = None;
        self.graph_start = None;
        self.graph_receipt = None;
        self.graph_episode_replays = 0;
        self.graph_episode_positions = 0;
        Ok(())
    }

    /// Retire the slots `events` end, after committed `step`; `committed` is that step's plan
    /// when the caller has it (a live verify episode takes only retirements of its spans).
    fn retire(&mut self, events: &[Value], step: &Value, committed: Option<&Value>) -> R<()> {
        let (slots, finished_tokens) = retirements(events, &self.live, &mut self.finished_held, &mut self.sent_prompts, prefix_cache())?;
        for item in slots.iter().flat_map(|(_, owned)| owned) {
            // Its owner's retirement releases or finishes the match.
            self.prefix_matched.remove(&identity(&item["request"])?);
        }
        if slots.is_empty() {
            return Ok(());
        }
        if finished_tokens > 0 {
            // Form B: a retirement that carries finished tokens for the trees.
            self.bump("prefix_retire_tokens", finished_tokens);
        }
        // Only spans of the committed step retire inside a live verify episode; any other
        // retirement goes out after the episode ends, checked against the slot cursors.
        if retirement_ends_episode(self.graph_receipt.is_some(), self.continue_granted.is_some(), committed, events)? {
            self.bump("outside_retirement_episode_ends", 1);
            self.finish_graph()?;
        }
        // Inside a live verify episode whose next packet is a receipt
        // (a continuation runs) or a merged step (a deferred commit waits), the
        // retirement rides that packet; the commit is not flushed for it.
        if episode_free() && episode_retire() && self.graph_receipt.is_some()
            && (self.continue_granted.is_some() || self.deferred_commit.is_some())
        {
            match self.pending_retire.as_mut() {
                Some((pending, owners)) if pending == step => {
                    for (owner, owned) in slots {
                        match owners.iter_mut().find(|(o, _)| *o == owner) {
                            Some((_, list)) => list.extend(owned),
                            None => owners.push((owner, owned)),
                        }
                    }
                }
                Some(_) => return Err("Native retirements of two steps wait for one packet".into()),
                None => self.pending_retire = Some((step.clone(), slots)),
            }
            return Ok(());
        }
        // R2 E-4 F5a: inside a live episode the workers read it as an episode packet.
        self.flush_commit()?;
        let exchange = monotonic_ns();
        self.exchange_retire(step, &slots)?;
        if finished_tokens > 0 {
            self.bump("prefix_retire_ns", (monotonic_ns() - exchange) as u64);
        }
        Ok(())
    }

    /// Form B: submit `requests` without planning, end a running episode
    /// (the workers match outside it), have each owner match and lock its new
    /// requests' prefixes, and start every hit at its cached length. Returns
    /// the planner's request ids, in submission order.
    /// `/flush_cache`: with no request live, every owner
    /// evicts its tree's `tier` (`device`, `host` or `all`); a running graph
    /// episode ends first. Returns the evicted device and host tokens.
    pub fn flush_prefix_cache(&mut self, tier: &str) -> R<(u64, u64)> {
        if !prefix_cache() {
            return flush_with_cache_off(tier);
        }
        if !self.live.is_empty() {
            return Err(format!("busy: {} requests live", self.live.len()).into());
        }
        self.settle_continuation()?;
        if self.graph_receipt.is_some() {
            self.finish_graph()?;
        }
        let replies = self.broadcast("flush_prefix_cache", "prefix_flushed",
            object(vec![("wire_schema", json!(WIRE)), ("tier", json!(tier))]))?;
        let flushed = flush_replies(&replies)?;
        self.bump("prefix_flushes", 1);
        Ok(flushed)
    }

    /// An idle or stopping server (no request live): every owner advances
    /// its host-tier write-throughs and disk backups in flight for at most
    /// `wait`, evicting nothing. The workers otherwise move them only when a
    /// step is prepared, so the last prompts before a quiet spell would not
    /// reach the host and disk tiers, nor survive a restart. A running graph
    /// episode ends first, as for `/flush_cache`. Returns whether every owner
    /// has nothing left in flight; true at once with the prefix cache off (an
    /// owner without a host tier answers at once).
    pub fn settle_prefix_backups(&mut self, wait: Duration) -> R<bool> {
        if !prefix_cache() {
            return Ok(true);
        }
        if !self.live.is_empty() {
            return Ok(false);
        }
        self.settle_continuation()?;
        if self.graph_receipt.is_some() {
            self.finish_graph()?;
        }
        let wait_ms = u64::try_from(wait.as_millis()).unwrap_or(u64::MAX);
        let replies = self.broadcast("settle_prefix_backups", "prefix_backups_settled",
            object(vec![("wire_schema", json!(WIRE)), ("wait_ms", json!(wait_ms))]))?;
        for reply in &replies {
            if let Some(owner) = reply["owner"].as_u64().filter(|&owner| (owner as usize) < OWNERS) {
                self.prefix_stats[owner as usize] = reply["cache_stats"].clone();
            }
        }
        self.publish_prefix_stats();
        Ok(backups_settled(&replies))
    }

    /// The owners' cumulative tree counters (summed over ranks, as gauges), from each owner's
    /// latest `cache_stats`.
    fn publish_prefix_stats(&mut self) {
        for (key, name) in [("prefix_evictions", "evictions"), ("prefix_evict_ns", "evict_ns"),
                            ("prefix_evicted_full_tokens", "evicted_full_tokens"),
                            ("prefix_evicted_swa_tokens", "evicted_swa_tokens"),
                            ("prefix_extra_swa_reclaims", "extra_swa_reclaims"),
                            ("prefix_long_evictions", "long_evictions"),
                            ("prefix_long_evicted_full_tokens", "long_evicted_full_tokens"),
                            ("prefix_long_free_pages", "long_free_pages"),
                            ("prefix_finish_skips", "finish_skips"),
                            ("prefix_checkpoints", "checkpoints"),
                            ("prefix_checkpoint_page_skips", "checkpoint_page_skips"),
                            ("prefix_checkpoint_window_skips", "checkpoint_window_skips"),
                            ("prefix_checkpoint_state_skips", "checkpoint_state_skips"),
                            ("prefix_finish_tombstone_skips", "finish_tombstone_skips"),
                            ("prefix_finish_tombstone_lost", "finish_tombstone_lost"),
                            ("prefix_finish_skip_cursor_ahead", "finish_skip_cursor_ahead"), ("prefix_finish_skip_cursor_behind", "finish_skip_cursor_behind"),
                            ("prefix_finish_skip_pages", "finish_skip_pages"), ("prefix_finish_skip_protected", "finish_skip_protected"),
                            ("prefix_finish_skip_ahead_rows", "finish_skip_ahead_rows"),
                            ("prefix_finish_ahead_inserts", "finish_ahead_inserts"),
                            ("prefix_tree_full_tokens", "tree_full_tokens"), ("prefix_tree_swa_tokens", "tree_swa_tokens"),
                            ("prefix_held_locks", "held_locks"), ("prefix_waiting_pins", "waiting_pins"),
                            ("prefix_host_hit_tokens", "host_hit_tokens"), ("prefix_host_backup_tokens", "host_backup_tokens"),
                            ("prefix_host_backup_bytes", "host_backup_bytes"),
                            ("prefix_host_load_back_bytes", "host_load_back_bytes"),
                            ("prefix_host_load_starts", "host_load_starts"),
                            ("prefix_host_load_wait_ns", "host_load_wait_ns"),
                            ("prefix_host_load_no_slot_matches", "host_load_no_slot_matches"),
                            ("prefix_host_load_probes", "host_load_probes"),
                            ("prefix_host_load_lent_short_pages", "host_load_lent_short_pages"),
                            ("prefix_host_load_lent_long_pages", "host_load_lent_long_pages"),
                            ("prefix_host_load_room_evicted_full_tokens", "host_load_room_evicted_full_tokens"),
                            ("prefix_host_load_no_room", "host_load_no_room"),
                            ("prefix_host_load_probe_mismatches", "host_load_probe_mismatches"),
                            ("prefix_host_load_start_probes", "host_load_start_probes"),
                            ("prefix_host_load_late_starts", "host_load_late_starts"),
                            ("prefix_host_load_room_ns", "host_load_room_ns"),
                            ("prefix_host_load_room_wait_ns", "host_load_room_wait_ns"),
                            ("prefix_disk_prefetched_tokens", "disk_prefetched_tokens"),
                            ("prefix_disk_prefetch_unfulfilled_tokens", "disk_prefetch_unfulfilled_tokens"),
                            ("prefix_disk_backup_pages", "disk_backup_pages"),
                            ("prefix_admit_ns", "admit_ns"), ("prefix_finish_ns", "finish_ns"),
                            ("prefix_release_ns", "release_ns"), ("prefix_checkpoint_ns", "checkpoint_ns"),
                            ("prefix_check_events_ns", "check_events_ns"), ("prefix_ensure_room_ns", "ensure_room_ns")] {
            // Each owner's latest counters: a match reaches only the owners it names.
            let total: u64 = self.prefix_stats.iter().filter_map(|stats| stats[name].as_u64()).sum();
            if self.prefix_stats.iter().any(|stats| !stats.is_null()) {
                self.counters.insert(key, total);
            }
        }
    }

    /// The planner's answer to `submitted` (`ids` aligned with it, `null` for a request it refused,
    /// `rejected` its reasons by index): the requests it took go live; one it refused as invalid
    /// ends alone with `Event::Refused` (the others and the batcher go on); one refused for a full
    /// queue waits with the held arrivals and is submitted again by a later pass.
    fn admit_submitted(&mut self, ids: &[Value], rejected: &Value, submitted: Vec<Submission>) -> R<()> {
        for (index, (request_id, item)) in ids.iter().zip(submitted).enumerate() {
            if !request_id.is_null() {
                self.live.insert(identity(request_id)?, item);
                continue;
            }
            let entry = rejected.as_array().into_iter().flatten().find(|entry| entry["index"].as_u64() == Some(index as u64))
                .ok_or("the planner refused a request without a reason")?;
            if entry["kind"] == "queue_full" {
                self.bump("planner_queue_full", 1);
                self.deferred_arrivals.push(item);
                continue;
            }
            self.bump("planner_refused", 1);
            let reason = format!("the Pro scheduler refused the request ({})", entry["error"].as_str().unwrap_or("invalid"));
            if self.publisher.is_some() {
                item.queue(&mut self.held, Event::Refused(reason));
                item.queue(&mut self.held, Event::End);
            } else {
                item.deliver(Event::Refused(reason));
                item.deliver(Event::End);
            }
        }
        Ok(())
    }

    /// Form B: the planner retires a cancelled request without a slot when no step of it ran
    /// (still waiting, or admitted before its first prefill chunk), so no retirement reaches
    /// its owner; the owner releases the match it holds for it (tree lock, branch-point pin)
    /// here instead. Cancellations come with `plan`, between steps; a request the long region
    /// requeued comes with `plan` or with a step's completion, where a graph episode may run:
    /// the owners release outside it, so it ends first, as for a retirement of no span of the
    /// step. Once this returns, the owners can match the request again.
    fn release_unstarted_matches(&mut self, events: &[Value]) -> R<()> {
        let owners = unstarted_releases(events, &mut self.prefix_matched)?;
        for (owner, requests) in &owners {
            for request in requests {
                self.sent_prompts.leave(*owner, identity(request)?);
            }
        }
        if owners.is_empty() {
            return Ok(());
        }
        if self.continue_granted.is_some() {
            // The planner retracts nothing at a completion whose continuation runs.
            return Err("Native match release while a verify continuation runs".into());
        }
        self.finish_graph()?;
        // As `exchange_prefix_matches`: the pending publications and a deferred commit go first.
        self.end_laps(false);
        self.release_held(true)?;
        self.flush_commit()?;
        let fields: Vec<(usize, Map<String, Value>)> = owners.iter()
            .map(|(owner, requests)| (*owner, object(vec![("wire_schema", json!(WIRE)), ("requests", json!(requests))])))
            .collect();
        let replies = self.workers.exchange("release_prefix_matches", "prefix_matches_released", fields, EXCHANGE_TIMEOUT)?;
        for ((owner, requests), reply) in owners.iter().zip(&replies) {
            if reply["owner"].as_u64() != Some(*owner as u64) || reply["requests"] != json!(requests) {
                return Err("Native worker released other prefix matches".into());
            }
            self.prefix_stats[*owner] = reply["cache_stats"].clone();
        }
        self.bump("prefix_unstarted_releases", owners.iter().map(|(_, requests)| requests.len() as u64).sum());
        Ok(())
    }

    fn match_prefixes(&mut self, submitted: &[Submission], requests: &[Value]) -> R<(Vec<Value>, Value)> {
        let started = monotonic_ns();
        let result = self.planner.exchange("submit", object(vec![("requests", json!(requests))]))?;
        let ids = result["submitted"].as_array().cloned().ok_or("planner submitted list absent")?;
        if ids.len() != submitted.len() {
            return Err("Native planner submitted list differs".into());
        }
        if self.graph_receipt.is_some() {
            self.finish_graph()?;
            self.bump("prefix_episode_finishes", 1);
        }
        // A request the planner refused (`null`) is not matched.
        let sent = &mut self.sent_prompts;
        let queries: Vec<Value> = ids.iter().zip(submitted).filter(|(id, item)| !id.is_null() && needs_prefix_match(item))
            .map(|(id, item)| Ok(prefix_query(item.owner(), id, item, sent.match_request(item.owner(), identity(id)?))))
            .collect::<R<_>>()?;
        let (matched_requests, matched_tokens) = (queries.len() as u64,
            ids.iter().zip(submitted).filter(|(id, item)| !id.is_null() && needs_prefix_match(item))
                .map(|(_, item)| item.ids.len() as u64).sum::<u64>());
        for query in &queries {
            let owner = query["owner"].as_u64().ok_or("prefix query owner absent")? as usize;
            self.prefix_matched.insert(identity(&query["request"])?, owner);
        }
        let replies = self.exchange_prefix_matches(queries)?;
        let mut cached_tokens = 0u64;
        let mut hits: Vec<(Value, u32)> = Vec::new();
        let mut device_hits: HashMap<(u64, u64), u64> = HashMap::new();
        for reply in &replies {
            let owner = reply["owner"].as_u64().ok_or("prefix match reply owner absent")?;
            for hit in reply["hits"].as_array().ok_or("prefix match hits absent")? {
                let cached = hit["cached_tokens"].as_u64().ok_or("prefix match length absent")?;
                if cached == 0 {
                    continue;
                }
                let used = self.planner.exchange("set_cached_prefix", object(vec![
                    ("owner", json!(owner)), ("request", hit["request"].clone()), ("cached", json!(cached))]))?;
                if used["used"].as_bool() == Some(true) {
                    cached_tokens += cached;
                    self.bump("prefix_hits", 1);
                    hits.push((hit["request"].clone(), cached as u32));
                    device_hits.insert(identity(&hit["request"])?, device_hit(hit));
                }
            }
        }
        for (id, item) in ids.iter().zip(submitted) {
            let tokens = hits.iter().find(|(request, _)| request == id).map_or(0, |(_, cached)| *cached);
            item.deliver(Event::Cached { tokens });
            if !id.is_null() && needs_prefix_match(item) {
                let key = identity(id)?;
                count_lookup(&mut self.owner_caches[item.owner()], &mut self.lookup_counted, key, item.ids.len(),
                             device_hits.get(&key).copied().unwrap_or(0));
            }
        }
        self.publish_prefix_stats();
        self.bump("prefix_matched_requests", matched_requests);
        self.bump("prefix_cached_tokens", cached_tokens);
        self.bump("prefix_prompt_tokens", matched_tokens);
        self.bump("prefix_match_ns", (monotonic_ns() - started) as u64);
        Ok((ids, result["rejected"].clone()))
    }

    /// The owners' `match_prefix` answers to `queries` (no graph episode runs): each query to
    /// the rank that runs its request (or every query to every rank under
    /// `IG_PRO_PREFIX_MATCH_BROADCAST`). Takes each owner's cache counters from its reply.
    fn exchange_prefix_matches(&mut self, queries: Vec<Value>) -> R<Vec<Value>> {
        // The broadcast sends a deferred graph commit on its own first (one
        // more worker round trip than the cache-off path).
        if self.deferred_commit.is_some() {
            self.bump("prefix_match_flushed_commits", 1);
        }
        let broadcast = monotonic_ns();
        let replies = if prefix_match_broadcast() {
            self.broadcast("match_prefix", "prefix_matched",
                object(vec![("wire_schema", json!(WIRE)), ("requests", json!(queries))]))?
        } else {
            // Each query to the rank that runs the request: its `owner` is the
            // placement (the backend's, after any fallback from the routed
            // rank), the rank whose planner queue and pages it uses.
            let mut by_owner: Vec<(usize, Vec<Value>)> = Vec::new();
            for query in queries {
                let owner = query["owner"].as_u64().ok_or("prefix query owner absent")? as usize;
                match by_owner.iter_mut().find(|(o, _)| *o == owner) {
                    Some((_, owned)) => owned.push(query),
                    None => by_owner.push((owner, vec![query])),
                }
            }
            let fields: Vec<(usize, Map<String, Value>)> = by_owner.into_iter()
                .map(|(owner, owned)| (owner, object(vec![("wire_schema", json!(WIRE)), ("requests", json!(owned))])))
                .collect();
            // As `broadcast`: the pending publications and a deferred commit go
            // first (`exchange` runs no after-write hook, so publish them now).
            self.end_laps(false);
            self.release_held(true)?;
            self.flush_commit()?;
            let owners: Vec<usize> = fields.iter().map(|(owner, _)| *owner).collect();
            let replies = self.workers.exchange("match_prefix", "prefix_matched", fields, EXCHANGE_TIMEOUT)?;
            for (owner, reply) in owners.into_iter().zip(&replies) {
                if reply["owner"].as_u64() != Some(owner as u64) {
                    return Err("Native worker answered another owner's prefix match".into());
                }
            }
            replies
        };
        self.bump("prefix_match_broadcast_ns", (monotonic_ns() - broadcast) as u64);
        self.bump("prefix_match_worker_ns", slowest_owner(&replies));
        for reply in &replies {
            if let Some(owner) = reply["owner"].as_u64().filter(|&owner| (owner as usize) < OWNERS) {
                self.prefix_stats[owner as usize] = reply["cache_stats"].clone();
            }
        }
        Ok(replies)
    }

    /// Shortest prefill first: before the pass the planner stopped picks its admissions, have
    /// the owners look up `waiting` (their whole waiting queues) in their trees and give the
    /// planner the hits; its queues are then in order of uncached work, as SGLang sorts its
    /// waiting queue each pass, and those prefixes are the last to be evicted. Returns the
    /// requests the pass admits now, to match ([`Self::match_wave`]).
    fn look_up_wave(&mut self, waiting: &[Value]) -> R<Vec<Value>> {
        let started = monotonic_ns();
        if self.continue_granted.is_some() {
            return Err("the planner asked for prefix lookups inside a verify continuation".into());
        }
        if self.graph_receipt.is_some() {
            self.finish_graph()?;
            self.bump("prefix_wave_episode_finishes", 1);
        }
        let fields: Vec<(usize, Map<String, Value>)> = lookup_queries(waiting, &self.live, &mut self.sent_prompts)?.into_iter()
            .map(|(owner, owned)| (owner, object(vec![("wire_schema", json!(WIRE)), ("requests", json!(owned))])))
            .collect();
        // As `exchange_prefix_matches`: the pending publications and a deferred commit go first.
        self.end_laps(false);
        self.release_held(true)?;
        self.flush_commit()?;
        let owners: Vec<usize> = fields.iter().map(|(owner, _)| *owner).collect();
        let exchange = monotonic_ns();
        self.bump("prefix_lookup_settle_ns", (exchange - started) as u64);
        let replies = self.workers.exchange("look_up_prefixes", "prefixes_looked_up", fields, EXCHANGE_TIMEOUT)?;
        self.bump("prefix_lookup_exchange_ns", (monotonic_ns() - exchange) as u64);
        self.bump("prefix_lookup_worker_ns", slowest_owner(&replies));
        let mut prefixes: Vec<Value> = Vec::with_capacity(waiting.len());
        for (owner, reply) in owners.into_iter().zip(&replies) {
            if reply["owner"].as_u64() != Some(owner as u64) {
                return Err("Native worker answered another owner's prefix lookup".into());
            }
            for hit in reply["hits"].as_array().ok_or("prefix lookup hits absent")? {
                prefixes.push(json!({"owner": owner, "request": hit["request"], "cached": hit["cached_tokens"]}));
            }
        }
        if prefixes.len() != waiting.len() {
            return Err("Native workers looked up other requests".into());
        }
        let result = self.planner.exchange("set_waiting_prefixes", object(vec![("prefixes", json!(prefixes))]))?;
        let pending = result["match"].as_array().cloned().ok_or("planner match list absent")?;
        self.bump("prefix_lookup_waves", 1);
        self.bump("prefix_lookup_requests", waiting.len() as u64);
        self.bump("prefix_lookup_ns", (monotonic_ns() - started) as u64);
        Ok(pending)
    }

    /// Step trace: a row for each request the planned pass admitted (`lane`: the starvation lane
    /// promoted it), and one with a prefill step's prompt rows by owner.
    fn trace_admissions(&mut self, result: &Value) {
        let Some(out) = self.observe.step_trace.as_mut() else { return };
        let (now, step) = (monotonic_ns() as u64, &result["plan"]["id"]["ordinal"]);
        for row in result["admitted"].as_array().into_iter().flatten() {
            let _ = writeln!(out, "{}", json!({"t": now, "phase": "admitted", "step": step, "rank": row["owner"],
                "request": row["request"]["ordinal"], "wait_ms": row["wait_ms"], "uncached_rows": row["uncached_rows"],
                "lane": row["lane"]}));
        }
        if let Some(rows) = result["prefill"].as_object() {
            let _ = writeln!(out, "{}", json!({"t": now, "phase": "prefill_rows", "step": step,
                "prefill_rows": rows["prefill_rows"], "lane_rows": rows["lane_rows"]}));
        }
    }

    /// Prefix cache: the pass the planner stopped (`plan` answered with `match`) admits these
    /// requests, still unmatched. End the running graph episode (the pass prefills, so it
    /// ends anyway), have each owner match and lock its requests' prefixes, give the planner
    /// every match (a miss as 0) in one exchange, and each request its cached length.
    fn match_wave(&mut self, pending: &[Value]) -> R<()> {
        let started = monotonic_ns();
        if self.continue_granted.is_some() {
            return Err("the planner asked for prefix matches inside a verify continuation".into());
        }
        if self.graph_receipt.is_some() {
            self.finish_graph()?;
            self.bump("prefix_wave_episode_finishes", 1);
        }
        let mut queries = Vec::with_capacity(pending.len());
        let mut matched_tokens = 0u64;
        for entry in pending {
            let item = self.live.get(&identity(&entry["request"])?)
                .ok_or("the planner asked to match a request that is not live")?;
            matched_tokens += item.ids.len() as u64;
            let owner = entry["owner"].as_u64().ok_or("prefix match owner absent")? as usize;
            let key = identity(&entry["request"])?;
            self.prefix_matched.insert(key, owner);
            queries.push(prefix_query(owner, &entry["request"], item, self.sent_prompts.match_request(owner, key)));
        }
        let replies = self.exchange_prefix_matches(queries)?;
        let hit_of = |request: &Value| replies.iter()
            .flat_map(|reply| reply["hits"].as_array().into_iter().flatten())
            .find(|hit| hit["request"] == *request);
        let cached_of = |request: &Value| hit_of(request).and_then(|hit| hit["cached_tokens"].as_u64()).unwrap_or(0);
        let prefixes: Vec<Value> = pending.iter()
            .map(|entry| json!({"owner": entry["owner"], "request": entry["request"], "cached": cached_of(&entry["request"])}))
            .collect();
        let result = self.planner.exchange("set_cached_prefixes", object(vec![("prefixes", json!(prefixes))]))?;
        let used = result["used"].as_array().ok_or("planner used list absent")?;
        if used.len() != prefixes.len() {
            return Err("Native planner used list differs".into());
        }
        let mut cached_tokens = 0u64;
        for (prefix, used) in prefixes.iter().zip(used) {
            let cached = prefix["cached"].as_u64().unwrap_or(0);
            let tokens = if used.as_bool() == Some(true) { cached } else { 0 };
            if tokens > 0 {
                cached_tokens += tokens;
                self.bump("prefix_hits", 1);
            }
            let key = identity(&prefix["request"])?;
            let item = self.live.get(&key).ok_or("matched request is not live")?;
            item.deliver(Event::Cached { tokens: tokens as u32 });
            let owner = prefix["owner"].as_u64().ok_or("prefix match owner absent")? as usize;
            let on_device = if tokens > 0 { hit_of(&prefix["request"]).map_or(0, device_hit) } else { 0 };
            count_lookup(&mut self.owner_caches[owner], &mut self.lookup_counted, key, item.ids.len(), on_device);
        }
        self.publish_prefix_stats();
        self.bump("prefix_wave_matches", 1);
        self.bump("prefix_matched_requests", pending.len() as u64);
        self.bump("prefix_cached_tokens", cached_tokens);
        self.bump("prefix_prompt_tokens", matched_tokens);
        self.bump("prefix_match_ns", (monotonic_ns() - started) as u64);
        Ok(())
    }

    fn publish(&mut self, events: &[Value]) -> R<()> {
        let keep_tokens = self.observe.identity_tokens.is_some() || prefix_cache();
        let mut batch = Vec::new();
        let queued = self.publisher.is_some();
        for row in events {
            // P2.3 (E2): a slot release for a request whose finish was published
            // a step earlier (`retire` took it); nothing reaches the client. A release
            // for a request still live is a retraction (its owner's long region ran
            // short): it waits to prefill again and keeps its stream. One without a slot
            // requeued a request whose first chunk never ran (the planner counts those).
            if row["release"].as_bool() == Some(true) {
                if !row["slot"].is_null() && self.live.contains_key(&identity(&row["request"])?) {
                    self.bump("retractions", 1);
                }
                continue;
            }
            let key = identity(&row["request"])?;
            let finish = row["finish"].as_str().map(str::to_string);
            let item = self.live.get_mut(&key).ok_or("published request is not live")?;
            if let Some(token) = row["token"].as_i64() {
                if keep_tokens {
                    item.tokens.push(token);
                }
                if !item.cancelled.load(Ordering::SeqCst) {
                    let logprob = match row.get("logprob") {
                        None | Some(Value::Null) => None,
                        Some(value) => Some(serde_json::from_value(value.clone())
                            .map_err(|error| format!("planner event logprob: {error}"))?),
                    };
                    let event = Event::Token { rank: item.owner(), token, done: finish.is_some(), finish: finish.clone(), logprob };
                    if queued {
                        item.queue(&mut batch, event);
                    } else {
                        item.deliver(event);
                    }
                }
            }
            if finish.is_some() {
                let item = self.live.remove(&key).expect("live request present");
                self.lookup_counted.remove(&key);
                if let Source::Live(shared) = &self.source {
                    shared.counts.lock().unwrap()[item.owner()] -= 1;
                }
                if queued {
                    item.queue(&mut batch, Event::End);
                } else {
                    item.deliver(Event::End);
                }
                if let Some(out) = self.observe.identity_tokens.as_mut() {
                    let _ = writeln!(out, "{}", json!({"req": [key.0, key.1], "finish": finish, "out": item.tokens,
                                                     "pass": self.observe.pass, "key": item.key}));
                }
            }
        }
        if let Source::External(intake) = &mut self.source {
            intake.published();
        }
        // `R2_PRO_PUBLISH_AFTER_WRITE=1`: hold the events until the next
        // broadcast is written (`release_held`); otherwise hand them over now.
        self.held.extend(batch);
        if !ig_engine::pro_host::settings::on("R2_PRO_PUBLISH_AFTER_WRITE") {
            self.release_held(true)?;
        }
        Ok(())
    }

    /// Hand the held token events to the publisher after the next broadcast's
    /// writes (or now, with `now`).
    fn release_held(&mut self, now: bool) -> R<()> {
        let (Some(publisher), false) = (self.publisher.clone(), self.held.is_empty()) else { return Ok(()) };
        let batch = std::mem::take(&mut self.held);
        if now {
            return publisher.send(batch).map_err(|_| "publisher thread stopped".into());
        }
        self.workers.after_write = Some(Box::new(move || { let _ = publisher.send(batch); }));
        Ok(())
    }

    /// Form B: this pass's arrivals, after those that waited for a pass without a granted
    /// verify continuation (oldest first). With the prefix cache on and a continuation
    /// granted, arrivals wait instead: submitted now they would reach the planner unmatched,
    /// so a hit could not start at its cached length, the owners would not track the request
    /// (no checkpoint after its prefill) and, by its finish, decode would have moved its
    /// window past the prompt (an all-tombstone insert, skipped): the prompt would never
    /// enter the tree. They wait one continued step; no continuation is granted meanwhile.
    fn arrivals_to_submit(&mut self, submitted: Vec<Submission>) -> Vec<Submission> {
        let continuing = self.continue_granted.is_some();
        // Arrivals are held through a continuation only when they are matched on arrival
        // (`IG_PRO_PREFIX_MATCH_AT_ARRIVAL`); otherwise the planner holds them until their pass.
        let (now, held) = hold_arrivals(prefix_cache() && match_at_arrival(), continuing, &mut self.deferred_arrivals,
                                        submitted, needs_prefix_match);
        if held > 0 {
            self.bump("prefix_deferred_arrivals", held as u64);
        }
        now
    }

    /// R2 D-5 O-5b: the workers may continue the verify `step` into its
    /// successor when the planner proves that successor is its two-row
    /// continuation and the episode has room for both replays.
    /// With the grant, the (owner, slot) pairs its continuation vacates
    /// (the planner's `vacate`; empty unless `episode_free_decode`).
    fn continuation_allowed(&mut self, step: &Value) -> R<(bool, Value)> {
        if !ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE")
            || !ig_engine::pro_host::settings::on("R2_PRO_COMMIT_RECEIPT_ONLY")
            || self.continuation_blocked
            || !self.deferred_arrivals.is_empty()
            || !self.episode_room(2)
            || !self.long_room_short.is_empty()
        {
            return Ok((false, json!([])));
        }
        let started = monotonic_ns();
        let reply = self.planner.exchange("verify_continuation", object(vec![("step", step.clone())]))?;
        self.bump("g_continuation_check_ns", (monotonic_ns() - started) as u64);
        if reply["step"] != *step {
            return Err("Native planner checked a different continuation".into());
        }
        let granted = reply["continue"].as_bool() == Some(true);
        let vacate = reply.get("vacate").cloned().unwrap_or_else(|| json!([]));
        if !vacate.as_array().is_some_and(|pairs| pairs.is_empty() || (granted && episode_free())) {
            return Err("Native planner vacates slots without a granted episode-free continuation".into());
        }
        if vacate.as_array().is_some_and(|pairs| !pairs.is_empty()) {
            self.bump("vacating_grants", 1);
        }
        Ok((granted, vacate))
    }

    /// diagnosis (`IG_PRO_CONTINUE_REASONS=1` with the step trace on): one trace
    /// row per graph step on the continuation decision and, when refused, every reason
    /// (the batcher's own, then the planner's `continuation_blockers`). Unset: nothing.
    fn trace_continuation(&mut self, step: &Value, plan: &Value, fused: bool, granted: bool) -> R<()> {
        if self.observe.step_trace.is_none() || !ig_engine::pro_host::settings::on("IG_PRO_CONTINUE_REASONS") {
            return Ok(());
        }
        let mut blockers: Vec<String> = Vec::new();
        if !granted {
            if !fused {
                blockers.push("not_fused".into());
            } else {
                if !ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE")
                    || !ig_engine::pro_host::settings::on("R2_PRO_COMMIT_RECEIPT_ONLY")
                {
                    blockers.push("continuation_off".into());
                }
                if self.continuation_blocked {
                    blockers.push("batcher_blocked".into());
                }
                if !self.deferred_arrivals.is_empty() {
                    blockers.push("arrivals_wait_for_match".into());
                }
                if !self.episode_room(2) {
                    blockers.push("episode_replays".into());
                }
                if !self.long_room_short.is_empty() {
                    blockers.push("long_room".into());
                }
                let reply = self.planner.exchange("continuation_blockers", object(vec![("step", step.clone())]))?;
                if reply["step"] != *step {
                    return Err("Native planner explained a different continuation".into());
                }
                blockers.extend(reply["blockers"].as_array().into_iter().flatten()
                    .filter_map(|reason| reason.as_str().map(str::to_string)));
            }
        }
        if let Some(out) = self.observe.step_trace.as_mut() {
            let row = json!({"t": monotonic_ns() as u64, "phase": "continuation", "step": plan["id"]["ordinal"],
                             "epoch": plan["id"]["epoch"], "fused": fused, "granted": granted, "blockers": blockers});
            let _ = writeln!(out, "{row}");
        }
        Ok(())
    }

    fn execute(&mut self, plan: Value) -> R<()> {
        let started = monotonic_ns();
        let (step, digest) = step_receipt(&plan);
        let active_graph = self.graph_receipt.is_some();
        if active_graph {
            self.bump("g_digest_ns", (monotonic_ns() - started) as u64);
        }
        self.lap("t_digest_ns");
        self.trace("prepare", &plan);
        let mut request_vote = Map::new();
        if !active_graph {
            request_vote.insert("full_decode_b32_vote".into(), json!("padded"));
        }
        let future = if active_graph { self.overlap_forecast(&plan)? } else { None };
        let future_fields = Self::future_fields(&future);
        // R2 D-3e: commit, prepare and replay as one packet inside an active graph.
        let fused = active_graph && future.is_none() && self.deferred_commit.is_some() && self.b32_plan(&plan);
        // R2 D-5 O-5b: the workers already run this step; it needs only a receipt.
        let continued = self.continue_granted.take();
        if continued.is_some() && !fused {
            return Err("a verify continuation needs an active fused graph step".into());
        }
        self.lap("t_forecast_ns");
        let prepared = if fused {
            Vec::new()
        } else {
            let prepare = merge(merge(object(vec![("wire_schema", json!(WIRE)), ("plan", plan.clone()),
                                                 ("plan_sha256", json!(digest))]), &request_vote), &future_fields);
            let started = monotonic_ns();
            let prepared = self.broadcast("prepare_rank_local_slots", "slots_prepared", prepare)?;
            self.bump("prepare_broadcast_ns", (monotonic_ns() - started) as u64);
            if active_graph {
                self.bump("g_prepare_broadcast_ns", (monotonic_ns() - started) as u64);
            }
            if prepared.iter().any(|reply| reply.get("long_short").is_some() || reply.get("short_room").is_some()) {
                return self.refuse_for_long_room(&plan, &step, &digest, &prepared);
            }
            verify_step(&prepared, &step, &digest)?;
            self.note_hbm_reserve_dips(&prepared);
            prepared
        };
        let (future, future_fields) = self.prepare_future_vote(future, future_fields, &prepared)?;
        let physical = self.graph_key(&plan);
        let eligible = active_graph || self.agreed_vote(&prepared, physical, plan_long(&plan))?;
        // diagnosis (`IG_PRO_GRAPH_VOTE_REASONS=1` with the step trace on): each rank's
        // reason when a graph vote outside an active graph fails. Unset: nothing.
        if !active_graph && !eligible && ig_engine::pro_host::settings::on("IG_PRO_GRAPH_VOTE_REASONS") {
            if let Some(out) = self.observe.step_trace.as_mut() {
                let reasons: Vec<Value> = prepared.iter().map(|reply| reply.get("graph_vote_reason").cloned().unwrap_or(Value::Null)).collect();
                let row = json!({"t": monotonic_ns() as u64, "phase": "graph_vote", "step": plan["id"]["ordinal"],
                                 "epoch": plan["id"]["epoch"], "mode": plan["mode"], "physical": physical, "reasons": reasons});
                let _ = writeln!(out, "{row}");
            }
        }
        let graph = eligible;
        if graph && !self.b32_plan(&plan) {
            return Err("Live graph vote differs from the native planner geometry".into());
        }
        if graph && !active_graph && prepared.iter().any(|reply| reply.get("capture_step") != self.capture_step.as_ref()) {
            return Err("Padded B32 prepared owners differ about the resident capture".into());
        }
        self.trace("launch", &plan);
        self.mark_graph_start(&plan, &digest, graph);
        if future.is_some() && !graph {
            return Err("Native future reservations require the active CUDA graph".into());
        }
        let receipt = receipt_fields(&step, &digest);
        let done = if graph {
            let done = if active_graph {
                let fields = merge(merge(object(vec![("wire_schema", json!(WIRE))]), &receipt), &future_fields);
{
                    self.lap("t_launch_prep_ns");
                    self.end_laps(fused);
                    let started = monotonic_ns();
                    if let Some(previous) = self.replay_started.replace(started) {
                        self.bump("g_cycle_ns", (started - previous) as u64);
                        self.bump("g_cycles", 1);
                    }
                    // O-5b: may the workers continue into this step's successor?
                    let (grant, vacate) = if fused { self.continuation_allowed(&step)? } else { (false, json!([])) };
                    self.trace_continuation(&step, &plan, fused, grant)?;
                    let vacating = vacate.as_array().is_some_and(|pairs| !pairs.is_empty());
                    let done = if let Some(producer) = continued {
                        // The workers committed `producer` themselves (receipt-only)
                        // and continued; they check their rank's plan and echo ours.
                        let (_, deferred_step, _) = self.deferred_commit.take().ok_or("continued step lost its commit")?;
                        if deferred_step != producer || plan["id"]["ordinal"].as_u64() != producer["ordinal"].as_u64().map(|o| o + 1) {
                            return Err("a verify continuation does not follow its producer".into());
                        }
                        // D3: the workers built this step without its grammar masks (their
                        // continuation has the producer's spans only); the receipt carries them.
                        let masks = receipt_masks(&plan);
                        let bare = if masks.is_some() { std::borrow::Cow::Owned(without_masks(&plan)) }
                                   else { std::borrow::Cow::Borrowed(&plan) };
                        let ranks = bare["ranks"].as_array().ok_or("continued plan lacks its ranks")?;
                        let rank_sha256: Vec<Value> = ranks.iter().map(|rank| json!(canonical_digest(rank))).collect();
                        let mut packet = merge(object(vec![("wire_schema", json!(WIRE)), ("rank_sha256", json!(rank_sha256)),
                            ("continue_next", json!(grant))]), &receipt);
                        if let Some(masks) = masks {
                            packet.insert("masks".into(), masks);
                        }
                        packet.extend(fields.into_iter().filter(|(key, _)| key != "step" && key != "plan_sha256"));
                        // The vacate list of this grant, and the producer's retirements.
                        if vacating {
                            packet.insert("vacate".into(), vacate.clone());
                        }
                        if let Some(retire) = self.take_merged_retire(&producer)? {
                            packet.insert("retire".into(), retire);
                        }
                        self.bump("continued_steps", 1);
                        self.release_held(false)?;
                        let done = self.workers.broadcast("verify_continue", "slots_done", packet, EXCHANGE_TIMEOUT)?;
                        self.lap_at = Some(monotonic_ns());
                        done
                    } else if fused {
                        let (mut merged, _, _) = self.deferred_commit.take().ok_or("fused step lost its commit")?;
                        // R2 D-3e: each worker commits its own drained completion.
                        if ig_engine::pro_host::settings::on("R2_PRO_COMMIT_RECEIPT_ONLY") {
                            merged.remove("completions");
                        }
                        merged.insert("plan".into(), plan.clone());
                        merged.insert("next_plan_sha256".into(), json!(digest));
                        merged.insert("continue_next".into(), json!(grant));
                        merged.extend(fields.into_iter().filter(|(key, _)| key != "step" && key != "plan_sha256"));
                        // The vacate list of this grant, and the committed step's retirements.
                        if vacating {
                            merged.insert("vacate".into(), vacate.clone());
                        }
                        let committed = merged.get("step").cloned().unwrap_or(Value::Null);
                        if let Some(retire) = self.take_merged_retire(&committed)? {
                            merged.insert("retire".into(), retire);
                        }
                        self.bump("fused_steps", 1);
                        self.release_held(false)?;
                        let done = self.workers.broadcast("commit_prepare_replay", "slots_done", merged, EXCHANGE_TIMEOUT)?;
                        self.lap_at = Some(monotonic_ns());
                        done
                    } else {
                        self.broadcast("replay_b32_graph_epoch", "slots_done", fields)?
                    };
                    self.bump("replay_broadcast_ns", (monotonic_ns() - started) as u64);
                    self.bump("g_replays", 1);
                    if grant {
                        self.continue_granted = Some(step.clone());
                        self.bump("continue_grants", 1);
                    }
                    done
                }
            } else {
                let fields = merge(merge(object(vec![("wire_schema", json!(WIRE)), ("assets", self.cfg.assets.clone())]),
                                         &receipt), &object(vec![("prior_capture_step", self.capture_step.clone().unwrap_or(Value::Null))]));
                let done = self.broadcast("start_b32_graph_live_epoch", "slots_done", fields)?;
                if self.capture_step.is_none() {
                    self.capture_step = Some(step.clone());
                }
                if let Some(start) = self.graph_start.as_mut() {
                    start.insert("capture_step".into(), self.capture_step.clone().unwrap_or(Value::Null));
                    if self.cfg.physical_buckets.len() > 1 {
                        start.insert("physical_rows".into(), json!(physical));
                    }
                }
                done
            };
            self.check_graph_replies(&plan, &done)?;
            self.note_long_room(&done);
            self.lap("t_check_replies_ns");
            done
        } else {
            self.bump("eager_steps", 1);
            let timed = self.wants_prefill_timing(&plan);
            if !timed && self.chainable(&plan) {
                return self.run_prefill_chain(plan, step, digest, receipt);
            }
            let mut launch = receipt.clone();
            if timed {
                launch.insert("timing".into(), json!(true));
            }
            let done = self.broadcast("launch_slots", "slots_done", launch)?;
            if timed {
                if let Some((out, _, _)) = self.observe.prefill_timing.as_mut() {
                    for reply in &done {
                        let row = json!({"t": monotonic_ns() as u64, "step": step, "owner": reply["owner"],
                                         "rank_modes": plan["rank_modes"], "timing": reply["timing"]});
                        let _ = writeln!(out, "{row}");
                    }
                }
            }
            done
        };
        let mut following = self.commit_execution(&plan, &done, &step, &digest, eligible, graph, future)?;
        discard(Value::Array(done));
        while let Some(next) = following {
            let (next_step, next_digest) = step_receipt(&next);
            self.mark_graph_start(&next, &next_digest, true);
            let future = self.overlap_forecast(&next)?;
            let mut future_fields = Self::future_fields(&future);
            let mut future = future;
            let next_receipt = receipt_fields(&next_step, &next_digest);
            if future.is_some() {
                let fields = merge(merge(object(vec![("wire_schema", json!(WIRE))]), &next_receipt), &future_fields);
                let prepared = self.broadcast("prepare_b32_overlap_followup", "slots_prepared", fields)?;
                verify_step(&prepared, &next_step, &next_digest)?;
                let voted = self.prepare_future_vote(future, future_fields, &prepared)?;
                future = voted.0;
                future_fields = voted.1;
            }
            let operation = if future.is_some() { "advance_b32_overlap_followup" } else { "collect_b32_overlap_followup" };
            let started = monotonic_ns();
            let fields = merge(merge(object(vec![("wire_schema", json!(WIRE))]), &next_receipt), &future_fields);
            let completion = self.broadcast(operation, "slots_done", fields)?;
            self.bump("collect_host_ns", (monotonic_ns() - started) as u64);
            self.check_graph_replies(&next, &completion)?;
            let extended = future.is_some();
            following = self.commit_execution(&next, &completion, &next_step, &next_digest, true, true, future)?;
            self.bump("followup_delivered", 1);
            self.bump("links", 1);
            self.bump("chain_extensions", u64::from(extended));
        }
        discard(plan);
        Ok(())
    }

    /// R2 E-19: an eager step that prefills one whole prompt on every rank,
    /// outside graph episodes and replays. A live recording stays replayable
    /// (it holds plan calls only); a probe's recording is never replayed.
    fn chainable(&self, plan: &Value) -> bool {
        prefill_chain()
            && match &self.source {
                Source::Live(_) => self.observe.record.is_none(),
                Source::Probe(batches) => batches.is_empty(),
                Source::Replay(_) => false,
                Source::External(_) => self.observe.record.is_none(),
            }
            && self.graph_receipt.is_none()
            && self.deferred_commit.is_none()
            && plan["mode"] == "prefill"
            && plan["rank_modes"].as_array().is_some_and(|modes| modes.len() == OWNERS && modes.iter().all(|mode| mode == "prefill"))
            && plan["ranks"].as_array().is_some_and(|ranks| ranks.iter().all(|rank|
                rank["tokens"].as_array().is_some_and(|tokens| tokens.len() == self.cfg.prefill_rows)
                    && rank["sequences"].as_array().is_some_and(|spans| spans.len() == 1)))
            && !self.any_cancelled()
    }

    /// R2 E-19: hand the planner the submissions that arrived since its last
    /// call and ask for the successor of the running full prefill `step`.
    /// P2.2: write each grammar span's allowed tokens into the plan, after the planner
    /// and before the plan's digest and dispatch; the step engine's matchers have taken
    /// every committed token (the planner gives such requests no device-resolved
    /// successor, so the last step's tokens are in). D3: in a verify continuation the
    /// workers already run (`continued`), a grammar request that finished (or was cancelled)
    /// in the producer is still there for its dropped extra step, with no live request or
    /// matcher left: its span takes a mask allowing every token.
    fn attach_masks(&mut self, plan: &mut Value, continued: bool) -> R<()> {
        let Source::External(intake) = &mut self.source else { return Ok(()) };
        let Some(ranks) = plan.get_mut("ranks").and_then(Value::as_array_mut) else { return Ok(()) };
        for batch in ranks {
            let requests: Vec<Value> = batch["sequences"].as_array()
                .map(|spans| spans.iter().map(|span| span["request"].clone()).collect()).unwrap_or_default();
            let Some(sampling) = batch.get_mut("sampling").and_then(Value::as_array_mut) else { continue };
            for (index, entry) in sampling.iter_mut().enumerate() {
                if entry.get("grammar").and_then(Value::as_bool) != Some(true) {
                    continue;
                }
                let request = requests.get(index).ok_or("grammar span outside its batch")?;
                let mask = match self.live.get(&identity(request)?).map(|item| intake.token_mask(&item.key)) {
                    Some(Some(mask)) => mask,
                    _ if continued => {
                        *self.counters.entry("grammar_extra_step_masks").or_insert(0) += 1;
                        vec![u32::MAX; ig_engine::pro_schedule::MASK_WORDS]
                    }
                    None => return Err("grammar span's request is not live".into()),
                    Some(None) => return Err("grammar request has no token mask".into()),
                };
                entry["mask"] = json!(ig_engine::pro_schedule::encode_mask(&mask));
            }
        }
        Ok(())
    }

    fn prefill_future(&mut self, step: &Value) -> R<Option<Value>> {
        let drain_started = monotonic_ns();
        let submitted = match &mut self.source {
            Source::Live(shared) => shared.take_ready(),
            Source::External(intake) => intake.take_ready(),
            _ => Vec::new(),
        };
        // Form B: the owners' trees answer match_prefix only between steps, and
        // the chain's workers are inside one. With an arrival that needs a match,
        // end the chain here: this pass's arrivals wait for the next pass, which
        // matches them and starts each hit at its cached length (the chain would
        // have admitted them cold). Whole prompts are never matched and keep
        // chaining, as do the requests the planner already holds.
        if prefix_cache() && submitted.iter().any(needs_prefix_match) {
            self.deferred_arrivals.extend(submitted);
            self.bump("prefix_chain_breaks", 1);
            return Ok(None);
        }
        let requests: Vec<Value> = submitted.iter().map(planner_request).collect();
        let started = monotonic_ns();
        let result = self.planner.exchange("prefill_future", object(vec![("step", step.clone()), ("requests", json!(requests))]))?;
        self.bump("planner_future_ns", (monotonic_ns() - started) as u64);
        if result["step"] != *step {
            return Err("Native planner forecast a different prefill".into());
        }
        let ids = result["submitted"].as_array().ok_or("planner submitted list absent")?.clone();
        if ids.len() != submitted.len() {
            return Err("Native planner submitted list differs".into());
        }
        self.admit_submitted(&ids, &result["rejected"], submitted)?;
        if let Some(out) = self.observe.step_trace.as_mut() {
            let now = monotonic_ns();
            let row = json!({"t": now as u64, "phase": "planned", "step": result["plan"]["id"]["ordinal"],
                             "drain_ns": (started - drain_started) as u64, "planner_ns": (now - started) as u64,
                             "submitted": ids.len(), "live": self.live.len(), "chained": true});
            let _ = writeln!(out, "{row}");
        }
        let mut plan = result["plan"].clone();
        discard(result);
        if !plan.is_null() {
            self.attach_masks(&mut plan, false)?;
        }
        Ok((!plan.is_null()).then_some(plan))
    }

    /// R2 E-19 (`R2_PRO_PREFILL_CHAIN=1`): run consecutive full prefills back
    /// to back. While the workers run one step, the planner plans the next and
    /// its `chain_prefill` packet waits in the worker pipes: each rank commits
    /// the finished step from its own completion and prepares and launches
    /// the next without a coordinator round trip, and the planner checks all
    /// eight completions. A finish stops the chain after the step already
    /// issued (its slot retires once the chain's last step commits); the last
    /// step commits through `commit_slots`.
    fn run_prefill_chain(&mut self, plan: Value, step: Value, digest: String, launch: Map<String, Value>) -> R<()> {
        self.end_laps(false);
        self.flush_commit()?;
        self.release_held(false)?;
        let owners: Vec<usize> = (0..OWNERS).collect();
        let mut sent = self.workers.send("launch_slots", launch)?;
        let (mut plan, mut step, mut digest) = (plan, step, digest);
        let mut finished: Vec<Value> = Vec::new();
        loop {
            let next = if finished.is_empty() && !self.any_cancelled() { self.prefill_future(&step)? } else { None };
            let chained = match next {
                None => None,
                Some(next) => {
                    let (next_step, next_digest) = step_receipt(&next);
                    self.trace("prepare", &next);
                    let fields = merge(object(vec![("wire_schema", json!(WIRE)), ("plan", next.clone()),
                                                   ("next_plan_sha256", json!(next_digest))]), &receipt_fields(&step, &digest));
                    self.release_held(false)?;
                    let id = self.workers.send("chain_prefill", fields)?;
                    self.trace("launch", &next);
                    self.bump("prefill_chained", 1);
                    Some((id, next, next_step, next_digest))
                }
            };
            let done = self.workers.receive("slots_done", Some(sent), EXCHANGE_TIMEOUT, &owners)?;
            let Some((id, next, next_step, next_digest)) = chained else {
                self.commit_execution(&plan, &done, &step, &digest, false, false, None)?;
                discard(Value::Array(done));
                let last = self.last_step.clone();
                self.retire(&finished, &last, None)?;
                discard(plan);
                return Ok(());
            };
            if done.iter().enumerate().any(|(owner, reply)|
                reply["owner"].as_u64() != Some(owner as u64) || reply["plan_sha256"].as_str() != Some(&digest)) {
                return Err("Native worker completion identity differs".into());
            }
            let completions = Value::Array(done.iter().map(|reply| reply["completion"].clone()).collect());
            discard(Value::Array(done));
            let started = monotonic_ns();
            let result = self.planner.exchange("complete_with_prefill_future",
                object(vec![("step", step.clone()), ("completions", completions)]))?;
            self.bump("planner_complete_ns", (monotonic_ns() - started) as u64);
            if result["step"] != step || result["plan"] != without_masks(&next) {
                return Err("Native planner completed a different prefill or successor".into());
            }
            self.last_step = step.clone();
            let events = result["events"].as_array().cloned().unwrap_or_default();
            finished.extend(events.iter().filter(|row| !row["slot"].is_null() && !row["finish"].is_null()).cloned());
            hold_finished(&events, &self.live, &mut self.finished_held, prefix_cache())?;
            self.publish(&events)?;
            self.trace("committed", &plan);
            discard(Value::Array(events));
            discard(result);
            discard(std::mem::replace(&mut plan, next));
            (step, digest, sent) = (next_step, next_digest, id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_execution(&mut self, plan: &Value, done: &[Value], step: &Value, digest: &str, eligible: bool,
                        graph: bool, future: Option<Value>) -> R<Option<Value>> {
        let entered = monotonic_ns();
        if done.len() != OWNERS || done.iter().enumerate().any(|(owner, reply)|
            reply["owner"].as_u64() != Some(owner as u64) || reply["plan_sha256"].as_str() != Some(digest)) {
            return Err("Native worker completion identity differs".into());
        }
        for (cache, reply) in self.owner_caches.iter_mut().zip(done) {
            if let Some(used) = reply["kv_used"].as_u64() {
                cache.kv_used = used;
            }
        }
        let completions = Value::Array(done.iter().map(|reply| reply["completion"].clone()).collect());
        let deferring = self.fused_step && graph && future.is_none();
        // A deferred commit owns the completions (no copy); the planner reads them there.
        let (fields, completions) = if deferring {
            (merge(object(vec![("wire_schema", json!(WIRE)), ("completions", completions)]), &receipt_fields(step, digest)), None)
        } else {
            (merge(object(vec![("wire_schema", json!(WIRE)), ("completions", completions.clone())]),
                   &receipt_fields(step, digest)), Some(completions))
        };
        let started = monotonic_ns();
        if graph {
            self.bump("g_commit_prep_ns", (started - entered) as u64);
        }
        self.lap("t_commit_prep_ns");
        let committed = if deferring {
            self.deferred_commit = Some((fields, step.clone(), digest.to_string()));
            Vec::new()
        } else {
            let committed = self.broadcast("commit_slots", "slots_committed", fields)?;
            self.bump("commit_broadcast_ns", (monotonic_ns() - started) as u64);
            if graph {
                self.bump("g_commit_broadcast_ns", (monotonic_ns() - started) as u64);
            }
            verify_step(&committed, step, digest)?;
            committed
        };
        if graph {
            let counts: Vec<Value> = done.iter().map(|reply| reply["decode_graph"]["real_rows"].clone()).collect();
            let start = self.graph_start.as_mut().ok_or("Native padded B32 is missing its first launch")?;
            let checked = start.entry("checked_real_rows").or_insert_with(|| json!(counts));
            if *checked != json!(counts) {
                // R2 E-4 F5a: finished spans retire inside the episode, so an
                // owner's real rows may only shrink.
                let shrinks = episode_retire() && checked.as_array().is_some_and(|before| before.len() == counts.len()
                    && before.iter().zip(&counts).all(|(before, now)| match (before.as_u64(), now.as_u64()) {
                        (Some(before), Some(now)) => now <= before,
                        _ => false,
                    }));
                if !shrinks {
                    return Err("Native padded B32 changed occupancy inside a stable graph".into());
                }
                *checked = json!(counts);
            }
        }
        self.lap("t_commit_checks_ns");
        let mut following = None;
        let started = monotonic_ns();
        let result = match &future {
            None => {
                let result = match &completions {
                    Some(completions) => self.planner.complete(step, completions)?,
                    None => {
                        let (fields, _, _) = self.deferred_commit.as_ref().ok_or("deferred commit lost its completions")?;
                        self.planner.complete(step, &fields["completions"])?
                    }
                };
                if let Some(completions) = completions {
                    discard(completions);
                }
                self.bump("planner_complete_ns", (monotonic_ns() - started) as u64);
                if graph {
                    self.bump("g_planner_complete_ns", (monotonic_ns() - started) as u64);
                }
                result
            }
            Some(future) => {
                let started = monotonic_ns();
                let result = self.planner.exchange("complete_with_decode_future",
                    object(vec![("future", future.clone()), ("completions", completions.ok_or("overlap commit lost its completions")?)]))?;
                self.bump("resolve_host_ns", (monotonic_ns() - started) as u64);
                let next = result["plan"].clone();
                let (next_step, next_digest) = step_receipt(&next);
                let finishes = result["events"].as_array().is_some_and(|events| events.iter().any(|row| !row["finish"].is_null()));
                if next["id"] != future["step"] || finishes || committed.iter().any(|reply|
                    reply["future_step"] != next_step || reply["future_plan_sha256"].as_str() != Some(&next_digest)) {
                    return Err("Native overlap producer or all-rank canonical successor differs".into());
                }
                self.bump("resolved", 1);
                following = Some(next);
                result
            }
        };
        self.lap("t_planner_complete_ns");
        if result["step"] != *step {
            return Err("Native planner completed a different step".into());
        }
        self.last_step = step.clone();
        if eligible {
            self.bump("full_decode_b32_eligible_steps", 1);
        }
        if plan["mode"] == "mixed" {
            self.bump("mixed_steps", 1);
        }
        let events = result["events"].as_array().cloned().unwrap_or_default();
        if graph {
            self.graph_receipt = Some((step.clone(), digest.to_string()));
            self.graph_episode_replays += 1;
            self.graph_episode_positions += step_width(&plan);
            self.bump("graph_replays", 1);
            if !self.episode_room(1)
                || (!episode_retire() && events.iter().any(|row| !row["finish"].is_null()))
            {
                self.finish_graph()?;
            }
        }
        self.lap("t_bookkeeping_ns");
        let started = monotonic_ns();
        self.retire(&events, step, Some(plan))?;
        self.release_unstarted_matches(&events)?;
        self.publish(&events)?;
        self.bump("retire_publish_ns", (monotonic_ns() - started) as u64);
        if graph {
            self.bump("g_retire_publish_ns", (monotonic_ns() - started) as u64);
        }
        self.lap("t_retire_publish_ns");
        self.trace("committed", plan);
        self.lap("t_trace_committed_ns");
        discard(Value::Array(events));
        discard(result);
        Ok(following)
    }

    /// The blocking/non-blocking submission drain of `run`; `None` means close.
    fn next_submissions(&mut self) -> R<Option<(Vec<Submission>, Vec<(u64, u64)>)>> {
        match &mut self.source {
            Source::Live(shared) => {
                let shared = shared.clone();
                let mut submitted = Vec::new();
                if self.live.is_empty() && self.continue_granted.is_some() {
                    // A continuation outlived its last request: settle it before waiting.
                    return Ok(Some((submitted, Vec::new())));
                }
                if self.live.is_empty() {
                    // Deliver the last held tokens before waiting for new work.
                    self.release_held(true)?;
                    match shared.get_blocking() {
                        None => return Ok(None),
                        Some(first) => submitted.push(first),
                    }
                } else if let Some(delay) = self.idle_delay.filter(|_| self.idle_delayed) {
                    self.bump("idle_delay_waits", 1);
                    match shared.get_timeout(delay) {
                        Err(()) => {}
                        Ok(None) => return Ok(None),
                        Ok(Some(first)) => submitted.push(first),
                    }
                }
                loop {
                    match shared.get_nowait() {
                        Err(()) => break,
                        Ok(None) => return Ok(None),
                        Ok(Some(item)) => submitted.push(item),
                    }
                }
                Ok(Some((submitted, Vec::new())))
            }
            Source::Probe(batches) => match batches.pop_front() {
                Some(batch) => Ok(Some((batch, Vec::new()))),
                None if self.live.is_empty() => Ok(None),
                None => Ok(Some((Vec::new(), Vec::new()))),
            },
            Source::Replay(events) => match events.pop_front() {
                None => Ok(None),
                Some(ReplayEvent::Plan { submissions, cancel }) => {
                    if self.live.is_empty() && submissions.is_empty() {
                        return Err("replay diverged: an idle scheduler cannot plan without a submission".into());
                    }
                    Ok(Some((submissions, cancel)))
                }
                Some(ReplayEvent::QueueEmpty(_)) => Err("replay diverged: the recording has a forecast gate here".into()),
            },
            Source::External(_) => Err("an external source drives the batcher through `pass`, not `run`".into()),
        }
    }

    fn record_call(&mut self, submitted: &[Submission], cancel: &[(u64, u64)]) {
        let Some(out) = self.observe.record.as_mut() else { return };
        let subs: Vec<Value> = submitted.iter().map(|item| json!({
            "owner": item.request["owner"], "key": item.key, "max_tokens": item.request["max_tokens"],
            "eos": item.request["eos"], "rid": item.rid})).collect();
        let cancel: Vec<Value> = cancel.iter().map(|key| json!([key.0, key.1])).collect();
        let _ = writeln!(out, "{}", json!({"t": "plan", "subs": subs, "cancel": cancel}));
        if let Some(ids) = self.observe.record_ids.as_mut() {
            for item in submitted {
                if self.observe.recorded_keys.insert(item.key.clone()) {
                    let _ = writeln!(ids, "{}", json!({"key": item.key, "ids": *item.ids}));
                }
            }
        }
    }

    /// R2 D-3e: pin the calling (scheduling) thread to `R2_PRO_SERVE_CPU`. Only that
    /// thread: pinning in `new` would pin the caller, whose later threads (HTTP accept
    /// and every connection) inherit it.
    pub fn pin_scheduler_thread() -> R<()> {
        if let Some(cpu) = super::cpu_pin::listed_cpu("R2_PRO_SERVE_CPU", 0) {
            super::cpu_pin::pin_current_thread(&[cpu])?;
        }
        Ok(())
    }

    /// `ContinuousBatcher.run`; returns on close (`None` in the queue) or replay end.
    pub fn run(&mut self) -> R<()> {
        Self::pin_scheduler_thread()?;
        loop {
            self.lap("t_return_ns");
            let drain_started = monotonic_ns();
            let Some((submitted, recorded_cancel)) = self.next_submissions()? else {
                return self.drain_end();
            };
            self.pass(submitted, recorded_cancel, drain_started)?;
        }
    }

    /// End of service: close the graph episode and hand over the held events.
    pub fn drain_end(&mut self) -> R<()> {
        self.settle_continuation()?;
        self.finish_graph()?;
        self.release_held(true)
    }

    /// A granted verify continuation can outlive its last request: a request that
    /// finishes inside the continued step keeps its slot through the continuation the
    /// workers already run (stop ids, the length limit), so nothing is live while it
    /// runs. Run it to its end (passes with nothing submitted and no new grant) before
    /// anything that ends the graph episode or waits for arrivals.
    fn settle_continuation(&mut self) -> R<()> {
        let blocked = std::mem::replace(&mut self.continuation_blocked, true);
        let mut passes = 0;
        let settled = loop {
            if self.continue_granted.is_none() {
                break Ok(());
            }
            if passes == 2 {
                break Err("a verify continuation did not settle".into());
            }
            passes += 1;
            if let Err(error) = self.pass(Vec::new(), Vec::new(), monotonic_ns()) {
                break Err(error);
            }
        };
        self.continuation_blocked = blocked;
        record_settled(&mut self.counters, passes);
        settled
    }

    /// The step engine's per-pass controls and readouts.
    /// `may_continue` false: grant no new verify continuation in the next pass.
    pub fn set_may_continue(&mut self, may_continue: bool) {
        self.continuation_blocked = !may_continue;
    }

    /// The workers already run the next step as a continuation of the last one:
    /// the next pass must carry no cancellation.
    pub fn continuing(&self) -> bool {
        self.continue_granted.is_some()
    }

    /// The last pass planned no step although requests are live (the prefill
    /// delayer held them): wait this long for more arrivals before the next pass.
    pub fn idle_wait(&self) -> Option<Duration> {
        self.idle_delay.filter(|_| self.idle_delayed)
    }

    /// Requests the planner holds (admitted and not yet ended).
    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// One plan call and at most one step (or overlap chain): the body of `run`. The
    /// submissions are this pass's arrivals; a request is cancelled through its
    /// `cancelled` flag before the pass. `recorded_cancel` is the replay's cancel list
    /// (empty otherwise).
    pub fn pass(&mut self, submitted: Vec<Submission>, recorded_cancel: Vec<(u64, u64)>, drain_started: u128) -> R<()> {
        let submitted = self.arrivals_to_submit(submitted);
        {
            for key in &recorded_cancel {
                self.live.get(key).ok_or("replay diverged: a recorded cancellation is not live")?
                    .cancelled.store(true, Ordering::SeqCst);
            }
            let cancel: Vec<(u64, u64)> = self.live.iter()
                .filter(|(_, item)| item.cancelled.load(Ordering::SeqCst))
                .map(|(key, _)| *key).collect();
            if matches!(self.source, Source::Replay(_)) && cancel != recorded_cancel {
                return Err("replay diverged: the cancel list differs".into());
            }
            self.record_call(&submitted, &cancel);
            let requests: Vec<Value> = submitted.iter().map(planner_request).collect();
            let cancel_json: Vec<Value> = cancel.iter().map(|key| json!({"epoch": key.0, "ordinal": key.1})).collect();
            self.lap("t_submissions_ns");
            let started = monotonic_ns();
            let continuation = self.continue_granted.is_some();
            if continuation && !cancel_json.is_empty() {
                return Err("a cancellation arrived inside a verify continuation".into());
            }
            // Form B: the requests that need a prefix-cache match are submitted with the
            // plan, as with the cache off, and wait in the planner until the pass that
            // admits them: the planner then answers `match` and the owners match them there
            // (`match_wave`), where the graph episode ends for the prefill anyway. An
            // arrival thus no longer ends the running episode. Whole prompts are never
            // matched. `IG_PRO_PREFIX_MATCH_AT_ARRIVAL=1` (A/B): submit first, end the
            // episode and match on arrival, then plan, as before.
            let matched = submitted.iter().filter(|item| needs_prefix_match(item)).count();
            if prefix_cache() && matched < submitted.len() {
                self.bump("prefix_unmatched_whole_prompts", (submitted.len() - matched) as u64);
            }
            let presubmitted = if prefix_cache() && match_at_arrival() && matched > 0 && !continuation {
                Some(self.match_prefixes(&submitted, &requests)?)
            } else {
                None
            };
            let requests = match &presubmitted {
                Some(_) => Vec::new(),
                None if prefix_cache() && !match_at_arrival() => flag_for_match(requests, &submitted),
                None => requests,
            };
            // The long prefix cache: an owner's last completion found its long region short;
            // retract there now (the events come with this pass's plan) and end the episode.
            let long_short = !continuation && !self.long_room_short.is_empty();
            if long_short {
                let owners = std::mem::take(&mut self.long_room_short);
                self.retract_for_long_room(None, &owners)?;
            }
            let mut result = self.planner.exchange("plan", object(vec![("requests", json!(requests)), ("cancel", json!(cancel_json)),
                ("continuation", json!(continuation))]))?;
            self.bump("planner_plan_ns", (monotonic_ns() - started) as u64);
            if self.graph_receipt.is_some() {
                self.bump("g_planner_plan_ns", (monotonic_ns() - started) as u64);
            }
            self.lap("t_planner_plan_ns");
            // R2 E-4: where the time between two steps goes (submission drain, planner).
            if let Some(out) = self.observe.step_trace.as_mut() {
                let now = monotonic_ns();
                let row = json!({"t": now as u64, "phase": "planned", "step": result["plan"]["id"]["ordinal"],
                                 "drain_ns": (started - drain_started) as u64, "planner_ns": (now - started) as u64,
                                 "submitted": submitted.len(), "live": self.live.len(),
                                 "admission": result["admission"], "waiting": result["waiting"],
                                 "owners": result["owners"]});
                let _ = writeln!(out, "{row}");
            }
            let (ids, rejected) = match &presubmitted {
                Some((ids, rejected)) => (ids.clone(), rejected.clone()),
                None => (result["submitted"].as_array().ok_or("planner submitted list absent")?.clone(),
                         result["rejected"].clone()),
            };
            if ids.len() != submitted.len() {
                return Err("Native planner submitted list differs".into());
            }
            self.admit_submitted(&ids, &rejected, submitted)?;
            // What left the planner before this pass (cancellations, retractions for the long
            // region) leaves the owners before the pass's matches, as SGLang frees a request when
            // it retracts it: the pass may admit, and so match, a request it just retracted.
            let retired = result["retired"].as_array().cloned().unwrap_or_default();
            if continuation && !retired.is_empty() {
                return Err("the planner left a verify continuation the workers already run".into());
            }
            if !retired.is_empty() || long_short {
                self.finish_graph()?;
            }
            let last = self.last_step.clone();
            self.retire(&retired, &last, None)?;
            self.release_unstarted_matches(&retired)?;
            self.publish(&retired)?;
            // The pass admits requests still waiting for their match: match them, then plan it.
            // Shortest prefill first: the owners look up the waiting requests first, and the
            // order by uncached work picks the admissions.
            if let Some(mut pending) = result["match"].as_array().filter(|pending| !pending.is_empty()).cloned() {
                if let Some(waiting) = result["look_up"].as_array().filter(|waiting| !waiting.is_empty()).cloned() {
                    pending = self.look_up_wave(&waiting)?;
                }
                if !pending.is_empty() {
                    self.match_wave(&pending)?;
                }
                let resumed = self.planner.exchange("plan_resume", Map::new())?;
                for key in ["plan", "waiting", "owners", "admission", "admitted", "prefill"] {
                    result[key] = resumed[key].clone();
                }
                self.lap("t_prefix_wave_ns");
            }
            // The planner's own count (cumulative): cancellations of admitted requests whose
            // first prefill chunk never ran.
            if let Some(count) = result["unstarted_cancellations"].as_u64() {
                self.counters.insert("unstarted_cancellations", count);
            }
            // Likewise: residents put back in their queue for the long region before their first
            // prefill chunk ran (no retirement).
            if let Some(count) = result["requeued_unstarted"].as_u64() {
                self.counters.insert("requeued_unstarted", count);
            }
            self.trace_admissions(&result);
            let mut plan = result["plan"].clone();
            if !plan.is_null() {
                self.attach_masks(&mut plan, continuation)?;
            }
            self.idle_delayed = plan.is_null() && !self.live.is_empty();
            if continuation && (plan.is_null() || !self.b32_plan(&plan)) {
                return Err("the planner left a verify continuation the workers already run".into());
            }
            if self.graph_receipt.is_some() && !self.b32_plan(&plan) {
                self.finish_graph()?;
            }
            self.lap("t_plan_checks_ns");
            if plan.is_null() {
                self.flush_commit()?;
                self.release_held(true)?;
            } else {
                self.execute(plan)?;
            }
        }
        Ok(())
    }

    /// Start another probe pass on the same workers (the previous pass drained).
    pub fn next_pass(&mut self, source: Source, overlap_decode: bool, pass: u64) -> R<()> {
        if !self.live.is_empty() || self.graph_receipt.is_some() {
            return Err("a probe pass starts only after the previous one drained".into());
        }
        self.finished_held.clear();
        self.source = source;
        self.cfg.overlap_decode = overlap_decode;
        self.observe.pass = Some(pass);
        Ok(())
    }

    /// Failure path of `run`: every live request gets an error event.
    pub fn fail_all(&mut self, message: &str) {
        let mut failed: Vec<Submission> = std::mem::take(&mut self.live).into_values().collect();
        self.finished_held.clear();
        self.lookup_counted.clear();
        if let Source::Live(shared) = &self.source {
            *shared.failure.lock().unwrap() = Some(message.to_string());
            while let Ok(Some(item)) = shared.get_nowait() {
                failed.push(item);
            }
        }
        // Behind any tokens the publisher thread still holds.
        let mut batch = std::mem::take(&mut self.held);
        for item in failed {
            if self.publisher.is_some() {
                item.queue(&mut batch, Event::Error(message.to_string()));
                item.queue(&mut batch, Event::End);
            } else {
                item.deliver(Event::Error(message.to_string()));
                item.deliver(Event::End);
            }
        }
        if let Some(publisher) = self.publisher.as_ref() {
            let _ = publisher.send(batch);
        }
    }
}

/// Form B: a finished request's committed tokens for its owner's tree: the prompt and the output
/// tokens it was fed.
struct Finished {
    prompt: Arc<Vec<i64>>,
    output: Vec<i64>,
    cache_salt: Value,
}

/// The committed tokens of `request`: its prompt and every output token but the last (sampled,
/// never fed), with the outputs of `events` that are not published yet. None once the request has
/// left `live`.
fn finished_tokens(live: &BTreeMap<(u64, u64), Submission>, events: &[Value], request: &Value) -> R<Option<Finished>> {
    let key = identity(request)?;
    let Some(item) = live.get(&key) else { return Ok(None) };
    let mut output = item.tokens.clone();
    output.extend(events.iter().filter(|row| row["request"] == *request).filter_map(|row| row["token"].as_i64()));
    output.pop();
    if item.ids.iter().chain(&output).any(|&token| u32::try_from(token).is_err()) {
        return Ok(None);
    }
    Ok(Some(Finished { prompt: item.ids.clone(), output, cache_salt: salt(item) }))
}

/// The slot retirements `events` carry, by owner, and the count of finished
/// tokens they hand the trees (form B, `cache`): every finish with a slot, a
/// non-cancelled one with its committed tokens. The tokens come from `held` when
/// the finish was published before (the request has left `live`), else from
/// `live`. A finish without a slot (inside a continued step: its slot retires
/// with the continuation's completion, a later step) keeps its tokens in `held`
/// for that retirement. So every finish reaches its owner's tree, as SGLang's
/// finish insert, which reads the request's own tokens. A cancellation carries
/// none and drops what was held. The prompt goes along only to an owner that does
/// not have it (`sent`): a whole prompt, which no lookup or match named.
fn retirements(events: &[Value], live: &BTreeMap<(u64, u64), Submission>, held: &mut HashMap<(u64, u64), Finished>,
               sent: &mut SentPrompts, cache: bool) -> R<(ByOwner, u64)> {
    let mut slots: ByOwner = Vec::new();
    let mut finished_count = 0u64;
    for row in events {
        if row["finish"].is_null() {
            continue;
        }
        let key = identity(&row["request"])?;
        let cancelled = row["finish"] == "cancelled";
        let slot = &row["slot"];
        if slot.is_null() {
            if cache && !cancelled {
                if let Some(finished) = finished_tokens(live, events, &row["request"])? {
                    held.insert(key, finished);
                }
            }
            continue;
        }
        let owner = slot["owner"].as_u64().ok_or("retire slot owner absent")? as usize;
        let mut item = json!({"request": row["request"], "slot": slot});
        let kept = held.remove(&key);
        let has_prompt = sent.leave(owner, key);
        if cache && !cancelled {
            let finished = match kept {
                Some(finished) => Some(finished),
                None => finished_tokens(live, events, &row["request"])?,
            };
            if let Some(finished) = finished {
                finished_count += (finished.prompt.len() + finished.output.len()) as u64;
                item["finished"] = FinishedTokens::wire(&finished.output,
                    (!has_prompt).then_some((&finished.prompt[..], &finished.cache_salt)));
            }
        }
        match slots.iter_mut().find(|(o, _)| *o == owner) {
            Some((_, owned)) => owned.push(item),
            None => slots.push((owner, vec![item])),
        }
    }
    Ok((slots, finished_count))
}

/// A prefill chain publishes each step's events before its finishes retire
/// (when the chain ends): keep their committed tokens for that retirement.
fn hold_finished(events: &[Value], live: &BTreeMap<(u64, u64), Submission>, held: &mut HashMap<(u64, u64), Finished>, cache: bool) -> R<()> {
    if !cache {
        return Ok(());
    }
    for row in events {
        if row["slot"].is_null() || row["finish"].is_null() || row["finish"] == "cancelled" {
            continue;
        }
        if let Some(finished) = finished_tokens(live, events, &row["request"])? {
            held.insert(identity(&row["request"])?, finished);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "pro_serve_batcher_release_tests.rs"]
mod release_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn finish_fixture() -> (Value, BTreeMap<(u64, u64), Submission>) {
        let request = json!({"epoch": 1, "ordinal": 7});
        let mut live = BTreeMap::new();
        live.insert((1, 7), Submission {
            request: json!({"owner": 2}), sink: Sink::Discard, cancelled: Arc::new(AtomicBool::new(false)),
            rid: String::new(), key: String::new(), ids: Arc::new(vec![1, 2, 3]), tokens: vec![10],
        });
        (request, live)
    }

    /// The committed tokens, prompt length and namespace of a retirement that carries its prompt.
    fn committed(item: &Value) -> (Vec<u32>, usize, Option<String>) {
        serde_json::from_value::<FinishedTokens>(item["finished"].clone()).unwrap().join(None).unwrap()
    }

    /// A finish carries its prompt only to an owner that never got it: after a match the
    /// retirement holds the output tokens alone, and the owner's next one starts afresh.
    #[test]
    fn a_retirement_leaves_out_a_prompt_its_owner_has() {
        let (request, live) = finish_fixture();
        let (mut held, mut sent) = (HashMap::new(), SentPrompts::default());
        let slot = json!({"owner": 2, "index": 5, "generation": 1});
        let finish = vec![json!({"request": request, "slot": slot, "token": 11, "finish": "length", "release": false})];
        assert!(sent.match_request(2, (1, 7)));
        let (slots, count) = retirements(&finish, &live, &mut held, &mut sent, true).unwrap();
        assert_eq!((slots[0].1[0]["finished"].clone(), count), (json!({"output": pack(&[10])}), 4));
        let (slots, _) = retirements(&finish, &live, &mut held, &mut sent, true).unwrap();
        assert_eq!(committed(&slots[0].1[0]), (vec![1, 2, 3, 10], 3, None));
    }

    /// A request that finishes inside a continued step: its finish (no slot) is published and the
    /// request leaves `live` in that step, and its slot retires only with the continuation's
    /// completion, a later step. That retirement still hands the owner's tree the committed tokens
    /// (prompt, then every output but the last), as an ordinary finish does; before, it carried none
    /// and the owner only released the pages.
    #[test]
    fn a_finish_inside_a_continued_step_reaches_the_tree_when_its_slot_retires() {
        let (request, mut live) = finish_fixture();
        let (mut held, mut sent) = (HashMap::new(), SentPrompts::default());
        let finish = vec![json!({"request": request, "slot": null, "token": 11, "finish": "stop", "release": false})];
        let (slots, count) = retirements(&finish, &live, &mut held, &mut sent, true).unwrap();
        assert!(slots.is_empty() && count == 0, "nothing retires in the finishing step");
        live.remove(&(1, 7));
        let slot = json!({"owner": 2, "index": 5, "generation": 1});
        let release = vec![json!({"request": request, "slot": slot, "token": null, "finish": "stop", "release": true})];
        let (slots, count) = retirements(&release, &live, &mut held, &mut sent, true).unwrap();
        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].0, 2);
        let item = &slots[0].1[0];
        assert_eq!(committed(item), (vec![1, 2, 3, 10], 3, None));
        assert_eq!(count, 4);
        assert!(held.is_empty());
    }

    /// A prefill chain publishes each step's events before its finishes retire (when the chain
    /// ends): holding the finishes before the publication keeps their tokens for that retirement.
    #[test]
    fn a_finish_inside_a_prefill_chain_reaches_the_tree_at_the_chains_end() {
        let (request, mut live) = finish_fixture();
        let (mut held, mut sent) = (HashMap::new(), SentPrompts::default());
        let slot = json!({"owner": 2, "index": 5, "generation": 1});
        let finish = vec![json!({"request": request, "slot": slot, "token": 11, "finish": "length", "release": false})];
        hold_finished(&finish, &live, &mut held, true).unwrap();
        live.remove(&(1, 7));
        let (slots, count) = retirements(&finish, &live, &mut held, &mut sent, true).unwrap();
        assert_eq!(committed(&slots[0].1[0]), (vec![1, 2, 3, 10], 3, None));
        assert_eq!(count, 4);
        assert!(held.is_empty());
    }

    /// An ordinary finish (retired in its own step, the request still live) is unchanged; a
    /// cancellation carries no tokens and drops anything held; with the cache off nothing is
    /// held or carried.
    #[test]
    fn ordinary_finishes_cancellations_and_the_cache_off_are_unchanged() {
        let (request, live) = finish_fixture();
        let slot = json!({"owner": 2, "index": 5, "generation": 1});
        let (mut held, mut sent) = (HashMap::new(), SentPrompts::default());
        let finish = vec![json!({"request": request, "slot": slot, "token": 11, "finish": "stop", "release": false})];
        let (slots, count) = retirements(&finish, &live, &mut held, &mut sent, true).unwrap();
        assert_eq!(committed(&slots[0].1[0]), (vec![1, 2, 3, 10], 3, None));
        assert_eq!(count, 4);
        assert!(held.is_empty());
        held.insert((1, 7), Finished { prompt: Arc::new(vec![9]), output: Vec::new(), cache_salt: Value::Null });
        let cancel = vec![json!({"request": request, "slot": slot, "token": null, "finish": "cancelled", "release": true})];
        let (slots, count) = retirements(&cancel, &live, &mut held, &mut sent, true).unwrap();
        assert!(slots[0].1[0].get("finished").is_none());
        assert_eq!(count, 0);
        assert!(held.is_empty(), "a cancellation drops what was held");
        let unslotted = vec![json!({"request": request, "slot": null, "token": 11, "finish": "stop", "release": false})];
        let (slots, _) = retirements(&unslotted, &live, &mut held, &mut sent, false).unwrap();
        hold_finished(&finish, &live, &mut held, false).unwrap();
        assert!(slots.is_empty() && held.is_empty());
        let (slots, count) = retirements(&finish, &live, &mut held, &mut sent, false).unwrap();
        assert!(slots[0].1[0].get("finished").is_none() && count == 0);
    }

    /// A lookup sends each waiting request's prompt once, with the first lookup that names it;
    /// one that left the queue and comes back (retracted) is sent again.
    #[test]
    fn a_lookup_sends_each_waiting_prompt_once() {
        let item = |ids: Vec<i64>| Submission {
            request: json!({"owner": 2, "cache_salt": "tenant"}), sink: Sink::Discard, cancelled: Arc::new(AtomicBool::new(false)),
            rid: String::new(), key: String::new(), ids: Arc::new(ids), tokens: Vec::new(),
        };
        let live = BTreeMap::from([((1, 7), item(vec![1, 2])), ((1, 8), item(vec![3])), ((1, 9), item(vec![4]))]);
        let entry = |owner: usize, ordinal: u64| json!({"owner": owner, "request": {"epoch": 1, "ordinal": ordinal}});
        let with_prompt = |queries: &[(usize, Vec<Value>)]| -> Vec<(usize, Vec<(u64, bool)>)> {
            queries.iter().map(|(owner, owned)| (*owner, owned.iter()
                .map(|query| (query["request"]["ordinal"].as_u64().unwrap(), query.get("prompt").is_some())).collect())).collect()
        };
        let mut sent = SentPrompts::default();
        let first = lookup_queries(&[entry(2, 8), entry(2, 7), entry(5, 9)], &live, &mut sent).unwrap();
        assert_eq!(with_prompt(&first), [(2, vec![(8, true), (7, true)]), (5, vec![(9, true)])]);
        assert_eq!((first[0].1[1]["prompt"].clone(), first[0].1[1]["cache_salt"].clone()), (pack(&[1, 2]), json!("tenant")));
        // Request 8 left owner 2's queue; owner 5 is not asked and keeps what it has.
        let second = lookup_queries(&[entry(2, 7)], &live, &mut sent).unwrap();
        assert_eq!(with_prompt(&second), [(2, vec![(7, false)])]);
        let third = lookup_queries(&[entry(2, 8), entry(2, 7), entry(5, 9)], &live, &mut sent).unwrap();
        assert_eq!(with_prompt(&third), [(2, vec![(8, true), (7, false)]), (5, vec![(9, false)])]);
        assert!(lookup_queries(&[entry(2, 10)], &live, &mut sent).is_err(), "not live");
    }

    /// Inside a live verify episode a retirement rides it only when it names a span of the
    /// committed step (the workers' cohort): a finish there does, with or without a continuation
    /// running; a retraction of a resident that ran no span of the step (between its prefill
    /// chunks) ends the episode first, and is refused while a continuation runs; without the
    /// committed plan any retirement ends it. Outside an episode, or with nothing to retire,
    /// nothing ends.
    #[test]
    fn only_retirements_of_the_committed_steps_spans_ride_a_live_episode() {
        let request = |ordinal: u64| json!({"epoch": 1, "ordinal": ordinal});
        let slot = |index: u64, generation: u64| json!({"owner": 4, "index": index, "generation": generation});
        let mut ranks = vec![json!({"tokens": [], "sequences": []}); OWNERS];
        ranks[4] = json!({"tokens": [5, 6], "sequences": [{"request": request(10), "slot": slot(0, 2), "tokens": {"start": 0, "end": 2},
                          "positions": {"start": 9600, "end": 9602}, "sample": true}]});
        let plan = json!({"ranks": ranks});
        let finish = json!({"request": request(10), "slot": slot(0, 2), "token": 7, "finish": "length"});
        let token = json!({"request": request(10), "slot": slot(0, 2), "token": 7, "finish": null});
        let retraction = json!({"request": request(11), "slot": slot(1, 3), "token": null, "finish": "cancelled", "release": true});
        let slotless = json!({"request": request(12), "slot": null, "token": null, "finish": "cancelled"});
        for continuing in [false, true] {
            assert!(!retirement_ends_episode(true, continuing, Some(&plan), &[finish.clone(), slotless.clone()]).unwrap());
        }
        assert!(retirement_ends_episode(true, false, Some(&plan), &[finish.clone(), retraction.clone()]).unwrap());
        assert!(retirement_ends_episode(true, true, Some(&plan), &[finish.clone(), retraction.clone()]).is_err());
        assert!(retirement_ends_episode(true, false, None, &[finish.clone()]).unwrap());
        assert!(!retirement_ends_episode(false, false, Some(&plan), &[retraction.clone()]).unwrap());
        assert!(!retirement_ends_episode(true, false, None, &[token, slotless]).unwrap());
        // `/metrics` carries how many episodes such retirements ended.
        let counters = HashMap::from([("outside_retirement_episode_ends", 2)]);
        assert!(exported_counters(&counters).contains(&("outside_retirement_episode_ends", 2)));
    }

    /// A cancelled request the planner retires without a slot (never ran on its owner) has its
    /// owner release the match it holds, and so does one the long region requeued before its
    /// first chunk (a release without a slot); one retiring its slot leaves that to the
    /// retirement; an unmatched one (the cache off) releases nothing.
    #[test]
    fn only_slotless_cancellations_release_their_owners_match() {
        let request = |ordinal: u64| json!({"epoch": 3, "ordinal": ordinal});
        let slot = json!({"owner": 2, "index": 1, "generation": 4});
        let mut matched: HashMap<(u64, u64), usize> = [(3, 2), (4, 5), (5, 2), (6, 2), (7, 2), (8, 5)].into_iter()
            .map(|(ordinal, owner)| ((3, ordinal), owner)).collect();
        let events = vec![
            json!({"request": request(3), "slot": null, "token": null, "finish": "cancelled"}),
            json!({"request": request(4), "slot": null, "token": null, "finish": "cancelled"}),
            json!({"request": request(5), "slot": slot, "token": null, "finish": "cancelled"}),
            json!({"request": request(6), "slot": null, "token": null, "finish": "cancelled", "release": true}),
            json!({"request": request(7), "slot": null, "token": 11, "finish": null}),
            json!({"request": request(8), "slot": null, "token": null, "finish": "cancelled"}),
            json!({"request": request(9), "slot": null, "token": null, "finish": "cancelled"}),
        ];
        let owners = unstarted_releases(&events, &mut matched).unwrap();
        assert_eq!(owners, vec![(2, vec![request(3), request(6)]), (5, vec![request(4), request(8)])]);
        let left: HashSet<u64> = matched.keys().map(|key| key.1).collect();
        assert_eq!(left, HashSet::from([5, 7]), "released matches are forgotten");
        assert!(unstarted_releases(&events, &mut matched).unwrap().is_empty(), "released once");
    }

    /// The owners whose completion reports no long room; without the report (the long prefix
    /// cache off) every owner has room, and the counters of the last line of defence are exported.
    /// `/metrics` counts a prefix lookup as vLLM: once per request, its whole prompt, and the hit
    /// on the device only (what the host tier loads back is not in it).
    #[test]
    fn a_request_is_looked_up_once_and_hits_on_the_device() {
        let (mut owner, mut counted) = (OwnerCache::default(), HashSet::new());
        let hit = json!({"cached_tokens": 1280, "host_tokens": 512});
        assert_eq!((device_hit(&hit), device_hit(&json!({"cached_tokens": 1280})), device_hit(&json!({}))), (768, 1280, 0));
        count_lookup(&mut owner, &mut counted, (1, 7), 1500, device_hit(&hit));
        count_lookup(&mut owner, &mut counted, (1, 8), 300, 0);
        assert_eq!((owner.queried_tokens, owner.hit_tokens), (1800, 768));
        // Matched again after a retraction: a longer hit now, and nothing counted.
        count_lookup(&mut owner, &mut counted, (1, 7), 1500, 1280);
        assert_eq!((owner.queried_tokens, owner.hit_tokens), (1800, 768));
    }

    #[test]
    fn completions_without_long_room_name_their_owners() {
        let done = |reports: [Option<bool>; OWNERS]| -> Vec<Value> {
            reports.iter().map(|report| match report {
                Some(room) => json!({"type": "slots_done", "long_room": room}),
                None => json!({"type": "slots_done"}),
            }).collect()
        };
        assert_eq!(long_room_short(&done([None; OWNERS])), Vec::<usize>::new());
        assert_eq!(long_room_short(&done([Some(true); OWNERS])), Vec::<usize>::new());
        let mut reports = [Some(true); OWNERS];
        reports[2] = Some(false);
        reports[7] = Some(false);
        assert_eq!(long_room_short(&done(reports)), vec![2, 7]);
        let counters = HashMap::from([("prefix_long_room_aborts", 1), ("prefix_long_room_retractions", 3),
                                      ("prefix_long_room_refusals", 2), ("prefix_long_room_short", 4)]);
        let exported = exported_counters(&counters);
        for key in counters.keys() {
            assert!(exported.iter().any(|(name, _)| name == key), "{key}");
        }
    }

    /// A plan is long when some owner's span ends past 9,472 positions; its expected votes carry
    /// the long geometry, a short plan's exactly today's.
    #[test]
    fn long_plans_expect_the_long_geometry_vote() {
        let span = |end: u64| json!({"positions": {"start": end - 1, "end": end}});
        let mut ranks = vec![json!({"tokens": [], "sequences": []}); OWNERS];
        ranks[3] = json!({"tokens": [1, 2], "sequences": [span(9000), span(9472)]});
        let short = json!({"ranks": ranks.clone()});
        assert!(!plan_long(&short));
        ranks[5] = json!({"tokens": [1], "sequences": [span(9473)]});
        assert!(plan_long(&json!({"ranks": ranks})));
        assert!(!plan_long(&Value::Null));
        let mode = json!("w4a8");
        assert_eq!(expected_vote(32, &mode, false), json!({"schema": 1, "rows": 32, "owners": 8, "context": 9472,
            "swa_row_words": 4, "compressed_table_words": 37, "row_order": "active_prefix", "moe": "w4a8",
            "head": "native_bf16_tp8", "c4_index": "paged-f32"}));
        let long = expected_vote(32, &mode, true);
        assert_eq!((long["context"].as_u64(), long["compressed_table_words"].as_u64()), (Some(1 << 20), Some(4096)));
    }

    /// D3: a continued step's receipt carries its grammar masks, one list per rank aligned
    /// with the rank's `sampling`; the rank digests are taken without them.
    #[test]
    fn a_continued_steps_masks_ride_its_receipt_outside_the_rank_digests() {
        let mut ranks = vec![json!({"tokens": [], "sequences": []}); OWNERS];
        ranks[2] = json!({"tokens": [5, 5], "sampling": [{"grammar": true, "mask": "AAAA"}, null]});
        let plan = json!({"ranks": ranks});
        let masks = receipt_masks(&plan).unwrap();
        assert_eq!(masks.as_array().unwrap().len(), OWNERS);
        assert_eq!(masks[2], json!(["AAAA", null]));
        assert_eq!(masks[0], json!([]));
        let bare = without_masks(&plan);
        assert!(bare["ranks"][2]["sampling"][0].get("mask").is_none());
        assert_eq!(bare["ranks"][2]["sampling"][0]["grammar"], json!(true));
        assert_eq!(receipt_masks(&bare), None, "no mask, no field");
    }

    /// Form B: with the prefix cache on, arrivals during a granted verify continuation wait
    /// (submitted then they would reach the planner unmatched and their prompts would never
    /// enter the tree); the first pass without a continuation submits them first, in order,
    /// for the owners to match. Without the prefix cache nothing waits.
    #[test]
    fn arrivals_during_a_continuation_wait_for_the_prefix_match() {
        let mut held: Vec<u32> = Vec::new();
        // A continued step is running: the first arrivals are held, nothing submitted.
        assert_eq!(hold_arrivals(true, true, &mut held, vec![1, 2, 3, 4], |_| true), (vec![], 4));
        assert_eq!(held, [1, 2, 3, 4]);
        // Still continuing (the grant was made before they arrived): more arrivals join them.
        assert_eq!(hold_arrivals(true, true, &mut held, vec![5], |_| true), (vec![], 1));
        // A continued step with no arrival submits nothing and keeps the held ones.
        assert_eq!(hold_arrivals(true, true, &mut held, vec![], |_| true), (vec![], 0));
        assert_eq!(held, [1, 2, 3, 4, 5]);
        // The continuation is over: the held arrivals go first, then this pass's.
        assert_eq!(hold_arrivals(true, false, &mut held, vec![6], |_| true), (vec![1, 2, 3, 4, 5, 6], 0));
        assert!(held.is_empty());
        // Without the prefix cache nothing waits, continuation or not.
        assert_eq!(hold_arrivals(false, true, &mut held, vec![7, 8], |_| true), (vec![7, 8], 0));
        assert!(held.is_empty());
        assert_eq!(hold_arrivals(true, false, &mut held, vec![9], |_| true), (vec![9], 0));
    }

    /// Form B: whole prompts are never matched, so a continuation holds only the arrivals that
    /// need a match; the whole prompts among them are submitted at once (odd numbers stand for
    /// whole prompts here), and the held ones still go first once the continuation is over.
    #[test]
    fn whole_prompts_are_not_held_for_the_prefix_match() {
        let mut held: Vec<u32> = Vec::new();
        let needs_match = |arrival: &u32| arrival % 2 == 0;
        assert_eq!(hold_arrivals(true, true, &mut held, vec![1, 2, 3, 4], needs_match), (vec![1, 3], 2));
        assert_eq!(held, [2, 4]);
        assert_eq!(hold_arrivals(true, true, &mut held, vec![5], needs_match), (vec![5], 0));
        assert_eq!(hold_arrivals(true, false, &mut held, vec![6, 7], needs_match), (vec![2, 4, 6, 7], 0));
        assert!(held.is_empty());
        // A whole prompt is the full-prefill shape exactly.
        let item = |tokens: usize| Submission {
            request: json!({}), sink: Sink::Discard, cancelled: Arc::new(AtomicBool::new(false)),
            rid: String::new(), key: String::new(), ids: Arc::new(vec![1; tokens]), tokens: Vec::new(),
        };
        assert!(!needs_prefix_match(&item(ig_engine::pro_schedule::FULL_PREFILL_PROMPT)));
        assert!(needs_prefix_match(&item(8191)) && needs_prefix_match(&item(8193)) && needs_prefix_match(&item(300)));
    }

    /// The submissions that need a prefix-cache match go to the planner flagged, so it holds
    /// them until the pass that admits them; whole prompts go as with the cache off.
    #[test]
    fn requests_that_need_a_match_go_to_the_planner_flagged() {
        let item = |tokens: usize| Submission {
            request: json!({"owner": 3}), sink: Sink::Discard, cancelled: Arc::new(AtomicBool::new(false)),
            rid: String::new(), key: String::new(), ids: Arc::new(vec![1; tokens]), tokens: Vec::new(),
        };
        let submitted = vec![item(300), item(ig_engine::pro_schedule::FULL_PREFILL_PROMPT), item(8193)];
        let requests: Vec<Value> = submitted.iter().map(|item| item.request.clone()).collect();
        let flagged = flag_for_match(requests, &submitted);
        let flags: Vec<Value> = flagged.iter().map(|request| request["match_prefix"].clone()).collect();
        assert_eq!(flags, [json!(true), Value::Null, json!(true)]);
        assert!(flagged.iter().all(|request| request["owner"] == 3), "nothing else changes");
    }

    /// A verify episode ends on the positions its replays can advance a slot by (the workers' C4
    /// journal window), not on its replay count: two-row spans fill a 1280-position window in 640
    /// replays. A lone long request in one episode overflowed it before this.
    #[test]
    fn a_verify_episode_ends_at_the_journal_window_not_the_replay_count() {
        let span = |start: u64, width: u64| json!({"tokens": {"start": start, "end": start + width}});
        let mut ranks = vec![json!({"sequences": []}); OWNERS];
        ranks[3] = json!({"sequences": [span(0, 2), span(2, 1)]});
        ranks[5] = json!({"sequences": [span(0, 1)]});
        assert_eq!(step_width(&json!({"ranks": ranks})), 2);
        assert_eq!(step_width(&json!({"ranks": vec![json!({"sequences": []}); OWNERS]})), 1, "no span counts one");
        assert_eq!(step_width(&Value::Null), 1);
        // Plain decode (one row a replay): the replay count and the window agree.
        assert!(episode_room(1279, 1279, 1, 1, 1280));
        assert!(!episode_room(1280, 1280, 1, 1, 1280));
        // Verify spans of two: room ends after 640 replays, long before the replay count.
        let (mut replays, mut positions) = (0, 0);
        while episode_room(replays, positions, 1, 2, 1280) {
            replays += 1;
            positions += 2;
        }
        assert_eq!((replays, positions), (640, 1280));
        // A continuation asks room for two replays at the widest span.
        assert!(episode_room(600, 1276, 2, 2, 1280));
        assert!(!episode_room(600, 1277, 2, 2, 1280));
        assert!(episode_room(600, 1278, 2, 1, 1280));
    }

    /// One request alone decoding 3000 tokens on two-row verify spans (every draft accepted): the
    /// batcher's episode ends keep each episode within the workers' C4 journal check
    /// (`end - first > B32_LIVE_MAX_REPLAYS` is an error), where the replay count alone let one
    /// episode run to 2560 positions.
    #[test]
    fn a_lone_3000_token_verify_request_stays_within_the_journal_window() {
        let limit = ig_engine::B32_LIVE_MAX_REPLAYS as u64;
        let span = |start: u64| json!({"ranks": [{"sequences": [{"tokens": {"start": 0, "end": 2}, "positions": {"start": start, "end": start + 2}}]}]});
        let run = |by_positions: bool| -> (u64, u64) {
            // (episodes, the largest end - first a worker saw)
            let (mut cursor, mut first, mut replays, mut positions, mut episodes, mut worst) = (100u64, 100u64, 0u64, 0u64, 1u64, 0u64);
            while cursor < 100 + 3000 {
                let room = if by_positions { episode_room(replays, positions, 1, 2, limit) } else { replays < limit };
                if !room {
                    episodes += 1;
                    first = cursor;
                    replays = 0;
                    positions = 0;
                }
                let plan = span(cursor);
                cursor += step_width(&plan);
                worst = worst.max(cursor - first);
                replays += 1;
                positions += step_width(&plan);
            }
            (episodes, worst)
        };
        let (episodes, worst) = run(true);
        assert!(worst <= limit, "worker journal check would fail: {worst} > {limit}");
        assert_eq!(episodes, 3, "3000 positions in windows of {limit}");
        let (_, before) = run(false);
        assert!(before > limit, "the replay count alone overflows the window ({before})");
    }

    #[test]
    fn settled_continuations_is_exported_from_the_start_and_counts_once_bumped() {
        let mut counters: HashMap<&'static str, u64> = HashMap::new();
        counters.insert("internal_only", 3);
        assert_eq!(exported_counters(&counters), [(SETTLED_CONTINUATIONS, 0)], "zero, not absent");
        counters.insert(SETTLED_CONTINUATIONS, 2);
        counters.insert("prefix_hits", 5);
        counters.insert("continue_grants", 7);
        assert_eq!(exported_counters(&counters),
                   [("continue_grants", 7), ("prefix_hits", 5), (SETTLED_CONTINUATIONS, 2)]);
    }

    #[test]
    fn settling_passes_reach_the_exported_counter() {
        let mut counters: HashMap<&'static str, u64> = HashMap::new();
        record_settled(&mut counters, 0);
        assert_eq!(exported_counters(&counters), [(SETTLED_CONTINUATIONS, 0)], "no pass, nothing recorded");
        record_settled(&mut counters, 2);
        record_settled(&mut counters, 1);
        assert_eq!(exported_counters(&counters), [(SETTLED_CONTINUATIONS, 3)]);
    }

    #[test]
    fn an_owner_with_copies_in_flight_makes_the_flush_busy() {
        let flushed = |owner: u64, device: u64, host: u64| json!({"type": "prefix_flushed", "owner": owner,
            "device_tokens": device, "host_tokens": host, "busy": null});
        assert_eq!(flush_replies(&[flushed(0, 768, 512), flushed(1, 256, 0)]).unwrap(), (1024, 512));
        let busy = json!({"type": "prefix_flushed", "owner": 3, "device_tokens": 0, "host_tokens": 0,
                          "busy": {"write_throughs": 0, "backups": 2}});
        let error = flush_replies(&[flushed(0, 768, 512), busy]).unwrap_err().to_string();
        // The serving front end retries an error starting with inferground_backend::FLUSH_BUSY_PREFIX
        // ("busy") until the request's timeout.
        assert!(error.starts_with("busy"), "{error}");
        assert!(error.contains("owner 3") && error.contains("2 disk backups"), "{error}");
    }

    #[test]
    fn idle_settling_is_done_only_when_no_owner_has_copies_in_flight() {
        let settled = |owner: u64, write_throughs: u64, backups: u64| json!({"type": "prefix_backups_settled",
            "owner": owner, "write_throughs": write_throughs, "backups": backups});
        assert!(backups_settled(&[settled(0, 0, 0), settled(1, 0, 0)]));
        assert!(!backups_settled(&[settled(0, 0, 0), settled(1, 0, 2)]), "a disk backup in flight");
        assert!(!backups_settled(&[settled(0, 1, 0), settled(1, 0, 0)]), "a write-through in flight");
        assert!(!backups_settled(&[json!({"type": "prefix_backups_settled", "owner": 0})]), "counts absent");
    }

    #[test]
    fn with_the_prefix_cache_off_a_device_flush_evicts_nothing_and_other_tiers_are_refused() {
        for tier in ["device", "all"] {
            assert_eq!(flush_with_cache_off(tier).unwrap(), (0, 0), "{tier}");
        }
        for tier in ["host", "storage"] {
            let refused = flush_with_cache_off(tier).unwrap_err().to_string();
            assert!(refused.contains("no host or storage cache tier"), "{tier}: {refused}");
        }
    }
}
