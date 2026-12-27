//! `Backend`: the DeepSeek-V4-Pro implementation of `ModelBackend`.
//!
//! Admission, cancellation, event delivery and group failure live here,
//! around a step engine that owns the workers. Blueprint: `ig-pro-serve`
//! (`Shared`, `Submission`, `Sink`/`Event` in `pro_serve_batcher.rs`). What
//! changes against it:
//! - requests carry a `GenRequest` (any prompt length, a stop-id set,
//!   `min_new_tokens`, sampling, grammar) instead of exactly 8192 ids and one
//!   EOS id;
//! - the step engine takes at most `2 * SLOTS` live requests per owner (its
//!   planner's limit); later arrivals wait here, in arrival order, and get an
//!   owner when one has room, as SGLang's scheduler keeps every request past
//!   its running limit in its waiting queue. Only past the running slots plus
//!   `--max-queued-requests` is a request `Reject::Busy` (503), as SGLang
//!   refuses only past `max_queued_requests`. A bad request is `Invalid`, an
//!   over-long one is `TooLong` (400);
//! - a cancellation that arrives while the workers run a verify continuation
//!   is deferred to the next plan call instead of failing the service
//!   (`pro_serve_batcher.rs` `run`: "a cancellation arrived inside a verify
//!   continuation"), and no new continuation is granted while one waits;
//! - a group failure ends every request with `Finish::Error`, turns `health`
//!   to `Failed`, and later submissions get `Busy`.
//!
//! `StepEngine` is the integration seam: after the Pro optimization line
//! merges, the ported `Batcher` (planner exchange, prepare/launch/commit,
//! overlap chains, in-process prefix match) implements it. Until then
//! `launch` refuses to start and the tests drive the loop with a CPU engine.
use crate::profile;
use crate::stop::StopSet;
use anyhow::{bail, Result};
use inferground_backend::worker::{spawn_worker, worker_init};
use inferground_backend::{
    BackendMetrics, BuildInfo, Capabilities, Event, EventSink, Finish, GenRequest, GrammarHandle, Health,
    LaunchSpec, LoadSnapshot, MetricKind, MetricSample, ModelBackend, ModelProfile, RankCacheStats, RankLoad, Reject, ReqHandle,
    RequestId, Sampling, TokenLogprob, Usage, WeightsInfo, WorkerArgs,
};
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const OWNERS: usize = 8;
pub const SLOTS_PER_OWNER: usize = 32;
pub const VOCAB: u32 = 129_280;

/// What the engine's planner receives for one admitted request.
#[derive(Debug)]
pub struct EngineRequest {
    pub rid: RequestId,
    pub owner: usize,
    pub input_ids: Arc<Vec<u32>>,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub stops: StopSet,
    pub sampling: Sampling,
    pub logprobs: Option<u8>,
    pub grammar: Option<GrammarHandle>,
    /// Form B: the request's prefix-cache namespace (vLLM `cache_salt`).
    pub cache_salt: Option<String>,
}

/// Tokens one request committed in a round, with the finish the planner
/// decided by `stop::Progress::commit`.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineEvent {
    pub rid: RequestId,
    pub tokens: SmallVec<[u32; 8]>,
    pub logprobs: Option<Vec<TokenLogprob>>,
    pub finish: Option<Finish>,
    /// Prefix-cache hit found at admission (first event only).
    pub cached_tokens: Option<u32>,
    pub spec_verify_steps: u32,
    pub spec_accepted_tokens: u32,
    /// `tokens` already reached the request's sink inside the round
    /// ([`Streamer::push`]); the driver only counts them.
    pub streamed: bool,
    /// The logprob entry of the stop token that ends the request (`finish` is a stop on a
    /// token), when it asked for logprobs. Not in `tokens` or `logprobs`: the driver records
    /// it with `EventSink::set_stop_logprob` before the end, and the frontend counts the token
    /// ([`ModelBackend::counts_stop_token`]).
    pub stop_logprob: Option<TokenLogprob>,
}

impl EngineEvent {
    pub fn new(rid: RequestId) -> Self {
        Self { rid, tokens: SmallVec::new(), logprobs: None, finish: None, cached_tokens: None,
               spec_verify_steps: 0, spec_accepted_tokens: 0, streamed: false, stop_logprob: None }
    }
}

#[derive(Debug, Default)]
pub struct Round {
    pub events: Vec<EngineEvent>,
    /// Requests whose cancellation the planner has retired.
    pub cancelled: Vec<RequestId>,
    /// The workers already run the next step as a continuation of this one:
    /// the next round must not cancel or admit anything.
    pub continuing: bool,
    /// The round planned no step although requests are live (the prefill
    /// delayer held them): the driver waits up to this long for more arrivals
    /// before the next round (`R2_PRO_IDLE_DELAY_MS` of the live batcher).
    pub idle: Option<Duration>,
    /// Serving-time HBM budget dips the workers have recorded so far (summed
    /// over ranks, cumulative), when the engine reports them.
    pub hbm_reserve_dips: Option<u64>,
    /// The batcher's cumulative counters for `/metrics`: the prefix cache's
    /// (`prefix_*`) and the overlap and forecast ones ([`SCHEDULER_METRICS`]).
    pub prefix_counters: Vec<(&'static str, u64)>,
}

/// One owner's KV cache, for the per-rank families of `/metrics` ([`StepEngine::rank_caches`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankCache {
    /// KV pages, short and long region.
    pub pages: u64,
    /// Of those, in use by requests as of the last completed step (cached pages nobody reads
    /// are not).
    pub used: u64,
    /// The prefix cache since start; both stay 0 with it off, as vLLM's do.
    pub stats: RankCacheStats,
}

/// The batcher's overlap and forecast counters `/metrics` exports, by batcher key.
const SCHEDULER_METRICS: [(&str, &str, &str, MetricKind); 14] = [
    ("forecast_requests", "dsv4pro_forecast_requests_total", "Decode steps for which the planner was asked to plan the next step ahead", MetricKind::Counter),
    ("forecast_hits", "dsv4pro_forecast_hits_total", "Next steps the planner planned ahead (decode futures)", MetricKind::Counter),
    ("capacity_fallbacks", "dsv4pro_capacity_fallbacks_total", "Planned-ahead steps dropped because a rank voted they do not fit", MetricKind::Counter),
    ("prefill_chained", "dsv4pro_prefill_chained_total", "Prefill steps launched chained onto the running prefill (prefill futures)", MetricKind::Counter),
    ("chain_extensions", "dsv4pro_chain_extensions_total", "Overlapped follow-up steps that carried a further planned-ahead step", MetricKind::Counter),
    ("continued_steps", "dsv4pro_continued_steps_total", "Steps the workers ran as verify continuations of their producer", MetricKind::Counter),
    ("continue_grants", "dsv4pro_continue_grants_total", "Verify continuations granted to the workers", MetricKind::Counter),
    ("graph_episodes", "dsv4pro_graph_episodes_total", "Live decode graph episodes finished", MetricKind::Counter),
    ("mixed_steps", "dsv4pro_mixed_steps_total", "Steps mixing prefill and decode ranks", MetricKind::Counter),
    ("settled_continuations", "dsv4pro_continuation_settle_passes_total",
     "Batcher passes a cache flush or a drain ran to wait for a verify continuation still running on the workers (0 while the server waits for continuations itself)", MetricKind::Counter),
    ("retractions", "dsv4pro_retractions_total",
     "Requests taken out of their slot because their GPU's long-context KV region ran short; each prefills its prompt and output so far again and continues", MetricKind::Counter),
    ("unstarted_cancellations", "dsv4pro_unstarted_cancellations_total",
     "Requests cancelled after their admission to a slot and before their first prefill step ran (no slot to retire)", MetricKind::Counter),
    ("requeued_unstarted", "dsv4pro_requeued_unstarted_total",
     "Requests taken out of their slot for their GPU's long-context KV region before their first prefill step ran; each waits in its queue again (nothing to recompute)", MetricKind::Counter),
    ("outside_retirement_episode_ends", "dsv4pro_outside_retirement_episode_ends_total",
     "Live decode graph episodes ended early because a slot retirement named no request of the step just committed (a long-context retraction of a request between its prefill chunks); the retirement then went to the workers on its own", MetricKind::Counter),
];

/// Form B: the prefix-cache counters `/metrics` exports, by batcher key.
const PREFIX_METRICS: [(&str, &str, &str, MetricKind); 72] = [
    ("prefix_matched_requests", "dsv4pro_prefix_matched_requests_total", "Requests matched against the prefix cache", MetricKind::Counter),
    ("prefix_hits", "dsv4pro_prefix_hits_total", "Requests that started at a cached prefix", MetricKind::Counter),
    ("prefix_cached_tokens", "dsv4pro_prefix_cached_tokens_total", "Prompt tokens served from the prefix cache", MetricKind::Counter),
    ("prefix_prompt_tokens", "dsv4pro_prefix_prompt_tokens_total", "Prompt tokens of matched requests", MetricKind::Counter),
    ("prefix_match_ns", "dsv4pro_prefix_match_ns_total", "Front-end time spent matching prefixes (ns)", MetricKind::Counter),
    ("prefix_lookup_waves", "dsv4pro_prefix_lookup_waves_total", "Shortest prefill first: passes that looked up the waiting requests' prefixes", MetricKind::Counter),
    ("prefix_lookup_requests", "dsv4pro_prefix_lookup_requests_total", "Waiting requests looked up over those passes", MetricKind::Counter),
    ("prefix_lookup_ns", "dsv4pro_prefix_lookup_ns_total", "Front-end time spent in those lookups (ns)", MetricKind::Counter),
    ("prefix_lookup_settle_ns", "dsv4pro_prefix_lookup_settle_ns_total", "Front-end time before those lookups go out: ending the decode episode and flushing its commit (ns)", MetricKind::Counter),
    ("prefix_lookup_exchange_ns", "dsv4pro_prefix_lookup_exchange_ns_total", "Worker round trip of the prefix lookups (ns)", MetricKind::Counter),
    ("prefix_lookup_worker_ns", "dsv4pro_prefix_lookup_worker_ns_total", "Time the slowest worker spent on each prefix lookup (ns)", MetricKind::Counter),
    ("prefix_episode_finishes", "dsv4pro_prefix_episode_finishes_total", "Live episodes a prefix match finished", MetricKind::Counter),
    ("prefix_chain_breaks", "dsv4pro_prefix_chain_breaks_total", "Prefill chains ended so waiting arrivals are matched", MetricKind::Counter),
    ("prefix_deferred_arrivals", "dsv4pro_prefix_deferred_arrivals_total", "Arrivals held through a verify continuation so they are matched", MetricKind::Counter),
    ("prefix_unmatched_whole_prompts", "dsv4pro_prefix_unmatched_whole_prompts_total", "Whole-prompt requests submitted without a prefix match (they never start at a hit)", MetricKind::Counter),
    ("prefix_evictions", "dsv4pro_prefix_evictions_total", "Prefix tree evictions (all owners)", MetricKind::Counter),
    ("prefix_evict_ns", "dsv4pro_prefix_evict_ns_total", "Time spent evicting (ns, all owners)", MetricKind::Counter),
    ("prefix_evicted_full_tokens", "dsv4pro_prefix_evicted_full_tokens_total", "Full-KV tokens evicted from the trees", MetricKind::Counter),
    ("prefix_evicted_swa_tokens", "dsv4pro_prefix_evicted_swa_tokens_total", "SWA tokens evicted from the trees", MetricKind::Counter),
    ("prefix_extra_swa_reclaims", "dsv4pro_prefix_extra_swa_reclaims_total", "Extra SWA window pages taken back", MetricKind::Counter),
    ("prefix_long_evictions", "dsv4pro_prefix_long_evictions_total", "Room checks that evicted tree pages for the long region (long prefix cache)", MetricKind::Counter),
    ("prefix_long_evicted_full_tokens", "dsv4pro_prefix_long_evicted_full_tokens_total", "Full-KV tokens evicted for the long region (long prefix cache)", MetricKind::Counter),
    ("prefix_long_free_pages", "dsv4pro_prefix_long_free_pages", "Long-region pages free (all owners)", MetricKind::Gauge),
    ("prefix_finish_skips", "dsv4pro_prefix_finish_skips_total", "Finished requests freed without a tree insert", MetricKind::Counter),
    ("prefix_checkpoints", "dsv4pro_prefix_checkpoints_total", "Prompts inserted into the trees right after their prefill", MetricKind::Counter),
    ("prefix_checkpoint_page_skips", "dsv4pro_prefix_checkpoint_page_skips_total", "Checkpoints skipped: the request's pages did not cover the prompt", MetricKind::Counter),
    ("prefix_checkpoint_window_skips", "dsv4pro_prefix_checkpoint_window_skips_total", "Checkpoints skipped: decode had moved the SWA window past the prompt", MetricKind::Counter),
    ("prefix_checkpoint_state_skips", "dsv4pro_prefix_checkpoint_state_skips_total", "Checkpoints skipped: a page boundary's compressor state rows were missing", MetricKind::Counter),
    ("prefix_finish_tombstone_skips", "dsv4pro_prefix_finish_tombstone_skips_total", "Finishes whose every new page was a tombstone (no insert at finish)", MetricKind::Counter),
    ("prefix_finish_tombstone_lost", "dsv4pro_prefix_finish_tombstone_lost_total", "Tombstone finishes whose prompt had not gone in before (lost to the tree)", MetricKind::Counter),
    ("prefix_finish_skip_cursor_ahead", "dsv4pro_prefix_finish_skip_cursor_ahead_total", "Finishes freed without an insert: KV cursor ahead of the committed tokens", MetricKind::Counter),
    ("prefix_finish_skip_cursor_behind", "dsv4pro_prefix_finish_skip_cursor_behind_total", "Finishes freed without an insert: KV cursor behind the committed tokens", MetricKind::Counter),
    ("prefix_finish_skip_pages", "dsv4pro_prefix_finish_skip_pages_total", "Finishes freed without an insert: too few pages for the committed tokens", MetricKind::Counter),
    ("prefix_finish_skip_protected", "dsv4pro_prefix_finish_skip_protected_total", "Finishes freed without an insert: borrowed prefix differs from the tree pages held", MetricKind::Counter),
    ("prefix_finish_skip_ahead_rows", "dsv4pro_prefix_finish_skip_ahead_rows_total", "KV rows past the committed tokens over the cursor-ahead finish skips", MetricKind::Counter),
    ("prefix_finish_ahead_inserts", "dsv4pro_prefix_finish_ahead_inserts_total", "Finishes inserted with the KV cursor past the committed tokens by at most an accepted draft and one continued verify step", MetricKind::Counter),
    ("prefix_host_hit_tokens", "dsv4pro_prefix_host_hit_tokens_total", "Prompt tokens hit on the host tier and loaded back", MetricKind::Counter),
    ("prefix_host_backup_tokens", "dsv4pro_prefix_host_backup_tokens_total", "Tokens written through to the host tier", MetricKind::Counter),
    ("prefix_host_backup_bytes", "dsv4pro_prefix_host_backup_bytes_total", "Bytes written through to the host tier", MetricKind::Counter),
    ("prefix_host_load_back_bytes", "dsv4pro_prefix_host_load_back_bytes_total", "Bytes loaded back from the host tier", MetricKind::Counter),
    ("prefix_host_load_starts", "dsv4pro_prefix_host_load_starts_total", "Merged host-tier load-back copies issued (one per wave of matches)", MetricKind::Counter),
    ("prefix_host_load_wait_ns", "dsv4pro_prefix_host_load_wait_ns_total", "Time issuing host-tier load-backs and ordering the step after them (ns)", MetricKind::Counter),
    ("prefix_host_load_no_slot_matches", "dsv4pro_prefix_host_load_no_slot_matches_total", "Prefix matches made while every load-back slot was busy (a host part stays on the host)", MetricKind::Counter),
    ("prefix_host_load_probes", "dsv4pro_prefix_host_load_probes_total", "Host-tier load-backs measured by a probe match (long prefix cache)", MetricKind::Counter),
    ("prefix_host_load_lent_short_pages", "dsv4pro_prefix_host_load_lent_short_pages_total", "Short-region pages lent for host-tier load-backs (long prefix cache)", MetricKind::Counter),
    ("prefix_host_load_lent_long_pages", "dsv4pro_prefix_host_load_lent_long_pages_total", "Long-region pages lent for host-tier load-backs (long prefix cache)", MetricKind::Counter),
    ("prefix_host_load_room_evicted_full_tokens", "dsv4pro_prefix_host_load_room_evicted_full_tokens_total", "Full-KV tokens evicted from the trees to make room for host-tier load-backs (long prefix cache)", MetricKind::Counter),
    ("prefix_host_load_no_room", "dsv4pro_prefix_host_load_no_room_total", "Host-tier load-backs without device room after eviction; the request ran from its device hit", MetricKind::Counter),
    ("prefix_host_load_probe_mismatches", "dsv4pro_prefix_host_load_probe_mismatches_total", "Host-tier load-backs that differed from their probe; the request ran from its device hit", MetricKind::Counter),
    ("prefix_host_load_start_probes", "dsv4pro_prefix_host_load_start_probes_total", "Extra probes that located where a host-tier load-back starts (long prefix cache)", MetricKind::Counter),
    ("prefix_host_load_late_starts", "dsv4pro_prefix_host_load_late_starts_total", "Host-tier load-backs that start past the device hit (long prefix cache)", MetricKind::Counter),
    ("prefix_host_load_room_ns", "dsv4pro_prefix_host_load_room_ns_total", "Time spent making device room for host-tier load-backs (long prefix cache, ns)", MetricKind::Counter),
    ("prefix_host_load_room_wait_ns", "dsv4pro_prefix_host_load_room_wait_ns_total", "Part of that time asleep until host copies in flight freed pages (ns)", MetricKind::Counter),
    ("prefix_disk_prefetched_tokens", "dsv4pro_prefix_disk_prefetched_tokens_total", "Tokens prefetched from the disk tier into the host tier", MetricKind::Counter),
    ("prefix_disk_prefetch_unfulfilled_tokens", "dsv4pro_prefix_disk_prefetch_unfulfilled_tokens_total", "Tokens found on the disk tier that a prefetch could not load", MetricKind::Counter),
    ("prefix_disk_backup_pages", "dsv4pro_prefix_disk_backup_pages_total", "Pages written to the disk tier", MetricKind::Counter),
    ("prefix_match_broadcast_ns", "dsv4pro_prefix_match_broadcast_ns_total", "Worker round trip of the prefix matches (ns)", MetricKind::Counter),
    ("prefix_match_worker_ns", "dsv4pro_prefix_match_worker_ns_total", "Time the slowest worker spent on each round of prefix matches (ns)", MetricKind::Counter),
    ("prefix_match_flushed_commits", "dsv4pro_prefix_match_flushed_commits_total", "Deferred graph commits a prefix match sent on their own", MetricKind::Counter),
    ("prefix_retire_tokens", "dsv4pro_prefix_retire_tokens_total", "Finished tokens sent to the trees at retirement", MetricKind::Counter),
    ("prefix_retire_ns", "dsv4pro_prefix_retire_ns_total", "Retirements carrying finished tokens (ns)", MetricKind::Counter),
    ("prefix_admit_ns", "dsv4pro_prefix_admit_ns_total", "Tree match and lock at admission (ns, all owners)", MetricKind::Counter),
    ("prefix_finish_ns", "dsv4pro_prefix_finish_ns_total", "Tree insert at finish (ns, all owners)", MetricKind::Counter),
    ("prefix_release_ns", "dsv4pro_prefix_release_ns_total", "Tree unlock of unfinished retirements (ns, all owners)", MetricKind::Counter),
    ("prefix_checkpoint_ns", "dsv4pro_prefix_checkpoint_ns_total", "Tree insert after prefill (ns, all owners)", MetricKind::Counter),
    ("prefix_check_events_ns", "dsv4pro_prefix_check_events_ns_total", "Per-step tree event checks (ns, all owners)", MetricKind::Counter),
    ("prefix_ensure_room_ns", "dsv4pro_prefix_ensure_room_ns_total", "Room checks before a step, evictions included (ns, all owners)", MetricKind::Counter),
    ("prefix_tree_full_tokens", "dsv4pro_prefix_tree_full_tokens", "Full-KV tokens the trees hold", MetricKind::Gauge),
    ("prefix_tree_swa_tokens", "dsv4pro_prefix_tree_swa_tokens", "SWA tokens the trees hold", MetricKind::Gauge),
    ("prefix_unstarted_releases", "dsv4pro_prefix_unstarted_releases_total",
     "Prefix matches released for requests cancelled before their first prefill step ran", MetricKind::Counter),
    ("prefix_held_locks", "dsv4pro_prefix_held_locks",
     "Prefix tree locks held (all owners, as each owner last reported; every owner reports when the server goes idle)", MetricKind::Gauge),
    ("prefix_waiting_pins", "dsv4pro_prefix_waiting_pins",
     "SWA pages pinned for matched requests not resident yet (all owners, as each owner last reported)", MetricKind::Gauge),
];

/// The driver's submission queue as an engine sees it inside a round. The live
/// batcher plans more than once per round (the decode-overlap forecast gate and
/// the prefill chain look at what arrived since the round started); requests
/// taken here join the driver's live set before the round's events are
/// published.
pub struct Intake {
    shared: Arc<Shared>,
    late: Arc<Mutex<Vec<(Admitted, RequestId)>>>,
}

/// Token delivery inside a round: an engine whose round runs several steps
/// (the live batcher's prefill chain) hands each step's tokens to the client as
/// that step completes instead of at the end of the round. The finish and the
/// usage still go out when the round's events are published, after the tokens.
#[derive(Clone)]
pub struct Streamer {
    shared: Arc<Shared>,
}

impl Streamer {
    /// Hand `ids` to request `rid`'s sink now (through the publisher thread, in
    /// order with the driver's events); false when the request is unknown or
    /// cancelled, or `ids` is empty.
    pub fn push(&self, rid: RequestId, ids: &[u32]) -> bool {
        self.push_many(vec![(rid, ids.to_vec())]) == 1
    }

    /// [`push`](Self::push) for one step's tokens of many requests, as one
    /// hand-over; returns how many requests' tokens were handed over.
    pub fn push_many(&self, items: Vec<(RequestId, Vec<u32>)>) -> usize {
        self.push_many_logprobs(items.into_iter().map(|(rid, ids)| (rid, ids, None)).collect())
    }

    /// [`push_many`](Self::push_many) with each request's logprobs (one per
    /// token) when it asked for them.
    pub fn push_many_logprobs(&self, items: Vec<(RequestId, Vec<u32>, Option<Vec<TokenLogprob>>)>) -> usize {
        let mut batch = Vec::with_capacity(items.len());
        {
            let handles = self.shared.handles.lock().unwrap();
            for (rid, ids, logprobs) in items {
                match handles.get(&rid) {
                    Some(handle) if !ids.is_empty() && !handle.cancelled.load(Ordering::SeqCst) => {
                        batch.push((handle.sink.clone(),
                                    Event::Tokens { ids: ids.into(), logprobs, cached_tokens: None }));
                    }
                    _ => {}
                }
            }
        }
        let count = batch.len();
        self.shared.publisher.send(batch);
        count
    }
}

impl Intake {
    /// See [`Streamer`].
    pub fn streamer(&self) -> Streamer {
        Streamer { shared: self.shared.clone() }
    }

    /// Whether no submission is waiting.
    pub fn empty(&self) -> bool {
        self.shared.queue.lock().unwrap().items.is_empty()
    }

    /// Every waiting submission; the driver adopts them at the end of the round.
    pub fn take(&self) -> Vec<EngineRequest> {
        let items: Vec<(Admitted, EngineRequest)> = self.shared.queue.lock().unwrap().items.drain(..).collect();
        let mut late = self.late.lock().unwrap();
        items.into_iter().map(|(item, request)| {
            late.push((item, request.rid));
            request
        }).collect()
    }
}

pub trait StepEngine: Send + 'static {
    /// One scheduling round: admit `submitted`, retire `cancel`, and run at
    /// most one step (or one overlap chain). `may_continue` false forbids
    /// granting a new verify continuation.
    fn round(&mut self, submitted: Vec<EngineRequest>, cancel: Vec<RequestId>, may_continue: bool)
        -> Result<Round, String>;
    /// Drain and stop the workers (collective quit).
    fn quit(&mut self) -> Result<(), String>;
    /// `/flush_cache` with no request live. Engines without
    /// a prefix cache keep the default: the device tier flushes evicting nothing (as SGLang with
    /// `--disable-radix-cache`, and the GLM and V4.1-Flash backends); a host or storage tier it does
    /// not have is refused.
    fn flush_cache(&mut self, tier: inferground_backend::CacheTier) -> Result<(), String> {
        use inferground_backend::CacheTier;
        match tier {
            CacheTier::Device | CacheTier::All => Ok(()),
            CacheTier::Host | CacheTier::Storage => Err("this engine has no host or storage cache tier".into()),
        }
    }
    /// With no request live (an idle or stopping driver): move the prefix cache's host and
    /// disk copies in flight on for at most `wait`. Returns whether copies are still in
    /// flight, and the prefix counters after it (published as a round's). Engines without
    /// such copies keep the default: nothing in flight.
    fn settle_cache_backups(&mut self, _wait: Duration) -> Result<(bool, Vec<(&'static str, u64)>), String> {
        Ok((false, Vec::new()))
    }
    /// Each owner's KV cache now, read at the driver's start and after each round. `None` (the
    /// default): not reported, and `/metrics` leaves those lines out.
    fn rank_caches(&self) -> Option<[RankCache; OWNERS]> {
        None
    }
}

/// An idle driver's share of [`StepEngine::settle_cache_backups`] per poll: short, so an
/// arrival waits at most this long for it; the copies move on between polls.
const IDLE_SETTLE_WAIT: Duration = Duration::from_millis(20);

/// How long a stopping driver lets the last copies reach the host and disk tiers (within
/// the front end's drain, so the next start finds them on disk).
const STOP_SETTLE_WAIT: Duration = Duration::from_secs(20);

#[derive(Clone, Debug)]
pub struct BackendConfig {
    /// Live requests the step engine holds per owner, running and waiting
    /// together: its planner refuses more (`max_waiting_per_owner`).
    pub engine_per_owner: usize,
    /// Requests waiting past the running slots, over all owners
    /// (`--max-queued-requests`): with the running slots, the admission limit.
    pub max_queued: usize,
    /// How long an idle driver waits for a submission before re-checking.
    pub idle_poll: Duration,
    /// Follow the front end's cache-aware `routed_rank` (see [`place`]). On
    /// with the worker prefix cache (`launch`), off without it: the rank affinity then buys
    /// nothing, and the router's own in-flight counts lag the slots (a lease
    /// drops after the response is written, so a client's next request can
    /// see every rank full and land on a full one at random).
    pub honor_routed_rank: bool,
}

impl Default for BackendConfig {
    fn default() -> Self {
        // Same per-owner limit as the live batcher (`2 * SLOTS`); the profile's default
        // `--max-queued-requests`.
        Self { engine_per_owner: 2 * SLOTS_PER_OWNER, max_queued: DEFAULT_MAX_QUEUED, idle_poll: Duration::from_millis(50),
               honor_routed_rank: false }
    }
}

impl BackendConfig {
    /// The most requests live at once, running and waiting: `submit` refuses past it.
    pub fn in_flight_limit(&self) -> usize {
        OWNERS * SLOTS_PER_OWNER + self.max_queued
    }
}

/// The profile's default `--max-queued-requests`.
pub const DEFAULT_MAX_QUEUED: usize = OWNERS * 2 * SLOTS_PER_OWNER;

/// When no owner has a free slot, how far past the least-loaded owner the routed owner may be
/// and still get a request for its prefix affinity.
const AFFINITY_SLACK: usize = 8;

/// The owner of a new request, from the backend's exact counts (admitted and
/// not yet ended per owner; a count drops before the client sees the end).
/// The least-loaded owner, as the live batcher picks under ig-pro-serve; with
/// `honor`, the routed owner while it still has a free slot, since a request
/// that has to wait for a slot gains little from the affinity. When no owner
/// has one, the routed owner only while it is at most [`AFFINITY_SLACK`]
/// requests past the least-loaded one and below `cap` (each owner's queue
/// limit). Following it further let the routed owners fill their queues and
/// refuse requests (503) while the others had room: a 2-hour soak at 384
/// requests with the prefix cache on held four owners at their 64 and four
/// near 33.
pub fn place(counts: &[usize; OWNERS], routed: Option<usize>, honor: bool, cap: usize) -> usize {
    let least = (0..OWNERS).min_by_key(|&owner| (counts[owner], owner)).unwrap();
    match routed {
        Some(rank) if honor && counts[rank] < SLOTS_PER_OWNER => rank,
        Some(rank) if honor && counts[least] >= SLOTS_PER_OWNER && counts[rank] < cap
            && counts[rank] <= counts[least] + AFFINITY_SLACK => rank,
        _ => least,
    }
}

/// The admission rule: any prompt length in 1..max_model_len and any
/// max_new_tokens in 1..=cap, as long as prompt + output fit the context.
pub fn validate(caps: &Capabilities, req: &GenRequest) -> Result<(), Reject> {
    let prompt = req.input_ids.len() as u64;
    if prompt == 0 {
        return Err(Reject::Invalid("input_ids must not be empty".into()));
    }
    if !req.mm.is_empty() {
        return Err(Reject::Invalid("DeepSeek-V4-Pro takes text input only".into()));
    }
    if let Some(bad) = req.input_ids.iter().find(|&&id| id >= VOCAB) {
        return Err(Reject::Invalid(format!("token id {bad} is outside the vocabulary")));
    }
    if req.stop_token_ids.iter().any(|&id| id >= VOCAB) {
        return Err(Reject::Invalid("stop_token_ids must be vocabulary ids".into()));
    }
    if req.max_new_tokens == 0 || req.max_new_tokens > caps.max_new_tokens_cap {
        return Err(Reject::Invalid(format!("max_new_tokens must be in 1..={}", caps.max_new_tokens_cap)));
    }
    if req.min_new_tokens > req.max_new_tokens {
        return Err(Reject::Invalid("min_new_tokens exceeds max_new_tokens".into()));
    }
    // P2.1: the device sampler's ranges (FlashInfer: top-p in (0, 1], min-p in [0, 1)).
    let sampling = &req.sampling;
    if !sampling.temperature.is_finite() || sampling.temperature < 0.0 {
        return Err(Reject::Invalid("temperature must be a finite value >= 0".into()));
    }
    if !(sampling.top_p.is_finite() && sampling.top_p > 0.0 && sampling.top_p <= 1.0) {
        return Err(Reject::Invalid("top_p must be in (0, 1]".into()));
    }
    if !(sampling.min_p.is_finite() && (0.0..1.0).contains(&sampling.min_p)) {
        return Err(Reject::Invalid("min_p must be in [0, 1)".into()));
    }
    // P2.1d: SGLang 0.5.22's penalty ranges; logit bias values within OpenAI's
    // [-100, 100], token ids within the vocabulary.
    if !(-2.0..=2.0).contains(&sampling.presence_penalty) {
        return Err(Reject::Invalid("presence_penalty must be in [-2, 2]".into()));
    }
    if !(-2.0..=2.0).contains(&sampling.frequency_penalty) {
        return Err(Reject::Invalid("frequency_penalty must be in [-2, 2]".into()));
    }
    if !(sampling.repetition_penalty > 0.0 && sampling.repetition_penalty <= 2.0) {
        return Err(Reject::Invalid("repetition_penalty must be in (0, 2]".into()));
    }
    if sampling.logit_bias.len() > ig_engine::pro_schedule::MAX_LOGIT_BIAS {
        return Err(Reject::Invalid(format!("logit_bias takes at most {} tokens", ig_engine::pro_schedule::MAX_LOGIT_BIAS)));
    }
    if let Some(&(token, _)) = sampling.logit_bias.iter().find(|&&(token, _)| token >= VOCAB) {
        return Err(Reject::Invalid(format!("logit_bias token {token} is outside the vocabulary")));
    }
    if sampling.logit_bias.iter().any(|&(_, bias)| !(-100.0..=100.0).contains(&bias)) {
        return Err(Reject::Invalid("logit_bias values must be in [-100, 100]".into()));
    }

    if req.logprobs.is_some_and(|k| k > caps.max_top_logprobs) {
        return Err(Reject::Invalid(format!("top_logprobs is limited to {}", caps.max_top_logprobs)));
    }
    if req.routed_rank.is_some_and(|rank| rank >= caps.dp_ranks) {
        return Err(Reject::Invalid("routed_rank is outside the DP group".into()));
    }
    if prompt >= caps.max_model_len as u64 || prompt + req.max_new_tokens as u64 > caps.max_model_len as u64 {
        return Err(Reject::TooLong { max: caps.max_model_len });
    }
    Ok(())
}

/// Pro capabilities at a compiled-in context length; `speculative` false
/// (`--disable-speculative-decoding`) decodes one token per step.
pub fn capabilities(max_model_len: u32, speculative: bool) -> Capabilities {
    Capabilities {
        max_model_len,
        max_new_tokens_cap: max_model_len - 1,
        dp_ranks: OWNERS as u16,
        max_running_per_rank: SLOTS_PER_OWNER as u32,
        max_top_logprobs: ig_engine::pro_schedule::MAX_TOP_LOGPROBS,
        vision: false,
        spec_decode: speculative.then(|| inferground_backend::SpecDecode { kind: "nextn".into(), depth: 1 }),
        kv_page_tokens: crate::cache_spec::PAGE_TOKENS,
    }
}

/// What one launch configures, derived from the `LaunchSpec` before any
/// worker starts.
#[derive(Clone, Debug)]
pub struct LaunchPlan {
    pub caps: Capabilities,
    /// NextN MTP with the verify graph; off with `--disable-speculative-decoding`
    /// or when the checkpoint has no NextN layer.
    pub nextn: bool,
    pub cache: crate::cache_spec::ProCacheSpec,
    /// Scheduler keys for the engine: the compiled-in defaults, the
    /// `LaunchSpec` overrides, then `nextn_mtp` / `verify_graph` set to `nextn`
    /// and, without NextN, every key of [`NEXTN_ONLY_KEYS`] off.
    pub sched: inferground_backend::ConfigTable,
}

/// Scheduler keys that only work with NextN MTP and the verify graph: the verify
/// continuation and its request classes (the planner refuses each of these without MTP:
/// `enable_verify_continue_sampled`, `_grammar`, `_held`, `_near_max`, and
/// `enable_verify_continue_finishing` behind episode_free_decode), the drafts of sampled
/// and penalized requests, and in-episode retirement (only the verify episode takes a
/// retirement between a step's commit and the next plan; the B32 live episode of a decode
/// without NextN ends with the finishing request). `--disable-speculative-decoding` (or a checkpoint without a NextN
/// layer) turns them off with `nextn_mtp`, whatever the defaults or the user's table say;
/// before, the engine refused to start with InvalidConfig.
pub const NEXTN_ONLY_KEYS: &[&str] = &[
    "verify_continue",
    "verify_continue_stop_ids",
    "verify_continue_sampled",
    "verify_continue_held",
    "verify_continue_near_max",
    "verify_continue_grammar",
    "episode_free_decode",
    "sampled_drafts",
    "penalty_drafts",
    "episode_retire",
];

pub fn launch_plan(spec: &LaunchSpec) -> Result<LaunchPlan> {
    if spec.max_model_len < 2 {
        bail!("max_model_len {} leaves no room for a prompt", spec.max_model_len);
    }
    // The eight workers share the disk tier's directory and run with their own working
    // directories, so a relative path is refused here rather than resolved or dropped.
    if let Some(dir) = spec.cache.disk_dir.as_ref().filter(|dir| !dir.is_absolute()) {
        bail!("--kv-disk-cache-dir must be an absolute path, got {}", dir.display());
    }
    let roles = crate::cache_spec::LayerRoles::from_config(&spec.weights.config).map_err(anyhow::Error::msg)?;
    let nextn = spec.speculative_enabled() && roles.nextn_layers() > 0;
    let mut sched = profile::sched_defaults();
    let mut user = spec.sched.clone();
    // A table that leaves the whole-prompt wave keys out (see `official::fill_full_wave_keys`).
    crate::official::fill_full_wave_keys(&mut user);
    sched.extend(user);
    // Q2.6 16.77: whole variable spans with the prefix cache off (validate checked the same).
    crate::official::resolve_variable_cuts(&mut sched);
    crate::official::resolve_late_binding(&mut sched);
    crate::official::resolve_sampled_continuation(&mut sched);
    crate::official::resolve_shortest_prefill_first(&mut sched);
    // Long context: the long region the planner admits requests past the short context against,
    // and the long prefix cache in effect (see `official::resolve_long_context`).
    let (long_pages, _, _) = crate::official::resolve_long_context(&mut sched, spec.max_model_len)
        .map_err(anyhow::Error::msg)?;
    let on = |key: &str| sched.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    if long_pages > 0 && sched.get("long_prefill_interval").and_then(serde_json::Value::as_u64).unwrap_or(0) > 0
        && !on("no_mixed_steps")
    {
        bail!("scheduler key long_prefill_interval > 0 needs no_mixed_steps = true with a long region \
               (set long_prefill_interval = 0 to set no_mixed_steps = false)");
    }
    for key in ["nextn_mtp", "verify_graph"] {
        sched.insert(key.into(), nextn.into());
    }
    if !nextn {
        for key in NEXTN_ONLY_KEYS {
            sched.insert((*key).into(), false.into());
        }
    }
    Ok(LaunchPlan {
        caps: capabilities(spec.max_model_len, nextn),
        nextn,
        cache: crate::cache_spec::ProCacheSpec::new(roles, nextn),
        sched,
    })
}

/// The host and disk tier switches of every worker: with the prefix cache on and a
/// non-zero `--kv-host-cache-size` (off by default; a size or `auto`), the host tier
/// and each worker's share of it, and under
/// an absolute `--kv-disk-cache-dir` that directory and the whole
/// `--kv-disk-cache-size`. The workers share the directory (a prefix one owner
/// wrote is a hit on any owner) and the cap bounds it as a whole: each
/// worker's evictor counts every file in it, so a per-worker share would
/// evict the other workers' pages on the first write after a restart.
fn cache_tier_switches(prefix_cache: bool, cache: &inferground_backend::CacheSpec) -> Vec<(&'static str, String)> {
    let mut switches = Vec::new();
    if !prefix_cache || cache.host_bytes == 0 {
        return switches;
    }
    switches.push(("IG_PRO_HOST_CACHE", "1".to_string()));
    switches.push(("IG_PRO_HOST_CACHE_BYTES", (cache.host_bytes / OWNERS as u64).to_string()));
    if let Some(dir) = cache.disk_dir.as_ref().filter(|dir| dir.is_absolute()) {
        switches.push(("IG_PRO_DISK_CACHE_DIR", dir.display().to_string()));
        switches.push(("IG_PRO_DISK_CACHE_BYTES", cache.disk_bytes.to_string()));
    }
    switches
}

/// Long context: with a long region (`IG_PRO_LONG_POOL_PAGES` > 0 among `switches`), the workers'
/// long-geometry frequency tables, an asset of the install beside the official 9472 ones
/// (`--frequency-cache` keeps naming those); a worker with a long region and no tables refuses
/// to load.
fn long_frequency_switch(switches: &[(&'static str, String)], kernels: &std::path::Path)
    -> Option<(&'static str, String)>
{
    let pages = switches.iter().find(|(name, _)| *name == "IG_PRO_LONG_POOL_PAGES")
        .and_then(|(_, value)| value.parse::<u64>().ok()).unwrap_or(0);
    (pages > 0).then(|| ("IG_PRO_LONG_FREQUENCY_CACHE",
        kernels.join("dsv4pro/jit-cache/frequencies/1048576").display().to_string()))
}

/// Where the host tier's size came from, for each worker's `HOST_TIER` start-up line
/// (`packed_slots::host_tier_origin` reads these): the source the binary resolved (`auto`, `user`,
/// `default`), and for an automatic size the free memory and the reserve it was based on. Only with
/// a host tier (`tiers` holds its share).
fn host_origin_switches(tiers: &[(&'static str, String)], origin: &inferground_backend::HostTierOrigin)
    -> Vec<(&'static str, String)>
{
    if !tiers.iter().any(|(name, _)| *name == "IG_PRO_HOST_CACHE_BYTES") {
        return Vec::new();
    }
    let mut switches = vec![("IG_PRO_HOST_CACHE_SOURCE", origin.source.clone())];
    switches.extend(origin.available.map(|bytes| ("IG_PRO_HOST_CACHE_AVAILABLE", bytes.to_string())));
    switches.extend(origin.reserve.map(|bytes| ("IG_PRO_HOST_CACHE_RESERVE", bytes.to_string())));
    switches
}

/// `ModelBackend::cache_tiers`: the tiers `launch` builds for `sched` and `cache`, by the rule
/// `spawn_group` applies to the workers' switches ([`cache_tier_switches`] with the prefix cache
/// on). The host tier's bytes are each worker's requested share; a worker pins
/// whole pages of it, and half or a quarter when a pin fails (its `HOST_TIER` line says what it got).
/// With them, the long prefix cache and the long region `launch_plan` gives for `max_model_len`
/// (`official::resolve_long_context`; the host tier takes the long prefix cache's trees).
pub fn cache_tiers_in_effect(sched: &inferground_backend::ConfigTable, max_model_len: u32,
                             cache: &inferground_backend::CacheSpec)
    -> inferground_backend::ConfigTable
{
    use serde_json::Value;
    let mut merged = profile::sched_defaults();
    merged.extend(sched.clone());
    let on = |key: &str| merged.get(key).and_then(Value::as_bool) == Some(true);
    let prefix = on("prefix_cache");
    let switches = cache_tier_switches(prefix, cache);
    let switch = |name: &str| switches.iter().find(|(key, _)| *key == name).map(|(_, value)| value.clone());
    let host_bytes = switch("IG_PRO_HOST_CACHE_BYTES").and_then(|bytes| bytes.parse::<u64>().ok()).unwrap_or(0);
    let host_off = if !prefix {
        Some("prefix_cache is off")
    } else if host_bytes == 0 {
        Some("off by default; --kv-host-cache-size <size>|auto turns it on (0 bytes now: not given, given as 0, or auto found too little free host memory)")
    } else {
        None
    };
    let disk_dir = switch("IG_PRO_DISK_CACHE_DIR");
    let disk_off = if disk_dir.is_some() {
        None
    } else if cache.disk_dir.is_none() {
        Some("no --kv-disk-cache-dir")
    } else if host_off.is_some() {
        Some("the disk tier needs the host tier")
    } else {
        Some("--kv-disk-cache-dir is not an absolute path")
    };
    let mut out = inferground_backend::ConfigTable::new();
    out.insert("prefix_cache".into(), prefix.into());
    out.insert("host_bytes_per_rank".into(), host_bytes.into());
    out.insert("host_bytes_per_rank_basis".into(),
        format!("--kv-host-cache-size split over the {OWNERS} workers; each pins whole pages of its share").into());
    out.insert("host_off_reason".into(), host_off.map_or(Value::Null, Value::from));
    out.insert("disk_dir".into(), disk_dir.map_or(Value::Null, Value::from));
    out.insert("disk_bytes".into(), switch("IG_PRO_DISK_CACHE_BYTES").and_then(|bytes| bytes.parse::<u64>().ok()).map_or(Value::Null, Value::from));
    out.insert("disk_off_reason".into(), disk_off.map_or(Value::Null, Value::from));
    let mut long = merged.clone();
    match crate::official::resolve_long_context(&mut long, max_model_len) {
        Ok((pages, _, off)) => {
            out.insert("long_prefix_cache".into(), long.get("long_prefix_cache").cloned().unwrap_or(Value::Null));
            out.insert("long_prefix_cache_off_reason".into(), off.map_or(Value::Null, Value::from));
            out.insert("long_pool_pages".into(), pages.into());
        }
        Err(error) => {
            out.insert("long_prefix_cache".into(), Value::Null);
            out.insert("long_prefix_cache_off_reason".into(), error.into());
            out.insert("long_pool_pages".into(), Value::Null);
        }
    }
    out
}

/// Spawn one worker per GPU. Call on the thread that lives as long as the
/// server (the main thread): `PR_SET_PDEATHSIG` fires when the spawning
/// thread exits. `rank_env` adds variables per rank after the switch table
/// (the transitional launch template's artifact environment, see `launch`).
/// With `stderr_dir` each rank writes its stderr to `rank-R.stderr.log` there,
/// as the official launcher does.
pub fn spawn_group(spec: &LaunchSpec, payload: &str, rank_env: impl Fn(u16) -> Vec<(String, String)>,
                   stderr_dir: Option<&std::path::Path>)
    -> Result<Vec<Child>>
{
    let mut children = Vec::with_capacity(OWNERS);
    let topology = crate::official::Topology::probe();
    let mut switches = crate::official::worker_env(&launch_plan(spec)?.sched, topology.as_ref()).map_err(anyhow::Error::msg)?;
    // Each worker's share of --kv-host-cache-size, with the prefix cache on and a
    // host size given (the size is the deployment's; 0, the default, builds no host tier).
    let on = |name: &str| switches.iter().any(|(key, value)| *key == name && value == "1");
    let tiers = cache_tier_switches(on("IG_PRO_PREFIX_CACHE"), &spec.cache);
    switches.extend(host_origin_switches(&tiers, &spec.host_tier_origin()));
    switches.extend(tiers);
    let kernels = crate::kernels::kernels_dir(&spec.worker_exe);
    if let Some(switch) = long_frequency_switch(&switches, &kernels) {
        switches.push(switch);
    }
    let library_path = crate::kernels::library_path(
        &kernels,
        std::env::var_os("LD_LIBRARY_PATH").as_deref(),
    );
    for rank in 0..OWNERS as u16 {
        let args = WorkerArgs { rank, world: OWNERS as u16, ipc: "stdio".into(), payload: payload.to_string() };
        let stderr = match stderr_dir {
            Some(dir) => Some(std::fs::File::create(dir.join(format!("rank-{rank}.stderr.log")))?),
            None => None,
        };
        match spawn_worker(&spec.worker_exe, &args, |command| {
            command.stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped());
            if let Some(file) = stderr {
                command.stderr(file);
            }
            command.env("LD_LIBRARY_PATH", &library_path);
            // The workers keep the serving process's working directory; PWD says so
            // (an inherited PWD may name another directory, which shells then stat).
            if let Ok(cwd) = std::env::current_dir() {
                command.env("PWD", cwd);
            }
            // A variable the integration removed must not reach a worker through the
            // serving process's own environment (e.g. the in-lease MegaMoE JIT
            // authorization, which the official launcher never gave the workers).
            for (name, _, disposition) in crate::official::RECIPE_SWITCHES {
                if *disposition == crate::official::Disposition::Removed {
                    command.env_remove(name);
                }
            }
            command.envs(switches.iter().map(|(name, value)| (*name, value.as_str())));
            command.envs(rank_env(rank));
        }) {
            Ok(child) => children.push(child),
            Err(error) => {
                for mut child in children {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                return Err(error);
            }
        }
    }
    Ok(children)
}

struct Admitted {
    owner: usize,
    prompt_tokens: u32,
    sink: Arc<EventSink>,
    cancelled: Arc<AtomicBool>,
    usage: Usage,
}

/// A request no owner had room for when it arrived: it has no owner yet.
struct Waiting {
    item: Admitted,
    request: EngineRequest,
    /// The front end's routed rank, for [`place`] when the request gets its owner.
    routed: Option<usize>,
}

struct Queue {
    /// Owned requests the driver has not handed to the engine yet.
    items: VecDeque<(Admitted, EngineRequest)>,
    /// Requests waiting for an owner with room, oldest first (SGLang's waiting queue past
    /// the engine's own limit).
    waiting: VecDeque<Waiting>,
    /// Owned and not yet ended, per owner (the step engine's share of the live requests).
    counts: [usize; OWNERS],
    closed: bool,
    failure: Option<String>,
    /// `/flush_cache` waiting for the driver's next idle moment, and where
    /// its result goes.
    flush: Option<(inferground_backend::CacheTier, std::sync::mpsc::Sender<Result<(), String>>)>,
}

#[derive(Default)]
struct Counters {
    rounds: AtomicU64,
    deferred_cancels: AtomicU64,
    aborted: AtomicU64,
    hbm_reserve_dips: AtomicU64,
    prefix: Mutex<HashMap<&'static str, u64>>,
    rank_caches: Mutex<Option<[RankCache; OWNERS]>>,
}

type Batch = Vec<(Arc<EventSink>, Event)>;

/// One thread pushes every client event, in the order handed over, so waking
/// the response streams stays off the scheduling thread (the live batcher's
/// `R2_PRO_ASYNC_PUBLISH` publisher under ig-pro-serve).
struct Publisher {
    sender: Mutex<Option<std::sync::mpsc::Sender<Batch>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Publisher {
    fn spawn() -> std::result::Result<Self, String> {
        let (sender, batches) = std::sync::mpsc::channel::<Batch>();
        let thread = std::thread::Builder::new()
            .name("pro-backend-publish".into())
            .spawn(move || {
                for batch in batches {
                    for (sink, event) in batch {
                        sink.push(event);
                    }
                }
            })
            .map_err(|e| format!("publisher thread: {e}"))?;
        Ok(Self { sender: Mutex::new(Some(sender)), thread: Mutex::new(Some(thread)) })
    }

    /// Push `batch` on the publisher thread (here once it has closed).
    fn send(&self, batch: Batch) {
        if batch.is_empty() {
            return;
        }
        let rest = match self.sender.lock().unwrap().as_ref() {
            Some(sender) => sender.send(batch).err().map(|error| error.0),
            None => Some(batch),
        };
        for (sink, event) in rest.into_iter().flatten() {
            sink.push(event);
        }
    }

    /// Deliver everything handed over and stop the thread.
    fn close(&self) {
        drop(self.sender.lock().unwrap().take());
        if let Some(thread) = self.thread.lock().unwrap().take() {
            let _ = thread.join();
        }
    }
}

/// A live request as cancellation and [`Streamer`] find it.
struct Handle {
    token: u64,
    cancelled: Arc<AtomicBool>,
    sink: Arc<EventSink>,
}

struct Shared {
    cfg: BackendConfig,
    queue: Mutex<Queue>,
    ready: Condvar,
    health: Mutex<Health>,
    handles: Mutex<HashMap<RequestId, Handle>>,
    next_token: AtomicU64,
    counters: Counters,
    publisher: Publisher,
}

pub struct Backend {
    caps: Capabilities,
    cfg: BackendConfig,
    shared: Arc<Shared>,
    driver: Mutex<Option<JoinHandle<()>>>,
}

impl Backend {
    /// Start the driver thread over `engine` (the workers are already up).
    pub fn start<E: StepEngine>(caps: Capabilities, cfg: BackendConfig, engine: E) -> Self {
        Self::start_with(caps, cfg, |_| Ok::<_, String>(engine)).expect("an infallible engine")
    }

    /// Start the driver thread over the engine `make` builds from the queue's
    /// [`Intake`] (the live batcher plans more than once per round).
    pub fn start_with<E: StepEngine>(
        caps: Capabilities, cfg: BackendConfig, make: impl FnOnce(Intake) -> std::result::Result<E, String>,
    ) -> std::result::Result<Self, String> {
        let shared = Arc::new(Shared {
            cfg: cfg.clone(),
            queue: Mutex::new(Queue { items: VecDeque::new(), waiting: VecDeque::new(), counts: [0; OWNERS], closed: false,
                                      failure: None, flush: None }),
            ready: Condvar::new(),
            health: Mutex::new(Health::Ready),
            handles: Mutex::new(HashMap::new()),
            next_token: AtomicU64::new(1),
            counters: Counters::default(),
            publisher: Publisher::spawn()?,
        });
        let late = Arc::new(Mutex::new(Vec::new()));
        let engine = make(Intake { shared: shared.clone(), late: late.clone() })?;
        let driver = {
            let shared = shared.clone();
            let poll = cfg.idle_poll;
            std::thread::Builder::new()
                .name("pro-backend-driver".into())
                .spawn(move || Driver::new(shared, engine, poll, late).run())
                .map_err(|e| format!("driver thread: {e}"))?
        };
        Ok(Self { caps, cfg, shared, driver: Mutex::new(Some(driver)) })
    }
}

impl ModelBackend for Backend {
    fn build_info() -> BuildInfo {
        profile::build_info()
    }

    /// The kernels' and the engine's compiled-in switches (build-check.toml `[caps]`).
    fn build_caps() -> Vec<(String, String)> {
        ig_engine::build_caps().into_iter().map(|(name, value)| (name.into(), value.into())).collect()
    }

    fn default_config() -> &'static str {
        crate::official::DEFAULT_CONFIG
    }

    fn validate_config(sched: &inferground_backend::ConfigTable) -> std::result::Result<(), String> {
        crate::official::validate(sched)
    }

    /// The variable prefill cuts, late binding, the continuation of sampled requests, shortest prefill
    /// first, the long region, the long prefix cache and the whole-prompt wave keys in effect
    /// (`official::resolve_variable_cuts`, `resolve_late_binding`, `resolve_sampled_continuation`,
    /// `resolve_shortest_prefill_first`, `resolve_long_context`,
    /// `fill_full_wave_keys`).
    fn derived_config(sched: &inferground_backend::ConfigTable, max_model_len: u32) -> inferground_backend::ConfigTable {
        let mut derived = crate::official::derived_cuts(sched);
        derived.extend(crate::official::derived_late_binding(sched));
        derived.extend(crate::official::derived_sampled_continuation(sched));
        derived.extend(crate::official::derived_shortest_prefill_first(sched));
        derived.extend(crate::official::derived_long_pool(sched, max_model_len));
        derived.extend(crate::official::derived_long_prefix_cache(sched, max_model_len));
        derived.extend(crate::official::derived_full_wave(sched));
        derived
    }

    /// The cache tiers the launch builds ([`cache_tiers_in_effect`]).
    fn cache_tiers(sched: &inferground_backend::ConfigTable, max_model_len: u32, cache: &inferground_backend::CacheSpec)
        -> inferground_backend::ConfigTable
    {
        cache_tiers_in_effect(sched, max_model_len, cache)
    }

    /// `--kv-host-cache-size auto` is based on this ([`profile::HOST_MEMORY_RESERVE`]).
    fn host_memory_reserve() -> Option<u64> {
        Some(profile::HOST_MEMORY_RESERVE)
    }

    fn profile(weights: &WeightsInfo) -> Result<ModelProfile> {
        profile::profile(weights)
    }

    fn launch(spec: LaunchSpec) -> Result<Self> {
        // Before any worker starts, so they inherit it too.
        raise_open_file_limit();
        let plan = launch_plan(&spec)?;
        #[cfg(target_os = "linux")]
        return crate::launch::launch(spec, plan);
        #[cfg(not(target_os = "linux"))]
        {
            let _ = plan;
            bail!("dsv4pro-serve: the live DeepSeek-V4-Pro engine needs Linux and CUDA")
        }
    }

    fn worker_main(args: WorkerArgs) -> ! {
        if let Err(error) = worker_init() {
            eprintln!("dsv4pro worker {}: {error:#}", args.rank);
            std::process::exit(3);
        }
        #[cfg(target_os = "linux")]
        if let Err(error) = crate::launch::worker_main(&args) {
            eprintln!("dsv4pro worker {}: {error:#}", args.rank);
            std::process::exit(1);
        }
        #[cfg(not(target_os = "linux"))]
        eprintln!("dsv4pro worker {}: the live engine needs Linux and CUDA", args.rank);
        std::process::exit(0);
    }

    /// `/flush_cache`: refused while requests are live (the front end asks
    /// again until its timeout); otherwise the driver runs it when idle.
    fn flush_cache(&self, tier: inferground_backend::CacheTier) -> Result<(), String> {
        // No disk tier is flushed, whatever the cache settings: refused before the busy check, so a
        // client asking with a timeout gets the refusal at once instead of busy retries.
        if tier == inferground_backend::CacheTier::Storage {
            return Err("the Pro backend does not flush its disk tier (remove the files)".into());
        }
        let (reply, done) = std::sync::mpsc::channel();
        {
            let mut queue = self.shared.queue.lock().unwrap();
            if let Some(failure) = &queue.failure {
                return Err(format!("the Pro engine failed: {failure}"));
            }
            let live: usize = queue.counts.iter().sum::<usize>() + queue.waiting.len();
            if live > 0 || !queue.items.is_empty() || queue.flush.is_some() {
                return Err(format!("{}: {live} requests live", inferground_backend::FLUSH_BUSY_PREFIX));
            }
            queue.flush = Some((tier, reply));
        }
        self.shared.ready.notify_all();
        done.recv_timeout(Duration::from_secs(120)).map_err(|_| "the Pro driver did not run the flush".to_string())?
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    /// As SGLang and vLLM: the stop token that ends a request (EOS or a stop id) counts in
    /// `completion_tokens` and, for a request with logprobs, has its entry (the driver records
    /// it before the end); its text is never shown.
    fn counts_stop_token(&self) -> bool {
        true
    }

    /// The admission bound `submit` enforces: the running slots plus
    /// `--max-queued-requests` (256 + 512 by default), whether a request waits in the
    /// engine's planner or here for an owner.
    fn max_in_flight_requests(&self) -> Option<u32> {
        u32::try_from(self.cfg.in_flight_limit()).ok()
    }

    /// Non-blocking; never waits for a GPU step.
    fn submit(&self, req: GenRequest, sink: EventSink) -> Result<ReqHandle, Reject> {
        validate(&self.caps, &req)?;
        let mut queue = self.shared.queue.lock().unwrap();
        if queue.failure.is_some() || queue.closed {
            return Err(Reject::Busy);
        }
        if queue.counts.iter().sum::<usize>() + queue.waiting.len() >= self.cfg.in_flight_limit() {
            return Err(Reject::Busy);
        }
        let routed = req.routed_rank.map(usize::from);
        let owner = place(&queue.counts, routed, self.cfg.honor_routed_rank, self.cfg.engine_per_owner);
        // Arrival order: while older requests wait for an owner, a new one waits behind them.
        let owned = queue.waiting.is_empty() && queue.counts[owner] < self.cfg.engine_per_owner;
        let mut handles = self.shared.handles.lock().unwrap();
        if handles.contains_key(&req.rid) {
            return Err(Reject::Invalid(format!("request {} is still live", req.rid)));
        }
        if owned {
            queue.counts[owner] += 1;
        }
        let token = self.shared.next_token.fetch_add(1, Ordering::Relaxed);
        let cancelled = Arc::new(AtomicBool::new(false));
        let sink = Arc::new(sink);
        handles.insert(req.rid, Handle { token, cancelled: cancelled.clone(), sink: sink.clone() });
        drop(handles);
        let prompt_tokens = req.input_ids.len() as u32;
        let max_new_tokens = req.max_new_tokens;
        let request = EngineRequest {
            rid: req.rid,
            owner,
            input_ids: Arc::new(req.input_ids),
            max_new_tokens,
            min_new_tokens: req.min_new_tokens,
            stops: StopSet::new(req.stop_token_ids),
            sampling: req.sampling,
            logprobs: req.logprobs,
            grammar: req.grammar,
            cache_salt: req.cache_salt,
        };
        let usage = Usage { prompt_tokens, ..Usage::default() };
        let item = Admitted { owner, prompt_tokens, sink, cancelled, usage };
        if owned {
            queue.items.push_back((item, request));
        } else {
            queue.waiting.push_back(Waiting { item, request, routed });
        }
        self.shared.ready.notify_all();
        Ok(ReqHandle { rid: req.rid, token })
    }

    /// Deferred: the request ends with `Finish::Abort` once the planner has
    /// released its slot, or at the driver's next round while it still waits
    /// for an owner.
    fn cancel(&self, handle: ReqHandle) {
        if let Some(live) = self.shared.handles.lock().unwrap().get(&handle.rid) {
            if live.token == handle.token {
                live.cancelled.store(true, Ordering::SeqCst);
            }
        }
        self.shared.ready.notify_all();
    }

    fn load(&self) -> LoadSnapshot {
        let queue = self.shared.queue.lock().unwrap();
        let mut queued = [0u32; OWNERS];
        for (item, _) in &queue.items {
            queued[item.owner] += 1;
        }
        // Requests waiting for an owner belong to no rank yet: spread over the ranks, so
        // the sum is right.
        let waiting = |owner: usize| ((queue.waiting.len() + OWNERS - 1 - owner) / OWNERS) as u32;
        let caches = self.shared.counters.rank_caches.lock().unwrap().unwrap_or_default();
        LoadSnapshot {
            ranks: (0..OWNERS).map(|owner| RankLoad {
                running: queue.counts[owner] as u32 - queued[owner],
                queued: queued[owner] + waiting(owner),
                // The engine's figure is of its last step: with no request on the owner none
                // holds a page, whatever that step saw.
                kv_used_pages: if queue.counts[owner] == 0 { 0 } else { caches[owner].used },
                kv_total_pages: caches[owner].pages,
                ..RankLoad::default()
            }).collect(),
        }
    }

    fn cache_stats(&self) -> Option<Vec<RankCacheStats>> {
        let caches = (*self.shared.counters.rank_caches.lock().unwrap())?;
        Some(caches.iter().map(|cache| cache.stats).collect())
    }

    fn health(&self) -> Health {
        self.shared.health.lock().unwrap().clone()
    }

    fn metrics(&self) -> BackendMetrics {
        let counter = |name, help, value: &AtomicU64| MetricSample {
            name, help, kind: MetricKind::Counter, labels: Vec::new(), value: value.load(Ordering::Relaxed) as f64,
        };
        let c = &self.shared.counters;
        let prefix = c.prefix.lock().unwrap();
        let prefix_samples = PREFIX_METRICS.iter().chain(&SCHEDULER_METRICS).filter_map(|(key, name, help, kind)| prefix.get(key).map(|value| MetricSample {
            name, help, kind: *kind, labels: Vec::new(), value: *value as f64,
        }));
        #[cfg(target_os = "linux")]
        let heap = crate::malloc::samples();
        #[cfg(not(target_os = "linux"))]
        let heap = Vec::new();
        BackendMetrics {
            samples: vec![
                counter("dsv4pro_rounds_total", "Scheduling rounds run by the Pro driver", &c.rounds),
                counter("dsv4pro_deferred_cancellations_total",
                        "Cancellations held back one round by a verify continuation", &c.deferred_cancels),
                counter("dsv4pro_aborted_requests_total", "Requests ended by cancellation", &c.aborted),
                counter("dsv4pro_hbm_reserve_dips_total",
                        "Serving-time allocations that went below the worker HBM reserve", &c.hbm_reserve_dips),
            ].into_iter().chain(prefix_samples).chain(heap).collect(),
        }
    }

    /// Stop admitting, let the driver finish its live requests for up to
    /// `drain`, then end what is left with an error and quit the workers.
    fn shutdown(&self, drain: Duration) {
        self.shared.queue.lock().unwrap().closed = true;
        self.shared.ready.notify_all();
        let deadline = Instant::now() + drain;
        if let Some(driver) = self.driver.lock().unwrap().take() {
            while !driver.is_finished() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            if !driver.is_finished() {
                self.shared.queue.lock().unwrap().failure.get_or_insert_with(|| "server shutting down".into());
                self.shared.ready.notify_all();
            }
            let _ = driver.join();
        }
    }
}

struct Driver<E: StepEngine> {
    shared: Arc<Shared>,
    engine: E,
    poll: Duration,
    live: BTreeMap<RequestId, Admitted>,
    continuing: bool,
    /// Cancellations the planner has been given but not yet retired.
    sent: Vec<RequestId>,
    /// Requests the engine took through its [`Intake`] during a round.
    late: Arc<Mutex<Vec<(Admitted, RequestId)>>>,
    /// The last round's idle wait (see [`Round::idle`]).
    idle: Option<Duration>,
    /// Client events not yet handed to the publisher thread.
    out: Batch,
    /// A round ran since the engine last reported no cache copies in flight
    /// ([`StepEngine::settle_cache_backups`]).
    backups_due: bool,
}

/// The driver's share of the queue for one round: the owned submissions, the requests
/// cancelled while they waited for an owner, and whether the backend is closed and drained.
type Drained = (Vec<(Admitted, EngineRequest)>, Vec<(RequestId, Admitted)>, bool);

impl<E: StepEngine> Driver<E> {
    fn new(shared: Arc<Shared>, engine: E, poll: Duration, late: Arc<Mutex<Vec<(Admitted, RequestId)>>>) -> Self {
        Self { shared, engine, poll, live: BTreeMap::new(), continuing: false, sent: Vec::new(), late, idle: None,
               out: Vec::new(), backups_due: false }
    }

    /// Nothing live: let the engine move its cache copies in flight on for at most `wait`,
    /// and publish its prefix counters after it.
    fn settle_backups(&mut self, wait: Duration) -> Result<(), String> {
        let (in_flight, counters) = self.engine.settle_cache_backups(wait)?;
        if !counters.is_empty() {
            self.shared.counters.prefix.lock().unwrap().extend(counters.iter().copied());
        }
        self.backups_due = in_flight;
        Ok(())
    }

    /// Adopt what the engine took through its intake during the last round.
    fn adopt_late(&mut self) {
        let late: Vec<(Admitted, RequestId)> = self.late.lock().unwrap().drain(..).collect();
        for (item, rid) in late {
            self.live.insert(rid, item);
        }
    }

    fn run(mut self) {
        let error = self.serve().err();
        if let Some(error) = &error {
            self.fail_all(error);
        }
        if let Err(quit) = self.engine.quit() {
            if error.is_none() {
                *self.shared.health.lock().unwrap() = Health::Failed(quit);
            }
        }
        self.flush();
        self.shared.publisher.close();
    }

    fn publish_rank_caches(&self) {
        if let Some(caches) = self.engine.rank_caches() {
            *self.shared.counters.rank_caches.lock().unwrap() = Some(caches);
        }
    }

    fn serve(&mut self) -> Result<(), String> {
        // Before the first request: the page layout is known from the start.
        self.publish_rank_caches();
        loop {
            let (submitted, unowned, stop) = self.drain()?;
            if !unowned.is_empty() {
                // No engine saw them: they end here, and their place is free at once.
                for (rid, item) in unowned {
                    self.end_unowned(rid, item, Finish::Abort);
                }
                self.flush();
            }
            if stop {
                // Before the workers stop: the last prompts reach the host and disk tiers,
                // so a restart finds them on disk.
                if self.backups_due {
                    self.settle_backups(STOP_SETTLE_WAIT)?;
                }
                return Ok(());
            }
            // A verify continuation can outlive its last request: a request that finishes
            // inside the continued step keeps its slot through the continuation the workers
            // already run (stop ids, the length limit). Then one more round, with nothing
            // submitted, settles it before the driver idles or runs a pending /flush_cache,
            // which would otherwise end the graph episode under the running continuation.
            if self.live.is_empty() && submitted.is_empty() && !self.continuing {
                // Idle: a pending /flush_cache runs now, between steps.
                let flush = self.shared.queue.lock().unwrap().flush.take();
                if let Some((tier, reply)) = flush {
                    let _ = reply.send(self.engine.flush_cache(tier));
                }
                // The workers move cache copies on only when a step is prepared: an idle
                // driver moves them on itself, a short wait per poll, until none is left.
                if self.backups_due {
                    self.settle_backups(IDLE_SETTLE_WAIT)?;
                }
                continue;
            }
            self.backups_due = true;
            let mut requests = Vec::with_capacity(submitted.len());
            for (item, request) in submitted {
                self.live.insert(request.rid, item);
                requests.push(request);
            }
            let pending: Vec<RequestId> = self.live.iter()
                .filter(|(rid, item)| item.cancelled.load(Ordering::SeqCst) && !self.sent.contains(rid))
                .map(|(rid, _)| *rid).collect();
            // A continuation step is already running on the workers: it
            // cancels nothing. Its cancellations wait one round, and no new
            // continuation is granted while any is waiting.
            let cancel = if self.continuing {
                if !pending.is_empty() {
                    self.shared.counters.deferred_cancels.fetch_add(pending.len() as u64, Ordering::Relaxed);
                }
                Vec::new()
            } else {
                pending.clone()
            };
            self.sent.extend(&cancel);
            let round = self.engine.round(requests, cancel, pending.is_empty());
            self.adopt_late();
            let round = round?;
            self.shared.counters.rounds.fetch_add(1, Ordering::Relaxed);
            self.publish_rank_caches();
            if let Some(dips) = round.hbm_reserve_dips {
                self.shared.counters.hbm_reserve_dips.fetch_max(dips, Ordering::Relaxed);
            }
            if !round.prefix_counters.is_empty() {
                self.shared.counters.prefix.lock().unwrap().extend(round.prefix_counters.iter().copied());
            }
            self.continuing = round.continuing;
            self.idle = round.idle;
            self.publish(round)?;
        }
    }

    /// Pending submissions; waits briefly while nothing is live. `stop` once
    /// closed and drained.
    fn drain(&mut self) -> Result<Drained, String> {
        let mut queue = self.shared.queue.lock().unwrap();
        if let Some(failure) = queue.failure.clone() {
            return Err(failure);
        }
        let cap = self.shared.cfg.engine_per_owner;
        // A continuation still on the workers is settled before the driver waits (see `serve`).
        if self.live.is_empty() && queue.items.is_empty() && queue.waiting.is_empty() && !self.continuing {
            if queue.closed {
                return Ok((Vec::new(), Vec::new(), true));
            }
            queue = self.shared.ready.wait_timeout(queue, self.poll).unwrap().0;
        } else if let Some(wait) = self.idle.take()
            .filter(|_| queue.items.is_empty() && !(!queue.waiting.is_empty() && queue.counts.iter().any(|&n| n < cap)))
        {
            // The last round planned nothing although requests are live: give a
            // burst of arrivals that long before planning again.
            queue = self.shared.ready.wait_timeout(queue, wait).unwrap().0;
        }
        // Requests cancelled while they wait for an owner end now (SGLang drops an aborted
        // request from its waiting queue at the next scheduling pass).
        let mut unowned = Vec::new();
        if queue.waiting.iter().any(|waiting| waiting.item.cancelled.load(Ordering::SeqCst)) {
            let (cancelled, kept): (VecDeque<Waiting>, VecDeque<Waiting>) = std::mem::take(&mut queue.waiting)
                .into_iter().partition(|waiting| waiting.item.cancelled.load(Ordering::SeqCst));
            queue.waiting = kept;
            unowned.extend(cancelled.into_iter().map(|waiting| (waiting.request.rid, waiting.item)));
        }
        // The oldest waiting requests get the owners that have room, as they would have
        // had they arrived now.
        while let Some(front) = queue.waiting.front() {
            let owner = place(&queue.counts, front.routed, self.shared.cfg.honor_routed_rank, cap);
            if queue.counts[owner] >= cap {
                break;
            }
            let Waiting { mut item, mut request, .. } = queue.waiting.pop_front().expect("front present");
            queue.counts[owner] += 1;
            item.owner = owner;
            request.owner = owner;
            queue.items.push_back((item, request));
        }
        Ok((queue.items.drain(..).collect(), unowned, false))
    }

    fn publish(&mut self, round: Round) -> Result<(), String> {
        for event in round.events {
            let item = self.live.get_mut(&event.rid).ok_or("the engine published a request that is not live")?;
            item.usage.completion_tokens += event.tokens.len() as u32;
            item.usage.spec_verify_steps += event.spec_verify_steps;
            item.usage.spec_accepted_tokens += event.spec_accepted_tokens;
            if let Some(cached) = event.cached_tokens {
                item.usage.cached_tokens = cached;
            }
            let cancelled = item.cancelled.load(Ordering::SeqCst);
            let (tokens, logprobs) = if event.streamed { (SmallVec::new(), None) } else { (event.tokens, event.logprobs) };
            if !cancelled && (!tokens.is_empty() || event.cached_tokens.is_some()) {
                self.out.push((item.sink.clone(), Event::Tokens {
                    ids: tokens,
                    logprobs,
                    cached_tokens: event.cached_tokens,
                }));
            }
            if let Some(finish) = event.finish {
                // A cancelled request that finished on its own still reports Abort.
                let finish = if cancelled { Finish::Abort } else { finish };
                // The stop token counts as output: its logprob entry reaches the frontend
                // beside the end (the frontend takes it once `End` arrives).
                if let (Finish::Stop(_), Some(entry)) = (&finish, event.stop_logprob) {
                    item.sink.set_stop_logprob(entry);
                }
                self.end(event.rid, finish);
            }
        }
        for rid in round.cancelled {
            self.end(rid, Finish::Abort);
        }
        self.flush();
        Ok(())
    }

    /// Hand the events gathered since the last flush to the publisher thread.
    fn flush(&mut self) {
        self.shared.publisher.send(std::mem::take(&mut self.out));
    }

    fn end(&mut self, rid: RequestId, finish: Finish) {
        self.sent.retain(|sent| *sent != rid);
        let Some(item) = self.live.remove(&rid) else { return };
        self.shared.queue.lock().unwrap().counts[item.owner] -= 1;
        self.end_unowned(rid, item, finish);
    }

    /// End a request no owner counts (one that waited for an owner, or one [`end`](Self::end)
    /// has taken off its owner).
    fn end_unowned(&mut self, rid: RequestId, item: Admitted, finish: Finish) {
        if finish == Finish::Abort {
            self.shared.counters.aborted.fetch_add(1, Ordering::Relaxed);
        }
        self.shared.handles.lock().unwrap().remove(&rid);
        let mut usage = item.usage;
        usage.prompt_tokens = item.prompt_tokens;
        self.out.push((item.sink, Event::End { finish, usage }));
    }

    fn fail_all(&mut self, message: &str) {
        *self.shared.health.lock().unwrap() = Health::Failed(message.to_string());
        let (queued, waiting): (Vec<(Admitted, EngineRequest)>, VecDeque<Waiting>) = {
            let mut queue = self.shared.queue.lock().unwrap();
            queue.failure.get_or_insert_with(|| message.to_string());
            (queue.items.drain(..).collect(), std::mem::take(&mut queue.waiting))
        };
        for waiting in waiting {
            self.end_unowned(waiting.request.rid, waiting.item, Finish::Error(message.to_string()));
        }
        for (item, request) in queued {
            self.live.insert(request.rid, item);
        }
        let rids: Vec<RequestId> = self.live.keys().copied().collect();
        for rid in rids {
            self.end(rid, Finish::Error(message.to_string()));
        }
        self.flush();
    }
}

/// The open-file soft limit the server raises itself to (SGLang's `set_ulimit` target).
const OPEN_FILES_TARGET: u64 = 65_535;

/// The soft limit to set: `OPEN_FILES_TARGET`, or the hard limit when that is lower; `None`
/// when the soft limit already reaches it.
fn open_file_target(soft: u64, hard: u64) -> Option<u64> {
    let target = OPEN_FILES_TARGET.min(hard);
    (soft < target).then_some(target)
}

/// Raise the open-file soft limit as SGLang and vLLM do at start-up. Every client connection
/// holds a descriptor while its request waits or runs: under a login shell's usual soft limit
/// of 1024 the frontend stops accepting at about a thousand open connections, so a burst past
/// that gets neither a reply nor a 503 (the backend never fills, the rest wait in the listen
/// backlog until the clients give up).
fn raise_open_file_limit() {
    let mut limit = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit only writes the struct passed in.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return;
    }
    let (soft, hard) = (limit.rlim_cur, limit.rlim_max);
    let Some(target) = open_file_target(soft, hard) else { return };
    let raised = libc::rlimit { rlim_cur: target, rlim_max: hard };
    // SAFETY: setrlimit only reads the struct passed in.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raised) } == 0 {
        eprintln!("inferground: dsv4pro open-file limit {soft} -> {target}");
    } else {
        eprintln!(
            "inferground: dsv4pro open-file limit stays {soft} (raising it to {target} failed: {}); \
             about that many client connections can be open at once",
            std::io::Error::last_os_error()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A login shell's 1024 goes up to SGLang's 65535, or to the hard limit when that is lower;
    /// a soft limit already there (or above) is left alone; an unlimited hard limit caps nothing.
    #[test]
    fn the_open_file_limit_goes_up_to_the_target_or_the_hard_limit() {
        assert_eq!(open_file_target(1024, 1_048_576), Some(OPEN_FILES_TARGET));
        assert_eq!(open_file_target(1024, 4096), Some(4096));
        assert_eq!(open_file_target(1024, u64::MAX), Some(OPEN_FILES_TARGET));
        assert_eq!(open_file_target(OPEN_FILES_TARGET, 1_048_576), None);
        assert_eq!(open_file_target(1_048_576, 1_048_576), None);
        assert_eq!(open_file_target(4096, 4096), None);
    }
    use crate::stop::Progress;
    use inferground_backend::{event_channel, EventStream};

    fn caps() -> Capabilities {
        capabilities(1 << 20, true)
    }

    fn request(rid: u64, prompt: usize, max: u32, stops: &[u32]) -> GenRequest {
        GenRequest {
            rid: RequestId(rid),
            input_ids: vec![7; prompt],
            mm: Vec::new(),
            max_new_tokens: max,
            min_new_tokens: 0,
            stop_token_ids: stops.to_vec(),
            sampling: Sampling::default(),
            logprobs: None,
            grammar: None,
            routed_rank: None,
            cache_salt: None,
        }
    }

    /// CPU engine with the live planner's continuation rule: two tokens per
    /// round while continuing, and a cancellation or admission inside a
    /// continuation is an error, as in `pro_slot_planner.rs`.
    struct MockEngine {
        live: Vec<(EngineRequest, Progress, bool)>,
        continuing: bool,
        fail_after: Option<usize>,
        rounds: usize,
        quits: Arc<AtomicBool>,
        flushes: Arc<Mutex<Vec<inferground_backend::CacheTier>>>,
        /// Every submitted request's owner, in submission order.
        placed: Arc<Mutex<Vec<(RequestId, usize)>>>,
        /// The most live requests per owner the engine held at once.
        peak: Arc<Mutex<[usize; OWNERS]>>,
        /// Off: never grants a continuation, so admissions may arrive at any
        /// round (the placement tests submit while others run).
        continues: bool,
        /// On: the continuation granted in the round that finishes the last request
        /// outlives it, as the live engine's does when a request finishes inside its
        /// continued step (the next round, with nothing live, settles it).
        continue_past_finish: bool,
        /// Each owner's KV cache as the live engine reports it; `None`: not reported.
        caches: Option<[RankCache; OWNERS]>,
    }

    impl MockEngine {
        fn new() -> Self {
            Self { live: Vec::new(), continuing: false, fail_after: None, rounds: 0, quits: Arc::new(AtomicBool::new(false)),
                   flushes: Arc::default(), placed: Arc::default(), peak: Arc::default(), continues: true,
                   continue_past_finish: false, caches: None }
        }
    }

    impl StepEngine for MockEngine {
        fn round(&mut self, submitted: Vec<EngineRequest>, cancel: Vec<RequestId>, may_continue: bool)
            -> Result<Round, String> {
            self.rounds += 1;
            if self.fail_after.is_some_and(|n| self.rounds > n) {
                return Err("worker 3 exited".into());
            }
            if self.continuing && (!cancel.is_empty() || !submitted.is_empty()) {
                return Err("a cancellation arrived inside a verify continuation".into());
            }
            std::thread::sleep(Duration::from_millis(1));
            let mut round = Round::default();
            for rid in cancel {
                self.live.retain(|(req, _, _)| req.rid != rid);
                round.cancelled.push(rid);
            }
            for req in submitted {
                self.placed.lock().unwrap().push((req.rid, req.owner));
                let progress = Progress { max_new_tokens: req.max_new_tokens, min_new_tokens: req.min_new_tokens, generated: 0 };
                self.live.push((req, progress, true));
            }
            let mut held = [0usize; OWNERS];
            for (req, _, _) in &self.live {
                held[req.owner] += 1;
            }
            let mut peak = self.peak.lock().unwrap();
            for owner in 0..OWNERS {
                peak[owner] = peak[owner].max(held[owner]);
            }
            drop(peak);
            let width = if self.continuing { 2 } else { 1 };
            let mut finished = Vec::new();
            for (req, progress, first) in &mut self.live {
                // Token stream 100 + rid + n, with token 1 at every fifth position.
                let tokens: Vec<u32> = (0..width).map(|i| {
                    let n = progress.generated + i;
                    if n % 5 == 4 { 1 } else { 100 + req.rid.0 as u32 + n }
                }).collect();
                let committed = progress.commit(&req.stops, &tokens);
                if committed.finish.is_some() {
                    finished.push(req.rid);
                }
                let mut event = EngineEvent::new(req.rid);
                // With logprobs: one entry per committed token (the stop token's apart).
                let entry = |token: u32| TokenLogprob { token, logprob: -(token as f32) / 1000.0, top: vec![(token, -(token as f32) / 1000.0)] };
                if req.logprobs.is_some() {
                    event.logprobs = Some(committed.deliver.iter().map(|&token| entry(token)).collect());
                    if let Some(crate::stop::StopFinish::Stop(token)) = committed.finish {
                        event.stop_logprob = Some(entry(token));
                    }
                }
                event.tokens = committed.deliver.into_iter().collect();
                event.finish = committed.finish.map(crate::stop::finish);
                event.cached_tokens = std::mem::take(first).then_some(0);
                round.events.push(event);
            }
            self.live.retain(|(req, _, _)| !finished.contains(&req.rid));
            let outlives = self.continue_past_finish && self.continuing && !finished.is_empty();
            self.continuing = self.continues && may_continue && (!self.live.is_empty() || outlives);
            round.continuing = self.continuing;
            // As the live batcher with the prefix cache on: cumulative counters.
            if let Some(caches) = self.caches.as_mut() {
                for (owner, cache) in caches.iter_mut().enumerate() {
                    cache.used = 3 * held[owner] as u64;
                }
            }
            round.prefix_counters = vec![("prefix_hits", self.rounds as u64), ("prefix_tree_full_tokens", 512),
                                         ("prefix_unexported", 7), ("capacity_fallbacks", 2)];
            Ok(round)
        }

        fn quit(&mut self) -> Result<(), String> {
            self.quits.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn rank_caches(&self) -> Option<[RankCache; OWNERS]> {
            self.caches
        }

        fn flush_cache(&mut self, tier: inferground_backend::CacheTier) -> Result<(), String> {
            assert!(self.live.is_empty(), "a flush ran with requests live");
            if self.continuing {
                // The live batcher would end the graph episode under the running continuation.
                return Err("a flush ran inside a verify continuation".into());
            }
            self.flushes.lock().unwrap().push(tier);
            Ok(())
        }
    }

    fn collect(stream: &EventStream) -> (Vec<u32>, Finish, Usage) {
        let mut ids = Vec::new();
        loop {
            match stream.recv_timeout(Duration::from_secs(5)).expect("event within 5 s") {
                Event::Tokens { ids: more, .. } => ids.extend(more),
                Event::End { finish, usage } => return (ids, finish, usage),
            }
        }
    }

    /// The stop token counts as output (as SGLang and vLLM): the backend says so, leaves the
    /// token out of `Tokens` and `Usage` as the contract asks, and for a request with logprobs
    /// records its entry before `End`, so the frontend's count (the tokens plus the stop token)
    /// equals the entries. The EOS id, a request's own stop id, a stop inside a step of two
    /// tokens (a verify continuation); no entry for a length end or without logprobs.
    #[test]
    fn the_stop_tokens_logprob_reaches_the_sink_before_the_end() {
        let engine = MockEngine::new();
        let backend = Backend::start(caps(), BackendConfig::default(), engine);
        assert!(backend.counts_stop_token());
        let run = |rid: u64, max: u32, stops: &[u32], logprobs: Option<u8>| {
            let (sink, stream) = event_channel(4096);
            let mut request = request(rid, 64, max, stops);
            request.logprobs = logprobs;
            backend.submit(request, sink).unwrap();
            let (mut ids, mut entries) = (Vec::new(), Vec::new());
            loop {
                match stream.recv_timeout(Duration::from_secs(5)).expect("event within 5 s") {
                    Event::Tokens { ids: more, logprobs, .. } => {
                        ids.extend(more);
                        entries.extend(logprobs.unwrap_or_default());
                    }
                    Event::End { finish, usage } => return (ids, entries, finish, usage, stream.take_stop_logprob()),
                }
            }
        };
        let entry = |token: u32| TokenLogprob { token, logprob: -(token as f32) / 1000.0, top: vec![(token, -(token as f32) / 1000.0)] };
        // EOS (1, at the fifth position), and a stop id of the request's own (its third token).
        for (rid, stops, stop, count) in [(1, vec![1], 1, 4), (2, vec![1, 104], 104, 2)] {
            let (ids, entries, finish, usage, stop_entry) = run(rid, 16, &stops, Some(1));
            assert_eq!(finish, Finish::Stop(stop), "request {rid}");
            assert_eq!((ids.len(), usage.completion_tokens), (count, count as u32), "request {rid}: the token is not in Tokens or Usage");
            assert!(!ids.contains(&stop), "request {rid}");
            assert_eq!(stop_entry, Some(entry(stop)), "request {rid}");
            assert_eq!(entries.len() + 1, usage.completion_tokens as usize + 1, "request {rid}: entries = the counted output");
        }
        // No entry without logprobs, nor for a length end.
        assert_eq!(run(3, 16, &[1], None).4, None);
        let (_, _, finish, _, stop_entry) = run(4, 3, &[1], Some(1));
        assert_eq!((finish, stop_entry), (Finish::Length, None));
        backend.shutdown(Duration::from_secs(1));
    }

    /// A request without `max_tokens` (its limit the rest of the context) runs to that limit, past
    /// the short context: the engine grows its pages as it generates.
    #[test]
    fn the_rest_of_the_context_as_the_limit_runs_past_the_short_context() {
        let rest = |prompt: u32| 12_000 - prompt;
        let engine = MockEngine { continues: false, ..MockEngine::new() };
        let backend = Backend::start(capabilities(12_000, true), BackendConfig::default(), engine);
        let (sink, stream) = event_channel(4096);
        backend.submit(request(1, 9000, rest(9000), &[]), sink).unwrap();
        let (ids, finish, usage) = collect(&stream);
        assert_eq!((finish, usage.completion_tokens, ids.len()), (Finish::Length, 3000, 3000));
        backend.shutdown(Duration::from_secs(1));
    }

    #[test]
    fn arbitrary_lengths_are_admitted_and_limits_reject() {
        let c = capabilities(9472, true);
        for prompt in [1, 7, 129, 8191, 8193, 9470] {
            assert_eq!(validate(&c, &request(1, prompt, 1, &[])), Ok(()), "prompt {prompt}");
        }
        assert_eq!(validate(&c, &request(1, 9472, 1, &[])), Err(Reject::TooLong { max: 9472 }));
        assert_eq!(validate(&c, &request(1, 9000, 473, &[])), Err(Reject::TooLong { max: 9472 }));
        assert!(matches!(validate(&c, &request(1, 0, 1, &[])), Err(Reject::Invalid(_))));
        assert!(matches!(validate(&c, &request(1, 4, 0, &[])), Err(Reject::Invalid(_))));
        let mut bad = request(1, 4, 4, &[]);
        bad.input_ids[2] = VOCAB;
        assert!(matches!(validate(&c, &bad), Err(Reject::Invalid(_))));
        // The device sampler's ranges.
        let sampled = |edit: fn(&mut Sampling)| {
            let mut req = request(1, 4, 4, &[]);
            edit(&mut req.sampling);
            validate(&c, &req)
        };
        assert_eq!(sampled(|s| { s.temperature = 0.7; s.top_p = 1.0; s.min_p = 0.0 }), Ok(()));
        assert_eq!(sampled(|s| {
            s.presence_penalty = -2.0; s.frequency_penalty = 2.0; s.repetition_penalty = 2.0;
            s.logit_bias = vec![(0, -100.0), (VOCAB - 1, 100.0)];
        }), Ok(()));
        for edit in [
            (|s: &mut Sampling| s.temperature = -0.1) as fn(&mut Sampling), |s| s.temperature = f32::INFINITY,
            |s| s.top_p = 0.0, |s| s.top_p = 1.01, |s| s.min_p = 1.0, |s| s.min_p = -0.1,
            // P2.1d: SGLang's penalty ranges, OpenAI's logit bias range.
            |s| s.presence_penalty = 2.5, |s| s.frequency_penalty = -2.5, |s| s.repetition_penalty = 0.0,
            |s| s.repetition_penalty = 2.5, |s| s.presence_penalty = f32::NAN,
            |s| s.logit_bias = vec![(5, 100.5)], |s| s.logit_bias = vec![(VOCAB, 1.0)],
            |s| s.logit_bias = vec![(5, f32::NAN)],
        ] {
            assert!(matches!(sampled(edit), Err(Reject::Invalid(_))));
        }
        // P2.2: a grammar constraint is taken.
        struct AnyToken;
        impl inferground_backend::GrammarMatcher for AnyToken {
            fn fill_mask(&mut self, bitmap: &mut [u32]) {
                bitmap.fill(u32::MAX);
            }
            fn accept(&mut self, _: &[u32]) -> bool {
                true
            }
            fn valid_prefix(&mut self, draft: &[u32]) -> usize {
                draft.len()
            }
            fn rollback(&mut self, _: usize) {}
            fn is_terminated(&self) -> bool {
                false
            }
            fn vocab_words(&self) -> usize {
                VOCAB.div_ceil(32) as usize
            }
        }
        let mut constrained = request(1, 4, 4, &[]);
        constrained.grammar = Some(inferground_backend::GrammarHandle::new(AnyToken));
        assert_eq!(validate(&c, &constrained), Ok(()));
    }

    /// Pushes each request's tokens inside the round (as the live engine's
    /// prefill chain does) and reports them as streamed.
    struct StreamingEngine {
        streamer: Streamer,
        pushed_before_publish: Arc<Mutex<Vec<bool>>>,
    }

    impl StepEngine for StreamingEngine {
        fn round(&mut self, submitted: Vec<EngineRequest>, _: Vec<RequestId>, _: bool) -> Result<Round, String> {
            let mut round = Round::default();
            for request in submitted {
                self.pushed_before_publish.lock().unwrap().push(self.streamer.push(request.rid, &[11, 12]));
                let mut event = EngineEvent::new(request.rid);
                event.tokens.extend([11, 12]);
                event.streamed = true;
                event.finish = Some(Finish::Length);
                round.events.push(event);
            }
            Ok(round)
        }

        fn quit(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn streamed_tokens_reach_the_client_once_and_before_the_end() {
        let pushed = Arc::new(Mutex::new(Vec::new()));
        let flags = pushed.clone();
        let backend = Backend::start_with(caps(), BackendConfig::default(), move |intake| {
            Ok::<_, String>(StreamingEngine { streamer: intake.streamer(), pushed_before_publish: flags })
        }).unwrap();
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 9, 2, &[]), sink).unwrap();
        let (ids, finish, usage) = collect(&stream);
        assert_eq!((ids, finish, usage.completion_tokens), (vec![11, 12], Finish::Length, 2));
        assert_eq!(*pushed.lock().unwrap(), vec![true]);
        backend.shutdown(Duration::from_secs(1));
    }

    /// `/flush_cache` is refused while a request is live (the
    /// front end retries until its timeout) and runs on the idle driver.
    #[test]
    fn a_flush_waits_for_an_idle_driver_and_reaches_the_engine() {
        use inferground_backend::CacheTier;
        let engine = MockEngine::new();
        let flushes = Arc::clone(&engine.flushes);
        let backend = Backend::start(caps(), BackendConfig::default(), engine);
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 4, 60_000, &[]), sink).unwrap();
        let busy = backend.flush_cache(CacheTier::Device).unwrap_err();
        assert!(busy.starts_with(inferground_backend::FLUSH_BUSY_PREFIX), "{busy}");
        backend.shutdown(Duration::from_millis(50));
        collect(&stream);
        let backend = Backend::start(caps(), BackendConfig::default(), {
            let engine = MockEngine::new();
            let flushes = Arc::clone(&flushes);
            MockEngine { flushes, ..engine }
        });
        backend.flush_cache(CacheTier::Device).unwrap();
        backend.flush_cache(CacheTier::All).unwrap();
        assert_eq!(*flushes.lock().unwrap(), [CacheTier::Device, CacheTier::All]);
        backend.shutdown(Duration::from_secs(1));
    }

    /// The disk tier's directory and cap reach every worker whole (the workers
    /// share the directory, the cap bounds it); the host tier is split.
    #[test]
    fn every_worker_gets_the_shared_disk_directory_and_its_whole_cap() {
        let cache = inferground_backend::CacheSpec {
            host_bytes: 512 << 30,
            disk_dir: Some(std::path::PathBuf::from("/srv/kv")),
            disk_bytes: 256 << 30,
        };
        let got = cache_tier_switches(true, &cache);
        assert_eq!(got, vec![
            ("IG_PRO_HOST_CACHE", "1".to_string()),
            ("IG_PRO_HOST_CACHE_BYTES", (64u64 << 30).to_string()),
            ("IG_PRO_DISK_CACHE_DIR", "/srv/kv".to_string()),
            ("IG_PRO_DISK_CACHE_BYTES", (256u64 << 30).to_string()),
        ]);
        assert!(cache_tier_switches(false, &cache).is_empty(), "no prefix cache, no host or disk tier");
        let zero = inferground_backend::CacheSpec { host_bytes: 0, ..cache.clone() };
        assert!(cache_tier_switches(true, &zero).is_empty(), "no host size (the default), no host or disk tier");
        let relative = inferground_backend::CacheSpec { disk_dir: Some("kv".into()), ..cache };
        assert_eq!(cache_tier_switches(true, &relative).len(), 2, "a relative directory is not handed on");
    }

    /// The long-geometry frequency tables reach the workers with a long region only.
    #[test]
    fn the_long_frequency_tables_follow_the_long_region() {
        let kernels = std::path::Path::new("/opt/ig/inferground-kernels");
        let with = |pages: &str| vec![("IG_PRO_LONG_POOL_PAGES", pages.to_string())];
        assert_eq!(long_frequency_switch(&with("4059"), kernels),
                   Some(("IG_PRO_LONG_FREQUENCY_CACHE", "/opt/ig/inferground-kernels/dsv4pro/jit-cache/frequencies/1048576".to_string())));
        assert_eq!(long_frequency_switch(&with("0"), kernels), None);
        assert_eq!(long_frequency_switch(&[], kernels), None);
    }

    /// `cache_tiers` reports what the workers' switches build: nothing past the device tier with
    /// the defaults (each with its reason), the host share with the prefix cache on and a host
    /// size given, the disk tier only behind it; and the reserve `auto` is based on.
    #[test]
    fn cache_tiers_report_what_the_workers_build() {
        use serde_json::Value;
        let cache = inferground_backend::CacheSpec {
            host_bytes: 512 << 30, disk_dir: Some("/srv/kv".into()), disk_bytes: 256 << 30,
        };
        let table = |pairs: &[(&str, bool)]| pairs.iter().map(|(k, v)| (k.to_string(), Value::Bool(*v))).collect::<inferground_backend::ConfigTable>();
        let off = cache_tiers_in_effect(&inferground_backend::ConfigTable::new(), 9472, &cache);
        assert_eq!((off["prefix_cache"].as_bool(), off["host_bytes_per_rank"].as_u64()), (Some(false), Some(0)));
        assert_eq!((off["host_off_reason"].as_str(), off["disk_dir"].clone(), off["disk_off_reason"].as_str()),
                   (Some("prefix_cache is off"), Value::Null, Some("the disk tier needs the host tier")));
        let on = cache_tiers_in_effect(&table(&[("prefix_cache", true)]), 9472, &cache);
        assert_eq!((on["host_bytes_per_rank"].as_u64(), on["host_off_reason"].clone()), (Some(64 << 30), Value::Null));
        assert_eq!((on["disk_dir"].as_str(), on["disk_bytes"].as_u64(), on["disk_off_reason"].clone()),
                   (Some("/srv/kv"), Some(256 << 30), Value::Null));
        let no_disk = inferground_backend::CacheSpec { disk_dir: None, ..cache.clone() };
        let on = cache_tiers_in_effect(&table(&[("prefix_cache", true)]), 9472, &no_disk);
        assert_eq!(on["disk_off_reason"], "no --kv-disk-cache-dir");
        let zero = inferground_backend::CacheSpec { host_bytes: 0, ..cache };
        let on = cache_tiers_in_effect(&table(&[("prefix_cache", true)]), 9472, &zero);
        assert!(on["host_off_reason"].as_str().unwrap().starts_with("off by default; --kv-host-cache-size <size>|auto turns it on"));
        assert_eq!(on["disk_off_reason"], "the disk tier needs the host tier");
        assert_eq!(<Backend as ModelBackend>::host_memory_reserve(), Some(32 << 30));
    }

    /// The workers learn where the host tier's size came from only when they build one.
    #[test]
    fn the_host_tier_origin_reaches_the_workers_with_the_tier() {
        let origin = inferground_backend::HostTierOrigin { source: "auto".into(), available: Some(1 << 40), reserve: Some(32 << 30) };
        let cache = inferground_backend::CacheSpec { host_bytes: 512 << 30, disk_dir: None, disk_bytes: 0 };
        let tiers = cache_tier_switches(true, &cache);
        assert_eq!(host_origin_switches(&tiers, &origin), vec![
            ("IG_PRO_HOST_CACHE_SOURCE", "auto".to_string()),
            ("IG_PRO_HOST_CACHE_AVAILABLE", (1u64 << 40).to_string()),
            ("IG_PRO_HOST_CACHE_RESERVE", (32u64 << 30).to_string()),
        ]);
        assert!(host_origin_switches(&cache_tier_switches(false, &cache), &origin).is_empty(), "no host tier, no origin");
        let user = inferground_backend::HostTierOrigin { source: "user".into(), available: None, reserve: None };
        assert_eq!(host_origin_switches(&tiers, &user), vec![("IG_PRO_HOST_CACHE_SOURCE", "user".to_string())]);
    }

    /// A relative disk directory stops the launch with a message naming it; an absolute one starts.
    #[test]
    fn a_relative_disk_directory_is_refused() {
        let mut spec = launch_spec(std::path::PathBuf::from("/bin/true"));
        spec.weights.config = pro_config();
        spec.cache = inferground_backend::CacheSpec { host_bytes: 512 << 30, disk_dir: Some("kv".into()), disk_bytes: 256 << 30 };
        let refused = launch_plan(&spec).unwrap_err().to_string();
        assert!(refused.contains("--kv-disk-cache-dir must be an absolute path") && refused.contains("kv"), "{refused}");
        spec.cache.disk_dir = Some("/srv/kv".into());
        assert!(launch_plan(&spec).is_ok());
    }

    /// The launch gives the workers the long region --max-model-len needs (none at the official
    /// context), refuses a smaller one set by hand, and a long prefill interval without
    /// no_mixed_steps while a long region exists.
    #[test]
    fn the_launch_sizes_the_long_region_from_max_model_len() {
        let mut spec = launch_spec(std::path::PathBuf::from("/bin/true"));
        spec.weights.config = pro_config();
        assert_eq!(launch_plan(&spec).unwrap().sched["long_pool_pages"], serde_json::Value::from(0u64));
        spec.max_model_len = 1 << 20;
        let plan = launch_plan(&spec).unwrap();
        assert_eq!(plan.sched["long_pool_pages"], serde_json::Value::from(4059u64));
        assert_eq!(plan.sched["max_context"], 9472, "the engine geometry stays the official one");
        assert_eq!(plan.caps.max_model_len, 1 << 20);
        spec.sched.insert("long_pool_pages".into(), 100.into());
        assert!(launch_plan(&spec).unwrap_err().to_string().contains("long_pool_pages >= 4059"));
        spec.sched.insert("long_pool_pages".into(), "auto".into());
        spec.sched.insert("no_mixed_steps".into(), false.into());
        assert_eq!(launch_plan(&spec).unwrap().sched["long_prefill_interval"], 0, "left at its default, it goes off");
        spec.sched.insert("long_prefill_interval".into(), 8.into());
        assert!(launch_plan(&spec).unwrap_err().to_string().contains("long_prefill_interval > 0 needs no_mixed_steps"));
        spec.sched.insert("long_prefill_interval".into(), 0.into());
        let plan = launch_plan(&spec).unwrap();
        // no_mixed_steps = false with the whole-prompt wave keys left out: they launch off.
        assert_eq!(plan.sched["full_wave_decode_every"], serde_json::Value::from(0));
        assert_eq!(plan.sched["full_wave_decode_passes"], serde_json::Value::from(1));
    }

    /// The launch turns the long prefix cache on (by default) with the prefix cache and a long
    /// region only, with the larger long region, a host tier or not, and the cache tiers report
    /// what the launch gives.
    #[test]
    fn the_launch_keeps_the_long_prefix_cache_to_the_prefix_cache_and_a_long_region() {
        use serde_json::Value;
        let mut spec = launch_spec(std::path::PathBuf::from("/bin/true"));
        spec.weights.config = pro_config();
        let long = |spec: &LaunchSpec| {
            let plan = launch_plan(spec).unwrap();
            (plan.sched["long_prefix_cache"].clone(), plan.sched["long_pool_pages"].clone())
        };
        let tiers = |spec: &LaunchSpec| {
            let tiers = cache_tiers_in_effect(&spec.sched, spec.max_model_len, &spec.cache);
            (tiers["long_prefix_cache"].clone(), tiers["long_pool_pages"].clone())
        };
        // The defaults (the prefix cache off), at the official context and at 1M.
        assert_eq!(long(&spec), (Value::from(false), Value::from(0u64)));
        spec.max_model_len = 1 << 20;
        assert_eq!(long(&spec), (Value::from(false), Value::from(4059u64)));
        assert_eq!(tiers(&spec), long(&spec));
        // The prefix cache at the official context: no long region.
        spec.sched.insert("prefix_cache".into(), true.into());
        spec.max_model_len = 9472;
        assert_eq!(long(&spec), (Value::from(false), Value::from(0u64)));
        // The prefix cache at 1M: on, 9068 pages.
        spec.max_model_len = 1 << 20;
        assert_eq!(long(&spec), (Value::from(true), Value::from(9068u64)));
        assert_eq!(tiers(&spec), long(&spec));
        // A shorter context with a long region: on, the fewest pages.
        spec.max_model_len = 32768;
        let fewest = Value::from(ig_engine::pro_geometry::long_pool_min_pages(32768) as u64);
        assert_eq!(long(&spec), (Value::from(true), fewest));
        assert_eq!(tiers(&spec), long(&spec));
        spec.max_model_len = 1 << 20;
        // A host tier: still on, 9068 pages (the host tier takes the long prefix cache's trees).
        spec.cache.host_bytes = 512 << 30;
        assert_eq!(long(&spec), (Value::from(true), Value::from(9068u64)));
        assert_eq!(tiers(&spec), long(&spec));
        let reason = cache_tiers_in_effect(&spec.sched, spec.max_model_len, &spec.cache)["long_prefix_cache_off_reason"].clone();
        assert_eq!(reason, Value::Null);
        // `false` by hand, without a host tier: off, 4059 pages.
        spec.cache.host_bytes = 0;
        spec.sched.insert("long_prefix_cache".into(), false.into());
        assert_eq!(long(&spec), (Value::from(false), Value::from(4059u64)));
    }

    /// An engine without a prefix cache (the default `flush_cache`).
    struct Uncached(MockEngine);

    impl StepEngine for Uncached {
        fn round(&mut self, submitted: Vec<EngineRequest>, cancel: Vec<RequestId>, may_continue: bool)
            -> Result<Round, String> {
            self.0.round(submitted, cancel, may_continue)
        }

        fn quit(&mut self) -> Result<(), String> {
            self.0.quit()
        }
    }

    /// Without a prefix cache, `/flush_cache` of the device tier succeeds on an idle driver
    /// (bench_serving and testkit flush before they measure; SGLang with `--disable-radix-cache`
    /// answers the same) and the host tier is refused; the disk tier is refused before the busy
    /// check (also while a request is live), the others are busy while a request is live.
    #[test]
    fn without_a_prefix_cache_a_device_flush_succeeds_and_other_tiers_are_refused() {
        use inferground_backend::{CacheTier, FLUSH_BUSY_PREFIX};
        let backend = Backend::start(caps(), BackendConfig::default(), Uncached(MockEngine::new()));
        backend.flush_cache(CacheTier::Device).unwrap();
        backend.flush_cache(CacheTier::All).unwrap();
        let host = backend.flush_cache(CacheTier::Host).unwrap_err();
        assert!(host.contains("no host or storage cache tier"), "{host}");
        let storage = backend.flush_cache(CacheTier::Storage).unwrap_err();
        assert!(storage.contains("does not flush its disk tier"), "{storage}");
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 4, 60_000, &[]), sink).unwrap();
        let busy = backend.flush_cache(CacheTier::Device).unwrap_err();
        assert!(busy.starts_with(FLUSH_BUSY_PREFIX), "{busy}");
        let storage = backend.flush_cache(CacheTier::Storage).unwrap_err();
        assert!(!storage.starts_with(FLUSH_BUSY_PREFIX) && storage.contains("does not flush its disk tier"), "{storage}");
        backend.shutdown(Duration::from_millis(50));
        collect(&stream);
    }

    /// The prefix cache's host-tier check flushes the device tier between two passes of the
    /// same prompts. When the last request finished inside a continued step, the
    /// continuation still ran on the workers: the driver went idle and ran the flush under
    /// it, and the next step failed ("a verify continuation needs an active fused graph
    /// step"). The driver settles the continuation with one more round first.
    #[test]
    fn a_continuation_that_outlives_its_last_request_settles_before_a_flush() {
        use inferground_backend::CacheTier;
        let mut engine = MockEngine::new();
        engine.continue_past_finish = true;
        let flushes = Arc::clone(&engine.flushes);
        let backend = Backend::start(caps(), BackendConfig::default(), engine);
        for rid in 1..=3 {
            let (sink, stream) = event_channel(256);
            // Three tokens: one plain round, then a two-token continued round that finishes.
            backend.submit(request(rid, 4, 3, &[]), sink).unwrap();
            let (ids, finish, _) = collect(&stream);
            assert_eq!((ids.len(), finish), (3, Finish::Length), "request {rid}");
            backend.flush_cache(CacheTier::Device).unwrap();
        }
        assert_eq!(*flushes.lock().unwrap(), [CacheTier::Device; 3]);
        backend.shutdown(Duration::from_secs(1));
    }

    /// What the front end's `/metrics` reads per rank, as text: `load` for `kv_used_pages` and
    /// `kv_cache_usage_perc`, `cache_stats` for `prefix_cache_queries_total`,
    /// `prefix_cache_hits_total` and `cache_config_info` (with the page total).
    fn rank_lines(backend: &Backend) -> String {
        let stats = backend.cache_stats();
        backend.load().ranks.iter().enumerate().map(|(rank, load)| {
            let cache = stats.as_ref().map_or("not reported".into(), |stats| {
                let s = &stats[rank];
                format!("queries {} hits {} block_size {}", s.prefix_queried_tokens, s.prefix_hit_tokens, s.page_tokens)
            });
            format!("rank {rank}: kv {}/{} {cache}\n", load.kv_used_pages, load.kv_total_pages)
        }).collect()
    }

    /// The per-rank KV and prefix-cache figures against their golden text: from the start (a
    /// scheduler reads the page layout before the first request), with requests on two ranks, and
    /// idle again (no page in use, though the engine's last step saw some; the counters stay).
    /// With the prefix cache off the engine reports counters of 0, as vLLM.
    #[test]
    fn rank_cache_figures_match_the_golden_text() {
        let cache = |owner: usize, on: bool| RankCache {
            pages: 5240,
            used: 0,
            stats: RankCacheStats {
                page_tokens: 256,
                prefix_queried_tokens: if on { 1000 + owner as u64 } else { 0 },
                prefix_hit_tokens: if on { 256 * owner as u64 } else { 0 },
            },
        };
        let mut text = String::new();
        for on in [true, false] {
            let mut engine = MockEngine::new();
            engine.caches = Some(std::array::from_fn(|owner| cache(owner, on)));
            engine.continues = false;
            let backend = Backend::start(caps(), BackendConfig { honor_routed_rank: true, ..BackendConfig::default() }, engine);
            let deadline = Instant::now() + Duration::from_secs(5);
            let wait = |what: &str, ready: &dyn Fn() -> bool| {
                while !ready() {
                    assert!(Instant::now() < deadline, "{what}");
                    std::thread::sleep(Duration::from_millis(1));
                }
            };
            wait("the page layout at the start", &|| backend.cache_stats().is_some());
            text += &format!("prefix cache {}, before the first request\n{}", if on { "on" } else { "off" }, rank_lines(&backend));
            let mut streams = Vec::new();
            for (rid, rank) in [(1, 0), (2, 0), (3, 5)] {
                let (sink, stream) = event_channel(1 << 16);
                let mut request = request(rid, 300, 1 << 19, &[]);
                request.routed_rank = Some(rank);
                streams.push((backend.submit(request, sink).unwrap(), stream));
            }
            wait("the running requests' pages", &|| {
                let ranks = backend.load().ranks;
                ranks[0].kv_used_pages == 6 && ranks[5].kv_used_pages == 3
            });
            text += &format!("two requests on rank 0, one on rank 5\n{}", rank_lines(&backend));
            for (handle, _) in &streams {
                backend.cancel(*handle);
            }
            for (_, stream) in &streams {
                collect(stream);
            }
            wait("no request left", &|| backend.load().running() == 0);
            text += &format!("idle again\n{}", rank_lines(&backend));
            backend.shutdown(Duration::from_secs(1));
        }
        assert_eq!(text, include_str!("testdata/rank-caches-golden.txt"));
        // An engine that reports none: no total, so no usage, and no cache families.
        let backend = Backend::start(caps(), BackendConfig::default(), MockEngine::new());
        assert!(backend.cache_stats().is_none() && backend.load().ranks.iter().all(|rank| rank.kv_total_pages == 0));
        backend.shutdown(Duration::from_secs(1));
    }

    #[test]
    fn prefix_cache_and_scheduler_counters_reach_the_metrics() {
        let backend = Backend::start(caps(), BackendConfig::default(), MockEngine::new());
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 3, 3, &[]), sink).unwrap();
        collect(&stream);
        let metrics = backend.metrics();
        let value = |name: &str| metrics.samples.iter().find(|s| s.name == name).map(|s| (s.value, s.kind));
        let (hits, kind) = value("dsv4pro_prefix_hits_total").unwrap();
        assert!(hits >= 1.0 && kind == MetricKind::Counter);
        assert_eq!(value("dsv4pro_prefix_tree_full_tokens"), Some((512.0, MetricKind::Gauge)));
        assert!(!metrics.samples.iter().any(|s| s.name.contains("unexported")));
        assert!(value("dsv4pro_prefix_evictions_total").is_none(), "absent until the batcher reports it");
        assert_eq!(value("dsv4pro_capacity_fallbacks_total"), Some((2.0, MetricKind::Counter)));
        assert!(value("dsv4pro_forecast_hits_total").is_none(), "absent until the batcher reports it");
        backend.shutdown(Duration::from_secs(1));
    }

    /// The live engine as the batcher reports it: `settled_continuations` from
    /// the first round on, zero until a flush or drain settles a continuation.
    struct SettleReporting(MockEngine);

    impl StepEngine for SettleReporting {
        fn round(&mut self, submitted: Vec<EngineRequest>, cancel: Vec<RequestId>, may_continue: bool)
            -> Result<Round, String> {
            let mut round = self.0.round(submitted, cancel, may_continue)?;
            round.prefix_counters.push(("settled_continuations", 0));
            Ok(round)
        }

        fn quit(&mut self) -> Result<(), String> {
            self.0.quit()
        }
    }

    #[test]
    fn continuation_settle_passes_reach_the_metrics_as_zero() {
        let backend = Backend::start(caps(), BackendConfig::default(), SettleReporting(MockEngine::new()));
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 3, 3, &[]), sink).unwrap();
        collect(&stream);
        let metrics = backend.metrics();
        let sample = metrics.samples.iter().find(|s| s.name == "dsv4pro_continuation_settle_passes_total")
            .expect("exported, zero included");
        assert_eq!((sample.value, sample.kind), (0.0, MetricKind::Counter));
        backend.shutdown(Duration::from_secs(1));
    }

    /// The live engine with a host or disk tier: every round leaves `copies` cache copies in
    /// flight, and each settle call moves one on (all of them when `held` is off and the
    /// wait is the stopping driver's). Records each settle call's wait.
    struct Copying {
        engine: MockEngine,
        copies: usize,
        in_flight: usize,
        landed: u64,
        held: bool,
        waits: Arc<Mutex<Vec<Duration>>>,
    }

    impl Copying {
        fn new(copies: usize, held: bool) -> Self {
            Self { engine: MockEngine::new(), copies, in_flight: 0, landed: 0, held, waits: Arc::default() }
        }
    }

    impl StepEngine for Copying {
        fn round(&mut self, submitted: Vec<EngineRequest>, cancel: Vec<RequestId>, may_continue: bool)
            -> Result<Round, String> {
            self.in_flight = self.copies;
            self.engine.round(submitted, cancel, may_continue)
        }

        fn quit(&mut self) -> Result<(), String> {
            self.engine.quit()
        }

        fn settle_cache_backups(&mut self, wait: Duration) -> Result<(bool, Vec<(&'static str, u64)>), String> {
            assert!(self.engine.live.is_empty() && !self.engine.continuing, "settled with a request live");
            self.waits.lock().unwrap().push(wait);
            let moved = match (wait == STOP_SETTLE_WAIT, self.held) {
                (true, _) => self.in_flight,
                (false, true) => 0,
                (false, false) => self.in_flight.min(1),
            };
            self.in_flight -= moved;
            self.landed += moved as u64;
            Ok((self.in_flight > 0, vec![("prefix_disk_backup_pages", self.landed)]))
        }
    }

    fn quick_polls() -> BackendConfig {
        BackendConfig { idle_poll: Duration::from_millis(2), ..BackendConfig::default() }
    }

    /// The workers move host and disk copies on only when a step is prepared, so after the
    /// last request an idle driver moves them on itself, a short wait per poll, until none
    /// is left, then stops asking; before any round it never asks. The counters reach the
    /// metrics without another request.
    #[test]
    fn an_idle_driver_moves_the_cache_copies_on_until_none_is_left() {
        let engine = Copying::new(3, false);
        let waits = Arc::clone(&engine.waits);
        let backend = Backend::start(caps(), quick_polls(), engine);
        std::thread::sleep(Duration::from_millis(30));
        assert!(waits.lock().unwrap().is_empty(), "nothing ran, nothing to settle");
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 3, 3, &[]), sink).unwrap();
        collect(&stream);
        let deadline = Instant::now() + Duration::from_secs(5);
        while waits.lock().unwrap().len() < 3 {
            assert!(Instant::now() < deadline, "the idle driver did not settle the copies");
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(*waits.lock().unwrap(), [IDLE_SETTLE_WAIT; 3], "one copy per poll, then no more asks");
        let metrics = backend.metrics();
        let pages = metrics.samples.iter().find(|s| s.name == "dsv4pro_prefix_disk_backup_pages_total").map(|s| s.value);
        assert_eq!(pages, Some(3.0));
        backend.shutdown(Duration::from_secs(1));
        assert_eq!(waits.lock().unwrap().len(), 3, "nothing left in flight at the stop");
    }

    /// Copies an idle driver cannot move on (a slow disk) get the stopping driver's longer
    /// wait before the workers quit, so a restart finds the last prompts on disk.
    #[test]
    fn a_stopping_driver_gives_the_cache_copies_left_its_longer_wait() {
        let engine = Copying::new(2, true);
        let waits = Arc::clone(&engine.waits);
        let quits = Arc::clone(&engine.engine.quits);
        let backend = Backend::start(caps(), quick_polls(), engine);
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 3, 3, &[]), sink).unwrap();
        collect(&stream);
        let deadline = Instant::now() + Duration::from_secs(5);
        while waits.lock().unwrap().len() < 2 {
            assert!(Instant::now() < deadline, "the idle driver did not try");
            std::thread::sleep(Duration::from_millis(2));
        }
        backend.shutdown(Duration::from_secs(1));
        let waits = waits.lock().unwrap();
        assert_eq!(waits.last(), Some(&STOP_SETTLE_WAIT));
        assert!(waits[..waits.len() - 1].iter().all(|wait| *wait == IDLE_SETTLE_WAIT), "{waits:?}");
        assert!(quits.load(Ordering::SeqCst), "the workers quit after it");
    }

    #[test]
    fn stop_ids_and_length_finish() {
        let backend = Backend::start(caps(), BackendConfig::default(), MockEngine::new());
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 33, 64, &[1, 2]), sink).unwrap();
        let (ids, finish, usage) = collect(&stream);
        assert_eq!(ids, vec![101, 102, 103, 104]);
        assert_eq!(finish, Finish::Stop(1));
        assert_eq!((usage.prompt_tokens, usage.completion_tokens), (33, 4));
        let (sink, stream) = event_channel(256);
        backend.submit(request(2, 3, 3, &[]), sink).unwrap();
        let (ids, finish, _) = collect(&stream);
        assert_eq!(ids.len(), 3);
        assert_eq!(finish, Finish::Length);
        backend.shutdown(Duration::from_secs(1));
    }

    #[test]
    fn cancel_during_a_verify_continuation_is_deferred_not_fatal() {
        let backend = Backend::start(caps(), BackendConfig::default(), MockEngine::new());
        let (sink, stream) = event_channel(256);
        let handle = backend.submit(request(1, 16, 60_000, &[]), sink).unwrap();
        match stream.recv_timeout(Duration::from_secs(5)).unwrap() {
            Event::Tokens { .. } => {}
            other => panic!("expected tokens, got {other:?}"),
        }
        std::thread::sleep(Duration::from_millis(5));
        backend.cancel(handle);
        let (_, finish, _) = collect(&stream);
        assert_eq!(finish, Finish::Abort);
        assert_eq!(backend.health(), Health::Ready);
        assert_eq!(backend.load().running(), 0);
        let deferred = backend.metrics().samples.iter()
            .find(|s| s.name == "dsv4pro_deferred_cancellations_total").unwrap().value;
        assert!(deferred >= 1.0, "the cancel landed inside a continuation");
        backend.shutdown(Duration::from_secs(1));
    }

    #[test]
    fn a_stale_handle_does_not_cancel_a_reused_rid() {
        let backend = Backend::start(caps(), BackendConfig::default(), MockEngine::new());
        let (sink, stream) = event_channel(256);
        let first = backend.submit(request(5, 4, 2, &[]), sink).unwrap();
        collect(&stream);
        let (sink, stream) = event_channel(256);
        backend.submit(request(5, 4, 200, &[]), sink).unwrap();
        backend.cancel(first);
        let (ids, finish, _) = collect(&stream);
        assert_eq!(finish, Finish::Length);
        assert_eq!(ids.len(), 200);
        backend.shutdown(Duration::from_secs(1));
    }

    #[test]
    fn group_failure_ends_everything_with_error_and_rejects_new_work() {
        let mut engine = MockEngine::new();
        engine.fail_after = Some(3);
        let quits = engine.quits.clone();
        let backend = Backend::start(caps(), BackendConfig::default(), engine);
        let (sink, stream) = event_channel(256);
        backend.submit(request(1, 16, 60_000, &[]), sink).unwrap();
        let (_, finish, _) = collect(&stream);
        assert_eq!(finish, Finish::Error("worker 3 exited".into()));
        assert!(matches!(backend.health(), Health::Failed(_)));
        let (sink, _stream) = event_channel(256);
        assert_eq!(backend.submit(request(2, 16, 4, &[]), sink).unwrap_err(), Reject::Busy);
        backend.shutdown(Duration::from_secs(1));
        assert!(quits.load(Ordering::SeqCst));
    }

    #[test]
    fn placement_fills_free_slots_and_follows_the_router_only_into_one() {
        let cap = 2 * SLOTS_PER_OWNER;
        let mut counts = [SLOTS_PER_OWNER; OWNERS];
        counts[7] = SLOTS_PER_OWNER - 1;
        // The router saw every rank full and picked rank 6 at random.
        assert_eq!(place(&counts, Some(6), false, cap), 7);
        assert_eq!(place(&counts, Some(6), true, cap), 7);
        counts[6] = 3;
        assert_eq!(place(&counts, Some(7), false, cap), 6);
        assert_eq!(place(&counts, Some(7), true, cap), 7);
        assert_eq!(place(&counts, None, true, cap), 6);
        let full = [SLOTS_PER_OWNER + 1; OWNERS];
        assert_eq!(place(&full, Some(5), true, cap), 5);
        assert_eq!(place(&full, Some(5), false, cap), 0);
    }

    /// With no free slot anywhere the routed owner gets a request only while it is close to the
    /// least-loaded one and below its queue limit: the soak at 384 requests with the prefix cache
    /// on held the routed owners at their 64 (refusing with 503) and the others near 33.
    #[test]
    fn placement_with_every_slot_busy_follows_the_router_only_near_the_least_loaded() {
        let cap = 2 * SLOTS_PER_OWNER;
        let soak = [64, 33, 64, 33, 35, 60, 64, 33];
        for routed in [0, 2, 5, 6] {
            assert_eq!(place(&soak, Some(routed), true, cap), 1, "routed {routed}: the least-loaded owner");
        }
        assert_eq!(place(&soak, Some(4), true, cap), 4, "two past the least-loaded: affinity kept");
        let even = [40, 41, 42, 48, 40, 40, 49, 40];
        assert_eq!(place(&even, Some(3), true, cap), 3, "eight past: kept");
        assert_eq!(place(&even, Some(6), true, cap), 0, "nine past: the least-loaded owner");
        let near_cap = [cap - 4, cap - 4, cap - 4, cap, cap - 4, cap - 4, cap - 4, cap - 4];
        assert_eq!(place(&near_cap, Some(3), true, cap), 0, "a routed owner at its limit never");
    }

    /// Distinct prompts of `len` tokens (`base + i` fills prompt `i`).
    fn distinct_prompts(n: u64, len: usize, base: u32) -> Vec<GenRequest> {
        (0..n).map(|i| GenRequest { input_ids: vec![base + i as u32; len], ..request(i, len, 4, &[]) }).collect()
    }

    /// The front end's path: the cache-aware router picks the rank, the lease
    /// lives until the request ends. Returns each request's owner by rid.
    fn route_and_run(backend: &Backend, router: &inferground_cache::router::CacheAwareRouter,
                     placed: &Arc<Mutex<Vec<(RequestId, usize)>>>, requests: Vec<GenRequest>, rid_base: u64)
        -> std::collections::HashMap<u64, usize> {
        use inferground_cache::router::RouteKey;
        let healthy = [true; OWNERS];
        let mut live = Vec::new();
        for (j, mut req) in requests.into_iter().enumerate() {
            let lease = router.select_rank(RouteKey::Tokens(&req.input_ids), None, &healthy).unwrap();
            req.routed_rank = Some(lease.rank());
            req.rid = RequestId(rid_base + j as u64);
            let (sink, stream) = event_channel(256);
            backend.submit(req, sink).unwrap();
            live.push((stream, lease));
        }
        for (stream, lease) in live {
            let (_, finish, _) = collect(&stream);
            assert_eq!(finish, Finish::Length);
            drop(lease);
        }
        placed.lock().unwrap().iter().filter(|(rid, _)| rid.0 >= rid_base && rid.0 < rid_base + 1000)
            .map(|(rid, owner)| (rid.0 - rid_base, *owner)).collect()
    }

    fn test_router() -> inferground_cache::router::CacheAwareRouter {
        let cfg = inferground_cache::router::CacheAwareConfig { eviction_interval_secs: 0, ..Default::default() };
        inferground_cache::router::CacheAwareRouter::new(OWNERS as u16, cfg).with_rank_capacity(SLOTS_PER_OWNER)
    }

    /// CK-cache 11-23 (cache_equiv.device 36/64): with the prefix cache on, a
    /// repeated prompt reaches the rank that ran it the first time (whose tree
    /// holds it), whatever the arrival order; least-loaded placement does not.
    #[test]
    fn with_the_prefix_cache_a_repeated_prompt_returns_to_its_rank() {
        for honor in [true, false] {
            let engine = MockEngine { continues: false, ..MockEngine::new() };
            let placed = Arc::clone(&engine.placed);
            let cfg = BackendConfig { honor_routed_rank: honor, ..BackendConfig::default() };
            let backend = Backend::start(caps(), cfg, engine);
            let router = test_router();
            let first = route_and_run(&backend, &router, &placed, distinct_prompts(64, 600, 1000), 0);
            // The hit run sends the prompts in reverse order, as a client's
            // concurrent turns arrive in any order.
            let mut again = distinct_prompts(64, 600, 1000);
            again.reverse();
            let second = route_and_run(&backend, &router, &placed, again, 1000);
            let same = (0..64u64).filter(|&j| second[&(63 - j)] == first[&j]).count();
            if honor {
                assert_eq!(same, 64, "every repeat on its first rank");
            } else {
                assert!(same < 58, "least-loaded placement keeps {same}/64 (the defect this guards)");
            }
            backend.shutdown(Duration::from_secs(1));
        }
    }

    /// A routed rank that is full: the backend places the excess on the
    /// least-loaded ranks, admits every request, finishes every one in full,
    /// and the affinity comes back once the rank has room.
    #[test]
    fn a_full_routed_rank_falls_back_without_errors_or_starvation() {
        let engine = MockEngine { continues: false, ..MockEngine::new() };
        let placed = Arc::clone(&engine.placed);
        let cfg = BackendConfig { honor_routed_rank: true, ..BackendConfig::default() };
        let backend = Backend::start(caps(), cfg, engine);
        let total = 3 * SLOTS_PER_OWNER as u64;
        let mut streams = Vec::new();
        for rid in 0..total {
            let mut req = request(rid, 600, 400, &[]);
            req.routed_rank = Some(3);
            let (sink, stream) = event_channel(1024);
            backend.submit(req, sink).expect("a full routed rank never refuses while others have room");
            streams.push(stream);
        }
        for stream in &streams {
            let (ids, finish, usage) = collect(stream);
            assert_eq!((finish, usage.completion_tokens, ids.len()), (Finish::Length, 400, 400));
        }
        let owners: Vec<usize> = placed.lock().unwrap().iter().map(|(_, owner)| *owner).collect();
        assert_eq!(owners.len(), total as usize);
        let on_three = owners.iter().filter(|&&owner| owner == 3).count();
        assert_eq!(on_three, SLOTS_PER_OWNER, "the routed rank fills its slots, no more");
        let mut per_owner = [0usize; OWNERS];
        for &owner in &owners {
            per_owner[owner] += 1;
        }
        let others: Vec<usize> = (0..OWNERS).filter(|&o| o != 3).map(|o| per_owner[o]).collect();
        assert!(others.iter().max().unwrap() - others.iter().min().unwrap() <= 1, "fallback balances: {per_owner:?}");
        // Room again: the next routed request goes to its rank.
        let mut req = request(total, 600, 4, &[]);
        req.routed_rank = Some(3);
        let (sink, stream) = event_channel(256);
        backend.submit(req, sink).unwrap();
        assert_eq!(collect(&stream).1, Finish::Length);
        assert_eq!(placed.lock().unwrap().last().unwrap().1, 3);
        backend.shutdown(Duration::from_secs(1));
    }

    /// Full owners: later requests wait for an owner instead of being refused; only past the
    /// running slots plus `--max-queued-requests` is a request `Busy`. Shutdown ends the owned
    /// and the waiting requests alike.
    #[test]
    fn past_the_queue_limit_is_busy_and_shutdown_ends_owned_and_waiting_requests() {
        let cfg = BackendConfig { engine_per_owner: 1, max_queued: 8, ..BackendConfig::default() };
        let limit = OWNERS * SLOTS_PER_OWNER + 8;
        // No continuations: the driver may run rounds between these submissions, and
        // admissions then reach the engine at any round.
        let engine = MockEngine { continues: false, ..MockEngine::new() };
        let placed = Arc::clone(&engine.placed);
        let backend = Backend::start(caps(), cfg, engine);
        // The reported in-flight bound is the one admission enforces.
        assert_eq!(backend.max_in_flight_requests(), Some(limit as u32));
        let mut streams = Vec::new();
        for rid in 0..limit as u64 {
            let (sink, stream) = event_channel(256);
            let mut req = request(rid, 4, 60_000, &[]);
            req.routed_rank = Some((rid % OWNERS as u64) as u16);
            backend.submit(req, sink).unwrap_or_else(|reject| panic!("request {rid} of {limit}: {reject:?}"));
            streams.push(stream);
        }
        let (sink, _stream) = event_channel(256);
        let mut extra = request(999, 4, 4, &[]);
        extra.routed_rank = Some(0);
        assert_eq!(backend.submit(extra, sink).unwrap_err(), Reject::Busy);
        let deadline = Instant::now() + Duration::from_secs(5);
        while placed.lock().unwrap().len() < OWNERS {
            assert!(Instant::now() < deadline, "the engine took one request per owner");
            std::thread::sleep(Duration::from_millis(1));
        }
        let load = backend.load();
        assert_eq!((load.running() + load.queued()) as usize, limit);
        assert_eq!(load.queued() as usize, limit - OWNERS, "one owned request per owner, the rest wait");
        // Nobody reads the streams while the driver runs: the sinks coalesce
        // and shutdown still ends every request.
        backend.shutdown(Duration::from_millis(50));
        for stream in &streams {
            let (_, finish, _) = collect(stream);
            assert!(matches!(finish, Finish::Error(_)));
        }
    }

    #[test]
    fn the_default_in_flight_bound_is_the_running_slots_plus_the_default_queue() {
        let backend = Backend::start(caps(), BackendConfig::default(), MockEngine::new());
        assert_eq!(backend.max_in_flight_requests(), Some(256 + 512));
        assert_eq!(backend.capabilities().dp_ranks as u32 * backend.capabilities().max_running_per_rank, 256);
        backend.shutdown(Duration::from_millis(50));
        let cfg = BackendConfig { max_queued: 100, ..BackendConfig::default() };
        let backend = Backend::start(caps(), cfg, MockEngine::new());
        assert_eq!(backend.max_in_flight_requests(), Some(356));
        backend.shutdown(Duration::from_millis(50));
    }

    /// The soak's 503s: more than 512 requests live at once. The engine still never holds more
    /// than its 64 per owner; the rest wait here, get owners in arrival order as requests end,
    /// and every one runs to its end.
    #[test]
    fn past_the_engines_limit_requests_wait_in_arrival_order_and_all_complete() {
        let engine = MockEngine { continues: false, ..MockEngine::new() };
        let placed = Arc::clone(&engine.placed);
        let peak = Arc::clone(&engine.peak);
        let backend = Backend::start(caps(), BackendConfig::default(), engine);
        let total = 700u64;
        let mut streams = Vec::new();
        let mut waited = 0;
        for rid in 0..total {
            let (sink, stream) = event_channel(256);
            let mut req = request(rid, 8, 40, &[]);
            req.routed_rank = Some((rid % 3) as u16);
            backend.submit(req, sink).unwrap_or_else(|reject| panic!("request {rid}: {reject:?}"));
            waited = waited.max(backend.load().queued());
            streams.push(stream);
        }
        assert!(waited > 0, "some requests waited for an owner");
        for stream in &streams {
            let (ids, finish, usage) = collect(stream);
            assert_eq!(finish, Finish::Length);
            assert_eq!((ids.len(), usage.completion_tokens), (40, 40));
        }
        let order: Vec<u64> = placed.lock().unwrap().iter().map(|(rid, _)| rid.0).collect();
        assert_eq!(order, (0..total).collect::<Vec<_>>(), "the engine got every request once, in arrival order");
        let peak = *peak.lock().unwrap();
        assert!(peak.iter().all(|&n| n <= 2 * SLOTS_PER_OWNER), "engine-side peak per owner {peak:?}");
        let load = backend.load();
        assert_eq!((load.running(), load.queued()), (0, 0));
        backend.shutdown(Duration::from_secs(1));
    }

    /// A client that goes away while its request waits for an owner: the request ends with
    /// `Abort` at the driver's next round and its place is free at once. One that goes away
    /// while it runs frees its owner, and the oldest waiting request takes it.
    #[test]
    fn a_disconnected_request_frees_its_place_while_it_waits_and_while_it_runs() {
        let engine = MockEngine { continues: false, ..MockEngine::new() };
        let placed = Arc::clone(&engine.placed);
        let cfg = BackendConfig { engine_per_owner: 1, max_queued: 2, ..BackendConfig::default() };
        let backend = Backend::start(caps(), cfg, engine);
        let mut running = Vec::new();
        for rid in 0..OWNERS as u64 {
            let (sink, stream) = event_channel(256);
            running.push((backend.submit(request(rid, 4, 60_000, &[]), sink).unwrap(), stream));
        }
        // Wait until the engine runs all eight.
        let deadline = Instant::now() + Duration::from_secs(5);
        while placed.lock().unwrap().len() < OWNERS {
            assert!(Instant::now() < deadline, "the engine took the first eight");
            std::thread::sleep(Duration::from_millis(1));
        }
        let (sink, gone) = event_channel(256);
        let gone_handle = backend.submit(request(100, 4, 4, &[]), sink).unwrap();
        let (sink, next) = event_channel(256);
        backend.submit(request(101, 4, 4, &[]), sink).unwrap();
        assert_eq!(backend.load().queued(), 2);
        let aborted = |backend: &Backend| backend.metrics().samples.iter()
            .find(|s| s.name == "dsv4pro_aborted_requests_total").unwrap().value;
        let before = aborted(&backend);
        let started = Instant::now();
        backend.cancel(gone_handle);
        let (ids, finish, _) = collect(&gone);
        assert_eq!((ids.len(), finish), (0, Finish::Abort));
        assert!(started.elapsed() < Duration::from_secs(1), "ended at the next round: {:?}", started.elapsed());
        assert_eq!(aborted(&backend), before + 1.0);
        assert_eq!(backend.load().queued(), 1, "its place is free");
        assert!(!placed.lock().unwrap().iter().any(|(rid, _)| rid.0 == 100), "the engine never saw it");
        // A running request goes away: its owner takes the oldest waiting request.
        let (handle, stream) = running.remove(3);
        backend.cancel(handle);
        assert_eq!(collect(&stream).1, Finish::Abort);
        let (ids, finish, _) = collect(&next);
        assert_eq!((ids.len(), finish), (4, Finish::Length));
        let owner = placed.lock().unwrap().iter().find(|(rid, _)| rid.0 == 101).map(|(_, owner)| *owner);
        assert_eq!(owner, Some(3), "the freed owner");
        assert_eq!(backend.health(), Health::Ready);
        backend.shutdown(Duration::from_millis(50));
    }

    fn pro_config() -> serde_json::Value {
        let mut ratios = vec![128, 128];
        ratios.extend((2..61).map(|layer| if layer % 2 == 0 { 4 } else { 128 }));
        ratios.push(0);
        serde_json::json!({"architectures": ["DeepseekV4ForCausalLM"], "num_hidden_layers": 61,
                           "vocab_size": 129280, "compress_ratios": ratios})
    }

    #[test]
    fn the_launch_uses_whole_spans_with_the_prefix_cache_off_and_d5a_with_it_on() {
        let mut spec = launch_spec(std::path::PathBuf::from("/bin/true"));
        spec.weights.config = pro_config();
        let plan = launch_plan(&spec).unwrap();
        assert_eq!((plan.sched["variable_whole_spans"].clone(), plan.sched["variable_unpadded_tails"].clone()),
                   (true.into(), false.into()));
        spec.sched.insert("prefix_cache".into(), true.into());
        let plan = launch_plan(&spec).unwrap();
        assert_eq!((plan.sched["variable_whole_spans"].clone(), plan.sched["variable_unpadded_tails"].clone()),
                   (false.into(), true.into()));
        assert_eq!(plan.sched["late_binding"], serde_json::Value::Bool(false), "the prefix cache turns late binding off");
        // Q2.6 16.80: the 2048-row switch on gives 2048 rows of whole spans with the cache off,
        // and leaves D5a's cuts and 1024 rows with it on.
        spec.sched.insert("variable_rows_2048_without_prefix_cache".into(), true.into());
        let plan = launch_plan(&spec).unwrap();
        assert_eq!((plan.sched["variable_prefill_rows"].clone(), plan.sched["variable_whole_spans"].clone()),
                   (1024.into(), false.into()));
        spec.sched.insert("prefix_cache".into(), false.into());
        spec.sched.insert("late_binding".into(), true.into());
        let plan = launch_plan(&spec).unwrap();
        assert_eq!((plan.sched["variable_prefill_rows"].clone(), plan.sched["variable_whole_spans"].clone(),
                    plan.sched["variable_unpadded_tails"].clone(), plan.sched["variable_span_buckets"].clone()),
                   (2048.into(), true.into(), false.into(), false.into()));
    }

    #[test]
    fn disabling_speculative_decoding_turns_off_nextn_everywhere() {
        use inferground_cache::{KeyKind, ModelCacheSpec};
        let mut spec = launch_spec(std::path::PathBuf::from("/bin/true"));
        spec.weights.config = pro_config();
        let on = launch_plan(&spec).unwrap();
        assert!(on.nextn && on.caps.spec_decode.is_some());
        assert_eq!(on.cache.key_kind(), KeyKind::Bigram);
        assert!(on.cache.pools().iter().any(|p| p.label == "nextn_swa"));
        assert_eq!(on.sched["nextn_mtp"], true);
        spec.sched.insert(inferground_backend::SPECULATIVE_DECODING_KEY.into(), false.into());
        let off = launch_plan(&spec).unwrap();
        assert!(!off.nextn && off.caps.spec_decode.is_none());
        assert_eq!(off.cache.key_kind(), KeyKind::Token);
        assert!(!off.cache.pools().iter().any(|p| p.label == "nextn_swa"));
        assert_eq!((off.sched["nextn_mtp"].clone(), off.sched["verify_graph"].clone()), (false.into(), false.into()));
        assert_eq!(off.sched["max_context"], 9472);
        // The verify continuation and the drafts go with NextN (the planner refuses them
        // without MTP), on by default with it; the serving process and the workers get none
        // of their switches, and the resolved table still validates.
        for key in NEXTN_ONLY_KEYS {
            assert_eq!(on.sched[*key], true, "{key} on by default");
            assert_eq!(off.sched[*key], false, "{key} off without NextN");
        }
        let env = crate::official::serve_env(&off.sched, None).unwrap();
        let nextn_only = ["R2_PRO_VERIFY_CONTINUE", "IG_PRO_EPISODE_FREE_DECODE", "IG_PRO_SAMPLED_DRAFTS",
                          "IG_PRO_PENALTY_DRAFTS", "IG_PRO_NEXTN", "IG_PRO_VERIFY", "R2_PRO_EPISODE_RETIRE",
                          "R2_PRO_COMMIT_RECEIPT_ONLY"];
        assert!(env.iter().all(|(name, _)| !nextn_only.iter().any(|prefix| name.starts_with(prefix))),
                "{:?}", env.iter().map(|(name, _)| *name).collect::<Vec<_>>());
        assert_eq!(crate::official::validate(&off.sched), Ok(()));
        // A user's table cannot keep them on without NextN either.
        spec.sched.insert("verify_continue_grammar".into(), true.into());
        assert_eq!(launch_plan(&spec).unwrap().sched["verify_continue_grammar"], false);
    }

    /// Every scheduler key turned over by itself, with the prefix cache off and on, in the merged
    /// table the front end hands over: either `validate` (so `--print-config` too) refuses it by the
    /// keys' names, or the planner starts with the switches it gives. The planner reads its switches
    /// from the process, so each case runs [`planner_of_one_table`] in a process of its own.
    #[test]
    fn each_key_alone_is_refused_by_name_or_starts_the_planner() {
        let defaults = profile::sched_defaults();
        let counts = [("full_wave_decode_every", 0), ("full_wave_decode_passes", 1), ("defer_cap_passes", 5),
                      ("variable_prefill_rows", 128), ("long_prefill_interval", 0), ("long_block_wait", 2),
                      ("idle_delay_ms", 0)];
        let flips = defaults.iter().filter_map(|(key, value)| match value.as_bool() {
            Some(on) => Some((key.clone(), serde_json::Value::from(!on))),
            None => counts.iter().find(|(k, _)| k == key).map(|&(_, n)| (key.clone(), n.into())),
        });
        let (mut started, mut refused) = (0, Vec::new());
        for (key, value) in flips {
            for cached in [false, true] {
                let mut sched = defaults.clone();
                sched.insert("prefix_cache".into(), cached.into());
                sched.insert(key.clone(), value.clone());
                if let Err(error) = crate::official::validate(&sched) {
                    assert!(error.starts_with("scheduler key ") && error.contains(&key), "{key} = {value}: {error}");
                    refused.push(key.clone());
                    continue;
                }
                let mut spec = launch_spec("/bin/true".into());
                spec.weights.config = pro_config();
                spec.sched = sched;
                spec.max_model_len = 1_048_576;
                let plan = launch_plan(&spec).unwrap_or_else(|e| panic!("{key} = {value}, prefix_cache = {cached}: {e}"));
                let env = crate::official::serve_env(&plan.sched, None).unwrap();
                let child = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "backend::tests::planner_of_one_table", "--ignored", "--nocapture"])
                    .env_clear().envs(env).env("PLANNER_OF_ONE_TABLE_MTP", u8::from(plan.nextn).to_string())
                    .output().unwrap();
                assert!(child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
                        "{key} = {value}, prefix_cache = {cached}: the planner refuses what validate accepts: {}",
                        String::from_utf8_lossy(&child.stderr));
                started += 1;
            }
        }
        refused.dedup();
        println!("{started} tables start the planner; refused by name: {refused:?}");
        assert!(started > 60, "{started}");
        for key in ["sampled_drafts", "penalty_drafts", "no_mixed_steps", "full_wave_decode_every", "prefix_cache"] {
            assert!(!refused.iter().any(|k| k == key), "{key} starts by itself");
        }
    }

    #[test]
    #[ignore = "a child of each_key_alone_is_refused_by_name_or_starts_the_planner"]
    fn planner_of_one_table() {
        let mtp = std::env::var("PLANNER_OF_ONE_TABLE_MTP").expect("run by its parent test") == "1";
        ig_engine::pro_host::serve::slot_planner::SlotPlanner::new(1, 9472, 8192, true, mtp).map(|_| ()).unwrap();
    }

    fn launch_spec(exe: std::path::PathBuf) -> LaunchSpec {
        LaunchSpec {
            weights: WeightsInfo {
                path: "/nonexistent".into(), config: serde_json::json!({}), generation_config: None,
                manifest_sha256: "0".repeat(64), files: 0,
            },
            profile: ModelProfile {
                served_name: "x".into(), tokenizer: Default::default(), eos_token_ids: vec![1],
                default_sampling: Default::default(), tool_parser: None, reasoning_parser: None, vision: None,
                max_model_len: 9472, sched_defaults: Default::default(), default_max_queued_requests: 1,
                default_kv_host_cache_bytes: 0,
            },
            artifacts_dir: "/nonexistent".into(),
            sched: Default::default(),
            max_model_len: 9472,
            max_queued_requests: 1,
            cache: Default::default(),
            worker_exe: exe,
        }
    }

    #[test]
    fn spawn_group_starts_eight_workers_with_the_worker_subcommand() {
        let exe = std::path::PathBuf::from("/bin/true");
        if !exe.exists() {
            return;
        }
        let mut spec = launch_spec(exe);
        spec.weights.config = pro_config();
        let children = spawn_group(&spec, "{}", |_| Vec::new(), None).unwrap();
        assert_eq!(children.len(), OWNERS);
        for mut child in children {
            assert!(child.wait().unwrap().success());
        }
        // Without a launch template the live engine lays out the relocated launch
        // spec; there are no kernels next to /bin/true, so that stops it.
        if std::env::var_os(crate::launch::TEMPLATE_ENV).is_none() {
            let error = format!("{:#}", Backend::launch(spec).err().unwrap());
            assert!(error.contains("inferground-kernels"), "{error}");
            // It stopped before its workers, so its run directory is gone again (this is
            // the only test here that launches).
            let prefix = crate::launch::run_dir_prefix();
            let left: Vec<_> = std::fs::read_dir(crate::launch::run_dir_base()).unwrap().flatten()
                .map(|entry| entry.file_name()).filter(|name| name.to_string_lossy().starts_with(&prefix)).collect();
            assert!(left.is_empty(), "run directories left behind: {left:?}");
        }
    }
}
