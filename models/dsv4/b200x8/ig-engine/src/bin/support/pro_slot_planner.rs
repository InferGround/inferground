//! The `--plan-slots` scheduler core: the planner process of `ig-pro-runtime`
//! and the in-process planner of `ig-pro-serve` (R2 D-3e) answer the same
//! commands with the same JSON, so either side of the NDJSON pipe can own it.
use ig_engine::pro_overlap::DecodeFuture;
use ig_engine::pro_schedule::{
    Cancellation, Config, DEFAULT_DEFER_CAP_PASSES, DP_OWNERS, Finish, MAX_PLANNER_SLOTS_PER_OWNER, ProScheduler,
    RankCompletion, RequestEvent, RequestId, SpanSampling, StepId, TokenLogprob, prefill_delayer::{PassOutcome, ProPrefillDelayer},
};
use ig_engine::pro_starvation_lane::{DEFAULT_SHARE, StarvationLane};
use serde::Deserialize;
use serde_json::{Value, json};

/// Prompt rows of the full-prefill planner (the 8K official recipe).
pub const FULL_PREFILL_ROWS: usize = 8192;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Submission {
    owner: usize,
    #[serde(deserialize_with = "ig_engine::pro_token_wire::tokens")]
    input_ids: Vec<i32>,
    max_tokens: usize,
    eos: Option<i32>,
    /// More stop ids, and the output length before which every
    /// stop id is an ordinary token (both absent in older recordings).
    #[serde(default)]
    stop_ids: Vec<i32>,
    #[serde(default)]
    min_new_tokens: usize,
    /// P2.1: device sampling (absent: the argmax).
    #[serde(default)]
    sampling: Option<SpanSampling>,
    /// Form B: the request's prefix-cache namespace; only the workers' trees
    /// read it.
    #[serde(default)]
    #[allow(dead_code)]
    cache_salt: Option<String>,
    /// Prefix cache: the owner matches this request when the pass that admits it comes
    /// (`plan` answers with `match`), not on arrival ([`ProScheduler::defer_to_match`]).
    #[serde(default)]
    match_prefix: bool,
}

/// One owner's prefix-cache match for a request `plan` returned under `match`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedPrefix {
    owner: usize,
    request: RequestId,
    cached: usize,
}

/// Submit `requests` one by one. A request the scheduler refuses on its own gets `null` in
/// `submitted` and an entry in `rejected` (its index, and `kind`: "invalid" for `InvalidRequest`, a
/// request this engine never admits; "queue_full" for `QueueFull`, one to submit again later); the
/// others are submitted as before. Any other error fails the command.
fn submit_each(scheduler: &mut ProScheduler, requests: Vec<Submission>) -> Result<(Vec<Option<RequestId>>, Vec<Value>), String> {
    use ig_engine::pro_schedule::ScheduleError;
    let mut submitted = Vec::with_capacity(requests.len());
    let mut rejected = Vec::new();
    for (index, request) in requests.into_iter().enumerate() {
        match request.submit(scheduler) {
            Ok(id) => submitted.push(Some(id)),
            Err(error @ (ScheduleError::InvalidRequest | ScheduleError::QueueFull)) => {
                let kind = if error == ScheduleError::QueueFull { "queue_full" } else { "invalid" };
                submitted.push(None);
                rejected.push(json!({"index": index, "kind": kind, "error": error.to_string()}));
            }
            Err(error) => return Err(error.to_string()),
        }
    }
    Ok((submitted, rejected))
}

impl Submission {
    fn submit(self, scheduler: &mut ProScheduler) -> Result<RequestId, ig_engine::pro_schedule::ScheduleError> {
        let stops: Vec<i32> = self.eos.into_iter().chain(self.stop_ids).collect();
        let (owner, match_prefix) = (self.owner, self.match_prefix);
        let id = scheduler.submit_sampled(owner, self.input_ids, self.max_tokens, &stops, self.min_new_tokens, self.sampling)?;
        if match_prefix {
            scheduler.defer_to_match(owner, id)?;
        }
        Ok(id)
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    /// Prefix cache: submit without planning, so the owners can
    /// match the new requests' prefixes before the next `Plan`.
    Submit {
        requests: Vec<Submission>,
    },
    /// Form B: start a submitted, still waiting request at its owner's hit.
    SetCachedPrefix {
        owner: usize,
        request: RequestId,
        cached: usize,
    },
    Plan {
        requests: Vec<Submission>,
        cancel: Vec<RequestId>,
        /// R2 D-5 O-5b: the workers already run this step as the verify
        /// continuation of the last one; admit nothing.
        #[serde(default)]
        continuation: bool,
    },
    /// Prefix cache: plan the pass the last `Plan` stopped with `match`, once
    /// `SetCachedPrefixes` gave every request in it its match.
    PlanResume,
    /// Shortest prefill first: what the owners' trees hold of the waiting requests a `Plan`
    /// returned under `look_up`; answers the requests to match (`match`), in the new order.
    SetWaitingPrefixes {
        prefixes: Vec<CachedPrefix>,
    },
    /// Prefix cache: the owners' matches for the requests a `Plan` returned under `match`.
    SetCachedPrefixes {
        prefixes: Vec<CachedPrefix>,
    },
    /// The long prefix cache: `owners` found their long region short (`step`: the dispatched
    /// step one of them refused, discarded everywhere); retract one request on each. The same
    /// for `short_owners`, whose short region ran short (a request retracted, never ended).
    RetractForLongRoom {
        step: Option<StepId>,
        owners: Vec<usize>,
        #[serde(default)]
        short_owners: Vec<usize>,
    },
    /// R2 D-5 O-5b: may the workers continue the dispatched verify `step`?
    VerifyContinuation {
        step: StepId,
    },
    /// Why `step` may not continue.
    ContinuationBlockers {
        step: StepId,
    },
    Complete {
        step: StepId,
        completions: Box<[RankCompletion; DP_OWNERS]>,
    },
    DecodeFuture {
        step: StepId,
    },
    CompleteWithDecodeFuture {
        future: DecodeFuture,
        completions: Box<[RankCompletion; DP_OWNERS]>,
    },
    /// R2 E-19: submit `requests`, then plan the pass after the dispatched
    /// full-prefill `step` before `step` completes (`plan` null: not yet).
    PrefillFuture {
        step: StepId,
        requests: Vec<Submission>,
    },
    /// R2 E-19: complete `step`; its prefill future becomes the pending step.
    CompleteWithPrefillFuture {
        step: StepId,
        completions: Box<[RankCompletion; DP_OWNERS]>,
    },
    Quit,
}

fn event(event: RequestEvent) -> Value {
    let finish = match event.finish {
        None => None,
        Some(Finish::Length) => Some("length"),
        Some(Finish::Stop) => Some("stop"),
        Some(Finish::Cancelled) => Some("cancelled"),
    };
    let mut value = json!({"request": event.request, "slot": event.slot, "token": event.token, "finish": finish});
    if event.release {
        value["release"] = json!(true);
    }
    value
}

/// The events of a completed step, each committed token with its logprob when
/// the request asked for logprobs (P2.1; the planner checked that every such
/// completion carries one per committed token, in commit order).
fn events_with_logprobs(events: Vec<RequestEvent>, completions: &[RankCompletion; DP_OWNERS]) -> Result<Vec<Value>, String> {
    let mut logprobs: std::collections::BTreeMap<(u64, u64), std::collections::VecDeque<&TokenLogprob>> =
        std::collections::BTreeMap::new();
    for done in completions.iter().flat_map(|rank| &rank.sequences).filter(|done| !done.logprobs.is_empty()) {
        logprobs.insert((done.request.epoch, done.request.ordinal), done.logprobs.iter().collect());
    }
    events.into_iter().map(|row| {
        let token = row.token;
        let mut value = event(row);
        if let (Some(token), Some(queue)) = (token, logprobs.get_mut(&(row.request.epoch, row.request.ordinal))) {
            let logprob = queue.pop_front().filter(|logprob| logprob.token == token)
                .ok_or("Pro planner event and completion logprobs differ")?;
            value["logprob"] = json!(logprob);
        }
        Ok(value)
    }).collect()
}

fn schedule<T>(result: Result<T, ig_engine::pro_schedule::ScheduleError>) -> Result<T, String> {
    result.map_err(|error| error.to_string())
}

/// Requests with their owners, as the batcher reads `match` and `look_up`.
fn owner_requests(requests: Vec<(usize, RequestId)>) -> Value {
    requests.into_iter().map(|(owner, request)| json!({"owner": owner, "request": request})).collect()
}

pub struct SlotPlanner {
    scheduler: ProScheduler,
    delayer: ProPrefillDelayer,
    /// Continuations while the delayer
    /// holds new prefill back.
    continue_held: bool,
    /// The clock of the starvation lane's waits.
    started: std::time::Instant,
}

/// Step traces: the requests the planned pass admitted and, when it prefilled, its prompt rows
/// by owner, into the reply.
fn trace_pass(scheduler: &mut ProScheduler, reply: &mut Value) {
    let admitted = scheduler.take_admissions();
    if !admitted.is_empty() {
        reply["admitted"] = json!(admitted);
    }
    if let Some(rows) = scheduler.take_prefill_rows() {
        reply["prefill"] = json!(rows);
    }
}

impl SlotPlanner {
    /// `mtp`: verify NextN drafts (the workers run with IG_PRO_NEXTN_MTP=1 too).
    pub fn new(epoch: u64, max_context: usize, prefill_rows: usize, variable: bool, mtp: bool) -> Result<Self, String> {
        let waiting = MAX_PLANNER_SLOTS_PER_OWNER * 2;
        let mut scheduler = if prefill_rows == FULL_PREFILL_ROWS {
            if max_context != 9472 {
                return Err("Full prefill planner requires context 9472".into());
            }
            schedule(ProScheduler::new_full_prefill_8192(epoch, waiting))?
        } else {
            let mut packed = schedule(ProScheduler::new(
                Config {
                    slots_per_owner: MAX_PLANNER_SLOTS_PER_OWNER,
                    max_waiting_per_owner: waiting,
                    max_context,
                    prefill_tokens_per_owner: prefill_rows,
                },
                epoch,
            ))?;
            schedule(packed.enable_packed_prefill_chunks())?;
            packed
        };
        if variable {
            schedule(scheduler.enable_variable_full_prefill())?;
            // The workers accept the padded tails under the same switch.
            if ig_engine::pro_host::settings::on("IG_PRO_VARIABLE_TAIL_PADDING") {
                schedule(scheduler.enable_variable_tail_padding())?;
            }
            // The workers allocate the same variable rows.
            match ig_engine::pro_host::settings::var("IG_PRO_VARIABLE_PREFILL_ROWS").as_deref() {
                None | Some("128") => {}
                Some("1024") => schedule(scheduler.enable_variable_prefill_rows(1024))?,
                Some("2048") => {
                    // The varlen block of whole spans only: no 256 / 512 buckets, no unpadded tails.
                    let settings = ig_engine::pro_host::settings::on;
                    for (needed, value) in [("IG_PRO_VARLEN_PREFILL", true), ("IG_PRO_VARIABLE_WHOLE_SPANS", true),
                                            ("IG_PRO_VARIABLE_SPAN_BUCKETS", false), ("IG_PRO_VARIABLE_UNPADDED_TAILS", false)] {
                        if settings(needed) != value {
                            return Err(format!("IG_PRO_VARIABLE_PREFILL_ROWS=2048 needs {needed}={}", u8::from(value)));
                        }
                    }
                    schedule(scheduler.enable_variable_prefill_rows(2048))?
                }
                Some(other) => return Err(format!("IG_PRO_VARIABLE_PREFILL_ROWS={other}: expected 128, 1024 or 2048")),
            }
            // 256 / 512-row variable chunks,
            // which the workers run through the V8 packed aggregate only.
            if ig_engine::pro_host::settings::on("IG_PRO_VARIABLE_SPAN_BUCKETS") {
                if !ig_engine::pro_host::settings::on("IG_PRO_VARIABLE_PACKED_PREPARE") {
                    return Err("IG_PRO_VARIABLE_SPAN_BUCKETS needs IG_PRO_VARIABLE_PACKED_PREPARE (variable_packed_prepare)".into());
                }
                schedule(scheduler.enable_variable_span_buckets())?;
            }
            // Whole variable spans (any unpadded width): only the workers' varlen block
            // takes them, so the switch needs varlen prefill.
            if ig_engine::pro_host::settings::on("IG_PRO_VARIABLE_WHOLE_SPANS") {
                if !ig_engine::pro_host::settings::on("IG_PRO_VARLEN_PREFILL") {
                    return Err("IG_PRO_VARIABLE_WHOLE_SPANS needs IG_PRO_VARLEN_PREFILL (varlen_prefill)".into());
                }
                schedule(scheduler.enable_variable_whole_spans())?;
            }
            // D5a, unpadded tails: the padded tails' cuts without their padding rows; a span
            // of any width again, so varlen prefill too, and the tail padding for the cuts.
            if ig_engine::pro_host::settings::on("IG_PRO_VARIABLE_UNPADDED_TAILS") {
                if !ig_engine::pro_host::settings::on("IG_PRO_VARLEN_PREFILL") {
                    return Err("IG_PRO_VARIABLE_UNPADDED_TAILS needs IG_PRO_VARLEN_PREFILL (varlen_prefill)".into());
                }
                if !ig_engine::pro_host::settings::on("IG_PRO_VARIABLE_TAIL_PADDING") {
                    return Err("IG_PRO_VARIABLE_UNPADDED_TAILS needs IG_PRO_VARIABLE_TAIL_PADDING (variable_tail_padding)".into());
                }
                schedule(scheduler.enable_variable_unpadded_tails())?;
            }
        }
        // No mixed prefill/decode steps.
        if ig_engine::pro_host::settings::on("IG_PRO_NO_MIXED_STEPS") {
            schedule(scheduler.enable_no_mixed_steps())?;
        }
        // `[scheduler] full_wave_decode_every` (IG_PRO_FULL_WAVE_DECODE_EVERY): a whole-prompt
        // wave decodes once after that many prefill passes in a row; unset or 0 keeps it back to back.
        match ig_engine::pro_host::settings::var("IG_PRO_FULL_WAVE_DECODE_EVERY").as_deref() {
            None | Some("0") => {}
            Some(value) => {
                let passes = value.parse::<usize>().ok().filter(|&passes| passes > 0)
                    .ok_or_else(|| format!("IG_PRO_FULL_WAVE_DECODE_EVERY={value}: expected a pass count (0: off)"))?;
                if !ig_engine::pro_host::settings::on("IG_PRO_NO_MIXED_STEPS") {
                    return Err("IG_PRO_FULL_WAVE_DECODE_EVERY needs IG_PRO_NO_MIXED_STEPS (no_mixed_steps)".into());
                }
                schedule(scheduler.enable_full_wave_decode_every(passes))?;
            }
        }
        // `[scheduler] full_wave_decode_passes` (IG_PRO_FULL_WAVE_DECODE_PASSES): the decode
        // passes of each such yield; unset or 1 keeps one.
        match ig_engine::pro_host::settings::var("IG_PRO_FULL_WAVE_DECODE_PASSES").as_deref() {
            None | Some("1") => {}
            Some(value) => {
                let passes = value.parse::<usize>().ok().filter(|&passes| passes > 0)
                    .ok_or_else(|| format!("IG_PRO_FULL_WAVE_DECODE_PASSES={value}: expected a pass count (1: one)"))?;
                if matches!(ig_engine::pro_host::settings::var("IG_PRO_FULL_WAVE_DECODE_EVERY").as_deref(), None | Some("0")) {
                    return Err("IG_PRO_FULL_WAVE_DECODE_PASSES needs IG_PRO_FULL_WAVE_DECODE_EVERY (full_wave_decode_every)".into());
                }
                schedule(scheduler.enable_full_wave_decode_passes(passes))?;
            }
        }
        // `[scheduler] defer_continued_chunks`: continued chunks wait for the next wave of new
        // prompts, at most `defer_cap_passes` decode passes (IG_PRO_DEFER_CAP_PASSES).
        if ig_engine::pro_host::settings::on("IG_PRO_DEFER_CONTINUED_CHUNKS") {
            if !ig_engine::pro_host::settings::on("IG_PRO_NO_MIXED_STEPS") {
                return Err("IG_PRO_DEFER_CONTINUED_CHUNKS needs IG_PRO_NO_MIXED_STEPS (no_mixed_steps)".into());
            }
            let cap = match ig_engine::pro_host::settings::var("IG_PRO_DEFER_CAP_PASSES") {
                None => DEFAULT_DEFER_CAP_PASSES,
                Some(value) => value.parse().ok().filter(|&cap| cap > 0)
                    .ok_or_else(|| format!("IG_PRO_DEFER_CAP_PASSES={value}: expected a pass count of 1 or more"))?,
            };
            schedule(scheduler.enable_defer_continued_chunks(cap))?;
        }
        if mtp {
            schedule(scheduler.enable_mtp())?;
            // P2.1c: the workers' rule for the verify graph's sampling variant
            // (`sampled_drafts_enabled`), read from the same switch table.
            let settings = ig_engine::pro_host::settings::on;
            if settings("IG_PRO_VERIFY_GRAPH") && settings("IG_PRO_NEXTN_GRAPH") && settings("IG_PRO_VERIFY_HEAD_SINGLE_PASS")
                && ig_engine::pro_schedule::MTP_VERIFY_LANES == 2
                && ig_engine::pro_host::settings::on("IG_PRO_SAMPLED_DRAFTS")
            {
                schedule(scheduler.enable_sampled_drafts())?;
                // Requests with penalties: a separate switch (per-position penalties
                // on the verify rows); without it they commit one token per step.
                if settings("IG_PRO_PENALTY_DRAFTS") {
                    schedule(scheduler.enable_penalty_drafts())?;
                }
            }
        }
        // P2.3 (E2, `[scheduler] verify_continue_stop_ids`, default off): requests with
        // stop ids take part in the verify continuation.
        if ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE_STOP_IDS") {
            schedule(scheduler.enable_verify_continue_stop_ids())?;
        }
        // Plain sampled
        // requests take part in the verify continuation.
        if ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE_SAMPLED") {
            schedule(scheduler.enable_verify_continue_sampled())?;
        }
        // D3 (`[scheduler] verify_continue_grammar`, default off): grammar requests take
        // two-row spans with a placeholder draft and take part in the verify continuation.
        if ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE_GRAMMAR") {
            schedule(scheduler.enable_verify_continue_grammar())?;
        }
        // H7 (`[scheduler] late_binding`, default off): waiting requests bind to owners at
        // admission, longest prompt first to the owner with the fewest unprefilled rows.
        if ig_engine::pro_host::settings::on("R2_PRO_LATE_BINDING") {
            scheduler.enable_late_binding();
        }
        // `[scheduler] shortest_prefill_first` (default off; with the prefix cache, which turns
        // late binding off): SGLang's shortest-prefill-first order.
        if ig_engine::pro_host::settings::on("IG_PRO_SHORTEST_PREFILL_FIRST") {
            schedule(scheduler.enable_shortest_prefill_first())?;
            // `[scheduler] shortest_prefill_aging_factor` (0 by default: no aging): SGLang's
            // aging of that order.
            let aging = ig_engine::pro_host::settings::var("IG_PRO_SHORTEST_PREFILL_AGING_FACTOR");
            let factor = match aging.as_deref() {
                None => 0.0,
                Some(text) => text.parse::<f64>()
                    .map_err(|_| format!("IG_PRO_SHORTEST_PREFILL_AGING_FACTOR={text}: expected a number"))?,
            };
            if factor != 0.0 {
                schedule(scheduler.enable_shortest_prefill_aging(factor))?;
                // `[scheduler] shortest_prefill_aging_grace_tokens` (0 by default: at once): the
                // rows an owner prefills after a request arrives before its aging starts.
                let grace = match ig_engine::pro_host::settings::var("IG_PRO_SHORTEST_PREFILL_AGING_GRACE_TOKENS").as_deref() {
                    None => 0,
                    Some(text) => text.parse::<u64>()
                        .map_err(|_| format!("IG_PRO_SHORTEST_PREFILL_AGING_GRACE_TOKENS={text}: expected a whole number"))?,
                };
                schedule(scheduler.set_shortest_prefill_aging_grace(grace))?;
            }
        }
        // `[scheduler] prefill_chunk_sharing`: shorter prompts take chunks beside a started one,
        // and a release of the prefill delayer waits for a pass that can use it.
        if ig_engine::pro_host::settings::on("IG_PRO_PREFILL_CHUNK_SHARING") {
            schedule(scheduler.enable_prefill_chunk_sharing())?;
        }
        // `[scheduler] starvation_lane_wait_s`, `starvation_lane_share` (a wait of 0 or unset: off).
        let number = |name: &str, unset: f64| ig_engine::pro_host::settings::var(name)
            .filter(|value| !value.trim().is_empty())
            .map_or(Ok(unset), |value| value.trim().parse::<f64>().map_err(|_| format!("{name}={value}: expected a number")));
        let lane = StarvationLane::new(number("IG_PRO_STARVATION_LANE_WAIT_S", 0.0)?,
                                       number("IG_PRO_STARVATION_LANE_SHARE", DEFAULT_SHARE)?)?;
        if let Some(lane) = lane {
            schedule(scheduler.enable_starvation_lane(lane))
                .map_err(|error| format!("starvation_lane_wait_s needs shortest_prefill_first and prefill_chunk_sharing: {error}"))?;
        }
        // Long geometry: requests past the short context reserve pages of the workers' long
        // region (IG_PRO_LONG_POOL_PAGES; unset or 0 keeps the short context only).
        let long_pages = ig_engine::pro_geometry::long_pool_pages()?;
        if long_pages > 0 {
            schedule(scheduler.enable_long_requests(long_pages))?;
            // `[scheduler] long_prefix_cache` (with the prefix cache): the workers' trees keep
            // long pages, so a request retracted for the long region is matched again.
            if ig_engine::pro_geometry::long_prefix_cache() && ig_engine::pro_host::settings::on("IG_PRO_PREFIX_CACHE") {
                scheduler.enable_rematch_after_retract();
            }
            // `[scheduler] long_prefill_interval`: decode passes between two long prefill chunks
            // while decode work waits (0 or unset: no limit; needs no_mixed_steps).
            let interval = ig_engine::pro_host::settings::var("R2_PRO_LONG_PREFILL_INTERVAL")
                .filter(|value| !value.trim().is_empty())
                .map(|value| value.trim().parse::<usize>()
                    .map_err(|_| format!("R2_PRO_LONG_PREFILL_INTERVAL={value}: expected a pass count")))
                .transpose()?
                .unwrap_or(0);
            // The limit acts on the alternation of no_mixed_steps (the release default); with
            // mixed steps a long chunk rides every step and the interval is moot.
            if interval > 0 && ig_engine::pro_host::settings::on("IG_PRO_NO_MIXED_STEPS") {
                schedule(scheduler.enable_long_prefill_interval(interval))?;
            }
            // Long prefill blocks (IG_PRO_LONG_PREFILL_8192, on unless 0): with the 2048-row
            // varlen block, an owner step prefilling a long request past the short context takes
            // up to 8192 rows; the workers size their long workspace by the same rule.
            if variable && ig_engine::pro_geometry::long_blocks()
                && ig_engine::pro_host::settings::var("IG_PRO_VARIABLE_PREFILL_ROWS").as_deref() == Some("2048")
            {
                schedule(scheduler.enable_long_prefill_rows(ig_engine::pro_schedule::LONG_VARLEN_PREFILL_ROWS))?;
                // `[scheduler] long_block_wait` (IG_PRO_LONG_BLOCK_WAIT): decode passes after each
                // long chunk under the long prefill limit (unset: LONG_BLOCK_WAIT, 4).
                let wait = ig_engine::pro_host::settings::var("IG_PRO_LONG_BLOCK_WAIT")
                    .filter(|value| !value.trim().is_empty())
                    .map(|value| value.trim().parse::<usize>().ok().filter(|passes| *passes > 0)
                        .ok_or_else(|| format!("IG_PRO_LONG_BLOCK_WAIT={value}: expected a pass count of at least 1")))
                    .transpose()?;
                if let Some(passes) = wait {
                    schedule(scheduler.enable_long_block_wait(passes))?;
                }
            }
        }
        // A vacant slot with
        // waiting requests no longer ends the verify continuation while the prefill delayer
        // holds new prefill back; the continuation pass counts as one of its delayed passes.
        let continue_held = ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE_HELD");
        if continue_held {
            schedule(scheduler.enable_verify_continue_held())?;
        }
        // A request near its
        // length limit keeps its two-row verify span and the continuation.
        if ig_engine::pro_host::settings::on("R2_PRO_VERIFY_CONTINUE_NEAR_MAX") {
            schedule(scheduler.enable_verify_continue_near_max())?;
        }
        // A step carrying
        // finishing requests continues, vacating their slots (`vacate` in the reply).
        if ig_engine::pro_host::settings::on("IG_PRO_EPISODE_FREE_DECODE") {
            schedule(scheduler.enable_verify_continue_finishing())?;
        }
        // R3 9.36 (`IG_PRO_R3_LOOKUP_DRAFTS=N`, default off): verify spans of up to N rows,
        // the rows after the NextN draft being lookup drafts from the request's own text.
        // The workers' verify graph must have N lanes (a IG_PRO_VERIFY_LANES=N build).
        match std::env::var("IG_PRO_R3_LOOKUP_DRAFTS").ok().as_deref() {
            None | Some("") | Some("0") => {}
            Some(value) => {
                let rows: usize = value.parse().map_err(|_| "IG_PRO_R3_LOOKUP_DRAFTS must be a row count")?;
                if !mtp || rows < 3 {
                    return Err("IG_PRO_R3_LOOKUP_DRAFTS needs MTP and at least three rows per span".into());
                }
                schedule(scheduler.enable_lookup_drafts(rows))?;
            }
        }
        Ok(Self { scheduler, delayer: ProPrefillDelayer::default(), continue_held, started: std::time::Instant::now() })
    }

    /// The reply to one command, `None` for `quit`.
    pub fn handle(&mut self, command: Command) -> Result<Option<Value>, String> {
        let scheduler = &mut self.scheduler;
        if let Command::Plan { continuation, .. } = &command {
            scheduler.set_clock(self.started.elapsed().as_nanos() as u64);
            if !continuation {
                scheduler.promote_waiting();
            }
        }
        Ok(Some(match command {
            Command::Submit { requests } => {
                let (submitted, rejected) = submit_each(scheduler, requests)?;
                // The reply type is the command (the serving exchange checks it).
                json!({"type": "submit", "submitted": submitted, "rejected": rejected, "waiting": scheduler.waiting_counts()})
            }
            Command::SetCachedPrefix { owner, request, cached } => {
                let used = schedule(scheduler.set_cached_prefix(owner, request, cached))?;
                json!({"type": "set_cached_prefix", "request": request, "used": used})
            }
            Command::Plan { requests, cancel, continuation } => {
                if continuation && !cancel.is_empty() {
                    return Err("Pro planner cancels nothing inside a verify continuation".into());
                }
                let mut retired = Vec::with_capacity(cancel.len());
                // The retractions the long region asked for since the last pass.
                if !continuation {
                    retired.extend(scheduler.take_long_room_events().into_iter().map(event));
                }
                for id in cancel {
                    let Cancellation::Retired(cancelled) = schedule(scheduler.cancel(id))? else {
                        return Err("Pro planner cancels only between dispatched steps".into());
                    };
                    retired.push(event(cancelled));
                }
                let (submitted, rejected) = submit_each(scheduler, requests)?;
                // The fixed native arena reserves every slot at the full context.
                // A continuation step offers no prefill resources (NoPrefill).
                let (decision, plan) = if continuation && self.continue_held {
                    schedule(self.delayer.prepare_held_step(scheduler))?
                } else {
                    match schedule(self.delayer.prepare_step_or_match(scheduler, [!continuation; DP_OWNERS]))? {
                        PassOutcome::Planned(decision, plan) => (decision, plan),
                        // Prefix cache: the pass admits requests still waiting for their
                        // match; the batcher matches them, then sends `plan_resume`.
                        // Shortest prefill first: `look_up` names the waiting requests to
                        // look up and report (`set_waiting_prefixes`) before that.
                        PassOutcome::MatchFirst(pending) => {
                            let look_up = scheduler.waiting_to_look_up(&pending);
                            let mut reply = json!({"type": "plan", "submitted": submitted, "rejected": rejected,
                                "retired": retired, "plan": null, "match": owner_requests(pending),
                                "waiting": scheduler.waiting_counts(), "owners": scheduler.owner_loads(),
                                "admission": "MatchFirst"});
                            if !look_up.is_empty() {
                                reply["look_up"] = owner_requests(look_up);
                            }
                            return Ok(Some(reply));
                        }
                    }
                };
                if let Some(plan) = &plan {
                    schedule(scheduler.mark_dispatched(plan.id))?;
                }
                // `admission`: the prefill delayer's reason for this pass (step traces).
                let mut reply = json!({"type": "plan", "submitted": submitted, "rejected": rejected, "retired": retired,
                    "plan": plan.as_deref(), "waiting": scheduler.waiting_counts(), "owners": scheduler.owner_loads(),
                    "admission": format!("{:?}", decision.reason),
                    "unstarted_cancellations": scheduler.unstarted_cancellations(),
                    "requeued_unstarted": scheduler.requeued_unstarted()});
                trace_pass(scheduler, &mut reply);
                reply
            }
            Command::Complete { step, completions } => {
                let events = schedule(scheduler.complete_step(step, &*completions))?;
                json!({"type": "complete", "step": step, "events": events_with_logprobs(events, &completions)?})
            }
            Command::PlanResume => {
                let (decision, plan) = schedule(self.delayer.resume_after_match(scheduler))?;
                if let Some(plan) = &plan {
                    schedule(scheduler.mark_dispatched(plan.id))?;
                }
                // As `plan`'s reply; nothing is submitted or retired here.
                let mut reply = json!({"type": "plan_resume", "submitted": [], "rejected": [], "retired": [],
                    "plan": plan.as_deref(), "waiting": scheduler.waiting_counts(), "owners": scheduler.owner_loads(),
                    "admission": format!("{:?}", decision.reason)});
                trace_pass(scheduler, &mut reply);
                reply
            }
            Command::SetWaitingPrefixes { prefixes } => {
                let hits: Vec<(usize, RequestId, usize)> =
                    prefixes.into_iter().map(|prefix| (prefix.owner, prefix.request, prefix.cached)).collect();
                schedule(scheduler.set_waiting_prefixes(&hits))?;
                json!({"type": "set_waiting_prefixes",
                    "match": owner_requests(schedule(self.delayer.admissions_after_lookup(scheduler))?)})
            }
            Command::SetCachedPrefixes { prefixes } => {
                let mut used = Vec::with_capacity(prefixes.len());
                for prefix in prefixes {
                    used.push(schedule(scheduler.set_cached_prefix(prefix.owner, prefix.request, prefix.cached))?);
                }
                json!({"type": "set_cached_prefixes", "used": used})
            }
            Command::RetractForLongRoom { step, owners, short_owners } => {
                let outcome = schedule(scheduler.retract_for_room(step, &owners, &short_owners))?;
                json!({"type": "retract_for_long_room", "retracted": outcome.retracted, "aborts": outcome.aborts,
                    "requeued_unstarted": scheduler.requeued_unstarted()})
            }
            Command::VerifyContinuation { step } => {
                let held = self.continue_held && self.delayer.holds_next_admission(scheduler);
                let granted = schedule(scheduler.verify_continuation_held(step, held))?;
                let mut reply = json!({"type": "verify_continuation", "step": step, "continue": granted});
                // The slots the granted continuation vacates (only when any).
                let vacate = scheduler.continuation_vacate(step);
                if !vacate.is_empty() {
                    reply["vacate"] = serde_json::to_value(&vacate).map_err(|error| error.to_string())?;
                }
                reply
            }
            Command::ContinuationBlockers { step } => {
                let held = self.continue_held && self.delayer.holds_next_admission(scheduler);
                json!({"type": "continuation_blockers", "step": step,
                    "blockers": schedule(scheduler.continuation_blockers_held(step, held))?})
            }
            Command::DecodeFuture { step } => {
                json!({"type": "decode_future", "step": step, "future": schedule(scheduler.decode_future(step))?})
            }
            Command::CompleteWithDecodeFuture { future, completions } => {
                let (events, next) = schedule(scheduler.complete_with_decode_future(&future, &completions))?;
                json!({"type": "complete_with_decode_future", "step": future.producer, "plan": next.as_ref(),
                    "events": events_with_logprobs(events, &completions)?})
            }
            Command::PrefillFuture { step, requests } => {
                let (submitted, rejected) = submit_each(scheduler, requests)?;
                let plan = schedule(self.delayer.prefill_future(scheduler, step))?;
                json!({"type": "prefill_future", "step": step, "submitted": submitted, "rejected": rejected,
                    "plan": plan.as_deref(), "waiting": scheduler.waiting_counts()})
            }
            Command::CompleteWithPrefillFuture { step, completions } => {
                let (events, next) = schedule(scheduler.complete_with_prefill_future(step, &completions))?;
                json!({"type": "complete_with_prefill_future", "step": step, "plan": next.as_ref(),
                    "events": events_with_logprobs(events, &completions)?})
            }
            Command::Quit => return Ok(None),
        }))
    }
}

#[cfg(test)]
mod prefix_cache_tests {
    use super::*;

    fn command(value: Value) -> Command {
        serde_json::from_value(value).expect("a planner command")
    }

    /// A request the scheduler refuses on its own is `null` with its reason, and the requests
    /// around it are submitted (a refusal used to fail the whole command, and the batcher with it).
    #[test]
    fn a_refused_request_leaves_the_others_submitted() {
        let mut planner = SlotPlanner::new(1, 9472, FULL_PREFILL_ROWS, true, true).unwrap();
        let prompt: Vec<i32> = (0..1000).collect();
        for op in ["submit", "plan"] {
            let mut request = json!({"op": op, "requests": [
                {"owner": 0, "input_ids": prompt, "max_tokens": 4, "eos": null},
                // Past the context with no long region: never admitted.
                {"owner": 1, "input_ids": prompt, "max_tokens": 9000, "eos": null},
                {"owner": 2, "input_ids": prompt, "max_tokens": 4, "eos": null},
            ]});
            if op == "plan" {
                request["cancel"] = json!([]);
                request["continuation"] = json!(false);
            }
            let reply = planner.handle(command(request)).unwrap().unwrap();
            let ids = reply["submitted"].as_array().unwrap();
            assert_eq!(ids.len(), 3, "{op}");
            assert!(!ids[0].is_null() && ids[1].is_null() && !ids[2].is_null(), "{op}: {ids:?}");
            let rejected = reply["rejected"].as_array().unwrap();
            assert_eq!(rejected.len(), 1, "{op}");
            assert_eq!((rejected[0]["index"].as_u64(), rejected[0]["kind"].as_str()), (Some(1), Some("invalid")), "{op}");
            assert!(rejected[0]["error"].as_str().unwrap().contains("InvalidRequest"), "{op}");
        }
    }

    /// The prefix cache's match at the admitting pass as the serving batcher drives it: a
    /// request flagged `match_prefix` waits; the pass that admits it answers `match` with no plan,
    /// `set_cached_prefixes` gives its hit, and `plan_resume` plans that pass with the hit's
    /// prefill starting at its cached prefix. Every reply's type is its command.
    #[test]
    fn a_flagged_request_is_matched_at_the_pass_that_admits_it() {
        let mut planner = SlotPlanner::new(1, 9472, FULL_PREFILL_ROWS, true, true).unwrap();
        let prompt: Vec<i32> = (0..1000).collect();
        let mut first = planner.handle(command(json!({"op": "plan", "cancel": [], "requests": [
            {"owner": 0, "input_ids": prompt, "max_tokens": 4, "eos": null, "cache_salt": "tenant", "match_prefix": true},
        ]}))).unwrap().unwrap();
        let id = first["submitted"][0].clone();
        assert!(!id.is_null());
        // The prefill delayer may hold the first rounds back.
        for _ in 0..64 {
            assert_eq!(first["type"], "plan");
            if first["match"].is_array() || !first["plan"].is_null() {
                break;
            }
            first = planner.handle(command(json!({"op": "plan", "requests": [], "cancel": []}))).unwrap().unwrap();
        }
        assert!(first["plan"].is_null(), "nothing planned before the match: {}", first["plan"]);
        assert_eq!(first["match"], json!([{"owner": 0, "request": id}]));
        assert_eq!(first["admission"], "MatchFirst");
        let refused = planner.handle(command(json!({"op": "plan", "requests": [], "cancel": []})));
        assert!(refused.is_err(), "no other pass while one waits for its matches");
        let cached = planner.handle(command(json!({"op": "set_cached_prefixes",
            "prefixes": [{"owner": 0, "request": id, "cached": 768}]}))).unwrap().unwrap();
        assert_eq!((cached["type"].as_str(), cached["used"].clone()), (Some("set_cached_prefixes"), json!([true])));
        let resumed = planner.handle(command(json!({"op": "plan_resume"}))).unwrap().unwrap();
        assert_eq!(resumed["type"], "plan_resume");
        let span = resumed["plan"]["ranks"][0]["sequences"].as_array().unwrap().iter()
            .find(|span| span["request"] == id).expect("the pass admits the matched request").clone();
        assert_eq!(span["positions"]["start"].as_u64(), Some(768), "the hit starts at its cached prefix");
        assert!(planner.handle(command(json!({"op": "plan_resume"}))).is_err(), "nothing left to resume");
    }

    /// Shortest prefill first: the stopped pass also names the waiting requests to look up;
    /// `set_waiting_prefixes` orders them by uncached work and answers the one to match, whose
    /// prefill `plan_resume` plans.
    #[test]
    fn shortest_prefill_first_looks_the_queue_up_before_it_matches() {
        let mut planner = SlotPlanner::new(1, 9472, FULL_PREFILL_ROWS, true, true).unwrap();
        planner.scheduler.enable_shortest_prefill_first().unwrap();
        let request = |len: i32| json!({"owner": 0, "input_ids": (0..len).collect::<Vec<i32>>(), "max_tokens": 4, "eos": null,
                                        "match_prefix": true});
        let mut first = planner.handle(command(json!({"op": "plan", "cancel": [], "requests": [request(3000), request(700)]})))
            .unwrap().unwrap();
        let ids = first["submitted"].clone();
        for _ in 0..64 {
            if first["match"].is_array() {
                break;
            }
            first = planner.handle(command(json!({"op": "plan", "requests": [], "cancel": []}))).unwrap().unwrap();
        }
        assert_eq!(first["look_up"], json!([{"owner": 0, "request": ids[0]}, {"owner": 0, "request": ids[1]}]),
                   "the shorter prompt is at the front until the lookup, and comes last");
        let ordered = planner.handle(command(json!({"op": "set_waiting_prefixes", "prefixes": [
            {"owner": 0, "request": ids[0], "cached": 2816}, {"owner": 0, "request": ids[1], "cached": 0}]}))).unwrap().unwrap();
        assert_eq!(ordered["type"], "set_waiting_prefixes");
        assert_eq!(ordered["match"][0], json!({"owner": 0, "request": ids[0]}), "the least uncached work is admitted first");
        let prefixes: Vec<Value> = ordered["match"].as_array().unwrap().iter()
            .map(|entry| json!({"owner": 0, "request": entry["request"], "cached": if entry["request"] == ids[0] { 2816 } else { 0 }}))
            .collect();
        planner.handle(command(json!({"op": "set_cached_prefixes", "prefixes": prefixes}))).unwrap();
        let resumed = planner.handle(command(json!({"op": "plan_resume"}))).unwrap().unwrap();
        let span = resumed["plan"]["ranks"][0]["sequences"].as_array().unwrap().iter()
            .find(|span| span["request"] == ids[0]).expect("the pass admits it").clone();
        assert_eq!(span["positions"]["start"].as_u64(), Some(2816));
        assert!(planner.handle(command(json!({"op": "set_waiting_prefixes", "prefixes": []}))).is_err(), "no pass waits");
    }

    /// Form B as the serving batcher drives it, on the official planner shape
    /// (8192 full prefill with variable lengths, MTP on): every reply's type is
    /// its command (the exchange checks it), and a hit's prefill starts there.
    #[test]
    fn submit_then_cached_prefix_then_plan_with_mtp() {
        let mut planner = SlotPlanner::new(1, 9472, FULL_PREFILL_ROWS, true, true).unwrap();
        let prompt: Vec<i32> = (0..1000).collect();
        let submitted = planner.handle(command(json!({"op": "submit", "requests": [
            {"owner": 0, "input_ids": prompt, "max_tokens": 4, "eos": null, "cache_salt": "tenant"},
            {"owner": 1, "input_ids": vec![5; 8192], "max_tokens": 4, "eos": null},
        ]}))).unwrap().unwrap();
        assert_eq!(submitted["type"], "submit");
        let ids = submitted["submitted"].as_array().unwrap().clone();
        assert_eq!(ids.len(), 2);
        let cached = planner.handle(command(json!({"op": "set_cached_prefix", "owner": 0, "request": ids[0], "cached": 768})))
            .unwrap().unwrap();
        assert_eq!((cached["type"].as_str(), cached["used"].as_bool()), (Some("set_cached_prefix"), Some(true)));
        // The full 8192-row prompt recomputes from 0.
        let full = planner.handle(command(json!({"op": "set_cached_prefix", "owner": 1, "request": ids[1], "cached": 4096})))
            .unwrap().unwrap();
        assert_eq!(full["used"].as_bool(), Some(false));
        // The prefill delayer may hold the first rounds back.
        let mut plan = Value::Null;
        for _ in 0..64 {
            plan = planner.handle(command(json!({"op": "plan", "requests": [], "cancel": []}))).unwrap().unwrap();
            assert_eq!(plan["type"], "plan");
            // The delayer's reason for the pass rides along for the step trace.
            assert!(["Ready", "MixedRanks", "WaitLimit", "FirstSlotPressure", "SlotPressure", "NoPrefill"]
                .contains(&plan["admission"].as_str().unwrap()), "{}", plan["admission"]);
            if !plan["plan"].is_null() {
                break;
            }
        }
        assert!(!plan["plan"].is_null(), "the planner never planned the prefill");
        let spans: Vec<&Value> = plan["plan"]["ranks"].as_array().unwrap().iter()
            .flat_map(|rank| rank["sequences"].as_array().unwrap()).collect();
        let positions = |request: &Value| spans.iter().find(|span| span["request"] == *request)
            .map(|span| (span["positions"]["start"].as_u64().unwrap(), span["positions"]["end"].as_u64().unwrap()));
        if let Some(hit) = positions(&ids[0]) {
            assert_eq!(hit.0, 768, "the hit starts at its cached prefix (packed rows chunk the rest)");
        }
        if let Some(full) = positions(&ids[1]) {
            assert_eq!(full.0, 0);
        }
        assert!(positions(&ids[0]).is_some() || positions(&ids[1]).is_some(), "the plan admits a prefill");
    }
}
