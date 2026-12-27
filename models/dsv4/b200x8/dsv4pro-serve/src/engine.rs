//! The live DeepSeek-V4-Pro engine behind [`StepEngine`]: the
//! `ig-pro-serve` batcher (`ig_engine::pro_host::serve::batcher`) driven one round
//! at a time. The step loop is the batcher's own (`Batcher::pass`, the body of its
//! `run`); this module only converts requests and events:
//! - an [`EngineRequest`] becomes a batcher `Submission` whose events reach this
//!   engine's handler with its key (`Sink::Keyed`), on the batcher thread as each
//!   step completes; the handler applies the stop rule, and once the batcher has
//!   published the step its tokens go to the client streams in one hand-over
//!   ([`Streamer`]), so a prefill chain (many steps in one round) delivers each
//!   first token when its step completes, as under `ig-pro-serve`; the finishes
//!   and the usage go out with the round;
//! - inside a round the batcher takes later arrivals through [`Intake`] (the
//!   decode-overlap forecast gate and the prefill chain), as it does from its own
//!   queue under `ig-pro-serve`;
//! - the planner applies the stop rule (`ig_engine::pro_stop`: every stop id,
//!   `min_new_tokens`, `max_new_tokens`) and retires the slot with the finish;
//!   a stop token is not delivered.
use crate::backend::{EngineEvent, EngineRequest, Intake, RankCache, Round, StepEngine, Streamer};
use inferground_backend::{Finish, RequestId, TokenLogprob};
use ig_engine::pro_host::serve::batcher::{self, Batcher, Event, KeyedHandler, Sink, Submission};
use ig_engine::pro_host::serve::wire::monotonic_ns;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The prompt length of the planner's full prefill. Without variable prefill
/// it is the only length the planner takes.
pub const FULL_PROMPT: usize = 8192;

struct Live {
    rid: RequestId,
    cancelled: Arc<AtomicBool>,
    /// The planner reported the request's finish (its slot retires with it).
    ended: bool,
}

/// Requests between the engine and the batcher, and what the handler gathered
/// for the round in progress.
struct Bridge {
    handler: KeyedHandler,
    next_key: u64,
    live: HashMap<u64, Live>,
    keys: HashMap<RequestId, u64>,
    /// `None` only in tests: the tokens then go out with the round.
    streamer: Option<Streamer>,
    out: BTreeMap<RequestId, EngineEvent>,
    cancelled: Vec<RequestId>,
    error: Option<String>,
    /// The current step's delivered tokens (and their logprobs when asked
    /// for), handed to the streamer once the batcher has published the whole
    /// step (`published`).
    pending: Vec<(RequestId, Vec<u32>, Option<Vec<TokenLogprob>>)>,
    /// The planner prefills prompts of any length (`--variable-full-prefill`);
    /// otherwise only [`FULL_PROMPT`] tokens.
    variable: bool,
    /// P2.1: the seed stream of sampled requests that bring none (splitmix64).
    seeds: u64,
    /// P2.2: the grammar matchers of live requests: each step's mask is filled
    /// from them ([`EngineIntake::token_mask`]) and each committed token advances them.
    grammars: HashMap<RequestId, inferground_backend::GrammarHandle>,
}

/// P2.1: the planner's device sampling of `sampling` (`None`: the argmax path).
/// A request without a seed draws one from `seeds`, so its random stream is a
/// function of (that seed, position) like a seeded one.
pub fn span_sampling(sampling: &inferground_backend::Sampling, logprobs: Option<u8>, grammar: bool, seeds: &mut u64)
    -> Option<ig_engine::pro_schedule::SpanSampling>
{
    // P2.1d: a zero bias adds nothing; defaults (0, 0, 1, no or zero bias) are no edit, so
    // such a request keeps the argmax path and its MTP drafts.
    let bias: std::collections::BTreeMap<u32, f32> = sampling.logit_bias.iter().copied().collect();
    let bias: Vec<(i32, f32)> = bias.into_iter().filter(|&(_, value)| value != 0.0)
        .map(|(token, value)| (token as i32, value)).collect();
    let edits = sampling.presence_penalty != 0.0 || sampling.frequency_penalty != 0.0
        || sampling.repetition_penalty != 1.0 || !bias.is_empty();
    if sampling.temperature <= 0.0 && logprobs.is_none() && !edits && !grammar {
        return None;
    }
    let seed = sampling.seed.unwrap_or_else(|| {
        *seeds = seeds.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *seeds;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    });
    // One bias per token id, the last one given (SGLang dedups its dict the same way).
    Some(ig_engine::pro_schedule::SpanSampling {
        temperature: sampling.temperature.max(0.0), top_k: sampling.top_k, top_p: sampling.top_p, min_p: sampling.min_p,
        seed, top_logprobs: logprobs,
        presence_penalty: sampling.presence_penalty, frequency_penalty: sampling.frequency_penalty,
        repetition_penalty: sampling.repetition_penalty,
        logit_bias: bias,
        grammar, mask: None,
    })
}

impl Bridge {
    fn new(streamer: Option<Streamer>, variable: bool) -> Arc<Mutex<Self>> {
        Arc::new_cyclic(|weak: &std::sync::Weak<Mutex<Bridge>>| {
            let weak = weak.clone();
            let handler: KeyedHandler = Arc::new(move |key, event| {
                if let Some(bridge) = weak.upgrade() {
                    bridge.lock().unwrap().on_event(key, event);
                }
            });
            let seeds = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos() as u64);
            Mutex::new(Bridge { handler, next_key: 1, live: HashMap::new(), keys: HashMap::new(), streamer,
                                out: BTreeMap::new(), cancelled: Vec::new(), error: None,
                                pending: Vec::new(), variable, seeds, grammars: HashMap::new() })
        })
    }

    /// The batcher submission of `request`, or `None` with an error finish for
    /// this round when the planner cannot take its prompt (a request handed to
    /// the planner that it refuses would end the group).
    fn admit(&mut self, request: EngineRequest) -> Option<Submission> {
        if !self.variable && request.input_ids.len() != FULL_PROMPT {
            let mut event = EngineEvent::new(request.rid);
            event.finish = Some(Finish::Error(format!(
                "this engine serves prompts of exactly {FULL_PROMPT} tokens without variable prefill (got {})",
                request.input_ids.len())));
            self.out.insert(request.rid, event);
            return None;
        }
        Some(self.submission(request))
    }

    fn submission(&mut self, mut request: EngineRequest) -> Submission {
        let key = self.next_key;
        self.next_key += 1;
        let ids: Vec<i64> = request.input_ids.iter().map(|&token| i64::from(token)).collect();
        let cancelled = Arc::new(AtomicBool::new(false));
        self.live.insert(key, Live { rid: request.rid, cancelled: cancelled.clone(), ended: false });
        self.keys.insert(request.rid, key);
        let grammar = request.grammar.take();
        let sampling = span_sampling(&request.sampling, request.logprobs, grammar.is_some(), &mut self.seeds);
        if let Some(grammar) = grammar {
            self.grammars.insert(request.rid, grammar);
        }
        let mut native = batcher::native_request_sampled(request.owner, u64::from(request.max_new_tokens),
                                                         request.stops.ids(), request.min_new_tokens, sampling.as_ref());
        // Form B: the request's prefix-cache namespace (vLLM `cache_salt`).
        if let Some(salt) = request.cache_salt.as_ref().filter(|salt| !salt.is_empty()) {
            native["cache_salt"] = serde_json::json!(salt);
        }
        Submission {
            request: native,
            sink: Sink::Keyed(key, self.handler.clone()),
            cancelled,
            rid: format!("r{}", request.rid.0),
            key: request.rid.0.to_string(),
            ids: Arc::new(ids),
            tokens: Vec::new(),
        }
    }

    /// One batcher event, as it happens.
    fn on_event(&mut self, key: u64, event: Event) {
        match event {
            Event::Token { token, finish, logprob, .. } => {
                let Some(live) = self.live.get_mut(&key) else { return };
                if live.ended {
                    return;
                }
                let Ok(token) = u32::try_from(token) else {
                    self.error.get_or_insert_with(|| format!("the planner sampled token {token}"));
                    return;
                };
                let finish = match finish.as_deref() {
                    None => None,
                    Some("length") => Some(Finish::Length),
                    Some("stop") => Some(Finish::Stop(token)),
                    Some(other) => {
                        self.error.get_or_insert_with(|| format!("the planner finished a token with {other:?}"));
                        return;
                    }
                };
                // P2.2: the matcher takes every committed token (a stop token too: it is
                // what the grammar allowed last).
                if let Some(grammar) = self.grammars.get_mut(&live.rid) {
                    if !grammar.accept(&[token]) {
                        self.error.get_or_insert_with(|| format!("the grammar of request {} refused token {token}", live.rid.0));
                        return;
                    }
                }
                let logprob = match logprob.map(|logprob| client_logprob(logprob, token)).transpose() {
                    Ok(logprob) => logprob,
                    Err(error) => {
                        self.error.get_or_insert(error);
                        return;
                    }
                };
                let entry = self.out.entry(live.rid).or_insert_with(|| EngineEvent::new(live.rid));
                // A stop token ends the request without reaching the client's text; it counts
                // as output (`counts_stop_token`), so its logprob entry goes with the end.
                if matches!(finish, Some(Finish::Stop(_))) {
                    entry.stop_logprob = logprob;
                } else {
                    if self.streamer.is_some() {
                        match self.pending.last_mut() {
                            Some((rid, ids, logprobs)) if *rid == live.rid => {
                                ids.push(token);
                                if let (Some(logprobs), Some(logprob)) = (logprobs.as_mut(), logprob.clone()) {
                                    logprobs.push(logprob);
                                }
                            }
                            _ => self.pending.push((live.rid, vec![token], logprob.clone().map(|logprob| vec![logprob]))),
                        }
                        entry.streamed = true;
                    }
                    entry.tokens.push(token);
                    if let Some(logprob) = logprob {
                        entry.logprobs.get_or_insert_with(Vec::new).push(logprob);
                    }
                }
                if finish.is_some() {
                    entry.finish = finish;
                    live.ended = true;
                }
            }
            Event::End => {
                let Some(live) = self.live.remove(&key) else { return };
                self.keys.remove(&live.rid);
                self.grammars.remove(&live.rid);
                if !live.ended {
                    // Retired without a finish: the driver's cancellation.
                    self.cancelled.push(live.rid);
                }
            }
            // Form B: the request's prefix-cache hit, reported with its first event.
            Event::Cached { tokens } => {
                let Some(live) = self.live.get(&key) else { return };
                let rid = live.rid;
                self.out.entry(rid).or_insert_with(|| EngineEvent::new(rid)).cached_tokens = Some(tokens);
            }
            // The planner refused this request alone: it ends with that reason, the others go on.
            Event::Refused(reason) => {
                let Some(live) = self.live.get_mut(&key) else { return };
                let entry = self.out.entry(live.rid).or_insert_with(|| EngineEvent::new(live.rid));
                entry.finish = Some(Finish::Error(reason));
                live.ended = true;
            }
            Event::Error(message) => {
                self.error.get_or_insert(message);
            }
        }
    }

    /// P2.2: the allowed tokens of the grammar request `key` after its committed tokens.
    fn token_mask(&mut self, key: &str) -> Option<Vec<u32>> {
        let rid = RequestId(key.parse().ok()?);
        let grammar = self.grammars.get_mut(&rid)?;
        let mut words = vec![0u32; grammar.vocab_words()];
        grammar.fill_mask(&mut words);
        if words.iter().all(|&word| word == 0) {
            // A mask without any token would leave the workers' greedy row with no finite
            // argmax, which ends every rank (seen with testkit api.tools.conflicts). End this
            // request with an error instead: the planned step
            // runs unconstrained for it and its token is dropped.
            self.grammars.remove(&rid);
            let last: Vec<u32> = self.out.get(&rid)
                .map(|event| event.tokens.iter().rev().take(8).rev().copied().collect()).unwrap_or_default();
            eprintln!("inferground: the grammar of request {} allows no next token (last tokens {last:?}); ending it with an error",
                      rid.0);
            if let Some(live) = self.keys.get(&rid).and_then(|key| self.live.get_mut(key)) {
                live.ended = true;
                live.cancelled.store(true, Ordering::SeqCst);
            }
            let entry = self.out.entry(rid).or_insert_with(|| EngineEvent::new(rid));
            entry.finish = Some(Finish::Error("the grammar allows no next token".into()));
            return Some(vec![u32::MAX; ig_engine::pro_schedule::MASK_WORDS]);
        }
        // The model's vocabulary: tokens past the tokenizer's are never allowed.
        words.resize(ig_engine::pro_schedule::MASK_WORDS, 0);
        Some(words)
    }

    /// Hand the gathered tokens to the client streams.
    fn flush_stream(&mut self) {
        if let (Some(streamer), false) = (&self.streamer, self.pending.is_empty()) {
            streamer.push_many_logprobs(std::mem::take(&mut self.pending));
        }
    }
}

/// The client form of a worker-reported logprob of `token`.
fn client_logprob(logprob: ig_engine::pro_schedule::TokenLogprob, token: u32) -> Result<TokenLogprob, String> {
    let id = |token: i32| u32::try_from(token).map_err(|_| format!("the workers reported a logprob of token {token}"));
    if id(logprob.token)? != token {
        return Err(format!("the logprob of token {} came with token {token}", logprob.token));
    }
    Ok(TokenLogprob {
        token,
        logprob: logprob.logprob,
        top: logprob.top.into_iter().map(|(token, value)| Ok((id(token)?, value))).collect::<Result<_, String>>()?,
    })
}

struct EngineIntake {
    intake: Intake,
    bridge: Arc<Mutex<Bridge>>,
}

impl batcher::Intake for EngineIntake {
    fn empty(&mut self) -> bool {
        self.intake.empty()
    }

    fn take_ready(&mut self) -> Vec<Submission> {
        let requests = self.intake.take();
        let mut bridge = self.bridge.lock().unwrap();
        requests.into_iter().filter_map(|request| bridge.admit(request)).collect()
    }

    fn published(&mut self) {
        self.bridge.lock().unwrap().flush_stream();
    }

    fn token_mask(&mut self, key: &str) -> Option<Vec<u32>> {
        self.bridge.lock().unwrap().token_mask(key)
    }
}

pub struct ProEngine {
    batcher: Option<Batcher>,
    bridge: Arc<Mutex<Bridge>>,
    pinned: bool,
}

impl ProEngine {
    /// `make` builds the batcher (startup handshake with the workers, planner start)
    /// over the external source this engine feeds; `variable`: the planner and the
    /// workers run variable prefill.
    pub fn new(intake: Intake, variable: bool, make: impl FnOnce(batcher::Source) -> Result<Batcher, String>)
        -> Result<Self, String>
    {
        let bridge = Bridge::new(Some(intake.streamer()), variable);
        let source = batcher::Source::External(Box::new(EngineIntake { intake, bridge: bridge.clone() }));
        let batcher = make(source)?;
        Ok(Self { batcher: Some(batcher), bridge, pinned: false })
    }

    /// The round's events, gathered by the handler during the pass.
    fn collect(&mut self, round: &mut Round) -> Result<(), String> {
        let mut bridge = self.bridge.lock().unwrap();
        // The tokens go out before the driver publishes the round's finishes.
        bridge.flush_stream();
        if let Some(error) = bridge.error.take() {
            return Err(error);
        }
        round.events.extend(std::mem::take(&mut bridge.out).into_values());
        round.cancelled.append(&mut bridge.cancelled);
        Ok(())
    }
}

impl StepEngine for ProEngine {
    fn round(&mut self, submitted: Vec<EngineRequest>, cancel: Vec<RequestId>, may_continue: bool)
        -> Result<Round, String>
    {
        if !self.pinned {
            Batcher::pin_scheduler_thread()?;
            self.pinned = true;
        }
        let batcher = self.batcher.as_mut().ok_or("the Pro engine has quit")?;
        let mut round = Round::default();
        let mut submissions = Vec::with_capacity(submitted.len());
        {
            let mut bridge = self.bridge.lock().unwrap();
            submissions.extend(submitted.into_iter().filter_map(|request| bridge.admit(request)));
            for rid in &cancel {
                if let Some(live) = bridge.keys.get(rid).and_then(|key| bridge.live.get(key)) {
                    live.cancelled.store(true, Ordering::SeqCst);
                }
            }
        }
        batcher.set_may_continue(may_continue);
        batcher.pass(submissions, Vec::new(), monotonic_ns())?;
        let continuing = batcher.continuing();
        let idle = batcher.idle_wait();
        let dips = batcher.hbm_reserve_dips();
        let prefix = batcher.prefix_counters();
        self.collect(&mut round)?;
        round.continuing = continuing;
        round.idle = idle;
        round.hbm_reserve_dips = dips;
        round.prefix_counters = prefix;
        Ok(round)
    }

    fn flush_cache(&mut self, tier: inferground_backend::CacheTier) -> Result<(), String> {
        use inferground_backend::CacheTier;
        let tier = match tier {
            CacheTier::Device => "device",
            CacheTier::Host => "host",
            CacheTier::All => "all",
            CacheTier::Storage => return Err("the Pro backend does not flush its disk tier (remove the files)".into()),
        };
        let batcher = self.batcher.as_mut().ok_or("the Pro engine has quit")?;
        batcher.flush_prefix_cache(tier).map(|_| ()).map_err(|error| error.to_string())
    }

    fn settle_cache_backups(&mut self, wait: Duration) -> Result<(bool, Vec<(&'static str, u64)>), String> {
        let batcher = self.batcher.as_mut().ok_or("the Pro engine has quit")?;
        let settled = batcher.settle_prefix_backups(wait).map_err(|error| error.to_string())?;
        Ok((!settled, batcher.prefix_counters()))
    }

    fn rank_caches(&self) -> Option<[RankCache; 8]> {
        let batcher = self.batcher.as_ref()?;
        Some(batcher.owner_caches().map(|owner| RankCache {
            pages: owner.kv_pages,
            used: owner.kv_used,
            stats: inferground_backend::RankCacheStats {
                page_tokens: ig_engine::pro_geometry::FULL_PAGE_TOKENS as u32,
                prefix_queried_tokens: owner.queried_tokens,
                prefix_hit_tokens: owner.hit_tokens,
            },
        }))
    }

    fn quit(&mut self) -> Result<(), String> {
        let Some(mut batcher) = self.batcher.take() else { return Ok(()) };
        let drained = batcher.drain_end();
        let mut workers = batcher.into_workers();
        match workers.quit(Duration::from_secs(60)) {
            Ok(_) => drained,
            Err(error) => {
                workers.terminate();
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stop::StopSet;
    use inferground_backend::Sampling;

    fn request(rid: u64, max: u32, min: u32, stops: &[u32]) -> EngineRequest {
        EngineRequest {
            rid: RequestId(rid),
            owner: (rid % 8) as usize,
            input_ids: Arc::new(vec![7; FULL_PROMPT]),
            max_new_tokens: max,
            min_new_tokens: min,
            stops: StopSet::new(stops.iter().copied()),
            sampling: Sampling::default(),
            logprobs: None,
            grammar: None,
            cache_salt: None,
        }
    }

    /// An engine without workers: only the request and event bridge; `send`
    /// calls the handler as the batcher would.
    fn bridge_only() -> (ProEngine, impl Fn(u64, Event)) {
        let bridge = Bridge::new(None, false);
        let handler = bridge.lock().unwrap().handler.clone();
        (ProEngine { batcher: None, bridge, pinned: true }, move |key, event| handler(key, event))
    }

    fn submit(engine: &ProEngine, request: EngineRequest) -> (u64, Submission) {
        let mut bridge = engine.bridge.lock().unwrap();
        let key = bridge.next_key;
        (key, bridge.submission(request))
    }

    fn token(rank: usize, token: i64, finish: Option<&str>) -> Event {
        Event::Token { rank, token, done: finish.is_some(), finish: finish.map(str::to_string), logprob: None }
    }

    #[test]
    fn the_planner_receives_every_stop_id_and_the_minimum() {
        let (engine, _) = bridge_only();
        let wire = |request| submit(&engine, request).1.request;
        let one = wire(request(1, 16, 0, &[1]));
        assert_eq!((one["eos"].clone(), one["stop_ids"].clone()), (serde_json::Value::Null, serde_json::json!([1])));
        assert!(one.get("min_new_tokens").is_none());
        let none = wire(request(2, 16, 0, &[]));
        assert!(none.get("stop_ids").is_none() && none.get("min_new_tokens").is_none());
        let many = wire(request(3, 16, 2, &[128_803, 1]));
        assert_eq!((many["stop_ids"].clone(), many["min_new_tokens"].clone()),
                   (serde_json::json!([1, 128_803]), serde_json::json!(2)));
        let (_, submission) = submit(&engine, request(5, 16, 0, &[1]));
        assert_eq!((submission.request["owner"].clone(), submission.request["max_tokens"].clone()),
                   (serde_json::json!(5), serde_json::json!(16)));
        assert_eq!(submission.ids.len(), FULL_PROMPT);
    }

    #[test]
    fn sampled_requests_reach_the_planner_with_a_seed() {
        let (engine, _) = bridge_only();
        let wire = |request| submit(&engine, request).1.request;
        // Greedy (temperature 0, whatever top-p/top-k say): the argmax path.
        let mut greedy = request(1, 16, 0, &[]);
        greedy.sampling.top_k = 5;
        assert!(wire(greedy).get("sampling").is_none());
        let mut seeded = request(2, 16, 0, &[]);
        seeded.sampling = Sampling { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.05, seed: Some(3), ..Sampling::default() };
        assert_eq!(wire(seeded)["sampling"], serde_json::json!(
            {"temperature": 0.699999988079071, "top_k": 40, "top_p": 0.8999999761581421, "min_p": 0.05000000074505806, "seed": 3}));
        // Without a seed each request draws its own.
        let hot = || {
            let mut hot = request(4, 16, 0, &[]);
            hot.sampling.temperature = 1.0;
            hot
        };
        let (a, b) = (wire(hot())["sampling"]["seed"].clone(), wire(hot())["sampling"]["seed"].clone());
        assert!(a.is_u64() && b.is_u64() && a != b);
        // Logprobs alone keep the argmax (temperature 0) and ask for the top tokens.
        let mut logprobs = request(5, 16, 0, &[]);
        logprobs.logprobs = Some(3);
        let sampling = wire(logprobs)["sampling"].clone();
        assert_eq!((sampling["temperature"].clone(), sampling["top_logprobs"].clone()),
                   (serde_json::json!(0.0), serde_json::json!(3)));
        // P2.1d: penalties alone make a greedy request take the device path; the
        // bias keeps one entry per token, the last given (SGLang's dict).
        let mut edited = request(6, 16, 0, &[]);
        edited.sampling.repetition_penalty = 1.2;
        edited.sampling.logit_bias = vec![(9, 1.0), (4, -3.0), (9, 2.5)];
        let sampling = wire(edited)["sampling"].clone();
        assert_eq!(sampling["logit_bias"], serde_json::json!([[4, -3.0], [9, 2.5]]));
        assert_eq!((sampling["temperature"].clone(), sampling["repetition_penalty"].clone()),
                   (serde_json::json!(0.0), serde_json::json!(1.2000000476837158)));
        // Client defaults are no edit: a greedy request with penalties 0 / 0 / 1 and an
        // empty or all-zero bias keeps the argmax path (and its MTP drafts).
        for bias in [vec![], vec![(9, 0.0), (4, 0.0)]] {
            let mut defaults = request(7, 16, 0, &[]);
            defaults.sampling.presence_penalty = 0.0;
            defaults.sampling.frequency_penalty = 0.0;
            defaults.sampling.repetition_penalty = 1.0;
            defaults.sampling.logit_bias = bias;
            assert!(wire(defaults).get("sampling").is_none());
        }
        // A sampled request with them carries no edit fields (no penalty state, drafts allowed).
        let mut hot = request(8, 16, 0, &[]);
        hot.sampling.temperature = 0.7;
        hot.sampling.logit_bias = vec![(9, 0.0)];
        let sampling = wire(hot)["sampling"].clone();
        for key in ["logit_bias", "presence_penalty", "frequency_penalty", "repetition_penalty"] {
            assert!(sampling.get(key).is_none(), "{key}");
        }
    }

    /// Allows tokens 3 and 5 until it has taken two tokens, then only token 1.
    struct TwoTokens(usize);

    impl inferground_backend::GrammarMatcher for TwoTokens {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.fill(0);
            bitmap[0] = if self.0 < 2 { (1 << 3) | (1 << 5) } else { 1 << 1 };
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            for &token in tokens {
                let allowed = if self.0 < 2 { token == 3 || token == 5 } else { token == 1 };
                if !allowed {
                    return false;
                }
                self.0 += 1;
            }
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.len()
        }
        fn rollback(&mut self, n: usize) {
            self.0 -= n;
        }
        fn is_terminated(&self) -> bool {
            self.0 >= 2
        }
        fn vocab_words(&self) -> usize {
            1
        }
    }

    /// Allows token 3 once, then no token at all.
    struct DeadEnd(bool);

    impl inferground_backend::GrammarMatcher for DeadEnd {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.fill(0);
            if !self.0 {
                bitmap[0] = 1 << 3;
            }
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            self.0 |= !tokens.is_empty();
            true
        }
        fn valid_prefix(&mut self, _: &[u32]) -> usize {
            0
        }
        fn rollback(&mut self, _: usize) {}
        fn is_terminated(&self) -> bool {
            false
        }
        fn vocab_words(&self) -> usize {
            1
        }
    }

    #[test]
    fn a_grammar_without_a_next_token_ends_its_request_not_the_workers() {
        let (mut engine, send) = bridge_only();
        let mut constrained = request(1, 16, 0, &[1]);
        constrained.grammar = Some(inferground_backend::GrammarHandle::new(DeadEnd(false)));
        let (key, _) = submit(&engine, constrained);
        let mask = |engine: &ProEngine| engine.bridge.lock().unwrap().token_mask("1");
        assert_eq!(mask(&engine).unwrap()[0], 1 << 3);
        send(key, token(1, 3, None));
        // No token allowed: the step runs unconstrained (every token), the request is
        // cancelled with an error finish and its matcher dropped.
        let words = mask(&engine).unwrap();
        assert!(words.len() == ig_engine::pro_schedule::MASK_WORDS && words.iter().all(|&word| word == u32::MAX));
        assert!(mask(&engine).is_none());
        // The token of the already planned step is dropped.
        send(key, token(1, 7, None));
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        let [out] = round.events.as_slice() else { panic!("one event") };
        assert_eq!(out.tokens.as_slice(), [3]);
        assert!(matches!(out.finish, Some(Finish::Error(_))));
    }

    #[test]
    fn grammar_requests_take_masks_from_their_matcher_and_advance_it() {
        let (mut engine, send) = bridge_only();
        let mut constrained = request(1, 16, 0, &[1]);
        constrained.grammar = Some(inferground_backend::GrammarHandle::new(TwoTokens(0)));
        let (key, submission) = submit(&engine, constrained);
        // A greedy grammar request takes the device path (argmax of the masked logits).
        assert_eq!(submission.request["sampling"]["grammar"], serde_json::json!(true));
        let mask = |engine: &ProEngine| engine.bridge.lock().unwrap().token_mask("1");
        let words = mask(&engine).unwrap();
        assert_eq!((words.len(), words[0], words[1]), (ig_engine::pro_schedule::MASK_WORDS, (1 << 3) | (1 << 5), 0));
        send(key, token(1, 3, None));
        send(key, token(1, 5, None));
        assert_eq!(mask(&engine).unwrap()[0], 1 << 1);
        // The grammar's last allowed token is the stop token: taken, not delivered.
        send(key, token(1, 1, Some("stop")));
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        assert_eq!(round.events[0].tokens.as_slice(), [3, 5]);
        // A token the grammar refuses ends the round with an error.
        let mut other = request(2, 16, 0, &[]);
        other.grammar = Some(inferground_backend::GrammarHandle::new(TwoTokens(0)));
        let (key, _) = submit(&engine, other);
        send(key, token(2, 7, None));
        assert!(engine.collect(&mut Round::default()).is_err());
        // No matcher, no mask.
        let (_, plain) = submit(&engine, request(3, 16, 0, &[]));
        assert!(plain.request.get("sampling").is_none());
        assert!(engine.bridge.lock().unwrap().token_mask("3").is_none());
    }

    /// A request the planner refused alone ends with its reason; the round, and the other
    /// requests, go on (a batcher `Error` fails the round).
    #[test]
    fn a_refused_request_ends_alone_with_its_reason() {
        let (mut engine, send) = bridge_only();
        let (refused, _) = submit(&engine, request(1, 16, 0, &[]));
        let (other, _) = submit(&engine, request(2, 16, 0, &[]));
        send(refused, Event::Refused("the Pro scheduler refused the request (InvalidRequest)".into()));
        send(refused, Event::End);
        send(other, token(2, 7, None));
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        let finish = |rid: u64| round.events.iter().find(|event| event.rid == RequestId(rid)).and_then(|event| event.finish.clone());
        assert_eq!(finish(1), Some(Finish::Error("the Pro scheduler refused the request (InvalidRequest)".into())));
        assert_eq!(finish(2), None);
        assert!(round.cancelled.is_empty(), "a refusal is not a cancellation");
    }

    #[test]
    fn logprobs_follow_their_tokens_and_the_stop_token_goes_with_the_end() {
        use ig_engine::pro_schedule::TokenLogprob as Worker;
        let (mut engine, send) = bridge_only();
        let (key, _) = submit(&engine, request(1, 16, 0, &[9]));
        let logprob = |token: i32| Some(Worker { token, logprob: -0.5, top: vec![(token, -0.5), (3, -1.5)] });
        let event = |token: i64, finish: Option<&str>| Event::Token {
            rank: 1, token, done: finish.is_some(), finish: finish.map(str::to_string), logprob: logprob(token as i32),
        };
        send(key, event(4, None));
        send(key, event(9, Some("stop")));
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        let [out] = round.events.as_slice() else { panic!("one event") };
        assert_eq!(out.tokens.as_slice(), [4]);
        assert_eq!(out.logprobs, Some(vec![TokenLogprob { token: 4, logprob: -0.5, top: vec![(4, -0.5), (3, -1.5)] }]));
        // The stop token's entry, with its top, goes with the end (not in the tokens).
        assert_eq!(out.stop_logprob, Some(TokenLogprob { token: 9, logprob: -0.5, top: vec![(9, -0.5), (3, -1.5)] }));
        // A logprob of another token ends the round with an error.
        let (key, _) = submit(&engine, request(2, 16, 0, &[]));
        send(key, Event::Token { rank: 2, token: 5, done: false, finish: None, logprob: logprob(6) });
        assert!(engine.collect(&mut Round::default()).is_err());
    }

    /// The stop token counts as output (`counts_stop_token`): for a request with logprobs its
    /// entry goes with the end, whether the stop is the EOS id or a request's stop id, the last of
    /// several tokens one step commits (accepted drafts), or a grammar's last allowed token. The
    /// entries then number the frontend's `completion_tokens` (the tokens plus the stop token).
    /// No entry for a length end or a request without logprobs.
    #[test]
    fn the_stop_tokens_logprob_goes_with_the_end_for_every_kind_of_stop() {
        use ig_engine::pro_schedule::TokenLogprob as Worker;
        let (mut engine, send) = bridge_only();
        let event = |token: i64, finish: Option<&str>, logprobs: bool| Event::Token {
            rank: 0, token, done: finish.is_some(), finish: finish.map(str::to_string),
            logprob: logprobs.then(|| Worker { token: token as i32, logprob: -0.25, top: vec![(token as i32, -0.25), (2, -2.0)] }),
        };
        let with_logprobs = |rid: u64, stops: &[u32]| {
            let mut request = request(rid, 16, 0, stops);
            request.logprobs = Some(1);
            request
        };
        // EOS (1) after a step that commits three tokens and the stop.
        let (eos, _) = submit(&engine, with_logprobs(1, &[1, 9]));
        for (token, finish) in [(4, None), (5, None), (6, None), (1, Some("stop"))] {
            send(eos, event(token, finish, true));
        }
        // A request's own stop id.
        let (stop_id, _) = submit(&engine, with_logprobs(2, &[1, 9]));
        for (token, finish) in [(4, None), (9, Some("stop"))] {
            send(stop_id, event(token, finish, true));
        }
        // Stopped on its first token.
        let (first, _) = submit(&engine, with_logprobs(3, &[1]));
        send(first, event(1, Some("stop"), true));
        // A length end, and a stop without logprobs.
        let (length, _) = submit(&engine, with_logprobs(4, &[1]));
        send(length, event(4, Some("length"), true));
        let (plain, _) = submit(&engine, request(5, 16, 0, &[1]));
        send(plain, event(1, Some("stop"), false));
        // Constrained output: the grammar's last allowed token is the stop token.
        let mut constrained = with_logprobs(6, &[1]);
        constrained.grammar = Some(inferground_backend::GrammarHandle::new(TwoTokens(0)));
        let (grammar, _) = submit(&engine, constrained);
        for (token, finish) in [(3, None), (5, None), (1, Some("stop"))] {
            send(grammar, event(token, finish, true));
        }
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        let by: HashMap<RequestId, &EngineEvent> = round.events.iter().map(|e| (e.rid, e)).collect();
        let entry = |token: u32| Some(TokenLogprob { token, logprob: -0.25, top: vec![(token, -0.25), (2, -2.0)] });
        for (rid, tokens, stop) in [(1, &[4, 5, 6][..], 1), (2, &[4][..], 9), (3, &[][..], 1), (6, &[3, 5][..], 1)] {
            let out = by[&RequestId(rid)];
            assert_eq!((out.tokens.as_slice(), &out.finish), (tokens, &Some(Finish::Stop(stop))), "request {rid}");
            assert_eq!(out.stop_logprob, entry(stop), "request {rid}");
            // The entries (the tokens' and the stop token's) number the counted output.
            let entries = out.logprobs.as_ref().map_or(0, Vec::len) + usize::from(out.stop_logprob.is_some());
            assert_eq!(entries, out.tokens.len() + 1, "request {rid}");
        }
        assert_eq!((by[&RequestId(4)].tokens.as_slice(), &by[&RequestId(4)].stop_logprob), (&[4][..], &None));
        assert_eq!((by[&RequestId(5)].finish.clone(), &by[&RequestId(5)].stop_logprob), (Some(Finish::Stop(1)), &None));
    }

    #[test]
    fn events_merge_per_request_and_planner_finishes_map() {
        let (mut engine, send) = bridge_only();
        let (a, _) = submit(&engine, request(1, 3, 0, &[]));
        let (b, _) = submit(&engine, request(2, 8, 0, &[1]));
        for event in [(a, token(1, 10, None)), (a, token(1, 11, None)), (b, token(2, 1, Some("stop"))),
                      (a, token(1, 12, Some("length"))), (b, Event::End), (a, Event::End)] {
            send(event.0, event.1);
        }
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        let by: HashMap<RequestId, &EngineEvent> = round.events.iter().map(|e| (e.rid, e)).collect();
        assert_eq!(by[&RequestId(1)].tokens.as_slice(), &[10, 11, 12]);
        assert_eq!(by[&RequestId(1)].finish, Some(Finish::Length));
        // The stop token is not delivered.
        assert!(by[&RequestId(2)].tokens.is_empty());
        assert_eq!(by[&RequestId(2)].finish, Some(Finish::Stop(1)));
        assert!(round.cancelled.is_empty());
        assert!(engine.bridge.lock().unwrap().live.is_empty());
    }

    #[test]
    fn a_retirement_without_a_finish_is_the_drivers_cancel_and_errors_end_the_round() {
        let (mut engine, send) = bridge_only();
        let (key, _) = submit(&engine, request(4, 16, 2, &[1]));
        let (other, _) = submit(&engine, request(5, 16, 0, &[]));
        for event in [(key, token(4, 1, None)), (key, token(4, 1, None)), (key, token(4, 1, Some("stop"))),
                      (other, token(5, 8, None)), (other, Event::End)] {
            send(event.0, event.1);
        }
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        let by: HashMap<RequestId, &EngineEvent> = round.events.iter().map(|e| (e.rid, e)).collect();
        // Below the minimum the planner passes stop ids on as ordinary tokens.
        assert_eq!(by[&RequestId(4)].tokens.as_slice(), &[1, 1]);
        assert_eq!(by[&RequestId(4)].finish, Some(Finish::Stop(1)));
        assert_eq!(round.cancelled, vec![RequestId(5)]);
        assert_eq!(by[&RequestId(5)].tokens.as_slice(), &[8]);
        send(key, Event::Error("worker failed".into()));
        assert_eq!(engine.collect(&mut Round::default()), Err("worker failed".into()));
    }

    #[test]
    fn prompts_the_planner_cannot_take_end_with_an_error_in_the_round() {
        let (mut engine, _) = bridge_only();
        let mut short = request(7, 4, 0, &[]);
        short.input_ids = Arc::new(vec![7; 100]);
        assert!(engine.bridge.lock().unwrap().admit(short).is_none());
        assert!(engine.bridge.lock().unwrap().admit(request(8, 4, 0, &[])).is_some());
        let mut round = Round::default();
        engine.collect(&mut round).unwrap();
        assert_eq!(round.events.len(), 1);
        assert!(matches!(&round.events[0].finish, Some(Finish::Error(_))));
        let variable = Bridge::new(None, true);
        let mut short = request(9, 4, 0, &[]);
        short.input_ids = Arc::new(vec![7; 100]);
        assert_eq!(variable.lock().unwrap().admit(short).map(|s| s.ids.len()), Some(100));
    }

    #[test]
    fn an_unknown_planner_finish_is_an_error() {
        let (mut engine, send) = bridge_only();
        let (key, _) = submit(&engine, request(6, 16, 0, &[]));
        send(key, token(6, 3, Some("cancelled")));
        assert!(engine.collect(&mut Round::default()).is_err());
    }
}
