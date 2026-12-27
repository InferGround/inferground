//! One generation as seen by the frontend: submit, then turn backend events
//! into text deltas (incremental detokenization, stop strings, logprobs).
//! Dropping a [`Generation`] before it finished cancels the backend request,
//! which is how client disconnects propagate (the backend stops at its next
//! scheduling point and ends the request with `Abort`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use inferground_backend::{
    event_channel, Event, EventStream, Finish, GenRequest, GrammarHandle, ModelBackend, ReqHandle,
    Reject, RequestId, Sampling, TokenLogprob, Usage,
};

use super::codec::TokenDecoder;
use super::stop::{StopOut, StopStrings};
use super::App;

/// Everything the frontend derived from an API request.
pub(crate) struct GenParams {
    pub input_ids: Vec<u32>,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
    pub sampling: Sampling,
    pub logprobs: Option<u8>,
    pub grammar: Option<GrammarHandle>,
    pub skip_special_tokens: bool,
    pub no_stop_trim: bool,
    pub cache_salt: Option<String>,
    /// The DP rank the request asked for (`routed_dp_rank`, already checked
    /// against the rank count); `None`: the router picks.
    pub routed_dp_rank: Option<u16>,
    /// Image inputs whose token ranges index `input_ids`.
    pub mm: Vec<inferground_backend::MmInput>,
}

/// How a generation ended, in API terms.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FinishOut {
    /// Stop token or stop string (`matched` = the token id or the string).
    Stop(Option<serde_json::Value>),
    Length,
    Abort,
    Error(String),
}

impl FinishOut {
    pub fn openai(&self) -> &'static str {
        match self {
            FinishOut::Stop(_) => "stop",
            FinishOut::Length => "length",
            FinishOut::Abort => "abort",
            FinishOut::Error(_) => "error",
        }
    }
}

/// Logprob of one emitted token, with decoded strings.
#[derive(Debug, Clone)]
pub(crate) struct LpEntry {
    pub token: String,
    pub logprob: f32,
    pub top: Vec<(String, f32)>,
}

/// One unit of output.
pub(crate) enum Step {
    Text { delta: String, logprobs: Vec<LpEntry> },
    /// `tail` is text flushed together with the end (emit it before ending);
    /// `logprobs` holds the entries that arrive with the end: those of the
    /// last tokens when a stop string ended the request, or the stop token's
    /// when the backend counts it as output.
    Done { tail: String, logprobs: Vec<LpEntry>, finish: FinishOut, usage: Usage },
}

/// Output tokens after the end of the reasoning before a constraint that has
/// not started counts as missing. The matcher sees a step's tokens after the
/// client does, and never those of the last step, so a short answer proves
/// nothing.
const CONSTRAINT_LAG_TOKENS: u32 = 32;

/// How many of the latest token ids a warning shows.
const CONSTRAINT_TRACE_TOKENS: usize = 32;

/// Checks that a constraint waiting for the end of the reasoning starts when
/// the reasoning parser sees that end.
struct ConstraintWatch {
    started: Arc<AtomicBool>,
    /// The latest token ids, until the parser is in the answer.
    recent: VecDeque<u32>,
    /// Output tokens when the parser reached the answer.
    answer_at: Option<u32>,
}

/// A submitted request.
pub(crate) struct Generation<B: ModelBackend> {
    app: Arc<App<B>>,
    pub id: String,
    handle: ReqHandle,
    stream: EventStream,
    decoder: Box<dyn TokenDecoder>,
    stops: StopStrings,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    finished: bool,
    pub started: Instant,
    pub first_token: Option<Instant>,
    last_token: Option<Instant>,
    with_logprobs: bool,
    /// The DP router's count of this request (released at the end, or on
    /// drop: completion, cancel, disconnect, error, a refused submit).
    lease: Option<inferground_cache::router::RankLease>,
    /// The DP rank the router picked (`None`: one rank, the backend chose).
    pub routed_rank: Option<u16>,
    /// The prompt and cache salt the router keyed the lease on, kept until the
    /// first tokens: a backend that moved the request (`EventSink::set_rank`) has
    /// the router re-key it then.
    route_key: Option<(Vec<u32>, Option<String>)>,
    watch: Option<ConstraintWatch>,
    /// The rank the router counts this request on after a move (tests).
    pub(crate) counted_rank: Option<u16>,
}

/// Map a backend rejection to (HTTP status, message).
pub(crate) fn reject_status(r: &Reject) -> (u16, String) {
    match r {
        Reject::Busy => (503, "server is overloaded or unavailable; retry later".into()),
        Reject::Invalid(m) => (400, m.clone()),
        Reject::TooLong { max } => (400, format!("prompt is too long; this model accepts at most {max} prompt tokens")),
    }
}

impl<B: ModelBackend> Generation<B> {
    /// Submit to the backend.
    pub fn start(app: &Arc<App<B>>, id: String, p: GenParams) -> Result<Self, Reject> {
        if app.draining.load(Ordering::SeqCst) {
            return Err(Reject::Busy);
        }
        let prompt_tokens = p.input_ids.len() as u32;
        let decoder = app.format.codec.decoder(&p.input_ids, p.skip_special_tokens);
        let rid = RequestId(app.next_rid.fetch_add(1, Ordering::Relaxed));
        let lease = app.route(&p.input_ids, p.cache_salt.as_deref(), p.routed_dp_rank);
        let routed_rank = lease.as_ref().map(|l| l.rank());
        let route_key = lease.as_ref().map(|_| (p.input_ids.clone(), p.cache_salt.clone()));
        let (sink, stream) = event_channel(0);
        let watch = p
            .grammar
            .as_ref()
            .and_then(|g| g.started())
            .map(|started| ConstraintWatch { started, recent: VecDeque::new(), answer_at: None });
        let req = GenRequest {
            rid,
            input_ids: p.input_ids,
            mm: p.mm,
            max_new_tokens: p.max_new_tokens,
            min_new_tokens: p.min_new_tokens,
            stop_token_ids: p.stop_token_ids,
            sampling: p.sampling,
            logprobs: p.logprobs,
            grammar: p.grammar,
            routed_rank,
            cache_salt: p.cache_salt,
        };
        let live = app.active.load(Ordering::SeqCst);
        let handle = app.backend.submit(req, sink).inspect_err(|r| {
            if matches!(r, Reject::Busy) {
                app.admission.busy(live);
            }
        })?;
        app.admission.admitted(live);
        app.active.fetch_add(1, Ordering::SeqCst);
        app.inflight.lock().unwrap_or_else(|e| e.into_inner()).insert(id.clone(), handle);
        app.metrics.prompt_tokens.add(prompt_tokens as u64);
        Ok(Self {
            app: app.clone(),
            id,
            handle,
            stream,
            decoder,
            stops: StopStrings::new(p.stop_strings, p.no_stop_trim),
            prompt_tokens,
            completion_tokens: 0,
            cached_tokens: 0,
            finished: false,
            started: Instant::now(),
            first_token: None,
            last_token: None,
            with_logprobs: p.logprobs.is_some(),
            lease,
            routed_rank,
            route_key,
            watch,
            counted_rank: routed_rank,
        })
    }

    /// The backend handle (tests cancel through it, as /abort_request does).
    #[cfg(test)]
    pub(crate) fn handle(&self) -> ReqHandle {
        self.handle
    }

    fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            cached_tokens: self.cached_tokens,
            spec_verify_steps: 0,
            spec_accepted_tokens: 0,
        }
    }

    fn tok_str(&self, id: u32) -> String {
        self.app.format.codec.decode(&[id], false).unwrap_or_default()
    }

    /// Next output unit; `None` after `Done` was returned.
    pub async fn next(&mut self) -> Option<Step> {
        if self.finished {
            return None;
        }
        loop {
            let Some(ev) = self.stream.recv().await else {
                // Stream closed without End (cannot happen with a correct
                // backend: a dropped sink turns into End{Error}).
                return Some(self.finish(FinishOut::Error("backend stream closed".into()), None));
            };
            match ev {
                Event::Tokens { ids, logprobs, cached_tokens } => {
                    if let Some(c) = cached_tokens {
                        self.cached_tokens = c;
                    }
                    let (out, kept) = match self.take_text(&ids) {
                        Ok(x) => x,
                        Err(e) => {
                            self.count_output(ids.len());
                            return Some(self.finish(FinishOut::Error(format!("detokenize: {e}")), None));
                        }
                    };
                    self.count_output(kept);
                    if let Some(w) = self.watch.as_mut().filter(|w| w.answer_at.is_none()) {
                        w.recent.extend(&ids[..kept]);
                        let old = w.recent.len().saturating_sub(CONSTRAINT_TRACE_TOKENS);
                        w.recent.drain(..old);
                    }
                    let lps = match (self.with_logprobs, logprobs) {
                        (true, Some(lp)) => self.decode_logprobs(&lp[..kept.min(lp.len())]),
                        _ => Vec::new(),
                    };
                    match out {
                        StopOut::Hit { emit, matched } => {
                            self.app.backend.cancel(self.handle);
                            let fin = FinishOut::Stop(Some(serde_json::Value::String(matched)));
                            return Some(self.finish_with(fin, Some(emit), lps));
                        }
                        StopOut::Text(emit) => {
                            if !emit.is_empty() || !lps.is_empty() {
                                return Some(Step::Text { delta: emit, logprobs: lps });
                            }
                        }
                    }
                }
                Event::End { finish, usage } => {
                    let tail = self.decoder.finish().unwrap_or_default();
                    let rest = match self.stops.finish(&tail) {
                        StopOut::Hit { emit, matched } => {
                            return Some(self.finish(FinishOut::Stop(Some(serde_json::Value::String(matched))), Some(emit)));
                        }
                        StopOut::Text(rest) => rest,
                    };
                    if usage.cached_tokens > 0 {
                        self.cached_tokens = usage.cached_tokens;
                    }
                    let mut stop_lp = Vec::new();
                    if matches!(finish, Finish::Stop(_)) && self.app.backend.counts_stop_token() {
                        self.count_output(1);
                        if self.with_logprobs {
                            stop_lp = self.decode_logprobs(self.stream.take_stop_logprob().as_slice());
                        }
                    }
                    let fin = match finish {
                        Finish::Length => FinishOut::Length,
                        Finish::Stop(id) => FinishOut::Stop(Some(serde_json::Value::from(id))),
                        Finish::Abort => match self.app.backend_failure.get() {
                            Some(why) => FinishOut::Error(format!("backend failed: {why}")),
                            None => FinishOut::Abort,
                        },
                        Finish::Error(e) => FinishOut::Error(e),
                    };
                    return Some(self.finish_with(fin, Some(rest), stop_lp));
                }
            }
        }
    }

    /// Call after each [`next`](Self::next) with whether the reasoning parser
    /// has reached the answer. Once the request is over, an answer whose
    /// constraint never started is counted and logged with the token ids that
    /// ended the reasoning.
    pub fn check_constraint(&mut self, answering: bool) {
        let Some(w) = &mut self.watch else { return };
        if answering && w.answer_at.is_none() {
            w.answer_at = Some(self.completion_tokens);
        }
        if !self.finished || w.started.load(Ordering::Relaxed) {
            return;
        }
        let Some(answer) = w.answer_at.map(|at| self.completion_tokens - at) else { return };
        if answer >= CONSTRAINT_LAG_TOKENS {
            self.app.metrics.constraint_not_started.add(1);
            eprintln!(
                "inferground: WARN: request {}: the reasoning ended but the format constraint never started; \
                 {answer} answer tokens are unconstrained; token ids up to the end of the reasoning: {:?}",
                self.id, w.recent
            );
        }
        self.watch = None;
    }

    /// Detokenize `ids` and match the stop strings. Also returns how many of the
    /// ids are output: all of them, or, when a stop string completed, the ones
    /// up to the token that completed it (one step may yield more after it).
    fn take_text(&mut self, ids: &[u32]) -> anyhow::Result<(StopOut, usize)> {
        if self.stops.is_empty() {
            let text = self.decoder.push(ids)?;
            return Ok((self.stops.push(&text), ids.len()));
        }
        let mut text = String::new();
        for (i, id) in ids.iter().enumerate() {
            let piece = self.decoder.push(std::slice::from_ref(id))?;
            match self.stops.push(&piece) {
                StopOut::Text(t) => text.push_str(&t),
                StopOut::Hit { emit, matched } => {
                    text.push_str(&emit);
                    return Ok((StopOut::Hit { emit: text, matched }, i + 1));
                }
            }
        }
        Ok((StopOut::Text(text), ids.len()))
    }

    /// Account for `n` output tokens that just arrived.
    fn count_output(&mut self, n: usize) {
        let now = Instant::now();
        match self.first_token {
            None => {
                self.follow_rank();
                self.first_token = Some(now);
                self.app.metrics.ttft.observe(now.duration_since(self.started).as_secs_f64());
            }
            Some(_) => {
                if let Some(last) = self.last_token {
                    let per = now.duration_since(last).as_secs_f64() / n.max(1) as f64;
                    self.app.metrics.itl.observe(per);
                }
            }
        }
        self.last_token = Some(now);
        self.completion_tokens += n as u32;
        self.app.metrics.generation_tokens.add(n as u64);
    }

    fn finish(&mut self, fin: FinishOut, text: Option<String>) -> Step {
        self.finish_with(fin, text, Vec::new())
    }

    /// [`finish`](Self::finish) with the logprob entries not sent yet: the stop token's, or
    /// those of the tokens that completed a stop string.
    fn finish_with(&mut self, fin: FinishOut, text: Option<String>, logprobs: Vec<LpEntry>) -> Step {
        self.finished = true;
        // The request is over on the backend: give the rank's count back now,
        // not when the response writer drops the generation.
        self.lease = None;
        self.release();
        if matches!(fin, FinishOut::Abort) {
            self.app.metrics.aborted.add(1);
        }
        self.app.metrics.e2e.observe(self.started.elapsed().as_secs_f64());
        if let (Some(first), Some(last)) = (self.first_token, self.last_token) {
            if self.completion_tokens > 1 {
                let per = last.duration_since(first).as_secs_f64() / (self.completion_tokens - 1) as f64;
                self.app.metrics.tpot.observe(per);
            }
        }
        Step::Done { tail: text.unwrap_or_default(), logprobs, finish: fin, usage: self.usage() }
    }

    fn decode_logprobs(&self, lp: &[TokenLogprob]) -> Vec<LpEntry> {
        lp.iter()
            .map(|l| LpEntry {
                token: self.tok_str(l.token),
                logprob: l.logprob,
                top: l.top.iter().map(|(t, p)| (self.tok_str(*t), *p)).collect(),
            })
            .collect()
    }

    /// At the first tokens: when the backend ran the request on another rank
    /// than the router picked, move the router's count and prefix there (once).
    fn follow_rank(&mut self) {
        let Some((input_ids, cache_salt)) = self.route_key.take() else { return };
        let Some(to) = self.stream.rank() else { return };
        if self.lease.as_ref().is_none_or(|l| l.rank() == to) {
            return;
        }
        let Some(lease) = self.lease.take() else { return };
        let lease = self.app.reassign(lease, &input_ids, cache_salt.as_deref(), to);
        self.counted_rank = Some(lease.rank());
        self.lease = Some(lease);
    }

    fn release(&mut self) {
        self.app.inflight.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id);
    }
}

impl<B: ModelBackend> Drop for Generation<B> {
    fn drop(&mut self) {
        if !self.finished {
            // Client went away (or the handler errored): cancel.
            self.app.backend.cancel(self.handle);
            self.app.metrics.disconnected.add(1);
            self.release();
        }
        self.app.active.fetch_sub(1, Ordering::SeqCst);
    }
}
