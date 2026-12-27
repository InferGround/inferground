//! The per-rank serving loop of one DSV41F worker.
//!
//! The engine keeps its own rank-local scheduler (`DecodeScheduler`) and DP8
//! group votes; this loop only turns the closed-loop driver
//! of `closed_loop_batch_probe.rs` (`run_cycle`) into a service:
//!
//! - requests arrive at any time over IPC instead of from a plan file;
//! - every rank keeps stepping while any rank of the group has work (ranks
//!   without rows run placeholders inside `RankEngine::step`, as today);
//! - when the whole group is idle every rank blocks on its inbox; the frontend
//!   broadcasts `Wake` on each submission so idle ranks rejoin the vote;
//! - stop ids, `min_new_tokens`, `max_new_tokens` and cancellation are applied
//!   between steps, and `End` is sent only once the engine released the slot;
//! - shutdown is agreed by the whole group, so no rank leaves a collective
//!   its peers are still waiting in;
//! - a step with grammar-constrained rows runs in two phases: the engine
//!   proposes its drafts (`step_begin`), the loop sends them as `Drafts` and
//!   waits for the matching `Mask` frame (the bitmaps are in the shared mask
//!   region), keeping every other inbox message for after the step, then the
//!   engine finishes the step under the masks (`step_finish`).
//!
//! The loop is generic over [`RankEngine`]; the real adapter around
//! `DecodeScheduler` + `NativeDecodeBatch` lives in ds41f-cli after the
//! optimization line freezes. The CPU mock below drives the loop in tests.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant};

use inferground_backend::{Finish, RequestId, TokenLogprob, Usage};

use crate::ipc::{MaskRow, RankLoad, ToFrontend, ToWorker, WorkerRequest};
use crate::mask_buffer::WorkerMasks;
use crate::stop::StopRule;

/// What one lockstep scheduling point produced on this rank.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct StepOutput {
    /// New tokens per request, in order (several per request under DSpark).
    pub emitted: Vec<(RequestId, Vec<u32>)>,
    /// Requests whose slot and KV were released in this step.
    pub retired: Vec<RequestId>,
    /// Logprobs of `emitted`, one entry per token, for requests that asked
    /// for them; requests without logprobs are absent.
    pub logprobs: Vec<(RequestId, Vec<TokenLogprob>)>,
    /// Requests the engine could not serve in this step (for example their logit processors
    /// failed to plan): they end with this error when retired; the rank keeps serving.
    pub failed: Vec<(RequestId, String)>,
}

/// The constrained rows of a step and their draft tokens (empty without
/// speculation or at prefill), as `step_begin` proposes them.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DraftRequest {
    pub rows: Vec<(RequestId, Vec<u32>)>,
}

/// The masks of a two-phase step.
pub struct StepMasks<'a> {
    /// One row per constrained request of the step.
    pub rows: &'a [MaskRow],
    /// The rank's mask region (rows of `words` words).
    pub bitmap: &'a [u32],
    pub words: usize,
}

impl StepMasks<'_> {
    pub fn get(&self, rid: RequestId) -> Option<&MaskRow> {
        self.rows.iter().find(|row| row.rid == rid)
    }

    /// Bitmap row `row` of the region.
    pub fn row(&self, row: usize) -> Option<&[u32]> {
        self.bitmap.get(row * self.words..(row + 1) * self.words)
    }
}

/// One rank of the engine, as the serving loop sees it.
pub trait RankEngine {
    fn rank(&self) -> u16;
    fn world(&self) -> usize;
    /// Group collective: the number of ranks passing `true`. Every rank calls
    /// it at the same point of the same iteration.
    fn group_count(&mut self, flag: bool) -> Result<usize, String>;
    /// Queue an admitted request; matches the rank's cache tree and returns
    /// the number of prompt tokens served from the cache.
    fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String>;
    /// Retire a request at its next scheduling point. Returns `true` when the
    /// request was still queued and is already gone (no step needed).
    fn finish_early(&mut self, rid: RequestId) -> bool;
    /// This rank holds queued or running requests (including ones awaiting
    /// retirement).
    fn has_unfinished(&self) -> bool;
    /// One lockstep scheduling point of the whole group.
    fn step(&mut self) -> Result<StepOutput, String>;
    fn load(&self) -> RankLoad;
    /// Drop the rank's cached prefixes of the device tier, the host tier or both
    /// (`/flush_cache`); only called while the rank holds no request. Engines without a prefix
    /// cache keep the default (nothing on the device; no host tier).
    fn flush_cache(&mut self, _device: bool, host: bool) -> Result<(), String> {
        if host {
            return Err("this engine has no host cache tier".into());
        }
        Ok(())
    }
    /// Retire the prefix cache's finished copies (every loop iteration, idle or not); returns
    /// the copies still in flight. Engines without a host tier keep the default.
    fn cache_tick(&mut self) -> Result<usize, String> {
        Ok(0)
    }
    /// The whole group runs no step this iteration (no rank holds a request); called on every
    /// idle iteration, before the drain vote. Work an engine left in flight past its last
    /// dispatch (a draft step whose readback is deferred) completes here. Engines with nothing
    /// deferred keep the default.
    fn idle(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// The prefix cache's counters (`None` without a cache).
    fn cache_counters(&self) -> Option<crate::ipc::CacheTierCounters> {
        None
    }
    /// Two-phase step. Starts the scheduling point; returns the rows
    /// that need grammar masks, or `None` when this step has none, in which
    /// case the loop calls [`step`](Self::step) to run it. Engines without
    /// grammar support keep the default (always `None`). Between this call
    /// and `step_finish` the loop may call `finish_early`.
    fn step_begin(&mut self) -> Result<Option<DraftRequest>, String> {
        Ok(None)
    }
    /// Completes the step `step_begin` started, under `masks` (one row per
    /// request of the `DraftRequest`). A row with `accepted == false` was
    /// ended by the frontend: nothing may be committed for it.
    fn step_finish(&mut self, _masks: &StepMasks<'_>) -> Result<StepOutput, String> {
        Err("this engine does not support grammar masks".into())
    }
    /// Diagnostics: how long the loop waited for the masks of the step `step_begin`
    /// started, told before `step_finish`. Engines without a step log keep the default.
    fn note_mask_wait(&mut self, _waited: Duration) {}
    /// Whether the step `step_begin` started takes its masks late
    /// ([`step_finish_late`](Self::step_finish_late)). Engines that need them before any device
    /// work keep the default.
    fn masks_late(&self) -> bool {
        false
    }
    /// Completes the step `step_begin` started, as `step_finish` does, but calls `wait` for the
    /// masks (rows of `bitmap`, `words` words each) only once it has enqueued the device work that
    /// does not need them, so the wait overlaps it; the engine reports the wait in its own step
    /// log. Called instead of waiting and `step_finish` when `masks_late` says so.
    fn step_finish_late(
        &mut self,
        wait: &mut dyn FnMut() -> Result<Vec<MaskRow>, String>,
        bitmap: &[u32],
        words: usize,
    ) -> Result<StepOutput, String> {
        let rows = wait()?;
        self.step_finish(&StepMasks { rows: &rows, bitmap, words })
    }
}

/// Loop timing.
#[derive(Debug, Clone, Copy)]
pub struct LoopConfig {
    /// Fallback re-vote interval of an idle group (a missed `Wake` costs at
    /// most this much latency).
    pub idle_poll: Duration,
    /// Load report interval.
    pub load_every: Duration,
    /// Longest wait for the `Mask` of a step before the rank fails.
    pub mask_timeout: Duration,
}

impl Default for LoopConfig {
    fn default() -> Self {
        Self { idle_poll: Duration::from_millis(50), load_every: Duration::from_millis(100), mask_timeout: Duration::from_secs(60) }
    }
}

struct Active {
    rule: StopRule,
    prompt: u32,
    cached: u32,
    generated: u32,
    /// The first `Tokens` message (which reports the cache hit) was sent.
    reported: bool,
    finish: Option<Finish>,
    /// The logprob entry of the stop token that finished the request (requests with logprobs).
    stop_logprob: Option<TokenLogprob>,
}

struct LoopState<'a> {
    out: &'a Sender<ToFrontend>,
    active: HashMap<RequestId, Active>,
    drain_deadline: Option<Instant>,
}

impl LoopState<'_> {
    fn send(&self, message: ToFrontend) {
        // The frontend owns the receiving end; if it is gone the inbox also
        // disconnects and the loop shuts down on its own.
        let _ = self.out.send(message);
    }

    fn end(&mut self, rid: RequestId, finish: Finish) {
        if let Some(active) = self.active.remove(&rid) {
            let usage = Usage {
                prompt_tokens: active.prompt,
                completion_tokens: active.generated,
                cached_tokens: active.cached,
                ..Usage::default()
            };
            let stop_logprob = if matches!(finish, Finish::Stop(_)) { active.stop_logprob } else { None };
            self.send(ToFrontend::End { rid, finish: finish.into(), usage, stop_logprob });
        }
    }

    fn handle<E: RankEngine>(&mut self, engine: &mut E, message: ToWorker) {
        match message {
            ToWorker::Submit(request) => {
                let rid = request.rid;
                if self.active.contains_key(&rid) {
                    let usage = Usage::default();
                    let finish = Finish::Error("duplicate request id".into()).into();
                    self.send(ToFrontend::End { rid, finish, usage, stop_logprob: None });
                    return;
                }
                if self.drain_deadline.is_some() {
                    let usage = Usage::default();
                    let finish = Finish::Error("worker is shutting down".into()).into();
                    self.send(ToFrontend::End { rid, finish, usage, stop_logprob: None });
                    return;
                }
                let active = Active {
                    rule: StopRule::new(request.stop_token_ids.iter().copied(), request.min_new_tokens, request.max_new_tokens),
                    prompt: request.input_ids.len() as u32,
                    cached: 0,
                    generated: 0,
                    reported: false,
                    finish: None,
                    stop_logprob: None,
                };
                self.active.insert(rid, active);
                match engine.submit(&request) {
                    Ok(cached) => self.active.get_mut(&rid).expect("inserted").cached = cached,
                    Err(error) => self.end(rid, Finish::Error(error)),
                }
            }
            ToWorker::Cancel(rid) => self.finish(engine, rid, Finish::Abort),
            ToWorker::Wake => {}
            // Masks are only read by a step waiting for them (`wait_mask`).
            ToWorker::Mask { .. } => {}
            ToWorker::Shutdown { drain_ms } => {
                let deadline = Instant::now() + Duration::from_millis(drain_ms);
                self.drain_deadline = Some(self.drain_deadline.map_or(deadline, |d| d.min(deadline)));
            }
            ToWorker::Flush { id, device, host } => {
                // SGLang semantics: only an idle rank flushes; the frontend asks again.
                let error = if !self.active.is_empty() || engine.has_unfinished() {
                    Some(format!("{}: {} requests on the rank", inferground_backend::FLUSH_BUSY_PREFIX, self.active.len()))
                } else {
                    engine.flush_cache(device, host).err()
                };
                self.send(ToFrontend::Flushed { rank: engine.rank(), id, error });
            }
        }
    }

    /// Record a finish and ask the engine to retire the request.
    fn finish<E: RankEngine>(&mut self, engine: &mut E, rid: RequestId, finish: Finish) {
        let Some(active) = self.active.get_mut(&rid) else { return };
        if active.finish.is_some() {
            return;
        }
        active.finish = Some(finish.clone());
        if engine.finish_early(rid) {
            self.end(rid, finish);
        }
    }

    fn absorb<E: RankEngine>(&mut self, engine: &mut E, output: StepOutput) {
        for (rid, reason) in output.failed {
            if let Some(active) = self.active.get_mut(&rid) {
                active.finish = Some(Finish::Error(reason));
            }
        }
        let mut logprobs: HashMap<RequestId, Vec<TokenLogprob>> = output.logprobs.into_iter().collect();
        for (rid, ids) in output.emitted {
            let Some(active) = self.active.get_mut(&rid) else { continue };
            if active.finish.is_some() {
                // Tokens produced after a stop, cancel or length finish.
                continue;
            }
            let accepted = active.rule.accept(active.generated, &ids);
            active.generated += accepted.consumed as u32;
            let step_logprobs = logprobs.remove(&rid);
            if let Some(Finish::Stop(stop)) = accepted.finish {
                // The stop token follows the shown tokens; its entry goes with `End`.
                let entry = step_logprobs.as_ref().and_then(|l| l.get(accepted.emit)).filter(|e| e.token == stop);
                active.stop_logprob = entry.cloned();
            }
            if accepted.emit != 0 {
                let ids = ids[..accepted.emit].to_vec();
                let cached_tokens = (!active.reported).then_some(active.cached);
                active.reported = true;
                // One entry per shown token, or none at all.
                let logprobs = step_logprobs.filter(|l| l.len() >= ids.len()).map(|mut l| {
                    l.truncate(ids.len());
                    l
                });
                self.send(ToFrontend::Tokens { rid, ids, cached_tokens, logprobs });
            }
            if let Some(finish) = accepted.finish {
                self.finish(engine, rid, finish);
            }
        }
        for rid in output.retired {
            let finish = self.active.get(&rid).and_then(|active| active.finish.clone()).unwrap_or(Finish::Length);
            self.end(rid, finish);
        }
    }

    fn fail(&mut self, rank: u16, reason: String) {
        self.send(ToFrontend::Failed { rank, reason: reason.clone() });
        let rids: Vec<_> = self.active.keys().copied().collect();
        for rid in rids {
            self.end(rid, Finish::Error(reason.clone()));
        }
    }
}

/// Wait for the `Mask` of `step`, keeping every other message in `deferred`
/// (in arrival order) for after the step.
fn wait_mask(
    inbox: &Receiver<ToWorker>,
    step: u64,
    deferred: &mut VecDeque<ToWorker>,
    timeout: Duration,
) -> Result<Vec<MaskRow>, String> {
    let deadline = Instant::now() + timeout;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match inbox.recv_timeout(left) {
            Ok(ToWorker::Mask { step: got, rows }) if got == step => return Ok(rows),
            Ok(ToWorker::Mask { step: got, .. }) => {
                return Err(format!("grammar masks of step {got} while waiting for step {step}"))
            }
            Ok(message) => deferred.push_back(message),
            Err(RecvTimeoutError::Timeout) => {
                return Err(format!("no grammar masks for step {step} within {} s", timeout.as_secs()))
            }
            Err(RecvTimeoutError::Disconnected) => return Err("the frontend left while a step waited for grammar masks".into()),
        }
    }
}

/// Run the serving loop until the group agrees to shut down. Returns `Err`
/// after reporting `Failed` and ending every request with an error. `masks`
/// is this rank's view of the shared mask buffer (required by engines that
/// return drafts from `step_begin`).
pub fn run<E: RankEngine>(
    engine: &mut E,
    inbox: &Receiver<ToWorker>,
    out: &Sender<ToFrontend>,
    config: LoopConfig,
    masks: Option<&WorkerMasks>,
) -> Result<(), String> {
    let mut state = LoopState { out, active: HashMap::new(), drain_deadline: None };
    let rank = engine.rank();
    let world = engine.world();
    state.send(ToFrontend::Ready { rank });
    let mut last_load = Instant::now();
    // Messages that arrived while a step waited for its masks.
    let mut deferred = VecDeque::new();
    let mut steps = 0u64;
    let result = (|| -> Result<(), String> {
        loop {
            while let Some(message) = deferred.pop_front() {
                state.handle(engine, message);
            }
            loop {
                match inbox.try_recv() {
                    Ok(message) => state.handle(engine, message),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        state.handle(engine, ToWorker::Shutdown { drain_ms: 0 });
                        break;
                    }
                }
            }
            if state.drain_deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                let rids: Vec<_> = state.active.keys().copied().collect();
                for rid in rids {
                    state.finish(engine, rid, Finish::Abort);
                }
            }
            if last_load.elapsed() >= config.load_every {
                state.send(ToFrontend::Load { rank, load: engine.load() });
                if let Some(counters) = engine.cache_counters() {
                    state.send(ToFrontend::CacheStats { rank, counters });
                }
                last_load = Instant::now();
            }
            // Host-tier copies retire here too while the group idles (a flush waits for them).
            let copies = engine.cache_tick()?;
            if engine.group_count(engine.has_unfinished())? != 0 {
                steps += 1;
                let output = match engine.step_begin()? {
                    None => engine.step()?,
                    Some(drafts) if engine.masks_late() => {
                        let masks = masks.ok_or("the engine asked for grammar masks but this worker has no mask buffer")?;
                        state.send(ToFrontend::Drafts { step: steps, rows: drafts.rows });
                        let mut refused = Vec::new();
                        let mut wait = || -> Result<Vec<MaskRow>, String> {
                            let rows = wait_mask(inbox, steps, &mut deferred, config.mask_timeout)?;
                            refused.extend(rows.iter().filter(|row| !row.accepted).map(|row| row.rid));
                            Ok(rows)
                        };
                        let output = engine.step_finish_late(&mut wait, masks.region(), masks.words())?;
                        for rid in refused {
                            // The frontend already ended it; the step committed nothing for it.
                            state.finish(engine, rid, Finish::Error("grammar rejected the request".into()));
                        }
                        output
                    }
                    Some(drafts) => {
                        let masks = masks.ok_or("the engine asked for grammar masks but this worker has no mask buffer")?;
                        let asked = Instant::now();
                        state.send(ToFrontend::Drafts { step: steps, rows: drafts.rows });
                        let rows = wait_mask(inbox, steps, &mut deferred, config.mask_timeout)?;
                        engine.note_mask_wait(asked.elapsed());
                        for row in rows.iter().filter(|row| !row.accepted) {
                            // The frontend already ended it; this releases the slot.
                            state.finish(engine, row.rid, Finish::Error("grammar rejected the request".into()));
                        }
                        engine.step_finish(&StepMasks { rows: &rows, bitmap: masks.region(), words: masks.words() })?
                    }
                };
                state.absorb(engine, output);
                continue;
            }
            // The whole group is idle: deferred engine work completes first (`RankEngine::idle`).
            engine.idle()?;
            // Leave only if every rank was told to.
            if engine.group_count(state.drain_deadline.is_some())? == world {
                return Ok(());
            }
            let poll = if copies > 0 { config.idle_poll.min(Duration::from_millis(2)) } else { config.idle_poll };
            match inbox.recv_timeout(poll) {
                Ok(message) => state.handle(engine, message),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => state.handle(engine, ToWorker::Shutdown { drain_ms: 0 }),
            }
        }
    })();
    if let Err(reason) = &result {
        state.fail(rank, reason.clone());
    }
    result
}

/// Drive [`run`] over one frontend connection: a reader thread turns frames
/// into the inbox (end of stream = frontend gone = shutdown), a writer thread
/// sends the loop's messages, so the step loop never blocks on the socket.
pub fn serve_connection<E: RankEngine>(
    stream: std::os::unix::net::UnixStream,
    engine: &mut E,
    config: LoopConfig,
    masks: Option<&WorkerMasks>,
) -> Result<(), String> {
    use std::sync::mpsc::channel;
    let mut reader = stream.try_clone().map_err(|error| format!("IPC clone: {error}"))?;
    let mut writer = stream;
    let (inbox_tx, inbox) = channel();
    let (out, outbox) = channel::<ToFrontend>();
    std::thread::Builder::new()
        .name("dsv41f-ipc-read".into())
        .spawn(move || {
            loop {
                match crate::ipc::read_frame::<_, ToWorker>(&mut reader) {
                    Ok(Some(message)) => {
                        if inbox_tx.send(message).is_err() {
                            break;
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                        eprintln!("dsv41f worker: the frontend sent a message that cannot be read: {error}");
                        break;
                    }
                    Ok(None) | Err(_) => break,
                }
            }
        })
        .map_err(|error| format!("IPC reader thread: {error}"))?;
    let writer_thread = std::thread::Builder::new()
        .name("dsv41f-ipc-write".into())
        .spawn(move || {
            for message in outbox {
                if crate::ipc::write_frame(&mut writer, &message).is_err() {
                    break;
                }
            }
        })
        .map_err(|error| format!("IPC writer thread: {error}"))?;
    let result = run(engine, &inbox, &out, config, masks);
    drop(out);
    let _ = writer_thread.join();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_engine::{token, Group, GroupHandle, MockEngine, EOS, WORLD};
    use inferground_backend::Sampling;
    use std::collections::BTreeMap;
    use std::sync::mpsc::channel;
    use std::thread;

    struct Harness {
        inboxes: Vec<Sender<ToWorker>>,
        events: Receiver<ToFrontend>,
        workers: Vec<thread::JoinHandle<Result<(), String>>>,
    }

    fn start(fail: Option<(u16, u64)>) -> Harness {
        let group = Group::new();
        let (events_tx, events) = channel();
        let mut inboxes = Vec::new();
        let mut workers = Vec::new();
        for rank in 0..WORLD as u16 {
            let (tx, rx) = channel();
            inboxes.push(tx);
            let out = events_tx.clone();
            let group = group.clone();
            let fail_at_step = fail.filter(|f| f.0 == rank).map(|f| f.1);
            workers.push(thread::spawn(move || {
                let mut engine = MockEngine::new(rank, GroupHandle::Local(group), fail_at_step);
                let config =
                    LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
                run(&mut engine, &rx, &out, config, None)
            }));
        }
        Harness { inboxes, events, workers }
    }

    impl Harness {
        fn submit(&self, rid: u64, max_new: u32) {
            let request = WorkerRequest {
                rid: RequestId(rid),
                input_ids: vec![3; 16],
                max_new_tokens: max_new,
                min_new_tokens: 0,
                stop_token_ids: vec![EOS],
                sampling: Sampling::GREEDY,
                logprobs: None,
                cache_salt: rid.is_multiple_of(2).then(|| "tenant".to_string()),
                grammar: false,
                images: Vec::new(),
            };
            self.inboxes[(rid % WORLD as u64) as usize].send(ToWorker::Submit(request)).unwrap();
            for inbox in &self.inboxes {
                inbox.send(ToWorker::Wake).unwrap();
            }
        }

        fn collect(&self, ends: usize) -> (BTreeMap<u64, Vec<u32>>, BTreeMap<u64, Finish>) {
            let (mut tokens, mut finishes) = (BTreeMap::new(), BTreeMap::new());
            while finishes.len() < ends {
                match self.events.recv_timeout(Duration::from_secs(10)).expect("worker event") {
                    ToFrontend::Tokens { rid, ids, cached_tokens, .. } => {
                        assert!(!finishes.contains_key(&rid.0), "tokens after End");
                        let first = !tokens.contains_key(&rid.0);
                        // 16-token prompts never hit (the cache needs more than 144 + 128 tokens).
                        assert_eq!(cached_tokens, if first { Some(0) } else { None });
                        tokens.entry(rid.0).or_insert_with(Vec::new).extend(ids);
                    }
                    ToFrontend::End { rid, finish, usage, .. } => {
                        let finish = Finish::from(finish);
                        assert!(finishes.insert(rid.0, finish.clone()).is_none(), "second End for {rid:?}");
                        let shown = tokens.get(&rid.0).map_or(0, Vec::len) as u32;
                        let stop = u32::from(matches!(finish, Finish::Stop(_)));
                        if !matches!(finish, Finish::Error(_)) {
                            assert_eq!(usage.completion_tokens, shown + stop);
                        }
                    }
                    _ => {}
                }
            }
            (tokens, finishes)
        }

        fn shutdown(self) -> Vec<Result<(), String>> {
            for inbox in &self.inboxes {
                // A rank that already left (failure test) has dropped its inbox.
                let _ = inbox.send(ToWorker::Shutdown { drain_ms: 1000 });
            }
            self.workers.into_iter().map(|w| w.join().unwrap()).collect()
        }
    }

    fn expected(rid: u64, max_new: u32) -> (Vec<u32>, Finish) {
        let mut ids = Vec::new();
        for position in 0..max_new {
            let t = token(rid, position);
            if t == EOS {
                return (ids, Finish::Stop(EOS));
            }
            ids.push(t);
        }
        (ids, Finish::Length)
    }

    #[test]
    fn requests_stream_stop_and_end_once_across_eight_ranks() {
        let harness = start(None);
        let total = 96u64;
        for rid in 0..total {
            harness.submit(rid, 5 + (rid % 23) as u32);
        }
        let (tokens, finishes) = harness.collect(total as usize);
        for rid in 0..total {
            let (ids, finish) = expected(rid, 5 + (rid % 23) as u32);
            assert_eq!(tokens.get(&rid).cloned().unwrap_or_default(), ids, "rid {rid}");
            assert_eq!(finishes[&rid], finish, "rid {rid}");
        }
        assert!(harness.shutdown().iter().all(Result::is_ok));
    }

    #[test]
    fn an_idle_group_wakes_for_late_work_and_cancel_aborts() {
        let harness = start(None);
        harness.submit(1, 4);
        harness.collect(1);
        thread::sleep(Duration::from_millis(30));
        // Late work after a fully idle period, plus two long requests on the
        // same rank cancelled mid-flight.
        harness.submit(2, 3);
        harness.submit(3, 100_000);
        harness.submit(11, 100_000);
        thread::sleep(Duration::from_millis(20));
        harness.inboxes[3].send(ToWorker::Cancel(RequestId(3))).unwrap();
        harness.inboxes[3].send(ToWorker::Cancel(RequestId(11))).unwrap();
        let (tokens, finishes) = harness.collect(3);
        assert_eq!(finishes[&2], Finish::Length);
        assert_eq!(finishes[&3], Finish::Abort);
        assert_eq!(finishes[&11], Finish::Abort);
        let shown = tokens.get(&3).cloned().unwrap_or_default();
        assert_eq!(shown, expected(3, shown.len() as u32).0, "cancelled output is a prefix");
        assert!(harness.shutdown().iter().all(Result::is_ok));
    }

    /// One-rank engine with a two-phase step: every running request is
    /// constrained, drafts `[7, 7]`, and takes the legal drafts plus the
    /// smallest token of the next mask row. Logs the calls it gets.
    #[derive(Default)]
    struct TwoPhase {
        running: Vec<RequestId>,
        log: Vec<String>,
        begun: bool,
        /// The mask waits the loop reported, in step order.
        waits: Vec<Duration>,
        /// Takes its masks late (`step_finish_late`; it then times the waits itself).
        late: bool,
    }

    impl RankEngine for TwoPhase {
        fn rank(&self) -> u16 {
            0
        }
        fn world(&self) -> usize {
            1
        }
        fn group_count(&mut self, flag: bool) -> Result<usize, String> {
            Ok(usize::from(flag))
        }
        fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String> {
            self.log.push(format!("submit {}", request.rid));
            self.running.push(request.rid);
            Ok(0)
        }
        fn finish_early(&mut self, rid: RequestId) -> bool {
            self.log.push(format!("finish {rid}"));
            self.running.retain(|&r| r != rid);
            true
        }
        fn has_unfinished(&self) -> bool {
            !self.running.is_empty()
        }
        fn step(&mut self) -> Result<StepOutput, String> {
            Err("the two-phase engine never runs a plain step here".into())
        }
        fn load(&self) -> RankLoad {
            RankLoad::default()
        }
        fn step_begin(&mut self) -> Result<Option<DraftRequest>, String> {
            self.log.push("begin".into());
            self.begun = true;
            Ok(Some(DraftRequest { rows: self.running.iter().map(|&rid| (rid, vec![7, 7])).collect() }))
        }
        fn note_mask_wait(&mut self, waited: Duration) {
            assert!(self.begun, "the wait is told between begin and finish");
            self.log.push("wait".into());
            self.waits.push(waited);
        }
        fn masks_late(&self) -> bool {
            self.late
        }
        fn step_finish_late(
            &mut self,
            wait: &mut dyn FnMut() -> Result<Vec<crate::ipc::MaskRow>, String>,
            bitmap: &[u32],
            words: usize,
        ) -> Result<StepOutput, String> {
            assert!(self.begun, "a late finish follows begin");
            self.log.push("launch".into());
            let asked = Instant::now();
            let rows = wait()?;
            self.waits.push(asked.elapsed());
            self.log.push("masks".into());
            self.step_finish(&StepMasks { rows: &rows, bitmap, words })
        }
        fn step_finish(&mut self, masks: &StepMasks<'_>) -> Result<StepOutput, String> {
            assert!(std::mem::take(&mut self.begun), "finish follows begin");
            self.log.push("finish-step".into());
            let mut output = StepOutput::default();
            for row in masks.rows.iter().filter(|row| row.accepted) {
                let legal = row.legal_draft as usize;
                let bits = masks.row(row.row as usize + legal).expect("row in region");
                let bonus = (0..64).find(|&t| bits[t as usize / 32] & (1 << (t % 32)) != 0).expect("an allowed token");
                let mut ids = vec![7; legal];
                ids.push(bonus);
                output.logprobs.push((row.rid, crate::mock_engine::fake_logprobs(&ids, 0, 2)));
                output.emitted.push((row.rid, ids));
            }
            Ok(output)
        }
    }

    #[test]
    fn a_two_phase_step_waits_for_its_masks_and_keeps_other_messages_in_order() {
        use crate::ipc::MaskRow;
        use crate::mask_buffer::{FrontendMasks, MaskFile, MaskLayout, WorkerMasks};
        let dir = std::env::temp_dir().join(format!("dsv41f-two-phase-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let layout = MaskLayout { ranks: 1, rows_per_rank: 12, words: 2 };
        let file = MaskFile { path: dir.join(crate::mask_buffer::FILE_NAME), layout };
        let mut front = FrontendMasks::create(&file.path, layout).unwrap();
        let view = WorkerMasks::open(&file, 0).unwrap();
        let (inbox_tx, inbox) = channel();
        let (out, events) = channel();
        let worker = thread::spawn(move || {
            let mut engine = TwoPhase::default();
            let config = LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
            let result = run(&mut engine, &inbox, &out, config, Some(&view));
            (result, engine.log, engine.waits)
        });
        let submit = |rid: u64| {
            ToWorker::Submit(WorkerRequest {
                rid: RequestId(rid),
                input_ids: vec![3; 4],
                max_new_tokens: 3,
                min_new_tokens: 0,
                stop_token_ids: vec![EOS],
                sampling: Sampling::GREEDY,
                logprobs: Some(2),
                cache_salt: None,
                grammar: true,
                images: Vec::new(),
            })
        };
        let next = |want: &str| loop {
            let event = events.recv_timeout(Duration::from_secs(10)).expect("event");
            let name = match &event {
                ToFrontend::Drafts { .. } => "drafts",
                ToFrontend::Tokens { .. } => "tokens",
                ToFrontend::End { .. } => "end",
                _ => continue,
            };
            assert_eq!(name, want, "{event:?}");
            return event;
        };
        inbox_tx.send(submit(1)).unwrap();
        let ToFrontend::Drafts { step, rows } = next("drafts") else { unreachable!() };
        assert_eq!((step, rows), (1, vec![(RequestId(1), vec![7, 7])]));
        // While the step waits: a second request and a wake arrive first.
        inbox_tx.send(submit(2)).unwrap();
        inbox_tx.send(ToWorker::Wake).unwrap();
        thread::sleep(Duration::from_millis(30));
        {
            // Row 0 allows 7, row 1 allows 7, row 2 allows only 9.
            let bitmap = front.bitmap_mut();
            bitmap.fill(0);
            bitmap[0] = 1 << 7;
            bitmap[2] = 1 << 7;
            bitmap[4] = 1 << 9;
        }
        let row = MaskRow { rid: RequestId(1), row: 0, legal_draft: 2, accepted: true, terminated: false };
        inbox_tx.send(ToWorker::Mask { step: 1, rows: vec![row] }).unwrap();
        let ToFrontend::Tokens { rid, ids, logprobs, .. } = next("tokens") else { unreachable!() };
        assert_eq!((rid, ids), (RequestId(1), vec![7, 7, 9]));
        assert_eq!(logprobs.map(|l| l.len()), Some(3));
        let ToFrontend::End { rid, finish, .. } = next("end") else { unreachable!() };
        assert_eq!((rid, Finish::from(finish)), (RequestId(1), Finish::Length));
        // Step 2 carries the deferred request; its mask says rejected.
        let ToFrontend::Drafts { step, rows } = next("drafts") else { unreachable!() };
        assert_eq!((step, rows.len()), (2, 1));
        let row = MaskRow { rid: RequestId(2), row: 0, legal_draft: 0, accepted: false, terminated: false };
        inbox_tx.send(ToWorker::Mask { step: 2, rows: vec![row] }).unwrap();
        let ToFrontend::End { rid, finish, .. } = next("end") else { unreachable!() };
        assert_eq!(rid, RequestId(2));
        assert!(matches!(Finish::from(finish), Finish::Error(_)));
        // A mask for the wrong step fails the rank.
        inbox_tx.send(submit(3)).unwrap();
        let ToFrontend::Drafts { step, .. } = next("drafts") else { unreachable!() };
        inbox_tx.send(ToWorker::Mask { step: step + 1, rows: Vec::new() }).unwrap();
        let (result, log, waits) = worker.join().unwrap();
        assert!(result.unwrap_err().contains("while waiting for step"));
        assert_eq!(
            log[..9],
            ["submit 1", "begin", "wait", "finish-step", "finish 1", "submit 2", "begin", "wait", "finish 2"].map(String::from),
            "the submit that arrived during step 1 is handled after it"
        );
        // Step 1's masks came at least 30 ms after its drafts.
        assert!(waits[0] >= Duration::from_millis(30), "{waits:?}");
        drop(front);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An engine that takes its masks late: the loop sends the drafts, the engine starts its step,
    /// and the loop waits for the masks only inside the engine's call. Messages that arrive
    /// meanwhile are handled after the step, a refused request ends with an error after it, and
    /// a mask of the wrong step still fails the rank.
    #[test]
    fn a_late_two_phase_step_starts_before_it_waits_for_its_masks() {
        use crate::ipc::MaskRow;
        use crate::mask_buffer::{FrontendMasks, MaskFile, MaskLayout, WorkerMasks};
        let dir = std::env::temp_dir().join(format!("dsv41f-two-phase-late-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let layout = MaskLayout { ranks: 1, rows_per_rank: 12, words: 2 };
        let file = MaskFile { path: dir.join(crate::mask_buffer::FILE_NAME), layout };
        let mut front = FrontendMasks::create(&file.path, layout).unwrap();
        let view = WorkerMasks::open(&file, 0).unwrap();
        let (inbox_tx, inbox) = channel();
        let (out, events) = channel();
        let worker = thread::spawn(move || {
            let mut engine = TwoPhase { late: true, ..TwoPhase::default() };
            let config = LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
            let result = run(&mut engine, &inbox, &out, config, Some(&view));
            (result, engine.log, engine.waits)
        });
        let submit = |rid: u64| {
            ToWorker::Submit(WorkerRequest {
                rid: RequestId(rid),
                input_ids: vec![3; 4],
                max_new_tokens: 3,
                min_new_tokens: 0,
                stop_token_ids: vec![EOS],
                sampling: Sampling::GREEDY,
                logprobs: Some(2),
                cache_salt: None,
                grammar: true,
                images: Vec::new(),
            })
        };
        let next = |want: &str| loop {
            let event = events.recv_timeout(Duration::from_secs(10)).expect("event");
            let name = match &event {
                ToFrontend::Drafts { .. } => "drafts",
                ToFrontend::Tokens { .. } => "tokens",
                ToFrontend::End { .. } => "end",
                _ => continue,
            };
            assert_eq!(name, want, "{event:?}");
            return event;
        };
        inbox_tx.send(submit(1)).unwrap();
        let ToFrontend::Drafts { step, rows } = next("drafts") else { unreachable!() };
        assert_eq!((step, rows), (1, vec![(RequestId(1), vec![7, 7])]));
        inbox_tx.send(submit(2)).unwrap();
        thread::sleep(Duration::from_millis(30));
        {
            let bitmap = front.bitmap_mut();
            bitmap.fill(0);
            bitmap[0] = 1 << 7;
            bitmap[2] = 1 << 7;
            bitmap[4] = 1 << 9;
        }
        let row = MaskRow { rid: RequestId(1), row: 0, legal_draft: 2, accepted: true, terminated: false };
        inbox_tx.send(ToWorker::Mask { step: 1, rows: vec![row] }).unwrap();
        let ToFrontend::Tokens { rid, ids, .. } = next("tokens") else { unreachable!() };
        assert_eq!((rid, ids), (RequestId(1), vec![7, 7, 9]));
        let ToFrontend::End { rid, finish, .. } = next("end") else { unreachable!() };
        assert_eq!((rid, Finish::from(finish)), (RequestId(1), Finish::Length));
        let ToFrontend::Drafts { step, rows } = next("drafts") else { unreachable!() };
        assert_eq!((step, rows.len()), (2, 1));
        let row = MaskRow { rid: RequestId(2), row: 0, legal_draft: 0, accepted: false, terminated: false };
        inbox_tx.send(ToWorker::Mask { step: 2, rows: vec![row] }).unwrap();
        let ToFrontend::End { rid, finish, .. } = next("end") else { unreachable!() };
        assert_eq!(rid, RequestId(2));
        assert!(matches!(Finish::from(finish), Finish::Error(_)));
        inbox_tx.send(submit(3)).unwrap();
        let ToFrontend::Drafts { step, .. } = next("drafts") else { unreachable!() };
        inbox_tx.send(ToWorker::Mask { step: step + 1, rows: Vec::new() }).unwrap();
        let (result, log, waits) = worker.join().unwrap();
        assert!(result.unwrap_err().contains("while waiting for step"));
        assert_eq!(
            log[..12],
            ["submit 1", "begin", "launch", "masks", "finish-step", "finish 1", "submit 2", "begin", "launch", "masks", "finish-step", "finish 2"]
                .map(String::from),
            "the step starts before its masks; the submit that arrived meanwhile and the refusal come after it"
        );
        assert!(waits[0] >= Duration::from_millis(30), "{waits:?}");
        drop(front);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// One-rank engine whose first step cannot serve request 1 (`failed`, as serve_rank reports
    /// a request whose logit processors failed to plan) and serves request 2. Counts its idle
    /// calls and refuses one while it holds a request.
    #[derive(Default)]
    struct FailsOne {
        running: Vec<RequestId>,
        idles: usize,
    }

    impl RankEngine for FailsOne {
        fn rank(&self) -> u16 {
            0
        }
        fn world(&self) -> usize {
            1
        }
        fn group_count(&mut self, flag: bool) -> Result<usize, String> {
            Ok(usize::from(flag))
        }
        fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String> {
            self.running.push(request.rid);
            Ok(0)
        }
        fn finish_early(&mut self, rid: RequestId) -> bool {
            self.running.retain(|&r| r != rid);
            true
        }
        fn has_unfinished(&self) -> bool {
            !self.running.is_empty()
        }
        fn step(&mut self) -> Result<StepOutput, String> {
            let mut output = StepOutput::default();
            for rid in std::mem::take(&mut self.running) {
                if rid == RequestId(1) {
                    output.emitted.push((rid, vec![11]));
                    output.failed.push((rid, "logit processing: no free penalty slot".into()));
                } else {
                    output.emitted.push((rid, vec![12, 13]));
                }
                output.retired.push(rid);
            }
            Ok(output)
        }
        fn load(&self) -> RankLoad {
            RankLoad::default()
        }
        fn idle(&mut self) -> Result<(), String> {
            if !self.running.is_empty() {
                return Err("idle while the rank holds a request".into());
            }
            self.idles += 1;
            Ok(())
        }
    }

    #[test]
    fn a_request_the_engine_cannot_serve_ends_alone_with_its_error() {
        let (inbox_tx, inbox) = channel();
        let (out, events) = channel();
        let worker = thread::spawn(move || {
            let mut engine = FailsOne::default();
            let config = LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
            run(&mut engine, &inbox, &out, config, None)
        });
        for rid in [1, 2] {
            inbox_tx.send(ToWorker::Submit(WorkerRequest {
                rid: RequestId(rid),
                input_ids: vec![3; 4],
                max_new_tokens: 8,
                min_new_tokens: 0,
                stop_token_ids: vec![EOS],
                sampling: Sampling::GREEDY,
                logprobs: None,
                cache_salt: None,
                grammar: false,
                images: Vec::new(),
            })).unwrap();
        }
        let (mut tokens, mut ends) = (HashMap::new(), HashMap::new());
        while ends.len() < 2 {
            match events.recv_timeout(Duration::from_secs(10)).expect("event") {
                ToFrontend::Tokens { rid, ids, .. } => tokens.entry(rid).or_insert_with(Vec::new).extend(ids),
                ToFrontend::End { rid, finish, .. } => {
                    ends.insert(rid, Finish::from(finish));
                }
                ToFrontend::Failed { reason, .. } => panic!("the rank failed: {reason}"),
                _ => {}
            }
        }
        assert!(matches!(&ends[&RequestId(1)], Finish::Error(reason) if reason.contains("penalty slot")));
        assert!(!tokens.contains_key(&RequestId(1)), "nothing of the failed step is shown");
        assert_eq!(ends[&RequestId(2)], Finish::Length);
        assert_eq!(tokens[&RequestId(2)], vec![12, 13]);
        inbox_tx.send(ToWorker::Shutdown { drain_ms: 100 }).unwrap();
        assert!(worker.join().unwrap().is_ok(), "the rank keeps serving and shuts down cleanly");
    }

    /// The idle hook runs only on iterations where the group runs no step, never while the rank
    /// holds a request, and before the loop leaves.
    #[test]
    fn the_idle_hook_runs_only_while_the_group_idles() {
        let (inbox_tx, inbox) = channel();
        let (out, events) = channel();
        let worker = thread::spawn(move || {
            let mut engine = FailsOne::default();
            let config = LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
            let result = run(&mut engine, &inbox, &out, config, None);
            (result, engine.idles)
        });
        thread::sleep(Duration::from_millis(20));
        inbox_tx.send(ToWorker::Submit(WorkerRequest {
            rid: RequestId(2),
            input_ids: vec![3; 4],
            max_new_tokens: 8,
            min_new_tokens: 0,
            stop_token_ids: vec![EOS],
            sampling: Sampling::GREEDY,
            logprobs: None,
            cache_salt: None,
            grammar: false,
            images: Vec::new(),
        })).unwrap();
        loop {
            match events.recv_timeout(Duration::from_secs(10)).expect("event") {
                ToFrontend::End { rid, .. } => {
                    assert_eq!(rid, RequestId(2));
                    break;
                }
                ToFrontend::Failed { reason, .. } => panic!("the rank failed: {reason}"),
                _ => {}
            }
        }
        inbox_tx.send(ToWorker::Shutdown { drain_ms: 100 }).unwrap();
        let (result, idles) = worker.join().unwrap();
        assert!(result.is_ok(), "{result:?}");
        // Idle before the request and after it (at least the iteration that leaves).
        assert!(idles >= 2, "{idles} idle calls");
    }

    /// `/flush_cache` on a rank: refused as busy while it holds a request (both messages are
    /// queued before the loop starts, so the flush sees the request), answered once it is idle.
    #[test]
    fn a_rank_flushes_only_when_idle() {
        let (inbox_tx, inbox) = channel();
        let (out, events) = channel();
        inbox_tx.send(ToWorker::Submit(WorkerRequest {
            rid: RequestId(2),
            input_ids: vec![3; 4],
            max_new_tokens: 8,
            min_new_tokens: 0,
            stop_token_ids: vec![EOS],
            sampling: Sampling::GREEDY,
            logprobs: None,
            cache_salt: None,
            grammar: false,
            images: Vec::new(),
        })).unwrap();
        inbox_tx.send(ToWorker::Flush { id: 1, device: true, host: false }).unwrap();
        let worker = thread::spawn(move || {
            let mut engine = FailsOne::default();
            let config = LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
            run(&mut engine, &inbox, &out, config, None)
        });
        let flushed = |events: &std::sync::mpsc::Receiver<ToFrontend>, want: u64| loop {
            match events.recv_timeout(Duration::from_secs(10)).expect("event") {
                ToFrontend::Flushed { id, error, .. } if id == want => return error,
                _ => {}
            }
        };
        let busy = flushed(&events, 1).expect("refused");
        assert!(busy.starts_with(inferground_backend::FLUSH_BUSY_PREFIX), "{busy}");
        loop {
            if let ToFrontend::End { .. } = events.recv_timeout(Duration::from_secs(10)).expect("event") {
                break;
            }
        }
        inbox_tx.send(ToWorker::Flush { id: 2, device: true, host: false }).unwrap();
        assert_eq!(flushed(&events, 2), None, "idle: flushed");
        inbox_tx.send(ToWorker::Shutdown { drain_ms: 100 }).unwrap();
        assert!(worker.join().unwrap().is_ok());
    }

    #[test]
    fn a_failed_rank_ends_every_request_with_an_error() {
        let harness = start(Some((5, 3)));
        for rid in 0..16 {
            harness.submit(rid, 50);
        }
        let mut failed = 0;
        let mut ends = 0;
        while ends < 16 || failed == 0 {
            match harness.events.recv_timeout(Duration::from_secs(10)).expect("event") {
                ToFrontend::Failed { .. } => failed += 1,
                ToFrontend::End { finish, .. } => {
                    assert!(matches!(finish, crate::ipc::WireFinish::Error(_)));
                    ends += 1;
                }
                _ => {}
            }
        }
        let results = harness.shutdown();
        assert!(results.iter().all(Result::is_err), "every rank leaves the poisoned group");
    }

    /// One-rank engine that gives each running request its next scripted list of tokens per
    /// step (several tokens, as a DSpark verify step emits them), with fake logprobs for a
    /// request that asked for them. A finished request retires at the next step.
    #[derive(Default)]
    struct Scripted {
        scripts: HashMap<RequestId, VecDeque<Vec<u32>>>,
        /// Running requests: id, top logprobs asked for, tokens emitted so far.
        running: Vec<(RequestId, Option<u8>, u32)>,
        retiring: Vec<RequestId>,
    }

    impl RankEngine for Scripted {
        fn rank(&self) -> u16 {
            0
        }
        fn world(&self) -> usize {
            1
        }
        fn group_count(&mut self, flag: bool) -> Result<usize, String> {
            Ok(usize::from(flag))
        }
        fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String> {
            self.running.push((request.rid, request.logprobs, 0));
            Ok(0)
        }
        fn finish_early(&mut self, rid: RequestId) -> bool {
            self.retiring.push(rid);
            false
        }
        fn has_unfinished(&self) -> bool {
            !self.running.is_empty()
        }
        fn step(&mut self) -> Result<StepOutput, String> {
            let mut output = StepOutput { retired: std::mem::take(&mut self.retiring), ..StepOutput::default() };
            self.running.retain(|(rid, ..)| !output.retired.contains(rid));
            for (rid, logprobs, produced) in &mut self.running {
                let Some(ids) = self.scripts.get_mut(rid).and_then(VecDeque::pop_front) else { continue };
                if let Some(k) = *logprobs {
                    output.logprobs.push((*rid, crate::mock_engine::fake_logprobs(&ids, *produced, k)));
                }
                *produced += ids.len() as u32;
                output.emitted.push((*rid, ids));
            }
            Ok(output)
        }
        fn load(&self) -> RankLoad {
            RankLoad::default()
        }
    }

    #[test]
    fn the_stop_token_logprob_goes_with_end() {
        const ID: u32 = 9;
        /// rid, steps, stop ids, min_new, max_new, logprobs
        type Case = (u64, Vec<Vec<u32>>, Vec<u32>, u32, u32, Option<u8>);
        let cases: [Case; 6] = [
            // EOS in the middle of a multi-token step; the token after it is dropped.
            (1, vec![vec![5, 6], vec![7, EOS, 8]], vec![EOS], 0, 64, Some(2)),
            // A stop id that is not EOS, as the first token of the request.
            (2, vec![vec![ID, 4]], vec![EOS, ID], 0, 64, Some(0)),
            // No logprobs: no entry.
            (3, vec![vec![5, EOS]], vec![EOS], 0, 64, None),
            // The length ends the request first: no entry.
            (4, vec![vec![5, 6, EOS]], vec![EOS], 0, 2, Some(1)),
            // Before `min_new_tokens` a stop id is an ordinary token.
            (5, vec![vec![EOS, EOS, 6]], vec![EOS], 1, 64, Some(1)),
            // The stop token takes the last place of `max_new_tokens`: still a stop.
            (6, vec![vec![5], vec![6, EOS]], vec![EOS], 0, 3, Some(1)),
        ];
        let mut engine = Scripted::default();
        for (rid, steps, ..) in &cases {
            engine.scripts.insert(RequestId(*rid), steps.iter().cloned().collect());
        }
        let (inbox_tx, inbox) = channel();
        let (out, events) = channel();
        let worker = thread::spawn(move || {
            let config = LoopConfig { idle_poll: Duration::from_millis(5), load_every: Duration::from_secs(60), ..LoopConfig::default() };
            run(&mut engine, &inbox, &out, config, None)
        });
        for (rid, _, stop_ids, min_new, max_new, logprobs) in &cases {
            inbox_tx
                .send(ToWorker::Submit(WorkerRequest {
                    rid: RequestId(*rid),
                    input_ids: vec![3; 4],
                    max_new_tokens: *max_new,
                    min_new_tokens: *min_new,
                    stop_token_ids: stop_ids.clone(),
                    sampling: Sampling::GREEDY,
                    logprobs: *logprobs,
                    cache_salt: None,
                    grammar: false,
                    images: Vec::new(),
                }))
                .unwrap();
        }
        let mut shown: BTreeMap<u64, (Vec<u32>, usize)> = BTreeMap::new();
        let mut ends = BTreeMap::new();
        while ends.len() < cases.len() {
            match events.recv_timeout(Duration::from_secs(10)).expect("event") {
                ToFrontend::Tokens { rid, ids, logprobs, .. } => {
                    let entry = shown.entry(rid.0).or_default();
                    if let Some(l) = &logprobs {
                        assert_eq!(l.len(), ids.len(), "rid {rid:?}");
                        assert!(l.iter().zip(&ids).all(|(e, &id)| e.token == id), "rid {rid:?}");
                    }
                    entry.0.extend(ids);
                    entry.1 += logprobs.map_or(0, |l| l.len());
                }
                ToFrontend::End { rid, finish, usage, stop_logprob } => {
                    ends.insert(rid.0, (Finish::from(finish), usage.completion_tokens, stop_logprob));
                }
                _ => {}
            }
        }
        inbox_tx.send(ToWorker::Shutdown { drain_ms: 1000 }).unwrap();
        assert!(worker.join().unwrap().is_ok());
        let entry = |ids: &[u32], first: u32, k: u8, at: usize| Some(crate::mock_engine::fake_logprobs(ids, first, k)[at].clone());
        let expected: [(u64, Vec<u32>, Finish, Option<TokenLogprob>); 6] = [
            (1, vec![5, 6, 7], Finish::Stop(EOS), entry(&[7, EOS, 8], 2, 2, 1)),
            (2, vec![], Finish::Stop(ID), entry(&[ID, 4], 0, 0, 0)),
            (3, vec![5], Finish::Stop(EOS), None),
            (4, vec![5, 6], Finish::Length, None),
            (5, vec![EOS], Finish::Stop(EOS), entry(&[EOS, EOS, 6], 0, 1, 1)),
            (6, vec![5, 6], Finish::Stop(EOS), entry(&[6, EOS], 1, 1, 1)),
        ];
        for (rid, ids, finish, stop_logprob) in expected {
            let (got_ids, entries) = shown.get(&rid).cloned().unwrap_or_default();
            let (got_finish, completion_tokens, got_stop) = ends[&rid].clone();
            assert_eq!((got_ids.as_slice(), &got_finish), (ids.as_slice(), &finish), "rid {rid}");
            assert_eq!(got_stop, stop_logprob, "rid {rid}");
            // With logprobs: one entry per counted token, the stop token's included.
            let stop = u32::from(matches!(finish, Finish::Stop(_)));
            assert_eq!(completion_tokens, ids.len() as u32 + stop, "rid {rid}");
            if cases.iter().any(|c| c.0 == rid && c.5.is_some()) {
                assert_eq!(entries as u32 + u32::from(got_stop.is_some()), completion_tokens, "rid {rid}");
            }
        }
    }
}
