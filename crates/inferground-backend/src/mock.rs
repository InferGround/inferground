//! CPU mock backend: lets the API test suite run every protocol path
//! without a GPU.
//!
//! Generates tokens by a fixed rule so the whole protocol surface (streaming,
//! stop tokens, length limits, logprobs, grammar masks, cancellation,
//! overload, worker failure) can be exercised without a GPU:
//!
//! * greedy: the output is the prompt (for a ChatML prompt from the mock
//!   codec: the last user turn) with its stop ids removed ("echo"),
//!   followed by the first stop id; without stop ids (`ignore_eos`) the echo
//!   repeats until the length limit;
//! * `temperature > 0`: each echo token is a prompt token picked by a hash
//!   of (seed, position), so a fixed seed reproduces the output;
//! * a grammar, when present, overrides the pick with the candidate if
//!   allowed, else the lowest allowed token id;
//! * stop tokens end the request (after `min_new_tokens`);
//! * simulated prefix cache: within one `cache_salt`, a request reports as
//!   cached its longest common prefix with an earlier finished prompt,
//!   page-aligned (64 tokens) and at most `input_len - 1`, as the real
//!   backends will (the last prompt token is always recomputed, since it
//!   yields the hidden state drafting needs). Only the protocol path is real: nothing
//!   is skipped, latency is unchanged. `flush_cache` clears it when no request
//!   is in flight (`busy: ..` otherwise, as SGLang).
//!
//! Scheduler knobs (from the merged config table, all optional):
//! `token_latency_ms` (5), `tokens_per_step` (1; >1 emulates speculative
//! decoding), `max_running` (64), `vocab_size` (from config.json, else 65536), `workers` (2 worker processes that only
//! heartbeat; one exiting fails the group like a real worker crash),
//! `fail_after_ms` (inject a group failure), `startup_ms` (0),
//! `accepted_prompt_lens` (empty = any; otherwise only these prompt lengths
//! are accepted, emulating a backend with fixed shapes) and
//! `report_warmup_len` (true: `warmup_input_len` names the first accepted
//! length) and `report_in_flight_limit` (true: `max_in_flight_requests` is
//! `max_running` + `max_queued_requests`; false: the mock does not say) and
//! `counts_stop_token` (false: the stop token is not output).

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use smallvec::SmallVec;

use crate::prepare::{
    ArtifactClass, ArtifactKey, ArtifactRecord, ArtifactSpec, GpuSet, HwId, Prepare, WeightsInfo,
};
use crate::profile::{hf_profile, StaticProfile};
use crate::types::*;
use crate::worker::{spawn_worker, worker_init};
use crate::EventSink;

/// Model id of the mock.
pub const MOCK_MODEL_ID: &str = "mock";

/// The CPU mock backend.
pub struct MockBackend {
    caps: Capabilities,
    accepted_lens: Vec<u32>,
    report_warmup_len: bool,
    report_in_flight_limit: bool,
    counts_stop_token: bool,
    inner: Arc<Inner>,
    sched: Option<std::thread::JoinHandle<()>>,
    monitor: Option<std::thread::JoinHandle<()>>,
}

struct Req {
    handle: ReqHandle,
    input: Vec<u32>,
    echo: Vec<u32>,
    max_new: u32,
    min_new: u32,
    stop: Vec<u32>,
    sampling: Sampling,
    logprobs: Option<u8>,
    grammar: Option<crate::GrammarHandle>,
    sink: EventSink,
    generated: u32,
    cached: u32,
    salt: String,
    steps: u32,
    first: bool,
    /// DP rank the request runs on (the front end's routed rank, else 0).
    rank: u16,
}

/// Page size of the simulated prefix cache (equals `kv_page_tokens`).
const MOCK_PAGE_TOKENS: u32 = 64;
/// Finished prompts remembered per salt by the simulated cache.
const MOCK_CACHE_PROMPTS: usize = 256;

/// Simulated prefix cache: finished prompts per `cache_salt`.
#[derive(Default)]
struct PrefixStore {
    by_salt: HashMap<String, VecDeque<Vec<u32>>>,
}

impl PrefixStore {
    /// Page-aligned hit length for `input`, at most `input.len() - 1`.
    fn hit(&self, salt: &str, input: &[u32]) -> u32 {
        let Some(prompts) = self.by_salt.get(salt) else { return 0 };
        let lcp = prompts
            .iter()
            .map(|p| p.iter().zip(input).take_while(|(a, b)| a == b).count())
            .max()
            .unwrap_or(0) as u32;
        let cap = (input.len() as u32).saturating_sub(1);
        lcp.min(cap) / MOCK_PAGE_TOKENS * MOCK_PAGE_TOKENS
    }

    fn insert(&mut self, salt: &str, input: Vec<u32>) {
        let q = self.by_salt.entry(salt.to_string()).or_default();
        if q.len() >= MOCK_CACHE_PROMPTS {
            q.pop_front();
        }
        q.push_back(input);
    }
}

struct State {
    queue: VecDeque<Req>,
    running: Vec<Req>,
    cancelled: HashMap<u64, ()>,
    accepting: bool,
    stop: bool,
    /// Requests the scheduler is stepping outside the lock (out of
    /// `running` meanwhile), as (rank, reserved tokens): counted as running
    /// by `load()` and as in flight by `flush_cache`, so neither misses a
    /// request for the length of a step.
    stepping: Vec<(u16, u64)>,
    /// Set by `fail_all`: requests the scheduler holds outside the lock
    /// during a step end with this error when it hands them back.
    failed: Option<String>,
}

struct Inner {
    st: Mutex<State>,
    cond: Condvar,
    health: Mutex<Health>,
    next_token: AtomicU64,
    max_queued: usize,
    max_running: usize,
    latency: Duration,
    /// Test hook (`fail_in_step`): fail the group while the scheduler holds
    /// the running requests outside the lock, the window a crash can hit.
    fail_in_step: bool,
    /// Simulated DP ranks (`dp_ranks`, default 1): routed requests are kept
    /// apart per rank in `load()` and `mock_rank_submitted_total`.
    dp_ranks: u16,
    rank_submitted: Vec<AtomicU64>,
    /// Test hook (`late_bind_shift`): report each routed request as run on the
    /// rank this many places further on (`EventSink::set_rank`), as a backend
    /// with late binding does; 0 keeps every request on its routed rank.
    late_bind_shift: u16,
    per_step: u32,
    vocab: u32,
    workers: Mutex<Vec<Child>>,
    shutting_down: AtomicBool,
    finished: AtomicU64,
    steps: AtomicU64,
    tokens: AtomicU64,
    prefix: Mutex<PrefixStore>,
    cached_total: AtomicU64,
}

fn cfg_u64(t: &ConfigTable, k: &str, d: u64) -> u64 {
    t.get(k).and_then(|v| v.as_u64()).unwrap_or(d)
}

impl ModelBackend for MockBackend {
    fn build_info() -> BuildInfo {
        BuildInfo {
            model: MOCK_MODEL_ID.into(),
            hw: String::new(),
            cuda_arch: String::new(),
            kernel_stamp: "none".into(),
            deps: Vec::new(),
        }
    }

    fn default_config() -> &'static str {
        "# Mock backend defaults (CPU protocol tests).\nmax-queued-requests = 256\n\n[scheduler]\ntoken_latency_ms = 5\n"
    }

    fn profile(weights: &WeightsInfo) -> Result<ModelProfile> {
        let mut sched = ConfigTable::new();
        sched.insert("token_latency_ms".into(), 5.into());
        sched.insert("workers".into(), 2.into());
        sched.insert("dp_ranks".into(), 1.into());
        sched.insert("max_running".into(), 64.into());
        sched.insert("tokens_per_step".into(), 1.into());
        sched.insert("accepted_prompt_lens".into(), serde_json::json!([]));
        sched.insert("report_warmup_len".into(), true.into());
        hf_profile(
            weights,
            &StaticProfile {
                served_name: "mock",
                architectures: &[],
                tool_parser: Some("hermes"),
                reasoning_parser: Some("think-tags"),
                max_model_len: 32_768,
                sched_defaults: sched,
                default_max_queued_requests: 256,
                default_kv_host_cache_bytes: 0,
            },
        )
    }

    /// Test hook: `IG_MOCK_SERVED_MAX_MODEL_LEN`, when set, is the served length, as for a
    /// backend whose configuration serves less than the resolved length.
    fn served_max_model_len(_sched: &ConfigTable, max_model_len: u32) -> u32 {
        std::env::var("IG_MOCK_SERVED_MAX_MODEL_LEN").ok().and_then(|v| v.parse().ok()).unwrap_or(max_model_len)
    }

    fn launch(spec: LaunchSpec) -> Result<Self> {
        let s = &spec.sched;
        let n_workers = cfg_u64(s, "workers", 2) as u16;
        let startup = Duration::from_millis(cfg_u64(s, "startup_ms", 0));
        let inner = Arc::new(Inner {
            st: Mutex::new(State {
                queue: VecDeque::new(),
                running: Vec::new(),
                cancelled: HashMap::new(),
                accepting: true,
                stop: false,
                failed: None,
                stepping: Vec::new(),
            }),
            cond: Condvar::new(),
            health: Mutex::new(Health::Starting),
            next_token: AtomicU64::new(1),
            max_queued: spec.max_queued_requests as usize,
            max_running: cfg_u64(s, "max_running", 64) as usize,
            latency: Duration::from_millis(cfg_u64(s, "token_latency_ms", 5)),
            fail_in_step: s.get("fail_in_step").and_then(|v| v.as_bool()).unwrap_or(false),
            dp_ranks: cfg_u64(s, "dp_ranks", 1).clamp(1, 64) as u16,
            rank_submitted: (0..cfg_u64(s, "dp_ranks", 1).clamp(1, 64)).map(|_| AtomicU64::new(0)).collect(),
            late_bind_shift: cfg_u64(s, "late_bind_shift", 0) as u16,
            per_step: if spec.speculative_enabled() { cfg_u64(s, "tokens_per_step", 1).max(1) as u32 } else { 1 },
            vocab: spec
                .weights
                .config
                .get("vocab_size")
                .and_then(|v| v.as_u64())
                .unwrap_or_else(|| cfg_u64(s, "vocab_size", 65_536)) as u32,
            workers: Mutex::new(Vec::new()),
            shutting_down: AtomicBool::new(false),
            finished: AtomicU64::new(0),
            steps: AtomicU64::new(0),
            prefix: Mutex::new(PrefixStore::default()),
            cached_total: AtomicU64::new(0),
            tokens: AtomicU64::new(0),
        });
        for rank in 0..n_workers {
            let args = WorkerArgs {
                rank,
                world: n_workers,
                ipc: String::from("none"),
                payload: String::from("{}"),
            };
            let child = spawn_worker(&spec.worker_exe, &args, |c| {
                c.stdin(std::process::Stdio::null());
            })?;
            inner.workers.lock().unwrap().push(child);
        }
        let caps = Capabilities {
            max_model_len: spec.max_model_len,
            max_new_tokens_cap: spec.max_model_len,
            dp_ranks: inner.dp_ranks,
            max_running_per_rank: inner.max_running as u32,
            max_top_logprobs: 20,
            vision: false,
            spec_decode: (inner.per_step > 1)
                .then(|| SpecDecode { kind: "mock".into(), depth: (inner.per_step - 1) as u8 }),
            kv_page_tokens: 64,
        };
        let fail_after = s.get("fail_after_ms").and_then(|v| v.as_u64()).map(Duration::from_millis);
        let i2 = inner.clone();
        let sched = std::thread::Builder::new()
            .name("mock-sched".into())
            .spawn(move || sched_loop(i2))?;
        let i3 = inner.clone();
        let monitor = std::thread::Builder::new()
            .name("mock-monitor".into())
            .spawn(move || monitor_loop(i3, fail_after))?;
        std::thread::sleep(startup);
        *inner.health.lock().unwrap() = Health::Ready;
        let accepted_lens = s
            .get("accepted_prompt_lens")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect())
            .unwrap_or_default();
        let report_warmup_len = s.get("report_warmup_len").and_then(|v| v.as_bool()).unwrap_or(true);
        let report_in_flight_limit = s.get("report_in_flight_limit").and_then(|v| v.as_bool()).unwrap_or(true);
        let counts_stop_token = s.get("counts_stop_token").and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(Self {
            caps,
            accepted_lens,
            report_warmup_len,
            report_in_flight_limit,
            counts_stop_token,
            inner,
            sched: Some(sched),
            monitor: Some(monitor),
        })
    }

    fn worker_main(args: WorkerArgs) -> ! {
        if let Err(e) = worker_init() {
            eprintln!("mock worker {}: {e:#}", args.rank);
            std::process::exit(3);
        }
        // Heartbeat until killed (the frontend's death kills us via PDEATHSIG).
        loop {
            std::thread::sleep(Duration::from_secs(3600));
        }
    }

    fn capabilities(&self) -> &Capabilities {
        &self.caps
    }

    fn counts_stop_token(&self) -> bool {
        self.counts_stop_token
    }

    fn max_in_flight_requests(&self) -> Option<u32> {
        // Running requests plus the waiting queue `submit` checks.
        let n = self.inner.max_running.saturating_add(self.inner.max_queued);
        self.report_in_flight_limit.then(|| u32::try_from(n).unwrap_or(u32::MAX))
    }

    fn warmup_input_len(&self) -> Option<u32> {
        if self.report_warmup_len {
            self.accepted_lens.first().copied()
        } else {
            None
        }
    }

    fn submit(&self, req: GenRequest, sink: EventSink) -> Result<ReqHandle, Reject> {
        if !matches!(*self.inner.health.lock().unwrap(), Health::Ready) {
            return Err(Reject::Busy);
        }
        let n = req.input_ids.len() as u32;
        if n == 0 {
            return Err(Reject::Invalid("empty prompt".into()));
        }
        if n >= self.caps.max_model_len {
            return Err(Reject::TooLong { max: self.caps.max_model_len - 1 });
        }
        if !self.accepted_lens.is_empty() && !self.accepted_lens.contains(&n) {
            return Err(Reject::Invalid(format!("prompt length {n} is not one of {:?}", self.accepted_lens)));
        }
        if req.max_new_tokens == 0 {
            return Err(Reject::Invalid("max_new_tokens must be >= 1".into()));
        }
        if let Some(k) = req.logprobs {
            if k > self.caps.max_top_logprobs {
                return Err(Reject::Invalid(format!("top_logprobs > {}", self.caps.max_top_logprobs)));
            }
        }
        if let Some(&t) = req.input_ids.iter().find(|&&t| t >= self.inner.vocab) {
            return Err(Reject::Invalid(format!("token id {t} out of vocabulary")));
        }
        let rank = req.routed_rank.unwrap_or(0);
        if rank >= self.inner.dp_ranks {
            return Err(Reject::Invalid(format!("routed rank {rank} >= dp_ranks {}", self.inner.dp_ranks)));
        }
        if req.routed_rank.is_some() && self.inner.late_bind_shift % self.inner.dp_ranks != 0 {
            sink.set_rank((rank + self.inner.late_bind_shift) % self.inner.dp_ranks);
        }
        let handle = ReqHandle { rid: req.rid, token: self.inner.next_token.fetch_add(1, Ordering::Relaxed) };
        let mut st = self.inner.st.lock().unwrap();
        if !st.accepting || st.queue.len() >= self.inner.max_queued {
            return Err(Reject::Busy);
        }
        let max_new = req.max_new_tokens.min(self.caps.max_model_len - n);
        let source = last_user_turn(&req.input_ids).unwrap_or(&req.input_ids);
        let mut echo: Vec<u32> = source.iter().copied().filter(|t| !req.stop_token_ids.contains(t)).collect();
        if echo.is_empty() {
            echo = req.input_ids.clone();
        }
        let salt = req.cache_salt.unwrap_or_default();
        let cached = self.inner.prefix.lock().unwrap().hit(&salt, &req.input_ids);
        self.inner.cached_total.fetch_add(cached as u64, Ordering::Relaxed);
        st.queue.push_back(Req {
            handle,
            echo,
            input: req.input_ids,
            max_new,
            min_new: req.min_new_tokens,
            stop: req.stop_token_ids,
            sampling: req.sampling,
            logprobs: req.logprobs,
            grammar: req.grammar,
            sink,
            generated: 0,
            cached,
            salt,
            steps: 0,
            first: true,
            rank,
        });
        self.inner.rank_submitted[rank as usize].fetch_add(1, Ordering::Relaxed);
        drop(st);
        self.inner.cond.notify_all();
        Ok(handle)
    }

    fn cancel(&self, h: ReqHandle) {
        let mut st = self.inner.st.lock().unwrap();
        st.cancelled.insert(h.token, ());
        drop(st);
        self.inner.cond.notify_all();
    }

    fn load(&self) -> LoadSnapshot {
        let st = self.inner.st.lock().unwrap();
        let mut ranks: Vec<RankLoad> = (0..self.inner.dp_ranks)
            .map(|_| RankLoad { running: 0, queued: 0, reserved_tokens: 0, kv_used_pages: 0, kv_total_pages: 0 })
            .collect();
        let running = st.running.iter().map(|r| (r.rank, reserved_tokens(r))).chain(st.stepping.iter().copied());
        for (rank, reserved) in running {
            let slot = &mut ranks[rank as usize];
            slot.running += 1;
            slot.reserved_tokens += reserved;
        }
        for r in &st.queue {
            let slot = &mut ranks[r.rank as usize];
            slot.queued += 1;
            slot.reserved_tokens += reserved_tokens(r);
        }
        LoadSnapshot { ranks }
    }

    fn health(&self) -> Health {
        self.inner.health.lock().unwrap().clone()
    }

    fn metrics(&self) -> BackendMetrics {
        let s = |name, help, kind, v: u64| MetricSample { name, help, kind, labels: vec![], value: v as f64 };
        let mut samples = vec![
                s("mock_steps_total", "Mock scheduler steps.", MetricKind::Counter, self.inner.steps.load(Ordering::Relaxed)),
                s("mock_tokens_total", "Mock generated tokens.", MetricKind::Counter, self.inner.tokens.load(Ordering::Relaxed)),
                s("mock_finished_total", "Mock finished requests.", MetricKind::Counter, self.inner.finished.load(Ordering::Relaxed)),
                MetricSample {
                    name: "cached_tokens_total",
                    help: "Prompt tokens served from the cache, by tier (mock: simulated device hits).",
                    kind: MetricKind::Counter,
                    labels: vec![("source", "device".to_string())],
                    value: self.inner.cached_total.load(Ordering::Relaxed) as f64,
                },
            ];
        samples.extend(self.inner.rank_submitted.iter().enumerate().map(|(rank, n)| MetricSample {
            name: "mock_rank_submitted_total",
            help: "Mock requests submitted, by DP rank.",
            kind: MetricKind::Counter,
            labels: vec![("rank", rank.to_string())],
            value: n.load(Ordering::Relaxed) as f64,
        }));
        BackendMetrics { samples }
    }

    fn flush_cache(&self, tier: CacheTier) -> Result<(), String> {
        // SGLang flushes an idle scheduler only.
        let st = self.inner.st.lock().unwrap();
        let in_flight = st.queue.len() + st.running.len() + st.stepping.len();
        if in_flight > 0 {
            return Err(format!("{FLUSH_BUSY_PREFIX}: {in_flight} requests in flight"));
        }
        drop(st);
        // The simulated cache is a single (device) tier.
        if matches!(tier, CacheTier::Device | CacheTier::All) {
            *self.inner.prefix.lock().unwrap() = PrefixStore::default();
        }
        Ok(())
    }

    fn shutdown(&self, drain: Duration) {
        self.inner.shutting_down.store(true, Ordering::SeqCst);
        {
            let mut st = self.inner.st.lock().unwrap();
            st.accepting = false;
        }
        let deadline = Instant::now() + drain;
        loop {
            {
                let st = self.inner.st.lock().unwrap();
                if st.queue.is_empty() && st.running.is_empty() {
                    break;
                }
            }
            if Instant::now() >= deadline {
                let mut st = self.inner.st.lock().unwrap();
                let tokens: Vec<u64> = st.queue.iter().chain(st.running.iter()).map(|r| r.handle.token).collect();
                for t in tokens {
                    st.cancelled.insert(t, ());
                }
                drop(st);
                self.inner.cond.notify_all();
                std::thread::sleep(self.inner.latency * 2 + Duration::from_millis(10));
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        {
            let mut st = self.inner.st.lock().unwrap();
            st.stop = true;
        }
        self.inner.cond.notify_all();
        let mut ws = self.inner.workers.lock().unwrap();
        for c in ws.iter_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
        ws.clear();
        drop(ws);
        // The trait leaves health unspecified after shutdown; report what a model
        // backend may, so the frontend's graceful exit is exercised against it.
        *self.inner.health.lock().unwrap() = Health::Failed("stopping".into());
    }
}

impl Drop for MockBackend {
    fn drop(&mut self) {
        {
            let mut st = self.inner.st.lock().unwrap();
            st.stop = true;
        }
        self.inner.cond.notify_all();
        self.inner.shutting_down.store(true, Ordering::SeqCst);
        if let Some(h) = self.sched.take() {
            let _ = h.join();
        }
        if let Some(h) = self.monitor.take() {
            let _ = h.join();
        }
        for c in self.inner.workers.lock().unwrap().iter_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Content of the last user turn when the prompt is ChatML rendered by the
/// byte-level mock codec (`<|im_start|>` = 2, `<|im_end|>` = 3, byte b =
/// b + 4), so chat responses echo what the user wrote.
fn last_user_turn(ids: &[u32]) -> Option<&[u32]> {
    let header: Vec<u32> = b"user\n".iter().map(|b| *b as u32 + 4).collect();
    let start = (0..ids.len()).rev().find(|&i| ids[i] == 2 && ids[i + 1..].starts_with(&header))?;
    let body = start + 1 + header.len();
    let end = ids[body..].iter().position(|&t| t == 3).map_or(ids.len(), |p| body + p);
    (end > body).then(|| &ids[body..end])
}

fn mix(mut x: u64) -> u64 {
    // splitmix64 finalizer
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn fail_all(inner: &Inner, reason: &str) {
    *inner.health.lock().unwrap() = Health::Failed(reason.to_string());
    let mut st = inner.st.lock().unwrap();
    st.accepting = false;
    st.failed = Some(reason.to_string());
    let st = &mut *st;
    let reqs: Vec<Req> = st.queue.drain(..).chain(st.running.drain(..)).collect();
    for r in reqs {
        let usage = usage_of(&r);
        r.sink.push(Event::End { finish: Finish::Error(reason.to_string()), usage });
        inner.finished.fetch_add(1, Ordering::Relaxed);
    }
}

fn usage_of(r: &Req) -> Usage {
    Usage {
        prompt_tokens: r.input.len() as u32,
        completion_tokens: r.generated,
        cached_tokens: r.cached,
        spec_verify_steps: r.steps,
        spec_accepted_tokens: r.generated.saturating_sub(r.steps),
    }
}

fn monitor_loop(inner: Arc<Inner>, fail_after: Option<Duration>) {
    let t0 = Instant::now();
    loop {
        if inner.shutting_down.load(Ordering::SeqCst) {
            return;
        }
        if let Some(d) = fail_after {
            if t0.elapsed() >= d {
                fail_all(&inner, "injected group failure");
                return;
            }
        }
        let mut dead = None;
        for (rank, c) in inner.workers.lock().unwrap().iter_mut().enumerate() {
            if let Ok(Some(status)) = c.try_wait() {
                dead = Some((rank, status));
                break;
            }
        }
        if let Some((rank, status)) = dead {
            if !inner.shutting_down.load(Ordering::SeqCst) {
                fail_all(&inner, &format!("worker rank {rank} exited ({status})"));
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Tokens a request reserves on its rank: its prompt plus its output budget.
fn reserved_tokens(r: &Req) -> u64 {
    r.input.len() as u64 + r.max_new as u64
}

fn sched_loop(inner: Arc<Inner>) {
    loop {
        let mut st = inner.st.lock().unwrap();
        while !st.stop && st.queue.is_empty() && st.running.is_empty() {
            st = inner.cond.wait(st).unwrap();
        }
        if st.stop {
            let s2 = &mut *st;
            let reqs: Vec<Req> = s2.queue.drain(..).chain(s2.running.drain(..)).collect();
            drop(st);
            for r in reqs {
                let usage = usage_of(&r);
                r.sink.push(Event::End { finish: Finish::Abort, usage });
            }
            return;
        }
        // Admission.
        while st.running.len() < inner.max_running {
            match st.queue.pop_front() {
                Some(r) => st.running.push(r),
                None => break,
            }
        }
        // Cancellation at the scheduling point.
        let cancelled = std::mem::take(&mut st.cancelled);
        let mut ended: Vec<(Req, Finish)> = Vec::new();
        if !cancelled.is_empty() {
            let mut i = 0;
            while i < st.running.len() {
                if cancelled.contains_key(&st.running[i].handle.token) {
                    ended.push((st.running.swap_remove(i), Finish::Abort));
                } else {
                    i += 1;
                }
            }
            let mut j = 0;
            while j < st.queue.len() {
                if cancelled.contains_key(&st.queue[j].handle.token) {
                    let r = st.queue.remove(j).expect("index checked");
                    ended.push((r, Finish::Abort));
                } else {
                    j += 1;
                }
            }
        }
        let mut running = std::mem::take(&mut st.running);
        st.stepping = running.iter().map(|r| (r.rank, reserved_tokens(r))).collect();
        drop(st);
        if inner.fail_in_step && !running.is_empty() {
            fail_all(&inner, "injected failure during a step");
        }

        // One "forward step" for every running request.
        inner.steps.fetch_add(1, Ordering::Relaxed);
        let mut keep = Vec::with_capacity(running.len());
        for mut r in running.drain(..) {
            match step(&inner, &mut r) {
                Some(fin) => ended.push((r, fin)),
                None => keep.push(r),
            }
        }
        // Hand the stepped requests back (or take them out on a group
        // failure) before announcing the ended ones: a caller that has seen
        // an End never finds the request still counted as in flight.
        let mut st = inner.st.lock().unwrap();
        st.stepping.clear();
        let failed = st.failed.clone();
        let failed_keep = if failed.is_some() {
            // fail_all only reached the requests under the lock.
            keep
        } else {
            keep.append(&mut st.running);
            st.running = keep;
            Vec::new()
        };
        drop(st);
        for (r, fin) in ended {
            let usage = usage_of(&r);
            if !matches!(fin, Finish::Error(_)) {
                // Finished prompts become cacheable (inserted at `End`).
                inner.prefix.lock().unwrap().insert(&r.salt, r.input.clone());
            }
            r.sink.push(Event::End { finish: fin, usage });
            inner.finished.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(reason) = failed {
            // The group failed during this step: end the stepped requests
            // with an error, never left running for the shutdown to abort.
            for r in failed_keep {
                let usage = usage_of(&r);
                r.sink.push(Event::End { finish: Finish::Error(reason.clone()), usage });
                inner.finished.fetch_add(1, Ordering::Relaxed);
            }
            continue;
        }
        std::thread::sleep(inner.latency);
    }
}

/// Generate up to `per_step` tokens; returns the finish reason when done.
/// The logprob entry of `token` at output position `pos`, with `k` alternatives.
fn mock_logprob(inner: &Inner, token: u32, pos: u64, k: u8) -> TokenLogprob {
    let logprob = -0.01 - 0.1 * (pos % 5) as f32;
    let top = (0..k as u32).map(|i| ((token + i) % inner.vocab, logprob - 0.5 * i as f32)).collect();
    TokenLogprob { token, logprob, top }
}

fn step(inner: &Inner, r: &mut Req) -> Option<Finish> {
    let mut ids: SmallVec<[u32; 8]> = SmallVec::new();
    let mut lps: Vec<TokenLogprob> = Vec::new();
    let mut fin = None;
    r.steps += 1;
    for _ in 0..inner.per_step {
        let pos = r.generated as u64;
        let echo_len = r.echo.len() as u64;
        let mut cand = if pos >= echo_len && !r.stop.is_empty() && r.generated >= r.min_new {
            r.stop[0]
        } else if r.sampling.temperature > 0.0 {
            let seed = r.sampling.seed.unwrap_or(r.handle.token);
            r.echo[(mix(seed ^ mix(pos)) % echo_len) as usize]
        } else {
            r.echo[(pos % echo_len) as usize]
        };
        if let Some(g) = r.grammar.as_mut() {
            let mut mask = vec![0u32; g.vocab_words()];
            g.fill_mask(&mut mask);
            let allowed = |t: u32| mask.get((t / 32) as usize).is_some_and(|w| w & (1 << (t % 32)) != 0);
            if !allowed(cand) {
                match (0..(mask.len() as u32 * 32)).find(|&t| allowed(t)) {
                    Some(t) => cand = t,
                    None => {
                        fin = Some(Finish::Error("grammar allows no token".into()));
                        break;
                    }
                }
            }
        }
        let is_stop = r.stop.contains(&cand) && r.generated >= r.min_new;
        if is_stop {
            if let Some(k) = r.logprobs {
                r.sink.set_stop_logprob(mock_logprob(inner, cand, pos, k));
            }
            fin = Some(Finish::Stop(cand));
            break;
        }
        if r.stop.contains(&cand) {
            // min_new_tokens masks stop ids: substitute an echo token.
            cand = r.echo[(pos % r.echo.len() as u64) as usize];
        }
        if let Some(g) = r.grammar.as_mut() {
            if !g.accept(&[cand]) {
                fin = Some(Finish::Error("grammar rejected a sampled token".into()));
                break;
            }
        }
        ids.push(cand);
        if let Some(k) = r.logprobs {
            lps.push(mock_logprob(inner, cand, pos, k));
        }
        r.generated += 1;
        if r.generated >= r.max_new {
            fin = Some(Finish::Length);
            break;
        }
        if r.grammar.as_ref().is_some_and(|g| g.is_terminated()) {
            let stop = r.stop.first().copied().unwrap_or(0);
            if let Some(k) = r.logprobs {
                r.sink.set_stop_logprob(mock_logprob(inner, stop, r.generated as u64, k));
            }
            fin = Some(Finish::Stop(stop));
            break;
        }
    }
    if !ids.is_empty() || r.first {
        inner.tokens.fetch_add(ids.len() as u64, Ordering::Relaxed);
        let cached = r.first.then_some(r.cached);
        r.first = false;
        if !ids.is_empty() {
            r.sink.push(Event::Tokens { ids, logprobs: r.logprobs.map(|_| lps), cached_tokens: cached });
        }
    }
    fin
}

impl Prepare for MockBackend {
    fn artifact_key(weights: &WeightsInfo, hw: HwId) -> ArtifactKey {
        ArtifactKey::new(MOCK_MODEL_ID, hw, weights, 1)
    }

    fn plan(_weights: &WeightsInfo) -> Result<Vec<ArtifactSpec>> {
        Ok(vec![ArtifactSpec {
            name: "mock-layout.json".into(),
            class: ArtifactClass::W,
            est_seconds: 0,
            est_bytes: 4096,
            needs_gpu: false,
        }])
    }

    fn build(spec: &ArtifactSpec, weights: &WeightsInfo, out_dir: &Path, _gpus: &GpuSet) -> Result<ArtifactRecord> {
        let body = serde_json::json!({
            "weights_manifest_sha256": weights.manifest_sha256,
            "files": weights.files,
        });
        std::fs::write(out_dir.join(&spec.name), serde_json::to_vec_pretty(&body)?)?;
        ArtifactRecord::from_path(&spec.name, spec.class, out_dir)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepare::WeightsInfo;
    use crate::event_channel;
    use std::path::PathBuf;

    #[test]
    fn host_tier_origin_reads_the_reserved_keys_and_defaults_to_user() {
        let none = spec(ConfigTable::new()).host_tier_origin();
        assert_eq!(none, HostTierOrigin { source: "user".into(), available: None, reserve: None });
        let mut sched = ConfigTable::new();
        sched.insert(HOST_TIER_SOURCE_KEY.into(), "auto".into());
        sched.insert(HOST_TIER_AVAILABLE_KEY.into(), (1u64 << 40).into());
        sched.insert(HOST_TIER_RESERVE_KEY.into(), (32u64 << 30).into());
        let got = spec(sched).host_tier_origin();
        assert_eq!(got, HostTierOrigin { source: "auto".into(), available: Some(1 << 40), reserve: Some(32 << 30) });
    }

    fn spec(sched: ConfigTable) -> LaunchSpec {
        let w = WeightsInfo {
            path: PathBuf::from("/nonexistent"),
            config: serde_json::json!({}),
            generation_config: None,
            manifest_sha256: "0".repeat(64),
            files: 0,
        };
        LaunchSpec {
            weights: w,
            profile: ModelProfile {
                served_name: "mock".into(),
                tokenizer: Default::default(),
                eos_token_ids: vec![],
                default_sampling: Default::default(),
                tool_parser: None,
                reasoning_parser: None,
                vision: None,
                max_model_len: 64,
                sched_defaults: ConfigTable::new(),
                default_max_queued_requests: 2,
                default_kv_host_cache_bytes: 0,
            },
            artifacts_dir: PathBuf::new(),
            sched,
            max_model_len: 64,
            max_queued_requests: 2,
            cache: Default::default(),
            worker_exe: PathBuf::from("/bin/false"),
        }
    }

    fn req(rid: u64, input: Vec<u32>, max_new: u32, stop: Vec<u32>) -> GenRequest {
        GenRequest {
            rid: RequestId(rid),
            input_ids: input,
            mm: vec![],
            max_new_tokens: max_new,
            min_new_tokens: 0,
            stop_token_ids: stop,
            sampling: Sampling::GREEDY,
            logprobs: Some(2),
            grammar: None,
            routed_rank: None,
            cache_salt: None,
        }
    }

    fn collect(rx: &crate::EventStream) -> (Vec<u32>, Finish, Usage) {
        let mut ids = vec![];
        loop {
            match rx.recv_timeout(Duration::from_secs(5)).expect("event") {
                Event::Tokens { ids: t, logprobs, .. } => {
                    assert_eq!(logprobs.map(|l| l.len()), Some(t.len()));
                    ids.extend(t)
                }
                Event::End { finish, usage } => return (ids, finish, usage),
            }
        }
    }

    #[test]
    fn echo_length_stop_cancel_busy() {
        let mut s = ConfigTable::new();
        s.insert("workers".into(), 0.into());
        s.insert("token_latency_ms".into(), 1.into());
        s.insert("tokens_per_step".into(), 3.into());
        let b = MockBackend::launch(spec(s)).unwrap();
        assert_eq!(b.health(), Health::Ready);

        let (tx, rx) = event_channel(0);
        b.submit(req(1, vec![5, 6, 7], 7, vec![]), tx).unwrap();
        let (ids, fin, usage) = collect(&rx);
        assert_eq!(ids, vec![5, 6, 7, 5, 6, 7, 5]);
        assert_eq!(fin, Finish::Length);
        assert_eq!(usage.completion_tokens, 7);

        let (tx, rx) = event_channel(0);
        b.submit(req(2, vec![5, 6, 7], 50, vec![7]), tx).unwrap();
        let (ids, fin, _) = collect(&rx);
        assert_eq!((ids, fin), (vec![5, 6], Finish::Stop(7)));

        assert!(matches!(b.submit(req(3, vec![1; 64], 1, vec![]), event_channel(0).0), Err(Reject::TooLong { .. })));

        let (tx, rx) = event_channel(0);
        let h = b.submit(req(4, vec![1, 2], 10_000, vec![]), tx).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        b.cancel(h);
        let (_, fin, _) = collect(&rx);
        assert_eq!(fin, Finish::Abort);
        b.shutdown(Duration::from_secs(1));
        assert!(matches!(b.submit(req(5, vec![1], 1, vec![]), event_channel(0).0), Err(Reject::Busy)));
    }

    #[test]
    fn simulated_prefix_hits_salt_and_flush() {
        let mut s = ConfigTable::new();
        s.insert("workers".into(), 0.into());
        s.insert("token_latency_ms".into(), 1.into());
        let mut sp = spec(s);
        sp.max_model_len = 1024;
        let b = MockBackend::launch(sp).unwrap();
        let run = |input: Vec<u32>, salt: Option<&str>| {
            let (tx, rx) = event_channel(0);
            let mut r = req(1, input, 2, vec![]);
            r.cache_salt = salt.map(str::to_string);
            b.submit(r, tx).unwrap();
            let mut first_cached = None;
            loop {
                match rx.recv_timeout(Duration::from_secs(5)).expect("event") {
                    Event::Tokens { cached_tokens, .. } => first_cached = first_cached.or(cached_tokens),
                    Event::End { usage, .. } => return (first_cached, usage.cached_tokens),
                }
            }
        };
        let long: Vec<u32> = (0..200).map(|i| 10 + i % 50).collect();
        assert_eq!(run(long.clone(), None), (Some(0), 0), "cold");
        assert_eq!(run(long.clone(), None), (Some(192), 192), "page-aligned, at most len - 1");
        let mut other = long[..130].to_vec();
        other.push(9);
        assert_eq!(run(other, None).1, 128, "shared prefix of 130 -> 2 pages");
        assert_eq!(run(long.clone(), Some("tenant-b")).1, 0, "another salt does not hit");
        assert_eq!(run(long[..64].to_vec(), None).1, 0, "a hit never covers the whole prompt");
        b.flush_cache(CacheTier::Device).unwrap();
        assert_eq!(run(long, None).1, 0, "flushed");
        assert!(b.metrics().samples.iter().any(|m| m.name == "cached_tokens_total" && m.value >= 320.0));
    }

    #[test]
    fn echo_source_is_last_user_turn() {
        let b = |s: &str| s.bytes().map(|x| x as u32 + 4).collect::<Vec<_>>();
        let mut ids = vec![2];
        ids.extend(b("user\nhi"));
        ids.extend([3, 2]);
        ids.extend(b("assistant\nok"));
        ids.extend([3, 2]);
        ids.extend(b("user\nyo"));
        ids.extend([3, 2]);
        ids.extend(b("assistant\n"));
        assert_eq!(last_user_turn(&ids), Some(&b("yo")[..]));
        assert_eq!(last_user_turn(&b("plain")), None);
    }

    /// A group failure while the scheduler steps its running requests outside
    /// the lock still ends them with an error; they used to be handed back,
    /// keep running and end as `Abort` once the frontend shut the backend
    /// down (mock e2e "worker death ends in-flight request with error").
    #[test]
    fn failure_during_a_step_ends_stepped_requests_with_error() {
        let mut s = ConfigTable::new();
        s.insert("workers".into(), 0.into());
        s.insert("token_latency_ms".into(), 1.into());
        s.insert("fail_in_step".into(), true.into());
        let b = MockBackend::launch(spec(s)).unwrap();
        let (tx, rx) = event_channel(0);
        b.submit(req(1, vec![1, 2], 40, vec![]), tx).unwrap();
        let (_, fin, _) = collect(&rx);
        assert!(matches!(&fin, Finish::Error(e) if e.contains("injected")), "{fin:?}");
        assert!(matches!(b.health(), Health::Failed(_)));
        b.shutdown(Duration::ZERO);
    }

    /// `dp_ranks` simulates DP ranks: a routed request is counted on its rank
    /// in `load()` and `mock_rank_submitted_total`; a rank out of range is refused.
    #[test]
    fn dp_ranks_keep_routed_requests_apart() {
        let mut s = ConfigTable::new();
        s.insert("workers".into(), 0.into());
        s.insert("dp_ranks".into(), 4.into());
        s.insert("token_latency_ms".into(), 2.into());
        let b = MockBackend::launch(spec(s)).unwrap();
        assert_eq!(b.capabilities().dp_ranks, 4);
        let routed = |rid, rank| GenRequest { routed_rank: Some(rank), ..req(rid, vec![1, 2], 1000, vec![]) };
        let (t1, _r1) = event_channel(0);
        let (t2, _r2) = event_channel(0);
        b.submit(routed(1, 2), t1).unwrap();
        b.submit(routed(2, 2), t2).unwrap();
        let load = b.load();
        assert_eq!(load.ranks.len(), 4);
        assert_eq!(load.ranks.iter().map(|r| r.running + r.queued).collect::<Vec<_>>(), vec![0, 0, 2, 0]);
        // Requests the scheduler is stepping outside its lock still count:
        // sampled for about 20 steps, the snapshot never loses one. Each
        // request needs at least 1000 steps of 2 ms (sleeps only get longer
        // on a loaded host), so both are still in flight throughout.
        let until = std::time::Instant::now() + Duration::from_millis(40);
        while std::time::Instant::now() < until {
            let per_rank: Vec<u32> = b.load().ranks.iter().map(|r| r.running + r.queued).collect();
            assert_eq!(per_rank, vec![0, 0, 2, 0]);
        }
        assert!(matches!(b.submit(routed(3, 4), event_channel(0).0), Err(Reject::Invalid(_))));
        let submitted: Vec<f64> = b
            .metrics()
            .samples
            .iter()
            .filter(|m| m.name == "mock_rank_submitted_total")
            .map(|m| m.value)
            .collect();
        assert_eq!(submitted, vec![0.0, 0.0, 2.0, 0.0]);
        b.shutdown(Duration::ZERO);
    }

    /// SGLang flushes an idle scheduler only: with a request in flight the
    /// flush is refused with the busy prefix and nothing is dropped.
    #[test]
    fn flush_cache_refuses_while_busy() {
        let mut s = ConfigTable::new();
        s.insert("workers".into(), 0.into());
        s.insert("token_latency_ms".into(), 5.into());
        let b = MockBackend::launch(spec(s)).unwrap();
        let (tx, rx) = event_channel(0);
        b.submit(req(1, vec![1, 2], 20, vec![]), tx).unwrap();
        let e = b.flush_cache(CacheTier::All).unwrap_err();
        assert!(e.starts_with(FLUSH_BUSY_PREFIX), "{e}");
        let (_, fin, _) = collect(&rx);
        assert_eq!(fin, Finish::Length);
        // Idle right after the End (the scheduler hands requests back first).
        b.flush_cache(CacheTier::All).unwrap();
        b.shutdown(Duration::ZERO);
    }

    #[test]
    fn worker_exit_fails_group() {
        let mut s = ConfigTable::new();
        s.insert("workers".into(), 1.into());
        // /bin/false exits immediately, which is exactly a worker crash.
        let b = MockBackend::launch(spec(s)).unwrap();
        let t0 = Instant::now();
        while !matches!(b.health(), Health::Failed(_)) {
            assert!(t0.elapsed() < Duration::from_secs(5), "health never turned Failed");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(b.submit(req(1, vec![1], 1, vec![]), event_channel(0).0), Err(Reject::Busy)));
    }
}
