//! The `Backend` of DeepSeek-V4.1-Flash and its `Prepare`.
//!
//! Frontend side: admission (length gate of the linked engine, queue bound),
//! DP routing, one Unix stream per worker, and event delivery into the
//! request sinks from per-worker reader threads (never from a GPU step).
//! Worker side: `worker_main` connects back, exports the official
//! configuration and runs [`crate::rank_loop`] over the engine.
//!
//! The engine adapter (`DecodeScheduler` + `NativeDecodeBatch` behind
//! [`crate::rank_loop::RankEngine`]) lands after the DSV41F optimization line
//! freezes. Until then `worker_main` reports a
//! clean `Failed` and the backend refuses to start; everything up to that
//! point is exercised by the in-process tests below.
//!
//! Structured output: the matchers stay in this process, in the shared
//! `MaskWorkerPool` driven by the `grammar` coordinator; the workers receive
//! their masks through the shared buffer of `mask_buffer`. Logprobs
//! travel in the `Tokens` frames. Both are accepted only when the linked
//! engine supports them ([`ENGINE_FEATURES`]).

use std::collections::HashMap;
use std::io;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use inferground_backend::profile::{hf_profile, StaticProfile};
use inferground_backend::worker::{spawn_worker, worker_init};
use inferground_backend::{
    ArtifactClass, ArtifactKey, ArtifactRecord, ArtifactSpec, BackendMetrics, BuildInfo, CacheSpec, Capabilities, ConfigTable,
    Event, EventSink, Finish, GenRequest, GpuSet, Health, HwId, LaunchSpec, LoadSnapshot, MetricKind,
    MetricSample, ModelBackend, ModelProfile, Prepare, RankCacheStats, RankLoad, ReqHandle, Reject, RequestId, SpecDecode,
    Usage, WeightsInfo, WorkerArgs,
};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::geometry::{engine_model_len, AdmitError, EngineLimits, MAX_RUNNING_PER_RANK, NEXTN, PAGE_TOKENS, PHASE1_ENGINE_LIMITS};
use crate::grammar::{GrammarMsg, GrammarOutlet};
use crate::ipc::{read_frame, write_frame, MaskRow, ToFrontend, ToWorker, WorkerRequest};
use crate::mask_buffer::{FrontendMasks, MaskFile, MaskLayout, WorkerMasks};
use crate::official::{OFFICIAL_ENV, OFFICIAL_UNSET};
use crate::rank_loop::{serve_connection, LoopConfig, RankEngine};

/// Model id (equals the `model-*` feature suffix of the binary).
pub const MODEL_ID: &str = "dsv41f";
/// Hardware id of this build.
pub const HW_ID: &str = "b200x8";
/// Workers (one per GPU): DP8 attention, EP8 MoE.
pub const WORLD: u16 = 8;
/// `config.json` `architectures[0]`.
pub const ARCHITECTURE: &str = "DeepseekV41ForCausalLM";
/// Layout version of the W-class artifacts (weight transforms; none yet: layout 1
/// transforms in memory at load).
pub const LAYOUT_VERSION: u32 = 1;
/// What the linked engine accepts today; switches to the phase-one limits
/// when the DSV41F line lands arbitrary lengths.
pub const ENGINE_LIMITS: EngineLimits = PHASE1_ENGINE_LIMITS;
/// Default queue bound (`--max-queued-requests`).
pub const DEFAULT_MAX_QUEUED: u32 = 1024;
/// Default host-memory cache tier.
pub const DEFAULT_KV_HOST_CACHE_BYTES: u64 = 512 << 30;
/// Config key: seconds to wait for every worker to load (weights load takes
/// about 150 s today, first-start kernel work more).
pub const READY_TIMEOUT_KEY: &str = "ready_timeout_s";
const DEFAULT_READY_TIMEOUT: Duration = Duration::from_secs(3600);
const ACCEPT_TIMEOUT: Duration = Duration::from_secs(120);
/// How long the ranks wait for each other after the host tier is built, before the first step.
#[cfg(feature = "engine")]
const START_BARRIER_TIMEOUT: Duration = Duration::from_secs(3600);
/// How long `/flush_cache` waits for every rank's answer (an idle rank answers at once).
const FLUSH_TIMEOUT: Duration = Duration::from_secs(30);

/// The pinned build artifacts (the kernel stamp's source).
pub const KERNELS_TOML: &[u8] = include_bytes!("../kernels.toml");

/// [`ModelBackend::host_memory_reserve`]: 624 GiB.
pub const HOST_MEMORY_RESERVE: u64 = 624 << 30;
/// Directory under `<exe_dir>/inferground-kernels` holding the release assets'
/// `<ENV>/kernel.cubin` trees (one subdirectory per asset).
pub const CUBIN_DIR: &str = "dsv41f-cubins";
/// The release assets unpacked under [`CUBIN_DIR`] (kernels.toml dests).
pub const CUBIN_ASSETS: [&str; 3] = ["tilelang", "deepgemm", "engram-fetch"];

/// What the engine linked into the workers supports beyond greedy text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineFeatures {
    /// Grammar masks through the two-phase step (frontend matchers, device mask sampler).
    pub grammar: bool,
    /// `Capabilities.max_top_logprobs` (0 = no logprobs).
    pub max_top_logprobs: u8,
}

/// Both engines support grammar and logprobs: the real one on the device
/// sampler (token bitmask, top 20 logprobs), the CPU mock from the shared mask
/// buffer with fake logprobs.
pub const ENGINE_FEATURES: EngineFeatures = EngineFeatures { grammar: true, max_top_logprobs: 20 };

/// What a worker needs from the launch, passed as the `--payload` JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerPayload {
    pub weights: std::path::PathBuf,
    pub artifacts_dir: std::path::PathBuf,
    pub max_model_len: u32,
    pub group: String,
    pub session_dir: std::path::PathBuf,
    /// Engine variables from the merged `[scheduler]` tunables (`tunables`).
    pub tunable_env: Vec<(String, String)>,
    /// Per-launch salt of the default sampling seed (`default_seed`).
    #[serde(default)]
    pub seed_salt: u64,
    /// The shared grammar mask buffer; absent when grammar is unsupported.
    #[serde(default)]
    pub grammar_masks: Option<MaskFile>,
    /// `[scheduler] prefix_cache_mb` (0: no prefix cache).
    #[serde(default)]
    pub prefix_cache_mb: u64,
    /// Host cache tier bytes of this rank (0: none; `host_tier::plan_tiers`).
    #[serde(default)]
    pub host_cache_bytes: u64,
    /// Where the host tier size came from (`LaunchSpec::host_tier_origin`): source, the free
    /// memory an automatic size was based on and the model's reserve, for the `HOST_TIER` line.
    #[serde(default)]
    pub host_cache_origin: Option<(String, Option<u64>, Option<u64>)>,
    /// Disk cache tier: the shared directory and the cap per rank.
    #[serde(default)]
    pub disk_cache: Option<(std::path::PathBuf, u64)>,
    /// The writable JIT roots the frontend picked (`[scheduler] persistent_jit`);
    /// absent: the session directory's.
    #[serde(default)]
    pub jit_roots: Option<JitRoots>,
}

/// The sampling seed of a request without a client seed.
///
/// The native sampler draws from (seed, absolute position) only, never from the
/// rank, slot or row, so concurrent requests are independent as long as their
/// seeds differ; request ids are unique within a launch. The ids restart at 1
/// on every launch, so a per-launch salt keeps unseeded output from repeating
/// across restarts. A client seed is used as given (same seed, same stream).
pub fn default_seed(seed_salt: u64, rid: u64) -> u64 {
    // The salt is mixed before the id is added, so two launches' id ranges do
    // not overlap (a plain salt ^ id would collide whenever the ids differ by
    // the salts' xor).
    splitmix64(splitmix64(seed_salt).wrapping_add(rid))
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct Route {
    rank: u16,
    sink: EventSink,
    /// The request's matcher is admitted in the grammar coordinator.
    constrained: bool,
}

/// The frontend half of grammar support.
struct GrammarLink {
    tx: Sender<GrammarMsg>,
    /// Bitmap words per row; every matcher must match it.
    words: usize,
}

struct Shared {
    world: u16,
    writers: Vec<Mutex<UnixStream>>,
    routes: Mutex<HashMap<RequestId, Route>>,
    loads: Mutex<Vec<RankLoad>>,
    /// The ranks' latest prefix-cache counters (`ToFrontend::CacheStats`).
    cache_counters: Mutex<Vec<Option<crate::ipc::CacheTierCounters>>>,
    /// The workers run a host cache tier (`/flush_cache` of `host` / `all`; set at launch).
    host_tier: std::sync::atomic::AtomicBool,
    inflight: Mutex<Vec<u32>>,
    ready: Mutex<Vec<bool>>,
    ready_cv: Condvar,
    health: Mutex<Health>,
    stopping: AtomicBool,
    limits: EngineLimits,
    max_queued: u32,
    submitted: AtomicU64,
    rejected: AtomicU64,
    grammar: Option<GrammarLink>,
    /// `/flush_cache` rounds in progress: the ranks' answers by round id.
    flushes: Mutex<HashMap<u64, Vec<(u16, Option<String>)>>>,
    flush_cv: Condvar,
    next_flush: AtomicU64,
}

impl Shared {
    fn send(&self, rank: u16, message: &ToWorker) -> io::Result<()> {
        let mut stream = self.writers[rank as usize].lock().expect("writer lock");
        write_frame(&mut *stream, message)
    }

    fn fail_all(&self, reason: &str) {
        {
            let mut health = self.health.lock().expect("health lock");
            if !matches!(*health, Health::Failed(_)) {
                *health = Health::Failed(reason.to_string());
            }
        }
        self.ready_cv.notify_all();
        let routes: Vec<_> = self.routes.lock().expect("routes lock").drain().collect();
        for (rid, route) in routes {
            self.release_grammar(rid, &route);
            route.sink.push(Event::End { finish: Finish::Error(reason.to_string()), usage: Usage::default() });
        }
    }

    fn to_grammar(&self, message: GrammarMsg) {
        if let Some(link) = &self.grammar {
            // The coordinator only leaves once this state is dropped.
            let _ = link.tx.send(message);
        }
    }

    fn release_grammar(&self, rid: RequestId, route: &Route) {
        if route.constrained {
            self.to_grammar(GrammarMsg::Release { rid });
        }
    }

    /// Remove a route, keeping the per-rank in-flight count.
    fn take_route(&self, rid: RequestId) -> Option<Route> {
        let route = self.routes.lock().expect("routes lock").remove(&rid)?;
        let mut inflight = self.inflight.lock().expect("inflight lock");
        inflight[route.rank as usize] = inflight[route.rank as usize].saturating_sub(1);
        Some(route)
    }

    fn on_message(&self, rank: u16, message: ToFrontend) {
        match message {
            ToFrontend::Hello { .. } => {}
            ToFrontend::Ready { .. } => {
                let mut ready = self.ready.lock().expect("ready lock");
                ready[rank as usize] = true;
                if ready.iter().all(|&r| r) {
                    let mut health = self.health.lock().expect("health lock");
                    if *health == Health::Starting {
                        *health = Health::Ready;
                    }
                }
                self.ready_cv.notify_all();
            }
            ToFrontend::Tokens { rid, ids, cached_tokens, logprobs } => {
                if let Some(route) = self.routes.lock().expect("routes lock").get(&rid) {
                    if route.constrained {
                        // Queued before this rank's next `Drafts` (same reader).
                        self.to_grammar(GrammarMsg::Accept { rid, ids: ids.clone() });
                    }
                    route.sink.push(Event::Tokens { ids: SmallVec::from_vec(ids), logprobs, cached_tokens });
                }
            }
            ToFrontend::Drafts { step, rows } => {
                if self.grammar.is_some() {
                    self.to_grammar(GrammarMsg::Drafts { rank, step, rows });
                } else {
                    // Not reachable with a matching build; answer so the rank
                    // does not wait, failing every row.
                    let rows = rows
                        .into_iter()
                        .map(|(rid, _)| MaskRow { rid, row: 0, legal_draft: 0, accepted: false, terminated: false })
                        .collect();
                    let _ = self.send(rank, &ToWorker::Mask { step, rows });
                }
            }
            ToFrontend::End { rid, finish, usage, stop_logprob } => {
                if let Some(route) = self.take_route(rid) {
                    self.release_grammar(rid, &route);
                    if let Some(entry) = stop_logprob {
                        route.sink.set_stop_logprob(entry);
                    }
                    route.sink.push(Event::End { finish: finish.into(), usage });
                }
            }
            ToFrontend::Load { rank, load } => {
                if let Some(slot) = self.loads.lock().expect("loads lock").get_mut(rank as usize) {
                    *slot = load;
                }
            }
            ToFrontend::CacheStats { rank, counters } => {
                if let Some(slot) = self.cache_counters.lock().expect("cache counters lock").get_mut(rank as usize) {
                    *slot = Some(counters);
                }
            }
            ToFrontend::Failed { rank, reason } => self.fail_all(&format!("worker rank {rank} failed: {reason}")),
            ToFrontend::Flushed { rank, id, error } => {
                let mut flushes = self.flushes.lock().expect("flushes lock");
                if let Some(answers) = flushes.get_mut(&id) {
                    answers.push((rank, error));
                    self.flush_cv.notify_all();
                }
            }
        }
    }

    fn reader(self: Arc<Self>, rank: u16, mut stream: UnixStream) {
        loop {
            match read_frame::<_, ToFrontend>(&mut stream) {
                Ok(Some(message)) => self.on_message(rank, message),
                end => {
                    if !self.stopping.load(Ordering::SeqCst) {
                        self.fail_all(&match end {
                            // The worker is still there: say what was wrong with its message.
                            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                                format!("worker rank {rank} sent a message that cannot be read: {error}")
                            }
                            Err(error) => format!("worker rank {rank} disconnected: {error}"),
                            Ok(_) => format!("worker rank {rank} disconnected"),
                        });
                    }
                    return;
                }
            }
        }
    }
}

impl GrammarOutlet for Shared {
    fn send_mask(&self, rank: u16, step: u64, rows: Vec<MaskRow>) {
        if self.send(rank, &ToWorker::Mask { step, rows }).is_err() && !self.stopping.load(Ordering::SeqCst) {
            self.fail_all(&format!("worker rank {rank} stream closed"));
        }
    }

    fn fail_request(&self, rid: RequestId, reason: String) {
        // The coordinator already dropped the matcher: no `Release` here.
        if let Some(route) = self.take_route(rid) {
            let _ = self.send(route.rank, &ToWorker::Cancel(rid));
            route.sink.push(Event::End { finish: Finish::Error(reason), usage: Usage::default() });
        }
    }
}

/// Grammar support of a launch: the frontend view of the mask buffer and
/// the pool size (`LaunchSpec::grammar_mask_threads`).
pub struct GrammarSetup {
    pub masks: FrontendMasks,
    pub threads: usize,
}

/// The DSV41F backend.
pub struct Backend {
    shared: Arc<Shared>,
    capabilities: Capabilities,
    children: Mutex<Vec<Child>>,
    /// The launch's directories (the session directory with the EP session
    /// files, and the tmpfs directory of the grammar mask buffer); removed at
    /// shutdown once the workers are gone.
    session_dir: Mutex<Vec<PathBuf>>,
    /// The launch's writable JIT roots and the entries they held at start-up.
    jit: Mutex<Option<(JitRoots, std::collections::BTreeSet<String>)>>,
}

fn capabilities(max_model_len: u32, limits: &EngineLimits, features: EngineFeatures) -> Capabilities {
    Capabilities {
        max_model_len: max_model_len.min(limits.max_model_len),
        max_new_tokens_cap: limits.max_new_tokens,
        dp_ranks: WORLD,
        max_running_per_rank: MAX_RUNNING_PER_RANK,
        max_top_logprobs: features.max_top_logprobs,
        vision: false,
        spec_decode: Some(SpecDecode { kind: "dspark".into(), depth: NEXTN as u8 }),
        kv_page_tokens: PAGE_TOKENS,
    }
}

impl Backend {
    /// Wire up already-connected workers (rank `r` on `streams[r]`).
    /// `grammar` is `None` when the engine has no grammar support.
    fn from_streams(
        streams: Vec<UnixStream>,
        max_model_len: u32,
        max_queued: u32,
        limits: EngineLimits,
        features: EngineFeatures,
        grammar: Option<GrammarSetup>,
    ) -> Result<Self> {
        let world = u16::try_from(streams.len()).context("too many workers")?;
        let grammar = grammar.filter(|_| features.grammar);
        let (link, coordinator) = match grammar {
            Some(setup) => {
                let (tx, rx) = crate::grammar::channel();
                let words = setup.masks.layout().words;
                (Some(GrammarLink { tx, words }), Some((rx, setup)))
            }
            None => (None, None),
        };
        let writers = streams
            .iter()
            .map(|s| s.try_clone().map(Mutex::new))
            .collect::<io::Result<Vec<_>>>()
            .context("clone worker stream")?;
        let shared = Arc::new(Shared {
            world,
            writers,
            routes: Mutex::new(HashMap::new()),
            loads: Mutex::new(vec![RankLoad::default(); world as usize]),
            cache_counters: Mutex::new(vec![None; world as usize]),
            host_tier: std::sync::atomic::AtomicBool::new(false),
            inflight: Mutex::new(vec![0; world as usize]),
            ready: Mutex::new(vec![false; world as usize]),
            ready_cv: Condvar::new(),
            health: Mutex::new(Health::Starting),
            stopping: AtomicBool::new(false),
            limits,
            max_queued,
            submitted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            grammar: link,
            flushes: Mutex::new(HashMap::new()),
            flush_cv: Condvar::new(),
            next_flush: AtomicU64::new(1),
        });
        if let Some((rx, setup)) = coordinator {
            let pool = inferground_grammar::pool::MaskWorkerPool::new(setup.threads);
            crate::grammar::spawn(rx, Arc::downgrade(&shared), pool, setup.masks).context("spawn grammar coordinator")?;
        }
        for (rank, stream) in streams.into_iter().enumerate() {
            let shared = shared.clone();
            std::thread::Builder::new()
                .name(format!("dsv41f-worker{rank}-events"))
                .spawn(move || shared.reader(rank as u16, stream))
                .context("spawn event reader")?;
        }
        Ok(Self {
            shared,
            capabilities: capabilities(max_model_len, &limits, features),
            children: Mutex::new(Vec::new()),
            session_dir: Mutex::new(Vec::new()),
            jit: Mutex::new(None),
        })
    }

    /// Block until every worker reported `Ready`, one failed, or `timeout`.
    fn wait_ready(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        let mut ready = self.shared.ready.lock().expect("ready lock");
        loop {
            match &*self.shared.health.lock().expect("health lock") {
                Health::Ready => return Ok(()),
                Health::Failed(reason) => bail!("DSV41F workers failed to start: {reason}"),
                Health::Starting => {}
            }
            let now = Instant::now();
            if now >= deadline {
                bail!("DSV41F workers not ready after {} s", timeout.as_secs());
            }
            ready = self.shared.ready_cv.wait_timeout(ready, deadline - now).expect("ready lock").0;
        }
    }

    fn reject(&self, reject: Reject) -> Reject {
        self.shared.rejected.fetch_add(1, Ordering::Relaxed);
        reject
    }

    fn kill_children(&self) {
        for child in self.children.lock().expect("children lock").iter_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn accept_workers(listener: &std::os::unix::net::UnixListener, world: u16) -> Result<Vec<UnixStream>> {
    listener.set_nonblocking(true)?;
    let deadline = Instant::now() + ACCEPT_TIMEOUT;
    let mut streams: Vec<Option<UnixStream>> = (0..world).map(|_| None).collect();
    while streams.iter().any(Option::is_none) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                stream.set_nonblocking(false)?;
                stream.set_read_timeout(Some(ACCEPT_TIMEOUT))?;
                let hello = read_frame::<_, ToFrontend>(&mut stream)?;
                stream.set_read_timeout(None)?;
                let Some(ToFrontend::Hello { rank }) = hello else { bail!("worker connection without hello") };
                let slot = streams.get_mut(rank as usize).ok_or_else(|| anyhow!("worker rank {rank} out of range"))?;
                if slot.replace(stream).is_some() {
                    bail!("two workers claim rank {rank}");
                }
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    bail!("workers did not connect within {} s", ACCEPT_TIMEOUT.as_secs());
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(streams.into_iter().map(|s| s.expect("all connected")).collect())
}

fn bind_abstract(name: &str) -> Result<std::os::unix::net::UnixListener> {
    use std::os::linux::net::SocketAddrExt;
    let addr = std::os::unix::net::SocketAddr::from_abstract_name(name.as_bytes())?;
    Ok(std::os::unix::net::UnixListener::bind_addr(&addr)?)
}

fn connect_abstract(name: &str) -> Result<UnixStream> {
    use std::os::linux::net::SocketAddrExt;
    let addr = std::os::unix::net::SocketAddr::from_abstract_name(name.as_bytes())?;
    Ok(UnixStream::connect_addr(&addr)?)
}

/// `ModelProfile.sched_defaults`: the documented tunables at their official
/// values (`tunables`), plus the start-up timeout. The remaining engine
/// switches are fixed constants (`official::OFFICIAL_ENV`), not tunables.
fn sched_defaults() -> ConfigTable {
    let mut table = crate::tunables::defaults();
    table.insert(READY_TIMEOUT_KEY.into(), serde_json::Value::from(DEFAULT_READY_TIMEOUT.as_secs()));
    // Pinned to the struct values (0.5 / 32 / 1.1 / 30) until the V4.1-Flash A/B of the
    // launcher defaults (SGLang's gateway values 0.3 / 64 / 1.5 / 120); then removed.
    // router_max_tree_size is unchanged.
    for (key, value) in PINNED_ROUTER_DEFAULTS.iter() {
        table.insert((*key).into(), value.clone());
    }
    table
}

/// The router defaults of this backend. Prefix affinity follows the prefix cache:
/// - cache off (`prefix_cache_mb = 0`, the default): no rank holds a reusable prefix, so the
///   threshold is 1.0 and every request goes to the least-loaded rank. With affinity at 0.5 the
///   router had sent prompts sharing a prefix to one rank until it was 32 requests ahead, and
///   under the mixed load that rank carried about twice the others' waiting queue (the slow tail
///   of a mixed-load sweep on 8x B200).
/// - cache on: 0.5 (prefix affinity), with balance 32 / 1.1 and a 30 s tree eviction (not
///   upstream's launcher values 0.3 / 64 / 1.5 / 120: an A/B of the two sets on 8x B200 showed no
///   measurable throughput difference, and the launcher values packed a group sharing a prefix
///   onto one rank). Each rank caches only the prefixes it served, so without affinity a prompt
///   seen before hits only when it lands on that rank again, about one time in eight: testkit's
///   cache-equivalence check (64 prompts, then the same 64 again) hit on 7 of 64 at 1.0 and on 64
///   of 64 at 0.5. The cost is on a load where every request shares one prefix: there 1.0 spreads
///   the prefix over all ranks and hits more (the serve README's Request routing). The default was
///   1.0 for a while after a mixed image + text load with the prefix cache on hung at 0.5 (the
///   ranks without the shared prefix queued their image requests and then encoded about twenty
///   each in one producer dispatch while the rest waited at DeepGEMM's 60 s barrier); that hang is
///   fixed and the cache-on, 0.5, mixed text-and-image case passes. `router_cache_threshold` in
///   `--config` still sets affinity explicitly, with the cache on or off.
/// - capacity divert off: a prefix match goes to the rank that holds it even when that rank's
///   in-flight count has reached its running limit, as upstream's cache-aware rule (the balance
///   thresholds still send the request to the least-loaded rank once the loads differ by that
///   much). Diverted, the request missed its whole prefix on another rank: under the
///   long-conversation C256 load on 8x B200 turning it off took the total from 0.35 to 0.89 of
///   the reference's. Without prefix affinity (the cache off) no match is computed, so it changes
///   nothing there.
static PINNED_ROUTER_DEFAULTS: std::sync::LazyLock<[(&str, serde_json::Value); 6]> = std::sync::LazyLock::new(|| [
    ("router_cache_threshold", serde_json::json!(1.0)),
    ("router_cache_threshold_with_prefix_cache", serde_json::json!(0.5)),
    ("router_balance_abs_threshold", serde_json::json!(32)),
    ("router_balance_rel_threshold", serde_json::json!(1.1)),
    ("router_eviction_interval_secs", serde_json::json!(30)),
    ("router_capacity_divert", serde_json::json!(false)),
]);

/// The image preprocessing the frontend runs (inferground-image `geometry` and
/// `prepare`), read from the checkpoint: `image_token_id` and the
/// `vision_config` planner constants, plus the processor constants the config
/// does not carry (DeepInfer `hugging_face/processor.py`: mean = std = 0.5,
/// no aspect clamp). Expanded ids keep the frontend default (vocab + 2 for the
/// first image token, vocab + 1 for the rest), as DeepInfer does.
fn vision_spec(config: &serde_json::Value) -> Result<inferground_backend::VisionSpec> {
    let vision = config.get("vision_config").context("config.json has no vision_config")?;
    let int = |v: &serde_json::Value, key: &str| {
        v.get(key).and_then(serde_json::Value::as_u64).with_context(|| format!("config.json: missing integer `{key}`"))
    };
    let image_token_id = u32::try_from(int(config, "image_token_id")?).context("image_token_id out of range")?;
    let params = serde_json::json!({
        "patch_size": int(vision, "patch_size")?,
        "downsample_ratio": int(vision, "downsample_ratio")?,
        "max_image_tokens": int(vision, "max_image_tokens")?,
        "min_pixels": int(vision, "min_pixels")?,
        "max_wh_ratio": serde_json::Value::Null,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
    });
    Ok(inferground_backend::VisionSpec { processor: "anyres-patch-grid".into(), image_token_id, params })
}

/// The embedding vocabulary: `vocab_size`, which V4.1F's `config.json` keeps
/// under `text_config` (129,280, equal to the tokenizer's id range).
fn model_vocab(config: &serde_json::Value) -> Option<u64> {
    let vocab = |v: &serde_json::Value| v.get("vocab_size").and_then(serde_json::Value::as_u64);
    vocab(config).or_else(|| config.get("text_config").and_then(vocab))
}

/// Where the grammar mask buffer lives: tmpfs when the host has one.
fn shm_root() -> Option<PathBuf> {
    let root = Path::new("/dev/shm");
    root.is_dir().then(|| root.to_path_buf())
}

/// Remove this user's launch directories (`inferground-dsv41f-<pid>-<nonce>`
/// under the temp directory and /dev/shm) whose frontend process is gone: a
/// SIGKILLed or crashed frontend cannot clean up after itself, and the mask
/// buffer alone is 24.8 MB.
fn sweep_stale_sessions() {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: getuid has no preconditions.
    let uid = unsafe { libc::getuid() };
    let me = std::process::id();
    for root in [Some(std::env::temp_dir()), shm_root()].into_iter().flatten() {
        let Ok(entries) = std::fs::read_dir(&root) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(rest) = name.to_str().and_then(|n| n.strip_prefix("inferground-dsv41f-")) else { continue };
            let Some(pid) = rest.split('-').next().and_then(|p| p.parse::<u32>().ok()) else { continue };
            let owned = entry.metadata().is_ok_and(|m| m.is_dir() && m.uid() == uid);
            if owned && pid != me && !Path::new(&format!("/proc/{pid}")).exists() {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
}

/// Export the official configuration into this process' environment, keeping
/// anything the user set explicitly (logged as `DEBUG_ENV_SET`).
/// Variables the frontend sets for each worker; not user debug switches.
const LAUNCHER_ENV: [&str; 4] = ["DS41F_RANK", "DS41F_EP_TAG", "DS41F_R10_BATCH_VOTE_GROUP", "DS41F_EP_SESSION_DIR"];

fn export_official_env(tunable_env: &[(String, String)]) {
    // One DEBUG_ENV_SET line per switch the user set (the launcher's
    // per-rank variables are not switches). A user-set variable wins over the
    // tunables and the official constants.
    let mut user: Vec<(String, String)> = std::env::vars()
        // D41F_*: the Engram ABI library's own prefix (probe_r11.cpp).
        .filter(|(k, _)| (k.starts_with("DS41F_") || k.starts_with("D41F_")) && !LAUNCHER_ENV.contains(&k.as_str()))
        .collect();
    user.sort();
    for (k, v) in &user {
        eprintln!("DEBUG_ENV_SET {k}={v}");
    }
    let user_set = |name: &str| user.iter().any(|(k, _)| k == name);
    for name in OFFICIAL_UNSET {
        if let Some(value) = std::env::var_os(name) {
            eprintln!("OFFICIAL_UNSET {name} (inherited {})", value.to_string_lossy());
            std::env::remove_var(name);
        }
    }
    for (name, value) in OFFICIAL_ENV {
        if !user_set(name) {
            std::env::set_var(name, value);
        }
    }
    for (name, value) in tunable_env {
        if !user_set(name) {
            std::env::set_var(name, value);
        }
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf)) {
        let kernels = dir.join("inferground-kernels");
        for asset in CUBIN_ASSETS {
            export_cubin_dirs(&kernels.join(CUBIN_DIR).join(asset));
        }
        export_jit_inputs(&kernels);
        export_fa4_library(&kernels);
    }
}

/// The installed FA4 vision-attention library (`<kernels>/fa4/libd41f_fa4.so`, from a licensed
/// package or ds41f-shim/fa4/build-fa4.sh --install), if present.
fn installed_fa4_library(kernels: &Path) -> Option<PathBuf> {
    Some(kernels.join("fa4").join("libd41f_fa4.so")).filter(|path| path.is_file())
}

/// Points DS41F_FA4_LIB at the installed FA4 library unless the user set it; the worker's vision
/// tower then opens it (and keeps the built-in attention when it is absent).
fn export_fa4_library(kernels: &Path) {
    if std::env::var_os("DS41F_FA4_LIB").is_none() {
        if let Some(path) = installed_fa4_library(kernels) {
            std::env::set_var("DS41F_FA4_LIB", path);
        }
    }
}

/// The engine's paths into the installed tree (the K-class kernels next to the binary), unless
/// the user set them and only where present: two of the DeepGEMM JIT's three
/// inputs (ds41f-shim `d41f_shim_vendor.cpp`: the vendored `deep_gemm` headers,
/// the CUTLASS asset) and the Engram ABI library with its DeepEP and NCCL roots. The third, the CUDA home, is the toolkit prepare assembles from the
/// pinned wheels (`worker_run`). Prepare reads the same variables, so
/// both hash and compile against the same files.
fn export_jit_inputs(kernels: &Path) -> usize {
    let mut set = 0;
    for (name, path) in installed_jit_inputs(kernels) {
        if std::env::var_os(name).is_none() {
            std::env::set_var(name, &path);
            set += 1;
        }
    }
    set
}

/// The JIT inputs present in the installed tree `kernels`, as `(variable, path)`.
fn installed_jit_inputs(kernels: &Path) -> Vec<(&'static str, PathBuf)> {
    let deps = kernels.join(JIT_DEPS_DIR);
    [
        ("DS41F_DEEPGEMM_ROOT", deps.join("deep_gemm"), "include"),
        ("DS41F_CUTLASS_DIR", deps.join("cutlass").join("include"), "cutlass"),
        // The Engram ABI library (built from ds41f-engram-abi by the build), DeepEP's
        // headers for its JIT (vendor/DeepEP/deep_ep) and the pinned NCCL wheel.
        ("DS41F_R10_NATIVE_ENGRAM_ABI", kernels.join(ENGRAM_ABI_DIR).join("libd41f_engram_r11.so"), ""),
        ("DS41F_R10_NATIVE_ENGRAM_DEEP_EP", deps.join("deep_ep"), "include"),
        ("DS41F_R10_NATIVE_ENGRAM_NCCL", kernels.join("runtime/nccl/nvidia/nccl"), "include"),
    ]
    .into_iter()
    // An empty marker: `path` itself is the file (the library).
    .filter(|(_, path, marker)| if marker.is_empty() { path.is_file() } else { path.join(marker).exists() })
    .map(|(name, path, _)| (name, path))
    .collect()
}

/// A JIT input as the worker resolves it: the variable the user set, else the installed tree's
/// path (`export_jit_inputs`). Prepare runs in the frontend process, where nothing exported
/// them, so it resolves them the same way instead of reading the bare variable.
fn jit_input(name: &str) -> Option<PathBuf> {
    resolve_jit_input(name, installed_kernels().as_deref(), &|n| std::env::var_os(n))
}

/// [`jit_input`] over an explicit environment and installed tree.
fn resolve_jit_input(name: &str, kernels: Option<&Path>, var: &dyn Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    var(name).map(PathBuf::from).or_else(|| {
        kernels.and_then(|k| installed_jit_inputs(k).into_iter().find(|(n, _)| *n == name).map(|(_, p)| p))
    })
}

/// The engine reads the Engram token map (`ds41f-cli` `engram_token_map.rs`) from
/// `DS41F_ENGRAM_TOKEN_MAP`, falling back to the source tree it was built from, which an
/// installed binary does not have (measured: every rank failed on the first
/// request). The engine build carries the committed table and each worker installs it in the
/// session directory unless the user set the variable.
pub const ENGRAM_TOKEN_MAP_ENV: &str = "DS41F_ENGRAM_TOKEN_MAP";
#[cfg(feature = "engine")]
const ENGRAM_TOKEN_MAP: &[u8] = include_bytes!("../../data/engram-token-map.u32le");
#[cfg(not(feature = "engine"))]
const ENGRAM_TOKEN_MAP: &[u8] = &[];
/// One u32 per vocabulary entry (129,280).
#[cfg(feature = "engine")]
const _: () = assert!(ENGRAM_TOKEN_MAP.len() == 129_280 * 4);
/// The engine build serves on the device, so the index chunk probe (`DS41F_INDEX_CHUNK_PROBE`,
/// diagnostics) has its device path in the same binary.
#[cfg(feature = "engine")]
const _: () = assert!(
    ds41f_cli::serve_rank::INDEX_CHUNK_PROBE_DEVICE_BUILD,
    "the engine build must compile the index chunk probe's device path"
);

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
        eprintln!("inferground: dsv41f open-file limit {soft} -> {target}");
    } else {
        eprintln!(
            "inferground: dsv41f open-file limit stays {soft} (raising it to {target} failed: {}); \
             about that many client connections can be open at once",
            std::io::Error::last_os_error()
        );
    }
}

/// Write the carried Engram token map to `<session_dir>/engram-token-map.u32le` (through a
/// per-rank temporary file and a rename, so concurrent ranks never see a partial file) and
/// point `DS41F_ENGRAM_TOKEN_MAP` at it. Nothing to do when the user set the variable or the
/// build carries no table (mock). Returns the path it exported.
fn install_engram_token_map(session_dir: &Path, rank: u16) -> Result<Option<std::path::PathBuf>> {
    if std::env::var_os(ENGRAM_TOKEN_MAP_ENV).is_some() || ENGRAM_TOKEN_MAP.is_empty() {
        return Ok(None);
    }
    let path = session_dir.join("engram-token-map.u32le");
    let partial = session_dir.join(format!(".engram-token-map.u32le.{rank}.{}", std::process::id()));
    std::fs::write(&partial, ENGRAM_TOKEN_MAP).with_context(|| format!("write {}", partial.display()))?;
    std::fs::rename(&partial, &path).with_context(|| format!("install {}", path.display()))?;
    std::env::set_var(ENGRAM_TOKEN_MAP_ENV, &path);
    Ok(Some(path))
}

/// Where the JIT inputs live under `inferground-kernels` (kernels.toml dests).
pub const JIT_DEPS_DIR: &str = "dsv41f-deps";
/// Where the build installs the Engram C ABI library, under `inferground-kernels/`.
pub const ENGRAM_ABI_DIR: &str = "dsv41f-deps/engram";

/// Point every `DS41F_*_DIR` kernel variable at the fetched cubin tree
/// (`<root>/<ENV>/kernel.cubin`) unless the user set it.
fn export_cubin_dirs(root: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(root) else { return 0 };
    let mut set = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("DS41F_") && name.ends_with("_DIR") && entry.path().join("kernel.cubin").is_file()
            && std::env::var_os(&name).is_none()
        {
            std::env::set_var(&name, entry.path());
            set += 1;
        }
    }
    set
}

/// Open the rank's engine (`ds41f_cli::serve_rank`), behind the `engine`
/// feature until the optimization line lands the library target on main.
#[cfg(feature = "engine")]
fn open_engine(payload: &WorkerPayload, rank: u16) -> Result<Box<dyn RankEngine>, String> {
    let config = ds41f_cli::serve_rank::ServeRankConfig {
        weights: payload.weights.clone(),
        rank,
        width: MAX_RUNNING_PER_RANK as usize,
        // The same length the worker exported as DS41F_OSS_MAX_MODEL_LEN (`launch`).
        max_context: engine_model_len(payload.max_model_len.min(ENGINE_LIMITS.max_model_len)) as usize,
        vote_group: payload.group.clone(),
        prefix_cache: crate::prefix_cache::size_for_mb(payload.prefix_cache_mb, crate::prefix_cache::page_bytes()).map(|(pages, state_slots)| {
            ds41f_cli::serve_rank::PrefixCacheSize { pages: pages as usize, state_slots: state_slots as usize }
        }),
    };
    // Logit processors: one penalty slot per running request and min-p buffers for every row of a verify
    // launch (NEXTN + 1 per request), all reserved before the model loads (the KV arena sizes
    // itself from the memory left) and reported here.
    let width = MAX_RUNNING_PER_RANK as usize;
    let rows = width * (NEXTN as usize + 1);
    let make = || -> Result<Box<dyn ds41f_cli::serve_rank::LogitDevice>, String> {
        let device = crate::logit_device::SamplingDevice::new(width, rows)?;
        eprintln!(
            "dsv41f worker rank {rank}: logit processors reserved {} MiB ({width} penalty slots, {rows} min-p rows)",
            device.reserved_bytes() >> 20
        );
        Ok(Box::new(device))
    };
    let mut rank_engine = ds41f_cli::serve_rank::ServeRank::open_with(&config, Some(&make))?;
    if let Some(layout) = rank_engine.prefix_cache_layout() {
        // The byte budget was split with the documented page and slot sizes; a different engine
        // layout only makes the reservation differ from prefix_cache_mb, which is reported.
        let bytes = layout.pages * layout.page_bytes + layout.state_slots * layout.state_slot_bytes;
        eprintln!(
            "dsv41f worker rank {rank}: prefix cache reserved {} MiB ({} pages of {} B, {} snapshot slots of {} B)",
            bytes >> 20, layout.pages, layout.page_bytes, layout.state_slots, layout.state_slot_bytes
        );
        if layout.page_bytes as u64 != crate::prefix_cache::page_bytes()
            || layout.state_slot_bytes as u64 != crate::cache_spec::swa_snapshot_bytes()
        {
            eprintln!("dsv41f worker rank {rank}: the engine's prefix cache page or slot size differs from the documented one");
        }
        // Diagnostics (`DS41F_SERVE_PREFIX_CACHE_IDLE=1`, default off): reserve the pool but never
        // admit, install or capture, which tells the reservation's cost from the copies'.
        if std::env::var("DS41F_SERVE_PREFIX_CACHE_IDLE").as_deref() == Ok("1") {
            eprintln!("dsv41f worker rank {rank}: prefix cache reserved but idle (DS41F_SERVE_PREFIX_CACHE_IDLE=1)");
        } else {
            let (pages, slots) = (layout.pages as u32, layout.state_slots as u32);
            let host = match payload.host_cache_bytes {
                0 => None,
                bytes => {
                    let started = Instant::now();
                    let built = crate::host_tier::engine_host_tier(&rank_engine, bytes, disk_tier(payload));
                    let pin_ms = started.elapsed().as_millis() as u64;
                    eprintln!("{}", host_tier_line(rank, payload, built.as_ref().map(|h| h.pinned_bytes()), pin_ms));
                    // A host tier that cannot be built degrades to the device tier, never stops a start-up.
                    built.ok()
                }
            };
            let index = match host {
                Some(host) => {
                    eprintln!(
                        "dsv41f worker rank {rank}: host tier {} pages, {} snapshot slots, write-through",
                        host.pages, host.state_slots
                    );
                    crate::prefix_cache::RankPrefixCache::with_host(pages, slots, host)?
                }
                None => crate::prefix_cache::RankPrefixCache::new(pages, slots)?,
            };
            rank_engine.set_prefix_index(Box::new(index))?;
        }
    }
    // Every rank reaches the first lockstep vote within the group's 120 s only if the start-up
    // work before it took about as long everywhere; pinning the host tier does not (ranks of one
    // start differ by minutes), so the group meets here first with the start-up's own timeout.
    rank_engine.sync_group(START_BARRIER_TIMEOUT)?;
    // Every graph bucket captured before the rank reports ready (`ServeRank::warm_up`; the
    // whole group runs it together). DS41F_SERVE_WARMUP=0 skips it (diagnostics).
    if std::env::var("DS41F_SERVE_WARMUP").as_deref() != Ok("0") {
        let started = Instant::now();
        let steps = rank_engine.warm_up()?;
        eprintln!("dsv41f worker rank {rank}: warm-up ran {steps} steps in {:.1} s", started.elapsed().as_secs_f64());
    }
    Ok(Box::new(EngineRank(rank_engine, payload.seed_salt)))
}

/// The disk tier of a worker: its directory, its cap and the format tag of this build and weights.
#[cfg(any(feature = "engine", feature = "mock-engine"))]
fn disk_tier(payload: &WorkerPayload) -> Option<(std::path::PathBuf, u64, String)> {
    payload.disk_cache.clone().map(|(dir, bytes)| {
        let stamp = inferground_backend::prepare::kernel_stamp(KERNELS_TOML);
        (dir, bytes, crate::host_tier::storage_format_tag(&stamp, &payload.weights, crate::prefix_cache::page_bytes()))
    })
}

/// CPU integration build: the deterministic mock engine over a cross-process
/// vote group (one per launch, named after the launch group).
#[cfg(all(feature = "mock-engine", not(feature = "engine")))]
fn open_engine(payload: &WorkerPayload, rank: u16) -> Result<Box<dyn RankEngine>, String> {
    use crate::mock_engine::{GroupHandle, MockEngine, SocketGroup};
    let group = SocketGroup::join(&payload.group, rank, usize::from(WORLD), ACCEPT_TIMEOUT)?;
    // The mock pins nothing: its HOST_TIER line has the engine's format with pin_ms 0.
    let page_bytes = crate::prefix_cache::page_bytes();
    if let Some((pages, slots)) = crate::host_tier::host_split(payload.host_cache_bytes, page_bytes) {
        let bytes = u64::from(pages) * page_bytes + u64::from(slots) * crate::cache_spec::swa_snapshot_bytes();
        eprintln!("{}", host_tier_line(rank, payload, Ok(bytes), 0));
    }
    Ok(Box::new(MockEngine::with_tiers(rank, GroupHandle::Socket(group), None, payload.host_cache_bytes, disk_tier(payload))))
}

#[cfg(not(any(feature = "engine", feature = "mock-engine")))]
fn open_engine(_payload: &WorkerPayload, _rank: u16) -> Result<Box<dyn RankEngine>, String> {
    Err("this build does not link the DSV41F engine (feature `engine` is off)".into())
}

/// The frontend's masks of a step by request id, each request's rows (legal drafts + 1) copied
/// out of the mask region.
#[cfg(feature = "engine")]
fn request_masks(
    masks: &crate::rank_loop::StepMasks<'_>,
) -> Result<std::collections::HashMap<u64, ds41f_cli::serve_rank::RequestMask>, String> {
    let mut by_rid = std::collections::HashMap::new();
    for row in masks.rows {
        let rows = (0..=row.legal_draft as usize)
            .map(|i| masks.row(row.row as usize + i).map(<[u32]>::to_vec).ok_or("mask row outside the region"))
            .collect::<Result<Vec<_>, _>>()?;
        by_rid.insert(row.rid.0, ds41f_cli::serve_rank::RequestMask { rows, accepted: row.accepted });
    }
    Ok(by_rid)
}

/// [`RankEngine`] over the engine's serve adapter.
#[cfg(feature = "engine")]
struct EngineRank(ds41f_cli::serve_rank::ServeRank, u64);

#[cfg(feature = "engine")]
impl RankEngine for EngineRank {
    fn rank(&self) -> u16 {
        self.0.rank()
    }
    fn world(&self) -> usize {
        self.0.world()
    }
    fn group_count(&mut self, flag: bool) -> Result<usize, String> {
        self.0.group_count(flag)
    }
    fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String> {
        let seed = request.sampling.seed.unwrap_or_else(|| default_seed(self.1, request.rid.0));
        let s = &request.sampling;
        let params = ds41f_cli::serve_rank::RowParams::new(s.temperature, s.top_p, u32::try_from(s.top_k).unwrap_or(0))?;
        let processing = ds41f_cli::serve_rank::LogitProcessing {
            frequency_penalty: s.frequency_penalty,
            presence_penalty: s.presence_penalty,
            repetition_penalty: s.repetition_penalty,
            logit_bias: s.logit_bias.clone(),
            min_p: s.min_p,
        };
        // Image requests use the prefix cache only for their text before the first image
        // (`RankPrefixCache::admit`: expanded placeholder ids are the same for any image of one
        // size, so the key stops at the image).
        let images = request
            .images
            .iter()
            .map(|image| {
                Ok(ds41f_cli::serve_rank::ServeImage {
                    start: image.start as usize,
                    span: image.span as usize,
                    rgb: std::sync::Arc::new(crate::ipc::base64_decode(&image.rgb)?),
                    width: image.width as usize,
                    height: image.height as usize,
                    source: (image.source[0] as usize, image.source[1] as usize),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        if images.is_empty() {
            return self.0.submit(
                request.rid.0, &request.input_ids, request.max_new_tokens, seed, params, request.logprobs, request.grammar,
                processing, request.cache_salt.as_deref(),
            );
        }
        self.0.submit_images(
            request.rid.0, &request.input_ids, request.max_new_tokens, seed, params, request.logprobs, request.grammar,
            processing, request.cache_salt.as_deref(), images,
        )
    }
    fn finish_early(&mut self, rid: RequestId) -> bool {
        self.0.finish_early(rid.0)
    }
    fn has_unfinished(&self) -> bool {
        self.0.has_unfinished()
    }
    fn step(&mut self) -> Result<crate::rank_loop::StepOutput, String> {
        let step = self.0.step()?;
        Ok(step_output(step))
    }
    fn step_begin(&mut self) -> Result<Option<crate::rank_loop::DraftRequest>, String> {
        let rows = self.0.step_begin()?;
        Ok((!rows.is_empty()).then(|| crate::rank_loop::DraftRequest {
            rows: rows.into_iter().map(|(rid, draft)| (RequestId(rid), draft)).collect(),
        }))
    }
    fn step_finish(&mut self, masks: &crate::rank_loop::StepMasks<'_>) -> Result<crate::rank_loop::StepOutput, String> {
        Ok(step_output(self.0.step_finish(&request_masks(masks)?)?))
    }
    fn note_mask_wait(&mut self, waited: std::time::Duration) {
        self.0.note_mask_wait(waited)
    }
    fn masks_late(&self) -> bool {
        self.0.masks_late()
    }
    fn step_finish_late(
        &mut self,
        wait: &mut dyn FnMut() -> Result<Vec<crate::ipc::MaskRow>, String>,
        bitmap: &[u32],
        words: usize,
    ) -> Result<crate::rank_loop::StepOutput, String> {
        let mut masks = || request_masks(&crate::rank_loop::StepMasks { rows: &wait()?, bitmap, words });
        Ok(step_output(self.0.step_finish_late(&mut masks)?))
    }
    fn load(&self) -> RankLoad {
        let load = self.0.load();
        // The on-demand KV arena in 128-token pages, used and total (the prefix cache's own pages
        // are not in it); the static layout has no total and reports its blocks.
        let (kv_used_pages, kv_total_pages) = match load.kv_pages {
            Some((total, free)) => (total - free.min(total), total),
            None => (load.kv_blocks, 0),
        };
        RankLoad { running: load.running, queued: load.queued, kv_used_pages, kv_total_pages, ..RankLoad::default() }
    }
    fn flush_cache(&mut self, device: bool, host: bool) -> Result<(), String> {
        self.0.flush_prefix_cache_tiers(device, host)
    }
    fn cache_tick(&mut self) -> Result<usize, String> {
        self.0.prefix_cache_tick()
    }
    fn idle(&mut self) -> Result<(), String> {
        self.0.idle()
    }
    fn cache_counters(&self) -> Option<crate::ipc::CacheTierCounters> {
        self.0.prefix_cache_counters().map(|c| crate::ipc::CacheTierCounters {
            queried_tokens: c.queried_tokens,
            device_hit_tokens: c.device_hit_tokens,
            host_hit_tokens: c.host_hit_tokens,
            host_backup_tokens: c.host_backup_tokens,
            host_backup_bytes: c.host_backup_bytes,
            host_load_back_bytes: c.host_load_back_bytes,
            disk_prefetched_tokens: c.disk_prefetched_tokens,
            disk_prefetch_unfulfilled_tokens: c.disk_prefetch_unfulfilled_tokens,
            disk_backup_pages: c.disk_backup_pages,
        })
    }
}

#[cfg(feature = "engine")]
fn step_output(step: ds41f_cli::serve_rank::ServeStep) -> crate::rank_loop::StepOutput {
    crate::rank_loop::StepOutput {
        emitted: step.emitted.into_iter().map(|(rid, ids)| (RequestId(rid), ids)).collect(),
        retired: step.retired.into_iter().map(RequestId).collect(),
        logprobs: step
            .logprobs
            .into_iter()
            .map(|(rid, list)| {
                let list = list
                    .into_iter()
                    .map(|t| inferground_backend::TokenLogprob { token: t.token, logprob: t.logprob, top: t.top })
                    .collect();
                (RequestId(rid), list)
            })
            .collect(),
        failed: step.failed.into_iter().map(|(rid, reason)| (RequestId(rid), reason)).collect(),
    }
}

impl RankEngine for Box<dyn RankEngine> {
    fn rank(&self) -> u16 {
        (**self).rank()
    }
    fn world(&self) -> usize {
        (**self).world()
    }
    fn group_count(&mut self, flag: bool) -> Result<usize, String> {
        (**self).group_count(flag)
    }
    fn submit(&mut self, request: &WorkerRequest) -> Result<u32, String> {
        (**self).submit(request)
    }
    fn finish_early(&mut self, rid: RequestId) -> bool {
        (**self).finish_early(rid)
    }
    fn has_unfinished(&self) -> bool {
        (**self).has_unfinished()
    }
    fn step(&mut self) -> Result<crate::rank_loop::StepOutput, String> {
        (**self).step()
    }
    fn load(&self) -> RankLoad {
        (**self).load()
    }
    fn flush_cache(&mut self, device: bool, host: bool) -> Result<(), String> {
        (**self).flush_cache(device, host)
    }
    fn cache_tick(&mut self) -> Result<usize, String> {
        (**self).cache_tick()
    }
    fn idle(&mut self) -> Result<(), String> {
        (**self).idle()
    }
    fn cache_counters(&self) -> Option<crate::ipc::CacheTierCounters> {
        (**self).cache_counters()
    }
    fn step_begin(&mut self) -> Result<Option<crate::rank_loop::DraftRequest>, String> {
        (**self).step_begin()
    }
    fn step_finish(&mut self, masks: &crate::rank_loop::StepMasks<'_>) -> Result<crate::rank_loop::StepOutput, String> {
        (**self).step_finish(masks)
    }
    fn note_mask_wait(&mut self, waited: std::time::Duration) {
        (**self).note_mask_wait(waited)
    }
    fn masks_late(&self) -> bool {
        (**self).masks_late()
    }
    fn step_finish_late(
        &mut self,
        wait: &mut dyn FnMut() -> Result<Vec<crate::ipc::MaskRow>, String>,
        bitmap: &[u32],
        words: usize,
    ) -> Result<crate::rank_loop::StepOutput, String> {
        (**self).step_finish_late(wait, bitmap, words)
    }
}

/// A worker ignores SIGINT and SIGTERM: the frontend owns shutdown (it drains, sends
/// `Shutdown` and kills what is left), and its death still kills the worker (`PR_SET_PDEATHSIG`
/// is SIGKILL). A stop signal sent to the whole process group (Ctrl-C in a terminal, a service
/// manager stopping the group) otherwise ends a worker before the frontend's drain starts, and
/// the frontend reports the lost rank as a backend failure and exits non-zero.
fn ignore_stop_signals() {
    // SAFETY: setting a signal disposition to SIG_IGN installs no handler code.
    unsafe {
        libc::signal(libc::SIGTERM, libc::SIG_IGN);
        libc::signal(libc::SIGINT, libc::SIG_IGN);
    }
}

fn worker_run(args: &WorkerArgs) -> Result<()> {
    worker_init()?;
    ignore_stop_signals();
    let payload: WorkerPayload = serde_json::from_str(&args.payload).context("worker payload")?;
    let mut stream = connect_abstract(&args.ipc).context("connect to the frontend")?;
    write_frame(&mut stream, &ToFrontend::Hello { rank: args.rank })?;
    export_official_env(&payload.tunable_env);
    let roots = payload.jit_roots.clone().unwrap_or_else(|| JitRoots::session(&payload.session_dir));
    if std::env::var_os("DG_JIT_CACHE_DIR").is_none() {
        std::env::set_var("DG_JIT_CACHE_DIR", jit_cache_dirs(&roots.dg, &payload.artifacts_dir));
    }
    if std::env::var_os("EP_JIT_CACHE_DIR").is_none() {
        let mut dirs = vec![roots.ep.clone()];
        let prepared = payload.artifacts_dir.join(JIT_ARTIFACT).join(JIT_EP_DIR);
        if prepared.is_dir() {
            dirs.push(prepared);
        }
        std::env::set_var("EP_JIT_CACHE_DIR", dirs.iter().map(|d| d.to_string_lossy()).collect::<Vec<_>>().join(":"));
    }
    // The toolkit prepare assembled (DeepJIT reads `nvcc --version` for its keys).
    let toolkit = payload.artifacts_dir.join(JIT_ARTIFACT).join(JIT_TOOLKIT_DIR);
    if std::env::var_os("DS41F_CUDA_HOME").is_none() && toolkit.join("bin").join("nvcc").is_file() {
        std::env::set_var("DS41F_CUDA_HOME", &toolkit);
    }
    install_engram_token_map(&payload.session_dir, args.rank)?;
    let mut engine = match open_engine(&payload, args.rank) {
        Ok(engine) => engine,
        Err(reason) => {
            write_frame(&mut stream, &ToFrontend::Failed { rank: args.rank, reason: reason.clone() })?;
            bail!(reason);
        }
    };
    let masks = match &payload.grammar_masks {
        Some(file) => Some(WorkerMasks::open(file, args.rank).with_context(|| format!("map {}", file.path.display()))?),
        None => None,
    };
    serve_connection(stream, &mut engine, LoopConfig::default(), masks.as_ref()).map_err(|reason| anyhow!(reason))
}

impl ModelBackend for Backend {
    fn validate_config(sched: &ConfigTable) -> Result<(), String> {
        crate::tunables::validate(sched)
    }

    /// The allocation pool `launch` picks (`alloc_pool_mb = 0` reads back as the value in effect)
    /// and the hot-block reserve it sets for that pool; `long_dispatch_rows` where the prefill
    /// budget is too small for it.
    fn derived_config(sched: &ConfigTable, max_model_len: u32) -> ConfigTable {
        let pool = launch_alloc_pool(sched, launch_model_len(max_model_len));
        let mut out = pool.derived();
        out.extend(launch_keep_hot(&pool).derived());
        if let Some(rows) = launch_long_dispatch_rows(sched, launch_model_len(max_model_len)) {
            out.extend(rows.derived());
        }
        out
    }

    /// The tiers `launch` builds ([`crate::host_tier::plan_tiers`]), the device prefix cache
    /// from `[scheduler] prefix_cache_mb`.
    fn cache_tiers(sched: &ConfigTable, _max_model_len: u32, cache: &CacheSpec) -> ConfigTable {
        crate::host_tier::cache_tiers_table(
            cache.host_bytes,
            cache.disk_dir.as_deref(),
            cache.disk_bytes,
            crate::tunables::prefix_cache_mb(sched),
            WORLD,
            crate::prefix_cache::page_bytes(),
        )
    }

    /// Peak host RSS of a full-load server with the host tier off (front end and the eight
    /// workers: 557.9 GiB measured; 555 GiB PSS at the 32K tier under the official load), plus
    /// 10 %, rounded up to 16 GiB.
    fn host_memory_reserve() -> Option<u64> {
        Some(HOST_MEMORY_RESERVE)
    }

    /// The Engram C ABI library the build compiles into the install
    /// (`ds41f-engram-abi/build.sh`, no kernels.toml entry delivers it); the
    /// CPU mock engine never loads it.
    fn kernel_dirs() -> Vec<String> {
        if cfg!(feature = "mock-engine") { Vec::new() } else { vec![ENGRAM_ABI_DIR.into()] }
    }

    /// What this binary compiled in: whether it links the engine and, when it does, the
    /// ds41f-shim build switches (`ds41f_shim::BUILD_CAPS`). The official build
    /// (build-check.toml) has the engine and the first five switches on and `shim_stub` off.
    fn build_caps() -> Vec<(String, String)> {
        let flag = |on: bool| if on { "true" } else { "false" }.to_string();
        #[allow(unused_mut)]
        let mut caps = vec![("engine".to_string(), flag(cfg!(feature = "engine")))];
        #[cfg(feature = "engine")]
        caps.extend(ds41f_shim::BUILD_CAPS.iter().map(|(name, on)| (name.to_string(), flag(*on))));
        caps
    }

    fn build_info() -> BuildInfo {
        BuildInfo {
            model: MODEL_ID.into(),
            hw: HW_ID.into(),
            cuda_arch: "sm_100a".into(),
            kernel_stamp: inferground_backend::prepare::kernel_stamp(KERNELS_TOML),
            deps: vec![
                ("deepinfer".into(), "774ce244".into()),
                ("libtorch".into(), "2.13.0+cu132".into()),
                ("nccl".into(), "2.32.3".into()),
            ],
        }
    }

    fn profile(weights: &WeightsInfo) -> Result<ModelProfile> {
        let mut profile = hf_profile(
            weights,
            &StaticProfile {
                served_name: "deepseek-v4.1-flash",
                architectures: &[ARCHITECTURE],
                tool_parser: Some("deepseekv41"),
                reasoning_parser: Some("deepseek-v41"),
                max_model_len: ENGINE_LIMITS.max_model_len,
                sched_defaults: sched_defaults(),
                default_max_queued_requests: DEFAULT_MAX_QUEUED,
                default_kv_host_cache_bytes: DEFAULT_KV_HOST_CACHE_BYTES,
            },
        )?;
        profile.vision = Some(vision_spec(&weights.config)?);
        Ok(profile)
    }

    fn launch(spec: LaunchSpec) -> Result<Self> {
        // Must run on the main thread: PR_SET_PDEATHSIG follows the spawning thread.
        crate::tunables::validate(&spec.sched).map_err(|e| anyhow!(e))?;
        // Before any worker starts, so they inherit it too.
        raise_open_file_limit();
        // Variable length: every engine (main, placeholder, draft RoPE
        // table) is sized for this length; prompt plus output must fit it.
        // The DeepGEMM JIT's inputs, checked before any worker starts: a worker without them
        // fails deep inside the engine (a DeepJIT assertion on an empty include path).
        #[cfg(feature = "engine")]
        if let Some(problem) = jit_inputs_problem(&spec.artifacts_dir, installed_kernels().as_deref(), &|name| std::env::var_os(name)) {
            bail!("{problem}");
        }
        let model_len = launch_model_len(spec.max_model_len);
        // The index-K page layout (an exported switch, not a `[scheduler]` key): the workers
        // inherit it and the engine refuses an unknown value, so refuse it before they start.
        let index_k = std::env::var(crate::prefix_cache::INDEX_K_COMPACT_ENV).ok();
        if crate::prefix_cache::index_k_compact_from(index_k.as_deref()).map_err(|e| anyhow!(e))? {
            eprintln!(
                "dsv41f index-K pages: compact ({} B per cache page; {}=1)",
                crate::prefix_cache::page_bytes(),
                crate::prefix_cache::INDEX_K_COMPACT_ENV
            );
        }
        let mut tunable_env: Vec<(String, String)> =
            crate::tunables::engine_env(&spec.sched, spec.speculative_enabled(), model_len)
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
        // The allocation pool picked for this length and prefix cache.
        let pool = launch_alloc_pool(&spec.sched, model_len);
        for line in pool.log_lines() {
            eprintln!("{line}");
        }
        // The hot-block reserve follows the pool in effect (an exported pool size included); an
        // exported value that is not a whole number of MiB is refused here before any worker starts.
        let keep_hot = launch_keep_hot(&pool);
        let keep_hot_mb = keep_hot.check().map_err(|e| anyhow!(e))?;
        eprintln!("{}", keep_hot.log_line());
        if let Some(entry) = tunable_env.iter_mut().find(|(k, _)| k.as_str() == crate::tunables::ALLOC_POOL_KEEP_HOT_ENV) {
            entry.1 = keep_hot_mb.to_string();
        }
        // A long dispatch above the prefill budget: the default follows the budget, another value is
        // refused here rather than by every worker.
        match launch_long_dispatch_rows(&spec.sched, model_len) {
            Some(crate::tunables::LongDispatchRows::Lowered { rows, basis }) => {
                eprintln!("inferground: dsv41f long_dispatch_rows = {rows} (auto: {basis})");
                if let Some(entry) = tunable_env.iter_mut().find(|(k, _)| k.as_str() == crate::tunables::LONG_DISPATCH_ROWS_ENV) {
                    entry.1 = rows.to_string();
                }
            }
            Some(crate::tunables::LongDispatchRows::Refused(why)) => bail!("{why}"),
            None => {}
        }
        tunable_env.push(("DS41F_OSS_MAX_MODEL_LEN".into(), model_len.to_string()));
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
        let group = format!("inferground-dsv41f-{}-{nonce}", std::process::id());
        let listener = bind_abstract(&group)?;
        sweep_stale_sessions();
        let session_dir = std::env::temp_dir().join(&group);
        std::fs::create_dir_all(&session_dir).with_context(|| format!("create {}", session_dir.display()))?;
        let mut launch_dirs = vec![session_dir.clone()];
        let jit_roots = JitRoots::pick(&session_dir, &spec.artifacts_dir, crate::tunables::persistent_jit(&spec.sched));
        for var in JIT_ROOT_OVERRIDES {
            if let Some(value) = std::env::var_os(var).filter(|v| !v.is_empty()) {
                eprintln!(
                    "inferground: WARN {var} is set ({}): the JIT cache prepared under --cache-dir is not used, \
                     so instances compile after ready",
                    value.to_string_lossy()
                );
            }
        }
        let jit_baseline = jit_roots.entries();
        // Grammar masks: one shared buffer for every rank, one row per token
        // of the model vocabulary (admission checks each matcher against it).
        let vocab = model_vocab(&spec.weights.config);
        let grammar = match vocab.filter(|_| ENGINE_FEATURES.grammar) {
            Some(vocab) => {
                let layout = MaskLayout::for_vocab(WORLD, vocab as usize);
                // On tmpfs: the buffer is rewritten every step and never needs
                // to reach a disk (the session directory sits on the root fs).
                let dir = shm_root().map_or_else(|| session_dir.clone(), |root| root.join(&group));
                std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
                if dir != session_dir {
                    launch_dirs.push(dir.clone());
                }
                let path = dir.join(crate::mask_buffer::FILE_NAME);
                let masks = FrontendMasks::create(&path, layout).with_context(|| format!("create {}", path.display()))?;
                Some((MaskFile { path, layout }, GrammarSetup { masks, threads: spec.grammar_mask_threads() }))
            }
            None => None,
        };
        let tiers = crate::host_tier::plan_tiers(
            spec.cache.host_bytes,
            spec.cache.disk_dir.as_deref(),
            spec.cache.disk_bytes,
            crate::tunables::prefix_cache_mb(&spec.sched),
            WORLD,
            crate::prefix_cache::page_bytes(),
        )
        .map_err(|e| anyhow!(e))?;
        for line in &tiers.log {
            eprintln!("{line}");
        }
        let payload = serde_json::to_string(&WorkerPayload {
            weights: spec.weights.path.clone(),
            artifacts_dir: spec.artifacts_dir.clone(),
            max_model_len: spec.max_model_len,
            group: group.clone(),
            session_dir: session_dir.clone(),
            tunable_env,
            seed_salt: {
                use std::hash::BuildHasher;
                std::collections::hash_map::RandomState::new().hash_one(nonce)
            },
            grammar_masks: grammar.as_ref().map(|(file, _)| file.clone()),
            prefix_cache_mb: crate::tunables::prefix_cache_mb(&spec.sched),
            host_cache_bytes: tiers.host_bytes_per_rank,
            host_cache_origin: Some({
                let origin = spec.host_tier_origin();
                (origin.source, origin.available, origin.reserve)
            }),
            disk_cache: tiers.disk.clone(),
            jit_roots: Some(jit_roots.clone()),
        })?;
        let (alloc_conf, alloc_conf_line) =
            crate::official::worker_alloc_conf(|name| std::env::var_os(name).map(|value| value.to_string_lossy().into_owned()));
        eprintln!("{alloc_conf_line}");
        let mut children = Vec::new();
        for rank in 0..WORLD {
            let args = WorkerArgs { rank, world: WORLD, ipc: group.clone(), payload: payload.clone() };
            let child = spawn_worker(&spec.worker_exe, &args, |cmd| {
                cmd.env("DS41F_RANK", rank.to_string())
                    .env("DS41F_EP_TAG", &group)
                    .env("DS41F_R10_BATCH_VOTE_GROUP", &group)
                    .env("DS41F_EP_SESSION_DIR", &session_dir);
                if let Some((name, value)) = alloc_conf {
                    cmd.env(name, value);
                }
            });
            match child {
                Ok(child) => children.push(child),
                Err(error) => {
                    for mut c in children {
                        let _ = c.kill();
                    }
                    return Err(error);
                }
            }
        }
        let streams = match accept_workers(&listener, WORLD) {
            Ok(streams) => streams,
            Err(error) => {
                for mut c in children {
                    let _ = c.kill();
                }
                return Err(error);
            }
        };
        let mut backend = Self::from_streams(
            streams,
            spec.max_model_len,
            spec.max_queued_requests,
            ENGINE_LIMITS,
            ENGINE_FEATURES,
            grammar.map(|(_, setup)| setup),
        )?;
        // Image input follows `[scheduler] vision` (the workers opened the vision tower).
        backend.capabilities.vision = crate::tunables::vision(&spec.sched);
        backend.shared.host_tier.store(tiers.host_bytes_per_rank > 0, Ordering::Relaxed);
        *backend.children.lock().expect("children lock") = children;
        *backend.session_dir.lock().expect("session dir lock") = launch_dirs;
        *backend.jit.lock().expect("jit lock") = Some((jit_roots, jit_baseline));
        let timeout = spec
            .sched
            .get(READY_TIMEOUT_KEY)
            .and_then(serde_json::Value::as_u64)
            .map_or(DEFAULT_READY_TIMEOUT, Duration::from_secs);
        if let Err(error) = backend.wait_ready(timeout) {
            backend.shared.stopping.store(true, Ordering::SeqCst);
            backend.kill_children();
            return Err(error);
        }
        Ok(backend)
    }

    fn worker_main(args: WorkerArgs) -> ! {
        match worker_run(&args) {
            Ok(()) => std::process::exit(0),
            Err(error) => {
                eprintln!("dsv41f worker rank {}: {error:#}", args.rank);
                std::process::exit(1)
            }
        }
    }

    fn default_config() -> &'static str {
        crate::tunables::DEFAULT_CONFIG
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// The stop token counts as output, as SGLang and vLLM count it; the rank loop
    /// sends its logprob entry with `End`.
    fn counts_stop_token(&self) -> bool {
        true
    }

    fn warmup_input_len(&self) -> Option<u32> {
        self.shared.limits.warmup_prompt_len()
    }

    fn submit(&self, req: GenRequest, sink: EventSink) -> Result<ReqHandle, Reject> {
        let shared = &self.shared;
        if *shared.health.lock().expect("health lock") != Health::Ready {
            return Err(self.reject(Reject::Busy));
        }
        let images = match wire_images(&req.mm, req.input_ids.len(), self.capabilities.vision) {
            Ok(images) => images,
            Err(reason) => return Err(self.reject(Reject::Invalid(reason))),
        };
        if let Some(matcher) = &req.grammar {
            let Some(link) = &shared.grammar else {
                return Err(self.reject(Reject::Invalid("structured output is not supported by this build yet".into())));
            };
            if matcher.vocab_words() != link.words {
                return Err(self.reject(Reject::Invalid(format!(
                    "grammar bitmap has {} words per row, the model needs {}",
                    matcher.vocab_words(),
                    link.words
                ))));
            }
        }
        if let Some(k) = req.logprobs {
            let max = self.capabilities.max_top_logprobs;
            if max == 0 {
                return Err(self.reject(Reject::Invalid("logprobs are not supported by this build yet".into())));
            }
            if k > max {
                return Err(self.reject(Reject::Invalid(format!("top_logprobs must be at most {max}"))));
            }
        }
        if let Some(reason) = unsupported_sampling(&req.sampling) {
            return Err(self.reject(Reject::Invalid(reason)));
        }
        let prompt = u32::try_from(req.input_ids.len()).unwrap_or(u32::MAX);
        let max_len = self.capabilities.max_model_len;
        let limits = EngineLimits { max_model_len: max_len, ..shared.limits };
        match limits.admit(prompt, req.max_new_tokens) {
            Ok(_) => {}
            Err(AdmitError::TooLong { max }) => return Err(self.reject(Reject::TooLong { max })),
            Err(AdmitError::Invalid(reason)) => return Err(self.reject(Reject::Invalid(reason.into()))),
            Err(AdmitError::Unsupported(reason)) => return Err(self.reject(Reject::Invalid(reason))),
        }
        let rank = {
            let mut inflight = shared.inflight.lock().expect("inflight lock");
            let total: u32 = inflight.iter().sum();
            if total >= shared.max_queued + u32::from(shared.world) * MAX_RUNNING_PER_RANK {
                drop(inflight);
                return Err(self.reject(Reject::Busy));
            }
            let rank = match req.routed_rank {
                Some(rank) if rank < shared.world => rank,
                Some(rank) => {
                    drop(inflight);
                    return Err(self.reject(Reject::Invalid(format!("routed rank {rank} out of range"))));
                }
                None => (0..shared.world).min_by_key(|&r| (inflight[r as usize], r)).expect("world > 0"),
            };
            {
                let mut routes = shared.routes.lock().expect("routes lock");
                if routes.contains_key(&req.rid) {
                    drop(routes);
                    drop(inflight);
                    return Err(self.reject(Reject::Invalid(format!("request id {} is active", req.rid))));
                }
                routes.insert(req.rid, Route { rank, sink, constrained: req.grammar.is_some() });
            }
            inflight[rank as usize] += 1;
            rank
        };
        let constrained = req.grammar.is_some();
        if let Some(matcher) = req.grammar {
            // Admitted before the worker can send its first `Drafts`.
            shared.to_grammar(GrammarMsg::Admit { rid: req.rid, rank, matcher });
        }
        let message = ToWorker::Submit(WorkerRequest {
            rid: req.rid,
            input_ids: req.input_ids,
            max_new_tokens: req.max_new_tokens,
            min_new_tokens: req.min_new_tokens,
            stop_token_ids: req.stop_token_ids,
            sampling: req.sampling,
            logprobs: req.logprobs,
            cache_salt: req.cache_salt,
            grammar: constrained,
            images,
        });
        if let Err(error) = shared.send(rank, &message) {
            // `write_frame` refuses a message over the frame limit before it writes any of it: the
            // rank never sees this request and serves on.
            if error.kind() == io::ErrorKind::InvalidInput {
                if let Some(route) = shared.take_route(req.rid) {
                    shared.release_grammar(req.rid, &route);
                }
                return Err(self.reject(Reject::Invalid("the request is too large".into())));
            }
            shared.fail_all(&format!("worker rank {rank} stream closed"));
            return Err(Reject::Busy);
        }
        for other in (0..shared.world).filter(|&r| r != rank) {
            let _ = shared.send(other, &ToWorker::Wake);
        }
        shared.submitted.fetch_add(1, Ordering::Relaxed);
        Ok(ReqHandle { rid: req.rid, token: u64::from(rank) })
    }

    fn cancel(&self, h: ReqHandle) {
        let rank = self.shared.routes.lock().expect("routes lock").get(&h.rid).map(|route| route.rank);
        if let Some(rank) = rank {
            let _ = self.shared.send(rank, &ToWorker::Cancel(h.rid));
        }
    }

    fn load(&self) -> LoadSnapshot {
        LoadSnapshot { ranks: self.shared.loads.lock().expect("loads lock").clone() }
    }

    fn cache_stats(&self) -> Option<Vec<RankCacheStats>> {
        Some(rank_cache_stats(&self.shared.cache_counters.lock().expect("cache counters lock")))
    }

    fn health(&self) -> Health {
        self.shared.health.lock().expect("health lock").clone()
    }

    fn metrics(&self) -> BackendMetrics {
        let shared = &self.shared;
        let mut samples = vec![
            MetricSample {
                name: "dsv41f_requests_submitted_total",
                help: "Requests accepted by the backend.",
                kind: MetricKind::Counter,
                labels: Vec::new(),
                value: shared.submitted.load(Ordering::Relaxed) as f64,
            },
            MetricSample {
                name: "dsv41f_requests_rejected_total",
                help: "Requests rejected at admission.",
                kind: MetricKind::Counter,
                labels: Vec::new(),
                value: shared.rejected.load(Ordering::Relaxed) as f64,
            },
        ];
        for (rank, &count) in shared.inflight.lock().expect("inflight lock").iter().enumerate() {
            samples.push(MetricSample {
                name: "dsv41f_requests_inflight",
                help: "Requests routed to a rank and not yet ended.",
                kind: MetricKind::Gauge,
                labels: vec![("rank", rank.to_string())],
                value: f64::from(count),
            });
        }
        // Prefix cache, summed over the ranks that reported (ranks with a cache).
        let counters = shared.cache_counters.lock().expect("cache counters lock").clone();
        if counters.iter().any(Option::is_some) {
            let sum = |f: fn(&crate::ipc::CacheTierCounters) -> u64| counters.iter().flatten().map(f).sum::<u64>() as f64;
            for (source, value) in [
                ("device", sum(|c| c.device_hit_tokens)),
                ("host", sum(|c| c.host_hit_tokens)),
                ("storage", sum(|c| c.disk_prefetched_tokens)),
            ] {
                samples.push(MetricSample {
                    name: "cached_tokens_total",
                    help: "Prompt tokens served from the prefix cache, by the tier that held them (storage: read back from disk into the host tier).",
                    kind: MetricKind::Counter,
                    labels: vec![("source", source.to_string())],
                    value,
                });
            }
            for (name, help, value) in [
                ("dsv41f_prefix_host_hit_tokens_total", "Prompt tokens hit on the host tier and loaded back", sum(|c| c.host_hit_tokens)),
                ("dsv41f_prefix_host_backup_tokens_total", "Tokens written through to the host tier", sum(|c| c.host_backup_tokens)),
                ("dsv41f_prefix_host_backup_bytes_total", "Bytes written through to the host tier", sum(|c| c.host_backup_bytes)),
                ("dsv41f_prefix_host_load_back_bytes_total", "Bytes loaded back from the host tier", sum(|c| c.host_load_back_bytes)),
                ("dsv41f_prefix_disk_prefetched_tokens_total", "Tokens prefetched from the disk tier into the host tier", sum(|c| c.disk_prefetched_tokens)),
                (
                    "dsv41f_prefix_disk_prefetch_unfulfilled_tokens_total",
                    "Tokens found on the disk tier that a prefetch could not load",
                    sum(|c| c.disk_prefetch_unfulfilled_tokens),
                ),
                ("dsv41f_prefix_disk_backup_pages_total", "Pages written to the disk tier", sum(|c| c.disk_backup_pages)),
            ] {
                samples.push(MetricSample { name, help, kind: MetricKind::Counter, labels: Vec::new(), value });
            }
        }
        BackendMetrics { samples }
    }

    /// `/flush_cache` on every rank: the device tier, the host tier, or both (`all`). Busy when
    /// any request is routed (or any rank still holds one, or still copies to the host); the
    /// frontend asks again. The disk tier is not flushed by the server: its directory is shared
    /// by all ranks (and may be by a restarted server), so it is cleared by deleting its files
    /// while the server is stopped.
    fn flush_cache(&self, tier: inferground_backend::CacheTier) -> Result<(), String> {
        use inferground_backend::{CacheTier, FLUSH_BUSY_PREFIX};
        let (device, host) = match tier {
            CacheTier::Device => (true, false),
            CacheTier::Host => (false, true),
            CacheTier::All => (true, true),
            CacheTier::Storage => {
                return Err("DeepSeek-V4.1-Flash does not flush its disk tier: stop the server and delete the files of its \
                            --kv-disk-cache-dir"
                    .into())
            }
        };
        // `all` on a deployment without a host tier flushes the device tier alone.
        let host = host && self.shared.host_tier.load(Ordering::Relaxed);
        if !device && !host {
            return Err("this server has no host cache tier (--kv-host-cache-size 0 or prefix_cache_mb 0)".into());
        }
        let shared = &self.shared;
        let routed = shared.routes.lock().expect("routes lock").len();
        if routed > 0 {
            return Err(format!("{FLUSH_BUSY_PREFIX}: {routed} requests running or waiting"));
        }
        let id = shared.next_flush.fetch_add(1, Ordering::SeqCst);
        shared.flushes.lock().expect("flushes lock").insert(id, Vec::new());
        let sent = (0..shared.world).try_for_each(|rank| shared.send(rank, &ToWorker::Flush { id, device, host }));
        let deadline = Instant::now() + FLUSH_TIMEOUT;
        let mut flushes = shared.flushes.lock().expect("flushes lock");
        while sent.is_ok() && flushes[&id].len() < shared.world as usize && Instant::now() < deadline {
            flushes = shared.flush_cv.wait_timeout(flushes, deadline - Instant::now()).expect("flushes lock").0;
        }
        let answers = flushes.remove(&id).unwrap_or_default();
        drop(flushes);
        sent.map_err(|error| format!("could not reach a worker: {error}"))?;
        if answers.len() < shared.world as usize {
            return Err(format!("{} of {} ranks answered the flush within {} s", answers.len(), shared.world, FLUSH_TIMEOUT.as_secs()));
        }
        flush_outcome(&answers)
    }

    fn shutdown(&self, drain: Duration) {
        let shared = &self.shared;
        let drain_ms = u64::try_from(drain.as_millis()).unwrap_or(u64::MAX);
        for rank in 0..shared.world {
            let _ = shared.send(rank, &ToWorker::Shutdown { drain_ms });
        }
        // Workers abort what is left at the drain deadline and leave together.
        let deadline = Instant::now() + drain + Duration::from_secs(30);
        while Instant::now() < deadline && !shared.routes.lock().expect("routes lock").is_empty() {
            std::thread::sleep(Duration::from_millis(20));
        }
        shared.stopping.store(true, Ordering::SeqCst);
        {
            let mut children = self.children.lock().expect("children lock");
            while Instant::now() < deadline && children.iter_mut().any(|c| matches!(c.try_wait(), Ok(None))) {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        self.kill_children();
        let routes: Vec<_> = shared.routes.lock().expect("routes lock").drain().collect();
        for (_, route) in routes {
            route.sink.push(Event::End { finish: Finish::Abort, usage: Usage::default() });
        }
        if let Some((roots, baseline)) = self.jit.lock().expect("jit lock").take() {
            let compiled = jit_compiles_at_serve(&roots, &baseline);
            if !compiled.is_empty() {
                eprintln!("inferground: jit_compiles_at_serve {} ({})", compiled.len(), compiled.join(", "));
            }
        }
        for dir in std::mem::take(&mut *self.session_dir.lock().expect("session dir lock")) {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// What the engine does not sample yet: temperature, top-p and top-k run on
/// device; min-p, the three penalties and logit bias wait
/// for the logits processors. `None` when the request is servable.
pub fn unsupported_sampling(s: &inferground_backend::Sampling) -> Option<String> {
    if !s.temperature.is_finite() || s.temperature < 0.0 || !(s.top_p > 0.0 && s.top_p <= 1.0) {
        return Some(format!("unsupported sampling parameters (temperature {}, top_p {})", s.temperature, s.top_p));
    }
    // The logit processors (SGLang 0.5.22 semantics) take any finite value
    // in the ranges SGLang accepts; logit_bias tokens are checked against the vocabulary by
    // the rank.
    if !(0.0..=1.0).contains(&s.min_p)
        || !s.presence_penalty.is_finite()
        || !s.frequency_penalty.is_finite()
        || !(s.repetition_penalty.is_finite() && s.repetition_penalty > 0.0)
        || s.logit_bias.iter().any(|&(_, value)| !value.is_finite())
    {
        return Some(format!(
            "unsupported logit processing (min_p {}, presence {}, frequency {}, repetition {})",
            s.min_p, s.presence_penalty, s.frequency_penalty, s.repetition_penalty
        ));
    }
    None
}

/// Environment variables that point DeepJIT at other cache roots: set, they win over the roots
/// serve picks (the prepared artifact, `persistent_jit`), so a launcher that carries a benchmark
/// recipe's environment compiles instances the prepared list holds.
const JIT_ROOT_OVERRIDES: [&str; 2] = ["DG_JIT_CACHE_DIR", "EP_JIT_CACHE_DIR"];

/// The R-class artifact holding the pre-compiled DeepGEMM JIT cache
/// (`jit_prepare`).
pub const JIT_ARTIFACT: &str = "deepgemm-jit";

fn jit_artifact_spec() -> ArtifactSpec {
    // About 803 instances (80 of them the image-mask gate sites, added 2026-11-25); prepare
    // compiled 588 in about 3 minutes with 8 nvcc at a time.
    ArtifactSpec { name: JIT_ARTIFACT.into(), class: ArtifactClass::R, est_seconds: 600, est_bytes: 512 << 20, needs_gpu: false }
}

/// What DeepJIT compiles against: the engine reads the same three variables
/// (ds41f-shim `d41f_shim_vendor.cpp`), so prepare and serve hash the same
/// headers with the same nvcc.
struct JitInputs {
    deep_gemm_root: PathBuf,
    cutlass_include: PathBuf,
    cuda_home: PathBuf,
}

impl JitInputs {
    /// The engine's variables as the worker resolves them (`jit_input`: set by the user, else
    /// the installed tree's paths, which `export_jit_inputs` exports in the worker); without DS41F_CUDA_HOME the
    /// toolkit is assembled from the pinned wheels into the artifact
    /// (`<artifact>/toolkit`), which serve then uses too.
    fn from_env(artifact: &Path) -> Result<Self> {
        let var = |name: &str| {
            jit_input(name).with_context(|| {
                format!("prepare {JIT_ARTIFACT}: {name} is not set and the install has no {JIT_DEPS_DIR} for it (reinstall with ./build.sh)")
            })
        };
        let cuda_home = match std::env::var_os("DS41F_CUDA_HOME") {
            Some(home) => PathBuf::from(home),
            None => {
                let runtime = installed_kernels()
                    .map(|k| k.join("runtime"))
                    .context("prepare: no installed inferground-kernels next to the binary")?;
                crate::jit_prepare::assemble_toolkit(&runtime, &artifact.join(JIT_TOOLKIT_DIR))?
            }
        };
        Ok(Self { deep_gemm_root: var("DS41F_DEEPGEMM_ROOT")?, cutlass_include: var("DS41F_CUTLASS_DIR")?, cuda_home })
    }

    /// A path variable the engine also reads (the Engram ABI library's roots).
    fn path(&self, name: &str) -> Result<PathBuf> {
        jit_input(name).with_context(|| {
            format!("prepare {JIT_ARTIFACT}: {name} is not set and the install has no path for it (reinstall with ./build.sh)")
        })
    }

    fn nvcc(&self) -> PathBuf {
        std::env::var_os("DG_JIT_NVCC_COMPILER").map_or_else(|| self.cuda_home.join("bin").join("nvcc"), PathBuf::from)
    }

    fn include_dirs(&self) -> Vec<PathBuf> {
        crate::jit_prepare::include_dirs(&self.deep_gemm_root, &self.cutlass_include, &self.cuda_home)
    }
}

/// The CUDA home prepare assembles inside the JIT artifact.
const JIT_TOOLKIT_DIR: &str = "toolkit";
/// DeepEP's pre-compiled cache inside the JIT artifact (`EP_JIT_CACHE_DIR`).
const JIT_EP_DIR: &str = "ep";
/// The launch's writable DeepEP JIT cache, under the session directory.
const SERVE_EP_JIT_DIR: &str = "ep-jit";

/// What the DeepGEMM JIT of serve is missing, as a message for the user, or `None`: the CUDA
/// home (`DS41F_CUDA_HOME`, else the toolkit prepare assembles from the pinned CUDA 13.2.86
/// wheels under the JIT artifact; no CUDA toolkit on the host is needed) and the two header
/// trees of the install (`DS41F_DEEPGEMM_ROOT`, `DS41F_CUTLASS_DIR`, else
/// `inferground-kernels/dsv41f-deps`). `var` reads the environment.
#[cfg_attr(not(feature = "engine"), allow(dead_code))]
fn jit_inputs_problem(
    artifacts_dir: &Path,
    kernels: Option<&Path>,
    var: &dyn Fn(&str) -> Option<std::ffi::OsString>,
) -> Option<String> {
    let toolkit = artifacts_dir.join(JIT_ARTIFACT).join(JIT_TOOLKIT_DIR);
    match var("DS41F_CUDA_HOME").map(PathBuf::from) {
        Some(home) if !home.is_absolute() || !home.join("bin/nvcc").is_file() || !home.join("include").is_dir() => {
            return Some(format!(
                "DS41F_CUDA_HOME={} is not a CUDA 13 toolkit: it must be an absolute path with bin/nvcc and include/; \
                 unset it to use the toolkit prepare assembles from the pinned CUDA 13.2.86 wheels ({})",
                home.display(),
                toolkit.display()
            ));
        }
        Some(_) => {}
        None if !crate::jit_prepare::toolkit_assembled(&toolkit) => {
            return Some(format!(
                "the CUDA compiler for DeepGEMM's JIT is missing: {} has no toolkit assembled from today's wheels (prepare builds it from \
                 the pinned CUDA 13.2.86 wheels in inferground-kernels/runtime; no CUDA toolkit on the host is needed). \
                 Run `inferground prepare --model-path <weights>` with the same --cache-dir, or serve without \
                 --no-auto-prepare; or set DS41F_CUDA_HOME to a CUDA 13 toolkit (bin/nvcc, include/). An artifact \
                 prepared with DS41F_CUDA_HOME set has no toolkit of its own: serve needs the same DS41F_CUDA_HOME",
                toolkit.display()
            ));
        }
        None => {}
    }
    let deps = kernels.map(|k| k.join(JIT_DEPS_DIR));
    for (name, sub, marker) in [("DS41F_DEEPGEMM_ROOT", "deep_gemm", "include"), ("DS41F_CUTLASS_DIR", "cutlass/include", "cutlass")] {
        let present = match var(name).map(PathBuf::from) {
            Some(path) => path.is_absolute() && path.join(marker).exists(),
            None => deps.as_ref().is_some_and(|d| d.join(sub).join(marker).exists()),
        };
        if !present {
            let where_ = match (var(name), &deps) {
                (Some(path), _) => format!("{name}={}", PathBuf::from(path).display()),
                (None, Some(d)) => d.join(sub).display().to_string(),
                (None, None) => "inferground-kernels/ next to the binary (not found)".into(),
            };
            return Some(format!(
                "the DeepGEMM JIT headers are missing: {where_} (the install from ./build.sh puts them under \
                 inferground-kernels/{JIT_DEPS_DIR}; reinstall, or unset {name})"
            ));
        }
    }
    None
}

/// `<exe dir>/inferground-kernels`, if installed.
fn installed_kernels() -> Option<PathBuf> {
    let dir = std::env::current_exe().ok()?.parent()?.join("inferground-kernels");
    dir.is_dir().then_some(dir)
}

/// The worker's `DG_JIT_CACHE_DIR` unless the user set one: the launch's
/// writable root first (what serve compiles itself lands there and is counted
/// at shutdown as `jit_compiles_at_serve`), then the pre-compiled artifact when
/// prepare built it.
fn jit_cache_dirs(writable: &Path, artifacts_dir: &Path) -> String {
    let mut dirs = vec![writable.to_path_buf()];
    let prepared = artifacts_dir.join(JIT_ARTIFACT);
    if prepared.is_dir() {
        dirs.push(prepared);
    }
    dirs.iter().map(|d| d.to_string_lossy().into_owned()).collect::<Vec<_>>().join(":")
}

/// The launch's writable JIT cache, under the session directory.
const SERVE_JIT_DIR: &str = "dg-jit";

/// The persistent writable JIT roots under `--cache-dir` (`[scheduler] persistent_jit`).
const PERSISTENT_JIT_DIR: [&str; 2] = ["dsv41f", "serve-jit"];

/// `<--cache-dir>/dsv41f/serve-jit`. The launch only carries the artifact
/// directory, `<cache dir>/artifacts/<model>/<hw>/<key>` (`CacheDir::artifact_dir`);
/// any other shape keeps the roots inside the artifact directory.
fn persistent_jit_base(artifacts_dir: &Path) -> PathBuf {
    let root = artifacts_dir.ancestors().nth(4).filter(|_| {
        artifacts_dir.ancestors().nth(3).and_then(Path::file_name).is_some_and(|n| n == "artifacts")
    });
    let base = root.map_or_else(|| artifacts_dir.to_path_buf(), Path::to_path_buf);
    PERSISTENT_JIT_DIR.iter().fold(base, |dir, part| dir.join(part))
}
/// A build directory under `<root>/tmp` older than this belongs to a process
/// that died mid-compile (a compile takes about 40 s; DeepJIT only removes its
/// temporaries on orderly unwinding), so the frontend removes it.
const STALE_JIT_TMP: Duration = Duration::from_secs(3600);

/// The writable DeepGEMM and DeepEP JIT roots of a launch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JitRoots {
    pub dg: PathBuf,
    pub ep: PathBuf,
}

impl JitRoots {
    fn session(session_dir: &Path) -> Self {
        Self { dg: session_dir.join(SERVE_JIT_DIR), ep: session_dir.join(SERVE_EP_JIT_DIR) }
    }

    /// The session directory's roots, or with `persistent` those under
    /// `--cache-dir` (falling back to the session's, with a warning, when those
    /// cannot be written). Stale build directories in the chosen roots are removed.
    fn pick(session_dir: &Path, artifacts_dir: &Path, persistent: bool) -> Self {
        let roots = if persistent {
            let base = persistent_jit_base(artifacts_dir);
            let roots = Self { dg: base.join(SERVE_JIT_DIR), ep: base.join(SERVE_EP_JIT_DIR) };
            let checked = writable_root(&roots.dg).and_then(|()| writable_root(&roots.ep));
            match checked {
                Ok(()) => roots,
                Err(error) => {
                    eprintln!(
                        "inferground: persistent_jit: {} is not writable ({error:#}); JIT compiles stay in the session directory",
                        base.display()
                    );
                    Self::session(session_dir)
                }
            }
        } else {
            Self::session(session_dir)
        };
        for root in [&roots.dg, &roots.ep] {
            remove_stale_tmp(root, STALE_JIT_TMP);
        }
        roots
    }

    /// The committed and uncommitted entry names under both roots' `cache`.
    fn entries(&self) -> std::collections::BTreeSet<String> {
        [&self.dg, &self.ep]
            .into_iter()
            .flat_map(|root| std::fs::read_dir(root.join("cache")).into_iter().flatten().flatten())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect()
    }
}

/// Create `root/cache` and check a file can be created in `root` (not in
/// `cache`, whose entries the start-up preload walks).
fn writable_root(root: &Path) -> Result<()> {
    let cache = root.join("cache");
    std::fs::create_dir_all(&cache).with_context(|| format!("create {}", cache.display()))?;
    let probe = root.join(format!(".inferground-probe-{}", std::process::id()));
    std::fs::write(&probe, b"").with_context(|| format!("write {}", probe.display()))?;
    let _ = std::fs::remove_file(probe);
    Ok(())
}

/// Remove the build directories under `root/tmp` not modified for `age`.
fn remove_stale_tmp(root: &Path, age: Duration) {
    let Ok(entries) = std::fs::read_dir(root.join("tmp")) else { return };
    for entry in entries.flatten() {
        let old = entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|e| e >= age));
        if old {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Entries serve compiled itself: those in the launch's writable roots that
/// were not there at start-up.
fn jit_compiles_at_serve(roots: &JitRoots, baseline: &std::collections::BTreeSet<String>) -> Vec<String> {
    roots.entries().into_iter().filter(|name| !baseline.contains(name)).collect()
}

impl Prepare for Backend {
    fn artifact_key(weights: &WeightsInfo, hw: HwId) -> ArtifactKey {
        ArtifactKey::new(MODEL_ID, hw, weights, LAYOUT_VERSION)
    }

    fn plan(weights: &WeightsInfo) -> Result<Vec<ArtifactSpec>> {
        let arch = weights.architecture().unwrap_or("<none>");
        if arch != ARCHITECTURE {
            bail!("{}: config.json architecture is {arch}, this binary was built for {ARCHITECTURE}", weights.path.display());
        }
        // Layout 1 keeps every weight transform in memory at load; the K-class
        // kernels live next to the binary. The one
        // R-class item is the pre-compiled JIT cache, for engine builds only
        // (a mock build never runs DeepGEMM).
        Ok(if cfg!(feature = "engine") { vec![jit_artifact_spec()] } else { Vec::new() })
    }

    fn build(spec: &ArtifactSpec, _weights: &WeightsInfo, out_dir: &Path, _gpus: &GpuSet) -> Result<ArtifactRecord> {
        if spec.name != JIT_ARTIFACT {
            bail!("layout {LAYOUT_VERSION} has no W/R artifact named {}", spec.name);
        }
        let list = crate::jit_prepare::instance_list()?;
        let inputs = JitInputs::from_env(&out_dir.join(JIT_ARTIFACT))?;
        let threads = std::thread::available_parallelism().map_or(8, |n| (n.get() / 2).clamp(1, 32));
        let artifact = out_dir.join(JIT_ARTIFACT);
        let names = crate::jit_prepare::build(&list, &artifact, &inputs.nvcc(), &inputs.include_dirs(), threads, &[])?;
        eprintln!("inferground: pre-compiled {} DeepGEMM JIT instances ({threads} nvcc at a time)", names.len());
        // DeepEP's instances (the Engram ABI library), with the installed NCCL headers.
        let ep = crate::jit_prepare::ep_instance_list()?;
        let (deep_ep, nccl) = (inputs.path("DS41F_R10_NATIVE_ENGRAM_DEEP_EP")?, inputs.path("DS41F_R10_NATIVE_ENGRAM_NCCL")?);
        let nccl_include = nccl.join("include");
        let subst = [(crate::jit_prepare::NCCL_INCLUDE, nccl_include.to_string_lossy().into_owned())];
        let ep_names = crate::jit_prepare::build(&ep, &artifact.join(JIT_EP_DIR), &inputs.nvcc(),
                                                 &[deep_ep.join("include"), nccl_include], threads, &subst)?;
        eprintln!("inferground: pre-compiled {} DeepEP JIT instances", ep_names.len());
        ArtifactRecord::from_path(JIT_ARTIFACT, ArtifactClass::R, out_dir)
    }
}

/// The rank's `HOST_TIER` start-up line, the same format on every model
/// (`inferground_cache::host_size::host_tier_log_line`): the bytes pinned (`Err`: the tier is
/// off, and why) and `pin_ms`, the time the pin took.
#[cfg_attr(not(any(feature = "engine", feature = "mock-engine")), allow(dead_code))]
fn host_tier_line(rank: u16, payload: &WorkerPayload, pinned: Result<u64, &String>, pin_ms: u64) -> String {
    use inferground_cache::host_size::{host_tier_log_line, HostTierPlan};
    let (source, available, reserve) = payload.host_cache_origin.clone().unwrap_or_else(|| ("user".into(), None, None));
    let plan = HostTierPlan {
        total: payload.host_cache_bytes * u64::from(WORLD),
        per_rank: payload.host_cache_bytes,
        available: available.unwrap_or(0),
        off_reason: pinned.as_ref().err().map(|reason| reason.to_string()),
    };
    host_tier_log_line(u32::from(rank), &plan, &source, reserve, pinned.unwrap_or(0), pin_ms)
}

/// A request's images for the worker: each `MmInput` must be `[height, width, 3]` `u8` RGB
/// with as many bytes, its span inside the prompt, the spans ascending and disjoint (the
/// engine also checks the span's ids). Images on a launch without `[scheduler] vision` are
/// refused (the frontend refuses them first).
fn wire_images(mm: &[inferground_backend::MmInput], prompt_len: usize, vision: bool) -> Result<Vec<crate::ipc::WireImage>, String> {
    if mm.is_empty() {
        return Ok(Vec::new());
    }
    if !vision {
        return Err("image input is off on this server ([scheduler] vision = false)".into());
    }
    // Before any of it is encoded: the images alone may not fill the message to the rank.
    let encoded: usize = mm.iter().map(|m| m.data.len().div_ceil(3) * 4).sum();
    if encoded > crate::ipc::MAX_FRAME_BYTES {
        return Err(format!("the request's {} images are too large together", mm.len()));
    }
    let mut end = 0u32;
    mm.iter()
        .map(|m| {
            let [height, width, 3] = m.shape[..] else {
                return Err(format!("an image must have shape [height, width, 3], not {:?}", m.shape));
            };
            if m.dtype != inferground_backend::MmDtype::U8 || m.data.len() != height as usize * width as usize * 3 {
                return Err("an image must be height x width x 3 bytes of u8 RGB".into());
            }
            let span = &m.token_range;
            if span.is_empty() || span.start < end || span.end as usize > prompt_len {
                return Err("image spans must be ascending, disjoint and inside the prompt".into());
            }
            end = span.end;
            Ok(crate::ipc::WireImage {
                start: span.start,
                span: span.end - span.start,
                width,
                height,
                source: m.orig_size,
                rgb: crate::ipc::base64_encode(&m.data),
            })
        })
        .collect()
}

/// The engine model length of a launch: every engine (main, placeholder, draft RoPE table) is
/// sized for it.
fn launch_model_len(max_model_len: u32) -> u32 {
    engine_model_len(max_model_len.min(ENGINE_LIMITS.max_model_len))
}

/// Each rank's prefix-cache lookups for `/metrics`, as vLLM counts them: every prompt whole and
/// once, and hits on the device only. A rank without a prefix cache reports none and shows 0.
fn rank_cache_stats(counters: &[Option<crate::ipc::CacheTierCounters>]) -> Vec<RankCacheStats> {
    counters
        .iter()
        .map(|counters| {
            let c = counters.unwrap_or_default();
            RankCacheStats {
                page_tokens: crate::geometry::PAGE_TOKENS,
                prefix_queried_tokens: c.queried_tokens,
                prefix_hit_tokens: c.device_hit_tokens,
            }
        })
        .collect()
}

/// The allocation pool of a launch, with an exported `DS41F_ALLOC_POOL_MB` (which wins in every
/// worker, see `export_official_env`).
fn launch_alloc_pool(sched: &ConfigTable, model_len: u32) -> crate::tunables::AllocPool {
    let env = std::env::var(crate::tunables::ALLOC_POOL_ENV).ok();
    crate::tunables::alloc_pool(sched, model_len, env.as_deref())
}

/// The launch's `long_dispatch_rows` when its prefill budget is too small for it, with the exported
/// variables that win in every worker (`export_official_env`).
fn launch_long_dispatch_rows(sched: &ConfigTable, model_len: u32) -> Option<crate::tunables::LongDispatchRows> {
    crate::tunables::long_dispatch_rows(sched, model_len, &|name| std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()))
}

/// The hot-block reserve of a launch's pool, with an exported `DS41F_ALLOC_POOL_KEEP_HOT_MB`
/// (which wins in every worker, see `export_official_env`).
fn launch_keep_hot(pool: &crate::tunables::AllocPool) -> crate::tunables::KeepHot {
    let env = std::env::var(crate::tunables::ALLOC_POOL_KEEP_HOT_ENV).ok();
    crate::tunables::keep_hot(pool, env.as_deref())
}

/// The answer of `/flush_cache` from the ranks' answers: a busy rank wins (`busy: rank N: ..`, which the
/// frontend asks again), then any other refusal (`rank N: ..`, joined), else done. When the only refusals
/// are ranks without a host tier (a flush of the host tier alone), the other ranks flushed theirs and the
/// answer names those ranks, as GLM-5.3 does.
fn flush_outcome(answers: &[(u16, Option<String>)]) -> Result<(), String> {
    use inferground_backend::FLUSH_BUSY_PREFIX;
    let refusals: Vec<(u16, &str)> = answers.iter().filter_map(|(rank, e)| e.as_deref().map(|e| (*rank, e))).collect();
    if let Some((rank, e)) = refusals.iter().find(|(_, e)| e.starts_with(FLUSH_BUSY_PREFIX)) {
        let reason = e[FLUSH_BUSY_PREFIX.len()..].trim_start_matches(':').trim_start();
        return Err(format!("{FLUSH_BUSY_PREFIX}: rank {rank}: {reason}"));
    }
    if !refusals.is_empty() && refusals.iter().all(|(_, e)| *e == crate::prefix_cache::NO_HOST_TIER) {
        let without: Vec<u16> = refusals.iter().map(|(rank, _)| *rank).collect();
        return Err(format!("flushed the host tier; ranks {without:?} run without one (pinning host memory failed)"));
    }
    match refusals.is_empty() {
        true => Ok(()),
        false => Err(refusals.iter().map(|(rank, e)| format!("rank {rank}: {e}")).collect::<Vec<_>>().join("; ")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rank's lookups and device hits; the host tier's part is not a hit; a rank without a
    /// prefix cache shows 0, with the page size all the same.
    #[test]
    fn rank_cache_stats_count_device_hits_and_show_zero_without_a_cache() {
        let counters = crate::ipc::CacheTierCounters { queried_tokens: 9000, device_hit_tokens: 4096, host_hit_tokens: 1024, ..Default::default() };
        let stats = |prefix_queried_tokens, prefix_hit_tokens| RankCacheStats { page_tokens: 128, prefix_queried_tokens, prefix_hit_tokens };
        assert_eq!(rank_cache_stats(&[Some(counters), None]), [stats(9000, 4096), stats(0, 0)]);
        // A frame of a build without the count.
        let old: crate::ipc::CacheTierCounters = serde_json::from_str(
            r#"{"device_hit_tokens":7,"host_hit_tokens":0,"host_backup_tokens":0,"host_backup_bytes":0,"host_load_back_bytes":0,"disk_prefetched_tokens":0,"disk_prefetch_unfulfilled_tokens":0,"disk_backup_pages":0}"#,
        ).unwrap();
        assert_eq!((old.queried_tokens, old.device_hit_tokens), (0, 7));
    }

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

    /// Prepare runs in the frontend process, where no worker exported the JIT inputs: with no
    /// DS41F_* variable set, every input prepare reads resolves from the installed tree (a
    /// release `inferground prepare` run as the quickstart says once failed on DS41F_DEEPGEMM_ROOT).
    /// A variable the user set wins; a missing piece of the install stays unresolved.

    /// Each rank logs its host tier in the format every model shares, with the source of the
    /// size, the pinned bytes and pin_ms; a tier that could not be pinned says why.
    #[test]
    fn host_tier_line_has_the_shared_format_with_pin_ms() {
        let mut payload: WorkerPayload = serde_json::from_value(serde_json::json!({
            "weights": "/w", "artifacts_dir": "/a", "max_model_len": 32768, "group": "g",
            "session_dir": "/s", "tunable_env": [], "host_cache_bytes": 64u64 << 30,
        }))
        .unwrap();
        assert_eq!(
            host_tier_line(3, &payload, Ok(1 << 30), 4321),
            format!("HOST_TIER rank=3 bytes={} requested={} source=user pin_ms=4321", 1u64 << 30, 64u64 << 30)
        );
        payload.host_cache_origin = Some(("auto".into(), Some(2000u64 << 30), Some(HOST_MEMORY_RESERVE)));
        assert_eq!(
            host_tier_line(0, &payload, Ok(64 << 30), 7),
            format!(
                "HOST_TIER rank=0 bytes={0} requested={0} source=auto available={1} reserve={2} pin_ms=7",
                64u64 << 30,
                2000u64 << 30,
                HOST_MEMORY_RESERVE
            )
        );
        let reason = "1 B is less than one host page group".to_string();
        assert_eq!(host_tier_line(5, &payload, Err(&reason), 1), format!("HOST_TIER rank=5 off source=auto reason={reason}"));
    }
    #[test]
    fn prepare_resolves_every_jit_input_from_the_install_without_variables() {
        let k = std::env::temp_dir().join(format!("dsv41f-jit-resolve-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&k);
        for dir in ["dsv41f-deps/deep_gemm/include", "dsv41f-deps/cutlass/include/cutlass", "dsv41f-deps/deep_ep/include",
                    "runtime/nccl/nvidia/nccl/include", "dsv41f-deps/engram"] {
            std::fs::create_dir_all(k.join(dir)).unwrap();
        }
        std::fs::write(k.join("dsv41f-deps/engram/libd41f_engram_r11.so"), b"").unwrap();
        let none = |_: &str| None;
        let want = [
            ("DS41F_DEEPGEMM_ROOT", k.join("dsv41f-deps/deep_gemm")),
            ("DS41F_CUTLASS_DIR", k.join("dsv41f-deps/cutlass/include")),
            ("DS41F_R10_NATIVE_ENGRAM_ABI", k.join("dsv41f-deps/engram/libd41f_engram_r11.so")),
            ("DS41F_R10_NATIVE_ENGRAM_DEEP_EP", k.join("dsv41f-deps/deep_ep")),
            ("DS41F_R10_NATIVE_ENGRAM_NCCL", k.join("runtime/nccl/nvidia/nccl")),
        ];
        for (name, path) in &want {
            assert_eq!(resolve_jit_input(name, Some(&k), &none).as_ref(), Some(path), "{name}");
        }
        // The five are all the variables JitInputs and the DeepEP instances read.
        assert_eq!(installed_jit_inputs(&k).len(), want.len());
        let user = |n: &str| (n == "DS41F_DEEPGEMM_ROOT").then(|| "/opt/deep_gemm".into());
        assert_eq!(resolve_jit_input("DS41F_DEEPGEMM_ROOT", Some(&k), &user), Some(PathBuf::from("/opt/deep_gemm")));
        std::fs::remove_dir_all(k.join("dsv41f-deps/deep_ep")).unwrap();
        assert_eq!(resolve_jit_input("DS41F_R10_NATIVE_ENGRAM_DEEP_EP", Some(&k), &none), None);
        assert_eq!(resolve_jit_input("DS41F_DEEPGEMM_ROOT", None, &none), None);
        std::fs::remove_dir_all(&k).unwrap();
    }

    /// Serve refuses to start, with a message naming the path and the fix, when the DeepGEMM
    /// JIT has no CUDA home (no assembled toolkit, a bad DS41F_CUDA_HOME) or no header trees.
    #[test]
    fn missing_jit_inputs_are_named_before_any_worker_starts() {
        let root = std::env::temp_dir().join(format!("dsv41f-jit-inputs-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (artifacts, kernels) = (root.join("artifacts"), root.join("inferground-kernels"));
        let toolkit = artifacts.join(JIT_ARTIFACT).join(JIT_TOOLKIT_DIR);
        let none = |_: &str| None;
        // Nothing prepared: the toolkit is named, with prepare and DS41F_CUDA_HOME as the fixes.
        let problem = jit_inputs_problem(&artifacts, Some(&kernels), &none).unwrap();
        assert!(problem.contains(&toolkit.display().to_string()) && problem.contains("inferground prepare")
                && problem.contains("DS41F_CUDA_HOME"), "{problem}");
        // An assembled toolkit, but the header trees are missing from the install.
        std::fs::create_dir_all(toolkit.join("bin")).unwrap();
        std::fs::write(toolkit.join("bin/nvcc"), b"").unwrap();
        std::fs::write(toolkit.join(".assembled"), crate::jit_prepare::assembled_marker()).unwrap();
        let problem = jit_inputs_problem(&artifacts, Some(&kernels), &none).unwrap();
        assert!(problem.contains("DeepGEMM JIT headers") && problem.contains("dsv41f-deps/deep_gemm"), "{problem}");
        assert!(jit_inputs_problem(&artifacts, None, &none).unwrap().contains("not found"));
        std::fs::create_dir_all(kernels.join("dsv41f-deps/deep_gemm/include")).unwrap();
        std::fs::create_dir_all(kernels.join("dsv41f-deps/cutlass/include/cutlass")).unwrap();
        assert_eq!(jit_inputs_problem(&artifacts, Some(&kernels), &none), None);
        // DS41F_CUDA_HOME wins over the toolkit and must be a toolkit: relative, or without nvcc.
        let home = |value: &'static str| move |name: &str| (name == "DS41F_CUDA_HOME").then(|| value.into());
        assert!(jit_inputs_problem(&artifacts, Some(&kernels), &home("cuda-13.2")).unwrap().contains("absolute path"));
        let user_home = root.join("cuda");
        std::fs::create_dir_all(user_home.join("include")).unwrap();
        let user = user_home.display().to_string();
        let set = |name: &str| (name == "DS41F_CUDA_HOME").then(|| user.clone().into());
        assert!(jit_inputs_problem(&artifacts, Some(&kernels), &set).unwrap().contains("bin/nvcc"));
        std::fs::create_dir_all(user_home.join("bin")).unwrap();
        std::fs::write(user_home.join("bin/nvcc"), b"").unwrap();
        assert_eq!(jit_inputs_problem(&artifacts, Some(&kernels), &set), None);
        // A header variable that names nothing is reported as set.
        let bad_root = |name: &str| (name == "DS41F_DEEPGEMM_ROOT").then(|| "/nonexistent/deep_gemm".into());
        assert!(jit_inputs_problem(&artifacts, Some(&kernels), &bad_root).unwrap().contains("DS41F_DEEPGEMM_ROOT=/nonexistent"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Images reach the worker only with `[scheduler] vision` on, as whole u8 RGB pixels with
    /// spans ascending, disjoint and inside the prompt; a text request carries none.
    #[test]
    fn wire_images_checks_the_frontend_inputs() {
        use inferground_backend::{MmDtype, MmInput};
        let image = |range: std::ops::Range<u32>, shape: Vec<u32>, bytes: usize| MmInput {
            shape,
            dtype: MmDtype::U8,
            data: std::sync::Arc::new((0..bytes).map(|i| i as u8).collect()),
            token_range: range,
            orig_size: [7, 5],
            hash: String::new(),
        };
        assert_eq!(wire_images(&[], 10, false), Ok(Vec::new()));
        let one = [image(2..6, vec![2, 3, 3], 18)];
        assert!(wire_images(&one, 10, false).unwrap_err().contains("vision = false"));
        let wire = wire_images(&one, 10, true).unwrap();
        assert_eq!(wire.len(), 1);
        let w = &wire[0];
        assert_eq!((w.start, w.span, w.width, w.height, w.source), (2, 4, 3, 2, [7, 5]));
        assert_eq!(crate::ipc::base64_decode(&w.rgb).unwrap(), (0..18).map(|i| i as u8).collect::<Vec<_>>());
        for bad in [
            vec![image(2..6, vec![2, 3, 3], 17)],
            vec![image(2..6, vec![2, 3], 6)],
            vec![image(2..11, vec![2, 3, 3], 18)],
            vec![image(4..4, vec![2, 3, 3], 18)],
            vec![image(4..6, vec![1, 1, 3], 3), image(5..8, vec![1, 1, 3], 3)],
        ] {
            assert!(wire_images(&bad, 10, true).is_err(), "{:?}", bad.iter().map(|m| &m.token_range).collect::<Vec<_>>());
        }
        // Together over the message limit: refused before any of it is encoded (the ranges and
        // shapes are not looked at yet).
        let large = MmInput { data: std::sync::Arc::new(vec![0; 64 << 20]), ..image(2..6, vec![2, 3, 3], 18) };
        assert!(wire_images(&vec![large; 4], 10, true).unwrap_err().contains("4 images are too large"));
        let mut f32_image = image(2..6, vec![2, 3, 3], 18);
        f32_image.dtype = MmDtype::F32;
        assert!(wire_images(&[f32_image], 10, true).is_err());
        assert_eq!(wire_images(&[image(0..2, vec![1, 1, 3], 3), image(2..4, vec![1, 1, 3], 3)], 4, true).map(|w| w.len()), Ok(2));
    }

    /// A busy rank wins and is named once after the prefix; other refusals are joined per rank.
    #[test]
    fn flush_outcome_names_a_busy_rank_once() {
        let s = |e: &str| Some(e.to_string());
        assert_eq!(flush_outcome(&[(0, None), (1, None)]), Ok(()));
        assert_eq!(flush_outcome(&[(0, None), (3, s("busy: 2 requests on the rank"))]),
                   Err("busy: rank 3: 2 requests on the rank".to_string()));
        // The engine's own refusal; a busy rank wins over another refusal.
        assert_eq!(flush_outcome(&[(1, s("cache locked")), (5, s("busy: the rank holds requests"))]),
                   Err("busy: rank 5: the rank holds requests".to_string()));
        assert_eq!(flush_outcome(&[(1, s("cache locked")), (2, s("no pool"))]),
                   Err("rank 1: cache locked; rank 2: no pool".to_string()));
        // Ranks whose pin failed, asked for the host tier alone: the others flushed theirs, the
        // answer names them; a busy rank still wins, another refusal is still joined.
        let none = crate::prefix_cache::NO_HOST_TIER;
        assert_eq!(flush_outcome(&[(0, None), (3, s(none)), (6, s(none))]),
                   Err("flushed the host tier; ranks [3, 6] run without one (pinning host memory failed)".to_string()));
        assert_eq!(flush_outcome(&[(3, s(none)), (5, s("busy: 1 requests on the rank"))]),
                   Err("busy: rank 5: 1 requests on the rank".to_string()));
        assert_eq!(flush_outcome(&[(3, s(none)), (4, s("no pool"))]),
                   Err(format!("rank 3: {none}; rank 4: no pool")));
    }

    /// A build without the engine (the CPU tests, the mock engine) reports `engine = false`
    /// and none of the shim switches, so build-check.toml's [caps] differ for it.
    #[cfg(not(feature = "engine"))]
    #[test]
    fn build_caps_without_the_engine_name_only_the_engine() {
        use inferground_backend::ModelBackend as _;
        assert_eq!(Backend::build_caps(), vec![("engine".to_string(), "false".to_string())]);
    }

    /// The engine build carries the committed table byte for byte; the worker installs it in
    /// the session directory (twice is harmless) and leaves a user's variable alone.
    #[test]
    fn the_engram_token_map_is_installed_in_the_session_directory() {
        let committed = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/engram-token-map.u32le")).unwrap();
        if cfg!(feature = "engine") {
            assert_eq!(ENGRAM_TOKEN_MAP, committed.as_slice());
        } else {
            assert!(ENGRAM_TOKEN_MAP.is_empty());
        }
        let dir = std::env::temp_dir().join(format!("dsv41f-token-map-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let saved = std::env::var_os(ENGRAM_TOKEN_MAP_ENV);
        std::env::remove_var(ENGRAM_TOKEN_MAP_ENV);
        let first = install_engram_token_map(&dir, 0).unwrap();
        std::env::remove_var(ENGRAM_TOKEN_MAP_ENV);
        let second = install_engram_token_map(&dir, 1).unwrap();
        assert_eq!(first, second);
        if let Some(path) = &first {
            assert_eq!(std::fs::read(path).unwrap(), committed);
            assert_eq!(std::env::var_os(ENGRAM_TOKEN_MAP_ENV).as_deref(), Some(path.as_os_str()));
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no partial file is left");
        }
        std::env::set_var(ENGRAM_TOKEN_MAP_ENV, "/user/choice");
        assert_eq!(install_engram_token_map(&dir, 2).unwrap(), None);
        assert_eq!(std::env::var_os(ENGRAM_TOKEN_MAP_ENV).as_deref(), Some(std::ffi::OsStr::new("/user/choice")));
        match saved {
            Some(value) => std::env::set_var(ENGRAM_TOKEN_MAP_ENV, value),
            None => std::env::remove_var(ENGRAM_TOKEN_MAP_ENV),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_router_defaults_stay_at_their_previous_values_until_the_ab() {
        let table = sched_defaults();
        // No prefix affinity with the prefix cache off; prefix affinity (0.5) with it on.
        assert_eq!(table["router_cache_threshold"], serde_json::json!(1.0));
        assert_eq!(table["router_cache_threshold_with_prefix_cache"], serde_json::json!(0.5));
        assert_eq!(table["router_balance_abs_threshold"], serde_json::json!(32));
        assert_eq!(table["router_balance_rel_threshold"], serde_json::json!(1.1));
        assert_eq!(table["router_eviction_interval_secs"], serde_json::json!(30));
        // A prefix match is not diverted from a full owner rank.
        assert_eq!(table["router_capacity_divert"], serde_json::json!(false));
        assert!(!table.contains_key("router_max_tree_size"));
        assert_eq!(Backend::validate_config(&table), Ok(()));
    }

    #[test]
    fn sampling_and_the_logit_processors_are_served_within_their_ranges() {
        let mut s = inferground_backend::Sampling::GREEDY;
        assert_eq!(unsupported_sampling(&s), None);
        s.temperature = 0.8;
        s.top_p = 0.9;
        s.top_k = 40;
        assert_eq!(unsupported_sampling(&s), None);
        s.min_p = 0.05;
        s.presence_penalty = 0.5;
        s.frequency_penalty = -0.5;
        s.repetition_penalty = 1.1;
        s.logit_bias = vec![(5, 1.0), (7, -100.0)];
        assert_eq!(unsupported_sampling(&s), None);
        for change in [
            |s: &mut inferground_backend::Sampling| s.min_p = 1.5,
            |s: &mut inferground_backend::Sampling| s.presence_penalty = f32::INFINITY,
            |s: &mut inferground_backend::Sampling| s.repetition_penalty = 0.0,
            |s: &mut inferground_backend::Sampling| s.logit_bias = vec![(5, f32::NAN)],
            |s: &mut inferground_backend::Sampling| s.top_p = 0.0,
            |s: &mut inferground_backend::Sampling| s.temperature = f32::NAN,
        ] {
            let mut t = s.clone();
            change(&mut t);
            assert!(unsupported_sampling(&t).is_some(), "{t:?}");
        }
    }

    #[test]
    fn jit_inputs_come_from_the_installed_tree_where_present() {
        let manifest = std::str::from_utf8(KERNELS_TOML).unwrap();
        for dep in ["cutlass", "deep_gemm", "deep_ep"] {
            assert!(manifest.contains(&format!("dest = \"{JIT_DEPS_DIR}/{dep}\"")), "{dep}");
        }
        assert!(manifest.contains("dest = \"nccl\""), "the Engram NCCL root is the pinned wheel");
        // The Engram library is built, not fetched: `inferground info` checks its directory.
        assert!(!manifest.contains(&format!("dest = \"{ENGRAM_ABI_DIR}\"")));
        let want: Vec<String> = if cfg!(feature = "mock-engine") { vec![] } else { vec![ENGRAM_ABI_DIR.into()] };
        assert_eq!(<Backend as ModelBackend>::kernel_dirs(), want);
        let root = std::env::temp_dir().join(format!("dsv41f-jit-inputs-{}", std::process::id()));
        std::fs::create_dir_all(root.join("dsv41f-deps/cutlass/include/cutlass")).unwrap();
        // A library path that is a directory is not taken for the library.
        std::fs::create_dir_all(root.join("dsv41f-deps/engram/libd41f_engram_r11.so")).unwrap();
        // Only the CUTLASS asset is present (and the test process must not have
        // DS41F_CUTLASS_DIR set), so exactly that one is exported.
        if std::env::var_os("DS41F_CUTLASS_DIR").is_none() && std::env::var_os("DS41F_DEEPGEMM_ROOT").is_none()
            && std::env::var_os("DS41F_CUDA_HOME").is_none()
        {
            assert_eq!(export_jit_inputs(&root), 1);
            assert_eq!(std::env::var_os("DS41F_CUTLASS_DIR").unwrap(), root.join("dsv41f-deps/cutlass/include"));
            std::env::remove_var("DS41F_CUTLASS_DIR");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn serve_compiles_into_its_own_directory_before_the_prepared_cache() {
        let root = std::env::temp_dir().join(format!("dsv41f-jit-dirs-{}", std::process::id()));
        let (session, artifacts) = (root.join("session"), root.join("artifacts"));
        std::fs::create_dir_all(&artifacts).unwrap();
        let roots = JitRoots::pick(&session, &artifacts, false);
        assert_eq!(roots, JitRoots::session(&session));
        assert_eq!(jit_cache_dirs(&roots.dg, &artifacts), session.join("dg-jit").to_string_lossy());
        std::fs::create_dir_all(artifacts.join(JIT_ARTIFACT)).unwrap();
        let both = format!("{}:{}", session.join("dg-jit").display(), artifacts.join(JIT_ARTIFACT).display());
        assert_eq!(jit_cache_dirs(&roots.dg, &artifacts), both);
        let baseline = roots.entries();
        assert!(jit_compiles_at_serve(&roots, &baseline).is_empty());
        std::fs::create_dir_all(session.join("dg-jit/cache/sm100_bf16_gemm.0123")).unwrap();
        std::fs::create_dir_all(session.join("ep-jit/cache/barrier.4567")).unwrap();
        assert_eq!(jit_compiles_at_serve(&roots, &baseline), ["barrier.4567", "sm100_bf16_gemm.0123"]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn persistent_jit_roots_survive_launches_and_count_only_new_entries() {
        let root = std::env::temp_dir().join(format!("dsv41f-jit-persist-{}", std::process::id()));
        let session = root.join("session");
        let artifacts = root.join("cache/artifacts/deepseek-v4.1-flash/b200x8/k1");
        std::fs::create_dir_all(&artifacts).unwrap();
        let roots = JitRoots::pick(&session, &artifacts, true);
        assert_eq!(roots.dg, root.join("cache/dsv41f/serve-jit/dg-jit"));
        assert_eq!(roots.ep, root.join("cache/dsv41f/serve-jit/ep-jit"));
        assert_eq!(persistent_jit_base(&root.join("elsewhere")), root.join("elsewhere/dsv41f/serve-jit"));
        assert!(roots.dg.join("cache").is_dir() && roots.ep.join("cache").is_dir());
        // An earlier launch's compile is part of the baseline, not counted again.
        std::fs::create_dir_all(roots.dg.join("cache/sm100_bf16_gemm.0123")).unwrap();
        let baseline = JitRoots::pick(&session, &artifacts, true).entries();
        assert!(jit_compiles_at_serve(&roots, &baseline).is_empty());
        std::fs::create_dir_all(roots.dg.join("cache/sm100_bf16_gemm.89ab")).unwrap();
        assert_eq!(jit_compiles_at_serve(&roots, &baseline), ["sm100_bf16_gemm.89ab"]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn persistent_jit_falls_back_to_the_session_when_not_writable() {
        let root = std::env::temp_dir().join(format!("dsv41f-jit-ro-{}", std::process::id()));
        let session = root.join("session");
        // A file where the artifact directory should be: nothing can be created under it.
        std::fs::create_dir_all(&root).unwrap();
        let artifacts = root.join("artifacts");
        std::fs::write(&artifacts, b"").unwrap();
        assert_eq!(JitRoots::pick(&session, &artifacts, true), JitRoots::session(&session));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn stale_jit_build_directories_are_removed_and_fresh_ones_kept() {
        let root = std::env::temp_dir().join(format!("dsv41f-jit-tmp-{}", std::process::id()));
        let (old, fresh) = (root.join("tmp/old-uuid"), root.join("tmp/fresh-uuid"));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::create_dir_all(&fresh).unwrap();
        let past = std::time::SystemTime::now() - Duration::from_secs(7200);
        std::fs::File::open(&old).unwrap().set_modified(past).unwrap();
        remove_stale_tmp(&root, STALE_JIT_TMP);
        assert!(!old.exists() && fresh.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn stale_sessions_of_dead_frontends_are_swept() {
        let root = std::env::temp_dir();
        // pid 0x7ffffffe is never alive; our own pid is.
        let stale = root.join("inferground-dsv41f-2147483646-1");
        let live = root.join(format!("inferground-dsv41f-{}-2", std::process::id()));
        let other = root.join("inferground-dsv41f-notapid-3");
        for d in [&stale, &live, &other] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("f"), b"x").unwrap();
        }
        sweep_stale_sessions();
        assert!(!stale.exists());
        assert!(live.exists() && other.exists());
        std::fs::remove_dir_all(&live).unwrap();
        std::fs::remove_dir_all(&other).unwrap();
    }

    #[test]
    fn default_seed_differs_per_request_and_per_launch() {
        let launch_a: Vec<u64> = (1..=10_000).map(|rid| default_seed(7, rid)).collect();
        let launch_b: Vec<u64> = (1..=10_000).map(|rid| default_seed(8, rid)).collect();
        let distinct: std::collections::BTreeSet<_> = launch_a.iter().chain(&launch_b).collect();
        assert_eq!(distinct.len(), 20_000, "every (launch, request) gets its own stream");
        assert_eq!(default_seed(7, 42), default_seed(7, 42), "a launch is reproducible for a given salt");
    }
    use crate::mock_engine::{token, Group, GroupHandle, MockEngine, EOS};
    use crate::geometry::R11_ENGINE_LIMITS;
    use inferground_backend::{event_channel, EventStream, Sampling};

    type Workers = Vec<std::thread::JoinHandle<Result<(), String>>>;

    /// The features of the CPU mock engine, whatever the build features.
    const MOCK: EngineFeatures = EngineFeatures { grammar: true, max_top_logprobs: 20 };
    const PLAIN: EngineFeatures = EngineFeatures { grammar: false, max_top_logprobs: 0 };
    /// Mask rows of the toy matchers (`grammar::testing`, 64 tokens).
    const TOY_WORDS: usize = 2;

    fn start(fail: Option<(u16, u64)>, limits: EngineLimits) -> (Backend, Workers) {
        start_with(fail, limits, PLAIN)
    }

    fn start_with(fail: Option<(u16, u64)>, limits: EngineLimits, features: EngineFeatures) -> (Backend, Workers) {
        // Every launch gets its own buffer file (tests run in parallel).
        static LAUNCH: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir()
            .join(format!("dsv41f-backend-{}-{}", std::process::id(), LAUNCH.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        let layout = MaskLayout { ranks: WORLD, rows_per_rank: crate::mask_buffer::ROWS_PER_RANK, words: TOY_WORDS };
        let file = MaskFile { path: dir.join(crate::mask_buffer::FILE_NAME), layout };
        let masks = FrontendMasks::create(&file.path, layout).unwrap();
        let group = Group::new();
        let mut frontend = Vec::new();
        let mut workers = Vec::new();
        for rank in 0..WORLD {
            let (a, b) = UnixStream::pair().unwrap();
            frontend.push(a);
            let group = group.clone();
            let fail_at_step = fail.filter(|f| f.0 == rank).map(|f| f.1);
            let view = WorkerMasks::open(&file, rank).unwrap();
            workers.push(std::thread::spawn(move || {
                let mut engine = MockEngine::new(rank, GroupHandle::Local(group), fail_at_step);
                let config = LoopConfig {
                    idle_poll: Duration::from_millis(5),
                    load_every: Duration::from_millis(10),
                    ..LoopConfig::default()
                };
                serve_connection(b, &mut engine, config, Some(&view))
            }));
        }
        // The file stays mapped; its directory entry is not needed any more.
        std::fs::remove_dir_all(&dir).unwrap();
        let grammar = Some(GrammarSetup { masks, threads: 3 });
        let backend = Backend::from_streams(frontend, limits.max_model_len, 64, limits, features, grammar).unwrap();
        backend.wait_ready(Duration::from_secs(10)).unwrap();
        (backend, workers)
    }

    fn request(rid: u64, prompt: usize, max_new: u32) -> GenRequest {
        GenRequest {
            rid: RequestId(rid),
            input_ids: vec![7; prompt],
            mm: Vec::new(),
            max_new_tokens: max_new,
            min_new_tokens: 0,
            stop_token_ids: vec![EOS],
            sampling: Sampling::GREEDY,
            logprobs: None,
            grammar: None,
            routed_rank: None,
            cache_salt: None,
        }
    }

    fn drain_with_logprobs(stream: &EventStream) -> (Vec<u32>, Vec<inferground_backend::TokenLogprob>, Finish) {
        let (mut ids, mut lps) = (Vec::new(), Vec::new());
        loop {
            match stream.recv_timeout(Duration::from_secs(10)).expect("event") {
                Event::Tokens { ids: more, logprobs, .. } => {
                    let logprobs = logprobs.expect("logprobs on every Tokens event");
                    assert_eq!(logprobs.len(), more.len());
                    ids.extend(more);
                    lps.extend(logprobs);
                }
                Event::End { finish, .. } => return (ids, lps, finish),
            }
        }
    }

    fn repeat(len: usize, reject_at: Option<usize>) -> inferground_backend::GrammarHandle {
        inferground_backend::GrammarHandle::new(crate::grammar::testing::Repeat { token: 20, len, pos: 0, reject_at })
    }

    #[test]
    fn grammar_requests_follow_their_masks_across_ranks() {
        let (backend, workers) = start_with(None, ANY, MOCK);
        assert!(backend.counts_stop_token());
        let mut streams = Vec::new();
        for rid in 0..24u64 {
            let (sink, stream) = event_channel(256);
            let mut req = request(rid, 16, 64);
            let len = 1 + (rid % 9) as usize;
            if rid % 3 != 2 {
                req.grammar = Some(repeat(len, None));
            }
            if rid % 4 == 1 {
                req.logprobs = Some(3);
            }
            backend.submit(req, sink).unwrap();
            streams.push((rid, len, stream));
        }
        for (rid, len, stream) in streams {
            let (ids, finish) = if rid % 4 == 1 {
                let (ids, mut lps, finish) = drain_with_logprobs(&stream);
                // A stop token's entry comes with the end (the frontend counts the token).
                let stop = stream.take_stop_logprob();
                match finish {
                    Finish::Stop(id) => assert_eq!(stop.as_ref().map(|lp| lp.token), Some(id), "rid {rid}"),
                    _ => assert_eq!(stop, None, "rid {rid}"),
                }
                let all: Vec<u32> = ids.iter().copied().chain(stop.as_ref().map(|lp| lp.token)).collect();
                lps.extend(stop);
                assert_eq!(lps.len(), all.len(), "rid {rid}");
                for (lp, &id) in lps.iter().zip(&all) {
                    if rid % 3 != 2 {
                        // One token allowed per row: the alternatives are forbidden ones (-inf in the engine).
                        assert!(lp.top[1..].iter().all(|&(_, value)| value == crate::ipc::LOGPROB_FLOOR), "rid {rid}: {lp:?}");
                    }
                    assert_eq!(lp.token, id);
                    assert_eq!(lp.top.len(), 3);
                    assert_eq!(lp.top[0], (id, lp.logprob));
                    assert!(lp.top.windows(2).all(|w| w[0].1 >= w[1].1) && lp.logprob <= 0.0);
                }
                (ids, finish)
            } else {
                let out = drain(&stream);
                assert_eq!(stream.take_stop_logprob(), None, "rid {rid}: no logprobs, no entry");
                out
            };
            if rid % 3 == 2 {
                let expected: Vec<u32> = (0..64).map(|p| token(rid, p)).take_while(|&t| t != EOS).collect();
                assert_eq!(ids, expected, "unconstrained rid {rid}");
            } else {
                // Token 20 exactly `len` times, then the stop token.
                assert_eq!(ids, vec![20; len], "constrained rid {rid}");
                assert_eq!(finish, Finish::Stop(EOS), "rid {rid}");
            }
        }
        // A second wave on the same ranks: rows and slots were released.
        let (sink, stream) = event_channel(64);
        let mut req = request(100, 16, 64);
        req.grammar = Some(repeat(12, None));
        backend.submit(req, sink).unwrap();
        assert_eq!(drain(&stream), (vec![20; 12], Finish::Stop(EOS)));
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    #[test]
    fn a_rejected_grammar_token_ends_only_that_request() {
        let (backend, workers) = start_with(None, ANY, MOCK);
        let (sink, bad) = event_channel(64);
        let mut req = request(1, 16, 64);
        // Refuses its third committed token although its mask allowed it.
        req.grammar = Some(repeat(8, Some(2)));
        backend.submit(req, sink).unwrap();
        let (sink, good) = event_channel(64);
        let mut req = request(9, 16, 64);
        req.grammar = Some(repeat(5, None));
        req.routed_rank = Some(1);
        backend.submit(req, sink).unwrap();
        let (ids, finish) = drain(&bad);
        assert!(matches!(&finish, Finish::Error(reason) if reason.contains("rejected")), "{finish:?}");
        assert!(ids.len() >= 2 && ids.iter().all(|&t| t == 20), "{ids:?}");
        assert_eq!(drain(&good), (vec![20; 5], Finish::Stop(EOS)));
        // The rank of the failed request keeps serving.
        let (sink, stream) = event_channel(64);
        let mut req = request(17, 16, 64);
        req.grammar = Some(repeat(3, None));
        req.routed_rank = Some(backend.shared.world - 1);
        backend.submit(req, sink).unwrap();
        assert_eq!(drain(&stream), (vec![20; 3], Finish::Stop(EOS)));
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    #[test]
    fn an_unreadable_message_is_named_as_the_cause() {
        let (mut worker, frontend) = UnixStream::pair().unwrap();
        let mut streams = vec![frontend];
        let mut others = Vec::new();
        for _ in 1..WORLD {
            let (a, b) = UnixStream::pair().unwrap();
            streams.push(b);
            others.push(a);
        }
        let backend = Backend::from_streams(streams, ANY.max_model_len, 64, ANY, PLAIN, None).unwrap();
        crate::ipc::write_frame(&mut worker, &serde_json::json!({"Tokens": {"rid": 1, "ids": [null], "cached_tokens": null}})).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let reason = loop {
            match backend.health() {
                Health::Failed(reason) => break reason,
                _ if std::time::Instant::now() > deadline => panic!("the message was accepted"),
                _ => std::thread::sleep(Duration::from_millis(5)),
            }
        };
        assert!(reason.contains("rank 0 sent a message that cannot be read") && reason.contains("null"), "{reason}");
    }

    #[test]
    fn grammar_and_logprobs_need_an_engine_that_supports_them() {
        let (backend, workers) = start(None, ANY);
        assert_eq!(backend.capabilities().max_top_logprobs, 0);
        let submit = |r: GenRequest| backend.submit(r, event_channel(8).0).err();
        let mut constrained = request(1, 16, 8);
        constrained.grammar = Some(repeat(3, None));
        assert!(matches!(submit(constrained), Some(Reject::Invalid(reason)) if reason.contains("structured output")));
        let mut with_logprobs = request(2, 16, 8);
        with_logprobs.logprobs = Some(0);
        assert!(matches!(submit(with_logprobs), Some(Reject::Invalid(reason)) if reason.contains("logprobs")));
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));

        let (backend, workers) = start_with(None, ANY, MOCK);
        assert_eq!(backend.capabilities().max_top_logprobs, 20);
        let submit = |r: GenRequest| backend.submit(r, event_channel(8).0).err();
        let mut too_many = request(3, 16, 8);
        too_many.logprobs = Some(21);
        assert!(matches!(submit(too_many), Some(Reject::Invalid(_))));
        // A matcher over another vocabulary than the mask rows.
        struct Wide;
        impl inferground_backend::GrammarMatcher for Wide {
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
                TOY_WORDS + 1
            }
        }
        let mut wide = request(4, 16, 8);
        wide.grammar = Some(inferground_backend::GrammarHandle::new(Wide));
        assert!(matches!(submit(wide), Some(Reject::Invalid(reason)) if reason.contains("words")));
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    fn drain(stream: &EventStream) -> (Vec<u32>, Finish) {
        let mut ids = Vec::new();
        loop {
            match stream.recv_timeout(Duration::from_secs(10)).expect("event") {
                Event::Tokens { ids: more, .. } => ids.extend(more),
                Event::End { finish, .. } => return (ids, finish),
            }
        }
    }

    const ANY: EngineLimits = crate::geometry::PHASE1_ENGINE_LIMITS;

    #[test]
    fn requests_complete_through_the_ipc_and_the_rank_loop() {
        let (backend, workers) = start(None, ANY);
        assert_eq!(backend.health(), Health::Ready);
        let mut streams = Vec::new();
        for rid in 0..40u64 {
            let (sink, stream) = event_channel(256);
            backend.submit(request(rid, 1 + rid as usize * 37, 3 + (rid % 9) as u32), sink).unwrap();
            streams.push((rid, stream));
        }
        for (rid, stream) in streams {
            let (ids, finish) = drain(&stream);
            let max_new = 3 + (rid % 9) as u32;
            let expected: Vec<u32> = (0..max_new).map(|p| token(rid, p)).take_while(|&t| t != EOS).collect();
            assert_eq!(ids, expected, "rid {rid}");
            let stopped = (expected.len() as u32) < max_new;
            assert_eq!(finish, if stopped { Finish::Stop(EOS) } else { Finish::Length });
        }
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    /// A request whose message is over the frame limit is refused alone: the ranks serve on, and
    /// neither its route, its place on the rank nor its matcher stays behind.
    #[test]
    fn a_request_past_the_frame_limit_is_refused_alone() {
        let (backend, workers) = start_with(None, ANY, MOCK);
        let mut large = request(1, 16, 8);
        large.cache_salt = Some("s".repeat(crate::ipc::MAX_FRAME_BYTES));
        large.grammar = Some(repeat(3, None));
        let answer = backend.submit(large, event_channel(8).0);
        assert!(matches!(&answer, Err(Reject::Invalid(reason)) if reason.contains("too large")), "{answer:?}");
        assert_eq!(backend.health(), Health::Ready);
        assert!(backend.shared.routes.lock().unwrap().is_empty());
        assert_eq!(backend.shared.inflight.lock().unwrap().iter().sum::<u32>(), 0);
        // The same id is free again, and the ranks still answer.
        let (sink, stream) = event_channel(64);
        backend.submit(request(1, 16, 8), sink).unwrap();
        while !matches!(stream.recv_timeout(Duration::from_secs(10)).expect("event"), Event::End { .. }) {}
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    /// 40 images of the largest size with a prompt of 1 Mi tokens pass the worker's reader whole;
    /// past the frame limit only that request is refused.
    #[test]
    fn forty_of_the_largest_images_reach_the_rank() {
        const SIDE: u32 = 1344;
        let data: std::sync::Arc<Vec<u8>> = std::sync::Arc::new((0..SIDE * SIDE * 3).map(|i| (i % 251) as u8).collect());
        let images = |count: u32| -> Vec<inferground_backend::MmInput> {
            (0..count)
                .map(|i| inferground_backend::MmInput {
                    shape: vec![SIDE, SIDE, 3],
                    dtype: inferground_backend::MmDtype::U8,
                    data: data.clone(),
                    token_range: i * 1100..i * 1100 + 1024,
                    orig_size: [SIDE, SIDE],
                    hash: String::new(),
                })
                .collect()
        };
        let prompt = 1 << 20;
        let submit = ToWorker::Submit(WorkerRequest {
            rid: RequestId(1),
            input_ids: vec![129_279; prompt],
            max_new_tokens: 8,
            min_new_tokens: 0,
            stop_token_ids: vec![EOS],
            sampling: Sampling::GREEDY,
            logprobs: None,
            cache_salt: None,
            grammar: false,
            images: wire_images(&images(40), prompt, true).unwrap(),
        });
        let (mut a, mut b) = UnixStream::pair().unwrap();
        let reader = std::thread::spawn(move || read_frame::<_, ToWorker>(&mut b).unwrap().unwrap());
        write_frame(&mut a, &submit).unwrap();
        let ToWorker::Submit(read) = reader.join().unwrap() else { panic!("not a submission") };
        assert_eq!((read.input_ids.len(), read.images.len()), (prompt, 40));
        let ToWorker::Submit(sent) = &submit else { unreachable!() };
        assert!(read == *sent, "the request arrives as sent");
        assert!(crate::ipc::base64_decode(&read.images[39].rgb).unwrap() == *data);
        drop((submit, read));

        let (mut backend, workers) = start(None, ANY);
        backend.capabilities.vision = true;
        let with_images = |rid: u64, count: u32| GenRequest { mm: images(count), ..request(rid, 1100 * count as usize, 8) };
        let answer = backend.submit(with_images(1, 47), event_channel(8).0);
        assert!(matches!(&answer, Err(Reject::Invalid(reason)) if reason.contains("too large")), "{answer:?}");
        assert_eq!(backend.health(), Health::Ready);
        for (rid, count) in [(2, 40), (3, 0)] {
            let (sink, stream) = event_channel(64);
            backend.submit(GenRequest { input_ids: vec![7; 50_000], ..with_images(rid, count) }, sink).unwrap();
            while !matches!(stream.recv_timeout(Duration::from_secs(60)).expect("event"), Event::End { .. }) {}
        }
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    #[test]
    fn admission_refuses_unsupported_requests_explicitly() {
        let (backend, workers) = start(None, R11_ENGINE_LIMITS);
        let submit = |r: GenRequest| backend.submit(r, event_channel(8).0).err();
        assert!(matches!(submit(request(1, 8191, 16)), Some(Reject::Invalid(_))));
        assert!(matches!(submit(request(2, 512, 2000)), Some(Reject::Invalid(_))));
        assert!(matches!(submit(request(3, 8192, 1025)), Some(Reject::TooLong { max: 9216 })));
        let mut penalised = request(4, 512, 16);
        penalised.sampling.temperature = 0.7;
        penalised.sampling.repetition_penalty = 0.0;
        assert!(matches!(submit(penalised), Some(Reject::Invalid(_))));
        let (sink, stream) = event_channel(64);
        backend.submit(request(5, 8192, 16), sink).unwrap();
        assert!(matches!(backend.submit(request(5, 8192, 16), event_channel(8).0), Err(Reject::Invalid(_))));
        // rid 5 hits the mock's EOS at position 6.
        assert_eq!(drain(&stream).1, Finish::Stop(EOS));
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));
    }

    #[test]
    fn cancel_aborts_and_a_worker_failure_fails_the_group() {
        let (backend, workers) = start(None, ANY);
        let (sink, stream) = event_channel(64);
        let handle = backend.submit(request(3, 100, 10_000), sink).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        backend.cancel(handle);
        assert_eq!(drain(&stream).1, Finish::Abort);
        backend.shutdown(Duration::from_secs(1));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_ok()));

        let (backend, workers) = start(Some((2, 4)), ANY);
        // The injected failure can land while requests are still being
        // submitted; from then on admission answers Busy.
        let mut streams = Vec::new();
        for rid in 0..16u64 {
            let (sink, stream) = event_channel(256);
            match backend.submit(request(rid, 64, 500), sink) {
                Ok(_) => streams.push(stream),
                Err(reject) => assert_eq!(reject, Reject::Busy),
            }
        }
        assert!(!streams.is_empty());
        for stream in &streams {
            assert!(matches!(drain(stream).1, Finish::Error(_)));
        }
        assert!(matches!(backend.health(), Health::Failed(_)));
        assert!(matches!(backend.submit(request(99, 64, 4), event_channel(8).0), Err(Reject::Busy)));
        assert!(workers.into_iter().all(|w| w.join().unwrap().is_err()));
    }

    #[test]
    fn kernel_stamp_follows_the_manifest_and_cubin_dirs_are_exported() {
        assert_eq!(Backend::build_info().kernel_stamp, inferground_backend::prepare::kernel_stamp(KERNELS_TOML));
        let manifest = std::str::from_utf8(KERNELS_TOML).unwrap();
        for asset in CUBIN_ASSETS {
            assert!(manifest.contains(&format!("dest = \"{CUBIN_DIR}/{asset}\"")), "{asset}");
        }
        let root = std::env::temp_dir().join(format!("dsv41f-cubins-{}", std::process::id()));
        let name = "DS41F_OSS_TEST_ONLY_DIR";
        std::fs::create_dir_all(root.join(name)).unwrap();
        std::fs::write(root.join(name).join("kernel.cubin"), b"x").unwrap();
        std::fs::create_dir_all(root.join("DS41F_OSS_TEST_EMPTY_DIR")).unwrap();
        assert_eq!(export_cubin_dirs(&root), 1);
        assert_eq!(std::env::var_os(name).map(std::path::PathBuf::from), Some(root.join(name)));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn profile_and_prepare_accept_the_release_weights_view() {
        // A directory with the release's small HF files (config, tokenizer).
        let Some(view) = std::env::var_os("DS41F_TEST_WEIGHTS_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        if !view.join("tokenizer.json").exists() {
            return;
        }
        // Only the small HF files (the release has no generation_config.json).
        let dir = std::env::temp_dir().join(format!("dsv41f-profile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
            let link = dir.join(name);
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(view.join(name), &link).unwrap();
        }
        let weights = WeightsInfo::open(&dir).unwrap();
        let profile = Backend::profile(&weights).unwrap();
        assert_eq!(profile.max_model_len, ENGINE_LIMITS.max_model_len);
        assert!(profile.eos_token_ids.contains(&1));
        assert_eq!(model_vocab(&weights.config), Some(129_280));
        assert_eq!(profile.tool_parser.as_deref(), Some("deepseekv41"));
        let vision = profile.vision.expect("vision spec");
        assert_eq!(vision.image_token_id, 129_264);
        assert_eq!(
            (vision.params["patch_size"].as_u64(), vision.params["downsample_ratio"].as_u64(),
             vision.params["max_image_tokens"].as_u64(), vision.params["min_pixels"].as_u64()),
            (Some(14), Some(3), Some(1024), Some(295_936))
        );
        assert_eq!(Backend::plan(&weights).unwrap().len(), usize::from(cfg!(feature = "engine")));
        assert_eq!(Backend::artifact_key(&weights, HwId(HW_ID)).model, MODEL_ID);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
