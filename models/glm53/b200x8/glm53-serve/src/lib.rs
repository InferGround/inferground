//! GLM-5.3 backend of the inferground serving seam.
//!
//! The backend wraps the capacity service of `glm53-engine`: a front end that routes
//! requests to eight rank workers (one per B200, DP8 attention + EP8 MoE), each running
//! its own `RankScheduler` and forward loop and talking line-delimited JSON on its
//! stdin/stdout. `submit` / `cancel` / `load` map onto `serve_front::Front`; the workers
//! are this binary re-executed as `inferground worker`.
//!
//! Status: greedy serving. `launch` starts the eight workers from the compiled-in defaults
//! (`serve_launch`) on the calling (main) thread; `worker_main` runs one rank
//! (`capacity_worker::run_embedded`). Requests that need device sampling, logprobs or a
//! grammar are refused until those land; `Prepare` has no W artifact yet.
//!
//! Runtime artifacts: the build installs the kernel groups and the pinned runtime under
//! `<exe_dir>/inferground-kernels/` (class K artifacts) and the layout follows from that directory
//! (`Layout::from_installed`). The internal scheduler key `glm53.stage_manifest` names a
//! measured stage manifest instead (development override).

#[cfg(not(feature = "hw-b200x8"))]
compile_error!("glm53-serve needs a hardware profile: enable feature `hw-b200x8`");

use inferground_backend::profile::{hf_profile, StaticProfile};
use inferground_backend::{
    ArtifactKey, CacheTier, ArtifactRecord, ConfigTable, ArtifactSpec, BackendMetrics, BuildInfo, Capabilities, Event, EventSink,
    Finish, GenRequest, GpuSet, Health, HwId, LaunchSpec, LoadSnapshot, ModelBackend, ModelProfile,
    Prepare, RankLoad, ReqHandle, Reject, SpecDecode, TokenLogprob, Usage, WeightsInfo, WorkerArgs,
};
use glm53_engine::serve_front::{self, Front, Refusal, Submission};
use glm53_engine::serve_launch::{self, Defaults, Layout, B200X8};
use glm53_engine::serve_scheduler::SamplingExtras;
use glm53_engine::serve_wire::{Sample, SAMPLING_EPS};
use serde_json::Value;
use smallvec::SmallVec;
use inferground_backend::GrammarHandle;
use inferground_grammar::{MaskSlot, MaskWorkerPool, StepRow};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// Internal scheduler key naming a measured stage manifest as the artifact layout; empty
/// (the default) means the installed build next to the binary.
pub const STAGE_MANIFEST_KEY: &str = "glm53.stage_manifest";
/// Reserved scheduler key `--disable-speculative-decoding` sets to false (the seam's
/// `SPECULATIVE_DECODING_KEY`; read here until `LaunchSpec::speculative_enabled` lands in
/// the integration branch).
pub const SPECULATIVE_DECODING_KEY: &str = "speculative_decoding";
/// The workers' compiler-refusal guard, built from `native/guard/no_compile.c` (build.rs).
pub const GUARD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/no-compile.so"));
/// Kernel directory next to the binary, written by the build (class K artifacts; groups under
/// `glm53/`, the pinned runtime under `runtime/`).
pub const KERNELS_DIR: &str = "inferground-kernels";

/// Model id (the `model-*` feature suffix).
pub const MODEL: &str = "glm53";
/// Hardware id (the `hw-*` feature suffix).
pub const HW: &str = "b200x8";
/// CUDA arch of the worker kernels: plain `sm_100`, as the official worker's kernels are
/// built.
pub const CUDA_ARCH: &str = "100";
/// Layout version of the W artifacts.
pub const LAYOUT_VERSION: u32 = 1;
/// The pinned build and runtime artifacts; its stamp is checked against the
/// `inferground-kernels/STAMP` the build wrote.
pub const KERNELS_TOML: &[u8] = include_bytes!("../kernels.toml");
/// KV page size in tokens.
pub const PAGE_TOKENS: u32 = 128;
/// Data-parallel attention ranks.
pub const RANKS: u16 = 8;

/// The defaults of this build's hardware profile.
pub fn defaults() -> &'static Defaults {
    &B200X8
}

fn static_profile() -> StaticProfile {
    let d = defaults();
    let mut sched = serde_json::Map::new();
    sched.insert("active_per_rank".into(), d.active_per_rank.into());
    sched.insert("chunk_rows".into(), d.chunk_rows.into());
    // 0 is auto: the pool follows the prefix cache (`defaults_with`).
    sched.insert("resident_tokens".into(), 0.into());
    sched.insert("mtp_drafts".into(), d.mtp_drafts.into());
    sched.insert("policy".into(), d.policy.into());
    // 0 is unset: the generic [scheduler] overlay takes only values of the default's JSON type.
    sched.insert("decode_after".into(), d.decode_after.unwrap_or(0).into());
    sched.insert("prefill_decode_interval".into(), d.prefill_decode_interval.unwrap_or(0).into());
    sched.insert("prefill_interval_fill".into(), d.prefill_interval_fill.unwrap_or(0).into());
    sched.insert("prefill_interval_long_prompt".into(), d.prefill_interval_long_prompt.unwrap_or(0).into());
    sched.insert("prefill_interval_min_decode".into(), d.prefill_interval_min_decode.unwrap_or(0).into());
    sched.insert("prefill_delay".into(), d.prefill_delay.into());
    sched.insert("mixed_steps".into(), d.mixed_steps.into());
    sched.insert("aligned_prefill".into(), d.aligned_prefill.into());
    sched.insert("lookup_drafts".into(), d.lookup_drafts.into());
    sched.insert("verify_graph".into(), d.verify_graph.into());
    sched.insert("prefix_cache".into(), d.prefix_cache.into());
    // On where it applies (with the prefix cache); `false` turns it off.
    sched.insert("shortest_prefill_first".into(), true.into());
    // "auto" follows the prefix cache (`defaults_with`).
    sched.insert("host_cache_write_policy".into(), "auto".into());
    sched.insert(STAGE_MANIFEST_KEY.into(), "".into());
    StaticProfile {
        served_name: "glm-5.3",
        architectures: &["GlmMoeDsaForCausalLM"],
        tool_parser: Some("glm47"),
        reasoning_parser: Some("glm45"),
        max_model_len: glm53_engine::serve_wire::MODEL_CONTEXT as u32,
        sched_defaults: sched,
        default_max_queued_requests: d.queue_capacity as u32,
        default_kv_host_cache_bytes: 512 << 30,
    }
}

/// The GLM-5.3 backend.
pub struct Backend {
    front: Arc<Front>,
    capabilities: Capabilities,
    tiers: CacheTiers,
}

/// The cache tiers a launch builds behind the GPU prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTiers {
    /// The host tier (`--kv-host-cache-size` above 0, with the prefix cache on).
    pub host: bool,
    /// The disk tier's directory (`--kv-disk-cache-dir`, with the host tier on).
    pub disk: Option<PathBuf>,
    /// Why the host tier is off, when it is.
    pub host_off_reason: Option<&'static str>,
    /// Why the disk tier is off, when a directory was given and it is.
    pub disk_off_reason: Option<&'static str>,
}

/// The tiers `cache` asks for, given the prefix cache setting. The host tier needs the
/// prefix cache, and the disk tier the host tier: without them the option has no effect
/// (the reasons say why). A relative disk directory is refused: every rank must name the
/// same directory. Pure: `launch` logs the reasons, `serve --print-config` shows them.
pub fn cache_tiers(cache: &inferground_backend::CacheSpec, prefix_cache: bool) -> anyhow::Result<CacheTiers> {
    let host = prefix_cache && cache.host_bytes > 0;
    let host_off_reason = match (prefix_cache, cache.host_bytes > 0) {
        (_, false) => Some("host tier size is 0 (off by default; --kv-host-cache-size <size>|auto turns it on)"),
        (false, true) => Some("the prefix cache is off (off by default; [scheduler] prefix_cache = true turns it on)"),
        (true, true) => None,
    };
    let (disk, disk_off_reason) = match &cache.disk_dir {
        Some(dir) if !dir.is_absolute() => {
            anyhow::bail!("--kv-disk-cache-dir must be an absolute path (got {})", dir.display())
        }
        Some(_) if !host => (None, Some("the disk tier needs the host tier")),
        Some(_) if cache.disk_bytes == 0 => (None, Some("disk tier size is 0")),
        Some(dir) => (Some(dir.clone()), None),
        None => (None, Some("no --kv-disk-cache-dir")),
    };
    Ok(CacheTiers { host, disk, host_off_reason, disk_off_reason })
}

/// Host memory the whole GLM-5.3 server uses at full load with the host tier off
/// (peak RSS plus 10%, rounded up to 16 GiB), for the automatic host tier size.
pub const HOST_MEMORY_RESERVE: u64 = 64 << 30;

/// The `cache_tiers` table of `serve --print-config`: what `launch` builds for
/// `sched` and `cache` (the host size per rank; 0 or null for a tier not built).
pub fn cache_tiers_table(sched: &ConfigTable, cache: &inferground_backend::CacheSpec) -> ConfigTable {
    let prefix_cache = sched.get("prefix_cache").and_then(Value::as_bool).unwrap_or(defaults().prefix_cache);
    let mut t = ConfigTable::new();
    t.insert("prefix_cache".into(), prefix_cache.into());
    match cache_tiers(cache, prefix_cache) {
        Ok(tiers) => {
            let per_rank = if tiers.host { cache.host_bytes / RANKS as u64 } else { 0 };
            t.insert("host_bytes_per_rank".into(), per_rank.into());
            t.insert("host_off_reason".into(), tiers.host_off_reason.into());
            t.insert("disk_dir".into(), tiers.disk.as_ref().map(|d| d.display().to_string()).into());
            t.insert("disk_bytes".into(), tiers.disk.as_ref().map(|_| cache.disk_bytes).into());
            t.insert("disk_off_reason".into(), tiers.disk_off_reason.into());
            if let Ok(d) = defaults_with(sched) {
                let set = sched.get("host_cache_write_policy").is_some_and(|v| v.as_str() != Some("auto"));
                t.insert("host_cache_write_policy".into(), write_policy_in_effect(sched, &d, &tiers).into());
                t.insert("host_cache_write_policy_source".into(), (if set { "set" } else { "auto" }).into());
            }
        }
        Err(e) => {
            t.insert("host_bytes_per_rank".into(), 0u64.into());
            t.insert("host_off_reason".into(), Value::Null);
            t.insert("disk_dir".into(), Value::Null);
            t.insert("disk_bytes".into(), Value::Null);
            t.insert("disk_off_reason".into(), e.to_string().into());
        }
    }
    t
}

impl Backend {
    /// Ranks whose `tiers` report lacks what `has` asks for.
    fn ranks_without(&self, has: impl Fn(&serve_front::TierCounters) -> bool) -> Vec<usize> {
        self.front.tier_counters().iter().enumerate().filter(|(_, t)| !has(t)).map(|(rank, _)| rank).collect()
    }
}

/// Adapts the front end's per-request output to the seam's event channel.
struct Publisher {
    sink: EventSink,
    first: bool,
    /// Prompt tokens served from the prefix cache.
    cached: u32,
}
impl serve_front::EventSink for Publisher {
    fn tokens(&mut self, ids: &[u32], logprobs: Option<&[serve_front::TokenLogprob]>) {
        let cached_tokens = if self.first { Some(self.cached) } else { None };
        self.first = false;
        let logprobs = logprobs.map(|values| {
            ids.iter()
                .zip(values)
                .map(|(&token, v)| TokenLogprob { token, logprob: v.logprob, top: v.top.clone() })
                .collect()
        });
        self.sink.push(Event::Tokens { ids: SmallVec::from_slice(ids), logprobs, cached_tokens });
    }
    fn end(&mut self, finish: serve_front::Finish, prompt_tokens: u32, completion_tokens: u32) {
        let finish = match finish {
            serve_front::Finish::Length => Finish::Length,
            serve_front::Finish::Stop(id) => Finish::Stop(id),
            serve_front::Finish::Abort => Finish::Abort,
            serve_front::Finish::Error(e) => Finish::Error(e),
        };
        let usage = Usage { prompt_tokens, completion_tokens, cached_tokens: self.cached, ..Usage::default() };
        self.sink.push(Event::End { finish, usage });
    }
    fn stop_token(&mut self, token: u32, logprob: Option<&serve_front::TokenLogprob>) {
        if let Some(v) = logprob {
            self.sink.set_stop_logprob(TokenLogprob { token, logprob: v.logprob, top: v.top.clone() });
        }
    }
    fn cached(&mut self, tokens: u32) {
        self.cached = tokens;
    }
}

/// The front end's device-sampling request; `None` below SGLang's epsilon (greedy).
fn sample_of(s: &inferground_backend::Sampling) -> Option<Sample> {
    if f64::from(s.temperature) < SAMPLING_EPS {
        return None;
    }
    Some(Sample { temperature: s.temperature, top_p: s.top_p, top_k: if s.top_k <= 0 { -1 } else { s.top_k }, min_p: s.min_p, seed: s.seed })
}

/// Penalties, bias and logprobs for the device path; `None` when all are neutral.
fn extras_of(s: &inferground_backend::Sampling, logprobs: Option<u8>) -> Option<SamplingExtras> {
    let x = SamplingExtras {
        frequency_penalty: s.frequency_penalty,
        presence_penalty: s.presence_penalty,
        repetition_penalty: s.repetition_penalty,
        logit_bias: s.logit_bias.clone(),
        logprobs,
    };
    (x != SamplingExtras::default()).then_some(x)
}

/// The front end's constrained decoding over the shared resident mask-worker pool: each
/// matcher stays on one worker from admission to release (accept, draft-chain masks and
/// rollback). The matchers' bitmaps (`vocab_words()` words, the tokenizer's vocabulary)
/// are widened to the model vocabulary, tokens past the tokenizer's disallowed.
struct PoolConstraints {
    pool: MaskWorkerPool,
    slots: HashMap<u64, MaskSlot>,
    /// Words of every admitted matcher's bitmap (one tokenizer per service).
    words: Option<usize>,
    scratch: Vec<u32>,
}
impl PoolConstraints {
    fn new(threads: usize) -> Self {
        Self { pool: MaskWorkerPool::new(threads), slots: HashMap::new(), words: None, scratch: Vec::new() }
    }
}
impl serve_front::Constraints for PoolConstraints {
    fn admit(&mut self, key: u64, matcher: Box<dyn std::any::Any + Send>) -> Result<(), String> {
        let handle = matcher.downcast::<GrammarHandle>().map_err(|_| "not a grammar handle".to_string())?;
        let words = handle.vocab_words();
        if words > serve_front::MASK_WORDS || self.words.is_some_and(|w| w != words) {
            return Err(format!("grammar vocabulary of {words} words differs from the service's"));
        }
        self.words = Some(words);
        if self.slots.contains_key(&key) {
            return Err("constrained key admitted twice".into());
        }
        self.slots.insert(key, self.pool.admit(*handle));
        Ok(())
    }
    fn step(&mut self, rows: &[serve_front::ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
        let words = self.words.ok_or("no constrained request admitted")?;
        let total: usize = rows.iter().map(|r| 1 + r.draft.len()).sum();
        if bitmap.len() != total * serve_front::MASK_WORDS {
            return Err("constraint bitmap size".into());
        }
        // Rows past a request's first illegal draft keep this all-allow value (unused).
        self.scratch.clear();
        self.scratch.resize(total * words, u32::MAX);
        let mut at = 0;
        let mut step_rows = Vec::with_capacity(rows.len());
        for r in rows {
            let slot = self.slots.get(&r.key).ok_or("constrained key not admitted")?;
            step_rows.push(StepRow { slot, accept: r.accept, draft: r.draft, row: at });
            at += 1 + r.draft.len();
        }
        let outcomes = self.pool.step(&step_rows, &mut self.scratch, words).map_err(|e| e.to_string())?;
        for (row, out) in self.scratch.chunks_exact(words).zip(bitmap.as_chunks_mut::<{ serve_front::MASK_WORDS }>().0) {
            out[..words].copy_from_slice(row);
            out[words..].iter_mut().for_each(|w| *w = 0);
        }
        Ok(outcomes.iter().map(|o| o.accepted && !o.poisoned).collect())
    }
    fn release(&mut self, key: u64) {
        if let Some(slot) = self.slots.remove(&key) {
            self.pool.release(slot);
        }
    }
}

/// What glm-5.3 serves: greedy or device-sampled requests (temperature, top-p, top-k,
/// min-p, seed, penalties, logit bias, logprobs, grammars).
fn admissible(req: &GenRequest, caps: &Capabilities) -> Result<(), Reject> {
    if req.input_ids.is_empty() || req.max_new_tokens == 0 {
        return Err(Reject::Invalid("empty prompt or max_new_tokens 0".into()));
    }
    if req.input_ids.len() as u64 + u64::from(req.max_new_tokens) > u64::from(caps.max_model_len) {
        return Err(Reject::TooLong { max: caps.max_model_len.saturating_sub(req.max_new_tokens) });
    }
    let s = &req.sampling;
    if req.grammar.as_ref().is_some_and(|g| g.vocab_words() > serve_front::MASK_WORDS) {
        return Err(Reject::Invalid("the grammar's vocabulary exceeds the model's".into()));
    }
    if req.logprobs.is_some_and(|k| k > serve_front::MAX_TOP_LOGPROBS) {
        return Err(Reject::Invalid("top_logprobs above the backend's maximum".into()));
    }
    if !(-2.0..=2.0).contains(&s.frequency_penalty)
        || !(-2.0..=2.0).contains(&s.presence_penalty)
        || !(s.repetition_penalty > 0.0 && s.repetition_penalty <= 2.0)
        || s.logit_bias.iter().any(|&(t, b)| t >= glm53_engine::serve_wire::VOCAB || !b.is_finite())
    {
        return Err(Reject::Invalid("penalties or logit_bias out of range".into()));
    }
    if s.temperature.is_nan() || s.temperature < 0.0 || !(s.top_p > 0.0 && s.top_p <= 1.0) || !(0.0..=1.0).contains(&s.min_p) {
        return Err(Reject::Invalid("temperature, top_p or min_p out of range".into()));
    }
    if !req.mm.is_empty() {
        return Err(Reject::Invalid("glm-5.3 takes text only".into()));
    }
    if req.routed_rank.is_some_and(|r| r >= RANKS) {
        return Err(Reject::Invalid("routed_rank out of range".into()));
    }
    Ok(())
}

impl ModelBackend for Backend {
    fn build_info() -> BuildInfo {
        BuildInfo {
            model: MODEL.into(),
            hw: HW.into(),
            cuda_arch: CUDA_ARCH.into(),
            kernel_stamp: inferground_backend::prepare::kernel_stamp(KERNELS_TOML),
            deps: vec![("source_commit".into(), glm53_engine::serve_launch::SOURCE_COMMIT.into())],
        }
    }

    /// What this binary compiled in: the kernels' CUDA architectures (`IG_CUDA_ARCH`,
    /// `none` without CUDA). build-check.toml holds the official build's value.
    fn build_caps() -> Vec<(String, String)> {
        vec![("cuda_arch".into(), glm53_engine::KERNEL_CUDA_ARCHS.into())]
    }

    /// The merged `[scheduler]` table, checked before anything starts as `launch` reads it.
    fn validate_config(sched: &ConfigTable) -> Result<(), String> {
        defaults_with(sched).map(|_| ()).map_err(|e| e.to_string())
    }

    fn host_memory_reserve() -> Option<u64> {
        Some(HOST_MEMORY_RESERVE)
    }

    fn cache_tiers(sched: &ConfigTable, _max_model_len: u32, cache: &inferground_backend::CacheSpec) -> ConfigTable {
        cache_tiers_table(sched, cache)
    }

    /// Two of the keys whose defaults follow the prefix cache ([`derived_cache_defaults`]).
    fn derived_config(sched: &ConfigTable, _max_model_len: u32) -> ConfigTable {
        derived_cache_defaults(sched)
    }

    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile> {
        hf_profile(weights, &static_profile())
    }

    fn launch(spec: LaunchSpec) -> anyhow::Result<Self> {
        // Before any worker starts, so they inherit it too.
        raise_open_file_limit();
        let inherited: Vec<(String, String)> = std::env::vars().collect();
        serve_launch::refuse_hidden_gpus(&inherited).map_err(anyhow::Error::msg)?;
        serve_launch::check_mega_moe_verify(&inherited).map_err(anyhow::Error::msg)?;
        if serve_launch::worker_devices(&inherited).1 {
            eprintln!("{}", serve_launch::DEFAULT_DEVICES_NOTE);
        }
        let mut defaults = defaults_with(&spec.sched)?;
        let tiers = cache_tiers(&spec.cache, defaults.prefix_cache)?;
        if let (Some(why), true) = (tiers.host_off_reason, spec.cache.host_bytes > 0) {
            eprintln!("glm53: the host KV tier is off: {why}");
        }
        if let (Some(why), Some(_)) = (tiers.disk_off_reason, &spec.cache.disk_dir) {
            eprintln!("glm53: the disk KV tier is off: {why}");
        }
        defaults.host_cache_bytes = if tiers.host { spec.cache.host_bytes } else { 0 };
        defaults.host_cache_write_policy = write_policy_in_effect(&spec.sched, &defaults, &tiers);
        defaults.disk_cache = tiers.disk.clone().map(|dir| (dir, spec.cache.disk_bytes));
        let origin = spec.host_tier_origin();
        defaults.host_cache_origin = Some((origin.source, origin.available, origin.reserve));
        let mut layout = layout_for(&spec)?;
        layout.checkpoint = spec.weights.path.clone();
        let session = serve_launch::new_session().map_err(anyhow::Error::msg)?;
        let run_dir = std::env::temp_dir().join(format!("inferground-glm53-{session}"));
        if layout.roots.is_some() {
            // An installed build: the guard and the DeepEP cache keys of this install.
            layout = serve_launch::stage_installed(&layout, &run_dir, GUARD).map_err(anyhow::Error::msg)?;
        }
        let sync = PathBuf::from(format!("/dev/shm/inferground-glm53-{session}"));
        let prepared = serve_launch::prepare_launch(
            &layout,
            &defaults,
            &spec.worker_exe,
            &[],
            &run_dir,
            &sync,
            &session,
            serve_launch::SOURCE_COMMIT,
            &inherited,
        );
        std::fs::create_dir_all(run_dir.join("configs"))?;
        let mut worker_args = Vec::with_capacity(prepared.configs.len());
        for (rank, (path, bytes)) in prepared.configs.iter().enumerate() {
            std::fs::write(path, bytes)?;
            worker_args.push(WorkerArgs {
                rank: rank as u16,
                world: RANKS,
                ipc: sync.display().to_string(),
                payload: path.display().to_string(),
            });
        }
        let mut front_spec = prepared.spec;
        front_spec.queue_capacity = spec.max_queued_requests as usize;
        front_spec.eos_token_ids = Some(spec.profile.eos_token_ids.clone());
        let control = front_spec.control.clone();
        let exe = spec.worker_exe.clone();
        // The front end prepared each rank's environment, directory and pipes on `command`;
        // the seam's spawner adds the death signal and the worker subcommand line.
        let (front, _ready, _pids) = Front::launch_with(front_spec, |rank, command| {
            let stderr = std::fs::OpenOptions::new()
                .append(true)
                .open(control.join(format!("actor-{rank}.stderr")))?;
            let envs: Vec<(std::ffi::OsString, Option<std::ffi::OsString>)> =
                command.get_envs().map(|(k, v)| (k.to_owned(), v.map(|v| v.to_owned()))).collect();
            let cwd = command.get_current_dir().map(Path::to_path_buf);
            inferground_backend::worker::spawn_worker(&exe, &worker_args[rank], |cmd| {
                cmd.env_clear();
                for (k, v) in &envs {
                    if let Some(v) = v {
                        cmd.env(k, v);
                    }
                }
                cmd.env(inferground_backend::worker::PARENT_PID_ENV, std::process::id().to_string());
                if let Some(cwd) = &cwd {
                    cmd.current_dir(cwd);
                }
                cmd.stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(stderr);
            })
            .map_err(std::io::Error::other)
        })
        .map_err(anyhow::Error::msg)?;
        // One resident mask-worker pool per front-end process.
        front.set_constraints(Box::new(PoolConstraints::new(spec.grammar_mask_threads())));
        let mut capabilities = Backend::default_capabilities(spec.max_model_len);
        if defaults.mtp_drafts == 0 {
            capabilities.spec_decode = None;
        }
        Ok(Backend { front, capabilities, tiers })
    }

    fn worker_main(args: WorkerArgs) -> ! {
        let run = || -> anyhow::Result<()> {
            inferground_backend::worker::worker_init()?;
            inferground_backend::worker::log_debug_env(&["GLM53_DEBUG_"]);
            let config = PathBuf::from(&args.payload);
            // `<run_dir>/configs/rank-R.json`: this rank's files go to `<run_dir>/workers`.
            let out = config
                .parent()
                .and_then(Path::parent)
                .map(|run_dir| run_dir.join("workers"))
                .ok_or_else(|| anyhow::anyhow!("worker payload is not a run-directory config"))?;
            glm53_engine::forward_device::capacity_worker::run_embedded(&config, &out)
                .map_err(|e| anyhow::anyhow!("{e}"))
        };
        match run() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("CAPACITY_WORKER_FATAL {e}");
                std::process::exit(1)
            }
        }
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// The stop token counts as output, as SGLang and vLLM count it; the worker sends its
    /// logprob entry with the stop item.
    fn counts_stop_token(&self) -> bool {
        true
    }

    fn submit(&self, req: GenRequest, sink: EventSink) -> Result<ReqHandle, Reject> {
        admissible(&req, &self.capabilities)?;
        let rid = req.rid;
        let submission = Submission {
            rid: Some(format!("r{}", rid.0)),
            input_ids: req.input_ids,
            max_new_tokens: req.max_new_tokens,
            min_new_tokens: req.min_new_tokens,
            stop_token_ids: req.stop_token_ids,
            routed_rank: req.routed_rank.map(|r| r as u8),
            sampling: sample_of(&req.sampling),
            extras: extras_of(&req.sampling, req.logprobs),
            cache_salt: req.cache_salt,
        };
        let publisher = Box::new(Publisher { sink, first: true, cached: 0 });
        let submitted = match req.grammar {
            Some(handle) => {
                self.front.submit_constrained(submission, Box::new(handle), publisher)
            }
            None => self.front.submit(submission, publisher),
        };
        match submitted {
            Ok(key) => Ok(ReqHandle { rid, token: key }),
            Err(Refusal::Busy(_)) => Err(Reject::Busy),
            Err(Refusal::Invalid(m)) => Err(Reject::Invalid(m)),
            Err(Refusal::TooLong { max }) => Err(Reject::TooLong { max: max.min(u64::from(u32::MAX)) as u32 }),
        }
    }

    fn cancel(&self, h: ReqHandle) {
        self.front.cancel_request(h.token);
    }

    fn load(&self) -> LoadSnapshot {
        let load = self.front.load();
        let total_pages = self.front.resident_tokens() / u64::from(PAGE_TOKENS);
        LoadSnapshot {
            ranks: (0..serve_front::RANKS)
                .map(|r| RankLoad {
                    running: load.requests[r] as u32,
                    queued: 0,
                    reserved_tokens: load.reserved[r],
                    kv_used_pages: load.reserved[r].div_ceil(u64::from(PAGE_TOKENS)),
                    kv_total_pages: total_pages,
                })
                .collect(),
        }
    }

    /// SGLang `/flush_cache`: `device` empties the GPU prefix cache (host copies stay),
    /// `host` the host tier, `all` both. Refused with `busy: ..` while any request is in
    /// flight or cache copies do not land in time. The disk tier is not flushed here: its
    /// files are removed by deleting them.
    fn flush_cache(&self, tier: CacheTier) -> Result<(), String> {
        let wait = Duration::from_secs(30);
        match tier {
            CacheTier::Device => self.front.flush_cache(serve_front::FlushTier::Device, wait).map(|_| ()),
            CacheTier::All => self.front.flush_cache(serve_front::FlushTier::All, wait).map(|_| ()),
            CacheTier::Host if self.tiers.host => {
                self.front.flush_cache(serve_front::FlushTier::Host, wait)?;
                // A rank whose pin failed runs without the host tier: nothing of it to flush.
                let without = self.ranks_without(|t| t.host);
                if without.is_empty() {
                    Ok(())
                } else {
                    Err(format!("flushed the host tier; ranks {without:?} run without one (pinning host memory failed)"))
                }
            }
            CacheTier::Host => Err("the host tier is off (off by default: --kv-host-cache-size <size>|auto with [scheduler] prefix_cache = true turns it on)".into()),
            CacheTier::Storage => Err(match &self.tiers.disk {
                Some(dir) if self.ranks_without(|t| t.disk).len() < RANKS as usize => {
                    format!("the disk tier is not flushed by the server: stop it and delete the files in {}", dir.display())
                }
                Some(dir) => format!("the disk tier is off: {} could not be opened", dir.display()),
                None => "the disk tier is off (no --kv-disk-cache-dir)".into(),
            }),
        }
    }

    fn health(&self) -> Health {
        match self.front.failure() {
            Some(reason) => Health::Failed(reason),
            None if self.front.healthy() => Health::Ready,
            None => Health::Failed("stopping".into()),
        }
    }

    /// The machine's step times, then the cache tiers' counters per rank.
    fn metrics(&self) -> BackendMetrics {
        use inferground_backend::{MetricKind, MetricSample};
        let mut samples = Vec::new();
        let s = self.front.step_counters();
        for (name, help, value) in [
            ("glm53_decode_steps_total", "Steps without prompt rows", s.decode_steps),
            ("glm53_decode_step_ns_total", "Nanoseconds of steps without prompt rows, each from the end of the step before", s.decode_ns),
            ("glm53_extend_steps_total", "Steps with prompt rows", s.extend_steps),
            ("glm53_extend_step_ns_total", "Nanoseconds of steps with prompt rows, each from the end of the step before", s.extend_ns),
            ("glm53_load_back_steps_total", "Steps that first waited for pages loaded back from the host tier", s.load_back_steps),
            ("glm53_load_back_wait_ns_total", "Nanoseconds of GPU idle time before those steps, on the rank that waited longest", s.load_back_wait_ns),
            ("glm53_write_back_steps_total", "Steps before which an eviction waited for its copies to the host tier", s.write_back_steps),
            ("glm53_write_back_step_wait_ns_total", "Nanoseconds of those waits, on the rank that waited longest", s.write_back_wait_ns),
        ] {
            samples.push(MetricSample { name, help, kind: MetricKind::Counter, labels: Vec::new(), value: value as f64 });
        }
        for (rank, c) in self.front.tier_counters().iter().enumerate() {
            for (name, help, value) in [
                ("glm53_prefix_host_hit_tokens_total", "Prompt tokens hit on the host tier and loaded back", c.host_hit_tokens),
                ("glm53_prefix_host_backup_tokens_total", "Tokens backed up to the host tier", c.host_backup_tokens),
                ("glm53_prefix_disk_prefetched_tokens_total", "Tokens prefetched from the disk tier into the host tier", c.disk_prefetched_tokens),
                ("glm53_prefix_disk_prefetch_unfulfilled_tokens_total", "Tokens found on the disk tier that a prefetch could not load", c.disk_prefetch_unfulfilled_tokens),
                ("glm53_prefix_disk_backup_pages_total", "Pages written to the disk tier", c.disk_backup_pages),
                (
                    "glm53_prefix_host_load_slot_full_total",
                    "Admissions that found every load-back slot busy (a host hit there was a device miss)",
                    c.host_load_slot_full,
                ),
                (
                    "glm53_prefix_host_write_back_waits_total",
                    "Waits of a device eviction for its copies to the host tier (write-back)",
                    c.host_write_back_waits,
                ),
                (
                    "glm53_prefix_host_write_back_wait_ns_total",
                    "Nanoseconds device evictions waited for their copies to the host tier (write-back)",
                    c.host_write_back_wait_ns,
                ),
                (
                    "glm53_prefix_host_write_back_dropped_tokens_total",
                    "Tokens evicted without a host copy because the host tier had no room (write-back)",
                    c.host_write_back_dropped_tokens,
                ),
            ] {
                samples.push(MetricSample { name, help, kind: MetricKind::Counter, labels: vec![("rank", rank.to_string())], value: value as f64 });
            }
        }
        BackendMetrics { samples }
    }

    fn shutdown(&self, drain: Duration) {
        let _ = self.front.stop(drain);
    }
}

/// Each rank's KV pool with the prefix cache on and `resident_tokens` left at 0 (auto): 9.4%
/// above the pool without the prefix cache, so that more of a long conversation's earlier turns
/// stay cached. Each GPU has about 3.1 GiB less free memory once the server is ready.
pub const PREFIX_CACHE_RESIDENT_TOKENS: u32 = 1_146_880;

/// The host tier's write policy with the prefix cache and the host tier on, the disk tier off
/// and `host_cache_write_policy = "auto"`.
pub const PREFIX_CACHE_WRITE_POLICY: &str = "write_back_async";

/// The host tier's write policy `launch` uses: as `defaults_with` resolves it, except that
/// "auto" stays write-through
/// - without the host tier, which has nothing to write back to (a written write-back policy
///   without the tier is refused by the workers, as before);
/// - with the disk tier, which backs up host pages: under write-back a page reaches the host
///   tier, and so the disk, only once the GPU evicts it, so a restart would find on disk none
///   of the pages the GPU still held. SGLang's `--hicache-write-policy` defaults to
///   write-through too. A written write-back policy is kept.
pub fn write_policy_in_effect(sched: &ConfigTable, d: &Defaults, tiers: &CacheTiers) -> &'static str {
    let auto = sched.get("host_cache_write_policy").is_none_or(|v| v.as_str() == Some("auto"));
    if auto && (!tiers.host || tiers.disk.is_some()) {
        defaults().host_cache_write_policy
    } else {
        d.host_cache_write_policy
    }
}

/// The values `defaults_with` takes for two of the keys whose defaults follow the prefix cache,
/// each with `<key>_source` (`auto` when the key is at its default, else `set`) and
/// `<key>_basis`; the third, the host tier's write policy, is in the `cache_tiers` table.
/// Empty when the table is refused: the launch reports why.
pub fn derived_cache_defaults(sched: &ConfigTable) -> ConfigTable {
    let mut out = ConfigTable::new();
    let Ok(d) = defaults_with(sched) else { return out };
    let profile = static_profile().sched_defaults;
    let basis = if d.prefix_cache { "the prefix cache is on" } else { "the prefix cache is off" };
    let rows: [(&str, Value); 2] = [
        ("resident_tokens", d.resident_tokens.into()),
        ("shortest_prefill_first", d.shortest_prefill_first.into()),
    ];
    for (key, value) in rows {
        let auto = sched.get(key).is_none_or(|v| Some(v) == profile.get(key));
        out.insert(key.into(), value);
        out.insert(format!("{key}_source"), (if auto { "auto" } else { "set" }).into());
        out.insert(format!("{key}_basis"), (if auto { basis } else { "as set" }).into());
    }
    out
}

/// The build's defaults with the merged scheduler table applied: every default key may be
/// overridden; an unknown key is refused.
///
/// Three defaults follow the prefix cache. With it on, `resident_tokens = 0` takes
/// [`PREFIX_CACHE_RESIDENT_TOKENS`], `host_cache_write_policy = "auto"` takes
/// [`PREFIX_CACHE_WRITE_POLICY`] (write-through again without the host tier or with the disk
/// tier, which `launch` knows: [`write_policy_in_effect`]) and `shortest_prefill_first` stays
/// on; with it off they keep the values of [`defaults`], the configuration the official
/// benchmark runs. A key missing from `sched` counts as its profile default.
pub fn defaults_with(sched: &inferground_backend::ConfigTable) -> anyhow::Result<Defaults> {
    let mut d = defaults().clone();
    let mut speculative = true;
    let mut aligned_prefill = None;
    let (mut resident, mut shortest_first, mut write_policy) = (None, true, None);
    let u32_of = |k: &str, v: &Value| {
        v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| anyhow::anyhow!("{k} must be an unsigned integer"))
    };
    let bool_of = |k: &str, v: &Value| v.as_bool().ok_or_else(|| anyhow::anyhow!("{k} must be a boolean"));
    for (k, v) in sched {
        match k.as_str() {
            "active_per_rank" => d.active_per_rank = u32_of(k, v)?,
            "chunk_rows" => d.chunk_rows = u32_of(k, v)?,
            "resident_tokens" => resident = Some(u32_of(k, v)?).filter(|&n| n != 0),
            "mtp_drafts" => d.mtp_drafts = u8::try_from(u32_of(k, v)?)?,
            "verify_graph" => d.verify_graph = bool_of(k, v)?,
            "mixed_steps" => d.mixed_steps = bool_of(k, v)?,
            "aligned_prefill" => aligned_prefill = Some(bool_of(k, v)?),
            "lookup_drafts" => d.lookup_drafts = bool_of(k, v)?,
            "prefix_cache" => d.prefix_cache = bool_of(k, v)?,
            "shortest_prefill_first" => shortest_first = bool_of(k, v)?,
            "host_cache_write_policy" => {
                write_policy = match v.as_str() {
                    Some("auto") => None,
                    Some("write_through") => Some("write_through"),
                    Some("write_back") => Some("write_back"),
                    Some("write_back_async") => Some("write_back_async"),
                    _ => anyhow::bail!("host_cache_write_policy must be auto, write_through, write_back or write_back_async"),
                }
            }
            "prefill_delay" => d.prefill_delay = if v.is_null() { None } else { Some(u32_of(k, v)?) },
            "decode_after" => d.decode_after = Some(u32_of(k, v)?).filter(|&steps| steps > 0),
            "prefill_decode_interval" => d.prefill_decode_interval = Some(u32_of(k, v)?).filter(|&steps| steps > 0),
            "prefill_interval_fill" => d.prefill_interval_fill = Some(u32_of(k, v)?).filter(|&percent| percent > 0),
            "prefill_interval_long_prompt" => {
                d.prefill_interval_long_prompt = Some(u32_of(k, v)?).filter(|&tokens| tokens > 0)
            }
            "prefill_interval_min_decode" => {
                d.prefill_interval_min_decode = Some(u32_of(k, v)?).filter(|&per_rank| per_rank > 0)
            }
            "policy" => {
                d.policy = match v.as_str() {
                    Some("prefill_first") => "prefill_first",
                    Some("compatible") => "compatible",
                    _ => anyhow::bail!("policy must be prefill_first or compatible"),
                }
            }
            STAGE_MANIFEST_KEY => {
                if !v.is_string() {
                    anyhow::bail!("{STAGE_MANIFEST_KEY} must be a path or empty");
                }
            }
            SPECULATIVE_DECODING_KEY => {
                if !bool_of(k, v)? {
                    speculative = false;
                }
            }
            // The binary's record of where the host tier size came from (read at launch).
            inferground_backend::HOST_TIER_SOURCE_KEY
            | inferground_backend::HOST_TIER_AVAILABLE_KEY
            | inferground_backend::HOST_TIER_RESERVE_KEY => {}
            inferground_backend::GRAMMAR_MASK_THREADS_KEY => {
                // Reserved serving key the binary always sets; read through
                // LaunchSpec::grammar_mask_threads, not a GLM-5.3 tunable.
                u32_of(k, v)?;
            }
            other => anyhow::bail!("unknown glm-5.3 scheduler option {other}"),
        }
    }
    // Aligned prompt phases need the prefill-first policy: under `compatible` the default is
    // off and turning it on is refused here, before any worker starts.
    d.aligned_prefill = match (aligned_prefill, d.policy) {
        (Some(true), "compatible") => anyhow::bail!("aligned_prefill needs policy = \"prefill_first\""),
        (Some(on), _) => on,
        (None, "compatible") => false,
        (None, _) => d.aligned_prefill,
    };
    if let Some(percent) = d.prefill_interval_fill {
        if percent > 100 {
            anyhow::bail!("prefill_interval_fill is a percentage, 0 to 100");
        }
        if d.prefill_decode_interval.is_none() {
            anyhow::bail!("prefill_interval_fill needs prefill_decode_interval");
        }
    }
    if d.prefill_interval_long_prompt.is_some() && d.prefill_decode_interval.is_none() {
        anyhow::bail!("prefill_interval_long_prompt needs prefill_decode_interval");
    }
    if d.prefill_interval_min_decode.is_some() && d.prefill_decode_interval.is_none() {
        anyhow::bail!("prefill_interval_min_decode needs prefill_decode_interval");
    }
    let cache = d.prefix_cache;
    if let Some(tokens) = resident {
        d.resident_tokens = tokens;
    } else if cache {
        d.resident_tokens = PREFIX_CACHE_RESIDENT_TOKENS;
    }
    // As SGLang, whose policy of that name is a cache-aware one: without the prefix cache it is
    // off. The merged table does not say whether `true` was written or is the default, so
    // `true` without the prefix cache is not refused.
    d.shortest_prefill_first = shortest_first && cache;
    d.host_cache_write_policy = match write_policy {
        Some(policy) if policy != "write_through" && !cache => {
            anyhow::bail!("host_cache_write_policy = \"{policy}\" needs prefix_cache = true")
        }
        Some(policy) => policy,
        None if cache => PREFIX_CACHE_WRITE_POLICY,
        None => d.host_cache_write_policy,
    };
    if !speculative {
        // One token per step with the same greedy decoding: no MTP layer, no history
        // lookup and no verify graph (which needs two or more drafts).
        d.mtp_drafts = 0;
        d.lookup_drafts = false;
        d.verify_graph = false;
    }
    Ok(d)
}

/// Where this run's artifacts live (see the crate documentation): the installed build
/// next to the binary, or a measured stage manifest named by `glm53.stage_manifest`
/// (a development override, kept until the installed layout has passed its GPU run).
fn layout_for(spec: &LaunchSpec) -> anyhow::Result<Layout> {
    if let Some(p) = spec.sched.get(STAGE_MANIFEST_KEY).and_then(Value::as_str).filter(|p| !p.is_empty()) {
        let bytes = std::fs::read(p).map_err(|e| anyhow::anyhow!("glm-5.3 stage manifest {p}: {e}"))?;
        let value: Value = serde_json::from_slice(&bytes)?;
        return Layout::from_stage_manifest(&value).map_err(anyhow::Error::msg);
    }
    let exe = std::env::current_exe()?;
    let dir = exe.parent().ok_or_else(|| anyhow::anyhow!("the executable has no directory"))?;
    // No host CUDA toolkit: `stage_installed` gives the workers a placeholder.
    Layout::from_installed(&dir.join(KERNELS_DIR), &spec.weights.path).map_err(anyhow::Error::msg)
}

impl Backend {
    /// Capabilities of a launched GLM-5.3 backend with the build's defaults.
    pub fn default_capabilities(max_model_len: u32) -> Capabilities {
        let d = defaults();
        Capabilities {
            max_model_len,
            max_new_tokens_cap: max_model_len.saturating_sub(1),
            dp_ranks: RANKS,
            max_running_per_rank: d.active_per_rank,
            max_top_logprobs: serve_front::MAX_TOP_LOGPROBS,
            vision: false,
            spec_decode: Some(SpecDecode { kind: "mtp".into(), depth: d.mtp_drafts }),
            kv_page_tokens: PAGE_TOKENS,
        }
    }
}

impl Prepare for Backend {
    fn artifact_key(weights: &WeightsInfo, hw: HwId) -> ArtifactKey {
        ArtifactKey::new(MODEL, hw, weights, LAYOUT_VERSION)
    }

    /// No W artifact: the rope cache depends only on the
    /// checkpoint's fixed rope configuration and is installed with the kernel groups.
    fn plan(_weights: &WeightsInfo) -> anyhow::Result<Vec<ArtifactSpec>> {
        Ok(Vec::new())
    }

    fn build(spec: &ArtifactSpec, _weights: &WeightsInfo, _out_dir: &Path, _gpus: &GpuSet) -> anyhow::Result<ArtifactRecord> {
        anyhow::bail!("glm-5.3 prepares no artifact named {} (this build plans none)", spec.name)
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
        eprintln!("inferground: glm53 open-file limit {soft} -> {target}");
    } else {
        eprintln!(
            "inferground: glm53 open-file limit stays {soft} (raising it to {target} failed: {}); \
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

    #[test]
    fn the_cache_tiers_table_shows_what_launch_builds() {
        let spec = |host: u64, disk: Option<&str>| inferground_backend::CacheSpec {
            host_bytes: host,
            disk_dir: disk.map(PathBuf::from),
            disk_bytes: 1 << 40,
        };
        let sched = |on: bool| {
            let mut t = ConfigTable::new();
            t.insert("prefix_cache".into(), on.into());
            t
        };
        let t = cache_tiers_table(&sched(true), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["prefix_cache"], true);
        assert_eq!(t["host_bytes_per_rank"], (64u64 << 30));
        assert_eq!(t["host_off_reason"], Value::Null);
        assert_eq!(t["disk_dir"], "/kv");
        assert_eq!(t["disk_bytes"], (1u64 << 40));
        // The write policy follows the prefix cache and the host and disk tiers ("auto"), or is
        // as set. With the disk tier it stays write-through, so that the disk tier holds every
        // page a restart should find.
        assert_eq!(t["host_cache_write_policy"], "write_through");
        assert_eq!(t["host_cache_write_policy_source"], "auto");
        let t = cache_tiers_table(&sched(true), &spec(512 << 30, None));
        assert_eq!(t["host_cache_write_policy"], "write_back_async");
        assert_eq!(t["host_cache_write_policy_source"], "auto");
        let mut async_back = sched(true);
        async_back.insert("host_cache_write_policy".into(), "write_back_async".into());
        let t = cache_tiers_table(&async_back, &spec(512 << 30, Some("/kv")));
        assert_eq!(t["host_cache_write_policy"], "write_back_async");
        assert_eq!(t["host_cache_write_policy_source"], "set");
        let mut through = sched(true);
        through.insert("host_cache_write_policy".into(), "write_through".into());
        let t = cache_tiers_table(&through, &spec(512 << 30, None));
        assert_eq!(t["host_cache_write_policy"], "write_through");
        assert_eq!(t["host_cache_write_policy_source"], "set");
        let t = cache_tiers_table(&sched(false), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["host_cache_write_policy"], "write_through");
        assert_eq!(t["host_bytes_per_rank"], 0);
        assert_eq!(t["host_off_reason"], "the prefix cache is off (off by default; [scheduler] prefix_cache = true turns it on)");
        assert_eq!(t["disk_dir"], Value::Null);
        assert_eq!(t["disk_off_reason"], "the disk tier needs the host tier");
        let t = cache_tiers_table(&sched(true), &spec(0, None));
        assert_eq!(t["host_off_reason"], "host tier size is 0 (off by default; --kv-host-cache-size <size>|auto turns it on)");
        // Without the host tier "auto" stays write-through: the workers refuse write-back there.
        assert_eq!(t["host_cache_write_policy"], "write_through");
        let d = defaults_with(&sched(true)).unwrap();
        assert_eq!(d.host_cache_write_policy, "write_back_async");
        let device = cache_tiers(&spec(0, None), true).unwrap();
        let host = cache_tiers(&spec(512 << 30, None), true).unwrap();
        let disk = cache_tiers(&spec(512 << 30, Some("/kv")), true).unwrap();
        assert!(host.host && host.disk.is_none() && disk.host && disk.disk.is_some());
        assert_eq!(write_policy_in_effect(&sched(true), &d, &device), "write_through");
        assert_eq!(write_policy_in_effect(&sched(true), &d, &host), "write_back_async");
        assert_eq!(write_policy_in_effect(&sched(true), &d, &disk), "write_through");
        let mut auto = sched(true);
        auto.insert("host_cache_write_policy".into(), "auto".into());
        assert_eq!(write_policy_in_effect(&auto, &d, &disk), "write_through");
        assert_eq!(write_policy_in_effect(&auto, &d, &host), "write_back_async");
        let mut back = sched(true);
        back.insert("host_cache_write_policy".into(), "write_back".into());
        let d = defaults_with(&back).unwrap();
        assert_eq!(write_policy_in_effect(&back, &d, &device), "write_back");
        assert_eq!(write_policy_in_effect(&back, &d, &disk), "write_back");
        assert_eq!(t["disk_bytes"], Value::Null);
        // The same decision as launch.
        let tiers = cache_tiers(&spec(512 << 30, Some("/kv")), false).unwrap();
        assert!(!tiers.host && tiers.disk.is_none());
        assert!(cache_tiers(&spec(512 << 30, Some("kv")), true).is_err());
        assert_eq!(<Backend as ModelBackend>::host_memory_reserve(), Some(64 << 30));
    }

    /// The stop token's entry reaches the frontend through the event channel, before the end;
    /// without logprobs there is none. The end still counts only the output tokens.
    #[test]
    fn the_publisher_hands_the_stop_token_entry_to_the_frontend() {
        use serve_front::EventSink as _;
        for logprobs in [true, false] {
            let (sink, stream) = inferground_backend::event_channel(16);
            let mut publisher = Publisher { sink, first: true, cached: 0 };
            let entry = |logprob: f32, id: u32| serve_front::TokenLogprob { logprob, top: vec![(id, logprob), (3, -6.0)] };
            let shown = [entry(-0.5, 5)];
            publisher.tokens(&[5], logprobs.then_some(&shown[..]));
            let stop = entry(-0.25, 7);
            publisher.stop_token(7, logprobs.then_some(&stop));
            publisher.end(serve_front::Finish::Stop(7), 4, 1);
            let Some(Event::Tokens { ids, .. }) = stream.recv_timeout(Duration::from_secs(1)) else { panic!("tokens") };
            assert_eq!(ids.as_slice(), &[5]);
            let Some(Event::End { finish, usage }) = stream.recv_timeout(Duration::from_secs(1)) else { panic!("end") };
            assert_eq!((finish, usage.completion_tokens), (Finish::Stop(7), 1));
            let expected = logprobs.then(|| TokenLogprob { token: 7, logprob: -0.25, top: vec![(7, -0.25), (3, -6.0)] });
            assert_eq!(stream.take_stop_logprob(), expected);
        }
    }

    #[test]
    fn a_busy_flush_uses_the_seam_s_busy_prefix() {
        assert_eq!(serve_front::BUSY_PREFIX, inferground_backend::FLUSH_BUSY_PREFIX);
    }

    #[test]
    fn build_info_names_the_selected_model_and_hardware() {
        let info = Backend::build_info();
        assert_eq!((info.model.as_str(), info.hw.as_str(), info.cuda_arch.as_str()), ("glm53", "b200x8", "100"));
        assert_eq!(info.kernel_stamp.len(), 16);
    }

    #[test]
    fn scheduler_overrides_apply_and_unknown_keys_are_refused() {
        let table = |v: Value| v.as_object().unwrap().clone();
        let d = defaults_with(&table(serde_json::json!({"chunk_rows": 1024, "mixed_steps": false, "prefill_delay": null}))).unwrap();
        assert_eq!((d.chunk_rows, d.mixed_steps, d.prefill_delay), (1024, false, None));
        assert!(defaults().aligned_prefill);
        assert!(!defaults_with(&table(serde_json::json!({"aligned_prefill": false}))).unwrap().aligned_prefill);
        assert!(defaults_with(&table(serde_json::json!({"aligned_prefill": 1}))).is_err());
        // The default follows the policy; an explicit `true` under `compatible` is refused.
        let compatible = defaults_with(&table(serde_json::json!({"policy": "compatible"}))).unwrap();
        assert_eq!((compatible.policy, compatible.aligned_prefill), ("compatible", false));
        assert!(defaults_with(&table(serde_json::json!({"policy": "compatible", "aligned_prefill": true}))).is_err());
        assert!(!defaults_with(&table(serde_json::json!({"policy": "compatible", "aligned_prefill": false}))).unwrap().aligned_prefill);
        assert_eq!(defaults_with(&table(serde_json::json!({}))).unwrap(), *defaults());
        assert!(defaults_with(&table(serde_json::json!({"chunk_row": 1}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({"policy": "fifo"}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({"mtp_drafts": 300}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({STAGE_MANIFEST_KEY: 3}))).is_err());
        let off = defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: false}))).unwrap();
        assert_eq!((off.mtp_drafts, off.lookup_drafts, off.verify_graph), (0, false, false));
        assert_eq!(defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: true}))).unwrap(), *defaults());
        let threads = inferground_backend::GRAMMAR_MASK_THREADS_KEY;
        assert_eq!(defaults_with(&table(serde_json::json!({threads: 8}))).unwrap(), *defaults());
        assert!(defaults_with(&table(serde_json::json!({threads: "8"}))).is_err());
        // The profile's own defaults table round-trips to the defaults.
        assert_eq!(defaults_with(&static_profile().sched_defaults).unwrap(), *defaults());
        // The prefix cache is off by default and `--config` with
        // prefix_cache = true turns it on; the profile shows the default as `serve
        // --print-config` prints it.
        assert!(!defaults().prefix_cache);
        assert_eq!(static_profile().sched_defaults["prefix_cache"], serde_json::json!(false));
        assert!(defaults_with(&table(serde_json::json!({"prefix_cache": true}))).unwrap().prefix_cache);
        assert!(defaults_with(&table(serde_json::json!({"prefix_cache": "no"}))).is_err());
        // Shortest prefill first: on where it applies, that is with the prefix cache; `false`
        // turns it off. Without the prefix cache it is off, whatever the key says.
        assert_eq!(static_profile().sched_defaults["shortest_prefill_first"], serde_json::json!(true));
        assert!(!defaults().shortest_prefill_first);
        let spf = |v| defaults_with(&table(v));
        assert!(spf(serde_json::json!({"prefix_cache": true})).unwrap().shortest_prefill_first);
        assert!(spf(serde_json::json!({"shortest_prefill_first": true, "prefix_cache": true})).unwrap().shortest_prefill_first);
        assert!(!spf(serde_json::json!({"shortest_prefill_first": false, "prefix_cache": true})).unwrap().shortest_prefill_first);
        assert_eq!(spf(serde_json::json!({"shortest_prefill_first": true})).unwrap(), *defaults());
        assert!(spf(serde_json::json!({"shortest_prefill_first": 1, "prefix_cache": true})).is_err());
        // The host tier's write policy: "auto" by default, which is write-back with the steps
        // running on with the prefix cache and write-through without it; a written write-back
        // policy needs the prefix cache.
        assert_eq!(static_profile().sched_defaults["host_cache_write_policy"], serde_json::json!("auto"));
        assert_eq!(defaults().host_cache_write_policy, "write_through");
        let write = |v, cache| defaults_with(&table(serde_json::json!({"host_cache_write_policy": v, "prefix_cache": cache})));
        assert_eq!(write(serde_json::json!("auto"), true).unwrap().host_cache_write_policy, PREFIX_CACHE_WRITE_POLICY);
        assert_eq!(PREFIX_CACHE_WRITE_POLICY, "write_back_async");
        assert_eq!(write(serde_json::json!("auto"), false).unwrap(), *defaults());
        assert_eq!(defaults_with(&table(serde_json::json!({"prefix_cache": true}))).unwrap().host_cache_write_policy, "write_back_async");
        assert_eq!(write(serde_json::json!("write_through"), true).unwrap().host_cache_write_policy, "write_through");
        assert_eq!(write(serde_json::json!("write_back"), true).unwrap().host_cache_write_policy, "write_back");
        assert_eq!(write(serde_json::json!("write_back_async"), true).unwrap().host_cache_write_policy, "write_back_async");
        assert!(write(serde_json::json!("write_back_async"), false).is_err());
        assert_eq!(write(serde_json::json!("write_through"), false).unwrap(), *defaults());
        assert!(write(serde_json::json!("write_back"), false).is_err());
        assert!(write(serde_json::json!("write_through_selective"), true).is_err());
        assert!(write(serde_json::json!(true), true).is_err());
        // The KV pool: 0 (auto) by default, the larger pool with the prefix cache, as set otherwise.
        assert_eq!(static_profile().sched_defaults["resident_tokens"], serde_json::json!(0));
        assert_eq!(defaults().resident_tokens, 1_048_576);
        let pool = |v| defaults_with(&table(v)).unwrap().resident_tokens;
        assert_eq!(pool(serde_json::json!({"prefix_cache": true})), PREFIX_CACHE_RESIDENT_TOKENS);
        assert_eq!(pool(serde_json::json!({"resident_tokens": 0, "prefix_cache": true})), 1_146_880);
        assert_eq!(pool(serde_json::json!({"resident_tokens": 0})), 1_048_576);
        assert_eq!(pool(serde_json::json!({"resident_tokens": 1_000_000, "prefix_cache": true})), 1_000_000);
        assert_eq!(pool(serde_json::json!({"resident_tokens": 1_000_000})), 1_000_000);
        // `serve --print-config` shows the three values in effect under "derived".
        let mut merged = static_profile().sched_defaults;
        let derived = derived_cache_defaults(&merged);
        assert_eq!(derived["resident_tokens"], serde_json::json!(1_048_576));
        assert_eq!(derived["shortest_prefill_first"], serde_json::json!(false));
        assert!(derived.get("host_cache_write_policy").is_none());
        assert_eq!(derived["shortest_prefill_first_source"], serde_json::json!("auto"));
        assert_eq!(derived["shortest_prefill_first_basis"], serde_json::json!("the prefix cache is off"));
        merged.insert("prefix_cache".into(), true.into());
        let derived = derived_cache_defaults(&merged);
        assert_eq!(derived["resident_tokens"], serde_json::json!(1_146_880));
        assert_eq!(derived["shortest_prefill_first"], serde_json::json!(true));
        assert_eq!(derived["resident_tokens_basis"], serde_json::json!("the prefix cache is on"));
        merged.insert("shortest_prefill_first".into(), false.into());
        let derived = derived_cache_defaults(&merged);
        assert_eq!(derived["shortest_prefill_first"], serde_json::json!(false));
        assert_eq!(derived["shortest_prefill_first_source"], serde_json::json!("set"));
        assert_eq!(derived["resident_tokens_source"], serde_json::json!("auto"));
        merged.insert("host_cache_write_policy".into(), "write_back".into());
        merged.insert("prefix_cache".into(), false.into());
        assert!(derived_cache_defaults(&merged).is_empty());
        // The decode starvation bound: unset by default (strict prefill priority), shown as 0
        // (an integer, so that the overlay takes a step count), set to a step count.
        assert_eq!(defaults().decode_after, None);
        assert_eq!(static_profile().sched_defaults["decode_after"], serde_json::json!(0));
        assert_eq!(defaults_with(&table(serde_json::json!({"decode_after": 4}))).unwrap().decode_after, Some(4));
        assert_eq!(defaults_with(&table(serde_json::json!({"decode_after": 0}))).unwrap(), *defaults());
        assert!(defaults_with(&table(serde_json::json!({"decode_after": null}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({"decode_after": "4"}))).is_err());
        // The prefill-decode interval: the same shape (0 is unset).
        assert_eq!(defaults().prefill_decode_interval, None);
        assert_eq!(static_profile().sched_defaults["prefill_decode_interval"], serde_json::json!(0));
        let pdi = |v| defaults_with(&table(serde_json::json!({"prefill_decode_interval": v})));
        assert_eq!(pdi(serde_json::json!(32)).unwrap().prefill_decode_interval, Some(32));
        assert_eq!(pdi(serde_json::json!(0)).unwrap(), *defaults());
        assert!(pdi(serde_json::json!(null)).is_err());
        assert!(pdi(serde_json::json!("32")).is_err());
        // The fill from which an extend step does not wait for the interval: needs the interval.
        assert_eq!(defaults().prefill_interval_fill, None);
        assert_eq!(static_profile().sched_defaults["prefill_interval_fill"], serde_json::json!(0));
        let fill = |interval, percent| {
            let set = serde_json::json!({"prefill_decode_interval": interval, "prefill_interval_fill": percent});
            defaults_with(&table(set))
        };
        assert_eq!(fill(32, 75).unwrap().prefill_interval_fill, Some(75));
        assert_eq!(fill(0, 0).unwrap(), *defaults());
        assert!(fill(0, 75).is_err());
        assert!(fill(32, 101).is_err());
        // The long-prompt length and the decode floor of the interval: 0 is unset, and either
        // needs the interval.
        for key in ["prefill_interval_long_prompt", "prefill_interval_min_decode"] {
            assert_eq!(static_profile().sched_defaults[key], serde_json::json!(0));
            let set = |interval, value| {
                let mut set = serde_json::json!({"prefill_decode_interval": interval});
                set[key] = serde_json::json!(value);
                defaults_with(&table(set))
            };
            assert_eq!(set(0, 0).unwrap(), *defaults());
            assert!(set(0, 2).is_err());
            assert!(set(32, -1).is_err());
        }
        let set = serde_json::json!({
            "prefill_decode_interval": 32,
            "prefill_interval_long_prompt": 16384,
            "prefill_interval_min_decode": 2,
            "prefill_interval_fill": 75,
        });
        let d = defaults_with(&table(set)).unwrap();
        assert_eq!((d.prefill_interval_long_prompt, d.prefill_interval_min_decode), (Some(16384), Some(2)));
        assert_eq!((defaults().prefill_interval_long_prompt, defaults().prefill_interval_min_decode), (None, None));
    }

    #[test]
    fn prefill_delay_takes_an_unsigned_integer_or_null_and_refuses_other_types() {
        // Its default is null, so the front end passes any type through; the check is here.
        assert!(static_profile().sched_defaults["prefill_delay"].is_null());
        let check = |v: Value| {
            let mut sched = static_profile().sched_defaults;
            sched.insert("prefill_delay".into(), v);
            <Backend as ModelBackend>::validate_config(&sched).map(|_| defaults_with(&sched).unwrap().prefill_delay)
        };
        assert_eq!(check(serde_json::json!(30)), Ok(Some(30)));
        assert_eq!(check(Value::Null), Ok(None));
        for wrong in [serde_json::json!("30"), serde_json::json!(true), serde_json::json!(1.5), serde_json::json!(-1),
            serde_json::json!(u64::from(u32::MAX) + 1), serde_json::json!([30]), serde_json::json!({"a": 1})]
        {
            assert!(check(wrong.clone()).is_err(), "prefill_delay = {wrong}");
        }
    }

    #[test]
    fn capabilities_follow_the_official_defaults() {
        let caps = Backend::default_capabilities(1 << 20);
        assert_eq!((caps.dp_ranks, caps.max_running_per_rank, caps.kv_page_tokens), (8, 32, 128));
        assert_eq!(caps.spec_decode, Some(SpecDecode { kind: "mtp".into(), depth: 3 }));
    }
}

#[cfg(test)]
mod prepare_tests {
    use super::*;

    #[test]
    fn the_interim_plan_is_empty_and_build_refuses() {
        let dir = std::env::temp_dir().join(format!("glm53-serve-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), br#"{"architectures":["GlmMoeDsaForCausalLM"]}"#).unwrap();
        let weights = WeightsInfo::open(&dir).unwrap();
        assert!(Backend::plan(&weights).unwrap().is_empty());
        let spec = ArtifactSpec {
            name: "rope-cache".into(),
            class: inferground_backend::ArtifactClass::W,
            est_seconds: 0,
            est_bytes: 0,
            needs_gpu: false,
        };
        let err = Backend::build(&spec, &weights, &dir, &GpuSet::default()).unwrap_err();
        assert!(err.to_string().contains("rope-cache"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod constraint_tests {
    use super::*;
    use serve_front::{ConstraintRow, Constraints, MASK_WORDS};

    /// Accepts 1, 2, 3, .. in order and allows only the next one, over a 64-token vocabulary.
    struct Counting {
        next: u32,
    }
    impl inferground_backend::GrammarMatcher for Counting {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.iter_mut().for_each(|w| *w = 0);
            bitmap[(self.next / 32) as usize] |= 1 << (self.next % 32);
        }
        fn accept(&mut self, tokens: &[u32]) -> bool {
            for &t in tokens {
                if t != self.next {
                    return false;
                }
                self.next += 1;
            }
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.iter().enumerate().take_while(|&(i, &t)| t == self.next + i as u32).count()
        }
        fn rollback(&mut self, n: usize) {
            self.next -= n as u32;
        }
        fn is_terminated(&self) -> bool {
            false
        }
        fn vocab_words(&self) -> usize {
            2
        }
    }
    fn allowed(row: &[u32]) -> Vec<u32> {
        (0..(MASK_WORDS * 32) as u32).filter(|&t| row[(t / 32) as usize] >> (t % 32) & 1 == 1).collect()
    }

    #[test]
    fn pooled_matchers_walk_drafts_roll_back_and_widen_to_the_model_vocabulary() {
        let mut c = PoolConstraints::new(2);
        c.admit(7, Box::new(GrammarHandle::new(Counting { next: 1 }))).unwrap();
        c.admit(8, Box::new(GrammarHandle::new(Counting { next: 40 }))).unwrap();
        assert!(c.admit(7, Box::new(GrammarHandle::new(Counting { next: 1 }))).is_err());
        assert!(c.admit(9, Box::new(5u32)).is_err());
        // First positions.
        let mut first = vec![0u32; 2 * MASK_WORDS];
        let rows = [ConstraintRow { key: 7, accept: &[], draft: &[] }, ConstraintRow { key: 8, accept: &[], draft: &[] }];
        assert_eq!(c.step(&rows, &mut first).unwrap(), vec![true, true]);
        assert_eq!(allowed(&first[..MASK_WORDS]), vec![1]);
        assert_eq!(allowed(&first[MASK_WORDS..]), vec![40]);
        // Key 7 emitted 1, 2 and verifies drafts 3, 9, 4: masks after 2 and after 3; the row
        // after the illegal 9 stays all-allow over the tokenizer's 64 tokens, zero above.
        let mut bitmap = vec![0u32; 5 * MASK_WORDS];
        let rows = [
            ConstraintRow { key: 7, accept: &[1, 2], draft: &[3, 9, 4] },
            ConstraintRow { key: 8, accept: &[41], draft: &[] },
        ];
        assert_eq!(c.step(&rows, &mut bitmap).unwrap(), vec![true, false]);
        let row = |i: usize| allowed(&bitmap[i * MASK_WORDS..(i + 1) * MASK_WORDS]);
        assert_eq!((row(0), row(1)), (vec![3], vec![4]));
        assert_eq!(row(2), (0..64).collect::<Vec<_>>());
        // The drafts were rolled back: the matcher continues after 2.
        let mut again = vec![0u32; MASK_WORDS];
        assert_eq!(c.step(&[ConstraintRow { key: 7, accept: &[3], draft: &[] }], &mut again).unwrap(), vec![true]);
        assert_eq!(allowed(&again), vec![4]);
        c.release(7);
        assert!(c.step(&[ConstraintRow { key: 7, accept: &[], draft: &[] }], &mut again).is_err());
    }
}
