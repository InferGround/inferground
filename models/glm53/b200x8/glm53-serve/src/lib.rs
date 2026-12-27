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
    Prepare, PrefillBacklog, RankCacheStats, RankLoad, ReqHandle, Reject, SpecDecode, TokenLogprob, Usage, WeightsInfo, WorkerArgs,
};
use glm53_engine::serve_front::{self, Front, Refusal, Submission};
use glm53_engine::serve_launch::{self, Defaults, Layout, B200X8};
use glm53_engine::serve_scheduler::{AgingFactor, SamplingExtras};
use glm53_engine::serve_wire::{Sample, SAMPLING_EPS};
use serde_json::Value;
use smallvec::SmallVec;
use inferground_backend::GrammarHandle;
use inferground_grammar::{MaskSlot, MaskWorkerPool, StepRow};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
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

/// Default of `grammar_mask_threads`, the threads that compute the masks of one rank's step (all
/// eight ranks: 32). Four keep the masks of 32 requests with tools inside a decode step.
const MASK_THREADS_PER_RANK: u32 = 4;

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
    // GLM53_GRAMMAR_OVERLAP in the server's environment wins over the key.
    sched.insert("grammar_overlap".into(), d.grammar_overlap.into());
    sched.insert("lookup_drafts".into(), d.lookup_drafts.into());
    sched.insert("verify_graph".into(), d.verify_graph.into());
    sched.insert("prefix_cache".into(), d.prefix_cache.into());
    // On where it applies (with the prefix cache); `false` turns it off.
    sched.insert("shortest_prefill_first".into(), true.into());
    // 0 is no aging (SGLang's default for `--shortest-prefill-aging-factor`); a factor needs
    // shortest prefill first.
    sched.insert("shortest_prefill_aging_factor".into(), 0.0.into());
    // With a factor: the prompt tokens a rank prefills after a request arrives before its aging
    // starts; 0 is at once (SGLang's aging has no grace).
    sched.insert("shortest_prefill_aging_grace_tokens".into(), 0.into());
    // "auto" follows the prefix cache (`defaults_with`).
    sched.insert("host_cache_write_policy".into(), "auto".into());
    sched.insert(inferground_backend::GRAMMAR_MASK_THREADS_KEY.into(), MASK_THREADS_PER_RANK.into());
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
    /// Requests a rank runs at once, as configured.
    active_per_rank: usize,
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

/// The front end's constrained decoding: a resident mask-worker pool of `threads` for each rank
/// (`grammar_mask_threads` is the threads of one step's masks, and a step is a rank's). The ranks
/// end a step together; with one pool for all of them, their masks came one rank after the other.
struct PoolSource {
    threads: usize,
    /// Words of every matcher's bitmap (one tokenizer per service).
    words: OnceLock<usize>,
}
impl PoolSource {
    fn new(threads: usize) -> Self {
        Self { threads, words: OnceLock::new() }
    }
}
impl serve_front::ConstraintSource for PoolSource {
    fn rank(&self) -> Box<dyn serve_front::Constraints> {
        Box::new(PoolConstraints::new(self.threads))
    }
    fn first_mask(&self, matcher: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String> {
        let handle = matcher.downcast_mut::<GrammarHandle>().ok_or("not a grammar handle")?;
        let words = handle.vocab_words();
        if words > serve_front::MASK_WORDS || *self.words.get_or_init(|| words) != words {
            return Err(format!("grammar vocabulary of {words} words differs from the service's"));
        }
        // As a pool worker does: a matcher that panics costs only its own request.
        let (row, past) = bitmap.split_at_mut(words);
        past.fill(0);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.fill_draft_masks(&[], row)))
            .map(|_| ())
            .map_err(|_| "grammar start refused: the matcher panicked".to_string())
    }
}

/// One rank's constrained requests over its pool: each matcher stays on one worker from
/// admission to release (accept, draft-chain masks and rollback). The matchers' bitmaps
/// (`vocab_words()` words, the tokenizer's vocabulary) are widened to the model vocabulary,
/// tokens past the tokenizer's disallowed.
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

    /// The merged `[scheduler]` table, checked before anything starts: as `launch` reads it, and
    /// then as the workers check what they get from it; the switch that wins over a key too.
    fn validate_config(sched: &ConfigTable) -> Result<(), String> {
        let d = defaults_with(sched).map_err(|e| e.to_string())?;
        serve_launch::check_settings(&d)?;
        serve_launch::check_grammar_overlap(&grammar_overlap_env())
    }

    fn host_memory_reserve() -> Option<u64> {
        Some(HOST_MEMORY_RESERVE)
    }

    fn cache_tiers(sched: &ConfigTable, _max_model_len: u32, cache: &inferground_backend::CacheSpec) -> ConfigTable {
        cache_tiers_table(sched, cache)
    }

    /// The keys whose values follow the prefix cache, the policy or the environment
    /// ([`derived_defaults`]).
    fn derived_config(sched: &ConfigTable, _max_model_len: u32) -> ConfigTable {
        derived_defaults(sched, &grammar_overlap_env())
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
        serve_launch::check_grammar_overlap(&inherited).map_err(anyhow::Error::msg)?;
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
        front.set_constraints(Box::new(PoolSource::new(spec.grammar_mask_threads())));
        let mut capabilities = Backend::default_capabilities(spec.max_model_len);
        if defaults.mtp_drafts == 0 {
            capabilities.spec_decode = None;
        }
        Ok(Backend { front, capabilities, tiers, active_per_rank: defaults.active_per_rank as usize })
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
                // As SGLang's num_running_reqs / num_queue_reqs: a request the rank's
                // scheduler has not admitted yet is queued, not running.
                .map(|r| RankLoad {
                    running: (load.requests[r] - load.queued[r]) as u32,
                    queued: load.queued[r] as u32,
                    reserved_tokens: load.reserved[r],
                    kv_used_pages: load.kv_used[r],
                    kv_total_pages: total_pages,
                })
                .collect(),
        }
    }

    /// Each rank's prefix-cache lookups and page size, for `/metrics`; the counters stay 0 with
    /// the prefix cache off, as vLLM's do.
    fn cache_stats(&self) -> Option<Vec<RankCacheStats>> {
        Some(self.front.load().lookups.iter().map(|lookups| RankCacheStats {
            page_tokens: PAGE_TOKENS,
            prefix_queried_tokens: lookups.queried_tokens,
            prefix_hit_tokens: lookups.hit_tokens,
        }).collect())
    }

    /// Each rank's prefill backlog as of its last step event: the front end's copy, read
    /// under its state lock without waiting on a step.
    fn prefill_backlog(&self) -> Option<Vec<PrefillBacklog>> {
        Some(prefill_backlog_of(&self.front.load(), self.active_per_rank))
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

/// `GLM53_GRAMMAR_OVERLAP` of this process, when it is set, as `launch` hands it to the workers.
fn grammar_overlap_env() -> Vec<(String, String)> {
    let name = serve_launch::GRAMMAR_OVERLAP;
    std::env::var_os(name).map(|v| (name.to_owned(), v.to_string_lossy().into_owned())).into_iter().collect()
}

/// The values `defaults_with` takes for the keys that follow the prefix cache or the policy,
/// each with `<key>_source` (`auto` when the key is at its default, else `set`) and
/// `<key>_basis`; one more, the host tier's write policy, is in the `cache_tiers` table.
/// `grammar_overlap` is there too, as the workers get it: its source is `environment` when
/// `env` holds `GLM53_GRAMMAR_OVERLAP`, which wins over the key.
/// Empty when the table is refused: the launch reports why.
pub fn derived_defaults(sched: &ConfigTable, env: &[(String, String)]) -> ConfigTable {
    let mut out = ConfigTable::new();
    let Ok(d) = defaults_with(sched) else { return out };
    let profile = static_profile().sched_defaults;
    let cache = if d.prefix_cache { "the prefix cache is on" } else { "the prefix cache is off" };
    let policy = format!("policy = \"{}\"", d.policy);
    let rows: [(&str, Value, &str); 5] = [
        ("resident_tokens", d.resident_tokens.into(), cache),
        ("shortest_prefill_first", d.shortest_prefill_first.into(), cache),
        ("mixed_steps", d.mixed_steps.into(), &policy),
        ("aligned_prefill", d.aligned_prefill.into(), &policy),
        ("grammar_overlap", d.grammar_overlap.into(), "the default"),
    ];
    for (key, value, basis) in rows {
        let auto = sched.get(key).is_none_or(|v| Some(v) == profile.get(key));
        out.insert(key.into(), value);
        out.insert(format!("{key}_source"), (if auto { "auto" } else { "set" }).into());
        out.insert(format!("{key}_basis"), (if auto { basis } else { "as set" }).into());
    }
    if let Some((name, set)) = env.iter().find(|(k, _)| k == serve_launch::GRAMMAR_OVERLAP) {
        let on = serve_launch::worker_grammar_overlap(d.grammar_overlap, env) == "1";
        out.insert("grammar_overlap".into(), on.into());
        out.insert("grammar_overlap_source".into(), "environment".into());
        out.insert("grammar_overlap_basis".into(), format!("{name}={set}").into());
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
///
/// `mixed_steps` and `aligned_prefill` follow the policy: both are parts of `prefill_first`, so
/// under `compatible` they are off.
pub fn defaults_with(sched: &inferground_backend::ConfigTable) -> anyhow::Result<Defaults> {
    let mut d = defaults().clone();
    let mut speculative = true;
    let (mut resident, mut shortest_first, mut write_policy) = (None, true, None);
    let (mut aging, mut aging_grace) = (0.0, 0);
    let u32_of = |k: &str, v: &Value| {
        v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| anyhow::anyhow!("{k} must be an unsigned integer"))
    };
    let bool_of = |k: &str, v: &Value| v.as_bool().ok_or_else(|| anyhow::anyhow!("{k} must be a boolean"));
    for (k, v) in sched {
        match k.as_str() {
            "active_per_rank" => d.active_per_rank = u32_of(k, v)?,
            "chunk_rows" => d.chunk_rows = u32_of(k, v)?,
            "resident_tokens" => resident = Some(u32_of(k, v)?).filter(|&n| n != 0),
            "mtp_drafts" => {
                let most = glm53_engine::serving_batch::MAX_MTP_DRAFTS;
                d.mtp_drafts = u8::try_from(u32_of(k, v)?).map_err(|_| anyhow::anyhow!("mtp_drafts must be 0 to {most}"))?
            }
            "verify_graph" => d.verify_graph = bool_of(k, v)?,
            "mixed_steps" => d.mixed_steps = bool_of(k, v)?,
            "aligned_prefill" => d.aligned_prefill = bool_of(k, v)?,
            "grammar_overlap" => d.grammar_overlap = bool_of(k, v)?,
            "lookup_drafts" => d.lookup_drafts = bool_of(k, v)?,
            "prefix_cache" => d.prefix_cache = bool_of(k, v)?,
            "shortest_prefill_first" => shortest_first = bool_of(k, v)?,
            "shortest_prefill_aging_factor" => {
                aging = v.as_f64().ok_or_else(|| anyhow::anyhow!("{k} must be a number"))?;
            }
            "shortest_prefill_aging_grace_tokens" => {
                aging_grace = v.as_u64().ok_or_else(|| anyhow::anyhow!("{k} must be a whole number of at least 0"))?;
            }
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
                // Reserved serving key, here the threads of each rank's masks; read through
                // LaunchSpec::grammar_mask_threads.
                u32_of(k, v)?;
            }
            other => anyhow::bail!("unknown glm-5.3 scheduler option {other}"),
        }
    }
    // The merged table does not say whether `true` was written or is the default, so `true`
    // under `compatible` is not refused; `derived_defaults` shows both keys off.
    if d.policy == "compatible" {
        d.mixed_steps = false;
        d.aligned_prefill = false;
    }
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
    d.shortest_prefill_aging = match AgingFactor::new(aging).map_err(anyhow::Error::msg)? {
        Some(_) if !d.shortest_prefill_first => anyhow::bail!(
            "shortest_prefill_aging_factor needs shortest prefill first (prefix_cache = true, shortest_prefill_first not false)"
        ),
        factor => factor,
    };
    if aging_grace > 0 && d.shortest_prefill_aging.is_none() {
        anyhow::bail!("shortest_prefill_aging_grace_tokens needs shortest_prefill_aging_factor above 0");
    }
    d.shortest_prefill_aging_grace = aging_grace;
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

/// The router's per-rank prefill backlog from the front end's load: the uncached prompt tokens
/// each rank reported after its last step, and how many step events have set it. Ranks with one of
/// their `slots` free come first, then those with the fewest requests waiting for one.
fn prefill_backlog_of(load: &serve_front::Load, slots: usize) -> Vec<PrefillBacklog> {
    (0..serve_front::RANKS)
        .map(|r| {
            let over = (load.requests[r] + 1).saturating_sub(slots) as u64;
            PrefillBacklog { tokens: load.prefill_backlog[r] + over * FULL_RANK_BACKLOG, epoch: load.backlog_epoch[r] }
        })
        .collect()
}

/// What a rank with every slot taken adds to its backlog for the router, once more for each request
/// that waits for a slot there: more than any prompts a rank can owe. The router picks the least
/// backlog and looks at the request counts only between equals, so without it a request could go to
/// a full rank that owes few prompt tokens, and wait there while another rank has a free slot.
const FULL_RANK_BACKLOG: u64 = 1 << 40;

#[cfg(test)]
mod tests {
    use super::*;

    /// A login shell's 1024 goes up to SGLang's 65535, or to the hard limit when that is lower;
    /// a soft limit already there (or above) is left alone; an unlimited hard limit caps nothing.
    #[test]
    fn the_prefill_backlog_is_each_rank_s_last_report_and_its_epoch() {
        let mut load = serve_front::Load {
            requests: [0; serve_front::RANKS],
            reserved: [0; serve_front::RANKS],
            queued: [0; serve_front::RANKS],
            prefill_backlog: [0; serve_front::RANKS],
            backlog_epoch: [0; serve_front::RANKS],
            ..Default::default()
        };
        load.prefill_backlog[2] = 4904;
        load.backlog_epoch[2] = 2;
        load.backlog_epoch[5] = 7;
        let backlog = prefill_backlog_of(&load, 32);
        assert_eq!(backlog.len(), serve_front::RANKS);
        assert_eq!(backlog[2], PrefillBacklog { tokens: 4904, epoch: 2 });
        assert_eq!(backlog[5], PrefillBacklog { tokens: 0, epoch: 7 });
        assert_eq!(backlog[0], PrefillBacklog::default());
    }

    /// A rank whose slots are all taken comes after every rank with a free one, whatever they owe.
    #[test]
    fn a_full_rank_reports_more_backlog_than_any_rank_with_a_free_slot() {
        let mut load = serve_front::Load {
            requests: [32, 32, 33, 31, 31, 32, 34, 31],
            prefill_backlog: [0, 4096, 0, 40_000_000, 8192, 0, 0, 0],
            backlog_epoch: [7; serve_front::RANKS],
            ..Default::default()
        };
        let backlog = prefill_backlog_of(&load, 32);
        assert!(backlog.iter().all(|b| b.epoch == 7));
        let mut ranks: Vec<usize> = (0..serve_front::RANKS).collect();
        ranks.sort_by_key(|&r| backlog[r].tokens);
        assert_eq!(ranks, [7, 4, 3, 0, 5, 1, 2, 6]);
        // With a free slot everywhere it is the prompt tokens alone.
        load.requests = [31, 3, 0, 9, 1, 2, 30, 4];
        let tokens: Vec<u64> = prefill_backlog_of(&load, 32).iter().map(|b| b.tokens).collect();
        assert_eq!(tokens, load.prefill_backlog);
        // The limit is the configured one.
        assert_eq!(prefill_backlog_of(&load, 9)[3].tokens, 40_000_000 + FULL_RANK_BACKLOG);
    }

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
        // Mixed steps and aligned prompt phases are parts of `prefill_first`: `compatible` alone
        // turns both off, whatever the keys say (the merged table holds their default, `true`).
        let mut merged = static_profile().sched_defaults;
        merged.insert("policy".into(), "compatible".into());
        let compatible = defaults_with(&merged).unwrap();
        assert_eq!((compatible.policy, compatible.mixed_steps, compatible.aligned_prefill), ("compatible", false, false));
        let derived = derived_defaults(&merged, &[]);
        for key in ["mixed_steps", "aligned_prefill"] {
            assert_eq!(derived[key], serde_json::json!(false));
            assert_eq!(derived[&format!("{key}_source")], serde_json::json!("auto"));
            assert_eq!(derived[&format!("{key}_basis")], serde_json::json!("policy = \"compatible\""));
            merged.insert(key.into(), false.into());
            assert_eq!(defaults_with(&merged).unwrap(), compatible);
            assert_eq!(derived_defaults(&merged, &[])[&format!("{key}_source")], serde_json::json!("set"));
        }
        let derived = derived_defaults(&static_profile().sched_defaults, &[]);
        assert_eq!((&derived["mixed_steps"], &derived["aligned_prefill"]), (&serde_json::json!(true), &serde_json::json!(true)));
        assert_eq!(derived["mixed_steps_basis"], serde_json::json!("policy = \"prefill_first\""));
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
        assert_eq!(static_profile().sched_defaults[threads], serde_json::json!(4));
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
        // Its aging: none by default (0, as SGLang's); a factor needs shortest prefill first in
        // effect and must be a finite number of at least 0.
        assert_eq!(static_profile().sched_defaults["shortest_prefill_aging_factor"], serde_json::json!(0.0));
        assert_eq!(spf(serde_json::json!({"prefix_cache": true})).unwrap().shortest_prefill_aging, None);
        let aged = spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": 0.1})).unwrap();
        assert_eq!(aged.shortest_prefill_aging.map(AgingFactor::get), Some(0.1));
        let whole = spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": 1})).unwrap();
        assert_eq!(whole.shortest_prefill_aging.map(AgingFactor::get), Some(1.0));
        assert_eq!(spf(serde_json::json!({"shortest_prefill_aging_factor": 0})).unwrap(), *defaults());
        assert!(spf(serde_json::json!({"shortest_prefill_aging_factor": 0.1})).is_err());
        assert!(spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_first": false, "shortest_prefill_aging_factor": 0.1})).is_err());
        assert!(spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": -0.1})).is_err());
        assert!(spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": "0.1"})).is_err());
        // A grace before the aging starts: 0 by default; above 0 it needs a factor above 0, and
        // it is a whole number of tokens.
        assert_eq!(static_profile().sched_defaults["shortest_prefill_aging_grace_tokens"], serde_json::json!(0));
        assert_eq!(aged.shortest_prefill_aging_grace, 0);
        let graced = spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": 1, "shortest_prefill_aging_grace_tokens": 100000})).unwrap();
        assert_eq!((graced.shortest_prefill_aging.map(AgingFactor::get), graced.shortest_prefill_aging_grace), (Some(1.0), 100_000));
        assert_eq!(spf(serde_json::json!({"shortest_prefill_aging_grace_tokens": 0})).unwrap(), *defaults());
        assert!(spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_grace_tokens": 100000})).is_err());
        assert!(spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": 1, "shortest_prefill_aging_grace_tokens": -1})).is_err());
        assert!(spf(serde_json::json!({"prefix_cache": true, "shortest_prefill_aging_factor": 1, "shortest_prefill_aging_grace_tokens": 1.5})).is_err());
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
        let derived = derived_defaults(&merged, &[]);
        assert_eq!(derived["resident_tokens"], serde_json::json!(1_048_576));
        assert_eq!(derived["shortest_prefill_first"], serde_json::json!(false));
        assert!(derived.get("host_cache_write_policy").is_none());
        assert_eq!(derived["shortest_prefill_first_source"], serde_json::json!("auto"));
        assert_eq!(derived["shortest_prefill_first_basis"], serde_json::json!("the prefix cache is off"));
        merged.insert("prefix_cache".into(), true.into());
        let derived = derived_defaults(&merged, &[]);
        assert_eq!(derived["resident_tokens"], serde_json::json!(1_146_880));
        assert_eq!(derived["shortest_prefill_first"], serde_json::json!(true));
        assert_eq!(derived["resident_tokens_basis"], serde_json::json!("the prefix cache is on"));
        merged.insert("shortest_prefill_first".into(), false.into());
        let derived = derived_defaults(&merged, &[]);
        assert_eq!(derived["shortest_prefill_first"], serde_json::json!(false));
        assert_eq!(derived["shortest_prefill_first_source"], serde_json::json!("set"));
        assert_eq!(derived["resident_tokens_source"], serde_json::json!("auto"));
        merged.insert("host_cache_write_policy".into(), "write_back".into());
        merged.insert("prefix_cache".into(), false.into());
        assert!(derived_defaults(&merged, &[]).is_empty());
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
    fn grammar_overlap_is_shown_as_the_workers_get_it() {
        let shown = |key: Option<bool>, variable: Option<&str>| {
            let mut sched = static_profile().sched_defaults;
            assert_eq!(sched["grammar_overlap"], serde_json::json!(true));
            if let Some(on) = key {
                sched.insert("grammar_overlap".into(), on.into());
            }
            let env: Vec<(String, String)> =
                variable.iter().map(|v| (serve_launch::GRAMMAR_OVERLAP.to_owned(), (*v).to_string())).collect();
            let derived = derived_defaults(&sched, &env);
            let worker = serve_launch::worker_grammar_overlap(defaults_with(&sched).unwrap().grammar_overlap, &env);
            assert_eq!(derived["grammar_overlap"], serde_json::json!(worker == "1"), "{key:?} {variable:?}");
            let text = |k: &str| derived[k].as_str().unwrap().to_owned();
            (worker == "1", text("grammar_overlap_source"), text("grammar_overlap_basis"))
        };
        let row = |on: bool, source: &str, basis: &str| (on, source.to_owned(), basis.to_owned());
        assert_eq!(shown(None, None), row(true, "auto", "the default"));
        assert_eq!(shown(Some(false), None), row(false, "set", "as set"));
        // The variable wins over the key, either way.
        assert_eq!(shown(None, Some("0")), row(false, "environment", "GLM53_GRAMMAR_OVERLAP=0"));
        assert_eq!(shown(Some(false), Some("1")), row(true, "environment", "GLM53_GRAMMAR_OVERLAP=1"));
        assert_eq!(shown(Some(false), Some("0")), row(false, "environment", "GLM53_GRAMMAR_OVERLAP=0"));
    }

    /// Every `[scheduler]` key changed on its own, with the prefix cache off and on: either the
    /// workers' own checks pass, or `validate_config`, so `serve --print-config` too, refuses the
    /// value and names the key. A new key needs its values here.
    #[test]
    fn every_key_changed_alone_passes_the_workers_checks_or_is_refused_by_name() {
        use serde_json::json;
        // For each value: accepted without the prefix cache, and with it.
        let values = |key: &str| -> Vec<(Value, bool, bool)> {
            let both = |ok: &[Value], refused: &[Value]| {
                let ok = ok.iter().map(|v| (v.clone(), true, true));
                ok.chain(refused.iter().map(|v| (v.clone(), false, false))).collect::<Vec<_>>()
            };
            match key {
                "active_per_rank" => both(&[json!(1), json!(16), json!(32)], &[json!(0), json!(33), json!(64)]),
                "chunk_rows" => both(&[json!(1024), json!(2048), json!(4096)], &[json!(0), json!(64), json!(8192)]),
                "resident_tokens" => both(
                    &[json!(0), json!(524_288), json!(2_097_152)],
                    &[json!(1), json!(1_000_000), json!(33_554_432)],
                ),
                // Below two drafts the default `verify_graph = true` does not hold.
                "mtp_drafts" => both(&[json!(2), json!(3), json!(4)], &[json!(0), json!(1), json!(8), json!(300)]),
                "policy" => both(&[json!("prefill_first"), json!("compatible")], &[json!("fifo")]),
                "decode_after" | "prefill_decode_interval" => both(&[json!(0), json!(4)], &[json!("4")]),
                // Each needs `prefill_decode_interval`.
                "prefill_interval_fill" | "prefill_interval_long_prompt" | "prefill_interval_min_decode" => {
                    both(&[json!(0)], &[json!(75)])
                }
                "prefill_delay" => both(&[Value::Null, json!(30)], &[json!(0)]),
                "mixed_steps" | "aligned_prefill" | "grammar_overlap" | "lookup_drafts" | "verify_graph" | "prefix_cache"
                | "shortest_prefill_first" => both(&[json!(true), json!(false)], &[json!(1)]),
                "shortest_prefill_aging_factor" => vec![(json!(0.0), true, true), (json!(0.01), false, true), (json!(-1.0), false, false)],
                // Needs an aging factor.
                "shortest_prefill_aging_grace_tokens" => both(&[json!(0)], &[json!(100_000)]),
                "host_cache_write_policy" => vec![
                    (json!("auto"), true, true),
                    (json!("write_through"), true, true),
                    (json!("write_back"), false, true),
                    (json!("write_back_async"), false, true),
                    (json!("never"), false, false),
                ],
                STAGE_MANIFEST_KEY => both(&[json!("")], &[json!(1)]),
                inferground_backend::GRAMMAR_MASK_THREADS_KEY => both(&[json!(1), json!(8)], &[json!("8")]),
                other => panic!("no values for the scheduler key {other}: add them to this test"),
            }
        };
        let check = |sched: &ConfigTable| <Backend as ModelBackend>::validate_config(sched);
        for cached in [false, true] {
            let mut base = static_profile().sched_defaults;
            base.insert("prefix_cache".into(), cached.into());
            assert_eq!(check(&base), Ok(()));
            for key in base.keys() {
                for (value, off, on) in values(key) {
                    let mut sched = base.clone();
                    sched.insert(key.clone(), value.clone());
                    let case = format!("{key} = {value} with prefix_cache = {cached}");
                    match (check(&sched), if cached { on } else { off }) {
                        (Ok(()), true) => {}
                        (Err(why), false) => assert!(why.contains(key.as_str()), "{case}: the refusal does not name it: {why}"),
                        (got, _) => panic!("{case}: {got:?}"),
                    }
                }
            }
            // Under `compatible` the parts of `prefill_first` that are off by default are refused
            // by name, and those that are on by default are off.
            base.insert("policy".into(), "compatible".into());
            for key in ["mixed_steps", "aligned_prefill"] {
                for on in [true, false] {
                    let mut sched = base.clone();
                    sched.insert(key.into(), on.into());
                    assert_eq!(check(&sched), Ok(()), "{key} = {on}");
                }
            }
            for (key, value) in [("prefill_delay", 30), ("prefill_decode_interval", 32), ("mtp_drafts", 4)] {
                let mut sched = base.clone();
                sched.insert(key.into(), value.into());
                let why = check(&sched).expect_err(key);
                assert!(why.contains(key), "{key}: {why}");
            }
            // Drafts past the widest verify step: the refusal says what to change under each
            // policy, and each change it names is accepted.
            for (policy, needs) in [
                ("compatible", "needs policy = \"prefill_first\" with mixed_steps = true, or mtp_drafts of 3 or less"),
                ("prefill_first", "needs mixed_steps = true, or mtp_drafts of 3 or less"),
            ] {
                let mut sched = base.clone();
                sched.extend([
                    ("policy".into(), policy.into()),
                    ("mixed_steps".into(), false.into()),
                    ("aligned_prefill".into(), false.into()),
                    ("mtp_drafts".into(), 4.into()),
                ]);
                let why = check(&sched).unwrap_err();
                assert!(why.contains(needs), "{policy}: {why}");
                let mut fewer = sched.clone();
                fewer.insert("mtp_drafts".into(), 3.into());
                assert_eq!(check(&fewer), Ok(()), "{policy}");
                sched.extend([("policy".into(), "prefill_first".into()), ("mixed_steps".into(), true.into())]);
                assert_eq!(check(&sched), Ok(()), "{policy}");
            }
            // Without speculative decoding the ranks start with no drafts.
            let mut plain = static_profile().sched_defaults;
            plain.insert("prefix_cache".into(), cached.into());
            plain.insert(SPECULATIVE_DECODING_KEY.into(), false.into());
            assert_eq!(check(&plain), Ok(()));
        }
        // The message is the user's: no name of the part that refused it.
        let mut sched = static_profile().sched_defaults;
        sched.insert("prefill_delay".into(), 0.into());
        assert_eq!(check(&sched).unwrap_err(), "prefill_delay must be at least 1; leave the key out for no delay");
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

    /// Walks requests of all eight ranks through the per-rank pools and, step for step, through one
    /// pool for all of them that also makes the first masks: every bit of every mask and every
    /// answer is the same. Each request goes on with tokens its mask allows; its drafts are such
    /// tokens or any others, so that chains break at every place. Returns the masks compared.
    fn same_masks_as_one_pool(compiler: &inferground_grammar::GrammarCompiler, specs: &[inferground_grammar::GrammarSpec], steps: usize) -> usize {
        use serve_front::ConstraintSource;
        struct Walk {
            key: u64,
            rank: usize,
            accept: Vec<u32>,
            draft: Vec<u32>,
            random: u64,
            done: bool,
        }
        impl Walk {
            fn random(&mut self, below: usize) -> usize {
                self.random = self.random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (self.random >> 33) as usize % below
            }
        }
        let vocab = compiler.vocab_size();
        let pick = |w: &mut Walk, row: &[u32]| -> Option<u32> {
            let allowed: Vec<u32> = (0..vocab as u32).filter(|&t| row[(t / 32) as usize] >> (t % 32) & 1 == 1).collect();
            let go_on: Vec<u32> = allowed.into_iter().filter(|t| !compiler.eos_tokens().contains(t)).collect();
            (!go_on.is_empty()).then(|| go_on[w.random(go_on.len())])
        };
        let matcher = |spec| GrammarHandle::new(compiler.compile(spec).unwrap());
        let source = PoolSource::new(4);
        let mut ranks: Vec<_> = (0..usize::from(RANKS)).map(|_| source.rank()).collect();
        let mut one = PoolConstraints::new(8);
        let mut walks = Vec::new();
        let mut compared = 0;
        for n in 0..specs.len() * 2 * usize::from(RANKS) {
            let (key, spec) = (n as u64, &specs[n % specs.len()]);
            let mut w = Walk { key, rank: n / 2 % usize::from(RANKS), accept: vec![], draft: vec![], random: key + 1, done: false };
            let (mut new, mut old) = (vec![7u32; MASK_WORDS], vec![0u32; MASK_WORDS]);
            let mut boxed: Box<dyn std::any::Any + Send> = Box::new(matcher(spec));
            source.first_mask(&mut *boxed, &mut new).unwrap();
            ranks[w.rank].admit(key, boxed).unwrap();
            one.admit(key, Box::new(matcher(spec))).unwrap();
            assert_eq!(one.step(&[ConstraintRow { key, accept: &[], draft: &[] }], &mut old).unwrap(), vec![true]);
            assert!(new == old, "first mask of request {key}");
            compared += 1;
            match pick(&mut w, &new) {
                Some(t) => w.accept = vec![t],
                None => w.done = true,
            }
            walks.push(w);
        }
        for step in 0..steps {
            for w in walks.iter_mut().filter(|w| !w.done) {
                w.draft = (0..w.random(4)).map(|_| w.random(vocab) as u32).collect();
            }
            // What the drafts would be: the first one from the mask after `accept`.
            let run = |c: &mut dyn Constraints, of: &[&Walk]| {
                let rows: Vec<ConstraintRow<'_>> = of.iter().map(|w| ConstraintRow { key: w.key, accept: &w.accept, draft: &w.draft }).collect();
                let total: usize = of.iter().map(|w| 1 + w.draft.len()).sum();
                let mut bitmap = vec![0u32; total * MASK_WORDS];
                let ok = c.step(&rows, &mut bitmap).unwrap();
                (ok, bitmap)
            };
            let of_rank = |r: usize| -> Vec<&Walk> { walks.iter().filter(|w| !w.done && w.rank == r).collect() };
            // The ranks at the same time, as the front end's event threads call them.
            let new: Vec<(Vec<bool>, Vec<u32>)> = std::thread::scope(|s| {
                let threads: Vec<_> =
                    ranks.iter_mut().enumerate().map(|(r, c)| (of_rank(r), c)).map(|(of, c)| s.spawn(move || run(&mut **c, &of))).collect();
                threads.into_iter().map(|t| t.join().unwrap()).collect()
            });
            let mut next = Vec::new();
            for (r, (ok, bitmap)) in new.iter().enumerate() {
                let of = of_rank(r);
                if of.is_empty() {
                    continue;
                }
                let (ok_one, bitmap_one) = run(&mut one, &of);
                assert_eq!(ok, &ok_one, "rank {r}, step {step}");
                assert!(bitmap == &bitmap_one, "rank {r}, step {step}: the masks differ");
                let mut at = 0;
                for (w, &ok) in of.iter().zip(ok) {
                    assert!(ok, "request {} step {step}: an allowed token was refused", w.key);
                    next.push((w.key, bitmap[at * MASK_WORDS..(at + 1) * MASK_WORDS].to_vec()));
                    at += 1 + w.draft.len();
                    compared += 1 + w.draft.len();
                }
            }
            for (key, row) in next {
                let w = &mut walks[key as usize];
                match pick(w, &row) {
                    Some(t) => w.accept = vec![t],
                    None => w.done = true,
                }
            }
        }
        compared
    }

    #[test]
    fn per_rank_pools_give_the_masks_of_one_pool_bit_for_bit() {
        use inferground_grammar::{GrammarCompiler, GrammarSpec, VocabTokenEnv};
        let mut vocab: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        vocab.extend(["{\"", "\": ", "\", \"", "true", "name", "age", "12", "ab", "abc", "  "].iter().map(|t| t.as_bytes().to_vec()));
        let eos = vocab.len() as u32;
        vocab.push(b"\0eos".to_vec());
        let compiler = GrammarCompiler::from_tok_env(VocabTokenEnv::from_vocab(vocab, eos).unwrap(), vec![eos]).unwrap();
        let schema = serde_json::json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]});
        let specs = [
            GrammarSpec::JsonSchema(schema.to_string()),
            GrammarSpec::JsonObject,
            GrammarSpec::Regex("(ab|c[0-9]{2})+x".into()),
        ];
        assert!(same_masks_as_one_pool(&compiler, &specs, 40) > 1000);
    }

    /// The same over the model's tokenizer and the grammar of a request with tools
    /// (`IG_PARITY_GLM_DIR`: the checkpoint directory).
    #[test]
    #[ignore = "needs IG_PARITY_GLM_DIR"]
    fn per_rank_pools_give_the_masks_of_one_pool_on_the_model_tokenizer() {
        use inferground_grammar::{glm_tool_grammar::glm47_assistant_lark, GrammarCompiler, GrammarSpec};
        let dir = PathBuf::from(std::env::var_os("IG_PARITY_GLM_DIR").expect("IG_PARITY_GLM_DIR"));
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        let config: Value = serde_json::from_str(&read("config.json")).unwrap();
        let eos: Vec<u32> = config["eos_token_id"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
        let compiler = GrammarCompiler::from_tokenizer_json(&read("tokenizer.json"), Some(154_880), &eos).unwrap();
        let schema = serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]});
        let tools = [("get_current_weather".to_string(), schema.clone())];
        let special = |m: &str| compiler.special_token(m).is_some();
        let specs = [
            GrammarSpec::Lark(glm47_assistant_lark(true, &tools, false, true, special).unwrap()),
            GrammarSpec::Lark(glm47_assistant_lark(false, &tools, true, true, special).unwrap()),
            GrammarSpec::JsonSchema(schema.to_string()),
        ];
        println!("masks compared: {}", same_masks_as_one_pool(&compiler, &specs, 40));
    }

    /// The first mask of a request comes from its matcher before a pool has it, the same as the
    /// pool's; what is no matcher of this service, or panics, is refused there.
    #[test]
    fn first_masks_come_from_the_matcher_before_a_pool_has_it() {
        use serve_front::ConstraintSource;
        struct Panics;
        impl inferground_backend::GrammarMatcher for Panics {
            fn fill_mask(&mut self, _: &mut [u32]) {
                panic!("no mask")
            }
            fn accept(&mut self, _: &[u32]) -> bool {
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
                2
            }
        }
        struct Wider;
        impl inferground_backend::GrammarMatcher for Wider {
            fn fill_mask(&mut self, _: &mut [u32]) {}
            fn accept(&mut self, _: &[u32]) -> bool {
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
                3
            }
        }
        let source = PoolSource::new(2);
        let mut early = vec![u32::MAX; MASK_WORDS];
        let mut matcher: Box<dyn std::any::Any + Send> = Box::new(GrammarHandle::new(Counting { next: 40 }));
        source.first_mask(&mut *matcher, &mut early).unwrap();
        assert_eq!(allowed(&early), vec![40]);
        // The matcher did not move: a rank's pool goes on from the first position.
        let (mut a, mut b) = (source.rank(), source.rank());
        a.admit(1, matcher).unwrap();
        let mut pooled = vec![0u32; MASK_WORDS];
        assert_eq!(a.step(&[ConstraintRow { key: 1, accept: &[], draft: &[] }], &mut pooled).unwrap(), vec![true]);
        assert_eq!(pooled, early);
        // Each rank has its own matchers.
        assert!(b.step(&[ConstraintRow { key: 1, accept: &[], draft: &[] }], &mut pooled).is_err());
        let refused = |m: Box<dyn std::any::Any + Send>| {
            let mut m = m;
            source.first_mask(&mut *m, &mut vec![0u32; MASK_WORDS]).unwrap_err()
        };
        assert_eq!(refused(Box::new(5u32)), "not a grammar handle");
        assert_eq!(refused(Box::new(GrammarHandle::new(Panics))), "grammar start refused: the matcher panicked");
        assert_eq!(refused(Box::new(GrammarHandle::new(Wider))), "grammar vocabulary of 3 words differs from the service's");
    }
}

#[cfg(test)]
mod rank_cache_tests;
