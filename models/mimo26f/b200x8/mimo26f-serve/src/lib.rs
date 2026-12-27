//! MiMo-V2.6-Flash backend of the inferground serving seam.
//!
//! The backend wraps the serving front end of `mimo26f-engine`: a front end that routes
//! requests to eight rank workers (one per B200, DP8 attention + EP8 MoE), each running
//! its own scheduler and forward loop (`mimo26f_engine::mimo::device::serve`) and talking
//! line-delimited JSON on its stdin/stdout. `submit` / `cancel` / `load` map onto
//! `serve_front::Front`; the workers are this binary re-executed as `inferground worker`.
//!
//! A rank's scheduler is SGLang 0.5.23's per DP rank: prefill first (a rank holding a prompt to
//! prefill runs an extend step, which decodes none of its running requests), at most
//! [`PREFILL_ROWS`] prompt rows per rank and step. These are fixed, not settings: the `[scheduler]`
//! keys of the copied machinery that would change them are not in the profile ([`NOT_SETTINGS`]).
//! Settings of SGLang's change when prompts are taken, all off by default: `[scheduler]
//! prefill_decode_interval`, its `--prefill-decode-interval`, spaces the prefills out, and
//! `prefill_delayer_max_delay_passes` (with `prefill_delayer_low_watermark`), its prefill delayer, makes
//! the ranks take new prompts in the same steps; `schedule_policy = "shortest-prefill-first"`, its
//! `--schedule-policy`, takes the waiting prompt with the least to prefill first. Another setting sizes each rank's full-attention KV pool,
//! which also holds the prefix cache's pages: `[scheduler] resident_tokens` (2^20 by default, the
//! context of one request; see [`check_resident_tokens`]).
//!
//! The rank workers are `mimo26f_engine::mimo::serve_worker` (the S5 device path: per-layer KV
//! pools, batched prefill, decode graphs up to the running limit, the greedy and row samplers);
//! `launch` writes their configurations with `mimo26f_engine::mimo::launch`. The front end and
//! the wire protocol are the copied serving machinery. MTP decoding (three drafts a step, the draft
//! graph) is on unless `[scheduler] mtp = false` or `--disable-speculative-decoding`; its kernels are
//! the installed build's kernel group mtp. The prefix cache is off unless `[scheduler] prefix_cache = true`; with it,
//! `--kv-host-cache-size` puts a host tier behind it (`mimo26f_engine::mimo::device::host_tier`: each rank's share as
//! full-attention host pages and sliding-window host units, `[scheduler] host_swa_ratio` pages a unit; see
//! [`cache_tiers`]). There is no disk tier. `profile` reads the checkpoint's geometry and refuses one this build is
//! not written for (`profile.rs`). `Prepare` has no W artifact yet.
//!
//! Runtime artifacts: the installed build's, under `<exe_dir>/inferground-kernels/` (the kernel groups
//! and wheels `kernels.toml` pins; see `mimo::installed`). The internal scheduler key
//! `mimo26f.kit_layout` names a kit layout file instead (an S5 kit; see `mimo::launch`).

#[cfg(not(feature = "hw-b200x8"))]
compile_error!("mimo26f-serve needs a hardware profile: enable feature `hw-b200x8`");

pub mod profile;

use inferground_backend::profile::{hf_profile, StaticProfile};
use inferground_backend::{
    ArtifactKey, CacheTier, ArtifactRecord, ConfigTable, ArtifactSpec, BackendMetrics, BuildInfo, Capabilities, Event, EventSink,
    Finish, GenRequest, GpuSet, Health, HwId, LaunchSpec, LoadSnapshot, ModelBackend, ModelProfile,
    Prepare, RankCacheStats, RankLoad, ReqHandle, Reject, TokenLogprob, Usage, WeightsInfo, WorkerArgs,
};
use mimo26f_engine::mimo::device::serve::QueuePolicy;
use mimo26f_engine::serve_front::{self, Front, Refusal, Submission};
use mimo26f_engine::mimo::device::host_tier;
use mimo26f_engine::mimo::device::kit::Kit;
use mimo26f_engine::mimo::installed::Installed;
use mimo26f_engine::mimo::serve_worker::mtp_libraries;
use mimo26f_engine::mimo::launch::{self as mimo_launch, FrontPlan, KitLayout, RankPlan, SERVE_PLAN};
use mimo26f_engine::serve_launch::{self, Defaults, B200X8};
use mimo26f_engine::serve_scheduler::SamplingExtras;
use mimo26f_engine::serve_wire::{Sample, SAMPLING_EPS};
use serde_json::Value;
use smallvec::SmallVec;
use inferground_backend::GrammarHandle;
use inferground_grammar::{MaskSlot, MaskWorkerPool, StepRow};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// Internal scheduler key naming the kit layout file the ranks load (`mimo::launch`); empty
/// (the default) means the installed build next to the binary.
pub const KIT_LAYOUT_KEY: &str = "mimo26f.kit_layout";
/// Reserved scheduler key `--disable-speculative-decoding` sets to false (the seam's
/// `SPECULATIVE_DECODING_KEY`; read here until `LaunchSpec::speculative_enabled` lands in
/// the integration branch).
pub const SPECULATIVE_DECODING_KEY: &str = "speculative_decoding";
/// The workers' compiler-refusal guard, built from `native/guard/no_compile.c` (build.rs).
pub const GUARD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/no-compile.so"));
/// Kernel directory next to the binary, written by the build (class K artifacts; groups under
/// `mimo26f/`, the pinned runtime under `runtime/`).
pub const KERNELS_DIR: &str = "inferground-kernels";

/// Model id (the `model-*` feature suffix).
pub const MODEL: &str = "mimo26f";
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
/// Why a rank runs without the host tier the launch planned.
pub const NO_HOST_TIER: &str = "runs without a host tier (pinning host memory failed)";
/// Environment switch of the prefix cache's GPU checks: with 1, a request's cache salt can name a
/// test hook of the workers' scheduler.
pub const TEST_HOOKS_ENV: &str = "IG_MIMO26F_TEST_HOOKS";

/// Prompt rows a rank prefills at most in one step: SGLang's `chunked_prefill_size` on a B200
/// (16,384) over the 8 DP ranks.
pub const PREFILL_ROWS: usize = mimo26f_engine::mimo::device::s4::CHUNK;

/// The `[scheduler]` options of the copied serving machinery (`serve_launch::Defaults`) that the
/// serving worker does not have, each with what the worker does instead. They are not in the
/// profile, so `serve --print-config` does not show them and `--config` refuses them;
/// [`defaults_with`] refuses them with these reasons.
pub const NOT_SETTINGS: [&str; 8] =
    ["chunk_rows", "policy", "prefill_delay", "mixed_steps", "aligned_prefill", "mtp_drafts", "verify_graph", "lookup_drafts"];

/// What the serving worker does in place of the option `key` of [`NOT_SETTINGS`].
pub fn not_a_setting(key: &str) -> Option<String> {
    let why = match key {
        "chunk_rows" => format!("a rank prefills at most {PREFILL_ROWS} prompt rows a step (SGLang's chunked_prefill_size over 8 DP ranks)"),
        "policy" => "every rank runs prefill first, as SGLang's scheduler does per DP rank; `[scheduler] schedule_policy` orders its waiting prompts".into(),
        "prefill_delay" => {
            "`[scheduler] prefill_delayer_max_delay_passes` is SGLang's prefill delayer, and `prefill_decode_interval` spaces the prefills out as SGLang's --prefill-decode-interval does".into()
        }
        "mixed_steps" => "a rank's extend step decodes none of its running requests (no mixed chunk)".into(),
        "aligned_prefill" => "`[scheduler] prefill_delayer_max_delay_passes` makes the ranks take new prompts in the same steps".into(),
        "mtp_drafts" | "verify_graph" | "lookup_drafts" => {
            "MTP drafts with the checkpoint's three draft heads; `[scheduler] mtp` (or --disable-speculative-decoding) turns it off".into()
        }
        _ => return None,
    };
    Some(why)
}

/// Default of `grammar_mask_threads`, the threads that compute the masks of one rank's step (all
/// eight ranks: 32). Four keep the masks of 32 requests with tools inside a decode step.
const MASK_THREADS_PER_RANK: u32 = 4;

/// The defaults of this build's hardware profile.
pub fn defaults() -> &'static Defaults {
    &B200X8
}

fn static_profile() -> StaticProfile {
    let d = defaults();
    // The settings the serving worker reads, at the values it runs with (see [`NOT_SETTINGS`] for the
    // copied machinery's options it does not have).
    let mut sched = serde_json::Map::new();
    sched.insert("active_per_rank".into(), d.active_per_rank.into());
    sched.insert("prefix_cache".into(), d.prefix_cache.into());
    sched.insert("resident_tokens".into(), d.resident_tokens.into());
    sched.insert("mtp".into(), d.mtp.into());
    sched.insert("swa_keys".into(), d.swa_keys.into());
    sched.insert("prefill_decode_interval".into(), d.prefill_decode_interval.into());
    sched.insert("schedule_policy".into(), d.schedule_policy.name().into());
    sched.insert("prefill_delayer_max_delay_passes".into(), d.prefill_delayer_max_delay_passes.into());
    sched.insert("prefill_delayer_low_watermark".into(), (f64::from(d.prefill_delayer_low_watermark_permille) / 1000.0).into());
    sched.insert("host_swa_ratio".into(), d.host_swa_ratio.into());
    // The front end's routing over the ranks. Without the prefix cache, sending a prompt to the rank that
    // served its prefix buys nothing and only piles requests on it: every request goes to the least-loaded
    // rank. With it, a repeat has to reach the rank that holds its pages (upstream's threshold).
    sched.insert("router_cache_threshold".into(), 1.0.into());
    sched.insert("router_cache_threshold_with_prefix_cache".into(), 0.3.into());
    sched.insert(inferground_backend::GRAMMAR_MASK_THREADS_KEY.into(), MASK_THREADS_PER_RANK.into());
    sched.insert(KIT_LAYOUT_KEY.into(), "".into());
    StaticProfile {
        served_name: "mimo26f",
        architectures: &[profile::ARCHITECTURE],
        // SGLang 0.5.23's names (`--tool-call-parser mimo`, `--reasoning-parser mimo`).
        tool_parser: Some("mimo"),
        reasoning_parser: Some("mimo"),
        max_model_len: mimo26f_engine::serve_wire::MODEL_CONTEXT as u32,
        sched_defaults: sched,
        default_max_queued_requests: d.queue_capacity as u32,
        // The host tier is off unless `--kv-host-cache-size` asks for one.
        default_kv_host_cache_bytes: 0,
    }
}

/// The MiMo-V2.6-Flash backend.
pub struct Backend {
    front: Arc<Front>,
    capabilities: Capabilities,
    tiers: CacheTiers,
    /// Whether the workers keep a prefix cache.
    prefix_cache: bool,
    /// Each rank's full-attention KV pool pages (page 0 aside), as `load` reports them.
    kv_total_pages: u64,
}

/// The positions an MTP request reserves past its prompt and output cap, as SGLang's
/// `compute_num_reserved_tokens` (`managers/utils.py`) counts them for 3 steps of top-k 1: the 4 draft tokens a
/// verify writes. Its context check (`tokenizer_manager.py` `_validate_one_request`) refuses a request when
/// prompt + max_new_tokens + 4 exceeds the context, so in MTP mode the context the front end checks is 4 less.
pub const MTP_RESERVED_TOKENS: u32 = 4;
/// The draft depth: the checkpoint's three MTP heads, top-k 1.
pub const MTP_DEPTH: u8 = 3;

/// The cache tiers a launch builds behind the GPU prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTiers {
    /// The host tier: `--kv-host-cache-size` gives each rank at least one sliding-window unit and its pages, and
    /// the prefix cache is on.
    pub host: bool,
    /// Its full-attention host pages and sliding-window host units per rank (0 when off).
    pub host_ga_pages: u32,
    pub host_swa_units: u32,
    /// Host bytes each rank pins for them (0 when off).
    pub host_bytes_per_rank: u64,
    /// The disk tier's directory (none: mimo26f has no disk tier).
    pub disk: Option<PathBuf>,
    /// Why the host tier is off, when it is.
    pub host_off_reason: Option<String>,
    /// Why the disk tier is off, when a directory was given and it is.
    pub disk_off_reason: Option<&'static str>,
    /// The start-up lines (none for the default, a host tier size of 0).
    pub log: Vec<String>,
}

/// The tiers `cache` asks for with the settings `d` ([`mimo26f_engine::mimo::device::host_tier::plan_tiers`]):
/// the host tier behind the prefix cache, never a disk tier. A relative disk directory is refused: every rank
/// must name the same directory. Pure: `launch` logs the lines, `serve --print-config` shows the result.
pub fn cache_tiers(cache: &inferground_backend::CacheSpec, d: &Defaults) -> anyhow::Result<CacheTiers> {
    let plan = host_tier::plan_tiers(cache.host_bytes, d.prefix_cache, d.host_swa_ratio, d.mtp, RANKS);
    let host = plan.off_reason.is_none();
    let disk_off_reason = match &cache.disk_dir {
        Some(dir) if !dir.is_absolute() => {
            anyhow::bail!("--kv-disk-cache-dir must be an absolute path (got {})", dir.display())
        }
        Some(_) if host => "mimo26f has no disk tier",
        Some(_) => "the disk tier needs the host tier",
        None => "no --kv-disk-cache-dir",
    };
    Ok(CacheTiers {
        host,
        host_ga_pages: plan.ga_pages,
        host_swa_units: plan.swa_units,
        host_bytes_per_rank: plan.bytes_per_rank(d.mtp),
        disk: None,
        host_off_reason: plan.off_reason.clone(),
        disk_off_reason: Some(disk_off_reason),
        log: plan.log,
    })
}

/// Host memory the whole server uses at full load with the host tier off (peak RSS plus
/// 10%, rounded up to 16 GiB), for the automatic host tier size. The GLM-5.3 line's
/// measurement until this line measures its own.
pub const HOST_MEMORY_RESERVE: u64 = 64 << 30;

/// The `cache_tiers` table of `serve --print-config`: what `launch` builds for
/// `sched` and `cache` (the host size per rank; 0 or null for a tier not built).
pub fn cache_tiers_table(sched: &ConfigTable, cache: &inferground_backend::CacheSpec) -> ConfigTable {
    let prefix_cache = sched.get("prefix_cache").and_then(Value::as_bool).unwrap_or(defaults().prefix_cache);
    // The settings launch reads (a table it would refuse shows the defaults' sizes with its prefix cache).
    let d = defaults_with(sched).unwrap_or_else(|_| Defaults { prefix_cache, ..defaults().clone() });
    let mut t = ConfigTable::new();
    t.insert("prefix_cache".into(), prefix_cache.into());
    match cache_tiers(cache, &d) {
        Ok(tiers) => {
            t.insert("host_bytes_per_rank".into(), tiers.host_bytes_per_rank.into());
            t.insert("host_off_reason".into(), tiers.host_off_reason.into());
            t.insert("disk_dir".into(), tiers.disk.as_ref().map(|d| d.display().to_string()).into());
            t.insert("disk_bytes".into(), tiers.disk.as_ref().map(|_| cache.disk_bytes).into());
            t.insert("disk_off_reason".into(), tiers.disk_off_reason.into());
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
    /// The alternatives per token the request asked for: the workers send the most any request may.
    top: usize,
}
impl Publisher {
    /// A token's logprob, with the alternatives the request asked for.
    fn logprob(&self, token: u32, v: &serve_front::TokenLogprob) -> TokenLogprob {
        TokenLogprob { token, logprob: v.logprob, top: v.top.iter().take(self.top).copied().collect() }
    }
}
impl serve_front::EventSink for Publisher {
    fn tokens(&mut self, ids: &[u32], logprobs: Option<&[serve_front::TokenLogprob]>) {
        let cached_tokens = if self.first { Some(self.cached) } else { None };
        self.first = false;
        let logprobs = logprobs.map(|values| ids.iter().zip(values).map(|(&token, v)| self.logprob(token, v)).collect());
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
    fn cached(&mut self, tokens: u32) {
        self.cached = tokens;
    }
    /// The token that ends the request, just before its end. The shared layer counts it from the end's
    /// `Finish::Stop` (`Backend::counts_stop_token`); its logprob, if the request asked for logprobs, is from here.
    fn stop_token(&mut self, token: u32, logprob: Option<&serve_front::TokenLogprob>) {
        if let Some(v) = logprob {
            self.sink.set_stop_logprob(self.logprob(token, v));
        }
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

/// What the backend admits: greedy or device-sampled requests (temperature, top-p, top-k,
/// min-p, seed, penalties, logit bias, logprobs, grammars), text only.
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
        || s.logit_bias.iter().any(|&(t, b)| t >= mimo26f_engine::serve_wire::VOCAB || !b.is_finite())
    {
        return Err(Reject::Invalid("penalties or logit_bias out of range".into()));
    }
    if s.temperature.is_nan() || s.temperature < 0.0 || !(s.top_p > 0.0 && s.top_p <= 1.0) || !(0.0..=1.0).contains(&s.min_p) {
        return Err(Reject::Invalid("temperature, top_p or min_p out of range".into()));
    }
    if !req.mm.is_empty() {
        return Err(Reject::Invalid("mimo26f takes text only (images, video and audio are not built yet)".into()));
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
            deps: vec![("source_commit".into(), mimo26f_engine::serve_launch::SOURCE_COMMIT.into())],
        }
    }

    /// What this binary compiled in: the kernels' CUDA architectures (`IG_CUDA_ARCH`,
    /// `none` without CUDA). build-check.toml holds the official build's value.
    fn build_caps() -> Vec<(String, String)> {
        vec![("cuda_arch".into(), mimo26f_engine::KERNEL_CUDA_ARCHS.into())]
    }

    fn host_memory_reserve() -> Option<u64> {
        Some(HOST_MEMORY_RESERVE)
    }

    fn cache_tiers(sched: &ConfigTable, _max_model_len: u32, cache: &inferground_backend::CacheSpec) -> ConfigTable {
        cache_tiers_table(sched, cache)
    }

    /// The merged `[scheduler]` table, checked before anything starts as `launch` reads it.
    fn validate_config(sched: &ConfigTable) -> Result<(), String> {
        defaults_with(sched).map(|_| ()).map_err(|e| e.to_string())
    }

    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile> {
        let p = hf_profile(weights, &static_profile())?;
        profile::check_geometry(&profile::read_geometry(&weights.config)?)?;
        Ok(p)
    }

    fn launch(spec: LaunchSpec) -> anyhow::Result<Self> {
        // Before any worker starts, so they inherit it too.
        raise_open_file_limit();
        let defaults = defaults_with(&spec.sched)?;
        let artifacts = artifacts_for(&spec)?;
        let inherited: Vec<(String, String)> = std::env::vars().collect();
        if artifacts.device() {
            serve_launch::refuse_hidden_gpus(&inherited).map_err(anyhow::Error::msg)?;
            if serve_launch::worker_devices(&inherited).1 {
                eprintln!("{}", serve_launch::DEFAULT_DEVICES_NOTE);
            }
        }
        let tiers = cache_tiers(&spec.cache, &defaults)?;
        for line in &tiers.log {
            eprintln!("{line}");
        }
        if spec.cache.disk_dir.is_some() {
            eprintln!("mimo26f cache tiers: no disk tier ({})", tiers.disk_off_reason.unwrap_or_default());
        }
        let test_hooks = std::env::var_os(TEST_HOOKS_ENV).is_some_and(|v| v == "1");
        if test_hooks {
            eprintln!("mimo26f: {TEST_HOOKS_ENV}=1: cache salts name the prefix cache's test hooks");
        }
        // The ranks pin the host tier before they are ready: the limits of a start grow with it.
        let pinning = mimo_launch::host_tier_start_allowance(tiers.host_bytes_per_rank * RANKS as u64);
        let base = rank_plan(&defaults, test_hooks);
        let plan = RankPlan {
            host_ga_pages: tiers.host_ga_pages as usize,
            host_swa_units: tiers.host_swa_units as usize,
            rdv_deadline_s: base.rdv_deadline_s + pinning.as_secs(),
            ..base
        };
        let front_plan = FrontPlan {
            queue_capacity: spec.max_queued_requests as usize,
            request_timeout: defaults.request_timeout,
            ready_timeout: defaults.ready_timeout + pinning,
        };
        let session = serve_launch::new_session().map_err(anyhow::Error::msg)?;
        let run_dir = std::env::temp_dir().join(format!("inferground-mimo26f-{session}"));
        let layout = match artifacts {
            Artifacts::Kit(layout) => layout,
            Artifacts::Installed(installed) => installed.stage(&run_dir, GUARD).map_err(anyhow::Error::msg)?,
        };
        mtp_kernels(&layout, plan.mtp)?;
        let prepared = mimo_launch::prepare(
            &layout,
            &plan,
            &front_plan,
            &spec.weights.path,
            &spec.worker_exe,
            &[],
            &run_dir,
            &inherited,
        )
        .map_err(anyhow::Error::msg)?;
        mimo_launch::write(&prepared).map_err(anyhow::Error::msg)?;
        let worker_args: Vec<WorkerArgs> = prepared
            .configs
            .iter()
            .enumerate()
            .map(|(rank, (path, _))| WorkerArgs {
                rank: rank as u16,
                world: RANKS,
                ipc: prepared.rdv.display().to_string(),
                payload: path.display().to_string(),
            })
            .collect();
        let mut front_spec = prepared.spec;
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
        // One resident mask-worker pool per rank.
        front.set_constraints(Box::new(PoolSource::new(spec.grammar_mask_threads())));
        // The positions the RoPE tables cover bound the context served.
        let mut capabilities = Backend::default_capabilities(spec.max_model_len.min(layout.max_positions.min(u32::MAX as usize) as u32));
        capabilities.max_running_per_rank = plan.max_running as u32;
        if plan.mtp {
            capabilities = mtp_capabilities(capabilities);
        }
        let kv_total_pages = plan.pool_pages.saturating_sub(1) as u64;
        Ok(Backend { front, capabilities, tiers, prefix_cache: defaults.prefix_cache, kv_total_pages })
    }

    fn worker_main(args: WorkerArgs) -> ! {
        let run = || -> anyhow::Result<()> {
            inferground_backend::worker::worker_init()?;
            inferground_backend::worker::log_debug_env(&["IG_MIMO26F_DEBUG_"]);
            let config = PathBuf::from(&args.payload);
            // `<run_dir>/configs/rank-R.json`: the report goes to `<run_dir>/out/rank-R.json`.
            let out = match (config.parent().and_then(Path::parent), config.file_name()) {
                (Some(run_dir), Some(name)) => run_dir.join("out").join(name),
                _ => anyhow::bail!("worker payload is not a run-directory config"),
            };
            mimo26f_engine::mimo::serve_worker::run(&config, &out).map_err(|e| anyhow::anyhow!("{e}"))
        };
        match run() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("MIMO26F_WORKER_FATAL {e}");
                std::process::exit(1)
            }
        }
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }

    /// As the competitor serves the model: usage and logprobs have the stop token, the text does not.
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
        let publisher = Box::new(Publisher { sink, first: true, cached: 0, top: req.logprobs.map_or(0, usize::from) });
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
        let total_pages = self.kv_total_pages;
        LoadSnapshot {
            ranks: (0..serve_front::RANKS)
                // As vLLM's num_requests_running / num_requests_waiting: a request the rank's
                // scheduler has not placed yet waits, it does not run. The rank's figure is of its
                // last step, so a request that ended since may still be in it.
                .map(|r| (r, (load.ranks[r].running as usize).min(load.requests[r])))
                .map(|(r, running)| RankLoad {
                    running: running as u32,
                    queued: (load.requests[r] - running) as u32,
                    reserved_tokens: load.reserved[r],
                    kv_used_pages: load.ranks[r].kv_used,
                    kv_total_pages: total_pages,
                })
                .collect(),
        }
    }

    /// Each rank's prefix-cache lookups and page size, for `/metrics`; the counters stay 0 with
    /// the prefix cache off, as vLLM's do.
    fn cache_stats(&self) -> Option<Vec<RankCacheStats>> {
        Some(self.front.load().ranks.iter().map(|rank| RankCacheStats {
            page_tokens: PAGE_TOKENS,
            prefix_queried_tokens: rank.queried_tokens,
            prefix_hit_tokens: rank.hit_tokens,
        }).collect())
    }

    /// SGLang `/flush_cache`: without the prefix cache it succeeds and clears nothing (the workers then
    /// keep no prompt pages past their requests; SGLang with `--disable-radix-cache` answers success
    /// too, as the backend contract asks). With it,
    /// `device` empties the GPU prefix cache (host copies stay), `host` the host tier, `all`
    /// both, refused with `busy: ..` while any request is in flight or cache copies do not land
    /// in time; the disk tier is not flushed here: its files are removed by deleting them.
    fn flush_cache(&self, tier: CacheTier) -> Result<(), String> {
        if !self.prefix_cache {
            return Ok(());
        }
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
                    Err(format!("flushed the host tier; ranks {without:?} {NO_HOST_TIER}"))
                }
            }
            CacheTier::Host => Err(format!("the host tier is off: {}", self.tiers.host_off_reason.as_deref().unwrap_or("host tier size is 0"))),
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

    /// The cache tiers' counters, per rank.
    fn metrics(&self) -> BackendMetrics {
        use inferground_backend::{MetricKind, MetricSample};
        let mut samples = Vec::new();
        for (rank, c) in self.front.tier_counters().iter().enumerate() {
            for (name, help, value) in [
                ("mimo26f_prefix_host_hit_tokens_total", "Prompt tokens hit on the host tier and loaded back", c.host_hit_tokens),
                ("mimo26f_prefix_host_backup_tokens_total", "Tokens backed up to the host tier", c.host_backup_tokens),
                ("mimo26f_prefix_disk_prefetched_tokens_total", "Tokens prefetched from the disk tier into the host tier", c.disk_prefetched_tokens),
                ("mimo26f_prefix_disk_prefetch_unfulfilled_tokens_total", "Tokens found on the disk tier that a prefetch could not load", c.disk_prefetch_unfulfilled_tokens),
                ("mimo26f_prefix_disk_backup_pages_total", "Pages written to the disk tier", c.disk_backup_pages),
                (
                    "mimo26f_prefix_host_load_slot_full_total",
                    "Admissions that found every load-back slot busy (a host hit there was a device miss)",
                    c.host_load_slot_full,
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

/// The build's defaults with the merged scheduler table applied: the settings the profile shows
/// may be overridden, each within the range the workers take; an option of [`NOT_SETTINGS`] is
/// refused with what the serving worker does instead, and any other key as unknown. `launch` and
/// `validate_config` both read the table here, so `serve --print-config` refuses what a start does.
pub fn defaults_with(sched: &inferground_backend::ConfigTable) -> anyhow::Result<Defaults> {
    let mut d = defaults().clone();
    let mut speculative = true;
    let u32_of = |k: &str, v: &Value| {
        v.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| anyhow::anyhow!("{k} must be an unsigned integer"))
    };
    let bool_of = |k: &str, v: &Value| v.as_bool().ok_or_else(|| anyhow::anyhow!("{k} must be a boolean"));
    for (k, v) in sched {
        if let Some(why) = not_a_setting(k) {
            anyhow::bail!("[scheduler] {k} is not a setting of mimo26f's serving worker: {why}");
        }
        match k.as_str() {
            "active_per_rank" => {
                let max = mimo26f_engine::mimo::device::s5::MAX_ROWS;
                d.active_per_rank = u32_of(k, v)
                    .ok()
                    .filter(|&n| (1..=max).contains(&(n as usize)))
                    .ok_or_else(|| anyhow::anyhow!("active_per_rank must be an integer in 1..={max}"))?;
            }
            "resident_tokens" => d.resident_tokens = check_resident_tokens(u32_of(k, v)?)?,
            "prefix_cache" => d.prefix_cache = bool_of(k, v)?,
            "mtp" => d.mtp = bool_of(k, v)?,
            "swa_keys" => {
                let keys = mimo26f_engine::mimo::layer0::check_swa_keys(u32_of(k, v)? as usize).map_err(anyhow::Error::msg)?;
                d.swa_keys = keys as u32;
            }
            "host_swa_ratio" => {
                let max = host_tier::MAX_GA_PAGES_PER_SWA_UNIT;
                d.host_swa_ratio = u32_of(k, v)
                    .ok()
                    .filter(|n| (1..=max).contains(n))
                    .ok_or_else(|| anyhow::anyhow!("host_swa_ratio must be an integer in 1..={max}"))?;
            }
            "prefill_decode_interval" => {
                let max = mimo26f_engine::mimo::serve_worker::MAX_PREFILL_INTERVAL;
                d.prefill_decode_interval = u32_of(k, v)
                    .ok()
                    .filter(|&n| n as usize <= max)
                    .ok_or_else(|| anyhow::anyhow!("prefill_decode_interval must be an integer in 0..={max}"))?;
            }
            "schedule_policy" => {
                let policy = v.as_str().and_then(QueuePolicy::of);
                d.schedule_policy = policy.ok_or_else(|| anyhow::anyhow!("schedule_policy must be one of {}", QueuePolicy::NAMES.join(", ")))?;
            }
            "prefill_delayer_max_delay_passes" => {
                let max = mimo26f_engine::mimo::device::delayer::MAX_DELAY_PASSES;
                d.prefill_delayer_max_delay_passes = u32_of(k, v)
                    .ok()
                    .filter(|&n| n as usize <= max)
                    .ok_or_else(|| anyhow::anyhow!("prefill_delayer_max_delay_passes must be an integer in 0..={max}"))?;
            }
            "prefill_delayer_low_watermark" => {
                let w = v.as_f64().filter(|w| (0.0..=1.0).contains(w));
                let w = w.ok_or_else(|| anyhow::anyhow!("prefill_delayer_low_watermark must be a number in 0..=1"))?;
                d.prefill_delayer_low_watermark_permille = (w * 1000.0).round() as u32;
            }
            KIT_LAYOUT_KEY => {
                if !v.is_string() {
                    anyhow::bail!("{KIT_LAYOUT_KEY} must be a path or empty");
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
            other => anyhow::bail!("unknown mimo26f scheduler option {other}"),
        }
    }
    if !speculative {
        // One token per step with the same greedy decoding: no MTP drafts.
        d.mtp = false;
    }
    Ok(d)
}

/// The rank workers' plan for the settings `d` (the rest is [`SERVE_PLAN`]'s).
fn rank_plan(d: &Defaults, test_hooks: bool) -> RankPlan {
    RankPlan {
        max_running: d.active_per_rank as usize,
        prefix_cache: d.prefix_cache,
        test_hooks,
        mtp: d.mtp,
        swa_keys: d.swa_keys as usize,
        prefill_interval: d.prefill_decode_interval as usize,
        policy: d.schedule_policy,
        delay_passes: d.prefill_delayer_max_delay_passes as usize,
        delay_watermark_permille: d.prefill_delayer_low_watermark_permille as usize,
        pool_pages: pool_pages(d.resident_tokens),
        ..SERVE_PLAN
    }
}

/// The largest `[scheduler] resident_tokens`: four contexts. A rank's full-attention pool (9 layers, 4 KV
/// heads, 192 + 128 bf16 values a head: 23,040 bytes a token) is then 96.6 GB; whether a card holds it
/// beside the weights and the 78.3 GB sliding-window pool is for the workers' allocation to tell at start.
pub const MAX_RESIDENT_TOKENS: u32 = 4 << 20;

/// `[scheduler] resident_tokens`, each rank's full-attention KV pool in tokens: whole 128-token pages, from
/// the context of one request (so any request the front end admits fits a rank) up to
/// [`MAX_RESIDENT_TOKENS`]. The pool holds the running requests' pages and, with the prefix cache on, the
/// cached prefixes' pages; a larger pool keeps more prefixes. Its size changes no computed value (the
/// attention kernels' split count is the same from 148 pages up).
pub fn check_resident_tokens(n: u32) -> anyhow::Result<u32> {
    let min = mimo26f_engine::mimo::launch::MAX_POSITIONS as u32;
    if n < min || n > MAX_RESIDENT_TOKENS || !n.is_multiple_of(PAGE_TOKENS) {
        anyhow::bail!("resident_tokens must be a multiple of {PAGE_TOKENS} in {min}..={MAX_RESIDENT_TOKENS}");
    }
    Ok(n)
}

/// The rank workers' full-attention pool pages for `resident_tokens`: its pages and the reserved page 0.
fn pool_pages(resident_tokens: u32) -> usize {
    (resident_tokens / PAGE_TOKENS) as usize + 1
}

/// Where this run's artifacts live (see the crate documentation).
enum Artifacts {
    /// The kit layout `mimo26f.kit_layout` names.
    Kit(KitLayout),
    /// The installed build next to the binary.
    Installed(Installed),
}

impl Artifacts {
    fn device(&self) -> bool {
        match self {
            Artifacts::Kit(layout) => layout.device,
            Artifacts::Installed(_) => true,
        }
    }
}

/// With `[scheduler] mtp`, the device kit the ranks load must hold the MTP kernels (the installed build's kernel
/// group mtp, or a kit layout's kit), checked before any worker starts: the error names the missing library.
fn mtp_kernels(layout: &KitLayout, mtp: bool) -> anyhow::Result<()> {
    if !mtp || !layout.device {
        return Ok(());
    }
    let dir = layout.kit.as_deref().ok_or_else(|| anyhow::anyhow!("[scheduler] mtp: the device layout names no kit"))?;
    let kit = Kit::open(dir).map_err(|e| anyhow::anyhow!("[scheduler] mtp: {e}"))?;
    mtp_libraries(&kit, dir).map_err(|e| anyhow::anyhow!("[scheduler] mtp: {e}"))
}

/// The artifacts of this launch, every file they name present.
fn artifacts_for(spec: &LaunchSpec) -> anyhow::Result<Artifacts> {
    if let Some(p) = spec.sched.get(KIT_LAYOUT_KEY).and_then(Value::as_str).filter(|p| !p.is_empty()) {
        return Ok(Artifacts::Kit(KitLayout::load(Path::new(p)).map_err(anyhow::Error::msg)?));
    }
    let exe = std::env::current_exe()?;
    let dir = exe.parent().ok_or_else(|| anyhow::anyhow!("the executable has no directory"))?;
    Ok(Artifacts::Installed(Installed::find(&dir.join(KERNELS_DIR)).map_err(anyhow::Error::msg)?))
}

/// The capabilities in MTP mode: the context less the 4 reserved positions, the draft depth.
pub fn mtp_capabilities(mut caps: Capabilities) -> Capabilities {
    caps.max_model_len = caps.max_model_len.saturating_sub(MTP_RESERVED_TOKENS);
    caps.max_new_tokens_cap = caps.max_model_len.saturating_sub(1);
    caps.spec_decode = Some(inferground_backend::SpecDecode { kind: "mtp".into(), depth: MTP_DEPTH });
    caps
}

impl Backend {
    /// Capabilities of a launched backend with the build's defaults, MTP aside: `launch` applies
    /// [`mtp_capabilities`] when `[scheduler] mtp` is on, as it is by default.
    pub fn default_capabilities(max_model_len: u32) -> Capabilities {
        let d = defaults();
        Capabilities {
            max_model_len,
            max_new_tokens_cap: max_model_len.saturating_sub(1),
            dp_ranks: RANKS,
            max_running_per_rank: d.active_per_rank,
            max_top_logprobs: serve_front::MAX_TOP_LOGPROBS,
            vision: false,
            // Without MTP; `launch` adds it ([`mtp_capabilities`]).
            spec_decode: None,
            kv_page_tokens: PAGE_TOKENS,
        }
    }
}

impl Prepare for Backend {
    fn artifact_key(weights: &WeightsInfo, hw: HwId) -> ArtifactKey {
        ArtifactKey::new(MODEL, hw, weights, LAYOUT_VERSION)
    }

    /// No W artifact: every kernel is installed with the kernel groups (the DeepGEMM cache included, read only),
    /// and the ranks compute the RoPE tables at their start.
    fn plan(_weights: &WeightsInfo) -> anyhow::Result<Vec<ArtifactSpec>> {
        Ok(Vec::new())
    }

    fn build(spec: &ArtifactSpec, _weights: &WeightsInfo, _out_dir: &Path, _gpus: &GpuSet) -> anyhow::Result<ArtifactRecord> {
        anyhow::bail!("mimo26f prepares no artifact named {} (this build plans none)", spec.name)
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
        eprintln!("inferground: mimo26f open-file limit {soft} -> {target}");
    } else {
        eprintln!(
            "inferground: mimo26f open-file limit stays {soft} (raising it to {target} failed: {}); \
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
        // 64 GiB a rank: 919 sliding-window units (with the draft heads' pages, MTP being on by default) and
        // their 14,704 full-attention pages.
        let t = cache_tiers_table(&sched(true), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["prefix_cache"], true);
        assert_eq!(t["host_bytes_per_rank"], 919 * 74_711_040u64);
        assert_eq!(t["host_off_reason"], Value::Null);
        assert_eq!(t["disk_dir"], Value::Null);
        assert_eq!(t["disk_off_reason"], "mimo26f has no disk tier");
        // Behind the prefix cache only.
        let t = cache_tiers_table(&sched(false), &spec(512 << 30, Some("/kv")));
        assert_eq!(t["host_bytes_per_rank"], 0);
        assert!(t["host_off_reason"].as_str().unwrap().contains("prefix_cache = false"));
        assert_eq!(t["disk_off_reason"], "the disk tier needs the host tier");
        let t = cache_tiers_table(&sched(false), &spec(0, None));
        assert_eq!(t["prefix_cache"], false);
        assert_eq!(t["host_off_reason"], "host tier size is 0");
        assert_eq!(t["disk_bytes"], Value::Null);
        // The same decision as launch: off with the default settings (no prefix cache), on with it.
        let tiers = cache_tiers(&spec(512 << 30, Some("/kv")), defaults()).unwrap();
        assert!(!tiers.host && tiers.disk.is_none() && tiers.host_ga_pages == 0);
        let on = Defaults { prefix_cache: true, ..defaults().clone() };
        let tiers = cache_tiers(&spec(512 << 30, None), &on).unwrap();
        assert_eq!((tiers.host, tiers.host_ga_pages, tiers.host_swa_units, tiers.log.len()), (true, 14_704, 919, 1));
        let plan = RankPlan { host_ga_pages: tiers.host_ga_pages as usize, host_swa_units: tiers.host_swa_units as usize, ..rank_plan(&on, false) };
        assert_eq!((plan.host_ga_pages, plan.host_swa_units, plan.prefix_cache), (14_704, 919, true));
        // The default size writes no line and no rank key.
        let off = cache_tiers(&spec(0, None), &on).unwrap();
        assert!(off.log.is_empty() && off.host_ga_pages == 0);
        assert!(cache_tiers(&spec(512 << 30, Some("kv")), &on).is_err());
        assert_eq!(<Backend as ModelBackend>::host_memory_reserve(), Some(64 << 30));
    }

    #[test]
    fn a_request_gets_the_alternatives_it_asked_for() {
        for asked in [0usize, 1, 3, 20] {
            let (sink, stream) = inferground_backend::event_channel(0);
            let mut p = Publisher { sink, first: true, cached: 0, top: asked };
            let sent = serve_front::TokenLogprob { logprob: -0.5, top: (0..20).map(|i| (i, -(i as f32))).collect() };
            serve_front::EventSink::tokens(&mut p, &[7], Some(&[sent]));
            let Some(Event::Tokens { logprobs: Some(got), .. }) = stream.recv_blocking() else { panic!("no tokens") };
            let want: Vec<(u32, f32)> = (0..asked as u32).map(|i| (i, -(i as f32))).collect();
            assert_eq!((got[0].token, got[0].logprob), (7, -0.5));
            assert_eq!(got[0].top.iter().copied().collect::<Vec<_>>(), want);
        }
    }

    #[test]
    fn a_busy_flush_uses_the_seam_s_busy_prefix() {
        assert_eq!(serve_front::BUSY_PREFIX, inferground_backend::FLUSH_BUSY_PREFIX);
    }

    #[test]
    fn build_info_names_the_selected_model_and_hardware() {
        let info = Backend::build_info();
        assert_eq!((info.model.as_str(), info.hw.as_str(), info.cuda_arch.as_str()), ("mimo26f", "b200x8", "100"));
        assert_eq!(info.kernel_stamp.len(), 16);
    }

    #[test]
    fn scheduler_overrides_apply_and_unknown_keys_are_refused() {
        let table = |v: Value| v.as_object().unwrap().clone();
        let d = defaults_with(&table(serde_json::json!({"active_per_rank": 16, "swa_keys": 128}))).unwrap();
        assert_eq!((d.active_per_rank, d.swa_keys), (16, 128));
        assert_eq!(defaults_with(&table(serde_json::json!({}))).unwrap(), *defaults());
        // The front end picks the rank (its router_* keys); the backend has no routing option.
        assert!(defaults_with(&table(serde_json::json!({"dp_routing": "round_robin"}))).is_err());
        let e = defaults_with(&table(serde_json::json!({"chunk_row": 1}))).unwrap_err().to_string();
        assert_eq!(e, "unknown mimo26f scheduler option chunk_row");
        assert!(defaults_with(&table(serde_json::json!({KIT_LAYOUT_KEY: 3}))).is_err());
        assert!(defaults_with(&table(serde_json::json!({KIT_LAYOUT_KEY: "/k/layout.json"}))).is_ok());
        let off = defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: false}))).unwrap();
        assert_eq!(off, Defaults { mtp: false, ..defaults().clone() });
        assert_eq!(defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: true}))).unwrap(), *defaults());
        let threads = inferground_backend::GRAMMAR_MASK_THREADS_KEY;
        assert_eq!(defaults_with(&table(serde_json::json!({threads: 8}))).unwrap(), *defaults());
        assert!(defaults_with(&table(serde_json::json!({threads: "8"}))).is_err());
        assert_eq!(static_profile().sched_defaults[threads], serde_json::json!(4));
        // The profile's own defaults table round-trips to the defaults, less the front end's router keys (it
        // takes them out): no prefix affinity with the cache off, upstream's 0.3 with it on.
        let mut own = static_profile().sched_defaults;
        assert_eq!(own.remove("router_cache_threshold").and_then(|v| v.as_f64()), Some(1.0));
        assert_eq!(own.remove("router_cache_threshold_with_prefix_cache").and_then(|v| v.as_f64()), Some(0.3));
        assert_eq!(defaults_with(&own).unwrap(), *defaults());
        // The prefix cache is off by default and `--config` with
        // prefix_cache = true turns it on; the profile shows the default as `serve
        // --print-config` prints it.
        assert!(!defaults().prefix_cache);
        assert_eq!(static_profile().sched_defaults["prefix_cache"], serde_json::json!(false));
        assert!(defaults_with(&table(serde_json::json!({"prefix_cache": true}))).unwrap().prefix_cache);
        assert!(defaults_with(&table(serde_json::json!({"prefix_cache": "no"}))).is_err());
    }

    /// `serve --print-config` shows the settings the serving worker reads, at the values the rank workers
    /// get; the copied machinery's scheduling options are not shown, and setting one is refused with what
    /// the worker does instead.
    #[test]
    fn the_profile_shows_what_the_serving_worker_runs_with() {
        let shown = static_profile().sched_defaults;
        let mut keys: Vec<&str> = shown.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "active_per_rank",
                inferground_backend::GRAMMAR_MASK_THREADS_KEY,
                "host_swa_ratio",
                KIT_LAYOUT_KEY,
                "mtp",
                "prefill_decode_interval",
                "prefill_delayer_low_watermark",
                "prefill_delayer_max_delay_passes",
                "prefix_cache",
                "resident_tokens",
                "router_cache_threshold",
                "router_cache_threshold_with_prefix_cache",
                "schedule_policy",
                "swa_keys"
            ]
        );
        // The values shown are the rank workers' plan.
        let mut table = shown.clone();
        table.retain(|k, _| !k.starts_with("router_"));
        let plan = rank_plan(&defaults_with(&table).unwrap(), false);
        assert_eq!(shown["active_per_rank"], serde_json::json!(plan.max_running));
        assert_eq!(shown["prefix_cache"], serde_json::json!(plan.prefix_cache));
        assert_eq!(shown["mtp"], serde_json::json!(plan.mtp));
        assert_eq!(shown["swa_keys"], serde_json::json!(plan.swa_keys));
        assert_eq!(shown["prefill_decode_interval"], serde_json::json!(plan.prefill_interval));
        assert_eq!(shown["resident_tokens"], serde_json::json!((plan.pool_pages - 1) * PAGE_TOKENS as usize));
        assert_eq!((plan.max_running, plan.prefix_cache, plan.mtp, plan.swa_keys, plan.prefill_interval), (32, false, true, 129, 0));
        assert_eq!(plan.pool_pages, SERVE_PLAN.pool_pages);
        // The interval is a setting: 0 to 1000 steps; the plan carries it.
        let table1 = |v: Value| v.as_object().unwrap().clone();
        // The host tier's pages per unit: 1 to 256, 16 by default.
        assert_eq!(shown["host_swa_ratio"], serde_json::json!(16));
        assert_eq!(defaults_with(&table1(serde_json::json!({"host_swa_ratio": 32}))).unwrap().host_swa_ratio, 32);
        for bad in [serde_json::json!(0), serde_json::json!(257), serde_json::json!("16")] {
            assert!(defaults_with(&table1(serde_json::json!({"host_swa_ratio": bad.clone()}))).is_err(), "{bad}");
        }
        let k32 = defaults_with(&table1(serde_json::json!({"prefill_decode_interval": 32}))).unwrap();
        assert_eq!(rank_plan(&k32, false).prefill_interval, 32);
        for bad in [serde_json::json!(1001), serde_json::json!(-1), serde_json::json!("32"), serde_json::json!(true)] {
            assert!(defaults_with(&table1(serde_json::json!({"prefill_decode_interval": bad.clone()}))).is_err(), "{bad}");
        }
        // The order of the waiting prompts, by SGLang's names.
        assert_eq!((shown["schedule_policy"].as_str(), plan.policy), (Some("fcfs"), QueuePolicy::Fcfs));
        let short = defaults_with(&table1(serde_json::json!({"schedule_policy": "shortest-prefill-first"}))).unwrap();
        assert_eq!(rank_plan(&short, false).policy, QueuePolicy::ShortestPrefill);
        for bad in [serde_json::json!("lpm"), serde_json::json!(true)] {
            assert!(defaults_with(&table1(serde_json::json!({"schedule_policy": bad.clone()}))).is_err(), "{bad}");
        }
        // SGLang's prefill delayer: off by default, up to 1000 passes, a watermark kept in thousandths.
        assert_eq!((plan.delay_passes, plan.delay_watermark_permille), (0, 0));
        let delayer = serde_json::json!({"prefill_delayer_max_delay_passes": 30, "prefill_delayer_low_watermark": 0.25});
        let d30 = rank_plan(&defaults_with(&table1(delayer)).unwrap(), false);
        assert_eq!((d30.delay_passes, d30.delay_watermark_permille), (30, 250));
        for (key, bad) in [
            ("prefill_delayer_max_delay_passes", serde_json::json!(1001)),
            ("prefill_delayer_max_delay_passes", serde_json::json!(true)),
            ("prefill_delayer_low_watermark", serde_json::json!(1.01)),
            ("prefill_delayer_low_watermark", serde_json::json!("0.5")),
        ] {
            let mut t = serde_json::Map::new();
            t.insert(key.into(), bad.clone());
            assert!(defaults_with(&t).is_err(), "{key} {bad}");
        }
        // What the reasons state is what the worker runs with.
        assert_eq!(PREFILL_ROWS, 2048);
        assert_eq!(SERVE_PLAN.pool_pages, (1 << 20) / 128 + 1);
        // Each option the worker does not have: not shown, refused with its reason, whatever its value.
        for key in NOT_SETTINGS {
            assert!(!shown.contains_key(key), "{key}");
            let why = not_a_setting(key).unwrap();
            for value in [serde_json::json!(1), serde_json::json!(true), serde_json::json!("prefill_first"), Value::Null] {
                let e = defaults_with(&[(key.to_string(), value)].into_iter().collect()).unwrap_err().to_string();
                assert_eq!(e, format!("[scheduler] {key} is not a setting of mimo26f's serving worker: {why}"));
            }
        }
        assert!(not_a_setting("chunk_rows").unwrap().contains("2048 prompt rows a step"));
        assert!(not_a_setting("mtp").is_none() && not_a_setting("chunk_row").is_none());
    }

    /// `[scheduler] resident_tokens` sizes each rank's full-attention pool: whole pages from the context of one
    /// request up to four contexts; the plan gets its pages and the reserved page 0, the rest of the plan is the
    /// default's.
    #[test]
    fn resident_tokens_sizes_the_full_attention_pool() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(defaults().resident_tokens, 1 << 20);
        assert_eq!(pool_pages(defaults().resident_tokens), SERVE_PLAN.pool_pages);
        let big = defaults_with(&table(serde_json::json!({"resident_tokens": 2_519_040}))).unwrap();
        let plan = rank_plan(&big, false);
        assert_eq!(plan.pool_pages, 2_519_040 / 128 + 1);
        assert_eq!(RankPlan { pool_pages: SERVE_PLAN.pool_pages, ..plan }, rank_plan(defaults(), false));
        assert_eq!(rank_plan(&defaults_with(&table(serde_json::json!({"resident_tokens": 4 << 20}))).unwrap(), false).pool_pages, 32_769);
        for bad in [
            serde_json::json!((1 << 20) - 128),
            serde_json::json!((1 << 20) + 64),
            serde_json::json!((4 << 20) + 128),
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!("2M"),
            serde_json::json!(true),
        ] {
            assert!(defaults_with(&table(serde_json::json!({"resident_tokens": bad.clone()}))).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_sliding_window_is_129_keys_unless_set_to_128() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(defaults().swa_keys, 129);
        assert_eq!(static_profile().sched_defaults["swa_keys"], serde_json::json!(129));
        let w128 = defaults_with(&table(serde_json::json!({"swa_keys": 128}))).unwrap();
        assert_eq!(w128.swa_keys, 128);
        assert_eq!(defaults_with(&table(serde_json::json!({"swa_keys": 129}))).unwrap(), *defaults());
        for bad in [serde_json::json!(127), serde_json::json!(130), serde_json::json!("128"), serde_json::json!(-1)] {
            assert!(defaults_with(&table(serde_json::json!({"swa_keys": bad.clone()}))).is_err(), "{bad}");
        }
    }

    #[test]
    fn capabilities_follow_the_official_defaults() {
        let caps = Backend::default_capabilities(1 << 20);
        assert_eq!((caps.dp_ranks, caps.max_running_per_rank, caps.kv_page_tokens), (8, 32, 128));
        assert_eq!(caps.spec_decode, None);
    }
}

#[cfg(test)]
mod stop_token_tests;

#[cfg(test)]
mod prepare_tests {
    use super::*;

    #[test]
    fn the_interim_plan_is_empty_and_build_refuses() {
        let dir = std::env::temp_dir().join(format!("mimo26f-serve-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), br#"{"architectures":["MiMoV2ForCausalLM"]}"#).unwrap();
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
mod identity_tests {
    use super::*;
    use serde_json::json;

    fn fixture_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/profile-min")
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mimo26f-serve-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The fixture with one change to its `config.json`.
    fn fixture_with(name: &str, edit: impl FnOnce(&mut Value)) -> PathBuf {
        let dir = scratch(name);
        for f in ["config.json", "generation_config.json", "tokenizer.json"] {
            std::fs::copy(fixture_dir().join(f), dir.join(f)).unwrap();
        }
        let mut config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
        edit(&mut config);
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        dir
    }

    fn launch_spec(weights: &Path, sched: Value) -> LaunchSpec {
        let weights = WeightsInfo::open(weights).unwrap();
        let profile = Backend::profile(&weights).unwrap();
        let mut table = profile.sched_defaults.clone();
        // The binary takes the front end's router keys out.
        table.retain(|k, _| !k.starts_with("router_"));
        table.extend(sched.as_object().unwrap().clone());
        let (max_queued_requests, max_model_len) = (profile.default_max_queued_requests, profile.max_model_len);
        LaunchSpec {
            weights,
            profile,
            artifacts_dir: PathBuf::new(),
            sched: table,
            max_model_len,
            max_queued_requests,
            cache: inferground_backend::CacheSpec::default(),
            worker_exe: PathBuf::from("/opt/inferground/inferground"),
        }
    }

    #[test]
    fn the_profile_is_mimo_s_and_reads_the_checkpoint() {
        let weights = WeightsInfo::open(&fixture_dir()).unwrap();
        let p = Backend::profile(&weights).unwrap();
        assert_eq!(p.served_name, "mimo26f");
        assert_eq!((p.tool_parser.as_deref(), p.reasoning_parser.as_deref()), (Some("mimo"), Some("mimo")));
        // config.json's 151645 and generation_config.json's list, merged and sorted.
        assert_eq!(p.eos_token_ids, vec![151_643, 151_645, 151_672]);
        assert_eq!(p.max_model_len, 1 << 20);
        assert_eq!((p.default_sampling.temperature, p.default_sampling.top_p), (Some(1.0), Some(0.95)));
    }

    #[test]
    fn another_architecture_or_geometry_is_refused() {
        let other = fixture_with("arch", |c| c["architectures"] = json!(["GlmMoeDsaForCausalLM"]));
        let err = Backend::profile(&WeightsInfo::open(&other).unwrap()).unwrap_err().to_string();
        assert!(err.contains("architecture is GlmMoeDsaForCausalLM") && err.contains(profile::ARCHITECTURE), "{err}");
        let other = fixture_with("geometry", |c| c["num_key_value_heads"] = 8.into());
        let err = Backend::profile(&WeightsInfo::open(&other).unwrap()).unwrap_err().to_string();
        assert!(err.contains("num_attention_heads/num_key_value_heads = [64, 8] (this build: [64, 4])"), "{err}");
    }

    /// What the ranks do with a table `validate_config` accepts, up to the device: the launcher's
    /// configuration files, each rank's reading of its file and the scheduler made from it.
    fn ranks_take(sched: &ConfigTable) -> Result<(), String> {
        use mimo26f_engine::mimo::{device::serve::ServeSched, serve_worker::RankConfig};
        let d = defaults_with(sched).map_err(|e| e.to_string())?;
        let layout = json!({"kind": mimo_launch::KIT_LAYOUT_KIND, "backend": "fake-device"});
        let front = FrontPlan { queue_capacity: d.queue_capacity, request_timeout: d.request_timeout, ready_timeout: d.ready_timeout };
        let prepared = mimo_launch::prepare(
            &KitLayout::from_value(&layout)?,
            &rank_plan(&d, false),
            &front,
            Path::new("/w"),
            Path::new("/opt/inferground/inferground"),
            &[],
            Path::new("/run/mimo26f"),
            &[],
        )?;
        for (_, bytes) in &prepared.configs {
            let c = RankConfig::parse(&serde_json::from_slice(bytes).map_err(|e| e.to_string())?)?;
            assert_eq!((c.max_running, c.swa_keys), (d.active_per_rank as usize, d.swa_keys as usize));
            assert_eq!(c.prefill_interval, d.prefill_decode_interval as usize);
            assert_eq!((c.prefix_cache, c.mtp), (d.prefix_cache, d.mtp));
            assert_eq!((c.policy, c.delay_passes), (d.schedule_policy, d.prefill_delayer_max_delay_passes as usize));
            assert_eq!(c.pool_pages, pool_pages(d.resident_tokens));
            let mut s = ServeSched::new(c.pool_pages, c.swa_pool_pages, c.max_running)
                .with_prefill_interval(c.prefill_interval)
                .with_queue_policy(c.policy)
                .with_prefill_delayer(c.delay_passes, c.delay_watermark)
                .with_swa_keys(c.swa_keys)
                .map_err(|e| e.to_string())?;
            if c.mtp {
                s = s.with_mtp().map_err(|e| e.to_string())?;
            }
            if c.prefix_cache {
                s.with_prefix_cache().map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    }

    /// Every key of the merged table set in turn, with the prefix cache and MTP on and off: what
    /// `validate_config` accepts the ranks take, and what it refuses `launch` refuses with the same words,
    /// which name the key. A key added to the profile has to be added here.
    #[test]
    fn every_key_is_validated_as_the_launch_reads_it() {
        let threads = inferground_backend::GRAMMAR_MASK_THREADS_KEY;
        let flags = || (vec![json!(true), json!(false)], vec![json!(1), json!("true"), Value::Null]);
        /// A key, the values taken and the values refused.
        type Case = (&'static str, Vec<Value>, Vec<Value>);
        let cases: Vec<Case> = [
            (
                "active_per_rank",
                (1..=32).map(|n| json!(n)).collect(),
                vec![json!(0), json!(33), json!(-1), json!(1u64 << 32), json!(1.5), json!("32"), Value::Null],
            ),
            ("swa_keys", vec![json!(128), json!(129)], vec![json!(0), json!(127), json!(130), json!(-1), json!(true), json!("129")]),
            ("prefill_decode_interval", vec![json!(0), json!(1), json!(1000)], vec![json!(1001), json!(-1), json!(0.5), json!("0")]),
            (KIT_LAYOUT_KEY, vec![json!(""), json!("/k/layout.json")], vec![json!(1), json!(false), Value::Null]),
            (threads, vec![json!(1), json!(8)], vec![json!(-1), json!("8")]),
            (
                "resident_tokens",
                vec![json!(1 << 20), json!((1 << 20) + 128), json!(MAX_RESIDENT_TOKENS)],
                vec![json!(0), json!((1 << 20) - 128), json!((1 << 20) + 1), json!(MAX_RESIDENT_TOKENS + 128), json!("1048576"), Value::Null],
            ),
            (
                "host_swa_ratio",
                vec![json!(1), json!(16), json!(64), json!(host_tier::MAX_GA_PAGES_PER_SWA_UNIT)],
                vec![json!(0), json!(host_tier::MAX_GA_PAGES_PER_SWA_UNIT + 1), json!(1.5), json!("16")],
            ),
            ("schedule_policy", QueuePolicy::NAMES.iter().map(|n| json!(n)).collect(), vec![json!("lifo"), json!(""), json!(1), Value::Null]),
            ("prefill_delayer_max_delay_passes", vec![json!(0), json!(1), json!(30), json!(1000)], vec![json!(1001), json!(-1), json!("30")]),
            ("prefill_delayer_low_watermark", vec![json!(0), json!(0.25), json!(1)], vec![json!(1.01), json!(-0.1), json!("0.5"), json!(true)]),
        ]
        .into_iter()
        .chain(["prefix_cache", "mtp", SPECULATIVE_DECODING_KEY].map(|k| (k, flags().0, flags().1)))
        .collect();
        for key in static_profile().sched_defaults.keys().filter(|k| !k.starts_with("router_")) {
            assert!(cases.iter().any(|(k, _, _)| k == key), "no case for [scheduler] {key}");
        }
        let dir = fixture_dir();
        for (prefix_cache, mtp) in [(false, true), (true, true), (false, false), (true, false)] {
            let set = |key: &str, value: &Value| {
                let mut t = json!({"prefix_cache": prefix_cache, "mtp": mtp});
                t[key] = value.clone();
                launch_spec(&dir, t)
            };
            assert_eq!(Backend::validate_config(&launch_spec(&dir, json!({"prefix_cache": prefix_cache, "mtp": mtp})).sched), Ok(()));
            for (key, good, bad) in &cases {
                for v in good {
                    let sched = set(key, v).sched;
                    assert_eq!(Backend::validate_config(&sched), Ok(()), "{key} = {v}");
                    assert_eq!(ranks_take(&sched), Ok(()), "{key} = {v}");
                }
                for v in bad {
                    let spec = set(key, v);
                    let e = Backend::validate_config(&spec.sched).expect_err(&format!("{key} = {v}"));
                    assert!(e.contains(key), "{key} = {v}: {e}");
                    assert_eq!(Backend::launch(spec).err().unwrap().to_string(), e, "{key} = {v}");
                }
            }
            for key in NOT_SETTINGS.into_iter().chain(["active_per_ranks", "swa_key", "dp_routing"]) {
                let e = Backend::validate_config(&set(key, &json!(1)).sched).unwrap_err();
                assert!(e.contains(key), "{key}: {e}");
            }
        }
        assert_eq!(
            Backend::validate_config(&launch_spec(&dir, json!({"active_per_rank": 33})).sched),
            Err("active_per_rank must be an integer in 1..=32".to_owned())
        );
    }

    #[test]
    fn launch_checks_its_configuration_before_any_worker() {
        // A bad scheduler table is reported as such.
        let e = Backend::launch(launch_spec(&fixture_dir(), json!({"chunk_row": 1}))).err().unwrap().to_string();
        assert!(e.contains("chunk_row"), "{e}");
        // None of the copied machinery's options this worker does not have, even at the value it runs with.
        let e = Backend::launch(launch_spec(&fixture_dir(), json!({"chunk_rows": 2048}))).err().unwrap().to_string();
        assert!(e.contains("[scheduler] chunk_rows is not a setting of mimo26f's serving worker: a rank prefills at most 2048"), "{e}");
        let e = Backend::launch(launch_spec(&fixture_dir(), json!({"policy": "compatible"}))).err().unwrap().to_string();
        assert!(e.contains("[scheduler] policy is not a setting of mimo26f's serving worker: every rank runs prefill first"), "{e}");
        // Without a kit layout, the installed build: the test binary has none next to it.
        let e = Backend::launch(launch_spec(&fixture_dir(), json!({"prefix_cache": true}))).err().unwrap().to_string();
        assert!(e.contains("not installed") && e.contains(KERNELS_DIR), "{e}");
        let e = Backend::launch(launch_spec(&fixture_dir(), json!({KIT_LAYOUT_KEY: "/nonexistent/layout.json"})))
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("kit layout /nonexistent/layout.json"), "{e}");
        // MTP, on by default, is served by the installed build as well: the launch goes on to look for it.
        for mtp in [true, false] {
            let e = Backend::launch(launch_spec(&fixture_dir(), json!({"mtp": mtp}))).err().unwrap().to_string();
            assert!(e.contains("not installed") && e.contains(KERNELS_DIR), "{e}");
        }
        // The speculative switch is accepted: it turns MTP off.
        let e = Backend::launch(launch_spec(&fixture_dir(), json!({SPECULATIVE_DECODING_KEY: false}))).err().unwrap().to_string();
        assert!(e.contains("not installed"), "{e}");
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

    /// The same over the model's tokenizer and the grammars of a request that has to call a tool and of one
    /// with a JSON schema, as the front end makes them (`IG_PARITY_MIMO_DIR`: the checkpoint directory).
    #[test]
    #[ignore = "needs IG_PARITY_MIMO_DIR"]
    fn per_rank_pools_give_the_masks_of_one_pool_on_the_model_tokenizer() {
        use inferground_grammar::json_tool_schema::{llguidance_schema, tool_call_array_schema, JsonTool};
        use inferground_grammar::{GrammarCompiler, GrammarSpec};
        let dir = PathBuf::from(std::env::var_os("IG_PARITY_MIMO_DIR").expect("IG_PARITY_MIMO_DIR"));
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        let json = |f: &str| serde_json::from_str::<Value>(&read(f)).unwrap();
        let vocab = json("config.json")["vocab_size"].as_u64().unwrap() as usize;
        assert_eq!(vocab, mimo26f_engine::serve_wire::VOCAB as usize);
        let eos: Vec<u32> = json("generation_config.json")["eos_token_id"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
        let compiler = GrammarCompiler::from_tokenizer_json(&read("tokenizer.json"), Some(vocab), &eos).unwrap();
        let schema = serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]});
        let file = serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}, "required": ["path"]});
        let tools = [
            JsonTool { name: "get_current_weather".into(), parameters: schema.clone() },
            JsonTool { name: "open_file".into(), parameters: file },
        ];
        let calls = |named, parallel| {
            let schema = tool_call_array_schema(&tools, named, parallel).unwrap().unwrap();
            GrammarSpec::JsonSchema(llguidance_schema(&schema).to_string())
        };
        let specs = [calls(None, true), calls(Some("open_file"), false), GrammarSpec::JsonSchema(llguidance_schema(&schema).to_string())];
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
mod mtp_tests {
    use super::*;
    use inferground_backend::{RequestId, Sampling, SpecDecode};

    /// Allows every token, accepts everything.
    struct Any;
    impl inferground_backend::GrammarMatcher for Any {
        fn fill_mask(&mut self, bitmap: &mut [u32]) {
            bitmap.iter_mut().for_each(|w| *w = u32::MAX);
        }
        fn accept(&mut self, _tokens: &[u32]) -> bool {
            true
        }
        fn valid_prefix(&mut self, draft: &[u32]) -> usize {
            draft.len()
        }
        fn rollback(&mut self, _n: usize) {}
        fn is_terminated(&self) -> bool {
            false
        }
        fn vocab_words(&self) -> usize {
            1
        }
    }

    fn request(n: usize, max_new: u32) -> GenRequest {
        GenRequest {
            rid: RequestId(1),
            input_ids: vec![11; n],
            mm: Vec::new(),
            max_new_tokens: max_new,
            min_new_tokens: 0,
            stop_token_ids: vec![2],
            sampling: Sampling::GREEDY,
            logprobs: None,
            grammar: None,
            routed_rank: None,
            cache_salt: None,
        }
    }

    const CONTEXT: u32 = 1 << 20;

    /// An MTP server admits the logit edits, grammars, logprobs and `min_new_tokens` as a server without MTP.
    #[test]
    fn mtp_mode_admits_the_logit_edits_grammars_and_logprobs() {
        let off = Backend::default_capabilities(CONTEXT);
        let on = mtp_capabilities(off.clone());
        let edits: Vec<(&str, Box<dyn Fn(&mut GenRequest)>)> = vec![
            ("presence_penalty", Box::new(|r| r.sampling.presence_penalty = 0.5)),
            ("frequency_penalty", Box::new(|r| r.sampling.frequency_penalty = -0.5)),
            ("repetition_penalty", Box::new(|r| r.sampling.repetition_penalty = 1.1)),
            ("logit_bias", Box::new(|r| r.sampling.logit_bias = vec![(3, 1.0)])),
            ("a grammar", Box::new(|r| r.grammar = Some(GrammarHandle::new(Any)))),
            ("logprobs", Box::new(|r| r.logprobs = Some(0))),
            ("min_tokens (min_new_tokens)", Box::new(|r| r.min_new_tokens = 2)),
        ];
        for (name, edit) in &edits {
            let mut r = request(10, 8);
            edit(&mut r);
            assert_eq!(admissible(&r, &off), Ok(()), "{name} without MTP");
            assert_eq!(admissible(&r, &on), Ok(()), "{name} with MTP");
        }
        // Greedy and sampled requests (min_p included) are served.
        let mut sampled = request(10, 8);
        sampled.sampling = Sampling { temperature: 0.7, top_p: 0.9, top_k: 20, min_p: 0.1, seed: Some(3), ..Sampling::GREEDY };
        for r in [request(10, 8), sampled] {
            assert_eq!(admissible(&r, &on), Ok(()));
        }
    }

    /// SGLang's context check with MTP reserves 4 positions: prompt + max_new_tokens + 4 within the context.
    #[test]
    fn mtp_mode_checks_the_context_less_its_reserve() {
        let off = Backend::default_capabilities(CONTEXT);
        let on = mtp_capabilities(off.clone());
        assert_eq!((on.max_model_len, on.max_new_tokens_cap), (CONTEXT - 4, CONTEXT - 5));
        assert_eq!(on.spec_decode, Some(SpecDecode { kind: "mtp".into(), depth: 3 }));
        assert_eq!((off.spec_decode.clone(), off.max_model_len), (None, CONTEXT));
        let n = 1000;
        let fits = CONTEXT - MTP_RESERVED_TOKENS - n as u32;
        assert_eq!(admissible(&request(n, fits), &on), Ok(()));
        assert_eq!(admissible(&request(n, fits + 1), &on), Err(Reject::TooLong { max: n as u32 - 1 }));
        assert_eq!(admissible(&request(n, fits + 4), &off), Ok(()));
    }

    /// `[scheduler] mtp` is on by default (`serve --print-config` shows it); `mtp = false` and
    /// `--disable-speculative-decoding` turn it off.
    #[test]
    fn the_mtp_switch_is_on_by_default_and_follows_speculative_decoding() {
        let table = |v: Value| v.as_object().unwrap().clone();
        assert!(defaults().mtp);
        assert_eq!(static_profile().sched_defaults["mtp"], Value::Bool(true));
        assert!(defaults_with(&table(serde_json::json!({}))).unwrap().mtp);
        assert!(!defaults_with(&table(serde_json::json!({"mtp": false}))).unwrap().mtp);
        assert!(!defaults_with(&table(serde_json::json!({SPECULATIVE_DECODING_KEY: false}))).unwrap().mtp);
        assert!(!defaults_with(&table(serde_json::json!({"mtp": true, SPECULATIVE_DECODING_KEY: false}))).unwrap().mtp);
        assert!(defaults_with(&table(serde_json::json!({"mtp": 1}))).is_err());
    }

    /// The MTP kernels are checked before any worker starts: a device kit without them is refused with the
    /// library named; with MTP off, or on the fake device, nothing is asked of the kit.
    #[test]
    fn mtp_needs_the_kernel_group_of_a_device_kit() {
        let d = std::env::temp_dir().join(format!("mimo26f-serve-mtp-kernels-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let layout = |device: bool, kit: Option<PathBuf>| {
            let mut v = serde_json::json!({"kind": mimo26f_engine::mimo::launch::KIT_LAYOUT_KIND, "backend": if device { "device" } else { "fake-device" }});
            if let Some(k) = kit {
                v["kit"] = serde_json::json!(k);
            }
            KitLayout::from_value(&v).unwrap()
        };
        // An S5 kit.json whose libraries hold no MTP kernel: parsing checks every role against its pin.
        let mut kit: Value = serde_json::from_str(include_str!("../../mimo26f-engine/src/mimo/installed_kit.json")).unwrap();
        for role in ["rope_scale_store", "speculative_tree", "speculative_sampling"] {
            assert!(kit["libraries"].as_object_mut().unwrap().remove(role).is_some(), "{role}");
        }
        fn absolute(v: &mut Value, root: &Path) {
            match v {
                Value::Object(m) => {
                    for (k, x) in m.iter_mut() {
                        match x {
                            Value::String(s) if k == "path" || k == "package" || k == "cache" || k == "flashinfer_cubins" => {
                                *s = root.join(&*s).display().to_string()
                            }
                            _ => absolute(x, root),
                        }
                    }
                }
                Value::Array(a) => a.iter_mut().for_each(|x| absolute(x, root)),
                _ => {}
            }
        }
        absolute(&mut kit, &d);
        kit["kind"] = "MIMO26F_P3_KIT".into();
        kit["deepgemm"]["cuda_home"] = d.display().to_string().into();
        std::fs::write(d.join("kit.json"), kit.to_string()).unwrap();
        let e = mtp_kernels(&layout(true, Some(d.clone())), true).unwrap_err().to_string();
        assert!(e.contains("[scheduler] mtp") && e.contains("MTP needs rope_scale_store"), "{e}");
        mtp_kernels(&layout(true, Some(d.clone())), false).unwrap();
        mtp_kernels(&layout(false, None), true).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[cfg(test)]
mod rank_cache_tests;
