//! The backend data types: requests, events, capabilities, profile, and the trait.

use std::fmt;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::grammar::GrammarHandle;
use crate::prepare::WeightsInfo;
use crate::sink::EventSink;

/// Free-form configuration table (scheduler defaults and overrides).
///
/// The model x hardware default configuration compiled into the binary, the
/// `--config` file and the documented environment variables are merged into
/// one table by the binary before `launch`; keys are backend-defined.
pub type ConfigTable = serde_json::Map<String, serde_json::Value>;

// ---------------------------------------------------------------------------
// The trait
// ---------------------------------------------------------------------------

/// One model backend. Implemented once per model serve crate and selected at
/// compile time by the `inferground` binary.
///
/// Thread rules: `submit`, `cancel`, `load`, `health` and
/// `metrics` may be called concurrently from any thread and must never block
/// on a GPU step.
pub trait ModelBackend: Send + Sync + Sized + 'static {
    /// Compile-time identity: model id, hardware id, arch, kernel stamp.
    fn build_info() -> BuildInfo;

    /// The model x hardware default configuration compiled into the binary
    /// (the lowest-precedence layer, below `--config`, environment and command
    /// line), as TOML in the `--config` schema restricted to
    /// tunables: `max-model-len`, `max-queued-requests`,
    /// `kv-host-cache-size`, `shutdown-timeout` and a `[scheduler]` table
    /// whose keys exist in the profile's `sched_defaults`. A model crate
    /// typically returns `include_str!("../defaults/<hw>.toml")` selected by
    /// its `hw-*` feature. The user's `--config` overrides it key by key.
    fn default_config() -> &'static str {
        ""
    }

    /// Host memory this model's server uses at full load with the host-memory KV
    /// tier off (the front end and every worker together, peak RSS, rounded up),
    /// for `--kv-host-cache-size auto`: the tier gets the smaller of a fixed cap
    /// and half of the host memory left after this reserve and a floor
    /// (`inferground_cache::host_size::auto_host_tier`). The tier is off unless
    /// asked for. `None` (the default): not measured; `auto` is then refused and
    /// only a size is accepted.
    fn host_memory_reserve() -> Option<u64> {
        None
    }

    /// Directories under `<exe_dir>/inferground-kernels/` that a complete
    /// install of this build has, besides the `kind = "kernel"` destinations
    /// of the model's kernels.toml (the binary checks those itself): kernel
    /// groups `launch` needs that no kernels.toml entry delivers. Relative
    /// paths without `..`. `inferground info` reports each one's presence and
    /// calls the install `incomplete` when one is missing, so a partial tree
    /// is visible before `serve`.
    fn kernel_dirs() -> Vec<String> {
        Vec::new()
    }

    /// What this binary compiled in, as `(name, value)` pairs (for example
    /// `("fp8_gemm", "true")`, `("cuda_archs", "100a")`), filled from the
    /// model crates' compile-time switches (`cfg!`, feature constants). Values
    /// are strings compared verbatim. `inferground info` reports them and checks
    /// them against the `[caps]` table of the model's
    /// `models/*/b200x8/<model>-serve/build-check.toml` (compiled into the binary):
    /// `inferground info --check` exits non-zero on a difference, and a
    /// `release`-profile `serve` refuses to start. A name listed there but not
    /// returned here counts as a difference. Default: none.
    fn build_caps() -> Vec<(String, String)> {
        Vec::new()
    }

    /// Check the merged `[scheduler]` table (built-in defaults, `--config`,
    /// switches) before anything starts, so a bad value fails at start-up
    /// and under `serve --print-config` rather than inside `launch`.
    fn validate_config(sched: &ConfigTable) -> Result<(), String> {
        let _ = sched;
        Ok(())
    }

    /// The longest sequence `launch` serves for this deployment, in tokens: `sched` is the
    /// merged table (already validated), `max_model_len` the length resolved from the command
    /// line, `--config`, the built-in default config, else the profile. The front end lowers
    /// the deployment's length to this value when it is smaller (never raises it) before
    /// `serve --print-config`, `launch` and the HTTP server use it, so `/v1/models`,
    /// `/tokenize` and `/get_model_info` report the length actually served, and says so in
    /// the start-up log. The same rules as [`derived_config`](Self::derived_config): cheap, no
    /// printing, a pure function of its inputs and the process env, and it agrees with
    /// `launch`. Default: `max_model_len` unchanged.
    fn served_max_model_len(sched: &ConfigTable, max_model_len: u32) -> u32 {
        let _ = sched;
        max_model_len
    }

    /// The longest length any deployment with this merged `[scheduler]` table can serve, in
    /// tokens: the bound for `--max-model-len`, the deployment's length when none is given, and
    /// `max_model_len_limit` in `serve --print-config` and the server info. For a model whose
    /// scheduler keys change its KV sizing (so the longest length depends on them). `sched` is
    /// the merged table before `validate_config` runs: a table the model would refuse should give
    /// `profile.max_model_len` (the start is refused right after). The same rules as
    /// [`served_max_model_len`](Self::served_max_model_len): cheap, no printing, a pure function
    /// of its inputs and the process env. Default: `profile.max_model_len`.
    fn max_model_len_limit(profile: &ModelProfile, sched: &ConfigTable) -> u32 {
        let _ = sched;
        profile.max_model_len
    }

    /// Values `launch` will derive from the deployment rather than read as set, for a
    /// `[scheduler]` key whose default means "pick at start" (for example `0` = auto): the
    /// value in effect and, by convention, `<key>_source` and `<key>_basis` next to it.
    /// `serve --print-config` and `/get_server_info` show the map as `"derived"`.
    /// `sched` is the merged table (already validated), `max_model_len` the deployment's
    /// length. Runs before anything starts: cheap, and it must not print (stdout carries the
    /// `--print-config` JSON). It must be a pure function of `(sched, max_model_len, process
    /// env)` and agree with what `launch` uses for the same inputs. Default: none.
    fn derived_config(sched: &ConfigTable, max_model_len: u32) -> ConfigTable {
        let _ = (sched, max_model_len);
        ConfigTable::new()
    }

    /// The cache tiers `launch` builds for this deployment, shown by `serve
    /// --print-config` and `/get_server_info` as `"cache_tiers"`: whether the device
    /// prefix cache, the host-memory tier and the disk tier are on, their sizes (the
    /// host tier per rank, 0 when not built; the disk directory and cap, null when not
    /// built), and by convention `<key>_source` and `<key>_basis` next to each value.
    /// `cache` is what the front end resolved (the host size, `auto` already
    /// computed, the disk directory and size). A tier the model does not build is shown
    /// off, whatever `cache` asks for. The same rules as
    /// [`derived_config`](Self::derived_config): cheap, no printing, a pure function of
    /// its inputs and the process env, and it agrees with `launch`. Default: none (the
    /// front end then shows only what it resolved).
    fn cache_tiers(sched: &ConfigTable, max_model_len: u32, cache: &CacheSpec) -> ConfigTable {
        let _ = (sched, max_model_len, cache);
        ConfigTable::new()
    }

    /// The model's image preprocessor. `None` (the default): the frontend's
    /// built-in image path, unchanged. An associated function like
    /// [`profile`](Self::profile), so it can be built before `launch` and in
    /// CPU tests; it may read only small files of the weights directory.
    /// `Some(Err)` fails startup: the frontend never falls back to the
    /// built-in path for a model that has a preprocessor.
    fn image_preprocessor(
        profile: &ModelProfile,
        weights: &WeightsInfo,
    ) -> Option<anyhow::Result<Arc<dyn ImagePreprocessor>>> {
        let _ = (profile, weights);
        None
    }

    /// Static profile: compile-time constants plus the few fields read from
    /// the weights directory (tokenizer files, chat template, EOS set,
    /// generation defaults). Must not read large files.
    fn profile(weights: &WeightsInfo) -> anyhow::Result<ModelProfile>;

    /// Spawn the workers (through `inferground worker`, see [`crate::worker`])
    /// and load. Returns once the backend accepts requests.
    ///
    /// Called on the process main thread: workers carry `PR_SET_PDEATHSIG`,
    /// which fires when the *spawning thread* exits.
    fn launch(spec: LaunchSpec) -> anyhow::Result<Self>;

    /// Worker process entry point, reached from `inferground worker`.
    fn worker_main(args: WorkerArgs) -> !;

    /// Capabilities of the launched backend.
    fn capabilities(&self) -> &Capabilities;

    /// Prompt length the frontend should use for its warmup and
    /// `/health_generate` probes. Only for backends that do not yet accept
    /// every prompt length (a backend must take any length; this hint is the interim
    /// escape hatch): return one length the backend accepts. `None` lets the
    /// frontend use its natural short probe.
    fn warmup_input_len(&self) -> Option<u32> {
        None
    }

    /// The most requests the backend holds at once, running and waiting
    /// together, over all ranks: `submit` returns `Reject::Busy` once that
    /// many are live. The frontend refuses further requests with 503 before
    /// tokenizing them and reports the value in `/get_server_info`. `None`:
    /// the backend does not say (the frontend then learns the limit from the
    /// `Busy` rejections it sees). Must not be lower than the real limit.
    fn max_in_flight_requests(&self) -> Option<u32> {
        None
    }

    /// Whether the stop token that ends a request counts as output, as SGLang
    /// and vLLM count it: the frontend then adds it to `completion_tokens` and,
    /// for a request with logprobs, adds its entry. The text never shows it.
    /// Only for an end with [`Finish::Stop`] on a token; stop strings and
    /// length ends are not affected. The backend still leaves the token out of
    /// `Event::Tokens` and `Usage`, and for a request with logprobs records its
    /// entry with [`EventSink::set_stop_logprob`] before `Event::End`. Constant
    /// for a launched backend.
    fn counts_stop_token(&self) -> bool {
        false
    }

    /// Non-blocking, thread-safe. Returns a handle at once, or a rejection.
    ///
    /// On success the backend owns `sink` and must eventually push exactly one
    /// [`Event::End`] into it (also after `cancel`, worker failure or
    /// shutdown).
    fn submit(&self, req: GenRequest, sink: EventSink) -> Result<ReqHandle, Reject>;

    /// Deferred cancellation. Takes effect at the next scheduling point at the
    /// latest and is acknowledged by `Event::End { finish: Finish::Abort }`
    /// (or by whatever `End` was already in flight). Idempotent; unknown or
    /// finished handles are ignored.
    fn cancel(&self, h: ReqHandle);

    /// Per-rank load, for frontend DP routing.
    fn load(&self) -> LoadSnapshot;

    /// Uncached prompt tokens each DP rank still has to prefill, one entry
    /// per rank; `None` (the default) when the backend does not track it.
    /// The frontend calls this once per routed request while the router's
    /// `router_prefill_backlog` is on, so it must be cheap and must not wait
    /// on a forward step.
    fn prefill_backlog(&self) -> Option<Vec<PrefillBacklog>> {
        None
    }

    /// Prefix-cache counters and page size of each DP rank, one entry per
    /// rank; `None` (the default) when the backend does not report them, and
    /// `/metrics` then leaves those lines out. Read once per scrape.
    fn cache_stats(&self) -> Option<Vec<RankCacheStats>> {
        None
    }

    /// Group health. Unspecified once `shutdown` has been called (a backend
    /// may report `Failed` while stopping); the frontend stops reading it as
    /// a failure from then on.
    fn health(&self) -> Health;

    /// Backend metrics (speculative acceptance, step time, cache counters).
    fn metrics(&self) -> BackendMetrics;

    /// Stop accepting work, let in-flight requests finish for at most
    /// `drain`, abort the rest, then stop the workers. Blocks until done.
    fn shutdown(&self, drain: Duration);

    /// Drop the cached prefixes of `tier` (`/flush_cache`). SGLang semantics:
    /// only an idle backend flushes. With requests running or queued anywhere
    /// nothing changes and the result is an `Err` that starts with
    /// [`FLUSH_BUSY_PREFIX`] (`"busy: .."`); the front end asks again until the
    /// request's `timeout` (default 0 s) has passed. Any other `Err` is final
    /// (400). A backend whose prefix cache is off, or that has none, returns
    /// `Ok(())`: nothing is cached, so the flush succeeds and clears 0 tokens
    /// (SGLang with `--disable-radix-cache` answers success too). Backends
    /// without a cache keep the default.
    fn flush_cache(&self, tier: CacheTier) -> Result<(), String> {
        let _ = tier;
        Ok(())
    }
}

/// Cache tier addressed by `/flush_cache`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheTier {
    /// GPU pages only.
    Device,
    /// Host memory tier only.
    Host,
    /// Disk tier only.
    Storage,
    /// Every tier.
    All,
}

/// Start of a `Finish::Error` for a request the backend took and its worker then refused (a field
/// out of range): the request's fault, so the frontend answers 400 instead of 500.
pub const REFUSED_PREFIX: &str = "invalid request: ";

/// Start of the error [`ModelBackend::flush_cache`] returns while requests are
/// in flight (SGLang refuses to flush a scheduler that is not idle).
pub const FLUSH_BUSY_PREFIX: &str = "busy";

/// Reserved scheduler key set to `false` by `--disable-speculative-decoding`
/// (reference-free comparison runs); read it with
/// [`LaunchSpec::speculative_enabled`].
pub const SPECULATIVE_DECODING_KEY: &str = "speculative_decoding";

/// Reserved scheduler key: the thread count of a step's grammar mask fill
/// (`inferground_grammar::fill_rows_par` / `fill_draft_rows_par`). The binary
/// always sets it: `inferground_grammar::DEFAULT_MASK_THREADS` unless the
/// model's `default_config()` or the user's `[scheduler]` says otherwise.
/// Read it with [`LaunchSpec::grammar_mask_threads`]; a backend that refuses
/// unknown scheduler keys must accept this one.
pub const GRAMMAR_MASK_THREADS_KEY: &str = "grammar_mask_threads";

/// Reserved scheduler keys the binary sets in [`LaunchSpec::sched`] (after
/// validation, so `validate_config` never sees them): where the host-memory
/// tier size in [`CacheSpec::host_bytes`] came from (`auto`, `user`,
/// `default` or `off(default)`), the host's free memory it was based on and the
/// model's [`ModelBackend::host_memory_reserve`]. Read them with
/// [`LaunchSpec::host_tier_origin`].
pub const HOST_TIER_SOURCE_KEY: &str = "kv_host_cache_source";
/// See [`HOST_TIER_SOURCE_KEY`].
pub const HOST_TIER_AVAILABLE_KEY: &str = "kv_host_cache_available";
/// See [`HOST_TIER_SOURCE_KEY`].
pub const HOST_TIER_RESERVE_KEY: &str = "kv_host_cache_reserve";

/// Where the host-memory tier size came from ([`LaunchSpec::host_tier_origin`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTierOrigin {
    /// `auto`, `user`, `default` or `off(default)`.
    pub source: String,
    /// The host's free memory the automatic size was based on, when read.
    pub available: Option<u64>,
    /// The model's host-memory reserve, when it declares one.
    pub reserve: Option<u64>,
}

/// [`LaunchSpec::grammar_mask_threads`] when the table has no valid value
/// (a spec the binary did not build). Equal to
/// `inferground_grammar::DEFAULT_MASK_THREADS`; a test in `inferground` pins it.
pub const DEFAULT_GRAMMAR_MASK_THREADS: usize = 8;

/// Compile-time identity of the selected backend, printed by `inferground info`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuildInfo {
    /// Model id, equal to the `model-*` feature suffix.
    pub model: String,
    /// Hardware id, equal to the `hw-*` feature suffix.
    pub hw: String,
    /// CUDA arch list the device code was built for (empty for CPU backends).
    pub cuda_arch: String,
    /// Stamp of the code (K-class) artifacts linked or shipped next to the
    /// binary (checked against `<exe_dir>/inferground-kernels/` at startup).
    pub kernel_stamp: String,
    /// Pinned external components: (name, version or commit).
    pub deps: Vec<(String, String)>,
}

// ---------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------

/// Everything `launch` needs. Built by the binary after config merging and
/// after `prepare` verified the artifacts.
#[derive(Debug, Clone)]
pub struct LaunchSpec {
    /// Official weights directory (read-only).
    pub weights: WeightsInfo,
    /// The profile returned by [`ModelBackend::profile`].
    pub profile: ModelProfile,
    /// Verified W/R artifact directory (`prepare`).
    pub artifacts_dir: PathBuf,
    /// Merged scheduler configuration (defaults overlaid by user overrides).
    pub sched: ConfigTable,
    /// Effective `--max-model-len` (never above the profile value).
    pub max_model_len: u32,
    /// Effective `--max-queued-requests`.
    pub max_queued_requests: u32,
    /// Cross-request cache tiers.
    pub cache: CacheSpec,
    /// Executable used to re-exec workers (normally `/proc/self/exe`).
    pub worker_exe: PathBuf,
}

impl LaunchSpec {
    /// False when the user turned speculative decoding off
    /// (`--disable-speculative-decoding`); backends then decode one token
    /// per step with the same sampling.
    pub fn speculative_enabled(&self) -> bool {
        self.sched.get(SPECULATIVE_DECODING_KEY).and_then(|v| v.as_bool()).unwrap_or(true)
    }

    /// Where [`CacheSpec::host_bytes`] came from. A spec the binary did not
    /// build (tests) reads as `user` with nothing known.
    pub fn host_tier_origin(&self) -> HostTierOrigin {
        HostTierOrigin {
            source: self.sched.get(HOST_TIER_SOURCE_KEY).and_then(|v| v.as_str()).unwrap_or("user").to_string(),
            available: self.sched.get(HOST_TIER_AVAILABLE_KEY).and_then(|v| v.as_u64()),
            reserve: self.sched.get(HOST_TIER_RESERVE_KEY).and_then(|v| v.as_u64()),
        }
    }

    /// Threads for a step's grammar mask fill (only the count; how they are
    /// run is the mask code's business). At least 1.
    pub fn grammar_mask_threads(&self) -> usize {
        grammar_mask_threads_of(&self.sched)
    }
}

/// [`LaunchSpec::grammar_mask_threads`] of a merged scheduler table.
pub fn grammar_mask_threads_of(sched: &ConfigTable) -> usize {
    sched
        .get(GRAMMAR_MASK_THREADS_KEY)
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .map_or(DEFAULT_GRAMMAR_MASK_THREADS, |n| n as usize)
}

/// Cache tier sizes requested by the user; 0 bytes disables a tier.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheSpec {
    /// Host memory tier size in bytes.
    pub host_bytes: u64,
    /// Disk tier directory; `None` disables the disk tier.
    pub disk_dir: Option<PathBuf>,
    /// Disk tier size in bytes.
    pub disk_bytes: u64,
}

/// Arguments of the internal `inferground worker` subcommand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerArgs {
    /// Rank of this worker (one worker per GPU).
    pub rank: u16,
    /// Number of workers.
    pub world: u16,
    /// Backend-defined IPC address (socket path, shm name, ...).
    pub ipc: String,
    /// Backend-defined opaque payload (typically a JSON document or a path to
    /// one) carrying the launch parameters the worker needs.
    pub payload: String,
}

// ---------------------------------------------------------------------------
// Profile and capabilities
// ---------------------------------------------------------------------------

/// Static model profile (compile time plus the weights directory).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelProfile {
    /// Default `--served-model-name`, e.g. `glm-5.3`.
    pub served_name: String,
    /// Tokenizer and chat template files, read from the weights directory.
    pub tokenizer: TokenizerFiles,
    /// EOS set: union of `generation_config.json` and `config.json`.
    pub eos_token_ids: Vec<u32>,
    /// Default sampling parameters from `generation_config.json`.
    pub default_sampling: SamplingDefaults,
    /// Tool-call parser family (SGLang naming, e.g. `glm47`, `deepseekv4`).
    pub tool_parser: Option<String>,
    /// Reasoning parser family (SGLang naming, e.g. `glm45`, `deepseek-r1`).
    pub reasoning_parser: Option<String>,
    /// Vision preprocessing; `None` for text-only models.
    pub vision: Option<VisionSpec>,
    /// Upper bound of the context length (prompt + output).
    pub max_model_len: u32,
    /// Model x hardware default scheduler configuration (the official config).
    pub sched_defaults: ConfigTable,
    /// Default `--max-queued-requests`.
    pub default_max_queued_requests: u32,
    /// Non-zero when the model has a host-memory KV tier; the size is not
    /// taken from here (the tier is off unless `--kv-host-cache-size` or the
    /// model's built-in default config asks for a size or `auto`).
    pub default_kv_host_cache_bytes: u64,
}

/// HF tokenizer files located in the weights directory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TokenizerFiles {
    /// `tokenizer.json`.
    pub tokenizer_json: PathBuf,
    /// `tokenizer_config.json`, if present.
    pub tokenizer_config: Option<PathBuf>,
    /// Chat template: `chat_template.jinja` if present, otherwise the
    /// `chat_template` field of `tokenizer_config.json` is used.
    pub chat_template: Option<PathBuf>,
}

/// Default sampling parameters (each `None` falls back to the API default).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplingDefaults {
    /// Default temperature.
    pub temperature: Option<f32>,
    /// Default top-p.
    pub top_p: Option<f32>,
    /// Default top-k.
    pub top_k: Option<i32>,
    /// Default min-p.
    pub min_p: Option<f32>,
    /// Default repetition penalty.
    pub repetition_penalty: Option<f32>,
}

/// Vision preprocessing specification (frontend side).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionSpec {
    /// Preprocessor family name (e.g. the HF image processor class).
    pub processor: String,
    /// Image placeholder token id inserted into `input_ids`.
    pub image_token_id: u32,
    /// Free-form processor parameters (patch size, mean/std, max pixels).
    pub params: serde_json::Value,
}

/// Capabilities of a launched backend.
///
/// Hard requirement: any prompt length in `1..max_model_len` and any
/// `max_new_tokens` in `1..=max_new_tokens_cap` must be accepted; a backend
/// may not restrict requests to a fixed set of lengths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Capabilities {
    /// Maximum prompt + output length.
    pub max_model_len: u32,
    /// Maximum `max_new_tokens`.
    pub max_new_tokens_cap: u32,
    /// Number of data-parallel attention ranks.
    pub dp_ranks: u16,
    /// Maximum running requests per rank.
    pub max_running_per_rank: u32,
    /// Maximum `top_logprobs` (0 = logprobs unsupported).
    pub max_top_logprobs: u8,
    /// Image input supported.
    pub vision: bool,
    /// Speculative decoding in use, if any.
    pub spec_decode: Option<SpecDecode>,
    /// KV page size in tokens (the cache aligns to it).
    pub kv_page_tokens: u32,
}

/// Speculative decoding description.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecDecode {
    /// Draft kind, e.g. `mtp`, `lookup`, `dspark`.
    pub kind: String,
    /// Draft depth (tokens proposed per step).
    pub depth: u8,
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

/// Frontend-assigned request id; unique for the lifetime of the process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RequestId(pub u64);

impl fmt::Display for RequestId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Handle returned by `submit`; valid until the request's `End` event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReqHandle {
    /// The request id the handle belongs to.
    pub rid: RequestId,
    /// Backend-private slot or sequence number.
    pub token: u64,
}

/// One generation request. Already templated and tokenized by the frontend.
#[derive(Debug)]
pub struct GenRequest {
    /// Request id (frontend-unique).
    pub rid: RequestId,
    /// Prompt token ids (`1..max_model_len` tokens).
    pub input_ids: Vec<u32>,
    /// Multimodal inputs (images), empty for text.
    pub mm: Vec<MmInput>,
    /// Maximum new tokens (`>= 1`).
    pub max_new_tokens: u32,
    /// Stop tokens are masked until this many tokens were generated.
    pub min_new_tokens: u32,
    /// Stop token ids, already including the profile EOS set unless the
    /// client asked for `ignore_eos`.
    pub stop_token_ids: Vec<u32>,
    /// Sampling parameters (applied on device).
    pub sampling: Sampling,
    /// `None`: no logprobs; `Some(k)`: chosen token plus top-k
    /// (`k <= capabilities.max_top_logprobs`).
    pub logprobs: Option<u8>,
    /// Structured-output matcher, applied as a device-side token mask.
    pub grammar: Option<GrammarHandle>,
    /// DP rank chosen by the frontend router; `None` lets the backend choose.
    pub routed_rank: Option<u16>,
    /// Cache namespace (vLLM `cache_salt`): requests only share cached
    /// prefixes with requests carrying the same salt. Prefix matching itself
    /// is done by the backend scheduler at admission, not by the frontend; the
    /// hit length is reported back through `Event::Tokens::cached_tokens`.
    pub cache_salt: Option<String>,
}

/// One multimodal input (a pixel tensor plus its placeholder token range).
///
/// `dtype`, `shape` and `token_range` mean the same on every path. On the
/// built-in image path the frontend stops at the resized, unpadded,
/// unnormalized RGB uint8 HWC bytes (`shape = [h, w, 3]`) and padding to the
/// patch grid, normalization and patching run on the device. A model with an
/// [`ImagePreprocessor`] defines the layout of its inputs itself.
#[derive(Debug, Clone)]
pub struct MmInput {
    /// Tensor shape, outermost first.
    pub shape: Vec<u32>,
    /// Element type of `data`.
    pub dtype: MmDtype,
    /// Raw little-endian tensor bytes.
    pub data: Arc<Vec<u8>>,
    /// Placeholder token range in `input_ids` this input fills (the whole
    /// expanded span, start and end markers included).
    pub token_range: Range<u32>,
    /// `(width, height)` of the decoded source image. On the built-in path,
    /// with the profile's vision parameters, it determines the layout
    /// (`inferground-image` `geometry::compute_image_layout`) the span was
    /// expanded with; an [`ImagePreprocessor`] defines its own use of it.
    pub orig_size: [u32; 2],
    /// Identifies this input (hex), for prefix-cache keys: the expanded span
    /// is the same pad ids for every image of one size. The built-in path
    /// hashes `data` (sha256); an [`ImagePreprocessor`] must cover both
    /// `shape` and `data`, so two inputs with the same bytes and a different
    /// shape never collide.
    pub hash: String,
}

/// Element type of a multimodal tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmDtype {
    /// Unsigned 8-bit (raw pixels).
    U8,
    /// IEEE half precision.
    F16,
    /// bfloat16.
    Bf16,
    /// IEEE single precision.
    F32,
}

/// One image of a request: the bytes of its data URL after base64 decoding,
/// not decoded as an image.
#[derive(Debug, Clone)]
pub struct ImageBytes {
    /// Encoded bytes (PNG, JPEG, WebP, ...).
    pub bytes: Vec<u8>,
    /// Media type the data URL names (`image/png`, ...). A hint only: the
    /// format is to be detected from the bytes.
    pub media_type: Option<String>,
}

/// Why an [`ImagePreprocessor`] refused a request. The frontend answers every
/// variant with 400 and sends the message to the client, so a message must
/// not carry internal paths, file names or raw bytes; the frontend truncates
/// it to [`MM_REJECT_MESSAGE_MAX`] bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MmReject {
    /// An image cannot be used: undecodable,
    /// unsupported format, too many pixels, aspect ratio out of range.
    BadImage {
        /// The image, 0-based in request order (messages say `image {index + 1}`).
        index: usize,
        /// Why, for the client.
        message: String,
    },
    /// More inputs of one modality than one prompt may carry.
    TooMany {
        /// The modality (`"image"`).
        modality: String,
        /// Inputs of it one prompt may carry.
        max: u32,
    },
    /// The placeholders of the prompt do not match the images (count or
    /// structure).
    Mismatch(String),
}

/// Longest [`MmReject`] message the frontend sends to a client, in bytes.
pub const MM_REJECT_MESSAGE_MAX: usize = 512;

impl fmt::Display for MmReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MmReject::BadImage { index, message } => write!(f, "image {}: {message}", index + 1),
            MmReject::TooMany { modality, max } => {
                write!(f, "At most {max} {modality}(s) may be provided in one prompt.")
            }
            MmReject::Mismatch(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for MmReject {}

/// A model's own image path: decode, resize and expand the image
/// placeholders. Built once at startup by [`ModelBackend::image_preprocessor`];
/// [`expand`](Self::expand) is blocking CPU work that the frontend runs off
/// the async runtime, after rendering and tokenization and before the length
/// check, routing and `submit`.
pub trait ImagePreprocessor: Send + Sync + 'static {
    /// `input_ids` is the rendered and tokenized prompt; image `i` belongs to
    /// the `i`-th `profile.vision.image_token_id` in it. Called whenever the
    /// prompt has a placeholder or the request has an image, so a placeholder
    /// without an image is refused here ([`MmReject::Mismatch`]). Returns the
    /// expanded prompt and one [`MmInput`] per image, in prompt order (token
    /// ranges ascending and disjoint).
    fn expand(&self, input_ids: Vec<u32>, images: Vec<ImageBytes>) -> Result<(Vec<u32>, Vec<MmInput>), MmReject>;
}

/// Sampling parameters. All of them are applied on the device: full logits
/// never come back to the host, so the step loop has no host round trip
/// (graph capture and decode overlap depend on that).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    /// 0 = greedy.
    pub temperature: f32,
    /// Nucleus mass; 1.0 = disabled.
    pub top_p: f32,
    /// Top-k; `<= 0` = disabled.
    pub top_k: i32,
    /// Min-p; 0.0 = disabled.
    pub min_p: f32,
    /// OpenAI presence penalty; 0.0 = disabled.
    pub presence_penalty: f32,
    /// OpenAI frequency penalty; 0.0 = disabled.
    pub frequency_penalty: f32,
    /// Multiplicative repetition penalty; 1.0 = disabled.
    pub repetition_penalty: f32,
    /// Additive logit bias per token id.
    pub logit_bias: Vec<(u32, f32)>,
    /// With a seed the random stream is a function of (seed, position);
    /// without one the backend draws its own.
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self::GREEDY
    }
}

impl Sampling {
    /// Plain greedy decoding (argmax, nothing else applied).
    pub const GREEDY: Sampling = Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: -1,
        min_p: 0.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        logit_bias: Vec::new(),
        seed: None,
    };

    /// True when the request may take the existing argmax path unchanged
    /// (the greedy path must not get slower for device sampling). Top-p/top-k/min-p
    /// do not change the argmax, so only logit-changing items disqualify it.
    pub fn is_plain_greedy(&self) -> bool {
        self.temperature <= 0.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.repetition_penalty == 1.0
            && self.logit_bias.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

/// Per-token log probabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    /// The chosen token.
    pub token: u32,
    /// Its log probability (after sampling transforms, like SGLang).
    pub logprob: f32,
    /// Top alternatives, most likely first.
    pub top: Vec<(u32, f32)>,
}

/// Backend-to-frontend event, delivered in order through an [`EventSink`].
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// One step may yield several tokens for one request (speculative
    /// decoding); events arrive in order. Stop tokens are never included.
    Tokens {
        /// New token ids.
        ids: SmallVec<[u32; 8]>,
        /// Logprobs, one per id, when requested.
        logprobs: Option<Vec<TokenLogprob>>,
        /// Prompt tokens served from cache; set on the first event only.
        cached_tokens: Option<u32>,
    },
    /// Terminal event; exactly one per accepted request.
    End {
        /// Why generation stopped.
        finish: Finish,
        /// Token accounting.
        usage: Usage,
    },
}

/// Why a request ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finish {
    /// `max_new_tokens` reached (or the context is full).
    Length,
    /// A stop token was sampled (its text is not returned to the client).
    Stop(u32),
    /// Cancelled by the frontend.
    Abort,
    /// Backend or group failure.
    Error(String),
}

/// Token accounting of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens.
    pub prompt_tokens: u32,
    /// Generated tokens (excluding the stop token; the frontend adds it when
    /// [`ModelBackend::counts_stop_token`] says so).
    pub completion_tokens: u32,
    /// Prompt tokens served from the cache.
    pub cached_tokens: u32,
    /// Verify steps run for this request (0 without speculative decoding).
    pub spec_verify_steps: u32,
    /// Draft tokens accepted for this request.
    pub spec_accepted_tokens: u32,
}

/// Admission rejection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reject {
    /// Queue full or backend failed; HTTP 503, retryable.
    Busy,
    /// Malformed request; HTTP 400.
    Invalid(String),
    /// Prompt too long; HTTP 400.
    TooLong {
        /// Maximum accepted prompt length.
        max: u32,
    },
}

impl fmt::Display for Reject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Reject::Busy => write!(f, "server busy"),
            Reject::Invalid(m) => write!(f, "invalid request: {m}"),
            Reject::TooLong { max } => write!(f, "prompt too long (max {max} tokens)"),
        }
    }
}

impl std::error::Error for Reject {}

// ---------------------------------------------------------------------------
// Load, health, metrics
// ---------------------------------------------------------------------------

/// Per-rank load snapshot used by the frontend router.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadSnapshot {
    /// One entry per DP rank.
    pub ranks: Vec<RankLoad>,
}

impl LoadSnapshot {
    /// Total queued requests over all ranks.
    pub fn queued(&self) -> u64 {
        self.ranks.iter().map(|r| r.queued as u64).sum()
    }

    /// Total running requests over all ranks.
    pub fn running(&self) -> u64 {
        self.ranks.iter().map(|r| r.running as u64).sum()
    }
}

/// Load of one DP rank.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankLoad {
    /// Running requests.
    pub running: u32,
    /// Queued (admitted, not yet running) requests.
    pub queued: u32,
    /// Tokens reserved by admitted requests (prompt + max new tokens).
    pub reserved_tokens: u64,
    /// KV pages in use.
    pub kv_used_pages: u64,
    /// KV pages in total.
    pub kv_total_pages: u64,
}

/// Prefill still owed by one DP rank ([`ModelBackend::prefill_backlog`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillBacklog {
    /// Uncached prompt tokens not yet computed: the rest of admitted requests
    /// whose prefill has not finished, plus the uncached part of queued
    /// requests (the whole prompt for one not yet looked up in the prefix
    /// cache).
    pub tokens: u64,
    /// Raised each time this rank's `tokens` is refreshed (for example once
    /// per forward step). The router counts requests it sent to the rank on
    /// top of `tokens` until the epoch moves.
    pub epoch: u64,
}

/// Prefix-cache figures of one DP rank ([`ModelBackend::cache_stats`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankCacheStats {
    /// Tokens per KV page.
    pub page_tokens: u32,
    /// Prompt tokens looked up in the prefix cache since start (monotonic).
    pub prefix_queried_tokens: u64,
    /// Of those, tokens found in the cache (monotonic).
    pub prefix_hit_tokens: u64,
}

/// Group health.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    /// Loading or warming up.
    Starting,
    /// Accepting requests.
    Ready,
    /// Failed; every later `submit` returns `Reject::Busy`.
    Failed(String),
}

/// Backend metrics, rendered by the frontend as Prometheus samples with the
/// `inferground:` prefix.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BackendMetrics {
    /// Samples.
    pub samples: Vec<MetricSample>,
}

/// One metric sample.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricSample {
    /// Metric name without prefix, e.g. `spec_accept_rate`.
    pub name: &'static str,
    /// Help text.
    pub help: &'static str,
    /// Counter or gauge.
    pub kind: MetricKind,
    /// Labels, e.g. `[("rank", "3")]`.
    pub labels: Vec<(&'static str, String)>,
    /// Value.
    pub value: f64,
}

/// Prometheus metric type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    /// Monotonic counter.
    Counter,
    /// Gauge.
    Gauge,
}
