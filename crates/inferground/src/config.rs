//! `serve` options and their precedence:
//! command line > documented `INFERGROUND_*` environment variables (clap `env`)
//! > `--config FILE.toml` > the model x hardware defaults compiled in.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Args;
use inferground_backend::{ConfigTable, ModelProfile};
use inferground_cache::host_size::{self, HostMemory};
use inferground_server::frontend::{MetricsCompat, FORCED_TOOL_BLOCK_EOS_KEY};
use inferground_server::frontend::router_keys::{self, RouterConfig};

/// Options shared by `serve` and `prepare`.
#[derive(Debug, Clone, Args, Default)]
pub struct CommonArgs {
    /// Official weights directory (HF layout).
    #[arg(long, env = "INFERGROUND_MODEL_PATH")]
    pub model_path: Option<PathBuf>,
    /// Root of runtime artifacts and the disk KV tier [default: ~/.cache/inferground].
    #[arg(long, env = "INFERGROUND_CACHE_DIR")]
    pub cache_dir: Option<PathBuf>,
    /// TOML file overriding any option and the overridable scheduler settings.
    #[arg(long = "config", env = "INFERGROUND_CONFIG")]
    pub config: Option<PathBuf>,
    /// Maximum wait for another process preparing the same artifacts [default: 2h].
    #[arg(long, env = "INFERGROUND_PREPARE_WAIT", value_parser = parse_duration)]
    pub prepare_wait: Option<Duration>,
    /// Artifact verification at start: `quick` (sizes, and hashes of files
    /// up to 64 MiB) or `full` (re-hash everything).
    #[arg(long, default_value = "quick", value_parser = ["quick", "full"])]
    pub verify_artifacts: String,
}

/// `serve` options (deployment only; never selects the model).
#[derive(Debug, Clone, Args, Default)]
pub struct ServeArgs {
    #[command(flatten)]
    pub common: CommonArgs,
    /// Bind address [default: 127.0.0.1]; use 0.0.0.0 to serve other hosts.
    #[arg(long, env = "INFERGROUND_HOST")]
    pub host: Option<String>,
    /// Port [default: 30000].
    #[arg(long, env = "INFERGROUND_PORT")]
    pub port: Option<u16>,
    /// Model name reported by the API [default: from the model profile].
    #[arg(long, env = "INFERGROUND_SERVED_MODEL_NAME")]
    pub served_model_name: Option<String>,
    /// Require `Authorization: Bearer <key>` (or `x-api-key`).
    #[arg(long, env = "INFERGROUND_API_KEY")]
    pub api_key: Option<String>,
    /// Maximum prompt + output length, at most the model's limit [default: model x hardware].
    #[arg(long, env = "INFERGROUND_MAX_MODEL_LEN")]
    pub max_model_len: Option<u32>,
    /// Queue limit; requests beyond it get HTTP 503 [default: model x hardware].
    #[arg(long, env = "INFERGROUND_MAX_QUEUED_REQUESTS")]
    pub max_queued_requests: Option<u32>,
    /// Host memory KV tier size for the whole server, e.g. 512G, or `auto`:
    /// the smaller of 512G and half of the host memory left after the model's
    /// own use [default: 0, off; `serve --print-config` shows the value].
    #[arg(long, env = "INFERGROUND_KV_HOST_CACHE_SIZE", value_parser = parse_host_size)]
    pub kv_host_cache_size: Option<HostSize>,
    /// Disk KV tier directory, an absolute path (the tier is off unless a
    /// directory and a size are given).
    #[arg(long, env = "INFERGROUND_KV_DISK_CACHE_DIR")]
    pub kv_disk_cache_dir: Option<PathBuf>,
    /// Disk KV tier size, e.g. 1T.
    #[arg(long, env = "INFERGROUND_KV_DISK_CACHE_SIZE", value_parser = parse_size)]
    pub kv_disk_cache_size: Option<u64>,
    /// Expose Prometheus metrics on /metrics [default: true].
    #[arg(long, env = "INFERGROUND_ENABLE_METRICS")]
    pub enable_metrics: Option<bool>,
    /// Other servers' metric names /metrics also exposes, comma-separated:
    /// `vllm`, `sglang`, or `none` [default: vllm].
    #[arg(long, env = "INFERGROUND_METRICS_COMPAT")]
    pub metrics_compat: Option<String>,
    /// Memory for the chat prompt tokenize cache, e.g. 1G; 0 turns it off
    /// [default: 0].
    #[arg(long, env = "INFERGROUND_TOKENIZE_CACHE_SIZE", value_parser = parse_size)]
    pub tokenize_cache_size: Option<u64>,
    /// Log one line per request [default: false].
    #[arg(long, env = "INFERGROUND_LOG_REQUESTS")]
    pub log_requests: Option<bool>,
    /// Drain time for in-flight requests on SIGTERM [default: 30s].
    #[arg(long, env = "INFERGROUND_SHUTDOWN_TIMEOUT", value_parser = parse_duration)]
    pub shutdown_timeout: Option<Duration>,
    /// Do not build missing runtime artifacts; report them and exit.
    #[arg(long)]
    pub no_auto_prepare: bool,
    /// Report healthy without the warmup generation (SGLang --skip-server-warmup).
    #[arg(long)]
    pub skip_server_warmup: bool,
    /// Decode one token per step (no MTP / lookup / draft model), e.g. for
    /// comparisons against a reference without speculative decoding.
    #[arg(long, env = "INFERGROUND_DISABLE_SPECULATIVE_DECODING")]
    pub disable_speculative_decoding: bool,
    /// Print the fully resolved configuration (CLI, environment, --config,
    /// built-in model x hardware defaults) as JSON and exit without serving.
    #[arg(long)]
    pub print_config: bool,
}

/// Fully resolved serve configuration.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub cache_dir: PathBuf,
    pub prepare_wait: Duration,
    pub host: String,
    pub port: u16,
    pub served_model_name: String,
    pub api_key: Option<String>,
    pub max_model_len: u32,
    /// The longest length this configuration's scheduler table allows
    /// (`ModelBackend::max_model_len_limit`): the bound `max_model_len` was checked against.
    pub max_model_len_limit: u32,
    pub max_queued_requests: u32,
    /// The host-memory KV tier size for the whole server (0: off); how it was
    /// chosen is in `host_tier`.
    pub kv_host_cache_bytes: u64,
    pub host_tier: HostTier,
    pub kv_disk_cache_dir: Option<PathBuf>,
    pub kv_disk_cache_bytes: u64,
    pub enable_metrics: bool,
    /// Other servers' metric names `/metrics` also exposes.
    pub metrics_compat: MetricsCompat,
    /// Bytes of the chat prompt tokenize cache (0: off).
    pub tokenize_cache_bytes: u64,
    pub log_requests: bool,
    pub shutdown_timeout: Duration,
    pub auto_prepare: bool,
    pub warmup: bool,
    /// The scheduler table the backend gets (front-end keys removed).
    pub sched: ConfigTable,
    /// `[scheduler] forced_tool_block_eos_in_reasoning` (front end only).
    pub forced_tool_block_eos_in_reasoning: bool,
    /// `[scheduler] router_*` (front end only).
    pub router: RouterConfig,
    /// Where `router.cache_threshold` came from.
    pub router_cache_threshold_source: router_keys::CacheThresholdSource,
    /// The profile's prefix-cache threshold default, if it declares one.
    pub router_cache_threshold_with_prefix_cache: Option<f32>,
}

impl Resolved {
    /// The whole `[scheduler]` table as configured, front-end keys included
    /// (`--print-config`, `/get_server_info`).
    pub fn scheduler_shown(&self) -> ConfigTable {
        let mut out = self.sched.clone();
        out.insert(FORCED_TOOL_BLOCK_EOS_KEY.into(), self.forced_tool_block_eos_in_reasoning.into());
        router_keys::show_router_config(&self.router, &mut out);
        out
    }

    /// The effective prefix-affinity threshold and its source
    /// (`--print-config`, `/get_server_info`).
    pub fn router_shown(&self) -> serde_json::Value {
        let shown = self.scheduler_shown();
        serde_json::json!({
            "cache_threshold": shown[router_keys::ROUTER_CACHE_THRESHOLD_KEY],
            "cache_threshold_source": self.router_cache_threshold_source.as_str(),
            "cache_threshold_with_prefix_cache": self
                .router_cache_threshold_with_prefix_cache
                .map(|x| format!("{x}").parse::<f64>().unwrap_or(x as f64)),
        })
    }
}

/// Parsed `--config` file.
#[derive(Debug, Default)]
pub struct FileConfig {
    table: toml::Table,
    scheduler: toml::Table,
    /// `[scheduler]` keys a user's file set (not the built-in default config).
    user_scheduler: std::collections::BTreeSet<String>,
    /// Top-level options a user's file set (not the built-in default config).
    user_options: std::collections::BTreeSet<String>,
}

const FILE_KEYS: &[&str] = &[
    "model-path",
    "cache-dir",
    "prepare-wait",
    "host",
    "port",
    "served-model-name",
    "api-key",
    "max-model-len",
    "max-queued-requests",
    "kv-host-cache-size",
    "kv-disk-cache-dir",
    "kv-disk-cache-size",
    "enable-metrics",
    "metrics-compat",
    "tokenize-cache-size",
    "log-requests",
    "shutdown-timeout",
];

/// Keys a compiled-in model x hardware default may set: tunables only, no
/// deployment choices (paths, addresses, keys).
const BUILTIN_KEYS: &[&str] = &["max-model-len", "max-queued-requests", "kv-host-cache-size", "shutdown-timeout"];

impl FileConfig {
    /// Load and validate a config file (unknown keys are errors).
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let Some(path) = path else { return Ok(Self::default()) };
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&text, &path.display().to_string(), FILE_KEYS, true)
    }

    /// Parse the compiled-in model x hardware default configuration.
    pub fn builtin(text: &str) -> Result<Self> {
        Self::parse(text, "built-in default config", BUILTIN_KEYS, false)
    }

    fn parse(text: &str, origin: &str, allowed: &[&str], user: bool) -> Result<Self> {
        let mut table: toml::Table = text.parse().with_context(|| format!("parse {origin}"))?;
        let scheduler = match table.remove("scheduler") {
            None => toml::Table::new(),
            Some(toml::Value::Table(t)) => t,
            Some(_) => bail!("{origin}: [scheduler] must be a table"),
        };
        let mut norm = toml::Table::new();
        for (k, v) in table {
            let key = k.replace('_', "-");
            if !allowed.contains(&key.as_str()) {
                bail!("{origin}: unknown option `{k}` (valid: {}, [scheduler])", allowed.join(", "));
            }
            norm.insert(key, v);
        }
        let user_scheduler = if user { scheduler.keys().cloned().collect() } else { Default::default() };
        let user_options = if user { norm.keys().cloned().collect() } else { Default::default() };
        Ok(Self { table: norm, scheduler, user_scheduler, user_options })
    }

    /// `self` (the user's file) overriding `base` (the built-in default)
    /// key by key, for both the options and `[scheduler]`.
    pub fn over(self, base: FileConfig) -> FileConfig {
        let mut table = base.table;
        table.extend(self.table);
        let mut scheduler = base.scheduler;
        scheduler.extend(self.scheduler);
        let mut user_scheduler = base.user_scheduler;
        user_scheduler.extend(self.user_scheduler);
        let mut user_options = base.user_options;
        user_options.extend(self.user_options);
        FileConfig { table, scheduler, user_scheduler, user_options }
    }

    /// A user's file set this `[scheduler]` key.
    pub fn user_sets(&self, key: &str) -> bool {
        self.user_scheduler.contains(key)
    }

    fn str(&self, k: &str) -> Result<Option<String>> {
        match self.table.get(k) {
            None => Ok(None),
            Some(toml::Value::String(s)) => Ok(Some(s.clone())),
            Some(v) => bail!("config `{k}`: expected a string, got {v}"),
        }
    }

    fn int(&self, k: &str) -> Result<Option<i64>> {
        match self.table.get(k) {
            None => Ok(None),
            Some(toml::Value::Integer(i)) => Ok(Some(*i)),
            Some(v) => bail!("config `{k}`: expected an integer, got {v}"),
        }
    }

    fn str_list(&self, k: &str) -> Result<Option<Vec<String>>> {
        match self.table.get(k) {
            None => Ok(None),
            Some(toml::Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    toml::Value::String(s) => Ok(s.clone()),
                    v => bail!("config `{k}`: expected strings, got {v}"),
                })
                .collect::<Result<Vec<_>>>()
                .map(Some),
            Some(v) => bail!("config `{k}`: expected an array of strings, got {v}"),
        }
    }

    fn bool(&self, k: &str) -> Result<Option<bool>> {
        match self.table.get(k) {
            None => Ok(None),
            Some(toml::Value::Boolean(b)) => Ok(Some(*b)),
            Some(v) => bail!("config `{k}`: expected a boolean, got {v}"),
        }
    }

    fn size(&self, k: &str) -> Result<Option<u64>> {
        match self.table.get(k) {
            None => Ok(None),
            Some(toml::Value::Integer(i)) if *i >= 0 => Ok(Some(*i as u64)),
            Some(toml::Value::String(s)) => parse_size(s).map(Some).map_err(anyhow::Error::msg),
            Some(v) => bail!("config `{k}`: expected a size such as \"512G\", got {v}"),
        }
    }

    fn host_size(&self, k: &str) -> Result<Option<HostSize>> {
        match self.table.get(k) {
            Some(toml::Value::String(s)) => parse_host_size(s).map(Some).map_err(anyhow::Error::msg),
            _ => Ok(self.size(k)?.map(HostSize::Bytes)),
        }
    }

    fn duration(&self, k: &str) -> Result<Option<Duration>> {
        match self.table.get(k) {
            None => Ok(None),
            Some(toml::Value::Integer(i)) if *i >= 0 => Ok(Some(Duration::from_secs(*i as u64))),
            Some(toml::Value::String(s)) => parse_duration(s).map(Some).map_err(anyhow::Error::msg),
            Some(v) => bail!("config `{k}`: expected a duration such as \"30s\", got {v}"),
        }
    }

    /// Model path from the file (needed before the profile is known).
    pub fn model_path(&self) -> Result<Option<PathBuf>> {
        Ok(self.str("model-path")?.map(PathBuf::from))
    }

    /// Cache dir from the file.
    pub fn cache_dir(&self) -> Result<Option<PathBuf>> {
        Ok(self.str("cache-dir")?.map(PathBuf::from))
    }

    /// Prepare wait from the file.
    pub fn prepare_wait(&self) -> Result<Option<Duration>> {
        self.duration("prepare-wait")
    }

    /// Overlay `[scheduler]` on the compiled-in defaults. Only keys present in
    /// the defaults may be overridden, with a value of the same JSON type. A key
    /// whose default is `null` (an optional setting, off by default) takes any
    /// value here: its type is the backend's to check in `validate_config`.
    pub fn scheduler(&self, defaults: &ConfigTable) -> Result<ConfigTable> {
        let mut out = defaults.clone();
        for (k, v) in &self.scheduler {
            let Some(old) = defaults.get(k) else {
                let mut keys: Vec<&String> = defaults.keys().collect();
                keys.sort();
                bail!("[scheduler] `{k}` is not an overridable setting of this build (valid: {keys:?})");
            };
            let new = serde_json::to_value(v)?;
            let same_type = old.is_null()
                || std::mem::discriminant(old) == std::mem::discriminant(&new)
                || (old.is_number() && new.is_number());
            if !same_type {
                bail!("[scheduler] `{k}`: expected a value like {old}, got {new}");
            }
            out.insert(k.clone(), new);
        }
        Ok(out)
    }
}

/// A `--kv-host-cache-size` value: a size (0 turns the tier off) or `auto`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostSize {
    Bytes(u64),
    /// The smaller of the cap and half the host memory left after the
    /// model's reserve (`inferground_cache::host_size::auto_host_tier`).
    Auto,
}

/// `auto`, or a size as [`parse_size`] reads it.
pub fn parse_host_size(s: &str) -> Result<HostSize, String> {
    if s.trim().eq_ignore_ascii_case("auto") {
        return Ok(HostSize::Auto);
    }
    parse_size(s).map(HostSize::Bytes)
}

/// Where the host-memory KV tier size in effect came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostTierSource {
    /// `auto` (from the user or the model's default config): computed from the
    /// host's free memory and the model's reserve.
    Auto,
    /// A size from `--kv-host-cache-size` (command line, environment or the
    /// user's `--config`); 0 turns the tier off.
    User,
    /// A size from the model's built-in default config.
    Default,
    /// Nothing asked for a host tier: off, the default.
    OffByDefault,
}

impl HostTierSource {
    /// As `serve --print-config` shows it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::User => "user",
            Self::Default => "default",
            Self::OffByDefault => "off(default)",
        }
    }
}

/// The host-memory KV tier size in effect and how it was chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTier {
    /// Bytes for the whole server; 0 when off.
    pub bytes: u64,
    pub source: HostTierSource,
    /// Host memory the automatic size started from (auto only).
    pub available: Option<u64>,
    /// The model's reserve the automatic size subtracted (auto only).
    pub reserve: Option<u64>,
    pub off_reason: Option<String>,
}

impl HostTier {
    fn fixed(bytes: u64, source: HostTierSource, off_reason: &str) -> Self {
        let off_reason = (bytes == 0).then(|| off_reason.to_string());
        Self { bytes, source, available: None, reserve: None, off_reason }
    }
}

/// The host-memory KV tier size: off unless asked for. The user's
/// `--kv-host-cache-size` wins, else the model's built-in default config; a
/// size is taken as given (0 turns the tier off), `auto` is computed from the
/// host's free memory (`read_memory`) and the model's host-memory `reserve`.
/// `auto` without a reserve is an error. A model whose profile has no host
/// tier (`default_kv_host_cache_bytes` 0) stays off unless the user asks
/// for one.
pub fn host_tier(
    user: Option<HostSize>,
    builtin: Option<HostSize>,
    profile_default: u64,
    reserve: Option<u64>,
    read_memory: &dyn Fn() -> std::io::Result<HostMemory>,
) -> Result<HostTier> {
    use HostTierSource::*;
    let asked = match (user, builtin) {
        (Some(v), _) => Some((v, User)),
        (None, Some(_)) if profile_default == 0 => None,
        (None, Some(v)) => Some((v, Default)),
        (None, None) => None,
    };
    let Some((size, from)) = asked else {
        let why = if profile_default == 0 {
            "this model has no host-memory KV tier"
        } else {
            "off by default; --kv-host-cache-size <size>|auto turns it on"
        };
        return Ok(HostTier::fixed(0, OffByDefault, why));
    };
    let reserve = match size {
        HostSize::Bytes(0) if from == User => return Ok(HostTier::fixed(0, User, "--kv-host-cache-size is 0")),
        HostSize::Bytes(0) => {
            return Ok(HostTier::fixed(0, OffByDefault, "the built-in default config sets kv-host-cache-size to 0"))
        }
        HostSize::Bytes(bytes) => return Ok(HostTier::fixed(bytes, from, "")),
        HostSize::Auto => match reserve {
            Some(r) => r,
            None => bail!("--kv-host-cache-size auto needs the model's host-memory reserve, which this model does not declare; give a size"),
        },
    };
    Ok(match read_memory() {
        Ok(mem) => {
            // One rank and no page rounding: the backend splits the total over
            // its ranks and rounds each share down to whole pages.
            let plan = host_size::auto_host_tier(&mem, reserve, 0, 1);
            HostTier { bytes: plan.total, source: Auto, available: Some(plan.available), reserve: Some(reserve), off_reason: plan.off_reason }
        }
        Err(e) => HostTier { bytes: 0, source: Auto, available: None, reserve: Some(reserve), off_reason: Some(format!("cannot read the host's free memory: {e}")) },
    })
}

/// Resolve the serve configuration once the profile is known (a model
/// without a host-memory reserve and with the profile's length limit: see
/// [`resolve_with`]). The binary calls `resolve_with`; the tests use this form.
#[cfg(test)]
pub fn resolve(args: &ServeArgs, file: &FileConfig, profile: &ModelProfile) -> Result<Resolved> {
    resolve_with(args, file, profile, &|_| profile.max_model_len, None, &host_size::read_host_memory)
}

/// [`resolve`] with the model's length limit for a merged scheduler table
/// (`ModelBackend::max_model_len_limit`), its host-memory reserve
/// (`ModelBackend::host_memory_reserve`) and the reader of the host's free
/// memory, for the automatic host tier size.
pub fn resolve_with(
    args: &ServeArgs,
    file: &FileConfig,
    profile: &ModelProfile,
    limit_of: &dyn Fn(&ConfigTable) -> u32,
    host_reserve: Option<u64>,
    read_memory: &dyn Fn() -> std::io::Result<HostMemory>,
) -> Result<Resolved> {
    let c = &args.common;
    let disk_dir = args.kv_disk_cache_dir.clone().or(file.str("kv-disk-cache-dir")?.map(PathBuf::from));
    let disk_bytes = args.kv_disk_cache_size.or(file.size("kv-disk-cache-size")?).unwrap_or(0);
    if disk_dir.is_some() != (disk_bytes > 0) {
        bail!("the disk KV tier needs both --kv-disk-cache-dir and a non-zero --kv-disk-cache-size");
    }
    // Every rank opens the directory from its own working directory: a relative
    // path is refused rather than resolved against one of them.
    if let Some(dir) = disk_dir.as_ref().filter(|d| !d.is_absolute()) {
        bail!("--kv-disk-cache-dir must be an absolute path, got {}", dir.display());
    }
    let user_host = match args.kv_host_cache_size {
        Some(v) => Some(v),
        None if file.user_options.contains("kv-host-cache-size") => file.host_size("kv-host-cache-size")?,
        None => None,
    };
    let builtin_host = if user_host.is_none() { file.host_size("kv-host-cache-size")? } else { None };
    let host_tier = host_tier(user_host, builtin_host, profile.default_kv_host_cache_bytes, host_reserve, read_memory)?;
    // A profile declaration, not a setting: out before the user's file is
    // overlaid (so a file cannot set it) and before the backend sees it.
    let mut defaults = profile.sched_defaults.clone();
    let threshold_with_prefix_cache = defaults
        .remove(router_keys::ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY)
        .map(|v| router_keys::derived_cache_threshold(&v))
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let mut sched = file.scheduler(&with_reserved_keys(&defaults))?;
    let threads = &sched[inferground_backend::GRAMMAR_MASK_THREADS_KEY];
    if !threads.as_u64().is_some_and(|n| n >= 1) {
        bail!("[scheduler] `{}` must be a positive integer, got {threads}", inferground_backend::GRAMMAR_MASK_THREADS_KEY);
    }
    if args.disable_speculative_decoding {
        sched.insert(inferground_backend::SPECULATIVE_DECODING_KEY.into(), false.into());
    }
    // A front-end setting: taken out, so backends never see it.
    let forced_tool_block_eos_in_reasoning =
        sched.remove(FORCED_TOOL_BLOCK_EOS_KEY).and_then(|v| v.as_bool()).unwrap_or(false);
    let mut router = router_keys::take_router_config(&mut sched).map_err(anyhow::Error::msg)?;
    // Prefix affinity follows the prefix cache when the profile says so; an
    // explicit user value wins.
    use router_keys::CacheThresholdSource as Src;
    let prefix_cache = sched.get(router_keys::PREFIX_CACHE_KEY).and_then(|v| v.as_bool()) == Some(true)
        || sched.get(router_keys::PREFIX_CACHE_MB_KEY).and_then(|v| v.as_u64()).is_some_and(|mb| mb > 0);
    let router_cache_threshold_source = match threshold_with_prefix_cache {
        _ if file.user_sets(router_keys::ROUTER_CACHE_THRESHOLD_KEY) => Src::User,
        Some(x) if prefix_cache => {
            router.cache_threshold = x;
            Src::Derived
        }
        _ => Src::Default,
    };
    // The bound and the default length follow the table the backend gets.
    let max_model_len_limit = limit_of(&sched);
    let max_model_len = match args.max_model_len.or(file.int("max-model-len")?.map(|v| v as u32)) {
        Some(v) if v > max_model_len_limit => {
            bail!("--max-model-len {v} exceeds what this model supports ({max_model_len_limit})")
        }
        Some(0) => bail!("--max-model-len must be positive"),
        Some(v) => v,
        None => max_model_len_limit,
    };
    Ok(Resolved {
        cache_dir: c
            .cache_dir
            .clone()
            .or(file.cache_dir()?)
            .unwrap_or_else(inferground_backend::prepare::CacheDir::default_root),
        prepare_wait: c.prepare_wait.or(file.prepare_wait()?).unwrap_or(Duration::from_secs(7200)),
        host: args.host.clone().or(file.str("host")?).unwrap_or_else(|| "127.0.0.1".into()),
        port: match args.port {
            Some(p) => p,
            None => file.int("port")?.map(|p| u16::try_from(p).context("port out of range")).transpose()?.unwrap_or(30000),
        },
        served_model_name: args
            .served_model_name
            .clone()
            .or(file.str("served-model-name")?)
            .unwrap_or_else(|| profile.served_name.clone()),
        api_key: args.api_key.clone().or(file.str("api-key")?).filter(|k| !k.is_empty()),
        max_model_len,
        max_model_len_limit,
        max_queued_requests: args
            .max_queued_requests
            .or(file.int("max-queued-requests")?.map(|v| v as u32))
            .unwrap_or(profile.default_max_queued_requests),
        kv_host_cache_bytes: host_tier.bytes,
        host_tier,
        kv_disk_cache_dir: disk_dir,
        kv_disk_cache_bytes: disk_bytes,
        enable_metrics: args.enable_metrics.or(file.bool("enable-metrics")?).unwrap_or(true),
        metrics_compat: match &args.metrics_compat {
            Some(list) => MetricsCompat::parse(list.split(',')),
            None => match file.str_list("metrics-compat")? {
                Some(list) => MetricsCompat::parse(list.iter().map(String::as_str)),
                None => Ok(MetricsCompat::default()),
            },
        }
        .map_err(|e| anyhow::anyhow!("metrics-compat: {e}"))?,
        tokenize_cache_bytes: args.tokenize_cache_size.or(file.size("tokenize-cache-size")?).unwrap_or(0),
        log_requests: args.log_requests.or(file.bool("log-requests")?).unwrap_or(false),
        shutdown_timeout: args
            .shutdown_timeout
            .or(file.duration("shutdown-timeout")?)
            .unwrap_or(Duration::from_secs(30)),
        auto_prepare: !args.no_auto_prepare,
        warmup: !args.skip_server_warmup,
        sched,
        forced_tool_block_eos_in_reasoning,
        router,
        router_cache_threshold_source,
        router_cache_threshold_with_prefix_cache: threshold_with_prefix_cache,
    })
}

/// The profile's scheduler defaults plus the reserved keys every build
/// accepts: `grammar_mask_threads`, and the front end's
/// `forced_tool_block_eos_in_reasoning` (default false) and `router_*` keys
/// (default `RouterConfig::default()`). A value the model declares itself
/// stays: e.g. a backend without a cross-request prefix cache sets
/// `router_cache_threshold = 1.0` (no prefix affinity, least in-flight rank).
fn with_reserved_keys(defaults: &ConfigTable) -> ConfigTable {
    let mut reserved = ConfigTable::new();
    reserved.insert(inferground_backend::GRAMMAR_MASK_THREADS_KEY.into(), (inferground_grammar::DEFAULT_MASK_THREADS as u64).into());
    reserved.insert(FORCED_TOOL_BLOCK_EOS_KEY.into(), false.into());
    router_keys::show_router_config(&RouterConfig::default(), &mut reserved);
    let mut out = defaults.clone();
    for (k, v) in reserved {
        out.entry(k).or_insert(v);
    }
    out
}

/// Parse a byte size: `0`, `4096`, `512M`, `512G`, `1T`, `1.5TiB` (binary units).
pub fn parse_size(s: &str) -> Result<u64, String> {
    let t = s.trim();
    let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let n: f64 = num.parse().map_err(|_| format!("invalid size `{s}`"))?;
    let mult: u64 = match unit.trim().to_ascii_uppercase().trim_end_matches('B').trim_end_matches('I') {
        "" => 1,
        "K" => 1 << 10,
        "M" => 1 << 20,
        "G" => 1 << 30,
        "T" => 1 << 40,
        _ => return Err(format!("invalid size unit in `{s}` (use K, M, G or T)")),
    };
    Ok((n * mult as f64) as u64)
}

/// Parse a duration: `30`, `30s`, `5m`, `2h`, `500ms`.
pub fn parse_duration(s: &str) -> Result<Duration, String> {
    let t = s.trim();
    let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
    let (num, unit) = t.split_at(split);
    let n: f64 = num.parse().map_err(|_| format!("invalid duration `{s}`"))?;
    let secs = match unit.trim() {
        "" | "s" => n,
        "ms" => n / 1000.0,
        "m" => n * 60.0,
        "h" => n * 3600.0,
        _ => return Err(format!("invalid duration unit in `{s}` (use ms, s, m or h)")),
    };
    Ok(Duration::from_secs_f64(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_durations() {
        assert_eq!(parse_size("0").unwrap(), 0);
        assert_eq!(parse_size("512G").unwrap(), 512 << 30);
        assert_eq!(parse_size("1TiB").unwrap(), 1 << 40);
        assert_eq!(parse_size("1.5k").unwrap(), 1536);
        assert!(parse_size("12X").is_err());
        assert_eq!(parse_duration("30s").unwrap(), Duration::from_secs(30));
        assert_eq!(parse_duration("2h").unwrap(), Duration::from_secs(7200));
        assert_eq!(parse_duration("250ms").unwrap(), Duration::from_millis(250));
    }
}

#[cfg(test)]
mod layer_tests {
    use super::*;

    fn profile() -> ModelProfile {
        let mut sched = ConfigTable::new();
        sched.insert("chunk_rows".into(), 4096.into());
        sched.insert("policy".into(), "prefill_first".into());
        ModelProfile {
            served_name: "m".into(),
            tokenizer: Default::default(),
            eos_token_ids: vec![],
            default_sampling: Default::default(),
            tool_parser: None,
            reasoning_parser: None,
            vision: None,
            max_model_len: 1000,
            sched_defaults: sched,
            default_max_queued_requests: 10,
            default_kv_host_cache_bytes: 1 << 30,
        }
    }

    const GIB: u64 = 1 << 30;

    fn memory(gib: u64) -> impl Fn() -> std::io::Result<HostMemory> {
        move || Ok(HostMemory { mem_available: gib * GIB, cgroup_max: None, cgroup_current: None })
    }

    fn host(args: &ServeArgs, file: &FileConfig, reserve: Option<u64>, gib: u64) -> Resolved {
        resolve_with(args, file, &profile(), &|_| profile().max_model_len, reserve, &memory(gib)).unwrap()
    }

    fn sized(v: HostSize) -> ServeArgs {
        ServeArgs { kv_host_cache_size: Some(v), ..Default::default() }
    }

    #[test]
    fn host_tier_is_off_by_default() {
        let none = FileConfig::default();
        for reserve in [None, Some(64 * GIB)] {
            let r = host(&ServeArgs::default(), &none, reserve, 2048);
            assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (0, HostTierSource::OffByDefault));
            assert_eq!(r.host_tier.source.as_str(), "off(default)");
            assert!(r.host_tier.off_reason.as_deref().unwrap().contains("off by default"));
        }
        // A built-in default config of 0 is the same default.
        let zero = FileConfig::default().over(FileConfig::builtin("kv-host-cache-size = 0\n").unwrap());
        let r = host(&ServeArgs::default(), &zero, Some(64 * GIB), 2048);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source.as_str()), (0, "off(default)"));
    }

    #[test]
    fn host_tier_user_size_is_taken_as_given_and_zero_turns_it_off() {
        let none = FileConfig::default();
        let r = host(&sized(HostSize::Bytes(100 * GIB)), &none, Some(64 * GIB), 2048);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source.as_str()), (100 * GIB, "user"));
        assert_eq!((r.host_tier.available, r.host_tier.reserve, r.host_tier.off_reason), (None, None, None));
        // No reserve needed for a size; the user's --config counts as the user's.
        let r = host(&ServeArgs::default(), &user("kv-host-cache-size = \"200G\"\n"), None, 2048);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (200 * GIB, HostTierSource::User));
        // 0 from the command line or the file: off, and the reason names the option.
        for r in [host(&sized(HostSize::Bytes(0)), &none, Some(64 * GIB), 2048), host(&ServeArgs::default(), &user("kv-host-cache-size = 0\n"), Some(64 * GIB), 2048)] {
            assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (0, HostTierSource::User));
            assert_eq!(r.host_tier.off_reason.as_deref(), Some("--kv-host-cache-size is 0"));
        }
        // A model's built-in size is its default, shown as such.
        let built_in = FileConfig::default().over(FileConfig::builtin("kv-host-cache-size = \"3G\"\n").unwrap());
        let r = host(&ServeArgs::default(), &built_in, Some(64 * GIB), 2048);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source.as_str()), (3 * GIB, "default"));
        // A model whose profile has no host tier ignores a built-in size.
        let mut p = profile();
        p.default_kv_host_cache_bytes = 0;
        let r = resolve_with(&ServeArgs::default(), &built_in, &p, &|_| p.max_model_len, Some(GIB), &memory(2048)).unwrap();
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (0, HostTierSource::OffByDefault));
        assert_eq!(r.host_tier.off_reason.as_deref(), Some("this model has no host-memory KV tier"));
    }

    #[test]
    fn host_tier_auto_is_the_smaller_of_the_cap_and_half_the_headroom() {
        assert_eq!(parse_host_size("auto"), Ok(HostSize::Auto));
        assert_eq!(parse_host_size("AUTO"), Ok(HostSize::Auto));
        assert_eq!(parse_host_size("64G"), Ok(HostSize::Bytes(64 * GIB)));
        assert!(parse_host_size("automatic").is_err());
        let none = FileConfig::default();
        let auto = sized(HostSize::Auto);
        // 2 TiB free, 624 GiB reserve, 64 GiB floor: half the headroom is 680 GiB, the cap wins.
        let r = host(&auto, &none, Some(624 * GIB), 2048);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source.as_str()), (512 * GIB, "auto"));
        assert_eq!((r.host_tier.available, r.host_tier.reserve), (Some(2048 * GIB), Some(624 * GIB)));
        // 1 TiB free, 64 GiB reserve: (1024 - 64 - 64) / 2 = 448 GiB; from the user's file too.
        let r = host(&ServeArgs::default(), &user("kv-host-cache-size = \"auto\"\n"), Some(64 * GIB), 1024);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (448 * GIB, HostTierSource::Auto));
        // Too little left: off, with the numbers in the reason.
        let r = host(&auto, &none, Some(64 * GIB), 140);
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (0, HostTierSource::Auto));
        assert!(r.host_tier.off_reason.as_deref().unwrap().contains("below"), "{:?}", r.host_tier);
        // The host's memory cannot be read: off, never an error.
        let failing = || Err(std::io::Error::other("no /proc"));
        let r = resolve_with(&auto, &none, &profile(), &|_| profile().max_model_len, Some(GIB), &failing).unwrap();
        assert_eq!((r.kv_host_cache_bytes, r.host_tier.source), (0, HostTierSource::Auto));
        assert!(r.host_tier.off_reason.unwrap().contains("no /proc"));
        // A model without a reserve cannot size it: an error naming the fix.
        let e = resolve_with(&auto, &none, &profile(), &|_| profile().max_model_len, None, &memory(2048)).unwrap_err().to_string();
        assert!(e.contains("give a size"), "{e}");
    }

    #[test]
    fn disk_tier_directory_must_be_absolute() {
        let args = |dir: &str| ServeArgs {
            kv_disk_cache_dir: Some(dir.into()),
            kv_disk_cache_size: Some(GIB),
            ..Default::default()
        };
        let none = FileConfig::default();
        let e = resolve(&args("kv-cache"), &none, &profile()).unwrap_err().to_string();
        assert!(e.contains("must be an absolute path, got kv-cache"), "{e}");
        let e = resolve(&ServeArgs::default(), &user("kv-disk-cache-dir = \"./d\"\nkv-disk-cache-size = \"1G\"\n"), &profile())
            .unwrap_err()
            .to_string();
        assert!(e.contains("must be an absolute path"), "{e}");
        let r = resolve(&args("/data/kv"), &none, &profile()).unwrap();
        assert_eq!(r.kv_disk_cache_dir.as_deref(), Some(Path::new("/data/kv")));
    }

    fn user(text: &str) -> FileConfig {
        FileConfig::parse(text, "test", FILE_KEYS, true).unwrap()
    }

    #[test]
    fn metrics_compat_defaults_to_vllm_and_follows_cli_then_file() {
        let none = FileConfig::default();
        assert_eq!(resolve(&ServeArgs::default(), &none, &profile()).unwrap().metrics_compat, MetricsCompat::default());
        let file = user("metrics-compat = [\"sglang\"]\n");
        let sglang = MetricsCompat { vllm: false, sglang: true };
        assert_eq!(resolve(&ServeArgs::default(), &file, &profile()).unwrap().metrics_compat, sglang);
        let cli = |v: &str| ServeArgs { metrics_compat: Some(v.into()), ..Default::default() };
        assert_eq!(resolve(&cli("none"), &file, &profile()).unwrap().metrics_compat, MetricsCompat::NONE);
        assert_eq!(resolve(&ServeArgs::default(), &user("metrics-compat = []\n"), &profile()).unwrap().metrics_compat, MetricsCompat::NONE);
        let e = resolve(&cli("vllm,trtllm"), &none, &profile()).unwrap_err().to_string();
        assert!(e.contains("metrics-compat") && e.contains("trtllm"), "{e}");
        let e = resolve(&ServeArgs::default(), &user("metrics-compat = \"vllm\"\n"), &profile()).unwrap_err().to_string();
        assert!(e.contains("expected an array of strings"), "{e}");
    }

    #[test]
    fn tokenize_cache_is_off_unless_sized() {
        let none = FileConfig::default();
        assert_eq!(resolve(&ServeArgs::default(), &none, &profile()).unwrap().tokenize_cache_bytes, 0);
        let file = user("tokenize-cache-size = \"1G\"\n");
        assert_eq!(resolve(&ServeArgs::default(), &file, &profile()).unwrap().tokenize_cache_bytes, GIB);
        let cli = ServeArgs { tokenize_cache_size: Some(0), ..Default::default() };
        assert_eq!(resolve(&cli, &file, &profile()).unwrap().tokenize_cache_bytes, 0);
    }

    #[test]
    fn precedence_cli_user_builtin_profile() {
        let builtin = FileConfig::builtin("max-queued-requests = 20\nkv-host-cache-size = \"2G\"\n[scheduler]\nchunk_rows = 2048\n").unwrap();
        // Built-in over the profile constants (the host tier is off unless asked for).
        let r = resolve(&ServeArgs::default(), &FileConfig::default().over(FileConfig::builtin("").unwrap()), &profile()).unwrap();
        assert_eq!((r.max_queued_requests, r.kv_host_cache_bytes), (10, 0));
        let base = FileConfig::builtin("max-queued-requests = 20\nkv-host-cache-size = \"2G\"\n[scheduler]\nchunk_rows = 2048\n").unwrap();
        let r = resolve(&ServeArgs::default(), &FileConfig::default().over(base), &profile()).unwrap();
        assert_eq!((r.max_queued_requests, r.kv_host_cache_bytes), (20, 2 << 30));
        assert_eq!(r.sched["chunk_rows"], 2048);
        assert_eq!(r.sched["policy"], "prefill_first", "untouched defaults stay");
        // The user's file over the built-in, key by key.
        let merged = user("max-queued-requests = 30\n[scheduler]\npolicy = \"fair\"\n").over(builtin);
        let r = resolve(&ServeArgs::default(), &merged, &profile()).unwrap();
        assert_eq!((r.max_queued_requests, r.kv_host_cache_bytes), (30, 2 << 30));
        assert_eq!((r.sched["chunk_rows"].as_i64(), r.sched["policy"].as_str()), (Some(2048), Some("fair")));
        // CLI over everything.
        let args = ServeArgs { max_queued_requests: Some(40), ..Default::default() };
        let merged = user("max-queued-requests = 30\n").over(FileConfig::builtin("max-queued-requests = 20\n").unwrap());
        assert_eq!(resolve(&args, &merged, &profile()).unwrap().max_queued_requests, 40);
    }

    /// A model whose limit is above the length it is tuned for ships the
    /// tuned length as its built-in `max-model-len`: that is the default, and
    /// users may raise it up to the profile's limit, not beyond.
    #[test]
    fn builtin_max_model_len_is_the_default_below_the_limit() {
        let builtin = || FileConfig::builtin("max-model-len = 400\n").unwrap();
        let r = resolve(&ServeArgs::default(), &FileConfig::default().over(builtin()), &profile()).unwrap();
        assert_eq!(r.max_model_len, 400);
        let r = resolve(&ServeArgs::default(), &user("max-model-len = 1000\n").over(builtin()), &profile()).unwrap();
        assert_eq!(r.max_model_len, 1000, "up to the profile's limit");
        let cli = ServeArgs { max_model_len: Some(800), ..ServeArgs::default() };
        assert_eq!(resolve(&cli, &FileConfig::default().over(builtin()), &profile()).unwrap().max_model_len, 800);
        let err = resolve(&ServeArgs::default(), &user("max-model-len = 1001\n").over(builtin()), &profile()).unwrap_err();
        assert!(err.to_string().contains("exceeds what this model supports (1000)"), "{err}");
    }

    /// A model whose longest length depends on a scheduler key (`chunk_rows` here): the bound,
    /// the default length and the reported limit follow the merged table; a model that does not
    /// say keeps the profile's limit.
    #[test]
    fn the_length_limit_follows_the_scheduler_table() {
        let limit = |sched: &ConfigTable| if sched["chunk_rows"] == 2048 { 600 } else { profile().max_model_len };
        let resolve_l = |args: &ServeArgs, file: &FileConfig| {
            resolve_with(args, file, &profile(), &limit, None, &host_size::read_host_memory)
        };
        let r = resolve_l(&ServeArgs::default(), &FileConfig::default()).unwrap();
        assert_eq!((r.max_model_len, r.max_model_len_limit), (1000, 1000), "the profile's table: the profile's limit");
        let small = user("[scheduler]\nchunk_rows = 2048\n");
        let r = resolve_l(&ServeArgs::default(), &small).unwrap();
        assert_eq!((r.max_model_len, r.max_model_len_limit), (600, 600), "no length given: the table's limit");
        let cli = ServeArgs { max_model_len: Some(500), ..ServeArgs::default() };
        assert_eq!(resolve_l(&cli, &small).unwrap().max_model_len, 500);
        let over = ServeArgs { max_model_len: Some(601), ..ServeArgs::default() };
        let err = resolve_l(&over, &small).unwrap_err();
        assert!(err.to_string().contains("exceeds what this model supports (600)"), "{err}");
        assert!(resolve_l(&over, &FileConfig::default()).is_ok(), "601 is within the profile's table's limit");
        // Without a limit of its own a model keeps the profile's.
        let r = resolve(&ServeArgs::default(), &small, &profile()).unwrap();
        assert_eq!((r.max_model_len, r.max_model_len_limit), (1000, 1000));
    }

    #[test]
    fn builtin_rejects_deployment_keys_and_unknown_scheduler_keys() {
        assert!(FileConfig::builtin("port = 1").is_err(), "deployment choices are not model x hardware defaults");
        assert!(FileConfig::builtin("api-key = \"x\"").is_err());
        let bad = FileConfig::default().over(FileConfig::builtin("[scheduler]\nnot_a_key = 1\n").unwrap());
        assert!(resolve(&ServeArgs::default(), &bad, &profile()).is_err());
        let wrong_type = FileConfig::default().over(FileConfig::builtin("[scheduler]\nchunk_rows = \"x\"\n").unwrap());
        assert!(resolve(&ServeArgs::default(), &wrong_type, &profile()).is_err());
    }

    #[test]
    fn a_null_default_takes_a_value_and_other_defaults_keep_their_type() {
        let mut p = profile();
        p.sched_defaults.insert("optional_passes".into(), serde_json::Value::Null);
        let sched = |text: &str| resolve(&ServeArgs::default(), &user(text), &p).map(|r| r.sched);
        // Unset, it stays null; set, the value passes through for the backend to check.
        assert_eq!(sched("").unwrap()["optional_passes"], serde_json::Value::Null);
        assert_eq!(sched("[scheduler]\noptional_passes = 30\n").unwrap()["optional_passes"], 30);
        assert_eq!(sched("[scheduler]\noptional_passes = \"x\"\n").unwrap()["optional_passes"], "x");
        // A non-null default still refuses another type.
        let typed = p.sched_defaults.iter().find(|(_, v)| v.is_number()).map(|(k, _)| k.clone()).expect("a numeric default");
        assert!(sched(&format!("[scheduler]\n{typed} = \"x\"\n")).is_err());
        assert!(sched(&format!("[scheduler]\n{typed} = true\n")).is_err());
    }

    #[test]
    fn grammar_mask_threads_is_reserved_with_the_grammar_default() {
        use inferground_backend::{grammar_mask_threads_of, DEFAULT_GRAMMAR_MASK_THREADS, GRAMMAR_MASK_THREADS_KEY as K};
        assert_eq!(DEFAULT_GRAMMAR_MASK_THREADS, inferground_grammar::DEFAULT_MASK_THREADS);
        let threads = |cfg: &FileConfig| resolve(&ServeArgs::default(), cfg, &profile()).map(|r| r.sched[K].clone());
        // Always present, although the profile does not declare it.
        let r = resolve(&ServeArgs::default(), &FileConfig::default(), &profile()).unwrap();
        assert_eq!(r.sched[K], inferground_grammar::DEFAULT_MASK_THREADS as u64);
        assert_eq!(grammar_mask_threads_of(&r.sched), inferground_grammar::DEFAULT_MASK_THREADS);
        // The model's default_config() sets it; the user's --config wins.
        let builtin = || FileConfig::builtin("[scheduler]\ngrammar_mask_threads = 12\n").unwrap();
        assert_eq!(threads(&FileConfig::default().over(builtin())).unwrap(), 12);
        assert_eq!(threads(&user("[scheduler]\ngrammar_mask_threads = 16\n").over(builtin())).unwrap(), 16);
        // A model that declares the key itself supplies the default.
        let mut p = profile();
        p.sched_defaults.insert(K.into(), 4.into());
        assert_eq!(resolve(&ServeArgs::default(), &FileConfig::default(), &p).unwrap().sched[K], 4);
        // Zero, fractions and other types are refused.
        for bad in ["0", "1.5", "\"8\"", "true"] {
            let cfg = user(&format!("[scheduler]\ngrammar_mask_threads = {bad}\n"));
            assert!(threads(&cfg).is_err(), "grammar_mask_threads = {bad}");
        }
        // The accessor falls back to the default on a table without the key.
        assert_eq!(grammar_mask_threads_of(&ConfigTable::new()), DEFAULT_GRAMMAR_MASK_THREADS);
    }

    #[test]
    fn forced_tool_block_eos_is_a_front_end_scheduler_key() {
        let resolved = |cfg: &FileConfig| resolve(&ServeArgs::default(), cfg, &profile());
        // Off by default, shown, and never in the backend's table.
        let r = resolved(&FileConfig::default()).unwrap();
        assert!(!r.forced_tool_block_eos_in_reasoning);
        assert!(!r.sched.contains_key(FORCED_TOOL_BLOCK_EOS_KEY));
        assert_eq!(r.scheduler_shown()[FORCED_TOOL_BLOCK_EOS_KEY], false);
        // --config turns it on.
        let r = resolved(&user("[scheduler]\nforced_tool_block_eos_in_reasoning = true\n")).unwrap();
        assert!(r.forced_tool_block_eos_in_reasoning && !r.sched.contains_key(FORCED_TOOL_BLOCK_EOS_KEY));
        assert_eq!(r.scheduler_shown()[FORCED_TOOL_BLOCK_EOS_KEY], true);
        // Only a boolean.
        for bad in ["1", "\"yes\""] {
            let cfg = user(&format!("[scheduler]\nforced_tool_block_eos_in_reasoning = {bad}\n"));
            assert!(resolved(&cfg).is_err(), "forced_tool_block_eos_in_reasoning = {bad}");
        }
    }

    #[test]
    fn router_keys_are_front_end_only() {
        use router_keys::*;
        let resolved = |cfg: &FileConfig| resolve(&ServeArgs::default(), cfg, &profile());
        // Defaults, shown, never in the backend's table.
        let r = resolved(&FileConfig::default()).unwrap();
        assert_eq!(r.router, RouterConfig::default());
        for k in ROUTER_KEYS {
            assert!(!r.sched.contains_key(k), "{k}");
            assert!(r.scheduler_shown().contains_key(k), "{k}");
        }
        // Upstream's struct defaults from --config.
        let r = resolved(&user(
            "[scheduler]\nrouter_cache_threshold = 0.5\nrouter_balance_abs_threshold = 32\n\
             router_balance_rel_threshold = 1.1\nrouter_eviction_interval_secs = 30\n",
        ))
        .unwrap();
        assert_eq!(
            r.router,
            RouterConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 32,
                balance_rel_threshold: 1.1,
                eviction_interval_secs: 30,
                ..RouterConfig::default()
            }
        );
        assert!(ROUTER_KEYS.iter().all(|k| !r.sched.contains_key(*k)));
        assert_eq!(r.scheduler_shown()[ROUTER_CACHE_THRESHOLD_KEY], serde_json::json!(0.5));
        // Integers for the float keys, as users write them.
        let r = resolved(&user("[scheduler]\nrouter_cache_threshold = 1\nrouter_balance_rel_threshold = 2\n")).unwrap();
        assert_eq!((r.router.cache_threshold, r.router.balance_rel_threshold), (1.0, 2.0));
        // An error names the key.
        let err = resolved(&user("[scheduler]\nrouter_balance_rel_threshold = \"2\"\n")).unwrap_err().to_string();
        assert!(err.contains("router_balance_rel_threshold"), "{err}");
        // A model's own default (no prefix cache: no affinity) stays, under the user's file.
        let mut no_cache = profile();
        no_cache.sched_defaults.insert(ROUTER_CACHE_THRESHOLD_KEY.into(), serde_json::json!(1.0));
        let r = resolve(&ServeArgs::default(), &FileConfig::default(), &no_cache).unwrap();
        assert_eq!(r.router, RouterConfig { cache_threshold: 1.0, ..RouterConfig::default() });
        assert!(!r.sched.contains_key(ROUTER_CACHE_THRESHOLD_KEY));
        let r = resolve(&ServeArgs::default(), &user("[scheduler]\nrouter_cache_threshold = 0.5\n"), &no_cache).unwrap();
        assert_eq!(r.router.cache_threshold, 0.5);
        let built_in = resolve(&ServeArgs::default(), &FileConfig::builtin("[scheduler]\nrouter_cache_threshold = 1.0\n").unwrap(), &profile());
        assert_eq!(built_in.unwrap().router.cache_threshold, 1.0, "the built-in default config sets it too");
        // Wrong type or out of range.
        for bad in [
            "router_cache_threshold = \"0.3\"",
            "router_cache_threshold = 2.0",
            "router_balance_rel_threshold = 0.5",
            "router_eviction_interval_secs = 0",
            "router_balance_abs_threshold = 64.5",
            "router_max_tree_size = 0",
            "router_capacity_divert = 1",
        ] {
            let cfg = user(&format!("[scheduler]\n{bad}\n"));
            assert!(resolved(&cfg).is_err(), "{bad}");
        }
    }
}

#[cfg(test)]
mod derived_threshold_tests {
    use super::*;
    use router_keys::{CacheThresholdSource as Src, *};
    use serde_json::json;

    /// A profile like Pro's: prefix cache optional and off, no affinity
    /// without it, upstream's 0.3 with it.
    fn profile(declare: bool) -> ModelProfile {
        let mut sched = ConfigTable::new();
        sched.insert(PREFIX_CACHE_KEY.into(), false.into());
        sched.insert(ROUTER_CACHE_THRESHOLD_KEY.into(), json!(1.0));
        if declare {
            sched.insert(ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY.into(), json!(0.3));
        }
        ModelProfile {
            served_name: "m".into(),
            tokenizer: Default::default(),
            eos_token_ids: vec![],
            default_sampling: Default::default(),
            tool_parser: None,
            reasoning_parser: None,
            vision: None,
            max_model_len: 1000,
            sched_defaults: sched,
            default_max_queued_requests: 10,
            default_kv_host_cache_bytes: 0,
        }
    }

    fn user(text: &str) -> FileConfig {
        FileConfig::parse(text, "test", FILE_KEYS, true).unwrap()
    }

    fn run(file: &FileConfig, declare: bool) -> (f32, Src, Resolved) {
        let r = resolve(&ServeArgs::default(), file, &profile(declare)).unwrap();
        (r.router.cache_threshold, r.router_cache_threshold_source, r)
    }

    /// A profile whose prefix cache is sized (`prefix_cache_mb`, V4.1-Flash's): a positive size
    /// is the cache on, 0 is off; an explicit threshold still wins.
    #[test]
    fn a_positive_prefix_cache_size_is_the_cache_on() {
        let mut p = profile(true);
        p.sched_defaults.remove(PREFIX_CACHE_KEY);
        p.sched_defaults.insert(PREFIX_CACHE_MB_KEY.into(), json!(0));
        let run_mb = |file: &FileConfig| {
            let r = resolve(&ServeArgs::default(), file, &p).unwrap();
            (r.router.cache_threshold, r.router_cache_threshold_source)
        };
        assert_eq!(run_mb(&FileConfig::default()), (1.0, Src::Default), "size 0: no affinity");
        assert_eq!(run_mb(&user("[scheduler]\nprefix_cache_mb = 1024\n")), (0.3, Src::Derived), "size > 0: the declared default");
        assert_eq!(run_mb(&user("[scheduler]\nprefix_cache_mb = 0\n")), (1.0, Src::Default));
        assert_eq!(
            run_mb(&user("[scheduler]\nprefix_cache_mb = 1024\nrouter_cache_threshold = 0.7\n")),
            (0.7, Src::User),
            "an explicit threshold wins"
        );
        // A size in the built-in default configuration is a default, not a user setting.
        let built_in = |text: &str| FileConfig::builtin(text).unwrap();
        assert_eq!(run_mb(&built_in("[scheduler]\nprefix_cache_mb = 1024\n")), (0.3, Src::Derived));
    }

    /// Either form of the switch turns the cache on: `prefix_cache = false` with a positive
    /// `prefix_cache_mb` is on (a backend declares one of the two; both present is a
    /// misconfiguration the size settles in the cache's favour).
    #[test]
    fn the_boolean_and_the_size_combine_with_or() {
        let mut p = profile(true);
        p.sched_defaults.insert(PREFIX_CACHE_MB_KEY.into(), json!(0));
        let run_p = |file: &FileConfig| {
            let r = resolve(&ServeArgs::default(), file, &p).unwrap();
            (r.router.cache_threshold, r.router_cache_threshold_source)
        };
        assert_eq!(run_p(&FileConfig::default()), (1.0, Src::Default), "both off");
        assert_eq!(run_p(&user("[scheduler]\nprefix_cache = false\nprefix_cache_mb = 1024\n")), (0.3, Src::Derived));
        assert_eq!(run_p(&user("[scheduler]\nprefix_cache = true\nprefix_cache_mb = 0\n")), (0.3, Src::Derived));
    }

    /// Prefix cache on/off x the user setting the threshold or not.
    #[test]
    fn four_combinations() {
        let (x, src, r) = run(&FileConfig::default(), true);
        assert_eq!((x, src), (1.0, Src::Default), "cache off, no user value: the model default");
        assert_eq!(r.sched[PREFIX_CACHE_KEY], false);

        let (x, src, r) = run(&user("[scheduler]\nprefix_cache = true\n"), true);
        assert_eq!((x, src), (0.3, Src::Derived), "cache on, no user value: the declared default");
        assert_eq!(r.sched[PREFIX_CACHE_KEY], true, "the backend still sees prefix_cache");
        assert_eq!(r.scheduler_shown()[ROUTER_CACHE_THRESHOLD_KEY], json!(0.3));

        let (x, src, _) = run(&user("[scheduler]\nrouter_cache_threshold = 0.5\n"), true);
        assert_eq!((x, src), (0.5, Src::User), "cache off, user value");

        let (x, src, _) = run(&user("[scheduler]\nprefix_cache = true\nrouter_cache_threshold = 0.5\n"), true);
        assert_eq!((x, src), (0.5, Src::User), "cache on, user value wins over the declared default");
        let (x, src, _) = run(&user("[scheduler]\nprefix_cache = true\nrouter_cache_threshold = 1.0\n"), true);
        assert_eq!((x, src), (1.0, Src::User), "also when it equals the model default");
    }

    /// A profile that declares nothing (V41F, GLM) behaves as before.
    #[test]
    fn undeclared_profile_is_unchanged() {
        for text in ["", "[scheduler]\nprefix_cache = true\n"] {
            let (x, src, r) = run(&user(text), false);
            assert_eq!((x, src), (1.0, Src::Default), "{text:?}");
            assert!(r.router_cache_threshold_with_prefix_cache.is_none());
        }
        let (x, src, _) = run(&user("[scheduler]\nprefix_cache = true\nrouter_cache_threshold = 0.5\n"), false);
        assert_eq!((x, src), (0.5, Src::User));
    }

    /// The built-in default config is not the user: it can turn the cache
    /// on (the derived value applies) and its threshold is a default.
    #[test]
    fn built_in_config_is_a_default() {
        let built_in = |text: &str| FileConfig::builtin(text).unwrap();
        let (x, src, _) = run(&built_in("[scheduler]\nprefix_cache = true\n"), true);
        assert_eq!((x, src), (0.3, Src::Derived));
        let (x, src, _) = run(&built_in("[scheduler]\nrouter_cache_threshold = 0.7\n"), true);
        assert_eq!((x, src), (0.7, Src::Default));
        let (x, src, _) = run(&user("[scheduler]\nrouter_cache_threshold = 0.5\n").over(built_in("[scheduler]\nprefix_cache = true\n")), true);
        assert_eq!((x, src), (0.5, Src::User), "the user's file over the built-in one");
    }

    /// The declaration is not a setting: a file cannot write it, the backend
    /// never sees it, and a bad value fails at start-up.
    #[test]
    fn declaration_is_profile_only() {
        let err = resolve(
            &ServeArgs::default(),
            &user("[scheduler]\nrouter_cache_threshold_with_prefix_cache = 0.5\n"),
            &profile(true),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("not an overridable setting"), "{err}");
        let (_, _, r) = run(&FileConfig::default(), true);
        assert!(!r.sched.contains_key(ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY));
        assert!(!r.scheduler_shown().contains_key(ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY));
        for bad in [json!(1.5), json!(-0.1), json!("0.3")] {
            let mut p = profile(true);
            p.sched_defaults.insert(ROUTER_CACHE_THRESHOLD_WITH_PREFIX_CACHE_KEY.into(), bad.clone());
            assert!(resolve(&ServeArgs::default(), &FileConfig::default(), &p).is_err(), "{bad}");
        }
    }

    /// What `/get_server_info` and `--print-config` show under `router`.
    #[test]
    fn router_shown_names_value_and_source() {
        let (_, _, r) = run(&user("[scheduler]\nprefix_cache = true\n"), true);
        assert_eq!(
            r.router_shown(),
            json!({"cache_threshold": 0.3, "cache_threshold_source": "derived", "cache_threshold_with_prefix_cache": 0.3})
        );
        let (_, _, r) = run(&FileConfig::default(), true);
        assert_eq!(r.router_shown()["cache_threshold"], json!(1.0));
        assert_eq!(r.router_shown()["cache_threshold_source"], "default");
        let (_, _, r) = run(&user("[scheduler]\nrouter_cache_threshold = 0.5\n"), false);
        assert_eq!(
            r.router_shown(),
            json!({"cache_threshold": 0.5, "cache_threshold_source": "user", "cache_threshold_with_prefix_cache": null})
        );
    }
}

#[cfg(test)]
mod selected_default_tests {
    use super::*;
    use inferground_backend::ModelBackend;

    /// The compiled-in default of whichever model this build selects parses
    /// under the built-in rules (run with each `model-*` feature).
    #[test]
    fn selected_default_config_parses() {
        let text = crate::select::Selected::default_config();
        FileConfig::builtin(text).unwrap_or_else(|e| panic!("built-in default config: {e:#}\n{text}"));
    }
}

#[cfg(test)]
mod selected_profile_tests {
    use super::*;
    use crate::select::{Selected, INVALID_SCHED_OVERRIDE, PROFILE_FIXTURE};
    use inferground_backend::{ModelBackend, WeightsInfo};

    /// The serve configuration path (built-in default, `--config` override,
    /// resolve, backend validation) against the selected backend's real
    /// `profile()` on a weights-free fixture.
    #[test]
    fn selected_default_config_resolves_against_the_profile_fixture() {
        let Some(dir) = PROFILE_FIXTURE else { return };
        let weights = WeightsInfo::open(Path::new(dir)).expect("open the profile fixture");
        let profile = Selected::profile(&weights).expect("profile() accepts the fixture");
        let text = Selected::default_config();
        let expect: toml::Table = text.parse().expect("built-in default is TOML");
        let layered = |user: &str| {
            FileConfig::parse(user, "test --config", FILE_KEYS, true)
                .unwrap()
                .over(FileConfig::builtin(text).unwrap())
        };

        // Built-in defaults alone: every key lands with its built-in value.
        let r = resolve(&ServeArgs::default(), &layered(""), &profile).unwrap();
        Selected::validate_config(&r.sched).expect("the official defaults validate");
        if let Some(v) = expect.get("max-queued-requests").and_then(|v| v.as_integer()) {
            assert_eq!(r.max_queued_requests as i64, v);
        }
        if let Some(toml::Value::Table(sched)) = expect.get("scheduler") {
            for (k, v) in sched {
                assert_eq!(r.sched[k], serde_json::to_value(v).unwrap(), "[scheduler] {k}");
            }
        }

        // The user's --config wins over the built-in default.
        let r = resolve(&ServeArgs::default(), &layered("max-queued-requests = 7\n"), &profile).unwrap();
        assert_eq!(r.max_queued_requests, 7);

        // Unknown keys and wrong types are refused by the resolver.
        assert!(resolve(&ServeArgs::default(), &layered("[scheduler]\nnot_a_tunable = 1\n"), &profile).is_err());
        if let Some(toml::Value::Table(sched)) = expect.get("scheduler") {
            if let Some((k, _)) = sched.iter().find(|(_, v)| v.is_integer()) {
                let wrong = format!("[scheduler]\n{k} = \"x\"\n");
                assert!(resolve(&ServeArgs::default(), &layered(&wrong), &profile).is_err(), "{k} as a string");
            }
        }

        // A well-typed value the backend does not accept fails validation.
        if let Some(bad) = INVALID_SCHED_OVERRIDE {
            let r = resolve(&ServeArgs::default(), &layered(bad), &profile).expect("types match, so resolve accepts it");
            assert!(Selected::validate_config(&r.sched).is_err(), "backend validation must refuse {bad:?}");
        }

        // A key whose default is null takes any type in the resolver, so the backend must
        // check it: an array or a table, which no scalar setting takes, must be refused. The
        // backend's own tests cover the scalar types of each such key.
        let null_keys: Vec<&String> = profile.sched_defaults.iter().filter(|(_, v)| v.is_null()).map(|(k, _)| k).collect();
        for k in null_keys {
            for wrong in ["[1]", "{ a = 1 }"] {
                let text = format!("[scheduler]\n{k} = {wrong}\n");
                let refused = match resolve(&ServeArgs::default(), &layered(&text), &profile) {
                    Err(_) => true,
                    Ok(r) => Selected::validate_config(&r.sched).is_err(),
                };
                assert!(refused, "[scheduler] {k} = {wrong} must be refused");
            }
        }
    }
}
