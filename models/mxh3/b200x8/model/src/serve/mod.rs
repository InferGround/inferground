//! The mxh3 video service as a library: configuration, the CPU-only check, and one rank of the
//! eight-process server (rank 0 serves the HTTP API, SGLang 0.5.23's `/v1/videos` surface).
//!
//! The `inferground` launcher of `mxh3-serve` merges built-in defaults < TOML file < command line
//! into [`Config`], calls [`resolve`] (no device, no network), writes [`Resolved::to_json`] into the
//! launch's private directory and re-execs itself once per rank; each rank calls [`run_rank`].
//! Everything a rank needs travels in [`Resolved`]; no environment variable is required.
//!
//! [`Config`], [`resolve`] and the error types need no CUDA and build with default features;
//! [`run_rank`] needs feature `serve` (= `sgl-gate` + `nccl-a2a`).
//! English-only code.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub mod http;
pub mod jobs;
// `serve` = sgl-gate + nccl-a2a; the gate below also covers builds that name the two directly (the bench harness).
#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
mod rank;
#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub use rank::rank as rank_from_args;

/// Ranks per service: one 8-GPU node, Ulysses 8 (the only layout with device evidence).
pub const WORLD: usize = 8;

/// Denoise steps between the abort gates of a running job (an abort stops within two segments; the host
/// keeps one segment queued, so the gates add no device idle time).
pub const ABORT_GATE_STEPS: usize = 5;

/// The warm-up request's prompt (also sizes nothing: buffers are sized for the largest accepted shape).
const OPEN_PROMPT: &str = "a cat";

/// The whole service configuration. `Default` holds the built-in defaults.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    pub jobs: JobsConfig,
    pub mxh3: EngineConfig,
    pub media: MediaConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub served_model_name: String,
    pub task: TaskSet,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            host: "0.0.0.0".into(),
            port: 30000,
            served_model_name: "MiniMaxAI/MiniMax-H3".into(),
            task: TaskSet::All,
        }
    }
}

/// What one service serves. `All` is the merged service (both DiTs, three tasks); the others are
/// per-task services: `T2va` (FL2VA DiT, t2va only), `Fl2va` (FL2VA DiT, t2va and fl2va, as SGLang's
/// `--model-variant fl2va`), `Ref2va` (Ref2VA DiT, ref2va only, as `--model-variant ref2va`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TaskSet {
    All,
    T2va,
    Fl2va,
    Ref2va,
}

impl TaskSet {
    pub fn name(self) -> &'static str {
        match self {
            TaskSet::All => "all",
            TaskSet::T2va => "t2va",
            TaskSet::Fl2va => "fl2va",
            TaskSet::Ref2va => "ref2va",
        }
    }
    pub fn tasks(self) -> &'static [&'static str] {
        match self {
            TaskSet::All => &["t2va", "fl2va", "ref2va"],
            TaskSet::T2va => &["t2va"],
            TaskSet::Fl2va => &["t2va", "fl2va"],
            TaskSet::Ref2va => &["ref2va"],
        }
    }
    fn needs_ref2va_dir(self) -> bool {
        matches!(self, TaskSet::All | TaskSet::Ref2va)
    }
    fn needs_image_libs(self) -> bool {
        self != TaskSet::T2va
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct JobsConfig {
    /// Job records and output MP4s (SGLang's `--output-path` default).
    pub store_dir: PathBuf,
    /// Fetched and uploaded request materials (SGLang's `--input-save-path` default).
    pub input_dir: PathBuf,
    /// Seconds a finished job (record and files) is kept; 0 = never expire. SGLang keeps everything.
    pub ttl_s: u64,
    /// Bytes of finished jobs kept in store_dir; the oldest finished jobs go first. 0 = no cap.
    pub max_bytes: u64,
    /// Queued jobs accepted; a POST beyond it gets HTTP 429. 0 = unlimited (SGLang has no limit).
    pub queue_limit: usize,
}

impl Default for JobsConfig {
    fn default() -> Self {
        JobsConfig {
            store_dir: "outputs".into(),
            input_dir: "inputs/uploads".into(),
            ttl_s: 86_400,
            max_bytes: 100 << 30,
            queue_limit: 256,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// Ref2VA: rank 0 decodes the next queued job's shared reference media while the current job runs.
    pub ref2va_prefetch: bool,
    /// Rank 0 hands the x264 finish and the MP4 check to a thread so the next request starts.
    pub async_finish: bool,
    /// One loop step on the open-time state after loading (NCCL peers, cuDNN plans).
    pub warmup: bool,
    /// Bind each rank to its GPU's NUMA node, as SGLang's GPU workers do.
    pub numa_bind: bool,
    /// MXFP8 GEMMs (optional; not the release recipe). Per-task services only.
    pub mxfp8: bool,
    /// FP8 attention (optional; not the release recipe). Per-task services only.
    pub fp8_attn: bool,
    /// Merged service: milliseconds the ref2va state waits for another ref2va job before swapping back.
    pub swap_idle_ms: u64,
    /// Fetch http(s) material URIs, as SGLang does.
    pub remote_media: bool,
    /// When set, local paths and file:// material URIs must resolve inside this directory.
    pub local_media_root: Option<PathBuf>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            ref2va_prefetch: true,
            async_finish: true,
            warmup: true,
            numa_bind: true,
            mxfp8: false,
            fp8_attn: false,
            swap_idle_ms: 1000,
            remote_media: true,
            local_media_root: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MediaConfig {
    /// The output encoder (H.264 + AAC MP4); the launcher fills the pinned imageio-ffmpeg 4.2.2 binary.
    pub ffmpeg: Option<PathBuf>,
    /// Material probe for ref2va references (host prerequisite, ffmpeg >= 6.0); None = PATH.
    pub ffprobe: Option<PathBuf>,
    /// Material decode for ref2va references (host prerequisite, ffmpeg >= 6.0); None = PATH.
    pub media_ffmpeg: Option<PathBuf>,
    /// The libjpeg-turbo / libwebp directory reference images decode with (Pillow's `pillow.libs`).
    pub image_libs: Option<PathBuf>,
}

/// Per-launch inputs that are not configuration.
#[derive(Clone, Debug)]
pub struct Launch {
    /// Weights root, as SGLang's `--model-path`: holds FL2VA/ and Ref2VA/.
    pub model_path: PathBuf,
    /// The launch's private directory (exists, empty): NCCL rendezvous, control socket.
    pub run_dir: PathBuf,
}

/// A checked configuration with absolute paths, ready for [`run_rank`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resolved {
    config: Config,
    model_path: PathBuf,
    run_dir: PathBuf,
    ffmpeg: PathBuf,
    ffprobe: Option<PathBuf>,
    media_ffmpeg: Option<PathBuf>,
}

impl Resolved {
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("Resolved serializes")
    }
    pub fn from_json(s: &str) -> Result<Resolved, ConfigError> {
        serde_json::from_str(s).map_err(|e| ConfigError::new("resolved.json", format!("unreadable: {e}")))
    }
}

/// A configuration problem: the key it is about and what to do.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigError {
    pub key: String,
    pub message: String,
}

impl ConfigError {
    fn new(key: &str, message: impl Into<String>) -> Self {
        ConfigError { key: key.into(), message: message.into() }
    }
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.key, self.message)
    }
}

impl std::error::Error for ConfigError {}

fn absolute(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// The first executable named `name` on PATH.
fn on_path(name: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).map(|d| d.join(name)).find(|p| {
            p.metadata().map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0).unwrap_or(false)
        })
    })
}

fn runnable(key: &str, p: &Path) -> Result<(), ConfigError> {
    let out = std::process::Command::new(p).arg("-version").output()
        .map_err(|e| ConfigError::new(key, format!("{} cannot run: {e}", p.display())))?;
    if !out.status.success() {
        return Err(ConfigError::new(key, format!("{} -version failed ({})", p.display(), out.status)));
    }
    Ok(())
}

/// The ref2va media tool `name` (ffprobe or ffmpeg): `configured`, else the first on PATH; it must run and report
/// version 6.0 or newer.
fn media_tool(key: &str, name: &str, configured: Option<&Path>) -> Result<PathBuf, ConfigError> {
    let p = configured.map(absolute).or_else(|| on_path(name)).ok_or_else(|| ConfigError::new(key, format!(
        "ref2va needs {name} >= 6.0 and there is none on PATH: install ffmpeg 6.0 or newer (e.g. apt install ffmpeg) \
         or set {key}")))?;
    let out = tool_command(&p).arg("-version").output().map_err(|e| ConfigError::new(key, format!("{} cannot run: {e}", p.display())))?;
    if !out.status.success() {
        return Err(ConfigError::new(key, format!("{} -version failed ({})", p.display(), out.status)));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next().unwrap_or("").trim();
    match tool_version(first) {
        Some(v) if v >= (6, 0) => Ok(p),
        Some((a, b)) => Err(ConfigError::new(key, format!(
            "{} is {name} {a}.{b}; ref2va needs {name} >= 6.0: install a newer ffmpeg or set {key}", p.display()))),
        None => Err(ConfigError::new(key, format!(
            "{} reports \"{first}\", not a version number; ref2va needs {name} >= 6.0: set {key} to a released \
             {name} 6.0 or newer", p.display()))),
    }
}

/// A host media tool runs without LD_LIBRARY_PATH / LD_PRELOAD (as the ranks run it): its own libraries, not the
/// CUDA runtime directories the launcher puts on the ranks' library path.
fn tool_command(p: &Path) -> std::process::Command {
    let mut c = std::process::Command::new(p);
    c.env_remove("LD_LIBRARY_PATH").env_remove("LD_PRELOAD");
    c
}

/// (major, minor) from the first line of `ffmpeg -version` / `ffprobe -version` ("ffprobe version 6.1.1-3ubuntu5
/// Copyright ...", "ffmpeg version n7.0.2", "ffmpeg version 7.1-static"); None for a snapshot ("N-113000-g...").
fn tool_version(first_line: &str) -> Option<(u32, u32)> {
    let v = first_line.split_whitespace().skip_while(|w| *w != "version").nth(1)?;
    let v = v.strip_prefix('n').unwrap_or(v);
    let mut parts = v.split(|c: char| !c.is_ascii_digit());
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().filter(|s| !s.is_empty()).map_or(Some(0), |s| s.parse().ok())?;
    Some((major, minor))
}

fn writable_dir(key: &str, p: &Path) -> Result<(), ConfigError> {
    std::fs::create_dir_all(p).map_err(|e| ConfigError::new(key, format!("cannot create {}: {e}", p.display())))?;
    let probe = p.join(format!(".mxh3-write-check-{}", std::process::id()));
    std::fs::write(&probe, b"").map_err(|e| ConfigError::new(key, format!("{} is not writable: {e}", p.display())))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

fn partition_dir(key: &str, root: &Path, name: &str, full: bool) -> Result<(), ConfigError> {
    let d = root.join(name);
    // the merged service takes only the Ref2VA transformer; every other component comes from FL2VA/
    let parts: &[&str] = if full {
        &["transformer", "tokenizer", "text_encoder", "video_vae", "audio_vae"]
    } else {
        &["transformer"]
    };
    for part in parts {
        if !d.join(part).is_dir() {
            return Err(ConfigError::new(key, format!(
                "{} has no {part}/: point --model-path at the MiniMaxAI/MiniMax-H3 snapshot (FL2VA/ and Ref2VA/)",
                d.display())));
        }
    }
    Ok(())
}

/// Checks the configuration against this host without touching a device or the network.
pub fn resolve(cfg: &Config, launch: &Launch) -> Result<Resolved, ConfigError> {
    let task = cfg.server.task;
    if cfg.server.port == 0 {
        return Err(ConfigError::new("server.port", "must be 1..65535"));
    }
    if cfg.server.host.parse::<std::net::IpAddr>().is_err() {
        return Err(ConfigError::new("server.host", format!("{:?} is not an IP address", cfg.server.host)));
    }
    if cfg.server.served_model_name.trim().is_empty() {
        return Err(ConfigError::new("server.served_model_name", "must not be empty"));
    }
    if task == TaskSet::All && (cfg.mxh3.mxfp8 || cfg.mxh3.fp8_attn) {
        return Err(ConfigError::new("mxh3.mxfp8",
            "mxfp8 / fp8_attn are not supported on the merged service (server.task = \"all\"); use a per-task service"));
    }
    let model_path = absolute(&launch.model_path);
    match task {
        TaskSet::Ref2va => partition_dir("model_path", &model_path, "Ref2VA", true)?,
        TaskSet::All => {
            partition_dir("model_path", &model_path, "FL2VA", true)?;
            partition_dir("model_path", &model_path, "Ref2VA", false)?;
        }
        TaskSet::T2va | TaskSet::Fl2va => partition_dir("model_path", &model_path, "FL2VA", true)?,
    }
    let ffmpeg = cfg.media.ffmpeg.clone().map(|p| absolute(&p)).or_else(|| on_path("ffmpeg"))
        .ok_or_else(|| ConfigError::new("media.ffmpeg",
            "no ffmpeg: build.sh installs the pinned one; or set media.ffmpeg"))?;
    runnable("media.ffmpeg", &ffmpeg)?;
    // ref2va reads its reference media with the host's ffprobe / ffmpeg (>= 6.0, as SGLang); t2va / fl2va never run them
    let (ffprobe, media_ffmpeg) = if task.needs_ref2va_dir() {
        let probe = media_tool("media.ffprobe", "ffprobe", cfg.media.ffprobe.as_deref())?;
        let dec = media_tool("media.media_ffmpeg", "ffmpeg", cfg.media.media_ffmpeg.as_deref())?;
        (Some(probe), Some(dec))
    } else {
        (None, None)
    };
    if task.needs_image_libs() {
        match &cfg.media.image_libs {
            Some(d) if d.is_dir() => {}
            Some(d) => return Err(ConfigError::new("media.image_libs", format!("{} is not a directory", d.display()))),
            None => return Err(ConfigError::new("media.image_libs",
                "fl2va / ref2va decode reference images with Pillow's libjpeg-turbo / libwebp: set media.image_libs")),
        }
    }
    if let Some(root) = &cfg.mxh3.local_media_root {
        if !root.is_dir() {
            return Err(ConfigError::new("mxh3.local_media_root", format!("{} is not a directory", root.display())));
        }
    }
    let mut config = cfg.clone();
    config.jobs.store_dir = absolute(&cfg.jobs.store_dir);
    config.jobs.input_dir = absolute(&cfg.jobs.input_dir);
    writable_dir("jobs.store_dir", &config.jobs.store_dir)?;
    writable_dir("jobs.input_dir", &config.jobs.input_dir)?;
    config.media.image_libs = cfg.media.image_libs.as_deref().map(absolute);
    config.mxh3.local_media_root = cfg.mxh3.local_media_root.as_deref().map(absolute);
    let run_dir = absolute(&launch.run_dir);
    if !run_dir.is_dir() {
        return Err(ConfigError::new("run_dir", format!("{} does not exist", run_dir.display())));
    }
    Ok(Resolved { config, model_path, run_dir, ffmpeg, ffprobe, media_ffmpeg })
}

/// Which rank this process is; `device` indexes the CUDA devices this process sees.
#[derive(Clone, Copy, Debug)]
pub struct Rank {
    pub rank: usize,
    pub device: usize,
}

/// Cooperative stop, triggered from SIGTERM / SIGINT by the launcher.
#[derive(Clone, Default)]
pub struct Shutdown(Arc<AtomicBool>);

impl Shutdown {
    pub fn new() -> Shutdown {
        Shutdown::default()
    }
    pub fn trigger(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    pub fn is_triggered(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
pub enum ServeError {
    Config(ConfigError),
    Load(String),
    Peer { rank: usize, message: String },
    Device(String),
    Bind(std::io::Error),
}

impl ServeError {
    pub fn exit_code(&self) -> i32 {
        match self {
            ServeError::Config(_) => 2,
            ServeError::Load(_) => 3,
            ServeError::Bind(_) => 4,
            ServeError::Peer { .. } => 5,
            ServeError::Device(_) => 6,
        }
    }
}

impl std::fmt::Display for ServeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ServeError::Config(e) => write!(f, "configuration: {e}"),
            ServeError::Load(m) => write!(f, "load: {m}"),
            ServeError::Peer { rank, message } => write!(f, "rank {rank}: {message}"),
            ServeError::Device(m) => write!(f, "device: {m}"),
            ServeError::Bind(e) => write!(f, "bind: {e}"),
        }
    }
}

impl std::error::Error for ServeError {}

/// For `inferground info`: what this build serves.
#[derive(Clone, Debug, Serialize)]
pub struct Caps {
    pub tasks: Vec<&'static str>,
    pub world: usize,
    pub merged_service: bool,
    pub api: &'static str,
}

pub fn caps() -> Caps {
    Caps { tasks: TaskSet::All.tasks().to_vec(), world: WORLD, merged_service: true, api: "sglang-0.5.23-videos" }
}

/// The rank's command line and environment, as the per-rank server reads them.
fn rank_args(r: &Resolved, rank: Rank) -> (Vec<(String, String)>, Vec<(&'static str, String)>) {
    let c = &r.config;
    let s = |p: &Path| p.to_string_lossy().into_owned();
    let b = |v: bool| if v { "1".to_string() } else { "0".to_string() };
    let task = c.server.task;
    let model = if task == TaskSet::Ref2va { r.model_path.join("Ref2VA") } else { r.model_path.join("FL2VA") };
    let mut args = vec![
        ("--rank".into(), rank.rank.to_string()),
        ("--world".into(), WORLD.to_string()),
        ("--device".into(), rank.device.to_string()),
        ("--model".into(), s(&model)),
        ("--ffmpeg".into(), s(&r.ffmpeg)),
        ("--open-prompt".into(), OPEN_PROMPT.into()),
        ("--ctl".into(), s(&r.run_dir.join("ctl.sock"))),
        ("--out".into(), s(&c.jobs.store_dir)),
        ("--served-model-name".into(), c.server.served_model_name.clone()),
        ("--host".into(), c.server.host.clone()),
    ];
    if rank.rank == 0 {
        args.push(("--port".into(), c.server.port.to_string()));
        // the product job store (without these flags rank 0 keeps the bench behaviour: a fresh --out, no limits)
        args.push(("--ttl-s".into(), c.jobs.ttl_s.to_string()));
        args.push(("--max-bytes".into(), c.jobs.max_bytes.to_string()));
        args.push(("--queue-limit".into(), c.jobs.queue_limit.to_string()));
    }
    let mut env: Vec<(&'static str, String)> = vec![
        ("MXH3_NCCL_ID_FILE", s(&r.run_dir.join("nccl_id"))),
        ("IG_MXH3_DIT", match task { TaskSet::All => "combined", TaskSet::Ref2va => "ref2va", _ => "fl2va" }.into()),
        ("IG_MXH3_FL2VA", b(task != TaskSet::T2va)),
        ("IG_MXH3_ASYNC_FINISH", b(c.mxh3.async_finish)),
        ("IG_MXH3_PREFETCH_SHARES", b(c.mxh3.ref2va_prefetch)),
        ("IG_MXH3_WARMUP", b(c.mxh3.warmup)),
        ("IG_MXH3_NUMA_BIND", b(c.mxh3.numa_bind)),
        ("IG_MXH3_MXFP8", b(c.mxh3.mxfp8)),
        ("IG_MXH3_FP8_ATTN", b(c.mxh3.fp8_attn)),
        ("IG_MXH3_SWAP_IDLE_MS", c.mxh3.swap_idle_ms.to_string()),
        // DELETE aborts a running job at the next gate of its denoise loop (same value on every rank)
        ("IG_MXH3_ABORT_GATE_STEPS", ABORT_GATE_STEPS.to_string()),
        ("IG_MXH3_REMOTE_MEDIA", b(c.mxh3.remote_media)),
    ];
    // As SGLang's diffusion launcher (multimodal_gen/runtime/launch_server.py): NCCL NVLS off unless the caller set
    // NCCL_NVLS_ENABLE (SGLang's --enable-nccl-nvls defaults to false). With NVLS on the collectives reduce in another
    // order and fl2va / ref2va outputs are no longer byte-identical to SGLang's.
    if std::env::var_os("NCCL_NVLS_ENABLE").is_none() {
        env.push(("NCCL_NVLS_ENABLE", "0".into()));
    }
    if task == TaskSet::All {
        env.push(("IG_MXH3_REF2VA_MODEL", s(&r.model_path.join("Ref2VA"))));
    }
    if task.needs_ref2va_dir() {
        env.push(("IG_MXH3_REF2VA_WORKDIR", s(&c.jobs.input_dir)));
    }
    if let Some(d) = &c.media.image_libs {
        env.push(("IG_MXH3_PILLOW_LIBS", s(d)));
    }
    // the ref2va media tools the launcher resolved (sgl_ref2va::ENV_FFPROBE / ENV_MEDIA_FFMPEG)
    if let Some(p) = &r.ffprobe {
        env.push(("IG_MXH3_FFPROBE", s(p)));
    }
    if let Some(p) = &r.media_ffmpeg {
        env.push(("IG_MXH3_MEDIA_FFMPEG", s(p)));
    }
    if let Some(d) = &c.mxh3.local_media_root {
        env.push(("IG_MXH3_LOCAL_MEDIA_ROOT", s(d)));
    }
    (args, env)
}

/// Runs one rank until shutdown or a fatal error. Blocks; `Ok(())` only after a requested shutdown.
///
/// Call it first thing in the rank's process, before any other thread starts: the per-rank server
/// still reads part of its configuration from the process environment, which this sets.
#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub fn run_rank(r: &Resolved, rank: Rank, stop: &Shutdown) -> Result<(), ServeError> {
    if rank.rank >= WORLD {
        return Err(ServeError::Config(ConfigError::new("rank", format!("{} is not below {WORLD}", rank.rank))));
    }
    let (args, env) = rank_args(r, rank);
    for (k, v) in &env {
        std::env::set_var(k, v);
    }
    // set here, after exec: /proc/<pid>/environ does not show these, so log what the rank runs with
    let line: Vec<String> = env.iter().map(|(k, v)| format!("{k}={v}")).collect();
    eprintln!("RANK_ENV rank={} {}", rank.rank, line.join(" "));
    let get = move |flag: &str| args.iter().find(|(k, _)| k == flag).map(|(_, v)| v.clone());
    rank::run(&get, stop)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_round_trip_through_toml_json() {
        let c = Config::default();
        assert_eq!(c.server.task, TaskSet::All);
        assert_eq!(c.jobs.queue_limit, 256);
        let j = serde_json::to_string(&c).unwrap();
        assert_eq!(serde_json::from_str::<Config>(&j).unwrap(), c);
    }

    #[test]
    fn unknown_keys_and_tasks_are_refused() {
        assert!(serde_json::from_str::<Config>(r#"{"jobs": {"ttl": 1}}"#).is_err());
        assert!(serde_json::from_str::<Config>(r#"{"server": {"task": "i2v"}}"#).is_err());
        let c: Config = serde_json::from_str(r#"{"server": {"task": "ref2va"}, "jobs": {"ttl_s": 0}}"#).unwrap();
        assert_eq!((c.server.task, c.jobs.ttl_s, c.jobs.queue_limit), (TaskSet::Ref2va, 0, 256));
    }

    #[test]
    fn merged_service_refuses_quantized_options() {
        let mut c = Config::default();
        c.mxh3.mxfp8 = true;
        let t = std::env::temp_dir().join(format!("mxh3-serve-test-{}", std::process::id()));
        std::fs::create_dir_all(&t).unwrap();
        let e = resolve(&c, &Launch { model_path: t.clone(), run_dir: t.clone() }).unwrap_err();
        assert_eq!(e.key, "mxh3.mxfp8");
        let _ = std::fs::remove_dir_all(&t);
    }

    /// A fake media tool printing `first_line` for -version.
    fn fake_tool(dir: &Path, name: &str, first_line: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join(name);
        std::fs::write(&p, format!("#!/bin/sh\necho '{first_line}'\n")).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
        p
    }

    /// A weights tree, output encoder and Pillow libs dir that pass `resolve` up to the media checks.
    fn media_fixture(tag: &str) -> (PathBuf, Config) {
        let t = std::env::temp_dir().join(format!("mxh3-media-{tag}-{}", std::process::id()));
        for part in ["transformer", "tokenizer", "text_encoder", "video_vae", "audio_vae"] {
            std::fs::create_dir_all(t.join("w/FL2VA").join(part)).unwrap();
            std::fs::create_dir_all(t.join("w/Ref2VA").join(part)).unwrap();
        }
        std::fs::create_dir_all(t.join("libs")).unwrap();
        std::fs::create_dir_all(t.join("run")).unwrap();
        let mut c = Config::default();
        c.media.ffmpeg = Some(fake_tool(&t, "enc-ffmpeg", "ffmpeg version 4.2.2-static"));
        c.media.image_libs = Some(t.join("libs"));
        c.jobs.store_dir = t.join("out");
        c.jobs.input_dir = t.join("in");
        (t, c)
    }

    #[test]
    fn media_tool_versions() {
        assert_eq!(tool_version("ffprobe version 6.1.1-3ubuntu5 Copyright (c) 2007-2023"), Some((6, 1)));
        assert_eq!(tool_version("ffmpeg version n7.0.2 Copyright"), Some((7, 0)));
        assert_eq!(tool_version("ffmpeg version 7.1-static https://johnvansickle.com"), Some((7, 1)));
        assert_eq!(tool_version("ffmpeg version 6 Copyright"), Some((6, 0)));
        assert_eq!(tool_version("ffmpeg version 5.1.6-0+deb12u1 Copyright"), Some((5, 1)));
        assert_eq!(tool_version("ffmpeg version 4.4.2-0ubuntu0.22.04.1"), Some((4, 4)));
        assert_eq!(tool_version("ffmpeg version N-113000-g0123abcd"), None);
        assert_eq!(tool_version(""), None);
        let c = tool_command(Path::new("/usr/bin/ffprobe"));
        let removed: Vec<_> = c.get_envs().filter(|(_, v)| v.is_none()).map(|(k, _)| k.to_owned()).collect();
        assert!(removed.iter().any(|k| k == "LD_LIBRARY_PATH") && removed.iter().any(|k| k == "LD_PRELOAD"));
    }

    #[test]
    fn ref2va_media_tools_are_checked_for_all_and_ref2va_only() {
        let (t, base) = media_fixture("tasks");
        let launch = Launch { model_path: t.join("w"), run_dir: t.join("run") };
        let good_probe = fake_tool(&t, "ffprobe6", "ffprobe version 6.1.1-3ubuntu5 Copyright");
        let good_ff = fake_tool(&t, "ffmpeg7", "ffmpeg version n7.0.2 Copyright");
        let old_probe = fake_tool(&t, "ffprobe5", "ffprobe version 5.1.6-0+deb12u1 Copyright");
        let snapshot = fake_tool(&t, "ffmpegN", "ffmpeg version N-113000-g0123abcd");
        let missing = t.join("no-such-ffprobe");
        // t2va / fl2va: no check at all, even with tools that would fail it
        for task in [TaskSet::T2va, TaskSet::Fl2va] {
            let mut c = base.clone();
            c.server.task = task;
            c.media.ffprobe = Some(missing.clone());
            c.media.media_ffmpeg = Some(old_probe.clone());
            let r = resolve(&c, &launch).unwrap();
            assert_eq!((r.ffprobe.clone(), r.media_ffmpeg.clone()), (None, None));
            let (_, e) = rank_args(&r, Rank { rank: 0, device: 0 });
            assert!(e.iter().all(|(k, _)| *k != "IG_MXH3_FFPROBE" && *k != "IG_MXH3_MEDIA_FFMPEG"));
        }
        for task in [TaskSet::All, TaskSet::Ref2va] {
            let with = |probe: &Path, ff: &Path| {
                let mut c = base.clone();
                c.server.task = task;
                c.media.ffprobe = Some(probe.to_path_buf());
                c.media.media_ffmpeg = Some(ff.to_path_buf());
                resolve(&c, &launch)
            };
            // the configured tools reach every rank
            let r = with(&good_probe, &good_ff).unwrap();
            let (_, e) = rank_args(&r, Rank { rank: 5, device: 5 });
            let env = |k: &str| e.iter().find(|(x, _)| *x == k).map(|(_, v)| v.clone());
            assert_eq!(env("IG_MXH3_FFPROBE"), Some(good_probe.to_string_lossy().to_string()));
            assert_eq!(env("IG_MXH3_MEDIA_FFMPEG"), Some(good_ff.to_string_lossy().to_string()));
            // missing, too old or unversioned: a start-up error naming the setting
            let e = with(&missing, &good_ff).unwrap_err();
            assert_eq!(e.key, "media.ffprobe");
            let e = with(&old_probe, &good_ff).unwrap_err();
            assert_eq!(e.key, "media.ffprobe");
            assert!(e.to_string().contains("5.1") && e.to_string().contains(">= 6.0"), "{e}");
            let e = with(&good_probe, &snapshot).unwrap_err();
            assert_eq!(e.key, "media.media_ffmpeg");
            assert!(e.to_string().contains(">= 6.0"), "{e}");
        }
        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn rank_args_follow_the_task() {
        let c = Config::default();
        let r = Resolved {
            config: c, model_path: "/w".into(), run_dir: "/r".into(), ffmpeg: "/f".into(),
            ffprobe: None, media_ffmpeg: None,
        };
        let (a, e) = rank_args(&r, Rank { rank: 0, device: 0 });
        let get = |k: &str| a.iter().find(|(x, _)| x == k).map(|(_, v)| v.as_str());
        let env = |k: &str| e.iter().find(|(x, _)| *x == k).map(|(_, v)| v.as_str());
        assert_eq!(get("--model"), Some("/w/FL2VA"));
        assert_eq!(get("--port"), Some("30000"));
        assert_eq!(env("IG_MXH3_DIT"), Some("combined"));
        assert_eq!(env("IG_MXH3_REF2VA_MODEL"), Some("/w/Ref2VA"));
        assert_eq!(env("MXH3_NCCL_ID_FILE"), Some("/r/nccl_id"));
        // SGLang's default: NVLS off (the test environment does not set NCCL_NVLS_ENABLE)
        if std::env::var_os("NCCL_NVLS_ENABLE").is_none() {
            assert_eq!(env("NCCL_NVLS_ENABLE"), Some("0"));
        }
        let (a1, _) = rank_args(&r, Rank { rank: 3, device: 3 });
        assert!(a1.iter().all(|(k, _)| k != "--port"));
        let mut r2 = r.clone();
        r2.config.server.task = TaskSet::Ref2va;
        let (a2, e2) = rank_args(&r2, Rank { rank: 0, device: 0 });
        assert!(a2.iter().any(|(k, v)| k == "--model" && v == "/w/Ref2VA"));
        assert!(e2.iter().any(|(k, v)| *k == "IG_MXH3_DIT" && v == "ref2va"));
        assert!(e2.iter().all(|(k, _)| *k != "IG_MXH3_REF2VA_MODEL"));
    }
}
