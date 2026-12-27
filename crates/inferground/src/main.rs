//! `inferground`: one binary per (model, hardware) pair, both chosen at compile
//! time. Subcommands: `serve`, `prepare`, `info`, and the hidden
//! `worker` that `serve` re-executes once per GPU.

mod config;
mod select;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use inferground_backend::prepare::{ensure_prepared, hash_file, CacheDir, ManifestBinary, PrepareOptions, Prepared};
use inferground_backend::{
    BuildInfo, CacheSpec, ConfigTable, GpuSet, LaunchSpec, ModelBackend, Prepare, WeightsInfo, WorkerArgs,
};
use inferground_server::frontend::{self, ExitReason, ServeOptions};

use crate::config::{CommonArgs, FileConfig, ServeArgs};
use crate::select::{Selected, HW, HW_GPUS, MODEL};

#[derive(Parser)]
#[command(name = "inferground", version, about = about(), disable_help_subcommand = true)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

fn about() -> String {
    format!("InferGround inference server (model {MODEL}, hardware {}, built from {})", HW.0, env!("IG_GIT_SHA"))
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the OpenAI/Anthropic compatible server (prepares artifacts first if needed).
    Serve(Box<ServeArgs>),
    /// Build the runtime artifacts for a weights directory without serving.
    Prepare(PrepareArgs),
    /// Print the compiled-in model, hardware, arch, git sha and artifact status.
    Info(InfoArgs),
    /// Internal: one worker process per GPU, started by `serve`.
    #[command(hide = true)]
    Worker(WorkerCli),
}

#[derive(Args)]
struct PrepareArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Rebuild every artifact even if it verifies.
    #[arg(long)]
    force: bool,
    /// Skip the runtime-tuning (R-class) steps.
    #[arg(long)]
    skip_tuning: bool,
    /// List the artifacts, their state and the disk space needed; build nothing.
    #[arg(long)]
    plan: bool,
}

#[derive(Args)]
struct InfoArgs {
    /// Also check the artifacts for this weights directory.
    #[arg(long, env = "INFERGROUND_MODEL_PATH")]
    model_path: Option<PathBuf>,
    /// Cache directory to check [default: ~/.cache/inferground].
    #[arg(long, env = "INFERGROUND_CACHE_DIR")]
    cache_dir: Option<PathBuf>,
    /// Print JSON.
    #[arg(long)]
    json: bool,
    /// Exit non-zero when a compiled-in capability differs from the model's
    /// build-check.toml (the official build's values).
    #[arg(long)]
    check: bool,
}

#[derive(Args)]
struct WorkerCli {
    #[arg(long)]
    rank: u16,
    #[arg(long)]
    world: u16,
    #[arg(long)]
    ipc: String,
    #[arg(long)]
    payload: String,
}

fn main() -> ExitCode {
    // Workers are named after the compiled-in model (`<model>-worker`): the spawn
    // sets it as argv[0], `inferground worker` as its process name. The front end
    // keeps its own name.
    inferground_backend::worker::set_worker_name(MODEL);
    let cli = Cli::parse();
    let r = match cli.cmd {
        Cmd::Serve(a) => cmd_serve(*a),
        Cmd::Prepare(a) => cmd_prepare(a).map(|_| ExitCode::SUCCESS),
        Cmd::Info(a) => cmd_info(a).map(|_| ExitCode::SUCCESS),
        Cmd::Worker(w) => cmd_worker(w),
    };
    match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("inferground: error: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn build_info() -> BuildInfo {
    let mut b = Selected::build_info();
    if b.hw.is_empty() {
        b.hw = HW.0.to_string();
    }
    b
}

fn exe_path() -> Result<PathBuf> {
    std::env::current_exe().context("locate the running executable")
}

fn binary_identity() -> Result<ManifestBinary> {
    let exe = exe_path()?;
    Ok(ManifestBinary {
        sha256: hash_file(&exe)?,
        git_sha: env!("IG_GIT_SHA").into(),
        kernel_stamp: build_info().kernel_stamp,
    })
}

/// The model's `build-check.toml`, compiled in by build.rs (empty when the
/// model has none).
const BUILD_CHECK: &str = include_str!(concat!(env!("OUT_DIR"), "/build-check.toml"));

/// Compiled-in capabilities against the `[caps]` table of `check_toml`: the
/// capabilities as a JSON object, and one line per expected value that differs
/// (a missing capability included).
fn caps_check(check_toml: &str, caps: &[(String, String)]) -> Result<(serde_json::Value, Vec<String>)> {
    let doc: toml::Table = toml::from_str(check_toml).context("build-check.toml compiled into this binary")?;
    let want = match doc.get("caps") {
        None => toml::Table::new(),
        Some(toml::Value::Table(t)) => t.clone(),
        Some(_) => bail!("build-check.toml: [caps] must be a table"),
    };
    let got: serde_json::Map<String, serde_json::Value> =
        caps.iter().map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone()))).collect();
    let mut diffs = Vec::new();
    for (name, value) in &want {
        let toml::Value::String(want) = value else {
            bail!("build-check.toml: [caps] {name} must be a string");
        };
        match got.get(name).and_then(|v| v.as_str()) {
            Some(have) if have == want => {}
            Some(have) => diffs.push(format!("{name} = {have:?}, the official build has {want:?}")),
            None => diffs.push(format!("{name} not compiled in, the official build has {want:?}")),
        }
    }
    Ok((serde_json::Value::Object(got), diffs))
}

fn build_caps() -> Result<(serde_json::Value, Vec<String>)> {
    let mut caps = Selected::build_caps();
    // The frontend's JPEG and WebP decoders (libjpeg-turbo, libwebp; linked when the build
    // had their sources): a model whose build-check.toml lists one refuses a release binary
    // without it.
    caps.push(("image_jpeg".into(), inferground_image::JPEG_LINKED.to_string()));
    caps.push(("image_webp".into(), inferground_image::WEBP_LINKED.to_string()));
    caps_check(BUILD_CHECK, &caps)
}

/// Code (K-class) artifacts live next to the binary in
/// `<exe_dir>/inferground-kernels/`, not in the cache directory, and must carry
/// the stamp the binary was built with; a mismatch fails loudly at startup.
fn check_kernel_dir(info: &BuildInfo) -> Result<()> {
    if info.kernel_stamp.is_empty() || info.kernel_stamp == "none" {
        return Ok(());
    }
    let exe = exe_path()?;
    let dir = exe.parent().context("executable has no directory")?.join("inferground-kernels");
    let stamp_file = dir.join("STAMP");
    let found = std::fs::read_to_string(&stamp_file)
        .with_context(|| format!("{} missing; rebuild with ./build.sh or cargo build", stamp_file.display()))?;
    if found.trim() != info.kernel_stamp {
        bail!(
            "kernel artifacts in {} have stamp {} but this binary expects {}; rebuild",
            dir.display(),
            found.trim(),
            info.kernel_stamp
        );
    }
    Ok(())
}

/// Status of `<exe_dir>/inferground-kernels/` for `inferground info`: the K-class
/// stamp, the kernel directories a complete install has (`groups`: the
/// kernel destinations of the model's kernels.toml, see build.rs
/// `kernel_dirs`, then [`ModelBackend::kernel_dirs`]), and the pinned
/// runtime components listed in `runtime/MANIFEST.json` (`{"components":
/// [{"name", "version", "sha256", "path"}]}`, written by the build script),
/// each checked for presence. A matching stamp alone does not prove the
/// install is complete: with a group missing `stamp_state` is `incomplete`
/// and `missing_groups` names them.
fn kernel_dir_status(info: &BuildInfo) -> serde_json::Value {
    let Some(dir) = exe_path().ok().and_then(|e| e.parent().map(|d| d.join("inferground-kernels"))) else {
        return serde_json::json!({"state": "unknown"});
    };
    let stamp = std::fs::read_to_string(dir.join("STAMP")).ok().map(|s| s.trim().to_string());
    let stamp_state = match (&stamp, info.kernel_stamp.as_str()) {
        (_, "" | "none") => "not required",
        (None, _) => "missing",
        (Some(s), want) if s == want => "ok",
        (Some(_), _) => "mismatch",
    };
    let runtime = dir.join("runtime");
    let components = match std::fs::read_to_string(runtime.join("MANIFEST.json")) {
        Err(_) => serde_json::json!("no runtime manifest"),
        Ok(text) => match serde_json::from_str::<serde_json::Value>(&text) {
            Err(e) => serde_json::json!(format!("corrupt runtime manifest: {e}")),
            Ok(m) => serde_json::Value::Array(
                m.get("components")
                    .and_then(|c| c.as_array())
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|mut c| {
                        let present = c
                            .get("path")
                            .and_then(|p| p.as_str())
                            .map(|p| runtime.join(p).exists())
                            .unwrap_or(false);
                        c["present"] = serde_json::json!(present);
                        c
                    })
                    .collect(),
            ),
        },
    };
    let wanted = env!("IG_KERNEL_DIRS").split(':').map(str::to_string).chain(Selected::kernel_dirs());
    let (groups, missing) = kernel_groups(&dir, wanted);
    let stamp_state = if stamp_state == "ok" && !missing.is_empty() { "incomplete" } else { stamp_state };
    let rpath: Vec<&str> = env!("IG_RUNTIME_RPATH").split(':').filter(|p| !p.is_empty()).collect();
    serde_json::json!({
        "dir": dir,
        "stamp": stamp,
        "stamp_state": stamp_state,
        "groups": groups,
        "missing_groups": missing,
        "runtime": components,
        "rpath": rpath,
    })
}

/// Entries of an `LD_LIBRARY_PATH` value that hold CUDA or NCCL runtime
/// libraries (libcudart, libcublas*, libnccl, libcudnn*), which a dynamic
/// lookup would try before a library's own RUNPATH.
fn cuda_library_dirs(value: &std::ffi::OsStr) -> Vec<String> {
    const PREFIXES: [&str; 4] = ["libcudart.so", "libcublas", "libnccl.so", "libcudnn"];
    std::env::split_paths(value)
        .filter(|dir| !dir.as_os_str().is_empty())
        .filter(|dir| {
            std::fs::read_dir(dir).is_ok_and(|entries| {
                entries.flatten().any(|e| {
                    let name = e.file_name();
                    let name = name.to_string_lossy();
                    PREFIXES.iter().any(|p| name.starts_with(p)) && name.contains(".so")
                })
            })
        })
        .map(|dir| dir.display().to_string())
        .collect()
}

/// The kernel directories `wanted` under `dir`, first occurrence wins, each
/// with its presence, and the missing ones. Empty, absolute and `..` paths
/// are dropped: a group lives inside the kernel directory.
fn kernel_groups(dir: &Path, wanted: impl IntoIterator<Item = String>) -> (Vec<serde_json::Value>, Vec<String>) {
    let mut seen = Vec::new();
    for d in wanted {
        let p = Path::new(&d);
        let inside = !d.is_empty()
            && p.is_relative()
            && p.components().all(|c| matches!(c, std::path::Component::Normal(_)));
        if inside && !seen.contains(&d) {
            seen.push(d);
        }
    }
    let missing: Vec<String> = seen.iter().filter(|d| !dir.join(d).is_dir()).cloned().collect();
    let groups = seen.iter().map(|d| serde_json::json!({"dir": d, "present": !missing.contains(d)})).collect();
    (groups, missing)
}

fn require_model_path(cli: &Option<PathBuf>, file: &FileConfig) -> Result<PathBuf> {
    cli.clone()
        .or(file.model_path()?)
        .context("--model-path is required (official weights directory)")
}

fn progress_line(s: &str) {
    eprintln!("inferground: {s}");
}

fn run_prepare(
    weights: &WeightsInfo,
    cache_dir: PathBuf,
    wait: Duration,
    auto: bool,
    force: bool,
    skip_tuning: bool,
    full_verify: bool,
) -> Result<Prepared> {
    let mut progress = progress_line;
    let mut opts = PrepareOptions {
        cache: CacheDir::new(cache_dir),
        auto_prepare: auto,
        force,
        skip_runtime_tuning: skip_tuning,
        lock_wait: wait,
        gpus: GpuSet((0..HW_GPUS).collect()),
        full_verify,
        binary: binary_identity()?,
        progress: &mut progress,
    };
    ensure_prepared::<Selected>(&build_info().model, HW, weights, &mut opts)
}

fn cmd_prepare(a: PrepareArgs) -> Result<()> {
    let file = FileConfig::load(a.common.config.as_deref())?;
    let path = require_model_path(&a.common.model_path, &file)?;
    let weights = WeightsInfo::open(&path)?;
    Selected::profile(&weights)?;
    check_kernel_dir(&build_info())?;
    let cache = a.common.cache_dir.clone().or(file.cache_dir()?).unwrap_or_else(CacheDir::default_root);
    let wait = a.common.prepare_wait.or(file.prepare_wait()?).unwrap_or(Duration::from_secs(7200));
    if a.plan {
        let (dir, rows, need, free) =
            inferground_backend::prepare::plan_status::<Selected>(HW, &weights, &CacheDir::new(cache.clone()))?;
        println!("artifacts: {}", dir.display());
        for r in &rows {
            println!(
                "  {:<32} class {:?}  ~{} MiB  ~{} s  {}{}",
                r.spec.name,
                r.spec.class,
                r.spec.est_bytes >> 20,
                r.spec.est_seconds,
                r.state,
                if r.spec.needs_gpu { "  (uses GPUs)" } else { "" }
            );
        }
        let free = free.map(|f| format!("{} GiB free", f >> 30)).unwrap_or_else(|| "free space unknown".into());
        println!("to build: ~{} GiB ({free})", need >> 30);
        return Ok(());
    }
    let p = run_prepare(&weights, cache, wait, true, a.force, a.skip_tuning, a.common.verify_artifacts == "full")?;
    println!(
        "{} {} ({} artifacts, {})",
        if p.built { "prepared" } else { "up to date:" },
        p.dir.display(),
        p.manifest.artifacts.len(),
        if p.built { format!("{} s", p.manifest.prepare_seconds) } else { "verified".into() }
    );
    Ok(())
}

fn cmd_info(a: InfoArgs) -> Result<()> {
    let info = build_info();
    let mut out = serde_json::json!({
        "model": info.model,
        "hw": info.hw,
        "cuda_arch": info.cuda_arch,
        "kernel_stamp": info.kernel_stamp,
        "git_sha": env!("IG_GIT_SHA"),
        "git_sha_source": env!("IG_GIT_SHA_SOURCE"),
        "version": env!("CARGO_PKG_VERSION"),
        "profile": env!("IG_BUILD_PROFILE"),
        "target": env!("IG_RUSTC_TARGET"),
        "deps": info.deps.iter().map(|(k, v)| serde_json::json!({"name": k, "version": v})).collect::<Vec<_>>(),
    });
    let (caps, cap_diffs) = build_caps()?;
    out["caps"] = caps;
    out["caps_check"] = serde_json::json!({
        "state": if BUILD_CHECK.trim().is_empty() { "no build-check.toml" } else if cap_diffs.is_empty() { "ok" } else { "differs" },
        "differences": cap_diffs,
    });
    out["kernels"] = kernel_dir_status(&info);
    let cuda_dirs = std::env::var_os("LD_LIBRARY_PATH").map(|v| cuda_library_dirs(&v)).unwrap_or_default();
    if !cuda_dirs.is_empty() {
        out["ld_library_path_cuda_dirs"] = serde_json::json!(cuda_dirs);
        eprintln!(
            "warning: LD_LIBRARY_PATH lists CUDA libraries ({}). This binary still loads the pinned copies \
             under inferground-kernels, but a bundled library that carries a RUNPATH, and any other program \
             started from this shell, can pick these instead.",
            cuda_dirs.join(", ")
        );
    }
    out["default_config"] = serde_json::json!(Selected::default_config());
    if let Some(path) = &a.model_path {
        let weights = WeightsInfo::open(path)?;
        let cache = CacheDir::new(a.cache_dir.clone().unwrap_or_else(CacheDir::default_root));
        let key = <Selected as Prepare>::artifact_key(&weights, HW);
        let dir = cache.artifact_dir(&key);
        let plan = <Selected as Prepare>::plan(&weights)?;
        let status = match std::fs::read_to_string(dir.join("manifest.json")) {
            Err(_) => serde_json::json!({"state": "missing"}),
            Ok(text) => match serde_json::from_str::<inferground_backend::Manifest>(&text) {
                Err(e) => serde_json::json!({"state": "corrupt", "error": e.to_string()}),
                Ok(m) => {
                    let issues = <Selected as Prepare>::verify(&plan, &m, &dir);
                    serde_json::json!({
                        "state": if issues.is_empty() { "ready" } else { "incomplete" },
                        "issues": issues.iter().map(|i| format!("{}: {:?}", i.name, i.kind)).collect::<Vec<_>>(),
                    })
                }
            },
        };
        out["weights"] = serde_json::json!({
            "path": weights.path,
            "architecture": weights.architecture(),
            "manifest_sha256": weights.manifest_sha256,
            "files": weights.files,
        });
        out["artifacts"] = serde_json::json!({"dir": dir, "status": status});
    }
    if a.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        for (k, v) in out.as_object().expect("object") {
            match v {
                serde_json::Value::String(s) => println!("{k:<13} {s}"),
                other => println!("{k:<13} {other}"),
            }
        }
    }
    if a.check && !cap_diffs.is_empty() {
        bail!("this binary differs from the official build: {}", cap_diffs.join("; "));
    }
    Ok(())
}

fn cmd_worker(w: WorkerCli) -> Result<ExitCode> {
    inferground_backend::worker::worker_init()?;
    Selected::worker_main(WorkerArgs { rank: w.rank, world: w.world, ipc: w.ipc, payload: w.payload })
}

// glibc malloc settings of the serving process. Its HTTP threads (one per CPU)
// and image-preprocessing threads (up to 512) each get an arena, and glibc's
// dynamic mmap threshold (up to 32 MiB) moves frame-sized buffers into those
// arenas, which keep them after free: the front end of an image model grows by
// gigabytes. A fixed threshold (setting it turns the dynamic one off) gives such
// buffers back on free, at the cost of page faults on every large allocation.
// The values follow CPU A/B runs of both image models: the threshold alone keeps
// their front ends bounded; an arena limit adds nothing there and would change
// the text models' allocation, and periodic trimming does not lower the peak.
/// Allocations of at least this many bytes are mmapped (and unmapped on free);
/// None keeps glibc's dynamic threshold.
const MALLOC_MMAP_THRESHOLD: Option<i32> = Some(4 << 20);
/// At most this many malloc arenas; None keeps glibc's limit.
const MALLOC_ARENA_MAX: Option<i32> = None;
/// Time between `malloc_trim(0)` calls, which return free pages of every arena
/// to the system; None for none.
const MALLOC_TRIM_EVERY: Option<Duration> = None;

/// Apply the malloc settings above. Must run before the serving process starts
/// any thread: an arena limit does not reach arenas that already exist. Workers
/// are exec'd afresh and keep glibc's defaults (an environment variable such as
/// MALLOC_ARENA_MAX would reach them too).
fn tune_malloc() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        for (param, value, what) in [
            (libc::M_MMAP_THRESHOLD, MALLOC_MMAP_THRESHOLD, "M_MMAP_THRESHOLD"),
            (libc::M_ARENA_MAX, MALLOC_ARENA_MAX, "M_ARENA_MAX"),
        ] {
            let Some(value) = value else { continue };
            // SAFETY: mallopt takes two integers and changes allocator settings only.
            if unsafe { libc::mallopt(param, value) } != 1 {
                eprintln!("inferground: warning: mallopt({what}, {value}) failed");
            }
        }
        if let Some(every) = MALLOC_TRIM_EVERY {
            let spawned = std::thread::Builder::new().name("malloc-trim".into()).spawn(move || loop {
                std::thread::sleep(every);
                // SAFETY: malloc_trim only returns free memory to the system.
                unsafe { libc::malloc_trim(0) };
            });
            if let Err(e) = spawned {
                eprintln!("inferground: warning: no malloc-trim thread: {e}");
            }
        }
    }
}

/// The scheduler table handed to `launch`: the merged table plus the reserved
/// keys saying where the host tier size came from (`LaunchSpec::host_tier_origin`).
fn launch_sched(sched: &ConfigTable, t: &config::HostTier) -> ConfigTable {
    let mut s = sched.clone();
    s.insert(inferground_backend::HOST_TIER_SOURCE_KEY.into(), t.source.as_str().into());
    if let Some(v) = t.available {
        s.insert(inferground_backend::HOST_TIER_AVAILABLE_KEY.into(), v.into());
    }
    if let Some(v) = t.reserve {
        s.insert(inferground_backend::HOST_TIER_RESERVE_KEY.into(), v.into());
    }
    s
}

/// The start-up line naming the host-memory KV tier size the front end asks
/// for (each rank logs what it actually pinned).
fn host_tier_line(t: &config::HostTier) -> String {
    match (&t.off_reason, t.available, t.reserve) {
        (Some(reason), _, _) => format!("host KV tier off ({reason})"),
        (None, Some(available), Some(reserve)) => format!(
            "host KV tier {} bytes (source auto: available {available}, reserve {reserve})",
            t.bytes
        ),
        (None, _, _) => format!("host KV tier {} bytes (source {})", t.bytes, t.source.as_str()),
    }
}

/// Lower the deployment's `max_model_len` to the length the backend serves
/// (`ModelBackend::served_max_model_len`), never raising it; the start-up line saying
/// so when it was lowered.
fn lower_to_served(max_model_len: &mut u32, served: u32) -> Result<Option<String>> {
    if served == 0 {
        anyhow::bail!("the backend serves no length for this configuration (max_model_len {max_model_len})");
    }
    if served >= *max_model_len {
        return Ok(None);
    }
    let line = format!(
        "max_model_len lowered from {max_model_len} to {served}, the longest length this configuration serves"
    );
    *max_model_len = served;
    Ok(Some(line))
}

fn cmd_serve(a: ServeArgs) -> Result<ExitCode> {
    tune_malloc();
    // The user's --config overrides the compiled-in model x hardware
    // defaults key by key; CLI and INFERGROUND_* variables override both.
    let file = FileConfig::load(a.common.config.as_deref())?
        .over(FileConfig::builtin(Selected::default_config()).context("compiled-in default config")?);
    let path = require_model_path(&a.common.model_path, &file)?;
    let weights = WeightsInfo::open(&path)?;
    let profile = Selected::profile(&weights)?;
    let mut cfg = config::resolve_with(
        &a,
        &file,
        &profile,
        &|sched| Selected::max_model_len_limit(&profile, sched),
        Selected::host_memory_reserve(),
        &inferground_cache::host_size::read_host_memory,
    )?;
    Selected::validate_config(&cfg.sched).map_err(|e| anyhow::anyhow!("invalid configuration: {e}"))?;
    // Every report of the length (print-config, launch, the HTTP server) uses what the
    // backend serves for this configuration.
    let served_len = Selected::served_max_model_len(&cfg.sched, cfg.max_model_len);
    let lowered_len_line = lower_to_served(&mut cfg.max_model_len, served_len)?;
    // What the backend picks at start for keys that default to "pick" (the value in effect).
    let derived = Selected::derived_config(&cfg.sched, cfg.max_model_len);
    let cache = CacheSpec {
        host_bytes: cfg.kv_host_cache_bytes,
        disk_dir: cfg.kv_disk_cache_dir.clone(),
        disk_bytes: cfg.kv_disk_cache_bytes,
    };
    // What the model builds of the requested tiers (empty: the model does not say).
    let cache_tiers = Selected::cache_tiers(&cfg.sched, cfg.max_model_len, &cache);
    if a.print_config {
        let v = serde_json::json!({
            "model": Selected::build_info().model,
            "hw": HW.0,
            "model_path": weights.path,
            "cache_dir": cfg.cache_dir,
            "prepare_wait_s": cfg.prepare_wait.as_secs(),
            "host": cfg.host,
            "port": cfg.port,
            "served_model_name": cfg.served_model_name,
            "api_key_set": cfg.api_key.is_some(),
            "max_model_len": cfg.max_model_len,
            // The model's upper bound for this scheduler table; max_model_len is the
            // deployment's value (CLI, --config, else the built-in default config, else this).
            "max_model_len_limit": cfg.max_model_len_limit,
            "max_queued_requests": cfg.max_queued_requests,
            "kv_host_cache_bytes": cfg.kv_host_cache_bytes,
            "kv_host_cache_source": cfg.host_tier.source.as_str(),
            "kv_host_cache_available": cfg.host_tier.available,
            "kv_host_cache_reserve": cfg.host_tier.reserve,
            "kv_host_cache_off_reason": cfg.host_tier.off_reason,
            "kv_disk_cache_dir": cfg.kv_disk_cache_dir,
            "kv_disk_cache_bytes": cfg.kv_disk_cache_bytes,
            "enable_metrics": cfg.enable_metrics,
            "metrics_compat": cfg.metrics_compat.names(),
            "tokenize_cache_bytes": cfg.tokenize_cache_bytes,
            "log_requests": cfg.log_requests,
            "shutdown_timeout_s": cfg.shutdown_timeout.as_secs_f64(),
            "auto_prepare": cfg.auto_prepare,
            "warmup": cfg.warmup,
            "scheduler": cfg.scheduler_shown(),
            "router": cfg.router_shown(),
            "derived": derived,
            "cache_tiers": cache_tiers,
            "caps": build_caps()?.0,
        });
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(ExitCode::SUCCESS);
    }
    let info = build_info();
    check_kernel_dir(&info)?;
    // A release binary that lacks what the official build compiles in (built
    // around build.sh, say) would serve, slower or failing on the first
    // request; refuse here instead. Other profiles are test builds.
    let (_, cap_diffs) = build_caps()?;
    if !cap_diffs.is_empty() {
        if env!("IG_BUILD_PROFILE") == "release" {
            bail!(
                "this release binary differs from the official build ({}); build it with ./build.sh",
                cap_diffs.join("; ")
            );
        }
        progress_line(&format!("warning: not the official build: {}", cap_diffs.join("; ")));
    }
    // Fail on the port before spending minutes on prepare and load.
    let listener = frontend::bind(&cfg.host, cfg.port)?;

    let prepared = run_prepare(&weights, cfg.cache_dir.clone(), cfg.prepare_wait, cfg.auto_prepare, false, false, a.common.verify_artifacts == "full")?;
    let format = frontend::load_format_for::<Selected>(&profile, &weights)?;

    let spec = LaunchSpec {
        weights: weights.clone(),
        profile: profile.clone(),
        artifacts_dir: prepared.dir.clone(),
        sched: launch_sched(&cfg.sched, &cfg.host_tier),
        max_model_len: cfg.max_model_len,
        max_queued_requests: cfg.max_queued_requests,
        cache,
        worker_exe: worker_exe()?,
    };
    if let Some(line) = &lowered_len_line {
        eprintln!("inferground: {line}");
    }
    eprintln!("inferground: {}", host_tier_line(&cfg.host_tier));
    eprintln!(
        "inferground: launching {} on {} (weights {}, artifacts {})",
        info.model,
        info.hw,
        weights.path.display(),
        prepared.dir.display()
    );
    // Launch on the main thread: worker death signals are tied to the
    // spawning thread.
    let backend = Selected::launch(spec)?;

    let server_info = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "git_sha": env!("IG_GIT_SHA"),
        "git_sha_source": env!("IG_GIT_SHA_SOURCE"),
        "model": info.model,
        "hw": info.hw,
        "cuda_arch": info.cuda_arch,
        "kernel_stamp": info.kernel_stamp,
        "model_path": weights.path,
        "weights_manifest_sha256": weights.manifest_sha256,
        "artifacts_dir": prepared.dir,
        "served_model_name": cfg.served_model_name,
        "max_model_len": cfg.max_model_len,
        "max_model_len_limit": cfg.max_model_len_limit,
        "max_queued_requests": cfg.max_queued_requests,
        "kv_host_cache_bytes": cfg.kv_host_cache_bytes,
        "kv_host_cache_source": cfg.host_tier.source.as_str(),
        "kv_host_cache_available": cfg.host_tier.available,
        "kv_host_cache_reserve": cfg.host_tier.reserve,
        "kv_host_cache_off_reason": cfg.host_tier.off_reason,
        "kv_disk_cache_dir": cfg.kv_disk_cache_dir,
        "kv_disk_cache_bytes": cfg.kv_disk_cache_bytes,
        "scheduler": cfg.scheduler_shown(),
        "router": cfg.router_shown(),
        "derived": derived,
        "cache_tiers": cache_tiers,
    });
    let opts = ServeOptions {
        served_model_name: cfg.served_model_name.clone(),
        api_key: cfg.api_key.clone(),
        max_model_len: cfg.max_model_len,
        enable_metrics: cfg.enable_metrics,
        log_requests: cfg.log_requests,
        shutdown_timeout: cfg.shutdown_timeout,
        server_info,
        warmup: cfg.warmup,
        forced_tool_block_eos_in_reasoning: cfg.forced_tool_block_eos_in_reasoning,
        router: cfg.router.clone(),
        metrics_compat: cfg.metrics_compat,
        tokenize_cache_bytes: cfg.tokenize_cache_bytes,
    };
    eprintln!("inferground: serving {} on http://{}:{}", cfg.served_model_name, cfg.host, cfg.port);
    match frontend::serve(backend, profile, format, listener, opts)? {
        ExitReason::Shutdown => Ok(ExitCode::SUCCESS),
        ExitReason::BackendFailed(reason) => {
            eprintln!("inferground: backend failed: {reason}; exiting");
            Ok(ExitCode::from(1))
        }
    }
}

/// Executable re-executed for workers: `/proc/self/exe` on Linux, so the
/// workers always run the same build as the frontend.
fn worker_exe() -> Result<PathBuf> {
    let proc_exe = Path::new("/proc/self/exe");
    if proc_exe.exists() {
        return Ok(proc_exe.to_path_buf());
    }
    exe_path()
}

#[cfg(test)]
mod tests {
    use super::{caps_check, cuda_library_dirs, kernel_groups, lower_to_served};
    use crate::select::MODEL;
    use std::path::Path;

    /// The compiled-in model gets its own worker name, not the fallback, and it
    /// fits the kernel's process name limit.
    #[test]
    fn compiled_in_model_names_its_workers() {
        use inferground_backend::worker::{worker_name_for, WORKER_NAME_MAX};
        let name = worker_name_for(MODEL);
        assert_eq!(name, format!("{MODEL}-worker"));
        assert!(name.len() <= WORKER_NAME_MAX, "{name}");
    }

    /// A shorter served length lowers the deployment's length and is logged; an equal or
    /// longer one leaves it as resolved (never raised); zero is refused.
    #[test]
    fn max_model_len_follows_the_served_length_down_only() {
        let mut len = 917_110;
        let line = lower_to_served(&mut len, 900_086).unwrap().expect("lowered");
        assert_eq!(len, 900_086);
        assert!(line.contains("from 917110 to 900086"), "{line}");
        let mut len = 900_086;
        assert_eq!(lower_to_served(&mut len, 900_086).unwrap(), None);
        assert_eq!(len, 900_086);
        let mut len = 4096;
        assert_eq!(lower_to_served(&mut len, 917_110).unwrap(), None);
        assert_eq!(len, 4096, "a user's shorter --max-model-len is kept");
        assert!(lower_to_served(&mut len, 0).is_err());
    }

    fn caps(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn caps_equal_to_the_official_values_pass() {
        let check = "[caps]\nfp8_gemm = \"true\"\ncuda_archs = \"100a\"\n";
        let (shown, diffs) = caps_check(check, &caps(&[("fp8_gemm", "true"), ("cuda_archs", "100a"), ("extra", "x")])).unwrap();
        assert!(diffs.is_empty(), "{diffs:?}");
        assert_eq!(shown["extra"], "x", "every compiled-in capability is reported, listed or not");
    }

    #[test]
    fn a_different_or_missing_capability_is_a_difference() {
        let check = "[caps]\nfp8_gemm = \"true\"\ndense_lt = \"true\"\n";
        let (_, diffs) = caps_check(check, &caps(&[("fp8_gemm", "false")])).unwrap();
        assert_eq!(diffs.len(), 2, "{diffs:?}");
        assert!(diffs[0].contains("dense_lt not compiled in"), "{diffs:?}");
        assert!(diffs[1].contains("fp8_gemm = \"false\""), "{diffs:?}");
    }

    #[test]
    fn no_build_check_means_nothing_to_compare() {
        let (_, diffs) = caps_check("", &caps(&[("fp8_gemm", "false")])).unwrap();
        assert!(diffs.is_empty());
    }

    #[test]
    fn a_non_string_expected_value_is_refused() {
        assert!(caps_check("[caps]\nfp8_gemm = true\n", &[]).is_err());
        assert!(caps_check("caps = 1\n", &[]).is_err());
    }

    #[test]
    fn kernel_groups_reports_each_missing_directory_once() {
        let root = std::env::temp_dir().join(format!("inferground-kernel-groups-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("m/flashinfer-cubin")).unwrap();
        std::fs::create_dir_all(root.join("m/dense")).unwrap();
        std::fs::write(root.join("m/norm"), b"not a directory").unwrap();
        let wanted = ["m/flashinfer-cubin", "", "m/dense", "m/norm", "m/moe", "m/dense", "/abs", "m/../x"];
        let (groups, missing) = kernel_groups(&root, wanted.map(str::to_string));
        let dirs: Vec<&str> = groups.iter().map(|g| g["dir"].as_str().unwrap()).collect();
        assert_eq!(dirs, ["m/flashinfer-cubin", "m/dense", "m/norm", "m/moe"]);
        assert_eq!(missing, ["m/norm", "m/moe"]);
        assert_eq!(groups[0]["present"], true);
        assert_eq!(groups[3]["present"], false);
        let (groups, missing) = kernel_groups(&root, Vec::new());
        assert!(groups.is_empty() && missing.is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn cuda_library_dirs_names_only_entries_with_cuda_libraries() {
        let root = std::env::temp_dir().join(format!("inferground-cuda-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (dir, file) in [("cuda", "libcudart.so.13"), ("lt", "libcublasLt.so.13"), ("nccl", "libnccl.so.2"), ("other", "libfoo.so.1")] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            std::fs::write(root.join(dir).join(file), b"").unwrap();
        }
        std::fs::create_dir_all(root.join("headers")).unwrap();
        std::fs::write(root.join("headers/libcudart.h"), b"").unwrap();
        let value = std::env::join_paths(["cuda", "other", "", "lt", "headers", "missing", "nccl"].map(|d| root.join(d))).unwrap();
        let dirs = cuda_library_dirs(&value);
        let names: Vec<String> = dirs.iter().map(|d| Path::new(d).file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["cuda", "lt", "nccl"]);
        assert!(cuda_library_dirs(std::ffi::OsStr::new("")).is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
