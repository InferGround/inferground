//! `inferground` for MiniMax-H3 (text / image / reference to video with audio).
//!
//! The video service does not run on the language-model backend interface, so this binary is
//! built from the mxh3 sub-workspace instead of `crates/inferground`; its commands and `info`
//! fields are the same as every other model's:
//!
//!   inferground info [--check] [--json]
//!   inferground serve --model-path <dir> [--config <toml>] [--host H] [--port P]
//!                     [--served-model-name N] [--task all|t2va|fl2va|ref2va] [--print-config]
//!
//! `serve` merges the built-in defaults, the TOML file and the command line into
//! `mxh3_engine::serve::Config`, checks it with `resolve` (CPU only), writes the resolved
//! configuration into a private run directory and starts one process per rank (this binary,
//! re-executed with a hidden `rank` command). When one rank exits the others get SIGTERM and,
//! two seconds later, SIGKILL; SIGTERM / SIGINT to the launcher is forwarded to every rank.

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use mxh3_engine::serve::{self as engine, Config, Launch, Resolved, TaskSet};
use std::path::{Path, PathBuf};
use std::io::{BufRead, Write};
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const MODEL: &str = "mxh3";
const HW: &str = "b200x8";
const CUDA_ARCH: &str = "100a";
const KERNEL_STAMP: &str = env!("IG_KERNEL_STAMP");
const BUILD_CHECK: &str = include_str!(concat!(env!("OUT_DIR"), "/build-check.toml"));
/// The output encoder SGLang uses: the static ffmpeg of the pinned imageio-ffmpeg wheel.
const FFMPEG_IN_RUNTIME: &str = "imageio-ffmpeg/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2";
/// libjpeg-turbo / libwebp as the pinned Pillow wheel ships them.
const IMAGE_LIBS_IN_RUNTIME: &str = "pillow/pillow.libs";
/// Time the other ranks get between SIGTERM and SIGKILL once one rank has exited.
const REAP_GRACE: Duration = Duration::from_secs(2);

#[derive(Parser)]
#[command(name = "inferground", version = env!("IG_VERSION"), about = "InferGround: MiniMax-H3 video service")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Build information and the state of the kernel / runtime install next to the binary.
    Info(InfoArgs),
    /// Start the video service (one process per rank on this node).
    Serve(ServeArgs),
    /// One rank of a running service (started by `serve`).
    #[command(hide = true)]
    Rank(RankArgs),
}

#[derive(Args)]
struct InfoArgs {
    /// Exit non-zero unless the install is complete and matches this binary.
    #[arg(long)]
    check: bool,
    /// Print JSON instead of aligned text.
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct ServeArgs {
    /// Weights root, as SGLang's --model-path (holds FL2VA/ and Ref2VA/).
    #[arg(long)]
    model_path: Option<PathBuf>,
    /// TOML file with [server] [jobs] [mxh3] [media] tables, over the built-in defaults.
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    host: Option<String>,
    #[arg(long)]
    port: Option<u16>,
    #[arg(long)]
    served_model_name: Option<String>,
    /// all (one service for every task, the default), or one task.
    #[arg(long, value_parser = parse_task)]
    task: Option<TaskSet>,
    /// Print the merged configuration and exit (with --model-path it is also checked).
    #[arg(long)]
    print_config: bool,
}

#[derive(Args)]
struct RankArgs {
    #[arg(long)]
    rank: usize,
    #[arg(long)]
    resolved: PathBuf,
}

fn parse_task(s: &str) -> Result<TaskSet, String> {
    match s {
        "all" => Ok(TaskSet::All),
        "t2va" => Ok(TaskSet::T2va),
        "fl2va" => Ok(TaskSet::Fl2va),
        "ref2va" => Ok(TaskSet::Ref2va),
        _ => Err(format!("unknown task {s:?}: one of all, t2va, fl2va, ref2va")),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let r = match cli.cmd {
        Cmd::Info(a) => cmd_info(a),
        Cmd::Serve(a) => cmd_serve(a),
        Cmd::Rank(a) => cmd_rank(a),
    };
    match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("inferground: error: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn exe_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locate the running executable")?;
    Ok(exe.parent().context("executable has no directory")?.to_path_buf())
}

fn kernels_dir() -> Result<PathBuf> {
    Ok(exe_dir()?.join("inferground-kernels"))
}

/// The runtime library directories (absolute) the binary's DT_RPATH names.
fn runtime_lib_dirs() -> Result<Vec<PathBuf>> {
    let exe_dir = exe_dir()?;
    Ok(env!("IG_RUNTIME_RPATH")
        .split(':')
        .filter(|p| !p.is_empty())
        .map(|p| exe_dir.join(p.trim_start_matches("$ORIGIN/")))
        .collect())
}

// ---- info -------------------------------------------------------------------------------

fn build_caps() -> Vec<(String, String)> {
    let c = engine::caps();
    vec![
        ("serve".into(), cfg!(feature = "serve").to_string()),
        ("tasks".into(), c.tasks.join(",")),
        ("world".into(), c.world.to_string()),
        ("merged_service".into(), c.merged_service.to_string()),
        ("api".into(), c.api.to_string()),
    ]
}

/// Compiled-in capabilities against build-check.toml's [caps]: one line per value that differs.
fn caps_differences(caps: &[(String, String)]) -> Result<Vec<String>> {
    if BUILD_CHECK.trim().is_empty() {
        return Ok(Vec::new());
    }
    let doc: toml::Table = toml::from_str(BUILD_CHECK).context("build-check.toml compiled into this binary")?;
    let mut diffs = Vec::new();
    if let Some(toml::Value::Table(want)) = doc.get("caps") {
        for (name, value) in want {
            let toml::Value::String(want) = value else { bail!("build-check.toml: [caps] {name} must be a string") };
            match caps.iter().find(|(k, _)| k == name) {
                Some((_, have)) if have == want => {}
                Some((_, have)) => diffs.push(format!("{name} = {have:?}, the official build has {want:?}")),
                None => diffs.push(format!("{name} not compiled in, the official build has {want:?}")),
            }
        }
    }
    Ok(diffs)
}

/// STAMP next to the binary, and the pinned runtime components of runtime/MANIFEST.json.
fn kernel_status() -> Result<serde_json::Value> {
    let dir = kernels_dir()?;
    let stamp = std::fs::read_to_string(dir.join("STAMP")).ok().map(|s| s.trim().to_string());
    let stamp_state = match &stamp {
        None => "missing",
        Some(s) if s == KERNEL_STAMP => "ok",
        Some(_) => "mismatch",
    };
    let runtime = dir.join("runtime");
    let components: Vec<serde_json::Value> = std::fs::read_to_string(runtime.join("MANIFEST.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|m| m.get("components").and_then(|c| c.as_array()).cloned())
        .unwrap_or_default()
        .into_iter()
        .map(|mut c| {
            let present = c.get("path").and_then(|p| p.as_str()).map(|p| runtime.join(p).exists()).unwrap_or(false);
            c["present"] = serde_json::json!(present);
            c
        })
        .collect();
    // Everything the service opens from the runtime directory: the output encoder, the image
    // libraries and the DT_RPATH directories (`$ORIGIN/inferground-kernels/runtime/<dir>`).
    let wanted = [FFMPEG_IN_RUNTIME, IMAGE_LIBS_IN_RUNTIME].into_iter().chain(
        env!("IG_RUNTIME_RPATH")
            .split(':')
            .filter(|p| !p.is_empty())
            .map(|p| p.trim_start_matches("$ORIGIN/inferground-kernels/runtime/")),
    );
    let missing: Vec<String> = wanted.filter(|p| !runtime.join(p).exists()).map(str::to_string).collect();
    let stamp_state = if stamp_state == "ok" && !missing.is_empty() { "incomplete" } else { stamp_state };
    Ok(serde_json::json!({
        "dir": dir,
        "stamp": stamp,
        "stamp_state": stamp_state,
        "missing": missing,
        "runtime": components,
        "rpath": env!("IG_RUNTIME_RPATH").split(':').filter(|p| !p.is_empty()).collect::<Vec<_>>(),
    }))
}

fn cmd_info(a: InfoArgs) -> Result<ExitCode> {
    let caps = build_caps();
    let diffs = caps_differences(&caps)?;
    let kernels = kernel_status()?;
    let caps_json: serde_json::Map<String, serde_json::Value> =
        caps.iter().map(|(k, v)| (k.clone(), serde_json::json!(v))).collect();
    let out = serde_json::json!({
        "model": MODEL,
        "hw": HW,
        "cuda_arch": CUDA_ARCH,
        "kernel_stamp": KERNEL_STAMP,
        "git_sha": env!("IG_GIT_SHA"),
        "git_sha_source": env!("IG_GIT_SHA_SOURCE"),
        "version": env!("IG_VERSION"),
        "profile": env!("IG_BUILD_PROFILE"),
        "target": env!("IG_RUSTC_TARGET"),
        "deps": [{"name": "source_commit", "version": env!("IG_GIT_SHA")}],
        "caps": caps_json,
        "caps_check": {
            "state": if BUILD_CHECK.trim().is_empty() { "no build-check.toml" } else if diffs.is_empty() { "ok" } else { "differs" },
            "differences": diffs,
        },
        "kernels": kernels,
        "default_config": serde_json::to_value(Config::default())?,
    });
    if a.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        for key in ["model", "hw", "cuda_arch", "kernel_stamp", "git_sha", "git_sha_source", "version", "profile", "target"] {
            println!("{key:<16}{}", out[key].as_str().unwrap_or_default());
        }
        for key in ["deps", "caps", "caps_check"] {
            println!("{key:<16}{}", out[key]);
        }
        println!("{:<16}{}", "kernels", out["kernels"]["stamp_state"].as_str().unwrap_or_default());
    }
    if a.check {
        let state = out["kernels"]["stamp_state"].as_str().unwrap_or_default();
        if state != "ok" || !diffs.is_empty() {
            eprintln!("inferground: info --check: kernels {state}, {} capability difference(s)", diffs.len());
            return Ok(ExitCode::from(1));
        }
    }
    Ok(ExitCode::SUCCESS)
}

// ---- serve ------------------------------------------------------------------------------

/// Built-in defaults < TOML file < command line. Paths the launcher owns (the output encoder and
/// the image libraries of the pinned runtime) are filled when the configuration leaves them unset.
fn merged_config(a: &ServeArgs) -> Result<Config> {
    let mut cfg = match &a.config {
        None => Config::default(),
        Some(path) => {
            let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
            toml::from_str::<Config>(&text).with_context(|| format!("{}", path.display()))?
        }
    };
    if let Some(v) = &a.host {
        cfg.server.host = v.clone();
    }
    if let Some(v) = a.port {
        cfg.server.port = v;
    }
    if let Some(v) = &a.served_model_name {
        cfg.server.served_model_name = v.clone();
    }
    if let Some(v) = a.task {
        cfg.server.task = v;
    }
    let runtime = kernels_dir()?.join("runtime");
    let pinned = runtime.join(FFMPEG_IN_RUNTIME);
    match &cfg.media.ffmpeg {
        None => cfg.media.ffmpeg = Some(pinned),
        Some(p) if p != &pinned => eprintln!(
            "inferground: warning: media.ffmpeg = {} is not the pinned imageio-ffmpeg 4.2.2 build; outputs are not \
             guaranteed to be byte-identical to the reference", p.display()),
        Some(_) => {}
    }
    if cfg.media.image_libs.is_none() {
        cfg.media.image_libs = Some(runtime.join(IMAGE_LIBS_IN_RUNTIME));
    }
    Ok(cfg)
}

fn check_install() -> Result<()> {
    let dir = kernels_dir()?;
    let stamp_file = dir.join("STAMP");
    let found = std::fs::read_to_string(&stamp_file)
        .with_context(|| format!("{} missing; rebuild with ./build.sh --model mxh3", stamp_file.display()))?;
    if found.trim() != KERNEL_STAMP {
        bail!("kernel artifacts in {} have stamp {} but this binary expects {KERNEL_STAMP}; rebuild", dir.display(), found.trim());
    }
    if env!("IG_BUILD_PROFILE") == "release" {
        let diffs = caps_differences(&build_caps())?;
        if !diffs.is_empty() {
            bail!("this release binary differs from the official build: {}", diffs.join("; "));
        }
    }
    Ok(())
}

fn cmd_serve(a: ServeArgs) -> Result<ExitCode> {
    let cfg = merged_config(&a)?;
    if a.print_config {
        let mut out = serde_json::json!({ "model": MODEL, "kernel_stamp": KERNEL_STAMP, "config": serde_json::to_value(&cfg)? });
        if let Some(model_path) = &a.model_path {
            let launch = Launch { model_path: model_path.clone(), run_dir: std::env::temp_dir() };
            out["check"] = match engine::resolve(&cfg, &launch) {
                Ok(_) => serde_json::json!("ok"),
                Err(e) => serde_json::json!(e.to_string()),
            };
        }
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(ExitCode::SUCCESS);
    }
    let model_path = a.model_path.clone().context("--model-path is required")?;
    if !cfg!(feature = "serve") {
        bail!("this binary was built without the mxh3 service (cargo feature `serve`); build it with ./build.sh --model mxh3");
    }
    check_install()?;
    let run_dir = make_run_dir()?;
    let launch = Launch { model_path, run_dir: run_dir.clone() };
    let resolved = match engine::resolve(&cfg, &launch) {
        Ok(r) => r,
        Err(e) => {
            let _ = std::fs::remove_dir_all(&run_dir);
            eprintln!("inferground: error: {e}");
            return Ok(ExitCode::from(2));
        }
    };
    let resolved_path = run_dir.join("resolved.json");
    std::fs::write(&resolved_path, resolved.to_json()).context("write resolved.json")?;
    let code = run_ranks(&resolved_path);
    let _ = std::fs::remove_dir_all(&run_dir);
    code
}

fn make_run_dir() -> Result<PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    let base = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("inferground-mxh3-{}", std::process::id()));
    std::fs::DirBuilder::new().mode(0o700).create(&dir).with_context(|| format!("create {}", dir.display()))?;
    Ok(dir)
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

/// The service's stop flag in a rank process, set by the signal handler.
#[cfg(feature = "serve")]
static RANK_STOP: std::sync::OnceLock<engine::Shutdown> = std::sync::OnceLock::new();

#[cfg(feature = "serve")]
extern "C" fn on_rank_signal(_: libc::c_int) {
    // Async-signal-safe: an atomic load (the flag is set up before the handler) and an atomic store.
    if let Some(stop) = RANK_STOP.get() {
        stop.trigger();
    }
}

fn install_stop_handler(handler: extern "C" fn(libc::c_int)) {
    for sig in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: both handlers only load and store atomics, which is async-signal-safe.
        unsafe {
            libc::signal(sig, handler as libc::sighandler_t);
        }
    }
}

fn signal_all(children: &mut [(usize, Child)], sig: libc::c_int) {
    for (_, c) in children.iter() {
        // SAFETY: plain kill(2) on a pid this process started and has not reaped yet.
        unsafe {
            libc::kill(c.id() as libc::pid_t, sig);
        }
    }
}

fn run_ranks(resolved: &Path) -> Result<ExitCode> {
    install_stop_handler(on_signal);
    // Before any rank starts, so they inherit it too: rank 0 serves the HTTP front.
    raise_open_file_limit();
    let exe = std::env::current_exe().context("locate the running executable")?;
    let mut lib_path: Vec<PathBuf> = runtime_lib_dirs()?;
    if let Some(old) = std::env::var_os("LD_LIBRARY_PATH") {
        lib_path.extend(std::env::split_paths(&old));
    }
    let lib_path = std::env::join_paths(lib_path).context("LD_LIBRARY_PATH")?;
    let mut children = Vec::new();
    for rank in 0..engine::WORLD {
        let child = Command::new(&exe)
            .args(["rank", "--rank", &rank.to_string(), "--resolved"])
            .arg(resolved)
            .env("LD_LIBRARY_PATH", &lib_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("start rank {rank}"));
        match child {
            Ok(mut c) => {
                // every rank line goes out once, prefixed with the time and the rank (structured log)
                if let Some(o) = c.stdout.take() {
                    std::thread::spawn(move || relay_lines(o, rank, false));
                }
                if let Some(e) = c.stderr.take() {
                    std::thread::spawn(move || relay_lines(e, rank, true));
                }
                children.push((rank, c))
            }
            Err(e) => {
                signal_all(&mut children, libc::SIGKILL);
                for (_, mut c) in children {
                    let _ = c.wait();
                }
                return Err(e);
            }
        }
    }
    eprintln!("inferground: mxh3 started {} ranks", engine::WORLD);
    let mut first_failure: Option<(usize, i32)> = None;
    let mut stopping_since: Option<Instant> = None;
    while !children.is_empty() {
        if STOP.load(Ordering::SeqCst) && stopping_since.is_none() {
            signal_all(&mut children, libc::SIGTERM);
            stopping_since = Some(Instant::now());
        }
        let mut i = 0;
        while i < children.len() {
            match children[i].1.try_wait() {
                Ok(Some(status)) => {
                    let (rank, _) = children.remove(i);
                    let code = status.code().unwrap_or(1);
                    if code != 0 && first_failure.is_none() && !STOP.load(Ordering::SeqCst) {
                        eprintln!("inferground: rank {rank} exited with {status}");
                        first_failure = Some((rank, code));
                    }
                    if stopping_since.is_none() {
                        signal_all(&mut children, libc::SIGTERM);
                        stopping_since = Some(Instant::now());
                    }
                }
                Ok(None) => i += 1,
                Err(e) => bail!("wait for rank {}: {e}", children[i].0),
            }
        }
        if let Some(t) = stopping_since {
            if t.elapsed() >= REAP_GRACE {
                signal_all(&mut children, libc::SIGKILL);
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(match first_failure {
        Some((_, code)) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
        None => ExitCode::SUCCESS,
    })
}

/// Copies a rank's output to the launcher's, one line at a time: `<UTC time> rank=<r> <line>` (rank lines are
/// `EVENT key=value ...`); stderr lines also carry `stream=stderr`.
fn relay_lines(src: impl std::io::Read, rank: usize, stderr: bool) {
    let mut r = std::io::BufReader::new(src);
    let mut line = Vec::new();
    loop {
        line.clear();
        match r.read_until(b'\n', &mut line) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim_end_matches(['\n', '\r']);
        let out = format!("{} rank={rank}{} {text}\n", utc_now(), if stderr { " stream=stderr" } else { "" });
        if stderr {
            let _ = std::io::stderr().lock().write_all(out.as_bytes());
        } else {
            let mut o = std::io::stdout().lock();
            let _ = o.write_all(out.as_bytes());
            let _ = o.flush();
        }
    }
}

/// RFC 3339 UTC time with milliseconds.
fn utc_now() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    utc_text(d.as_secs(), d.subsec_millis())
}

fn utc_text(secs: u64, ms: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}Z", rem / 3600, rem / 60 % 60, rem % 60)
}

fn cmd_rank(a: RankArgs) -> Result<ExitCode> {
    let text = std::fs::read_to_string(&a.resolved).with_context(|| format!("read {}", a.resolved.display()))?;
    let resolved = Resolved::from_json(&text).map_err(|e| anyhow::anyhow!("{e}"))?;
    run_rank(&resolved, a.rank)
}

#[cfg(feature = "serve")]
fn run_rank(resolved: &Resolved, rank: usize) -> Result<ExitCode> {
    // No thread may start before `run_rank`, which sets environment variables: the handler itself stops the
    // service.
    let stop = RANK_STOP.get_or_init(engine::Shutdown::new);
    install_stop_handler(on_rank_signal);
    match engine::run_rank(resolved, engine::Rank { rank, device: rank }, stop) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(e) => {
            eprintln!("inferground: rank {rank}: {e:?}");
            Ok(ExitCode::from(u8::try_from(e.exit_code()).unwrap_or(1)))
        }
    }
}

#[cfg(not(feature = "serve"))]
fn run_rank(_: &Resolved, _: usize) -> Result<ExitCode> {
    bail!("this binary was built without the mxh3 service (cargo feature `serve`)")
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
        eprintln!("inferground: mxh3 open-file limit {soft} -> {target}");
    } else {
        eprintln!(
            "inferground: mxh3 open-file limit stays {soft} (raising it to {target} failed: {}); \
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
    fn utc_text_matches_known_instants() {
        assert_eq!(utc_text(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(utc_text(951_782_400, 5), "2000-02-29T00:00:00.005Z");
        assert_eq!(utc_text(1_796_870_096, 123), "2026-12-10T02:34:56.123Z");
    }
}
