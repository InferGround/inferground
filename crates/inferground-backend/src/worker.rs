//! Worker processes: one per GPU, re-executed from the same
//! binary as `inferground worker`, tied to the frontend's lifetime with
//! `PR_SET_PDEATHSIG`.
//!
//! A worker is named after the model compiled in (`<model>-worker`, see
//! [`set_worker_name`]): the spawn sets it as `argv[0]` (the command line `ps`
//! and `nvidia-smi` show) and [`worker_init`] as the process name (`comm`, what
//! `top`, `ps -o comm` and `pgrep` match). The executable is still the
//! frontend's own (`/proc/self/exe`).
//!
//! `PR_SET_PDEATHSIG` fires when the *thread* that forked the child exits, not
//! when the process does. Spawn workers from the main thread (or another
//! thread that lives as long as the server).

use std::path::Path;
use std::process::{Child, Command};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};

use crate::types::WorkerArgs;

/// Name of the hidden subcommand.
pub const WORKER_SUBCOMMAND: &str = "worker";

/// Environment variable carrying the frontend pid, checked by the worker
/// after setting the death signal (closes the fork/exit race).
pub const PARENT_PID_ENV: &str = "INFERGROUND_PARENT_PID";

/// Longest process name the kernel keeps (`TASK_COMM_LEN` 16, less the NUL).
pub const WORKER_NAME_MAX: usize = 15;

/// Worker name when no usable model id was given (none, or one too long for
/// [`WORKER_NAME_MAX`]).
pub const DEFAULT_WORKER_NAME: &str = "ig-worker";

static WORKER_NAME: OnceLock<String> = OnceLock::new();

/// The worker name for a model id: `<model>-worker` when the id is lowercase
/// ASCII letters, digits, `_` or `-` and the name fits [`WORKER_NAME_MAX`],
/// [`DEFAULT_WORKER_NAME`] otherwise.
pub fn worker_name_for(model: &str) -> String {
    let name = format!("{model}-worker");
    let usable = !model.is_empty()
        && name.len() <= WORKER_NAME_MAX
        && model.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
    if usable { name } else { DEFAULT_WORKER_NAME.to_string() }
}

/// Name the workers after the model compiled in (see [`worker_name_for`]).
/// The binary calls it once, before it spawns workers or runs as one; a later
/// call keeps the first name.
pub fn set_worker_name(model: &str) {
    let _ = WORKER_NAME.set(worker_name_for(model));
}

/// The worker name in effect ([`DEFAULT_WORKER_NAME`] until [`set_worker_name`]).
pub fn worker_name() -> &'static str {
    WORKER_NAME.get().map(String::as_str).unwrap_or(DEFAULT_WORKER_NAME)
}

/// Command line of one worker (`argv[0]` is [`worker_name`]).
pub fn worker_command(exe: &Path, args: &WorkerArgs) -> Command {
    let mut cmd = Command::new(exe);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.arg0(worker_name());
    }
    cmd.arg(WORKER_SUBCOMMAND)
        .arg("--rank")
        .arg(args.rank.to_string())
        .arg("--world")
        .arg(args.world.to_string())
        .arg("--ipc")
        .arg(&args.ipc)
        .arg("--payload")
        .arg(&args.payload)
        .env(PARENT_PID_ENV, std::process::id().to_string());
    cmd
}

/// Spawn one worker. The death signal is set in the child before `exec`
/// (it survives `exec` of a non-setuid binary) and again by the worker
/// itself in [`worker_init`].
pub fn spawn_worker(exe: &Path, args: &WorkerArgs, configure: impl FnOnce(&mut Command)) -> Result<Child> {
    let mut cmd = worker_command(exe, args);
    configure(&mut cmd);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: prctl is async-signal-safe; nothing else runs in the hook.
        #[allow(unsafe_code)]
        unsafe {
            cmd.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }
    cmd.spawn().with_context(|| format!("spawn worker rank {} from {}", args.rank, exe.display()))
}

/// First call of a worker process: take the worker name as the process name,
/// ignore the stop signals, set the death signal and exit if the frontend is
/// already gone.
///
/// The name is set on the calling thread, and threads inherit it when they are
/// created: call this on the main thread before any other thread starts.
///
/// The frontend owns shutdown: on SIGTERM or SIGINT it drains, then tells the
/// backend to stop, which ends its workers (SIGKILL or its own protocol). A
/// stop signal sent to the whole process group (Ctrl-C in a terminal,
/// `kill -TERM -<pgid>`, a service manager stopping the unit's cgroup) also
/// reaches the workers; with the default disposition a worker would die
/// before the drain starts, and the frontend would report the lost rank as a
/// backend failure and exit non-zero. So workers ignore both signals
/// (`SIG_IGN`, which also never interrupts a system call); the frontend's
/// death still ends them through `PR_SET_PDEATHSIG` (SIGKILL).
///
/// `SIG_IGN` is inherited by processes a worker spawns; a worker that relies
/// on SIGTERM to stop its own children must reset the disposition for them.
pub fn worker_init() -> Result<()> {
    #[cfg(target_os = "linux")]
    set_process_name(worker_name())?;
    #[cfg(unix)]
    ignore_stop_signals();
    #[cfg(target_os = "linux")]
    {
        // SAFETY: plain prctl/getppid syscalls.
        #[allow(unsafe_code)]
        let (rc, ppid) = unsafe {
            (libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL as libc::c_ulong, 0, 0, 0), libc::getppid())
        };
        if rc != 0 {
            bail!("prctl(PR_SET_PDEATHSIG) failed: {}", std::io::Error::last_os_error());
        }
        if let Some(expect) = std::env::var(PARENT_PID_ENV).ok().and_then(|v| v.parse::<i32>().ok()) {
            if ppid != expect {
                bail!("frontend process {expect} exited before worker start (parent is now {ppid})");
            }
        }
    }
    Ok(())
}

/// `prctl(PR_SET_NAME)`: the calling thread's name (`comm`), cut to
/// [`WORKER_NAME_MAX`] bytes by the kernel.
#[cfg(target_os = "linux")]
fn set_process_name(name: &str) -> Result<()> {
    let c = std::ffi::CString::new(name).context("worker name holds a NUL byte")?;
    // SAFETY: PR_SET_NAME reads a NUL-terminated string that outlives the call.
    #[allow(unsafe_code)]
    let rc = unsafe { libc::prctl(libc::PR_SET_NAME, c.as_ptr() as libc::c_ulong, 0, 0, 0) };
    if rc != 0 {
        bail!("prctl(PR_SET_NAME) failed: {}", std::io::Error::last_os_error());
    }
    Ok(())
}

/// SIGTERM and SIGINT are ignored by worker processes (see [`worker_init`]).
#[cfg(unix)]
fn ignore_stop_signals() {
    // SAFETY: setting a disposition to SIG_IGN installs no handler code.
    #[allow(unsafe_code)]
    unsafe {
        libc::signal(libc::SIGTERM, libc::SIG_IGN);
        libc::signal(libc::SIGINT, libc::SIG_IGN);
    }
}

/// Print one `DEBUG_ENV_SET name=value` line per debug switch that is set
/// (debug switches stay out of the user docs), so a forgotten switch is visible in the worker log.
pub fn log_debug_env(prefixes: &[&str]) {
    let mut vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| prefixes.iter().any(|p| k.starts_with(p)))
        .collect();
    vars.sort();
    for (k, v) in vars {
        eprintln!("DEBUG_ENV_SET {k}={v}");
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::{ignore_stop_signals, worker_name_for, DEFAULT_WORKER_NAME, WORKER_NAME_MAX};

    /// A model id of up to 8 characters gets `<model>-worker` within the
    /// kernel's limit; an empty, longer or unusual id falls back. (The binary's
    /// own test checks the id it compiles in.)
    #[test]
    fn worker_names_fit_the_process_name_limit() {
        for (model, want) in [
            ("mock", "mock-worker"),
            ("abc1", "abc1-worker"),
            ("ab_c-d", "ab_c-d-worker"),
            ("abcdefgh", "abcdefgh-worker"),
            ("abcdefghi", DEFAULT_WORKER_NAME),
            ("", DEFAULT_WORKER_NAME),
            ("Model", DEFAULT_WORKER_NAME),
            ("a b", DEFAULT_WORKER_NAME),
            ("a/b", DEFAULT_WORKER_NAME),
        ] {
            let got = worker_name_for(model);
            assert_eq!(got, want, "model {model:?}");
            assert!(got.len() <= WORKER_NAME_MAX, "{got}");
        }
        assert!(DEFAULT_WORKER_NAME.len() <= WORKER_NAME_MAX);
    }

    /// The name lands in the thread's `comm`, and a thread started after it
    /// inherits it (on a scratch thread, so the test process keeps its names).
    #[cfg(target_os = "linux")]
    #[test]
    fn process_name_is_inherited_by_later_threads() {
        let read = || std::fs::read_to_string("/proc/thread-self/comm").unwrap().trim_end().to_string();
        let (own, child) = std::thread::spawn(move || {
            super::set_process_name("abcdefgh-worker").unwrap();
            let own = read();
            (own, std::thread::spawn(read).join().unwrap())
        })
        .join()
        .unwrap();
        assert_eq!((own.as_str(), child.as_str()), ("abcdefgh-worker", "abcdefgh-worker"));
    }

    /// After the worker's setup, SIGTERM and SIGINT are ignored: raising them
    /// leaves the process running, and the disposition reads back as SIG_IGN.
    #[test]
    #[allow(unsafe_code)]
    fn worker_ignores_stop_signals() {
        ignore_stop_signals();
        for sig in [libc::SIGTERM, libc::SIGINT] {
            // SAFETY: the disposition is SIG_IGN, so raising the signal runs no
            // handler and does not end the process; sigaction only reads.
            let disposition = unsafe {
                assert_eq!(libc::raise(sig), 0);
                let mut old: libc::sigaction = std::mem::zeroed();
                assert_eq!(libc::sigaction(sig, std::ptr::null(), &mut old), 0);
                old.sa_sigaction
            };
            assert_eq!(disposition, libc::SIG_IGN, "signal {sig}");
        }
    }
}
