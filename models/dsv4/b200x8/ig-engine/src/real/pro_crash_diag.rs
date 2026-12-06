//! Where a worker dies without a word.
//!
//! Diagnostic recipes only. Off unless `IG_PRO_CRASH_DIAG` names an existing absolute
//! directory; then each worker opens `rank-<rank>-<pid>.log` there (O_APPEND), every
//! `mark` writes one line straight to that fd with write(2) (nothing buffered, so a
//! killed process loses nothing), and SIGSEGV / SIGBUS / SIGABRT / SIGFPE / SIGILL
//! write the signal and a glibc backtrace (backtrace + backtrace_symbols_fd, both
//! async-signal-safe once libgcc is loaded, which `install` forces) to the same fd on
//! an alternate stack, then re-raise with the default action.
use super::Result;
use std::{
    os::raw::{c_int, c_void},
    path::PathBuf,
    sync::atomic::{AtomicBool, AtomicI32, Ordering},
};

pub(super) const ENV: &str = "IG_PRO_CRASH_DIAG";
static ENABLED: AtomicBool = AtomicBool::new(false);
static FD: AtomicI32 = AtomicI32::new(-1);
const SIGNALS: [c_int; 5] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGABRT, libc::SIGFPE, libc::SIGILL];
const FRAMES: usize = 64;

extern "C" {
    fn backtrace(buffer: *mut *mut c_void, size: c_int) -> c_int;
    fn backtrace_symbols_fd(buffer: *const *mut c_void, size: c_int, fd: c_int);
}

/// Where the markers go when the diagnostic is on (`None`: off, the default).
pub(super) fn requested() -> Result<Option<PathBuf>> {
    match std::env::var_os(ENV) {
        None => Ok(None),
        Some(value) => {
            let root = PathBuf::from(value);
            if !root.is_absolute() || !root.is_dir() {
                return Err("IG_PRO_CRASH_DIAG must name an existing absolute directory".into());
            }
            Ok(Some(root))
        }
    }
}

pub(super) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

fn write_all(fd: c_int, mut bytes: &[u8]) {
    while !bytes.is_empty() {
        let written = unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) };
        if written <= 0 {
            return;
        }
        bytes = &bytes[written as usize..];
    }
}

/// One marker line, written straight to the rank's file (no-op when off).
pub(super) fn mark(text: &str) {
    if !enabled() {
        return;
    }
    let fd = FD.load(Ordering::Relaxed);
    if fd >= 0 {
        let mut line = Vec::with_capacity(text.len() + 1);
        line.extend_from_slice(text.as_bytes());
        line.push(b'\n');
        write_all(fd, &line);
    }
}

extern "C" fn on_signal(signal: c_int) {
    let fd = FD.load(Ordering::Relaxed);
    if fd >= 0 {
        // Async-signal-safe only: fixed text, a decimal written by hand, the glibc pair.
        let mut digits = [0u8; 12];
        let mut n = signal as u32;
        let mut i = digits.len();
        loop {
            i -= 1;
            digits[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        write_all(fd, b"IG_PRO_CRASH_SIGNAL ");
        write_all(fd, &digits[i..]);
        write_all(fd, b"\n");
        let mut frames = [std::ptr::null_mut::<c_void>(); FRAMES];
        let count = unsafe { backtrace(frames.as_mut_ptr(), FRAMES as c_int) };
        unsafe { backtrace_symbols_fd(frames.as_ptr(), count, fd) };
        write_all(fd, b"IG_PRO_CRASH_END\n");
    }
    // SA_RESETHAND restored the default action: re-raise to die as before.
    unsafe { libc::raise(signal) };
}

pub(super) fn install(root: &std::path::Path, rank: usize) -> Result<()> {
    let path = root.join(format!("rank-{rank}-{}.log", std::process::id()));
    let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
    let fd = unsafe {
        libc::open(name.as_ptr(), libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND | libc::O_CLOEXEC, 0o644)
    };
    if fd < 0 {
        return Err(format!("open {}: {}", path.display(), std::io::Error::last_os_error()).into());
    }
    FD.store(fd, Ordering::Relaxed);
    // Load libgcc's unwinder now: the first backtrace() call may allocate.
    let mut warm = [std::ptr::null_mut::<c_void>(); 4];
    unsafe { backtrace(warm.as_mut_ptr(), 4) };
    // An alternate stack, so a stack overflow can still be reported.
    const STACK: usize = 256 * 1024;
    let stack = Box::leak(vec![0u8; STACK].into_boxed_slice());
    let alt = libc::stack_t { ss_sp: stack.as_mut_ptr().cast(), ss_flags: 0, ss_size: STACK };
    if unsafe { libc::sigaltstack(&alt, std::ptr::null_mut()) } != 0 {
        return Err("sigaltstack failed".into());
    }
    for signal in SIGNALS {
        let mut action: libc::sigaction = unsafe { std::mem::zeroed() };
        action.sa_sigaction = on_signal as usize;
        action.sa_flags = libc::SA_ONSTACK | libc::SA_RESETHAND;
        unsafe { libc::sigemptyset(&mut action.sa_mask) };
        if unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) } != 0 {
            return Err(format!("sigaction({signal}) failed").into());
        }
    }
    ENABLED.store(true, Ordering::Relaxed);
    mark(&format!("IG_PRO_CRASH_DIAG rank={rank} pid={}", std::process::id()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHILD: &str = "IG_PRO_CRASH_DIAG_TEST_CHILD";

    #[test]
    fn off_without_the_environment_variable() {
        if std::env::var_os(ENV).is_none() {
            assert!(requested().unwrap().is_none());
        }
        if std::env::var_os(CHILD).is_none() {
            assert!(!enabled());
            mark("nothing is written");
            assert_eq!(FD.load(Ordering::Relaxed), -1);
        }
    }

    /// Run in a child process (it dies by SIGSEGV): markers, then the signal report.
    #[test]
    #[ignore = "child of signal_report_reaches_the_file"]
    fn crash_child() {
        let Some(dir) = std::env::var_os(CHILD) else { return };
        install(std::path::Path::new(&dir), 7).unwrap();
        mark("layer=3 op=attention rows=256 spans=2");
        unsafe { libc::raise(libc::SIGSEGV) };
    }

    #[test]
    fn signal_report_reaches_the_file() {
        let dir = std::env::temp_dir().join(format!("ig-crash-diag-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "real::pro_crash_diag::tests::crash_child", "--ignored", "--nocapture"])
            .env(CHILD, &dir)
            .status()
            .unwrap();
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.signal(), Some(libc::SIGSEGV), "the child dies by its signal");
        let log = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(text.starts_with("IG_PRO_CRASH_DIAG rank=7 pid="), "{text}");
        assert!(text.contains("layer=3 op=attention rows=256 spans=2\n"), "{text}");
        assert!(text.contains("IG_PRO_CRASH_SIGNAL 11\n"), "{text}");
        assert!(text.contains("IG_PRO_CRASH_END\n"), "{text}");
        assert!(text.lines().filter(|line| line.contains("[0x")).count() >= 3, "a backtrace: {text}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
