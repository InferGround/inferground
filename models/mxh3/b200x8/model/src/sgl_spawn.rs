//! R3 G8b C-1: child processes started without fork.
//! `std::process::Command` starts a child with posix_spawn (glibc: `clone(CLONE_VM | CLONE_VFORK)`, no copy of the
//! parent's page tables) only when it carries no `pre_exec` closure; with one it falls back to fork + exec, and fork
//! copies the page tables of the whole process. The combined server's rank 0 is large (the pinned FL2VA slab, the
//! audio encoder's host bytes, two models' mappings): a fork there cost 107-147 ms per encoder spawn in P2 against
//! 1.7 ms through posix_spawn (P1a2). SGLang starts its ffmpeg children through CPython's subprocess, which uses
//! vfork as well.
//! The encoder's PR_SET_THP_DISABLE (IG_MXH3_ENCODER_NO_THP) is therefore no longer set by a closure in the child:
//! the flag lives on the mm, a vfork child shares the parent's mm, and execve gives the new mm the parent's flag
//! (MMF_DISABLE_THP is in MMF_INIT_MASK, include/linux/sched/coredump.h). So it is set on this process just around
//! the spawn and restored right after, under one global lock (two requests' spawns never interleave their set /
//! restore). While it is set, other threads' new anonymous faults get small pages; the window is the spawn itself
//! (about a millisecond). Children spawned elsewhere in the process during that window inherit the flag as well
//! (ffmpeg decoders: harmless). Linux only. English-only code.

use std::io;
use std::process::{Child, Command};
use std::sync::Mutex;

static SPAWN: Mutex<()> = Mutex::new(());

fn thp_disable(v: libc::c_ulong) -> io::Result<()> {
    // SAFETY: a plain prctl on this process; no pointers.
    if unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, v, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// This process's PR_GET_THP_DISABLE (true: THP disabled for the whole process).
pub fn thp_disabled() -> io::Result<bool> {
    // SAFETY: a plain prctl on this process; no pointers.
    let v = unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, 0 as libc::c_ulong, 0 as libc::c_ulong, 0 as libc::c_ulong,
                                 0 as libc::c_ulong) };
    if v < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(v != 0)
}

/// Spawn `cmd` (which must carry no `pre_exec` closure, so that std uses posix_spawn) under the global spawn lock;
/// `no_thp`: the child starts with THP disabled (the flag set on this process around the spawn, see the module
/// notes; a process that already runs with THP disabled is left as it is). A failure to restore the flag kills the
/// child and is returned.
pub fn spawn(cmd: &mut Command, no_thp: bool) -> io::Result<Child> {
    let _g = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
    if !no_thp {
        return cmd.spawn();
    }
    let toggle = !thp_disabled()?;
    if toggle {
        thp_disable(1)?;
    }
    let r = cmd.spawn();
    if toggle {
        if let Err(e) = thp_disable(0) {
            if let Ok(mut c) = r {
                let _ = c.kill();
                let _ = c.wait();
            }
            return Err(e);
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;

    fn child_thp(no_thp: bool) -> String {
        let mut cmd = Command::new("/bin/cat");
        cmd.arg("/proc/self/status").stdout(Stdio::piped());
        let out = spawn(&mut cmd, no_thp).unwrap().wait_with_output().unwrap();
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        text.lines().find_map(|l| l.strip_prefix("THP_enabled:")).unwrap_or("?").trim().to_string()
    }

    /// this process's flag, read under the spawn lock (no toggle of a concurrent test is in flight)
    fn flag() -> bool {
        let _g = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        thp_disabled().unwrap()
    }

    fn own_thp() -> String {
        let own = std::fs::read_to_string("/proc/self/status").unwrap();
        own.lines().find_map(|l| l.strip_prefix("THP_enabled:")).unwrap().trim().to_string()
    }

    #[test]
    fn child_gets_thp_disabled_and_the_parent_is_restored() {
        let before = flag();
        assert_eq!(child_thp(true), "0");
        assert_eq!(flag(), before);
        // without the flag the child inherits this process's mode (taken under the lock: no toggle is in flight)
        let (child, own) = {
            let _g = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
            let mut cmd = Command::new("/bin/cat");
            cmd.arg("/proc/self/status").stdout(Stdio::piped());
            let out = cmd.spawn().unwrap().wait_with_output().unwrap();
            let text = String::from_utf8(out.stdout).unwrap();
            (text.lines().find_map(|l| l.strip_prefix("THP_enabled:")).unwrap_or("?").trim().to_string(), own_thp())
        };
        assert_eq!(child, own);
    }

    #[test]
    fn concurrent_spawns_never_leak_or_lose_the_flag() {
        // 8 threads, each 25 spawns alternating with and without the flag: every flagged child reports 0, every
        // unflagged child this process's own mode (all spawns go through the lock), and the parent ends as it began
        let before = flag();
        let own = {
            let _g = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
            own_thp()
        };
        let hs: Vec<_> = (0..8).map(|t| {
            let own = own.clone();
            std::thread::spawn(move || {
                for i in 0..25 {
                    let flag = (i + t) % 2 == 0;
                    let got = child_thp(flag);
                    assert_eq!(got, if flag { "0".to_string() } else { own.clone() }, "thread {t} spawn {i}");
                }
            })
        }).collect();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(flag(), before);
    }

    #[test]
    fn spawn_error_restores_the_flag() {
        let before = flag();
        let mut cmd = Command::new("/nonexistent/ffmpeg");
        assert!(spawn(&mut cmd, true).is_err());
        assert_eq!(flag(), before);
    }
}
