// Stamp the build with the git sha, so `ig-cli-glm53f --version` identifies exactly
// which commit a report is against. Absent git, or a tarball build, degrades to
// "unknown" instead of failing the build. Mirrors the sibling engine's build.rs.
//
// Fixed 2026-10-23: the rerun triggers must be the *resolved* git paths and the git
// commands must not write the index. The old code declared `../../../.git/HEAD` and
// `../../../.git/index`; in a linked worktree `.git` is a file, so both paths are
// missing and cargo re-runs this script on every invocation, which recompiles
// glm53f-engine and defeats any warm CARGO_TARGET_DIR. `git status` can also refresh the
// index, so it runs with GIT_OPTIONAL_LOCKS=0 to keep the declared inputs stable.
use std::path::{Path, PathBuf};
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(args)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Commit this crate is built from, as `crates/inferground/build.rs` decides it (one
/// `INFERGROUND_GIT_SHA` then stamps both): the git checkout of this repository (a checkout
/// that merely encloses the tree, such as a snapshot unpacked inside another repository,
/// does not count), else `INFERGROUND_GIT_SHA` (40 hexadecimal digits, stored lower-case; a
/// malformed value fails the build), else none. Returns the full commit and whether the
/// checkout has tracked changes.
fn source_commit() -> Option<(String, bool)> {
    let from_env = std::env::var("INFERGROUND_GIT_SHA").ok().filter(|v| !v.trim().is_empty()).map(|v| {
        let v = v.trim().to_ascii_lowercase();
        if v.len() != 40 || !v.bytes().all(|b| b.is_ascii_hexdigit()) {
            panic!("INFERGROUND_GIT_SHA must be a full 40-digit hexadecimal commit id, got {v:?}");
        }
        v
    });
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default()).join("../../../..");
    let own_checkout = git(&["rev-parse", "--show-toplevel"])
        .and_then(|top| std::fs::canonicalize(top).ok())
        .is_some_and(|top| std::fs::canonicalize(&root).is_ok_and(|r| r == top));
    if own_checkout {
        if let Some(sha) = git(&["rev-parse", "HEAD"]).filter(|s| s.len() == 40) {
            if from_env.as_deref().is_some_and(|e| e != sha) {
                println!("cargo:warning=INFERGROUND_GIT_SHA differs from the checkout's HEAD {sha}; the checkout wins");
            }
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            return Some((sha, dirty));
        }
    }
    from_env.map(|sha| (sha, false))
}

fn main() {
    // Internal-only modules (device qualifications and the research CLI the tests include)
    // compile only where their files are: the internal tree lists them in
    // INTERNAL-ONLY.txt, which the public snapshot leaves out together with those files.
    //
    // Several checkouts can share one target directory, and cargo then reuses the build
    // script another checkout compiled, so the list is looked up at run time in the
    // checkout being built (an `env!("CARGO_MANIFEST_DIR")` path named the checkout that
    // compiled the script: a public snapshot built after the internal tree got the internal
    // cfg). Either way one trigger is an absolute path inside this checkout. Cargo records
    // it relative to the workspace, so a build of another checkout does not match it and
    // re-runs this script, in both directions, while repeated builds of one checkout stay
    // fresh.
    println!("cargo:rustc-check-cfg=cfg(glm53f_internal)");
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let internal = manifest_dir.join("INTERNAL-ONLY.txt");
    if internal.is_file() {
        println!("cargo:rerun-if-changed={}", internal.display());
        println!("cargo:rustc-cfg=glm53f_internal");
    } else {
        println!("cargo:rerun-if-changed={}", manifest_dir.join("build.rs").display());
    }
    println!("cargo:rerun-if-env-changed=INFERGROUND_GIT_SHA");
    let commit = source_commit();
    let sha = match &commit {
        Some((full, dirty)) => format!("{}{}", &full[..12], if *dirty { "-dirty" } else { "" }),
        None => "unknown".into(),
    };
    println!("cargo:rustc-env=IG_GIT_SHA={sha}");
    // The full commit for the service workers' `source_commit` (40 hex digits; zeros when
    // unknown).
    let full = commit.map_or_else(|| "0".repeat(40), |(full, _)| full);
    println!("cargo:rustc-env=IG_GIT_SHA_FULL={full}");

    // Re-stamp when HEAD moves, the branch it points at moves, or the index changes.
    // A commit on a branch moves the branch and not HEAD, and need not write the
    // index (an empty commit, or a merge that changes no file), so
    // the branch ref and packed-refs are watched too. `git rev-parse --git-path`
    // resolves them in a normal clone and in a linked worktree (where `.git` is a
    // file and the real paths live under .git/worktrees/<name>/ or the common dir).
    //
    // Never declare a path that does not exist: cargo treats a missing
    // rerun-if-changed path as changed on every build, which is exactly the permanent
    // rebuild this change removes. Older git may return a repo-relative path, so a
    // relative answer is resolved against the worktree root.
    let toplevel = git(&["rev-parse", "--show-toplevel"]).map(PathBuf::from);
    let mut watched = vec!["HEAD".to_string(), "index".to_string(), "packed-refs".to_string()];
    if let Some(branch) = git(&["symbolic-ref", "-q", "HEAD"]) {
        watched.push(branch);
    }
    for name in &watched {
        let Some(raw) = git(&["rev-parse", "--git-path", name]) else {
            continue;
        };
        let mut path = PathBuf::from(&raw);
        if path.is_relative() {
            match &toplevel {
                Some(root) => path = root.join(path),
                None => continue,
            }
        }
        if Path::new(&path).exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}
