//! Build facts compiled into the mxh3 `inferground` binary, the same ones every other model's
//! binary carries: the kernel stamp (sha256 of kernels.toml, first 16 hex digits), the git sha,
//! the release version (the inferground crate's), the profile and target, the compiled-in
//! build-check.toml, and the DT_RPATH of the pinned runtime libraries (the `# lib:` lines of
//! kernels.toml, under `$ORIGIN/inferground-kernels/runtime/`).

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));

    let kernels = dir.join("kernels.toml");
    println!("cargo:rerun-if-changed={}", kernels.display());
    let text = std::fs::read(&kernels).expect("read kernels.toml");
    let digest = Sha256::digest(&text);
    let stamp: String = digest.iter().map(|b| format!("{b:02x}")).collect::<String>()[..16].to_string();
    println!("cargo:rustc-env=IG_KERNEL_STAMP={stamp}");

    let rpath: Vec<String> = String::from_utf8_lossy(&text)
        .lines()
        .filter_map(|l| l.trim().strip_prefix("# lib:"))
        .filter_map(|l| l.split_whitespace().next())
        .map(|d| format!("$ORIGIN/inferground-kernels/runtime/{d}"))
        .collect();
    println!("cargo:rustc-env=IG_RUNTIME_RPATH={}", rpath.join(":"));
    if !rpath.is_empty() {
        // DT_RPATH, not RUNPATH: it also covers the libraries those libraries load.
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags,-rpath,{}", rpath.join(":"));
    }

    let check = dir.join("build-check.toml");
    println!("cargo:rerun-if-changed={}", check.display());
    let check_text = std::fs::read_to_string(&check).unwrap_or_default();
    std::fs::write(out.join("build-check.toml"), check_text).expect("write build-check.toml");

    let root = dir.join("../../../..");
    let version = inferground_version(&root.join("crates/inferground/Cargo.toml"));
    println!("cargo:rustc-env=IG_VERSION={version}");

    let (sha, source) = source_commit(&root);
    println!("cargo:rustc-env=IG_GIT_SHA={sha}");
    println!("cargo:rustc-env=IG_GIT_SHA_SOURCE={source}");
    println!("cargo:rerun-if-env-changed=INFERGROUND_GIT_SHA");
    if source == "git" {
        watch_head(&root);
    }
    println!("cargo:rustc-env=IG_BUILD_PROFILE={}", cargo_profile());
    println!("cargo:rustc-env=IG_RUSTC_TARGET={}", std::env::var("TARGET").unwrap_or_default());
}

/// The release version is the inferground crate's, so `info` reports the same version for every
/// model of a release.
fn inferground_version(manifest: &Path) -> String {
    println!("cargo:rerun-if-changed={}", manifest.display());
    std::fs::read_to_string(manifest)
        .ok()
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("version = \"").and_then(|v| v.strip_suffix('"')).map(str::to_string))
        })
        .unwrap_or_else(|| "unknown".to_string())
}

/// The profile name as `inferground info` reports it for every model: `dev` for the debug
/// directory, otherwise the profile directory (`release`, `release-fast`).
fn cargo_profile() -> String {
    let from_dir = std::env::var("OUT_DIR").ok().and_then(|out| {
        let parts: Vec<String> =
            Path::new(&out).components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let build = parts.iter().rposition(|c| c == "build")?;
        build.checked_sub(1).map(|i| parts[i].clone())
    });
    match from_dir.as_deref() {
        Some("debug") => "dev".into(),
        Some(dir) => dir.to_string(),
        None => std::env::var("PROFILE").unwrap_or_default(),
    }
}

/// Runs git in `root`. `GIT_OPTIONAL_LOCKS=0` keeps `git status` from refreshing the index,
/// which is one of the watched files.
fn git(root: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git").env("GIT_OPTIONAL_LOCKS", "0").arg("-C").arg(root).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Re-stamp when the checkout moves to another commit. Without these triggers an incremental
/// build after a checkout or a pull keeps the commit the first build saw. git names the files
/// itself (`rev-parse --git-path`), so they are right in a linked worktree too, where `.git` is a
/// file: HEAD (a detached checkout), the branch HEAD points at (a commit or a pull on a branch),
/// packed-refs and the index. A path that does not exist is not declared, since cargo would
/// re-run the script on every build.
fn watch_head(root: &Path) {
    let mut watched = vec!["HEAD".to_string(), "index".to_string(), "packed-refs".to_string()];
    if let Some(branch) = git(root, &["symbolic-ref", "-q", "HEAD"]) {
        watched.push(branch);
    }
    for name in watched {
        let Some(raw) = git(root, &["rev-parse", "--git-path", &name]) else {
            continue;
        };
        let path = root.join(raw);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
}

/// Commit the binary is built from, and where it came from, as for every other model: `git` when
/// the repository root is a git checkout (`-dirty` appended when tracked files are modified),
/// else `env` from `INFERGROUND_GIT_SHA` (40 hexadecimal digits, set by ./build.sh for a source
/// tree without git), else `none` (`unknown`).
fn source_commit(root: &Path) -> (String, &'static str) {
    let from_env = std::env::var("INFERGROUND_GIT_SHA").ok().filter(|v| !v.trim().is_empty()).map(|v| {
        let v = v.trim().to_ascii_lowercase();
        if v.len() != 40 || !v.bytes().all(|b| b.is_ascii_hexdigit()) {
            panic!("INFERGROUND_GIT_SHA must be a full 40-digit hexadecimal commit id, got {v:?}");
        }
        v
    });
    let own_checkout = git(root, &["rev-parse", "--show-toplevel"])
        .and_then(|top| std::fs::canonicalize(top).ok())
        .is_some_and(|top| std::fs::canonicalize(root).is_ok_and(|r| r == top));
    if own_checkout {
        if let Some(sha) = git(root, &["rev-parse", "HEAD"]) {
            if from_env.as_deref().is_some_and(|e| e != sha) {
                println!("cargo:warning=INFERGROUND_GIT_SHA differs from the checkout's HEAD {sha}; the checkout wins");
            }
            let dirty = git(root, &["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            return (format!("{sha}{}", if dirty { "-dirty" } else { "" }), "git");
        }
    }
    match from_env {
        Some(sha) => (sha, "env"),
        None => ("unknown".into(), "none"),
    }
}
