//! Map the `model-*` and `hw-*` features to `ig_model` / `ig_hw` cfg values.
//!
//! Generic on purpose: no model name appears here, the value is derived from
//! the feature name (`model-foo` -> `ig_model="foo"`). Counting errors become
//! `ig_model_error` / `ig_hw_error` = "none" | "many"; `src/select.rs` turns
//! them into `compile_error!` with the list of valid values.

use std::process::Command;

fn axis(prefix: &str) -> Vec<String> {
    let mut v: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| k.strip_prefix(prefix).map(|s| s.to_ascii_lowercase().replace('_', "-")))
        .collect();
    v.sort();
    v
}

fn emit(name: &str, values: &[String]) {
    println!("cargo:rustc-check-cfg=cfg({name}, values(any()))");
    println!("cargo:rustc-check-cfg=cfg({name}_error, values(\"none\", \"many\"))");
    match values {
        [] => println!("cargo:rustc-cfg={name}_error=\"none\""),
        [one] => println!("cargo:rustc-cfg={name}=\"{one}\""),
        _ => println!("cargo:rustc-cfg={name}_error=\"many\""),
    }
}

/// The cargo profile name (`release`, `release-fast`, `dev`, ...). `PROFILE`
/// only says `debug` or `release` (a custom profile inheriting from release
/// reports `release`), so the name is read from the target sub-directory in
/// `OUT_DIR` (`<target>[/<triple>]/<profile-dir>/build/<pkg>-<hash>/out`);
/// the `dev` and `test` profiles share the `debug` directory.
fn cargo_profile() -> String {
    let from_dir = std::env::var("OUT_DIR").ok().and_then(|out| {
        let parts: Vec<String> = std::path::Path::new(&out)
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        let build = parts.iter().rposition(|c| c == "build")?;
        build.checked_sub(1).map(|i| parts[i].clone())
    });
    match from_dir.as_deref() {
        Some("debug") => "dev".into(),
        Some(dir) => dir.to_string(),
        None => std::env::var("PROFILE").unwrap_or_default(),
    }
}

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Commit the binary is built from, and where it came from:
///
/// * `git`: the git checkout this workspace lives in (`-dirty` appended when
///   tracked files are modified). A checkout that merely encloses the tree
///   (a snapshot unpacked inside another repository) does not count.
/// * `env`: no such checkout (a snapshot or release-tarball build) and
///   `INFERGROUND_GIT_SHA` is set; it must be 40 hexadecimal digits.
/// * `none`: neither; the commit is reported as `unknown`.
///
/// A malformed `INFERGROUND_GIT_SHA` fails the build even inside a checkout.
fn source_commit() -> (String, &'static str) {
    let from_env = std::env::var("INFERGROUND_GIT_SHA").ok().filter(|v| !v.trim().is_empty()).map(|v| {
        let v = v.trim().to_ascii_lowercase();
        if v.len() != 40 || !v.bytes().all(|b| b.is_ascii_hexdigit()) {
            panic!("INFERGROUND_GIT_SHA must be a full 40-digit hexadecimal commit id, got {v:?}");
        }
        v
    });
    let root = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default()).join("../..");
    let own_checkout = git(&["rev-parse", "--show-toplevel"])
        .and_then(|top| std::fs::canonicalize(top).ok())
        .is_some_and(|top| std::fs::canonicalize(&root).is_ok_and(|r| r == top));
    if own_checkout {
        if let Some(sha) = git(&["rev-parse", "HEAD"]) {
            if from_env.as_deref().is_some_and(|e| e != sha) {
                println!("cargo:warning=INFERGROUND_GIT_SHA differs from the checkout's HEAD {sha}; the checkout wins");
            }
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            return (format!("{sha}{}", if dirty { "-dirty" } else { "" }), "git");
        }
    }
    match from_env {
        Some(sha) => (sha, "env"),
        None => ("unknown".into(), "none"),
    }
}

/// The selected model's serve crate directory: `models/<dir>/<model>-serve`, or
/// `models/<dir>/<hw>/<model>-serve` where each model's code sits under its hardware
/// profile. The layout is found, not assumed: exactly one of them must exist (two is a
/// build error, as a stale copy would decide the binary's runtime paths); none means the
/// model has no serve crate (the mock backend).
fn serve_dir(model: &str, hw: Option<&str>) -> Option<std::path::PathBuf> {
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let models = manifest.join("../../models");
    println!("cargo:rerun-if-changed={}", models.display());
    let name = format!("{model}-serve");
    let mut found: Vec<std::path::PathBuf> = Vec::new();
    for dir in std::fs::read_dir(&models).ok()?.flatten().map(|e| e.path()) {
        let mut candidates = vec![dir.join(&name)];
        if let Some(hw) = hw {
            candidates.push(dir.join(hw).join(&name));
        }
        found.extend(candidates.into_iter().filter(|c| c.is_dir()));
    }
    found.sort();
    match found.as_slice() {
        [] => None,
        [one] => {
            println!("cargo:rerun-if-changed={}", one.display());
            Some(one.clone())
        }
        many => panic!("more than one serve directory for model {model}: {many:?}"),
    }
}

/// A file of the selected model's serve directory (`kernels.toml`, `build-check.toml`), if any.
fn serve_file(dir: Option<&std::path::Path>, file: &str) -> Option<String> {
    let path = dir?.join(file);
    if !path.is_file() {
        return None;
    }
    println!("cargo:rerun-if-changed={}", path.display());
    std::fs::read_to_string(&path).ok()
}

/// A relative path that stays inside the kernel directory.
fn contained(d: &str) -> bool {
    !d.is_empty() && !d.starts_with('/') && !d.split('/').any(|c| c == "..")
}

/// The values of every `# <tag> <dir>` comment line, e.g. `# lib:`.
fn comment_dirs(text: &str, tag: &str) -> Vec<String> {
    text.lines()
        .filter_map(|l| l.trim_start().strip_prefix('#')?.trim_start().strip_prefix(tag))
        .filter_map(|rest| rest.split_whitespace().next())
        .filter(|d| contained(d))
        .map(str::to_string)
        .collect()
}

/// Library directories the binary resolves its libraries from, as
/// paths under `<exe_dir>/inferground-kernels/`: every `# lib: <dir>` line of
/// the selected model's kernels.toml (a pinned runtime directory, under
/// `runtime/`; NCCL directories first so the pinned NCCL wins over any other
/// copy), then every `# asset-lib: <dir>` line (the library directory inside
/// a `kind = "kernel"` release asset, e.g. a C ABI the binary links), which
/// must lie under one of `groups`.
fn runtime_lib_dirs(text: &str, groups: &[String]) -> Vec<String> {
    let mut dirs = comment_dirs(text, "lib:");
    dirs.dedup();
    dirs.sort_by_key(|d| !d.to_ascii_lowercase().contains("nccl"));
    let mut dirs: Vec<String> = dirs.into_iter().map(|d| format!("runtime/{d}")).collect();
    let mut assets = comment_dirs(text, "asset-lib:");
    assets.dedup();
    let under = |d: &str, g: &str| d.strip_prefix(g).is_some_and(|r| r.is_empty() || r.starts_with('/'));
    for d in &assets {
        if !groups.iter().any(|g| under(d, g)) {
            panic!("kernels.toml: '# asset-lib: {d}' is not under the dest of a kind = \"kernel\" artifact");
        }
    }
    dirs.extend(assets);
    dirs
}

/// The `dest` of every `kind = "kernel"` artifact of the selected model's
/// kernels.toml: directories under `<exe_dir>/inferground-kernels/` that
/// `inferground info` checks (with the backend's own `kernel_dirs`). The
/// parser reads the one-key-per-line form the fetcher's kernels.toml files
/// use; values are basic strings.
fn kernel_dirs(text: &str) -> Vec<String> {
    let value = |line: &str, key: &str| -> Option<String> {
        let rest = line.strip_prefix(key)?.trim_start().strip_prefix('=')?.trim_start().strip_prefix('"')?;
        Some(rest[..rest.find('"')?].to_string())
    };
    let mut dirs = Vec::new();
    let (mut in_artifact, mut kind, mut dest) = (false, None::<String>, None::<String>);
    let flush = |kind: &mut Option<String>, dest: &mut Option<String>, dirs: &mut Vec<String>| {
        if let (Some("kernel"), Some(d)) = (kind.as_deref(), dest.as_deref()) {
            dirs.push(d.to_string());
        }
        *kind = None;
        *dest = None;
    };
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') {
            flush(&mut kind, &mut dest, &mut dirs);
            in_artifact = line == "[[artifact]]";
        } else if in_artifact {
            if let Some(v) = value(line, "kind") {
                kind = Some(v);
            } else if let Some(v) = value(line, "dest") {
                dest = Some(v);
            }
        }
    }
    flush(&mut kind, &mut dest, &mut dirs);
    dirs.retain(|d| contained(d));
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| seen.insert(d.clone()));
    dirs
}

fn main() {
    let models = axis("CARGO_FEATURE_MODEL_");
    let hws = axis("CARGO_FEATURE_HW_");
    emit("ig_model", &models);
    emit("ig_hw", &hws);
    println!("cargo:rustc-env=IG_BUILD_MODELS={}", models.join(","));
    // DT_RPATH (not RUNPATH, hence --disable-new-dtags) so the pinned
    // runtime also resolves the indirect dependencies of libraries such as
    // libtorch, whose own RPATH expects one flat site-packages tree.
    // The selected model's serve directory: its kernels.toml gives the runtime RPATH and the
    // kernel groups, its build-check.toml what an official build must have compiled in. A model
    // other than the mock backend without one would build a binary that cannot find its
    // runtime, so that is an error rather than an empty RPATH.
    let serve = match (models.as_slice(), hws.as_slice()) {
        ([model], [hw]) => serve_dir(model, Some(hw)),
        ([model], _) => serve_dir(model, None),
        _ => None,
    };
    if let [model] = models.as_slice() {
        if model != "mock" && serve.is_none() {
            panic!("no serve directory for model {model} (models/<dir>/<model>-serve or models/<dir>/<hw>/<model>-serve)");
        }
    }
    let toml = serve_file(serve.as_deref(), "kernels.toml").unwrap_or_default();
    let groups = kernel_dirs(&toml);
    if let Some(bad) = groups.iter().find(|d| d.contains(':')) {
        panic!("kernels.toml: kernel directory {bad:?} contains ':'");
    }
    println!("cargo:rustc-env=IG_KERNEL_DIRS={}", groups.join(":"));
    if models.len() == 1 {
        let dirs = runtime_lib_dirs(&toml, &groups);
        if !dirs.is_empty() {
            let rpath: Vec<String> = dirs.iter().map(|d| format!("$ORIGIN/inferground-kernels/{d}")).collect();
            println!("cargo:rustc-link-arg-bins=-Wl,--disable-new-dtags,-rpath,{}", rpath.join(":"));
            println!("cargo:rustc-env=IG_RUNTIME_RPATH={}", rpath.join(":"));
        } else {
            println!("cargo:rustc-env=IG_RUNTIME_RPATH=");
        }
    } else {
        println!("cargo:rustc-env=IG_RUNTIME_RPATH=");
    }
    println!("cargo:rustc-env=IG_BUILD_HWS={}", hws.join(","));
    let check = serve_file(serve.as_deref(), "build-check.toml").unwrap_or_default();
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    std::fs::write(out.join("build-check.toml"), check).expect("write OUT_DIR/build-check.toml");

    let (sha, source) = source_commit();
    println!("cargo:rustc-env=IG_GIT_SHA={sha}");
    println!("cargo:rustc-env=IG_GIT_SHA_SOURCE={source}");
    println!("cargo:rustc-env=IG_BUILD_PROFILE={}", cargo_profile());
    println!("cargo:rustc-env=IG_RUSTC_TARGET={}", std::env::var("TARGET").unwrap_or_default());
    println!("cargo:rerun-if-env-changed=INFERGROUND_GIT_SHA");
    if let Some(p) = git(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={p}");
    }
    if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(p) = git(&["rev-parse", "--git-path", &r]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}
