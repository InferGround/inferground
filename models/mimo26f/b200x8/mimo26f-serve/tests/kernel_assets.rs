//! The files that describe the installed build agree: `kernels.toml` (what the build fetches), `build-check.toml`
//! (the binary's library path), `assets/` (the release asset specs) and the engine's `installed_kit.json` and
//! `LIBRARY_DIRS` (what the ranks load). Reads the repository only.
use std::path::{Path, PathBuf};

use mimo26f_engine::mimo::installed::LIBRARY_DIRS;

fn serve_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The value of `key = "value"` on this line.
fn value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.strip_prefix(key)?.trim_start().strip_prefix('=')?.trim_start().strip_prefix('"')?.split('"').next()
}

/// One `[[artifact]]` of kernels.toml.
#[derive(Debug, Default)]
struct Artifact {
    name: String,
    kind: String,
    version: String,
    url: String,
    dest: String,
}

/// The artifacts, and the `# lib:` directories in the order of the binary's DT_RPATH (NCCL first).
fn manifest() -> (Vec<Artifact>, Vec<String>) {
    let (mut artifacts, mut dirs) = (Vec::<Artifact>::new(), Vec::new());
    for line in read(&serve_dir().join("kernels.toml")).lines() {
        if line == "[[artifact]]" {
            artifacts.push(Artifact::default());
        } else if let Some(rest) = line.strip_prefix("# lib: ") {
            dirs.push(rest.split_whitespace().next().unwrap().to_owned());
        } else if let Some(a) = artifacts.last_mut() {
            for (key, field) in
                [("name", &mut a.name), ("kind", &mut a.kind), ("version", &mut a.version), ("url", &mut a.url), ("dest", &mut a.dest)]
            {
                if let Some(v) = value(line, key) {
                    *field = v.to_owned();
                }
            }
        }
    }
    dirs.sort_by_key(|d| !d.starts_with("nccl/"));
    (artifacts, dirs)
}

#[test]
fn the_library_directories_are_the_wheels() {
    let (_, dirs) = manifest();
    let rpath: Vec<String> = dirs.iter().map(|d| format!("runtime/{d}")).collect();
    assert_eq!(LIBRARY_DIRS[..rpath.len()], rpath);
    assert_eq!(LIBRARY_DIRS[rpath.len()..], ["runtime/cutlass-dsl/nvidia_cutlass_dsl/cu13/lib"]);
    let check = read(&serve_dir().join("build-check.toml"));
    let listed: Vec<&str> = check.lines().filter_map(|l| l.trim().strip_prefix("\"$ORIGIN/inferground-kernels/")?.split('"').next()).collect();
    assert_eq!(listed, rpath);
}

#[test]
fn every_file_of_the_kit_comes_from_an_artifact() {
    fn paths(v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::String(s) if s.contains('/') => out.push(s.clone()),
            serde_json::Value::Array(a) => a.iter().for_each(|v| paths(v, out)),
            serde_json::Value::Object(m) => m.values().for_each(|v| paths(v, out)),
            _ => {}
        }
    }
    let (artifacts, _) = manifest();
    let installed: Vec<String> = artifacts
        .iter()
        .map(|a| match a.kind.as_str() {
            "runtime" => format!("runtime/{}/", a.dest),
            "kernel" => format!("{}/", a.dest),
            other => panic!("{}: kind {other}", a.name),
        })
        .collect();
    let kit = read(&serve_dir().join("../mimo26f-engine/src/mimo/installed_kit.json"));
    let mut used = Vec::new();
    paths(&serde_json::from_str(&kit).unwrap(), &mut used);
    assert!(used.len() > 36, "{used:?}");
    for p in used.iter().cloned().chain(LIBRARY_DIRS.map(str::to_owned)) {
        let n = installed.iter().filter(|d| format!("{p}/").starts_with(d.as_str())).count();
        assert_eq!(n, 1, "{p}: {n} artifacts install it");
    }
    // And nothing is fetched that no rank loads.
    for (a, d) in artifacts.iter().zip(&installed) {
        let n = used.iter().cloned().chain(LIBRARY_DIRS.map(str::to_owned)).filter(|p| format!("{p}/").starts_with(d.as_str())).count();
        assert!(n > 0, "{}: nothing under {d} is used", a.name);
    }
}

#[test]
fn every_release_asset_is_pinned_at_its_spec_version() {
    let (artifacts, _) = manifest();
    let dir = serve_dir().join("assets");
    assert_eq!(read(&dir.join("SCOPE")).trim(), "mimo26f");
    let mut specs = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "toml") {
            continue;
        }
        specs += 1;
        let text = read(&path);
        let get = |key: &str| text.lines().find_map(|l| value(l, key)).unwrap_or_else(|| panic!("{}: no {key}", path.display()));
        let pinned = artifacts.iter().find(|a| a.name == get("name")).unwrap_or_else(|| panic!("{} is not in kernels.toml", get("name")));
        assert_eq!((pinned.version.as_str(), pinned.dest.as_str(), pinned.kind.as_str()), (get("version"), get("dest"), get("kind")));
        assert!(pinned.url.ends_with(&format!("/mimo26f-{}-{}.tar.gz", get("name"), get("version"))), "{}", pinned.url);
    }
    let ours = artifacts.iter().filter(|a| a.url.contains("/InferGround/inferground/")).count();
    assert!(specs == 8 && ours == specs, "{specs} specs, {ours} pinned");
}
