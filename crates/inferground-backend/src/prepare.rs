//! Runtime artifact preparation.
//!
//! Every artifact belongs to exactly one class:
//! * K (code): built by `cargo build` / `build.rs`, shipped next to the binary
//!   in `<exe_dir>/inferground-kernels/`, checked against the build stamp;
//! * W (weights-derived): produced by `prepare` from the official weights;
//! * R (runtime tuning): produced by the last, skippable, `prepare` step.
//!
//! W and R artifacts live in the cache directory:
//!
//! ```text
//! <cache-dir>/
//!   artifacts/<model>/<hw>/<weights_sha[:16]>-<layout_ver>[-<variant>]/
//!     manifest.json
//!     <artifacts>
//!   kv/<model>/<hw>/<weights_sha[:16]>/      # disk KV tier
//!   locks/
//! ```
//!
//! The framework here (model-agnostic) owns the directory layout, the
//! manifest, the `flock` mutual exclusion, the build-into-`.tmp-<pid>`-then-
//! rename protocol and the verify-then-auto-prepare flow. Each model crate
//! implements [`Prepare`] with its own artifact list and build steps.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// Bytes of each file hashed for the quick weights manifest: the manifest
/// hashes (name, size, sha256 of the first 1 MiB) per file, because hashing
/// the full weights at every start is too slow.
pub const WEIGHTS_HEAD_BYTES: usize = 1 << 20;

/// The official weights directory plus its quick manifest hash.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightsInfo {
    /// Absolute weights directory.
    pub path: PathBuf,
    /// Parsed `config.json`.
    pub config: serde_json::Value,
    /// Parsed `generation_config.json`, if present.
    pub generation_config: Option<serde_json::Value>,
    /// Quick manifest hash (hex sha256), see [`WeightsInfo::open`].
    pub manifest_sha256: String,
    /// Number of files covered by the manifest hash.
    pub files: u32,
}

impl WeightsInfo {
    /// Open a weights directory and compute its quick manifest hash.
    ///
    /// Covered files: `*.safetensors`, `config.json`, `tokenizer*`,
    /// `chat_template*`, sorted by file name. Each contributes the line
    /// `"<name>\t<size>\t<sha256 of the first 1 MiB>\n"`; the manifest hash is
    /// the sha256 of the concatenated lines.
    pub fn open(path: &Path) -> Result<Self> {
        let path = fs::canonicalize(path)
            .with_context(|| format!("weights directory {} not found", path.display()))?;
        let config_path = path.join("config.json");
        let config: serde_json::Value = read_json(&config_path)
            .with_context(|| format!("{} is not an HF weights directory", path.display()))?;
        let gen_path = path.join("generation_config.json");
        let generation_config = if gen_path.exists() { Some(read_json(&gen_path)?) } else { None };

        let mut names: Vec<String> = fs::read_dir(&path)?
            .filter_map(|e| e.ok())
            .filter(|e| e.file_type().map(|t| t.is_file() || t.is_symlink()).unwrap_or(false))
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| {
                n.ends_with(".safetensors")
                    || n == "config.json"
                    || n.starts_with("tokenizer")
                    || n.starts_with("chat_template")
            })
            .collect();
        names.sort();
        let mut outer = Sha256::new();
        for name in &names {
            let p = path.join(name);
            let size = fs::metadata(&p)?.len();
            let head = hash_head(&p, WEIGHTS_HEAD_BYTES)?;
            outer.update(format!("{name}\t{size}\t{head}\n").as_bytes());
        }
        Ok(Self {
            path,
            config,
            generation_config,
            manifest_sha256: hex(&outer.finalize()),
            files: names.len() as u32,
        })
    }

    /// `config.json` `architectures[0]`, if present.
    pub fn architecture(&self) -> Option<&str> {
        self.config.get("architectures")?.get(0)?.as_str()
    }
}

fn read_json(p: &Path) -> Result<serde_json::Value> {
    let text = fs::read_to_string(p).with_context(|| format!("read {}", p.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", p.display()))
}

// ---------------------------------------------------------------------------
// Keys, specs, records, manifest
// ---------------------------------------------------------------------------

/// Hardware profile id (the `hw-*` feature suffix, e.g. `b200x8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HwId(pub &'static str);

/// GPUs a prepare step may use. Released before `serve` launches workers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuSet(pub Vec<u32>);

/// Artifact directory key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ArtifactKey {
    /// Model id.
    pub model: String,
    /// Hardware id.
    pub hw: String,
    /// First 16 hex digits of the weights manifest hash.
    pub weights_sha16: String,
    /// Layout version of the W artifacts; bump on any format change.
    pub layout_version: u32,
    /// Optional variant suffix (e.g. a hash of the scheduler configuration
    /// the artifacts are bound to). `[a-z0-9]` only.
    pub variant: Option<String>,
}

impl ArtifactKey {
    /// Key for `weights` with the given layout version.
    pub fn new(model: &str, hw: HwId, weights: &WeightsInfo, layout_version: u32) -> Self {
        Self {
            model: model.to_string(),
            hw: hw.0.to_string(),
            weights_sha16: weights.manifest_sha256.chars().take(16).collect(),
            layout_version,
            variant: None,
        }
    }

    /// Leaf directory name: `<sha16>-<layout>[-<variant>]`.
    pub fn dir_name(&self) -> String {
        match &self.variant {
            Some(v) => format!("{}-{}-{}", self.weights_sha16, self.layout_version, v),
            None => format!("{}-{}", self.weights_sha16, self.layout_version),
        }
    }

    /// Lock file name under `<cache-dir>/locks/`.
    pub fn lock_name(&self) -> String {
        format!("{}-{}-{}.lock", self.model, self.hw, self.dir_name())
    }
}

/// Artifact class (K-class artifacts never appear in the cache directory).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactClass {
    /// Weights-derived.
    W,
    /// Runtime tuning; skippable (compiled-in defaults apply when missing).
    R,
}

/// One planned artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactSpec {
    /// Name; also the file or directory name under the artifact directory.
    pub name: String,
    /// Class.
    pub class: ArtifactClass,
    /// Estimated build time (progress display).
    pub est_seconds: u64,
    /// Estimated size (disk-space check before starting).
    pub est_bytes: u64,
    /// Needs GPUs.
    pub needs_gpu: bool,
}

/// One built artifact, as recorded in the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRecord {
    /// Name (relative path under the artifact directory).
    pub name: String,
    /// Class.
    pub class: ArtifactClass,
    /// [`hash_path`] of the artifact.
    pub sha256: String,
    /// Total bytes.
    pub bytes: u64,
}

impl ArtifactRecord {
    /// Record an artifact that was written to `out_dir/<name>`.
    pub fn from_path(name: &str, class: ArtifactClass, out_dir: &Path) -> Result<Self> {
        let p = out_dir.join(name);
        let (sha256, bytes) = hash_path(&p)?;
        Ok(Self { name: name.to_string(), class, sha256, bytes })
    }
}

/// Weights section of the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestWeights {
    /// Weights directory at prepare time.
    pub path: String,
    /// Quick manifest hash.
    pub manifest_sha256: String,
    /// Files covered.
    pub files: u32,
}

/// Binary section of the manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBinary {
    /// sha256 of the executable that ran prepare.
    pub sha256: String,
    /// Git commit the binary was built from.
    pub git_sha: String,
    /// K-class kernel stamp.
    pub kernel_stamp: String,
}

/// `manifest.json` of an artifact directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// Model id.
    pub model: String,
    /// Hardware id.
    pub hw: String,
    /// Layout version.
    pub layout_version: u32,
    /// Weights.
    pub weights: ManifestWeights,
    /// Binary.
    pub binary: ManifestBinary,
    /// Artifacts.
    pub artifacts: Vec<ArtifactRecord>,
    /// RFC 3339 UTC creation time.
    pub created: String,
    /// Wall time of the prepare run.
    pub prepare_seconds: u64,
}

impl Manifest {
    /// Record of the named artifact.
    pub fn get(&self, name: &str) -> Option<&ArtifactRecord> {
        self.artifacts.iter().find(|a| a.name == name)
    }
}

/// Kind of a verification problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactIssueKind {
    /// Planned but absent from the manifest or the directory.
    Missing,
    /// Size or sha256 differs from the manifest.
    Corrupt(String),
}

/// One verification problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactIssue {
    /// Artifact name.
    pub name: String,
    /// What is wrong.
    pub kind: ArtifactIssueKind,
}

// ---------------------------------------------------------------------------
// Model-side trait
// ---------------------------------------------------------------------------

/// Implemented by every model crate.
pub trait Prepare {
    /// Artifact directory key from the weights manifest and layout version;
    /// must not read large files.
    fn artifact_key(weights: &WeightsInfo, hw: HwId) -> ArtifactKey;

    /// W and R artifacts this model needs, with estimates for progress and
    /// disk-space checks. May reject the weights (wrong architecture) by
    /// returning an error naming the expected and the actual architecture.
    fn plan(weights: &WeightsInfo) -> Result<Vec<ArtifactSpec>>;

    /// Build one artifact into `out_dir/<spec.name>`. Must be re-entrant and
    /// must not leave a partial result on failure (the framework builds into
    /// a temporary directory and only renames it into place when everything
    /// verified). The weights directory is read-only.
    fn build(spec: &ArtifactSpec, weights: &WeightsInfo, out_dir: &Path, gpus: &GpuSet)
        -> Result<ArtifactRecord>;

    /// Fast start-up check against the manifest; returns missing or corrupt
    /// items. [`default_verify`] is the usual implementation.
    fn verify(plan: &[ArtifactSpec], manifest: &Manifest, dir: &Path) -> Vec<ArtifactIssue> {
        default_verify(plan, manifest, dir, QUICK_SHA_LIMIT)
    }
}

/// Artifacts up to this size are fully re-hashed by [`default_verify`];
/// larger ones are checked by size only (use `--verify-artifacts=full` to
/// force hashing).
pub const QUICK_SHA_LIMIT: u64 = 64 << 20;

/// Check every planned artifact: present in the manifest, present on disk,
/// size equal, and (up to `sha_limit` bytes) sha256 equal. R-class items that
/// are absent from the manifest are not reported (they are optional).
pub fn default_verify(
    plan: &[ArtifactSpec],
    manifest: &Manifest,
    dir: &Path,
    sha_limit: u64,
) -> Vec<ArtifactIssue> {
    let mut out = Vec::new();
    for spec in plan {
        let Some(rec) = manifest.get(&spec.name) else {
            if spec.class == ArtifactClass::W {
                out.push(ArtifactIssue { name: spec.name.clone(), kind: ArtifactIssueKind::Missing });
            }
            continue;
        };
        let p = dir.join(&rec.name);
        if !p.exists() {
            out.push(ArtifactIssue { name: rec.name.clone(), kind: ArtifactIssueKind::Missing });
            continue;
        }
        let bytes = match size_path(&p) {
            Ok(b) => b,
            Err(e) => {
                out.push(ArtifactIssue { name: rec.name.clone(), kind: ArtifactIssueKind::Corrupt(e.to_string()) });
                continue;
            }
        };
        if bytes != rec.bytes {
            out.push(ArtifactIssue {
                name: rec.name.clone(),
                kind: ArtifactIssueKind::Corrupt(format!("size {bytes} != manifest {}", rec.bytes)),
            });
            continue;
        }
        if rec.bytes <= sha_limit {
            match hash_path(&p) {
                Ok((sha, _)) if sha == rec.sha256 => {}
                Ok((sha, _)) => out.push(ArtifactIssue {
                    name: rec.name.clone(),
                    kind: ArtifactIssueKind::Corrupt(format!("sha256 {sha} != manifest {}", rec.sha256)),
                }),
                Err(e) => out.push(ArtifactIssue {
                    name: rec.name.clone(),
                    kind: ArtifactIssueKind::Corrupt(e.to_string()),
                }),
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Framework driver
// ---------------------------------------------------------------------------

/// Cache directory layout helper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheDir {
    /// Root (`--cache-dir`, default `~/.cache/inferground`).
    pub root: PathBuf,
}

impl CacheDir {
    /// Wrap a root directory.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Default root: `$XDG_CACHE_HOME/inferground` or `~/.cache/inferground`.
    pub fn default_root() -> PathBuf {
        if let Some(x) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(x).join("inferground");
        }
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
        home.join(".cache").join("inferground")
    }

    /// Artifact directory for a key.
    pub fn artifact_dir(&self, key: &ArtifactKey) -> PathBuf {
        self.root.join("artifacts").join(&key.model).join(&key.hw).join(key.dir_name())
    }

    /// Disk KV tier directory.
    pub fn kv_dir(&self, key: &ArtifactKey) -> PathBuf {
        self.root.join("kv").join(&key.model).join(&key.hw).join(&key.weights_sha16)
    }

    /// Lock directory.
    pub fn locks_dir(&self) -> PathBuf {
        self.root.join("locks")
    }
}

/// Options of [`ensure_prepared`].
pub struct PrepareOptions<'a> {
    /// Cache directory.
    pub cache: CacheDir,
    /// Prepare missing artifacts automatically (`serve` default); `false`
    /// only reports them (`--no-auto-prepare`).
    pub auto_prepare: bool,
    /// Force a rebuild of every artifact (`prepare --force`).
    pub force: bool,
    /// Skip R-class steps.
    pub skip_runtime_tuning: bool,
    /// Maximum wait for another process holding the lock (`--prepare-wait`).
    pub lock_wait: Duration,
    /// GPUs prepare may use.
    pub gpus: GpuSet,
    /// Re-hash every artifact on verification (`--verify-artifacts full`),
    /// not only those up to [`QUICK_SHA_LIMIT`].
    pub full_verify: bool,
    /// Binary identity recorded in the manifest.
    pub binary: ManifestBinary,
    /// Progress sink (one line per call).
    pub progress: &'a mut dyn FnMut(&str),
}

/// A verified artifact directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    /// Artifact directory.
    pub dir: PathBuf,
    /// Its manifest.
    pub manifest: Manifest,
    /// True when this call built something.
    pub built: bool,
}

/// Verify the artifact directory for `weights`; build what is missing or
/// corrupt when `auto_prepare` is set; otherwise report what is missing and
/// fail.
pub fn ensure_prepared<P: Prepare>(
    model: &str,
    hw: HwId,
    weights: &WeightsInfo,
    opts: &mut PrepareOptions<'_>,
) -> Result<Prepared> {
    let key = P::artifact_key(weights, hw);
    let plan = P::plan(weights)?;
    let dir = opts.cache.artifact_dir(&key);
    let full_verify = opts.full_verify;

    let check = |dir: &Path| -> Result<Option<(Manifest, Vec<ArtifactIssue>)>> {
        let mpath = dir.join("manifest.json");
        if !mpath.exists() {
            return Ok(None);
        }
        let m: Manifest = serde_json::from_str(&fs::read_to_string(&mpath)?)
            .with_context(|| format!("parse {}", mpath.display()))?;
        if m.weights.manifest_sha256 != weights.manifest_sha256 {
            bail!(
                "{}: weights manifest {} does not match {} (directory key collision)",
                mpath.display(),
                m.weights.manifest_sha256,
                weights.manifest_sha256
            );
        }
        let mut issues = P::verify(&plan, &m, dir);
        if full_verify {
            for i in default_verify(&plan, &m, dir, u64::MAX) {
                if !issues.iter().any(|x| x.name == i.name) {
                    issues.push(i);
                }
            }
        }
        Ok(Some((m, issues)))
    };

    if !opts.force {
        if let Some((m, issues)) = check(&dir)? {
            if issues.is_empty() {
                return Ok(Prepared { dir, manifest: m, built: false });
            }
        }
    }

    if !opts.auto_prepare && !opts.force {
        let missing: Vec<String> = match check(&dir)? {
            Some((_, issues)) => issues.iter().map(|i| format!("{} ({:?})", i.name, i.kind)).collect(),
            None => plan.iter().filter(|s| s.class == ArtifactClass::W).map(|s| s.name.clone()).collect(),
        };
        bail!(
            "runtime artifacts missing or corrupt in {}: {}; run `inferground prepare` or drop --no-auto-prepare",
            dir.display(),
            missing.join(", ")
        );
    }

    fs::create_dir_all(opts.cache.locks_dir())?;
    let parent = dir.parent().context("artifact dir has no parent")?.to_path_buf();
    fs::create_dir_all(&parent)?;
    let lock_path = opts.cache.locks_dir().join(key.lock_name());
    let _lock = FileLock::acquire(&lock_path, opts.lock_wait, &mut *opts.progress)?;

    // Another process may have finished while we waited.
    let existing = check(&dir)?;
    if !opts.force {
        if let Some((m, issues)) = &existing {
            if issues.is_empty() {
                return Ok(Prepared { dir, manifest: m.clone(), built: false });
            }
        }
    }

    // We hold the lock: any temporary directory left next to the target is a
    // leftover of an interrupted run.
    remove_stale_tmp(&parent)?;
    let tmp = parent.join(format!(".tmp-{}", std::process::id()));
    fs::create_dir_all(&tmp)?;

    let started = Instant::now();
    let mut records: Vec<ArtifactRecord> = Vec::new();
    let mut to_build: Vec<&ArtifactSpec> = Vec::new();
    for spec in &plan {
        if spec.class == ArtifactClass::R && opts.skip_runtime_tuning {
            continue;
        }
        // Keep items that verified fine by moving them into the new directory.
        let keep = !opts.force
            && existing.as_ref().is_some_and(|(m, issues)| {
                m.get(&spec.name).is_some() && !issues.iter().any(|i| i.name == spec.name)
            });
        if keep {
            let (m, _) = existing.as_ref().expect("checked above");
            fs::rename(dir.join(&spec.name), tmp.join(&spec.name))
                .with_context(|| format!("move verified artifact {}", spec.name))?;
            records.push(m.get(&spec.name).expect("checked above").clone());
        } else {
            to_build.push(spec);
        }
    }

    let need: u64 = to_build.iter().map(|s| s.est_bytes).sum();
    if let Some(free) = free_bytes(&parent) {
        if need > free {
            let _ = fs::remove_dir_all(&tmp);
            bail!(
                "not enough disk space in {}: prepare needs about {} GiB, {} GiB available",
                parent.display(),
                need >> 30,
                free >> 30
            );
        }
    }

    let n = to_build.len();
    for (i, spec) in to_build.iter().enumerate() {
        (opts.progress)(&format!(
            "prepare [{}/{}] {} (class {:?}, estimated {} s)",
            i + 1,
            n,
            spec.name,
            spec.class,
            spec.est_seconds
        ));
        let t0 = Instant::now();
        let rec = P::build(spec, weights, &tmp, &opts.gpus)
            .with_context(|| format!("prepare step {} failed", spec.name))?;
        if rec.name != spec.name {
            bail!("prepare step {} recorded artifact {}", spec.name, rec.name);
        }
        (opts.progress)(&format!("prepare [{}/{}] {} done in {} s", i + 1, n, spec.name, t0.elapsed().as_secs()));
        records.push(rec);
    }

    let manifest = Manifest {
        model: model.to_string(),
        hw: hw.0.to_string(),
        layout_version: key.layout_version,
        weights: ManifestWeights {
            path: weights.path.display().to_string(),
            manifest_sha256: weights.manifest_sha256.clone(),
            files: weights.files,
        },
        binary: opts.binary.clone(),
        artifacts: records,
        created: rfc3339_utc(SystemTime::now()),
        prepare_seconds: started.elapsed().as_secs(),
    };
    // Verify what was just built before publishing it (full hashes).
    let issues = default_verify(&plan, &manifest, &tmp, u64::MAX);
    if !issues.is_empty() {
        bail!("artifacts failed verification right after prepare: {issues:?}");
    }
    write_atomic(&tmp.join("manifest.json"), serde_json::to_string_pretty(&manifest)?.as_bytes())?;

    if dir.exists() {
        let old = parent.join(format!(".tmp-old-{}", std::process::id()));
        fs::rename(&dir, &old)?;
        fs::rename(&tmp, &dir)?;
        let _ = fs::remove_dir_all(&old);
    } else {
        fs::rename(&tmp, &dir)?;
    }
    sync_dir(&parent);
    Ok(Prepared { dir, manifest, built: true })
}

fn remove_stale_tmp(parent: &Path) -> Result<()> {
    for e in fs::read_dir(parent)? {
        let e = e?;
        if e.file_name().to_string_lossy().starts_with(".tmp-") {
            fs::remove_dir_all(e.path())
                .with_context(|| format!("remove stale {}", e.path().display()))?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hashing and file helpers
// ---------------------------------------------------------------------------

/// K-class kernel stamp of a model build: the first 16 hex digits of the
/// sha256 of the model's `kernels.toml`. `scripts/build/fetch-artifacts.py`
/// writes the same value to `<exe_dir>/inferground-kernels/STAMP`; a backend
/// returns it from `build_info()` as
/// `kernel_stamp(include_bytes!("../kernels.toml"))`, so a binary and a
/// kernel directory from different manifests are detected at start-up.
pub fn kernel_stamp(kernels_toml: &[u8]) -> String {
    hex(&Sha256::digest(kernels_toml))[..16].to_string()
}

/// Status of one planned artifact for `inferground prepare --plan`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanRow {
    /// The planned artifact.
    pub spec: ArtifactSpec,
    /// `ok`, `missing` or `corrupt: <reason>` (quick verification).
    pub state: String,
}

/// The artifact plan and its current state, without building anything:
/// the directory, one row per artifact, the bytes still to build and the
/// free bytes of the cache file system.
pub fn plan_status<P: Prepare>(
    hw: HwId,
    weights: &WeightsInfo,
    cache: &CacheDir,
) -> Result<(PathBuf, Vec<PlanRow>, u64, Option<u64>)> {
    let key = P::artifact_key(weights, hw);
    let plan = P::plan(weights)?;
    let dir = cache.artifact_dir(&key);
    let manifest: Option<Manifest> = fs::read_to_string(dir.join("manifest.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok());
    let issues = manifest.as_ref().map(|m| P::verify(&plan, m, &dir)).unwrap_or_default();
    let mut need = 0;
    let rows = plan
        .into_iter()
        .map(|spec| {
            let state = match (&manifest, issues.iter().find(|i| i.name == spec.name)) {
                (None, _) => "missing".to_string(),
                (Some(_), Some(i)) => match &i.kind {
                    ArtifactIssueKind::Missing => "missing".to_string(),
                    ArtifactIssueKind::Corrupt(why) => format!("corrupt: {why}"),
                },
                (Some(m), None) if m.get(&spec.name).is_none() => "missing (optional)".to_string(),
                (Some(_), None) => "ok".to_string(),
            };
            if state != "ok" {
                need += spec.est_bytes;
            }
            PlanRow { spec, state }
        })
        .collect();
    let mut probe = dir.clone();
    while !probe.exists() {
        if !probe.pop() {
            break;
        }
    }
    Ok((dir, rows, need, free_bytes(&probe)))
}

/// Lower-case hex.
pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn hash_head(p: &Path, limit: usize) -> Result<String> {
    let mut f = fs::File::open(p).with_context(|| format!("open {}", p.display()))?;
    let mut buf = vec![0u8; limit];
    let mut n = 0;
    while n < limit {
        let k = f.read(&mut buf[n..])?;
        if k == 0 {
            break;
        }
        n += k;
    }
    Ok(hex(&Sha256::digest(&buf[..n])))
}

/// Full sha256 of a file.
pub fn hash_file(p: &Path) -> Result<String> {
    let mut f = fs::File::open(p).with_context(|| format!("open {}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let k = f.read(&mut buf)?;
        if k == 0 {
            break;
        }
        h.update(&buf[..k]);
    }
    Ok(hex(&h.finalize()))
}

/// sha256 and size of a file, or of a directory tree. A directory hashes as
/// the sha256 of the lines `"<relative path>\t<size>\t<file sha256>\n"` of all
/// regular files, sorted by relative path.
pub fn hash_path(p: &Path) -> Result<(String, u64)> {
    let meta = fs::metadata(p).with_context(|| format!("stat {}", p.display()))?;
    if meta.is_file() {
        return Ok((hash_file(p)?, meta.len()));
    }
    let mut files = Vec::new();
    walk(p, p, &mut files)?;
    files.sort();
    let mut h = Sha256::new();
    let mut total = 0;
    for rel in files {
        let fp = p.join(&rel);
        let size = fs::metadata(&fp)?.len();
        total += size;
        h.update(format!("{}\t{}\t{}\n", rel, size, hash_file(&fp)?).as_bytes());
    }
    Ok((hex(&h.finalize()), total))
}

fn size_path(p: &Path) -> Result<u64> {
    let meta = fs::metadata(p)?;
    if meta.is_file() {
        return Ok(meta.len());
    }
    let mut files = Vec::new();
    walk(p, p, &mut files)?;
    let mut total = 0;
    for rel in files {
        total += fs::metadata(p.join(rel))?.len();
    }
    Ok(total)
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) -> Result<()> {
    for e in fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        let t = fs::metadata(&p)?;
        if t.is_dir() {
            walk(root, &p, out)?;
        } else if t.is_file() {
            out.push(p.strip_prefix(root).expect("under root").to_string_lossy().into_owned());
        }
    }
    Ok(())
}

/// Write a file through `<path>.part` + fsync + rename.
pub fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let part = path.with_extension("part");
    {
        let mut f = fs::File::create(&part)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    fs::rename(&part, path)?;
    Ok(())
}

fn sync_dir(p: &Path) {
    if let Ok(f) = fs::File::open(p) {
        let _ = f.sync_all();
    }
}

/// RFC 3339 UTC timestamp with second precision.
pub fn rfc3339_utc(t: SystemTime) -> String {
    let secs = t.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Civil-from-days (H. Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

#[cfg(unix)]
fn free_bytes(p: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe_zeroed_statvfs();
    // SAFETY: `c` is a valid NUL-terminated path and `st` is a valid out pointer.
    #[allow(unsafe_code)]
    let rc = unsafe { libc::statvfs(c.as_ptr(), &mut st) };
    if rc != 0 {
        return None;
    }
    #[allow(clippy::unnecessary_cast)] // field types differ across libc targets
    Some(st.f_bavail as u64 * st.f_frsize as u64)
}

#[cfg(unix)]
fn unsafe_zeroed_statvfs() -> libc::statvfs {
    // SAFETY: statvfs is a plain C struct; all-zero is a valid bit pattern.
    #[allow(unsafe_code)]
    unsafe {
        std::mem::zeroed()
    }
}

#[cfg(not(unix))]
fn free_bytes(_p: &Path) -> Option<u64> {
    None
}

/// Exclusive advisory lock (`flock(LOCK_EX)`) released on drop.
pub struct FileLock {
    _file: fs::File,
}

impl FileLock {
    /// Acquire, polling once per second for at most `wait`.
    pub fn acquire(path: &Path, wait: Duration, progress: &mut dyn FnMut(&str)) -> Result<Self> {
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(path)
            .with_context(|| format!("open lock {}", path.display()))?;
        let deadline = Instant::now() + wait;
        let mut announced = false;
        loop {
            if try_flock(&file)? {
                return Ok(Self { _file: file });
            }
            if !announced {
                progress(&format!(
                    "another process is preparing the same artifacts ({}); waiting up to {} s",
                    path.display(),
                    wait.as_secs()
                ));
                announced = true;
            }
            if Instant::now() >= deadline {
                bail!("timed out after {} s waiting for {}", wait.as_secs(), path.display());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }
}

#[cfg(unix)]
fn try_flock(f: &fs::File) -> Result<bool> {
    use std::os::unix::io::AsRawFd;
    // SAFETY: the fd is owned by `f` and valid for the duration of the call.
    #[allow(unsafe_code)]
    let rc = unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
        Ok(false)
    } else {
        Err(err.into())
    }
}

#[cfg(not(unix))]
fn try_flock(_f: &fs::File) -> Result<bool> {
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn scratch(tag: &str) -> PathBuf {
        let base = std::env::var_os("CARGO_TARGET_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let p = base.join(format!("ig-prepare-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn fake_weights(dir: &Path) -> WeightsInfo {
        fs::write(dir.join("config.json"), r#"{"architectures":["FakeForCausalLM"]}"#).unwrap();
        fs::write(dir.join("model-00001.safetensors"), vec![7u8; 4096]).unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(dir.join("README.md"), "not hashed").unwrap();
        WeightsInfo::open(dir).unwrap()
    }

    static BUILDS: AtomicU32 = AtomicU32::new(0);
    static FAIL_SECOND: AtomicU32 = AtomicU32::new(0);
    /// Tests sharing the counters above run one at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Fake;
    impl Prepare for Fake {
        fn artifact_key(w: &WeightsInfo, hw: HwId) -> ArtifactKey {
            ArtifactKey::new("fake", hw, w, 1)
        }
        fn plan(_w: &WeightsInfo) -> Result<Vec<ArtifactSpec>> {
            Ok(vec![
                ArtifactSpec { name: "a.bin".into(), class: ArtifactClass::W, est_seconds: 1, est_bytes: 10, needs_gpu: false },
                ArtifactSpec { name: "b".into(), class: ArtifactClass::W, est_seconds: 1, est_bytes: 10, needs_gpu: false },
            ])
        }
        fn build(spec: &ArtifactSpec, _w: &WeightsInfo, out: &Path, _g: &GpuSet) -> Result<ArtifactRecord> {
            BUILDS.fetch_add(1, Ordering::SeqCst);
            if spec.name == "b" {
                if FAIL_SECOND.load(Ordering::SeqCst) == 1 {
                    bail!("injected failure");
                }
                fs::create_dir_all(out.join("b/sub")).unwrap();
                fs::write(out.join("b/sub/x"), b"xx").unwrap();
            } else {
                fs::write(out.join(&spec.name), b"hello").unwrap();
            }
            ArtifactRecord::from_path(&spec.name, spec.class, out)
        }
    }

    #[test]
    fn prepare_lifecycle() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let root = scratch("life");
        let wdir = root.join("w");
        fs::create_dir_all(&wdir).unwrap();
        let w = fake_weights(&wdir);
        assert_eq!(w.files, 3);
        assert_eq!(w.architecture(), Some("FakeForCausalLM"));
        let mut log = Vec::new();
        let mut progress = |s: &str| log.push(s.to_string());
        let mut opts = PrepareOptions {
            cache: CacheDir::new(root.join("cache")),
            auto_prepare: false,
            force: false,
            skip_runtime_tuning: false,
            lock_wait: Duration::from_secs(5),
            gpus: GpuSet::default(),
            full_verify: false,
            binary: ManifestBinary::default(),
            progress: &mut progress,
        };
        // No auto prepare: fails and names the missing items.
        let err = ensure_prepared::<Fake>("fake", HwId("hw"), &w, &mut opts).unwrap_err();
        assert!(err.to_string().contains("a.bin"), "{err}");

        // Interrupted run leaves only a .tmp-* directory, never the target.
        opts.auto_prepare = true;
        FAIL_SECOND.store(1, Ordering::SeqCst);
        assert!(ensure_prepared::<Fake>("fake", HwId("hw"), &w, &mut opts).is_err());
        let key = Fake::artifact_key(&w, HwId("hw"));
        let dir = opts.cache.artifact_dir(&key);
        assert!(!dir.exists());

        FAIL_SECOND.store(0, Ordering::SeqCst);
        let p = ensure_prepared::<Fake>("fake", HwId("hw"), &w, &mut opts).unwrap();
        assert!(p.built);
        assert_eq!(p.manifest.artifacts.len(), 2);
        let leftovers: Vec<_> = fs::read_dir(dir.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "stale tmp dirs left behind");

        // Second run verifies and builds nothing.
        let before = BUILDS.load(Ordering::SeqCst);
        let p2 = ensure_prepared::<Fake>("fake", HwId("hw"), &w, &mut opts).unwrap();
        assert!(!p2.built);
        assert_eq!(BUILDS.load(Ordering::SeqCst), before);

        // Corrupt one item: only that item is rebuilt.
        fs::write(dir.join("a.bin"), b"HELLO").unwrap();
        let p3 = ensure_prepared::<Fake>("fake", HwId("hw"), &w, &mut opts).unwrap();
        assert!(p3.built);
        assert_eq!(BUILDS.load(Ordering::SeqCst), before + 1);
        assert_eq!(fs::read(dir.join("a.bin")).unwrap(), b"hello");
        assert!(dir.join("b/sub/x").exists());
    }

    #[test]
    fn plan_status_reports_missing_ok_and_corrupt() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let root = scratch("plan");
        let wdir = root.join("w");
        fs::create_dir_all(&wdir).unwrap();
        let w = fake_weights(&wdir);
        let cache = CacheDir::new(root.join("cache"));
        let (_, rows, need, _) = plan_status::<Fake>(HwId("hw"), &w, &cache).unwrap();
        assert!(rows.iter().all(|r| r.state == "missing"));
        assert_eq!(need, 20);
        let mut progress = |_: &str| {};
        let mut opts = PrepareOptions {
            cache: cache.clone(),
            auto_prepare: true,
            force: false,
            skip_runtime_tuning: false,
            lock_wait: Duration::from_secs(5),
            gpus: GpuSet::default(),
            full_verify: true,
            binary: ManifestBinary::default(),
            progress: &mut progress,
        };
        FAIL_SECOND.store(0, Ordering::SeqCst);
        let p = ensure_prepared::<Fake>("fake", HwId("hw"), &w, &mut opts).unwrap();
        let (dir, rows, need, _) = plan_status::<Fake>(HwId("hw"), &w, &cache).unwrap();
        assert_eq!(dir, p.dir);
        assert!(rows.iter().all(|r| r.state == "ok"), "{rows:?}");
        assert_eq!(need, 0);
        fs::write(dir.join("a.bin"), b"HELLO").unwrap();
        let (_, rows, _, _) = plan_status::<Fake>(HwId("hw"), &w, &cache).unwrap();
        assert!(rows.iter().any(|r| r.spec.name == "a.bin" && r.state.starts_with("corrupt")), "{rows:?}");
    }

    #[test]
    fn kernel_stamp_is_sha256_prefix() {
        // printf 'abc' | sha256sum
        assert_eq!(kernel_stamp(b"abc"), "ba7816bf8f01cfea");
    }

    #[test]
    fn rfc3339_known_values() {
        assert_eq!(rfc3339_utc(SystemTime::UNIX_EPOCH), "1970-01-01T00:00:00Z");
        let t = SystemTime::UNIX_EPOCH + Duration::from_secs(1_795_000_000);
        assert_eq!(rfc3339_utc(t), "2026-11-18T11:06:40Z");
    }
}
