//! Starting the live engine: eight `inferground worker` processes,
//! their startup handshake, the in-process planner and the batcher behind
//! [`crate::engine::ProEngine`].
//!
//! Artifacts: the worker command line, its artifact environment,
//! the worker manifests and the graph assets come from the relocated launch spec
//! `launch/r3u.json` (made by an internal release tool from the frozen configuration's
//! official run, every path moved onto the inferground-kernels layout). At start-up
//! it is expanded into the run directory: the manifests, the D-4a tree (links into
//! inferground-kernels plus a manifest with the relocated hashes), an empty JIT
//! cache per rank (searched before the release assets' DeepGEMM caches), the
//! checkpoint receipt, and the expanded launch template the workers read. `DSV4PRO_LAUNCH_TEMPLATE` (a template exported from one official
//! run by `scripts/dsv4/frozen/pro_launch_template.py`) still selects the
//! transitional out-of-tree source for comparisons.
use crate::backend::{spawn_group, Backend, BackendConfig, LaunchPlan, OWNERS};
use crate::engine::ProEngine;
use anyhow::{anyhow, bail, Context, Result};
use inferground_backend::{LaunchSpec, WorkerArgs};
use ig_engine::pro_host::serve::batcher::{Batcher, Config, Observe};
use ig_engine::pro_host::serve::wire::{DECODE_GRAPH_BUCKETS, SLOTS};
use ig_engine::pro_host::serve::workers::{ProcessSpec, WorkerGroup};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const TEMPLATE_ENV: &str = "DSV4PRO_LAUNCH_TEMPLATE";
/// Variable prefill, on unless this is `0`. Prompts of exactly
/// 8192 tokens keep the M8192 full prefill; any other length is prefilled in packed
/// BF16 chunks of at most [`VARIABLE_ROWS`] rows (the R1 variable worker; the
/// 1024-row chunks of V5 need the worker's row capacity and V4's padded tails).
pub const VARIABLE_ENV: &str = "DSV4PRO_VARIABLE_PREFILL";
pub const VARIABLE_ROWS: usize = 128;

/// The variable prefill chunk rows, `None` when variable prefill is off.
pub fn variable_rows() -> Option<usize> {
    (std::env::var(VARIABLE_ENV).as_deref() != Ok("0")).then_some(VARIABLE_ROWS)
}
/// Measurement only: the batcher's step trace (`r2-step-trace.jsonl` rows).
pub const STEP_TRACE_ENV: &str = "DSV4PRO_STEP_TRACE";
/// The workers' phase timing and prefill
/// segment marks of prefill steps `SKIP + 1 ..= SKIP + COUNT` (defaults 4 / 6) go to
/// this file; with `DSV4PRO_PREFILL_TIMING_VARIABLE=1` the variable prefill steps are
/// timed instead of the full M8192 ones. Timed steps drain at phase boundaries.
pub const PREFILL_TIMING_ENV: &str = "DSV4PRO_PREFILL_TIMING";

/// The relocated launch spec of the frozen configuration (schema 2).
pub const RELOCATED_SPEC: &str = include_str!("../launch/r3u.json");

/// Long context: the long geometry's packed-slot artifacts (the long FlashMLA bridge, the long C4
/// index libraries and the long C128 combine cubins, beside the official ones in `long/`
/// subdirectories of their asset groups), added to the workers' `packed-assets.json` as its `long`
/// section when the deployment has a long region; the workers check every file against its hash.
/// The long FlashMLA bridge's hash changes once more when release packaging relocates its RUNPATH.
pub const LONG_ASSETS: &str = include_str!("../launch/long-assets.json");

/// The two long C4 selection libraries compiled over SGLang 1.0.0's exact top-k
/// (`scripts/dsv4/pro-exact-topk-build.py`), same symbols and buffers as the long section's own.
pub const LONG_EXACT_TOPK: &str = include_str!("../launch/long-exact-topk.json");

/// `spec` with the long section in its packed-slot artifacts when `long_pages` > 0 (the workers
/// require it with a long region and take none without one). `exact_topk` (`[scheduler]
/// long_exact_topk`) names the exact top-k libraries in it.
pub fn with_long_assets(mut spec: Spec, long_pages: u64, exact_topk: bool) -> Result<Spec> {
    if long_pages == 0 {
        return Ok(spec);
    }
    let mut long: Value = serde_json::from_str(LONG_ASSETS)?;
    if exact_topk {
        let mut exact: Value = serde_json::from_str(LONG_EXACT_TOPK)?;
        long["c4_index"]["score"]["metadata"] = exact["metadata"].take();
        long["c4_nonpaged"]["bridge"] = exact["bridge"].take();
    }
    spec.files.get_mut("packed-assets.json").and_then(Value::as_object_mut)
        .ok_or_else(|| anyhow::anyhow!("the launch spec has no packed-assets.json"))?
        .insert("long".into(), long);
    Ok(spec)
}

#[derive(Deserialize)]
pub struct Spec {
    pub schema: u32,
    pub source: Value,
    pub worker: SpecWorker,
    pub files: BTreeMap<String, Value>,
    pub trees: BTreeMap<String, SpecTree>,
    pub go: Value,
    pub planner: TemplatePlanner,
    pub ready_timeout_s: f64,
}

#[derive(Deserialize)]
pub struct SpecWorker {
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    /// Values with `{rank}`.
    pub env_by_rank: BTreeMap<String, String>,
}

/// A manifest whose entries are paths relative to it, and the link for each.
#[derive(Deserialize)]
pub struct SpecTree {
    pub manifest: Value,
    pub links: BTreeMap<String, String>,
}

/// The values of a spec's placeholders.
pub struct Places {
    pub kernels: PathBuf,
    pub run: PathBuf,
    pub model: PathBuf,
}

impl Places {
    fn expand(&self, text: &str, rank: Option<usize>) -> Result<String> {
        let mut out = text.replace("{kernels}", &self.kernels.display().to_string())
            .replace("{run}", &self.run.display().to_string())
            .replace("{model}", &self.model.display().to_string());
        if let Some(rank) = rank {
            out = out.replace("{rank}", &rank.to_string());
        }
        if let Some(at) = out.find(['{', '}']) {
            bail!("unexpanded placeholder in {out:?} at {at}");
        }
        Ok(out)
    }

    fn expand_value(&self, value: &Value) -> Result<Value> {
        Ok(match value {
            Value::String(text) if text.contains('{') => Value::String(self.expand(text, None)?),
            Value::Array(items) => Value::Array(items.iter().map(|item| self.expand_value(item)).collect::<Result<_>>()?),
            Value::Object(map) => Value::Object(map.iter()
                .map(|(key, item)| Ok((key.clone(), self.expand_value(item)?))).collect::<Result<_>>()?),
            other => other.clone(),
        })
    }
}

impl Spec {
    pub fn parse(text: &str) -> Result<Self> {
        let spec: Spec = serde_json::from_str(text).context("relocated launch spec")?;
        if spec.schema != 2 {
            bail!("relocated launch spec: schema {} is not 2", spec.schema);
        }
        Ok(spec)
    }

    /// Lay the spec out under `places.run` and return the launch template the
    /// workers read (written to `<run>/launch.json`).
    pub fn materialize(&self, places: &Places) -> Result<PathBuf> {
        let run = &places.run;
        for (name, manifest) in &self.files {
            let path = run.join(name);
            std::fs::write(&path, serde_json::to_vec_pretty(&places.expand_value(manifest)?)?)
                .with_context(|| format!("{}", path.display()))?;
        }
        for (name, tree) in &self.trees {
            let root = run.join(name);
            for (relative, target) in &tree.links {
                let link = root.join(relative);
                if relative.split('/').any(|part| part == ".." || part.is_empty()) {
                    bail!("tree {name}: bad entry {relative}");
                }
                std::fs::create_dir_all(link.parent().expect("a tree entry has a directory"))?;
                std::os::unix::fs::symlink(places.expand(target, None)?, &link)
                    .with_context(|| format!("{}", link.display()))?;
            }
            std::fs::write(root.join("manifest.json"), serde_json::to_vec_pretty(&tree.manifest)?)?;
        }
        for rank in 0..OWNERS {
            std::fs::create_dir_all(run.join(format!("jit-{rank}")).join("cache"))?;
        }
        let mut env = self.worker.env.iter().map(|(key, value)| Ok((key.clone(), places.expand(value, None)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        // DeepGEMM checks its compiler at start-up and asks it for its version; every
        // kernel is precompiled, so the stub answers that and refuses anything else.
        if let Some(runtime) = env.get("PRO_DG_RUNTIME_ROOT").cloned() {
            let stub = run.join("nvcc-readonly");
            write_compiler_stub(&stub, &Path::new(&runtime).join("nvcc-version.txt"))?;
            for key in ["DG_JIT_NVCC_COMPILER", "DJ_JIT_NVCC_COMPILER"] {
                env.insert(key.into(), stub.display().to_string());
            }
        }
        let receipt = run.join("checkpoint-receipt.json");
        let receipt_sha256 = checkpoint_receipt(&places.model, &receipt)?;
        env.insert("PRO_CHECKPOINT_RECEIPT".into(), receipt.display().to_string());
        env.insert("PRO_CHECKPOINT_RECEIPT_SHA256".into(), receipt_sha256);
        let env_by_rank = (0..OWNERS).map(|rank| self.worker.env_by_rank.iter()
            .map(|(key, value)| Ok((key.clone(), places.expand(value, Some(rank))?)))
            .collect::<Result<BTreeMap<_, _>>>()).collect::<Result<Vec<_>>>()?;
        let template = serde_json::json!({
            "schema": 1,
            "source": format!("relocated {}", self.source["relocation_sha256"].as_str().map_or("?", |sha| &sha[..sha.len().min(12)])),
            "worker": {
                "args": self.worker.args.iter().map(|arg| places.expand(arg, None)).collect::<Result<Vec<_>>>()?,
                "env": env,
                "env_by_rank": env_by_rank,
            },
            "go": places.expand_value(&self.go)?,
            "planner": {"epoch": self.planner.epoch, "max_context": self.planner.max_context,
                        "prefill_rows": self.planner.prefill_rows},
            "ready_timeout_s": self.ready_timeout_s,
        });
        let path = run.join("launch.json");
        std::fs::write(&path, serde_json::to_vec_pretty(&template)?)?;
        Ok(path)
    }
}

/// The read-only DeepGEMM compiler of a serving run (POSIX sh, executable, no other
/// program): the version query prints the runtime's `nvcc-version.txt` (copied into
/// the stub); any compile request is refused (exit 77, recorded in
/// `PRO_DG_DENIED_LOG` when set).
fn write_compiler_stub(path: &Path, version: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let text = std::fs::read_to_string(version)
        .with_context(|| format!("the DeepGEMM runtime's {}", version.display()))?;
    let quoted = text.replace('\'', "'\\''");
    let text = format!("#!/bin/sh\n\
        # inferground serve: every DeepGEMM kernel is precompiled; only the version query succeeds.\n\
        if [ \"$#\" -eq 1 ] && [ \"$1\" = --version ]; then printf '%s' '{quoted}'; exit 0; fi\n\
        if [ -n \"$PRO_DG_DENIED_LOG\" ]; then printf '%s\\n' \"$*\" >> \"$PRO_DG_DENIED_LOG\"; fi\n\
        echo \"inferground: DeepGEMM asked to compile a kernel that is not precompiled: $*\" >&2\n\
        exit 77\n");
    std::fs::write(path, text)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))?;
    Ok(())
}

/// The receipt the workers check before and after mapping expert weights
/// (`IG_PRO_EXPERT_MMAP`): the file identity of every shard the checkpoint index
/// names, taken now. Written to `out`; returns its SHA-256.
pub fn checkpoint_receipt(model: &Path, out: &Path) -> Result<String> {
    use std::os::unix::fs::MetadataExt;
    let root = model.canonicalize().with_context(|| format!("{}", model.display()))?;
    let index: Value = serde_json::from_slice(&std::fs::read(root.join("model.safetensors.index.json"))
        .context("checkpoint index")?)?;
    let names: std::collections::BTreeSet<&str> = index["weight_map"].as_object()
        .ok_or_else(|| anyhow!("checkpoint index has no weight_map"))?
        .values().filter_map(Value::as_str).collect();
    let shards = names.iter().map(|name| {
        let meta = std::fs::metadata(root.join(name)).with_context(|| format!("shard {name}"))?;
        let mtime_ns = meta.mtime().checked_mul(1_000_000_000).and_then(|s| s.checked_add(meta.mtime_nsec()))
            .ok_or_else(|| anyhow!("shard {name}: mtime out of range"))?;
        Ok(serde_json::json!({"name": name, "device": meta.dev(), "inode": meta.ino(), "size": meta.len(),
                              "mtime_ns": mtime_ns}))
    }).collect::<Result<Vec<_>>>()?;
    let receipt = serde_json::json!({"schema": 1, "status": "PRO_CHECKPOINT_IDENTITY",
                                     "checkpoint_path": root, "shard_count": shards.len(), "shards": shards});
    let bytes = serde_json::to_vec(&receipt)?;
    std::fs::write(out, &bytes)?;
    Ok(ring::digest::digest(&ring::digest::SHA256, &bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

#[derive(Deserialize)]
pub struct Template {
    pub schema: u32,
    pub source: String,
    pub worker: TemplateWorker,
    pub go: TemplateGo,
    pub planner: TemplatePlanner,
    pub ready_timeout_s: f64,
}

#[derive(Deserialize)]
pub struct TemplateWorker {
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub env_by_rank: Vec<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
pub struct TemplateGo {
    pub assets: Value,
    pub padded_live: bool,
    pub overlap_decode: bool,
}

#[derive(Deserialize)]
pub struct TemplatePlanner {
    pub epoch: u64,
    pub max_context: u64,
    pub prefill_rows: usize,
}

impl Template {
    pub fn read(path: &Path) -> Result<Self> {
        let template: Template = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("{}", path.display()))?)?;
        if template.schema != 1 || template.worker.env_by_rank.len() != OWNERS {
            bail!("{}: not a schema-1 launch template for eight workers", path.display());
        }
        Ok(template)
    }

    /// The environment of rank `rank`: the template's, then that rank's own keys.
    /// The template's `LD_LIBRARY_PATH` goes in front of the serving process's.
    /// Never `CUDA_VISIBLE_DEVICES`: the workers see the GPUs the serving process
    /// sees, so a GPU set hidden from it (an empty value) stays hidden; a template
    /// recorded from a run with eight visible GPUs must not undo that.
    pub fn env(&self, rank: usize) -> Vec<(String, String)> {
        let mut env = self.worker.env.clone();
        env.extend(self.worker.env_by_rank[rank].clone());
        env.remove(VISIBLE_DEVICES_ENV);
        if let (Some(paths), Some(inherited)) = (env.get_mut("LD_LIBRARY_PATH"), std::env::var_os("LD_LIBRARY_PATH")) {
            let inherited = inherited.to_string_lossy();
            if !inherited.is_empty() {
                paths.push(':');
                paths.push_str(&inherited);
            }
        }
        env.into_iter().collect()
    }
}

/// What a `inferground worker` receives (`WorkerArgs::payload`, JSON).
#[derive(serde::Serialize, Deserialize)]
pub struct Payload {
    pub template: PathBuf,
    pub run_dir: PathBuf,
    /// Variable prefill chunk rows ([`variable_rows`]); `None`: full prompts only.
    #[serde(default)]
    pub variable_rows: Option<usize>,
}

/// The worker flags of variable prefill (the template's official run had none).
const VARIABLE_FLAGS: [&str; 3] = ["--packed-bf16-prefill", "--packed-bf16-prefill-rows", "--variable-full-prefill"];

/// The worker command line of `rank` (`args[0]` is the program name).
pub fn worker_command_line(template: &Template, payload: &Payload, rank: u16) -> Result<Vec<String>> {
    let run_dir = &payload.run_dir;
    let mut args = vec!["inferground-worker".to_string(), "--rank".into(), rank.to_string(),
                        "--rendezvous".into(), run_dir.join("rendezvous").display().to_string(),
                        "--trace-dir".into(), run_dir.display().to_string()];
    if template.worker.args.iter().any(|arg| VARIABLE_FLAGS.contains(&arg.as_str())) {
        bail!("the launch template already carries variable prefill flags");
    }
    args.extend(template.worker.args.iter().cloned());
    if let Some(rows) = payload.variable_rows {
        args.extend(["--packed-bf16-prefill".to_string(), "--packed-bf16-prefill-rows".into(), rows.to_string(),
                     "--variable-full-prefill".into()]);
    }
    Ok(args)
}

/// CPU rehearsal only: a command standing in for every worker (e.g.
/// `/usr/bin/python3 -I scripts/dsv4/r2/r2_fake_pro_worker.py`), run with `--rank R`
/// on the same pipes. No GPU and no model; never set in a measurement.
pub const FAKE_WORKER_ENV: &str = "DSV4PRO_FAKE_WORKER";

/// The GPUs the serving process and its workers may use (never set by the launcher).
pub const VISIBLE_DEVICES_ENV: &str = "CUDA_VISIBLE_DEVICES";
/// Set by CPU-only tests and tools: no GPU may be used.
pub const NO_CUDA_ENV: &str = "IG_NO_CUDA";

/// Refuse to start the live workers where the caller has said there is no GPU to use:
/// `IG_NO_CUDA` set (other than to `0`), or `CUDA_VISIBLE_DEVICES` set to an empty
/// string. The workers inherit the serving process's visible devices, so this is
/// where a CPU-only test or tool that starts `serve` by mistake stops, before any
/// worker exists. The CPU rehearsal's stand-in workers (`DSV4PRO_FAKE_WORKER`) never
/// touch a GPU and are allowed.
pub fn gpu_workers_allowed(no_cuda: Option<&std::ffi::OsStr>, visible: Option<&std::ffi::OsStr>,
                           fake: Option<&std::ffi::OsStr>) -> Result<()> {
    if fake.is_some_and(|fake| !fake.is_empty()) {
        return Ok(());
    }
    if no_cuda.is_some_and(|value| !value.is_empty() && value != "0") {
        bail!("{NO_CUDA_ENV} is set: refusing to start the dsv4pro workers, which need the GPUs");
    }
    if visible.is_some_and(|value| value.is_empty()) {
        bail!("{VISIBLE_DEVICES_ENV} is empty: refusing to start the dsv4pro workers, which need the GPUs");
    }
    Ok(())
}

/// The workers' visible devices when the serving process has none set: the node's
/// eight GPUs.
pub const DEFAULT_VISIBLE_DEVICES: &str = "0,1,2,3,4,5,6,7";

/// What the workers get for `CUDA_VISIBLE_DEVICES` beyond what they inherit: nothing
/// when the serving process has a value (it is never replaced), else the node's eight
/// GPUs. An empty value does not get here: `gpu_workers_allowed` refuses it.
pub fn default_visible_devices(visible: Option<&std::ffi::OsStr>) -> Option<&'static str> {
    match visible {
        None => Some(DEFAULT_VISIBLE_DEVICES),
        Some(_) => None,
    }
}

/// Rank `rank`'s environment: the template's (`Template::env`), plus the default
/// visible devices when the serving process has none.
pub fn worker_rank_env(template: &Template, rank: usize, default_visible: Option<&str>) -> Vec<(String, String)> {
    let mut env = template.env(rank);
    if let Some(devices) = default_visible {
        env.push((VISIBLE_DEVICES_ENV.to_string(), devices.to_string()));
    }
    env
}

/// `Backend::worker_main` for the live engine.
pub fn worker_main(args: &WorkerArgs) -> Result<()> {
    let payload: Payload = serde_json::from_str(&args.payload).context("dsv4pro worker payload")?;
    let template = Template::read(&payload.template)?;
    let command = worker_command_line(&template, &payload, args.rank)?;
    if let Some(fake) = std::env::var_os(FAKE_WORKER_ENV) {
        // The stand-in gets the worker's own flags (`--rank R` first).
        use std::os::unix::process::CommandExt;
        let fake = fake.to_string_lossy().into_owned();
        let mut words = fake.split_whitespace();
        let program = words.next().ok_or_else(|| anyhow!("{FAKE_WORKER_ENV} is empty"))?;
        let error = std::process::Command::new(program).args(words).args(&command[1..]).exec();
        bail!("{FAKE_WORKER_ENV}: {error}");
    }
    ig_engine::pro_host::runtime::runtime_worker::run_args(command).map_err(|error| anyhow!(error))
}

/// The startup checks of the official launcher on each
/// worker's ready message (padded B32 live, packed paged attention, M8192 full
/// prefill, MegaMoE 8320 rows), and variable prefill exactly when requested.
pub fn check_ready(ready: &[Value], variable: bool) -> Result<()> {
    for (rank, reply) in ready.iter().enumerate() {
        let fields = (reply["rank"].as_u64(), reply["b32_padded_live"].as_bool(),
                      reply["slot_attention_backend"].as_str(), reply["slot_prefill_backend"].as_str(),
                      reply["slot_expert_requested_rows"].as_u64(),
                      reply["model"]["variable_full_prefill"].as_bool().unwrap_or(false));
        if fields != (Some(rank as u64), Some(true), Some("packed_flashmla_v4_eager"),
                      Some("packed_sglang_full_prefill"), Some(8320), variable)
        {
            bail!("dsv4pro worker {rank} is not the configured live worker: {fields:?}");
        }
    }
    Ok(())
}

/// Where a launch puts its run directory: `DSV4PRO_RUN_DIR`, else the temporary directory.
pub(crate) fn run_dir_base() -> PathBuf {
    std::env::var_os("DSV4PRO_RUN_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir)
}

/// The name of this process's run directories up to the launch time in milliseconds.
pub(crate) fn run_dir_prefix() -> String {
    format!("inferground-dsv4pro-{}-", std::process::id())
}

/// One launch's run directory (`<base>/inferground-dsv4pro-<pid>-<ms>`). It is removed again
/// when the launch stops before it starts the workers (the launch spec does not lay out, a
/// start-up check refuses, or a panic unwinds): nothing in it explains such a failure, and
/// the tests that drive those paths left one directory per run in the caller's TMPDIR. From
/// the start of the workers on it stays (`keep`): it holds their logs and rendezvous files.
struct RunDir {
    path: PathBuf,
    kept: bool,
}

impl RunDir {
    fn create(base: &Path) -> Result<RunDir> {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis();
        let path = base.join(format!("{}{stamp}", run_dir_prefix()));
        std::fs::create_dir_all(base).with_context(|| format!("{}", base.display()))?;
        // Created here and nowhere else (an existing directory is an error), so that
        // removing it can only remove what this launch made.
        std::fs::create_dir(&path).with_context(|| format!("{}", path.display()))?;
        let dir = RunDir { path, kept: false };
        // The MegaMoE runtime resolves its rendezvous directory (`<rendezvous>/megamoe`,
        // private to this user) before using it; the official launcher creates it too.
        let megamoe = dir.path.join("rendezvous").join("megamoe");
        std::fs::create_dir_all(&megamoe)?;
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&megamoe, std::fs::Permissions::from_mode(0o700))?;
        Ok(dir)
    }

    /// The directory, kept from now on.
    fn keep(mut self) -> PathBuf {
        self.kept = true;
        std::mem::take(&mut self.path)
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        if !self.kept {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

pub fn launch(spec: LaunchSpec, plan: LaunchPlan) -> Result<Backend> {
    let fresh = RunDir::create(&run_dir_base())?;
    let template_path = match std::env::var_os(TEMPLATE_ENV) {
        // Transitional: one official run's out-of-tree artifacts.
        Some(path) => PathBuf::from(path),
        None => with_long_assets(Spec::parse(RELOCATED_SPEC)?,
                                 plan.sched.get("long_pool_pages").and_then(Value::as_u64).unwrap_or(0),
                                 plan.sched.get("long_exact_topk").and_then(Value::as_bool) == Some(true))?
            .materialize(&Places {
            kernels: crate::kernels::kernels_dir(&spec.worker_exe),
            run: fresh.path.clone(),
            model: spec.weights.path.clone(),
        })?,
    };
    let template = Template::read(&template_path)?;
    let variable_rows = variable_rows();
    let payload = Payload { template: template_path.clone(), run_dir: fresh.path.clone(), variable_rows };
    worker_command_line(&template, &payload, 0)?;
    let visible = std::env::var_os(VISIBLE_DEVICES_ENV);
    gpu_workers_allowed(std::env::var_os(NO_CUDA_ENV).as_deref(), visible.as_deref(),
                        std::env::var_os(FAKE_WORKER_ENV).as_deref())?;
    let default_visible = default_visible_devices(visible.as_deref());
    if let Some(devices) = default_visible {
        eprintln!("dsv4pro: {VISIBLE_DEVICES_ENV} is unset; the workers use GPUs {devices} \
                   (export {VISIBLE_DEVICES_ENV} to choose others)");
    }
    let payload = serde_json::to_string(&payload)?;
    let run_dir = fresh.keep();
    let children = spawn_group(&spec, &payload,
                               |rank| worker_rank_env(&template, rank as usize, default_visible), Some(&run_dir))?;
    let mut workers = WorkerGroup::from_children(children).map_err(|e| anyhow!(e))?;
    let all: Vec<usize> = (0..OWNERS).collect();
    let ready_timeout = Duration::from_secs_f64(template.ready_timeout_s);
    let ready = match workers.receive("ready", None, ready_timeout, &all) {
        Ok(ready) => ready,
        Err(error) => {
            workers.terminate();
            bail!("dsv4pro workers did not become ready: {error}");
        }
    };
    if let Err(error) = check_ready(&ready, variable_rows.is_some()) {
        workers.terminate();
        return Err(error);
    }
    // The serving process's switches come from the same table as the workers'
    // (the batcher reads R2_PRO_* and IG_PRO_VERIFY_GRAPH), not from whatever the
    // environment of `inferground serve` holds. The CPU rehearsal's stand-in workers
    // speak only the A1-era protocol, so it keeps the switches of its environment.
    let topology = crate::official::Topology::probe();
    let serving = if std::env::var_os(FAKE_WORKER_ENV).is_some() {
        Ok(())
    } else {
        crate::official::serve_env(&plan.sched, topology.as_ref())
            .and_then(|env| ig_engine::pro_host::settings::install(
                env.into_iter().map(|(name, value)| (name.to_string(), value)).collect()))
    };
    if let Err(error) = serving {
        workers.terminate();
        bail!("dsv4pro serving switches: {error}");
    }
    // ig-pro-serve's go handling (R2 D-3): the MTP verify graph is one 32-row-lane
    // graph without lower buckets and without a decode future.
    let verify_graph = plan.nextn;
    let padded = template.go.padded_live;
    let assets = template.go.assets.clone();
    let physical_buckets = if padded && assets.get("lower").is_some() && !verify_graph {
        DECODE_GRAPH_BUCKETS.to_vec()
    } else {
        vec![SLOTS]
    };
    let cfg = Config {
        max_context: template.planner.max_context,
        prefill_rows: template.planner.prefill_rows,
        padded_live: padded,
        overlap_decode: template.go.overlap_decode && !verify_graph
            && ig_engine::pro_host::settings::var("IG_PRO_DECODE_OVERLAP").as_deref() != Some("0"),
        assets,
        physical_buckets,
    };
    let observe = Observe {
        step_trace: match std::env::var_os(STEP_TRACE_ENV) {
            Some(path) => Some(BufWriter::new(File::create(&path).with_context(|| format!("{path:?}"))?)),
            None => None,
        },
        prefill_timing: match std::env::var_os(PREFILL_TIMING_ENV) {
            Some(path) => {
                let number = |name: &str, default: u64| -> Result<u64> {
                    match std::env::var(name) {
                        Ok(value) => value.parse().with_context(|| format!("{name}={value}")),
                        Err(_) => Ok(default),
                    }
                };
                let out = BufWriter::new(File::create(&path).with_context(|| format!("{path:?}"))?);
                Some((out, number("DSV4PRO_PREFILL_TIMING_SKIP", 4)?, number("DSV4PRO_PREFILL_TIMING_COUNT", 6)?))
            }
            None => None,
        },
        prefill_timing_variable: std::env::var("DSV4PRO_PREFILL_TIMING_VARIABLE").as_deref() == Ok("1"),
        ..Observe::default()
    };
    // Always in process (R2_PRO_PLANNER_IN_PROCESS, the official path; the planner
    // link reads its switches from this spec, not from the process environment);
    // MTP follows the launch plan (off with --disable-speculative-decoding).
    let mut planner_env = BTreeMap::from([("R2_PRO_PLANNER_IN_PROCESS".to_string(), "1".to_string())]);
    if plan.nextn {
        planner_env.insert("IG_PRO_NEXTN_MTP".into(), "1".into());
    }
    let mut planner_argv = vec![spec.worker_exe.display().to_string(), "--plan-slots".into(),
                                "--epoch".into(), template.planner.epoch.to_string(),
                                "--max-context".into(), template.planner.max_context.to_string(),
                                "--prefill-rows".into(), template.planner.prefill_rows.to_string()];
    if variable_rows.is_some() {
        planner_argv.push("--variable-full-prefill".into());
    }
    let planner = ProcessSpec {
        argv: planner_argv,
        env: planner_env,
        stderr: run_dir.join("planner.stderr.log").display().to_string(),
    };
    let epoch = template.planner.epoch;
    let pids = workers.pids();
    // With the worker prefix cache on, a request goes to the rank the front end's
    // cache-aware router picked (the rank whose tree holds its prefix) while that
    // rank has a free slot; least-loaded placement would scatter a conversation's
    // turns over the eight trees (CK-cache 11-23: cache_equiv.device 36/64 hit).
    // `--max-queued-requests` bounds the requests waiting past the running slots, as SGLang's
    // `max_queued_requests` and the other backends' queues.
    let cfg_backend = BackendConfig {
        honor_routed_rank: ig_engine::pro_host::settings::on("IG_PRO_PREFIX_CACHE"),
        max_queued: spec.max_queued_requests as usize,
        ..BackendConfig::default()
    };
    let started = Backend::start_with(plan.caps, cfg_backend, move |intake| {
        ProEngine::new(intake, variable_rows.is_some(),
                       move |source| Batcher::new(workers, cfg, source, observe, &planner, epoch))
    });
    match started {
        Ok(backend) => {
            crate::malloc::start();
            Ok(backend)
        }
        Err(error) => {
            // Batcher::new consumed the group on failure; end the processes by pid.
            for pid in pids {
                // SAFETY: kill(2) on a child pid of this process.
                unsafe { libc::kill(pid as i32, libc::SIGKILL) };
            }
            bail!("dsv4pro engine start: {error}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn template(args: &[&str]) -> Template {
        Template {
            schema: 1,
            source: "test".into(),
            worker: TemplateWorker {
                args: args.iter().map(|arg| arg.to_string()).collect(),
                env: BTreeMap::new(),
                env_by_rank: vec![BTreeMap::new(); OWNERS],
            },
            go: TemplateGo { assets: json!({}), padded_live: true, overlap_decode: true },
            planner: TemplatePlanner { epoch: 1, max_context: 9472, prefill_rows: 8192 },
            ready_timeout_s: 1.0,
        }
    }

    fn payload(variable_rows: Option<usize>) -> Payload {
        Payload { template: "/t.json".into(), run_dir: "/run".into(), variable_rows }
    }

    #[test]
    fn the_workers_refuse_a_hidden_gpu_set_unless_they_are_stand_ins() {
        use std::ffi::OsStr;
        let s = |value: &'static str| Some(OsStr::new(value));
        // A lease or a machine with its GPUs visible (set or unset).
        assert!(gpu_workers_allowed(None, s("0,1,2,3,4,5,6,7"), None).is_ok());
        assert!(gpu_workers_allowed(None, None, None).is_ok());
        assert!(gpu_workers_allowed(s("0"), s("0,1,2,3,4,5,6,7"), None).is_ok());
        assert!(gpu_workers_allowed(s(""), None, None).is_ok());
        // CPU-only tests and tools.
        let hidden = format!("{:#}", gpu_workers_allowed(None, s(""), None).unwrap_err());
        assert!(hidden.contains("CUDA_VISIBLE_DEVICES is empty"), "{hidden}");
        let no_cuda = format!("{:#}", gpu_workers_allowed(s("1"), s("0,1,2,3,4,5,6,7"), None).unwrap_err());
        assert!(no_cuda.contains("IG_NO_CUDA is set"), "{no_cuda}");
        assert!(gpu_workers_allowed(s("1"), s(""), None).is_err());
        assert!(gpu_workers_allowed(s("1"), s(""), s("")).is_err());
        // The CPU rehearsal's stand-in workers.
        assert!(gpu_workers_allowed(s("1"), s(""), s("/usr/bin/python3 -I fake.py")).is_ok());
    }

    /// A launch's run directory goes away unless the launch reached its workers: an early
    /// return (drop) and a panic (unwind) remove it, `keep` leaves it.
    #[test]
    fn a_run_dir_is_removed_unless_the_workers_were_started() {
        let base = std::env::temp_dir().join(format!("dsv4pro-rundir-test-{}", std::process::id()));
        let dropped = RunDir::create(&base).unwrap();
        let path = dropped.path.clone();
        assert!(path.join("rendezvous").join("megamoe").is_dir());
        assert!(path.file_name().unwrap().to_string_lossy().starts_with(&run_dir_prefix()));
        drop(dropped);
        assert!(!path.exists());
        let seen = std::sync::Mutex::new(None);
        let unwound = std::panic::catch_unwind(|| {
            let dir = RunDir::create(&base).unwrap();
            *seen.lock().unwrap() = Some(dir.path.clone());
            panic!("a launch that panics before its workers start");
        });
        assert!(unwound.is_err());
        let path = seen.lock().unwrap().take().unwrap();
        assert!(!path.exists());
        let kept = RunDir::create(&base).unwrap().keep();
        assert!(kept.join("rendezvous").join("megamoe").is_dir());
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn the_workers_get_gpus_0_to_7_only_when_no_visible_devices_are_set() {
        use std::ffi::OsStr;
        let mut t = template(&[]);
        t.worker.env.insert(VISIBLE_DEVICES_ENV.into(), "0,1,2,3,4,5,6,7".into());
        let visible = |env: &[(String, String)]| -> Vec<String> {
            env.iter().filter(|(key, _)| key == VISIBLE_DEVICES_ENV).map(|(_, value)| value.clone()).collect()
        };
        // Unset: allowed, and every worker gets the node's eight GPUs.
        assert!(gpu_workers_allowed(None, None, None).is_ok());
        let unset = default_visible_devices(None);
        assert_eq!(unset, Some(DEFAULT_VISIBLE_DEVICES));
        for rank in 0..OWNERS {
            assert_eq!(visible(&worker_rank_env(&t, rank, unset)), [DEFAULT_VISIBLE_DEVICES]);
        }
        // Empty: refused before any worker exists.
        assert!(gpu_workers_allowed(None, Some(OsStr::new("")), None).is_err());
        // Set: allowed, and nothing replaces it (the workers inherit it; the template's
        // value is dropped).
        let set = Some(OsStr::new("4,5,6,7,0,1,2,3"));
        assert!(gpu_workers_allowed(None, set, None).is_ok());
        assert_eq!(default_visible_devices(set), None);
        for rank in 0..OWNERS {
            assert!(visible(&worker_rank_env(&t, rank, None)).is_empty());
        }
    }

    #[test]
    fn a_launch_template_never_sets_the_workers_visible_devices() {
        let mut t = template(&[]);
        t.worker.env.insert(VISIBLE_DEVICES_ENV.into(), "0,1,2,3,4,5,6,7".into());
        t.worker.env.insert("NCCL_DEBUG".into(), "WARN".into());
        t.worker.env_by_rank[2].insert(VISIBLE_DEVICES_ENV.into(), "2".into());
        for rank in 0..OWNERS {
            let env = t.env(rank);
            assert!(env.iter().all(|(key, _)| key != VISIBLE_DEVICES_ENV), "rank {rank}: {env:?}");
            assert!(env.iter().any(|(key, value)| key == "NCCL_DEBUG" && value == "WARN"));
        }
    }

    #[test]
    fn variable_prefill_adds_the_worker_flags_once() {
        let fixed = worker_command_line(&template(&["--expert-mode", "w4a8"]), &payload(None), 3).unwrap();
        assert_eq!(fixed[..3], ["inferground-worker", "--rank", "3"]);
        assert!(fixed.ends_with(&["--expert-mode".to_string(), "w4a8".into()]));
        let variable = worker_command_line(&template(&["--expert-mode", "w4a8"]), &payload(Some(128)), 3).unwrap();
        assert!(variable.ends_with(&["--packed-bf16-prefill".to_string(), "--packed-bf16-prefill-rows".into(),
                                     "128".into(), "--variable-full-prefill".into()]));
        assert!(worker_command_line(&template(&["--variable-full-prefill"]), &payload(None), 0).is_err());
        // Older payloads have no variable field.
        let old: Payload = serde_json::from_str(r#"{"template": "/t.json", "run_dir": "/run"}"#).unwrap();
        assert_eq!(old.variable_rows, None);
    }

    /// Long context: the packed-slot artifacts carry a `long` section only with a long region,
    /// shaped as the official entries of the same names, every file in a `long/` subdirectory of
    /// the official one's asset group directory. The long section also lists the long nonpaged C4
    /// indexer (its bridge and the pinned Triton gather), which the workers open unless
    /// `IG_PRO_LONG_NONPAGED_INDEXER=0`, and the long C128 layers' device index combine (one SGLang
    /// Triton cubin per index width 256..=8320, opened with the release's Triton launch library),
    /// which they open unless `IG_PRO_LONG_C128_DEVICE=0`.
    #[test]
    fn the_long_artifacts_join_the_packed_assets_with_a_long_region() {
        let packed = |spec: &Spec| spec.files["packed-assets.json"].clone();
        assert!(packed(&with_long_assets(Spec::parse(RELOCATED_SPEC).unwrap(), 0, true).unwrap()).get("long").is_none());
        let spec = with_long_assets(Spec::parse(RELOCATED_SPEC).unwrap(), 4059, false).unwrap();
        let assets = packed(&spec);
        let long = &assets["long"];
        let keys = |value: &Value| value.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
        assert_eq!(keys(long), ["c128_combine", "c4_index", "c4_nonpaged", "flash_bridge"]);
        assert_eq!(keys(&long["c4_index"]), keys(&assets["c4_index"]));
        assert_eq!(keys(&long["c4_index"]["score"]), keys(&assets["c4_index"]["score"]));
        let nonpaged = &long["c4_nonpaged"];
        assert_eq!(keys(nonpaged), ["bridge", "gather", "gather_kernel", "gather_shared_bytes"]);
        assert_eq!(nonpaged["gather_kernel"], "_get_k_and_s_triton_kernel");
        assert!(nonpaged["gather_shared_bytes"].as_u64().is_some_and(|bytes| bytes <= 48 << 10));
        let files = [&long["flash_bridge"], &long["c4_index"]["store"], &long["c4_index"]["fused_k"],
                     &long["c4_index"]["score"]["query"], &long["c4_index"]["score"]["mqa"],
                     &long["c4_index"]["score"]["cubin"], &long["c4_index"]["score"]["metadata"],
                     &nonpaged["bridge"], &nonpaged["gather"]];
        let combine = &long["c128_combine"];
        assert_eq!(keys(combine), ["kernels", "launcher", "search_steps"]);
        assert_eq!(combine["search_steps"], 6);
        // The launcher is the release's, the one the varlen C4 combine opens.
        assert_eq!(combine["launcher"], spec.files["full-prefill-assets.json"]["varlen_c4_combine"]["launcher"]);
        let kernels = combine["kernels"].as_array().unwrap();
        let widths: Vec<u64> = kernels.iter().map(|kernel| kernel["width"].as_u64().unwrap()).collect();
        assert_eq!(widths, (2..=65).map(|step| step * 128).collect::<Vec<u64>>());
        for kernel in kernels {
            let path = kernel["cubin"]["path"].as_str().unwrap();
            assert_eq!(path, format!("{{kernels}}/dsv4pro/packed-attention/run/packed-build/long/c128-combine/combine-c128-w{}.cubin",
                                     kernel["width"]));
        }
        let files = files.into_iter().chain(kernels.iter().map(|kernel| &kernel["cubin"]));
        for file in files {
            let path = file["path"].as_str().unwrap();
            assert!(path.starts_with("{kernels}/dsv4pro/packed-attention/run/") && path.contains("/long/"), "{path}");
            let sha = file["sha256"].as_str().unwrap();
            assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()), "{path}: {sha}");
        }
        // The official entries keep their files: the long ones sit beside them in long/.
        let short = assets["c4_index"]["store"]["path"].as_str().unwrap();
        let long_store = long["c4_index"]["store"]["path"].as_str().unwrap();
        assert_eq!(long_store, short.replace("/packed-build/", "/packed-build/long/"));
        // The long FlashMLA bridge sits under the official bridge's long/ directory (each long
        // bridge build in its own subdirectory, so an older one stays installed beside it).
        let short_flash = assets["flash_bridge"]["path"].as_str().unwrap();
        let long_flash = long["flash_bridge"]["path"].as_str().unwrap();
        let (short_dir, _) = short_flash.rsplit_once('/').unwrap();
        assert!(long_flash.starts_with(&format!("{short_dir}/long/")) && long_flash.ends_with("/libnative-flashmla-long.so"),
                "{long_flash}");
    }

    /// `long_exact_topk` swaps the two C4 selection libraries for the ones in `long/exact/` and
    /// changes nothing else of the workers' artifacts.
    #[test]
    fn the_exact_topk_swaps_the_two_selection_libraries() {
        let long = |exact| with_long_assets(Spec::parse(RELOCATED_SPEC).unwrap(), 4059, exact).unwrap()
            .files["packed-assets.json"]["long"].clone();
        let (fast, mut exact) = (long(false), long(true));
        let directory = "{kernels}/dsv4pro/packed-attention/run/packed-build/long/exact/";
        for pointer in ["/c4_index/score/metadata", "/c4_nonpaged/bridge"] {
            let (old, new) = (fast.pointer(pointer).unwrap(), exact.pointer(pointer).unwrap().clone());
            let name = |file: &Value| file["path"].as_str().unwrap().rsplit_once('/').unwrap().1.to_string();
            assert_eq!(new["path"].as_str().unwrap(), format!("{directory}{}", name(old)), "{pointer}");
            let sha = new["sha256"].as_str().unwrap();
            assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) && old["sha256"] != new["sha256"], "{pointer}");
            *exact.pointer_mut(pointer).unwrap() = old.clone();
        }
        assert_eq!(fast, exact);
        assert_eq!(crate::profile::sched_defaults()["long_exact_topk"], true);
    }

    #[test]
    fn the_relocated_spec_lays_out_manifests_links_jit_caches_and_a_template() {
        let spec = Spec::parse(RELOCATED_SPEC).unwrap();
        let text = RELOCATED_SPEC;
        assert!(!text.contains("/home/") && !text.contains("/data/"), "host paths in the spec");
        let base = std::env::temp_dir().join(format!("dsv4pro-launch-test-{}", std::process::id()));
        let run = base.join("run");
        std::fs::create_dir_all(&run).unwrap();
        let model = base.join("model");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join("model.safetensors.index.json"),
                       br#"{"weight_map": {"a": "s-1.safetensors", "b": "s-2.safetensors", "c": "s-1.safetensors"}}"#).unwrap();
        std::fs::write(model.join("s-1.safetensors"), b"one").unwrap();
        std::fs::write(model.join("s-2.safetensors"), b"three").unwrap();
        let kernels = base.join("k");
        let runtime = spec.worker.env["PRO_DG_RUNTIME_ROOT"].replace("{kernels}", &kernels.display().to_string());
        std::fs::create_dir_all(&runtime).unwrap();
        std::fs::write(Path::new(&runtime).join("nvcc-version.txt"), b"nvcc 13.0.88\n").unwrap();
        let places = Places { kernels: kernels.clone(), run: run.clone(), model: model.clone() };
        let template_path = spec.materialize(&places).unwrap();
        let template = Template::read(&template_path).unwrap();
        let args = template.worker.args.join(" ");
        assert!(args.contains(&format!("--model {}", model.display())) && args.contains(&format!("--frequency-cache {}/dsv4pro/jit-cache/frequencies/9472", kernels.display()))
                && args.contains(&format!("--nccl-library {}/runtime/nccl/nvidia/nccl/lib/libnccl.so.2", kernels.display())), "{args}");
        assert!(args.contains(&format!("--packed-slot-artifacts {}/packed-assets.json", run.display())));
        for name in ["packed-assets.json", "megamoe-assets.json", "full-prefill-assets.json", "woa-fp8.json"] {
            let manifest: Value = serde_json::from_slice(&std::fs::read(run.join(name)).unwrap()).unwrap();
            assert_eq!(manifest["schema"], 1, "{name}");
            assert!(!manifest.to_string().contains("{kernels}"), "{name}");
        }
        let link = std::fs::read_link(run.join("d4a/runtime/libtvm_ffi.so")).unwrap();
        assert_eq!(link, kernels.join("runtime/tvm-ffi/tvm_ffi/lib/libtvm_ffi.so"));
        assert!(run.join("d4a/manifest.json").is_file());
        for rank in 0..OWNERS {
            assert!(run.join(format!("jit-{rank}/cache")).is_dir());
            let env = template.env(rank).into_iter().collect::<BTreeMap<_, _>>();
            assert_eq!(env["IG_GPU"], rank.to_string());
            assert!(env["DG_JIT_CACHE_DIR"].starts_with(&format!(
                "{run}/jit-{rank}:{k}/dsv4pro/jit-cache/deep-gemm-r3:{k}/dsv4pro/deepgemm-runtime/",
                run = run.display(), k = kernels.display())));
            assert!(env.values().all(|value| !value.contains('{')), "{env:?}");
        }
        assert!(!std::fs::read_to_string(&template_path).unwrap().contains("{kernels}"));
        // The checkpoint receipt: every shard of the index once, with its file identity.
        let receipt_bytes = std::fs::read(run.join("checkpoint-receipt.json")).unwrap();
        let receipt: Value = serde_json::from_slice(&receipt_bytes).unwrap();
        assert_eq!((receipt["status"].as_str(), receipt["shard_count"].as_u64()), (Some("PRO_CHECKPOINT_IDENTITY"), Some(2)));
        assert_eq!(receipt["shards"][1]["size"], 5);
        let env = template.env(0).into_iter().collect::<BTreeMap<_, _>>();
        let digest: String = ring::digest::digest(&ring::digest::SHA256, &receipt_bytes).as_ref().iter()
            .map(|b| format!("{b:02x}")).collect();
        assert_eq!(env["PRO_CHECKPOINT_RECEIPT_SHA256"], digest);
        assert_eq!(PathBuf::from(&env["PRO_CHECKPOINT_RECEIPT"]), run.join("checkpoint-receipt.json"));
        // The compiler stub: executable, answers the version query, refuses compiles.
        assert_eq!(PathBuf::from(&env["DG_JIT_NVCC_COMPILER"]), run.join("nvcc-readonly"));
        assert_eq!(env["DJ_JIT_NVCC_COMPILER"], env["DG_JIT_NVCC_COMPILER"]);
        let version = std::process::Command::new(run.join("nvcc-readonly")).arg("--version").output().unwrap();
        assert!(version.status.success() && version.stdout == b"nvcc 13.0.88\n", "{version:?}");
        let compile = std::process::Command::new(run.join("nvcc-readonly")).args(["-o", "x.cubin"]).output().unwrap();
        assert_eq!(compile.status.code(), Some(77));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn ready_checks_follow_the_old_launcher_and_the_variable_flag() {
        let ready = |variable: bool| -> Vec<Value> {
            (0..OWNERS).map(|rank| json!({"rank": rank, "b32_padded_live": true,
                "slot_attention_backend": "packed_flashmla_v4_eager",
                "slot_prefill_backend": "packed_sglang_full_prefill", "slot_expert_requested_rows": 8320,
                "model": {"variable_full_prefill": variable}})).collect()
        };
        assert!(check_ready(&ready(true), true).is_ok());
        assert!(check_ready(&ready(false), false).is_ok());
        assert!(check_ready(&ready(false), true).is_err());
        let mut bad = ready(false);
        bad[5]["slot_expert_requested_rows"] = json!(1024);
        assert!(check_ready(&bad, false).is_err());
    }

    /// The two CuTe DSL cubins the engine launches (Q-LoRA RMSNorm in the B32 graphs and the
    /// M8192 prefill, terminal RMSNorm in the B32 graphs): pinned, in the cute-norm group (a
    /// release asset or generated by the build), and kept there by a regeneration of the spec
    /// (relocate-launch.py GO_ADDED / GO_MOVED / PREFILL_QLORA); the B32 entries the cubin
    /// replaced are gone (GO_DROPPED), and nothing in the spec names a CuTe DSL module or runtime.
    #[test]
    fn the_spec_pins_the_cute_dsl_cubins_in_the_cute_norm_group() {
        let spec = Spec::parse(RELOCATED_SPEC).unwrap();
        let assets = &spec.go["assets"];
        // Tool side (internal tree only): the relocation tool keeps both cubins where the spec has them.
        let relocate = crate::internal_tool("relocate-launch.py");
        let in_cute_norm = |entry: &Value, file: &str, sha: &str| {
            assert_eq!(entry["sha256"].as_str(), Some(sha), "{file}");
            let path = entry["path"].as_str().unwrap();
            assert_eq!(path, format!("{{kernels}}/dsv4pro/{}/{file}", crate::kernels::CUTE_NORM_GROUP));
            if let Some(relocate) = &relocate {
                assert!(relocate.contains(&format!("(\"{path}\",")), "relocate-launch.py lacks {path}");
                assert!(relocate.contains(&format!("\"{sha}\")")), "relocate-launch.py lacks {sha}");
            }
        };
        assert!(crate::kernels::ASSET_GROUPS.contains(&crate::kernels::CUTE_NORM_GROUP));
        in_cute_norm(&assets["q_lora_cubin"], "q_lora_rmsnorm.cubin", ig_engine::PRO_Q_LORA_CUBIN_SHA256);
        in_cute_norm(&assets["terminal_rms"], "terminal_rmsnorm.cubin",
                     "4cd0cb0fd7418cb10f530997cec9f1f901eda899ae12a92eb942a9f334273c44");
        let prefill = &spec.files["full-prefill-assets.json"]["q_lora"];
        assert_eq!(prefill.as_object().unwrap().len(), 1, "the M8192 Q-LoRA block holds the cubin only");
        assert_eq!(prefill["cubin"], assets["q_lora_cubin"]);
        let gone = ["q_lora_bridge", "q_lora_kernel", "cute_runtime"];
        for key in gone {
            assert!(assets.get(key).is_none(), "{key} is still in go.assets");
        }
        // Tool side (internal tree only): the relocation tool drops the old keys.
        if let Some(relocate) = &relocate {
            assert!(relocate.contains(&format!("GO_DROPPED = (\"{}\", \"{}\", \"{}\")", gone[0], gone[1], gone[2])));
        }
        for needle in ["libcute_dsl_runtime", "cutlass-dsl", "q_lora_rmsnorm.so", "q-lora-rmsnorm-m8192"] {
            assert!(!RELOCATED_SPEC.contains(needle), "the spec still names {needle}");
        }
    }
}
