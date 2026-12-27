//! The launch of the serving service on the S5 device path: the kit layout (the kit every rank loads), the eight
//! rank configurations of [`crate::mimo::serve_worker`] and the front end's spec. The same files
//! `scripts/mimo26f/p4-serve-spec.py` writes for the harness, so the product binary starts the workers the GPU
//! checks ran.
//!
//! Kit layout file (`kind` `MIMO26F_KIT_LAYOUT`, every path absolute; other keys are not read):
//! - `backend`: `device` (default) or `fake-device` (the CPU stand-in);
//! - `kit`: an S5 kit directory (its `kit.json` names the DeepGEMM AOT cache the workers get as
//!   `DG_JIT_CACHE_DIR`); required for the device;
//! - `path_prefix` (optional): a directory put in front of the workers' `PATH`;
//! - `max_positions` (optional, the model's by default): the longest prompt plus output served;
//! - `last_layer` (optional, default 47): the last MoE layer run; fewer layers only for CPU rehearsals.

use crate::mimo::device::serve::QueuePolicy;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{json, Value};

use crate::mimo::device::kit::Kit;
use crate::mimo::device::s5::MAX_ROWS;
use crate::mimo::device::Stage;
use crate::serve_front::{Routing, Spec, WorkerSpec};

/// `kind` of a kit layout file.
pub const KIT_LAYOUT_KIND: &str = "MIMO26F_KIT_LAYOUT";
/// KV page size in tokens.
const PAGE_TOKENS: u64 = 128;
/// Ranks (DP8 attention, EP8 MoE).
pub const RANKS: usize = 8;
/// The longest prompt plus output the model takes (`max_position_embeddings`).
pub const MAX_POSITIONS: usize = 1 << 20;
/// The last MoE layer of the model.
pub const FULL_LAST_LAYER: usize = 47;

/// Where the ranks' device files are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KitLayout {
    pub device: bool,
    pub kit: Option<PathBuf>,
    /// The kit's DeepGEMM AOT cache (`DG_JIT_CACHE_DIR`); `None` for the fake device.
    pub deepgemm_cache: Option<PathBuf>,
    pub path_prefix: Option<PathBuf>,
    /// `LD_PRELOAD` of the workers: the compiler-refusal guard and the host's libpython (an installed build,
    /// [`super::installed`]; a kit layout file sets none).
    pub preloads: Vec<String>,
    /// `LD_LIBRARY_PATH` of the workers (an installed build).
    pub library_dirs: Vec<PathBuf>,
    /// The guard's table of accepted commands (an installed build).
    pub guard_table: Option<PathBuf>,
    /// The longest prompt plus output served.
    pub max_positions: usize,
    /// The last MoE layer run.
    pub last_layer: usize,
}

fn absolute(v: &Value, what: &str) -> Result<Option<PathBuf>, String> {
    match v {
        Value::Null => Ok(None),
        Value::String(s) => {
            let p = PathBuf::from(s);
            if !p.is_absolute() || p.components().any(|c| c == std::path::Component::ParentDir) {
                return Err(format!("kit layout: {what} must be an absolute path"));
            }
            Ok(Some(p))
        }
        _ => Err(format!("kit layout: {what} must be a path")),
    }
}

impl KitLayout {
    /// Reads a kit layout file and checks it: the kit is an S5 kit, `max_positions` is at most the model's.
    pub fn load(file: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("kit layout {}: {e}", file.display()))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("kit layout {}: {e}", file.display()))?;
        Self::from_value(&v)
    }

    /// [`Self::load`] of a parsed file.
    pub fn from_value(v: &Value) -> Result<Self, String> {
        if v["kind"] != KIT_LAYOUT_KIND {
            return Err(format!("kit layout: kind must be {KIT_LAYOUT_KIND}"));
        }
        let device = match v["backend"].as_str() {
            None | Some("device") => true,
            Some("fake-device") => false,
            Some(other) => return Err(format!("kit layout: backend {other}: device or fake-device")),
        };
        let kit = absolute(&v["kit"], "kit")?;
        let path_prefix = absolute(&v["path_prefix"], "path_prefix")?;
        let given = match &v["max_positions"] {
            Value::Null => None,
            x => Some(x.as_u64().filter(|&n| n > 0).ok_or("kit layout: max_positions must be a positive integer")? as usize),
        };
        if device && kit.is_none() {
            return Err("kit layout: the device backend needs kit".into());
        }
        let deepgemm_cache = match &kit {
            Some(root) => {
                let path = root.join("kit.json");
                let text = std::fs::read_to_string(&path).map_err(|e| format!("kit layout: {}: {e}", path.display()))?;
                let k = Kit::parse(root, &text).map_err(|e| format!("kit layout: {e}"))?;
                if k.stage != Stage::S5 {
                    return Err(format!("kit layout: {} is a {} kit, not an S5 kit", root.display(), k.stage.name()));
                }
                Some(k.deepgemm_cache)
            }
            None => None,
        };
        if let Some(p) = path_prefix.as_ref().filter(|p| !p.exists()) {
            return Err(format!("kit layout: {} does not exist", p.display()));
        }
        let max_positions = given.unwrap_or(MAX_POSITIONS);
        if max_positions > MAX_POSITIONS {
            return Err(format!("kit layout: max_positions {max_positions} exceeds the model's {MAX_POSITIONS}"));
        }
        let last_layer = match &v["last_layer"] {
            Value::Null => FULL_LAST_LAYER,
            x => x.as_u64().filter(|&n| (1..=FULL_LAST_LAYER as u64).contains(&n)).ok_or("kit layout: last_layer must be 1..47")? as usize,
        };
        Ok(Self {
            device,
            kit,
            deepgemm_cache,
            path_prefix,
            preloads: Vec::new(),
            library_dirs: Vec::new(),
            guard_table: None,
            max_positions,
            last_layer,
        })
    }
}

/// The ranks' sizes: requests at once, KV pools, loading and waiting limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankPlan {
    /// Requests per rank at once (1 to 32; the decode graphs are captured up to it).
    pub max_running: usize,
    /// Full-attention KV pool pages (of 128 tokens).
    pub pool_pages: usize,
    /// Sliding-window KV pool pages.
    pub swa_pool_pages: usize,
    pub load_threads: usize,
    pub load_deadline_s: u64,
    pub rdv_deadline_s: u64,
    pub idle_sleep_us: u64,
    pub workspace_bytes: usize,
    /// Requests reuse the KV pages of cached prefixes.
    pub prefix_cache: bool,
    /// Cache salts name the prefix cache's test hooks (GPU checks only).
    pub test_hooks: bool,
    /// MTP decoding (off writes no key, so a configuration without MTP is byte for byte the one before it).
    pub mtp: bool,
    /// Keys a sliding-window query reads, itself included (the default writes no key, as `mtp`).
    pub swa_keys: usize,
    /// SGLang's `--prefill-decode-interval` (0, the default, writes no key, as `mtp`).
    pub prefill_interval: usize,
    /// SGLang's `--schedule-policy` (`fcfs`, the default, writes no key).
    pub policy: QueuePolicy,
    /// SGLang's prefill delayer: the passes a prompt waits at most (0, the default, writes no key), and the low
    /// watermark in thousandths of the KV pools (0: none).
    pub delay_passes: usize,
    pub delay_watermark_permille: usize,
    /// The prefix cache's host tier per rank: full-attention host pages and sliding-window host units
    /// ([`crate::mimo::device::host_tier::plan_tiers`]; 0, the default, writes no key, as `mtp`).
    pub host_ga_pages: usize,
    pub host_swa_units: usize,
}

/// The sizes served: 32 requests per rank (256 in all, as the competitor's `--max-running-requests 256`); a
/// full-attention pool that holds one request of every position (page 0 is reserved), 24.2 GB of a card, and
/// the competitor's sliding-window pool, 78.3 GB. The pool's size changes no value: the attention kernels'
/// split count is the same from 148 pages up.
pub const SERVE_PLAN: RankPlan = RankPlan {
    max_running: 32,
    pool_pages: MAX_POSITIONS / PAGE_TOKENS as usize + 1,
    swa_pool_pages: 3064,
    load_threads: 8,
    load_deadline_s: 1080,
    rdv_deadline_s: 600,
    idle_sleep_us: 1000,
    workspace_bytes: 32 << 20,
    prefix_cache: false,
    test_hooks: false,
    mtp: false,
    swa_keys: crate::mimo::layer0::SWA_KEYS,
    prefill_interval: 0,
    policy: QueuePolicy::Fcfs,
    delay_passes: 0,
    delay_watermark_permille: 0,
    host_ga_pages: 0,
    host_swa_units: 0,
};

/// The front end's limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrontPlan {
    pub queue_capacity: usize,
    pub request_timeout: Duration,
    pub ready_timeout: Duration,
}

/// What the launcher writes before starting the workers.
pub struct Prepared {
    pub spec: Spec,
    /// (path, contents) of every rank's configuration file.
    pub configs: Vec<(PathBuf, Vec<u8>)>,
    /// Directories the launcher creates before the workers start (the rendezvous must not exist yet).
    pub directories: Vec<PathBuf>,
    /// The rendezvous directory (created by [`write`], fresh).
    pub rdv: PathBuf,
}

/// Variables a worker inherits from the launching process; everything else is set here.
/// `TESTKIT_RUN_ID` only marks the process tree (testkit finds and reaps a run's processes by it).
const INHERITED: &[&str] = &["PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "TZ", "TESTKIT_RUN_ID"];

/// One rank's environment: `INHERITED`, the names `INHERIT_ENV` lists and any `IG_MIMO26F_DEBUG_*` switch
/// from `inherited`; the GPUs (`worker_devices`); the switches the GPU checks ran with (NCCL without cuMem
/// and NVLS, no Python bytecode); the kit's DeepGEMM cache; `path_prefix` in front of `PATH`; an installed build's
/// preloads, library path and guard table.
pub fn worker_env(layout: &KitLayout, inherited: &[(String, String)]) -> Vec<(String, String)> {
    let listed: Vec<&str> = inherited
        .iter()
        .filter(|(k, _)| k == crate::serve_launch::INHERIT_ENV)
        .flat_map(|(_, v)| v.split(','))
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .collect();
    let mut env: Vec<(String, String)> = inherited
        .iter()
        .filter(|(k, _)| INHERITED.contains(&k.as_str()) || listed.contains(&k.as_str()) || k.starts_with("IG_MIMO26F_DEBUG_"))
        .cloned()
        .collect();
    let mut set = |k: &str, v: String| {
        env.retain(|(name, _)| name != k);
        env.push((k.to_owned(), v));
    };
    if let Some(prefix) = &layout.path_prefix {
        let path = inherited.iter().find(|(k, _)| k == "PATH").map_or("/usr/bin:/bin", |(_, v)| v.as_str());
        set("PATH", format!("{}:{path}", prefix.display()));
    }
    if layout.device {
        set("CUDA_VISIBLE_DEVICES", crate::serve_launch::worker_devices(inherited).0);
        set("NCCL_CUMEM_ENABLE", "0".into());
        set("NCCL_NVLS_ENABLE", "0".into());
    } else {
        set("CUDA_VISIBLE_DEVICES", String::new());
        set("IG_NO_CUDA", "1".into());
        set("DS_NO_CUDA", "1".into());
    }
    if let Some(cache) = &layout.deepgemm_cache {
        set("DG_JIT_CACHE_DIR", cache.display().to_string());
    }
    if !layout.preloads.is_empty() {
        set("LD_PRELOAD", layout.preloads.join(":"));
    }
    if !layout.library_dirs.is_empty() {
        let dirs: Vec<String> = layout.library_dirs.iter().map(|d| d.display().to_string()).collect();
        set("LD_LIBRARY_PATH", dirs.join(":"));
    }
    if let Some(table) = &layout.guard_table {
        set("IG_MIMO26F_GUARD_TABLE", table.display().to_string());
    }
    set("PYTHONDONTWRITEBYTECODE", "1".into());
    set("RUST_BACKTRACE", "1".into());
    env
}

/// One rank's configuration (`MIMO26F_SERVE_RANK`, see [`crate::mimo::serve_worker`]).
pub fn rank_config(layout: &KitLayout, plan: &RankPlan, rank: usize, rdv: &Path, weights: &Path) -> Value {
    let mut c = json!({
        "kind": "MIMO26F_SERVE_RANK", "rank": rank, "backend": if layout.device { "device" } else { "fake-device" },
        "kit": layout.kit, "weights": weights, "rdv": rdv,
        "last_layer": layout.last_layer,
        "pool_pages": plan.pool_pages, "swa_pool_pages": plan.swa_pool_pages, "workspace_bytes": plan.workspace_bytes,
        "load_threads": plan.load_threads, "rdv_deadline_s": plan.rdv_deadline_s, "load_deadline_s": plan.load_deadline_s,
        "max_running": plan.max_running, "max_positions": layout.max_positions, "idle_sleep_us": plan.idle_sleep_us,
        "hold": false, "prefix_cache": plan.prefix_cache, "test_hooks": plan.test_hooks,
    });
    if plan.mtp {
        c["mtp"] = json!(true);
    }
    if plan.swa_keys != crate::mimo::layer0::SWA_KEYS {
        c["swa_keys"] = json!(plan.swa_keys);
    }
    if plan.prefill_interval > 0 {
        c["prefill_decode_interval"] = json!(plan.prefill_interval);
    }
    if plan.policy != QueuePolicy::Fcfs {
        c["schedule_policy"] = json!(plan.policy.name());
    }
    if plan.delay_passes > 0 {
        c["prefill_delayer_max_delay_passes"] = json!(plan.delay_passes);
        if plan.delay_watermark_permille > 0 {
            c["prefill_delayer_low_watermark"] = json!(plan.delay_watermark_permille as f64 / 1000.0);
        }
    }
    if plan.host_ga_pages > 0 {
        c["host_ga_pages"] = json!(plan.host_ga_pages);
        c["host_swa_units"] = json!(plan.host_swa_units);
    }
    c
}

/// What a host tier of `bytes` (all ranks) adds to the start-up limits: a second per 2 GiB. Pinning 1,532 GiB took
/// 285 s, about 5 GiB/s, on a host whose page cache had to give way first.
pub fn host_tier_start_allowance(bytes: u64) -> Duration {
    Duration::from_secs(bytes.div_ceil(2 << 30))
}

/// The tokens the front end lets one rank hold: the positions served, rounded up to whole pages, at most the
/// full-attention pool less its reserved page (what `p4-serve-spec.py` writes).
pub fn resident_tokens(layout: &KitLayout, plan: &RankPlan) -> u64 {
    let served = (layout.max_positions as u64).div_ceil(PAGE_TOKENS) * PAGE_TOKENS;
    served.min((plan.pool_pages.saturating_sub(1) as u64) * PAGE_TOKENS)
}

/// The service in `run_dir`: every rank runs `exe <worker_args..> --config <run_dir>/configs/rank-R.json
/// --out <run_dir>/out/rank-R.json` and meets the others in `<run_dir>/rdv`.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    layout: &KitLayout,
    plan: &RankPlan,
    front: &FrontPlan,
    weights: &Path,
    exe: &Path,
    worker_args: &[&str],
    run_dir: &Path,
    inherited: &[(String, String)],
) -> Result<Prepared, String> {
    if !(1..=MAX_ROWS).contains(&plan.max_running) {
        return Err(format!("max_running {}: 1..{MAX_ROWS}", plan.max_running));
    }
    if !run_dir.is_absolute() {
        return Err("the run directory must be an absolute path".into());
    }
    let rdv = run_dir.join("rdv");
    let env = worker_env(layout, inherited);
    let mut workers = Vec::with_capacity(RANKS);
    let mut configs = Vec::with_capacity(RANKS);
    for rank in 0..RANKS {
        let path = run_dir.join("configs").join(format!("rank-{rank}.json"));
        let mut bytes = serde_json::to_vec_pretty(&rank_config(layout, plan, rank, &rdv, weights)).expect("configuration JSON");
        bytes.push(b'\n');
        configs.push((path.clone(), bytes));
        let mut command = vec![exe.display().to_string()];
        command.extend(worker_args.iter().map(|a| (*a).to_owned()));
        command.extend([
            "--config".to_owned(),
            path.display().to_string(),
            "--out".to_owned(),
            run_dir.join("out").join(format!("rank-{rank}.json")).display().to_string(),
        ]);
        workers.push(WorkerSpec { command, env: env.clone(), cwd: run_dir.to_owned() });
    }
    let spec = Spec {
        workers,
        sync: run_dir.join("sync"),
        control: run_dir.join("control"),
        port: 0,
        active_per_rank: plan.max_running,
        resident_tokens: resident_tokens(layout, plan),
        queue_capacity: front.queue_capacity,
        request_timeout: front.request_timeout,
        ready_timeout: front.ready_timeout,
        hold_submissions: Vec::new(),
        hold_by_rid: false,
        // The server's front end picks every request's rank; this is for a request that names none.
        dp_routing: Routing::RoundRobin,
        nccl_library: None,
        eos_token_ids: None,
    };
    let directories = vec![run_dir.join("configs"), run_dir.join("control"), run_dir.join("out")];
    Ok(Prepared { spec, configs, directories, rdv })
}

/// Writes what [`prepare`] made: the directories, a fresh rendezvous and every rank's configuration.
pub fn write(prepared: &Prepared) -> Result<(), String> {
    for d in &prepared.directories {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    std::fs::create_dir(&prepared.rdv).map_err(|e| format!("rendezvous {}: {e} (it must be fresh)", prepared.rdv.display()))?;
    for (path, bytes) in &prepared.configs {
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mimo26f-launch-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn fake(extra: Value) -> Value {
        let mut v = json!({"kind": KIT_LAYOUT_KIND, "backend": "fake-device", "max_positions": 4096});
        for (k, x) in extra.as_object().unwrap() {
            v[k] = x.clone();
        }
        v
    }

    #[test]
    fn the_start_limits_grow_with_the_host_tier() {
        let gib = 1u64 << 30;
        let secs = |bytes| host_tier_start_allowance(bytes).as_secs();
        assert_eq!((secs(0), secs(1), secs(2 * gib), secs(1532 * gib)), (0, 1, 1, 766));
    }

    #[test]
    fn a_kit_layout_names_its_files_and_bounds_the_positions() {
        let l = KitLayout::from_value(&fake(json!({}))).unwrap();
        assert_eq!((l.device, l.max_positions, l.last_layer, l.deepgemm_cache.clone()), (false, 4096, FULL_LAST_LAYER, None));
        assert!(KitLayout::from_value(&fake(json!({"kind": "OTHER"}))).is_err());
        assert_eq!(KitLayout::from_value(&fake(json!({"max_positions": null}))).unwrap().max_positions, MAX_POSITIONS);
        assert!(KitLayout::from_value(&fake(json!({"max_positions": 0}))).is_err());
        let e = KitLayout::from_value(&json!({"kind": KIT_LAYOUT_KIND})).unwrap_err();
        assert!(e.contains("the device backend needs kit"), "{e}");
        assert!(KitLayout::from_value(&fake(json!({"path_prefix": "relative/bin"}))).unwrap_err().contains("absolute"));
        assert!(KitLayout::from_value(&fake(json!({"last_layer": 48}))).is_err());
        // The keys of older layouts are not read.
        assert!(KitLayout::from_value(&fake(json!({"arms_fallback": "cublas", "rope_ga": "/no/such/file"}))).is_ok());
        // No more positions than the model's.
        assert_eq!(KitLayout::from_value(&fake(json!({"max_positions": MAX_POSITIONS}))).unwrap().max_positions, 1 << 20);
        let e = KitLayout::from_value(&fake(json!({"max_positions": MAX_POSITIONS + 1}))).unwrap_err();
        assert!(e.contains("exceeds the model's 1048576"), "{e}");
    }

    #[test]
    fn prepare_writes_what_the_harness_spec_writes() {
        let d = scratch("prepare");
        let mut layout = KitLayout::from_value(&fake(json!({"path_prefix": d, "last_layer": 2}))).unwrap();
        let front = FrontPlan {
            queue_capacity: 256,
            request_timeout: Duration::from_secs(900),
            ready_timeout: Duration::from_secs(1500),
        };
        let inherited: Vec<(String, String)> = [
            ("PATH", "/usr/bin"),
            ("HOME", "/srv/u"),
            ("SECRET", "x"),
            ("TESTKIT_RUN_ID", "t1"),
            (crate::serve_launch::INHERIT_ENV, "JOB_MARK"),
            ("JOB_MARK", "m"),
            ("IG_MIMO26F_DEBUG_X", "1"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let run = d.join("run");
        let p = prepare(&layout, &SERVE_PLAN, &front, Path::new("/w"), Path::new("/bin/ig"), &["worker"], &run, &inherited).unwrap();
        assert_eq!(p.configs.len(), RANKS);
        let c: Value = serde_json::from_slice(&p.configs[3].1).unwrap();
        assert_eq!(c["kind"], "MIMO26F_SERVE_RANK");
        assert_eq!((c["rank"].as_u64(), c["backend"].as_str()), (Some(3), Some("fake-device")));
        assert_eq!((c["pool_pages"].as_u64(), c["swa_pool_pages"].as_u64(), c["max_running"].as_u64()), (Some(8193), Some(3064), Some(32)));
        assert_eq!((c["last_layer"].as_u64(), c["max_positions"].as_u64()), (Some(2), Some(4096)));
        assert_eq!((c["weights"].as_str(), c["rdv"].as_str()), (Some("/w"), run.join("rdv").to_str()));
        assert_eq!((c["hold"].as_bool(), c["prefix_cache"].as_bool(), c["test_hooks"].as_bool()), (Some(false), Some(false), Some(false)));
        let on = rank_config(&layout, &RankPlan { prefix_cache: true, ..SERVE_PLAN }, 0, Path::new("/r"), Path::new("/w"));
        assert!(crate::mimo::serve_worker::RankConfig::parse(&on).unwrap().prefix_cache);
        // MTP off writes no key; on, the worker reads it.
        assert!(c.get("mtp").is_none());
        assert!(!crate::mimo::serve_worker::RankConfig::parse(&c).unwrap().mtp);
        let mtp = rank_config(&layout, &RankPlan { mtp: true, ..SERVE_PLAN }, 0, Path::new("/r"), Path::new("/w"));
        assert!(crate::mimo::serve_worker::RankConfig::parse(&mtp).unwrap().mtp);
        // The default window writes no key and reads back as 129 keys; 128 is written and read; others refused.
        assert!(c.get("swa_keys").is_none());
        assert_eq!(crate::mimo::serve_worker::RankConfig::parse(&c).unwrap().swa_keys, 129);
        let w128 = rank_config(&layout, &RankPlan { swa_keys: 128, ..SERVE_PLAN }, 0, Path::new("/r"), Path::new("/w"));
        assert_eq!(w128["swa_keys"].as_u64(), Some(128));
        assert_eq!(crate::mimo::serve_worker::RankConfig::parse(&w128).unwrap().swa_keys, 128);
        for bad in [json!(127), json!(130), json!("128"), json!(-1)] {
            let mut x = w128.clone();
            x["swa_keys"] = bad.clone();
            assert!(crate::mimo::serve_worker::RankConfig::parse(&x).is_err(), "{bad}");
        }
        // No prefill-decode interval writes no key and reads back as 0; one is written and read; others refused.
        assert!(c.get("prefill_decode_interval").is_none());
        assert_eq!(crate::mimo::serve_worker::RankConfig::parse(&c).unwrap().prefill_interval, 0);
        let k32 = rank_config(&layout, &RankPlan { prefill_interval: 32, ..SERVE_PLAN }, 0, Path::new("/r"), Path::new("/w"));
        assert_eq!(k32["prefill_decode_interval"].as_u64(), Some(32));
        assert_eq!(crate::mimo::serve_worker::RankConfig::parse(&k32).unwrap().prefill_interval, 32);
        for bad in [json!(1001), json!("32"), json!(-1), json!(true)] {
            let mut x = k32.clone();
            x["prefill_decode_interval"] = bad.clone();
            assert!(crate::mimo::serve_worker::RankConfig::parse(&x).is_err(), "{bad}");
        }
        // The order of the queue the same way.
        assert!(c.get("schedule_policy").is_none());
        let policy = |v: &Value| crate::mimo::serve_worker::RankConfig::parse(v).map(|r| r.policy);
        assert_eq!(policy(&c).unwrap(), QueuePolicy::Fcfs);
        let short = rank_config(&layout, &RankPlan { policy: QueuePolicy::ShortestPrefill, ..SERVE_PLAN }, 0, Path::new("/r"), Path::new("/w"));
        assert_eq!((short["schedule_policy"].as_str(), policy(&short).unwrap()), (Some("shortest-prefill-first"), QueuePolicy::ShortestPrefill));
        for bad in [json!("lpm"), json!(1)] {
            let mut x = short.clone();
            x["schedule_policy"] = bad.clone();
            assert!(policy(&x).is_err(), "{bad}");
        }
        // The prefill delayer the same way.
        assert!(c.get("prefill_delayer_max_delay_passes").is_none() && c.get("prefill_delayer_low_watermark").is_none());
        let parse = |v: &Value| crate::mimo::serve_worker::RankConfig::parse(v).map(|r| (r.delay_passes, r.delay_watermark));
        assert_eq!(parse(&c).unwrap(), (0, None));
        let config = |plan: RankPlan| rank_config(&layout, &plan, 0, Path::new("/r"), Path::new("/w"));
        let d30 = config(RankPlan { delay_passes: 30, ..SERVE_PLAN });
        assert_eq!(parse(&d30).unwrap(), (30, None));
        assert_eq!(parse(&config(RankPlan { delay_passes: 30, delay_watermark_permille: 250, ..SERVE_PLAN })).unwrap(), (30, Some(0.25)));
        assert_eq!(config(RankPlan { delay_watermark_permille: 250, ..SERVE_PLAN }), config(SERVE_PLAN));
        for (key, bad) in [
            ("prefill_delayer_max_delay_passes", json!(1001)),
            ("prefill_delayer_max_delay_passes", json!("30")),
            ("prefill_delayer_low_watermark", json!(1.5)),
            ("prefill_delayer_low_watermark", json!(true)),
        ] {
            let mut x = d30.clone();
            x[key] = bad.clone();
            assert!(parse(&x).is_err(), "{key} {bad}");
        }
        assert!(c["kit"].is_null());
        let w = &p.spec.workers[3];
        assert_eq!(w.command[..2], ["/bin/ig".to_string(), "worker".to_string()]);
        assert_eq!(w.command[2..4], ["--config".to_string(), run.join("configs/rank-3.json").display().to_string()]);
        assert_eq!(w.command[4..], ["--out".to_string(), run.join("out/rank-3.json").display().to_string()]);
        let env = |k: &str| w.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(env("PATH"), Some(format!("{}:/usr/bin", d.display())));
        assert_eq!((env("HOME").as_deref(), env("TESTKIT_RUN_ID").as_deref(), env("JOB_MARK").as_deref()), (Some("/srv/u"), Some("t1"), Some("m")));
        assert_eq!((env("SECRET"), env("IG_MIMO26F_DEBUG_X").as_deref()), (None, Some("1")));
        assert_eq!((env("CUDA_VISIBLE_DEVICES").as_deref(), env("IG_NO_CUDA").as_deref(), env("DG_JIT_CACHE_DIR")), (Some(""), Some("1"), None));
        assert_eq!(p.spec.resident_tokens, 4096);
        assert_eq!((p.spec.active_per_rank, p.spec.queue_capacity, p.spec.dp_routing), (32, 256, Routing::RoundRobin));
        assert!(p.spec.nccl_library.is_none() && p.spec.hold_submissions.is_empty());
        // The device form: the GPUs, the NCCL switches, the kit's cache; one request may fill the pool.
        layout.device = true;
        layout.deepgemm_cache = Some(PathBuf::from("/kit/dg"));
        layout.max_positions = MAX_POSITIONS;
        let p = prepare(&layout, &SERVE_PLAN, &front, Path::new("/w"), Path::new("/bin/ig"), &[], &run, &inherited).unwrap();
        let w = &p.spec.workers[0];
        let env = |k: &str| w.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(env("CUDA_VISIBLE_DEVICES").as_deref(), Some(crate::serve_launch::DEFAULT_DEVICES));
        assert_eq!((env("NCCL_CUMEM_ENABLE").as_deref(), env("NCCL_NVLS_ENABLE").as_deref()), (Some("0"), Some("0")));
        assert_eq!((env("DG_JIT_CACHE_DIR").as_deref(), env("IG_NO_CUDA")), (Some("/kit/dg"), None));
        assert_eq!(w.command[1], "--config");
        assert_eq!(p.spec.resident_tokens, 1 << 20);
        let short = RankPlan { pool_pages: 3826, ..SERVE_PLAN };
        assert_eq!(resident_tokens(&layout, &short), 3825 * 128, "a request stops at the pool");
        let mut small = SERVE_PLAN.clone();
        small.max_running = 33;
        assert!(prepare(&layout, &small, &front, Path::new("/w"), Path::new("/bin/ig"), &[], &run, &inherited).is_err());
        assert!(prepare(&layout, &SERVE_PLAN, &front, Path::new("/w"), Path::new("/bin/ig"), &[], Path::new("rel"), &inherited).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_host_tier_keys_are_written_only_with_a_host_tier() {
        let layout = KitLayout::from_value(&fake(json!({}))).unwrap();
        let off = rank_config(&layout, &RankPlan { prefix_cache: true, ..SERVE_PLAN }, 0, Path::new("/r"), Path::new("/w"));
        assert!(off.get("host_ga_pages").is_none() && off.get("host_swa_units").is_none());
        let c = crate::mimo::serve_worker::RankConfig::parse(&off).unwrap();
        assert_eq!((c.host_ga_pages, c.host_swa_units), (0, 0));
        let plan = RankPlan { prefix_cache: true, host_ga_pages: 16_384, host_swa_units: 1_024, ..SERVE_PLAN };
        let on = rank_config(&layout, &plan, 0, Path::new("/r"), Path::new("/w"));
        assert_eq!((on["host_ga_pages"].as_u64(), on["host_swa_units"].as_u64()), (Some(16_384), Some(1_024)));
        let c = crate::mimo::serve_worker::RankConfig::parse(&on).unwrap();
        assert_eq!((c.host_ga_pages, c.host_swa_units), (16_384, 1_024));
    }

    #[test]
    fn write_needs_a_fresh_rendezvous() {
        let d = scratch("write");
        let layout = KitLayout::from_value(&fake(json!({}))).unwrap();
        let front = FrontPlan {
            queue_capacity: 8,
            request_timeout: Duration::from_secs(1),
            ready_timeout: Duration::from_secs(1),
        };
        let run = d.join("run");
        let p = prepare(&layout, &SERVE_PLAN, &front, Path::new("/w"), Path::new("/bin/ig"), &[], &run, &[]).unwrap();
        write(&p).unwrap();
        assert!(run.join("rdv").is_dir() && run.join("control").is_dir() && run.join("out").is_dir());
        let c: Value = serde_json::from_slice(&std::fs::read(run.join("configs/rank-7.json")).unwrap()).unwrap();
        assert_eq!(c["rank"].as_u64(), Some(7));
        assert!(write(&p).unwrap_err().contains("must be fresh"));
        let _ = std::fs::remove_dir_all(&d);
    }
}
