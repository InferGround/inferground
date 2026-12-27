//! Persistent native rank actor over the existing capacity owners.
use super::capacity::{Artifacts, Bundle, Bundles, Chunk, Options, Requests, Runtime};
use crate::config::Hy4fConfig;
use crate::serving_batch::{BatchLimits, CollectiveMode, RequestPhase};
use crate::{Error, Result};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};

/// One action line; a step of `MAX_STEP_ROWS` token ids takes about 28 KiB.
const MAX_FRAME: u64 = 64 * 1024;
fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-worker: {value}"))
}
fn object<'a>(v: &'a Value, names: &[&str]) -> Result<&'a Map<String, Value>> {
    let m = v.as_object().ok_or_else(|| error("object required"))?;
    if m.len() != names.len() || names.iter().any(|name| !m.contains_key(*name)) {
        return Err(error("missing or unknown object field"));
    }
    Ok(m)
}
/// Like `object`, but each name in `optional` may be present or absent.
fn object_with_optional<'a>(
    v: &'a Value,
    required: &[&str],
    optional: &[&str],
) -> Result<&'a Map<String, Value>> {
    let m = v.as_object().ok_or_else(|| error("object required"))?;
    let present = optional.iter().filter(|name| m.contains_key(**name)).count();
    if m.len() != required.len() + present || required.iter().any(|name| !m.contains_key(*name))
    {
        return Err(error("missing or unknown object field"));
    }
    Ok(m)
}
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}
unsafe extern "C" {
    fn clock_gettime(clock: i32, value: *mut Timespec) -> i32;
}
/// Fixed glibc `M_MMAP_THRESHOLD` (128 KiB) applied at hy4f worker startup.
///
/// Pinning the threshold disables glibc's dynamic mmap-threshold escalation
/// (which otherwise grows up to 32 MiB once temporary large startup buffers
/// are freed), so freed large host buffers return to the OS via `munmap`
/// instead of staying trapped in arena free lists (`fordblks`).
pub const WORKER_MMAP_THRESHOLD_BYTES: std::ffi::c_int = 131_072;

/// Outcome of configuring the worker process allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocatorTuning {
    /// `mallopt(M_MMAP_THRESHOLD, WORKER_MMAP_THRESHOLD_BYTES)` succeeded.
    Applied,
    /// Skipped because the caller already set `MALLOC_MMAP_THRESHOLD_`.
    UserOverride,
    /// `mallopt` returned 0 (a warning was logged to stderr).
    Failed,
    /// Platform does not use glibc `mallopt`.
    Unsupported,
}

#[cfg(target_env = "gnu")]
fn apply_glibc_mmap_threshold(threshold: std::ffi::c_int) -> bool {
    // From glibc <malloc.h>: #define M_MMAP_THRESHOLD -3
    const M_MMAP_THRESHOLD: std::ffi::c_int = -3;
    unsafe extern "C" {
        fn mallopt(param: std::ffi::c_int, value: std::ffi::c_int) -> std::ffi::c_int;
    }
    unsafe { mallopt(M_MMAP_THRESHOLD, threshold) != 0 }
}

fn configure_worker_allocator_with(
    user_env: Option<&std::ffi::OsStr>,
    apply: impl FnOnce(std::ffi::c_int) -> bool,
) -> AllocatorTuning {
    if user_env.is_some_and(|v| !v.is_empty()) {
        return AllocatorTuning::UserOverride;
    }
    if cfg!(target_env = "gnu") {
        if apply(WORKER_MMAP_THRESHOLD_BYTES) {
            AllocatorTuning::Applied
        } else {
            eprintln!(
                "hy4f-worker: mallopt(M_MMAP_THRESHOLD, {WORKER_MMAP_THRESHOLD_BYTES}) returned 0"
            );
            AllocatorTuning::Failed
        }
    } else {
        let _ = apply;
        AllocatorTuning::Unsupported
    }
}

/// Pin glibc's `M_MMAP_THRESHOLD` to 128 KiB at hy4f worker startup unless
/// `MALLOC_MMAP_THRESHOLD_` is already set in the environment.
pub fn configure_worker_allocator() -> AllocatorTuning {
    let user_env = std::env::var_os("MALLOC_MMAP_THRESHOLD_");
    #[cfg(target_env = "gnu")]
    let apply = apply_glibc_mmap_threshold;
    #[cfg(not(target_env = "gnu"))]
    let apply = |_threshold: std::ffi::c_int| false;
    configure_worker_allocator_with(user_env.as_deref(), apply)
}
/// CLOCK_MONOTONIC in nanoseconds; the coordinator's `time.monotonic()` uses the same clock.
pub(crate) fn monotonic_ns() -> u64 {
    const CLOCK_MONOTONIC: i32 = 1;
    let mut value = Timespec { tv_sec: 0, tv_nsec: 0 };
    if unsafe { clock_gettime(CLOCK_MONOTONIC, &mut value) } != 0 {
        return 0;
    }
    (value.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(value.tv_nsec as u64)
}
/// One startup phase boundary on stderr (CLOCK_MONOTONIC ns, comparable with the harness).
pub(crate) fn startup_mark(phase: &str) {
    startup_mark_rank(hy4f_kernels::host::current_device_index(), phase);
}
/// As `startup_mark`, before the CUDA device is selected.
fn startup_mark_rank(rank: i32, phase: &str) {
    eprintln!(
        "CAPACITY_STARTUP {{\"rank\":{rank},\"phase\":\"{phase}\",\"t_ns\":{}}}",
        monotonic_ns()
    );
}
/// Accumulated nanoseconds of startup sub-steps, reported once (measurement only).
pub(crate) mod startup_detail {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub(crate) static CHECKPOINT_READ_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static CHECKPOINT_READ_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static EXPERT_COPY_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static EXPERT_PACK_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) fn add(counter: &AtomicU64, since: std::time::Instant) {
        counter.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    pub(crate) fn report(phase: &str) {
        let get = |c: &AtomicU64| c.load(Ordering::Relaxed);
        eprintln!(
            "CAPACITY_STARTUP_DETAIL {{\"rank\":{},\"phase\":\"{phase}\",\"read_ns\":{},\"read_bytes\":{},\"expert_copy_ns\":{},\"expert_pack_ns\":{}}}",
            hy4f_kernels::host::current_device_index(),
            get(&CHECKPOINT_READ_NS),
            get(&CHECKPOINT_READ_BYTES),
            get(&EXPERT_COPY_NS),
            get(&EXPERT_PACK_NS)
        );
    }
}
/// Per-operation CUDA API counters of one forward, only the operations that were called.
fn cuda_calls(snapshot: &hy4f_kernels::host::observation::Snapshot) -> Value {
    let mut out = Map::new();
    for (name, entry) in snapshot.entries() {
        if entry.calls != 0 {
            out.insert(
                name.to_owned(),
                json!({"calls":entry.calls,"total_ns":entry.total_ns,"errors":entry.errors}),
            );
        }
    }
    json!({"operations":out,"overflowed":snapshot.overflowed,"nested":snapshot.nested})
}
#[cfg(feature = "fault-injection")]
const FORWARD_OPTIONAL: &[&str] = &["observe_cuda_calls", "inject_fault"];
#[cfg(not(feature = "fault-injection"))]
const FORWARD_OPTIONAL: &[&str] = &["observe_cuda_calls"];
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| error("string required"))
}
fn number(v: &Value) -> Result<u64> {
    v.as_u64().ok_or_else(|| error("unsigned integer required"))
}
fn u32_value(v: &Value) -> Result<u32> {
    u32::try_from(number(v)?).map_err(error)
}
fn size(v: &Value) -> Result<usize> {
    usize::try_from(number(v)?).map_err(error)
}
fn flag(v: &Value) -> Result<bool> {
    v.as_bool().ok_or_else(|| error("boolean required"))
}
fn array(v: &Value) -> Result<&Vec<Value>> {
    v.as_array().ok_or_else(|| error("array required"))
}
fn hex(value: &str, bytes: usize) -> Result<Vec<u8>> {
    if value.len() != bytes * 2
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(error("fixed lowercase hexadecimal identity required"));
    }
    value
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            u8::from_str_radix(std::str::from_utf8(pair).map_err(error)?, 16).map_err(error)
        })
        .collect()
}
/// The service's cache tier keys: the host tier's bytes (0: off) and the disk tier's
/// directory and bytes. The host tier needs the prefix cache, the disk tier an absolute
/// directory, a size above 0 and the host tier.
fn cache_tiers(s: &serde_json::Map<String, Value>, prefix_cache: bool) -> Result<(u64, Option<(PathBuf, u64)>)> {
    let host_cache_bytes = match s.get("host_cache_bytes") {
        Some(value) => number(value)?,
        None => 0,
    };
    let disk_cache = match (s.get("disk_cache_dir"), s.get("disk_cache_bytes")) {
        (None, None) => None,
        (Some(dir), Some(bytes)) => {
            let dir = path(dir)?;
            let bytes = number(bytes)?;
            if !dir.is_absolute() || host_cache_bytes == 0 || !prefix_cache || bytes == 0 {
                return Err(error("the disk tier needs an absolute directory, a size and the host tier"));
            }
            Some((dir, bytes))
        }
        _ => return Err(error("the disk tier needs both its directory and its size")),
    };
    if host_cache_bytes > 0 && !prefix_cache {
        return Err(error("the host tier needs the prefix cache"));
    }
    Ok((host_cache_bytes, disk_cache))
}

fn path(v: &Value) -> Result<PathBuf> {
    let value = PathBuf::from(text(v)?);
    if !value.is_absolute()
        || value
            .components()
            .any(|c| c == std::path::Component::ParentDir)
    {
        return Err(error("absolute active artifact path required"));
    }
    Ok(value)
}
fn bundle(v: &Value) -> Result<Bundle> {
    let m = object(v, &["directory", "manifest_sha256"])?;
    let digest = text(&m["manifest_sha256"])?;
    hex(digest, 32)?;
    Ok(Bundle {
        directory: path(&m["directory"])?,
        manifest_sha256: digest.to_owned(),
    })
}
#[path = "capacity_service.rs"]
mod service;
#[path = "capacity_cache.rs"]
mod cache;

struct Configuration {
    /// Present in service mode: the worker schedules its own requests.
    service: Option<service::ServiceConfig>,
    session: String,
    source_commit: String,
    checkpoint: PathBuf,
    options: Options,
    cookie: [u8; 128],
    artifacts: Artifacts,
}
impl Configuration {
    fn parse(v: &Value) -> Result<Self> {
        let m = object_with_optional(
            v,
            &[
                "version",
                "session",
                "source_commit",
                "checkpoint",
                "rank",
                "resident_tokens",
                "chunk_rows",
                "score_bytes",
                "active_per_rank",
                "artifacts",
            ],
            &["service", "mtp", "mtp_drafts", "verify_graph", "verify_shared_overlap", "dfly", "step_rows", "pooled_prefill", "cookie"],
        )?;
        let service = match m.get("service") {
            None => None,
            Some(s) => {
                let optional: &[&str] =
                    if cfg!(feature = "fault-injection") {
                        &[
                            "fault",
                            "hold",
                            "policy",
                            "decode_after",
                            "prefill_delay",
                            "mixed_steps",
                            "lookup_drafts",
                            "adaptive_drafts",
                            "prefill_drafts",
                            "backlog_tokens",
                            "prefix_cache",
                            "host_cache_bytes",
                            "disk_cache_dir",
                            "disk_cache_bytes",
                            "host_cache_origin",
                            "batch_invariant",
                            "share_qkv_gate_quant",
                            "static_sparse_decode",
                            "ihc_hpc",
                            "vision",
                            "vision_kernels",
                        ]
                    } else {
                        &[
                            "hold",
                            "policy",
                            "decode_after",
                            "prefill_delay",
                            "mixed_steps",
                            "lookup_drafts",
                            "adaptive_drafts",
                            "prefill_drafts",
                            "backlog_tokens",
                            "prefix_cache",
                            "host_cache_bytes",
                            "disk_cache_dir",
                            "disk_cache_bytes",
                            "host_cache_origin",
                            "batch_invariant",
                            "share_qkv_gate_quant",
                            "static_sparse_decode",
                            "ihc_hpc",
                            "vision",
                            "vision_kernels",
                        ]
                    };
                let s = object_with_optional(s, &["sync", "sync_timeout_ms"], optional)?;
                let timeout = number(&s["sync_timeout_ms"])?;
                if !(1_000..=600_000).contains(&timeout) {
                    return Err(error("service sync timeout refused"));
                }
                let fault = match s.get("fault") {
                    None => None,
                    Some(f) => {
                        let f = object(f, &["rank", "epoch"])?;
                        let rank = u8::try_from(number(&f["rank"])?).map_err(error)?;
                        Some((rank, number(&f["epoch"])?))
                    }
                };
                let hold = match s.get("hold") {
                    None => false,
                    Some(h) => flag(h)?,
                };
                let policy = match s.get("policy").map(text).transpose()? {
                    None | Some("compatible") => crate::serve_scheduler::Policy::Compatible,
                    Some("prefill_first") => crate::serve_scheduler::Policy::PrefillFirst,
                    Some(_) => return Err(error("unknown service policy")),
                };
                let decode_after = match s.get("decode_after") {
                    Some(value) => Some(u32::try_from(number(value)?).map_err(error)?),
                    None => None,
                };
                let prefill_delay = match s.get("prefill_delay") {
                    Some(value) => Some(u32::try_from(number(value)?).map_err(error)?),
                    None => None,
                };
                let mixed_steps = match s.get("mixed_steps") {
                    Some(value) => flag(value)?,
                    None => false,
                };
                let lookup_drafts = match s.get("lookup_drafts") {
                    Some(value) => flag(value)?,
                    None => false,
                };
                let adaptive_drafts = match s.get("adaptive_drafts") {
                    Some(value) => flag(value)?,
                    None => false,
                };
                // DFly2's backlog-gated depth (`[scheduler] speculative_prefill_drafts` and
                // `speculative_backlog_tokens`): absent, every step verifies all the drafts; only
                // with DFly2 on, the drafts at most its draft count (checked by the service).
                let prefill_drafts = match s.get("prefill_drafts") {
                    Some(value) => Some(usize::try_from(number(value)?).map_err(error)?),
                    None => None,
                };
                let backlog_tokens = match s.get("backlog_tokens") {
                    Some(value) => Some(number(value)?),
                    None => None,
                };
                // Measurement switch for harness-staged runs, whose rank configurations
                // carry no prefix_cache key: HY4F_DEBUG_PREFIX_CACHE=1 turns it on.
                let prefix_cache = match s.get("prefix_cache") {
                    Some(value) => flag(value)?,
                    None => std::env::var("HY4F_DEBUG_PREFIX_CACHE").as_deref() == Ok("1"),
                };
                let (host_cache_bytes, disk_cache) = cache_tiers(s, prefix_cache)?;
                let host_cache_origin = match s.get("host_cache_origin") {
                    None => ("user".to_string(), None, None),
                    Some(o) => {
                        let o = object_with_optional(o, &["source"], &["available", "reserve"])?;
                        let n = |k: &str| o.get(k).filter(|v| !v.is_null()).map(number).transpose();
                        let source = o["source"].as_str().ok_or_else(|| error("host_cache_origin source"))?;
                        (source.to_string(), n("available")?, n("reserve")?)
                    }
                };
                // P6 (`[scheduler] vision`): absent means off (configurations written before the
                // switch); on needs the installed vision kernel group, off takes none.
                let vision = match s.get("vision") {
                    Some(value) => flag(value)?,
                    None => false,
                };
                let vision_kernels = match (vision, s.get("vision_kernels")) {
                    (true, Some(value)) => Some(path(value)?),
                    (true, None) => return Err(error("service vision is on without vision_kernels")),
                    (false, None) => None,
                    (false, Some(_)) => return Err(error("service vision_kernels without vision")),
                };

                Some(service::ServiceConfig {
                    sync: path(&s["sync"])?,
                    sync_timeout_ms: timeout,
                    fault,
                    hold,
                    policy,
                    decode_after,
                    prefill_delay,
                    mixed_steps,
                    lookup_drafts,
                    adaptive_drafts,
                    prefill_drafts,
                    backlog_tokens,
                    prefix_cache,
                    host_cache_bytes,
                    disk_cache,
                    host_cache_origin,
                    vision_kernels,
                })
            }
        };
        if number(&m["version"])? != 1 {
            return Err(error("unsupported protocol version"));
        }
        let session = text(&m["session"])?.to_owned();
        hex(&session, 16)?;
        let source_commit = text(&m["source_commit"])?.to_owned();
        hex(&source_commit, 20)?;
        let options = Options {
            rank: u8::try_from(number(&m["rank"])?).map_err(error)?,
            resident_tokens: u32_value(&m["resident_tokens"])?,
            chunk_rows: size(&m["chunk_rows"])?,
            score_bytes: number(&m["score_bytes"])?,
            active_per_rank: u32_value(&m["active_per_rank"])?,
            mtp: match m.get("mtp") {
                Some(value) => flag(value)?,
                None => false,
            },
            mtp_drafts: match m.get("mtp_drafts") {
                Some(value) => u8::try_from(number(value)?).map_err(error)?,
                None => 1,
            },
            verify_graph: match m.get("verify_graph") {
                Some(value) => flag(value)?,
                None => false,
            },
            verify_shared_overlap: match m.get("verify_shared_overlap") {
                Some(value) => flag(value)?,
                None => false,
            },
            // DFly2: absent means off (every configuration written with it off carries no key).
            dfly: match m.get("dfly") {
                Some(value) => flag(value)?,
                None => false,
            },
            // Absent means off: a rank configuration without the key (any written before the
            // switch existed, or without a service) keeps the derivation baseline's launches.
            batch_invariant: match m.get("service").and_then(|s| s.get("batch_invariant")) {
                Some(value) => flag(value)?,
                None => false,
            },
            // Off writes no key; a harness-staged configuration (no key) turns it on with
            // HY4F_DEBUG_SHARE_QKV_GATE_QUANT=1, as HY4F_DEBUG_PREFIX_CACHE does the cache.
            share_qkv_gate_quant: match m.get("service").and_then(|s| s.get("share_qkv_gate_quant")) {
                Some(value) => flag(value)?,
                None => std::env::var("HY4F_DEBUG_SHARE_QKV_GATE_QUANT").as_deref() == Ok("1"),
            },
            // The same for the single-launch sparse decode (HY4F_DEBUG_STATIC_SPARSE_DECODE=1).
            static_sparse_decode: match m.get("service").and_then(|s| s.get("static_sparse_decode")) {
                Some(value) => flag(value)?,
                None => std::env::var("HY4F_DEBUG_STATIC_SPARSE_DECODE").as_deref() == Ok("1"),
            },
            vision_reserve_bytes: match service.as_ref().and_then(|s| s.vision_kernels.as_ref()) {
                Some(_) => crate::serve_vision::VisionBudget::for_largest_image().total(),
                None => 0,
            },
            // Absent: the default machine step rows (every configuration written with them
            // carries no key).
            step_rows: match m.get("step_rows") {
                Some(value) => u32_value(value)?,
                None => crate::serve_scheduler::MACHINE_STEP_ROWS as u32,
            },
            // Absent means off (every configuration written with it off carries no key).
            pooled_prefill: match m.get("pooled_prefill") {
                Some(value) => flag(value)?,
                None => false,
            },
        };
        options.validate()?;
        // The NCCL id comes from the config, or from the Rust front end that holds its
        // bootstrap root (`HY4F_NCCL_COOKIE`); exactly one of the two.
        let from_front = std::env::var("HY4F_NCCL_COOKIE").ok();
        let cookie = match (m.get("cookie"), from_front.as_deref()) {
            (Some(value), None) => text(value)?.to_owned(),
            (None, Some(value)) => value.to_owned(),
            _ => return Err(error("the NCCL cookie needs exactly one source")),
        };
        let cookie: [u8; 128] = hex(&cookie, 128)?
            .try_into()
            .map_err(|_| error("NCCL cookie extent refused"))?;
        let a = object(
            &m["artifacts"],
            &["nn", "leaves", "fp8", "sdk", "rope", "projection"],
        )?;
        let nn = object(
            &a["nn"],
            &["dense", "norm", "head", "router", "moe", "prefill", "stage_a"],
        )?;
        // `[scheduler] ihc_hpc`: absent means off (off writes no key); on, the front end writes the
        // hpc iHC kernel group's directory, and a configuration that has none (null) is refused.
        let ihc_hpc = match m.get("service").and_then(|s| s.get("ihc_hpc")) {
            None => None,
            Some(Value::Null) => return Err(error("service ihc_hpc is on without the ihc kernel group")),
            Some(value) => Some(path(value)?),
        };
        Ok(Self {
            service,
            session,
            source_commit,
            checkpoint: path(&m["checkpoint"])?,
            options,
            cookie,
            artifacts: Artifacts {
                nn: Bundles {
                    dense: bundle(&nn["dense"])?,
                    norm: bundle(&nn["norm"])?,
                    head: bundle(&nn["head"])?,
                    router: bundle(&nn["router"])?,
                    moe: bundle(&nn["moe"])?,
                    prefill: bundle(&nn["prefill"])?,
                    stage_a: bundle(&nn["stage_a"])?,
                    ihc_hpc,
                },
                leaves: path(&a["leaves"])?,
                fp8: path(&a["fp8"])?,
                sdk: path(&a["sdk"])?,
                rope: path(&a["rope"])?,
                projection: path(&a["projection"])?,
            },
        })
    }
    fn limits(&self) -> Result<BatchLimits> {
        let bytes = std::fs::read(self.checkpoint.join("config.json")).map_err(error)?;
        crate::hy4f_contract::check_config_bytes(&bytes)?;
        if self.options.chunk_rows > 64 {
            // A bundle states the rows per rank and step it was built for: 1,024, or 4,096
            // with the wide step-row build.
            let rows = self.options.chunk_rows as u64;
            let covers = |built: &Value| {
                built.as_u64().is_some_and(|built| matches!(built, 1024 | 4096) && rows <= built)
            };
            for bundle in [
                &self.artifacts.nn.dense,
                &self.artifacts.nn.norm,
                &self.artifacts.nn.head,
                &self.artifacts.nn.router,
            ] {
                let m = bundle.verify()?;
                if !covers(&m["capacity_rows"]) {
                    return Err(error("explicit large-row backend manifest is required"));
                }
            }
            for bundle in [&self.artifacts.nn.moe, &self.artifacts.nn.prefill] {
                let m = bundle.verify()?;
                if !covers(&m["normal_input_capacity"])
                    || m["normal_grouped_capacity"].as_u64() != Some(139264)
                {
                    return Err(error(
                        "explicit ordinary-transport workspace manifest is required",
                    ));
                }
            }
        }
        BatchLimits::from_config(
            &Hy4fConfig::from_json(&bytes)?,
            self.options.active_per_rank,
            u32::try_from(self.options.chunk_rows).map_err(error)?,
        )
    }
}
struct Input {
    request: u32,
    tokens: Vec<u32>,
    phase: RequestPhase,
    /// The prompt token after a non-final extend chunk, the MTP layer's last input.
    next: Option<u32>,
}
enum Action {
    Admit {
        request: u32,
        seq: u64,
        reserve: u32,
    },
    Retire {
        request: u32,
        seq: u64,
    },
    Forward {
        epoch: u64,
        mode: CollectiveMode,
        chunks: Vec<Input>,
        outputs: Vec<u32>,
        observe: bool,
        observe_calls: bool,
        /// Test builds only (feature `fault-injection`): set the DSA status word.
        inject_fault: bool,
    },
    Stop,
}
impl Action {
    fn parse(v: &Value, step_requests: usize) -> Result<Self> {
        let kind = text(&v["kind"])?;
        match kind {
            "admit" => {
                let m = object(
                    v,
                    &["kind", "request_id", "admission_seq", "reserved_tokens"],
                )?;
                Ok(Self::Admit {
                    request: u32_value(&m["request_id"])?,
                    seq: number(&m["admission_seq"])?,
                    reserve: u32_value(&m["reserved_tokens"])?,
                })
            }
            "retire" => {
                let m = object(v, &["kind", "request_id", "admission_seq"])?;
                Ok(Self::Retire {
                    request: u32_value(&m["request_id"])?,
                    seq: number(&m["admission_seq"])?,
                })
            }
            "forward" => {
                let m = object_with_optional(
                    v,
                    &[
                        "kind",
                        "epoch",
                        "mode",
                        "chunks",
                        "output_requests",
                        "observe_logits",
                    ],
                    FORWARD_OPTIONAL,
                )?;
                let mode = match text(&m["mode"])? {
                    "extend" => CollectiveMode::Extend,
                    "decode" => CollectiveMode::Decode,
                    _ => return Err(error("unknown collective mode")),
                };
                let rows = array(&m["chunks"])?;
                let output = array(&m["output_requests"])?;
                let capacity = step_requests;
                if rows.len() > capacity || output.len() > capacity {
                    return Err(error("request list exceeds rank capacity"));
                }
                let mut chunks = Vec::new();
                for row in rows {
                    let row = object_with_optional(row, &["request_id", "tokens", "phase"], &["next_token"])?;
                    let tokens = array(&row["tokens"])?;
                    if tokens.is_empty() || tokens.len() > crate::serving_batch::MAX_STEP_ROWS {
                        return Err(error("chunk token extent refused"));
                    }
                    chunks.push(Input {
                        request: u32_value(&row["request_id"])?,
                        tokens: tokens.iter().map(u32_value).collect::<Result<_>>()?,
                        phase: match text(&row["phase"])? {
                            "extend" => RequestPhase::Extend,
                            "decode" if tokens.len() == 1 => RequestPhase::Decode,
                            "decode" => {
                                return Err(error("decode chunk requires exactly one token"));
                            }
                            // MTP verify: the bonus token and the draft.
                            "verify"
                                if (2..=1 + crate::serving_batch::MAX_MTP_DRAFTS)
                                    .contains(&tokens.len()) =>
                            {
                                RequestPhase::Verify
                            }
                            "verify" => {
                                return Err(error("verify chunk requires its bonus token and drafts"));
                            }
                            _ => return Err(error("unknown request phase")),
                        },
                        next: match row.get("next_token") {
                            Some(value) => Some(u32_value(value)?),
                            None => None,
                        },
                    });
                }
                Ok(Self::Forward {
                    epoch: number(&m["epoch"])?,
                    mode,
                    chunks,
                    outputs: output.iter().map(u32_value).collect::<Result<_>>()?,
                    observe: flag(&m["observe_logits"])?,
                    observe_calls: match m.get("observe_cuda_calls") {
                        Some(value) => flag(value)?,
                        None => false,
                    },
                    inject_fault: match m.get("inject_fault") {
                        Some(value) if text(value)? == "dsa_status" => true,
                        Some(_) => return Err(error("unknown injected fault")),
                        None => false,
                    },
                })
            }
            "stop" => {
                object(v, &["kind"])?;
                Ok(Self::Stop)
            }
            _ => Err(error("unknown action")),
        }
    }
    fn group_key(&self) -> Value {
        match self {
            Self::Admit {
                request,
                seq,
                reserve,
            } => json!({"kind":"admit","request_id":request,
                "admission_seq":seq,"reserved_tokens":reserve}),
            Self::Retire { request, seq } => {
                json!({"kind":"retire","request_id":request,"admission_seq":seq})
            }
            Self::Forward { epoch, mode, .. } => json!({"kind":"forward","epoch":epoch,
                "mode":if *mode==CollectiveMode::Extend {"extend"} else {"decode"}}),
            Self::Stop => json!({"kind":"stop"}),
        }
    }
    fn preflight(&self, requests: &Requests, last_epoch: u64) -> Result<()> {
        match self {
            Self::Admit {
                request,
                seq,
                reserve,
            } => {
                requests.check_admission(*request, *seq, *reserve)?;
            }
            Self::Retire { request, seq } => {
                requests.check_retirement(*request, *seq)?;
            }
            Self::Forward {
                epoch,
                mode,
                chunks,
                outputs,
                ..
            } => {
                if *epoch <= last_epoch {
                    return Err(error("stale forward epoch"));
                }
                let borrowed: Vec<_> = chunks
                    .iter()
                    .map(|c| Chunk {
                        request_id: c.request,
                        tokens: &c.tokens,
                        phase: c.phase,
                    })
                    .collect();
                let plan = requests.plan(&borrowed, *mode)?;
                let mut seen = BTreeSet::new();
                for id in outputs {
                    if !seen.insert(id) || !plan.sequences().iter().any(|s| s.request_id == *id) {
                        return Err(error("duplicate or foreign output request"));
                    }
                }
            }
            Self::Stop => {}
        }
        Ok(())
    }
}
struct Protocol {
    session: String,
    last_ticket: u64,
    pending: Option<(u64, Action)>,
}
impl Protocol {
    fn new(session: String) -> Self {
        Self {
            session,
            last_ticket: 0,
            pending: None,
        }
    }
    fn envelope(&self, v: &Value) -> Result<(String, u64)> {
        let op = text(&v["op"])?;
        object(
            v,
            if op == "prepare" {
                &["op", "session", "ticket", "action"]
            } else {
                &["op", "session", "ticket"]
            },
        )?;
        let ticket = number(&v["ticket"])?;
        if text(&v["session"])? != self.session || ticket == 0 || ticket <= self.last_ticket {
            return Err(error("foreign session or stale command ticket"));
        }
        Ok((op.to_owned(), ticket))
    }
    fn prepare(&mut self, ticket: u64, action: Action) -> Result<()> {
        if self.pending.is_some() {
            return Err(error("another action is already prepared"));
        }
        self.pending = Some((ticket, action));
        Ok(())
    }
    fn execute(&mut self, ticket: u64) -> Result<Action> {
        if self.pending.as_ref().map(|row| row.0) != Some(ticket) {
            return Err(error("execute has no exact prepared ticket"));
        }
        let (_, action) = self.pending.take().expect("checked prepared action");
        self.last_ticket = ticket;
        Ok(action)
    }
    fn abort(&mut self, ticket: u64) -> Result<()> {
        if self.pending.as_ref().is_some_and(|row| row.0 != ticket) {
            return Err(error("abort has a different prepared ticket"));
        }
        self.pending = None;
        self.last_ticket = ticket;
        Ok(())
    }
}
fn read_frame(reader: &mut impl BufRead) -> Result<Option<Value>> {
    let mut bytes = Vec::new();
    let count = reader
        .take(MAX_FRAME + 1)
        .read_until(b'\n', &mut bytes)
        .map_err(error)?;
    if count == 0 {
        return Ok(None);
    }
    if count as u64 > MAX_FRAME || bytes.last() != Some(&b'\n') {
        return Err(error("oversized or truncated protocol frame"));
    }
    serde_json::from_slice(&bytes).map(Some).map_err(error)
}
fn emit(writer: &mut impl Write, value: &Value) -> Result<()> {
    serde_json::to_writer(&mut *writer, value).map_err(error)?;
    writer.write_all(b"\n").map_err(error)?;
    writer.flush().map_err(error)
}
/// Debug-only nsys window (probe stages): `HY4F_DEBUG_PROFILE_EPOCHS=FIRST:LAST` starts the
/// CUDA profiler before epoch FIRST and stops it after epoch LAST, so `nsys profile
/// --capture-range=cudaProfilerApi` traces the same steps on every traced rank.
fn profile_epochs() -> Result<Option<(u64, u64)>> {
    let Ok(text) = std::env::var("HY4F_DEBUG_PROFILE_EPOCHS") else {
        return Ok(None);
    };
    let parsed = text
        .split_once(':')
        .and_then(|(a, b)| Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?)));
    match parsed {
        Some((first, last)) if 1 <= first && first <= last => Ok(Some((first, last))),
        _ => Err(error("HY4F_DEBUG_PROFILE_EPOCHS must be FIRST:LAST with 1 <= FIRST <= LAST")),
    }
}

fn profiler(start: bool) -> Result<()> {
    extern "C" {
        fn cudaProfilerStart() -> i32;
        fn cudaProfilerStop() -> i32;
    }
    let status = unsafe { if start { cudaProfilerStart() } else { cudaProfilerStop() } };
    if status != 0 {
        return Err(error(format!("cudaProfiler{} returned {status}", if start { "Start" } else { "Stop" })));
    }
    Ok(())
}

fn complete_logits(out: &Path, epoch: u64, value: &super::capacity::Output) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    if let Some(logits) = &value.complete_logits {
        if logits.len() != value.rows.len() {
            return Err(error("logits row count changed"));
        }
        let mut draft_row = 0u32;
        for (index, (prediction, row)) in value.rows.iter().zip(logits).enumerate() {
            // A verify request's later rows are its draft rows 1 and 2.
            draft_row = if index > 0 && value.rows[index - 1].request_id == prediction.request_id {
                draft_row + 1
            } else {
                0
            };
            let name = if draft_row > 0 {
                format!("epoch-{epoch}-request-{}-row-{draft_row}.f32", prediction.request_id)
            } else {
                format!("epoch-{epoch}-request-{}.f32", prediction.request_id)
            };
            let raw: Vec<_> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(out.join(&name))
                .map_err(error)?;
            file.write_all(&raw).map_err(error)?;
            rows.push(
                json!({"request_id":prediction.request_id,"row":draft_row,"file":name,
                "elements":row.len(),"sha256":crate::mtp_head::sha256_hex(&raw)}),
            );
        }
    }
    Ok(rows)
}
/// Debug-only (`digest` feature): write the step's layer digest table next to its logits.
#[cfg(feature = "digest")]
fn write_digest(out: &Path, value: &super::capacity::Output) -> Result<Option<Value>> {
    use super::capacity_digest::{LAYERS, POINTS, SLOTS};
    let Some(table) = &value.digest else {
        return Ok(None);
    };
    let name = format!("epoch-{}-digest.bin", value.epoch);
    let raw: Vec<_> = table.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(out.join(&name), &raw).map_err(error)?;
    Ok(Some(json!({"file":name,"layers":LAYERS,"points":POINTS,"slots":SLOTS,
        "sha256":crate::mtp_head::sha256_hex(&raw)})))
}
fn lock_compilers() -> Result<()> {
    type Lock = unsafe extern "C" fn() -> i32;
    let function = unsafe {
        std::mem::transmute::<*mut std::ffi::c_void, Lock>(
            crate::r4_qualified_library::Module::process_symbol(b"r5_refuse_compiler_processes\0")?,
        )
    };
    if unsafe { function() } != 0 {
        return Err(error("compiler-process refusal failed"));
    }
    Ok(())
}
/// The ready event's device memory fields (the front reads used = total - free_before_cache): the
/// free memory before the DSA/KV cache opened, with the bytes the torch cache's reserve holds added
/// back (the bound counts that reserve), the cache's upper bound, and from `after_open`,
/// `device_memory_info`'s (free, total) after every owner opened, the free memory then and the
/// device's total memory.
fn memory_fields(ready: &mut Value, free_before_cache: u64, cache_upper_bound: u64, after_open: (u64, u64)) {
    let (free_after_open, device_total) = after_open;
    ready["device_total_memory"] = json!(device_total);
    ready["free_before_cache"] = json!(free_before_cache);
    ready["cache_upper_bound"] = json!(cache_upper_bound);
    ready["free_after_open"] = json!(free_after_open);
}
/// The ready event's KV pool fields, and the startup line that repeats them on stderr
/// (`HY4F_KV_POOL_READY`): the pool per rank (`resident_tokens`), the context a request may reach on it
/// (`context_limit`, the model's context capped by the pool less the positions a request reserves
/// past it, `service::reservation_extra`: 2K with DFly2; what the front end admits at most), the
/// free memory and the startup bound it was checked against, the margin between them (signed;
/// `serve_launch::KV_POOL_MARGIN` is the target), DFly2's draft depth K (0 off) and its workspace
/// reserve inside the bound (the same for every K), the machine step rows and the prefill overflow
/// block the bound reserves for them (`serve_scheduler::overflow_reserve_bytes`, 0 at 8,192). The
/// first start of a pool reads off whether its formula holds.
fn pool_fields(ready: &mut Value, options: &Options, model_context: u32, free: u64, bound: u64) -> String {
    let context_limit = model_context.min(options.resident_tokens.saturating_sub(service::reservation_extra(options)));
    let margin = i128::from(free) - i128::from(bound);
    let reserve = if options.dfly { super::capacity_dfly_weights::DFLY_WORKSPACE_RESERVE } else { 0 };
    let drafts = if options.dfly { options.mtp_drafts } else { 0 };
    let overflow = crate::serve_scheduler::overflow_reserve_bytes(options.step_rows as usize);
    ready["context_limit"] = json!(context_limit);
    ready["pool_margin"] = json!(margin as i64);
    ready["drafts"] = json!(drafts);
    ready["step_rows"] = json!(options.step_rows);
    ready["overflow_reserve"] = json!(overflow);
    format!(
        "HY4F_KV_POOL_READY {}",
        json!({"rank":options.rank,"dfly":options.dfly,"drafts":drafts,"resident_tokens":options.resident_tokens,
            "context_limit":context_limit,"free_before_cache":free,"cache_upper_bound":bound,
            "margin":margin as i64,"target_margin":crate::serve_launch::KV_POOL_MARGIN,
            "dfly_workspace_reserve":reserve,"step_rows":options.step_rows,"overflow_reserve":overflow})
    )
}
/// The ready event's vision field (P6): `false` with vision off; with it on, the load record
/// (`serve_vision::VitDevice::load`: the budget the startup bound counted, the load time, the
/// library's sha256 and device digest) and `free_after_vision`, the device's free bytes once
/// the tower and the encode cache are allocated (L3 compares it with `free_after_open`).
fn vision_fields(ready: &mut Value, vision: Option<(&Value, u64)>) {
    ready["vision"] = match vision {
        None => json!(false),
        Some((record, free_after_vision)) => {
            let mut v = record.clone();
            v["free_after_vision"] = json!(free_after_vision);
            v
        }
    };
}
fn worker(config: Configuration, job: &str) -> Result<()> {
    let job_root = std::env::current_dir()
        .map_err(error)?
        .join(".b200-out")
        .join(job);
    worker_in(config, &job_root)
}
fn worker_in(config: Configuration, job_root: &Path) -> Result<()> {
    std::fs::create_dir_all(job_root).map_err(error)?;
    let out = job_root.join(format!("rank-{}", config.options.rank));
    std::fs::create_dir(&out).map_err(error)?;
    // P6: the vision path's files and library are checked before the long weight load, so a
    // missing or altered part refuses the start at once; the tower loads after the runtime.
    let vision_parts = match config.service.as_ref().and_then(|s| s.vision_kernels.as_ref()) {
        Some(kernels) => Some(crate::serve_vision::check_vision_parts(
            kernels,
            &config.checkpoint,
            hy4f_vit::guard::process_variable,
        )?),
        None => None,
    };
    lock_compilers()?;
    startup_mark_rank(i32::from(config.options.rank), "compilers_locked");
    hy4f_kernels::host::set_device(i32::from(config.options.rank)).map_err(error)?;
    startup_mark("worker_start");
    let limits = config.limits()?;
    let mut requests = Requests::new(config.options.rank, config.options.resident_tokens, limits)?;
    // A start with pooled prefill that falls back meets the other ranks in the step-sync region.
    if let Some(service) = config.service.as_ref().filter(|_| config.options.pooled_prefill) {
        crate::cp_runtime::set_startup_sync(&service.sync);
    }
    let mut runtime = unsafe {
        Runtime::open(
            &config.checkpoint,
            &config.artifacts,
            config.options,
            &config.cookie,
        )?
    };
    startup_mark("runtime_open_done");
    // The load-time BF16 -> FP8 casts' host CPU use and wall time.
    eprintln!("{}", crate::weights::cast::load_line(config.options.rank));
    let (free, bound) = runtime.memory_admission();
    let (retired, gain) = runtime.cold_retirement();
    let (raw, compact, compared, raw_gain) = runtime.compact_retirement();
    // Device memory left after every owner opened (the MTP admission margin), and the device's total.
    let after_open = hy4f_kernels::host::device_memory_info().map_err(error)?;
    // P6: the vision tower and the encode cache, within the startup bound's vision term.
    let vision = match &vision_parts {
        Some(parts) => {
            let budget = crate::serve_vision::VisionBudget::for_largest_image();
            let (device, record) = crate::serve_vision::VitDevice::load(
                parts,
                &config.checkpoint,
                i32::from(config.options.rank),
                &budget,
                after_open.0,
            )?;
            let after_vision = hy4f_kernels::host::device_memory_info().map_err(error)?;
            startup_mark("vision_loaded");
            let rank = service::VisionRank {
                params: std::sync::Arc::new(parts.params.clone()),
                stage: crate::serve_vision::EncodeStage::new(device)?,
            };
            Some((rank, record, after_vision.0))
        }
        None => None,
    };
    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    let mut ready = json!({"event":"ready","rank":config.options.rank,"session":config.session,"source_commit":config.source_commit,
        "model_context":limits.model_context(),"resident_tokens":config.options.resident_tokens,
        "cold_streamed_retired_bytes":retired,"cold_streamed_free_gain":gain,
        "cold_raw_retired_bytes":raw,"compact_weight_bytes":compact,
        "compact_compared_bytes":compared,"cold_raw_free_gain":raw_gain,
        "routed_bank":runtime.routed_bank_bytes().json(),
        "mtp":config.options.mtp,"dfly":config.options.dfly,"full_model_qualified":false,
        "reservation_extra":service::reservation_extra(&config.options)});
    memory_fields(&mut ready, free, bound, after_open);
    eprintln!("{}", pool_fields(&mut ready, &config.options, limits.model_context(), free, bound));
    vision_fields(&mut ready, vision.as_ref().map(|(_, record, after)| (record, *after)));
    emit(&mut writer, &ready)?;
    if let Some(service) = &config.service {
        return service::serve(&config, service, requests, runtime, vision.map(|(rank, _, _)| rank), &mut writer);
    }
    let mut protocol = Protocol::new(config.session);
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut last_epoch = 0;
    let profile = profile_epochs()?;
    let mut serve = || -> Result<()> {
        while let Some(v) = read_frame(&mut reader)? {
            let received_ns = monotonic_ns();
            let (op, ticket) = protocol.envelope(&v)?;
            let response = match op.as_str() {
                "prepare" => {
                    let action = Action::parse(&v["action"], config.options.step_requests())?;
                    action.preflight(&requests, last_epoch)?;
                    let group_key = action.group_key();
                    protocol.prepare(ticket, action)?;
                    json!({"event":"prepared","group_key":group_key})
                }
                "abort" => {
                    protocol.abort(ticket)?;
                    json!({"event":"aborted"})
                }
                "execute" => match protocol.execute(ticket)? {
                    Action::Admit {
                        request,
                        seq,
                        reserve,
                    } => {
                        let owner = requests.admit(request, seq, reserve)?;
                        json!({"event":"admitted","request_id":request,"owner":owner})
                    }
                    Action::Retire { request, seq } => {
                        runtime.retire(&mut requests, request, seq)?;
                        json!({"event":"retired","request_id":request})
                    }
                    Action::Forward {
                        epoch,
                        mode,
                        chunks,
                        outputs,
                        observe,
                        observe_calls,
                        inject_fault,
                    } => {
                        #[cfg(feature = "fault-injection")]
                        if inject_fault {
                            crate::serving_dsa::arm_status_fault();
                        }
                        #[cfg(not(feature = "fault-injection"))]
                        let _ = inject_fault;
                        let borrowed: Vec<_> = chunks
                            .iter()
                            .map(|c| Chunk {
                                request_id: c.request,
                                tokens: &c.tokens,
                                phase: c.phase,
                            })
                            .collect();
                        let observation = if observe_calls {
                            Some(
                                hy4f_kernels::host::observation::Observation::begin()
                                    .map_err(error)?,
                            )
                        } else {
                            None
                        };
                        let next: Vec<(u32, u32)> = chunks
                            .iter()
                            .filter_map(|c| c.next.map(|token| (c.request, token)))
                            .collect();
                        if profile.is_some_and(|(first, _)| first == epoch) {
                            profiler(true)?;
                        }
                        let value = runtime.forward(
                            epoch,
                            &mut requests,
                            &borrowed,
                            mode,
                            &outputs,
                            observe,
                            &next,
                        )?;
                        if profile.is_some_and(|(_, last)| last == epoch) {
                            profiler(false)?;
                        }
                        let returned_ns = monotonic_ns();
                        let calls = match observation {
                            Some(scope) => Some(cuda_calls(&scope.finish().map_err(error)?)),
                            None => None,
                        };
                        let logits = complete_logits(&out, epoch, &value)?;
                        #[cfg(feature = "digest")]
                        let digest = write_digest(&out, &value)?;
                        last_epoch = value.epoch;
                        let predictions: Vec<_> = value
                            .predictions
                            .iter()
                            .map(|p| json!({"request_id":p.request_id,"token_id":p.token_id}))
                            .collect();
                        let mut completed = json!({"event":"completed","epoch":value.epoch,
                            "predictions":predictions,"logits":logits,
                            "free_tokens":requests.available_tokens(),
                            "timing":{"execute_received_ns":received_ns,
                                "forward_returned_ns":returned_ns,"gpu_ms":value.gpu_ms,
                                "gpu_gap_ms":value.gpu_gap_ms,"host_enqueue_ms":value.host_enqueue_ms,
                                "host_enqueue_cpu_ms":value.host_enqueue_cpu_ms,
                                "host_stage_ms":value.host_stage_ms,
                                "verify_graph":value.verify_graph,
                                "verify_graph_b":value.verify_graph_b}});
                        if let Some(calls) = calls {
                            completed["cuda_calls"] = calls;
                        }
                        if let Some(drafts) = &value.drafts {
                            let encode = |rows: &[super::capacity::Prediction]| {
                                rows.iter()
                                    .map(|p| json!({"request_id":p.request_id,"token_id":p.token_id}))
                                    .collect::<Vec<_>>()
                            };
                            completed["drafts"] = json!(encode(drafts));
                            completed["rows"] = json!(encode(&value.rows));
                        }
                        #[cfg(feature = "digest")]
                        if let Some(digest) = digest {
                            completed["digest"] = digest;
                        }
                        completed
                    }
                    Action::Stop => {
                        emit(
                            &mut writer,
                            &json!({"event":"stopped","ticket":ticket,"rank":config.options.rank,
                            "session":protocol.session}),
                        )?;
                        return Ok(());
                    }
                },
                _ => return Err(error("unknown command operation")),
            };
            let mut response = response;
            response["ticket"] = json!(ticket);
            response["rank"] = json!(config.options.rank);
            response["session"] = json!(protocol.session);
            if let Some(timing) = response.get_mut("timing") {
                timing["reply_ns"] = json!(monotonic_ns());
            }
            emit(&mut writer, &response)?;
        }
        Err(error("coordinator disconnected without a stop action"))
    };
    let served = serve();
    if let Err(e) = &served {
        // Report the cause before any teardown, then leave without it: dropping the
        // runtime runs DeepEP's cross-rank barrier, which cannot complete once this
        // rank has left the group (the error-path gate found the cause lost behind that barrier).
        eprintln!("CAPACITY_WORKER_FATAL {e}");
        std::process::exit(1);
    }
    served
}
/// CPU configuration checks and a broker-only persistent GPU actor; `job` is the broker
/// job the caller runs in (`None` outside a job: only `--check-config` works then).
pub fn run_cli(args: &[String], job: Option<&str>) -> Result<()> {
    let (check, file) = match args {
        [flag, file] if flag == "--check-config" => (true, file),
        [file] => (false, file),
        _ => return Err(error("expected [--check-config] CONFIG")),
    };
    if !check {
        let _ = configure_worker_allocator();
    }
    let file = Path::new(file);
    if std::fs::metadata(file).map_err(error)?.len() > 1 << 20 {
        return Err(error("configuration exceeds one MiB"));
    }
    let config = Configuration::parse(
        &serde_json::from_slice(&std::fs::read(file).map_err(error)?).map_err(error)?,
    )?;
    if !check {
        startup_mark_rank(i32::from(config.options.rank), "process_main");
    }
    if check {
        if std::env::var("CUDA_VISIBLE_DEVICES").as_deref() != Ok("") {
            return Err(error("configuration check requires hidden GPUs"));
        }
        let limits = config.limits()?;
        println!(
            "{}",
            json!({"verdict":"PASS_CAPACITY_WORKER_CONFIG","gpu_used":false,
            "rank":config.options.rank,"model_context":limits.model_context()})
        );
        return Ok(());
    }
    let job = job.ok_or_else(|| error("a broker job is required"))?.to_owned();
    if job.len() != 20
        || job.as_bytes()[8] != b'-'
        || job.as_bytes()[15] != b'-'
        || !job
            .bytes()
            .enumerate()
            .all(|(i, b)| i == 8 || i == 15 || b.is_ascii_digit())
        || std::env::var("CUDA_VISIBLE_DEVICES").as_deref() != Ok("0,1,2,3,4,5,6,7")
        || std::env::var("HY4F_CAPACITY_RANK").ok().as_deref()
            != Some(&config.options.rank.to_string())
        || std::env::var("IG_SOURCE_HEAD").ok().as_deref() != Some(config.source_commit.as_str())
    {
        return Err(error(
            "broker source, GPU range, rank or job identity refused",
        ));
    }
    worker(config, &job)
}
/// The service worker of `inferground worker`: one rank of a service the
/// same binary launched, with no broker job. `out_root/rank-R` takes this rank's files.
/// The launcher sets the environment (`serve_launch::worker_env`); this checks only that
/// the configuration is a service one and the rank variable agrees.
pub fn run_embedded(file: &Path, out_root: &Path) -> Result<()> {
    let _ = configure_worker_allocator();
    if std::fs::metadata(file).map_err(error)?.len() > 1 << 20 {
        return Err(error("configuration exceeds one MiB"));
    }
    let config = Configuration::parse(
        &serde_json::from_slice(&std::fs::read(file).map_err(error)?).map_err(error)?,
    )?;
    startup_mark_rank(i32::from(config.options.rank), "process_main");
    if config.service.is_none()
        || std::env::var("HY4F_CAPACITY_RANK").ok().as_deref() != Some(&config.options.rank.to_string())
    {
        return Err(error("an embedded worker needs a service configuration of its own rank"));
    }
    worker_in(config, out_root)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_tier_keys_are_refused_without_what_they_need() {
        let keys = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(cache_tiers(&keys(json!({})), true).unwrap(), (0, None));
        assert_eq!(cache_tiers(&keys(json!({"host_cache_bytes": 1024})), true).unwrap(), (1024, None));
        let disk = json!({"host_cache_bytes": 1024, "disk_cache_dir": "/kv", "disk_cache_bytes": 4096});
        assert_eq!(cache_tiers(&keys(disk.clone()), true).unwrap(), (1024, Some((PathBuf::from("/kv"), 4096))));
        // The host tier without the prefix cache; the disk tier without the host tier, with a
        // relative directory, with half of its keys or no size; a size that is not a number.
        for (bad, prefix_cache) in [
            (json!({"host_cache_bytes": 1024}), false),
            (disk.clone(), false),
            (json!({"disk_cache_dir": "/kv", "disk_cache_bytes": 4096}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_dir": "kv", "disk_cache_bytes": 4096}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_dir": "/kv"}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_bytes": 4096}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_dir": "/kv", "disk_cache_bytes": 0}), true),
            (json!({"host_cache_bytes": "1G"}), true),
        ] {
            assert!(cache_tiers(&keys(bad.clone()), prefix_cache).is_err(), "{bad} prefix_cache={prefix_cache}");
        }
    }
    /// The ready event carries the device's total memory next to free_before_cache
    /// and free_after_open, and keeps the earlier fields. `after_open` is `device_memory_info`'s
    /// (free, total), the order of its source below: free goes to free_after_open, total to
    /// device_total_memory.
    #[test]
    fn the_ready_event_carries_the_device_total_beside_the_free_memory() {
        const HOST: &str = include_str!("../../hy4f-kernels/src/host.rs");
        let info = HOST.find("pub fn device_memory_info() -> Result<(u64, u64)> {").expect("device_memory_info");
        let body = &HOST[info..info + HOST[info..].find("\n}\n").expect("its end")];
        assert!(body.contains("cudaMemGetInfo(&mut free, &mut total)") && body.contains("Ok((free as u64, total as u64))"));
        let mut ready = json!({"event":"ready","rank":3,"mtp":false});
        memory_fields(&mut ready, 59_000_000_000, 52_657_848_324, (6_000_000_000, 192_265_158_656));
        assert_eq!(
            ready,
            json!({"event":"ready","rank":3,"mtp":false,"device_total_memory":192_265_158_656u64,
                "free_before_cache":59_000_000_000u64,"cache_upper_bound":52_657_848_324u64,
                "free_after_open":6_000_000_000u64})
        );
    }
    /// The ready event's pool fields and the startup line: the pool, the served context limit, the
    /// free memory, the bound and their signed margin, with DFly2's workspace reserve when it is on.
    #[test]
    fn the_ready_event_and_the_startup_line_carry_the_pool_and_its_margin() {
        let options = crate::forward_device::capacity::Options {
            rank: 2,
            resident_tokens: 1_007_872,
            chunk_rows: 4096,
            score_bytes: 536_870_912,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: 5,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: true,
            batch_invariant: true,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: 0,
            step_rows: 8192,
            pooled_prefill: false,
        };
        let mut ready = json!({"event":"ready"});
        let line = pool_fields(&mut ready, &options, 1_048_576, 60_000_000_000, 59_000_000_000);
        // The context a request may reach: the pool less DFly2's 2K reserved positions.
        let extra = super::super::capacity::extra_drafts();
        let context = 1_007_872 - 10 - extra;
        assert_eq!(
            ready,
            json!({"event":"ready","context_limit":context,"pool_margin":1_000_000_000i64,"drafts":5,"step_rows":8192,
                "overflow_reserve":0})
        );
        let value: Value = serde_json::from_str(line.strip_prefix("HY4F_KV_POOL_READY ").unwrap()).unwrap();
        assert_eq!(
            value,
            json!({"rank":2,"dfly":true,"drafts":5,"resident_tokens":1_007_872,"context_limit":context,
                "free_before_cache":60_000_000_000u64,"cache_upper_bound":59_000_000_000u64,"margin":1_000_000_000i64,
                "target_margin":128u64 << 20,"dfly_workspace_reserve":356u64 << 20,"step_rows":8192,"overflow_reserve":0})
        );
        // 16,384 machine step rows: the overflow block the bound reserves for them.
        let wide = crate::forward_device::capacity::Options { step_rows: 16_384, ..options };
        let line = pool_fields(&mut ready, &wide, 1_048_576, 60_000_000_000, 59_000_000_000);
        let expect_ovf = crate::serve_scheduler::overflow_reserve_bytes(16_384);
        assert_eq!((ready["step_rows"].clone(), ready["overflow_reserve"].clone()), (json!(16_384), json!(expect_ovf)));
        assert!(line.contains("\"step_rows\":16384") && line.contains(&format!("\"overflow_reserve\":{expect_ovf}")), "{line}");
        // K = 3: the depth in both, the same reserve.
        let three = crate::forward_device::capacity::Options { mtp_drafts: 3, ..options };
        let line = pool_fields(&mut ready, &three, 1_048_576, 60_000_000_000, 59_000_000_000);
        assert_eq!((ready["drafts"].clone(), ready["context_limit"].clone()), (json!(3), json!(1_007_872 - 6 - extra)));
        assert!(line.contains("\"drafts\":3") && line.contains(&format!("\"dfly_workspace_reserve\":{}", 356u64 << 20)), "{line}");
        let off = crate::forward_device::capacity::Options { dfly: false, mtp_drafts: 1, resident_tokens: 1_048_576, ..options };
        let line = pool_fields(&mut ready, &off, 1_048_576, 1, 3);
        assert_eq!((ready["context_limit"].clone(), ready["pool_margin"].clone()), (json!(1_048_576), json!(-2)));
        assert_eq!(ready["drafts"], json!(0));
        assert!(line.contains("\"dfly\":false") && line.contains("\"drafts\":0") && line.contains("\"dfly_workspace_reserve\":0"), "{line}");
    }
    /// The layout of a measured stage manifest, as the front end's launch reads it.
    fn launch_layout() -> crate::serve_launch::Layout {
        let b = |n: &str| json!({"directory": format!("/x/{n}"), "manifest_sha256": "ab".repeat(32)});
        let stage = json!({
            "checkpoint": "/w/Hy4f-FP8",
            "artifacts": {"nn": {"dense": b("dense"), "norm": b("norm"), "head": b("head"),
                "router": b("router"), "moe": b("moe"), "prefill": b("prefill"), "stage_a": b("stage-a")},
                "leaves": "/x/leaves", "fp8": "/x/fp8", "sdk": "/x/sdk", "rope": "/x/rope",
                "projection": "/x/projection", "vit": "/x/vit", "ihc": "/x/ihc"},
            "deepgemm": {"path": "/x/dg"}, "deepep": {"path": "/x/ep"},
            "preloads": [{"path": "/x/guard/no-compile.so"}, {"path": "/lib/libcuda.so.1"}],
            "library_directories": ["/l/a", "/l/b"],
            "nccl_library": "/l/a/libnccl.so.2",
        });
        crate::serve_launch::Layout::from_stage_manifest(&stage).unwrap()
    }
    /// The served `batch_invariant` default reaches the runtime: the front end's launch defaults
    /// (`serve_launch::B200X8`) write the key into the rank configuration, and this worker's
    /// parser hands it to `Options`, the value `Runtime::open` gives the decoder (pinned in
    /// tests/p3_batch_invariance.rs). Off travels the same way; only a configuration written
    /// before the switch, without the key, reads as the derivation baseline (off).
    #[test]
    fn the_served_batch_invariant_default_reaches_the_runtime_options() {
        let layout = launch_layout();
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let served = Configuration::parse(&rank_config(&crate::serve_launch::B200X8)).unwrap();
        assert!(served.options.batch_invariant, "the served default must arrive on");
        let mut off = crate::serve_launch::B200X8.clone();
        off.batch_invariant = false;
        assert!(!Configuration::parse(&rank_config(&off)).unwrap().options.batch_invariant);
        let mut older = rank_config(&crate::serve_launch::B200X8);
        older["service"].as_object_mut().unwrap().remove("batch_invariant");
        assert!(!Configuration::parse(&older).unwrap().options.batch_invariant);
        let mut typo = rank_config(&crate::serve_launch::B200X8);
        typo["service"]["batch_invariant"] = json!("true");
        assert!(Configuration::parse(&typo).is_err(), "a non-boolean value is refused, not read as off");
    }
    /// `share_qkv_gate_quant` (on by default) reaches the runtime options: the served default
    /// writes the key and reads on; off writes no key and reads off; a non-boolean is refused.
    #[test]
    fn the_shared_quantization_switch_reaches_the_runtime_options() {
        let layout = launch_layout();
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let mut off = crate::serve_launch::B200X8.clone();
        off.share_qkv_gate_quant = false;
        let off = rank_config(&off);
        assert!(off["service"].get("share_qkv_gate_quant").is_none(), "off writes no key");
        if std::env::var_os("HY4F_DEBUG_SHARE_QKV_GATE_QUANT").is_none() {
            assert!(!Configuration::parse(&off).unwrap().options.share_qkv_gate_quant);
        }
        let on = rank_config(&crate::serve_launch::B200X8);
        assert_eq!(on["service"]["share_qkv_gate_quant"], json!(true), "the served default is on");
        assert!(Configuration::parse(&on).unwrap().options.share_qkv_gate_quant);
        let mut typo = on.clone();
        typo["service"]["share_qkv_gate_quant"] = json!("true");
        assert!(Configuration::parse(&typo).is_err(), "a non-boolean value is refused");
    }
    /// `static_sparse_decode` (on by default) reaches the runtime options the same way.
    #[test]
    fn the_single_launch_sparse_decode_switch_reaches_the_runtime_options() {
        let layout = launch_layout();
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let mut off = crate::serve_launch::B200X8.clone();
        off.static_sparse_decode = false;
        let off = rank_config(&off);
        assert!(off["service"].get("static_sparse_decode").is_none(), "off writes no key");
        if std::env::var_os("HY4F_DEBUG_STATIC_SPARSE_DECODE").is_none() {
            assert!(!Configuration::parse(&off).unwrap().options.static_sparse_decode);
        }
        let on = rank_config(&crate::serve_launch::B200X8);
        assert_eq!(on["service"]["static_sparse_decode"], json!(true), "the served default is on");
        assert!(Configuration::parse(&on).unwrap().options.static_sparse_decode);
        let mut typo = on.clone();
        typo["service"]["static_sparse_decode"] = json!(1);
        assert!(Configuration::parse(&typo).is_err(), "a non-boolean value is refused");
    }
    /// `[scheduler] ihc_hpc` reaches the NN bundles: off (the served default) writes no key and opens
    /// no group; on, the installed layout's ihc group directory; on with a layout that has no
    /// ihc group, the configuration is refused.
    #[test]
    fn the_hpc_ihc_switch_reaches_the_nn_bundles() {
        let rank_config = |layout: &crate::serve_launch::Layout, d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let mut layout = launch_layout();
        layout.ihc = None;
        let mut off = crate::serve_launch::B200X8.clone();
        off.ihc_hpc = false;
        let served_off = rank_config(&layout, &off);
        assert!(served_off["service"].get("ihc_hpc").is_none(), "off writes no key");
        assert_eq!(Configuration::parse(&served_off).unwrap().artifacts.nn.ihc_hpc, None);
        assert!(!crate::serve_launch::B200X8.ihc_hpc, "the served default is off");
        let mut on = crate::serve_launch::B200X8.clone();
        on.ihc_hpc = true;
        let without = rank_config(&layout, &on);
        assert_eq!(without["service"]["ihc_hpc"], Value::Null);
        assert!(Configuration::parse(&without).is_err(), "on without the group is refused");
        layout.ihc = Some(PathBuf::from("/x/ihc"));
        let with = rank_config(&layout, &on);
        assert_eq!(with["service"]["ihc_hpc"], json!("/x/ihc"));
        assert_eq!(Configuration::parse(&with).unwrap().artifacts.nn.ihc_hpc, Some(PathBuf::from("/x/ihc")));
        assert!(rank_config(&layout, &off)["service"].get("ihc_hpc").is_none());
        let mut relative = with.clone();
        relative["service"]["ihc_hpc"] = json!("x/ihc");
        assert!(Configuration::parse(&relative).is_err(), "a relative directory is refused");
    }
    /// Pooled prefill (`serve_launch::with_pooled_prefill`, off by default) reaches the runtime
    /// options: on, the pool less the scratch region and the exchange buffers' share, every KV
    /// allocation smaller than off by that share (the exchange buffers take its bytes); off (no key),
    /// the switch stays off.
    #[test]
    fn the_pooled_prefill_switch_reaches_the_runtime_options() {
        let layout = launch_layout();
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let off = Configuration::parse(&rank_config(&crate::serve_launch::B200X8)).unwrap().options;
        assert!(!off.pooled_prefill);
        let d = crate::serve_launch::with_pooled_prefill(crate::serve_launch::B200X8.clone(), true).unwrap();
        let on = Configuration::parse(&rank_config(&d)).unwrap().options;
        assert!(on.pooled_prefill);
        let exchange = crate::cp_plan::CP_EXCHANGE_TOKENS as u32;
        assert_eq!(on.resident_tokens + crate::cp_plan::CP_SCRATCH_TOKENS as u32 + exchange, off.resident_tokens);
        assert_eq!(on.cache_tokens() + exchange, off.cache_tokens());
        let mut bad = rank_config(&d);
        bad["pooled_prefill"] = json!(1);
        assert!(Configuration::parse(&bad).is_err());
    }
    /// DFly2 (`serve_launch::with_dfly`, on by default) reaches the runtime options: on, `dfly` with
    /// K drafts (1 to 5) and no MTP, the DFly2 pool, a valid configuration with 32 (1 + K) output rows
    /// whose scheduler reserves 2K positions (the ready event's `reservation_extra`); off (no key),
    /// none of it.
    #[test]
    fn the_dfly_switch_reaches_the_runtime_options() {
        let layout = launch_layout();
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let on = crate::serve_launch::B200X8.clone();
        let parsed = Configuration::parse(&rank_config(&on)).unwrap().options;
        assert!(parsed.dfly && !parsed.mtp && !parsed.verify_graph);
        assert_eq!((parsed.mtp_drafts, parsed.resident_tokens), (5, crate::serve_launch::B200X8_DFLY_RESIDENT_TOKENS));
        assert_eq!(parsed.output_rows(), 32 * 6);
        let off_defaults = crate::serve_launch::with_dfly(on.clone(), false, None, None).unwrap();
        let off = Configuration::parse(&rank_config(&off_defaults)).unwrap().options;
        assert!(!off.dfly && !off.mtp);
        assert_eq!((off.output_rows(), off.resident_tokens), (32, crate::serve_launch::B200X8_RESIDENT_TOKENS));
        for k in 1..=5u8 {
            let d = crate::serve_launch::with_dfly(on.clone(), true, Some(k), None).unwrap();
            let at_k = Configuration::parse(&rank_config(&d)).unwrap().options;
            assert_eq!((at_k.mtp_drafts, at_k.resident_tokens), (k, crate::serve_launch::B200X8_DFLY_RESIDENT_TOKENS));
            assert_eq!(at_k.output_rows(), 32 * (1 + usize::from(k)));
            if super::super::capacity::extra_drafts() == 0 {
                assert_eq!(service::reservation_extra(&at_k), 2 * u32::from(k), "K = {k}");
                // The front end admits with what the launch reports and serves.
                assert_eq!(service::reservation_extra(&at_k), crate::serve_launch::reservation_extra(&d), "K = {k}");
            }
        }
        if super::super::capacity::extra_drafts() == 0 {
            assert_eq!((service::reservation_extra(&parsed), service::reservation_extra(&off)), (10, 0));
        }
        // DFly2 with no drafts or more than five, or with MTP, is refused at parse.
        for k in [0, 6, 8] {
            let mut bad = rank_config(&on);
            bad["mtp_drafts"] = json!(k);
            assert!(Configuration::parse(&bad).is_err(), "K = {k}");
        }
        let mut both = rank_config(&on);
        both["mtp"] = json!(true);
        assert!(Configuration::parse(&both).is_err());
        let mut typo = rank_config(&on);
        typo["dfly"] = json!("true");
        assert!(Configuration::parse(&typo).is_err(), "a non-boolean value is refused, not read as off");
    }
    /// The machine step rows reach the runtime options: DFly2's default 17,920 (whose startup bound
    /// holds the overflow block), 8,192 without a key, and nothing past 8 x 4,096.
    #[test]
    fn the_step_rows_reach_the_runtime_options() {
        use crate::forward_device::capacity::cache_upper_bound;
        let layout = launch_layout();
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let on = Configuration::parse(&rank_config(&crate::serve_launch::B200X8)).unwrap().options;
        assert_eq!((on.step_rows, on.resident_tokens), (17_920, crate::serve_launch::B200X8_DFLY_RESIDENT_TOKENS));
        let narrow = crate::serve_launch::with_step_rows(crate::serve_launch::B200X8.clone(), Some(8192)).unwrap();
        let narrow = Configuration::parse(&rank_config(&narrow)).unwrap().options;
        assert_eq!(narrow.step_rows, 8192);
        let main = 1 << 30;
        let same_pool = crate::forward_device::capacity::Options { resident_tokens: on.resident_tokens, ..narrow };
        assert_eq!(
            cache_upper_bound(&on, main) - cache_upper_bound(&same_pool, main),
            crate::serve_scheduler::overflow_reserve_bytes(on.step_rows as usize)
        );
        for bad in [0, 7, 32_769] {
            let mut beyond = rank_config(&crate::serve_launch::B200X8);
            beyond["step_rows"] = json!(bad);
            assert!(Configuration::parse(&beyond).is_err(), "{bad}");
        }
    }
    /// The worker half of `ig-hy4f-serve --hold-submissions N` (P3 stage E, lease E1): with a hold,
    /// every rank's configuration as the launch writes it parses as held, so no rank steps before
    /// the front end's `release`; without one (the default), none is held.
    #[test]
    fn a_held_launch_holds_every_rank_and_the_default_none() {
        let layout = launch_layout();
        for hold in [0, 8] {
            let mut defaults = crate::serve_launch::B200X8.clone();
            defaults.hold_submissions = hold;
            let prepared = crate::serve_launch::prepare_launch(
                &layout, &defaults, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
                Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &[],
            );
            assert_eq!(prepared.spec.hold_submissions, hold);
            assert_eq!(prepared.configs.len(), crate::serve_front::RANKS);
            for (path, bytes) in &prepared.configs {
                let mut config: Value = serde_json::from_slice(bytes).unwrap();
                config["cookie"] = json!("ab".repeat(128));
                let service = Configuration::parse(&config).unwrap().service.expect("a service-mode configuration");
                assert_eq!(service.hold, hold > 0, "{}", path.display());
            }
        }
    }
    /// P6, `[scheduler] vision`: the launch writes the switch and the installed vision kernel
    /// group into every rank's service block, and the worker reads them: on, the group's path
    /// and the vision budget in `Options` (the startup bound's vision term); off, neither. Each
    /// key without the other is refused, as is a non-boolean switch; a configuration written
    /// before the switch reads as off.
    #[test]
    fn the_vision_switch_and_its_kernel_group_reach_the_worker() {
        let layout = launch_layout();
        assert_eq!(layout.vit, Some(PathBuf::from("/x/vit")));
        let rank_config = |d: &crate::serve_launch::Defaults| {
            let mut c = crate::serve_launch::worker_config(
                &layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"),
            );
            c["cookie"] = json!("ab".repeat(128));
            c
        };
        let on = Configuration::parse(&rank_config(&crate::serve_launch::B200X8)).unwrap();
        assert_eq!(on.service.as_ref().unwrap().vision_kernels, Some(PathBuf::from("/x/vit")));
        let budget = crate::serve_vision::VisionBudget::for_largest_image();
        assert_eq!(on.options.vision_reserve_bytes, budget.total());
        let mut defaults = crate::serve_launch::B200X8.clone();
        defaults.vision = false;
        let off = Configuration::parse(&rank_config(&defaults)).unwrap();
        assert_eq!((off.service.as_ref().unwrap().vision_kernels.clone(), off.options.vision_reserve_bytes), (None, 0));
        let mut older = rank_config(&crate::serve_launch::B200X8);
        for key in ["vision", "vision_kernels"] {
            older["service"].as_object_mut().unwrap().remove(key);
        }
        assert_eq!(Configuration::parse(&older).unwrap().options.vision_reserve_bytes, 0);
        let mut no_group = rank_config(&crate::serve_launch::B200X8);
        no_group["service"].as_object_mut().unwrap().remove("vision_kernels");
        let err = Configuration::parse(&no_group).err().expect("vision on without its group").to_string();
        assert!(err.contains("vision is on without vision_kernels"), "{err}");
        let mut stray = rank_config(&defaults);
        stray["service"]["vision_kernels"] = json!("/x/vit");
        assert!(Configuration::parse(&stray).is_err(), "a group without the switch is refused");
        let mut typo = rank_config(&crate::serve_launch::B200X8);
        typo["service"]["vision"] = json!("true");
        assert!(Configuration::parse(&typo).is_err(), "a non-boolean switch is refused, not read as off");
        let mut relative = rank_config(&crate::serve_launch::B200X8);
        relative["service"]["vision_kernels"] = json!("inferground-kernels/hy4f/vit");
        assert!(Configuration::parse(&relative).is_err());
    }
    /// P6: the ready event says whether the rank serves images; with vision on it carries the
    /// budget the startup bound counted, the load record and the free memory once the tower and
    /// the encode cache are allocated.
    #[test]
    fn the_ready_event_carries_the_vision_load() {
        let mut ready = json!({"event":"ready","rank":3});
        vision_fields(&mut ready, None);
        assert_eq!(ready["vision"], json!(false));
        let budget = crate::serve_vision::VisionBudget::for_largest_image();
        let record = json!({"budget": budget.json(), "load_ms": 12});
        vision_fields(&mut ready, Some((&record, 1_200_000_000)));
        assert_eq!(ready["vision"]["budget"]["total"], json!(budget.total()));
        assert_eq!(ready["vision"]["free_after_vision"], json!(1_200_000_000u64));
        assert_eq!(ready["vision"]["load_ms"], json!(12));
    }
    #[test]
    fn artifact_paths_are_absolute_without_parents_and_may_live_under_srv() {
        // An install under /srv is an ordinary install location.
        for ok in ["/srv/llm/inferground-kernels/hy4f/sdk", "/opt/llm/inferground-kernels/hy4f/rope"] {
            assert_eq!(path(&json!(ok)).unwrap(), PathBuf::from(ok));
        }
        for bad in ["relative/hy4f/sdk", "/srv/llm/../hy4f/sdk", ""] {
            assert!(path(&json!(bad)).is_err(), "{bad}");
        }
    }
    #[test]
    fn explicit_large_extend_rows_fit_the_real_protocol_frame_and_decode_stays_scalar() {
        let action = json!({"kind":"forward","epoch":1,"mode":"extend","chunks":[
            {"request_id":0,"tokens":vec![154879u32;1024],"phase":"extend"}],
            "output_requests":[0],"observe_logits":false});
        assert!(serde_json::to_vec(&action).unwrap().len() < MAX_FRAME as usize);
        assert!(Action::parse(&action, 16).is_ok());
        // The wide build raised the rows of one step to MAX_STEP_ROWS (4,096); one more is refused.
        let mut widest = action.clone();
        widest["chunks"][0]["tokens"] = json!(vec![3u32; crate::serving_batch::MAX_STEP_ROWS]);
        assert!(Action::parse(&widest, 16).is_ok());
        let mut invalid = action.clone();
        invalid["chunks"][0]["tokens"] = json!(vec![3u32; crate::serving_batch::MAX_STEP_ROWS + 1]);
        assert!(Action::parse(&invalid, 16).is_err());
        invalid = action;
        invalid["chunks"][0]["phase"] = json!("decode");
        assert!(Action::parse(&invalid, 16).is_err());
    }
    #[test]
    fn cuda_call_observation_is_an_optional_boolean_forward_field() {
        let base = json!({"kind":"forward","epoch":1,"mode":"decode","chunks":[
            {"request_id":0,"tokens":[3],"phase":"decode"}],
            "output_requests":[0],"observe_logits":false});
        let observed = |frame: &Value| match Action::parse(frame, 16) {
            Ok(Action::Forward { observe_calls, .. }) => Some(observe_calls),
            _ => None,
        };
        assert_eq!(observed(&base), Some(false));
        for value in [true, false] {
            let mut frame = base.clone();
            frame["observe_cuda_calls"] = json!(value);
            assert_eq!(observed(&frame), Some(value));
        }
        let mut not_boolean = base.clone();
        not_boolean["observe_cuda_calls"] = json!(1);
        assert!(Action::parse(&not_boolean, 16).is_err());
        let mut unknown = base.clone();
        unknown["observe_cuda_call"] = json!(true);
        assert!(Action::parse(&unknown, 16).is_err());
        let mut missing = base;
        missing.as_object_mut().unwrap().remove("observe_logits");
        missing["observe_cuda_calls"] = json!(true);
        assert!(Action::parse(&missing, 16).is_err());
        let first = monotonic_ns();
        assert!(first > 0 && monotonic_ns() >= first);
    }
    #[test]
    fn fault_injection_key_exists_only_in_the_test_build() {
        let mut frame = json!({"kind":"forward","epoch":1,"mode":"decode","chunks":[
            {"request_id":0,"tokens":[3],"phase":"decode"}],
            "output_requests":[0],"observe_logits":false});
        assert!(matches!(Action::parse(&frame, 16),
            Ok(Action::Forward { inject_fault: false, .. })));
        frame["inject_fault"] = json!("dsa_status");
        let parsed = Action::parse(&frame, 16);
        if cfg!(feature = "fault-injection") {
            assert!(matches!(parsed, Ok(Action::Forward { inject_fault: true, .. })));
        } else {
            assert!(parsed.is_err());
        }
        frame["inject_fault"] = json!("mla_flags");
        assert!(Action::parse(&frame, 16).is_err());
    }
    #[test]
    fn decode_frames_respect_the_dsa_step_limit() {
        for (active_per_rank, step_limit) in [(8, 8), (16, 16), (24, 24), (32, 32)] {
            let options = Options { rank: 0, resident_tokens: 1048576, chunk_rows: 1024,
                                    score_bytes: 32 << 20, active_per_rank, mtp: false, mtp_drafts: 1,
                                    verify_graph: false, verify_shared_overlap: false, dfly: false,
                                    batch_invariant: false, share_qkv_gate_quant: false, static_sparse_decode: false,
                                    vision_reserve_bytes: 0, step_rows: 8192,
                                    pooled_prefill: false };
            assert_eq!(options.step_requests(), step_limit);
            for count in [step_limit, step_limit + 1] {
                let chunks: Vec<_> = (0..count)
                    .map(|id| json!({"request_id": id, "tokens": [3], "phase": "decode"}))
                    .collect();
                let outputs: Vec<_> = (0..count).collect();
                let frame = json!({"kind": "forward", "epoch": 1, "mode": "decode",
                    "chunks": chunks, "output_requests": outputs, "observe_logits": false});
                assert_eq!(Action::parse(&frame, options.step_requests()).is_ok(), count == step_limit);
            }
        }
    }
    #[test]
    fn exact_ticket_prepare_abort_and_duplicate_execute_are_fenced() {
        let mut p = Protocol::new("a".repeat(32));
        assert!(p.execute(1).is_err());
        p.prepare(1, Action::Stop).unwrap();
        assert!(p.prepare(2, Action::Stop).is_err());
        assert!(p.execute(2).is_err());
        assert!(p.abort(2).is_err());
        p.abort(1).unwrap();
        assert!(
            p.envelope(&json!({"op":"execute","session":"a".repeat(32),"ticket":1}))
                .is_err()
        );
        p.prepare(2, Action::Stop).unwrap();
        p.execute(2).unwrap();
        assert!(p.execute(2).is_err());
        assert!(
            p.envelope(&json!({"op":"abort","session":"b".repeat(32),"ticket":3}))
                .is_err()
        );
    }
    #[test]
    fn malformed_and_oversized_wire_frames_fail_before_request_mutation() {
        let mut incomplete = std::io::Cursor::new(b"{\"op\":\"execute\"}".to_vec());
        assert!(read_frame(&mut incomplete).is_err());
        let mut large = std::io::Cursor::new(vec![b'x'; MAX_FRAME as usize + 2]);
        assert!(read_frame(&mut large).is_err());
        let a = json!({"kind":"forward","epoch":1,"mode":"decode","chunks":[
            {"request_id":0,"tokens":vec![1;65],"phase":"decode"}],
            "output_requests":[0],"observe_logits":false});
        assert!(Action::parse(&a, 16).is_err());
        assert!(Action::parse(&json!({"kind":"stop","extra":true}), 16).is_err());
    }
    #[test]
    fn worker_allocator_sets_mmap_threshold_when_unset() {
        #[cfg(target_env = "gnu")]
        {
            assert_eq!(
                configure_worker_allocator_with(None, apply_glibc_mmap_threshold),
                AllocatorTuning::Applied
            );
            assert_eq!(
                configure_worker_allocator_with(
                    Some(std::ffi::OsStr::new("")),
                    apply_glibc_mmap_threshold,
                ),
                AllocatorTuning::Applied
            );
            assert_eq!(
                configure_worker_allocator_with(None, |_| false),
                AllocatorTuning::Failed
            );
        }
        #[cfg(not(target_env = "gnu"))]
        {
            assert_eq!(
                configure_worker_allocator_with(None, |_| true),
                AllocatorTuning::Unsupported
            );
        }
    }
    #[test]
    fn worker_allocator_respects_user_mmap_threshold_env() {
        let mut called = false;
        let outcome = configure_worker_allocator_with(
            Some(std::ffi::OsStr::new("262144")),
            |_| {
                called = true;
                true
            },
        );
        assert_eq!(outcome, AllocatorTuning::UserOverride);
        assert!(!called, "mallopt must not be called when MALLOC_MMAP_THRESHOLD_ is set");

        // Also exercise the live environment lookup path.
        let prev = std::env::var_os("MALLOC_MMAP_THRESHOLD_");
        unsafe {
            std::env::set_var("MALLOC_MMAP_THRESHOLD_", "262144");
        }
        let live_override = configure_worker_allocator();
        unsafe {
            match prev {
                Some(ref val) => std::env::set_var("MALLOC_MMAP_THRESHOLD_", val),
                None => std::env::remove_var("MALLOC_MMAP_THRESHOLD_"),
            }
        }
        assert_eq!(live_override, AllocatorTuning::UserOverride);
    }
}
