//! Persistent native rank actor over the existing capacity owners.
use super::capacity::{Artifacts, Bundle, Bundles, Chunk, Options, Requests, Runtime};
use crate::config::Glm53Config;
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
    startup_mark_rank(glm53_kernels::host::current_device_index(), phase);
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
            glm53_kernels::host::current_device_index(),
            get(&CHECKPOINT_READ_NS),
            get(&CHECKPOINT_READ_BYTES),
            get(&EXPERT_COPY_NS),
            get(&EXPERT_PACK_NS)
        );
    }
}
/// Per-operation CUDA API counters of one forward, only the operations that were called.
fn cuda_calls(snapshot: &glm53_kernels::host::observation::Snapshot) -> Value {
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
/// directory, a size and the host tier.
fn cache_tiers(s: &serde_json::Map<String, Value>, prefix_cache: bool) -> Result<(u64, Option<(PathBuf, u64)>)> {
    let host_cache_bytes = match s.get("host_cache_bytes") {
        Some(value) => number(value)?,
        None => 0,
    };
    let disk_cache = match (s.get("disk_cache_dir"), s.get("disk_cache_bytes")) {
        (None, None) => None,
        (Some(dir), Some(bytes)) => {
            let dir = path(dir)?;
            if !dir.is_absolute() || host_cache_bytes == 0 || !prefix_cache {
                return Err(error("the disk tier needs an absolute directory and the host tier"));
            }
            Some((dir, number(bytes)?))
        }
        _ => return Err(error("the disk tier needs both its directory and its size")),
    };
    if host_cache_bytes > 0 && !prefix_cache {
        return Err(error("the host tier needs the prefix cache"));
    }
    Ok((host_cache_bytes, disk_cache))
}

/// The host tier's write policy, and whether steps run on while write-back copies do:
/// write-through unless the key names write-back, which needs the tier.
fn host_write_policy(s: &serde_json::Map<String, Value>, host_cache_bytes: u64) -> Result<(inferground_cache::hicache::WritePolicy, bool)> {
    use inferground_cache::hicache::WritePolicy;
    match s.get("host_cache_write_policy").map(text).transpose()? {
        None | Some("write_through") => Ok((WritePolicy::WriteThrough, false)),
        Some(v @ ("write_back" | "write_back_async")) if host_cache_bytes > 0 => Ok((WritePolicy::WriteBack, v == "write_back_async")),
        Some("write_back" | "write_back_async") => Err(error("host_cache_write_policy write_back needs the host tier")),
        Some(_) => Err(error("unknown host_cache_write_policy")),
    }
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

/// The `service` block of a rank's configuration; every rule between its keys.
fn service_config(s: &Value) -> Result<service::ServiceConfig> {
    let optional: &[&str] =
        if cfg!(feature = "fault-injection") {
            &[
                "fault",
                "hold",
                "policy",
                "decode_after",
                "prefill_decode_interval",
                "prefill_interval_fill",
                "prefill_interval_long_prompt",
                "prefill_interval_min_decode",
                "prefill_delay",
                "mixed_steps",
                "aligned_prefill",
                "lookup_drafts",
                "adaptive_drafts",
                "shortest_prefill_first",
                "shortest_prefill_aging_factor",
                "shortest_prefill_aging_grace_tokens",
                "prefix_cache",
                "host_cache_bytes",
                "host_cache_write_policy",
                "disk_cache_dir",
                "disk_cache_bytes",
                "host_cache_origin",
            ]
        } else {
            &[
                "hold",
                "policy",
                "decode_after",
                "prefill_decode_interval",
                "prefill_interval_fill",
                "prefill_interval_long_prompt",
                "prefill_interval_min_decode",
                "prefill_delay",
                "mixed_steps",
                "aligned_prefill",
                "lookup_drafts",
                "adaptive_drafts",
                "shortest_prefill_first",
                "shortest_prefill_aging_factor",
                "shortest_prefill_aging_grace_tokens",
                "prefix_cache",
                "host_cache_bytes",
                "host_cache_write_policy",
                "disk_cache_dir",
                "disk_cache_bytes",
                "host_cache_origin",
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
    let prefill_decode_interval = match s.get("prefill_decode_interval") {
        Some(value) => Some(u32::try_from(number(value)?).map_err(error)?),
        None => None,
    };
    let prefill_interval_fill = match s.get("prefill_interval_fill") {
        Some(value) => Some(u32::try_from(number(value)?).map_err(error)?),
        None => None,
    };
    let prefill_interval_long_prompt = match s.get("prefill_interval_long_prompt") {
        Some(value) => Some(usize::try_from(number(value)?).map_err(error)?),
        None => None,
    };
    let prefill_interval_min_decode = match s.get("prefill_interval_min_decode") {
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
    let aligned_prefill = match s.get("aligned_prefill") {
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
    // Measurement switch for harness-staged runs, whose rank configurations
    // carry no prefix_cache key: GLM53_DEBUG_PREFIX_CACHE=1 turns it on.
    let prefix_cache = match s.get("prefix_cache") {
        Some(value) => flag(value)?,
        None => std::env::var("GLM53_DEBUG_PREFIX_CACHE").as_deref() == Ok("1"),
    };
    let shortest_prefill_first = match s.get("shortest_prefill_first") {
        Some(value) => flag(value)?,
        None => false,
    };
    if shortest_prefill_first && !prefix_cache {
        return Err(error("shortest_prefill_first needs the prefix cache"));
    }
    let shortest_prefill_aging = match s.get("shortest_prefill_aging_factor") {
        Some(value) => {
            let factor = value.as_f64().ok_or_else(|| error("shortest_prefill_aging_factor must be a number"))?;
            crate::serve_scheduler::AgingFactor::new(factor).map_err(error)?
        }
        None => None,
    };
    if shortest_prefill_aging.is_some() && !shortest_prefill_first {
        return Err(error("shortest_prefill_aging_factor needs shortest_prefill_first"));
    }
    let shortest_prefill_aging_grace = match s.get("shortest_prefill_aging_grace_tokens") {
        Some(value) => value
            .as_u64()
            .ok_or_else(|| error("shortest_prefill_aging_grace_tokens must be a whole number of at least 0"))?,
        None => 0,
    };
    if shortest_prefill_aging_grace > 0 && shortest_prefill_aging.is_none() {
        return Err(error("shortest_prefill_aging_grace_tokens needs shortest_prefill_aging_factor"));
    }
    let (host_cache_bytes, disk_cache) = cache_tiers(s, prefix_cache)?;
    let (host_cache_write_policy, host_write_back_async) = host_write_policy(s, host_cache_bytes)?;
    let host_cache_origin = match s.get("host_cache_origin") {
        None => ("user".to_string(), None, None),
        Some(o) => {
            let o = object_with_optional(o, &["source"], &["available", "reserve"])?;
            let n = |k: &str| o.get(k).filter(|v| !v.is_null()).map(number).transpose();
            let source = o["source"].as_str().ok_or_else(|| error("host_cache_origin source"))?;
            (source.to_string(), n("available")?, n("reserve")?)
        }
    };
    Ok(service::ServiceConfig {
        sync: path(&s["sync"])?,
        sync_timeout_ms: timeout,
        fault,
        hold,
        policy,
        decode_after,
        prefill_decode_interval,
        prefill_interval_fill,
        prefill_interval_long_prompt,
        prefill_interval_min_decode,
        prefill_delay,
        mixed_steps,
        aligned_prefill,
        lookup_drafts,
        adaptive_drafts,
        shortest_prefill_first,
        shortest_prefill_aging,
        shortest_prefill_aging_grace,
        prefix_cache,
        host_cache_bytes,
        host_cache_write_policy,
        host_write_back_async,
        disk_cache,
        host_cache_origin,
    })
}
/// The sizes and drafts of a rank's configuration, checked.
fn rank_options(m: &Map<String, Value>, rank: u8) -> Result<Options> {
    let options = Options {
        rank,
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
    };
    options.validate()?;
    Ok(options)
}
/// What a rank checks of its settings before it touches a GPU, run by the launcher: the
/// `service` block, the sizes and drafts, and the scheduler they build. `settings` is
/// `serve_launch::rank_settings`, the part of the rank's configuration they decide.
pub(crate) fn check_settings(settings: &Map<String, Value>) -> Result<()> {
    let service = service_config(settings.get("service").ok_or_else(|| error("a service block is required"))?)?;
    service::scheduler_of(&rank_options(settings, 0)?, &service).map(|_| ())
}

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
            &["service", "mtp", "mtp_drafts", "verify_graph", "verify_shared_overlap", "cookie"],
        )?;
        let service = m.get("service").map(service_config).transpose()?;
        if number(&m["version"])? != 1 {
            return Err(error("unsupported protocol version"));
        }
        let session = text(&m["session"])?.to_owned();
        hex(&session, 16)?;
        let source_commit = text(&m["source_commit"])?.to_owned();
        hex(&source_commit, 20)?;
        let options = rank_options(m, u8::try_from(number(&m["rank"])?).map_err(error)?)?;
        // The NCCL id comes from the config, or from the Rust front end that holds its
        // bootstrap root (`GLM53_NCCL_COOKIE`); exactly one of the two.
        let from_front = std::env::var("GLM53_NCCL_COOKIE").ok();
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
            &["dense", "norm", "head", "router", "moe", "prefill"],
        )?;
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
        if crate::mtp_head::sha256_hex(&bytes)
            != "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"
        {
            return Err(error("checkpoint configuration SHA changed"));
        }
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
                    || m["normal_grouped_capacity"].as_u64() != Some(69632)
                {
                    return Err(error(
                        "explicit ordinary-transport workspace manifest is required",
                    ));
                }
            }
        }
        BatchLimits::from_config(
            &Glm53Config::from_json(&bytes)?,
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
/// Debug-only nsys window (probe stages): `GLM53_DEBUG_PROFILE_EPOCHS=FIRST:LAST` starts the
/// CUDA profiler before epoch FIRST and stops it after epoch LAST, so `nsys profile
/// --capture-range=cudaProfilerApi` traces the same steps on every traced rank.
fn profile_epochs() -> Result<Option<(u64, u64)>> {
    let Ok(text) = std::env::var("GLM53_DEBUG_PROFILE_EPOCHS") else {
        return Ok(None);
    };
    let parsed = text
        .split_once(':')
        .and_then(|(a, b)| Some((a.parse::<u64>().ok()?, b.parse::<u64>().ok()?)));
    match parsed {
        Some((first, last)) if 1 <= first && first <= last => Ok(Some((first, last))),
        _ => Err(error("GLM53_DEBUG_PROFILE_EPOCHS must be FIRST:LAST with 1 <= FIRST <= LAST")),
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
    lock_compilers()?;
    startup_mark_rank(i32::from(config.options.rank), "compilers_locked");
    glm53_kernels::host::set_device(i32::from(config.options.rank)).map_err(error)?;
    startup_mark("worker_start");
    let limits = config.limits()?;
    let mut requests = Requests::new(config.options.rank, config.options.resident_tokens, limits)?;
    let mut runtime = unsafe {
        Runtime::open(
            &config.checkpoint,
            &config.artifacts,
            config.options,
            &config.cookie,
        )?
    };
    startup_mark("runtime_open_done");
    let (free, bound) = runtime.memory_admission();
    let (retired, gain) = runtime.cold_retirement();
    let (raw, compact, compared, raw_gain) = runtime.compact_retirement();
    // Device memory left after every owner opened (the MTP admission margin).
    let free_after_open = glm53_kernels::host::device_memory_info().map_err(error)?.0;
    // The host tier is pinned before this rank reports ready, as SGLang allocates and
    // registers its HiCache host pool inside scheduler start-up, before its ready message:
    // the front's warm-up request never waits on a pin in progress. The front's ready wait
    // covers the pin (`serve_launch::ready_timeout`).
    let tier = match &config.service {
        Some(service) => service::startup_host_tier(service, &runtime, config.options.rank)?,
        None => None,
    };
    if tier.is_some() {
        startup_mark("host_tier_pinned");
        // Before the first step, so that a captured step holds the same copies as an eager one.
        glm53_kernels::host::use_small_copy_kernel();
    }
    let stdout = std::io::stdout();
    let mut writer = stdout.lock();
    emit(
        &mut writer,
        &json!({"event":"ready","rank":config.options.rank,"session":config.session,"source_commit":config.source_commit,
        "model_context":limits.model_context(),"resident_tokens":config.options.resident_tokens,
        "free_before_cache":free,"cache_upper_bound":bound,
        "cold_streamed_retired_bytes":retired,"cold_streamed_free_gain":gain,
        "cold_raw_retired_bytes":raw,"compact_weight_bytes":compact,
        "compact_compared_bytes":compared,"cold_raw_free_gain":raw_gain,
        "free_after_open":free_after_open,"mtp":config.options.mtp,"full_model_qualified":false,
        "reservation_extra":service::reservation_extra(&config.options)}),
    )?;
    if let Some(service) = &config.service {
        return service::serve(&config, service, requests, runtime, tier, &mut writer);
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
                                glm53_kernels::host::observation::Observation::begin()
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
        || std::env::var("GLM53_CAPACITY_RANK").ok().as_deref()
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
    if std::fs::metadata(file).map_err(error)?.len() > 1 << 20 {
        return Err(error("configuration exceeds one MiB"));
    }
    let config = Configuration::parse(
        &serde_json::from_slice(&std::fs::read(file).map_err(error)?).map_err(error)?,
    )?;
    startup_mark_rank(i32::from(config.options.rank), "process_main");
    if config.service.is_none()
        || std::env::var("GLM53_CAPACITY_RANK").ok().as_deref() != Some(&config.options.rank.to_string())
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
        // relative directory, or with half of its keys; a size that is not a number.
        for (bad, prefix_cache) in [
            (json!({"host_cache_bytes": 1024}), false),
            (disk.clone(), false),
            (json!({"disk_cache_dir": "/kv", "disk_cache_bytes": 4096}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_dir": "kv", "disk_cache_bytes": 4096}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_dir": "/kv"}), true),
            (json!({"host_cache_bytes": 1024, "disk_cache_bytes": 4096}), true),
            (json!({"host_cache_bytes": "1G"}), true),
        ] {
            assert!(cache_tiers(&keys(bad.clone()), prefix_cache).is_err(), "{bad} prefix_cache={prefix_cache}");
        }
        // The write policy: write-through without the key; write-back needs the host tier.
        use inferground_cache::hicache::WritePolicy;
        let back = keys(json!({"host_cache_write_policy": "write_back"}));
        assert_eq!(host_write_policy(&keys(json!({})), 0).unwrap(), (WritePolicy::WriteThrough, false));
        assert_eq!(host_write_policy(&keys(json!({"host_cache_write_policy": "write_through"})), 1024).unwrap(), (WritePolicy::WriteThrough, false));
        assert_eq!(host_write_policy(&back, 1024).unwrap(), (WritePolicy::WriteBack, false));
        assert!(host_write_policy(&back, 0).is_err());
        let back_async = keys(json!({"host_cache_write_policy": "write_back_async"}));
        assert_eq!(host_write_policy(&back_async, 1024).unwrap(), (WritePolicy::WriteBack, true));
        assert!(host_write_policy(&back_async, 0).is_err());
        for bad in [json!("write_through_selective"), json!(true)] {
            assert!(host_write_policy(&keys(json!({"host_cache_write_policy": bad})), 1024).is_err());
        }
    }
    #[test]
    fn artifact_paths_are_absolute_without_parents_and_may_live_under_srv() {
        // An install under /srv is an ordinary install location.
        for ok in ["/srv/llm/inferground-kernels/glm53/sdk", "/opt/llm/inferground-kernels/glm53/rope"] {
            assert_eq!(path(&json!(ok)).unwrap(), PathBuf::from(ok));
        }
        for bad in ["relative/glm53/sdk", "/srv/llm/../glm53/sdk", ""] {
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
                                    verify_graph: false, verify_shared_overlap: false };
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
}
