//! Front end of the Rust capacity service: HTTP/SSE, request routing, and the
//! eight service-mode rank workers it launches.
//!
//! Behaviour follows `scripts/glm53f/capacity-service.py` (routes, status codes, SSE bytes
//! via `serve_wire`), with each request served by its own connection thread so a slow
//! client delays only itself. Measurement admission (manifest checks, NCCL unique id, rank
//! configuration files) stays in the harness, which hands over a launch spec.
pub use crate::serve_scheduler::{SamplingExtras, TokenLogprob};
use crate::serve_wire::{error_event, parse_generate, parse_rid, Channel, Sample, MODEL_CONTEXT};

/// Most alternatives per token (OpenAI `top_logprobs`).
pub const MAX_TOP_LOGPROBS: u8 = 20;

/// Starts the error of a request its rank refused: the request's fault, not the service's
/// (`inferground_backend::REFUSED_PREFIX`).
pub const REFUSED_PREFIX: &str = "invalid request: ";

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const RANKS: usize = 8;
const QUEUE_FULL: &str = "Admission queue is full";
const NOT_RESIDENT: &str = "NOT_RESIDENT: request reservation exceeds the physical rank pool";
const MAX_HEADER: usize = 64 << 10;
const MAX_BODY: usize = 16 << 20;

/// What the harness hands over (JSON file).
#[derive(Clone, Debug)]
pub struct Spec {
    pub workers: Vec<WorkerSpec>,
    pub sync: PathBuf,
    pub control: PathBuf,
    pub port: u16,
    pub active_per_rank: usize,
    pub resident_tokens: u64,
    pub queue_capacity: usize,
    pub request_timeout: Duration,
    pub ready_timeout: Duration,
    /// Same-plan gate: forward no submission to a rank until this many
    /// requests are registered, then all of them in registration order. 0 = off.
    pub hold_submissions: usize,
    /// The NCCL library whose `ncclGetUniqueId` this process calls before launching the
    /// workers: the front end then holds the bootstrap root for the whole run and
    /// hands the id to every worker in `GLM53F_NCCL_COOKIE`. Absent: the workers' configs
    /// carry the id.
    pub nccl_library: Option<PathBuf>,
    /// The model's EOS ids (`generation_config.json`), merged into the stop ids of every
    /// request without `ignore_eos`. Absent: such requests are refused.
    pub eos_token_ids: Option<Vec<u32>>,
}
#[derive(Clone, Debug)]
pub struct WorkerSpec {
    pub command: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
}

impl Spec {
    pub fn parse(v: &Value) -> Result<Self, String> {
        let text = |v: &Value, what: &str| v.as_str().map(str::to_owned).ok_or(format!("spec {what} must be text"));
        let number = |v: &Value, what: &str| v.as_u64().ok_or(format!("spec {what} must be an unsigned integer"));
        let workers = v["workers"].as_array().ok_or("spec workers must be a list")?;
        if workers.len() != RANKS {
            return Err("spec needs eight workers".into());
        }
        let workers = workers
            .iter()
            .map(|w| {
                let command = w["command"]
                    .as_array()
                    .filter(|c| !c.is_empty())
                    .ok_or("worker command must be a nonempty list")?
                    .iter()
                    .map(|c| text(c, "command item"))
                    .collect::<Result<Vec<_>, _>>()?;
                let env = w["env"]
                    .as_object()
                    .ok_or("worker env must be an object")?
                    .iter()
                    .map(|(k, v)| text(v, "env value").map(|v| (k.clone(), v)))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(WorkerSpec { command, env, cwd: PathBuf::from(text(&w["cwd"], "cwd")?) })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let active_per_rank = number(&v["active_per_rank"], "active_per_rank")? as usize;
        let resident_tokens = number(&v["resident_tokens"], "resident_tokens")?;
        if !(1..=32).contains(&active_per_rank)
            || resident_tokens == 0
            || resident_tokens > u64::from(crate::serve_launch::MAX_RESIDENT_TOKENS)
        {
            return Err("spec budgets refused".into());
        }
        Ok(Spec {
            workers,
            sync: PathBuf::from(text(&v["sync"], "sync")?),
            control: PathBuf::from(text(&v["control"], "control")?),
            port: u16::try_from(number(&v["port"], "port")?).map_err(|e| e.to_string())?,
            active_per_rank,
            resident_tokens,
            queue_capacity: number(&v["queue_capacity"], "queue_capacity")? as usize,
            request_timeout: Duration::from_secs(number(&v["request_timeout_s"], "request_timeout_s")?),
            ready_timeout: Duration::from_secs(number(&v["ready_timeout_s"], "ready_timeout_s")?),
            hold_submissions: match v.get("hold_submissions") {
                None => 0,
                Some(h) => number(h, "hold_submissions")? as usize,
            },
            nccl_library: match v.get("nccl_library") {
                None => None,
                Some(l) => Some(PathBuf::from(text(l, "nccl_library")?)),
            },
            eos_token_ids: match v.get("eos_token_ids") {
                None => None,
                Some(ids) => Some(
                    ids.as_array()
                        .ok_or("spec eos_token_ids must be a list")?
                        .iter()
                        .map(|t| {
                            t.as_u64()
                                .filter(|&t| t < u64::from(crate::serve_wire::VOCAB))
                                .map(|t| t as u32)
                                .ok_or("spec eos token outside the vocabulary".to_string())
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            },
        })
    }
}

/// A fresh NCCL unique id (128 bytes, lowercase hex) from `ncclGetUniqueId` of `library`.
/// The call starts NCCL's bootstrap root in this process, which must outlive the
/// workers' communicator setup; the library is never unloaded.
fn nccl_unique_id(library: &std::path::Path) -> Result<String, String> {
    use std::ffi::{CString, c_char, c_int, c_void};
    unsafe extern "C" {
        fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;
    let path = CString::new(library.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
    if handle.is_null() {
        return Err(format!("cannot open NCCL library {}", library.display()));
    }
    let symbol = unsafe { dlsym(handle, c"ncclGetUniqueId".as_ptr()) };
    if symbol.is_null() {
        return Err("NCCL library has no ncclGetUniqueId".into());
    }
    let get: unsafe extern "C" fn(*mut [u8; 128]) -> c_int = unsafe { std::mem::transmute(symbol) };
    let mut id = [0u8; 128];
    let status = unsafe { get(&mut id) };
    if status != 0 {
        return Err(format!("ncclGetUniqueId returned {status}"));
    }
    Ok(id.iter().map(|b| format!("{b:02x}")).collect())
}

/// A launched front end, every worker's `ready` event, and the worker process ids.
pub type Launched = (Arc<Front>, Vec<Value>, Vec<u32>);

/// Bytes queued for one client connection; `true` ends the response.
type Outgoing = (Vec<u8>, bool);

/// How a request ended (`Finish`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Finish {
    /// `max_new_tokens` produced.
    Length,
    /// A stop token (not output) ended it.
    Stop(u32),
    /// Cancelled; reported once the rank retired it.
    Abort,
    /// Group failure, or this request alone failed (its grammar, or a step its rank could
    /// not serve for it).
    Error(String),
}

/// Where a request's output goes, outside the HTTP wire of this front end (`EventSink`).
/// Calls come from the rank reader threads; they must not block.
pub trait EventSink: Send {
    /// Tokens of one step for this request, in order.
    fn tokens(&mut self, ids: &[u32], logprobs: Option<&[TokenLogprob]>);
    /// The last call for this request: `completion` tokens were output.
    fn end(&mut self, finish: Finish, prompt_tokens: u32, completion_tokens: u32);
    /// The stop token that ends the request (not output), with its logprob entry when the
    /// request asked for logprobs; called just before `end`.
    fn stop_token(&mut self, _token: u32, _logprob: Option<&TokenLogprob>) {}
    /// The request was admitted with `tokens` prompt tokens served from the prefix cache
    /// (only called when nonzero, before its first tokens).
    fn cached(&mut self, _tokens: u32) {}
}

enum Output {
    /// The SGLang-compatible `/generate` stream of this front end.
    Wire { channel: Channel, sink: Sender<Outgoing> },
    Events(Box<dyn EventSink>),
}

struct Entry {
    rid: String,
    rank: u8,
    reservation: u64,
    admitted: bool,
    finished: bool,
    /// Events output: cancelled, `End{Abort}` follows at retirement.
    cancelled: bool,
    prompt_tokens: u32,
    produced: u32,
    output: Output,
    /// Constrained decoding: the request's matcher is in [`Front::constraints`]; the tokens
    /// of the current step not yet accepted by it.
    constrained: bool,
    step_tokens: Vec<u32>,
    /// Constrained requests: the stop ids the worker sets to -inf while fewer than
    /// `min_new_tokens` tokens are out (empty when it masks none).
    stop_mask: StopMask,
}

/// The worker's `min_new_tokens` stop mask of one request: output rows at positions below
/// `min_new` get `stops` at -inf (`StepExtras::masked`).
#[derive(Clone, Debug, Default, PartialEq)]
struct StopMask {
    min_new: u32,
    stops: Vec<u32>,
}

impl StopMask {
    /// Whether the mask row `row` (`MASK_WORDS` words) for output position `position` leaves
    /// a token the worker can sample: an allowed bit that is not a masked stop id.
    fn admits(&self, row: &[u32], position: u32) -> bool {
        if position >= self.min_new || self.stops.is_empty() {
            return row.iter().any(|&w| w != 0);
        }
        row.iter().enumerate().any(|(i, &w)| {
            let mut w = w;
            for &t in &self.stops {
                if t as usize / 32 == i {
                    w &= !(1u32 << (t % 32));
                }
            }
            w != 0
        })
    }
}

/// Make a constrained request's `1 + draft.len()` mask rows (positions from `produced`)
/// safe to sample: the device must never draw from a row without any admissible token (a
/// mask without allowed tokens, or one that allows only stop ids the `min_new_tokens` mask
/// removes), since such a row fails the whole step on every rank. A dead row after draft
/// `j - 1` is reached only by accepting that draft, so the draft is removed from row
/// `j - 1` (the device rejects it there and draws from that row) and the rows from `j`
/// on, now unused, allow everything. False when the first row itself admits no token: the
/// request cannot continue and ends with an error.
fn settle_dead_rows(rows: &mut [u32], draft: &[u32], produced: u32, mask: &StopMask) -> bool {
    debug_assert_eq!(rows.len(), (1 + draft.len()) * MASK_WORDS);
    loop {
        let dead = (0..=draft.len())
            .find(|&j| !mask.admits(&rows[j * MASK_WORDS..(j + 1) * MASK_WORDS], produced + j as u32));
        match dead {
            None => return true,
            Some(0) => return false,
            Some(j) => {
                rows[j * MASK_WORDS..].fill(u32::MAX);
                let t = draft[j - 1] as usize;
                rows[(j - 1) * MASK_WORDS + t / 32] &= !(1u32 << (t % 32));
            }
        }
    }
}

/// The front end's constrained-decoding matchers, owned by the backend
/// (one resident mask-worker pool per front-end process, matcher affinity kept by it).
pub trait Constraints: Send {
    /// Take the matcher of a new request (the backend's own matcher type).
    fn admit(&mut self, key: u64, matcher: Box<dyn std::any::Any + Send>) -> Result<(), String>;
    /// For each row: accept `accept`, then write the masks of the positions after it and
    /// after each draft into `1 + draft.len()` consecutive bitmap rows of [`MASK_WORDS`]
    /// words (rows in `rows` order). Rows past the first illegal draft are unused (the
    /// rejection makes them so). False where the matcher rejected `accept`.
    fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String>;
    fn release(&mut self, key: u64);
}

/// One constrained request of a [`Constraints::step`].
pub struct ConstraintRow<'a> {
    pub key: u64,
    pub accept: &'a [u32],
    pub draft: &'a [u32],
}

/// Words of one grammar bitmask row.
pub const MASK_WORDS: usize = 154_880usize.div_ceil(32);

pub(crate) fn mask_text(words: &[u32]) -> String {
    use base64::Engine;
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// A request for [`Front::submit`]: already tokenized, stop ids merged (`GenRequest`).
#[derive(Clone, Debug, Default)]
pub struct Submission {
    pub rid: Option<String>,
    pub input_ids: Vec<u32>,
    pub max_new_tokens: u32,
    pub min_new_tokens: u32,
    pub stop_token_ids: Vec<u32>,
    pub routed_rank: Option<u8>,
    /// Device sampling; `None`: greedy (the measured argmax path).
    pub sampling: Option<Sample>,
    /// Penalties, logit bias and logprobs (device path; a greedy request with them, or with
    /// a `min_new_tokens` stop mask, is sampled with top-k 1).
    pub extras: Option<SamplingExtras>,
    /// Prefix-cache namespace (vLLM `cache_salt`): the request only shares cached pages with
    /// requests of the same salt. `None` or empty: the default namespace.
    pub cache_salt: Option<String>,
    /// Multimodal RGB images attached to the prompt (empty for text-only requests).
    pub images: Vec<crate::serve_vision::ImagePayload>,
}

/// The worker frame's `extras` object: the fields that differ from their neutral value.
fn extras_frame(x: &SamplingExtras) -> Value {
    let mut frame = json!({});
    if x.frequency_penalty != 0.0 {
        frame["frequency_penalty"] = json!(x.frequency_penalty);
    }
    if x.presence_penalty != 0.0 {
        frame["presence_penalty"] = json!(x.presence_penalty);
    }
    if x.repetition_penalty != 1.0 {
        frame["repetition_penalty"] = json!(x.repetition_penalty);
    }
    if !x.logit_bias.is_empty() {
        frame["logit_bias"] = json!(x.logit_bias.iter().map(|&(t, b)| json!([t, b])).collect::<Vec<_>>());
    }
    if let Some(k) = x.logprobs {
        frame["logprobs"] = json!(k);
    }
    frame
}

/// Whether the extras are within SGLang's ranges and the vocabulary.
fn extras_valid(x: &SamplingExtras) -> bool {
    (-2.0..=2.0).contains(&x.frequency_penalty)
        && (-2.0..=2.0).contains(&x.presence_penalty)
        && x.repetition_penalty > 0.0
        && x.repetition_penalty <= 2.0
        && x.logit_bias.iter().all(|&(t, b)| t < 154_880 && b.is_finite())
        && x.logprobs.is_none_or(|k| k <= MAX_TOP_LOGPROBS)
}

/// An upper bound on the bytes of the request's submit frame, known without building it.
pub(crate) fn frame_bound(r: &Submission) -> u64 {
    let base64 = |bytes: usize| bytes.div_ceil(3) * 4;
    // The field names, the scalars (a number is at most 24 characters) and a first grammar mask.
    let fixed = 1024 + base64(MASK_WORDS * 4);
    // A token id and its comma; a `[token,bias],` pair.
    const TOKEN: usize = 7;
    const BIAS: usize = 40;
    // An image's fields besides its bytes.
    const IMAGE: usize = 512;
    let image: usize = r.images.iter().map(|i| IMAGE + 6 * i.hash.len() + base64(i.rgb.len())).sum();
    let tokens = TOKEN * (r.input_ids.len() + r.stop_token_ids.len());
    let bias = BIAS * r.extras.as_ref().map_or(0, |x| x.logit_bias.len());
    // JSON writes a control character as six bytes.
    let salt = 6 * r.cache_salt.as_ref().map_or(0, String::len);
    (fixed + tokens + bias + salt + image) as u64
}

/// Why a worker would not take the request's submit frame, beside what [`Front::submit`] checks
/// itself. A worker ends at a frame it cannot read, and the service with it, so such a request
/// is refused here, before anything of it is registered or sent.
fn worker_refusal(r: &Submission) -> Option<String> {
    let outside = |ids: &[u32]| ids.iter().any(|&t| t >= crate::serve_wire::VOCAB);
    if outside(&r.input_ids) {
        return Some("a prompt token is outside the vocabulary".into());
    }
    if outside(&r.stop_token_ids) {
        return Some("a stop token is outside the vocabulary".into());
    }
    let salt = crate::serve_wire::MAX_CACHE_SALT_BYTES;
    if r.cache_salt.as_ref().is_some_and(|s| s.len() > salt) {
        return Some(format!("cache_salt longer than {salt} bytes"));
    }
    (frame_bound(r) > crate::serve_vision::MAX_FRAME_BYTES).then(|| "the request is too large".into())
}

/// The worker frame's `sampling` object; a request without a seed gets one drawn here,
/// so its rank sees a fixed (seed, position) stream.
fn sampling_frame(sample: &Sample, key: u64) -> Value {
    use std::hash::{BuildHasher, Hasher};
    let seed = sample.seed.unwrap_or_else(|| {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u64(key);
        h.finish()
    });
    json!({"temperature":sample.temperature,"top_p":sample.top_p,"top_k":sample.top_k,"min_p":sample.min_p,"seed":seed})
}

/// A step item's logprob tail `[logprob, [[id, logprob], ..]]`.
fn parse_logprob(v: &Value) -> Result<TokenLogprob, String> {
    let bad = || "bad logprob".to_string();
    let [lp, top] = v.as_array().map(Vec::as_slice).ok_or_else(bad)? else { return Err(bad()) };
    let top = top
        .as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|pair| match pair.as_array().map(Vec::as_slice) {
            Some([t, x]) => Ok((t.as_u64().filter(|&t| t < 154_880).ok_or_else(bad)? as u32, x.as_f64().ok_or_else(bad)? as f32)),
            _ => Err(bad()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TokenLogprob { logprob: lp.as_f64().ok_or_else(bad)? as f32, top })
}

/// Why a submission was refused (`Reject`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Retry later (queue full, stopping, failed group): 503 / 429.
    Busy(String),
    /// Malformed or conflicting request: 400.
    Invalid(String),
    /// Prompt plus output exceed what one rank holds; `max` is the longest prompt that fits
    /// with this request's output (and the positions MTP drafts reserve past it).
    TooLong { max: u64 },
}

/// One rank's prefix-cache lookups since start, as vLLM counts them: each admitted request once,
/// with its whole prompt, and hits on the device only (what the host tier supplies is not one).
/// Both stay 0 with the prefix cache off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixLookups {
    pub queried_tokens: u64,
    pub hit_tokens: u64,
}

/// Per-rank load for routing (`LoadSnapshot`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Load {
    /// Requests not yet retired, and their reserved tokens.
    pub requests: [usize; RANKS],
    pub reserved: [u64; RANKS],
    /// Per rank: of `requests`, those its worker has admitted; the rest wait in the rank's queue.
    pub running: [usize; RANKS],
    /// Per rank: its KV pages in use as of its last step (the step event's `kv_used`; cached
    /// pages nobody reads are not in use), 0 without an admitted request.
    pub kv_used: [u64; RANKS],
    pub lookups: [PrefixLookups; RANKS],
    /// Submitted but not yet admitted, over all ranks.
    pub pending: usize,
    /// Per rank: the prompt tokens it still had to prefill after its last step (its step event's
    /// `backlog`; 0 before its first step), and how many step events have set it.
    pub prefill_backlog: [u64; RANKS],
    pub backlog_epoch: [u64; RANKS],
}

/// How [`Front::flush_cache`] begins a refusal while requests are in flight: the serving
/// seam's `FLUSH_BUSY_PREFIX` (glm53f-serve checks that the two agree), on which the front end
/// retries until its timeout.
pub const BUSY_PREFIX: &str = "busy";

/// The tiers a `/flush_cache` empties: the GPU prefix cache, the host tier, or both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushTier {
    Device,
    Host,
    All,
}

impl FlushTier {
    pub fn as_str(self) -> &'static str {
        match self {
            FlushTier::Device => "device",
            FlushTier::Host => "host",
            FlushTier::All => "all",
        }
    }
}

/// One rank's cache tiers (the ones it runs with) and their counters (cumulative), from its
/// `tiers` events.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierCounters {
    /// The rank runs with a host tier.
    pub host: bool,
    /// The rank runs with a disk tier.
    pub disk: bool,
    /// Prompt tokens hit on the host tier and loaded back.
    pub host_hit_tokens: u64,
    /// Tokens backed up to the host tier.
    pub host_backup_tokens: u64,
    /// Tokens prefetched from the disk tier into the host tier.
    pub disk_prefetched_tokens: u64,
    /// Tokens a disk lookup found that the prefetch did not load.
    pub disk_prefetch_unfulfilled_tokens: u64,
    /// Pages written to the disk tier.
    pub disk_backup_pages: u64,
    /// Admissions that found every load-back slot busy (a host hit there was a device miss).
    pub host_load_slot_full: u64,
    /// KDA snapshots evicted although an active request's next turn continues from them.
    pub snapshots_evicted_active: u64,
    /// KDA snapshots not copied to the host tier because too many copies were waiting.
    pub snapshot_copies_skipped: u64,
    /// Prompt tokens cached on the GPU but computed again: no KDA snapshot covers them.
    pub snapshot_missing_tokens: u64,
    /// Prompt tokens computed again because the host tier had dropped their KDA snapshot.
    pub host_snapshot_missing_tokens: u64,
}

#[derive(Default)]
struct State {
    failure: Option<String>,
    stopping: bool,
    next_key: u64,
    next_rid: u64,
    by_rid: HashMap<String, u64>,
    requests: HashMap<u64, Entry>,
    /// Per rank: requests not yet retired, and their reserved tokens.
    count: [usize; RANKS],
    reserved: [u64; RANKS],
    /// Per rank: requests its worker admitted and has not retired, the `kv_used` of its last
    /// step event, and its prefix-cache lookups.
    running: [usize; RANKS],
    kv_used: [u64; RANKS],
    lookups: [PrefixLookups; RANKS],
    pending: usize,
    /// Per rank: the `backlog` of its last step event, and the step events that set one.
    backlog: [u64; RANKS],
    backlog_epoch: [u64; RANKS],
    stopped: [bool; RANKS],
    /// Per rank: the answer to the last `flush` frame (tokens dropped, or busy).
    flushed: [Option<Result<u64, String>>; RANKS],
    /// Per rank: the cache tiers' counters from its last `tiers` event.
    tiers: [TierCounters; RANKS],
    /// Submissions withheld by `hold_submissions`, in registration order.
    held: Vec<(usize, Value)>,
    released: bool,
}

pub struct Front {
    spec: Spec,
    state: Mutex<State>,
    inputs: Vec<Mutex<ChildStdin>>,
    children: Mutex<Vec<Child>>,
    /// Shared constrained-decoding fallback (`set_constraints`), never nested under `state`.
    constraints: Mutex<Option<Box<dyn Constraints>>>,
    /// Per-rank constrained-decoding pools (`set_rank_constraints`): eliminates cross-rank
    /// mutex serialization when all eight ranks emit step events simultaneously.
    rank_constraints: [Mutex<Option<Box<dyn Constraints>>>; RANKS],
    /// The workers' `reservation_extra` (ready events): positions a request reserves past
    /// `prompt + count` with MTP drafts. Admission uses it, so a request the worker would
    /// refuse (its group then exits) is refused here instead.
    reservation_extra: AtomicU32,
}

/// The workers' common `reservation_extra`, from their ready events.
fn reservation_extra(ready: &[Value]) -> Result<u32, String> {
    let mut extras = ready.iter().map(|v| {
        v["reservation_extra"].as_u64().and_then(|e| u32::try_from(e).ok()).ok_or("ready event lacks reservation_extra")
    });
    let first = extras.next().ok_or("no ready events")??;
    for extra in extras {
        if extra? != first {
            return Err("ranks report different reservation_extra".into());
        }
    }
    Ok(first)
}

/// Rank for a request: the routed rank, else the least loaded by (requests, reserved, rank).
fn route(requested: Option<u8>, count: &[usize; RANKS], reserved: &[u64; RANKS]) -> u8 {
    match requested {
        Some(rank) => rank,
        None => (0..RANKS).min_by_key(|&r| (count[r], reserved[r], r)).expect("ranks") as u8,
    }
}

impl Front {
    /// Create the step-sync region, launch the workers and wait for every `ready` line.
    pub fn launch(spec: Spec) -> Result<Launched, String> {
        Self::launch_with(spec, |_, command| command.spawn())
    }

    /// As [`Self::launch`], with every rank's process started by `spawn(rank, command)`;
    /// `command` already carries the worker's arguments, environment, directory and pipes
    /// (the backend seam starts workers through `inferground_backend::worker::spawn_worker`).
    /// Must run on a thread that outlives the workers (`PR_SET_PDEATHSIG`).
    pub fn launch_with(
        spec: Spec,
        mut spawn: impl FnMut(usize, &mut Command) -> std::io::Result<Child>,
    ) -> Result<Launched, String> {
        std::fs::create_dir_all(&spec.control).map_err(|e| e.to_string())?;
        crate::serve_sync::create(&spec.sync).map_err(|e| format!("step sync region: {e}"))?;
        let cookie = match &spec.nccl_library {
            Some(library) => Some(nccl_unique_id(library)?),
            None => None,
        };
        let mut inputs = Vec::new();
        let mut children = Vec::new();
        let mut outputs = Vec::new();
        for (rank, w) in spec.workers.iter().enumerate() {
            let stderr = std::fs::File::create(spec.control.join(format!("actor-{rank}.stderr")))
                .map_err(|e| e.to_string())?;
            let mut command = Command::new(&w.command[0]);
            command
                .args(&w.command[1..])
                .env_clear()
                .envs(w.env.iter().map(|(k, v)| (k, v)))
                .envs(cookie.iter().map(|c| ("GLM53F_NCCL_COOKIE", c)))
                .current_dir(&w.cwd)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(stderr);
            let mut child = match spawn(rank, &mut command) {
                Ok(child) => child,
                Err(e) => {
                    for c in &mut children {
                        let _ = Child::kill(c);
                    }
                    return Err(format!("launch rank {rank}: {e}"));
                }
            };
            inputs.push(Mutex::new(child.stdin.take().expect("piped stdin")));
            outputs.push(BufReader::new(child.stdout.take().expect("piped stdout")));
            children.push(child);
        }
        let pids: Vec<u32> = children.iter().map(Child::id).collect();
        let front = Arc::new(Front {
            spec,
            state: Mutex::new(State::default()),
            inputs,
            children: Mutex::new(children),
            constraints: Mutex::new(None),
            rank_constraints: std::array::from_fn(|_| Mutex::new(None)),
            reservation_extra: AtomicU32::new(0),
        });
        let (ready_tx, ready_rx) = channel();
        for (rank, output) in outputs.into_iter().enumerate() {
            let front = Arc::clone(&front);
            let ready_tx = ready_tx.clone();
            std::thread::Builder::new()
                .name(format!("glm53f-front-rank-{rank}"))
                .spawn(move || front.read_worker(rank, output, ready_tx))
                .map_err(|e| e.to_string())?;
        }
        let deadline = Instant::now() + front.spec.ready_timeout;
        let mut ready = vec![Value::Null; RANKS];
        for _ in 0..RANKS {
            let left = deadline.saturating_duration_since(Instant::now());
            match ready_rx.recv_timeout(left) {
                Ok((rank, Ok(v))) => ready[rank] = v,
                Ok((rank, Err(e))) => {
                    let reason = format!("rank {rank} did not become ready: {e}");
                    front.fail(reason.clone());
                    // To the operator who started the server; no client is connected yet.
                    return Err(match front.worker_stderr(rank) {
                        Some(excerpt) => format!("{reason}\n{excerpt}"),
                        None => reason,
                    });
                }
                Err(_) => {
                    front.fail("worker readiness timed out".into());
                    return Err("worker readiness timed out".into());
                }
            }
        }
        match reservation_extra(&ready) {
            Ok(extra) => front.reservation_extra.store(extra, Ordering::Release),
            Err(e) => {
                front.fail(e.clone());
                return Err(e);
            }
        }
        Ok((front, ready, pids))
    }

    /// What a worker reserves for this request (`RankScheduler::reservation_for`):
    /// `ceil((prompt + count + reservation_extra) / 128) * 128`.
    fn reservation(&self, prompt: usize, count: u32) -> u64 {
        let extra = self.reservation_extra.load(Ordering::Acquire);
        crate::serve_scheduler::reservation(prompt, count.saturating_add(extra))
    }

    fn read_worker(&self, rank: usize, mut output: BufReader<std::process::ChildStdout>, ready: Sender<(usize, Result<Value, String>)>) {
        let mut trace = std::fs::File::create(self.spec.control.join(format!("actor-{rank}.jsonl"))).ok();
        let mut first = true;
        loop {
            let mut line = Vec::new();
            let result = match output.read_until(b'\n', &mut line) {
                Ok(0) => Err("worker closed its output".to_string()),
                Ok(_) => serde_json::from_slice::<Value>(&line).map_err(|e| format!("worker output: {e}")),
                Err(e) => Err(e.to_string()),
            };
            if let (Some(t), Ok(_)) = (trace.as_mut(), &result) {
                let _ = t.write_all(&line);
            }
            if first {
                first = false;
                let checked = result.and_then(|v| {
                    if v["event"] == "ready" && v["rank"].as_u64() == Some(rank as u64) {
                        Ok(v)
                    } else {
                        Err("first worker line is not its ready event".into())
                    }
                });
                let failed = checked.is_err();
                let _ = ready.send((rank, checked));
                if failed {
                    return;
                }
                continue;
            }
            match result {
                Ok(v) => {
                    if let Err(e) = self.on_worker_event(rank, &v) {
                        self.fail(format!("rank {rank}: {e}"));
                        return;
                    }
                    if v["event"] == "stopped" {
                        return;
                    }
                }
                Err(e) => {
                    let stopped = self.state.lock().unwrap().stopped[rank];
                    if !stopped {
                        // The clients of the running requests get the reason only: the worker's own
                        // output names paths and settings of this machine, and goes to the server log.
                        if let Some(excerpt) = self.worker_stderr(rank) {
                            eprintln!("GLM53F_CAPACITY_WORKER_STDERR {excerpt}");
                        }
                        self.fail(format!("rank {rank}: {e}"));
                    }
                    return;
                }
            }
        }
    }

    /// The start and the end of what the worker wrote to its stderr, for the server log.
    fn worker_stderr(&self, rank: usize) -> Option<String> {
        let raw = std::fs::read(self.spec.control.join(format!("actor-{rank}.stderr"))).ok()?;
        let text = format_worker_stderr(
            &String::from_utf8_lossy(&raw),
            WORKER_STDERR_HEAD_BYTES,
            WORKER_STDERR_TAIL_BYTES,
        )?;
        Some(format!("--- actor-{rank}.stderr ---\n{text}"))
    }

    fn on_worker_event(&self, rank: usize, v: &Value) -> Result<(), String> {
        let keys = || -> Result<Vec<u64>, String> {
            v["keys"].as_array().ok_or("keys missing")?.iter().map(|k| k.as_u64().ok_or("bad key".to_string())).collect()
        };
        let mut s = self.state.lock().unwrap();
        match v["event"].as_str() {
            Some("admitted") => {
                let mut admitted_tokens = 0;
                for key in keys()? {
                    let e = s.requests.get_mut(&key).ok_or("admitted an unknown key")?;
                    if e.admitted || usize::from(e.rank) != rank {
                        return Err("admission identity changed".into());
                    }
                    e.admitted = true;
                    admitted_tokens += u64::from(e.prompt_tokens);
                    s.running[rank] += 1;
                    s.pending -= 1;
                }
                // Prefix cache (worker `prefix_cache`): [[key, tokens, of them from the host
                // tier], ..] for the hits. Each request is admitted once, so counted once.
                if let Some(cached) = v.get("cached").and_then(Value::as_array) {
                    s.lookups[rank].queried_tokens += admitted_tokens;
                    for item in cached {
                        let (key, tokens, host) = match item.as_array().map(Vec::as_slice) {
                            Some([k, t]) => (k.as_u64().ok_or("bad key")?, t.as_u64().ok_or("bad cached tokens")?, 0),
                            Some([k, t, h]) => (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().ok_or("bad cached tokens")?,
                                h.as_u64().ok_or("bad host tokens")?,
                            ),
                            _ => return Err("bad cached item".into()),
                        };
                        s.lookups[rank].hit_tokens += tokens.saturating_sub(host);
                        let e = s.requests.get_mut(&key).ok_or("cached an unknown key")?;
                        if let Output::Events(sink) = &mut e.output {
                            sink.cached(u32::try_from(tokens).map_err(|_| "bad cached tokens")?);
                        }
                    }
                }
            }
            // Refused: a submission the rank could not take. It never ran, and ends here alone.
            Some(event @ ("retired" | "refused")) => {
                let refused = (event == "refused")
                    .then(|| format!("{REFUSED_PREFIX}{}", v["reason"].as_str().unwrap_or("the rank could not read it")));
                let mut release_keys = Vec::new();
                for key in keys()? {
                    let e = s.requests.remove(&key).ok_or("retired an unknown key")?;
                    if usize::from(e.rank) != rank {
                        return Err("retirement identity changed".into());
                    }
                    s.by_rid.remove(&e.rid);
                    if e.constrained {
                        release_keys.push(key);
                    }
                    s.count[rank] -= 1;
                    s.reserved[rank] -= e.reservation;
                    if e.admitted {
                        s.running[rank] -= 1;
                    } else {
                        s.pending -= 1;
                    }
                    let refused = refused.clone().filter(|_| !e.cancelled);
                    match e.output {
                        _ if e.finished => {}
                        // Retired without its last token: cancelled (End{Abort} once the rank
                        // released it).
                        Output::Events(mut sink) => {
                            sink.end(refused.map_or(Finish::Abort, Finish::Error), e.prompt_tokens, e.produced)
                        }
                        Output::Wire { sink, .. } => {
                            if let Some(reason) = refused {
                                let _ = sink.send((error_event(&reason), true));
                            }
                        }
                    }
                }
                drop(s);
                for key in release_keys {
                    self.release_constraint(rank, key);
                }
                return Ok(());
            }
            Some("step") => {
                if let Some(used) = v.get("kv_used").and_then(Value::as_u64) {
                    s.kv_used[rank] = used;
                }
                if let Some(backlog) = v.get("backlog").and_then(Value::as_u64) {
                    s.backlog[rank] = backlog;
                    s.backlog_epoch[rank] += 1;
                }
                // Requests the rank could not serve this step fail alone with its reason (they
                // have no items here); the rank retires them like cancelled ones.
                if let Some(failed) = v.get("failed") {
                    for entry in failed.as_array().ok_or("bad failed")? {
                        let (key, reason) = match entry.as_array().map(Vec::as_slice) {
                            Some([k, r]) => (k.as_u64().ok_or("bad key")?, r.as_str().ok_or("bad failure reason")?),
                            _ => return Err("bad failed entry".into()),
                        };
                        let e = s.requests.get_mut(&key).ok_or("failure of an unknown key")?;
                        if e.finished || e.cancelled {
                            continue;
                        }
                        e.finished = true;
                        let reason = format!("the request failed: {reason}");
                        match &mut e.output {
                            Output::Wire { sink, .. } => {
                                let _ = sink.send((error_event(&reason), true));
                            }
                            Output::Events(sink) => sink.end(Finish::Error(reason), e.prompt_tokens, e.produced),
                        }
                    }
                }
                for item in v["items"].as_array().ok_or("items missing")? {
                    let mut logprob = None;
                    let (key, token, done, stop) = match item.as_array().map(Vec::as_slice) {
                        Some([k, t, d]) => (
                            k.as_u64().ok_or("bad key")?,
                            t.as_u64().filter(|&t| t < 154_880).ok_or("bad token")? as u32,
                            d.as_bool().ok_or("bad done")?,
                            false,
                        ),
                        Some([k, t, d, lp @ Value::Array(_)]) => {
                            logprob = Some(parse_logprob(lp)?);
                            (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().filter(|&t| t < 154_880).ok_or("bad token")? as u32,
                                d.as_bool().ok_or("bad done")?,
                                false,
                            )
                        }
                        Some([k, t, Value::Bool(true), r]) if r == "stop" => (
                            k.as_u64().ok_or("bad key")?,
                            t.as_u64().filter(|&t| t < 154_880).ok_or("bad token")? as u32,
                            true,
                            true,
                        ),
                        Some([k, t, Value::Bool(true), r, lp @ Value::Array(_)]) if r == "stop" => {
                            logprob = Some(parse_logprob(lp)?);
                            (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().filter(|&t| t < 154_880).ok_or("bad token")? as u32,
                                true,
                                true,
                            )
                        }
                        _ => return Err("bad token item".into()),
                    };
                    let e = s.requests.get_mut(&key).ok_or("token for an unknown key")?;
                    if e.finished || e.cancelled {
                        continue;
                    }
                    if done {
                        e.finished = true;
                    }
                    if !stop {
                        e.produced += 1;
                        if e.constrained {
                            e.step_tokens.push(token);
                        }
                    }
                    match &mut e.output {
                        Output::Wire { channel, sink } => {
                            let bytes =
                                if stop { channel.stop(rank as u8, token) } else { channel.token(rank as u8, token, done) };
                            let _ = sink.send((bytes, done));
                        }
                        Output::Events(sink) => {
                            // Tokens of one step for one request arrive as consecutive items.
                            if stop {
                                sink.stop_token(token, logprob.as_ref());
                            } else {
                                sink.tokens(&[token], logprob.as_ref().map(std::slice::from_ref));
                            }
                            if done {
                                let finish = if stop { Finish::Stop(token) } else { Finish::Length };
                                sink.end(finish, e.prompt_tokens, e.produced);
                            }
                        }
                    }
                }
                // Constrained requests that continue: their matchers take the step's tokens
                // and answer with the masks of the next step (outside the state lock).
                let mut frames = Vec::new();
                let mut waiting_rows: Vec<(u64, Vec<u32>, Vec<u32>, u32, StopMask)> = Vec::new();
                if let Some(waiting) = v.get("drafts_of") {
                    for entry in waiting.as_array().ok_or("bad drafts_of")? {
                        let (key, drafts) = match entry.as_array().map(Vec::as_slice) {
                            Some([k, d]) => (
                                k.as_u64().ok_or("bad key")?,
                                d.as_array()
                                    .ok_or("bad drafts")?
                                    .iter()
                                    .map(|t| t.as_u64().filter(|&t| t < 154_880).map(|t| t as u32).ok_or("bad draft"))
                                    .collect::<Result<Vec<u32>, _>>()?,
                            ),
                            _ => return Err("bad drafts_of entry".into()),
                        };
                        let e = s.requests.get_mut(&key).ok_or("drafts for an unknown key")?;
                        if e.finished || e.cancelled {
                            continue;
                        }
                        if !e.constrained {
                            return Err("drafts_of for a request without a grammar".into());
                        }
                        waiting_rows.push((key, std::mem::take(&mut e.step_tokens), drafts, e.produced, e.stop_mask.clone()));
                    }
                }
                drop(s);
                if !waiting_rows.is_empty() {
                    // One pool step for this rank's constrained requests, outside the state lock.
                    let epoch = v["epoch"].as_u64().ok_or("step epoch missing")?;
                    let total: usize = waiting_rows.iter().map(|(_, _, d, _, _)| 1 + d.len()).sum();
                    let mut bitmap = vec![0u32; total * MASK_WORDS];
                    let accepted = {
                        let rows: Vec<ConstraintRow<'_>> = waiting_rows
                            .iter()
                            .map(|(key, accept, draft, _, _)| ConstraintRow { key: *key, accept, draft })
                            .collect();
                        self.with_constraints(rank, |c| c.step(&rows, &mut bitmap))?
                    };
                    let mut at = 0;
                    let mut rejected = Vec::new();
                    for ((key, _, draft, produced, stop_mask), ok) in waiting_rows.iter().zip(accepted) {
                        let n = 1 + draft.len();
                        let rows = &mut bitmap[at * MASK_WORDS..(at + n) * MASK_WORDS];
                        let reason = if !ok {
                            Some("the grammar rejected a token")
                        } else if !settle_dead_rows(rows, draft, *produced, stop_mask) {
                            Some("the grammar allows no next token")
                        } else {
                            None
                        };
                        match reason {
                            None => {
                                let rows: Vec<String> = rows.chunks_exact(MASK_WORDS).map(mask_text).collect();
                                frames.push(json!({"op":"mask","key":key,"epoch":epoch,"rows":rows}));
                            }
                            Some(reason) => {
                                rejected.push((*key, reason));
                                frames.push(json!({"op":"cancel","key":key}));
                            }
                        }
                        at += n;
                    }
                    // The grammar rejected an emitted token or allows no next one: the request
                    // ends with an error and its rank retires it; the other requests go on.
                    if !rejected.is_empty() {
                        let mut s = self.state.lock().unwrap();
                        for (key, reason) in rejected {
                            if let Some(e) = s.requests.get_mut(&key).filter(|e| !e.finished) {
                                e.finished = true;
                                if let Output::Events(sink) = &mut e.output {
                                    sink.end(Finish::Error(reason.into()), e.prompt_tokens, e.produced);
                                }
                            }
                        }
                    }
                }
                if !frames.is_empty() {
                    self.send_batch(rank, &frames)?;
                }
                return Ok(());
            }
            Some("stopped") => s.stopped[rank] = true,
            Some("tiers") => {
                let n = |k: &str| v[k].as_u64().ok_or_else(|| format!("tiers event without {k}"));
                s.tiers[rank] = TierCounters {
                    host: v["host"].as_bool() == Some(true),
                    disk: v["disk"].as_bool() == Some(true),
                    host_hit_tokens: n("host_hit_tokens")?,
                    host_backup_tokens: n("host_backup_tokens")?,
                    disk_prefetched_tokens: n("disk_prefetched_tokens")?,
                    disk_prefetch_unfulfilled_tokens: n("disk_prefetch_unfulfilled_tokens")?,
                    disk_backup_pages: n("disk_backup_pages")?,
                    host_load_slot_full: n("host_load_slot_full")?,
                    snapshots_evicted_active: n("snapshots_evicted_active")?,
                    snapshot_copies_skipped: n("snapshot_copies_skipped")?,
                    snapshot_missing_tokens: n("snapshot_missing_tokens")?,
                    host_snapshot_missing_tokens: n("host_snapshot_missing_tokens")?,
                };
            }
            Some("flushed") => {
                s.flushed[rank] = Some(if v["busy"].as_bool() == Some(true) {
                    Err(format!("{BUSY_PREFIX}: rank {rank} has requests"))
                } else if let Some(copies) = v["copies"].as_u64() {
                    Err(format!("{BUSY_PREFIX}: rank {rank} has {copies} cache copies in flight"))
                } else {
                    Ok(v["tokens"].as_u64().ok_or("flushed without tokens")?)
                });
            }
            _ => return Err("unknown worker event".into()),
        }
        Ok(())
    }

    fn send(&self, rank: usize, frame: &Value) -> Result<(), String> {
        let mut input = self.inputs[rank].lock().unwrap();
        let mut bytes = serde_json::to_vec(frame).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        input.write_all(&bytes).and_then(|_| input.flush()).map_err(|e| format!("rank {rank} input: {e}"))
    }

    fn send_batch(&self, rank: usize, frames: &[Value]) -> Result<(), String> {
        let mut bytes = Vec::with_capacity(frames.len() * 1024);
        for frame in frames {
            serde_json::to_writer(&mut bytes, frame).map_err(|e| e.to_string())?;
            bytes.push(b'\n');
        }
        let mut input = self.inputs[rank].lock().unwrap();
        input.write_all(&bytes).and_then(|_| input.flush()).map_err(|e| format!("rank {rank} input: {e}"))
    }

    fn with_constraints<T>(
        &self,
        rank: usize,
        f: impl FnOnce(&mut dyn Constraints) -> Result<T, String>,
    ) -> Result<T, String> {
        {
            let mut guard = self.rank_constraints[rank].lock().unwrap();
            if let Some(c) = guard.as_mut() {
                return f(c.as_mut());
            }
        }
        let mut guard = self.constraints.lock().unwrap();
        let c = guard.as_mut().ok_or_else(|| "constrained requests without constraints".to_string())?;
        f(c.as_mut())
    }

    fn release_constraint(&self, rank: usize, key: u64) {
        {
            let mut guard = self.rank_constraints[rank].lock().unwrap();
            if let Some(c) = guard.as_mut() {
                c.release(key);
                return;
            }
        }
        if let Some(c) = self.constraints.lock().unwrap().as_mut() {
            c.release(key);
        }
    }

    /// Group failure: every open response gets the error event, workers are killed.
    pub fn fail(&self, reason: String) {
        {
            let mut s = self.state.lock().unwrap();
            if s.failure.is_some() {
                return;
            }
            eprintln!("GLM53F_CAPACITY_FRONT_FAILURE {reason}");
            for e in s.requests.values_mut().filter(|e| !e.finished) {
                e.finished = true;
                match &mut e.output {
                    Output::Wire { sink, .. } => {
                        let _ = sink.send((error_event(&reason), true));
                    }
                    Output::Events(sink) => sink.end(Finish::Error(reason.clone()), e.prompt_tokens, e.produced),
                }
            }
            s.failure = Some(reason);
        }
        for child in self.children.lock().unwrap().iter_mut() {
            let _ = child.kill();
        }
    }

    /// Cancel one request (client abort, disconnect, timeout or shutdown): the client gets
    /// the abort event now; the key stays reserved until its rank reports retirement.
    fn cancel(&self, key: u64, notify_client: bool) {
        let rank = {
            let mut s = self.state.lock().unwrap();
            match s.requests.get_mut(&key) {
                Some(e) if !e.finished && !e.cancelled => {
                    match &e.output {
                        Output::Wire { channel, sink } => {
                            e.finished = true;
                            if notify_client {
                                let _ = sink.send((channel.abort(), true));
                            }
                        }
                        Output::Events(_) => e.cancelled = true,
                    }
                    usize::from(e.rank)
                }
                _ => return,
            }
        };
        if let Err(e) = self.send(rank, &json!({"op":"cancel","key":key})) {
            self.fail(e);
        }
    }

    /// Empty every rank's prefix cache (SGLang `/flush_cache`): only when no request is in
    /// flight anywhere, else `Err("busy: ..")` and nothing changes. Returns the cached tokens
    /// dropped. A rank that gets a request between this check and its frame answers busy.
    pub fn flush_cache(&self, tier: FlushTier, wait: Duration) -> Result<u64, String> {
        {
            let mut s = self.state.lock().unwrap();
            if let Some(f) = &s.failure {
                return Err(f.clone());
            }
            if !s.requests.is_empty() {
                return Err(format!("{BUSY_PREFIX}: {} requests running or waiting", s.requests.len()));
            }
            s.flushed = Default::default();
        }
        for rank in 0..RANKS {
            self.send(rank, &json!({"op":"flush","tier":tier.as_str()}))?;
        }
        let deadline = Instant::now() + wait;
        loop {
            {
                let s = self.state.lock().unwrap();
                if let Some(f) = &s.failure {
                    return Err(f.clone());
                }
                if s.flushed.iter().all(Option::is_some) {
                    let mut tokens = 0;
                    for answer in &s.flushed {
                        tokens += answer.clone().unwrap()?;
                    }
                    return Ok(tokens);
                }
            }
            if Instant::now() >= deadline {
                return Err("flush: not every rank answered in time".into());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Shutdown: cancel everything, ask every rank to stop and wait for the workers.
    pub fn stop(&self, wait: Duration) -> Vec<Option<i32>> {
        let keys: Vec<u64> = {
            let mut s = self.state.lock().unwrap();
            s.stopping = true;
            s.requests.keys().copied().collect()
        };
        for key in keys {
            self.cancel(key, true);
        }
        for rank in 0..RANKS {
            if self.send(rank, &json!({"op":"stop"})).is_err() {
                break;
            }
        }
        let deadline = Instant::now() + wait;
        let mut children = self.children.lock().unwrap();
        let mut exits = vec![None; RANKS];
        for (rank, child) in children.iter_mut().enumerate() {
            loop {
                match child.try_wait() {
                    Ok(Some(status)) => {
                        exits[rank] = status.code();
                        break;
                    }
                    Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
                    _ => {
                        let _ = child.kill();
                        exits[rank] = child.wait().ok().and_then(|s| s.code());
                        break;
                    }
                }
            }
        }
        let _ = std::fs::remove_file(&self.spec.sync);
        exits
    }

    pub fn healthy(&self) -> bool {
        let s = self.state.lock().unwrap();
        s.failure.is_none() && !s.stopping
    }

    /// Accept connections until `stop` becomes true; one thread per connection.
    pub fn serve(self: &Arc<Self>, listener: TcpListener, stop: &AtomicBool) {
        listener.set_nonblocking(true).expect("nonblocking listener");
        while !stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let front = Arc::clone(self);
                    let _ = std::thread::Builder::new()
                        .name("glm53f-front-http".into())
                        .spawn(move || front.connection(stream));
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    fn connection(&self, stream: TcpStream) {
        let mut reader = BufReader::new(match stream.try_clone() {
            Ok(s) => s,
            Err(_) => return,
        });
        let mut writer = stream;
        let request = match read_request(&mut reader) {
            Ok(r) => r,
            Err(Some((code, message))) => {
                let _ = writer.write_all(&error_response(code, &message));
                return;
            }
            Err(None) => return,
        };
        let response = match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/health") if self.healthy() => empty_response(200, "OK"),
            ("GET", _) => empty_response(503, "Service Unavailable"),
            ("POST", "/abort_request") => self.abort_request(&request.body),
            ("POST", "/generate") => match self.generate(&request.body) {
                Ok((key, rx)) => {
                    self.stream(key, rx, &mut writer);
                    return;
                }
                Err((code, message)) => error_response(code, &message),
            },
            ("POST", _) => error_response(404, "Not Found"),
            _ => error_response(501, "Unsupported method"),
        };
        let _ = writer.write_all(&response);
    }

    fn abort_request(&self, body: &[u8]) -> Vec<u8> {
        let parsed = serde_json::from_slice::<Value>(body).map_err(|e| e.to_string()).and_then(|v| {
            if !matches!(v.get("abort_all"), None | Some(Value::Bool(false))) {
                return Err("abort_all is not supported".to_string());
            }
            parse_rid(v.get("rid").unwrap_or(&Value::Null)).map(str::to_owned).map_err(str::to_owned)
        });
        match parsed {
            Ok(rid) => {
                let key = self.state.lock().unwrap().by_rid.get(&rid).copied();
                if let Some(key) = key {
                    self.cancel(key, true);
                }
                empty_response(200, "OK")
            }
            Err(message) => error_response(400, &message),
        }
    }

    fn generate(&self, body: &[u8]) -> Result<(u64, Receiver<Outgoing>), (u16, String)> {
        let value: Value = serde_json::from_slice(body).map_err(|e| (400, e.to_string()))?;
        let request = parse_generate(&value).map_err(|m| (400, m.to_string()))?;
        let mut stop_token_ids = request.stop_token_ids.clone();
        if !request.ignore_eos {
            match &self.spec.eos_token_ids {
                Some(eos) => stop_token_ids.extend_from_slice(eos),
                None => return Err((400, "This service has no EOS ids: set ignore_eos".into())),
            }
        }
        let (tx, rx) = channel();
        let prompt = request.input_ids.len();
        let submission = Submission {
            rid: request.rid,
            input_ids: request.input_ids,
            max_new_tokens: request.max_new_tokens,
            min_new_tokens: request.min_new_tokens,
            stop_token_ids,
            routed_rank: request.routed_dp_rank,
            sampling: request.sampling,
            extras: request.extras,
            cache_salt: None,
            images: Vec::new(),
        };
        let key = self
            .submit_output(submission, None, |rid| Output::Wire { channel: Channel::new(Some(rid), prompt), sink: tx })
            .map_err(|refusal| match refusal {
                Refusal::Busy(m) if m == QUEUE_FULL => (429, m),
                Refusal::Busy(m) => (503, m),
                Refusal::Invalid(m) => (400, m),
                Refusal::TooLong { .. } => (429, NOT_RESIDENT.to_string()),
            })?;
        Ok((key, rx))
    }

    /// Submit a request whose output goes to `sink` (`submit`): non-blocking; the key
    /// names it for [`Self::cancel_request`].
    pub fn submit(&self, submission: Submission, sink: Box<dyn EventSink>) -> Result<u64, Refusal> {
        self.submit_output(submission, None, |_| Output::Events(sink))
    }

    /// Install the backend's constrained-decoding matchers (before the first
    /// [`Self::submit_constrained`]).
    pub fn set_constraints(&self, constraints: Box<dyn Constraints>) {
        *self.constraints.lock().unwrap() = Some(constraints);
    }

    /// Install one dedicated constrained-decoding pool per rank so all eight rank reader
    /// threads step grammar matchers concurrently without cross-rank mutex contention.
    pub fn set_rank_constraints(&self, constraints: [Box<dyn Constraints>; RANKS]) {
        for (slot, c) in self.rank_constraints.iter().zip(constraints) {
            *slot.lock().unwrap() = Some(c);
        }
    }

    /// [`Self::submit`] for a constrained request: `matcher` (taken by the installed
    /// [`Constraints`]) masks every output position.
    pub fn submit_constrained(
        &self,
        submission: Submission,
        matcher: Box<dyn std::any::Any + Send>,
        sink: Box<dyn EventSink>,
    ) -> Result<u64, Refusal> {
        self.submit_output(submission, Some(matcher), |_| Output::Events(sink))
    }

    /// Cancel a request submitted with [`Self::submit`]: its sink gets `End{Abort}` once its
    /// rank retired it, unless its last token came first.
    pub fn cancel_request(&self, key: u64) {
        self.cancel(key, false);
    }

    /// Requests the server holds at once: every rank's running slots plus `queue_capacity`
    /// waiting requests (the running and queued capacity it advertises).
    pub fn capacity(&self) -> usize {
        self.spec.active_per_rank * RANKS + self.spec.queue_capacity
    }

    /// Per-rank requests and reservations (`load`).
    /// Every rank's cache-tier counters (from their last `tiers` events).
    pub fn tier_counters(&self) -> [TierCounters; RANKS] {
        self.state.lock().unwrap().tiers
    }

    /// The KV pool of one rank, in tokens, as launched.
    pub fn resident_tokens(&self) -> u64 {
        self.spec.resident_tokens
    }

    pub fn load(&self) -> Load {
        let s = self.state.lock().unwrap();
        // A rank's figure is of its last step: with no request admitted there none holds a page.
        let kv_used = std::array::from_fn(|rank| if s.running[rank] == 0 { 0 } else { s.kv_used[rank] });
        Load {
            requests: s.count,
            reserved: s.reserved,
            running: s.running,
            kv_used,
            lookups: s.lookups,
            pending: s.pending,
            prefill_backlog: s.backlog,
            backlog_epoch: s.backlog_epoch,
        }
    }

    /// The group failure, if any (`health`).
    pub fn failure(&self) -> Option<String> {
        self.state.lock().unwrap().failure.clone()
    }

    fn submit_output(
        &self,
        request: Submission,
        grammar: Option<Box<dyn std::any::Any + Send>>,
        output: impl FnOnce(String) -> Output,
    ) -> Result<u64, Refusal> {
        let constrained = grammar.is_some();
        let mut first_mask = None;
        if request.input_ids.is_empty()
            || request.max_new_tokens == 0
            || request.min_new_tokens > request.max_new_tokens
            || request.routed_rank.is_some_and(|r| usize::from(r) >= RANKS)
            || request.sampling.is_some_and(|s| {
                !(s.temperature > 0.0 && s.temperature.is_finite())
                    || !(s.top_p > 0.0 && s.top_p <= 1.0)
                    || !(0.0..=1.0).contains(&s.min_p)
                    || s.top_k == 0
            })
            || request.extras.as_ref().is_some_and(|x| !extras_valid(x))
        {
            return Err(Refusal::Invalid("Malformed submission".into()));
        }
        if let Some(reason) = worker_refusal(&request) {
            return Err(Refusal::Invalid(reason));
        }
        let mut stop_ids = request.stop_token_ids;
        stop_ids.sort_unstable();
        stop_ids.dedup();
        // What the worker masks while fewer than `min_new_tokens` are out (the frame below
        // sends `min_new_tokens` only with stop ids).
        let stop_mask = if constrained && request.min_new_tokens > 0 {
            StopMask { min_new: request.min_new_tokens, stops: stop_ids.clone() }
        } else {
            StopMask::default()
        };
        let reserve = self.reservation(request.input_ids.len(), request.max_new_tokens);
        let max_req_tokens = self.spec.resident_tokens.min(MODEL_CONTEXT);
        if reserve > max_req_tokens {
            let extra = self.reservation_extra.load(Ordering::Acquire);
            let output = u64::from(request.max_new_tokens.saturating_add(extra));
            return Err(Refusal::TooLong { max: max_req_tokens.saturating_sub(output) });
        }
        let (key, rank) = if let Some(matcher) = grammar {
            // Allocate key & rank under `state`, then run matcher admission and first mask
            // outside `state` so rank reader threads never stall behind an HTTP submitter.
            let (key, rank, rid_opt) = {
                let mut s = self.state.lock().unwrap();
                if let Some(f) = &s.failure {
                    return Err(Refusal::Busy(f.clone()));
                }
                if s.stopping {
                    return Err(Refusal::Busy("Scheduler stopping".into()));
                }
                let open = s.requests.values().filter(|e| !e.finished && !e.cancelled).count();
                if open >= self.capacity() {
                    return Err(Refusal::Busy(QUEUE_FULL.into()));
                }
                if let Some(rid) = &request.rid {
                    if s.by_rid.contains_key(rid) {
                        return Err(Refusal::Invalid("Request id remains in use until actual retirement".into()));
                    }
                }
                let rank = route(request.routed_rank, &s.count, &s.reserved);
                let key = s.next_key;
                s.next_key += 1;
                (key, rank, request.rid)
            };
            let rank_idx = usize::from(rank);
            let mask_res: Result<String, Refusal> = self
                .with_constraints(rank_idx, |c| {
                    c.admit(key, matcher)?;
                    let mut words = vec![0u32; MASK_WORDS];
                    match c.step(&[ConstraintRow { key, accept: &[], draft: &[] }], &mut words) {
                        Ok(ok) if ok == [true] && settle_dead_rows(&mut words, &[], 0, &stop_mask) => {
                            Ok(mask_text(&words))
                        }
                        Ok(ok) if ok == [true] => {
                            c.release(key);
                            Err("the grammar allows no first token".into())
                        }
                        other => {
                            c.release(key);
                            Err(format!("grammar start refused: {other:?}"))
                        }
                    }
                })
                .map_err(|msg| {
                    if msg == "constrained requests without constraints" {
                        Refusal::Invalid("This service has no constrained decoding".into())
                    } else {
                        Refusal::Invalid(msg)
                    }
                });
            first_mask = Some(mask_res?);
            let register = {
                let mut s = self.state.lock().unwrap();
                if let Some(f) = &s.failure {
                    Err(Refusal::Busy(f.clone()))
                } else if s.stopping {
                    Err(Refusal::Busy("Scheduler stopping".into()))
                } else {
                    let open = s.requests.values().filter(|e| !e.finished && !e.cancelled).count();
                    if open >= self.capacity() {
                        Err(Refusal::Busy(QUEUE_FULL.into()))
                    } else {
                        let rid = match rid_opt {
                            Some(rid) => {
                                if s.by_rid.contains_key(&rid) {
                                    drop(s);
                                    self.release_constraint(rank_idx, key);
                                    return Err(Refusal::Invalid(
                                        "Request id remains in use until actual retirement".into(),
                                    ));
                                }
                                rid
                            }
                            None => loop {
                                s.next_rid += 1;
                                let rid = format!("capacity-{}", s.next_rid);
                                if !s.by_rid.contains_key(&rid) {
                                    break rid;
                                }
                            },
                        };
                        s.by_rid.insert(rid.clone(), key);
                        s.count[rank_idx] += 1;
                        s.reserved[rank_idx] += reserve;
                        s.pending += 1;
                        s.requests.insert(
                            key,
                            Entry {
                                output: output(rid.clone()),
                                rid,
                                rank,
                                reservation: reserve,
                                admitted: false,
                                finished: false,
                                cancelled: false,
                                prompt_tokens: request.input_ids.len() as u32,
                                produced: 0,
                                constrained,
                                step_tokens: Vec::new(),
                                stop_mask,
                            },
                        );
                        Ok((key, rank))
                    }
                }
            };
            match register {
                Ok(pair) => pair,
                Err(refusal) => {
                    self.release_constraint(rank_idx, key);
                    return Err(refusal);
                }
            }
        } else {
            let mut s = self.state.lock().unwrap();
            if let Some(f) = &s.failure {
                return Err(Refusal::Busy(f.clone()));
            }
            if s.stopping {
                return Err(Refusal::Busy("Scheduler stopping".into()));
            }
            // SGLang's admission: the server holds its running slots plus `queue_capacity`
            // waiting requests, whichever ranks they wait on. Counting only the requests no
            // worker has admitted refused within that capacity whenever routing filled some
            // ranks' slots before others' (one shared prefix), and a request whose last token
            // the client already has keeps its slot until the worker retires it.
            let open = s.requests.values().filter(|e| !e.finished && !e.cancelled).count();
            if open >= self.capacity() {
                return Err(Refusal::Busy(QUEUE_FULL.into()));
            }
            let rid = match request.rid {
                Some(rid) => rid,
                None => loop {
                    s.next_rid += 1;
                    let rid = format!("capacity-{}", s.next_rid);
                    if !s.by_rid.contains_key(&rid) {
                        break rid;
                    }
                },
            };
            if s.by_rid.contains_key(&rid) {
                return Err(Refusal::Invalid("Request id remains in use until actual retirement".into()));
            }
            let rank = route(request.routed_rank, &s.count, &s.reserved);
            let key = s.next_key;
            s.next_key += 1;
            s.by_rid.insert(rid.clone(), key);
            s.count[usize::from(rank)] += 1;
            s.reserved[usize::from(rank)] += reserve;
            s.pending += 1;
            s.requests.insert(
                key,
                Entry {
                    output: output(rid.clone()),
                    rid,
                    rank,
                    reservation: reserve,
                    admitted: false,
                    finished: false,
                    cancelled: false,
                    prompt_tokens: request.input_ids.len() as u32,
                    produced: 0,
                    constrained,
                    step_tokens: Vec::new(),
                    stop_mask,
                },
            );
            (key, rank)
        };
        // A fixed-length request keeps the four-field frame of the measured service.
        let mut frame = json!({"op":"submit","key":key,"input_ids":request.input_ids,"max_new_tokens":request.max_new_tokens});
        if !stop_ids.is_empty() {
            frame["stop_token_ids"] = json!(stop_ids);
            if request.min_new_tokens > 0 {
                frame["min_new_tokens"] = json!(request.min_new_tokens);
            }
        }
        // Items only the device path applies: a greedy request that has them is the argmax
        // of its edited logits (temperature 1, top-k 1).
        let extras = request.extras.as_ref().filter(|x| **x != SamplingExtras::default());
        let masked = request.min_new_tokens > 0 && !stop_ids.is_empty();
        let sampling = request.sampling.or_else(|| {
            (extras.is_some() || masked || first_mask.is_some()).then_some(Sample { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: Some(0) })
        });
        if let Some(sample) = &sampling {
            frame["sampling"] = sampling_frame(sample, key);
        }
        if let Some(x) = extras {
            frame["extras"] = extras_frame(x);
        }
        if let Some(mask) = first_mask {
            frame["grammar"] = json!(mask);
        }
        if let Some(salt) = request.cache_salt.as_deref().filter(|s| !s.is_empty()) {
            frame["cache_salt"] = json!(salt);
        }
        if !request.images.is_empty() {
            frame["images"] = crate::serve_vision::image_frames(&request.images);
        }
        let (release, releasing): (Vec<(usize, Value)>, bool) = {
            let mut s = self.state.lock().unwrap();
            if self.spec.hold_submissions == 0 || s.released {
                (vec![(usize::from(rank), frame)], false)
            } else {
                s.held.push((usize::from(rank), frame));
                if s.held.len() < self.spec.hold_submissions {
                    (Vec::new(), false)
                } else {
                    s.released = true;
                    (std::mem::take(&mut s.held), true)
                }
            }
        };
        for (rank, frame) in release {
            if let Err(e) = self.send(rank, &frame) {
                self.fail(e.clone());
                return Err(Refusal::Busy(e));
            }
        }
        if releasing {
            // Workers configured with `hold` start stepping only now, with every held
            // submission already queued ahead of this frame on their input.
            for rank in 0..RANKS {
                if let Err(e) = self.send(rank, &json!({"op":"release"})) {
                    self.fail(e.clone());
                    return Err(Refusal::Busy(e));
                }
            }
        }
        Ok(key)
    }

    fn stream(&self, key: u64, rx: Receiver<Outgoing>, writer: &mut TcpStream) {
        if writer.write_all(SSE_HEADERS).and_then(|_| writer.flush()).is_err() {
            self.cancel(key, false);
            return;
        }
        loop {
            match rx.recv_timeout(self.spec.request_timeout) {
                Ok((bytes, end)) => {
                    if writer.write_all(&bytes).and_then(|_| writer.flush()).is_err() {
                        self.cancel(key, false);
                        return;
                    }
                    if end {
                        return;
                    }
                }
                Err(RecvTimeoutError::Timeout) | Err(RecvTimeoutError::Disconnected) => {
                    self.cancel(key, false);
                    return;
                }
            }
        }
    }
}

const SSE_HEADERS: &[u8] = b"HTTP/1.0 200 OK\r\nServer: ig-glm53f-serve\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

fn empty_response(code: u16, reason: &str) -> Vec<u8> {
    format!("HTTP/1.0 {code} {reason}\r\nServer: ig-glm53f-serve\r\nContent-Length: 0\r\n\r\n").into_bytes()
}

/// Like Python's `send_error`: the message in the status line and a short HTML body.
fn error_response(code: u16, message: &str) -> Vec<u8> {
    let reason: String = message.chars().filter(|c| !c.is_control()).collect();
    let body = format!("<html><body><h1>Error response</h1><p>Error code: {code}</p><p>Message: {reason}.</p></body></html>\n");
    format!(
        "HTTP/1.0 {code} {reason}\r\nServer: ig-glm53f-serve\r\nConnection: close\r\nContent-Type: text/html;charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// One request: request line, headers, then `Content-Length` bytes (POST: 1 .. 16 MiB).
/// `Err(None)` means the client went away without a request.
fn read_request(reader: &mut impl BufRead) -> Result<HttpRequest, Option<(u16, String)>> {
    let mut head = Vec::new();
    loop {
        let mut line = Vec::new();
        let n = Read::take(&mut *reader, MAX_HEADER as u64).read_until(b'\n', &mut line).map_err(|_| None)?;
        if n == 0 {
            return Err(None);
        }
        head.extend_from_slice(&line);
        if head.len() > MAX_HEADER {
            return Err(Some((431, "Request header fields too large".into())));
        }
        if line == b"\r\n" || line == b"\n" {
            break;
        }
    }
    let text = String::from_utf8_lossy(&head);
    let mut lines = text.lines();
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let (method, path) = match (first.next(), first.next()) {
        (Some(m), Some(p)) => (m.to_owned(), p.to_owned()),
        _ => return Err(Some((400, "Bad request syntax".into()))),
    };
    let mut length: Option<usize> = None;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().ok();
            }
        }
    }
    let mut body = Vec::new();
    if method == "POST" {
        let length = length.filter(|&n| n > 0 && n <= MAX_BODY).ok_or(Some((400, "Invalid request body length".into())))?;
        body.resize(length, 0);
        reader.read_exact(&mut body).map_err(|_| None)?;
    }
    Ok(HttpRequest { method, path, body })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The router's per-rank prefill backlog is the `backlog` of the rank's last step event.
    #[test]
    fn load_reports_each_rank_s_backlog_from_its_last_step() {
        let dir = std::env::temp_dir().join(format!("glm53f-front-backlog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rank2 = r#"printf '{"event":"ready","rank":2,"reservation_extra":4}\n'
printf '{"event":"step","epoch":1,"mode":"e","items":[],"backlog":9000}\n'
printf '{"event":"step","epoch":2,"mode":"e","items":[],"backlog":4904}\n'; cat > /dev/null"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 2 { rank2 } else { others }.into()],
                env: vec![("PATH".into(), "/usr/bin:/bin".into()), ("RANK".into(), rank.to_string())],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while front.load().prefill_backlog[2] != 4904 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let load = front.load();
        let mut want = [0u64; RANKS];
        want[2] = 4904;
        assert_eq!(load.prefill_backlog, want);
        want[2] = 2;
        assert_eq!(load.backlog_epoch, want, "two step events set rank 2's backlog");
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn requests_parse_and_bodies_are_bounded() {
        let raw = b"POST /generate HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}";
        let r = read_request(&mut &raw[..]).ok().unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice()), ("POST", "/generate", &b"{}"[..]));
        let missing = b"POST /generate HTTP/1.1\r\n\r\n";
        assert!(matches!(read_request(&mut &missing[..]), Err(Some((400, _)))));
        let get = b"GET /health HTTP/1.0\r\n\r\n";
        assert_eq!(read_request(&mut &get[..]).ok().unwrap().path, "/health");
        assert!(matches!(read_request(&mut &b""[..]), Err(None)));
    }
    #[test]
    fn sampling_frames_carry_five_fields_and_a_seed() {
        let given = Sample { temperature: 0.7, top_p: 0.9, top_k: -1, min_p: 0.0, seed: Some(42) };
        let frame = sampling_frame(&given, 3);
        assert_eq!(frame, json!({"temperature":0.7f32,"top_p":0.9f32,"top_k":-1,"min_p":0.0,"seed":42}));
        let drawn = sampling_frame(&Sample { seed: None, ..given }, 3);
        assert_eq!(drawn.as_object().unwrap().len(), 5);
        assert!(drawn["seed"].as_u64().is_some());
    }
    #[test]
    fn extras_frames_name_only_non_neutral_fields_and_logprob_items_parse() {
        assert_eq!(extras_frame(&SamplingExtras::default()), json!({}));
        let x = SamplingExtras { repetition_penalty: 1.25, logit_bias: vec![(7, -2.0)], logprobs: Some(0), ..Default::default() };
        assert_eq!(extras_frame(&x), json!({"repetition_penalty":1.25,"logit_bias":[[7,-2.0]],"logprobs":0}));
        assert!(extras_valid(&x));
        assert!(!extras_valid(&SamplingExtras { logprobs: Some(21), ..Default::default() }));
        assert!(!extras_valid(&SamplingExtras { logit_bias: vec![(154_880, 1.0)], ..Default::default() }));
        assert!(!extras_valid(&SamplingExtras { presence_penalty: 3.0, ..Default::default() }));
        let lp = parse_logprob(&json!([-0.5, [[3, -0.25], [9, -1.0]]])).unwrap();
        assert_eq!(lp, TokenLogprob { logprob: -0.5, top: vec![(3, -0.25), (9, -1.0)] });
        assert!(parse_logprob(&json!([-0.5])).is_err());
        assert!(parse_logprob(&json!([-0.5, [[154880, -1.0]]])).is_err());
    }
    #[test]
    fn routing_honours_the_requested_rank_else_the_least_loaded() {
        let count = [2, 1, 1, 3, 1, 1, 1, 1];
        let reserved = [0, 512, 256, 0, 256, 256, 256, 256];
        assert_eq!(route(Some(3), &count, &reserved), 3);
        assert_eq!(route(None, &count, &reserved), 2);
    }
    #[test]
    fn ranks_must_agree_on_the_reservation_extra() {
        let ready = |extra: Value| json!({"event":"ready","rank":0,"reservation_extra":extra});
        assert_eq!(reservation_extra(&vec![ready(json!(4)); RANKS]), Ok(4));
        let mut mixed = vec![ready(json!(4)); RANKS];
        mixed[5] = ready(json!(2));
        assert!(reservation_extra(&mixed).is_err());
        mixed[5] = json!({"event":"ready","rank":5});
        assert!(reservation_extra(&mixed).is_err());
    }

    /// One mask row allowing exactly `tokens`.
    fn row_of(tokens: &[u32]) -> Vec<u32> {
        let mut row = vec![0u32; MASK_WORDS];
        for &t in tokens {
            row[t as usize / 32] |= 1 << (t % 32);
        }
        row
    }

    fn allowed(row: &[u32]) -> Vec<u32> {
        (0..(MASK_WORDS * 32) as u32).filter(|&t| row[t as usize / 32] & (1 << (t % 32)) != 0).collect()
    }

    /// A row admits a token unless it allows none, or allows only stop ids the
    /// `min_new_tokens` mask removes at its position.
    #[test]
    fn a_mask_row_admits_a_token_unless_only_masked_stop_ids_remain() {
        let eos = 154_820;
        let masked = StopMask { min_new: 3, stops: vec![eos, 154_827] };
        assert!(!masked.admits(&row_of(&[]), 5));
        assert!(!StopMask::default().admits(&row_of(&[]), 0));
        assert!(!masked.admits(&row_of(&[eos]), 2));
        assert!(!masked.admits(&row_of(&[eos, 154_827]), 0));
        assert!(masked.admits(&row_of(&[eos]), 3), "from min_new_tokens on the stop ids are sampled");
        assert!(masked.admits(&row_of(&[eos, 31]), 0));
        assert!(StopMask::default().admits(&row_of(&[eos]), 0));
    }

    /// A dead first row ends the request; a dead row after a draft turns that draft
    /// illegal in the row before (the device rejects it and draws there) and frees the
    /// unused rows after it, cascading back while rows die.
    #[test]
    fn dead_rows_end_the_request_only_when_the_first_row_is_dead() {
        let eos = 154_820;
        let mask = StopMask { min_new: 4, stops: vec![eos] };
        let chain = |rows: &[&[u32]]| rows.iter().flat_map(|r| row_of(r)).collect::<Vec<u32>>();
        // Healthy chains are left alone.
        let mut rows = chain(&[&[10, 11], &[12], &[eos]]);
        let before = rows.clone();
        assert!(settle_dead_rows(&mut rows, &[10, 12], 2, &mask));
        assert_eq!(rows, before, "position 4 may stop");
        // The first row has only EOS while EOS is masked: the request cannot continue.
        let mut rows = chain(&[&[eos]]);
        assert!(!settle_dead_rows(&mut rows, &[], 0, &mask));
        let mut rows = chain(&[&[]]);
        assert!(!settle_dead_rows(&mut rows, &[], 9, &mask));
        // Accepting draft 12 leads to an EOS-only row at position 3: 12 is removed from
        // row 1, which keeps 13; row 2 is unused and allows everything.
        let mut rows = chain(&[&[10], &[12, 13], &[eos]]);
        assert!(settle_dead_rows(&mut rows, &[10, 12], 1, &mask));
        let r = |j: usize| rows[j * MASK_WORDS..(j + 1) * MASK_WORDS].to_vec();
        assert_eq!((allowed(&r(0)), allowed(&r(1))), (vec![10], vec![13]));
        assert!(r(2).iter().all(|&w| w == u32::MAX));
        // Removing the draft kills its row too: the cascade reaches the first row, which
        // keeps 11 (the device rejects draft 10).
        let mut rows = chain(&[&[10, 11], &[12], &[]]);
        assert!(settle_dead_rows(&mut rows, &[10, 12], 0, &mask));
        assert_eq!(allowed(&rows[..MASK_WORDS]), vec![11]);
        assert!(rows[MASK_WORDS..].iter().all(|&w| w == u32::MAX));
        // ... and ends the request when the first row had nothing else.
        let mut rows = chain(&[&[10], &[12], &[]]);
        assert!(!settle_dead_rows(&mut rows, &[10, 12], 0, &mask));
    }

    /// Masks of a grammar that is done after its first token: the first position allows
    /// 5 and the EOS 7, every later one only the EOS.
    struct EndsAfterOne;
    impl Constraints for EndsAfterOne {
        fn admit(&mut self, _: u64, _: Box<dyn std::any::Any + Send>) -> Result<(), String> {
            Ok(())
        }
        fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
            let mut at = 0;
            for r in rows {
                let tokens: &[u32] = if r.accept.is_empty() { &[5, 7] } else { &[7] };
                for _ in 0..=r.draft.len() {
                    bitmap[at * MASK_WORDS..(at + 1) * MASK_WORDS].copy_from_slice(&row_of(tokens));
                    at += 1;
                }
            }
            Ok(vec![true; rows.len()])
        }
        fn release(&mut self, _: u64) {}
    }

    struct Ends(Arc<Mutex<Vec<Finish>>>);
    impl EventSink for Ends {
        fn tokens(&mut self, _: &[u32], _: Option<&[TokenLogprob]>) {}
        fn end(&mut self, finish: Finish, _: u32, _: u32) {
            self.0.lock().unwrap().push(finish);
        }
    }

    /// A constrained request whose grammar allows only the EOS while `min_new_tokens` still
    /// masks it would leave the device a row without any admissible token, which fails the
    /// step on every rank. The front end ends that request alone with an error (a cancel
    /// frame, no mask), the request next to it gets its mask, the service stays up; a
    /// request whose first row is already dead is refused at submission.
    #[test]
    fn a_grammar_without_an_admissible_token_ends_only_its_request() {
        let dir = std::env::temp_dir().join(format!("glm53f-front-dead-mask-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Rank 0 admits its two requests and emits token 5 for both, both waiting on masks.
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'; keys=""; n=0
while IFS= read -r line; do printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*)
    keys="$keys $(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')"; n=$((n+1))
    if [ "$n" = 2 ]; then set -- $keys
      printf '{"event":"admitted","keys":[%s,%s]}\n' "$1" "$2"
      printf '{"event":"step","epoch":1,"items":[[%s,5,false],[%s,5,false]],"drafts_of":[[%s,[]],[%s,[]]]}\n' "$1" "$2" "$1" "$2"
    fi;;
  esac
done"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), dir.join("input-0").display().to_string()),
                ],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 9216,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        front.set_constraints(Box::new(EndsAfterOne));
        let request = |min_new_tokens: u32| Submission {
            rid: None,
            input_ids: vec![1; 4],
            max_new_tokens: 8,
            min_new_tokens,
            stop_token_ids: vec![7],
            routed_rank: Some(0),
            sampling: None,
            extras: None,
            cache_salt: None,
            images: Vec::new(),
        };
        let (held, free) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
        let dead = front.submit_constrained(request(3), Box::new(()), Box::new(Ends(held.clone()))).unwrap();
        let live = front.submit_constrained(request(0), Box::new(()), Box::new(Ends(free.clone()))).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        let frames = loop {
            let frames: Vec<Value> = std::fs::read_to_string(dir.join("input-0"))
                .unwrap_or_default()
                .lines()
                .filter_map(|l| serde_json::from_str(l).ok())
                .filter(|v: &Value| v["op"] == "mask" || v["op"] == "cancel")
                .collect();
            if frames.len() >= 2 || std::time::Instant::now() > deadline {
                break frames;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(front.healthy(), "{:?}", front.failure());
        let mut ops: Vec<(String, u64)> =
            frames.iter().map(|v| (v["op"].as_str().unwrap().to_owned(), v["key"].as_u64().unwrap())).collect();
        ops.sort();
        assert_eq!(ops, vec![("cancel".into(), dead), ("mask".into(), live)]);
        assert_eq!(*held.lock().unwrap(), vec![Finish::Error("the grammar allows no next token".into())]);
        assert!(free.lock().unwrap().is_empty());
        // The first position of a request that must output 1 token before its only allowed
        // token, the EOS: refused before any worker sees it.
        struct OnlyEos;
        impl Constraints for OnlyEos {
            fn admit(&mut self, _: u64, _: Box<dyn std::any::Any + Send>) -> Result<(), String> {
                Ok(())
            }
            fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
                bitmap[..MASK_WORDS].copy_from_slice(&row_of(&[7]));
                Ok(vec![true; rows.len()])
            }
            fn release(&mut self, _: u64) {}
        }
        front.set_constraints(Box::new(OnlyEos));
        assert_eq!(
            front.submit_constrained(request(1), Box::new(()), Box::new(Quiet)),
            Err(Refusal::Invalid("the grammar allows no first token".into()))
        );
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[derive(Clone, Default)]
    struct Recorded(Arc<Mutex<(Vec<u32>, Vec<Finish>)>>);
    impl EventSink for Recorded {
        fn tokens(&mut self, tokens: &[u32], _: Option<&[TokenLogprob]>) {
            self.0.lock().unwrap().0.extend_from_slice(tokens);
        }
        fn end(&mut self, finish: Finish, _: u32, _: u32) {
            self.0.lock().unwrap().1.push(finish);
        }
    }

    /// A step event's `failed` entry ends that request alone with its reason (non-finite
    /// logits of its rows, say): the request next to it gets its tokens in the same step and
    /// finishes in the next, the failed one's retirement is accepted, the service stays up.
    #[test]
    fn a_step_failure_ends_only_its_request() {
        let dir = std::env::temp_dir().join(format!("glm53f-front-failed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'; keys=""; n=0
while IFS= read -r line; do
  case "$line" in *'"op":"submit"'*)
    keys="$keys $(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')"; n=$((n+1))
    if [ "$n" = 2 ]; then set -- $keys
      printf '{"event":"admitted","keys":[%s,%s]}\n' "$1" "$2"
      printf '{"event":"step","epoch":1,"items":[[%s,5,false]],"failed":[[%s,"non-finite logits"]]}\n' "$2" "$1"
      printf '{"event":"retired","keys":[%s]}\n' "$1"
      printf '{"event":"step","epoch":2,"items":[[%s,6,true]]}\n' "$2"
      printf '{"event":"retired","keys":[%s]}\n' "$2"
    fi;;
  esac
done"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
                env: vec![("PATH".into(), "/usr/bin:/bin".into()), ("RANK".into(), rank.to_string())],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 9216,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let request = || Submission {
            rid: None,
            input_ids: vec![1; 4],
            max_new_tokens: 2,
            min_new_tokens: 0,
            stop_token_ids: vec![],
            routed_rank: Some(0),
            sampling: None,
            extras: None,
            cache_salt: None,
            images: Vec::new(),
        };
        let (failing, healthy) = (Recorded::default(), Recorded::default());
        front.submit(request(), Box::new(failing.clone())).unwrap();
        front.submit(request(), Box::new(healthy.clone())).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while healthy.0.lock().unwrap().1.is_empty() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(front.healthy(), "{:?}", front.failure());
        assert_eq!(*failing.0.lock().unwrap(), (vec![], vec![Finish::Error("the request failed: non-finite logits".into())]));
        assert_eq!(*healthy.0.lock().unwrap(), (vec![5, 6], vec![Finish::Length]));
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    struct Quiet;
    impl EventSink for Quiet {
        fn tokens(&mut self, _: &[u32], _: Option<&[TokenLogprob]>) {}
        fn end(&mut self, _: Finish, _: u32, _: u32) {}
    }

    /// Workers that report `reservation_extra` 4 (three MTP drafts) and log their input
    /// (the shell keeps their output open).
    /// A request whose base reservation fits the pool but whose worker reservation does
    /// not (8,190 + 1,024 + 4 > 9,216) is refused at admission and never reaches a worker,
    /// which would otherwise exit and take the group down. The submit frames also carry a
    /// request's nonempty `cache_salt` (its prefix-cache namespace) to the worker.
    #[test]
    fn admission_reserves_what_the_workers_reserve() {
        let dir = std::env::temp_dir().join(format!("glm53f-front-admission-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > "$LOG""#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), dir.join(format!("input-{rank}")).display().to_string()),
                ],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 9216,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let salted = |prompt: usize, salt: Option<&str>| Submission {
            rid: None,
            input_ids: vec![1; prompt],
            max_new_tokens: 1024,
            min_new_tokens: 0,
            stop_token_ids: vec![],
            routed_rank: None,
            sampling: None,
            extras: None,
            cache_salt: salt.map(str::to_owned),
            images: Vec::new(),
        };
        let request = |prompt: usize| salted(prompt, None);
        assert_eq!(crate::serve_scheduler::reservation(8190, 1024), 9216);
        // The refusal names the longest prompt that fits: 9,216 less 1,024 out and 4 draft positions.
        assert_eq!(front.submit(request(8190), Box::new(Quiet)), Err(Refusal::TooLong { max: 8188 }));
        assert!(front.healthy(), "{:?}", front.failure());
        front.submit(request(8188), Box::new(Quiet)).unwrap();
        front.submit(salted(16, Some("tenant-a")), Box::new(Quiet)).unwrap();
        front.submit(salted(17, Some("")), Box::new(Quiet)).unwrap();
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        let mut submitted: Vec<(usize, Value)> = (0..RANKS)
            .flat_map(|rank| {
                let input = std::fs::read_to_string(dir.join(format!("input-{rank}"))).unwrap();
                input
                    .lines()
                    .filter_map(|l| serde_json::from_str::<Value>(l).ok())
                    .filter(|v| v["op"] == "submit")
                    .map(|v| (v["input_ids"].as_array().unwrap().len(), v["cache_salt"].clone()))
                    .collect::<Vec<_>>()
            })
            .collect();
        submitted.sort_by_key(|(len, _)| *len);
        assert_eq!(submitted, vec![(16, json!("tenant-a")), (17, Value::Null), (8188, Value::Null)]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// testkit stability.ramp (first round): at the advertised capacity (running
    /// slots plus queue) 3,637 of 24,233 requests were refused, because admission counted only
    /// the requests no worker had admitted yet. Workers here never admit: every request but the
    /// first `active_per_rank * 8` waits, and the front end still holds the full capacity; a
    /// cancelled request frees its place at once.
    #[test]
    fn admission_holds_the_running_slots_plus_the_queue() {
        let dir = std::env::temp_dir().join(format!("glm53f-front-capacity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![("PATH".into(), "/usr/bin:/bin".into()), ("RANK".into(), rank.to_string())],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        assert_eq!(front.capacity(), 4 * RANKS + 8);
        let request = || Submission {
            rid: None,
            input_ids: vec![1; 16],
            max_new_tokens: 8,
            min_new_tokens: 0,
            stop_token_ids: vec![],
            // One rank, as the cache-aware router sends one shared prefix.
            routed_rank: Some(0),
            sampling: None,
            extras: None,
            cache_salt: None,
            images: Vec::new(),
        };
        let keys: Vec<u64> = (0..front.capacity()).map(|_| front.submit(request(), Box::new(Quiet)).unwrap()).collect();
        assert_eq!(front.submit(request(), Box::new(Quiet)), Err(Refusal::Busy(QUEUE_FULL.into())));
        front.cancel_request(keys[0]);
        front.submit(request(), Box::new(Quiet)).unwrap();
        assert_eq!(front.submit(request(), Box::new(Quiet)), Err(Refusal::Busy(QUEUE_FULL.into())));
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn spec_needs_eight_workers_and_sane_budgets() {
        let worker = json!({"command":["/bin/true"],"env":{},"cwd":"/"});
        let mut v = json!({"workers":[worker.clone(),worker.clone(),worker.clone(),worker.clone(),
            worker.clone(),worker.clone(),worker.clone(),worker],
            "sync":"/dev/shm/x","control":"/tmp/c","port":30000,"active_per_rank":32,
            "resident_tokens":1048576,"queue_capacity":256,"request_timeout_s":840,"ready_timeout_s":600});
        assert!(Spec::parse(&v).unwrap().nccl_library.is_none());
        v["nccl_library"] = json!("/opt/nccl/libnccl.so.2");
        assert_eq!(
            Spec::parse(&v).unwrap().nccl_library.as_deref(),
            Some(std::path::Path::new("/opt/nccl/libnccl.so.2"))
        );
        v["nccl_library"] = json!(7);
        assert!(Spec::parse(&v).is_err());
        v.as_object_mut().unwrap().remove("nccl_library");
        v["active_per_rank"] = json!(33);
        assert!(Spec::parse(&v).is_err());
        v["active_per_rank"] = json!(32);
        v["workers"].as_array_mut().unwrap().pop();
        assert!(Spec::parse(&v).is_err());
    }

    #[derive(Default)]
    struct StopOutput {
        tokens: Vec<u32>,
        logprobs: usize,
        stop: Option<(u32, Option<TokenLogprob>)>,
        end: Option<(Finish, u32)>,
    }
    #[derive(Clone, Default)]
    struct StopRecorder(Arc<Mutex<StopOutput>>);
    impl EventSink for StopRecorder {
        fn tokens(&mut self, ids: &[u32], logprobs: Option<&[TokenLogprob]>) {
            let mut o = self.0.lock().unwrap();
            assert!(o.stop.is_none() && o.end.is_none(), "tokens after the stop token");
            o.tokens.extend_from_slice(ids);
            o.logprobs += logprobs.map_or(0, <[_]>::len);
        }
        fn stop_token(&mut self, token: u32, logprob: Option<&TokenLogprob>) {
            let mut o = self.0.lock().unwrap();
            assert!(o.stop.is_none() && o.end.is_none(), "one stop token, before the end");
            o.stop = Some((token, logprob.cloned()));
        }
        fn end(&mut self, finish: Finish, _: u32, completion_tokens: u32) {
            self.0.lock().unwrap().end = Some((finish, completion_tokens));
        }
    }

    /// A stop item hands its token, and its logprob entry when the request has logprobs, to
    /// the sink before the end: in the middle of a multi-token (MTP verify) step, as the first
    /// token of a request, and for a constrained request. The end still counts only the tokens
    /// output, so the entries of a request with logprobs number `completion_tokens` + 1.
    #[test]
    fn a_stop_item_hands_its_token_and_logprob_to_the_sink() {
        let dir = std::env::temp_dir().join(format!("glm53f-front-stop-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Rank 0 answers its three requests in one step.
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'; keys=""; n=0
while IFS= read -r line; do
  case "$line" in *'"op":"submit"'*)
    keys="$keys $(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')"; n=$((n+1))
    if [ "$n" = 3 ]; then set -- $keys
      printf '{"event":"admitted","keys":[%s,%s,%s]}\n' "$1" "$2" "$3"
      printf '{"event":"step","epoch":1,"items":[[%s,5,false,[-0.5,[[5,-0.5]]]],[%s,6,false,[-0.75,[[6,-0.75]]]],[%s,1,true,"stop",[-0.25,[[1,-0.25]]]],[%s,9,true,"stop"],[%s,5,false,[-1.0,[[5,-1.0]]]],[%s,7,true,"stop",[-2.0,[[7,-2.0]]]]]}\n' "$1" "$1" "$1" "$2" "$3" "$3"
    fi;;
  esac
done"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
                env: vec![("PATH".into(), "/usr/bin:/bin".into()), ("RANK".into(), rank.to_string())],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 9216,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: Some(vec![1]),
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        front.set_constraints(Box::new(EndsAfterOne));
        let request = |stop_token_ids: Vec<u32>, logprobs: Option<u8>| Submission {
            rid: None,
            input_ids: vec![1; 4],
            max_new_tokens: 8,
            min_new_tokens: 0,
            stop_token_ids,
            routed_rank: Some(0),
            sampling: None,
            extras: logprobs.map(|k| SamplingExtras { logprobs: Some(k), ..SamplingExtras::default() }),
            cache_salt: None,
            images: Vec::new(),
        };
        let sinks: [StopRecorder; 3] = Default::default();
        // The EOS after two tokens of one step; a stop id as the first token, no logprobs; a
        // constrained request whose grammar ends with its stop id.
        front.submit(request(Vec::new(), Some(1)), Box::new(sinks[0].clone())).unwrap();
        front.submit(request(vec![9], None), Box::new(sinks[1].clone())).unwrap();
        front.submit_constrained(request(vec![7], Some(1)), Box::new(()), Box::new(sinks[2].clone())).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while sinks.iter().any(|s| s.0.lock().unwrap().end.is_none()) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let entry = |logprob: f32, id: u32| Some(TokenLogprob { logprob, top: vec![(id, logprob)] });
        let expected = [
            (vec![5, 6], 2, (1, entry(-0.25, 1)), Finish::Stop(1)),
            (vec![], 0, (9, None), Finish::Stop(9)),
            (vec![5], 1, (7, entry(-2.0, 7)), Finish::Stop(7)),
        ];
        for (i, (tokens, logprobs, stop, finish)) in expected.into_iter().enumerate() {
            let o = sinks[i].0.lock().unwrap();
            let shown = tokens.len() as u32;
            assert_eq!(o.tokens, tokens, "request {i}");
            assert_eq!(o.logprobs, logprobs, "request {i}");
            assert_eq!(o.stop, Some(stop), "request {i}");
            assert_eq!(o.end, Some((finish, shown)), "request {i}: the end counts the output tokens only");
            if o.logprobs > 0 {
                assert_eq!(o.logprobs as u32 + u32::from(o.stop.as_ref().is_some_and(|s| s.1.is_some())), shown + 1, "request {i}");
            }
        }
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A worker that dies in service: its clients read why in a few words, and nothing of what it
    /// wrote to its stderr, which the server log gets.
    #[test]
    fn a_dead_worker_s_stderr_stays_on_the_server() {
        struct Ends(std::sync::mpsc::Sender<Finish>);
        impl EventSink for Ends {
            fn tokens(&mut self, _: &[u32], _: Option<&[TokenLogprob]>) {}
            fn end(&mut self, finish: Finish, _: u32, _: u32) {
                let _ = self.0.send(finish);
            }
        }
        let dir = std::env::temp_dir().join(format!("glm53f-front-stderr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf 'loading /secret/weights HOST=secret-host\n' >&2
            printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"
            read -r line; [ "$RANK" = 2 ] && exit 1; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![("PATH".into(), "/usr/bin:/bin".into()), ("RANK".into(), rank.to_string())],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 9216,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let (tx, ends) = std::sync::mpsc::channel();
        let request = |rank: u8| Submission {
            input_ids: vec![1; 16],
            max_new_tokens: 8,
            routed_rank: Some(rank),
            ..Default::default()
        };
        // One request beside the worker that dies, one on it.
        front.submit(request(5), Box::new(Ends(tx.clone()))).unwrap();
        front.submit(request(2), Box::new(Ends(tx))).unwrap();
        for _ in 0..2 {
            let end = ends.recv_timeout(Duration::from_secs(30)).unwrap();
            assert_eq!(end, Finish::Error("rank 2: worker closed its output".into()));
        }
        // What /health and later requests are told.
        assert_eq!(front.failure().as_deref(), Some("rank 2: worker closed its output"));
        assert!(front.worker_stderr(2).unwrap().contains("/secret/weights HOST=secret-host"));
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn worker_stderr_excerpt_preserves_head_and_tail_safely() {
        assert_eq!(format_worker_stderr("   \n\t  ", 2048, 2048), None);
        assert_eq!(format_worker_stderr("  short error  \n", 16, 16).as_deref(), Some("short error"));

        // Exact combined limit is returned intact without truncation marker.
        let exact = "a".repeat(32);
        assert_eq!(format_worker_stderr(&exact, 16, 16).as_deref(), Some(exact.as_str()));

        // Long stderr keeps both the error headline (head) and the stack tail.
        let head = "FATAL: host allocator failed: out of memory\n";
        let middle = "X".repeat(5000);
        let tail = "\n#31 main at _start";
        let full = format!("{head}{middle}{tail}");
        let excerpt = format_worker_stderr(&full, 64, 64).unwrap();
        assert!(excerpt.starts_with(head), "head missing from excerpt: {excerpt}");
        assert!(excerpt.ends_with(tail), "tail missing from excerpt: {excerpt}");
        assert!(excerpt.contains("bytes omitted"), "omitted marker missing: {excerpt}");

        // Multibyte UTF-8 characters crossing both cut boundaries never panic.
        let utf8 = "α".repeat(3000); // 2 bytes per char -> 6000 bytes
        let excerpt_utf8 = format_worker_stderr(&utf8, 15, 15).unwrap();
        assert!(excerpt_utf8.starts_with("ααααααα"));
        assert!(excerpt_utf8.ends_with("ααααααα"));
        assert!(excerpt_utf8.contains("bytes omitted"));
    }

    #[test]
    fn per_rank_constraints_route_to_matching_rank_pool() {
        use std::sync::atomic::AtomicUsize;
        struct CountingConstraints {
            hits: Arc<AtomicUsize>,
        }
        impl Constraints for CountingConstraints {
            fn admit(&mut self, _key: u64, _matcher: Box<dyn std::any::Any + Send>) -> Result<(), String> {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
                self.hits.fetch_add(1, Ordering::Relaxed);
                bitmap.fill(u32::MAX);
                Ok(vec![true; rows.len()])
            }
            fn release(&mut self, _key: u64) {
                self.hits.fetch_add(1, Ordering::Relaxed);
            }
        }
        let dir = std::env::temp_dir().join(format!("glm53f-rank-constraints-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"import json, sys
rank = int(sys.argv[1])
print(json.dumps({"event":"ready","rank":rank,"reservation_extra":0}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    if m["op"] == "submit":
        k = m["key"]
        print(json.dumps({"event":"admitted","keys":[k]}), flush=True)
        print(json.dumps({"event":"step","epoch":1,"mode":"d","rows":1,"decodes":1,"lookups":0,"tokens":1,"items":[[k,5,True]],"t":[0,0,0,0],"gpu_ms":0.1,"gpu_gap_ms":0.0}), flush=True)
        print(json.dumps({"event":"retired","keys":[k]}), flush=True)
    elif m["op"] == "stop":
        print(json.dumps({"event":"stopped"}), flush=True)
        break
"#;
        let script_path = dir.join("worker.py");
        std::fs::write(&script_path, script).unwrap();
        let workers = (0..RANKS)
            .map(|r| WorkerSpec {
                command: vec!["python3".into(), script_path.display().to_string(), r.to_string()],
                env: vec![],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 9216,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(30),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: Some(vec![1]),
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let counts: [Arc<AtomicUsize>; RANKS] = std::array::from_fn(|_| Arc::new(AtomicUsize::new(0)));
        let pools: [Box<dyn Constraints>; RANKS] = std::array::from_fn(|r| {
            Box::new(CountingConstraints { hits: Arc::clone(&counts[r]) }) as Box<dyn Constraints>
        });
        front.set_rank_constraints(pools);
        let sinks: [StopRecorder; 2] = Default::default();
        for (i, target_rank) in [2u8, 5u8].into_iter().enumerate() {
            let sub = Submission {
                rid: None,
                input_ids: vec![1, 2],
                max_new_tokens: 1,
                min_new_tokens: 0,
                stop_token_ids: vec![],
                routed_rank: Some(target_rank),
                sampling: None,
                extras: None,
                cache_salt: None,
                images: Vec::new(),
            };
            front.submit_constrained(sub, Box::new(()), Box::new(sinks[i].clone())).unwrap();
        }
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while sinks.iter().any(|s| s.0.lock().unwrap().end.is_none()) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        // Wait briefly for `retired` to invoke `release` on both ranks.
        let deadline2 = std::time::Instant::now() + Duration::from_secs(5);
        while (counts[2].load(Ordering::Relaxed) < 3 || counts[5].load(Ordering::Relaxed) < 3)
            && std::time::Instant::now() < deadline2
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        // Ranks 2 and 5 each saw admit + initial step + release = 3 hits; all other ranks saw 0.
        for r in 0..RANKS {
            let expected = if r == 2 || r == 5 { 3 } else { 0 };
            assert_eq!(counts[r].load(Ordering::Relaxed), expected, "rank {r} hits");
        }
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

const WORKER_STDERR_HEAD_BYTES: usize = 4096;
const WORKER_STDERR_TAIL_BYTES: usize = 6144;

/// Format a worker stderr excerpt preserving both the head and the tail on UTF-8 char boundaries
/// so error headlines at the top and backtraces/tails at the bottom both survive truncation.
fn format_worker_stderr(raw: &str, head_limit: usize, tail_limit: usize) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.len() <= head_limit.saturating_add(tail_limit) {
        return Some(s.to_owned());
    }
    let mut head_end = head_limit.min(s.len());
    while head_end > 0 && !s.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = s.len().saturating_sub(tail_limit);
    while tail_start < s.len() && !s.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if head_end >= tail_start {
        return Some(s.to_owned());
    }
    let omitted = tail_start - head_end;
    Some(format!(
        "{}\n... ({omitted} bytes omitted) ...\n{}",
        &s[..head_end],
        &s[tail_start..]
    ))
}
