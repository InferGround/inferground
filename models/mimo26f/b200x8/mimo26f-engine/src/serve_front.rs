//! Front end of the Rust capacity service: HTTP/SSE, request routing, and the
//! eight service-mode rank workers it launches.
//!
//! Behaviour follows `scripts/mimo26f/capacity-service.py` (routes, status codes, SSE bytes
//! via `serve_wire`), with each request served by its own connection thread so a slow
//! client delays only itself. Measurement admission (manifest checks, NCCL unique id, rank
//! configuration files) stays in the harness, which hands over a launch spec.
pub use crate::serve_scheduler::{SamplingExtras, TokenLogprob};
use crate::serve_wire::{error_event, parse_generate, parse_rid, Channel, Sample, MODEL_CONTEXT, VOCAB};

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
    /// Same-plan gate, in waves: forward no submission of wave i to a rank until
    /// `hold_submissions[i]` requests of it are registered, then all of them in registration
    /// order and a `release` line to every rank; the next submission starts wave i + 1.
    /// After the last wave (or with none, or at a 0), submissions go straight through.
    /// The spec's `hold_submissions` is a number (one wave; 0 = off) or a list.
    pub hold_submissions: Vec<usize>,
    /// Release each held wave in the order of its requests' rids (byte order) instead of
    /// registration order: a client that sends a wave's requests at once still fixes the
    /// order every rank queues them in. Spec `hold_by_rid` (default false).
    pub hold_by_rid: bool,
    /// How a request without `routed_dp_rank` picks its rank. Spec `dp_routing`: `round_robin`
    /// (the default) or `least_load`.
    pub dp_routing: Routing,
    /// The NCCL library whose `ncclGetUniqueId` this process calls before launching the
    /// workers: the front end then holds the bootstrap root for the whole run and
    /// hands the id to every worker in `IG_MIMO26F_NCCL_COOKIE`. Absent: the workers' configs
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
        if !(1..=32).contains(&active_per_rank) || resident_tokens == 0 || resident_tokens > MODEL_CONTEXT {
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
                None => Vec::new(),
                Some(Value::Array(waves)) => waves.iter().map(|h| number(h, "hold_submissions").map(|n| n as usize)).collect::<Result<_, _>>()?,
                Some(h) => match number(h, "hold_submissions")? {
                    0 => Vec::new(),
                    n => vec![n as usize],
                },
            },
            hold_by_rid: match v.get("hold_by_rid") {
                None => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err("spec hold_by_rid must be true or false".into()),
            },
            dp_routing: match v.get("dp_routing") {
                None => Routing::default(),
                Some(r) => r.as_str().and_then(Routing::parse).ok_or("spec dp_routing must be round_robin or least_load")?,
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
    /// The request was admitted with `tokens` prompt tokens served from the prefix cache
    /// (only called when nonzero, before its first tokens).
    fn cached(&mut self, _tokens: u32) {}
    /// The stop id that ends the request (not counted as output), with its logprob when the
    /// request asked for logprobs; called just before `end`.
    fn stop_token(&mut self, _token: u32, _logprob: Option<&TokenLogprob>) {}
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
    /// Constrained decoding: the request's matcher is with its rank's in [`Front::constraints`]; the tokens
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
pub(crate) struct StopMask {
    pub(crate) min_new: u32,
    pub(crate) stops: Vec<u32>,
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

/// The error a constrained request ends with when its next position admits no token.
pub(crate) const NO_NEXT_TOKEN: &str = "the grammar allows no next token";
/// The error a constrained request ends with when its matcher rejects an emitted token.
pub(crate) const REJECTED_TOKEN: &str = "the grammar rejected a token";

/// Make a constrained request's `1 + draft.len()` mask rows (positions from `produced`)
/// safe to sample: the device must never draw from a row without any admissible token (a
/// mask without allowed tokens, or one that allows only stop ids the `min_new_tokens` mask
/// removes), since such a row fails the whole step on every rank. The rows from the first
/// dead one on allow everything. Returns the mask line's `cut`: `None` when every row is
/// live, `Some(j)` for a dead row `j` after the drafts. Row `j` is reached only by
/// accepting the `j` drafts before it, after which the request without drafts ends with
/// an error at that position: the worker then keeps those `j` tokens only, and the
/// request ends at its next mask (whose first row is that dead row) with the same error,
/// so that the drafts change nothing it commits. `Err` with the request's error when it
/// cannot go on: its matcher rejected the step's tokens (`accepted` false), or its first
/// row admits no token.
pub(crate) fn settle_mask_rows(
    rows: &mut [u32],
    draft: &[u32],
    produced: u32,
    mask: &StopMask,
    accepted: bool,
) -> Result<Option<usize>, &'static str> {
    debug_assert_eq!(rows.len(), (1 + draft.len()) * MASK_WORDS);
    if !accepted {
        return Err(REJECTED_TOKEN);
    }
    let dead = (0..=draft.len()).find(|&j| !mask.admits(&rows[j * MASK_WORDS..(j + 1) * MASK_WORDS], produced + j as u32));
    match dead {
        None => Ok(None),
        Some(0) => Err(NO_NEXT_TOKEN),
        Some(j) => {
            rows[j * MASK_WORDS..].fill(u32::MAX);
            Ok(Some(j))
        }
    }
}

/// The backend's constrained decoding: what [`Front::set_constraints`] installs.
pub trait ConstraintSource: Send + Sync {
    /// The matchers of one rank; called once for each. The ranks end a step together, so each has
    /// its own: none waits for the masks of another.
    fn rank(&self) -> Box<dyn Constraints>;
    /// The mask of a new request's first position, on the submitting thread and before a rank has
    /// the matcher. An error refuses the request.
    fn first_mask(&self, matcher: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String>;
}

/// The matchers of one rank's constrained requests.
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

/// The installed [`ConstraintSource`] and every rank's matchers.
struct Installed {
    source: Box<dyn ConstraintSource>,
    ranks: Vec<RankMatchers>,
}

/// A rank's matchers. Only the thread that reads the rank's events locks `matchers`, for as long
/// as the masks of a step take; a submission, which holds `state`, leaves its matcher in
/// `arriving` and does not wait for them.
struct RankMatchers {
    matchers: Mutex<Box<dyn Constraints>>,
    arriving: Mutex<Vec<(u64, Box<dyn std::any::Any + Send>)>>,
}

impl RankMatchers {
    /// The matchers, with those of the new requests.
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Box<dyn Constraints>>, String> {
        let mut matchers = self.matchers.lock().unwrap();
        for (key, matcher) in std::mem::take(&mut *self.arriving.lock().unwrap()) {
            matchers.admit(key, matcher)?;
        }
        Ok(matchers)
    }
}

/// Words of one grammar bitmask row.
pub const MASK_WORDS: usize = (VOCAB as usize).div_ceil(32);

pub(crate) fn mask_text(words: &[u32]) -> String {
    use base64::Engine;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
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
        && x.logit_bias.iter().all(|&(t, b)| t < VOCAB && b.is_finite())
        && x.logprobs.is_none_or(|k| k <= MAX_TOP_LOGPROBS)
}

/// Why a worker would not take the request, beside what [`Front::submit`] checks itself: a
/// worker ends at a prompt it cannot read, and the service with it.
fn worker_refusal(r: &Submission) -> Option<String> {
    let outside = |ids: &[u32]| ids.iter().any(|&t| t >= VOCAB);
    if outside(&r.input_ids) {
        return Some("a prompt token is outside the vocabulary".into());
    }
    outside(&r.stop_token_ids).then(|| "a stop token is outside the vocabulary".into())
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
            Some([t, x]) => Ok((t.as_u64().filter(|&t| t < u64::from(VOCAB)).ok_or_else(bad)? as u32, x.as_f64().ok_or_else(bad)? as f32)),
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

/// One rank's requests and KV cache, from its last `load` event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RankFigures {
    /// Requests its scheduler has placed; the rank's other requests wait in its queue.
    pub running: u64,
    /// Full-attention pages in use by its requests (cached pages none of them reads are not).
    pub kv_used: u64,
    /// Prompt tokens looked up in the prefix cache since start, each admitted request's whole
    /// prompt once, and of them those found on the device, as vLLM counts them. Both stay 0 with
    /// the prefix cache off.
    pub queried_tokens: u64,
    pub hit_tokens: u64,
}

/// Per-rank load for routing (`LoadSnapshot`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Load {
    /// Requests not yet retired, and their reserved tokens.
    pub requests: [usize; RANKS],
    pub reserved: [u64; RANKS],
    /// Submitted but not yet admitted, over all ranks.
    pub pending: usize,
    pub ranks: [RankFigures; RANKS],
}

/// How [`Front::flush_cache`] begins a refusal while requests are in flight: the serving
/// seam's `FLUSH_BUSY_PREFIX` (mimo26f-serve checks that the two agree), on which the front end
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
    pending: usize,
    stopped: [bool; RANKS],
    /// Per rank: the answer to the last `flush` frame (tokens dropped, or busy).
    flushed: [Option<Result<u64, String>>; RANKS],
    /// Per rank: the cache tiers' counters from its last `tiers` event.
    tiers: [TierCounters; RANKS],
    /// Per rank: its last `load` event.
    ranks: [RankFigures; RANKS],
    /// Submissions withheld by `hold_submissions`, in registration order.
    held: Vec<(String, usize, Value)>,
    /// The hold wave the next submission belongs to.
    wave: usize,
    /// Round-robin routing: the rotation counter (see [`Routing::RoundRobin`]).
    rotation: usize,
}

pub struct Front {
    spec: Spec,
    state: Mutex<State>,
    inputs: Vec<Mutex<ChildStdin>>,
    children: Mutex<Vec<Child>>,
    /// Constrained decoding (lock order: `state`, then a rank's `matchers`, then its `arriving`).
    constraints: Mutex<Option<Arc<Installed>>>,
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

/// How a request without `routed_dp_rank` picks its data-parallel rank.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Routing {
    /// The competitor's default: SGLang's `--load-balance-method auto` resolves to `round_robin`
    /// outside prefill/decode disaggregation (`srt/arg_groups/serving_hook.py`,
    /// `handle_load_balance_method`), and `DataParallelController.round_robin_scheduler`
    /// (`srt/managers/data_parallel_controller.py`) sends each request to the rank the rotation
    /// counter names, then advances the counter. As there:
    /// - a request with `routed_dp_rank` goes to that rank and does not advance the counter
    ///   (`maybe_external_dp_rank_routing` returns first);
    /// - a request refused before dispatch (SGLang's tokenizer manager: malformed parameters, a
    ///   prompt over the context length, a request id in use) does not advance it;
    /// - a request refused or aborted after dispatch (SGLang's per-rank scheduler: a full waiting
    ///   queue in `_abort_on_queued_limit`, a grammar refused in `process_req_with_grammar`, an
    ///   abort while it waits or runs) did advance it, so here a full queue, a constrained
    ///   request this front end refuses, and a cancellation keep the place they took;
    /// - one difference remains: the shared server compiles a request's grammar before the
    ///   request reaches this front end, so a grammar that does not compile takes no place here,
    ///   where SGLang's scheduler would have given it one;
    /// - health checks have their own counter in SGLang; this front end routes none.
    /// A rank's place in the rotation then depends only on the order requests arrive in, not on
    /// the ranks' load, so two runs that send the same requests in the same order see the same
    /// batches per rank.
    #[default]
    RoundRobin,
    /// The rank with the fewest requests not yet retired, then the fewest reserved tokens, then
    /// the lowest index (the routing this front end had before; kept for comparison).
    LeastLoad,
}

impl Routing {
    pub fn parse(name: &str) -> Option<Routing> {
        match name {
            "round_robin" => Some(Routing::RoundRobin),
            "least_load" => Some(Routing::LeastLoad),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Routing::RoundRobin => "round_robin",
            Routing::LeastLoad => "least_load",
        }
    }
}

/// Rank for a request: the routed rank, else by `policy` (round robin advances `rotation`).
fn route(policy: Routing, requested: Option<u8>, rotation: &mut usize, count: &[usize; RANKS], reserved: &[u64; RANKS]) -> u8 {
    match (requested, policy) {
        (Some(rank), _) => rank,
        (None, Routing::RoundRobin) => {
            let rank = *rotation % RANKS;
            *rotation = (rank + 1) % RANKS;
            rank as u8
        }
        (None, Routing::LeastLoad) => (0..RANKS).min_by_key(|&r| (count[r], reserved[r], r)).expect("ranks") as u8,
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
                .envs(cookie.iter().map(|c| ("IG_MIMO26F_NCCL_COOKIE", c)))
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
            reservation_extra: AtomicU32::new(0),
        });
        let (ready_tx, ready_rx) = channel();
        for (rank, output) in outputs.into_iter().enumerate() {
            let front = Arc::clone(&front);
            let ready_tx = ready_tx.clone();
            std::thread::Builder::new()
                .name(format!("mimo26f-front-rank-{rank}"))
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
                    front.fail(format!("rank {rank} did not become ready: {e}"));
                    return Err(format!("rank {rank} did not become ready: {e}"));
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
                Ok(_) => serde_json::from_slice::<Value>(&line).map_err(|e| {
                    let text = String::from_utf8_lossy(&line[..line.len().min(160)]);
                    format!("worker output: {e}: {:?}", text.trim_end())
                }),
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
                        self.fail(format!("rank {rank}: {e}"));
                    }
                    return;
                }
            }
        }
    }

    fn on_worker_event(&self, rank: usize, v: &Value) -> Result<(), String> {
        let keys = || -> Result<Vec<u64>, String> {
            v["keys"].as_array().ok_or("keys missing")?.iter().map(|k| k.as_u64().ok_or("bad key".to_string())).collect()
        };
        let mut s = self.state.lock().unwrap();
        match v["event"].as_str() {
            Some("admitted") => {
                for key in keys()? {
                    let e = s.requests.get_mut(&key).ok_or("admitted an unknown key")?;
                    if e.admitted || usize::from(e.rank) != rank {
                        return Err("admission identity changed".into());
                    }
                    e.admitted = true;
                    s.pending -= 1;
                }
                // Prefix cache (worker `prefix_cache`): [[key, tokens], ..] for the hits.
                if let Some(cached) = v.get("cached").and_then(Value::as_array) {
                    for item in cached {
                        let (key, tokens) = match item.as_array().map(Vec::as_slice) {
                            Some([k, t]) => (k.as_u64().ok_or("bad key")?, t.as_u64().ok_or("bad cached tokens")?),
                            _ => return Err("bad cached item".into()),
                        };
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
                for key in keys()? {
                    let e = s.requests.remove(&key).ok_or("retired an unknown key")?;
                    if usize::from(e.rank) != rank {
                        return Err("retirement identity changed".into());
                    }
                    s.by_rid.remove(&e.rid);
                    if e.constrained {
                        if let Some(c) = self.constraints() {
                            c.ranks[rank].lock()?.release(key);
                        }
                    }
                    s.count[rank] -= 1;
                    s.reserved[rank] -= e.reservation;
                    if !e.admitted {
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
            }
            Some("step") => {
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
                            t.as_u64().filter(|&t| t < u64::from(VOCAB)).ok_or("bad token")? as u32,
                            d.as_bool().ok_or("bad done")?,
                            false,
                        ),
                        Some([k, t, d, lp @ Value::Array(_)]) => {
                            logprob = Some(parse_logprob(lp)?);
                            (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().filter(|&t| t < u64::from(VOCAB)).ok_or("bad token")? as u32,
                                d.as_bool().ok_or("bad done")?,
                                false,
                            )
                        }
                        Some([k, t, Value::Bool(true), r]) if r == "stop" => (
                            k.as_u64().ok_or("bad key")?,
                            t.as_u64().filter(|&t| t < u64::from(VOCAB)).ok_or("bad token")? as u32,
                            true,
                            true,
                        ),
                        Some([k, t, Value::Bool(true), r, lp @ Value::Array(_)]) if r == "stop" => {
                            logprob = Some(parse_logprob(lp)?);
                            (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().filter(|&t| t < u64::from(VOCAB)).ok_or("bad token")? as u32,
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
                                    .map(|t| t.as_u64().filter(|&t| t < u64::from(VOCAB)).map(|t| t as u32).ok_or("bad draft"))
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
                        let constraints = self.constraints().ok_or("constrained requests without constraints")?;
                        let mut matchers = constraints.ranks[rank].lock()?;
                        matchers.step(&rows, &mut bitmap)?
                    };
                    let mut at = 0;
                    let mut rejected = Vec::new();
                    for ((key, _, draft, produced, stop_mask), ok) in waiting_rows.iter().zip(accepted) {
                        let n = 1 + draft.len();
                        let rows = &mut bitmap[at * MASK_WORDS..(at + n) * MASK_WORDS];
                        match settle_mask_rows(rows, draft, *produced, stop_mask, ok) {
                            Ok(cut) => {
                                let rows: Vec<String> = rows.chunks_exact(MASK_WORDS).map(mask_text).collect();
                                let mut frame = json!({"op":"mask","key":key,"epoch":epoch,"rows":rows});
                                if let Some(cut) = cut {
                                    frame["cut"] = json!(cut);
                                }
                                frames.push(frame);
                            }
                            Err(reason) => {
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
                for frame in frames {
                    self.send(rank, &frame)?;
                }
                return Ok(());
            }
            Some("stopped") => s.stopped[rank] = true,
            Some("load") => {
                let n = |k: &str| v[k].as_u64().ok_or_else(|| format!("load event without {k}"));
                s.ranks[rank] = RankFigures {
                    running: n("running")?,
                    kv_used: n("kv_used")?,
                    queried_tokens: n("queried_tokens")?,
                    hit_tokens: n("hit_tokens")?,
                };
            }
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

    /// Group failure: every open response gets the error event, workers are killed.
    pub fn fail(&self, reason: String) {
        {
            let mut s = self.state.lock().unwrap();
            if s.failure.is_some() {
                return;
            }
            eprintln!("IG_MIMO26F_CAPACITY_FRONT_FAILURE {reason}");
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
                        .name("mimo26f-front-http".into())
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
                Ok((key, rx, true)) => {
                    self.stream(key, rx, &mut writer);
                    return;
                }
                Ok((key, rx, false)) => {
                    self.reply(key, rx, &mut writer);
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

    /// A `/generate` request: its key, its output channel and whether it streams.
    fn generate(&self, body: &[u8]) -> Result<(u64, Receiver<Outgoing>, bool), (u16, String)> {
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
        let (stream, top_logprobs, max_new_tokens) = (request.stream, request.top_logprobs, request.max_new_tokens);
        let extras = match top_logprobs {
            None => request.extras,
            Some(k) => Some(SamplingExtras { logprobs: Some(k), ..request.extras.unwrap_or_default() }),
        };
        let submission = Submission {
            rid: request.rid,
            input_ids: request.input_ids,
            max_new_tokens: request.max_new_tokens,
            min_new_tokens: request.min_new_tokens,
            stop_token_ids,
            routed_rank: request.routed_dp_rank,
            sampling: request.sampling,
            extras,
            cache_salt: request.cache_salt,
        };
        let output = |rid: String, rank: u8| {
            if stream {
                Output::Wire { channel: Channel::new(Some(rid), prompt), sink: tx }
            } else {
                Output::Events(Box::new(Collected::new(rid, rank, max_new_tokens, top_logprobs, tx)))
            }
        };
        let key = self
            .submit_output(submission, None, output)
            .map_err(|refusal| match refusal {
                Refusal::Busy(m) if m == QUEUE_FULL => (429, m),
                Refusal::Busy(m) => (503, m),
                Refusal::Invalid(m) => (400, m),
                Refusal::TooLong { .. } => (429, NOT_RESIDENT.to_string()),
            })?;
        Ok((key, rx, stream))
    }

    /// Submit a request whose output goes to `sink` (`submit`): non-blocking; the key
    /// names it for [`Self::cancel_request`].
    pub fn submit(&self, submission: Submission, sink: Box<dyn EventSink>) -> Result<u64, Refusal> {
        self.submit_output(submission, None, |_, _| Output::Events(sink))
    }

    /// Install the backend's constrained-decoding matchers (before the first
    /// [`Self::submit_constrained`]).
    pub fn set_constraints(&self, source: Box<dyn ConstraintSource>) {
        let ranks = (0..RANKS)
            .map(|_| RankMatchers { matchers: Mutex::new(source.rank()), arriving: Mutex::new(Vec::new()) })
            .collect();
        *self.constraints.lock().unwrap() = Some(Arc::new(Installed { source, ranks }));
    }

    fn constraints(&self) -> Option<Arc<Installed>> {
        self.constraints.lock().unwrap().clone()
    }

    /// [`Self::submit`] for a constrained request: `matcher` (taken by the installed
    /// [`ConstraintSource`]) masks every output position.
    pub fn submit_constrained(
        &self,
        submission: Submission,
        matcher: Box<dyn std::any::Any + Send>,
        sink: Box<dyn EventSink>,
    ) -> Result<u64, Refusal> {
        self.submit_output(submission, Some(matcher), |_, _| Output::Events(sink))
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

    pub fn load(&self) -> Load {
        let s = self.state.lock().unwrap();
        Load { requests: s.count, reserved: s.reserved, pending: s.pending, ranks: s.ranks }
    }

    /// The group failure, if any (`health`).
    pub fn failure(&self) -> Option<String> {
        self.state.lock().unwrap().failure.clone()
    }

    /// Whether the service takes one more request now. One it refuses for a full queue takes its
    /// place in the rotation first.
    fn accepting(&self, s: &mut State, rid: Option<&String>, routed_rank: Option<u8>) -> Result<(), Refusal> {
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
            self.pass_turn(s, rid, routed_rank);
            return Err(Refusal::Busy(QUEUE_FULL.into()));
        }
        Ok(())
    }

    /// The rotation moves on for a request that is refused after its dispatch: SGLang refuses a full
    /// queue and a grammar it cannot start in the rank's scheduler, after the request took its
    /// place in the rotation (a request id in use is refused before dispatch there).
    fn pass_turn(&self, s: &mut State, rid: Option<&String>, routed_rank: Option<u8>) {
        let rid_free = rid.is_none_or(|r| !s.by_rid.contains_key(r));
        if rid_free && routed_rank.is_none() && self.spec.dp_routing == Routing::RoundRobin {
            s.rotation = (s.rotation + 1) % RANKS;
        }
    }

    fn submit_output(
        &self,
        request: Submission,
        grammar: Option<Box<dyn std::any::Any + Send>>,
        output: impl FnOnce(String, u8) -> Output,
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
        if reserve > self.spec.resident_tokens {
            let extra = self.reservation_extra.load(Ordering::Acquire);
            let output = u64::from(request.max_new_tokens.saturating_add(extra));
            return Err(Refusal::TooLong { max: self.spec.resident_tokens.saturating_sub(output) });
        }
        // A constrained request's first mask, before any lock: no rank's event waits for it. A
        // service that takes no more requests does not compute it.
        let constraints = match grammar {
            None => None,
            Some(mut matcher) => {
                self.accepting(&mut self.state.lock().unwrap(), request.rid.as_ref(), request.routed_rank)?;
                let mut words = vec![0u32; MASK_WORDS];
                let first = self.constraints().ok_or_else(|| "This service has no constrained decoding".to_string()).and_then(|c| {
                    c.source.first_mask(&mut *matcher, &mut words)?;
                    settle_mask_rows(&mut words, &[], 0, &stop_mask, true).map_err(|_| "the grammar allows no first token")?;
                    Ok(c)
                });
                let c = match first {
                    Ok(c) => c,
                    Err(reason) => {
                        self.pass_turn(&mut self.state.lock().unwrap(), request.rid.as_ref(), request.routed_rank);
                        return Err(Refusal::Invalid(reason));
                    }
                };
                first_mask = Some(mask_text(&words));
                Some((c, matcher))
            }
        };
        let (key, rank, rid) = {
            let mut s = self.state.lock().unwrap();
            self.accepting(&mut s, request.rid.as_ref(), request.routed_rank)?;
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
            let (count, reserved) = (s.count, s.reserved);
            let rank = route(self.spec.dp_routing, request.routed_rank, &mut s.rotation, &count, &reserved);
            let key = s.next_key;
            s.next_key += 1;
            // The matcher is there before the rank can name the request.
            if let Some((c, matcher)) = constraints {
                c.ranks[usize::from(rank)].arriving.lock().unwrap().push((key, matcher));
            }
            s.by_rid.insert(rid.clone(), key);
            let held_rid = rid.clone();
            s.count[usize::from(rank)] += 1;
            s.reserved[usize::from(rank)] += reserve;
            s.pending += 1;
            s.requests.insert(
                key,
                Entry {
                    output: output(rid.clone(), rank),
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
            (key, rank, held_rid)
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
        let (release, releasing): (Vec<(usize, Value)>, bool) = {
            let mut s = self.state.lock().unwrap();
            match self.spec.hold_submissions.get(s.wave).copied().filter(|&n| n > 0) {
                None => (vec![(usize::from(rank), frame)], false),
                Some(n) => {
                    s.held.push((rid, usize::from(rank), frame));
                    if s.held.len() < n {
                        (Vec::new(), false)
                    } else {
                        s.wave += 1;
                        let mut wave = std::mem::take(&mut s.held);
                        if self.spec.hold_by_rid {
                            wave.sort_by(|a, b| a.0.cmp(&b.0));
                        }
                        (wave.into_iter().map(|(_, rank, frame)| (rank, frame)).collect(), true)
                    }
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

    /// A non-streaming request: its one answer, or a timeout (the request is cancelled).
    fn reply(&self, key: u64, rx: Receiver<Outgoing>, writer: &mut TcpStream) {
        let bytes = match rx.recv_timeout(self.spec.request_timeout) {
            Ok((bytes, _)) => bytes,
            Err(_) => {
                self.cancel(key, false);
                error_response(504, "The request timed out")
            }
        };
        let _ = writer.write_all(&bytes).and_then(|_| writer.flush());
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

/// One non-streaming `/generate` answer: SGLang's response object for a request given as
/// `input_ids` (no text): `output_ids` (a matched stop id included, as SGLang reports it) and
/// `meta_info` with the finish reason, the token counts and, when asked, the output logprobs
/// `[logprob, id, null]` and the top alternatives of each output token, and the DP rank that
/// served it (`dp_rank`, as the streaming events carry it). Logprobs are the
/// worker's f32 values written as JSON doubles (exact).
struct Collected {
    rid: String,
    rank: u8,
    max_new_tokens: u32,
    top_logprobs: Option<u8>,
    ids: Vec<u32>,
    logprobs: Vec<TokenLogprob>,
    sink: Sender<Outgoing>,
}

impl Collected {
    fn new(rid: String, rank: u8, max_new_tokens: u32, top_logprobs: Option<u8>, sink: Sender<Outgoing>) -> Self {
        Self { rid, rank, max_new_tokens, top_logprobs, ids: Vec::new(), logprobs: Vec::new(), sink }
    }

    fn take(&mut self, id: u32, logprob: Option<&TokenLogprob>) {
        self.ids.push(id);
        if let Some(lp) = logprob {
            self.logprobs.push(lp.clone());
        }
    }

    fn body(&self, finish: &Finish, prompt_tokens: u32) -> Result<Value, String> {
        let finish_reason = match finish {
            Finish::Length => json!({"type": "length", "length": self.max_new_tokens}),
            Finish::Stop(t) => json!({"type": "stop", "matched": t}),
            Finish::Abort => json!({"type": "abort", "message": "The request was aborted"}),
            Finish::Error(reason) => return Err(reason.clone()),
        };
        let mut meta = json!({"id": self.rid, "finish_reason": finish_reason, "prompt_tokens": prompt_tokens,
                              "completion_tokens": self.ids.len(), "cached_tokens": 0, "dp_rank": self.rank});
        if let Some(k) = self.top_logprobs {
            if self.logprobs.len() != self.ids.len() {
                return Err(format!("{} logprobs for {} output tokens", self.logprobs.len(), self.ids.len()));
            }
            let lp = |x: f32| json!(f64::from(x));
            meta["output_token_logprobs"] =
                json!(self.ids.iter().zip(&self.logprobs).map(|(&id, l)| json!([lp(l.logprob), id, null])).collect::<Vec<_>>());
            meta["output_top_logprobs"] = json!(self
                .logprobs
                .iter()
                .map(|l| l.top.iter().take(usize::from(k)).map(|&(id, x)| json!([lp(x), id, null])).collect::<Vec<_>>())
                .collect::<Vec<_>>());
        }
        Ok(json!({"output_ids": self.ids, "meta_info": meta}))
    }
}

impl EventSink for Collected {
    fn tokens(&mut self, ids: &[u32], logprobs: Option<&[TokenLogprob]>) {
        for (i, &id) in ids.iter().enumerate() {
            self.take(id, logprobs.and_then(|l| l.get(i)));
        }
    }

    fn stop_token(&mut self, token: u32, logprob: Option<&TokenLogprob>) {
        self.take(token, logprob);
    }

    fn end(&mut self, finish: Finish, prompt_tokens: u32, _completion_tokens: u32) {
        let bytes = match self.body(&finish, prompt_tokens) {
            Ok(body) => json_response(&body),
            Err(reason) => error_response(500, &format!("the request failed: {reason}")),
        };
        let _ = self.sink.send((bytes, true));
    }
}

fn json_response(body: &Value) -> Vec<u8> {
    let text = body.to_string();
    let mut bytes = format!(
        "HTTP/1.0 200 OK\r\nServer: ig-mimo26f-serve\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        text.len()
    )
    .into_bytes();
    bytes.extend_from_slice(text.as_bytes());
    bytes
}

const SSE_HEADERS: &[u8] = b"HTTP/1.0 200 OK\r\nServer: ig-mimo26f-serve\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

fn empty_response(code: u16, reason: &str) -> Vec<u8> {
    format!("HTTP/1.0 {code} {reason}\r\nServer: ig-mimo26f-serve\r\nContent-Length: 0\r\n\r\n").into_bytes()
}

/// Like Python's `send_error`: the message in the status line and a short HTML body.
fn error_response(code: u16, message: &str) -> Vec<u8> {
    let reason: String = message.chars().filter(|c| !c.is_control()).collect();
    let body = format!("<html><body><h1>Error response</h1><p>Error code: {code}</p><p>Message: {reason}.</p></body></html>\n");
    format!(
        "HTTP/1.0 {code} {reason}\r\nServer: ig-mimo26f-serve\r\nConnection: close\r\nContent-Type: text/html;charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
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
        assert!(!extras_valid(&SamplingExtras { logit_bias: vec![(152_576, 1.0)], ..Default::default() }));
        assert!(!extras_valid(&SamplingExtras { presence_penalty: 3.0, ..Default::default() }));
        let lp = parse_logprob(&json!([-0.5, [[3, -0.25], [9, -1.0]]])).unwrap();
        assert_eq!(lp, TokenLogprob { logprob: -0.5, top: vec![(3, -0.25), (9, -1.0)] });
        assert!(parse_logprob(&json!([-0.5])).is_err());
        assert!(parse_logprob(&json!([-0.5, [[152576, -1.0]]])).is_err());
    }
    #[test]
    fn routing_honours_the_requested_rank_else_the_least_loaded() {
        let count = [2, 1, 1, 3, 1, 1, 1, 1];
        let reserved = [0, 512, 256, 0, 256, 256, 256, 256];
        let mut rotation = 5;
        assert_eq!(route(Routing::LeastLoad, Some(3), &mut rotation, &count, &reserved), 3);
        assert_eq!(route(Routing::LeastLoad, None, &mut rotation, &count, &reserved), 2);
        assert_eq!(rotation, 5, "least load leaves the rotation alone");
    }

    #[test]
    fn round_robin_follows_arrival_order_and_skips_routed_requests() {
        let (count, reserved) = ([9, 0, 0, 0, 0, 0, 0, 0], [0; RANKS]);
        let mut rotation = 0;
        let mut ranks = Vec::new();
        for i in 0..10 {
            ranks.push(route(Routing::RoundRobin, None, &mut rotation, &count, &reserved));
            if i == 3 {
                // A routed request goes to its rank and keeps the rotation where it was.
                assert_eq!(route(Routing::RoundRobin, Some(6), &mut rotation, &count, &reserved), 6);
            }
        }
        assert_eq!(ranks, vec![0, 1, 2, 3, 4, 5, 6, 7, 0, 1], "load does not matter");
        assert_eq!(Routing::parse("round_robin"), Some(Routing::RoundRobin));
        assert_eq!(Routing::parse("least_load"), Some(Routing::LeastLoad));
        assert_eq!(Routing::parse("shortest_queue"), None);
        assert_eq!(Routing::default(), Routing::RoundRobin);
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
        let eos = 151_645;
        let masked = StopMask { min_new: 3, stops: vec![eos, 151_672] };
        assert!(!masked.admits(&row_of(&[]), 5));
        assert!(!StopMask::default().admits(&row_of(&[]), 0));
        assert!(!masked.admits(&row_of(&[eos]), 2));
        assert!(!masked.admits(&row_of(&[eos, 151_672]), 0));
        assert!(masked.admits(&row_of(&[eos]), 3), "from min_new_tokens on the stop ids are sampled");
        assert!(masked.admits(&row_of(&[eos, 31]), 0));
        assert!(StopMask::default().admits(&row_of(&[eos]), 0));
    }

    /// A dead first row ends the request; a dead row after drafts keeps the rows before it
    /// as they are, frees it and the rows after it, and cuts the line there (the worker
    /// keeps at most the drafts before it, and the request ends at its next mask).
    #[test]
    fn dead_rows_end_the_request_only_when_the_first_row_is_dead() {
        let eos = 151_645;
        let mask = StopMask { min_new: 4, stops: vec![eos] };
        let chain = |rows: &[&[u32]]| rows.iter().flat_map(|r| row_of(r)).collect::<Vec<u32>>();
        // Healthy chains are left alone.
        let mut rows = chain(&[&[10, 11], &[12], &[eos]]);
        let before = rows.clone();
        assert_eq!(settle_mask_rows(&mut rows, &[10, 12], 2, &mask, true), Ok(None));
        assert_eq!(rows, before, "position 4 may stop");
        // The first row has only EOS while EOS is masked: the request cannot continue.
        let mut rows = chain(&[&[eos]]);
        assert_eq!(settle_mask_rows(&mut rows, &[], 0, &mask, true), Err(NO_NEXT_TOKEN));
        let mut rows = chain(&[&[]]);
        assert_eq!(settle_mask_rows(&mut rows, &[], 9, &mask, true), Err(NO_NEXT_TOKEN));
        let mut rows = chain(&[&[10]]);
        assert_eq!(settle_mask_rows(&mut rows, &[], 0, &mask, false), Err(REJECTED_TOKEN));
        // Accepting draft 12 leads to an EOS-only row at position 3: rows 0 and 1 stay as
        // they are (draft 12 included), row 2 allows everything, and the line is cut at 2.
        let mut rows = chain(&[&[10], &[12, 13], &[eos]]);
        assert_eq!(settle_mask_rows(&mut rows, &[10, 12], 1, &mask, true), Ok(Some(2)));
        let r = |j: usize| rows[j * MASK_WORDS..(j + 1) * MASK_WORDS].to_vec();
        assert_eq!((allowed(&r(0)), allowed(&r(1))), (vec![10], vec![12, 13]));
        assert!(r(2).iter().all(|&w| w == u32::MAX));
        // A dead row after the drafts never moves back to the rows before it.
        let mut rows = chain(&[&[10], &[12], &[]]);
        assert_eq!(settle_mask_rows(&mut rows, &[10, 12], 0, &mask, true), Ok(Some(2)));
        assert_eq!((allowed(&rows[..MASK_WORDS]), allowed(&rows[MASK_WORDS..2 * MASK_WORDS])), (vec![10], vec![12]));
        assert!(rows[2 * MASK_WORDS..].iter().all(|&w| w == u32::MAX));
    }

    /// Masks of a grammar that is done after its first token: the first position allows
    /// 5 and the EOS 7, every later one only the EOS.
    struct EndsAfterOne;
    impl ConstraintSource for EndsAfterOne {
        fn rank(&self) -> Box<dyn Constraints> {
            Box::new(EndsAfterOne)
        }
        fn first_mask(&self, _: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String> {
            bitmap.copy_from_slice(&row_of(&[5, 7]));
            Ok(())
        }
    }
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
        let dir = std::env::temp_dir().join(format!("mimo26f-front-dead-mask-{}", std::process::id()));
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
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
        impl ConstraintSource for OnlyEos {
            fn rank(&self) -> Box<dyn Constraints> {
                Box::new(EndsAfterOne)
            }
            fn first_mask(&self, _: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String> {
                bitmap.copy_from_slice(&row_of(&[7]));
                Ok(())
            }
        }
        front.set_constraints(Box::new(OnlyEos));
        assert_eq!(
            front.submit_constrained(request(1), Box::new(()), Box::new(Quiet)),
            Err(Refusal::Invalid("the grammar allows no first token".into()))
        );
        // Such a request took its place in the rotation; one with a rank of its own did not.
        assert_eq!(front.state.lock().unwrap().rotation, 0);
        let unrouted = Submission { routed_rank: None, ..request(1) };
        assert!(matches!(front.submit_constrained(unrouted, Box::new(()), Box::new(Quiet)), Err(Refusal::Invalid(_))));
        assert_eq!(front.state.lock().unwrap().rotation, 1);
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The ranks end a step together. The masks of one rank do not wait for another's, and a
    /// submission does not wait for either: here the masks of ranks 0 and 1 come only once both
    /// ranks compute theirs and a third request, for rank 0, was taken meanwhile.
    #[test]
    fn ranks_compute_their_masks_at_the_same_time_and_submissions_go_on() {
        use std::sync::Condvar;
        #[derive(Clone, Default)]
        struct Meeting(Arc<(Mutex<(usize, bool)>, Condvar)>);
        impl Meeting {
            fn wait(&self, done: impl Fn(&(usize, bool)) -> bool) -> bool {
                let (m, c) = &*self.0;
                let (s, _) = c.wait_timeout_while(m.lock().unwrap(), Duration::from_secs(20), |s| !done(s)).unwrap();
                done(&s)
            }
            fn set(&self, change: impl Fn(&mut (usize, bool))) {
                change(&mut self.0 .0.lock().unwrap());
                self.0 .1.notify_all();
            }
        }
        impl ConstraintSource for Meeting {
            fn rank(&self) -> Box<dyn Constraints> {
                Box::new(self.clone())
            }
            fn first_mask(&self, _: &mut (dyn std::any::Any + Send), bitmap: &mut [u32]) -> Result<(), String> {
                bitmap.copy_from_slice(&row_of(&[5]));
                Ok(())
            }
        }
        impl Constraints for Meeting {
            fn admit(&mut self, _: u64, _: Box<dyn std::any::Any + Send>) -> Result<(), String> {
                Ok(())
            }
            fn step(&mut self, rows: &[ConstraintRow<'_>], bitmap: &mut [u32]) -> Result<Vec<bool>, String> {
                self.set(|s| s.0 += 1);
                if !self.wait(|s| s.0 == 2 && s.1) {
                    return Err("the masks of a rank waited for another rank or held up a submission".into());
                }
                bitmap.copy_from_slice(&row_of(&[6]));
                Ok(vec![true; rows.len()])
            }
            fn release(&mut self, _: u64) {}
        }
        let dir = std::env::temp_dir().join(format!("mimo26f-front-rank-masks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Each rank admits its first request and emits a token for it, which waits on a mask.
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; n=0
while IFS= read -r line; do printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*) n=$((n+1))
    if [ "$n" = 1 ]; then k=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
      printf '{"event":"admitted","keys":[%s]}\n' "$k"
      printf '{"event":"step","epoch":1,"items":[[%s,5,false]],"drafts_of":[[%s,[]]]}\n' "$k" "$k"
    fi;;
  esac
done"#;
        let log = |rank: usize| dir.join(format!("input-{rank}"));
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), log(rank).display().to_string()),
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let meeting = Meeting::default();
        front.set_constraints(Box::new(meeting.clone()));
        let submit = |rank: u8| {
            let request = Submission { input_ids: vec![1; 4], max_new_tokens: 8, routed_rank: Some(rank), ..Submission::default() };
            front.submit_constrained(request, Box::new(()), Box::new(Quiet)).unwrap()
        };
        let keys = [submit(0), submit(1)];
        assert!(meeting.wait(|s| s.0 == 2), "a rank's masks waited for another's: {:?}", front.failure());
        submit(0);
        meeting.set(|s| s.1 = true);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        for (rank, key) in keys.into_iter().enumerate() {
            loop {
                let seen = std::fs::read_to_string(log(rank)).unwrap_or_default();
                let masks: Vec<Value> =
                    seen.lines().filter_map(|l| serde_json::from_str(l).ok()).filter(|v: &Value| v["op"] == "mask").collect();
                if let [mask] = masks.as_slice() {
                    assert_eq!((mask["key"].as_u64(), mask["rows"][0].as_str()), (Some(key), Some(mask_text(&row_of(&[6])).as_str())));
                    break;
                }
                assert!(std::time::Instant::now() < deadline, "rank {rank} got {} masks: {:?}", masks.len(), front.failure());
                std::thread::sleep(Duration::from_millis(20));
            }
        }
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
        let dir = std::env::temp_dir().join(format!("mimo26f-front-failed-{}", std::process::id()));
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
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

    /// A line a worker writes that is not an event fails the group, and the failure names the line.
    #[test]
    fn a_line_that_is_not_an_event_fails_the_group_and_is_named() {
        let dir = std::env::temp_dir().join(format!("mimo26f-front-stray-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":0}\n'; read -r line
printf '[2026-12-10 00:58:00.000] [info] a library note\n'; cat > /dev/null"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"; cat > /dev/null"#;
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
            nccl_library: None,
            eos_token_ids: None,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let request = Submission {
            rid: None,
            input_ids: vec![1; 4],
            max_new_tokens: 2,
            min_new_tokens: 0,
            stop_token_ids: vec![],
            routed_rank: Some(0),
            sampling: None,
            extras: None,
            cache_salt: None,
        };
        let sink = Recorded::default();
        front.submit(request, Box::new(sink.clone())).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while front.healthy() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let failure = front.failure().expect("the stray line fails the group");
        assert!(failure.starts_with("rank 0: worker output: expected `,` or `]` at line 1 column 6"), "{failure}");
        assert!(failure.contains("[2026-12-10 00:58:00.000] [info] a library note"), "{failure}");
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A non-streaming `/generate` with `return_logprob` gets one SGLang response object: the
    /// matched stop id is in `output_ids` with its logprob, the logprobs are the worker's f32
    /// values as exact doubles, `top_logprobs_num` cuts the alternatives, and the worker frame
    /// asks for logprobs on the greedy form.
    #[test]
    fn a_non_streaming_generate_answers_with_sglang_logprobs() {
        let dir = std::env::temp_dir().join(format!("mimo26f-front-generate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":0}\n'
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*)
    k=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
    printf '{"event":"step","epoch":0,"items":[[%s,5,false,[-0.25,[[5,-0.25],[9,-1.5]]]]]}\n' "$k"
    printf '{"event":"step","epoch":1,"items":[[%s,151645,true,"stop",[-0.10000000149011612,[[151645,-0.10000000149011612],[7,-2.5]]]]]}\n' "$k"
    printf '{"event":"retired","keys":[%s]}\n' "$k";;
  esac
done"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"; cat > /dev/null"#;
        let log = dir.join("rank0.log");
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), log.display().to_string()),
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
            nccl_library: None,
            eos_token_ids: Some(vec![151_643, 151_645, 151_672]),
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let server = {
            let (front, stop) = (Arc::clone(&front), Arc::clone(&stop));
            std::thread::spawn(move || front.serve(listener, &stop))
        };
        let body = r#"{"input_ids":[1,2,3],"sampling_params":{"temperature":0,"max_new_tokens":8},"return_logprob":true,"top_logprobs_num":1,"logprob_start_len":-1,"routed_dp_rank":0,"rid":"g-1"}"#;
        let mut conn = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(conn, "POST /generate HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut answer = String::new();
        conn.read_to_string(&mut answer).unwrap();
        let (head, json_text) = answer.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.0 200 OK") && head.contains("Content-Type: application/json"), "{head}");
        let v: Value = serde_json::from_str(json_text).unwrap();
        assert_eq!(v["output_ids"], json!([5, 151_645]));
        let meta = &v["meta_info"];
        assert_eq!(meta["finish_reason"], json!({"type": "stop", "matched": 151_645}));
        assert_eq!((meta["prompt_tokens"].clone(), meta["completion_tokens"].clone()), (json!(3), json!(2)));
        assert_eq!((meta["id"].clone(), meta["dp_rank"].clone()), (json!("g-1"), json!(0)));
        let lp = f64::from(-0.1f32);
        assert_eq!(meta["output_token_logprobs"], json!([[-0.25, 5, null], [lp, 151_645, null]]));
        assert_eq!(meta["output_top_logprobs"], json!([[[-0.25, 5, null]], [[lp, 151_645, null]]]));
        assert!(json_text.contains("-0.10000000149011612"), "exact doubles: {json_text}");
        let frame: Value = serde_json::from_str(std::fs::read_to_string(&log).unwrap().lines().next().unwrap()).unwrap();
        assert_eq!(frame["extras"], json!({"logprobs": 1}));
        assert_eq!(frame["sampling"]["top_k"], json!(1));
        assert_eq!(frame["stop_token_ids"], json!([151_643, 151_645, 151_672]));
        stop.store(true, Ordering::SeqCst);
        server.join().unwrap();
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
        let dir = std::env::temp_dir().join(format!("mimo26f-front-admission-{}", std::process::id()));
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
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

    /// The hold gate in waves: nothing reaches a worker until a wave is complete; then the wave's
    /// submissions go out in registration order, each rank's followed by one `release`; the next
    /// submissions form the next wave; after the last wave they go straight through.
    /// A front end over workers that log their input lines to `dir/input-<rank>`.
    fn logging_front(dir: &std::path::Path, hold: Vec<usize>, by_rid: bool) -> std::sync::Arc<Front> {
        let _ = std::fs::remove_dir_all(dir);
        std::fs::create_dir_all(dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":0}\n' "$RANK"; cat > "$LOG""#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), dir.join(format!("input-{rank}")).display().to_string()),
                ],
                cwd: dir.to_path_buf(),
            })
            .collect();
        let spec = Spec {
            workers,
            sync: dir.join("sync"),
            control: dir.join("control"),
            port: 0,
            active_per_rank: 4,
            resident_tokens: 1 << 20,
            queue_capacity: 32,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: hold,
            hold_by_rid: by_rid,
            dp_routing: Routing::RoundRobin,
            nccl_library: None,
            eos_token_ids: None,
        };
        Front::launch(spec).unwrap().0
    }

    /// The input lines rank `rank` logged: `submit <prompt length>` or the op.
    fn logged(dir: &std::path::Path, rank: usize) -> Vec<String> {
        std::fs::read_to_string(dir.join(format!("input-{rank}")))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .map(|v| match v["op"].as_str() {
                Some("submit") => format!("submit {}", v["input_ids"].as_array().unwrap().len()),
                other => other.unwrap_or("?").to_string(),
            })
            .collect()
    }

    fn routed(len: usize, rank: u8, rid: Option<&str>) -> Submission {
        Submission {
            rid: rid.map(str::to_owned),
            input_ids: vec![1; len],
            max_new_tokens: 4,
            min_new_tokens: 0,
            stop_token_ids: vec![],
            routed_rank: Some(rank),
            sampling: None,
            extras: None,
            cache_salt: None,
        }
    }

    #[test]
    fn the_hold_gate_releases_each_wave_whole() {
        let dir = std::env::temp_dir().join(format!("mimo26f-front-waves-{}", std::process::id()));
        let front = logging_front(&dir, vec![3, 2], false);
        let request = |len: usize, rank: u8| routed(len, rank, None);
        let lines = |rank: usize| logged(&dir, rank);
        let settle = || std::thread::sleep(Duration::from_millis(300));
        // Wave one: three submissions, two on rank 0 and one on rank 1.
        front.submit(request(11, 0), Box::new(Quiet)).unwrap();
        front.submit(request(12, 1), Box::new(Quiet)).unwrap();
        settle();
        assert!(lines(0).is_empty() && lines(1).is_empty(), "held until the wave is complete");
        front.submit(request(13, 0), Box::new(Quiet)).unwrap();
        settle();
        assert_eq!(lines(0), vec!["submit 11", "submit 13", "release"]);
        assert_eq!(lines(1), vec!["submit 12", "release"]);
        assert_eq!(lines(2), vec!["release"], "every rank gets each wave's release");
        // Wave two: two submissions.
        front.submit(request(21, 2), Box::new(Quiet)).unwrap();
        settle();
        assert_eq!(lines(2), vec!["release"]);
        front.submit(request(22, 2), Box::new(Quiet)).unwrap();
        settle();
        assert_eq!(lines(2), vec!["release", "submit 21", "submit 22", "release"]);
        // After the last wave: straight through, no release.
        front.submit(request(31, 3), Box::new(Quiet)).unwrap();
        settle();
        assert_eq!(lines(3), vec!["release", "release", "submit 31"]);
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Round robin as SGLang's data-parallel controller does it: requests take ranks 0, 1, 2, ...
    /// in arrival order whatever the ranks' load; a routed request and a request refused before
    /// dispatch (malformed, too long, a request id in use) leave the rotation alone; a request
    /// refused after it took its place (a full queue, a grammar the service cannot serve) or
    /// cancelled later keeps the place it took.
    #[test]
    fn round_robin_rotation_under_routed_requests_and_refusals() {
        let dir = std::env::temp_dir().join(format!("mimo26f-front-rotation-{}", std::process::id()));
        let front = logging_front(&dir, vec![], false);
        let free = |len: usize, rid: Option<&str>| Submission { routed_rank: None, ..routed(len, 0, rid) };
        let settle = || std::thread::sleep(Duration::from_millis(300));
        // Arrival order; ranks 1 and 2 already hold routed requests, which does not matter.
        front.submit(routed(100, 1, None), Box::new(Quiet)).unwrap();
        front.submit(routed(101, 2, None), Box::new(Quiet)).unwrap();
        for i in 0..10 {
            front.submit(free(10 + i, None), Box::new(Quiet)).unwrap();
            if i == 2 {
                // A routed request between free ones keeps the rotation where it was.
                front.submit(routed(102, 7, None), Box::new(Quiet)).unwrap();
            }
        }
        settle();
        let submits = |rank: usize| logged(&dir, rank).into_iter().filter(|l| l.starts_with("submit")).collect::<Vec<_>>();
        assert_eq!(submits(0), vec!["submit 10", "submit 18"]);
        assert_eq!(submits(1), vec!["submit 100", "submit 11", "submit 19"]);
        assert_eq!(submits(2), vec!["submit 101", "submit 12"]);
        assert_eq!(submits(3), vec!["submit 13"]);
        assert_eq!(submits(7), vec!["submit 102", "submit 17"]);
        // Next in the rotation: rank 2. Refusals before dispatch leave it there.
        let mut malformed = free(30, None);
        malformed.max_new_tokens = 0;
        assert!(matches!(front.submit(malformed, Box::new(Quiet)), Err(Refusal::Invalid(_))));
        assert!(matches!(front.submit(free((1 << 20) + 1, None), Box::new(Quiet)), Err(Refusal::TooLong { .. })));
        front.submit(free(31, Some("taken")), Box::new(Quiet)).unwrap();
        assert!(matches!(front.submit(free(32, Some("taken")), Box::new(Quiet)), Err(Refusal::Invalid(_))));
        // The request named "taken" went to rank 2; a grammar this service cannot serve is refused
        // after routing, so it uses rank 3's place.
        let refused = front.submit_constrained(free(33, None), Box::new(()), Box::new(Quiet));
        assert!(matches!(refused, Err(Refusal::Invalid(_))));
        front.submit(free(34, None), Box::new(Quiet)).unwrap();
        settle();
        assert_eq!(submits(2), vec!["submit 101", "submit 12", "submit 31"]);
        assert_eq!(submits(4), vec!["submit 14", "submit 34"]);
        // Fill the server (capacity 64 here); a full queue refuses after the request took its
        // place (rank 5), and a cancelled request keeps the one it took.
        let held = front.load().requests.iter().sum::<usize>();
        let mut keys = Vec::new();
        for i in held..front.capacity() {
            keys.push(front.submit(free(1000 + i, None), Box::new(Quiet)).unwrap());
        }
        let next = (5 + front.capacity() - held) % RANKS;
        assert_eq!(front.submit(free(40, None), Box::new(Quiet)), Err(Refusal::Busy(QUEUE_FULL.into())));
        front.cancel_request(keys[0]);
        front.submit(free(41, None), Box::new(Quiet)).unwrap();
        settle();
        assert!(submits((next + 1) % RANKS).contains(&"submit 41".to_string()), "the full queue used rank {next}'s place");
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// With `hold_by_rid` a wave goes out in rid order, whatever order it registered in.
    #[test]
    fn hold_by_rid_fixes_the_order_of_a_wave() {
        let dir = std::env::temp_dir().join(format!("mimo26f-front-by-rid-{}", std::process::id()));
        let front = logging_front(&dir, vec![4], true);
        front.submit(routed(13, 0, Some("w-0003")), Box::new(Quiet)).unwrap();
        front.submit(routed(11, 0, Some("w-0001")), Box::new(Quiet)).unwrap();
        front.submit(routed(10, 1, Some("w-0000")), Box::new(Quiet)).unwrap();
        front.submit(routed(12, 0, Some("w-0002")), Box::new(Quiet)).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(logged(&dir, 0), vec!["submit 11", "submit 12", "submit 13", "release"]);
        assert_eq!(logged(&dir, 1), vec!["submit 10", "release"]);
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// testkit stability.ramp (first round): at the advertised capacity (running
    /// slots plus queue) 3,637 of 24,233 requests were refused, because admission counted only
    /// the requests no worker had admitted yet. Workers here never admit: every request but the
    /// first `active_per_rank * 8` waits, and the front end still holds the full capacity; a
    /// cancelled request frees its place at once.
    #[test]
    fn admission_holds_the_running_slots_plus_the_queue() {
        let dir = std::env::temp_dir().join(format!("mimo26f-front-capacity-{}", std::process::id()));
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
            hold_submissions: Vec::new(),
            hold_by_rid: false,
            dp_routing: Routing::RoundRobin,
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
        v["nccl_library"] = json!("/opt/nccl/libnccl.so.2");
        assert!(Spec::parse(&v).unwrap().hold_submissions.is_empty());
        v["hold_submissions"] = json!(0);
        assert!(Spec::parse(&v).unwrap().hold_submissions.is_empty());
        v["hold_submissions"] = json!(64);
        assert_eq!(Spec::parse(&v).unwrap().hold_submissions, vec![64]);
        v["hold_submissions"] = json!([64, 256]);
        assert_eq!(Spec::parse(&v).unwrap().hold_submissions, vec![64, 256]);
        v["hold_submissions"] = json!([64, "x"]);
        assert!(Spec::parse(&v).is_err());
        v.as_object_mut().unwrap().remove("hold_submissions");
        assert!(!Spec::parse(&v).unwrap().hold_by_rid);
        v["hold_by_rid"] = json!(true);
        assert!(Spec::parse(&v).unwrap().hold_by_rid);
        v["hold_by_rid"] = json!(1);
        assert!(Spec::parse(&v).is_err());
        v.as_object_mut().unwrap().remove("hold_by_rid");
        assert_eq!(Spec::parse(&v).unwrap().dp_routing, Routing::RoundRobin);
        v["dp_routing"] = json!("least_load");
        assert_eq!(Spec::parse(&v).unwrap().dp_routing, Routing::LeastLoad);
        v["dp_routing"] = json!("round_robin");
        assert_eq!(Spec::parse(&v).unwrap().dp_routing, Routing::RoundRobin);
        v["dp_routing"] = json!("random");
        assert!(Spec::parse(&v).is_err());
        v.as_object_mut().unwrap().remove("dp_routing");
        v.as_object_mut().unwrap().remove("nccl_library");
        v["active_per_rank"] = json!(33);
        assert!(Spec::parse(&v).is_err());
        v["active_per_rank"] = json!(32);
        v["workers"].as_array_mut().unwrap().pop();
        assert!(Spec::parse(&v).is_err());
    }
}
