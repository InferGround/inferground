//! Front end of the Rust capacity service: HTTP/SSE, request routing, and the
//! eight service-mode rank workers it launches.
//!
//! Behaviour follows the internal Python capacity service (routes, status codes, SSE bytes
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
    /// hands the id to every worker in `HY4_NCCL_COOKIE`. Absent: the workers' configs
    /// carry the id.
    pub nccl_library: Option<PathBuf>,
    /// The model's EOS ids (`generation_config.json`), merged into the stop ids of every
    /// request without `ignore_eos`. Absent: such requests are refused.
    pub eos_token_ids: Option<Vec<u32>>,
    /// Pooled prefill (`serve_launch::Defaults::pooled_prefill`): the front end also creates the
    /// pooled plan's side region next to the step-sync region (`cp_sync::region_path`) and removes
    /// it when it stops. Absent: off.
    pub pooled_prefill: bool,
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
            pooled_prefill: match v.get("pooled_prefill") {
                None => false,
                Some(b) => b.as_bool().ok_or("spec pooled_prefill must be a boolean")?,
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

/// How the refusal of [`refuse_hidden_gpus`] begins (the inferground front prints it after
/// `inferground: error:`, ig-hy4-serve after `HY4_CAPACITY_HTTP_FATAL`).
pub const HIDDEN_GPUS_REFUSAL: &str = "refusing to launch the hy4 workers: this process hides the GPUs";

/// The launch guard of the 2026-11-28 incident: a front end started with the GPUs hidden
/// (`IG_NO_CUDA=1`, or `CUDA_VISIBLE_DEVICES` set to the empty string, as
/// `scripts/hy4/cpu-only.sh` does) starts its workers only when every worker's spec hides them
/// too, with `CUDA_VISIBLE_DEVICES` set to the empty string. The workers do not inherit the
/// launching process's environment (`launch_with` clears it): a spec that names GPUs gives
/// them to the worker (`serve_launch::worker_env` fixes all eight), and a spec that leaves the
/// variable unset lets the worker see every GPU; either way a CUDA context would open outside
/// the broker. `parent` reads a variable of the launching process (`None`: unset); a worker's
/// `CUDA_VISIBLE_DEVICES` is the last value its spec sets (what `Command` applies). The
/// refusal names the first rank whose spec does not hide the GPUs.
pub fn refuse_hidden_gpus(parent: impl Fn(&str) -> Option<String>, workers: &[WorkerSpec]) -> Result<(), String> {
    let mut hidden = Vec::new();
    if parent("IG_NO_CUDA").as_deref() == Some("1") {
        hidden.push("IG_NO_CUDA=1");
    }
    if parent("CUDA_VISIBLE_DEVICES").as_deref() == Some("") {
        hidden.push("CUDA_VISIBLE_DEVICES is set to the empty string");
    }
    if hidden.is_empty() {
        return Ok(());
    }
    let exposed = workers.iter().enumerate().find_map(|(rank, w)| {
        match w.env.iter().rev().find(|(k, _)| k == "CUDA_VISIBLE_DEVICES") {
            Some((_, devices)) if devices.is_empty() => None,
            Some((_, devices)) => {
                Some((rank, format!("sets CUDA_VISIBLE_DEVICES={devices}, which would give it the GPUs anyway")))
            }
            None => Some((
                rank,
                "leaves CUDA_VISIBLE_DEVICES unset, so that worker would see every GPU (the workers do not \
                 inherit this process's environment)"
                    .to_owned(),
            )),
        }
    });
    match exposed {
        None => Ok(()),
        Some((rank, why)) => Err(format!(
            "{HIDDEN_GPUS_REFUSAL} ({}), but the spec of rank {rank}'s worker {why}; with the GPUs hidden, \
             every worker's spec must set CUDA_VISIBLE_DEVICES to the empty string. To serve, start \
             with the GPUs visible (IG_NO_CUDA unset, CUDA_VISIBLE_DEVICES unset or naming them); to \
             check a configuration on the CPU, run `inferground serve --print-config`.",
            hidden.join(" and ")
        )),
    }
}

/// A variable of this process, for [`refuse_hidden_gpus`] (`None`: unset).
fn process_variable(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned())
}

/// A launched front end, every worker's `ready` event, and the worker process ids.
pub type Launched = (Arc<Front>, Vec<Value>, Vec<u32>);

/// Bytes queued for one client connection; `true` ends the response.
type Outgoing = (Vec<u8>, bool);

/// How a request ended (the backend contract's `Finish`).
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

/// Where a request's output goes, outside the HTTP wire of this front end (the backend contract's `EventSink`).
/// Calls come from the rank reader threads; they must not block.
pub trait EventSink: Send {
    /// Tokens of one step for this request, in order.
    fn tokens(&mut self, ids: &[u32], logprobs: Option<&[TokenLogprob]>);
    /// The last call for this request: `completion` tokens were output.
    fn end(&mut self, finish: Finish, prompt_tokens: u32, completion_tokens: u32);
    /// The request was admitted with `tokens` prompt tokens served from the prefix cache
    /// (only called when nonzero, before its first tokens).
    fn cached(&mut self, _tokens: u32) {}
    /// The stop token `token` ends the request (right before `end` with [`Finish::Stop`]),
    /// with its logprob when the request asked for logprobs. It is never in `tokens` nor in
    /// `end`'s count; the backend contract counts it as output (SGLang and vLLM do).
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
/// A constrained request waiting for its next masks: its key, the step's tokens, its drafts,
/// the tokens produced so far and its stop mask.
type WaitingRow = (u64, Vec<u32>, Vec<u32>, u32, StopMask);

pub const MASK_WORDS: usize = (crate::serve_wire::VOCAB as usize).div_ceil(32);

pub(crate) fn mask_text(words: &[u32]) -> String {
    use base64::Engine;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// A request for [`Front::submit`]: already tokenized, stop ids merged (the backend contract's `GenRequest`).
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
    /// The request's image (P6; at most one, [`crate::serve_vision::MAX_IMAGES_PER_REQUEST`]),
    /// sent in the submit frame's `image` object. `None`: a text request, whose frame has no
    /// such key.
    pub image: Option<SubmitImage>,
}

/// The image of a [`Submission`]: where it sits in `input_ids`, its `MmInput.hash` and its
/// resized RGB bytes (`layout.height * layout.width * 3`, row-major HWC), shared with the
/// backend's request rather than copied. Checked again at submission
/// ([`crate::serve_vision::check_image_layout`], the hash form and the byte count): the worker
/// stops on a malformed frame, which fails the whole service.
#[derive(Clone)]
pub struct SubmitImage {
    pub layout: crate::serve_vision::ImageLayout,
    /// Hex sha256 of `H (u32 LE) ‖ W (u32 LE) ‖ rgb`, 64 lowercase digits.
    pub hash: String,
    pub rgb: Arc<Vec<u8>>,
}

impl std::fmt::Debug for SubmitImage {
    // The bytes by count only: an image is up to 12 MiB.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubmitImage")
            .field("layout", &self.layout)
            .field("hash", &self.hash)
            .field("rgb_bytes", &self.rgb.len())
            .finish()
    }
}

/// Whether `image` is one the worker takes with `prompt` (its frame would parse); the client's
/// message when not.
fn check_submit_image(prompt: &[u32], image: &SubmitImage) -> Result<(), String> {
    let l = &image.layout;
    crate::serve_vision::check_image_layout(prompt, l.height, l.width, l.begin, l.end)?;
    if image.hash.len() != 64 || !image.hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return Err("the image hash must be 64 lowercase hex digits".into());
    }
    if image.rgb.len() != l.rgb_bytes() {
        return Err(format!("the image has {} bytes, a {}x{} RGB image has {}", image.rgb.len(), l.width, l.height, l.rgb_bytes()));
    }
    Ok(())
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
        && x.logit_bias.iter().all(|&(t, b)| t < crate::serve_wire::VOCAB && b.is_finite())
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
    let image = r.image.as_ref().map_or(0, |i| IMAGE + base64(i.rgb.len()));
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
            Some([t, x]) => Ok((t.as_u64().filter(|&t| t < u64::from(crate::serve_wire::VOCAB)).ok_or_else(bad)? as u32, x.as_f64().ok_or_else(bad)? as f32)),
            _ => Err(bad()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(TokenLogprob { logprob: lp.as_f64().ok_or_else(bad)? as f32, top })
}

/// Why a submission was refused (the backend contract's `Reject`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Retry later (queue full, stopping, failed group): 503 / 429.
    Busy(String),
    /// Malformed or conflicting request: 400.
    Invalid(String),
    /// Prompt plus output exceed what one rank holds.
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

/// Per-rank load for routing (the backend contract's `LoadSnapshot`).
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
}

/// How [`Front::flush_cache`] begins a refusal while requests are in flight: the serving
/// seam's `FLUSH_BUSY_PREFIX` (hy4-serve checks that the two agree), on which the front end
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
    /// Admissions whose host hit was not loaded back: every load-back slot busy, or no device
    /// room after the backups in flight landed.
    pub load_back_no_slot: u64,
    pub load_back_no_room: u64,
    /// Host-hit tokens of those admissions (the host tier held them; the request recomputed them).
    pub load_back_skipped_tokens: u64,
    /// Load-backs short of device room that waited for backups in flight to land, the time
    /// they waited (ns), the longest wait (ns) and the waits of 100 ms or more.
    pub load_back_backup_waits: u64,
    pub load_back_backup_wait_ns: u64,
    pub load_back_backup_wait_max_ns: u64,
    pub load_back_backup_slow_waits: u64,
    /// The rank's host tier: the bytes the launch planned, the bytes pinned (less when a size
    /// failed and a smaller one was pinned, 0 when the tier is off) and the pinning's time.
    pub host_planned_bytes: u64,
    pub host_pinned_bytes: u64,
    pub host_pin_ms: u64,
}

/// A rank's `tiers` event (capacity_service.rs's protocol) as its counters.
pub(crate) fn tier_counters_of(v: &Value) -> Result<TierCounters, String> {
    let n = |k: &str| v[k].as_u64().ok_or_else(|| format!("tiers event without {k}"));
    Ok(TierCounters {
        host: v["host"].as_bool() == Some(true),
        disk: v["disk"].as_bool() == Some(true),
        host_hit_tokens: n("host_hit_tokens")?,
        host_backup_tokens: n("host_backup_tokens")?,
        disk_prefetched_tokens: n("disk_prefetched_tokens")?,
        disk_prefetch_unfulfilled_tokens: n("disk_prefetch_unfulfilled_tokens")?,
        disk_backup_pages: n("disk_backup_pages")?,
        host_load_slot_full: n("host_load_slot_full")?,
        load_back_no_slot: n("load_back_no_slot")?,
        load_back_no_room: n("load_back_no_room")?,
        load_back_skipped_tokens: n("load_back_skipped_tokens")?,
        load_back_backup_waits: n("load_back_backup_waits")?,
        load_back_backup_wait_ns: n("load_back_backup_wait_ns")?,
        load_back_backup_wait_max_ns: n("load_back_backup_wait_max_ns")?,
        load_back_backup_slow_waits: n("load_back_backup_slow_waits")?,
        host_planned_bytes: n("host_planned_bytes")?,
        host_pinned_bytes: n("host_pinned_bytes")?,
        host_pin_ms: n("host_pin_ms")?,
    })
}

/// The start-up line of the host tier, once every rank sent its first `tiers` event: what the
/// ranks pinned together, per rank, the longest pin, and the ranks that pinned less than
/// planned (a size that failed to pin is retried smaller, then the rank runs without the tier).
pub(crate) fn host_tier_summary(tiers: &[TierCounters]) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    let gib = |b: u64| format!("{:.1} GiB", b as f64 / GIB);
    let planned = tiers.iter().map(|t| t.host_planned_bytes).max().unwrap_or(0);
    if planned == 0 {
        return "HY4_HOST_TIER off: no host tier size".to_string();
    }
    let pinned: u64 = tiers.iter().map(|t| t.host_pinned_bytes).sum();
    let longest = tiers.iter().map(|t| t.host_pin_ms).max().unwrap_or(0);
    let short: Vec<String> = tiers
        .iter()
        .enumerate()
        .filter(|(_, t)| t.host_pinned_bytes < t.host_planned_bytes)
        .map(|(rank, t)| format!("rank {rank} {} of {}", gib(t.host_pinned_bytes), gib(t.host_planned_bytes)))
        .collect();
    let below = if short.is_empty() { "none".to_string() } else { short.join(", ") };
    format!(
        "HY4_HOST_TIER pinned {} of host memory over {} ranks ({} planned per rank), longest pin {:.1} s; below the plan: {below}",
        gib(pinned),
        tiers.len(),
        gib(planned),
        longest as f64 / 1000.0
    )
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
    stopped: [bool; RANKS],
    /// Per rank: its output reader has ended (stopped event, end of output or a failure).
    readers_done: [bool; RANKS],
    /// The lines of the last `stop` about ranks that did not stop by themselves.
    stop_report: Vec<String>,
    /// Per rank: the answer to the last `flush` frame (tokens dropped, or busy).
    flushed: [Option<Result<u64, String>>; RANKS],
    /// Per rank: the cache tiers' counters from its last `tiers` event.
    tiers: [TierCounters; RANKS],
    /// Per rank: its first `tiers` event arrived (the host tier line is logged once all did).
    tiers_seen: [bool; RANKS],
    /// Submissions withheld by `hold_submissions`, in registration order.
    held: Vec<(usize, Value)>,
    released: bool,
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
    /// Refused before anything is created or started when this process hides the GPUs and
    /// a worker's spec does not hide them too ([`refuse_hidden_gpus`]).
    pub fn launch_with(
        spec: Spec,
        spawn: impl FnMut(usize, &mut Command) -> std::io::Result<Child>,
    ) -> Result<Launched, String> {
        Self::launch_from(spec, process_variable, spawn)
    }

    /// As [`Self::launch_with`], with this process's variables read through `parent` (the
    /// tests hide the GPUs there, not in the process environment).
    fn launch_from(
        spec: Spec,
        parent: impl Fn(&str) -> Option<String>,
        mut spawn: impl FnMut(usize, &mut Command) -> std::io::Result<Child>,
    ) -> Result<Launched, String> {
        // First of all: no control directory, step-sync region, NCCL bootstrap or worker
        // while the GPUs are hidden from this process but not from its workers.
        refuse_hidden_gpus(parent, &spec.workers)?;
        std::fs::create_dir_all(&spec.control).map_err(|e| e.to_string())?;
        crate::serve_sync::create(&spec.sync).map_err(|e| format!("step sync region: {e}"))?;
        if spec.pooled_prefill {
            let region = crate::cp_sync::region_path(&spec.sync);
            if let Err(e) = crate::cp_sync::create(&region) {
                let _ = std::fs::remove_file(&spec.sync);
                return Err(format!("pooled prefill region: {e}"));
            }
        }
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
                .envs(cookie.iter().map(|c| ("HY4_NCCL_COOKIE", c)))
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
                .name(format!("hy4-front-rank-{rank}"))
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

    fn read_worker(&self, rank: usize, output: BufReader<std::process::ChildStdout>, ready: Sender<(usize, Result<Value, String>)>) {
        self.read_worker_lines(rank, output, ready);
        self.state.lock().unwrap().readers_done[rank] = true;
    }

    fn read_worker_lines(&self, rank: usize, mut output: BufReader<std::process::ChildStdout>, ready: Sender<(usize, Result<Value, String>)>) {
        let mut trace = std::fs::File::create(self.spec.control.join(format!("actor-{rank}.jsonl"))).ok();
        let mut first = true;
        loop {
            let mut line = Vec::new();
            let result = match output.read_until(b'\n', &mut line) {
                Ok(0) => Err("worker closed its output".to_string()),
                Ok(_) => serde_json::from_slice::<Value>(&line).map_err(|e| format!("worker output: {e}; the line: {}", line_preview(&line))),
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
                    // A rank that ends during shutdown is not a group failure: `stop` has already
                    // cancelled every request, and it reports the ranks that did not stop by
                    // themselves (vLLM's worker monitor likewise ignores deaths once its executor
                    // is shutting down, vllm/v1/executor/multiproc_executor.py).
                    let quiet = {
                        let s = self.state.lock().unwrap();
                        s.stopped[rank] || s.stopping
                    };
                    if !quiet {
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
            }
            Some("step") => {
                if let Some(used) = v.get("kv_used").and_then(Value::as_u64) {
                    s.kv_used[rank] = used;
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
                            t.as_u64().filter(|&t| t < u64::from(crate::serve_wire::VOCAB)).ok_or("bad token")? as u32,
                            d.as_bool().ok_or("bad done")?,
                            false,
                        ),
                        Some([k, t, d, lp @ Value::Array(_)]) => {
                            logprob = Some(parse_logprob(lp)?);
                            (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().filter(|&t| t < u64::from(crate::serve_wire::VOCAB)).ok_or("bad token")? as u32,
                                d.as_bool().ok_or("bad done")?,
                                false,
                            )
                        }
                        Some([k, t, Value::Bool(true), r]) if r == "stop" => (
                            k.as_u64().ok_or("bad key")?,
                            t.as_u64().filter(|&t| t < u64::from(crate::serve_wire::VOCAB)).ok_or("bad token")? as u32,
                            true,
                            true,
                        ),
                        Some([k, t, Value::Bool(true), r, lp @ Value::Array(_)]) if r == "stop" => {
                            logprob = Some(parse_logprob(lp)?);
                            (
                                k.as_u64().ok_or("bad key")?,
                                t.as_u64().filter(|&t| t < u64::from(crate::serve_wire::VOCAB)).ok_or("bad token")? as u32,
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
                            let bytes = if stop {
                                channel.stop(rank as u8, token)
                            } else {
                                channel.token_with_logprob(rank as u8, token, logprob.as_ref(), done)
                            };
                            let _ = sink.send((bytes, done));
                        }
                        Output::Events(sink) => {
                            // Tokens of one step for one request arrive as consecutive items.
                            if !stop {
                                sink.tokens(&[token], logprob.as_ref().map(std::slice::from_ref));
                            } else {
                                // Not output as a token; the backend contract counts it.
                                sink.stop_token(token, logprob.as_ref());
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
                let mut waiting_rows: Vec<WaitingRow> = Vec::new();
                if let Some(waiting) = v.get("drafts_of") {
                    for entry in waiting.as_array().ok_or("bad drafts_of")? {
                        let (key, drafts) = match entry.as_array().map(Vec::as_slice) {
                            Some([k, d]) => (
                                k.as_u64().ok_or("bad key")?,
                                d.as_array()
                                    .ok_or("bad drafts")?
                                    .iter()
                                    .map(|t| t.as_u64().filter(|&t| t < u64::from(crate::serve_wire::VOCAB)).map(|t| t as u32).ok_or("bad draft"))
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
                for frame in frames {
                    self.send(rank, &frame)?;
                }
                return Ok(());
            }
            Some("stopped") => s.stopped[rank] = true,
            Some("tiers") => {
                s.tiers[rank] = tier_counters_of(v)?;
                if !s.tiers_seen[rank] {
                    s.tiers_seen[rank] = true;
                    if s.tiers_seen.iter().all(|&seen| seen) {
                        eprintln!("{}", host_tier_summary(&s.tiers));
                    }
                }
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
            eprintln!("HY4_CAPACITY_FRONT_FAILURE {reason}");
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
        let mut killed = [false; RANKS];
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
                        killed[rank] = true;
                        exits[rank] = child.wait().ok().and_then(|s| s.code());
                        break;
                    }
                }
            }
        }
        drop(children);
        // Every worker is gone, so each reader is at the end of its output: let them read the
        // last lines (a `stopped` event) before telling which ranks did not stop by themselves.
        let readers = Instant::now() + READERS_AFTER_STOP;
        while !self.state.lock().unwrap().readers_done.iter().all(|&d| d) && Instant::now() < readers {
            std::thread::sleep(Duration::from_millis(5));
        }
        {
            let mut s = self.state.lock().unwrap();
            let report = stop_report(&s.stopped, &killed, &exits, wait);
            for line in &report {
                eprintln!("{line}");
            }
            s.stop_report = report;
        }
        let _ = std::fs::remove_file(&self.spec.sync);
        if self.spec.pooled_prefill {
            let _ = std::fs::remove_file(crate::cp_sync::region_path(&self.spec.sync));
        }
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
                        .name("hy4-front-http".into())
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
        let logprobs = request.logprobs;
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
            // The standalone HTTP path (`serve_wire`) carries no image.
            image: None,
        };
        let key = self
            .submit_output(submission, None, |rid| Output::Wire {
                channel: Channel::with_logprobs(Some(rid), prompt, logprobs),
                sink: tx,
            })
            .map_err(|refusal| match refusal {
                Refusal::Busy(m) if m == QUEUE_FULL => (429, m),
                Refusal::Busy(m) => (503, m),
                Refusal::Invalid(m) => (400, m),
                Refusal::TooLong { .. } => (429, NOT_RESIDENT.to_string()),
            })?;
        Ok((key, rx))
    }

    /// Submit a request whose output goes to `sink` (the backend contract's `submit`): non-blocking; the key
    /// names it for [`Self::cancel_request`].
    pub fn submit(&self, submission: Submission, sink: Box<dyn EventSink>) -> Result<u64, Refusal> {
        self.submit_output(submission, None, |_| Output::Events(sink))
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

    /// Every rank's cache-tier counters (from their last `tiers` events).
    pub fn tier_counters(&self) -> [TierCounters; RANKS] {
        self.state.lock().unwrap().tiers
    }

    /// The KV pool of one rank, in tokens, as launched.
    pub fn resident_tokens(&self) -> u64 {
        self.spec.resident_tokens
    }

    /// Per-rank requests and reservations (the backend contract's `load`).
    pub fn load(&self) -> Load {
        let s = self.state.lock().unwrap();
        // A rank's figure is of its last step: with no request admitted there none holds a page.
        let kv_used = std::array::from_fn(|rank| if s.running[rank] == 0 { 0 } else { s.kv_used[rank] });
        Load { requests: s.count, reserved: s.reserved, running: s.running, kv_used, lookups: s.lookups, pending: s.pending }
    }

    /// The group failure, if any (the backend contract's `health`).
    pub fn failure(&self) -> Option<String> {
        self.state.lock().unwrap().failure.clone()
    }

    /// Whether the service takes one more request now.
    fn accepting(&self, s: &State) -> Result<(), Refusal> {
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
        Ok(())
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
        if let Some(image) = &request.image {
            check_submit_image(&request.input_ids, image).map_err(Refusal::Invalid)?;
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
            return Err(Refusal::TooLong { max: self.spec.resident_tokens });
        }
        // A constrained request's first mask, before any lock: no rank's event waits for it. A
        // service that takes no more requests does not compute it.
        let constraints = match grammar {
            None => None,
            Some(mut matcher) => {
                self.accepting(&self.state.lock().unwrap())?;
                let c = self.constraints().ok_or_else(|| Refusal::Invalid("This service has no constrained decoding".into()))?;
                let mut words = vec![0u32; MASK_WORDS];
                c.source.first_mask(&mut *matcher, &mut words).map_err(Refusal::Invalid)?;
                if !settle_dead_rows(&mut words, &[], 0, &stop_mask) {
                    return Err(Refusal::Invalid("the grammar allows no first token".into()));
                }
                first_mask = Some(mask_text(&words));
                Some((c, matcher))
            }
        };
        let (key, rank) = {
            let mut s = self.state.lock().unwrap();
            self.accepting(&s)?;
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
            // The matcher is there before the rank can name the request.
            if let Some((c, matcher)) = constraints {
                c.ranks[usize::from(rank)].arriving.lock().unwrap().push((key, matcher));
            }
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
        // Built outside the state lock: the base64 of the largest image is 16 MiB.
        if let Some(image) = &request.image {
            frame["image"] = crate::serve_vision::image_frame(&image.layout, &image.hash, &image.rgb);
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

const SSE_HEADERS: &[u8] = b"HTTP/1.0 200 OK\r\nServer: ig-hy4-serve\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";

fn empty_response(code: u16, reason: &str) -> Vec<u8> {
    format!("HTTP/1.0 {code} {reason}\r\nServer: ig-hy4-serve\r\nContent-Length: 0\r\n\r\n").into_bytes()
}

/// Like Python's `send_error`: the message in the status line and a short HTML body.
fn error_response(code: u16, message: &str) -> Vec<u8> {
    let reason: String = message.chars().filter(|c| !c.is_control()).collect();
    let body = format!("<html><body><h1>Error response</h1><p>Error code: {code}</p><p>Message: {reason}.</p></body></html>\n");
    format!(
        "HTTP/1.0 {code} {reason}\r\nServer: ig-hy4-serve\r\nConnection: close\r\nContent-Type: text/html;charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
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

/// The first 512 characters of a worker's output line that is not a protocol message (another
/// library writing to the worker's standard output), escaped, for the start's error.
fn line_preview(line: &[u8]) -> String {
    let text = String::from_utf8_lossy(line);
    let text = text.trim_end_matches(['\n', '\r']);
    format!("{:?}", text.chars().take(512).collect::<String>())
}

/// How long `stop` waits, after every worker is gone, for the output readers to finish.
const READERS_AFTER_STOP: Duration = Duration::from_secs(2);

/// The `stop` lines about ranks that sent no `stopped` event: killed after `wait`, or ended by
/// themselves with an exit code or a signal (vLLM's executor shutdown likewise logs the
/// workers it has to terminate after its grace period). Empty when every rank stopped.
fn stop_report(stopped: &[bool; RANKS], killed: &[bool; RANKS], exits: &[Option<i32>], wait: Duration) -> Vec<String> {
    (0..RANKS)
        .filter(|&rank| !stopped[rank])
        .map(|rank| {
            let how = match (killed[rank], exits.get(rank).copied().flatten()) {
                (true, _) => format!("still running {} ms after the stop request; killed", wait.as_millis()),
                (false, Some(code)) => format!("exited with code {code}"),
                (false, None) => "ended by a signal".to_string(),
            };
            format!("HY4_CAPACITY_FRONT_STOP rank {rank}: no stopped event; {how}")
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_line_that_is_not_a_message_is_shown_in_the_error() {
        assert_eq!(line_preview(b"host:1:2 [1] NCCL WARN x\n"), "\"host:1:2 [1] NCCL WARN x\"");
        let long = vec![b'a'; 2_000];
        assert_eq!(line_preview(&long).len(), 512 + 2);
        assert_eq!(line_preview(b"\x1b[0m\xff"), "\"\\u{1b}[0m\u{fffd}\"");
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
        let eos = 120_025;
        let masked = StopMask { min_new: 3, stops: vec![eos, 120_020] };
        assert!(!masked.admits(&row_of(&[]), 5));
        assert!(!StopMask::default().admits(&row_of(&[]), 0));
        assert!(!masked.admits(&row_of(&[eos]), 2));
        assert!(!masked.admits(&row_of(&[eos, 120_020]), 0));
        assert!(masked.admits(&row_of(&[eos]), 3), "from min_new_tokens on the stop ids are sampled");
        assert!(masked.admits(&row_of(&[eos, 31]), 0));
        assert!(StopMask::default().admits(&row_of(&[eos]), 0));
    }

    /// A dead first row ends the request; a dead row after a draft turns that draft
    /// illegal in the row before (the device rejects it and draws there) and frees the
    /// unused rows after it, cascading back while rows die.
    #[test]
    fn dead_rows_end_the_request_only_when_the_first_row_is_dead() {
        let eos = 120_025;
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
    /// request whose first row is already dead is refused at submission. The same with the
    /// worker's optional fields of a step with constrained requests on the step event
    /// ("masks_in", "mask_wait": capacity_service.rs's protocol), which the front end reads
    /// past.
    #[test]
    fn a_grammar_without_an_admissible_token_ends_only_its_request() {
        dead_mask_case("plain", "");
        dead_mask_case("mask-fields", r#","masks_in":[[1,0,1000]],"mask_wait":[1500000,0]"#);
    }

    fn dead_mask_case(tag: &str, step_fields: &str) {
        let dir = std::env::temp_dir().join(format!("hy4-front-dead-mask-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Rank 0 admits its two requests and emits token 5 for both, both waiting on masks.
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'; keys=""; n=0
while IFS= read -r line; do printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*)
    keys="$keys $(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')"; n=$((n+1))
    if [ "$n" = 2 ]; then set -- $keys
      printf '{"event":"admitted","keys":[%s,%s]}\n' "$1" "$2"
      printf '{"event":"step","epoch":1,"items":[[%s,5,false],[%s,5,false]],"drafts_of":[[%s,[]],[%s,[]]]STEP_FIELDS}\n' "$1" "$2" "$1" "$2"
    fi;;
  esac
done"#
            .replace("STEP_FIELDS", step_fields);
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0.as_str() } else { others }.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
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
            pooled_prefill: false,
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
            image: None,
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
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a request's sink saw: its tokens, their logprob entries, the stop token (with
    /// whether it had a logprob and its top count) and the end with its count.
    type Seen = (Vec<u32>, usize, Vec<(u32, Option<usize>)>, Vec<(Finish, u32)>);
    #[derive(Clone, Default)]
    struct Counted(Arc<Mutex<Seen>>);
    impl EventSink for Counted {
        fn tokens(&mut self, tokens: &[u32], logprobs: Option<&[TokenLogprob]>) {
            let mut g = self.0.lock().unwrap();
            g.0.extend_from_slice(tokens);
            g.1 += logprobs.map_or(0, <[TokenLogprob]>::len);
        }
        fn stop_token(&mut self, token: u32, logprob: Option<&TokenLogprob>) {
            self.0.lock().unwrap().2.push((token, logprob.map(|v| v.top.len())));
        }
        fn end(&mut self, finish: Finish, _: u32, completion: u32) {
            self.0.lock().unwrap().3.push((finish, completion));
        }
    }

    /// The stop token that ends a request reaches the sink once, right before the end, with
    /// its logprob when the worker sent one (its top included), never as a token nor in the
    /// end's count: the EOS after a token in one multi-token step, a `stop_token_ids` id
    /// without logprobs (the worker's item has none), a constrained request ending at the
    /// EOS its grammar allows, and a request stopping at its first token. With the stop token
    /// counted, a request with logprobs has as many entries as output tokens.
    #[test]
    fn the_stop_token_reaches_the_sink_with_its_logprob() {
        let dir = std::env::temp_dir().join(format!("hy4-front-stop-token-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'; keys=""; n=0
while IFS= read -r line; do
  case "$line" in *'"op":"submit"'*)
    keys="$keys $(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')"; n=$((n+1))
    if [ "$n" = 4 ]; then set -- $keys
      printf '{"event":"admitted","keys":[%s,%s,%s,%s]}\n' "$1" "$2" "$3" "$4"
      L='[-0.25,[[5,-0.25],[7,-1.5]]]'; S='[-0.5,[[7,-0.5],[5,-2.0]]]'
      printf '{"event":"step","epoch":1,"items":[[%s,5,false,%s],[%s,7,true,"stop",%s],[%s,4,false],[%s,9,true,"stop"],[%s,5,false,%s],[%s,7,true,"stop",%s],[%s,7,true,"stop",%s]]}\n' \
        "$1" "$L" "$1" "$S" "$2" "$2" "$3" "$L" "$3" "$S" "$4" "$S"
      printf '{"event":"retired","keys":[%s,%s,%s,%s]}\n' "$1" "$2" "$3" "$4"
    fi;;
  esac
done"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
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
            eos_token_ids: Some(vec![7]),
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        front.set_constraints(Box::new(EndsAfterOne));
        let request = |stop_token_ids: Vec<u32>| Submission {
            rid: None,
            input_ids: vec![1; 4],
            max_new_tokens: 8,
            min_new_tokens: 0,
            stop_token_ids,
            routed_rank: Some(0),
            sampling: None,
            extras: None,
            cache_salt: None,
            image: None,
        };
        let sinks: Vec<Counted> = (0..4).map(|_| Counted::default()).collect();
        front.submit(request(vec![]), Box::new(sinks[0].clone())).unwrap();
        front.submit(request(vec![9]), Box::new(sinks[1].clone())).unwrap();
        front.submit_constrained(request(vec![]), Box::new(()), Box::new(sinks[2].clone())).unwrap();
        front.submit(request(vec![]), Box::new(sinks[3].clone())).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while sinks.iter().any(|s| s.0.lock().unwrap().3.is_empty()) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(front.healthy(), "{:?}", front.failure());
        let seen: Vec<_> = sinks.iter().map(|s| s.0.lock().unwrap().clone()).collect();
        // EOS after a token in the same step, with logprobs (top of two).
        assert_eq!(seen[0], (vec![5], 1, vec![(7, Some(2))], vec![(Finish::Stop(7), 1)]));
        // A stop_token_ids id, no logprobs.
        assert_eq!(seen[1], (vec![4], 0, vec![(9, None)], vec![(Finish::Stop(9), 1)]));
        // Constrained: ends at the EOS its grammar allows, as the plain one.
        assert_eq!(seen[2], (vec![5], 1, vec![(7, Some(2))], vec![(Finish::Stop(7), 1)]));
        // The stop token as the first token: no token, its logprob only.
        assert_eq!(seen[3], (vec![], 0, vec![(7, Some(2))], vec![(Finish::Stop(7), 0)]));
        // Counted as the backend contract counts it: logprob entries = completion tokens.
        for s in [&seen[0], &seen[2], &seen[3]] {
            let (finish, completion) = &s.3[0];
            assert!(matches!(finish, Finish::Stop(_)));
            assert_eq!(s.1 + s.2.iter().filter(|x| x.1.is_some()).count(), *completion as usize + 1);
        }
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
        let dir = std::env::temp_dir().join(format!("hy4-front-rank-masks-{}", std::process::id()));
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
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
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
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
            pooled_prefill: false,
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
        let dir = std::env::temp_dir().join(format!("hy4-front-failed-{}", std::process::id()));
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
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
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
            pooled_prefill: false,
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
            image: None,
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

    /// Variant c: `/generate` with `return_logprob` asks the worker for the logprobs
    /// (`extras.logprobs`, here 2) and passes its per-token values through in SGLang's
    /// `meta_info` fields; a request without it keeps the earlier frame and bytes.
    #[test]
    fn generate_passes_the_workers_logprobs_through() {
        let dir = std::env::temp_dir().join(format!("hy4-front-logprobs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rank0 = r#"printf '{"event":"ready","rank":0,"reservation_extra":4}\n'
while IFS= read -r line; do printf '%s\n' "$line" >> "$LOG"
  case "$line" in *'"op":"submit"'*)
    key=$(printf '%s' "$line" | sed -n 's/.*"key":\([0-9]*\).*/\1/p')
    printf '{"event":"admitted","keys":[%s]}\n' "$key"
    case "$line" in
      *'"logprobs"'*) printf '{"event":"step","epoch":1,"items":[[%s,9,false,[-0.5,[[9,-0.5],[3,-1.25]]]]]}\n' "$key"
        printf '{"event":"step","epoch":2,"items":[[%s,4,true,[-0.25,[[4,-0.25],[8,-2.0]]]]]}\n' "$key";;
      *) printf '{"event":"step","epoch":1,"items":[[%s,9,true]]}\n' "$key";;
    esac
    printf '{"event":"retired","keys":[%s]}\n' "$key";;
  esac
done"#;
        let others = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), if rank == 0 { rank0 } else { others }.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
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
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        let events = |body: &str| -> String {
            let (_, rx) = front.generate(body.as_bytes()).unwrap();
            let mut text = String::new();
            loop {
                let (bytes, done) = rx.recv_timeout(Duration::from_secs(20)).unwrap();
                text.push_str(std::str::from_utf8(&bytes).unwrap());
                if done {
                    break text;
                }
            }
        };
        let with = events(
            r#"{"rid":"a","input_ids":[1,2],"stream":true,"return_logprob":true,"top_logprobs_num":2,"routed_dp_rank":0,
                "sampling_params":{"max_new_tokens":2,"temperature":0,"ignore_eos":true}}"#,
        );
        assert_eq!(
            with,
            "data: {\"output_ids\":[9],\"meta_info\":{\"dp_rank\":0,\"completion_tokens\":1,\"prompt_tokens\":2,\"id\":\"a\",\
             \"input_token_logprobs\":[],\"output_token_logprobs\":[[-0.5,9,null]],\"output_token_logprobs_length\":1,\
             \"input_top_logprobs\":[],\"output_top_logprobs\":[[[-0.5,9,null],[-1.25,3,null]]]}}\n\n\
             data: {\"output_ids\":[9,4],\"meta_info\":{\"dp_rank\":0,\"completion_tokens\":2,\"prompt_tokens\":2,\"id\":\"a\",\
             \"input_token_logprobs\":[],\"output_token_logprobs\":[[-0.5,9,null],[-0.25,4,null]],\"output_token_logprobs_length\":2,\
             \"input_top_logprobs\":[],\"output_top_logprobs\":[[[-0.5,9,null],[-1.25,3,null]],[[-0.25,4,null],[-2.0,8,null]]]}}\n\n\
             data: [DONE]\n\n"
        );
        let without = events(
            r#"{"rid":"b","input_ids":[1,2],"stream":true,"routed_dp_rank":0,"sampling_params":{"max_new_tokens":1,"temperature":0,"ignore_eos":true}}"#,
        );
        assert_eq!(
            without,
            "data: {\"output_ids\":[9],\"meta_info\":{\"dp_rank\":0,\"completion_tokens\":1,\"prompt_tokens\":2,\"id\":\"b\"}}\n\ndata: [DONE]\n\n"
        );
        let submits: Vec<Value> = std::fs::read_to_string(dir.join("input-0"))
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str(l).ok())
            .filter(|v: &Value| v["op"] == "submit")
            .collect();
        assert_eq!(submits.len(), 2);
        assert_eq!(submits[0]["extras"], json!({"logprobs": 2}));
        assert!(submits[1].get("extras").is_none());
        let refused = front.generate(br#"{"input_ids":[1],"stream":true,"return_logprob":true,"top_logprobs_num":21,"sampling_params":{"max_new_tokens":1,"ignore_eos":true}}"#);
        assert_eq!(refused.map(|_| ()), Err((400, "top_logprobs_num must be an integer in [0, 20]".to_string())));
        assert!(front.healthy(), "{:?}", front.failure());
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
        let dir = std::env::temp_dir().join(format!("hy4-front-admission-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > "$LOG""#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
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
            pooled_prefill: false,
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
            image: None,
        };
        let request = |prompt: usize| salted(prompt, None);
        assert_eq!(crate::serve_scheduler::reservation(8190, 1024), 9216);
        assert_eq!(front.submit(request(8190), Box::new(Quiet)), Err(Refusal::TooLong { max: 9216 }));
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

    /// P6: a submission's image travels in its submit frame's `image` object, which the worker's
    /// reading (`serve_vision::parse_image_frame`) takes against the frame's own prompt; a text
    /// submission's frame is the one it was before images (no `image` key); an image that does not
    /// fit its prompt is refused before any frame, so no worker stops on it. The directory has a
    /// fixed name and is rewritten on every run (each worker's log is truncated when it starts).
    #[test]
    fn an_image_reaches_its_rank_in_the_submit_frame_and_a_text_request_carries_none() {
        use crate::mrope::{IMAGE_END, IMAGE_PAD, IMAGE_START};
        use crate::serve_vision::{parse_image_frame, ImageLayout};
        let dir = std::env::temp_dir().join("hy4-front-vision").join("submit-frame");
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > "$LOG""#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
                    ("LOG".into(), dir.join(format!("input-{rank}")).display().to_string()),
                ],
                cwd: dir.clone(),
            })
            .collect();
        let spec = Spec {
            workers,
            // The front end creates the region anew and removes it when it stops.
            sync: dir.join(format!("sync-{}", std::process::id())),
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
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        // 64 x 96 RGB (24 patches): 2 rows of 4 pads (3 merged columns and the newline column).
        let (height, width) = (64u32, 96u32);
        let mut ids = vec![7, 8, IMAGE_START];
        ids.extend(std::iter::repeat_n(IMAGE_PAD, 8));
        ids.extend([IMAGE_END, 9]);
        let layout = ImageLayout { height, width, begin: 2, end: 12 };
        let rgb: Vec<u8> = (0..layout.rgb_bytes()).map(|i| (i * 7 % 251) as u8).collect();
        let mut hashed = height.to_le_bytes().to_vec();
        hashed.extend_from_slice(&width.to_le_bytes());
        hashed.extend_from_slice(&rgb);
        let image = SubmitImage { layout, hash: crate::mtp_head::sha256_hex(&hashed), rgb: Arc::new(rgb) };
        let request = |input_ids: Vec<u32>, image: Option<SubmitImage>| Submission {
            input_ids,
            max_new_tokens: 4,
            routed_rank: Some(3),
            image,
            ..Submission::default()
        };
        front.submit(request(ids.clone(), Some(image.clone())), Box::new(Quiet)).unwrap();
        front.submit(request(vec![1; 16], None), Box::new(Quiet)).unwrap();
        // Refused before any frame, each with its reason: a range the prompt does not frame, the
        // image of a text prompt, bytes of another size, a hash of another form.
        let refused = |input_ids: Vec<u32>, image: SubmitImage| match front.submit(request(input_ids, Some(image)), Box::new(Quiet)) {
            Err(Refusal::Invalid(m)) => m,
            other => panic!("{other:?}"),
        };
        let moved = SubmitImage { layout: ImageLayout { begin: 3, ..layout }, ..image.clone() };
        assert!(refused(ids.clone(), moved).contains("is not the image start token"));
        assert!(refused(vec![1; 16], image.clone()).contains("is not the image start token"));
        let short = SubmitImage { rgb: Arc::new(vec![0; layout.rgb_bytes() - 1]), ..image.clone() };
        assert!(refused(ids.clone(), short).contains("bytes"));
        let upper = SubmitImage { hash: image.hash.to_ascii_uppercase(), ..image.clone() };
        assert!(refused(ids.clone(), upper).contains("hash"));
        assert!(front.healthy(), "{:?}", front.failure());
        front.stop(Duration::from_millis(500));
        let frames: Vec<Value> = std::fs::read_to_string(dir.join("input-3"))
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|v| v["op"] == "submit")
            .collect();
        assert_eq!(frames.len(), 2, "{frames:?}");
        let with = frames.iter().find(|f| f.get("image").is_some()).expect("the image request's frame");
        let prompt: Vec<u32> = with["input_ids"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
        assert_eq!(prompt, ids);
        let wire = parse_image_frame(&with["image"], &prompt).unwrap();
        assert_eq!((wire.layout, wire.hash.as_str(), wire.rgb.as_slice()), (layout, image.hash.as_str(), image.rgb.as_slice()));
        let text = frames.iter().find(|f| f.get("image").is_none()).expect("the text request's frame");
        let mut keys: Vec<&str> = text.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["input_ids", "key", "max_new_tokens", "op"]);
        let submits = |rank: usize| std::fs::read_to_string(dir.join(format!("input-{rank}"))).unwrap().matches(r#""op":"submit""#).count();
        assert!((0..RANKS).filter(|&r| r != 3).all(|r| submits(r) == 0), "only the routed rank");
    }

    /// testkit stability.ramp (first round): at the advertised capacity (running
    /// slots plus queue) 3,637 of 24,233 requests were refused, because admission counted only
    /// the requests no worker had admitted yet. Workers here never admit: every request but the
    /// first `active_per_rank * 8` waits, and the front end still holds the full capacity; a
    /// cancelled request frees its place at once.
    #[test]
    fn admission_holds_the_running_slots_plus_the_queue() {
        let dir = std::env::temp_dir().join(format!("hy4-front-capacity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    // Explicitly no GPU: a launch with the GPUs hidden requires it (refuse_hidden_gpus).
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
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
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
            pooled_prefill: false,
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
            image: None,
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

    /// Pooled prefill: the front end creates the side region next to the step-sync region before
    /// the workers start (they open it at startup) and removes it when it stops; off, there is none.
    #[test]
    fn pooled_prefill_has_its_side_region_while_the_front_end_runs() {
        let dir = std::env::temp_dir().join(format!("hy4-front-pooled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK"; cat > /dev/null"#;
        for pooled_prefill in [false, true] {
            let workers = (0..RANKS)
                .map(|rank| WorkerSpec {
                    command: vec!["/bin/sh".into(), "-c".into(), script.into()],
                    env: vec![
                        ("PATH".into(), "/usr/bin:/bin".into()),
                        ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                        ("RANK".into(), rank.to_string()),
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
                resident_tokens: 1 << 20,
                queue_capacity: 8,
                request_timeout: Duration::from_secs(60),
                ready_timeout: Duration::from_secs(30),
                hold_submissions: 0,
                nccl_library: None,
                eos_token_ids: None,
                pooled_prefill,
            };
            let region = crate::cp_sync::region_path(&dir.join("sync"));
            let (front, _, _) = Front::launch(spec).unwrap();
            assert_eq!(region.is_file(), pooled_prefill);
            if pooled_prefill {
                crate::cp_sync::CpRegion::open(&region, 7).unwrap();
            }
            front.stop(Duration::from_millis(500));
            assert!(!region.exists() && !dir.join("sync").exists());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Shutdown is not a group failure: a rank that ignores the stop (killed at the deadline) or
    /// exits without its `stopped` event closes its output after `stop` began, and the front end
    /// stays without a failure. `stop` names those two ranks and how they ended; the ranks that
    /// sent `stopped` are not named. Before 2026-12-17 the killed rank's end of output was
    /// declared the group failure (`HY4_CAPACITY_FRONT_FAILURE rank 0: worker closed its output`
    /// after every long-conversation run with a host tier).
    #[test]
    fn ranks_ending_during_shutdown_are_reported_not_failed() {
        let dir = std::env::temp_dir().join(format!("hy4-front-stop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ready = r#"printf '{"event":"ready","rank":%s,"reservation_extra":4}\n' "$RANK""#;
        let ignores_stop = format!("{ready}; cat > /dev/null");
        let exits_quietly = format!(r#"{ready}; while read -r line; do case "$line" in *stop*) exit 3;; esac; done"#);
        let stops = format!(
            r#"{ready}; while read -r line; do case "$line" in *stop*) printf '{{"event":"stopped","rank":%s}}\n' "$RANK"; exit 0;; esac; done"#
        );
        let workers = (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    match rank {
                        0 => ignores_stop.clone(),
                        1 => exits_quietly.clone(),
                        _ => stops.clone(),
                    },
                ],
                env: vec![
                    ("PATH".into(), "/usr/bin:/bin".into()),
                    ("CUDA_VISIBLE_DEVICES".into(), String::new()),
                    ("RANK".into(), rank.to_string()),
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
            resident_tokens: 1 << 20,
            queue_capacity: 8,
            request_timeout: Duration::from_secs(60),
            ready_timeout: Duration::from_secs(30),
            hold_submissions: 0,
            nccl_library: None,
            eos_token_ids: None,
            pooled_prefill: false,
        };
        let (front, _, _) = Front::launch(spec).unwrap();
        assert!(front.healthy(), "{:?}", front.failure());
        let exits = front.stop(Duration::from_millis(500));
        // A late reader would still declare the failure here: give the threads time to.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(front.failure(), None);
        assert_eq!((exits[1], &exits[2..]), (Some(3), &[Some(0); RANKS - 2][..]));
        let s = front.state.lock().unwrap();
        assert!(s.readers_done.iter().all(|&d| d));
        assert_eq!(
            s.stop_report,
            vec![
                "HY4_CAPACITY_FRONT_STOP rank 0: no stopped event; still running 500 ms after the stop request; killed".to_string(),
                "HY4_CAPACITY_FRONT_STOP rank 1: no stopped event; exited with code 3".to_string(),
            ]
        );
        drop(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The host tier's start-up line: what the ranks pinned together and per rank, the longest
    /// pin, and each rank below its plan (a failed pin retried at half or a quarter, or off).
    #[test]
    fn the_host_tier_line_names_what_was_pinned_and_the_ranks_below_the_plan() {
        const GIB: u64 = 1 << 30;
        let rank = |pinned: u64, ms: u64| TierCounters {
            host: pinned > 0,
            host_planned_bytes: 192 * GIB,
            host_pinned_bytes: pinned * GIB,
            host_pin_ms: ms,
            ..Default::default()
        };
        let mut tiers = [rank(192, 110_000); RANKS];
        tiers[3].host_pin_ms = 118_800;
        assert_eq!(
            host_tier_summary(&tiers),
            "HY4_HOST_TIER pinned 1536.0 GiB of host memory over 8 ranks (192.0 GiB planned per rank), longest pin 118.8 s; below the plan: none"
        );
        // Rank 2's 192 GiB failed and its half pinned; rank 6 failed at every size and runs without.
        tiers[2] = rank(96, 60_000);
        tiers[6] = rank(0, 2_000);
        assert_eq!(
            host_tier_summary(&tiers),
            "HY4_HOST_TIER pinned 1248.0 GiB of host memory over 8 ranks (192.0 GiB planned per rank), longest pin 118.8 s; below the plan: rank 2 96.0 GiB of 192.0 GiB, rank 6 0.0 GiB of 192.0 GiB"
        );
        assert_eq!(host_tier_summary(&[TierCounters::default(); RANKS]), "HY4_HOST_TIER off: no host tier size");
    }

    #[test]
    fn the_stop_report_names_each_rank_without_its_stopped_event() {
        let mut stopped = [true; RANKS];
        let mut killed = [false; RANKS];
        let mut exits = vec![Some(0); RANKS];
        assert!(stop_report(&stopped, &killed, &exits, Duration::from_secs(30)).is_empty());
        (stopped[0], killed[0], exits[0]) = (false, true, None);
        (stopped[4], exits[4]) = (false, Some(1));
        (stopped[6], exits[6]) = (false, None);
        assert_eq!(
            stop_report(&stopped, &killed, &exits, Duration::from_secs(30)),
            vec![
                "HY4_CAPACITY_FRONT_STOP rank 0: no stopped event; still running 30000 ms after the stop request; killed",
                "HY4_CAPACITY_FRONT_STOP rank 4: no stopped event; exited with code 1",
                "HY4_CAPACITY_FRONT_STOP rank 6: no stopped event; ended by a signal",
            ]
        );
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

    /// (name, value) pairs of a launching process's variables.
    type Variables = &'static [(&'static str, &'static str)];

    /// A launching process's variables, for `refuse_hidden_gpus` and `launch_from`.
    fn variables(pairs: Variables) -> impl Fn(&str) -> Option<String> {
        move |name| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned())
    }

    /// Eight workers whose environments set `CUDA_VISIBLE_DEVICES` to `devices` (`None`: not at all).
    fn workers_with(devices: Option<&str>) -> Vec<WorkerSpec> {
        (0..RANKS)
            .map(|rank| WorkerSpec {
                command: vec!["/bin/true".into()],
                env: [("PATH".to_owned(), "/usr/bin:/bin".to_owned()), ("RANK".to_owned(), rank.to_string())]
                    .into_iter()
                    .chain(devices.map(|d| ("CUDA_VISIBLE_DEVICES".to_owned(), d.to_owned())))
                    .collect(),
                cwd: PathBuf::from("/"),
            })
            .collect()
    }

    /// Incident 2026-11-28: under `cpu-only.sh` (`IG_NO_CUDA=1`, `CUDA_VISIBLE_DEVICES=""`) the
    /// real front end gave its workers `CUDA_VISIBLE_DEVICES=0,..,7`, and all eight opened a CUDA
    /// context. Either hiding variable alone refuses such workers, and so does a spec that leaves
    /// the variable unset (the worker, whose environment is cleared, would see every GPU); the
    /// refusal names the hiding variable, the rank, how to serve and the CPU check. A process that
    /// does not hide the GPUs passes any spec; one that hides them passes only specs that all set
    /// `CUDA_VISIBLE_DEVICES` to the empty string (the stand-in workers of the tests here).
    #[test]
    fn hidden_gpus_are_refused_unless_every_worker_spec_hides_them() {
        let gpus = workers_with(Some("0,1,2,3,4,5,6,7"));
        let e = refuse_hidden_gpus(variables(&[("IG_NO_CUDA", "1")]), &gpus).unwrap_err();
        assert!(e.starts_with(HIDDEN_GPUS_REFUSAL), "{e}");
        assert!(e.contains("(IG_NO_CUDA=1)") && !e.contains("is set to the empty string)"), "{e}");
        assert!(e.contains("the spec of rank 0's worker sets CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7"), "{e}");
        assert!(e.contains("every worker's spec must set CUDA_VISIBLE_DEVICES to the empty string"), "{e}");
        assert!(e.contains("To serve, start with the GPUs visible (IG_NO_CUDA unset, CUDA_VISIBLE_DEVICES unset or naming them)"), "{e}");
        assert!(e.ends_with("to check a configuration on the CPU, run `inferground serve --print-config`."), "{e}");
        // Words a user of the release can act on: no broker, no lease.
        assert!(!e.contains("broker") && !e.contains("lease"), "{e}");
        let e = refuse_hidden_gpus(variables(&[("CUDA_VISIBLE_DEVICES", "")]), &gpus).unwrap_err();
        assert!(e.contains("(CUDA_VISIBLE_DEVICES is set to the empty string)") && !e.contains("IG_NO_CUDA=1"), "{e}");
        let both = variables(&[("IG_NO_CUDA", "1"), ("CUDA_VISIBLE_DEVICES", "")]);
        let e = refuse_hidden_gpus(&both, &gpus).unwrap_err();
        assert!(e.contains("(IG_NO_CUDA=1 and CUDA_VISIBLE_DEVICES is set to the empty string)"), "{e}");
        // Unset in the spec, parent hidden (either variable): refused, naming that rank's spec.
        let unset = workers_with(None);
        for parent in [variables(&[("IG_NO_CUDA", "1")]), variables(&[("CUDA_VISIBLE_DEVICES", "")])] {
            let e = refuse_hidden_gpus(parent, &unset).unwrap_err();
            assert!(e.starts_with(HIDDEN_GPUS_REFUSAL), "{e}");
            assert!(e.contains("the spec of rank 0's worker leaves CUDA_VISIBLE_DEVICES unset"), "{e}");
            assert!(e.contains("would see every GPU"), "{e}");
        }
        let mut one_unset = workers_with(Some(""));
        one_unset[5].env.retain(|(k, _)| k != "CUDA_VISIBLE_DEVICES");
        let e = refuse_hidden_gpus(&both, &one_unset).unwrap_err();
        assert!(e.contains("the spec of rank 5's worker leaves CUDA_VISIBLE_DEVICES unset"), "{e}");
        // One worker with GPUs is enough, and the refusal names its rank.
        let mut one = workers_with(Some(""));
        one[3].env.push(("CUDA_VISIBLE_DEVICES".into(), "3".into()));
        let e = refuse_hidden_gpus(&both, &one).unwrap_err();
        assert!(e.contains("the spec of rank 3's worker sets CUDA_VISIBLE_DEVICES=3"), "{e}");
        // A process that does not hide the GPUs: unset, nonempty, or IG_NO_CUDA other than "1";
        // then any spec passes, GPUs named or the variable unset.
        for parent in [
            variables(&[]),
            variables(&[("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")]),
            variables(&[("CUDA_VISIBLE_DEVICES", "0")]),
            variables(&[("IG_NO_CUDA", "0")]),
            variables(&[("IG_NO_CUDA", "")]),
        ] {
            assert_eq!(refuse_hidden_gpus(&parent, &gpus), Ok(()));
            assert_eq!(refuse_hidden_gpus(&parent, &unset), Ok(()));
        }
        // Hidden, and every spec hides them too: an empty value, or an empty last value.
        assert_eq!(refuse_hidden_gpus(&both, &workers_with(Some(""))), Ok(()));
        let mut cleared = workers_with(Some("0,1,2,3,4,5,6,7"));
        cleared.iter_mut().for_each(|w| w.env.push(("CUDA_VISIBLE_DEVICES".into(), String::new())));
        assert_eq!(refuse_hidden_gpus(&both, &cleared), Ok(()));
        // ... while a nonempty last value counts.
        let mut given = workers_with(Some(""));
        given[7].env.push(("CUDA_VISIBLE_DEVICES".into(), "7".into()));
        assert!(refuse_hidden_gpus(&both, &given).unwrap_err().contains("rank 7's worker sets CUDA_VISIBLE_DEVICES=7"));
    }

    /// The launch spec the serve paths build (`serve_launch::prepare_launch`, every rank's
    /// environment from `worker_env`, so `CUDA_VISIBLE_DEVICES=0,..,7`) for a run in `run`,
    /// with each worker's command replaced by a stand-in that appends its rank to
    /// `run/stand-in.log` and exits at once, and the NCCL library at a path that does not
    /// exist (`run/no-libnccl.so.2`).
    fn stand_in_spec(run: &std::path::Path) -> Spec {
        let b = |n: &str| json!({"directory": format!("/x/{n}"), "manifest_sha256": "ab".repeat(32)});
        let stage = json!({
            "checkpoint": "/w/Hy4",
            "artifacts": {"nn": {"dense": b("dense"), "norm": b("norm"), "head": b("head"),
                "router": b("router"), "moe": b("moe"), "prefill": b("prefill"), "stage_a": b("stage-a")},
                "leaves": "/x/leaves", "fp8": "/x/fp8", "sdk": "/x/sdk", "rope": "/x/rope",
                "projection": "/x/projection"},
            "deepgemm": {"path": "/x/dg"}, "deepep": {"path": "/x/ep"},
            "preloads": [{"path": "/x/guard/no-compile.so"}],
            "library_directories": ["/l/a"],
            "nccl_library": run.join("no-libnccl.so.2"),
        });
        let layout = crate::serve_launch::Layout::from_stage_manifest(&stage).unwrap();
        let inherited = [("PATH".to_owned(), "/usr/bin:/bin".to_owned())];
        let mut spec = crate::serve_launch::prepare_launch(
            &layout,
            &crate::serve_launch::B200X8,
            std::path::Path::new("/nonexistent/inferground"),
            &[],
            run,
            &run.join("sync"),
            &"0".repeat(32),
            crate::serve_launch::SOURCE_COMMIT,
            &inherited,
        )
        .spec;
        assert_eq!(spec.nccl_library.as_deref(), Some(run.join("no-libnccl.so.2").as_path()));
        for w in &mut spec.workers {
            assert!(w.env.contains(&("CUDA_VISIBLE_DEVICES".into(), "0,1,2,3,4,5,6,7".into())), "{:?}", w.env);
            w.command = vec!["/bin/sh".into(), "-c".into(), r#"printf '%s\n' "$HY4_CAPACITY_RANK" >> "$STAND_IN_LOG""#.into()];
            w.env.push(("STAND_IN_LOG".into(), run.join("stand-in.log").display().to_string()));
        }
        std::fs::create_dir_all(run).unwrap();
        spec
    }

    /// The CPU end-to-end check of the incident's launch (instead of
    /// starting a real binary): the serve paths' launch spec, started with the GPUs hidden from
    /// this process, is refused before anything happens: no spawn is asked for, no stand-in
    /// worker runs, and there is no control directory, no step-sync region and no NCCL step (its
    /// library does not exist, so reaching it would fail with another message). So is the same
    /// spec with `CUDA_VISIBLE_DEVICES` left unset. `an_admitted_launch_reaches_the_nccl_step_and_the_workers`
    /// shows the same spec does reach each of them when nothing is hidden, or when every spec
    /// hides the GPUs too.
    #[test]
    fn a_hidden_gpu_launch_is_refused_before_anything_starts() {
        let dir = std::env::temp_dir().join(format!("hy4-front-hidden-gpus-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // (run, the hidden variables, whether the specs leave CUDA_VISIBLE_DEVICES unset, the
        // reason and the rank's line the refusal must carry)
        let all = "the spec of rank 0's worker sets CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7";
        let none = "the spec of rank 0's worker leaves CUDA_VISIBLE_DEVICES unset";
        let empty = "(CUDA_VISIBLE_DEVICES is set to the empty string)";
        let cases: [(&str, Variables, bool, &str, &str); 3] = [
            ("ig-no-cuda", &[("IG_NO_CUDA", "1")], false, "(IG_NO_CUDA=1)", all),
            ("empty-devices", &[("CUDA_VISIBLE_DEVICES", "")], false, empty, all),
            ("unset-in-spec", &[("IG_NO_CUDA", "1")], true, "(IG_NO_CUDA=1)", none),
        ];
        for (name, hidden, unset, reason, rank_line) in cases {
            let run = dir.join(name);
            let mut spec = stand_in_spec(&run);
            if unset {
                spec.workers.iter_mut().for_each(|w| w.env.retain(|(k, _)| k != "CUDA_VISIBLE_DEVICES"));
            }
            let spawns = AtomicU32::new(0);
            let e = Front::launch_from(spec, variables(hidden), |_, command| {
                spawns.fetch_add(1, Ordering::SeqCst);
                command.spawn()
            })
            .err()
            .unwrap();
            assert!(e.starts_with(HIDDEN_GPUS_REFUSAL) && e.contains(reason), "{e}");
            assert!(e.contains(rank_line), "{e}");
            assert_eq!(spawns.load(Ordering::SeqCst), 0, "{name}: no spawn");
            assert!(!run.join("stand-in.log").exists(), "{name}: no stand-in ran");
            assert!(!run.join("control").exists(), "{name}: no control directory");
            assert!(!run.join("sync").exists(), "{name}: no step-sync region");
            // Only the run directory the test made: nothing else was created in it.
            assert_eq!(std::fs::read_dir(&run).unwrap().count(), 0, "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The control of `a_hidden_gpu_launch_is_refused_before_anything_starts`: with nothing
    /// hidden the same spec gets past the guard to the control directory, the step-sync region
    /// and the NCCL step (which fails on the missing library, before any spawn), and so does a
    /// launch with the GPUs hidden whose every spec sets `CUDA_VISIBLE_DEVICES` to the empty
    /// string; without the NCCL library every rank is spawned and its stand-in runs (and exits,
    /// so the launch fails on readiness). The stand-ins preload nothing (the stage's
    /// `LD_PRELOAD` and `LD_LIBRARY_PATH` are removed for them).
    #[test]
    fn an_admitted_launch_reaches_the_nccl_step_and_the_workers() {
        let dir = std::env::temp_dir().join(format!("hy4-front-admitted-gpus-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let open = variables(&[("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")]);
        let hidden = variables(&[("IG_NO_CUDA", "1"), ("CUDA_VISIBLE_DEVICES", "")]);
        let mut hiding = stand_in_spec(&dir.join("hidden-nccl"));
        hiding.workers.iter_mut().for_each(|w| w.env.push(("CUDA_VISIBLE_DEVICES".into(), String::new())));
        for (run, spec, parent) in [
            (dir.join("nccl"), stand_in_spec(&dir.join("nccl")), &open),
            (dir.join("hidden-nccl"), hiding, &hidden),
        ] {
            let spawns = AtomicU32::new(0);
            let e = Front::launch_from(spec, parent, |_, command| {
                spawns.fetch_add(1, Ordering::SeqCst);
                command.spawn()
            })
            .err()
            .unwrap();
            assert!(e.starts_with("cannot open NCCL library"), "{e}");
            assert_eq!(spawns.load(Ordering::SeqCst), 0);
            assert!(run.join("control").is_dir() && run.join("sync").is_file());
            assert!(!run.join("stand-in.log").exists());
        }

        let run = dir.join("spawn");
        let mut spec = stand_in_spec(&run);
        spec.nccl_library = None;
        spec.ready_timeout = Duration::from_secs(20);
        for w in &mut spec.workers {
            w.env.retain(|(k, _)| k != "LD_PRELOAD" && k != "LD_LIBRARY_PATH");
        }
        let spawns = AtomicU32::new(0);
        let e = Front::launch_from(spec, &open, |_, command| {
            spawns.fetch_add(1, Ordering::SeqCst);
            command.spawn()
        })
        .err()
        .unwrap();
        assert!(e.contains("did not become ready"), "{e}");
        assert_eq!(spawns.load(Ordering::SeqCst), RANKS as u32);
        // The first stand-in to exit ended the launch, which kills the rest: at least one ran.
        let deadline = Instant::now() + Duration::from_secs(10);
        while std::fs::read_to_string(run.join("stand-in.log")).unwrap_or_default().is_empty() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let ranks = std::fs::read_to_string(run.join("stand-in.log")).unwrap();
        assert!(ranks.lines().all(|r| r.parse::<usize>().is_ok_and(|r| r < RANKS)), "{ranks}");
        assert!(!ranks.is_empty());
        // The failed launch returned while the other ranks' reader threads may still be creating
        // their trace files (`actor-R.jsonl`, the first thing each does): wait for all eight, then
        // remove, retrying while a straggler is still writing.
        let traces = || (0..RANKS).filter(|r| run.join("control").join(format!("actor-{r}.jsonl")).exists()).count();
        let deadline = Instant::now() + Duration::from_secs(10);
        while traces() < RANKS && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => break,
                Err(e) if e.kind() == std::io::ErrorKind::DirectoryNotEmpty && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Err(e) => panic!("{}: {e}", dir.display()),
            }
        }
    }
}
