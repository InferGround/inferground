//! Service mode of the rank worker: this rank's scheduler, ledger and forward
//! loop, one shared-memory step exchange per step, and a line protocol with the front end
//! on stdin/stdout. It replaces the coordinator's per-step two-phase exchange.
//!
//! Front end -> worker (one JSON object per line):
//!   {"op":"submit","key":K,"input_ids":[..],"max_new_tokens":N}
//!     optionally with "stop_token_ids":[..] (ids that end the request, the model's EOS set
//!     included by the front end), "min_new_tokens":M (tokens before a stop id may end it)
//!     and "sampling":{"temperature":T,"top_p":P,"top_k":K,"min_p":M,"seed":S} (device
//!     sampling, T > 0; absent: greedy), with it optionally
//!     "extras":{"frequency_penalty":F,"presence_penalty":P,"repetition_penalty":R,
//!     "logit_bias":[[id,bias],..],"logprobs":K} (each field optional) and
//!     "grammar":"B" (constrained decoding: B is the base64 of the first position's
//!     allowed-token bitmask, little-endian u32 words, xgrammar layout) and
//!     "cache_salt":"S" (nonempty: the request's prefix-cache namespace, vLLM `cache_salt`;
//!     it only matches and inserts pages of requests with the same salt)
//!   {"op":"mask","key":K,"epoch":E,"rows":["B",..]}   a constrained request's bitmasks for
//!     the rows of its next step (its last token, then each draft), answering the
//!     "drafts_of" of step E; a "cancel" of the request answers it too
//!   {"op":"cancel","key":K}
//!   {"op":"stop"}
//!   {"op":"release"}   only with `hold`: start stepping (same-plan gate)
//!   {"op":"flush"}     empty the prefix cache, only while this rank has no request
//!     (SGLang flushes only a fully idle scheduler); with "tier":"device"|"host"|"all" the GPU
//!     prefix cache (host copies stay), the host tier, or both (no tier: the GPU prefix cache)
//! Worker -> front end:
//!   {"event":"admitted","keys":[..]}       requests that entered the ledger, in order
//!     with the prefix cache, also "cached":[[key,tokens,host],..] for the requests that hit:
//!     the prompt tokens served from the cache, and how many of them the host tier supplied
//!   {"event":"retired","keys":[..]}        requests whose key may be reused
//!   {"event":"refused","keys":[K],"reason":"S"}   a submission the rank did not take (a field out
//!     of range, too long a line, too large a reservation): it ends alone, its key may be reused
//!   {"event":"step","epoch":E,"mode":"d"|"e","rows":R,"decodes":D,"lookups":L,"items":[[key,token,done],..],
//!    an item [key,token,true,"stop"] ends its request at the stop token `token`, which is not
//!    output; a request with logprobs has items
//!    [key,token,done,[logprob,[[id,logprob],..]]], and its stop item carries the stop token's
//!    entry: [key,token,true,"stop",[logprob,[[id,logprob],..]]];
//!    "t":[loop_start, sync_done, forward_start, forward_done],    CLOCK_MONOTONIC ns
//!    "kv_used":P,                 the rank's KV pages in use (cached pages nobody reads are not)
//!    "gpu_ms":S,"gpu_gap_ms":G,   GPU timeline span of the step and gap since the last
//!    "backlog":B}   prompt tokens the rank still has to prefill after the step (its admitted
//!                   requests' uncached rest and its queue's uncached part)
//!   (with GLM53_DEBUG_STEP_PROFILE=1 also "host_stage_ms", "gpu_b_ms", "gpu_ab_gap_ms";
//!    with GLM53_DEBUG_EXTRA_DRAFTS=n also "deeper_drafts":[[key,[emitted],[drafts],[n more]],..];
//!    with GLM53_DEBUG_VERIFY_EXTEND=1 a "d" step runs in the extend collective mode)
//!   (GLM53_DEBUG_DRAFT_ACCEPT=n spoils drafts before verification; events are unchanged.)
//!   With adaptive draft depth a step also has "drafts": the drafts it produced per request.
//!   A step with constrained requests that continue also has "drafts_of":[[key,[drafts]],..]:
//!   each is in the next step at once, which waits for its "mask" frame only before it samples,
//!   with the model enqueued; a step that waited so has "mask_wait_us":N, the time the wait
//!   took. With GLM53_GRAMMAR_OVERLAP=0 each waits for its "mask" frame before its next step.
//!   A step in which some requests could not be served (non-finite logits, a device sampling
//!   result that is not a decision, sampling that would overflow) also has
//!   "failed":[[key,"reason"],..]: those requests have no items in it, end with that error and
//!   are retired like cancelled ones; the rank and every other request go on.
//!   A step also has "loaded":tokens when its prompt rows first waited for the tokens this rank
//!   loaded back from the host tier, "awaits_write_back":1 when they first waited for write-back
//!   copies, and "write_back_ns":N when the host waited for such copies instead.
//!   A step also has "boundary_us":[..] when the work on this rank's requests and prefix cache
//!   before it took at least 0.1 ms: one entry per [`Boundary`] stage, in order.
//!   A "d" step that ran in the extend collective mode (wide verify: more verify rows on some rank
//!   than a decode-mode step takes) also has "wide":1.
//!   {"event":"flushed","tokens":N}   the cache dropped N tokens (0 without a cache), or
//!   {"event":"flushed","busy":true}  this rank still has requests: nothing was flushed
//!   {"event":"flushed","copies":N}   N cache copies did not land in time: nothing was flushed
//!   {"event":"tiers",...}            once the cache is built, then whenever its counters
//!     change: host and disk (the tiers this rank runs with), host_hit_tokens,
//!     host_backup_tokens, disk_prefetched_tokens, disk_prefetch_unfulfilled_tokens,
//!     disk_backup_pages, host_load_slot_full, host_write_back_waits, host_write_back_wait_ns,
//!     host_write_back_dropped_tokens (cumulative)
//!   {"event":"stopped"}
//!
//! Ledger identities stay rank-local without changing the ledger: this rank admits only
//! its own requests, with internal ids `rank * active + slot` (disjoint across ranks) and
//! admission sequences `rank + 8 k`, strictly increasing with `seq % 8 == rank`.
use super::{emit, error, monotonic_ns, Chunk, Configuration, Options, Requests, Runtime};
use super::super::capacity::LateMasks;
use super::cache::FlushOutcome;
use crate::forward_device::capacity_sampler::{SamplingExtras, StepExtras, StepSampling, TokenLogprob, MAX_TOP_LOGPROBS};
use crate::serve_scheduler::{
    AgingFactor, Cancelled, Census, Delivery, Limits, Phase, RankScheduler, Readiness, RequestSampling, Stops,
};
use crate::serve_sync::{
    StepSync, StepWord, DECODE_READY, EXTEND_READY, LONG_EXTEND, PARTIAL_EXTEND, RANKS, SHORT_EXTEND, STOP, WIDE_DECODE,
};
use crate::serving_batch::{CollectiveMode, RequestPhase};
use crate::Result;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant};

/// Bit of `StepWord::flags`: this rank still holds admitted requests.
const ACTIVE: u32 = 1 << 4;
/// Largest inbound line: a full-context prompt is about 7.3 MB of JSON.
const MAX_LINE: u64 = crate::serve_wire::MAX_LINE_BYTES;
const VOCAB: u32 = 154_880;

/// Shortest prefill first: the pending requests' prefixes are looked up again within this many
/// steps, a share of them every [`ORDER_PENDING_STRIDE`] steps. The ranks step together, so
/// each rank does its share at the same steps: they cost the time of one rank's.
///
/// A lookup reads the whole prompt while every GPU is idle, and all it changes for a request
/// already looked up is how recently its prefix was used. 512 steps are about 20 s of decoding,
/// and a full device cache takes 100 s or more to turn over; a prefix evicted meanwhile is still
/// on the host tier. (SGLang refreshes its queue in one of 32 scheduling passes, and in none
/// while its batch is full.)
const ORDER_PENDING_EVERY: u64 = 512;
const ORDER_PENDING_STRIDE: u64 = 32;

#[derive(Clone, Debug)]
pub(super) struct ServiceConfig {
    pub sync: PathBuf,
    pub sync_timeout_ms: u64,
    /// Fault-injection builds only (the error-path gate): (rank, epoch) whose DSA step starts with
    /// its status word set.
    pub fault: Option<(u8, u64)>,
    /// Same-plan gate: take submissions but run no step until `release`, so
    /// the first step boundary admits every held request at once, as the Python
    /// scheduler does after its hold.
    pub hold: bool,
    /// With the prefill-first policy, a decode step after this many extend steps while
    /// decode work waits (the decode margin); `None` keeps strict prefill priority.
    pub decode_after: Option<u32>,
    /// With the prefill-first policy, decode steps after every extend step while decode work
    /// waits (SGLang's prefill-decode interval); `None` keeps strict prefill priority.
    pub prefill_decode_interval: Option<u32>,
    /// With the interval: an extend step filled to at least this percent does not wait for it;
    /// `None` applies the interval to every extend step.
    pub prefill_interval_fill: Option<u32>,
    /// With the interval: only prompts longer than this many tokens wait for it; `None`: all.
    pub prefill_interval_long_prompt: Option<usize>,
    /// With the interval: it holds prefill only while the ranks decode at least this many
    /// requests per rank on average; `None`: while any rank decodes.
    pub prefill_interval_min_decode: Option<u32>,
    /// Step policy: the Python-compatible one by default.
    pub policy: crate::serve_scheduler::Policy,
    /// With the prefill-first policy, SGLang's prefill delay in passes; `None`
    /// prefills as soon as any rank can.
    pub prefill_delay: Option<u32>,
    /// With the prefill-first policy (mixed steps): decoding requests ride the extend steps.
    pub mixed_steps: bool,
    /// With the prefill-first policy: aligned prompt phases across the ranks (off by default).
    pub aligned_prefill: bool,
    /// With MTP (lookup drafts): a request's drafts come from the MTP layer or from its own output
    /// history, whichever has done better.
    pub lookup_drafts: bool,
    /// With more than three MTP drafts configured (adaptive): every step verifies three drafts
    /// or the configured count, by the draft acceptance the machine's requests have had.
    pub adaptive_drafts: bool,
    /// Admit the pending requests with the least uncached prompt first, each when the next
    /// extend step has rows for it (needs `prefix_cache`).
    pub shortest_prefill_first: bool,
    /// With `shortest_prefill_first`: SGLang's aging of that order (`None`: no aging).
    pub shortest_prefill_aging: Option<AgingFactor>,
    /// With that aging: the prompt tokens a rank prefills after a request arrives before its
    /// aging starts (0: at once, as SGLang).
    pub shortest_prefill_aging_grace: u64,
    /// The rank's device-tier cross-request prefix cache.
    /// Off: no cache call is made and every path is the measured one.
    pub prefix_cache: bool,
    /// This rank's host tier in bytes (0: none). Only with `prefix_cache`.
    pub host_cache_bytes: u64,
    /// When cached pages are copied to the host tier.
    pub host_cache_write_policy: inferground_cache::hicache::WritePolicy,
    /// Write-back: steps do not wait for the copies (see `HostTier::write_back_async`).
    pub host_write_back_async: bool,
    /// The disk tier: the directory every rank shares and the size limit of its files.
    pub disk_cache: Option<(std::path::PathBuf, u64)>,
    /// Where `host_cache_bytes` came from: source, free host memory, reserve.
    pub host_cache_origin: (String, Option<u64>, Option<u64>),
}

enum Inbound {
    Submit {
        key: u64,
        prompt: Vec<u32>,
        count: u32,
        stops: Stops,
        sampling: Option<RequestSampling>,
        extras: Option<SamplingExtras>,
        grammar: Option<Arc<[u32]>>,
        cache_salt: Option<String>,
    },
    Mask { key: u64, epoch: u64, rows: Vec<Arc<[u32]>> },
    /// A submission this rank cannot take, and why.
    Refused { key: u64, reason: String },
    Cancel { key: u64 },
    Stop,
    Release,
    /// `/flush_cache`: the device tier and/or the host tier.
    Flush { device: bool, host: bool },
}

fn parse_inbound(v: &Value) -> Result<Inbound> {
    let m = v.as_object().ok_or_else(|| error("service frame must be an object"))?;
    let key = |m: &serde_json::Map<String, Value>| {
        m.get("key").and_then(Value::as_u64).ok_or_else(|| error("service key refused"))
    };
    match m.get("op").and_then(Value::as_str) {
        Some("submit") if (4..=10).contains(&m.len()) => {
            let optional = ["stop_token_ids", "min_new_tokens", "sampling", "extras", "grammar", "cache_salt"];
            let known = ["op", "key", "input_ids", "max_new_tokens"];
            if m.keys().any(|k| !known.contains(&k.as_str()) && !optional.contains(&k.as_str())) {
                return Err(error("unknown submit field"));
            }
            let ids = m
                .get("input_ids")
                .and_then(Value::as_array)
                .filter(|ids| !ids.is_empty())
                .ok_or_else(|| error("submit needs nonempty input_ids"))?;
            let prompt = ids
                .iter()
                .map(|t| t.as_u64().filter(|&t| t < u64::from(VOCAB)).map(|t| t as u32))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| error("submit token outside the vocabulary"))?;
            let count = m
                .get("max_new_tokens")
                .and_then(Value::as_u64)
                .filter(|&c| c >= 1)
                .and_then(|c| u32::try_from(c).ok())
                .ok_or_else(|| error("submit max_new_tokens refused"))?;
            let ids = match m.get("stop_token_ids") {
                None => Vec::new(),
                Some(ids) => ids
                    .as_array()
                    .ok_or_else(|| error("stop_token_ids must be a list"))?
                    .iter()
                    .map(|t| t.as_u64().filter(|&t| t < u64::from(VOCAB)).map(|t| t as u32))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| error("stop token outside the vocabulary"))?,
            };
            let min_new = match m.get("min_new_tokens") {
                None => 0,
                Some(v) => v
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v <= count)
                    .ok_or_else(|| error("min_new_tokens refused"))?,
            };
            let sampling = match m.get("sampling") {
                None => None,
                Some(v) => Some(parse_sampling(v)?),
            };
            let extras = match m.get("extras") {
                None => None,
                Some(_) if sampling.is_none() => return Err(error("extras need a sampling object")),
                Some(v) => Some(parse_extras(v)?),
            };
            let grammar = match m.get("grammar") {
                None => None,
                Some(_) if sampling.is_none() => return Err(error("a grammar needs a sampling object")),
                Some(v) => Some(parse_mask(v)?),
            };
            let cache_salt = match m.get("cache_salt") {
                None => None,
                Some(v) => Some(
                    v.as_str()
                        .filter(|s| !s.is_empty() && s.len() <= MAX_CACHE_SALT_BYTES)
                        .ok_or_else(|| error("cache_salt must be a nonempty string"))?
                        .to_owned(),
                ),
            };
            Ok(Inbound::Submit {
                key: key(m)?,
                prompt,
                count,
                stops: Stops::new(ids, min_new),
                sampling,
                extras,
                grammar,
                cache_salt,
            })
        }
        Some("mask") if m.len() == 4 => {
            let epoch = m.get("epoch").and_then(Value::as_u64).ok_or_else(|| error("mask epoch refused"))?;
            let rows = m
                .get("rows")
                .and_then(Value::as_array)
                .filter(|r| !r.is_empty() && r.len() <= 1 + usize::from(u8::MAX))
                .ok_or_else(|| error("mask rows refused"))?
                .iter()
                .map(parse_mask)
                .collect::<Result<Vec<_>>>()?;
            Ok(Inbound::Mask { key: key(m)?, epoch, rows })
        }
        Some("cancel") if m.len() == 2 => Ok(Inbound::Cancel { key: key(m)? }),
        Some("stop") if m.len() == 1 => Ok(Inbound::Stop),
        Some("release") if m.len() == 1 => Ok(Inbound::Release),
        Some("flush") if m.len() == 1 => Ok(Inbound::Flush { device: true, host: false }),
        Some("flush") if m.len() == 2 => match m.get("tier").and_then(Value::as_str) {
            Some("device") => Ok(Inbound::Flush { device: true, host: false }),
            Some("host") => Ok(Inbound::Flush { device: false, host: true }),
            Some("all") => Ok(Inbound::Flush { device: true, host: true }),
            _ => Err(error("flush tier refused")),
        },
        _ => Err(error("unknown or malformed service frame")),
    }
}

/// Longest `cache_salt` a submit frame may carry (the salt only seeds the page keys).
const MAX_CACHE_SALT_BYTES: usize = crate::serve_wire::MAX_CACHE_SALT_BYTES;

/// A submit frame's `sampling` object: every field required, temperature > 0.
fn parse_sampling(v: &Value) -> Result<RequestSampling> {
    let m = v.as_object().filter(|m| m.len() == 5).ok_or_else(|| error("sampling must have exactly five fields"))?;
    let f = |k: &str| m.get(k).and_then(Value::as_f64).map(|x| x as f32).ok_or_else(|| error(format!("sampling {k} refused")));
    let sampling = RequestSampling {
        temperature: f("temperature")?,
        top_p: f("top_p")?,
        top_k: m.get("top_k").and_then(Value::as_i64).and_then(|k| i32::try_from(k).ok()).ok_or_else(|| error("sampling top_k refused"))?,
        min_p: f("min_p")?,
        seed: m.get("seed").and_then(Value::as_u64).ok_or_else(|| error("sampling seed refused"))?,
    };
    if !(sampling.temperature > 0.0 && sampling.temperature.is_finite())
        || !(sampling.top_p > 0.0 && sampling.top_p <= 1.0)
        || !(0.0..=1.0).contains(&sampling.min_p)
    {
        return Err(error("sampling temperature, top_p or min_p out of range"));
    }
    Ok(sampling)
}

/// Words of one grammar bitmask row.
const MASK_WORDS: usize = VOCAB.div_ceil(32) as usize;

/// One base64 bitmask row (little-endian u32 words, `MASK_WORDS` of them).
fn parse_mask(v: &Value) -> Result<Arc<[u32]>> {
    use base64::Engine;
    let text = v.as_str().ok_or_else(|| error("a mask row is a base64 string"))?;
    let bytes = base64::engine::general_purpose::STANDARD.decode(text).map_err(|_| error("a mask row is not base64"))?;
    if bytes.len() != MASK_WORDS * 4 {
        return Err(error("a mask row has the wrong width"));
    }
    Ok(bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().expect("word"))).collect())
}

/// A submit frame's `extras` object: known fields only, each optional, SGLang's ranges.
fn parse_extras(v: &Value) -> Result<SamplingExtras> {
    let m = v.as_object().ok_or_else(|| error("extras must be an object"))?;
    let known = ["frequency_penalty", "presence_penalty", "repetition_penalty", "logit_bias", "logprobs"];
    if m.keys().any(|k| !known.contains(&k.as_str())) {
        return Err(error("unknown extras field"));
    }
    let f = |k: &str, default: f32| match m.get(k) {
        None => Ok(default),
        Some(v) => v.as_f64().map(|x| x as f32).filter(|x| x.is_finite()).ok_or_else(|| error(format!("extras {k} refused"))),
    };
    let mut x = SamplingExtras {
        frequency_penalty: f("frequency_penalty", 0.0)?,
        presence_penalty: f("presence_penalty", 0.0)?,
        repetition_penalty: f("repetition_penalty", 1.0)?,
        ..Default::default()
    };
    if !(-2.0..=2.0).contains(&x.frequency_penalty)
        || !(-2.0..=2.0).contains(&x.presence_penalty)
        || !(x.repetition_penalty > 0.0 && x.repetition_penalty <= 2.0)
    {
        return Err(error("extras penalties out of range"));
    }
    if let Some(bias) = m.get("logit_bias") {
        for pair in bias.as_array().ok_or_else(|| error("logit_bias must be a list"))? {
            let (Some(t), Some(b)) = (pair.get(0).and_then(Value::as_u64), pair.get(1).and_then(Value::as_f64)) else {
                return Err(error("logit_bias entries are [id, bias]"));
            };
            if t >= u64::from(VOCAB) || !b.is_finite() || pair.as_array().map(Vec::len) != Some(2) {
                return Err(error("logit_bias entry refused"));
            }
            x.logit_bias.push((t as u32, b as f32));
        }
    }
    if let Some(k) = m.get("logprobs") {
        let k = k.as_u64().filter(|&k| k <= u64::from(MAX_TOP_LOGPROBS)).ok_or_else(|| error("logprobs refused"))?;
        x.logprobs = Some(k as u8);
    }
    Ok(x)
}

/// Per admitted request with device sampling: what its penalty slot already holds.
struct ExtrasState {
    extras: Arc<SamplingExtras>,
    /// Output tokens recorded in the slot.
    recorded: usize,
    /// The slot was cleared for this request.
    reset: bool,
    /// Constrained decoding: the masks of the next output step, and the epoch whose
    /// "drafts_of" the request waits on (`masks` is then `None`).
    grammar: Option<GrammarState>,
}
struct GrammarState {
    masks: Option<Vec<Arc<[u32]>>>,
    awaiting: Option<u64>,
}

/// Longest wait for a step's grammar masks before the rank fails (the front end hangs).
const MASK_TIMEOUT: Duration = Duration::from_secs(60);

/// `GLM53_GRAMMAR_OVERLAP`: a constrained request rides the step right after its last one, which
/// takes its masks before it samples ([`Inbox::masks`]). Off, it sits steps out until they come.
/// The launcher sets it on every worker (`serve_launch::GRAMMAR_OVERLAP`, on by default). Unset
/// is off, for a process started some other way.
fn grammar_overlap() -> Result<bool> {
    match std::env::var(crate::serve_launch::GRAMMAR_OVERLAP).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err(error("GLM53_GRAMMAR_OVERLAP must be 0 or 1")),
    }
}

/// A constrained request of the step in flight whose masks were not there when it was planned.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Awaited {
    request_id: u32,
    key: u64,
    /// The step whose "drafts_of" the masks answer.
    epoch: u64,
}

/// The answers to a step's [`Awaited`] requests: the masks by request id, and the keys the front
/// end cancelled instead (the client left, or the grammar refused a token).
#[derive(Debug, Default, PartialEq)]
struct Answers {
    masks: Vec<(u32, Vec<Arc<[u32]>>)>,
    cancelled: Vec<u64>,
}

/// The front end's frames: those a step deferred while it waited for its masks, then the
/// reader's.
struct Inbox {
    frames: Receiver<Result<Inbound>>,
    deferred: VecDeque<Inbound>,
}
impl Inbox {
    fn new(frames: Receiver<Result<Inbound>>) -> Self {
        Self { frames, deferred: VecDeque::new() }
    }
    /// The next frame in the order the front end sent them; `block`: wait for one.
    fn next(&mut self, block: bool) -> std::result::Result<Result<Inbound>, TryRecvError> {
        match self.deferred.pop_front() {
            Some(frame) => Ok(Ok(frame)),
            None if block => self.frames.recv().map_err(|_| TryRecvError::Disconnected),
            None => self.frames.try_recv(),
        }
    }
    /// Wait until every request of `awaited` has its masks or was cancelled. Every other frame
    /// is left for the next step boundary, the cancellations too: they retire the request there.
    fn masks(&mut self, awaited: &[Awaited], timeout: Duration) -> Result<Answers> {
        let deadline = Instant::now() + timeout;
        let mut left = awaited.to_vec();
        let mut answers = Answers::default();
        while !left.is_empty() {
            let frame = match self.frames.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(frame) => frame?,
                Err(RecvTimeoutError::Timeout) => {
                    let keys: Vec<u64> = left.iter().map(|a| a.key).collect();
                    return Err(error(format!("no grammar masks for requests {keys:?} within {timeout:?}")));
                }
                Err(RecvTimeoutError::Disconnected) => return Err(error("service reader ended")),
            };
            match frame {
                Inbound::Mask { key, epoch, rows } => match left.iter().position(|a| a.key == key) {
                    Some(i) if left[i].epoch == epoch => answers.masks.push((left.swap_remove(i).request_id, rows)),
                    Some(_) => return Err(error("a mask frame for a step its request does not wait on")),
                    None => self.deferred.push_back(Inbound::Mask { key, epoch, rows }),
                },
                Inbound::Cancel { key } => {
                    if let Some(i) = left.iter().position(|a| a.key == key) {
                        answers.cancelled.push(left.swap_remove(i).key);
                    }
                    self.deferred.push_back(Inbound::Cancel { key });
                }
                // Stop cancels every request.
                Inbound::Stop => {
                    answers.cancelled.extend(left.drain(..).map(|a| a.key));
                    self.deferred.push_back(Inbound::Stop);
                }
                other => self.deferred.push_back(other),
            }
        }
        Ok(answers)
    }
}

/// The masks a planned request still waits for, when the step may take them late.
fn awaited(state: &HashMap<u64, ExtrasState>, key: u64, request_id: u32, overlap: bool) -> Option<Awaited> {
    let grammar = state.get(&key)?.grammar.as_ref().filter(|g| overlap && g.masks.is_none())?;
    grammar.awaiting.map(|epoch| Awaited { request_id, key, epoch })
}

/// After a step: the constrained requests that continue wait for the masks of their next one,
/// which the front end computes over their emitted tokens and these drafts ("drafts_of").
/// Without `overlap` they stay out of the plans until then.
fn ask_masks(
    scheduler: &mut RankScheduler,
    state: &mut HashMap<u64, ExtrasState>,
    keys: impl Iterator<Item = u64>,
    epoch: u64,
    overlap: bool,
) -> Vec<Value> {
    let mut asked = Vec::new();
    for key in keys {
        let Some(g) = state.get_mut(&key).and_then(|e| e.grammar.as_mut()) else { continue };
        if let Some(next) = scheduler.next_drafts(key) {
            asked.push(json!([key, next]));
            g.awaiting = Some(epoch);
            if !overlap {
                scheduler.set_held(key, true);
            }
        }
    }
    asked
}

/// One step's sampling of the output request `key` (`None`: greedy).
fn step_sampling(
    scheduler: &RankScheduler,
    state: &mut HashMap<u64, ExtrasState>,
    neutral: &Arc<SamplingExtras>,
    key: u64,
    slot: u32,
    skip_grammar: bool,
    late: bool,
) -> Result<Option<StepSampling>> {
    let Some(sampling) = scheduler.sampling_of(key) else { return Ok(None) };
    let Some((stops, output)) = scheduler.output_of(key) else { return Ok(None) };
    let produced = output.len();
    let masked_rows = (stops.min_new() as usize).saturating_sub(produced) as u32;
    let masked = if masked_rows > 0 { stops.ids().to_vec() } else { Vec::new() };
    let entry = state.get_mut(&key);
    if entry.is_none() && masked.is_empty() {
        return Ok(Some(StepSampling { sampling, extras: None }));
    }
    let (extras, reset, committed, grammar) = match entry {
        Some(e) => {
            let penalized = e.extras.penalized();
            let reset = penalized && !e.reset;
            let committed = if penalized { output[e.recorded.min(produced)..].to_vec() } else { Vec::new() };
            e.reset |= penalized;
            e.recorded = produced;
            let grammar = match &mut e.grammar {
                Some(g) if late => g.masks.take().unwrap_or_default(),
                Some(g) => g.masks.take().ok_or_else(|| error("a constrained request was planned without its masks"))?,
                None => Vec::new(),
            };
            let grammar = if skip_grammar { Vec::new() } else { grammar };
            (e.extras.clone(), reset, committed, grammar)
        }
        None => (neutral.clone(), false, Vec::new(), Vec::new()),
    };
    Ok(Some(StepSampling { sampling, extras: Some(StepExtras { extras, slot, reset, committed, masked, masked_rows, grammar }) }))
}

/// The `items` of a step event: one per delivery, with the next logprob entry of its request
/// when it asked for logprobs (a stop item too: the front end counts the stop token as output).
fn step_items(deliveries: &[Delivery], logprobs: &mut HashMap<u64, std::collections::VecDeque<TokenLogprob>>) -> Vec<Value> {
    deliveries
        .iter()
        .map(|d| match (d.stop, logprobs.get_mut(&d.key).and_then(|q| q.pop_front())) {
            (true, Some(lp)) => json!([d.key, d.token, true, "stop", logprob_value(&lp)]),
            (true, None) => json!([d.key, d.token, true, "stop"]),
            (false, Some(lp)) => json!([d.key, d.token, d.done, logprob_value(&lp)]),
            (false, None) => json!([d.key, d.token, d.done]),
        })
        .collect()
}

/// A delivered token's logprob item tail: `[logprob, [[id, logprob], ..]]` (-inf clamped
/// to the lowest finite f32, like SGLang).
fn logprob_value(lp: &TokenLogprob) -> Value {
    let finite = |x: f32| if x.is_nan() { x } else { x.max(f32::MIN) };
    json!([finite(lp.logprob), lp.top.iter().map(|&(t, v)| json!([t, finite(v)])).collect::<Vec<_>>()])
}

/// One line of the front end. A submission this rank cannot take is [`Inbound::Refused`]: that
/// request ends and the rank goes on. Any other line it cannot read is a broken protocol.
fn read_line(bytes: &[u8], parse: impl Fn(&Value) -> Result<Inbound>) -> Result<Inbound> {
    let v: Value = serde_json::from_slice(bytes).map_err(error)?;
    let parsed = if bytes.len() as u64 > MAX_LINE { Err(error("oversized service frame")) } else { parse(&v) };
    parsed.or_else(|e| match (v["op"].as_str(), v["key"].as_u64()) {
        (Some("submit"), Some(key)) => Ok(Inbound::Refused { key, reason: e.to_string() }),
        _ => Err(e),
    })
}

/// Hands the lines of `input` to the step loop until the front end leaves or breaks the
/// protocol, which is the last message. A line is read whole however long it is: only then is
/// it known whose it was.
fn read_lines(input: &mut impl BufRead, parse: impl Fn(&Value) -> Result<Inbound>, tx: &Sender<Result<Inbound>>) {
    loop {
        let mut bytes = Vec::new();
        let read = input.read_until(b'\n', &mut bytes);
        let message = match read {
            Ok(0) => Err(error("front end disconnected")),
            Ok(_) if bytes.last() != Some(&b'\n') => Err(error("truncated service frame")),
            Ok(_) => read_line(&bytes, &parse),
            Err(e) => Err(error(e)),
        };
        let last = message.is_err();
        if tx.send(message).is_err() || last {
            return;
        }
    }
}

/// Read stdin lines on their own thread; the step loop polls the channel between steps.
fn reader() -> Receiver<Result<Inbound>> {
    let (tx, rx) = channel();
    std::thread::Builder::new()
        .name("glm53-service-reader".into())
        .spawn(move || {
            read_lines(&mut std::io::stdin().lock(), parse_inbound, &tx);
        })
        .expect("service reader thread");
    rx
}

struct Ledger {
    rank: u8,
    active: u32,
    free: BTreeSet<u32>,
    next: u64,
    ids: HashMap<u64, (u32, u64)>,
}
impl Ledger {
    fn new(rank: u8, active: u32) -> Self {
        Self { rank, active, free: (0..active).collect(), next: 0, ids: HashMap::new() }
    }
    fn admit(&mut self, requests: &mut Requests, key: u64, reserved: u32) -> Result<()> {
        let slot = *self.free.iter().next().ok_or_else(|| error("rank ledger has no free slot"))?;
        let id = u32::from(self.rank) * self.active + slot;
        let seq = u64::from(self.rank) + RANKS as u64 * self.next;
        requests.check_admission(id, seq, reserved)?;
        let owner = requests.admit(id, seq, reserved)?;
        if owner != self.rank {
            return Err(error("admission owner differs from this rank"));
        }
        self.free.remove(&slot);
        self.next += 1;
        self.ids.insert(key, (id, seq));
        Ok(())
    }
    /// [`Self::admit`] for a request whose prompt hit the prefix cache: its table borrows
    /// `borrowed` cache-held blocks and the ledgers adopt the hit.
    fn admit_cached(
        &mut self,
        runtime: &mut Runtime,
        requests: &mut Requests,
        key: u64,
        reserved: u32,
        borrowed: &[u32],
    ) -> Result<()> {
        let slot = *self.free.iter().next().ok_or_else(|| error("rank ledger has no free slot"))?;
        let id = u32::from(self.rank) * self.active + slot;
        let seq = u64::from(self.rank) + RANKS as u64 * self.next;
        let owner = runtime.admit_cached(requests, id, seq, reserved, borrowed)?;
        if owner != self.rank {
            return Err(error("admission owner differs from this rank"));
        }
        self.free.remove(&slot);
        self.next += 1;
        self.ids.insert(key, (id, seq));
        Ok(())
    }
    fn retire(&mut self, runtime: &mut Runtime, requests: &mut Requests, key: u64) -> Result<()> {
        let (id, seq) = self.ids.remove(&key).ok_or_else(|| error("retired key is not admitted"))?;
        runtime.retire(requests, id, seq)?;
        self.free.insert(id - u32::from(self.rank) * self.active);
        Ok(())
    }
    fn id(&self, key: u64) -> Result<u32> {
        self.ids.get(&key).map(|x| x.0).ok_or_else(|| error("planned key is not admitted"))
    }
}

/// The stages of a step boundary that work on this rank's requests and prefix cache. The GPUs of
/// every rank are idle meanwhile, so the step event says how long each took.
#[derive(Clone, Copy)]
enum Boundary {
    /// Frames from the front end.
    Intake,
    /// Finished requests: their pages into the cache, then out of the ledgers.
    Finish,
    Retire,
    /// Lookups that order the pending requests.
    Order,
    /// Admission: the lookup, evictions for free pages, into the ledgers, load-backs.
    Match,
    Room,
    Attach,
    Load,
}

/// Time spent in each [`Boundary`] stage since the last step event.
#[derive(Default)]
struct BoundaryClock([Duration; Boundary::Load as usize + 1]);
impl BoundaryClock {
    fn time<T>(&mut self, stage: Boundary, work: impl FnOnce() -> T) -> T {
        let start = std::time::Instant::now();
        let out = work();
        self.add(stage, start);
        out
    }
    fn add(&mut self, stage: Boundary, start: std::time::Instant) {
        self.0[stage as usize] += start.elapsed();
    }
    /// The stages in microseconds when they add up to 0.1 ms or more; starts over.
    fn take(&mut self) -> Option<Vec<u64>> {
        let spent = std::mem::take(&mut self.0);
        (spent.iter().sum::<Duration>() >= Duration::from_micros(100)).then(|| spent.iter().map(|d| d.as_micros() as u64).collect())
    }
}

fn flags(ready: Readiness, stopping: bool, active: bool) -> u32 {
    let mut f = 0;
    if ready.decode {
        f |= DECODE_READY;
    }
    if ready.extend {
        f |= EXTEND_READY;
    }
    if stopping {
        f |= STOP;
    }
    if active {
        f |= ACTIVE;
    }
    f
}

/// MTP drafts per verify step of this worker's scheduler (0 without MTP).
fn drafts(options: &Options) -> usize {
    if options.mtp { usize::from(options.mtp_drafts) } else { 0 }
}

/// Positions this worker's scheduler reserves past `prompt + count`: its ready event's
/// `reservation_extra`, with which the front end admits.
pub(super) fn reservation_extra(options: &Options) -> u32 {
    crate::serve_scheduler::reservation_extra(drafts(options), super::super::capacity::extra_drafts())
}

/// Run the service loop until every rank stopped with no admitted request left. On any
/// error the group is declared failed and the process exits without teardown (dropping
/// the runtime would wait in DeepEP's cross-rank barrier; the error-path gate observed this).
pub(super) fn serve(
    config: &Configuration,
    service: &ServiceConfig,
    mut requests: Requests,
    mut runtime: Runtime,
    tier: Option<super::cache::HostTier>,
    writer: &mut impl Write,
) -> Result<()> {
    let rank = config.options.rank;
    let mut sync = StepSync::open(&service.sync, usize::from(rank), Duration::from_millis(service.sync_timeout_ms))
        .map_err(error)?;
    let served = run(config, service, &mut sync, &mut requests, &mut runtime, tier, writer);
    if let Err(e) = &served {
        sync.fail();
        eprintln!("CAPACITY_WORKER_FATAL {e}");
        std::process::exit(1);
    }
    emit(writer, &json!({"event":"stopped","rank":rank}))?;
    served
}

/// The `refused` event: a submission this rank did not take; its key is free again.
fn refused_event(key: u64, reason: &str) -> Value {
    json!({"event":"refused","keys":[key],"reason":reason})
}

/// The `tiers` event: the tiers this rank runs with and their counters.
fn tiers_event(c: &super::cache::TierCounters, host: bool, disk: bool) -> Value {
    json!({"event":"tiers", "host": host, "disk": disk,
        "host_hit_tokens": c.host_hit_tokens, "host_backup_tokens": c.host_backup_tokens,
        "disk_prefetched_tokens": c.disk_prefetched_tokens,
        "disk_prefetch_unfulfilled_tokens": c.disk_prefetch_unfulfilled_tokens,
        "disk_backup_pages": c.disk_backup_pages, "host_load_slot_full": c.host_load_slot_full,
        "host_write_back_waits": c.host_write_back_waits, "host_write_back_wait_ns": c.host_write_back_wait_ns,
        "host_write_back_dropped_tokens": c.host_write_back_dropped_tokens})
}

/// How long the ranks wait for each other after their startup work (`run`).
const STARTUP_SYNC_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// The rank's host tier, pinned during start-up before the rank reports ready: `None`
/// without the prefix cache or with the tier off (see `host_tier`).
pub(super) fn startup_host_tier(
    service: &ServiceConfig,
    runtime: &Runtime,
    rank: u8,
) -> Result<Option<super::cache::HostTier>> {
    if !service.prefix_cache {
        return Ok(None);
    }
    host_tier(service, runtime, rank)
}

/// How long a `/flush_cache` waits on a rank for the cache copies in flight.
const FLUSH_WAIT: Duration = Duration::from_secs(20);

/// The rank's host tier (and the disk tier behind it) from the service configuration: the
/// host pages are pinned here, once. A size that cannot be pinned is retried smaller (half,
/// a quarter); after that the tier is left off and the server starts without it. Logs the
/// rank's `HOST_TIER` line (the same format on every model).
fn host_tier(service: &ServiceConfig, runtime: &Runtime, rank: u8) -> Result<Option<super::cache::HostTier>> {
    use crate::forward_device::capacity_l2::{cuda::HostPools, AnyCopier};
    use inferground_cache::host_size::{host_tier_log_line, pin_attempts, HostTierPlan};
    if service.host_cache_bytes == 0 {
        return Ok(None);
    }
    let kv = runtime.device_kv();
    let page_bytes = HostPools::page_bytes(&kv);
    let mut plan = HostTierPlan {
        total: service.host_cache_bytes * crate::serve_front::RANKS as u64,
        per_rank: service.host_cache_bytes,
        available: service.host_cache_origin.1.unwrap_or(0),
        off_reason: None,
    };
    let (source, reserve) = (service.host_cache_origin.0.as_str(), service.host_cache_origin.2);
    let started = Instant::now();
    let (pinned, failure) =
        pin_first(&pin_attempts(service.host_cache_bytes, page_bytes), page_bytes, rank, |pages| HostPools::new(&kv, pages));
    plan.off_reason = failure;
    let pin_ms = started.elapsed().as_millis() as u64;
    let pinned_bytes = pinned.as_ref().map_or(0, |(_, pages)| u64::from(*pages) * page_bytes);
    eprintln!("{}", host_tier_log_line(u32::from(rank), &plan, source, reserve, pinned_bytes, pin_ms));
    let Some((pools, pages)) = pinned else { return Ok(None) };
    let pools = Arc::new(pools);
    let disk = service.disk_cache.as_ref().map(|(dir, bytes)| super::cache::DiskTier {
        dir: dir.clone(),
        bytes: *bytes,
        host_io: Arc::clone(&pools) as Arc<dyn inferground_cache::storage::HostPageIo>,
        kv_format: kv_format(&kv),
        files: None,
    });
    Ok(Some(super::cache::HostTier {
        copier: AnyCopier::new(Arc::new(pools.copier())),
        pages,
        page_bytes,
        write_policy: service.host_cache_write_policy,
        write_back_async: service.host_write_back_async,
        disk,
    }))
}

/// Pin the first of `sizes` (bytes, largest first) that `pin` (pages) manages: the copier
/// and its pages, or `None` and why the last attempt failed.
fn pin_first<C>(
    sizes: &[u64],
    page_bytes: u64,
    rank: u8,
    mut pin: impl FnMut(u32) -> std::result::Result<C, String>,
) -> (Option<(C, u32)>, Option<String>) {
    let mut failure = None;
    for &bytes in sizes {
        let pages = u32::try_from(bytes / page_bytes).unwrap_or(u32::MAX);
        match pin(pages) {
            Ok(c) => return (Some((c, pages)), None),
            Err(e) => {
                eprintln!("HOST_TIER_PIN_FAILED {}", json!({"rank": rank, "bytes": bytes, "error": e}));
                failure = Some(format!("pinning {bytes} B of host memory failed: {e}"));
            }
        }
    }
    (None, failure)
}

/// The KV format part of the disk tier's tag: the MLA cache's element type (576 values per
/// token) and the indexer row.
fn kv_format(kv: &crate::forward_device::capacity_l2::cuda::DeviceKv) -> String {
    let mla = match kv.groups[0].row_bytes {
        576 => "fp8",
        1152 => "bf16",
        other => return format!("mla{other}b-idx{}b", kv.groups[1].row_bytes),
    };
    format!("{mla}-mla576-idx{}", kv.groups[1].row_bytes)
}

/// The limits of a rank's scheduler.
fn limits(options: &Options) -> Limits {
    Limits {
        active_per_rank: options.active_per_rank as usize,
        chunk_rows: options.chunk_rows,
        resident_tokens: u64::from(options.resident_tokens),
    }
}

/// The scheduler of a rank, with every rule between its settings; no GPU. The launcher builds
/// one too, to refuse a configuration before any worker starts (`check_settings`).
pub(super) fn scheduler_of(options: &Options, service: &ServiceConfig) -> Result<RankScheduler> {
    let drafts = drafts(options);
    let mut scheduler = RankScheduler::new_with(limits(options), drafts, service.policy).map_err(error)?;
    scheduler.set_decode_after(service.decode_after).map_err(error)?;
    scheduler.set_prefill_decode_interval(service.prefill_decode_interval).map_err(error)?;
    scheduler.set_interval_fill(service.prefill_interval_fill).map_err(error)?;
    scheduler.set_interval_long_prompt(service.prefill_interval_long_prompt).map_err(error)?;
    scheduler.set_interval_min_decode(service.prefill_interval_min_decode).map_err(error)?;
    scheduler.set_prefill_delay(service.prefill_delay).map_err(error)?;
    scheduler.set_mixed(service.mixed_steps).map_err(error)?;
    scheduler.set_aligned_prefill(service.aligned_prefill).map_err(error)?;
    scheduler.set_admit_to_prefill(service.shortest_prefill_first);
    scheduler.set_shortest_prefill_aging(service.shortest_prefill_aging);
    scheduler.set_shortest_prefill_aging_grace(service.shortest_prefill_aging_grace);
    scheduler.set_lookup_drafts(service.lookup_drafts).map_err(error)?;
    scheduler.set_adaptive_drafts(service.adaptive_drafts).map_err(error)?;
    // Wide verify: verify rows take the extend path only as they do in mixed steps.
    let (widest, active) = (crate::serving_batch::MAX_DECODE_ROWS, options.active_per_rank);
    let sequences = (active as usize).min(32);
    if (1 + drafts) * sequences > widest && !service.mixed_steps {
        // Mixed steps belong to prefill-first: under `compatible` the policy is the key to change.
        let needs = match service.policy {
            crate::serve_scheduler::Policy::PrefillFirst => "mixed_steps = true",
            crate::serve_scheduler::Policy::Compatible => "policy = \"prefill_first\" with mixed_steps = true",
        };
        return Err(error(format!(
            "mtp_drafts = {drafts} with active_per_rank = {active} needs {needs}, or mtp_drafts of {} or less: a verify step would have more than {widest} rows",
            widest / sequences - 1
        )));
    }
    Ok(scheduler)
}

fn run(
    config: &Configuration,
    service: &ServiceConfig,
    sync: &mut StepSync,
    requests: &mut Requests,
    runtime: &mut Runtime,
    tier: Option<super::cache::HostTier>,
    writer: &mut impl Write,
) -> Result<()> {
    let options = config.options;
    let limits = limits(&options);
    let mut scheduler = scheduler_of(&options, service)?;
    // Debug-only measurements, from this process's environment.
    scheduler.set_unverified_drafts(super::super::capacity::extra_drafts());
    scheduler.set_draft_accept(super::super::capacity::draft_accept());
    scheduler.set_first_chunk(super::super::capacity::first_chunk()).map_err(error)?;
    let mut ledger = Ledger::new(options.rank, options.active_per_rank);
    let mut cache = if service.prefix_cache {
        // The host tier was pinned before the ready event (`startup_host_tier`).
        let cache = super::cache::RankCache::new(options.mtp, tier)?;
        // The tiers this rank runs with (a pin or a disk directory may have failed).
        let (host, disk) = cache.tiers();
        emit(writer, &tiers_event(&cache.counters(), host, disk))?;
        Some(cache)
    } else {
        None
    };
    // The ranks finish their startup work (pinning the host tier before the ready event
    // takes from under a minute to several, differently on each rank) at different times:
    // meet once, with a timeout that covers it, before the first step's exchange under the
    // step timeout.
    sync.exchange_within(StepWord::default(), STARTUP_SYNC_TIMEOUT).map_err(error)?;
    let mut reported = super::cache::TierCounters::default();
    // Host hits at the last step that waited for its load-backs, and the write-back wait at the
    // last step event.
    let mut stepped = (0u64, 0u64);
    let mut clock = BoundaryClock::default();
    let mut known: BTreeSet<u64> = BTreeSet::new();
    let mut reservations: HashMap<u64, u32> = HashMap::new();
    // Prefix-cache namespaces of the salted requests, from submission to retirement.
    let mut salts: HashMap<u64, String> = HashMap::new();
    // Device sampling extras of the admitted and pending requests (penalty slots, logprobs).
    let mut extras_state: HashMap<u64, ExtrasState> = HashMap::new();
    // Requests that failed alone (`Output::failed`): their pages never reach the prefix
    // cache, whatever their rows hold.
    let mut failed_alone: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // Shortest prefill first: step boundaries since the pending requests were last ordered.
    // Shortest prefill first: the epoch of the last share of the pending requests' lookups.
    let mut ordered_at = None;
    let neutral = Arc::new(SamplingExtras::default());
    // Negative control of the constrained-decoding gate: masks are received but not applied.
    let skip_grammar = std::env::var_os("GLM53_DEBUG_GRAMMAR_SKIP_MASK").is_some_and(|v| v == "1");
    let overlap = grammar_overlap()?;
    if overlap {
        eprintln!("{} rank={} on", crate::serve_launch::GRAMMAR_OVERLAP, options.rank);
    }
    let mut inbound = Inbox::new(reader());
    let mut stopping = false;
    let mut held = service.hold;
    // Debug-only nsys window (measurement stages): the CUDA profiler runs from the first
    // through the last listed service step.
    let profile = super::profile_epochs()?;
    #[cfg(feature = "fault-injection")]
    let mut fault_fired = false;
    loop {
        let loop_start = monotonic_ns();
        let mut retired = Vec::new();
        let intake = std::time::Instant::now();
        loop {
            match inbound.next(held) {
                Ok(Ok(Inbound::Flush { device, host })) => {
                    // Every page the tree holds is unlocked once no request is known here; the
                    // copies in flight land first (at most FLUSH_WAIT).
                    if known.is_empty() {
                        match cache.as_mut() {
                            Some(cache) => match cache.flush(device, host, requests, FLUSH_WAIT)? {
                                FlushOutcome::Flushed { device, host } => {
                                    emit(writer, &json!({"event":"flushed","tokens":device + host}))?
                                }
                                FlushOutcome::Busy { write_throughs, backups } => {
                                    emit(writer, &json!({"event":"flushed","copies":write_throughs + backups}))?
                                }
                            },
                            None => emit(writer, &json!({"event":"flushed","tokens":0}))?,
                        }
                    } else {
                        emit(writer, &json!({"event":"flushed","busy":true}))?;
                    }
                }
                Ok(Ok(Inbound::Release)) => {
                    if !held {
                        return Err(error("release without a hold"));
                    }
                    held = false;
                }
                Ok(Ok(Inbound::Mask { key, epoch, rows })) => {
                    // A mask for a request that retired meanwhile is dropped.
                    if let Some(g) = extras_state.get_mut(&key).and_then(|e| e.grammar.as_mut()) {
                        if g.awaiting != Some(epoch) || g.masks.is_some() {
                            return Err(error("a mask frame for a step its request does not wait on"));
                        }
                        g.masks = Some(rows);
                        g.awaiting = None;
                        scheduler.set_held(key, false);
                    }
                }
                Ok(Ok(Inbound::Submit { key, prompt, count, stops, sampling, extras, grammar, cache_salt })) => {
                    let reserve = scheduler.reservation_for(prompt.len(), count);
                    if known.contains(&key) {
                        return Err(error("a submission with the key of a live request"));
                    }
                    if stopping || reserve > crate::serve_scheduler::request_limit(limits.resident_tokens) {
                        let reason = if stopping { "the service is stopping" } else { "the request does not fit the rank" };
                        emit(writer, &refused_event(key, reason))?;
                        continue;
                    }
                    known.insert(key);
                    reservations.insert(key, reserve as u32);
                    if let Some(salt) = cache_salt {
                        salts.insert(key, salt);
                    }
                    if extras.is_some() || grammar.is_some() {
                        extras_state.insert(
                            key,
                            ExtrasState {
                                extras: Arc::new(extras.unwrap_or_default()),
                                recorded: 0,
                                reset: false,
                                grammar: grammar.map(|first| GrammarState { masks: Some(vec![first]), awaiting: None }),
                            },
                        );
                    }
                    scheduler.submit_sampled(key, prompt, count, stops, sampling);
                }
                Ok(Ok(Inbound::Refused { key, reason })) => {
                    eprintln!("service rank {}: request {key} refused: {reason}", options.rank);
                    emit(writer, &refused_event(key, &reason))?;
                }
                Ok(Ok(Inbound::Cancel { key })) => {
                    if scheduler.cancel(key) == Cancelled::Retired {
                        known.remove(&key);
                        reservations.remove(&key);
                        salts.remove(&key);
                        extras_state.remove(&key);
                        retired.push(key);
                    }
                }
                Ok(Ok(Inbound::Stop)) => {
                    stopping = true;
                    for key in known.clone() {
                        if scheduler.cancel(key) == Cancelled::Retired {
                            known.remove(&key);
                            reservations.remove(&key);
                            salts.remove(&key);
                            extras_state.remove(&key);
                            retired.push(key);
                        }
                    }
                }
                Ok(Err(e)) => return Err(e),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(error("service reader ended")),
            }
        }
        clock.add(Boundary::Intake, intake);
        if let Some(cache) = cache.as_mut() {
            // Hand each finished request's pages to the cache before it retires.
            for (key, tokens, prompt_len) in scheduler.retire_finished_with_tokens() {
                if failed_alone.remove(&key) {
                    cache.release(key, requests)?;
                } else {
                    let (salt, id) = (salts.get(&key).map(String::as_str), ledger.id(key)?);
                    clock.time(Boundary::Finish, || cache.finish(key, salt, &tokens, prompt_len, requests, id))?;
                }
                clock.time(Boundary::Retire, || ledger.retire(runtime, requests, key))?;
                known.remove(&key);
                reservations.remove(&key);
                salts.remove(&key);
                extras_state.remove(&key);
                retired.push(key);
            }
            cache.check_events(requests)?;
            let counters = cache.counters();
            if counters != reported {
                reported = counters;
                let (host, disk) = cache.tiers();
                emit(writer, &tiers_event(&counters, host, disk))?;
            }
        } else {
            for key in scheduler.retire_finished() {
                failed_alone.remove(&key);
                ledger.retire(runtime, requests, key)?;
                known.remove(&key);
                reservations.remove(&key);
                salts.remove(&key);
                extras_state.remove(&key);
                retired.push(key);
            }
        }
        if !retired.is_empty() {
            emit(writer, &json!({"event":"retired","keys":retired}))?;
        }
        // Order the pending requests: one that arrived at once, the others again every so often,
        // so that the prefixes they wait for stay recent and are not evicted under them.
        if let Some(cache) = cache.as_mut().filter(|_| service.shortest_prefill_first && !stopping && scheduler.pending_len() > 0) {
            let epoch = scheduler.epoch();
            let share = epoch % ORDER_PENDING_STRIDE == 0 && ordered_at != Some(epoch);
            let calls = if share { (ORDER_PENDING_EVERY / ORDER_PENDING_STRIDE) as usize } else { 0 };
            clock.time(Boundary::Order, || scheduler.order_pending(calls, |key, prompt| cache.peek(salts.get(&key).map(String::as_str), prompt)))?;
            if share {
                ordered_at = Some(epoch);
            }
        }
        let mut hits: Vec<(u64, u32, u32)> = Vec::new();
        let admitted = if stopping {
            Vec::new()
        } else {
            scheduler.admit_placed(|key, prompt| -> Result<bool> {
                let reserved = reservations[&key];
                let Some(cache) = cache.as_mut() else {
                    ledger.admit(requests, key, reserved)?;
                    return Ok(true);
                };
                let hit = clock.time(Boundary::Match, || cache.admit(key, salts.get(&key).map(String::as_str), prompt, requests))?;
                // The scheduler's reservations cover every active request whole, so cached
                // pages are the only shortfall: unlocked ones are evicted here, and locked
                // ones (a host write-through in flight) keep the request queued until a
                // later step boundary, after the copy lands.
                if !clock.time(Boundary::Room, || cache.make_room(reserved, hit.blocks.len(), requests))? {
                    cache.release(key, requests)?;
                    return Ok(false);
                }
                clock.time(Boundary::Attach, || ledger.admit_cached(runtime, requests, key, reserved, &hit.blocks))?;
                if hit.cached() > 0 {
                    hits.push((key, hit.cached(), hit.hit.host_len));
                }
                Ok(true)
            })?
        };
        if let Some(cache) = cache.as_mut() {
            clock.time(Boundary::Load, || cache.start_loads())?;
        }
        let mut cached = Vec::new();
        for (key, prefix, host) in hits {
            scheduler.set_cached_prefix(key, prefix as usize).map_err(error)?;
            cached.push(json!([key, prefix, host]));
        }
        if !admitted.is_empty() {
            let mut event = json!({"event":"admitted","keys":admitted});
            // With the prefix cache on, also without a hit: each of these prompts was looked up.
            if cache.is_some() {
                event["cached"] = json!(cached);
            }
            emit(writer, &event)?;
        }
        let ready = scheduler.readiness();
        let (short, long) = scheduler.extend_lengths();
        let word = StepWord {
            epoch: scheduler.epoch(),
            flags: flags(ready, stopping, scheduler.active_len() > 0 || scheduler.pending_len() > 0)
                | if scheduler.partial() { PARTIAL_EXTEND } else { 0 }
                | if scheduler.wide_decode() { WIDE_DECODE } else { 0 }
                | if long { LONG_EXTEND } else { 0 }
                | if short { SHORT_EXTEND } else { 0 },
            decoding: scheduler.decoding_len(),
            // Adaptive depth: this rank's part of the depth decision; then its waiting prompt rows.
            reserved: {
                let sums = scheduler.depth_sums();
                [sums[0], sums[1], sums[2], scheduler.waiting_rows()]
            },
        };
        let words = sync.exchange(word).map_err(error)?;
        let sync_done = monotonic_ns();
        if words.iter().any(|w| w.epoch != word.epoch) {
            return Err(error("ranks disagree on the step epoch"));
        }
        if words.iter().all(|w| w.flags & STOP != 0 && w.flags & ACTIVE == 0) {
            return Ok(());
        }
        let all = words.iter().fold(Readiness::default(), |a, w| {
            a.union(Readiness { decode: w.flags & DECODE_READY != 0, extend: w.flags & EXTEND_READY != 0 })
        });
        let census = Census {
            ranks: words.len(),
            extend_ranks: words.iter().filter(|w| w.flags & EXTEND_READY != 0).count(),
            partial: words.iter().any(|w| w.flags & PARTIAL_EXTEND != 0),
            waiting_rows: words.iter().map(|w| u64::from(w.reserved[3])).sum(),
            decoding: words.iter().map(|w| u64::from(w.decoding)).sum(),
            long_extend: words.iter().any(|w| w.flags & LONG_EXTEND != 0),
            short_extend: words.iter().any(|w| w.flags & SHORT_EXTEND != 0),
        };
        let Some(phase) = scheduler.decide_with(all, census) else {
            std::thread::sleep(Duration::from_micros(200));
            continue;
        };
        // Adaptive depth: the drafts this step produces, the same on every rank.
        let sums = words.iter().fold([0u64; 3], |sum, w| {
            [0, 1, 2].map(|index| sum[index] + u64::from(w.reserved[index]))
        });
        let step_drafts = scheduler.decide_drafts(sums[0], sums[1], sums[2]);
        let plan = scheduler.plan(phase).map_err(error)?;
        let ids = plan.chunks.iter().map(|c| ledger.id(c.key)).collect::<Result<Vec<_>>>()?;
        let chunks: Vec<Chunk<'_>> = plan
            .chunks
            .iter()
            .zip(&ids)
            .map(|(c, &request_id)| Chunk {
                request_id,
                tokens: &c.tokens,
                phase: match c.phase {
                    // With MTP a decode chunk is [bonus, drafts].
                    Phase::Decode if c.tokens.len() > 1 => RequestPhase::Verify,
                    Phase::Decode => RequestPhase::Decode,
                    Phase::Extend => RequestPhase::Extend,
                },
            })
            .collect();
        let next: Vec<(u32, u32)> = plan
            .chunks
            .iter()
            .zip(&ids)
            .filter_map(|(c, &request_id)| c.next.map(|token| (request_id, token)))
            .collect();
        let outputs = plan.outputs.iter().map(|&k| ledger.id(k)).collect::<Result<Vec<_>>>()?;
        // Wide verify: a pure verify step with more rows on some rank than the decode path takes
        // runs in the extend mode on every rank, as the verify rows of a mixed step do.
        // Debug-only (`GLM53_DEBUG_VERIFY_EXTEND`): every pure verify step does.
        let wide = phase == Phase::Decode
            && (words.iter().any(|w| w.flags & WIDE_DECODE != 0)
                || (service.mixed_steps && super::super::capacity::verify_extend()));
        let mode = match phase {
            Phase::Decode if wide => CollectiveMode::Extend,
            Phase::Decode => CollectiveMode::Decode,
            Phase::Extend => CollectiveMode::Extend,
        };
        let rows: usize = chunks.iter().map(|c| c.tokens.len()).sum();
        // Decoding requests in this step (in an extend step: mixed steps).
        let decodes = plan.chunks.iter().filter(|c| c.phase == Phase::Decode).count();
        // Test builds: fire once, at the first decode step from the configured epoch on,
        // so the injected DSA status hits a decode (with MTP, a verify) step.
        #[cfg(feature = "fault-injection")]
        if let Some((rank, epoch)) = service.fault {
            if rank == options.rank && plan.epoch >= epoch && phase == Phase::Decode && !fault_fired {
                fault_fired = true;
                crate::serving_dsa::arm_status_fault();
            }
        }
        #[cfg(not(feature = "fault-injection"))]
        let _ = service.fault;
        if profile.is_some_and(|(first, _)| first == plan.epoch) {
            super::profiler(true)?;
        }
        // Device sampling: the step's sampling requests; none in a greedy
        // step, which then runs exactly as measured.
        let mut step = Vec::new();
        let mut late: Vec<Awaited> = Vec::new();
        for &k in &plan.outputs {
            if scheduler.sampling_of(k).is_some() {
                let id = ledger.id(k)?;
                let slot = id - u32::from(ledger.rank) * ledger.active;
                let waits = awaited(&extras_state, k, id, overlap);
                late.extend(waits);
                if let Some(s) = step_sampling(&scheduler, &mut extras_state, &neutral, k, slot, skip_grammar, waits.is_some())? {
                    step.push((id, s));
                }
            }
        }
        let step_sampling = step;
        if !step_sampling.is_empty() {
            runtime.set_step_sampling(step_sampling);
        }
        // Only prompt rows read pages a load-back may still be filling, or write pages a
        // write-back may still be copying: this step waits for the copies on the GPU, the decode
        // steps before it did not.
        let prompt_rows = plan.chunks.iter().any(|c| c.phase == Phase::Extend);
        let awaited = match cache.as_mut() {
            Some(cache) if prompt_rows => cache.await_copies()?,
            _ => Default::default(),
        };
        if let Some(cache) = cache.as_ref().filter(|_| prompt_rows) {
            cache.check_prompt_step()?;
        }
        // The masks this step takes late, and how long it waited for them.
        let (mut cancelled, mut mask_wait) = (Vec::new(), Duration::ZERO);
        let mut wait = || {
            let asked = Instant::now();
            let answers = inbound.masks(&late, MASK_TIMEOUT)?;
            mask_wait = asked.elapsed();
            cancelled = answers.cancelled;
            Ok(if skip_grammar { Vec::new() } else { answers.masks })
        };
        let wait: Option<&mut LateMasks<'_>> = if late.is_empty() { None } else { Some(&mut wait) };
        let depth = if options.mtp { u8::try_from(step_drafts).map_err(error)? } else { options.mtp_drafts };
        let forward_start = monotonic_ns();
        let output = runtime.forward_drafts(plan.epoch, requests, &chunks, mode, &outputs, false, &next, depth, wait)?;
        let forward_done = monotonic_ns();
        // Cancelled while the step ran: it sampled them without masks, so nothing of it is
        // delivered; they retire at the next step boundary.
        for &key in &cancelled {
            scheduler.cancel(key);
        }
        if profile.is_some_and(|(_, last)| last == plan.epoch) {
            super::profiler(false)?;
        }
        // Group the emitted tokens by output request; a verify request may emit two.
        let mut emitted: Vec<Vec<u32>> = Vec::with_capacity(outputs.len());
        let mut order = Vec::with_capacity(outputs.len());
        for p in &output.predictions {
            if order.last() == Some(&p.request_id) {
                emitted.last_mut().expect("grouped prediction").push(p.token_id);
            } else {
                order.push(p.request_id);
                emitted.push(vec![p.token_id]);
            }
        }
        if order != outputs {
            return Err(error("prediction identities differ from the plan"));
        }
        // Drafts arrive grouped by output request as well (two in a row with two drafts per step).
        let drafts: Option<Vec<Vec<u32>>> = match &output.drafts {
            Some(drafts) => {
                let mut grouped: Vec<Vec<u32>> = Vec::with_capacity(outputs.len());
                let mut ids = Vec::with_capacity(outputs.len());
                for d in drafts {
                    if ids.last() == Some(&d.request_id) {
                        grouped.last_mut().expect("grouped draft").push(d.token_id);
                    } else {
                        ids.push(d.request_id);
                        grouped.push(vec![d.token_id]);
                    }
                }
                if ids != outputs {
                    return Err(error("draft identities differ from the plan"));
                }
                Some(grouped)
            }
            None => None,
        };
        let tokens = output.predictions.len();
        // Requests this step could not serve fail alone: cancelled before their (placeholder)
        // tokens are delivered, so nothing of this step reaches the client; the front end ends
        // each with its reason and the rank retires it at the next step boundary.
        let mut failed = Vec::with_capacity(output.failed.len());
        for (request_id, reason) in &output.failed {
            let index = outputs.iter().position(|id| id == request_id).ok_or_else(|| error("a failure of an unplanned request"))?;
            let key = plan.outputs[index];
            eprintln!("capacity-service: request {key} failed alone: {reason}");
            if scheduler.cancel(key) == Cancelled::Retired {
                return Err(error("a planned request was still pending"));
            }
            failed_alone.insert(key);
            failed.push(json!([key, reason]));
        }
        // Debug-only deeper drafts (`GLM53_DEBUG_EXTRA_DRAFTS`): per output request its key, the
        // tokens it emitted and the MTP layer's drafts after them, verified ones first.
        let deeper: Option<Vec<Value>> = match (&drafts, &output.unverified_drafts) {
            (Some(drafts), Some(unverified)) if unverified.len() == outputs.len() => Some(
                plan.outputs
                    .iter()
                    .zip(&emitted)
                    .zip(drafts.iter().zip(unverified))
                    .map(|((key, emitted), (drafts, unverified))| json!([key, emitted, drafts, unverified]))
                    .collect(),
            ),
            _ => None,
        };
        let deliveries = scheduler.complete_emitted(&plan, &emitted, drafts.as_deref()).map_err(error)?;
        let continuing = plan.outputs.iter().copied().filter(|&k| !failed.iter().any(|f| f[0] == k));
        let drafts_of = ask_masks(&mut scheduler, &mut extras_state, continuing, plan.epoch, overlap);
        // Logprobs of the requests that asked for them, consumed in delivery order.
        let mut logprobs: HashMap<u64, std::collections::VecDeque<TokenLogprob>> = HashMap::new();
        for (request_id, values) in &output.logprobs {
            let index = outputs.iter().position(|id| id == request_id).ok_or_else(|| error("logprobs for an unplanned request"))?;
            logprobs.insert(plan.outputs[index], values.iter().cloned().collect());
        }
        let items = step_items(&deliveries, &mut logprobs);
        let mode = if phase == Phase::Extend { "e" } else { "d" };
        let mut event = json!({"event":"step","epoch":plan.epoch,"mode":mode,"rows":rows,"decodes":decodes,"lookups":plan.lookups,"tokens":tokens,"items":items,
            "t":[loop_start, sync_done, forward_start, forward_done],
            "kv_used":super::cache::kv_pages_used(requests, cache.as_ref()),
            "gpu_ms":output.gpu_ms,"gpu_gap_ms":output.gpu_gap_ms,
            "host_enqueue_ms":output.host_enqueue_ms,
            "host_enqueue_cpu_ms":output.host_enqueue_cpu_ms,
            "verify_graph":output.verify_graph,
            "verify_graph_b":output.verify_graph_b,
            "backlog":scheduler.prefill_backlog()});
        // Debug-only step profile (the host critical path): host stages and the second
        // draft's GPU span and gap.
        if !failed.is_empty() {
            event["failed"] = json!(failed);
        }
        if let Some(c) = cache.as_ref().map(|c| c.counters()) {
            if awaited.write_backs {
                event["awaits_write_back"] = json!(1);
            }
            if awaited.loads {
                event["loaded"] = json!(c.host_hit_tokens - stepped.0);
                stepped.0 = c.host_hit_tokens;
            }
            if c.host_write_back_wait_ns > stepped.1 {
                event["write_back_ns"] = json!(c.host_write_back_wait_ns - stepped.1);
                stepped.1 = c.host_write_back_wait_ns;
            }
        }
        if let Some(spent) = clock.take() {
            event["boundary_us"] = json!(spent);
        }
        if wide {
            event["wide"] = json!(1);
        }
        if service.adaptive_drafts {
            event["drafts"] = json!(step_drafts);
        }
        if let Some(deeper) = deeper {
            event["deeper_drafts"] = json!(deeper);
        }
        if !drafts_of.is_empty() {
            event["drafts_of"] = json!(drafts_of);
        }
        if !late.is_empty() {
            event["mask_wait_us"] = json!(mask_wait.as_micros() as u64);
        }
        if super::super::capacity::step_profile() {
            event["host_stage_ms"] = json!(output.host_stage_ms);
            event["gpu_b_ms"] = json!(output.gpu_b_ms);
            event["gpu_ab_gap_ms"] = json!(output.gpu_ab_gap_ms);
        }
        emit(writer, &event)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_boundary_clock_reports_each_stage_once_and_only_when_it_took_time() {
        let mut clock = BoundaryClock::default();
        assert_eq!(clock.take(), None);
        let started = std::time::Instant::now() - Duration::from_millis(3);
        clock.add(Boundary::Finish, started);
        assert_eq!(clock.time(Boundary::Load, || 7), 7);
        let spent = clock.take().unwrap();
        assert_eq!(spent.len(), Boundary::Load as usize + 1);
        assert!(spent[Boundary::Finish as usize] >= 3000 && spent[Boundary::Retire as usize] == 0);
        assert_eq!(clock.take(), None);
    }

    /// A pin that fails is retried smaller; after the last size the rank runs without the
    /// host tier (and says why).
    #[test]
    fn a_failed_pin_is_retried_smaller_then_turned_off() {
        let sizes = inferground_cache::host_size::pin_attempts(64 * 1024, 1024);
        assert_eq!(sizes, vec![64 * 1024, 32 * 1024, 16 * 1024]);
        let mut tried = Vec::new();
        let (got, why) = pin_first(&sizes, 1024, 0, |pages| {
            tried.push(pages);
            if pages <= 32 { Ok(pages) } else { Err("out of memory".to_string()) }
        });
        assert_eq!((got, why, tried.clone()), (Some((32, 32)), None, vec![64, 32]));
        tried.clear();
        let (got, why) = pin_first(&sizes, 1024, 0, |pages| -> std::result::Result<(), String> {
            tried.push(pages);
            Err("out of memory".into())
        });
        assert!(got.is_none());
        assert_eq!(tried, vec![64, 32, 16]);
        assert!(why.unwrap().contains("16384 B"));
    }
    #[test]
    fn service_frames_have_exact_shapes() {
        let ok = |s: &str| parse_inbound(&serde_json::from_str(s).unwrap()).is_ok();
        assert!(ok(r#"{"op":"submit","key":3,"input_ids":[1,2],"max_new_tokens":4}"#));
        assert!(ok(r#"{"op":"cancel","key":3}"#));
        assert!(ok(r#"{"op":"flush"}"#));
        assert!(ok(r#"{"op":"flush","tier":"device"}"#));
        assert!(ok(r#"{"op":"flush","tier":"host"}"#));
        assert!(ok(r#"{"op":"flush","tier":"all"}"#));
        assert!(!ok(r#"{"op":"flush","tier":"storage"}"#));
        assert!(!ok(r#"{"op":"flush","depth":"device"}"#));
        assert!(ok(r#"{"op":"stop"}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[],"max_new_tokens":4}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[154880],"max_new_tokens":4}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":0}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"x":1}"#));
        assert!(ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[154820,154827]}"#));
        assert!(ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[],"min_new_tokens":4}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"min_new_tokens":5}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[154880]}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":7}"#));
        assert!(ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"sampling":{"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.0,"seed":5}}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"sampling":{"temperature":0.0,"top_p":0.9,"top_k":40,"min_p":0.0,"seed":5}}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"sampling":{"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.0}}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"sampling":{"temperature":0.7,"top_p":1.5,"top_k":40,"min_p":0.0,"seed":5}}"#));
        let sampled = r#""sampling":{"temperature":1.0,"top_p":1.0,"top_k":1,"min_p":0.0,"seed":0}"#;
        let with = |extras: &str| format!(r#"{{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,{sampled},"extras":{extras}}}"#);
        assert!(ok(&with(r#"{"frequency_penalty":0.5,"logit_bias":[[7,-1.5]],"logprobs":5}"#)));
        assert!(ok(&with(r#"{"repetition_penalty":1.3}"#)));
        assert!(ok(&with("{}")));
        for bad in [
            r#"{"frequency_penalty":2.5}"#,
            r#"{"repetition_penalty":0}"#,
            r#"{"logit_bias":[[154880,1.0]]}"#,
            r#"{"logit_bias":[[7]]}"#,
            r#"{"logprobs":21}"#,
            r#"{"temperature":1}"#,
        ] {
            assert!(!ok(&with(bad)), "{bad}");
        }
        // Extras ride on a sampling object only.
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"extras":{"logprobs":1}}"#));
        // A cache salt is a nonempty string, with or without the other optional fields.
        let salt = |frame: &str| match parse_inbound(&serde_json::from_str(frame).unwrap()) {
            Ok(Inbound::Submit { cache_salt, .. }) => Ok(cache_salt),
            Ok(_) => panic!("not a submit"),
            Err(e) => Err(e.to_string()),
        };
        assert_eq!(salt(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4}"#), Ok(None));
        assert_eq!(salt(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"cache_salt":"t"}"#), Ok(Some("t".into())));
        assert!(salt(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"cache_salt":""}"#).is_err());
        assert!(salt(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"cache_salt":7}"#).is_err());
        let long = format!(r#"{{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"cache_salt":"{}"}}"#, "s".repeat(4097));
        assert!(salt(&long).is_err());
        let all = format!(
            r#"{{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[1],"min_new_tokens":1,{sampled},"extras":{{}},"grammar":"{}","cache_salt":"t"}}"#,
            base64::Engine::encode(&base64::engine::general_purpose::STANDARD, vec![0u8; MASK_WORDS * 4])
        );
        assert_eq!(salt(&all), Ok(Some("t".into())));
        let parsed = parse_extras(&serde_json::from_str(r#"{"presence_penalty":-0.5,"logit_bias":[[7,2.0]],"logprobs":3}"#).unwrap()).unwrap();
        assert_eq!(
            parsed,
            SamplingExtras { presence_penalty: -0.5, logit_bias: vec![(7, 2.0)], logprobs: Some(3), ..Default::default() }
        );
        assert_eq!(logprob_value(&TokenLogprob { logprob: f32::NEG_INFINITY, top: vec![(4, -0.25)] }), json!([f32::MIN, [[4, -0.25]]]));
        assert!(!ok(r#"{"op":"cancel","key":-1}"#));
        assert!(!ok(r#"{"op":"stop","now":true}"#));
        assert!(!ok(r#"{"op":"pause"}"#));
    }
    /// A verify step that stops in the middle: the delivered tokens, then the stop token, take
    /// the request's logprob entries in order (the entry of the token after the stop is dropped
    /// with it); a request without logprobs keeps the plain stop item.
    #[test]
    fn a_stop_item_carries_the_stop_token_logprob() {
        let entry = |logprob: f32, id: u32| TokenLogprob { logprob, top: vec![(id, logprob), (2, -4.0)] };
        let queue = [entry(-0.5, 5), entry(-0.25, 1), entry(-2.0, 8)].into_iter().collect();
        let mut logprobs = HashMap::from([(3u64, queue)]);
        let deliveries = [
            Delivery { key: 3, token: 5, done: false, stop: false },
            Delivery { key: 3, token: 1, done: true, stop: true },
            Delivery { key: 4, token: 1, done: true, stop: true },
            Delivery { key: 6, token: 9, done: false, stop: false },
        ];
        assert_eq!(
            step_items(&deliveries, &mut logprobs),
            vec![
                json!([3, 5, false, [-0.5, [[5, -0.5], [2, -4.0]]]]),
                json!([3, 1, true, "stop", [-0.25, [[1, -0.25], [2, -4.0]]]]),
                json!([4, 1, true, "stop"]),
                json!([6, 9, false]),
            ]
        );
    }
    #[test]
    fn step_flags_encode_readiness_stop_and_activity() {
        let r = Readiness { decode: true, extend: false };
        assert_eq!(flags(r, false, true), DECODE_READY | ACTIVE);
        assert_eq!(flags(Readiness { decode: false, extend: true }, true, false), EXTEND_READY | STOP);
    }

    #[test]
    fn step_extras_reset_the_slot_once_record_new_outputs_and_mask_before_min_new() {
        use crate::serve_scheduler::Limits;
        let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
        let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
        let sampling = RequestSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 0 };
        s.submit_sampled(6, (0..10).collect(), 100, Stops::new(vec![9], 2), Some(sampling));
        s.submit_sampled(7, (0..10).collect(), 100, Stops::none(), Some(sampling));
        s.admit();
        let mut state = HashMap::new();
        let penalized = Arc::new(SamplingExtras { frequency_penalty: 0.5, ..Default::default() });
        state.insert(6, ExtrasState { extras: penalized.clone(), recorded: 0, reset: false, grammar: None });
        let neutral = Arc::new(SamplingExtras::default());
        // Before any output: the slot is cleared, both rows of min_new are masked.
        let first = step_sampling(&s, &mut state, &neutral, 6, 2, false, false).unwrap().unwrap().extras.unwrap();
        assert_eq!((first.reset, first.committed.clone(), first.masked.clone(), first.masked_rows), (true, vec![], vec![9], 2));
        // A plain sampled request has no extras at all.
        assert_eq!(step_sampling(&s, &mut state, &neutral, 7, 3, false, false).unwrap().unwrap().extras, None);
        let p = s.plan(Phase::Extend).unwrap();
        assert!(p.outputs.contains(&6));
        let emitted: Vec<Vec<u32>> = p.outputs.iter().map(|&k| vec![if k == 6 { 4 } else { 5 }]).collect();
        let drafts = vec![vec![1; p.drafts]; p.outputs.len()];
        s.complete_emitted(&p, &emitted, Some(&drafts)).unwrap();
        // One output: recorded once, no second reset, one masked row left.
        let next = step_sampling(&s, &mut state, &neutral, 6, 2, false, false).unwrap().unwrap().extras.unwrap();
        assert_eq!((next.reset, next.committed.clone(), next.masked_rows), (false, vec![4], 1));
        let again = step_sampling(&s, &mut state, &neutral, 6, 2, false, false).unwrap().unwrap().extras.unwrap();
        assert!(again.committed.is_empty());
        // Greedy requests take no sampling.
        s.submit_with(8, (0..10).collect(), 4, Stops::none());
        assert!(step_sampling(&s, &mut state, &neutral, 8, 1, false, false).unwrap().is_none());
    }

    #[test]
    fn mask_frames_round_trip_the_front_end_encoding() {
        let mut words = vec![0u32; MASK_WORDS];
        words[0] = 0b1011;
        words[MASK_WORDS - 1] = 0x8000_0001;
        let text = crate::serve_front::mask_text(&words);
        assert_eq!(&*parse_mask(&json!(text)).unwrap(), words.as_slice());
        assert!(parse_mask(&json!(crate::serve_front::mask_text(&words[1..]))).is_err());
        assert!(parse_mask(&json!("not base64!")).is_err());
        let ok = |text: String| parse_inbound(&serde_json::from_str(&text).unwrap()).is_ok();
        let row = crate::serve_front::mask_text(&words);
        assert!(ok(format!(r#"{{"op":"mask","key":3,"epoch":9,"rows":["{row}","{row}"]}}"#)));
        assert!(!ok(r#"{"op":"mask","key":3,"epoch":9,"rows":[]}"#.to_string()));
        let sampled = r#""sampling":{"temperature":1.0,"top_p":1.0,"top_k":1,"min_p":0.0,"seed":0}"#;
        assert!(ok(format!(r#"{{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,{sampled},"grammar":"{row}"}}"#)));
        assert!(!ok(format!(r#"{{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"grammar":"{row}"}}"#)));
    }

    fn mask(key: u64, epoch: u64, word: u32) -> Inbound {
        Inbound::Mask { key, epoch, rows: vec![vec![word].into()] }
    }
    fn inbox(frames: Vec<Inbound>) -> (std::sync::mpsc::Sender<Result<Inbound>>, Inbox) {
        let (tx, rx) = channel();
        frames.into_iter().for_each(|f| tx.send(Ok(f)).unwrap());
        (tx, Inbox::new(rx))
    }
    /// The frames an inbox hands out next, by name and key.
    fn drained(inbox: &mut Inbox) -> Vec<(&'static str, u64)> {
        std::iter::from_fn(|| inbox.next(false).ok().map(|f| f.unwrap()))
            .map(|f| match f {
                Inbound::Mask { key, .. } => ("mask", key),
                Inbound::Cancel { key } => ("cancel", key),
                Inbound::Refused { key, .. } => ("refused", key),
                Inbound::Submit { key, .. } => ("submit", key),
                Inbound::Stop => ("stop", 0),
                Inbound::Release => ("release", 0),
                Inbound::Flush { .. } => ("flush", 0),
            })
            .collect()
    }
    fn waiting(request_id: u32, key: u64, epoch: u64) -> Awaited {
        Awaited { request_id, key, epoch }
    }
    const SOON: Duration = Duration::from_millis(20);

    #[test]
    fn a_step_takes_its_late_masks_and_leaves_every_other_frame_in_order() {
        let submit = parse_inbound(&json!({"op":"submit","key":9,"input_ids":[1],"max_new_tokens":1})).unwrap();
        // Request 8 is constrained too, but not in this step: its masks are for a later one.
        let frames = vec![submit, mask(8, 4, 80), mask(7, 5, 70), Inbound::Cancel { key: 3 }, mask(6, 4, 60), mask(5, 5, 50)];
        let (_tx, mut inbox) = inbox(frames);
        let answers = inbox.masks(&[waiting(16, 6, 4), waiting(17, 7, 5)], SOON).unwrap();
        assert_eq!(answers.cancelled, Vec::<u64>::new());
        assert_eq!(answers.masks, vec![(17, vec![vec![70].into()]), (16, vec![vec![60].into()])]);
        assert_eq!(drained(&mut inbox), vec![("submit", 9), ("mask", 8), ("cancel", 3), ("mask", 5)]);
    }

    #[test]
    fn a_cancelled_request_gets_no_late_mask_and_retires_at_the_next_boundary() {
        // The client left, or the grammar refused a token: the front end sends no masks then.
        let (_tx, mut inbox) = inbox(vec![Inbound::Cancel { key: 6 }, mask(7, 5, 70)]);
        let answers = inbox.masks(&[waiting(16, 6, 5), waiting(17, 7, 5)], SOON).unwrap();
        assert_eq!(answers, Answers { masks: vec![(17, vec![vec![70].into()])], cancelled: vec![6] });
        assert_eq!(drained(&mut inbox), vec![("cancel", 6)]);
    }

    #[test]
    fn stop_answers_every_request_that_waits_for_masks() {
        let (_tx, mut inbox) = inbox(vec![mask(7, 5, 70), Inbound::Stop]);
        let answers = inbox.masks(&[waiting(16, 6, 5), waiting(17, 7, 5), waiting(18, 8, 5)], SOON).unwrap();
        assert_eq!((answers.masks.len(), { let mut c = answers.cancelled; c.sort_unstable(); c }), (1, vec![6, 8]));
        assert_eq!(drained(&mut inbox), vec![("stop", 0)]);
    }

    #[test]
    fn late_masks_that_do_not_come_or_answer_another_step_fail_the_rank() {
        let (_tx, mut silent) = inbox(vec![mask(7, 5, 70)]);
        let e = silent.masks(&[waiting(16, 6, 5), waiting(17, 7, 5)], SOON).unwrap_err().to_string();
        assert!(e.contains("no grammar masks for requests [6]"), "{e}");
        let (_tx, mut stale) = inbox(vec![mask(6, 4, 60)]);
        assert!(stale.masks(&[waiting(16, 6, 5)], SOON).is_err());
        let (tx, mut ended) = inbox(Vec::new());
        drop(tx);
        let e = ended.masks(&[waiting(16, 6, 5)], SOON).unwrap_err().to_string();
        assert!(e.contains("service reader ended"), "{e}");
        let (tx, mut broken) = inbox(Vec::new());
        tx.send(Err(error("front end disconnected"))).unwrap();
        let e = broken.masks(&[waiting(16, 6, 5)], SOON).unwrap_err().to_string();
        assert!(e.contains("front end disconnected"), "{e}");
    }

    /// Two requests, 6 constrained and 7 not, through a prompt step and the steps after it.
    #[test]
    fn with_overlap_a_constrained_request_is_in_every_step_and_without_it_sits_out() {
        use crate::serve_scheduler::Limits;
        let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
        let sampling = RequestSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 0 };
        let neutral = Arc::new(SamplingExtras::default());
        let row = |word: u32| -> Arc<[u32]> { vec![word].into() };
        for overlap in [true, false] {
            let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
            s.submit_sampled(6, (0..10).collect(), 100, Stops::none(), Some(sampling));
            s.submit_with(7, (0..10).collect(), 100, Stops::none());
            s.admit();
            let first = GrammarState { masks: Some(vec![row(1)]), awaiting: None };
            let mut state =
                HashMap::from([(6, ExtrasState { extras: neutral.clone(), recorded: 0, reset: false, grammar: Some(first) })]);
            // The masks of the first position came with the request: never late.
            assert_eq!(awaited(&state, 6, 0, overlap), None);
            let g = step_sampling(&s, &mut state, &neutral, 6, 0, false, false).unwrap().unwrap().extras.unwrap().grammar;
            assert_eq!(g, vec![row(1)]);
            // One prompt per step; only the constrained request asks for masks.
            let p = s.plan(Phase::Extend).unwrap();
            assert_eq!(p.outputs, vec![6]);
            s.complete_emitted(&p, &[vec![4]], Some(&[vec![1; p.drafts]])).unwrap();
            let asked = ask_masks(&mut s, &mut state, p.outputs.iter().copied(), p.epoch, overlap);
            assert_eq!(asked, vec![json!([6, vec![1; p.drafts]])]);
            let r = s.plan(Phase::Extend).unwrap();
            assert_eq!(r.outputs, vec![7]);
            s.complete_emitted(&r, &[vec![5]], Some(&[vec![1; r.drafts]])).unwrap();
            assert!(ask_masks(&mut s, &mut state, r.outputs.iter().copied(), r.epoch, overlap).is_empty());
            // The next step, before any mask came.
            let q = s.plan(Phase::Decode).unwrap();
            assert_eq!(q.outputs, if overlap { vec![6, 7] } else { vec![7] });
            assert_eq!(awaited(&state, 6, 2, overlap), overlap.then(|| waiting(2, 6, p.epoch)));
            // A step that must have its masks refuses to plan without them.
            assert!(step_sampling(&s, &mut state, &neutral, 6, 0, false, false).is_err());
            if !overlap {
                continue;
            }
            let late = step_sampling(&s, &mut state, &neutral, 6, 0, false, true).unwrap().unwrap().extras.unwrap();
            assert!(late.grammar.is_empty());
            // Cancelled while the step ran: nothing of it is delivered, no further masks are asked for.
            s.cancel(6);
            let done = s.complete_emitted(&q, &[vec![8], vec![9]], Some(&[vec![1; q.drafts], vec![1; q.drafts]])).unwrap();
            assert_eq!(done.iter().map(|d| (d.key, d.token)).collect::<Vec<_>>(), vec![(7, 9)]);
            assert!(ask_masks(&mut s, &mut state, q.outputs.iter().copied(), q.epoch, overlap).is_empty());
            assert_eq!(s.cancel(6), Cancelled::Unknown); // its frame, at the next boundary
            assert_eq!(s.retire_finished(), vec![6]);
        }
    }

    /// Masks that came before the step was planned are used as they are.
    #[test]
    fn masks_that_are_already_there_are_not_waited_for() {
        let g = |masks: Option<u32>| {
            let masks = masks.map(|w| vec![vec![w].into()]);
            let awaiting = masks.is_none().then_some(3);
            ExtrasState { extras: Arc::default(), recorded: 0, reset: false, grammar: Some(GrammarState { masks, awaiting }) }
        };
        let plain = ExtrasState { extras: Arc::default(), recorded: 0, reset: false, grammar: None };
        let state = HashMap::from([(1, g(Some(9))), (2, g(None)), (3, plain)]);
        assert_eq!([1, 2, 3, 4].map(|k| awaited(&state, k, 0, true)), [None, Some(waiting(0, 2, 3)), None, None]);
    }

    #[test]
    fn held_requests_stay_out_of_plans_until_released() {
        use crate::serve_scheduler::Limits;
        let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
        let mut s = RankScheduler::new_with_mtp(limits, false).unwrap();
        s.submit_with(6, (0..10).collect(), 100, Stops::none());
        s.submit_with(7, (0..10).collect(), 100, Stops::none());
        s.admit();
        assert!(s.set_held(6, true));
        assert!(!s.set_held(99, true));
        let p = s.plan(Phase::Extend).unwrap();
        assert_eq!(p.outputs, vec![7]);
        s.complete_emitted(&p, &[vec![1]], None).unwrap();
        s.set_held(6, false);
        let p = s.plan(Phase::Extend).unwrap();
        assert!(p.outputs.contains(&6));
        assert_eq!(s.next_drafts(7), Some(&[][..]));
    }
}

#[cfg(test)]
#[path = "request_bounds_tests.rs"]
mod request_bounds_tests;
