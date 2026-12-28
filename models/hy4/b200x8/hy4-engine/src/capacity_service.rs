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
//!     it only matches and inserts pages of requests with the same salt) and
//!     "image":{"height":H,"width":W,"begin":s,"end":e,"hash":"..","rgb":"<base64>"} (P6: the
//!     request's one image, `serve_vision::image_frame`; only on a rank whose vision is on. The
//!     request uses the prefix cache in its image's namespace (the image hash is the extra key)
//!     and is held out of the plans until its image is encoded at a step boundary, one image per
//!     rank per step)
//!   {"op":"mask","key":K,"epoch":E,"rows":["B",..]}   a constrained request's bitmasks for
//!     the rows of its next step (its last token, then each draft), answering the
//!     "drafts_of" of step E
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
//!   {"event":"step","epoch":E,"mode":"d"|"e","collective":"decode"|"extend","rows":R,"decodes":D,"lookups":L,
//!    "items":[[key,token,done],..],
//!    `mode` is the step's phase (a decode or an extend step) and `collective` the collective mode it
//!    ran in (`step_mode`: with batch-invariant on, every step is "extend");
//!    an item [key,token,true,"stop"] ends its request at the stop token `token`, which is not
//!    output (no token event; the front end counts it as output, as SGLang does); a request with
//!    logprobs has items [key,token,done,[logprob,[[id,logprob],..]]], and its stop item
//!    [key,token,true,"stop",[logprob,[[id,logprob],..]]];
//!    "t":[loop_start, sync_done, forward_start, forward_done],    CLOCK_MONOTONIC ns
//!    "kv_used":P,                 the rank's KV pages in use (cached pages nobody reads are not)
//!    "gpu_ms":S,"gpu_gap_ms":G}   GPU timeline span of the step and gap since the last
//!   (with vision on also "vision":{"encoded":[[key,patches,ms],..],"cache":C,"queued":Q,
//!    "pending":P,"free":F}: the images this rank encoded since its last step event, the encode
//!    cache's images, the admitted image requests waiting for their encode, the submitted ones
//!    not yet admitted, and the device's free bytes (cudaMemGetInfo) after the step)
//!   (with HY4_DEBUG_STEP_PROFILE=1 also "host_stage_ms", "gpu_b_ms", "gpu_ab_gap_ms";
//!    with HY4_DEBUG_EXTRA_DRAFTS=n also "deeper_drafts":[[key,[emitted],[drafts],[n more]],..];
//!    with HY4_DEBUG_VERIFY_EXTEND=1 a "d" step runs in the extend collective mode)
//!   (HY4_DEBUG_DRAFT_ACCEPT=n spoils drafts before verification; events are unchanged.)
//!   With adaptive draft depth a step also has "drafts": the drafts it produced per request.
//!   With DFly2 a step's event is written as soon as its tokens are final, and the draft pass for
//!   its requests that continue runs after it (before it, only when a constrained request among them
//!   needs its drafts in "drafts_of"); a step event after a draft pass also has "draft_ms": the wall
//!   time in ms of the last draft pass no event has reported yet (normally the one after the step
//!   before, whose drafts this step verified).
//!   A step with constrained requests that continue also has "drafts_of":[[key,[drafts]],..]:
//!   each waits for its "mask" frame before its next step.
//!   A step event after mask frames arrived also has "masks_in":[[key,epoch,t],..]: per applied
//!   mask its request, the epoch whose "drafts_of" it answers and when this worker read the
//!   frame (CLOCK_MONOTONIC ns, the clock of "t"); absent when none arrived.
//!   (with the measurement-only HY4_DEBUG_MASK_WAIT_US=n also "mask_wait":[ns,timeouts] after a
//!   drain that waited for masks: see `MaskWait`)
//!   A step in which some requests could not be served (non-finite logits, a device sampling
//!   result that is not a decision, sampling that would overflow) also has
//!   "failed":[[key,"reason"],..]: those requests have no items in it, end with that error and
//!   are retired like cancelled ones; the rank and every other request go on.
//!   A "d" step that ran in the extend collective mode (wide verify: more verify rows on some rank
//!   than a decode-mode step takes) also has "wide":1.
//!   With pooled prefill (`Options::pooled_prefill`, off by default), an "e" step that took the
//!   pooled plan also has "pooled":{"foreign":F,"received":R,"prompt_rows":P,"local_rows":L,
//!   "model_ms":[pooled,local,exchange],"moved":M,"deferred":D,"shed":S}: the rows of other ranks'
//!   prompts this rank computed, the rows of its own prompts other ranks computed, the step's prompt
//!   rows over all ranks under the pooled plan and under the per-rank plan, the planner's estimates
//!   (ms) of the pooled step, the per-rank step and the pooled step's exchange, and the plan's tail
//!   moves, deferred and shed rows ("rows" counts this rank's own rows only). With the debug-only HY4_DEBUG_POOLED_EXCHANGE_TIMING=1 it
//!   also has "exchange_ms" and "exchange_layers" when this rank moved KV in the step: the sum of
//!   its layers' exchange spans on the stream, waits for peers included.
//!   A step whose epoch is a multiple of `capacity::TORCH_CACHE_STATS_EVERY` (256) also has
//!   "torch_cache":{..}, the fields of that step's `HY4_TORCH_CACHE_STATS` line (`torch_cache_fields`).
//!   {"event":"flushed","tokens":N}   the cache dropped N tokens (0 without a cache), or
//!   {"event":"flushed","busy":true}  this rank still has requests: nothing was flushed
//!   {"event":"flushed","copies":N}   N cache copies did not land in time: nothing was flushed
//!   {"event":"tiers",...}            once the cache is built, then whenever its counters
//!     change: host and disk (the tiers this rank runs with), host_hit_tokens,
//!     host_backup_tokens, disk_prefetched_tokens, disk_prefetch_unfulfilled_tokens,
//!     disk_backup_pages, host_load_slot_full, load_back_no_slot, load_back_no_room,
//!     load_back_skipped_tokens, load_back_backup_waits, load_back_backup_wait_ns,
//!     load_back_backup_wait_max_ns, load_back_backup_slow_waits (cumulative; the max is the
//!     longest so far)
//!   {"event":"stopped","rank":R,"torch_cache":{..}}   with the fields of the stop's
//!     `HY4_TORCH_CACHE_STATS` line
//!
//! Ledger identities stay rank-local without changing the ledger: this rank admits only
//! its own requests, with internal ids `rank * active + slot` (disjoint across ranks) and
//! admission sequences `rank + 8 k`, strictly increasing with `seq % 8 == rank`.
use super::cache::FlushOutcome;
use super::{emit, error, monotonic_ns, Chunk, Configuration, Options, Requests, Runtime};
use crate::forward_device::capacity::{cache_headroom, TORCH_CACHE_STATS_EVERY};
use crate::forward_device::capacity_sampler::{SamplingExtras, StepExtras, StepSampling, TokenLogprob, MAX_TOP_LOGPROBS};
use crate::forward_device::r5_native_bf16::CacheStats;
use crate::cp_step;
use crate::serve_scheduler::{Cancelled, Census, Limits, Phase, Policy, RankScheduler, Readiness, RequestSampling, Stops};
use crate::serve_sync::{
    StepSync, StepWord, DECODE_READY, EXTEND_READY, PARTIAL_EXTEND, RANKS, STOP, WIDE_DECODE,
};
use crate::serving_batch::{CollectiveMode, RequestPhase};
use crate::Result;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::time::{Duration, Instant};

use crate::serve_vision::{EncodeRecord, EncodeStage, ImageJob, VitDevice};

/// Bit of `StepWord::flags`: this rank still holds admitted requests.
const ACTIVE: u32 = 1 << 4;
/// Largest inbound line: a full-context prompt is about 7.3 MB of JSON, an image's base64 at
/// most 16 MiB (`serve_vision::MAX_FRAME_BYTES`).
const MAX_LINE: u64 = crate::serve_vision::MAX_FRAME_BYTES;
const VOCAB: u32 = crate::hy4_contract::VOCAB as u32;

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
    /// Step policy: the Python-compatible one by default.
    pub policy: crate::serve_scheduler::Policy,
    /// With the prefill-first policy, SGLang's prefill delay in passes; `None`
    /// prefills as soon as any rank can.
    pub prefill_delay: Option<u32>,
    /// With the prefill-first policy (mixed steps): decoding requests ride the extend steps.
    pub mixed_steps: bool,
    /// With MTP (lookup drafts): a request's drafts come from the MTP layer or from its own output
    /// history, whichever has done better.
    pub lookup_drafts: bool,
    /// With more than three MTP drafts configured (adaptive): every step verifies three drafts
    /// or the configured count, by the draft acceptance the machine's requests have had.
    pub adaptive_drafts: bool,
    /// With DFly2 (`[scheduler] speculative_prefill_drafts`): the drafts a decoding request
    /// verifies at most in a step planned while its rank's queued prompt tokens exceed
    /// `backlog_tokens` (`[scheduler] speculative_backlog_tokens`;
    /// `RankScheduler::set_backlog_drafts`); `None`, all of them.
    pub prefill_drafts: Option<usize>,
    pub backlog_tokens: Option<u64>,
    /// The rank's device-tier cross-request prefix cache.
    /// Off: no cache call is made and every path is the measured one.
    pub prefix_cache: bool,
    /// The rank's host tier (L2) behind the prefix cache: its share of
    /// `--kv-host-cache-size` in bytes (`service.host_cache_bytes`); 0 is off.
    pub host_cache_bytes: u64,
    /// The disk tier (L3) behind the host tier: the directory every rank shares (absolute)
    /// and the whole `--kv-disk-cache-size` (`service.disk_cache_dir`, `disk_cache_bytes`).
    pub disk_cache: Option<(PathBuf, u64)>,
    /// Where `host_cache_bytes` came from: source, free host memory, reserve.
    pub host_cache_origin: (String, Option<u64>, Option<u64>),
    /// P6 image requests (`[scheduler] vision`): the installed vision kernel group when on.
    pub vision_kernels: Option<PathBuf>,
}

/// The vision path of a rank whose vision is on: the image parameters the frame reader patches
/// with, and the encode stage over the vision tower.
pub(super) struct VisionRank {
    pub params: Arc<hy4_image::HyV4VisionParams>,
    pub stage: EncodeStage<VitDevice>,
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
        /// The request's image, normalized and patched by the frame reader.
        image: Option<Box<ImageJob>>,
    },
    /// `read_ns`: when the reader thread read the frame (CLOCK_MONOTONIC ns; 0 until it sets it).
    Mask { key: u64, epoch: u64, rows: Vec<Arc<[u32]>>, read_ns: u64 },
    /// A submission this rank cannot take, and why.
    Refused { key: u64, reason: String },
    Cancel { key: u64 },
    Stop,
    Release,
    /// `/flush_cache`: the device tier and/or the host tier.
    Flush { device: bool, host: bool },
}
impl Inbound {
    /// A mask frame read at `ns`; every other frame unchanged.
    fn read_at(self, ns: u64) -> Self {
        match self {
            Inbound::Mask { key, epoch, rows, .. } => Inbound::Mask { key, epoch, rows, read_ns: ns },
            other => other,
        }
    }
}

#[cfg(test)]
fn parse_inbound(v: &Value) -> Result<Inbound> {
    parse_inbound_with(v, None)
}

/// One inbound frame; `vision` holds the image parameters on a rank whose vision is on (a
/// submit with an image is refused without them).
fn parse_inbound_with(v: &Value, vision: Option<&hy4_image::HyV4VisionParams>) -> Result<Inbound> {
    let m = v.as_object().ok_or_else(|| error("service frame must be an object"))?;
    let key = |m: &serde_json::Map<String, Value>| {
        m.get("key").and_then(Value::as_u64).ok_or_else(|| error("service key refused"))
    };
    match m.get("op").and_then(Value::as_str) {
        Some("submit") if (4..=11).contains(&m.len()) => {
            let optional = ["stop_token_ids", "min_new_tokens", "sampling", "extras", "grammar", "cache_salt", "image"];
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
            let image = match (m.get("image"), vision) {
                (None, _) => None,
                (Some(_), None) => return Err(error("an image request reached a rank whose vision is off")),
                (Some(v), Some(params)) => {
                    let wire = crate::serve_vision::parse_image_frame(v, &prompt)?;
                    Some(Box::new(crate::serve_vision::image_job(params, wire)?))
                }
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
                image,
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
            Ok(Inbound::Mask { key: key(m)?, epoch, rows, read_ns: 0 })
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

/// One step's sampling of the output request `key` (`None`: greedy).
fn step_sampling(
    scheduler: &RankScheduler,
    state: &mut HashMap<u64, ExtrasState>,
    neutral: &Arc<SamplingExtras>,
    key: u64,
    slot: u32,
    skip_grammar: bool,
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

/// A delivered token's logprob item tail: `[logprob, [[id, logprob], ..]]` (-inf clamped
/// to the lowest finite f32, like SGLang).
/// The step event's items. A request's deliveries follow its emitted tokens from the first, up
/// to and including the stop token (later ones are dropped), so each takes the next value of
/// its request's logprobs, the stop token too: the front end counts it as output, as SGLang
/// and vLLM do. Values past the stop token are left unused.
fn step_items(deliveries: &[crate::serve_scheduler::Delivery], logprobs: &mut HashMap<u64, std::collections::VecDeque<TokenLogprob>>) -> Vec<Value> {
    deliveries
        .iter()
        .map(|d| {
            let lp = logprobs.get_mut(&d.key).and_then(|q| q.pop_front());
            match (d.stop, lp) {
                (true, Some(lp)) => json!([d.key, d.token, true, "stop", logprob_value(&lp)]),
                (true, None) => json!([d.key, d.token, true, "stop"]),
                (false, Some(lp)) => json!([d.key, d.token, d.done, logprob_value(&lp)]),
                (false, None) => json!([d.key, d.token, d.done]),
            }
        })
        .collect()
}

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
        // A mask frame's arrival ("masks_in"): when its line was read, before parsing.
        let read_ns = monotonic_ns();
        let message = match read {
            Ok(0) => Err(error("front end disconnected")),
            Ok(_) if bytes.last() != Some(&b'\n') => Err(error("truncated service frame")),
            Ok(_) => read_line(&bytes, &parse).map(|m| m.read_at(read_ns)),
            Err(e) => Err(error(e)),
        };
        let last = message.is_err();
        if tx.send(message).is_err() || last {
            return;
        }
    }
}

/// Read stdin lines on their own thread; the step loop polls the channel between steps. An
/// image is normalized and patched here, off the step loop.
fn reader(vision: Option<Arc<hy4_image::HyV4VisionParams>>) -> Receiver<Result<Inbound>> {
    let (tx, rx) = channel();
    std::thread::Builder::new()
        .name("hy4-service-reader".into())
        .spawn(move || {
            read_lines(&mut std::io::stdin().lock(), |v| parse_inbound_with(v, vision.as_deref()), &tx);
        })
        .expect("service reader thread");
    rx
}

/// Largest `HY4_DEBUG_MASK_WAIT_US`: every rank waits for the slowest at the step exchange, so
/// one rank's wait holds all eight.
const MAX_MASK_WAIT_US: u64 = 20_000;

/// `HY4_DEBUG_MASK_WAIT_US` (measurement only): the drain's wait bound in microseconds. Unset,
/// empty or 0: no wait. A value that is not a number or above [`MAX_MASK_WAIT_US`] is refused,
/// so that a measurement arm never runs without the setting it names.
fn mask_wait_us(value: Option<&str>) -> Result<u64> {
    match value.map(str::trim) {
        None | Some("") => Ok(0),
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|&us| us <= MAX_MASK_WAIT_US)
            .ok_or_else(|| error(format!("HY4_DEBUG_MASK_WAIT_US={v} refused (0 to {MAX_MASK_WAIT_US} microseconds)"))),
    }
}

/// Constrained requests held for their next masks, the arrivals of those masks, and the
/// measurement-only wait for them (`HY4_DEBUG_MASK_WAIT_US`).
///
/// After every step each constrained request that continues is held until the front end's
/// "mask" frame for that step arrives. The front end answers once it has read the step event, so
/// the frame usually comes just after this rank's inbound drain for the next step, and the
/// request then decodes only every second step. With a bound B > 0, while some request of this
/// rank awaits its mask, the drain waits for frames until B after the last step event was
/// written; a frame later than that falls back to the step after. A wait on one rank holds every
/// rank (the step exchange waits for the slowest), so B stays small. With B = 0 (the default)
/// the drain never waits and never reads the clock for it: the service's behaviour without the
/// knob.
struct MaskWait {
    bound_ns: u64,
    /// Requests held for their mask: key -> the epoch whose "drafts_of" they wait on.
    awaiting: HashMap<u64, u64>,
    /// With a bound: until when the drain may wait (CLOCK_MONOTONIC ns), set after each step
    /// event and cleared when a wait times out.
    deadline: Option<u64>,
    /// Since the last step event: applied masks (key, epoch, read ns), the time the drain
    /// waited and its timeouts.
    applied: Vec<(u64, u64, u64)>,
    waited_ns: u64,
    timeouts: u32,
}

impl MaskWait {
    fn new(bound_us: u64) -> Self {
        Self { bound_ns: bound_us * 1_000, awaiting: HashMap::new(), deadline: None, applied: Vec::new(), waited_ns: 0, timeouts: 0 }
    }

    fn from_env() -> Result<Self> {
        let value = std::env::var("HY4_DEBUG_MASK_WAIT_US").ok();
        Ok(Self::new(mask_wait_us(value.as_deref())?))
    }

    fn bound_us(&self) -> u64 {
        self.bound_ns / 1_000
    }

    /// `key` continues after step `epoch` and waits for that step's masks.
    fn hold(&mut self, key: u64, epoch: u64) {
        self.awaiting.insert(key, epoch);
    }

    /// The mask frame of `key` for step `epoch`, read at `read_ns`, was applied.
    fn arrived(&mut self, key: u64, epoch: u64, read_ns: u64) {
        if self.awaiting.get(&key) == Some(&epoch) {
            self.awaiting.remove(&key);
            self.applied.push((key, epoch, read_ns));
        }
    }

    /// `key` no longer waits: cancelled, stopped or retired (its mask, if one still comes, is
    /// dropped or applies to a request that is not planned again).
    fn forget(&mut self, key: u64) {
        self.awaiting.remove(&key);
    }

    /// A step event was written: the drains until the next one may wait until the bound.
    fn stepped(&mut self) {
        if self.bound_ns > 0 {
            self.deadline = Some(monotonic_ns().saturating_add(self.bound_ns));
        }
    }

    /// The drain's next inbound message: blocking while `held` (the same-plan gate); waiting
    /// until the deadline while a request awaits its mask (a timeout reads as `Empty` and ends
    /// the wait until the next step); otherwise `try_recv`.
    fn receive<T>(&mut self, inbound: &Receiver<T>, held: bool) -> std::result::Result<T, TryRecvError> {
        if held {
            return inbound.recv().map_err(|_| TryRecvError::Disconnected);
        }
        let Some(deadline) = self.deadline.filter(|_| !self.awaiting.is_empty()) else {
            return inbound.try_recv();
        };
        let now = monotonic_ns();
        if now >= deadline {
            self.deadline = None;
            return inbound.try_recv();
        }
        let next = inbound.recv_timeout(Duration::from_nanos(deadline - now));
        self.waited_ns += monotonic_ns().saturating_sub(now);
        match next {
            Ok(message) => Ok(message),
            Err(RecvTimeoutError::Timeout) => {
                self.timeouts += 1;
                self.deadline = None;
                Err(TryRecvError::Empty)
            }
            Err(RecvTimeoutError::Disconnected) => Err(TryRecvError::Disconnected),
        }
    }

    /// The step event's "masks_in" and "mask_wait" since the last step event, each only when
    /// there is something to report: without constrained requests the event is unchanged.
    fn report(&mut self, event: &mut Value) {
        if !self.applied.is_empty() {
            let masks: Vec<Value> = self.applied.drain(..).map(|(key, epoch, ns)| json!([key, epoch, ns])).collect();
            event["masks_in"] = json!(masks);
        }
        if self.waited_ns > 0 || self.timeouts > 0 {
            event["mask_wait"] = json!([self.waited_ns, self.timeouts]);
            self.waited_ns = 0;
            self.timeouts = 0;
        }
    }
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
    /// The request slot of admitted `key` on this rank.
    fn slot(&self, key: u64) -> Result<u16> {
        let id = self.id(key)?;
        u16::try_from(id - u32::from(self.rank) * self.active).map_err(error)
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

/// Drafts per verify step of this worker's scheduler: MTP's or DFly2's (0 without either).
fn drafts(options: &Options) -> usize {
    if options.mtp || options.dfly { usize::from(options.mtp_drafts) } else { 0 }
}

/// Positions this worker's scheduler reserves past `prompt + count`: its ready event's
/// `reservation_extra`, with which the front end admits (DFly2's draft block reserves 2K).
pub(super) fn reservation_extra(options: &Options) -> u32 {
    let unverified = super::super::capacity::extra_drafts();
    if options.dfly {
        crate::serve_scheduler::reservation_extra_dfly(drafts(options), unverified)
    } else {
        crate::serve_scheduler::reservation_extra(drafts(options), unverified)
    }
}

/// Run the service loop until every rank stopped with no admitted request left. On any
/// error the group is declared failed and the process exits without teardown (dropping
/// the runtime would wait in DeepEP's cross-rank barrier; the error-path gate observed this).
pub(super) fn serve(
    config: &Configuration,
    service: &ServiceConfig,
    mut requests: Requests,
    mut runtime: Runtime,
    mut vision: Option<VisionRank>,
    writer: &mut impl Write,
) -> Result<()> {
    let rank = config.options.rank;
    let mut sync = StepSync::open(&service.sync, usize::from(rank), Duration::from_millis(service.sync_timeout_ms))
        .map_err(error)?;
    let served = run(config, service, &mut sync, &mut requests, &mut runtime, vision.as_mut(), writer);
    if let Err(e) = &served {
        sync.fail();
        eprintln!("CAPACITY_WORKER_FATAL {e}");
        std::process::exit(1);
    }
    // At stop: the torch cache against its reserve, in the log and the stopped event.
    let fields = torch_cache_fields(runtime.torch_cache_reading());
    eprintln!("HY4_TORCH_CACHE_STATS {}", torch_cache_line(rank, None, &fields));
    emit(writer, &json!({"event":"stopped","rank":rank,"torch_cache":fields}))?;
    served
}

/// The fields of an `HY4_TORCH_CACHE_STATS` record (`Runtime::torch_cache_reading`): the read's status,
/// `reserve` (the torch cache's reserve), `reserved_before_reserve` (the allocator's reserved bytes
/// before it), then the allocator's `reserved_current`, `reserved_peak`, `allocated_current` and
/// `allocated_peak` (peaks since the one reset after the reserve) and `headroom` = reserve -
/// (reserved_peak - reserved_before_reserve), what the peak leaves of the reserve, negative once it has
/// gone past (`capacity::cache_headroom`). After a failed read, only the first three.
fn torch_cache_fields(reading: (u64, i64, std::result::Result<CacheStats, i32>)) -> Value {
    let (reserve, before, read) = reading;
    match read {
        Ok(s) => json!({"status":0,"reserve":reserve,"reserved_before_reserve":before,
            "reserved_current":s.reserved_current,"reserved_peak":s.reserved_peak,
            "allocated_current":s.allocated_current,"allocated_peak":s.allocated_peak,
            "headroom":cache_headroom(reserve, before, s.reserved_peak)}),
        Err(status) => json!({"status":status,"reserve":reserve,"reserved_before_reserve":before}),
    }
}

/// An `HY4_TORCH_CACHE_STATS` line's object: the rank, where it was read ("step" with the step's
/// epoch, or "stop"), then `fields` ([`torch_cache_fields`]).
fn torch_cache_line(rank: u8, epoch: Option<u64>, fields: &Value) -> Value {
    let mut line = match epoch {
        Some(epoch) => json!({"rank":rank,"at":"step","epoch":epoch}),
        None => json!({"rank":rank,"at":"stop"}),
    };
    if let (Value::Object(line), Value::Object(fields)) = (&mut line, fields) {
        line.extend(fields.clone());
    }
    line
}

/// What this rank's host tier holds: the bytes the launch planned for it, the bytes it pinned
/// (less when a size failed and a smaller one was pinned, 0 when the tier is off) and how long
/// the pinning took. The same in every `tiers` event of the rank.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct HostPin {
    planned_bytes: u64,
    pinned_bytes: u64,
    pin_ms: u64,
}

/// The bytes a rank's host tier plans for: the size asked for in whole pages of the pinned
/// tier, the unit it pins in, so that a whole pin is not below the plan. A rank without the
/// tier keeps the size asked for.
fn planned_host_bytes(asked: u64, page_bytes: Option<u64>) -> u64 {
    match page_bytes {
        Some(page_bytes) => inferground_cache::host_size::pin_attempts(asked, page_bytes).first().copied().unwrap_or(0),
        None => asked,
    }
}

/// The `refused` event: a submission this rank did not take; its key is free again.
fn refused_event(key: u64, reason: &str) -> Value {
    json!({"event":"refused","keys":[key],"reason":reason})
}

/// The `tiers` event: the tiers this rank runs with, its host pin and the counters.
fn tiers_event(c: &super::cache::TierCounters, host: bool, disk: bool, pin: HostPin) -> Value {
    json!({"event":"tiers", "host": host, "disk": disk,
        "host_planned_bytes": pin.planned_bytes, "host_pinned_bytes": pin.pinned_bytes,
        "host_pin_ms": pin.pin_ms,
        "host_hit_tokens": c.host_hit_tokens, "host_backup_tokens": c.host_backup_tokens,
        "disk_prefetched_tokens": c.disk_prefetched_tokens,
        "disk_prefetch_unfulfilled_tokens": c.disk_prefetch_unfulfilled_tokens,
        "disk_backup_pages": c.disk_backup_pages, "host_load_slot_full": c.host_load_slot_full,
        "load_back_no_slot": c.load_back_no_slot, "load_back_no_room": c.load_back_no_room,
        "load_back_skipped_tokens": c.load_back_skipped_tokens,
        "load_back_backup_waits": c.load_back_backup_waits,
        "load_back_backup_wait_ns": c.load_back_backup_wait_ns,
        "load_back_backup_wait_max_ns": c.load_back_backup_wait_max_ns,
        "load_back_backup_slow_waits": c.load_back_backup_slow_waits})
}

/// How long the ranks wait for each other after their startup work (`run`).
const STARTUP_SYNC_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// How long a `/flush_cache` waits on a rank for the cache copies in flight.
const FLUSH_WAIT: Duration = Duration::from_secs(20);

/// The rank's host tier (and the disk tier behind it) from the service configuration: the
/// host pages are pinned here, once. A size that cannot be pinned is retried smaller (half,
/// a quarter); after that the tier is left off and the server starts without it. Logs the
/// rank's `HOST_TIER` line (the same format on every model).
fn host_tier(service: &ServiceConfig, runtime: &Runtime, rank: u8) -> Result<Option<super::cache::HostTier>> {
    use crate::forward_device::capacity_l2::{cuda::CudaCopier, AnyCopier};
    use inferground_cache::host_size::{host_tier_log_line, pin_attempts, HostTierPlan};
    if service.host_cache_bytes == 0 {
        return Ok(None);
    }
    let kv = runtime.device_kv();
    let page_bytes = CudaCopier::page_bytes(&kv);
    let mut plan = HostTierPlan {
        total: service.host_cache_bytes * crate::serve_front::RANKS as u64,
        per_rank: service.host_cache_bytes,
        available: service.host_cache_origin.1.unwrap_or(0),
        off_reason: None,
    };
    let (source, reserve) = (service.host_cache_origin.0.as_str(), service.host_cache_origin.2);
    let started = Instant::now();
    let (pinned, failure) =
        pin_first(&pin_attempts(service.host_cache_bytes, page_bytes), page_bytes, rank, |pages| CudaCopier::new(&kv, pages));
    plan.off_reason = failure;
    let pin_ms = started.elapsed().as_millis() as u64;
    let pinned_bytes = pinned.as_ref().map_or(0, |(_, pages)| u64::from(*pages) * page_bytes);
    eprintln!("{}", host_tier_log_line(u32::from(rank), &plan, source, reserve, pinned_bytes, pin_ms));
    let Some((copier, pages)) = pinned else { return Ok(None) };
    let copier = Arc::new(copier);
    let disk = service.disk_cache.as_ref().map(|(dir, bytes)| super::cache::DiskTier {
        dir: dir.clone(),
        bytes: *bytes,
        host_io: Arc::clone(&copier) as Arc<dyn inferground_cache::storage::HostPageIo>,
        kv_format: kv_format(&kv),
        files: None,
    });
    Ok(Some(super::cache::HostTier { copier: AnyCopier::new(copier), pages, page_bytes, disk }))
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

fn run(
    config: &Configuration,
    service: &ServiceConfig,
    sync: &mut StepSync,
    requests: &mut Requests,
    runtime: &mut Runtime,
    mut vision: Option<&mut VisionRank>,
    writer: &mut impl Write,
) -> Result<()> {
    let options = config.options;
    let limits = Limits {
        active_per_rank: options.active_per_rank as usize,
        chunk_rows: options.chunk_rows,
        resident_tokens: u64::from(options.resident_tokens),
    };
    let drafts = drafts(&options);
    let mut scheduler = RankScheduler::new_with(limits, drafts, service.policy).map_err(error)?;
    scheduler.set_decode_after(service.decode_after).map_err(error)?;
    scheduler.set_prefill_delay(service.prefill_delay).map_err(error)?;
    scheduler.set_mixed(service.mixed_steps).map_err(error)?;
    scheduler.set_lookup_drafts(service.lookup_drafts).map_err(error)?;
    scheduler.set_adaptive_drafts(service.adaptive_drafts).map_err(error)?;
    scheduler.set_unverified_drafts(super::super::capacity::extra_drafts());
    scheduler.set_dfly(options.dfly).map_err(error)?;
    scheduler.set_step_rows(options.step_rows as usize).map_err(error)?;
    match (service.prefill_drafts, service.backlog_tokens) {
        (None, None) => {}
        (Some(most), Some(backlog)) if options.dfly => scheduler.set_backlog_drafts(most, backlog).map_err(error)?,
        _ => return Err(error("prefill drafts and a backlog need DFly2, and each other")),
    }
    scheduler.set_draft_accept(super::super::capacity::draft_accept());
    scheduler.set_first_chunk(super::super::capacity::first_chunk()).map_err(error)?;
    // Pooled prefill: the side region the front end created next to the step-sync region. Its
    // plan packs prompts as the prefill-first policy does, from whole prompts. A start that fell
    // back at the startup bound (`Runtime::pooled_prefill`, the same on every rank) plans none.
    let pooling = if runtime.pooled_prefill() {
        if service.policy != Policy::PrefillFirst || super::super::capacity::first_chunk().is_some() {
            return Err(error("pooled prefill needs the prefill-first policy and no first-chunk cap"));
        }
        Some(cp_step::Pooling::open(&service.sync, options.rank)?)
    } else {
        None
    };
    // Wide verify: verify rows take the extend path only as they do in mixed steps.
    if (1 + drafts) * (options.active_per_rank as usize).min(32) > crate::serving_batch::MAX_DECODE_ROWS
        && !service.mixed_steps
    {
        return Err(error("more than three MTP drafts per request need mixed steps"));
    }
    let mut ledger = Ledger::new(options.rank, options.active_per_rank);
    // Every rank says at start which logits contract it serves under.
    eprintln!(
        "capacity-service: rank {} batch_invariant={}{}",
        options.rank,
        options.batch_invariant,
        if options.batch_invariant { " (every step in the extend mode)" } else { "" }
    );
    // The prefill rows of a step stay within what no routing can push past one rank's MoE
    // workspace (`plan_in` below); a configuration that could is refused here.
    // Above the default machine step rows the startup bound holds the prefill layer's overflow
    // block for the worst routing (`capacity::cache_upper_bound`), so a round may outgrow the
    // workspace up to that block.
    let step_rows = options.step_rows as usize;
    let bound = crate::serve_scheduler::prefill_bound_reserved(
        scheduler.row_config(),
        crate::serve_scheduler::EP_RANKS,
        Some(step_rows),
        crate::serve_scheduler::overflow_rows(step_rows),
    )
    .map_err(error)?;
    eprintln!(
        "capacity-service: rank {} prefill_rows chunk_rows={} least_extend_rows={} step_rows<={} worst_grouped_rows={} workspace_rows={} machine_step_rows={} overflow_rows={}",
        options.rank,
        limits.chunk_rows,
        bound.least_extend_rows,
        bound.step_rows,
        bound.grouped_rows,
        crate::serve_scheduler::PREFILL_WORKSPACE_ROWS,
        step_rows,
        crate::serve_scheduler::overflow_rows(step_rows)
    );
    let mut pin = HostPin::default();
    let mut cache = if service.prefix_cache {
        let started = Instant::now();
        let tier = host_tier(service, runtime, options.rank)?;
        pin = HostPin {
            planned_bytes: planned_host_bytes(service.host_cache_bytes, tier.as_ref().map(|t| t.page_bytes)),
            pinned_bytes: tier.as_ref().map_or(0, |t| u64::from(t.pages) * t.page_bytes),
            pin_ms: started.elapsed().as_millis() as u64,
        };
        let cache = super::cache::RankCache::new(options.mtp, tier)?;
        // The tiers this rank runs with (a pin or a disk directory may have failed here).
        let (host, disk) = cache.tiers();
        emit(writer, &tiers_event(&cache.counters(), host, disk, pin))?;
        Some(cache)
    } else {
        None
    };
    // The ranks finish their startup work (pinning the host tier above takes from under a
    // minute to several, differently on each rank) at different times: meet once, with a
    // timeout that covers it, before the first step's exchange under the step timeout.
    sync.exchange_within(StepWord::default(), STARTUP_SYNC_TIMEOUT).map_err(error)?;
    let mut reported = super::cache::TierCounters::default();
    let mut known: BTreeSet<u64> = BTreeSet::new();
    let mut reservations: HashMap<u64, u32> = HashMap::new();
    // Prefix-cache namespaces of the salted requests, from submission to retirement.
    let mut salts: HashMap<u64, String> = HashMap::new();
    // Device sampling extras of the admitted and pending requests (penalty slots, logprobs).
    let mut extras_state: HashMap<u64, ExtrasState> = HashMap::new();
    // Requests that failed alone (`Output::failed`): their pages never reach the prefix
    // cache, whatever their rows hold.
    let mut failed_alone: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // The request that last waited for its pages (`note_unplaced` logs each wait once).
    let mut last_unplaced: Option<u64> = None;
    // Image requests admitted around the prefix cache: retired with
    // `release`, so none of their pages enter the tree.
    // Image requests: the content hash of each one's image, from submission to retirement. It is
    // the extra key of the request's cache namespace (equal images share pages, different ones
    // never do).
    let mut images: HashMap<u64, String> = HashMap::new();
    // Encodes since the last step event (an encode at a boundary that runs no step is
    // reported with the next step).
    let mut encoded: Vec<EncodeRecord> = Vec::new();
    let neutral = Arc::new(SamplingExtras::default());
    // Negative control of the constrained-decoding gate: masks are received but not applied.
    let skip_grammar = std::env::var_os("HY4_DEBUG_GRAMMAR_SKIP_MASK").is_some_and(|v| v == "1");
    // Constrained requests awaiting their masks, and the measurement-only wait for them.
    let mut mask_wait = MaskWait::from_env()?;
    if mask_wait.bound_us() > 0 {
        eprintln!("capacity-service: rank {} mask_wait_us={} (HY4_DEBUG_MASK_WAIT_US, measurement only)", options.rank, mask_wait.bound_us());
    }
    let inbound = reader(vision.as_ref().map(|v| v.params.clone()));
    let mut stopping = false;
    let mut held = service.hold;
    // DFly: the wall time of the last draft pass (ms), reported by the step that verifies its drafts.
    let mut last_draft_ms: Option<f64> = None;
    // Debug-only nsys window (measurement stages): the CUDA profiler runs from the first
    // through the last listed service step.
    let profile = super::profile_epochs()?;
    #[cfg(feature = "fault-injection")]
    let mut fault_fired = false;
    loop {
        let loop_start = monotonic_ns();
        let mut retired = Vec::new();
        loop {
            let next = mask_wait.receive(&inbound, held);
            match next {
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
                Ok(Ok(Inbound::Mask { key, epoch, rows, read_ns })) => {
                    // A mask for a request that retired meanwhile is dropped.
                    if let Some(g) = extras_state.get_mut(&key).and_then(|e| e.grammar.as_mut()) {
                        if g.awaiting != Some(epoch) || g.masks.is_some() {
                            return Err(error("a mask frame for a step its request does not wait on"));
                        }
                        g.masks = Some(rows);
                        g.awaiting = None;
                        scheduler.set_held(key, false);
                        mask_wait.arrived(key, epoch, read_ns);
                    }
                }
                Ok(Ok(Inbound::Submit { key, prompt, count, stops, sampling, extras, grammar, cache_salt, image })) => {
                    let reserve = scheduler.reservation_for(prompt.len(), count);
                    if known.contains(&key) {
                        return Err(error("a submission with the key of a live request"));
                    }
                    if stopping || reserve > limits.resident_tokens {
                        let reason = if stopping { "the service is stopping" } else { "the request does not fit the rank" };
                        emit(writer, &refused_event(key, reason))?;
                        continue;
                    }
                    known.insert(key);
                    if let Some(job) = image {
                        let v = vision.as_deref_mut().ok_or_else(|| error("an image request reached a rank whose vision is off"))?;
                        images.insert(key, job.hash.clone());
                        v.stage.submit(key, *job)?;
                    }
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
                    // The front end cancels instead of sending a mask when the grammar rejects a
                    // token or allows none: no frame is awaited for this request any more.
                    mask_wait.forget(key);
                    if scheduler.cancel(key) == Cancelled::Retired {
                        known.remove(&key);
                        reservations.remove(&key);
                        salts.remove(&key);
                        images.remove(&key);
                        extras_state.remove(&key);
                        if let Some(v) = vision.as_deref_mut() {
                            v.stage.forget(key);
                        }
                        retired.push(key);
                    }
                }
                Ok(Ok(Inbound::Stop)) => {
                    stopping = true;
                    for key in known.clone() {
                        mask_wait.forget(key);
                        if scheduler.cancel(key) == Cancelled::Retired {
                            known.remove(&key);
                            reservations.remove(&key);
                            salts.remove(&key);
                            images.remove(&key);
                            extras_state.remove(&key);
                            if let Some(v) = vision.as_deref_mut() {
                                v.stage.forget(key);
                            }
                            retired.push(key);
                        }
                    }
                }
                Ok(Err(e)) => return Err(e),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err(error("service reader ended")),
            }
        }
        if let Some(cache) = cache.as_mut() {
            // Hand each finished request's pages to the cache before it retires.
            for (key, tokens, prompt_len) in scheduler.retire_finished_with_tokens() {
                // Both sets are emptied of the key whichever holds it.
                let failed = failed_alone.remove(&key);
                if failed {
                    cache.release(key, requests)?;
                } else {
                    let (salt, image) = (salts.get(&key).map(String::as_str), images.get(&key).map(String::as_str));
                    cache.finish_in(key, salt, image, &tokens, prompt_len, requests, ledger.id(key)?)?;
                }
                ledger.retire(runtime, requests, key)?;
                known.remove(&key);
                reservations.remove(&key);
                salts.remove(&key);
                images.remove(&key);
                extras_state.remove(&key);
                mask_wait.forget(key);
                if let Some(v) = vision.as_deref_mut() {
                    v.stage.forget(key);
                }
                retired.push(key);
            }
            cache.check_events(requests)?;
            let counters = cache.counters();
            if counters != reported {
                reported = counters;
                let (host, disk) = cache.tiers();
                emit(writer, &tiers_event(&counters, host, disk, pin))?;
            }
        } else {
            for key in scheduler.retire_finished() {
                failed_alone.remove(&key);
                ledger.retire(runtime, requests, key)?;
                known.remove(&key);
                reservations.remove(&key);
                salts.remove(&key);
                images.remove(&key);
                extras_state.remove(&key);
                mask_wait.forget(key);
                if let Some(v) = vision.as_deref_mut() {
                    v.stage.forget(key);
                }
                retired.push(key);
            }
        }
        if !retired.is_empty() {
            emit(writer, &json!({"event":"retired","keys":retired}))?;
        }
        let mut admitted = if stopping { Vec::new() } else { scheduler.admit() };
        let mut cached = Vec::new();
        // The first admitted request this rank cannot place yet (its pages are locked in the
        // cache): it and every later one go back to the queue for the next step boundary.
        let mut unplaced = None;
        for (index, &key) in admitted.iter().enumerate() {
            if let Some(v) = vision.as_deref_mut().filter(|v| v.stage.has_image(key)) {
                // An image request: through the prefix cache in its image's namespace (a hit may
                // end inside or past the image's pads: the image's rows are copied by sequence
                // position, as when a chunk boundary splits them), then its mRoPE positions, and
                // held out of the plans until its image is encoded.
                let reserved = reservations[&key];
                if let Some(cache) = cache.as_mut() {
                    let prompt = scheduler.prompt(key).ok_or_else(|| error("admitted key has no prompt"))?.to_vec();
                    let (salt, image) = (salts.get(&key).map(String::as_str), images.get(&key).map(String::as_str));
                    let hit = cache.admit_in(key, salt, image, &prompt, requests)?;
                    if !cache.make_room(reserved, hit.blocks.len(), requests)? {
                        cache.release(key, requests)?;
                        note_unplaced(&mut last_unplaced, key, reserved, hit.blocks.len(), requests, cache);
                        unplaced = Some(index);
                        break;
                    }
                    ledger.admit_cached(runtime, requests, key, reserved, &hit.blocks)?;
                    if hit.cached() > 0 {
                        scheduler.set_cached_prefix(key, hit.cached() as usize).map_err(error)?;
                        cached.push(json!([key, hit.cached(), hit.hit.host_len]));
                    }
                } else {
                    ledger.admit(requests, key, reserved)?;
                }
                let id = ledger.id(key)?;
                let layout = v.stage.layout(key).ok_or_else(|| error("an admitted image has no layout"))?;
                let prompt = scheduler.prompt(key).ok_or_else(|| error("admitted key has no prompt"))?;
                requests.set_rope(id, crate::mrope::MropePositions::prompt(prompt, &[layout.grid()])?)?;
                v.stage.admitted(key, id)?;
                if !scheduler.set_held(key, true) {
                    return Err(error("an admitted image request is not active"));
                }
                continue;
            }
            let Some(cache) = cache.as_mut() else {
                ledger.admit(requests, key, reservations[&key])?;
                store_pooled(pooling.as_ref(), &scheduler, &ledger, key)?;
                continue;
            };
            let prompt = scheduler.prompt(key).ok_or_else(|| error("admitted key has no prompt"))?.to_vec();
            let hit = cache.admit_in(key, salts.get(&key).map(String::as_str), None, &prompt, requests)?;
            // The scheduler's reservations cover every active request whole, but a retired
            // request's pages leave its reservation at once while the cache may still hold them
            // locked (their host copy in flight): evict unlocked pages, and when that is not
            // enough the request waits for a later boundary instead of failing its allocation.
            let reserved = reservations[&key];
            if !cache.make_room(reserved, hit.blocks.len(), requests)? {
                cache.release(key, requests)?;
                note_unplaced(&mut last_unplaced, key, reserved, hit.blocks.len(), requests, cache);
                unplaced = Some(index);
                break;
            }
            ledger.admit_cached(runtime, requests, key, reserved, &hit.blocks)?;
            if hit.cached() > 0 {
                scheduler.set_cached_prefix(key, hit.cached() as usize).map_err(error)?;
                cached.push(json!([key, hit.cached(), hit.hit.host_len]));
            }
            store_pooled(pooling.as_ref(), &scheduler, &ledger, key)?;
        }
        if let Some(index) = unplaced {
            scheduler.unadmit(&admitted[index..]).map_err(error)?;
            admitted.truncate(index);
        } else if !admitted.is_empty() {
            last_unplaced = None;
        }
        if !admitted.is_empty() {
            let mut event = json!({"event":"admitted","keys":admitted});
            // With the prefix cache on, also without a hit: each of these prompts was looked up.
            if cache.is_some() {
                event["cached"] = json!(cached);
            }
            emit(writer, &event)?;
        }
        // The encode step: at most one image per rank per boundary,
        // before the exchange, so it delays only this rank's arrival there. The encoded request
        // joins this step's readiness.
        if let Some(v) = vision.as_deref_mut() {
            if let Some(record) = v.stage.encode_next()? {
                if !scheduler.set_held(record.key, false) {
                    return Err(error("an encoded image request is not active"));
                }
                encoded.push(record);
            }
        }
        let ready = scheduler.readiness();
        let word = StepWord {
            epoch: scheduler.epoch(),
            flags: flags(ready, stopping, scheduler.active_len() > 0 || scheduler.pending_len() > 0)
                | if scheduler.partial() { PARTIAL_EXTEND } else { 0 }
                | if scheduler.wide_decode() { WIDE_DECODE } else { 0 },
            // Adaptive depth: this rank's part of the depth decision.
            reserved: {
                let sums = scheduler.depth_sums();
                [sums[0], sums[1], sums[2], 0]
            },
            ..StepWord::default()
        };
        // Pooled prefill: this rank's descriptors for the exchange's generation, every step.
        let generation = sync.generation() + 1;
        if let Some(pool) = pooling.as_ref() {
            publish_pooled(pool, generation, &scheduler, &ledger, &images)?;
        }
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
        // Pooled prefill: an extend step takes the pooled plan when every rank's descriptors say
        // it beats the per-rank one (the same decision on every rank); otherwise, and with the
        // switch off, the per-rank plan.
        let mut pooled_record = None;
        let plan = match pooling.as_ref() {
            Some(pool) if phase == Phase::Extend => {
                let descs = pool.read(generation)?;
                let shape = cp_step::Shape {
                    chunk_rows: limits.chunk_rows,
                    machine_rows: scheduler.step_rows(),
                    idle_decode_rows: scheduler.decode_rows(),
                    drafts: drafts > 0,
                };
                let decision = cp_step::decide(&descs, shape);
                match decision.pooled.as_ref() {
                    Some(pooled) => {
                        let (step, takes, record) = pooled_part(pool, &descs, pooled, &ledger, options.active_per_rank)?;
                        runtime.set_pooled_step(step)?;
                        let mut record = record;
                        record["prompt_rows"] = json!(decision.pooled_rows);
                        record["local_rows"] = json!(decision.local_rows);
                        record["model_ms"] = json!([decision.pooled_ms, decision.local_ms, decision.exchange_ms]);
                        pooled_record = Some(record);
                        scheduler.plan_pooled(&takes).map_err(error)?
                    }
                    None => scheduler.plan_in(phase, census).map_err(error)?,
                }
            }
            _ => scheduler.plan_in(phase, census).map_err(error)?,
        };
        let ids = plan.chunks.iter().map(|c| ledger.id(c.key)).collect::<Result<Vec<_>>>()?;
        let chunks: Vec<Chunk<'_>> = plan
            .chunks
            .iter()
            .zip(&ids)
            .map(|(c, &request_id)| Chunk {
                request_id,
                tokens: &c.tokens,
                phase: request_phase(c.phase, c.tokens.len()),
            })
            .collect();
        let next: Vec<(u32, u32)> = plan
            .chunks
            .iter()
            .zip(&ids)
            .filter_map(|(c, &request_id)| c.next.map(|token| (request_id, token)))
            .collect();
        let outputs = plan.outputs.iter().map(|&k| ledger.id(k)).collect::<Result<Vec<_>>>()?;
        // Image requests: a chunk that reaches into an image's pads runs only with the image in
        // the encode cache, and the step copies its rows from there.
        if let Some(v) = vision.as_deref() {
            let mut step_ids = Vec::new();
            for (c, &request_id) in plan.chunks.iter().zip(&ids) {
                if v.stage.has_image(c.key) {
                    if !v.stage.chunk_ready(c.key, requests.prefix(request_id)?, c.tokens.len()) {
                        return Err(error("a chunk reaches an image that is not encoded"));
                    }
                    step_ids.push(request_id);
                }
            }
            let spans: Vec<_> = v.stage.spans().into_iter().filter(|s| step_ids.contains(&s.request_id)).collect();
            if !spans.is_empty() {
                runtime.set_step_vision(spans);
            }
        }
        // Wide verify: a pure verify step with more rows on some rank than the decode path takes
        // runs in the extend mode on every rank, as the verify rows of a mixed step do.
        // Debug-only (`HY4_DEBUG_VERIFY_EXTEND`): every pure verify step does.
        let wide = phase == Phase::Decode
            && (words.iter().any(|w| w.flags & WIDE_DECODE != 0)
                || (service.mixed_steps && super::super::capacity::verify_extend()));
        let mode = step_mode(phase, wide, options.batch_invariant);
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
        for &k in &plan.outputs {
            if scheduler.sampling_of(k).is_some() {
                let id = ledger.id(k)?;
                let slot = id - u32::from(ledger.rank) * ledger.active;
                if let Some(s) = step_sampling(&scheduler, &mut extras_state, &neutral, k, slot, skip_grammar)? {
                    step.push((id, s));
                }
            }
        }
        let step_sampling = step;
        if !step_sampling.is_empty() {
            runtime.set_step_sampling(step_sampling);
        }
        let forward_start = monotonic_ns();
        let output = if options.dfly {
            // DFly: the step alone; its draft pass runs once the step's tokens are out (below).
            let drafts = u8::try_from(step_drafts).map_err(error)?;
            runtime.forward_deferred(plan.epoch, requests, &chunks, mode, &outputs, false, &next, drafts)
        } else if options.mtp {
            let drafts = u8::try_from(step_drafts).map_err(error)?;
            runtime.forward_drafts(plan.epoch, requests, &chunks, mode, &outputs, false, &next, drafts)
        } else {
            runtime.forward(plan.epoch, requests, &chunks, mode, &outputs, false, &next)
        }
        // A failed forward ends the service (CAPACITY_WORKER_FATAL): the line names the step.
        .map_err(|e| error(format!("step {} rank {} failed: {e}", plan.epoch, options.rank)))?;
        let forward_done = monotonic_ns();
        if profile.is_some_and(|(_, last)| last == plan.epoch) {
            super::profiler(false)?;
        }
        // Encode cache slots whose request's prefill has passed the whole pad span are free
        // for the next image (the step's device work is complete: `forward` drained).
        let vision_record = match vision.as_deref_mut() {
            Some(v) => {
                v.stage.release_passed(|id| requests.prefix(id))?;
                let (free, _) = hy4_kernels::host::device_memory_info().map_err(error)?;
                Some(json!({"encoded":encoded.drain(..).map(|r| r.json()).collect::<Vec<_>>(),
                    "cache":v.stage.occupancy(),"queued":v.stage.queued(),"pending":v.stage.pending(),"free":free}))
            }
            None => None,
        };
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
        // DFly's come later, from its draft pass.
        let drafts: Option<Vec<Vec<u32>>> = match &output.drafts {
            Some(drafts) => Some(grouped_drafts(drafts, &outputs)?),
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
        // Debug-only deeper drafts (`HY4_DEBUG_EXTRA_DRAFTS`): per output request its key, the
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
        // DFly: the step's tokens now, its drafts after its draft pass (`draft_pass`), which
        // runs after the step event unless a constrained request that continues needs its drafts
        // in that event ("drafts_of": the front end computes its next masks over them).
        let deliveries = if options.dfly {
            scheduler.complete_emitted_first(&plan, &emitted)
        } else {
            scheduler.complete_emitted(&plan, &emitted, drafts.as_deref())
        }
        .map_err(error)?;
        let continuing = scheduler.awaiting_drafts();
        let mut drafted = !options.dfly;
        // The draft pass whose drafts this step verified (after the step before), for the event.
        let verified_draft_ms = last_draft_ms.take();
        if !drafted
            && continuing.iter().any(|k| extras_state.get(k).is_some_and(|e| e.grammar.is_some()))
        {
            last_draft_ms =
                Some(draft_pass(runtime, requests, &mut scheduler, &ledger, &plan, &outputs, &continuing, options.rank)?);
            drafted = true;
        }
        // Constrained requests that continue wait for the masks of their next step, computed
        // by the front end over their emitted tokens and these drafts.
        let mut drafts_of = Vec::new();
        for &k in &plan.outputs {
            if failed.iter().any(|f| f[0] == k) {
                continue;
            }
            let Some(g) = extras_state.get_mut(&k).and_then(|e| e.grammar.as_mut()) else { continue };
            if let Some(next) = scheduler.next_drafts(k) {
                drafts_of.push(json!([k, next]));
                g.awaiting = Some(plan.epoch);
                scheduler.set_held(k, true);
                mask_wait.hold(k, plan.epoch);
            }
        }
        // Logprobs of the requests that asked for them, consumed in delivery order.
        let mut logprobs: HashMap<u64, std::collections::VecDeque<TokenLogprob>> = HashMap::new();
        for (request_id, values) in &output.logprobs {
            let index = outputs.iter().position(|id| id == request_id).ok_or_else(|| error("logprobs for an unplanned request"))?;
            logprobs.insert(plan.outputs[index], values.iter().cloned().collect());
        }
        let items = step_items(&deliveries, &mut logprobs);
        // `mode` is the collective mode the forward above ran in.
        let mut event = step_event(plan.epoch, phase, mode, json!({"rows":rows,"decodes":decodes,"lookups":plan.lookups,"tokens":tokens,"items":items,
            "t":[loop_start, sync_done, forward_start, forward_done],
            "kv_used":super::cache::kv_pages_used(requests, cache.as_ref()),
            "gpu_ms":output.gpu_ms,"gpu_gap_ms":output.gpu_gap_ms,
            "host_enqueue_ms":output.host_enqueue_ms,
            "host_enqueue_cpu_ms":output.host_enqueue_cpu_ms,
            "verify_graph":output.verify_graph,
            "verify_graph_b":output.verify_graph_b}));
        // Debug-only step profile (the host critical path): host stages and the second
        // draft's GPU span and gap.
        if !failed.is_empty() {
            event["failed"] = json!(failed);
        }
        if wide {
            event["wide"] = json!(1);
        }
        if let Some(mut record) = pooled_record {
            if let Some((ms, layers)) = runtime.take_pooled_exchange_timing() {
                record["exchange_ms"] = json!(ms);
                record["exchange_layers"] = json!(layers);
            }
            event["pooled"] = record;
        }
        if service.adaptive_drafts {
            event["drafts"] = json!(step_drafts);
        }
        if let Some(ms) = verified_draft_ms {
            event["draft_ms"] = json!(ms);
        }
        if let Some(deeper) = deeper {
            event["deeper_drafts"] = json!(deeper);
        }
        if !drafts_of.is_empty() {
            event["drafts_of"] = json!(drafts_of);
        }
        if let Some(record) = vision_record {
            event["vision"] = record;
        }
        if super::super::capacity::step_profile() {
            event["host_stage_ms"] = json!(output.host_stage_ms);
            event["gpu_b_ms"] = json!(output.gpu_b_ms);
            event["gpu_ab_gap_ms"] = json!(output.gpu_ab_gap_ms);
        }
        // Every TORCH_CACHE_STATS_EVERY steps: the torch cache against its reserve, in the log and
        // the step event.
        if plan.epoch % TORCH_CACHE_STATS_EVERY == 0 {
            let fields = torch_cache_fields(runtime.torch_cache_reading());
            eprintln!("HY4_TORCH_CACHE_STATS {}", torch_cache_line(config.options.rank, Some(plan.epoch), &fields));
            event["torch_cache"] = fields;
        }
        // The masks applied since the last step event (and, with the knob, the drain's waits);
        // nothing without constrained requests.
        mask_wait.report(&mut event);
        emit(writer, &event)?;
        // The front end computes the masks of this step's constrained requests from here on.
        mask_wait.stepped();
        // DFly: the step's tokens are out; its draft pass now, before the next step boundary
        // (retirements, admissions) and the next plan, which verifies these drafts.
        if !drafted {
            last_draft_ms =
                Some(draft_pass(runtime, requests, &mut scheduler, &ledger, &plan, &outputs, &continuing, options.rank)?);
        }
    }
}

/// Pooled prefill: whether admitted `key` may pool (text only, at most `cp_plan::CP_MAX_PROMPT`
/// tokens; images are held until encoded and never pool).
fn pools(scheduler: &RankScheduler, images: &HashMap<u64, String>, key: u64) -> Result<bool> {
    let prompt = scheduler.prompt(key).ok_or_else(|| error("an admitted key has no prompt"))?;
    Ok(cp_step::poolable(prompt.len(), images.contains_key(&key)))
}

/// Log, once per waiting request, that an admitted request could not be placed yet and went back
/// to the queue (its pages are locked in the prefix cache, most often by host copies in flight).
fn note_unplaced(
    last: &mut Option<u64>,
    key: u64,
    reserved: u32,
    hit_blocks: usize,
    requests: &Requests,
    cache: &super::cache::RankCache,
) {
    if *last == Some(key) {
        return;
    }
    *last = Some(key);
    let own = u64::from(reserved).div_ceil(128).saturating_sub(hit_blocks as u64);
    eprintln!(
        "hy4 admission: request {key} waits for pages: {own} needed, {} free after eviction, {} cache copies in flight",
        requests.available_tokens() / 128,
        cache.pending()
    );
}

/// Pooled prefill: stores admitted text request `key`'s prompt under its request slot, before this
/// rank's next exchange publishes it (nothing with the switch off or a prompt that may not pool).
fn store_pooled(pooling: Option<&cp_step::Pooling>, scheduler: &RankScheduler, ledger: &Ledger, key: u64) -> Result<()> {
    let Some(pool) = pooling else { return Ok(()) };
    let prompt = scheduler.prompt(key).ok_or_else(|| error("an admitted key has no prompt"))?;
    if !cp_step::poolable(prompt.len(), false) {
        return Ok(());
    }
    pool.store(ledger.slot(key)?, key, prompt)
}

/// Pooled prefill: publishes this rank's part of the next exchange's descriptors (its decode rows
/// and decodes as an extend step takes them, its ready prompts with rows left in admission order).
fn publish_pooled(
    pool: &cp_step::Pooling,
    generation: u64,
    scheduler: &RankScheduler,
    ledger: &Ledger,
    images: &HashMap<u64, String>,
) -> Result<()> {
    let (rows, decodes, ready) = scheduler.pool_view();
    let mut prompts = Vec::with_capacity(ready.len());
    for (key, prefix, total) in ready {
        let prefix = u32::try_from(prefix).map_err(error)?;
        let total = u32::try_from(total).map_err(error)?;
        prompts.push((key, ledger.slot(key)?, prefix, total, pools(scheduler, images, key)?));
    }
    let rank = crate::cp_plan::RankDesc {
        decode_rows: u32::try_from(rows).map_err(error)?,
        decodes: u32::try_from(decodes).map_err(error)?,
    };
    pool.publish(generation, rank, &prompts)
}

/// Pooled prefill: this rank's part of the step's pooled plan for the runtime (the rows of other
/// ranks' prompts it computes with their tokens, the rows of its own prompts others compute, the
/// transfers and where it holds each prompt), the scheduler's takes of its own prompts (key,
/// received, own), and the step event's record of the part.
type PooledPart = (super::super::capacity::PooledStep, Vec<(u64, usize, usize)>, Value);

/// See [`PooledPart`].
fn pooled_part(
    pool: &cp_step::Pooling,
    descs: &crate::cp_sync::StepDescs,
    pooled: &crate::cp_plan::Pooled,
    ledger: &Ledger,
    active: u32,
) -> Result<PooledPart> {
    use super::super::capacity::{ForeignRows, PooledStep, PromptPlace};
    let rank = usize::from(ledger.rank);
    let part = cp_step::rank_part(rank, pooled, &descs.prompts);
    let mut foreign = Vec::with_capacity(part.foreign.len());
    for &(prompt, start, rows, region) in &part.foreign {
        let p = &descs.prompts[prompt];
        foreign.push(ForeignRows {
            request_id: u32::from(p.owner) * active + u32::from(p.slot),
            owner: p.owner,
            slot: u32::from(p.slot),
            epoch: 0,
            start,
            tokens: pool.tokens(descs, prompt, start, rows)?,
            region,
        });
    }
    let mut received = Vec::new();
    let mut takes = Vec::with_capacity(part.own.len());
    for &(prompt, rows, own) in &part.own {
        let key = cp_step::key_of(descs, prompt);
        if rows > 0 {
            received.push((ledger.id(key)?, rows));
        }
        takes.push((key, rows as usize, own as usize));
    }
    let mut places = Vec::with_capacity(descs.prompts.len());
    for (i, p) in descs.prompts.iter().enumerate() {
        places.push(if usize::from(p.owner) == rank {
            PromptPlace::Own(ledger.id(cp_step::key_of(descs, i))?)
        } else if let Some(f) = part.foreign.iter().find(|f| f.0 == i) {
            PromptPlace::Region(f.3)
        } else {
            PromptPlace::Absent
        });
    }
    let record = json!({
        "foreign": part.foreign.iter().map(|f| u64::from(f.2)).sum::<u64>(),
        "received": part.own.iter().map(|o| u64::from(o.1)).sum::<u64>(),
        "moved": pooled.moved,
        "deferred": pooled.deferred,
        "shed": pooled.shed,
    });
    Ok((PooledStep { foreign, received, transfers: part.transfers, places }, takes, record))
}

/// The worker phase of a planned chunk of `rows` rows: a decode chunk with drafts ([last token,
/// drafts..], MTP's or DFly2's, any count of them) verifies; one of its last token alone (no
/// drafts, or a step whose backlog caps the drafts to none) decodes, which accepts and commits as
/// a verify that rejected every draft; an extend chunk extends.
fn request_phase(phase: Phase, rows: usize) -> RequestPhase {
    match phase {
        Phase::Decode if rows > 1 => RequestPhase::Verify,
        Phase::Decode => RequestPhase::Decode,
        Phase::Extend => RequestPhase::Extend,
    }
}

/// `drafts` (output order, a request's drafts in a row) grouped by output request; their
/// requests must be `outputs`, in order.
fn grouped_drafts(drafts: &[super::super::capacity::Prediction], outputs: &[u32]) -> Result<Vec<Vec<u32>>> {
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
    Ok(grouped)
}

/// DFly's deferred draft pass after a step whose tokens are out (`Runtime::dfly_pass`): drafts
/// for the step's output requests that continue (`continuing`, the scheduler's
/// `awaiting_drafts`), handed to the scheduler (`set_drafts`) for the next step to verify. The
/// others (failed, finished, stopped or cancelled) take no pass. Returns its wall time in ms.
#[allow(clippy::too_many_arguments)]
fn draft_pass(
    runtime: &mut Runtime,
    requests: &mut Requests,
    scheduler: &mut RankScheduler,
    ledger: &Ledger,
    plan: &crate::serve_scheduler::Plan,
    outputs: &[u32],
    continuing: &[u64],
    rank: u8,
) -> Result<f64> {
    let start = monotonic_ns();
    let wanted = continuing.iter().map(|&k| ledger.id(k)).collect::<Result<Vec<u32>>>()?;
    let drafts = runtime
        .dfly_pass(requests, &wanted)
        .map_err(|e| error(format!("step {} rank {rank} draft pass failed: {e}", plan.epoch)))?;
    scheduler.set_drafts(plan, &grouped_drafts(&drafts, outputs)?).map_err(error)?;
    Ok(monotonic_ns().saturating_sub(start) as f64 / 1e6)
}

/// The step event: its epoch, `mode` (the step's phase, "e" or "d"), `collective` (the collective
/// mode the step ran in, as `step_mode` returned it: "extend" or "decode"; under
/// batch-invariant every step runs "extend"), then `fields` in order.
fn step_event(epoch: u64, phase: Phase, collective: CollectiveMode, fields: Value) -> Value {
    let phase = if phase == Phase::Extend { "e" } else { "d" };
    let collective = match collective {
        CollectiveMode::Extend => "extend",
        CollectiveMode::Decode => "decode",
    };
    let mut event = json!({"event":"step","epoch":epoch,"mode":phase,"collective":collective});
    if let (Value::Object(event), Value::Object(fields)) = (&mut event, fields) {
        event.extend(fields);
    }
    event
}

/// The collective mode of a step every rank runs (the same inputs on every rank, so the same mode).
///
/// With `batch_invariant` on (the served default, so that MoE's top-k sum rounds the same in
/// every batch) every step runs in the extend mode: pure decode steps too, so a decode row's MoE
/// runs the same kernels as a prefill row's (DeepEP normal, the contiguous grouped GEMM, the contig
/// clamp module, `ep_gather`, the shared expert at the combine-overlap SM count) whoever shares the
/// step, and a generated token's KV equals the prefill's when the prefix cache later serves it. This
/// is the switch's own behaviour, not the debug measurement `HY4_DEBUG_VERIFY_EXTEND`; no decode
/// graph runs then (graphs need the decode mode). Off: the derivation's choice, unchanged (extend
/// steps and wide decode steps extend, other decode steps decode).
pub(crate) fn step_mode(phase: Phase, wide: bool, batch_invariant: bool) -> CollectiveMode {
    match phase {
        Phase::Decode if batch_invariant || wide => CollectiveMode::Extend,
        Phase::Decode => CollectiveMode::Decode,
        Phase::Extend => CollectiveMode::Extend,
    }
}

/// The fixed batches F1, F32 and FX through this service's ledger, the request owner's plan and
/// `step_mode`, their metadata pinned (a CPU test).
#[cfg(test)]
#[path = "p3_batch_metadata.rs"]
mod p3_batch_metadata;

#[cfg(test)]
mod tests {
    use super::*;

    /// Every counter of the `tiers` event reaches the front end's copy under its own name.
    #[test]
    fn the_tiers_event_carries_every_counter_to_the_front_end() {
        let c = super::super::cache::TierCounters {
            host_hit_tokens: 1,
            host_backup_tokens: 2,
            disk_prefetched_tokens: 3,
            disk_prefetch_unfulfilled_tokens: 4,
            disk_backup_pages: 5,
            host_load_slot_full: 6,
            load_back_no_slot: 7,
            load_back_no_room: 8,
            load_back_skipped_tokens: 9,
            load_back_backup_waits: 10,
            load_back_backup_wait_ns: 11,
            load_back_backup_wait_max_ns: 12,
            load_back_backup_slow_waits: 13,
        };
        let pin = HostPin { planned_bytes: 14, pinned_bytes: 15, pin_ms: 16 };
        let event = tiers_event(&c, true, false, pin);
        let front = crate::serve_front::tier_counters_of(&event).unwrap();
        assert_eq!(
            front,
            crate::serve_front::TierCounters {
                host: true,
                disk: false,
                host_hit_tokens: 1,
                host_backup_tokens: 2,
                disk_prefetched_tokens: 3,
                disk_prefetch_unfulfilled_tokens: 4,
                disk_backup_pages: 5,
                host_load_slot_full: 6,
                load_back_no_slot: 7,
                load_back_no_room: 8,
                load_back_skipped_tokens: 9,
                load_back_backup_waits: 10,
                load_back_backup_wait_ns: 11,
                load_back_backup_wait_max_ns: 12,
                load_back_backup_slow_waits: 13,
                host_planned_bytes: 14,
                host_pinned_bytes: 15,
                host_pin_ms: 16,
            }
        );
        // An event without one of them is refused, by name.
        let mut short = event.clone();
        short.as_object_mut().unwrap().remove("load_back_backup_wait_ns");
        assert!(crate::serve_front::tier_counters_of(&short).unwrap_err().contains("load_back_backup_wait_ns"));
    }

    /// The stop token's logprob goes out with its stop item, from the scheduler's deliveries
    /// down: a verify step that emits a token, a `stop_token_ids` id and a token past it (its
    /// value left unused), an EOS as a prefill's only token, and a request without logprobs,
    /// whose stop item stays as it was. Each request with logprobs reports one value per
    /// output token and one for its stop token.
    #[test]
    fn the_stop_items_carry_the_stop_tokens_logprob() {
        let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
        // Two drafts: a verify step emits up to three tokens.
        let mut s = RankScheduler::new_with(limits, 2, Policy::Compatible).unwrap();
        // EOS 7 and the request's stop id 9, as the front end merges them.
        let stops = || Stops::new(vec![7, 9], 0);
        s.submit_with(1, vec![3; 10], 100, stops());
        s.submit_with(2, vec![4; 10], 100, stops());
        s.submit_with(3, vec![5; 10], 100, stops());
        assert_eq!(s.admit(), vec![1, 2, 3]);
        let value = |token: u32| TokenLogprob { logprob: -(token as f32) / 8.0, top: vec![(token, -(token as f32) / 8.0), (0, -4.0)] };
        // Prefill: 1 and 3 emit a token each, 2 emits the EOS at once (as many extend steps as
        // the policy plans).
        let first = |key: u64| if key == 2 { 7 } else { 1 };
        let mut items = Vec::new();
        while items.len() < 3 {
            let p = s.plan(Phase::Extend).unwrap();
            let firsts: Vec<Vec<u32>> = p.outputs.iter().map(|&k| vec![first(k)]).collect();
            let drafts: Vec<Vec<u32>> = p.outputs.iter().map(|_| vec![2; p.drafts]).collect();
            let deliveries = s.complete_emitted(&p, &firsts, Some(&drafts)).unwrap();
            let mut logprobs: HashMap<u64, std::collections::VecDeque<TokenLogprob>> = HashMap::new();
            for (&key, tokens) in p.outputs.iter().zip(&firsts) {
                if key != 3 {
                    logprobs.insert(key, tokens.iter().map(|&t| value(t)).collect());
                }
            }
            items.extend(step_items(&deliveries, &mut logprobs));
        }
        items.sort_by_key(|i| i[0].as_u64());
        assert_eq!(
            items,
            vec![json!([1, 1, false, logprob_value(&value(1))]), json!([2, 7, true, "stop", logprob_value(&value(7))]), json!([3, 1, false])]
        );
        // Verify: 1 emits [2, 9, 5] (stops at 9, 5 dropped), 3 the same without logprobs.
        let v = s.plan(Phase::Decode).unwrap();
        assert_eq!(v.outputs, vec![1, 3]);
        assert_eq!(v.drafts, 2);
        let emitted = [vec![2, 9, 5], vec![2, 9, 5]];
        let deliveries = s.complete_emitted(&v, &emitted, Some(&[vec![6, 6], vec![6, 6]])).unwrap();
        let mut logprobs: HashMap<u64, std::collections::VecDeque<TokenLogprob>> = HashMap::new();
        logprobs.insert(1, emitted[0].iter().map(|&t| value(t)).collect());
        let items = step_items(&deliveries, &mut logprobs);
        assert_eq!(
            items,
            vec![
                json!([1, 2, false, logprob_value(&value(2))]),
                json!([1, 9, true, "stop", logprob_value(&value(9))]),
                json!([3, 2, false]),
                json!([3, 9, true, "stop"]),
            ]
        );
        assert_eq!(logprobs[&1].len(), 1, "the value past the stop token is unused");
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

    /// The plan is in whole pages, as the pin: a rank that pins its whole plan is not below it
    /// in the start-up line, with a page that does not divide the size asked for.
    #[test]
    fn a_rank_that_pins_its_whole_plan_is_not_below_it() {
        const GIB: u64 = 1 << 30;
        let (asked, page_bytes) = (64 * GIB, 3 * 1024 * 1024 + 4096);
        let sizes = inferground_cache::host_size::pin_attempts(asked, page_bytes);
        let event = |pin: HostPin| {
            let c = super::super::cache::TierCounters::default();
            crate::serve_front::tier_counters_of(&tiers_event(&c, pin.pinned_bytes > 0, false, pin)).unwrap()
        };
        let (got, why) = pin_first(&sizes, page_bytes, 0, Ok::<u32, String>);
        assert!(why.is_none());
        let pinned_bytes = u64::from(got.unwrap().1) * page_bytes;
        assert!(pinned_bytes < asked);
        let whole = HostPin { planned_bytes: planned_host_bytes(asked, Some(page_bytes)), pinned_bytes, pin_ms: 38_600 };
        let line = crate::serve_front::host_tier_summary(&[event(whole); 8]);
        assert!(line.starts_with("HY4_HOST_TIER pinned 512.0 GiB of host memory over 8 ranks (64.0 GiB planned per rank)"), "{line}");
        assert!(line.ends_with("below the plan: none"), "{line}");
        // A rank that pinned half (whole pages) or nothing is below the plan.
        let half_pages = u32::try_from(sizes[1] / page_bytes).unwrap();
        let (got, _) = pin_first(&sizes, page_bytes, 0, |pages| if pages <= half_pages { Ok(pages) } else { Err(String::new()) });
        let half = HostPin { pinned_bytes: u64::from(got.unwrap().1) * page_bytes, ..whole };
        let off = HostPin { planned_bytes: planned_host_bytes(asked, None), pinned_bytes: 0, pin_ms: 1 };
        let mut ranks = [event(whole); 8];
        (ranks[2], ranks[6]) = (event(half), event(off));
        let line = crate::serve_front::host_tier_summary(&ranks);
        assert!(line.ends_with("below the plan: rank 2 32.0 GiB of 64.0 GiB, rank 6 0.0 GiB of 64.0 GiB"), "{line}");
    }

    /// The disk tier's KV format names HY4's FP8 MLA rows and indexer keys.
    #[test]
    fn the_kv_format_names_the_cache_rows() {
        use crate::forward_device::capacity_l2::cuda::{DeviceKv, LayerGroup};
        let kv = |mla: u32| DeviceKv {
            groups: vec![LayerGroup { bases: vec![0; 78], row_bytes: mla }, LayerGroup { bases: vec![0; 21], row_bytes: 132 }],
            pages: 1,
            forward: 0,
        };
        assert_eq!(kv_format(&kv(576)), "fp8-mla576-idx132");
        assert_eq!(kv_format(&kv(1152)), "bf16-mla576-idx132");
    }

    /// The `HY4_TORCH_CACHE_STATS` record: the counters, the reserve, the level before it and the
    /// headroom (negative past the reserve); a failed read keeps only the status, reserve and level.
    #[test]
    fn torch_cache_records_carry_the_headroom_against_the_reserve() {
        const MIB: i64 = 1 << 20;
        let reserve = crate::forward_device::capacity::TORCH_RESERVE_BI_ON;
        let stats = |peak: i64| CacheStats {
            reserved_current: 64 * MIB + 342 * MIB,
            reserved_peak: peak,
            allocated_current: 10 * MIB,
            allocated_peak: 300 * MIB,
        };
        let within = torch_cache_fields((reserve, 64 * MIB, Ok(stats(64 * MIB + 300 * MIB))));
        assert_eq!(
            within,
            json!({"status":0,"reserve":358_612_992u64,"reserved_before_reserve":64 * MIB,
                "reserved_current":406 * MIB,"reserved_peak":364 * MIB,
                "allocated_current":10 * MIB,"allocated_peak":300 * MIB,"headroom":42 * MIB})
        );
        let past = torch_cache_fields((reserve, 64 * MIB, Ok(stats(64 * MIB + 400 * MIB))));
        assert_eq!(past["headroom"], json!(-58 * MIB));
        let failed = torch_cache_fields((reserve, 64 * MIB, Err(-1007)));
        assert_eq!(failed, json!({"status":-1007,"reserve":358_612_992u64,"reserved_before_reserve":64 * MIB}));
        // The line: rank, where it was read (a step with its epoch, or the stop), then the fields.
        let line = torch_cache_line(3, Some(512), &past);
        assert_eq!((&line["rank"], &line["at"], &line["epoch"]), (&json!(3), &json!("step"), &json!(512)));
        assert_eq!(line["headroom"], json!(-58 * MIB));
        let stop = torch_cache_line(5, None, &failed);
        assert_eq!(stop, json!({"rank":5,"at":"stop","status":-1007,"reserve":358_612_992u64,
            "reserved_before_reserve":64 * MIB}));
    }

    /// With `batch_invariant` on every step extends, wide or not; off, the
    /// derivation's choice (the match this function replaced) for every combination.
    /// The step event's `collective` is the mode step_mode returned, on both arms, beside the phase
    /// in `mode` (a pure decode step under batch-invariant reads `"mode":"d","collective":"extend"`).
    /// (`tests/p3_batch_invariance.rs` pins step_mode's call count: two here.)
    #[test]
    fn batch_invariant_makes_every_step_extend_and_off_is_the_derivation() {
        for phase in [Phase::Decode, Phase::Extend] {
            for wide in [false, true] {
                let on = step_mode(phase, wide, true);
                assert_eq!(on, CollectiveMode::Extend, "{phase:?} wide={wide}");
                let derived = match phase {
                    Phase::Decode if wide => CollectiveMode::Extend,
                    Phase::Decode => CollectiveMode::Decode,
                    Phase::Extend => CollectiveMode::Extend,
                };
                let off = step_mode(phase, wide, false);
                assert_eq!(off, derived, "{phase:?} wide={wide}");
                let phase_name = if phase == Phase::Extend { "e" } else { "d" };
                let off_name = if phase == Phase::Decode && !wide { "decode" } else { "extend" };
                for (mode, collective) in [(on, "extend"), (off, off_name)] {
                    assert_eq!(
                        step_event(9, phase, mode, json!({"rows": 3, "items": []})),
                        json!({"event": "step", "epoch": 9, "mode": phase_name, "collective": collective, "rows": 3, "items": []}),
                        "{phase:?} wide={wide} {mode:?}"
                    );
                }
            }
        }
    }
    /// A planned chunk's worker phase: a decode chunk with drafts verifies whatever their count
    /// (DFly2's K, or the backlog drafts), one of its last token alone decodes (a request that
    /// verifies none commits its one token as an all-rejected verify does), an extend chunk extends.
    #[test]
    fn decode_chunks_verify_any_draft_count_and_decode_alone() {
        for rows in 2..=1 + crate::serving_batch::MAX_MTP_DRAFTS {
            assert_eq!(request_phase(Phase::Decode, rows), RequestPhase::Verify, "{rows}");
        }
        assert_eq!(request_phase(Phase::Decode, 1), RequestPhase::Decode);
        assert_eq!(request_phase(Phase::Extend, 1), RequestPhase::Extend);
        assert_eq!(request_phase(Phase::Extend, 4096), RequestPhase::Extend);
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
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[120832],"max_new_tokens":4}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":0}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"x":1}"#));
        assert!(ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[120025,120020]}"#));
        assert!(ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[],"min_new_tokens":4}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"min_new_tokens":5}"#));
        assert!(!ok(r#"{"op":"submit","key":3,"input_ids":[1],"max_new_tokens":4,"stop_token_ids":[120832]}"#));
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
            r#"{"logit_bias":[[120832,1.0]]}"#,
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
        let first = step_sampling(&s, &mut state, &neutral, 6, 2, false).unwrap().unwrap().extras.unwrap();
        assert_eq!((first.reset, first.committed.clone(), first.masked.clone(), first.masked_rows), (true, vec![], vec![9], 2));
        // A plain sampled request has no extras at all.
        assert_eq!(step_sampling(&s, &mut state, &neutral, 7, 3, false).unwrap().unwrap().extras, None);
        let p = s.plan(Phase::Extend).unwrap();
        assert!(p.outputs.contains(&6));
        let emitted: Vec<Vec<u32>> = p.outputs.iter().map(|&k| vec![if k == 6 { 4 } else { 5 }]).collect();
        let drafts = vec![vec![1; p.drafts]; p.outputs.len()];
        s.complete_emitted(&p, &emitted, Some(&drafts)).unwrap();
        // One output: recorded once, no second reset, one masked row left.
        let next = step_sampling(&s, &mut state, &neutral, 6, 2, false).unwrap().unwrap().extras.unwrap();
        assert_eq!((next.reset, next.committed.clone(), next.masked_rows), (false, vec![4], 1));
        let again = step_sampling(&s, &mut state, &neutral, 6, 2, false).unwrap().unwrap().extras.unwrap();
        assert!(again.committed.is_empty());
        // Greedy requests take no sampling.
        s.submit_with(8, (0..10).collect(), 4, Stops::none());
        assert!(step_sampling(&s, &mut state, &neutral, 8, 1, false).unwrap().is_none());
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

    /// What a test drain receives: a mask frame (key, epoch) or another frame.
    #[derive(Clone, Debug, PartialEq)]
    enum Frame {
        Mask(u64, u64),
        Other,
    }

    /// The service's drain over test frames: masks applied to `scheduler` and `wait` as `run`
    /// applies them, until the channel is empty (or the wait timed out).
    fn drain(wait: &mut MaskWait, rx: &Receiver<Frame>, scheduler: &mut RankScheduler) -> Vec<Frame> {
        let mut seen = Vec::new();
        loop {
            match wait.receive(rx, false) {
                Ok(Frame::Mask(key, epoch)) => {
                    scheduler.set_held(key, false);
                    wait.arrived(key, epoch, monotonic_ns());
                    seen.push(Frame::Mask(key, epoch));
                }
                Ok(other) => seen.push(other),
                Err(TryRecvError::Empty) => return seen,
                Err(TryRecvError::Disconnected) => panic!("disconnected"),
            }
        }
    }

    fn two_requests() -> RankScheduler {
        use crate::serve_scheduler::Limits;
        let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
        let mut s = RankScheduler::new_with_mtp(limits, false).unwrap();
        s.submit_with(6, (0..10).collect(), 100, Stops::none());
        s.submit_with(7, (0..10).collect(), 100, Stops::none());
        s.admit();
        s
    }

    /// The knob: unset, empty or 0 is no wait; whole microseconds up to the cap; anything else
    /// refused rather than ignored.
    #[test]
    fn the_mask_wait_knob_is_zero_by_default_and_refuses_bad_values() {
        assert_eq!(mask_wait_us(None).unwrap(), 0);
        assert_eq!(mask_wait_us(Some("")).unwrap(), 0);
        assert_eq!(mask_wait_us(Some("0")).unwrap(), 0);
        assert_eq!(mask_wait_us(Some("2000")).unwrap(), 2000);
        assert_eq!(mask_wait_us(Some(" 6000 ")).unwrap(), 6000);
        assert_eq!(mask_wait_us(Some("20000")).unwrap(), MAX_MASK_WAIT_US);
        for bad in ["20001", "-1", "2ms", "1.5", "x"] {
            assert!(mask_wait_us(Some(bad)).is_err(), "{bad}");
        }
    }

    /// Knob 0: whatever awaits a mask, the drain is `try_recv` (no deadline is ever set, the
    /// clock is not read for it) and the same-plan gate still blocks; a step event without
    /// arrived masks is written byte for byte as before, with the knob or without.
    #[test]
    fn knob_zero_is_todays_drain_and_step_events_without_masks_are_unchanged() {
        let mut wait = MaskWait::new(0);
        wait.hold(6, 3);
        wait.stepped();
        assert_eq!(wait.deadline, None);
        let (tx, rx) = channel::<Frame>();
        let start = std::time::Instant::now();
        assert_eq!(wait.receive(&rx, false), Err(TryRecvError::Empty));
        assert!(start.elapsed() < Duration::from_secs(1));
        // The hold gate blocks until a frame comes, as before.
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            tx.send(Frame::Other).unwrap();
            tx
        });
        assert_eq!(wait.receive(&rx, true), Ok(Frame::Other));
        drop(sender.join().unwrap());
        assert_eq!(wait.receive(&rx, true), Err(TryRecvError::Disconnected));
        // A step event of the service's shape, without and with the knob, no mask arrived.
        let event = || {
            step_event(12, Phase::Decode, CollectiveMode::Extend, json!({"rows":2,"decodes":2,"lookups":0,"tokens":2,
                "items":[[6,11,false],[7,12,true]],"t":[1,2,3,4],"gpu_ms":3.5,"gpu_gap_ms":null,"host_enqueue_ms":1.0,
                "host_enqueue_cpu_ms":1.0,"verify_graph":0,"verify_graph_b":0}))
        };
        let before = serde_json::to_string(&event()).unwrap();
        for bound in [0, 2000] {
            let mut wait = MaskWait::new(bound);
            wait.hold(6, 11);
            wait.stepped();
            let mut e = event();
            wait.report(&mut e);
            assert_eq!(serde_json::to_string(&e).unwrap(), before, "knob {bound}");
        }
        // Applied masks are reported once, with the epoch they answer and their read time.
        let mut wait = MaskWait::new(0);
        wait.hold(6, 11);
        wait.arrived(6, 11, 99);
        let mut e = event();
        wait.report(&mut e);
        assert_eq!(e["masks_in"], json!([[6, 11, 99]]));
        assert!(e.get("mask_wait").is_none());
        let mut again = event();
        wait.report(&mut again);
        assert_eq!(serde_json::to_string(&again).unwrap(), before);
    }

    /// Knob 0 against the drain this service had before the knob, frame by frame on twin
    /// channels: the same result for every receive, held or not, with requests awaiting masks,
    /// across steps and at disconnect. And with no constrained request (nothing is ever held),
    /// every knob drains without waiting and writes every step event unchanged.
    #[test]
    fn knob_zero_receives_exactly_as_the_drain_before_it() {
        fn before<T>(inbound: &Receiver<T>, held: bool) -> std::result::Result<T, TryRecvError> {
            if held {
                inbound.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                inbound.try_recv()
            }
        }
        let steps = [vec![], vec![Frame::Other], vec![Frame::Mask(6, 1), Frame::Other], vec![Frame::Mask(7, 2)], vec![]];
        let mut wait = MaskWait::new(0);
        let (tx, rx) = channel::<Frame>();
        let (tx_before, rx_before) = channel::<Frame>();
        for (epoch, frames) in steps.into_iter().enumerate() {
            wait.hold(6, epoch as u64);
            wait.hold(7, epoch as u64);
            for f in frames {
                tx.send(f.clone()).unwrap();
                tx_before.send(f).unwrap();
            }
            // The same-plan gate's blocking receive, on a frame that is there.
            tx.send(Frame::Other).unwrap();
            tx_before.send(Frame::Other).unwrap();
            assert_eq!(wait.receive(&rx, true), before(&rx_before, true));
            loop {
                let (now, then) = (wait.receive(&rx, false), before(&rx_before, false));
                assert_eq!(now, then, "epoch {epoch}");
                match now {
                    Ok(Frame::Mask(key, e)) => wait.arrived(key, e, 1),
                    Ok(Frame::Other) => {}
                    Err(_) => break,
                }
            }
            wait.stepped();
            assert_eq!((wait.deadline, wait.waited_ns, wait.timeouts), (None, 0, 0));
        }
        drop((tx, tx_before));
        assert_eq!(wait.receive(&rx, false), before(&rx_before, false));
        assert_eq!(wait.receive(&rx, true), before(&rx_before, true));
        // No constrained request: no wait and no new field at any knob, step after step.
        let event = step_event(3, Phase::Decode, CollectiveMode::Extend, json!({"rows":1,"items":[[5,9,false]],"t":[1,2,3,4]}));
        let text = serde_json::to_string(&event).unwrap();
        for bound in [0, 2000, MAX_MASK_WAIT_US] {
            let mut wait = MaskWait::new(bound);
            let (tx, rx) = channel::<Frame>();
            for _ in 0..3 {
                tx.send(Frame::Other).unwrap();
                assert_eq!(wait.receive(&rx, false), Ok(Frame::Other));
                assert_eq!(wait.receive(&rx, false), Err(TryRecvError::Empty));
                let mut e = event.clone();
                wait.report(&mut e);
                assert_eq!(serde_json::to_string(&e).unwrap(), text, "knob {bound}");
                wait.stepped();
            }
            assert_eq!((wait.waited_ns, wait.timeouts), (0, 0), "knob {bound}");
        }
    }

    /// With a bound, a mask that comes within it ends the wait and its request is planned in the
    /// same step; the rest of the drain does not wait once nothing awaits.
    #[test]
    fn a_mask_within_the_bound_joins_the_same_step() {
        let mut s = two_requests();
        // 6 continues constrained and waits for its mask; a step without it runs 7. (A test
        // bound far above the frame's delay, so that a loaded host cannot turn it into a timeout.)
        assert!(s.set_held(6, true));
        let p = s.plan(Phase::Extend).unwrap();
        assert_eq!(p.outputs, vec![7]);
        s.complete_emitted(&p, &[vec![1]], None).unwrap();
        let mut wait = MaskWait::new(5_000_000);
        wait.hold(6, 1);
        wait.stepped();
        let (tx, rx) = channel::<Frame>();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            tx.send(Frame::Other).unwrap();
            tx.send(Frame::Mask(6, 1)).unwrap();
            tx
        });
        assert_eq!(drain(&mut wait, &rx, &mut s), vec![Frame::Other, Frame::Mask(6, 1)]);
        assert!(wait.awaiting.is_empty() && wait.timeouts == 0 && wait.waited_ns > 0);
        // Released in this drain, so the next plan has it.
        let p = s.plan(Phase::Extend).unwrap();
        assert!(p.outputs.contains(&6), "{:?}", p.outputs);
        let mut e = json!({});
        wait.report(&mut e);
        assert_eq!((e["masks_in"][0][0].clone(), e["masks_in"][0][1].clone()), (json!(6), json!(1)));
        assert_eq!(e["mask_wait"][1], json!(0));
        // Nothing awaits now: the next drain returns at once although the deadline stands.
        let start = std::time::Instant::now();
        assert!(drain(&mut wait, &rx, &mut s).is_empty());
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!((wait.timeouts, wait.waited_ns), (0, 0));
        drop(sender.join().unwrap());
    }

    /// A mask later than the bound: the drain gives up at the deadline (one timeout), the step
    /// runs without the request, later drains of the step do not wait again, and the late mask
    /// releases the request for the step after.
    #[test]
    fn a_late_mask_falls_back_to_the_next_step() {
        let mut s = two_requests();
        assert!(s.set_held(6, true));
        let mut wait = MaskWait::new(50_000);
        wait.hold(6, 1);
        wait.stepped();
        let (tx, rx) = channel::<Frame>();
        let start = std::time::Instant::now();
        assert!(drain(&mut wait, &rx, &mut s).is_empty());
        let waited = start.elapsed();
        assert!(waited >= Duration::from_millis(40) && waited < Duration::from_secs(10), "{waited:?}");
        assert_eq!((wait.timeouts, wait.deadline), (1, None));
        assert_eq!(s.plan(Phase::Extend).unwrap().outputs, vec![7]);
        // A second drain of the same step (no rank was ready) does not wait.
        let waited_ns = wait.waited_ns;
        assert!(drain(&mut wait, &rx, &mut s).is_empty());
        assert_eq!((wait.timeouts, wait.waited_ns), (1, waited_ns));
        let mut e = json!({});
        wait.report(&mut e);
        assert_eq!(e["mask_wait"][1], json!(1));
        tx.send(Frame::Mask(6, 1)).unwrap();
        assert_eq!(drain(&mut wait, &rx, &mut s), vec![Frame::Mask(6, 1)]);
        assert!(wait.awaiting.is_empty());
    }

    /// Cancel, stop and retirement take a request out of the awaited set (the front end sends a
    /// cancel instead of a mask when the grammar rejects a token), so no drain waits for a frame
    /// that will not come; a mask for another epoch or a forgotten request changes nothing.
    #[test]
    fn cancel_stop_and_retirement_keep_the_awaited_set_right() {
        let mut wait = MaskWait::new(5_000_000);
        for key in [1, 2, 3, 4] {
            wait.hold(key, 7);
        }
        wait.forget(1); // cancel
        wait.arrived(2, 6, 10); // another epoch's frame
        assert_eq!(wait.awaiting.len(), 3);
        wait.arrived(2, 7, 11);
        wait.arrived(1, 7, 12); // the cancelled request's mask came anyway
        assert_eq!(wait.applied, vec![(2, 7, 11)]);
        wait.forget(3); // retired
        for key in [3, 4, 5] {
            wait.forget(key); // stop: every known key, awaited or not
        }
        assert!(wait.awaiting.is_empty());
        wait.stepped();
        let (_tx, rx) = channel::<Frame>();
        let start = std::time::Instant::now();
        assert_eq!(wait.receive(&rx, false), Err(TryRecvError::Empty));
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!((wait.timeouts, wait.waited_ns), (0, 0));
    }

    /// No deadlock: a front end that goes away during a wait ends it at once (the service
    /// then stops as before), and a wait never outlasts its bound.
    #[test]
    fn a_wait_ends_on_disconnect_and_never_outlasts_its_bound() {
        let mut wait = MaskWait::new(60_000_000);
        wait.hold(6, 1);
        wait.stepped();
        let (tx, rx) = channel::<Frame>();
        let sender = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(2));
            drop(tx);
        });
        let start = std::time::Instant::now();
        assert_eq!(wait.receive(&rx, false), Err(TryRecvError::Disconnected));
        assert!(start.elapsed() < Duration::from_secs(30));
        sender.join().unwrap();
        let mut wait = MaskWait::new(1_000);
        wait.hold(6, 1);
        let (_tx, rx) = channel::<Frame>();
        for _ in 0..3 {
            wait.stepped();
            let start = std::time::Instant::now();
            assert_eq!(wait.receive(&rx, false), Err(TryRecvError::Empty));
            assert!(start.elapsed() < Duration::from_secs(5));
            assert_eq!(wait.receive(&rx, false), Err(TryRecvError::Empty));
        }
        assert_eq!(wait.timeouts, 3);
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

    /// P6: a submit with an image is refused on a rank whose vision is off (the front end answers
    /// such a request with 400 before it reaches a rank; a frame that does is malformed), and
    /// read, normalized and patched on a rank whose vision is on, beside every other optional
    /// field (eleven in all). Its layout is checked against the frame's own prompt.
    #[test]
    fn image_submits_need_vision_and_carry_their_patched_image() {
        use crate::serve_vision::test_support::{image_prompt, params};
        let (prompt, layout, image) = image_prompt(&[1, 2], 64, 64, &[3], 9);
        let mut frame = json!({"op":"submit","key":3,"input_ids":prompt,"max_new_tokens":4,"image":image});
        let err = parse_inbound(&frame).err().expect("refused with vision off").to_string();
        assert!(err.contains("vision is off"), "{err}");
        let params = params();
        match parse_inbound_with(&frame, Some(&params)) {
            Ok(Inbound::Submit { image: Some(job), cache_salt: None, .. }) => {
                assert_eq!(job.layout, layout);
                assert_eq!(job.patches.len(), 16 * 768);
            }
            _ => panic!("an image submit"),
        }
        // Text submits carry no image, with vision on or off.
        let text = json!({"op":"submit","key":4,"input_ids":[1,2],"max_new_tokens":4});
        assert!(matches!(parse_inbound_with(&text, Some(&params)), Ok(Inbound::Submit { image: None, .. })));
        // Every optional field at once.
        let words = vec![0u32; MASK_WORDS];
        frame["stop_token_ids"] = json!([1]);
        frame["min_new_tokens"] = json!(1);
        frame["sampling"] = json!({"temperature":1.0,"top_p":1.0,"top_k":1,"min_p":0.0,"seed":0});
        frame["extras"] = json!({});
        frame["grammar"] = json!(crate::serve_front::mask_text(&words));
        frame["cache_salt"] = json!("t");
        assert_eq!(frame.as_object().unwrap().len(), 11);
        assert!(matches!(parse_inbound_with(&frame, Some(&params)), Ok(Inbound::Submit { image: Some(_), .. })));
        // The image must match the frame's prompt.
        let mut moved = frame.clone();
        moved["input_ids"] = json!([1, 2, 3]);
        assert!(parse_inbound_with(&moved, Some(&params)).is_err());
        let mut extra = frame;
        extra["x"] = json!(1);
        assert!(parse_inbound_with(&extra, Some(&params)).is_err());
    }
}

#[cfg(test)]
mod pooled_tests {
    use super::*;
    use crate::cp_plan::CP_RANKS;
    use std::path::Path;
    use std::sync::Mutex;

    const STEPS: u64 = 48;
    const DRAFTS: usize = 3;

    /// The scripted prompts: (step submitted, rank, key, length). Rank 6's prompt is longer than a
    /// pooled prompt may be, so the steps while it is in flight run per rank.
    const PROMPTS: [(u64, usize, u64, usize); 6] =
        [(0, 2, 101, 9000), (0, 5, 102, 3000), (1, 7, 103, 200), (2, 0, 104, 12_000), (4, 3, 105, 16_384), (20, 6, 106, 20_000)];

    fn prompt_tokens(key: u64, len: usize) -> Vec<u32> {
        (0..len as u32).map(|p| (key as u32) * 100_000 + p).collect()
    }

    /// What a rank saw: per step whether it pooled and the decision's rows, and every prompt row
    /// it computed (key, position, token).
    #[derive(Default)]
    struct Seen {
        decisions: Vec<Option<(u64, u64)>>,
        rows: Vec<(u64, u32, u32)>,
        emitted: Vec<u64>,
    }

    fn run_rank(sync: &Path, rank: usize, seen: &Mutex<Vec<Seen>>) -> std::result::Result<(), String> {
        let e = |x: &dyn std::fmt::Display| format!("rank {rank}: {x}");
        let limits = Limits { active_per_rank: 32, chunk_rows: 2240, resident_tokens: 1 << 20 };
        let mut scheduler = RankScheduler::new_with(limits, DRAFTS, Policy::PrefillFirst).map_err(|x| e(&x))?;
        scheduler.set_mixed(true).map_err(|x| e(&x))?;
        scheduler.set_dfly(true).map_err(|x| e(&x))?;
        scheduler.set_step_rows(crate::serve_scheduler::DFLY_MACHINE_STEP_ROWS).map_err(|x| e(&x))?;
        let mut step_sync = StepSync::open(sync, rank, Duration::from_secs(60)).map_err(|x| e(&x))?;
        let pool = cp_step::Pooling::open(sync, rank as u8).map_err(|x| e(&x))?;
        let mut ledger = Ledger::new(rank as u8, 32);
        let images = HashMap::new();
        let mut mine = Seen::default();
        // Every rank decodes two requests throughout (short prompts its own rank prefills).
        for n in 0..2 {
            scheduler.submit(10_000 + rank as u64 * 10 + n, prompt_tokens(1, 16), 100_000);
        }
        for step in 0..STEPS {
            for &(at, owner, key, len) in &PROMPTS {
                if at == step && owner == rank {
                    scheduler.submit(key, prompt_tokens(key, len), 2);
                }
            }
            for key in scheduler.retire_finished() {
                let (id, _) = ledger.ids.remove(&key).ok_or_else(|| e(&"retired key not admitted"))?;
                ledger.free.insert(id - rank as u32 * 32);
            }
            for key in scheduler.admit() {
                let slot = *ledger.free.iter().next().ok_or_else(|| e(&"no free slot"))?;
                ledger.free.remove(&slot);
                ledger.ids.insert(key, (rank as u32 * 32 + slot, 0));
                store_pooled(Some(&pool), &scheduler, &ledger, key).map_err(|x| e(&x))?;
            }
            let generation = step_sync.generation() + 1;
            publish_pooled(&pool, generation, &scheduler, &ledger, &images).map_err(|x| e(&x))?;
            let prefix: HashMap<u64, usize> = scheduler.pool_view().2.iter().map(|&(k, p, _)| (k, p)).collect();
            let ready = scheduler.readiness();
            let word = StepWord {
                epoch: scheduler.epoch(),
                flags: flags(ready, false, true) | if scheduler.partial() { PARTIAL_EXTEND } else { 0 },
                ..StepWord::default()
            };
            let words = step_sync.exchange(word).map_err(|x| e(&x))?;
            if words.iter().any(|w| w.epoch != word.epoch) {
                return Err(e(&"ranks disagree on the step epoch"));
            }
            let all = words.iter().fold(Readiness::default(), |a, w| {
                a.union(Readiness { decode: w.flags & DECODE_READY != 0, extend: w.flags & EXTEND_READY != 0 })
            });
            let census = Census {
                ranks: words.len(),
                extend_ranks: words.iter().filter(|w| w.flags & EXTEND_READY != 0).count(),
                partial: words.iter().any(|w| w.flags & PARTIAL_EXTEND != 0),
            };
            let Some(phase) = scheduler.decide_with(all, census) else {
                mine.decisions.push(None);
                continue;
            };
            scheduler.decide_drafts(0, 0, 0);
            let mut decided = None;
            let plan = if phase == Phase::Extend {
                let descs = pool.read(generation).map_err(|x| e(&x))?;
                let shape = cp_step::Shape {
                    chunk_rows: limits.chunk_rows,
                    machine_rows: scheduler.step_rows(),
                    idle_decode_rows: scheduler.decode_rows(),
                    drafts: true,
                };
                let decision = cp_step::decide(&descs, shape);
                match decision.pooled.as_ref() {
                    Some(pooled) => {
                        decided = Some((decision.pooled_rows, decision.local_rows));
                        let (step, takes, record) = pooled_part(&pool, &descs, pooled, &ledger, 32).map_err(|x| e(&x))?;
                        for f in &step.foreign {
                            let key = (f.request_id / 32, f.request_id % 32);
                            let owner_key = descs
                                .prompts
                                .iter()
                                .zip(&descs.keys)
                                .find(|(p, _)| (u32::from(p.owner), u32::from(p.slot)) == key)
                                .map(|(_, &k)| k - 1)
                                .ok_or_else(|| e(&"a foreign row names no step prompt"))?;
                            mine.rows.extend(f.tokens.iter().enumerate().map(|(i, &t)| (owner_key, f.start + i as u32, t)));
                        }
                        // Own prompts' received rows are counted by the ranks that computed them.
                        let received: u64 = step.received.iter().map(|r| u64::from(r.1)).sum();
                        if record["received"] != json!(received) {
                            return Err(e(&"the record's received rows differ from the step's"));
                        }
                        for &(key, rows, _) in &takes {
                            if rows > 0 && !step.received.iter().any(|&(id, n)| Some(id) == ledger.ids.get(&key).map(|x| x.0) && n as usize == rows) {
                                return Err(e(&"a take's received rows are not in the step"));
                            }
                        }
                        let plan = scheduler.plan_pooled(&takes).map_err(|x| e(&x))?;
                        for c in plan.chunks.iter().filter(|c| c.phase == Phase::Extend) {
                            let rows = takes.iter().find(|t| t.0 == c.key).map_or(0, |t| t.1);
                            let start = (prefix[&c.key] + rows) as u32;
                            mine.rows.extend(c.tokens.iter().enumerate().map(|(i, &t)| (c.key, start + i as u32, t)));
                        }
                        plan
                    }
                    None => {
                        let plan = scheduler.plan_in(phase, census).map_err(|x| e(&x))?;
                        for c in plan.chunks.iter().filter(|c| c.phase == Phase::Extend) {
                            let start = prefix[&c.key] as u32;
                            mine.rows.extend(c.tokens.iter().enumerate().map(|(i, &t)| (c.key, start + i as u32, t)));
                        }
                        plan
                    }
                }
            } else {
                scheduler.plan_in(phase, census).map_err(|x| e(&x))?
            };
            mine.decisions.push(decided);
            mine.emitted.extend(plan.chunks.iter().filter(|c| c.phase == Phase::Extend && plan.outputs.contains(&c.key)).map(|c| c.key));
            let emitted: Vec<Vec<u32>> = plan.outputs.iter().map(|_| vec![7]).collect();
            scheduler.complete_emitted_first(&plan, &emitted).map_err(|x| e(&x))?;
            let drafts: Vec<Vec<u32>> = plan.outputs.iter().map(|_| vec![8; DRAFTS]).collect();
            scheduler.set_drafts(&plan, &drafts).map_err(|x| e(&x))?;
        }
        seen.lock().unwrap()[rank] = mine;
        Ok(())
    }

    fn sync_dir() -> PathBuf {
        std::env::temp_dir().join(format!("hy4-pooled-service-{}", std::process::id()))
    }

    fn sync_path(dir: PathBuf) -> PathBuf {
        dir.join("sync")
    }

    /// Eight ranks run the service's pooled glue (store at admission, publish before the exchange,
    /// read and decide after it, the rank's part and the scheduler's pooled plan) over one step-sync
    /// region and one side region, with real schedulers and no device: every rank takes the same
    /// decision each step, the pooled steps happen while only poolable prompts are in flight and
    /// not while the long one is, and every position of every scripted prompt is computed exactly
    /// once, on some rank, with its owner's token, before its owner emits it.
    #[test]
    fn eight_ranks_pool_every_prompt_row_exactly_once_with_its_owners_tokens() {
        let dir = sync_dir();
        std::fs::create_dir_all(&dir).unwrap();
        let sync = sync_path(dir.clone());
        crate::serve_sync::create(&sync).unwrap();
        crate::cp_sync::create(&crate::cp_sync::region_path(&sync)).unwrap();
        let seen: Mutex<Vec<Seen>> = Mutex::new((0..CP_RANKS).map(|_| Seen::default()).collect());
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..CP_RANKS).map(|rank| {
                let (sync, seen) = (&sync, &seen);
                s.spawn(move || run_rank(sync, rank, seen))
            }).collect();
            for h in handles {
                h.join().unwrap().unwrap();
            }
        });
        std::fs::remove_dir_all(&dir).unwrap();
        let seen = seen.into_inner().unwrap();
        assert!(seen.iter().all(|x| x.decisions == seen[0].decisions), "every rank takes the same decision");
        let pooled_steps = seen[0].decisions.iter().filter(|d| d.is_some()).count();
        assert!(pooled_steps > 0, "some step pools");
        for &(_, owner, key, len) in &PROMPTS {
            let mut rows: Vec<(u32, u32)> =
                seen.iter().flat_map(|x| x.rows.iter().filter(|r| r.0 == key).map(|r| (r.1, r.2))).collect();
            rows.sort_unstable();
            let want: Vec<(u32, u32)> = prompt_tokens(key, len).into_iter().enumerate().map(|(p, t)| (p as u32, t)).collect();
            assert_eq!(rows, want, "prompt {key}: every position once with its token");
            assert!(seen[owner].emitted.contains(&key), "prompt {key} emits on its owner");
            assert!(seen.iter().enumerate().all(|(r, x)| r == owner || !x.emitted.contains(&key)));
        }
        // Rank 6's prompt (longer than a pooled prompt) is computed by rank 6 alone.
        let ranks_of_106: BTreeSet<usize> =
            seen.iter().enumerate().filter(|(_, x)| x.rows.iter().any(|r| r.0 == 106)).map(|(r, _)| r).collect();
        assert_eq!(ranks_of_106, BTreeSet::from([6]));
        // Prompts that pool are computed on more ranks than their owner.
        let ranks_of_104: BTreeSet<usize> =
            seen.iter().enumerate().filter(|(_, x)| x.rows.iter().any(|r| r.0 == 104)).map(|(r, _)| r).collect();
        assert!(ranks_of_104.len() > 1, "prompt 104 pooled: {ranks_of_104:?}");
    }
}

#[cfg(test)]
#[path = "request_bounds_tests.rs"]
mod request_bounds_tests;
