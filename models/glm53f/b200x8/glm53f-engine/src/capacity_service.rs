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
//!   {"event":"step","epoch":E,"mode":"d"|"e","rows":R,"decodes":D,"lookups":L,"items":[[key,token,done],..],
//!    an item [key,token,true,"stop"] ends its request at the stop token `token`, which is not
//!    output; a request with logprobs has items
//!    [key,token,done,[logprob,[[id,logprob],..]]], and its stop item carries the stop token's
//!    entry: [key,token,true,"stop",[logprob,[[id,logprob],..]]];
//!    "t":[loop_start, sync_done, forward_start, forward_done],    CLOCK_MONOTONIC ns
//!    "kv_used":P,                 the rank's KV pages in use (cached pages nobody reads are not)
//!    "gpu_ms":S,"gpu_gap_ms":G,   GPU timeline span of the step and gap since the last
//!    "backlog":B}   prompt tokens the rank still has to prefill after the step (its admitted
//!    and queued requests), which the router can balance on
//!   With the prefix cache on a step also has "gap_ms": what the host did between the last
//!    forward and this one, by part (`GAP_PARTS`), when a part took more than 0.05 ms.
//!   (with GLM53F_DEBUG_STEP_PROFILE=1 also "host_stage_ms", "gpu_b_ms", "gpu_ab_gap_ms";
//!    with GLM53F_DEBUG_EXTRA_DRAFTS=n also "deeper_drafts":[[key,[emitted],[drafts],[n more]],..];
//!    with GLM53F_DEBUG_VERIFY_EXTEND=1 a "d" step runs in the extend collective mode)
//!   (GLM53F_DEBUG_DRAFT_ACCEPT=n spoils drafts before verification; events are unchanged.)
//!   With adaptive draft depth a step also has "drafts": the drafts it produced per request.
//!   A step with constrained requests that continue also has "drafts_of":[[key,[drafts]],..]:
//!   each waits for its "mask" frame before its next step.
//!   A step in which some requests could not be served (non-finite logits, a device sampling
//!   result that is not a decision, sampling that would overflow) also has
//!   "failed":[[key,"reason"],..]: those requests have no items in it, end with that error and
//!   are retired like cancelled ones; the rank and every other request go on.
//!   A "d" step that ran in the extend collective mode (wide verify: more verify rows on some rank
//!   than a decode-mode step takes) also has "wide":1.
//!   {"event":"flushed","tokens":N}   the cache dropped N tokens (0 without a cache), or
//!   {"event":"flushed","busy":true}  this rank still has requests: nothing was flushed
//!   {"event":"flushed","copies":N}   N cache copies did not land in time: nothing was flushed
//!   {"event":"tiers",...}            once the cache is built, then whenever its counters
//!     change: host and disk (the tiers this rank runs with), host_hit_tokens,
//!     host_backup_tokens, disk_prefetched_tokens, disk_prefetch_unfulfilled_tokens,
//!     disk_backup_pages, host_load_slot_full (cumulative); of the KDA snapshots,
//!     snapshots_evicted_active, snapshot_copies_skipped, snapshot_missing_tokens,
//!     host_snapshot_missing_tokens (cumulative)
//!   {"event":"stopped"}
//!
//! Ledger identities stay rank-local without changing the ledger: this rank admits only
//! its own requests, with internal ids `rank * active + slot` (disjoint across ranks) and
//! admission sequences `rank + 8 k`, strictly increasing with `seq % 8 == rank`.
use super::{emit, error, monotonic_ns, Chunk, Configuration, Options, Requests, Runtime};
use super::cache::FlushOutcome;
use crate::forward_device::capacity::CopyDrain;
use crate::forward_device::capacity_sampler::{SamplingExtras, StepExtras, StepSampling, TokenLogprob, MAX_TOP_LOGPROBS};
use crate::serve_scheduler::{Cancelled, Census, Delivery, Limits, Phase, RankScheduler, Readiness, RequestSampling, Stops};
use crate::serve_sync::{
    StepSync, StepWord, DECODE_READY, EXTEND_READY, PARTIAL_EXTEND, RANKS, STOP, WIDE_DECODE,
};
use crate::serving_batch::{CollectiveMode, RequestPhase};
use crate::Result;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

/// Bit of `StepWord::flags`: this rank still holds admitted requests.
const ACTIVE: u32 = 1 << 4;
/// Largest inbound line: accommodates full-context prompts and base64-encoded image frames.
const MAX_LINE: u64 = crate::serve_vision::MAX_FRAME_BYTES;
const VOCAB: u32 = 154_880;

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
    /// With the prefill-first policy: gathered prefill, off by default (`None`).
    pub prefill_gather: Option<crate::serve_scheduler::PrefillGather>,
    /// With the prefill-first policy: shortest prefill first (off by default).
    pub shortest_prefill_first: bool,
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
    /// The rank's device-tier cross-request prefix cache.
    /// Off: no cache call is made and every path is the measured one.
    pub prefix_cache: bool,
    /// Batch-invariant mode (`service.batch_invariant`, off by default): every step runs in
    /// `CollectiveMode::Extend` so decode and prefill rows share identical MoE reduction order.
    pub batch_invariant: bool,
    /// Multimodal vision tower (`service.vision`, on by default): loads `Glm5NextVisionModel`
    /// and encodes inbound RGB image frames on the owning rank.
    pub vision: bool,
    /// This rank's host tier in bytes (0: none). Only with `prefix_cache`.
    pub host_cache_bytes: u64,
    /// The host tier's share for KDA snapshots, in percent (see `plan_host_tier_budget`).
    pub host_snapshot_percent: u32,
    /// The host tier drops interior anchors before the ends of prompts and replies.
    pub host_anchors_first: bool,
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
        images: Vec<crate::serve_vision::ImagePayload>,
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
        Some("submit") if (4..=11).contains(&m.len()) => {
            let optional = [
                "stop_token_ids",
                "min_new_tokens",
                "sampling",
                "extras",
                "grammar",
                "cache_salt",
                "images",
                "image",
            ];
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
            let images = match (m.get("images"), m.get("image")) {
                (Some(_), Some(_)) => return Err(error("submit cannot carry both `images` and `image`")),
                (Some(v), None) | (None, Some(v)) => crate::serve_vision::parse_image_frames(v, &prompt)?,
                (None, None) => Vec::new(),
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
                images,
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
    /// Diagnostics (`GLM53F_DEBUG_GRAMMAR_STATS=1`): monotonic phase latch (`false` while the
    /// front-end `ReasoningGate` emits all-allow reasoning rows, `true` once grammar bits restrict
    /// the vocabulary), last emitting epoch, and monotonic timestamp of the `drafts_of` emission.
    in_constrained: bool,
    last_emit_epoch: Option<u64>,
    awaiting_since_ns: u64,
}

/// A constrained request planned into the current step whose grammar masks are awaited after
/// the GPU forward pass is enqueued (`GLM53F_GRAMMAR_OVERLAP=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingMask {
    key: u64,
    request_id: u32,
    epoch: u64,
}

/// Overlap constrained-decoding grammar mask computation with the next step's GPU forward
/// pass (`GLM53F_GRAMMAR_OVERLAP`, on by default; `0` reverts to legacy step-hold mode).
pub(crate) fn grammar_overlap() -> bool {
    std::env::var_os("GLM53F_GRAMMAR_OVERLAP").is_none_or(|v| v != "0")
}

/// Diagnostic helper (`GLM53F_DEBUG_GRAMMAR_STATS=1` only; NEVER used for masking decisions):
/// `ReasoningGate::fill_mask` allows all non-EOS vocabulary bits while in the thinking phase
/// (disallowing at most a handful of EOS ids above 150,400), whereas an active xgrammar
/// JSON/tool constraint disallows thousands of tokens across `[0, 150_400)`.
fn is_reasoning_mask(row: &[u32]) -> bool {
    const CHECK_WORDS: usize = 4700; // tokens 0..150_400 (strictly below special/EOS ids)
    let n = row.len().min(CHECK_WORDS);
    let disallowed: u32 = row[..n].iter().map(|&w| (!w).count_ones()).sum();
    disallowed <= 16
}

#[derive(Default)]
struct PhaseGrammarStats {
    emissions: u64,
    gap_eq_1: u64,
    gap_eq_2: u64,
    gap_ge_3: u64,
    gap_sum: u64,
    mask_rtt_us: Vec<u32>,
    late_wait_us: Vec<u32>,
    interval_us: Vec<u32>,
    gpu_ms_sum: f64,
    gpu_steps: u64,
}

impl PhaseGrammarStats {
    fn record_emission(&mut self, gap: u64, interval_us: Option<u32>, gpu_ms: f32) {
        self.emissions += 1;
        self.gap_sum += gap;
        match gap {
            0 | 1 => self.gap_eq_1 += 1,
            2 => self.gap_eq_2 += 1,
            _ => self.gap_ge_3 += 1,
        }
        if let Some(iv) = interval_us {
            self.interval_us.push(iv);
        }
        self.gpu_ms_sum += f64::from(gpu_ms);
        self.gpu_steps += 1;
    }
    fn pct(samples: &[u32], p: f64) -> u32 {
        if samples.is_empty() {
            return 0;
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }
    fn mean(samples: &[u32]) -> f64 {
        if samples.is_empty() {
            0.0
        } else {
            samples.iter().map(|&v| f64::from(v)).sum::<f64>() / samples.len() as f64
        }
    }
    fn report(&self, rank: u8, overlap: bool, phase: &str) {
        if self.emissions == 0 && self.mask_rtt_us.is_empty() {
            return;
        }
        let gap_mean = if self.emissions > 0 { self.gap_sum as f64 / self.emissions as f64 } else { 0.0 };
        let gpu_mean = if self.gpu_steps > 0 { self.gpu_ms_sum / self.gpu_steps as f64 } else { 0.0 };
        eprintln!(
            "GLM53F_GRAMMAR_STATS rank={rank} overlap={} phase={phase} emissions={} gap_mean={gap_mean:.4} \
             gap1={} gap2={} gap3p={} rtt_n={} rtt_mean_us={:.1} rtt_p50_us={} rtt_p90_us={} rtt_p99_us={} \
             late_n={} late_mean_us={:.1} late_p50_us={} late_p90_us={} late_p99_us={} \
             interval_p50_us={} interval_p90_us={} gpu_mean_ms={gpu_mean:.2}",
            u8::from(overlap),
            self.emissions,
            self.gap_eq_1,
            self.gap_eq_2,
            self.gap_ge_3,
            self.mask_rtt_us.len(),
            Self::mean(&self.mask_rtt_us),
            Self::pct(&self.mask_rtt_us, 0.50),
            Self::pct(&self.mask_rtt_us, 0.90),
            Self::pct(&self.mask_rtt_us, 0.99),
            self.late_wait_us.len(),
            Self::mean(&self.late_wait_us),
            Self::pct(&self.late_wait_us, 0.50),
            Self::pct(&self.late_wait_us, 0.90),
            Self::pct(&self.late_wait_us, 0.99),
            Self::pct(&self.interval_us, 0.50),
            Self::pct(&self.interval_us, 0.90),
        );
    }
}

#[derive(Default)]
struct GrammarStats {
    thinking: PhaseGrammarStats,
    constrained: PhaseGrammarStats,
    since_report: u64,
}

impl GrammarStats {
    fn bucket(&mut self, in_constrained: bool) -> &mut PhaseGrammarStats {
        if in_constrained { &mut self.constrained } else { &mut self.thinking }
    }
    fn report(&self, rank: u8, overlap: bool) {
        self.thinking.report(rank, overlap, "thinking");
        self.constrained.report(rank, overlap, "constrained");
    }
}

/// One step's sampling of the output request `key` (`None`: greedy).
/// When `overlap` is true and a constrained request is still awaiting its mask from the
/// previous step, leaves `grammar` empty and appends it to `pending_masks` so the mask is
/// filled once the GPU forward pass is enqueued and before device sampling starts.
#[allow(clippy::too_many_arguments)]
fn step_sampling(
    scheduler: &RankScheduler,
    state: &mut HashMap<u64, ExtrasState>,
    neutral: &Arc<SamplingExtras>,
    key: u64,
    request_id: u32,
    slot: u32,
    skip_grammar: bool,
    overlap: bool,
    pending_masks: &mut Vec<PendingMask>,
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
                Some(g) => match g.masks.take() {
                    Some(rows) => rows,
                    None if overlap => {
                        let epoch = g
                            .awaiting
                            .ok_or_else(|| error("a constrained request was planned without its masks"))?;
                        pending_masks.push(PendingMask { key, request_id, epoch });
                        Vec::new()
                    }
                    None => return Err(error("a constrained request was planned without its masks")),
                },
                None => Vec::new(),
            };
            let grammar = if skip_grammar { Vec::new() } else { grammar };
            (e.extras.clone(), reset, committed, grammar)
        }
        None => (neutral.clone(), false, Vec::new(), Vec::new()),
    };
    Ok(Some(StepSampling { sampling, extras: Some(StepExtras { extras, slot, reset, committed, masked, masked_rows, grammar }) }))
}

/// Take a mask frame between steps: store its rows for the request's next step. Returns the
/// request's grammar state, or `None` when the request retired meanwhile (the frame is dropped).
fn accept_mask<'a>(
    extras_state: &'a mut HashMap<u64, ExtrasState>,
    scheduler: &mut RankScheduler,
    key: u64,
    epoch: u64,
    rows: Vec<Arc<[u32]>>,
) -> Result<Option<&'a mut GrammarState>> {
    let Some(g) = extras_state.get_mut(&key).and_then(|e| e.grammar.as_mut()) else { return Ok(None) };
    if g.awaiting != Some(epoch) || g.masks.is_some() {
        return Err(error("a mask frame for a step its request does not wait on"));
    }
    g.masks = Some(rows);
    g.awaiting = None;
    scheduler.set_held(key, false);
    Ok(Some(g))
}

/// Receive inbound frames while the GPU trunk runs until every pending grammar mask of this
/// step has arrived, been cancelled, or shutdown (`Inbound::Stop`) interrupted the wait.
/// Non-matching frames are preserved in FIFO order in `deferred` for the top of the next step.
/// A cancelled request keeps `awaiting`: the front end may have computed its mask before it saw
/// the cancellation, and that frame then arrives after the cancel, before the request retires.
#[allow(clippy::too_many_arguments)]
fn wait_late_masks<F>(
    mut recv: F,
    pending: &mut Vec<PendingMask>,
    extras_state: &mut HashMap<u64, ExtrasState>,
    step_sampling: &mut [(u32, StepSampling)],
    deferred: &mut VecDeque<Inbound>,
    late_cancelled: &mut Vec<u64>,
    skip_grammar: bool,
    mut on_mask: impl FnMut(u64, Option<&mut GrammarState>, &[Arc<[u32]>]),
) -> Result<()>
where
    F: FnMut() -> Result<Inbound>,
{
    while !pending.is_empty() {
        match recv()? {
            Inbound::Mask { key, epoch, rows } => {
                if let Some(pos) = pending.iter().position(|p| p.key == key) {
                    let p = pending.swap_remove(pos);
                    if p.epoch != epoch {
                        return Err(error("a mask frame for a step its request does not wait on"));
                    }
                    let g = extras_state.get_mut(&key).and_then(|e| e.grammar.as_mut());
                    if let Some(g) = g {
                        g.awaiting = None;
                        on_mask(key, Some(g), &rows);
                    } else {
                        on_mask(key, None, &rows);
                    }
                    if !skip_grammar {
                        let (_, s) = step_sampling
                            .iter_mut()
                            .find(|(id, _)| *id == p.request_id)
                            .ok_or_else(|| error("pending grammar mask for unplanned request"))?;
                        let x = s
                            .extras
                            .as_mut()
                            .ok_or_else(|| error("pending grammar mask without step extras"))?;
                        x.grammar = rows;
                    }
                } else {
                    deferred.push_back(Inbound::Mask { key, epoch, rows });
                }
            }
            Inbound::Cancel { key } => {
                if let Some(pos) = pending.iter().position(|p| p.key == key) {
                    let _ = pending.swap_remove(pos);
                    late_cancelled.push(key);
                } else {
                    deferred.push_back(Inbound::Cancel { key });
                }
            }
            Inbound::Stop => {
                deferred.push_back(Inbound::Stop);
                late_cancelled.extend(pending.drain(..).map(|p| p.key));
            }
            other => {
                deferred.push_back(other);
            }
        }
    }
    Ok(())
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
        .name("glm53f-service-reader".into())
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

/// Host-tier split between pinned DSA/MLA KV pages and KDA recurrent snapshots on one rank.
/// Every byte used by `KdaTierCache`, in-flight D2H buffers, and pinned KDA staging is carved
/// out of `host_cache_bytes` so total host cache RAM strictly respects `--kv-host-cache-size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostTierBudget {
    /// Bytes reserved for the pinned KV page pool (`CudaCopier`).
    kv_bytes: u64,
    /// Maximum resident host KDA snapshots in `KdaTierCache` on this rank.
    kda_cap: usize,
    /// Total bytes reserved for KDA snapshots + async D2H/H2D staging + in-flight copy buffers.
    kda_reserved_bytes: u64,
}

/// Pinned + in-flight overhead slots per rank for KDA host mirroring:
/// 2 pinned D2H ring stages + 1 pinned H2D upload stage + 2 in-flight host copy buffers.
const KDA_HOST_OVERHEAD_SLOTS: u64 = 5;

fn kda_host_cap_env() -> Option<usize> {
    std::env::var("GLM53F_KDA_HOST_CAP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
}

/// Partition `host_cache_bytes` (one rank's share of `--kv-host-cache-size`) into KV pinned pages
/// and KDA host snapshots so `kv_bytes + kda_reserved_bytes <= host_cache_bytes`.
fn plan_host_tier_budget(
    host_cache_bytes: u64,
    page_bytes: u64,
    kda_cap_override: Option<usize>,
    snapshot_percent: u32,
) -> HostTierBudget {
    let slot_bytes = crate::kda_state::TOTAL_BYTES_PER_SLOT as u64;
    let overhead_bytes = KDA_HOST_OVERHEAD_SLOTS * slot_bytes;
    let min_kv_bytes = page_bytes.max(1);
    if host_cache_bytes < min_kv_bytes {
        return HostTierBudget { kv_bytes: 0, kda_cap: 0, kda_reserved_bytes: 0 };
    }
    let max_kda_budget = host_cache_bytes.saturating_sub(min_kv_bytes).min(host_cache_bytes / 2);
    let max_fitting_slots = max_kda_budget.saturating_sub(overhead_bytes) / slot_bytes;
    let kda_cap_u64 = match kda_cap_override {
        Some(n) => (n as u64).min(max_fitting_slots),
        None => {
            // Reserve `snapshot_percent` of large host tiers (> 16 GiB/rank) for KDA snapshots and
            // 50% on smaller tiers so host-tier equivalence suites retain sufficient snapshots while
            // never exceeding `--kv-host-cache-size`.
            const SMALL_TIER_CUTOFF: u64 = 16 << 30;
            let target_bytes = if host_cache_bytes <= SMALL_TIER_CUTOFF {
                host_cache_bytes / 2
            } else {
                (host_cache_bytes / 100 * u64::from(snapshot_percent)).max(SMALL_TIER_CUTOFF / 2)
            };
            target_bytes
                .min(max_kda_budget)
                .saturating_sub(overhead_bytes)
                / slot_bytes
        }
    }
    .min(512);
    let kda_reserved_bytes = if kda_cap_u64 > 0 {
        (kda_cap_u64 + KDA_HOST_OVERHEAD_SLOTS) * slot_bytes
    } else {
        0
    };
    let kv_raw = host_cache_bytes.saturating_sub(kda_reserved_bytes);
    let kv_bytes = if page_bytes > 0 { (kv_raw / page_bytes) * page_bytes } else { kv_raw };
    HostTierBudget {
        kv_bytes,
        kda_cap: kda_cap_u64 as usize,
        kda_reserved_bytes,
    }
}

/// Disk tier budget split between KV page files (`FileBackend`) and KDA snapshot files
/// (`<disk_dir>/kda/*.kda`) so combined disk usage never exceeds `--kv-disk-cache-size`.
/// Three quarters go to the snapshots: one takes the room of about 20,000 tokens of KV, so with a
/// smaller share snapshots run out first and the KV of their prompts is of no use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiskTierBudget {
    kv_bytes: u64,
    kda_bytes: u64,
}

fn plan_disk_tier_budget(disk_cache_bytes: u64, slot_bytes: u64) -> DiskTierBudget {
    if disk_cache_bytes == 0 || slot_bytes == 0 {
        return DiskTierBudget { kv_bytes: disk_cache_bytes, kda_bytes: 0 };
    }
    if disk_cache_bytes < 2 * slot_bytes {
        return DiskTierBudget { kv_bytes: disk_cache_bytes, kda_bytes: 0 };
    }
    let kda_slots = disk_cache_bytes / 4 * 3 / slot_bytes;
    let kda_bytes = kda_slots * slot_bytes;
    let kv_bytes = disk_cache_bytes.saturating_sub(kda_bytes);
    DiskTierBudget { kv_bytes, kda_bytes }
}

/// Rank-level host tier pinned at startup, carrying the KV tier and its carved-out KDA caps.
pub(super) struct StartupHostTier {
    pub(super) kv: super::cache::HostTier,
    pub(super) kda_host_cap: usize,
    pub(super) kda_disk_max_bytes: u64,
}

/// Run the service loop until every rank stopped with no admitted request left. On any
/// error the group is declared failed and the process exits without teardown (dropping
/// the runtime would wait in DeepEP's cross-rank barrier; the error-path gate observed this).
pub(super) fn serve(
    config: &Configuration,
    service: &ServiceConfig,
    mut requests: Requests,
    mut runtime: Runtime,
    tier: Option<StartupHostTier>,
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

/// Content-addressed host (L2) and optional disk (L3) mirror for 34-layer KDA prefix snapshots.
///
/// Each 128-token prefix boundary carries a 147.6 MiB recurrent state (`conv_state` + `ssm_state`).
/// Mirroring terminal prompt/sequence boundary snapshots to host RAM (and optionally disk) lets
/// L2/L3 KV promotions restore both MLA+kpool KV pages and the exact KDA recurrent state with
/// bitwise-exact (`0.000e+00`) equivalence, even after L1 GPU eviction or server restart.
/// Dropped snapshots a rank remembers, for the count of what they cost only.
const DROPPED_SNAPSHOTS: usize = 4096;

struct KdaTierCache {
    rank: u8,
    host_cap: usize,
    host: HashMap<String, (usize, Arc<Vec<u8>>)>,
    pending: HashMap<String, usize>,
    pending_lengths: HashMap<usize, usize>,
    lengths: HashMap<usize, usize>,
    /// Host snapshots in the order they are dropped, but for those in `anchors`.
    lru: std::collections::VecDeque<String>,
    /// Interior anchors of long prompts, oldest first. They go before any snapshot of `lru`: a
    /// conversation's next turn continues from its last prompt's or reply's end, and an anchor
    /// serves only a prompt that branches off there. One that was used moves to `lru`.
    anchors: std::collections::VecDeque<String>,
    /// Snapshots the host tier dropped lately, by hash with their prefix length: an admission that
    /// finds one here would have hit (`KdaCacheStats::host_missing_tokens`).
    dropped: HashMap<String, usize>,
    dropped_order: std::collections::VecDeque<String>,
    dropped_lengths: HashMap<usize, usize>,
    /// The pending copies that are anchors.
    pending_anchors: std::collections::HashSet<String>,
    disk_policy: Option<crate::forward_device::capacity::KdaDiskPolicy>,
    /// Distinct prefix token lengths (`k * 128`) observed on Disk L3 (`{len}_{hash}.kda`).
    /// Populated by scanning `disk_dir` on startup and updated on every write so admission
    /// checks Disk L3 for any saved prompt/junction boundary without blind KV prefetches.
    disk_lengths: std::collections::HashSet<usize>,
}

fn kda_disk_path(dir: &std::path::Path, prefix_len: usize, hash: &str) -> std::path::PathBuf {
    dir.join(format!("{prefix_len}_{hash}.kda"))
}

fn scan_kda_disk_lengths(dir: &std::path::Path) -> std::collections::HashSet<usize> {
    let mut lengths = std::collections::HashSet::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return lengths;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else {
            continue;
        };
        let Some(stem) = s.strip_suffix(".kda") else {
            continue;
        };
        if let Some((len_str, _hash)) = stem.split_once('_') {
            if let Ok(len) = len_str.parse::<usize>() {
                if len > 0 && len % 128 == 0 {
                    lengths.insert(len);
                }
            }
        }
    }
    lengths
}

/// Lightweight per-rank Marconi-style shared-prefix junction tracker (bounded to `cap` recent
/// prompts, < 1 MiB RAM). Tracks rolling 64-bit FNV-1a hashes of 128-token prefix blocks so
/// when a second request shares a prefix of arbitrary length `J * 128` tokens with a prior
/// request and diverges before its own prompt tail, block `J` is marked as a proven
/// shared-prefix junction and snapshotted/mirrored to GPU L1 / Host L2 / Disk L3.
struct PrefixJunctionTracker {
    cap: usize,
    max_blocks_per_prompt: usize,
    seen_counts: HashMap<u64, u32>,
    ring: std::collections::VecDeque<Vec<u64>>,
}

impl PrefixJunctionTracker {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            max_blocks_per_prompt: 2048, // up to 262,144 tokens
            seen_counts: HashMap::new(),
            ring: std::collections::VecDeque::with_capacity(cap),
        }
    }

    fn rolling_block_hashes(&self, salt: Option<&str>, prompt: &[u32], blocks: usize) -> Vec<u64> {
        let n = blocks.min(self.max_blocks_per_prompt).min(prompt.len() / 128);
        let mut out = Vec::with_capacity(n);
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        if let Some(s) = salt {
            mix(&mut h, s.as_bytes());
        }
        mix(&mut h, &[0u8]);
        for b in 0..n {
            for &tok in &prompt[b * 128..(b + 1) * 128] {
                mix(&mut h, &tok.to_le_bytes());
            }
            out.push(h);
        }
        out
    }

    /// Observe `prompt`'s prefix blocks (`1..=prompt_match_blocks`) and return the longest
    /// strictly-interior shared prefix block count `J` (`1 <= J < prompt_match_blocks`) where
    /// `prompt` diverges from an earlier observed prompt, or `None` if no interior divergence.
    fn observe_and_find_junction(
        &mut self,
        salt: Option<&str>,
        prompt: &[u32],
        prompt_match_blocks: usize,
    ) -> Option<usize> {
        if self.cap == 0 || prompt_match_blocks < 2 {
            return None;
        }
        let hashes = self.rolling_block_hashes(salt, prompt, prompt_match_blocks);
        if hashes.len() < 2 {
            return None;
        }
        let mut shared = 0usize;
        for (idx, h) in hashes.iter().enumerate() {
            if self.seen_counts.contains_key(h) {
                shared = idx + 1;
            } else {
                break;
            }
        }
        let junction = (shared >= 1 && shared < prompt_match_blocks).then_some(shared);
        for &h in &hashes {
            *self.seen_counts.entry(h).or_insert(0) += 1;
        }
        self.ring.push_back(hashes);
        while self.ring.len() > self.cap {
            if let Some(old) = self.ring.pop_front() {
                for h in old {
                    if let Some(cnt) = self.seen_counts.get_mut(&h) {
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            self.seen_counts.remove(&h);
                        }
                    }
                }
            }
        }
        junction
    }
}

/// Prompt boundary token positions (`primary_pos`, optional straddle `prev_pos`; 0 = none)
/// matching `select_kda_mirror_boundaries`, so prefill snapshots and pins the exact prompt
/// boundary blocks even across multi-chunk prefill splits.
fn prompt_boundary_positions(prompt_len: usize, shift: usize) -> (u32, u32) {
    let prompt_blocks = prompt_len.saturating_sub(1 + shift) / 128;
    if prompt_blocks == 0 {
        return (0, 0);
    }
    let primary = (prompt_blocks * 128) as u32;
    let prev = if prompt_blocks >= 2 && prompt_len.saturating_sub(prompt_blocks * 128) <= 16 {
        ((prompt_blocks - 1) * 128) as u32
    } else {
        0
    };
    (primary, prev)
}

/// Host time between two forwards, by what it went to: "gap_ms" of the next step event, with the
/// parts above 0.05 ms. Every rank waits for the slowest one, so a part on one rank stalls all.
#[derive(Clone, Copy, Debug, Default)]
struct GapParts([Duration; GAP_PARTS.len()]);

const GAP_PARTS: [&str; 7] = ["hash", "copy_start", "copy_wait", "cache_finish", "free", "kv_load", "snapshot_load"];
const HASH: usize = 0;
const COPY_START: usize = 1;
const COPY_WAIT: usize = 2;
const CACHE_FINISH: usize = 3;
const FREE: usize = 4;
const KV_LOAD: usize = 5;
const SNAPSHOT_LOAD: usize = 6;

impl GapParts {
    fn time<T>(&mut self, part: usize, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let out = f();
        self.0[part] += start.elapsed();
        out
    }

    /// The parts since the last call, `None` when none took long.
    fn take(&mut self) -> Option<Value> {
        let parts = std::mem::take(self);
        let shown: serde_json::Map<String, Value> = GAP_PARTS
            .iter()
            .zip(parts.0)
            .filter(|(_, d)| *d > Duration::from_micros(50))
            .map(|(name, d)| (name.to_string(), json!((d.as_secs_f64() * 1e5).round() / 100.0)))
            .collect();
        (!shown.is_empty()).then_some(Value::Object(shown))
    }
}

/// Per-rank KDA prefix-cache observability counters logged periodically and on shutdown so
/// cache misses caused by missing snapshots or pre-retirement GPU evictions are directly visible.
#[derive(Default, Debug, Clone, Copy)]
struct KdaCacheStats {
    admitted: u64,
    device_hits: u64,
    tier_hits: u64,
    snapshot_miss_fallbacks: u64,
    snapshot_truncations: u64,
    retirements: u64,
    evicted_before_retire: u64,
    /// Snapshots queued for a host copy, and those the full queue did not take.
    retire_mirrored: u64,
    retire_skipped_busy: u64,
    /// Prompt tokens whose pages were on the GPU but that were computed again, because no
    /// snapshot covers them.
    missing_tokens: u64,
    /// Prompt tokens computed again because the host tier had dropped the snapshot that covers
    /// them. Without a snapshot its KV pages are not looked at, so nothing else shows this.
    host_missing_tokens: u64,
}

impl KdaCacheStats {
    /// An admission that found `matched` pages on the GPU and uses `used` pages in all; a snapshot
    /// of its first `dropped` pages had been on the host (0: none).
    fn count_missing(&mut self, matched: usize, used: usize, dropped: usize) {
        self.missing_tokens += (matched.saturating_sub(used) * 128) as u64;
        self.host_missing_tokens += (dropped.saturating_sub(used.max(matched)) * 128) as u64;
    }

    /// The counters of the `tiers` event: snapshots gone before their request retired, copies
    /// the full queue did not take, prompt tokens computed again for want of a snapshot on the GPU
    /// and on the host.
    fn lost(&self) -> (u64, u64, u64, u64) {
        (self.evicted_before_retire, self.retire_skipped_busy, self.missing_tokens, self.host_missing_tokens)
    }

    fn report(&self, rank: u8, tag: &str) {
        eprintln!(
            "KDA_CACHE_STATS rank={} tag={} admitted={} device_hits={} tier_hits={} snapshot_miss_fallbacks={} snapshot_truncations={} retirements={} evicted_before_retire={} retire_mirrored={} retire_skipped_busy={} missing_tokens={} host_missing_tokens={}",
            rank,
            tag,
            self.admitted,
            self.device_hits,
            self.tier_hits,
            self.snapshot_miss_fallbacks,
            self.snapshot_truncations,
            self.retirements,
            self.evicted_before_retire,
            self.retire_mirrored,
            self.retire_skipped_busy,
            self.missing_tokens,
            self.host_missing_tokens,
        );
    }
}

/// Select KDA 128-token boundary block counts to mirror to Host L2 / Disk L3 when a request
/// retires, ordered from lowest to highest LRU retention priority so the primary reuse
/// boundary (`prompt_match_blocks`) lands at MRU.
///
/// Mirrors the sparse reachable-boundary strategy in vLLM 0.35.0
/// (`vllm/v1/core/kv_cache_manager.py:936-996`,
/// `vllm/v1/core/single_type_kv_cache_manager.py:2067-2121`):
/// 1. Coarse interior anchors (`4,096` tokens + every `16,384` tokens, deduplicated across
///    requests sharing the prefix) for cold shared-prefix reuse after a flush/restart.
/// 2. Terminal sequence boundary (`total_blocks`) for exact multi-turn continuation.
/// 3. Preceding prompt boundary (`prompt_match_blocks - 1`) when `prompt_len` ends within
///    16 tokens after `prompt_match_blocks * 128` (covers multi-turn thinking-stripped prompts
///    where `<|assistant|><think>` straddles the boundary).
/// 4. Observed Marconi shared-prefix junction (`junction_blocks`) for exact arbitrary-length
///    shared prefixes without polluting the cache with unshared interior blocks.
/// 5. Prompt boundary (`prompt_match_blocks`, hottest MRU) for exact prompt resend and
///    multi-turn thinking-stripped history hits.
fn select_kda_mirror_boundaries(
    prompt_len: usize,
    total_len: usize,
    shift: usize,
    junction_blocks: Option<usize>,
) -> Vec<usize> {
    let prompt_blocks = prompt_len.saturating_sub(1 + shift) / 128;
    let total_blocks = total_len.saturating_sub(1 + shift) / 128;
    let mut out: Vec<usize> = Vec::new();
    let mut push_unique = |nb: usize| {
        if nb > 0 && !out.contains(&nb) {
            out.push(nb);
        }
    };
    // 1. Coarse interior anchors strictly before prompt_blocks: first 4K block (nb=32) plus
    //    every 16K stride (nb % 128 == 0).
    if prompt_blocks > 32 {
        push_unique(32);
    }
    let mut stride = 128usize;
    while stride < prompt_blocks {
        push_unique(stride);
        stride += 128;
    }
    // 2. Terminal boundary (exact prompt+reply continuation).
    if total_blocks > 0 && total_blocks != prompt_blocks {
        push_unique(total_blocks);
    }
    // 3. Preceding prompt block when prompt ends within 16 tokens past `prompt_blocks * 128`
    //    (covers thinking-stripped multi-turn boundaries straddling a 128-token page).
    if prompt_blocks >= 2 && prompt_len.saturating_sub(prompt_blocks * 128) <= 16 {
        push_unique(prompt_blocks - 1);
    }
    // 4. Proven shared-prefix junction (Marconi APC).
    if let Some(j) = junction_blocks {
        if j > 0 && j < prompt_blocks {
            push_unique(j);
        }
    }
    // 5. Primary prompt boundary (MRU).
    if prompt_blocks > 0 {
        push_unique(prompt_blocks);
    }
    out
}

/// Compute `prefix_kda_hash(salt, &tokens[..k * 128])` for every valid block count `k` in
/// `block_counts` in a SINGLE O(max_k * 128) forward streaming SHA-256 pass, producing
/// bitwise-identical digests to `prefix_kda_hash` without re-hashing shared prefixes.
fn compute_prefix_kda_hashes(
    salt: Option<&str>,
    tokens: &[u32],
    block_counts: &[usize],
) -> HashMap<usize, String> {
    let mut sorted: Vec<usize> = block_counts
        .iter()
        .copied()
        .filter(|&k| k > 0 && k.saturating_mul(128) <= tokens.len())
        .collect();
    if sorted.is_empty() {
        return HashMap::new();
    }
    sorted.sort_unstable();
    sorted.dedup();
    let mut hasher = crate::mtp_head::Sha256Hasher::new();
    hasher.update(b"glm53f-kda-v1\0");
    if let Some(s) = salt {
        hasher.update(s.as_bytes());
    }
    hasher.update(&[0u8]);
    let mut out = HashMap::with_capacity(sorted.len());
    let mut fed_blocks = 0usize;
    let mut block_bytes = [0u8; 128 * 4];
    for target_k in sorted {
        while fed_blocks < target_k {
            let start = fed_blocks * 128;
            for (i, &t) in tokens[start..start + 128].iter().enumerate() {
                block_bytes[i * 4..(i + 1) * 4].copy_from_slice(&t.to_le_bytes());
            }
            hasher.update(&block_bytes);
            fed_blocks += 1;
        }
        out.insert(target_k, hasher.finalize_hex());
    }
    out
}

#[cfg(test)]
fn prefix_kda_hash(salt: Option<&str>, tokens: &[u32]) -> String {
    let mut raw = Vec::with_capacity(16 + salt.map_or(0, str::len) + tokens.len() * 4);
    raw.extend_from_slice(b"glm53f-kda-v1\0");
    if let Some(s) = salt {
        raw.extend_from_slice(s.as_bytes());
    }
    raw.push(0);
    for &t in tokens {
        raw.extend_from_slice(&t.to_le_bytes());
    }
    crate::mtp_head::sha256_hex(&raw)
}

impl KdaTierCache {
    fn new(
        host_cap: usize,
        disk_policy: Option<crate::forward_device::capacity::KdaDiskPolicy>,
        rank: u8,
    ) -> Self {
        // Shared across all DP ranks (just like inferground-cache's FileBackend) because all
        // ranks hold identical weights and bitwise-deterministic KDA states.
        let disk_policy = disk_policy.and_then(|p| {
            if p.max_bytes < crate::kda_state::TOTAL_BYTES_PER_SLOT as u64 {
                return None;
            }
            std::fs::create_dir_all(&p.dir).ok()?;
            crate::forward_device::capacity::enforce_kda_disk_cap(&p);
            Some(p)
        });
        let disk_lengths = disk_policy.as_ref().map(|p| scan_kda_disk_lengths(&p.dir)).unwrap_or_default();
        Self {
            rank,
            host_cap,
            host: HashMap::new(),
            pending: HashMap::new(),
            pending_lengths: HashMap::new(),
            lengths: HashMap::new(),
            lru: std::collections::VecDeque::new(),
            anchors: std::collections::VecDeque::new(),
            dropped: HashMap::new(),
            dropped_order: std::collections::VecDeque::new(),
            dropped_lengths: HashMap::new(),
            pending_anchors: std::collections::HashSet::new(),
            disk_policy,
            disk_lengths,
        }
    }

    fn has_host_or_pending(&self, hash: &str) -> bool {
        self.host.contains_key(hash) || self.pending.contains_key(hash)
    }

    fn has_pending_len(&self, prefix_len: usize) -> bool {
        self.pending_lengths.get(&prefix_len).is_some_and(|&c| c > 0)
    }

    fn mark_pending(&mut self, prefix_len: usize, hash: String, anchor: bool) {
        if anchor {
            self.pending_anchors.insert(hash.clone());
        }
        if self.pending.insert(hash, prefix_len).is_none() {
            *self.pending_lengths.entry(prefix_len).or_insert(0) += 1;
        }
        if self.disk_policy.is_some() {
            self.disk_lengths.insert(prefix_len);
        }
    }

    fn unmark_pending(&mut self, hash: &str) {
        self.pending_anchors.remove(hash);
        if let Some(len) = self.pending.remove(hash) {
            if let Some(cnt) = self.pending_lengths.get_mut(&len) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.pending_lengths.remove(&len);
                }
            }
        }
    }

    fn has_host_len(&self, prefix_len: usize) -> bool {
        self.lengths.get(&prefix_len).is_some_and(|&c| c > 0)
    }

    fn has_disk(&self) -> bool {
        self.disk_policy.is_some()
    }

    fn has_disk_len(&self, prefix_len: usize) -> bool {
        self.disk_lengths.contains(&prefix_len)
    }

    fn maybe_has_len(&self, prefix_len: usize) -> bool {
        self.has_host_len(prefix_len)
            || self.has_pending_len(prefix_len)
            || self.has_disk_len(prefix_len)
    }

    fn has_disk_entry(&self, prefix_len: usize, hash: &str) -> bool {
        let Some(policy) = &self.disk_policy else {
            return false;
        };
        kda_disk_path(&policy.dir, prefix_len, hash).exists() || policy.dir.join(format!("{hash}.kda")).exists()
    }

    fn has_host_or_disk(&self, prefix_len: usize, hash: &str) -> bool {
        self.host.contains_key(hash) || self.has_disk_entry(prefix_len, hash)
    }

    fn disk_policy_cloned(&self) -> Option<crate::forward_device::capacity::KdaDiskPolicy> {
        self.disk_policy.clone()
    }

    fn insert_arc(
        &mut self,
        prefix_len: usize,
        hash: String,
        bytes: Arc<Vec<u8>>,
        write_disk: bool,
        mut on_evict: impl FnMut(Vec<u8>),
    ) {
        let anchor = self.pending_anchors.contains(&hash);
        self.unmark_pending(&hash);
        if let Some(policy) = &self.disk_policy {
            if write_disk {
                if crate::forward_device::capacity::write_kda_disk_bounded(policy, prefix_len, &hash, self.rank, &bytes) {
                    self.disk_lengths.insert(prefix_len);
                }
            } else {
                self.disk_lengths.insert(prefix_len);
            }
        }
        if self.host_cap == 0 {
            if let Ok(vec) = Arc::try_unwrap(bytes) {
                on_evict(vec);
            }
            return;
        }
        if self.host.contains_key(&hash) {
            self.used(&hash);
            if let Ok(vec) = Arc::try_unwrap(bytes) {
                on_evict(vec);
            }
            return;
        }
        // A new anchor takes the place of an older one only.
        if anchor && self.host.len() >= self.host_cap && self.anchors.is_empty() {
            self.note_dropped(prefix_len, hash);
            if let Ok(vec) = Arc::try_unwrap(bytes) {
                on_evict(vec);
            }
            return;
        }
        while self.host.len() >= self.host_cap {
            let Some(old) = self.anchors.pop_front().or_else(|| self.lru.pop_front()) else {
                break;
            };
            if let Some((old_len, old_bytes)) = self.host.remove(&old) {
                if let Some(cnt) = self.lengths.get_mut(&old_len) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        self.lengths.remove(&old_len);
                    }
                }
                self.note_dropped(old_len, old);
                if let Ok(vec) = Arc::try_unwrap(old_bytes) {
                    on_evict(vec);
                }
            }
        }
        *self.lengths.entry(prefix_len).or_insert(0) += 1;
        self.forget_dropped(&hash);
        let order = if anchor { &mut self.anchors } else { &mut self.lru };
        order.push_back(hash.clone());
        self.host.insert(hash, (prefix_len, bytes));
    }

    fn note_dropped(&mut self, prefix_len: usize, hash: String) {
        if self.dropped.insert(hash.clone(), prefix_len).is_none() {
            *self.dropped_lengths.entry(prefix_len).or_insert(0) += 1;
        }
        self.dropped_order.push_back(hash);
        while self.dropped_order.len() > DROPPED_SNAPSHOTS {
            let oldest = self.dropped_order.pop_front().expect("a non-empty queue");
            self.forget_dropped(&oldest);
        }
    }

    fn forget_dropped(&mut self, hash: &str) {
        let Some(len) = self.dropped.remove(hash) else { return };
        if let Some(count) = self.dropped_lengths.get_mut(&len) {
            *count -= 1;
            if *count == 0 {
                self.dropped_lengths.remove(&len);
            }
        }
    }

    /// Whether the host tier held this snapshot and dropped it lately.
    fn was_dropped(&self, hash: &str) -> bool {
        self.dropped.contains_key(hash)
    }

    /// A host snapshot was asked for: it goes last, an anchor too.
    fn used(&mut self, hash: &str) {
        self.anchors.retain(|k| k != hash);
        self.lru.retain(|k| k != hash);
        self.lru.push_back(hash.to_owned());
    }

    fn ingest_completed(
        &mut self,
        completed: &mut Vec<crate::forward_device::capacity::CompletedKdaDownload>,
        mut on_evict: impl FnMut(Vec<u8>),
    ) {
        for done in completed.drain(..) {
            match done.bytes {
                // The async downloader worker already persisted to `disk_dir` off the main thread.
                Some(bytes) => self.insert_arc(done.prefix_len, done.hash, bytes, false, &mut on_evict),
                None => self.unmark_pending(&done.hash),
            }
        }
    }

    fn load(
        &mut self,
        prefix_len: usize,
        hash: &str,
        on_evict: impl FnMut(Vec<u8>),
    ) -> Option<Arc<Vec<u8>>> {
        if let Some((_, bytes)) = self.host.get(hash) {
            let out = Arc::clone(bytes);
            self.used(hash);
            return Some(out);
        }
        let policy = self.disk_policy.as_ref()?;
        let primary = kda_disk_path(&policy.dir, prefix_len, hash);
        let legacy = policy.dir.join(format!("{hash}.kda"));
        let (hit_path, bytes) = match std::fs::read(&primary) {
            Ok(b) => (primary, b),
            Err(_) => match std::fs::read(&legacy) {
                Ok(b) => (legacy, b),
                // File was evicted by LRU or removed by another rank: treat cleanly as a miss.
                Err(_) => return None,
            },
        };
        if bytes.len() != crate::kda_state::TOTAL_BYTES_PER_SLOT {
            return None;
        }
        crate::forward_device::capacity::touch_kda_file(&hit_path);
        self.disk_lengths.insert(prefix_len);
        let shared = Arc::new(bytes);
        self.insert_arc(prefix_len, hash.to_owned(), Arc::clone(&shared), false, on_evict);
        Some(shared)
    }

    fn clear_host(&mut self) {
        self.host.clear();
        self.pending.clear();
        self.pending_lengths.clear();
        self.lengths.clear();
        self.lru.clear();
        self.anchors.clear();
        self.pending_anchors.clear();
        self.dropped.clear();
        self.dropped_order.clear();
        self.dropped_lengths.clear();
    }
}

/// The `refused` event: a submission this rank did not take; its key is free again.
fn refused_event(key: u64, reason: &str) -> Value {
    json!({"event":"refused","keys":[key],"reason":reason})
}

/// The `tiers` event: the tiers this rank runs with and their counters (`k`: what the KDA
/// snapshots cost in hits, [`KdaCacheStats::lost`]).
fn tiers_event(c: &super::cache::TierCounters, k: (u64, u64, u64, u64), host: bool, disk: bool) -> Value {
    json!({"event":"tiers", "host": host, "disk": disk,
        "host_hit_tokens": c.host_hit_tokens, "host_backup_tokens": c.host_backup_tokens,
        "disk_prefetched_tokens": c.disk_prefetched_tokens,
        "disk_prefetch_unfulfilled_tokens": c.disk_prefetch_unfulfilled_tokens,
        "disk_backup_pages": c.disk_backup_pages, "host_load_slot_full": c.host_load_slot_full,
        "snapshots_evicted_active": k.0, "snapshot_copies_skipped": k.1, "snapshot_missing_tokens": k.2,
        "host_snapshot_missing_tokens": k.3})
}

/// How long the ranks wait for each other after their startup work (`run`).
const STARTUP_SYNC_TIMEOUT: Duration = Duration::from_secs(20 * 60);

/// The rank's host tier, pinned during start-up before the rank reports ready: `None`
/// without the prefix cache or with the tier off (see `host_tier`).
pub(super) fn startup_host_tier(
    service: &ServiceConfig,
    runtime: &Runtime,
    rank: u8,
) -> Result<Option<StartupHostTier>> {
    if !service.prefix_cache {
        return Ok(None);
    }
    host_tier(service, runtime, rank)
}

/// How long a `/flush_cache` waits on a rank for the cache copies in flight.
const FLUSH_WAIT: Duration = Duration::from_secs(20);

/// The rank's host tier (and the disk tier behind it) from the service configuration: the
/// host pages are pinned here, once, after carving out the KDA snapshot and staging budget
/// so combined KV + KDA host RAM stays strictly within `service.host_cache_bytes`.
/// A size that cannot be pinned is retried smaller (half, a quarter) and scales the KDA cap
/// proportionally; after that the tier is left off and the server starts without it.
/// Logs the rank's `HOST_TIER` line (the same format on every model).
fn host_tier(service: &ServiceConfig, runtime: &Runtime, rank: u8) -> Result<Option<StartupHostTier>> {
    use crate::forward_device::capacity_l2::{cuda::CudaCopier, AnyCopier};
    use inferground_cache::host_size::{host_tier_log_line, pin_attempts, HostTierPlan};
    if service.host_cache_bytes == 0 {
        return Ok(None);
    }
    let kv = runtime.device_kv();
    let page_bytes = CudaCopier::page_bytes(&kv);
    let budget = plan_host_tier_budget(
        service.host_cache_bytes,
        page_bytes,
        kda_host_cap_env(),
        service.host_snapshot_percent,
    );
    if budget.kv_bytes == 0 {
        return Ok(None);
    }
    let mut plan = HostTierPlan {
        total: budget.kv_bytes * crate::serve_front::RANKS as u64,
        per_rank: budget.kv_bytes,
        available: service.host_cache_origin.1.unwrap_or(0),
        off_reason: None,
    };
    let (source, reserve) = (service.host_cache_origin.0.as_str(), service.host_cache_origin.2);
    let started = Instant::now();
    let (pinned, failure) =
        pin_first(&pin_attempts(budget.kv_bytes, page_bytes), page_bytes, rank, |pages| CudaCopier::new(&kv, pages));
    plan.off_reason = failure;
    let pin_ms = started.elapsed().as_millis() as u64;
    let pinned_bytes = pinned.as_ref().map_or(0, |(_, pages)| u64::from(*pages) * page_bytes);
    eprintln!("{}", host_tier_log_line(u32::from(rank), &plan, source, reserve, pinned_bytes, pin_ms));
    let Some((copier, pages)) = pinned else { return Ok(None) };
    // If pinning had to retry at half/quarter size, scale KDA snapshots proportionally too.
    let kda_host_cap = if pinned_bytes >= budget.kv_bytes {
        budget.kda_cap
    } else {
        ((budget.kda_cap as u128 * pinned_bytes as u128) / budget.kv_bytes.max(1) as u128) as usize
    };
    let slot_bytes = crate::kda_state::TOTAL_BYTES_PER_SLOT as u64;
    eprintln!(
        "HOST_TIER_KDA rank={} slots={} cache_bytes={} overhead_bytes={} kv_pinned_bytes={} total_budget={}",
        rank,
        kda_host_cap,
        kda_host_cap as u64 * slot_bytes,
        if kda_host_cap > 0 { KDA_HOST_OVERHEAD_SLOTS * slot_bytes } else { 0 },
        pinned_bytes,
        service.host_cache_bytes,
    );
    let copier = Arc::new(copier);
    let mut kda_disk_max_bytes = 0u64;
    let disk = service.disk_cache.as_ref().map(|(dir, bytes)| {
        let disk_budget = plan_disk_tier_budget(*bytes, slot_bytes);
        kda_disk_max_bytes = disk_budget.kda_bytes;
        eprintln!(
            "DISK_TIER_KDA rank={} kv_bytes={} kda_bytes={} kda_max_files={} min_free_bytes={} total_budget={}",
            rank,
            disk_budget.kv_bytes,
            disk_budget.kda_bytes,
            disk_budget.kda_bytes / slot_bytes.max(1),
            super::cache::DISK_MIN_FREE_BYTES,
            bytes,
        );
        super::cache::DiskTier {
            dir: dir.clone(),
            bytes: disk_budget.kv_bytes,
            host_io: Arc::clone(&copier) as Arc<dyn inferground_cache::storage::HostPageIo>,
            kv_format: kv_format(&kv),
            files: None,
        }
    });
    Ok(Some(StartupHostTier {
        kv: super::cache::HostTier { copier: AnyCopier::new(copier), pages, page_bytes, disk },
        kda_host_cap,
        kda_disk_max_bytes,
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

fn run(
    config: &Configuration,
    service: &ServiceConfig,
    sync: &mut StepSync,
    requests: &mut Requests,
    runtime: &mut Runtime,
    tier: Option<StartupHostTier>,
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
    if service.policy == crate::serve_scheduler::Policy::PrefillFirst
        && service.prefill_delay.is_none()
        && service.prefill_gather.is_none()
        && !service.batch_invariant
    {
        let adaptive = std::env::var("GLM53F_ADAPTIVE_PREFILL_DELAY")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(4);
        scheduler.set_adaptive_prefill_delay((adaptive > 0).then_some(adaptive));
    }
    scheduler.set_prefill_gather(service.prefill_gather).map_err(error)?;
    scheduler.set_shortest_prefill_first(service.shortest_prefill_first).map_err(error)?;
    scheduler.set_mixed(service.mixed_steps).map_err(error)?;
    scheduler.set_aligned_prefill(service.aligned_prefill).map_err(error)?;
    scheduler.set_lookup_drafts(service.lookup_drafts).map_err(error)?;
    scheduler.set_adaptive_drafts(service.adaptive_drafts).map_err(error)?;
    scheduler.set_unverified_drafts(super::super::capacity::extra_drafts());
    scheduler.set_draft_accept(super::super::capacity::draft_accept());
    scheduler.set_first_chunk(super::super::capacity::first_chunk()).map_err(error)?;
    // Wide verify: verify rows take the extend path only as they do in mixed steps.
    if (1 + drafts) * (options.active_per_rank as usize).min(32) > crate::serving_batch::MAX_DECODE_ROWS
        && !service.mixed_steps
    {
        return Err(error("more than three MTP drafts per request need mixed steps"));
    }
    if service.vision {
        runtime.enable_vision(&config.checkpoint)?;
    }
    let mut ledger = Ledger::new(options.rank, options.active_per_rank);
    let mut kda_tier: Option<KdaTierCache> = None;
    let mut cache = if service.prefix_cache {
        runtime.enable_kda_prefix_cache();
        let (kv_tier, kda_host_cap, kda_disk_max_bytes) = match tier {
            Some(t) => (Some(t.kv), t.kda_host_cap, t.kda_disk_max_bytes),
            None => (None, 0, 0),
        };
        // The host tier was pinned before the ready event (`startup_host_tier`).
        let cache = super::cache::RankCache::new(options.mtp, kv_tier)?;
        // The tiers this rank runs with (a pin or a disk directory may have failed).
        let (host, disk) = cache.tiers();
        if host {
            let disk_policy = if disk && kda_disk_max_bytes > 0 {
                service.disk_cache.as_ref().map(|(d, _)| crate::forward_device::capacity::KdaDiskPolicy {
                    dir: d.join("kda"),
                    max_bytes: kda_disk_max_bytes,
                    min_free_bytes: super::cache::DISK_MIN_FREE_BYTES,
                })
            } else {
                None
            };
            kda_tier = Some(KdaTierCache::new(kda_host_cap, disk_policy, options.rank));
        }
        emit(writer, &tiers_event(&cache.counters(), KdaCacheStats::default().lost(), host, disk))?;
        Some(cache)
    } else {
        None
    };
    // The ranks finish their startup work (pinning the host tier before the ready event
    // takes from under a minute to several, differently on each rank) at different times:
    // meet once, with a timeout that covers it, before the first step's exchange under the
    // step timeout.
    sync.exchange_within(StepWord::default(), STARTUP_SYNC_TIMEOUT).map_err(error)?;
    let mut gap = GapParts::default();
    let mut kda_stats = KdaCacheStats::default();
    let mut reported = (super::cache::TierCounters::default(), kda_stats.lost());
    let mut known: BTreeSet<u64> = BTreeSet::new();
    let mut reservations: HashMap<u64, u32> = HashMap::new();
    // Prefix-cache namespaces of the salted requests, from submission to retirement.
    let mut salts: HashMap<u64, String> = HashMap::new();
    // Device sampling extras of the admitted and pending requests (penalty slots, logprobs).
    let mut extras_state: HashMap<u64, ExtrasState> = HashMap::new();
    // Requests that failed alone (`Output::failed`): their pages never reach the prefix
    // cache, whatever their rows hold.
    let mut failed_alone: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // Queued multimodal image payloads awaiting admission, encoded GPU buffers for active
    // prefill requests, and the set of image-bearing request keys (which bypass prefix cache).
    let mut pending_images: HashMap<u64, Vec<crate::serve_vision::ImagePayload>> = HashMap::new();
    let mut encoded_images: HashMap<u64, Vec<(crate::serve_vision::ImageLayout, glm53f_kernels::host::DeviceBuf)>> = HashMap::new();
    let mut image_keys: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let neutral = Arc::new(SamplingExtras::default());
    // Negative control of the constrained-decoding gate: masks are received but not applied.
    let skip_grammar = std::env::var_os("GLM53F_DEBUG_GRAMMAR_SKIP_MASK").is_some_and(|v| v == "1");
    let overlap = grammar_overlap();
    let mut grammar_stats: Option<GrammarStats> =
        std::env::var_os("GLM53F_DEBUG_GRAMMAR_STATS").is_some_and(|v| v == "1").then(GrammarStats::default);
    let inbound = reader();
    let mut deferred_inbound: VecDeque<Inbound> = VecDeque::new();
    let mut stopping = false;
    let mut held = service.hold;
    // Debug-only nsys window (measurement stages): the CUDA profiler runs from the first
    // through the last listed service step.
    let profile = super::profile_epochs()?;
    #[cfg(feature = "fault-injection")]
    let mut fault_fired = false;
    let mut completed_kda: Vec<crate::forward_device::capacity::CompletedKdaDownload> = Vec::new();
    let mut junction_tracker = PrefixJunctionTracker::new(512);
    let mut request_junctions: HashMap<u64, Option<usize>> = HashMap::new();
    loop {
        let loop_start = monotonic_ns();
        let mut retired = Vec::new();
        if let Some(kt) = kda_tier.as_mut() {
            gap.time(COPY_START, || runtime.kda_poll_downloads(&mut completed_kda))?;
            kt.ingest_completed(&mut completed_kda, |buf| runtime.kda_recycle_download_buffer(buf));
        }
        loop {
            let next = if let Some(msg) = deferred_inbound.pop_front() {
                Ok(Ok(msg))
            } else if held {
                inbound.recv().map_err(|_| TryRecvError::Disconnected)
            } else {
                inbound.try_recv()
            };
            match next {
                Ok(Ok(Inbound::Flush { device, host })) => {
                    // Every page the tree holds is unlocked once no request is known here; the
                    // copies in flight land first (at most FLUSH_WAIT).
                    if known.is_empty() {
                        if let Some(kt) = kda_tier.as_mut() {
                            runtime.kda_drain_downloads(CopyDrain::All, &mut completed_kda)?;
                            kt.ingest_completed(&mut completed_kda, |buf| runtime.kda_recycle_download_buffer(buf));
                            runtime.kda_drain_disk_writes();
                        }
                        match cache.as_mut() {
                            Some(cache) => match cache.flush(device, host, requests, FLUSH_WAIT)? {
                                FlushOutcome::Flushed { device: flushed_dev, host: flushed_host } => {
                                    if device {
                                        runtime.kda_clear_prefix_snapshots();
                                    }
                                    if host {
                                        if let Some(kt) = kda_tier.as_mut() {
                                            kt.clear_host();
                                        }
                                    }
                                    emit(writer, &json!({"event":"flushed","tokens":flushed_dev + flushed_host}))?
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
                    if let Some(g) = accept_mask(&mut extras_state, &mut scheduler, key, epoch, rows)? {
                        if let Some(stats) = grammar_stats.as_mut() {
                            let rows = g.masks.as_deref().unwrap_or_default();
                            if let Some(first_row) = rows.first() {
                                g.in_constrained |= !is_reasoning_mask(first_row);
                            }
                            if g.awaiting_since_ns > 0 {
                                let rtt_us = monotonic_ns().saturating_sub(g.awaiting_since_ns) / 1000;
                                stats.bucket(g.in_constrained).mask_rtt_us.push(rtt_us.min(u64::from(u32::MAX)) as u32);
                            }
                        }
                    }
                }
                Ok(Ok(Inbound::Submit { key, prompt, count, stops, sampling, extras, grammar, cache_salt, images })) => {
                    let reserve = scheduler.reservation_for(prompt.len(), count);
                    let max_req_tokens = limits.resident_tokens.min(crate::serve_scheduler::MODEL_CONTEXT);
                    if known.contains(&key) {
                        return Err(error("a submission with the key of a live request"));
                    }
                    let blind = !images.is_empty() && !service.vision;
                    if stopping || blind || reserve > max_req_tokens {
                        let reason = match (stopping, blind) {
                            (true, _) => "the service is stopping",
                            (_, true) => "image input is off",
                            _ => "the request does not fit the rank",
                        };
                        emit(writer, &refused_event(key, reason))?;
                        continue;
                    }
                    known.insert(key);
                    if !images.is_empty() {
                        image_keys.insert(key);
                        pending_images.insert(key, images);
                    }
                    reservations.insert(key, reserve as u32);
                    if let Some(salt) = cache_salt {
                        salts.insert(key, salt);
                    }
                    if extras.is_some() || grammar.is_some() {
                        let track_phase = grammar_stats.is_some();
                        extras_state.insert(
                            key,
                            ExtrasState {
                                extras: Arc::new(extras.unwrap_or_default()),
                                recorded: 0,
                                reset: false,
                                grammar: grammar.map(|first| {
                                    let in_constrained = track_phase && !is_reasoning_mask(&first);
                                    GrammarState {
                                        masks: Some(vec![first]),
                                        awaiting: None,
                                        in_constrained,
                                        last_emit_epoch: None,
                                        awaiting_since_ns: 0,
                                    }
                                }),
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
                        request_junctions.remove(&key);
                        extras_state.remove(&key);
                        pending_images.remove(&key);
                        encoded_images.remove(&key);
                        image_keys.remove(&key);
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
                            request_junctions.remove(&key);
                            extras_state.remove(&key);
                            pending_images.remove(&key);
                            encoded_images.remove(&key);
                            image_keys.remove(&key);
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
                let is_img = image_keys.remove(&key);
                pending_images.remove(&key);
                encoded_images.remove(&key);
                if failed_alone.remove(&key) || is_img {
                    request_junctions.remove(&key);
                    cache.release(key, requests)?;
                } else {
                    kda_stats.retirements += 1;
                    let junction = request_junctions.remove(&key).flatten();
                    let salt_owned = salts.get(&key).cloned();
                    let salt_ref = salt_owned.as_deref();
                    let req_id_opt = ledger.id(key).ok();
                    let table_copy = req_id_opt.and_then(|rid| requests.table(rid).ok().map(|t| t.to_vec()));
                    let junction_src_block = junction.and_then(|j| table_copy.as_ref().and_then(|t| t.get(j.saturating_sub(1)).copied()));
                    let prompt_blocks = prompt_len.saturating_sub(1 + cache.key_shift()) / 128;
                    if let Some(table) = table_copy.as_deref() {
                        if prompt_blocks > 0
                            && prompt_blocks <= table.len()
                            && !runtime.kda_has_snapshot(table[prompt_blocks - 1])
                        {
                            kda_stats.evicted_before_retire += 1;
                        }
                    }
                    if let (Some(kt), Some(table)) = (kda_tier.as_mut(), table_copy.as_deref()) {
                        let candidates = select_kda_mirror_boundaries(
                            prompt_len,
                            tokens.len(),
                            cache.key_shift(),
                            junction,
                        );
                        let valid_candidates: Vec<usize> = candidates
                            .into_iter()
                            .filter(|&nb| nb > 0 && nb <= table.len() && nb * 128 <= tokens.len() && runtime.kda_has_snapshot(table[nb - 1]))
                            .collect();
                        let hashes = gap.time(HASH, || compute_prefix_kda_hashes(salt_ref, &tokens, &valid_candidates));
                        // Queue the highest-priority boundaries first (MRU prompt boundary, then
                        // shared junction, then terminal, then coarse anchors). Copies that find
                        // no free stage wait with their slots pinned and start at later steps.
                        for nb in valid_candidates.into_iter().rev() {
                            let Some(hash) = hashes.get(&nb).cloned() else {
                                continue;
                            };
                            let prefix_len = nb * 128;
                            let block_id = table[nb - 1];
                            if !kt.has_host_or_pending(&hash) {
                                let anchor = nb + 1 < prompt_blocks && junction != Some(nb);
                                let disk_policy = kt.disk_policy_cloned();
                                let queued = gap.time(COPY_START, || {
                                    runtime.kda_enqueue_download_snapshot(
                                        block_id,
                                        prefix_len,
                                        hash.clone(),
                                        disk_policy,
                                        anchor,
                                        &mut completed_kda,
                                    )
                                })?;
                                if queued {
                                    kt.mark_pending(prefix_len, hash, anchor && service.host_anchors_first);
                                    kda_stats.retire_mirrored += 1;
                                } else {
                                    kda_stats.retire_skipped_busy += 1;
                                }
                                kt.ingest_completed(&mut completed_kda, |buf| runtime.kda_recycle_download_buffer(buf));
                            }
                        }
                    }
                    if kda_stats.retirements % 200 == 0 {
                        kda_stats.report(options.rank, "periodic");
                    }
                    let id = ledger.id(key)?;
                    gap.time(CACHE_FINISH, || cache.finish(key, salt_ref, &tokens, prompt_len, requests, id))?;
                    let dropped = cache.take_dropped_blocks();
                    // If a freshly recorded GPU junction snapshot sat on a private page that
                    // duplicated an existing tree page and was dropped by `cache.finish`,
                    // re-key the snapshot onto the tree's existing page before invalidating.
                    if let (Some(j), Some(src_block)) = (junction, junction_src_block) {
                        if dropped.contains(&src_block) && runtime.kda_has_snapshot(src_block) {
                            if let Some(dst_block) = cache.peek_device_block_at(salt_ref, &tokens, j, requests)? {
                                if dst_block != src_block && !runtime.kda_has_snapshot(dst_block) {
                                    runtime.kda_transfer_snapshot(src_block, dst_block);
                                }
                            }
                        }
                    }
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                }
                gap.time(FREE, || ledger.retire(runtime, requests, key))?;
                known.remove(&key);
                reservations.remove(&key);
                salts.remove(&key);
                extras_state.remove(&key);
                retired.push(key);
            }
            cache.check_events(requests)?;
            let dropped = cache.take_dropped_blocks();
            if !dropped.is_empty() {
                runtime.kda_invalidate_blocks(&dropped);
            }
            let counters = (cache.counters(), kda_stats.lost());
            if counters != reported {
                reported = counters;
                let (host, disk) = cache.tiers();
                emit(writer, &tiers_event(&counters.0, counters.1, host, disk))?;
            }
        } else {
            for key in scheduler.retire_finished() {
                failed_alone.remove(&key);
                pending_images.remove(&key);
                encoded_images.remove(&key);
                image_keys.remove(&key);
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
        let mut hits: Vec<(u64, u32, u32)> = Vec::new();
        // One image per rank per step: every rank waits at the step barrier while one encodes. The
        // images of a request are encoded over the steps before it is admitted.
        let mut encoded_this_step = false;
        let mut admitted_host_loads: usize = 0;
        let admitted = if stopping {
            Vec::new()
        } else {
            scheduler.admit_placed(|key, prompt| -> Result<bool> {
                let reserved = reservations[&key];
                let is_image_req = image_keys.contains(&key);
                if let Some(waiting) = pending_images.get_mut(&key) {
                    if encoded_this_step {
                        return Ok(false);
                    }
                    encoded_this_step = true;
                    let img = waiting.remove(0);
                    let dev = runtime.encode_vision_image(img.layout.height, img.layout.width, &img.rgb)?;
                    encoded_images.entry(key).or_default().push((img.layout, dev));
                    if !waiting.is_empty() {
                        return Ok(false);
                    }
                    pending_images.remove(&key);
                }
                let Some(cache) = cache.as_mut() else {
                    ledger.admit(requests, key, reserved)?;
                    return Ok(true);
                };
                if is_image_req {
                    let ok = cache.make_room(reserved, 0, requests)?;
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    if !ok {
                        return Ok(false);
                    }
                    ledger.admit(requests, key, reserved)?;
                    return Ok(true);
                }
                let salt = salts.get(&key).map(String::as_str);
                let shift = cache.key_shift();
                let max_match_k = prompt.len().saturating_sub(1 + shift) / 128;
                let junction = *request_junctions
                    .entry(key)
                    .or_insert_with(|| junction_tracker.observe_and_find_junction(salt, prompt, max_match_k));
                // Step A: Device-only match first (ZERO Host L2 KV fetch, ZERO Disk L3 prefetch,
                // ZERO GPU eviction) so prompts without a matching Host/Disk KDA snapshot never
                // pull and discard Host KV pages.
                let mut hit = cache.admit_device_only(key, salt, prompt, requests)?;
                let dropped = cache.take_dropped_blocks();
                if !dropped.is_empty() {
                    runtime.kda_invalidate_blocks(&dropped);
                }
                let dev_match_k = hit.blocks.len();
                let mut dev_best_k = 0usize;
                for k in (1..=hit.blocks.len()).rev() {
                    if runtime.kda_has_snapshot(hit.blocks[k - 1]) {
                        dev_best_k = k;
                        break;
                    }
                }
                // Step B: Check `KdaTierCache` (Host L2 / Disk L3) strictly ABOVE `dev_best_k`
                // in a single streaming forward SHA-256 pass before issuing any Host L2 KV
                // load-back or Disk L3 KV prefetch.
                let mut tier_best_k = 0usize;
                let mut tier_best_hash: Option<String> = None;
                let mut tier_hashes: HashMap<usize, String> = HashMap::new();
                // The longest prefix whose snapshot the host tier dropped, for the counters.
                let mut dropped_k = 0usize;
                if let Some(kt) = kda_tier.as_mut() {
                    if max_match_k > dev_best_k {
                        let cand_ks: Vec<usize> = (dev_best_k + 1..=max_match_k)
                            .filter(|&k| {
                                kt.maybe_has_len(k * 128)
                                    || kt.dropped_lengths.contains_key(&(k * 128))
                                    || (k == max_match_k && kt.has_disk())
                            })
                            .collect();
                        if !cand_ks.is_empty() {
                            tier_hashes = gap.time(HASH, || compute_prefix_kda_hashes(salt, prompt, &cand_ks));
                            for &k in cand_ks.iter().rev() {
                                let prefix_len = k * 128;
                                let Some(hash) = tier_hashes.get(&k) else {
                                    continue;
                                };
                                if kt.pending.contains_key(hash) {
                                    gap.time(COPY_WAIT, || runtime.kda_drain_downloads(CopyDrain::Of(hash), &mut completed_kda))?;
                                    kt.ingest_completed(&mut completed_kda, |buf| runtime.kda_recycle_download_buffer(buf));
                                }
                                if dropped_k == 0 && kt.was_dropped(hash) {
                                    dropped_k = k;
                                }
                                if kt.has_host_or_disk(prefix_len, hash) {
                                    tier_best_k = k;
                                    tier_best_hash = Some(hash.clone());
                                    break;
                                }
                            }
                        }
                    }
                }
                // Step C: Only load Host L2 / Disk L3 KV when a KDA snapshot is confirmed to exist
                // beyond the GPU L1 hit, and cap the KV fetch strictly at `tier_best_k * 128`.
                let mut best_k = dev_best_k;
                if tier_best_k > dev_best_k {
                    cache.release(key, requests)?;
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    // If all 3 upstream Host L2 load-back slots are busy while active requests are
                    // already stepping the GPU, defer long prompts by 1 step (~20 ms) rather than
                    // dropping a Host L2 hit into a cold prefill.
                    if cache.tiers().0 && prompt.len() >= 1024 {
                        cache.check_events(requests)?;
                        let dropped = cache.take_dropped_blocks();
                        if !dropped.is_empty() {
                            runtime.kda_invalidate_blocks(&dropped);
                        }
                        if !cache.has_free_load_back_slot()
                            && (admitted_host_loads > 0 || !ledger.ids.is_empty())
                        {
                            return Ok(false);
                        }
                    }
                    hit = gap.time(KV_LOAD, || cache.admit_capped(key, salt, prompt, tier_best_k * 128, requests))?;
                    if hit.hit.host_len > 0 {
                        admitted_host_loads += 1;
                    }
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    best_k = 0;
                    if hit.blocks.len() == tier_best_k {
                        let block_id = hit.blocks[tier_best_k - 1];
                        if runtime.kda_has_snapshot(block_id) {
                            best_k = tier_best_k;
                        } else if let (Some(kt), Some(hash)) = (kda_tier.as_mut(), tier_best_hash.as_deref()) {
                            if let Some(bytes) = kt.load(tier_best_k * 128, hash, |buf| runtime.kda_recycle_download_buffer(buf)) {
                                if gap.time(SNAPSHOT_LOAD, || runtime.kda_upload_snapshot(block_id, &bytes))? {
                                    best_k = tier_best_k;
                                }
                            }
                        }
                    }
                    if best_k == 0 {
                        // Fallback when Host KV evicted tail pages below `tier_best_k` OR the
                        // matched disk KDA file was evicted by another rank between Step B and load.
                        let fallback_ks: Vec<usize> = if let Some(kt) = kda_tier.as_ref() {
                            (1..=hit.blocks.len())
                                .filter(|&k| {
                                    !tier_hashes.contains_key(&k)
                                        && (kt.maybe_has_len(k * 128) || kt.has_disk())
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        if !fallback_ks.is_empty() {
                            tier_hashes.extend(gap.time(HASH, || compute_prefix_kda_hashes(salt, prompt, &fallback_ks)));
                        }
                        for k in (1..=hit.blocks.len()).rev() {
                            let block_id = hit.blocks[k - 1];
                            if runtime.kda_has_snapshot(block_id) {
                                best_k = k;
                                break;
                            }
                            if let Some(kt) = kda_tier.as_mut() {
                                let prefix_len = k * 128;
                                if let Some(hash) = tier_hashes.get(&k) {
                                    if kt.pending.contains_key(hash) {
                                        gap.time(COPY_WAIT, || runtime.kda_drain_downloads(CopyDrain::Of(hash), &mut completed_kda))?;
                                        kt.ingest_completed(&mut completed_kda, |buf| runtime.kda_recycle_download_buffer(buf));
                                    }
                                    if let Some(bytes) = kt.load(prefix_len, hash, |buf| runtime.kda_recycle_download_buffer(buf)) {
                                        if gap.time(SNAPSHOT_LOAD, || runtime.kda_upload_snapshot(block_id, &bytes))? {
                                            best_k = k;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let (p_pos, prev_pos) = prompt_boundary_positions(prompt.len(), shift);
                if !hit.blocks.is_empty() && best_k == 0 {
                    if hit.hit.host_len > 0 {
                        cache.discard_host_hit(hit.hit.host_len);
                    }
                    cache.release(key, requests)?;
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    if !cache.make_room(reserved, 0, requests)? {
                        let dropped = cache.take_dropped_blocks();
                        if !dropped.is_empty() {
                            runtime.kda_invalidate_blocks(&dropped);
                        }
                        return Ok(false);
                    }
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    ledger.admit(requests, key, reserved)?;
                    cache.admit_uncached(key, salt, prompt, requests)?;
                    if let Ok(req_id) = ledger.id(key) {
                        if let Some(j) = junction {
                            runtime.kda_set_request_junction(req_id, (j * 128) as u32);
                        }
                        runtime.kda_set_request_prompt_boundaries(req_id, p_pos, prev_pos);
                    }
                    kda_stats.admitted += 1;
                    kda_stats.snapshot_miss_fallbacks += 1;
                    kda_stats.count_missing(dev_match_k, 0, dropped_k);
                    return Ok(true);
                }
                let mut had_truncation = false;
                if best_k > 0 && best_k < hit.blocks.len() {
                    had_truncation = true;
                    let prev_host_len = hit.hit.host_len;
                    if prev_host_len > 0 {
                        cache.discard_host_hit(prev_host_len);
                    }
                    cache.release(key, requests)?;
                    hit = if tier_best_k > dev_best_k {
                        cache.admit_capped(key, salt, prompt, best_k * 128, requests)?
                    } else {
                        cache.admit_device_only_capped(key, salt, prompt, best_k * 128, requests)?
                    };
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    if !hit.blocks.last().is_some_and(|&b| runtime.kda_has_snapshot(b)) {
                        if hit.hit.host_len > 0 {
                            cache.discard_host_hit(hit.hit.host_len);
                        }
                        cache.release(key, requests)?;
                        if !cache.make_room(reserved, 0, requests)? {
                            let dropped = cache.take_dropped_blocks();
                            if !dropped.is_empty() {
                                runtime.kda_invalidate_blocks(&dropped);
                            }
                            return Ok(false);
                        }
                        let dropped = cache.take_dropped_blocks();
                        if !dropped.is_empty() {
                            runtime.kda_invalidate_blocks(&dropped);
                        }
                        ledger.admit(requests, key, reserved)?;
                        cache.admit_uncached(key, salt, prompt, requests)?;
                        if let Ok(req_id) = ledger.id(key) {
                            if let Some(j) = junction {
                                runtime.kda_set_request_junction(req_id, (j * 128) as u32);
                            }
                            runtime.kda_set_request_prompt_boundaries(req_id, p_pos, prev_pos);
                        }
                        kda_stats.admitted += 1;
                        kda_stats.snapshot_miss_fallbacks += 1;
                        kda_stats.count_missing(dev_match_k, 0, dropped_k);
                        return Ok(true);
                    }
                }
                // The scheduler's reservations cover every active request whole, so cached
                // pages are the only shortfall: unlocked ones are evicted here, and locked
                // ones (a host write-through in flight) keep the request queued until a
                // later step boundary, after the copy lands.
                if !cache.make_room(reserved, hit.blocks.len(), requests)? {
                    let dropped = cache.take_dropped_blocks();
                    if !dropped.is_empty() {
                        runtime.kda_invalidate_blocks(&dropped);
                    }
                    if hit.hit.host_len > 0 {
                        cache.discard_host_hit(hit.hit.host_len);
                    }
                    cache.release(key, requests)?;
                    return Ok(false);
                }
                let dropped = cache.take_dropped_blocks();
                if !dropped.is_empty() {
                    runtime.kda_invalidate_blocks(&dropped);
                }
                ledger.admit_cached(runtime, requests, key, reserved, &hit.blocks)?;
                if let Ok(req_id) = ledger.id(key) {
                    if let Some(j) = junction {
                        runtime.kda_set_request_junction(req_id, (j * 128) as u32);
                    }
                    runtime.kda_set_request_prompt_boundaries(req_id, p_pos, prev_pos);
                    for pos in [p_pos, prev_pos] {
                        if pos > 0 {
                            let nb = (pos / 128) as usize;
                            if nb > 0 && nb <= hit.blocks.len() {
                                runtime.kda_pin_prompt_block(req_id, hit.blocks[nb - 1]);
                            }
                        }
                    }
                }
                kda_stats.admitted += 1;
                kda_stats.count_missing(dev_match_k, hit.blocks.len(), dropped_k);
                if had_truncation {
                    kda_stats.snapshot_truncations += 1;
                }
                if hit.cached() > 0 {
                    if tier_best_k > dev_best_k {
                        kda_stats.tier_hits += 1;
                    } else {
                        kda_stats.device_hits += 1;
                    }
                    hits.push((key, hit.cached(), hit.hit.host_len));
                }
                Ok(true)
            })?
        };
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
        let word = StepWord {
            epoch: scheduler.epoch(),
            flags: flags(ready, stopping, scheduler.active_len() > 0 || scheduler.pending_len() > 0)
                | if scheduler.partial() { PARTIAL_EXTEND } else { 0 }
                | if scheduler.wide_decode() { WIDE_DECODE } else { 0 },
            // Adaptive depth + rank decoding count (slot 3) for high-concurrency prefill coalescing.
            reserved: {
                let sums = scheduler.depth_sums();
                [sums[0], sums[1], sums[2], scheduler.decoding_len() as u32]
            },
            // Gathered prefill: the prompt rows this rank could take (0 when it is off).
            rows: scheduler.prompt_rows() as u32,
            ..StepWord::default()
        };
        let words = sync.exchange(word).map_err(error)?;
        let sync_done = monotonic_ns();
        if words.iter().any(|w| w.epoch != word.epoch) {
            return Err(error("ranks disagree on the step epoch"));
        }
        if words.iter().all(|w| w.flags & STOP != 0 && w.flags & ACTIVE == 0) {
            if let Some(stats) = grammar_stats.as_ref() {
                stats.report(options.rank, overlap);
            }
            if cache.is_some() {
                kda_stats.report(options.rank, "final");
            }
            if let Some(kt) = kda_tier.as_mut() {
                // Snapshots still waiting are worth copying only to a tier that outlives the server.
                let which = if kt.has_disk() { CopyDrain::All } else { CopyDrain::Started };
                runtime.kda_drain_downloads(which, &mut completed_kda)?;
                kt.ingest_completed(&mut completed_kda, |buf| runtime.kda_recycle_download_buffer(buf));
                runtime.kda_drain_disk_writes();
            }
            return Ok(());
        }
        let all = words.iter().fold(Readiness::default(), |a, w| {
            a.union(Readiness { decode: w.flags & DECODE_READY != 0, extend: w.flags & EXTEND_READY != 0 })
        });
        let census = Census {
            ranks: words.len(),
            extend_ranks: words.iter().filter(|w| w.flags & EXTEND_READY != 0).count(),
            partial: words.iter().any(|w| w.flags & PARTIAL_EXTEND != 0),
            total_decoding: words.iter().map(|w| w.reserved[3] as usize).sum(),
            prompt_rows: words.iter().map(|w| w.rows as usize).sum(),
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
        // Debug-only (`GLM53F_DEBUG_VERIFY_EXTEND`): every pure verify step does.
        let wide = phase == Phase::Decode
            && (service.batch_invariant
                || words.iter().any(|w| w.flags & WIDE_DECODE != 0)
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
        let mut pending_masks: Vec<PendingMask> = Vec::new();
        for &k in &plan.outputs {
            if scheduler.sampling_of(k).is_some() {
                let id = ledger.id(k)?;
                let slot = id - u32::from(ledger.rank) * ledger.active;
                if let Some(s) = step_sampling(
                    &scheduler,
                    &mut extras_state,
                    &neutral,
                    k,
                    id,
                    slot,
                    skip_grammar,
                    overlap,
                    &mut pending_masks,
                )? {
                    step.push((id, s));
                }
            }
        }
        let step_sampling = step;
        if !step_sampling.is_empty() {
            runtime.set_step_sampling(step_sampling);
        }
        if !encoded_images.is_empty() {
            let mut step_vis = Vec::new();
            for (c, &request_id) in plan.chunks.iter().zip(&ids) {
                if let Some(imgs) = encoded_images.get(&c.key) {
                    let ptrs = imgs
                        .iter()
                        .map(|(layout, buf)| (*layout, buf.ptr()))
                        .collect();
                    step_vis.push((request_id, ptrs));
                }
            }
            if !step_vis.is_empty() {
                runtime.set_step_vision(step_vis);
            }
        }
        let forward_start = monotonic_ns();
        let mut late_cancelled: Vec<u64> = Vec::new();
        let output = if pending_masks.is_empty() {
            if options.mtp {
                let drafts = u8::try_from(step_drafts).map_err(error)?;
                runtime.forward_drafts(plan.epoch, requests, &chunks, mode, &outputs, false, &next, drafts)?
            } else {
                runtime.forward(plan.epoch, requests, &chunks, mode, &outputs, false, &next)?
            }
        } else {
            let mut wait_fn = |step_sampling: &mut Vec<(u32, StepSampling)>| {
                let wait_started = grammar_stats.is_some().then(monotonic_ns);
                let mut resolved_phases: Vec<bool> = Vec::new();
                wait_late_masks(
                    || inbound.recv().map_err(|_| error("service reader ended"))?,
                    &mut pending_masks,
                    &mut extras_state,
                    step_sampling,
                    &mut deferred_inbound,
                    &mut late_cancelled,
                    skip_grammar,
                    |_key, g, rows| {
                        if let (Some(stats), Some(g)) = (grammar_stats.as_mut(), g) {
                            if let Some(first_row) = rows.first() {
                                g.in_constrained |= !is_reasoning_mask(first_row);
                            }
                            if g.awaiting_since_ns > 0 {
                                let rtt_us = monotonic_ns().saturating_sub(g.awaiting_since_ns) / 1000;
                                stats
                                    .bucket(g.in_constrained)
                                    .mask_rtt_us
                                    .push(rtt_us.min(u64::from(u32::MAX)) as u32);
                            }
                            resolved_phases.push(g.in_constrained);
                        }
                    },
                )?;
                if let (Some(stats), Some(started)) = (grammar_stats.as_mut(), wait_started) {
                    let wait_us = (monotonic_ns().saturating_sub(started) / 1000).min(u64::from(u32::MAX)) as u32;
                    for in_c in resolved_phases {
                        stats.bucket(in_c).late_wait_us.push(wait_us);
                    }
                }
                Ok(())
            };
            if options.mtp {
                let drafts = u8::try_from(step_drafts).map_err(error)?;
                runtime.forward_drafts_late(
                    plan.epoch,
                    requests,
                    &chunks,
                    mode,
                    &outputs,
                    false,
                    &next,
                    drafts,
                    Some(&mut wait_fn),
                )?
            } else {
                runtime.forward_late(
                    plan.epoch,
                    requests,
                    &chunks,
                    mode,
                    &outputs,
                    false,
                    &next,
                    Some(&mut wait_fn),
                )?
            }
        };
        // Once a request emits its first output token, prefill has passed all image spans.
        for &k in &plan.outputs {
            encoded_images.remove(&k);
        }
        let forward_done = monotonic_ns();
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
        // Debug-only deeper drafts (`GLM53F_DEBUG_EXTRA_DRAFTS`): per output request its key, the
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
        // Requests cancelled (or interrupted by Stop) while waiting for late grammar masks ran
        // unmasked so the device stayed finite; cancel them before `complete_emitted` so no
        // tokens reach the client and mark `failed_alone` so their pages never enter prefix cache.
        for key in late_cancelled {
            if scheduler.cancel(key) == Cancelled::Retired {
                return Err(error("a planned request was still pending"));
            }
            failed_alone.insert(key);
        }
        let deliveries = scheduler.complete_emitted(&plan, &emitted, drafts.as_deref()).map_err(error)?;
        // Constrained requests that continue wait for the masks of their next step, computed
        // by the front end over their emitted tokens and these drafts. With overlap on, they
        // stay unheld and enter the next step immediately, awaiting masks before device sampling.
        let mut drafts_of = Vec::new();
        let mut awaiting_keys: Vec<u64> = Vec::new();
        for &k in &plan.outputs {
            if failed.iter().any(|f| f[0] == k) {
                continue;
            }
            let Some(g) = extras_state.get_mut(&k).and_then(|e| e.grammar.as_mut()) else { continue };
            if let Some(stats) = grammar_stats.as_mut() {
                if let Some(prev_epoch) = g.last_emit_epoch {
                    let gap = plan.epoch.saturating_sub(prev_epoch);
                    let iv = (g.awaiting_since_ns > 0).then(|| {
                        (forward_start.saturating_sub(g.awaiting_since_ns) / 1000).min(u64::from(u32::MAX)) as u32
                    });
                    stats.bucket(g.in_constrained).record_emission(gap, iv, output.gpu_ms);
                    stats.since_report += 1;
                }
                g.last_emit_epoch = Some(plan.epoch);
            }
            if let Some(next) = scheduler.next_drafts(k) {
                drafts_of.push(json!([k, next]));
                g.awaiting = Some(plan.epoch);
                awaiting_keys.push(k);
                if !overlap {
                    scheduler.set_held(k, true);
                }
            }
        }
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
        if let Some(parts) = gap.take() {
            event["gap_ms"] = parts;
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
        if super::super::capacity::step_profile() {
            event["host_stage_ms"] = json!(output.host_stage_ms);
            event["gpu_b_ms"] = json!(output.gpu_b_ms);
            event["gpu_ab_gap_ms"] = json!(output.gpu_ab_gap_ms);
        }
        emit(writer, &event)?;
        if let Some(stats) = grammar_stats.as_mut() {
            if !awaiting_keys.is_empty() {
                let emit_ns = monotonic_ns();
                for k in awaiting_keys {
                    if let Some(g) = extras_state.get_mut(&k).and_then(|e| e.grammar.as_mut()) {
                        g.awaiting_since_ns = emit_ns;
                    }
                }
            }
            if stats.since_report >= 5000 {
                stats.report(options.rank, overlap);
                stats.since_report = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Reproducing regression test for the P0 host-RAM exhaustion bug:
    /// previously `KdaTierCache` allocated up to `512 * 140.78 MiB = 72.1 GiB/rank` (576.6 GiB
    /// across 8 ranks) ON TOP of pinning the full `192 GiB/rank` (`1,536 GiB` total) for KV,
    /// exceeding physical host RAM (~2,015 GiB) around ~2,000 retired agent requests.
    /// With `plan_host_tier_budget`, KV pinned bytes plus KDA resident snapshots plus KDA staging
    /// and in-flight buffers never exceed `host_cache_bytes` for any host tier size.
    #[test]
    fn host_tier_budget_strictly_bounds_combined_kv_and_kda_ram() {
        let page_bytes: u64 = 12 * (128 * 576 + 32 * 132);
        let slot_bytes = crate::kda_state::TOTAL_BYTES_PER_SLOT as u64;
        for total_gib in [8u64, 16, 32, 64, 128, 512, 1024, 1536] {
            let per_rank = (total_gib << 30) / 8;
            let b = plan_host_tier_budget(per_rank, page_bytes, None, 40);
            assert!(
                b.kv_bytes + b.kda_reserved_bytes <= per_rank,
                "total_gib={total_gib}: kv={} + kda={} > per_rank={per_rank}",
                b.kv_bytes,
                b.kda_reserved_bytes
            );
            assert_eq!(b.kv_bytes % page_bytes, 0);
            if total_gib >= 32 {
                assert!(b.kda_cap >= 8, "total_gib={total_gib} should retain >=8 KDA slots/rank, got {}", b.kda_cap);
            }
        }
        // Exact QA C256 agent configuration: 1536 GiB across 8 ranks (192 GiB/rank).
        let qa_per_rank = (1536u64 << 30) / 8;
        let qa = plan_host_tier_budget(qa_per_rank, page_bytes, None, 25);
        assert!(qa.kda_cap >= 300 && qa.kda_cap <= 360, "expected ~344 slots/rank, got {}", qa.kda_cap);
        assert!(qa.kv_bytes >= 140 << 30, "expected >=140 GiB/rank KV pinned, got {}", qa.kv_bytes);
        let total_8ranks = 8 * (qa.kv_bytes + qa.kda_reserved_bytes);
        assert!(total_8ranks <= 1536u64 << 30, "8-rank total {total_8ranks} exceeded 1536 GiB");
        // The default share: 320 slots of a 112 GiB rank, with room for 9.9M tokens of 7,308 bytes.
        let share = plan_host_tier_budget(112 << 30, 7308 * 128, None, crate::serve_launch::HOST_SNAPSHOT_PERCENT);
        assert_eq!(share.kda_cap, 320);
        assert!((9_800_000..10_000_000).contains(&(share.kv_bytes / 7308)), "{}", share.kv_bytes / 7308);
        // At most half goes to snapshots, and a cap that is given wins over the share.
        let half = plan_host_tier_budget(112 << 30, 7308 * 128, None, 50);
        assert!(half.kda_reserved_bytes <= 56 << 30 && half.kv_bytes >= 56 << 30);
        assert_eq!(plan_host_tier_budget(112 << 30, 7308 * 128, Some(100), 50).kda_cap, 100);

        // Verify KdaTierCache strictly enforces cap and recycles evicted buffers instead of growing.
        let mut kt = KdaTierCache::new(3, None, 0);
        let mut recycled = 0usize;
        for i in 0..10usize {
            let h = format!("h{i}");
            kt.mark_pending(128, h.clone(), false);
            let buf = Arc::new(vec![i as u8; 16]);
            kt.insert_arc(128, h, buf, false, |_v| recycled += 1);
            assert!(kt.host.len() <= 3);
        }
        assert_eq!(kt.host.len(), 3);
        assert_eq!(recycled, 7);
        assert!(kt.pending.is_empty());
        // Failed allocation (`bytes: None`) cleanly unmarks pending without inserting.
        kt.mark_pending(256, "oom".into(), false);
        let mut failed = vec![crate::forward_device::capacity::CompletedKdaDownload {
            prefix_len: 256,
            hash: "oom".into(),
            bytes: None,
        }];
        kt.ingest_completed(&mut failed, |_| {});
        assert!(!kt.has_host_or_pending("oom"));
        assert_eq!(kt.host.len(), 3);
        let _ = slot_bytes;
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
        let mut pending = Vec::new();
        // Before any output: the slot is cleared, both rows of min_new are masked.
        let first = step_sampling(&s, &mut state, &neutral, 6, 0, 2, false, false, &mut pending).unwrap().unwrap().extras.unwrap();
        assert_eq!((first.reset, first.committed.clone(), first.masked.clone(), first.masked_rows), (true, vec![], vec![9], 2));
        // A plain sampled request has no extras at all.
        assert_eq!(step_sampling(&s, &mut state, &neutral, 7, 1, 3, false, false, &mut pending).unwrap().unwrap().extras, None);
        let p = s.plan(Phase::Extend).unwrap();
        assert!(p.outputs.contains(&6));
        let emitted: Vec<Vec<u32>> = p.outputs.iter().map(|&k| vec![if k == 6 { 4 } else { 5 }]).collect();
        let drafts = vec![vec![1; p.drafts]; p.outputs.len()];
        s.complete_emitted(&p, &emitted, Some(&drafts)).unwrap();
        // One output: recorded once, no second reset, one masked row left.
        let next = step_sampling(&s, &mut state, &neutral, 6, 0, 2, false, false, &mut pending).unwrap().unwrap().extras.unwrap();
        assert_eq!((next.reset, next.committed.clone(), next.masked_rows), (false, vec![4], 1));
        let again = step_sampling(&s, &mut state, &neutral, 6, 0, 2, false, false, &mut pending).unwrap().unwrap().extras.unwrap();
        assert!(again.committed.is_empty());
        // Greedy requests take no sampling.
        s.submit_with(8, (0..10).collect(), 4, Stops::none());
        assert!(step_sampling(&s, &mut state, &neutral, 8, 2, 1, false, false, &mut pending).unwrap().is_none());
        assert!(pending.is_empty());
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

    #[test]
    fn kda_mirror_boundaries_cover_resend_shared_prefix_and_stripped_thinking() {
        // Case 1: Prompt resend with short reply (previously skipped prompt_blocks when
        // total_blocks - prompt_blocks <= 32). Bigram shift=1: prompt_len=1537 -> 11 blocks,
        // prompt_len=1538 -> 12 blocks.
        let b1 = select_kda_mirror_boundaries(1538, 1538 + 256, 1, None);
        assert!(b1.contains(&12), "prompt boundary must be mirrored: {b1:?}");
        assert!(b1.contains(&14), "terminal boundary must be mirrored: {b1:?}");
        assert_eq!(b1.last(), Some(&12), "prompt boundary must sit at MRU: {b1:?}");

        // Bigram boundary edge: prompt_len = 128*12 + 1 = 1537 matches 11 blocks under shift=1.
        let b_edge = select_kda_mirror_boundaries(1537, 1537 + 256, 1, None);
        assert_eq!(b_edge.last(), Some(&11), "bigram prompt_len%128==1 aligns to N-1: {b_edge:?}");

        // Case 3: Multi-turn with thinking stripped where `<|assistant|><think>` straddles a
        // 128-token boundary (prompt_len = 128*12 + 6 = 1542 -> both block 12 and block 11).
        let b_think = select_kda_mirror_boundaries(1542, 1542 + 400, 1, None);
        assert!(b_think.contains(&12) && b_think.contains(&11), "boundary+prev needed for thinking strip: {b_think:?}");

        // Case 2: Shared-prefix Marconi junction at arbitrary interior block (e.g. 15 = 1,920 tok)
        // plus coarse 4K/16K interior anchors on long prompts.
        let b_shared = select_kda_mirror_boundaries(20_000, 20_300, 1, Some(15));
        assert!(b_shared.contains(&15), "Marconi junction must be mirrored: {b_shared:?}");
        assert!(b_shared.contains(&32) && b_shared.contains(&128), "4K+16K coarse anchors: {b_shared:?}");
        assert_eq!(b_shared.last(), Some(&(20_000usize.saturating_sub(2) / 128)));
    }

    #[test]
    fn prefix_junction_tracker_finds_exact_shared_prefix_boundary() {
        let mut tracker = PrefixJunctionTracker::new(16);
        let shared: Vec<u32> = (0..1950).collect();
        let mut p1 = shared.clone();
        p1.extend(10_000..10_400);
        let mut p2 = shared.clone();
        p2.extend(20_000..20_400);
        // 1950 tokens = 15 full 128-token blocks (1920 tokens) before divergence.
        assert_eq!(tracker.observe_and_find_junction(Some("s"), &p1, p1.len().saturating_sub(2) / 128), None);
        assert_eq!(tracker.observe_and_find_junction(Some("s"), &p2, p2.len().saturating_sub(2) / 128), Some(15));
        // Different salt must not collide.
        assert_eq!(tracker.observe_and_find_junction(Some("other"), &p2, p2.len().saturating_sub(2) / 128), None);
    }

    /// Host snapshots are dropped anchors first, and an anchor never takes the place of a prompt's or
    /// a reply's end; an anchor that was used is kept like those.
    #[test]
    fn interior_anchors_leave_the_host_before_the_ends_of_prompts() {
        let mut kt = KdaTierCache::new(4, None, 0);
        let put = |kt: &mut KdaTierCache, name: &str, anchor: bool| {
            kt.mark_pending(128, name.into(), anchor);
            kt.insert_arc(128, name.into(), Arc::new(vec![0u8; 8]), false, |_| {});
        };
        // As a retirement queues them: the ends first, then the anchors.
        for (name, anchor) in [("end-1", false), ("anchor-1", true), ("anchor-2", true), ("end-2", false)] {
            put(&mut kt, name, anchor);
        }
        assert!(kt.load(128, "anchor-2", |_| {}).is_some());
        // The unused anchor goes first, then the oldest of the others.
        put(&mut kt, "end-3", false);
        assert!(!kt.has_host_or_pending("anchor-1") && kt.has_host_or_pending("end-1"));
        // Full of ends: a new anchor is not kept, and takes nothing with it.
        put(&mut kt, "anchor-3", true);
        assert!(!kt.has_host_or_pending("anchor-3"));
        assert!(["end-1", "anchor-2", "end-2", "end-3"].iter().all(|name| kt.has_host_or_pending(name)));
        put(&mut kt, "end-4", false);
        assert!(!kt.has_host_or_pending("end-1") && kt.has_host_or_pending("anchor-2"));
        assert_eq!((kt.host.len(), kt.lru.len() + kt.anchors.len(), kt.pending.len()), (4, 4, 0));
        // What was dropped is remembered until it is back.
        assert!(["anchor-1", "anchor-3", "end-1"].iter().all(|name| kt.was_dropped(name)) && !kt.was_dropped("end-2"));
        assert_eq!(kt.dropped_lengths, HashMap::from([(128, 3)]));
        put(&mut kt, "end-1", false);
        assert!(!kt.was_dropped("end-1") && kt.was_dropped("end-2"));
        for i in 0..DROPPED_SNAPSHOTS + 10 {
            kt.note_dropped(256, format!("other-{i}"));
        }
        assert!(kt.dropped.len() <= DROPPED_SNAPSHOTS && !kt.was_dropped("anchor-1") && !kt.dropped_lengths.contains_key(&128));
        // 100 pages were on the GPU without a snapshot, 300 had one on the host, 40 are used.
        let mut stats = KdaCacheStats::default();
        stats.count_missing(100, 40, 300);
        stats.count_missing(100, 100, 0);
        stats.count_missing(0, 350, 300);
        assert_eq!((stats.missing_tokens, stats.host_missing_tokens), (60 * 128, 200 * 128));
        kt.clear_host();
        assert!(kt.dropped.is_empty() && kt.dropped_order.is_empty() && kt.dropped_lengths.is_empty());
        assert!(kt.lru.is_empty() && kt.anchors.is_empty() && kt.pending_anchors.is_empty());
    }

    #[test]
    fn kda_tier_cache_disk_index_reloads_arbitrary_prompt_lengths_after_restart() {
        let tmp = std::env::temp_dir().join(format!("glm53f-kda-disk-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let prefix_len = 15 * 128; // arbitrary non-32-multiple length (1,920 tokens)
        let hash = prefix_kda_hash(Some("salt"), &(0..prefix_len as u32).collect::<Vec<_>>());
        let policy = crate::forward_device::capacity::KdaDiskPolicy {
            dir: tmp.join("kda"),
            max_bytes: 4 * crate::kda_state::TOTAL_BYTES_PER_SLOT as u64,
            min_free_bytes: 0,
        };
        {
            let mut kt = KdaTierCache::new(4, Some(policy.clone()), 0);
            let payload = Arc::new(vec![0x5Au8; crate::kda_state::TOTAL_BYTES_PER_SLOT]);
            kt.insert_arc(prefix_len, hash.clone(), payload, true, |_| {});
            assert!(kt.has_host_or_disk(prefix_len, &hash));
        }
        // Simulate server restart: fresh KdaTierCache scans disk_dir and discovers `prefix_len`.
        let mut kt2 = KdaTierCache::new(4, Some(policy), 1);
        assert!(kt2.has_disk_len(prefix_len));
        assert!(kt2.maybe_has_len(prefix_len));
        assert!(kt2.has_host_or_disk(prefix_len, &hash));
        let loaded = kt2.load(prefix_len, &hash, |_| {}).expect("disk reload must hit");
        assert_eq!(loaded.len(), crate::kda_state::TOTAL_BYTES_PER_SLOT);
        assert_eq!(loaded[0], 0x5A);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn disk_tier_budget_strictly_bounds_combined_kv_and_kda_disk() {
        let slot = crate::kda_state::TOTAL_BYTES_PER_SLOT as u64;
        for total in [0u64, 64 << 20, 200 << 20, 512 << 20, 2 << 30, 16 << 30, 100 << 30, 1024 << 30] {
            let b = plan_disk_tier_budget(total, slot);
            assert!(b.kv_bytes + b.kda_bytes <= total, "total={total}: {b:?}");
            assert_eq!(b.kda_bytes % slot, 0, "kda_bytes must be whole slots: {b:?}");
            if total >= 2 * slot {
                assert!(b.kda_bytes >= slot, "total={total} must fit at least 1 KDA snapshot");
                assert!(b.kv_bytes >= slot, "total={total} must leave room for KV");
            } else {
                assert_eq!(b.kda_bytes, 0);
            }
        }
        // 64 prompts and their replies leave about 270 snapshots and 230,000 tokens of KV.
        let b = plan_disk_tier_budget(64 << 30, slot);
        assert!(b.kda_bytes / slot >= 272 && b.kv_bytes >= 7308 * 230_000, "{b:?}");
    }

    #[test]
    fn kda_disk_cache_enforces_size_cap_lru_eviction_min_free_and_evicted_miss() {
        use crate::forward_device::capacity::{
            available_disk_bytes, touch_kda_file, write_kda_disk_bounded, KdaDiskPolicy,
        };
        let tmp = std::env::temp_dir().join(format!("glm53f-kda-disk-lru-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let kda_dir = tmp.join("kda");
        std::fs::create_dir_all(&kda_dir).unwrap();
        assert!(available_disk_bytes(&kda_dir).is_some_and(|a| a > 0));

        // 1. Cap of 2 files (using small 4096-byte synthetic blobs for fast deterministic LRU).
        let blob = vec![0x33u8; 4096];
        let cap2 = KdaDiskPolicy { dir: kda_dir.clone(), max_bytes: 2 * 4096, min_free_bytes: 0 };
        assert!(write_kda_disk_bounded(&cap2, 128, "h1", 0, &blob));
        std::thread::sleep(Duration::from_millis(20));
        assert!(write_kda_disk_bounded(&cap2, 256, "h2", 0, &blob));
        std::thread::sleep(Duration::from_millis(20));
        // Touch h1 so h2 becomes the LRU victim.
        touch_kda_file(&kda_dir.join("128_h1.kda"));
        std::thread::sleep(Duration::from_millis(20));
        assert!(write_kda_disk_bounded(&cap2, 384, "h3", 0, &blob));

        // h2 must have been evicted; h1 and h3 remain; total bytes <= 2 * 4096.
        assert!(kda_dir.join("128_h1.kda").exists(), "touched h1 must survive LRU eviction");
        assert!(!kda_dir.join("256_h2.kda").exists(), "untouched h2 must be evicted");
        assert!(kda_dir.join("384_h3.kda").exists(), "newly written h3 must exist");

        // 2. min_free_bytes floor exceeding filesystem free space refuses new writes and evicts old.
        let strict_free = KdaDiskPolicy {
            dir: kda_dir.clone(),
            max_bytes: 10 * 4096,
            min_free_bytes: u64::MAX / 2,
        };
        assert!(!write_kda_disk_bounded(&strict_free, 512, "h4", 0, &blob));
        assert!(!kda_dir.join("512_h4.kda").exists());
        assert!(!kda_dir.join("128_h1.kda").exists(), "evicted trying to satisfy min_free_bytes");
        assert!(!kda_dir.join("384_h3.kda").exists(), "evicted trying to satisfy min_free_bytes");

        // 3. Evicted file observed by KdaTierCache::load degrades cleanly to None (miss).
        let full_policy = KdaDiskPolicy {
            dir: kda_dir.clone(),
            max_bytes: crate::kda_state::TOTAL_BYTES_PER_SLOT as u64,
            min_free_bytes: 0,
        };
        let mut kt = KdaTierCache::new(0, Some(full_policy), 0);
        let payload = Arc::new(vec![0x77u8; crate::kda_state::TOTAL_BYTES_PER_SLOT]);
        kt.insert_arc(128, "evictme".into(), payload, true, |_| {});
        assert!(kt.has_disk_entry(128, "evictme"));
        // Simulate eviction by another rank between Step B and load.
        std::fs::remove_file(kda_dir.join("128_evictme.kda")).unwrap();
        assert!(kt.load(128, "evictme", |_| {}).is_none(), "evicted disk file must be treated as miss");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn the_gap_parts_show_what_took_time_and_start_over() {
        let mut gap = GapParts::default();
        assert!(gap.take().is_none());
        assert_eq!(gap.time(SNAPSHOT_LOAD, || std::thread::sleep(Duration::from_millis(2))), ());
        assert_eq!(gap.time(HASH, || 7), 7);
        let parts = gap.take().unwrap();
        assert!(parts["snapshot_load"].as_f64().unwrap() >= 2.0, "{parts}");
        assert!(gap.take().is_none());
    }

    #[test]
    fn streaming_prefix_kda_hashes_match_oneshot_sha256_bitwise() {
        let tokens: Vec<u32> = (0..64 * 128).map(|i| (i as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A).collect();
        let ks = vec![64, 1, 15, 2, 32, 3, 15, 48, 0, 999];
        for salt in [None, Some(""), Some("tenant-a"), Some("a-longer-cache-salt-that-crosses-64-byte-sha256-blocks-0123456789abcdef")] {
            let batched = compute_prefix_kda_hashes(salt, &tokens, &ks);
            assert_eq!(batched.len(), 7);
            for k in [1usize, 2, 3, 15, 32, 48, 64] {
                let expected = prefix_kda_hash(salt, &tokens[..k * 128]);
                assert_eq!(batched[&k], expected, "salt={salt:?} k={k}");
            }
        }
    }

    #[test]
    fn grammar_overlap_resolves_late_masks_defers_unrelated_and_handles_cancel_and_stop() {
        use crate::serve_scheduler::Limits;
        let limits = Limits { active_per_rank: 8, chunk_rows: 64, resident_tokens: 1024 };
        let mut sched = RankScheduler::new_with_mtp(limits, true).unwrap();
        let sampling = RequestSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 0 };
        for key in [10u64, 11, 12] {
            sched.submit_sampled(key, vec![1, 2, 3, 4], 32, Stops::none(), Some(sampling));
        }
        sched.admit();

        let neutral = Arc::new(SamplingExtras::default());
        let mk_mask = |v: u32| -> Arc<[u32]> { vec![v; MASK_WORDS].into() };
        let mut extras_state: HashMap<u64, ExtrasState> = [10u64, 11, 12]
            .into_iter()
            .map(|k| {
                (
                    k,
                    ExtrasState {
                        extras: neutral.clone(),
                        recorded: 0,
                        reset: false,
                        grammar: Some(GrammarState {
                            masks: None,
                            awaiting: Some(7),
                            in_constrained: false,
                            last_emit_epoch: Some(7),
                            awaiting_since_ns: 0,
                        }),
                    },
                )
            })
            .collect();

        // With overlap OFF, planning without masks fails.
        let mut pending = Vec::new();
        assert!(step_sampling(&sched, &mut extras_state, &neutral, 10, 100, 0, false, false, &mut pending).is_err());
        assert!(pending.is_empty());

        // With overlap ON, all three enqueue into `pending` with placeholder empty grammar.
        let mut step_vec = Vec::new();
        for (idx, key) in [10u64, 11, 12].into_iter().enumerate() {
            let id = 100 + idx as u32;
            let s = step_sampling(&sched, &mut extras_state, &neutral, key, id, idx as u32, false, true, &mut pending)
                .unwrap()
                .unwrap();
            assert!(s.extras.as_ref().unwrap().grammar.is_empty());
            step_vec.push((id, s));
        }
        assert_eq!(pending.len(), 3);

        // Inbound stream delivers: unrelated Mask(99), Mask(10, ep=7), Cancel(11), unrelated Cancel(88),
        // then Stop (interrupting remaining pending key 12 without deadlock).
        let mask10 = vec![mk_mask(0xAAAA_5555)];
        let mut frames = VecDeque::from(vec![
            Inbound::Mask { key: 99, epoch: 7, rows: vec![mk_mask(1)] },
            Inbound::Mask { key: 10, epoch: 7, rows: mask10.clone() },
            Inbound::Cancel { key: 11 },
            Inbound::Cancel { key: 88 },
            Inbound::Stop,
        ]);
        let mut deferred = VecDeque::new();
        let mut late_cancelled = Vec::new();
        let mut received_keys = Vec::new();
        wait_late_masks(
            || frames.pop_front().ok_or_else(|| error("eof")),
            &mut pending,
            &mut extras_state,
            &mut step_vec,
            &mut deferred,
            &mut late_cancelled,
            false,
            |k, _, _| received_keys.push(k),
        )
        .unwrap();

        assert!(pending.is_empty());
        assert_eq!(received_keys, vec![10]);
        assert_eq!(step_vec[0].1.extras.as_ref().unwrap().grammar, mask10);
        // Key 11 cancelled directly, key 12 cancelled by Stop — both left unmasked for finite GPU draw.
        assert_eq!(late_cancelled, vec![11, 12]);
        assert!(step_vec[1].1.extras.as_ref().unwrap().grammar.is_empty());
        assert!(step_vec[2].1.extras.as_ref().unwrap().grammar.is_empty());
        // The answered request waits no more. The cancelled ones still accept a mask the front
        // end sent before it saw the cancellation (the step loop refuses any other mask frame).
        assert_eq!(extras_state[&10].grammar.as_ref().unwrap().awaiting, None);
        for key in [11u64, 12] {
            assert_eq!(extras_state[&key].grammar.as_ref().unwrap().awaiting, Some(7));
        }
        // Deferred frames preserve exact FIFO order: Mask(99), Cancel(88), Stop.
        assert_eq!(deferred.len(), 3);
        assert!(matches!(deferred[0], Inbound::Mask { key: 99, epoch: 7, .. }));
        assert!(matches!(deferred[1], Inbound::Cancel { key: 88 }));
        assert!(matches!(deferred[2], Inbound::Stop));

        // Cancelling late_cancelled before complete_emitted suppresses deliveries and next_drafts.
        let plan = sched.plan(Phase::Extend).unwrap();
        for key in &late_cancelled {
            assert_eq!(sched.cancel(*key), Cancelled::Deferred);
        }
        let emitted = vec![vec![5u32]; plan.outputs.len()];
        let drafts = vec![vec![6u32; plan.drafts]; plan.outputs.len()];
        let deliveries = sched.complete_emitted(&plan, &emitted, Some(&drafts)).unwrap();
        assert_eq!(deliveries.len(), 1);
        assert_eq!(deliveries[0].key, 10);
        assert!(sched.next_drafts(10).is_some());
        assert!(sched.next_drafts(11).is_none());
        assert!(sched.next_drafts(12).is_none());
    }

    const MASK_EPOCH: u64 = 1;

    /// The front end computes a request's masks without looking at cancellations, so the mask of
    /// a request can follow its cancel (or the stop). Frames go through the step's wait and then
    /// through the step loop's own mask path, before the cancelled requests retire.
    fn mask_after_cancel(case: &str, frames: Vec<Inbound>, cancelled: Vec<u64>) {
        use crate::serve_scheduler::{Limits, Plan};
        let limits = Limits { active_per_rank: 8, chunk_rows: 64, resident_tokens: 1024 };
        let mut sched = RankScheduler::new_with_mtp(limits, true).unwrap();
        let sampling = RequestSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 0 };
        let neutral = Arc::new(SamplingExtras::default());
        let mut state = HashMap::new();
        for key in [10u64, 11] {
            sched.submit_sampled(key, vec![1, 2, 3, 4], 32, Stops::none(), Some(sampling));
            let grammar = GrammarState {
                masks: None,
                awaiting: Some(MASK_EPOCH),
                in_constrained: false,
                last_emit_epoch: None,
                awaiting_since_ns: 0,
            };
            state.insert(
                key,
                ExtrasState { extras: neutral.clone(), recorded: 0, reset: false, grammar: Some(grammar) },
            );
        }
        sched.admit();
        // Both prompts run (one a step); the masks of their next step are then awaited.
        let run = |sched: &mut RankScheduler, plan: &Plan| {
            let emitted = vec![vec![5u32]; plan.outputs.len()];
            let drafts = vec![vec![6u32; plan.drafts]; plan.outputs.len()];
            sched.complete_emitted(plan, &emitted, Some(&drafts)).unwrap();
        };
        for _ in 0..2 {
            let plan = sched.plan(Phase::Extend).unwrap();
            run(&mut sched, &plan);
        }
        let plan = sched.plan(Phase::Decode).unwrap();
        let (mut pending, mut step) = (Vec::new(), Vec::new());
        for (slot, &key) in plan.outputs.iter().enumerate() {
            let (id, slot) = (100 + slot as u32, slot as u32);
            let s = step_sampling(&sched, &mut state, &neutral, key, id, slot, false, true, &mut pending);
            step.push((id, s.unwrap().unwrap()));
        }
        assert_eq!(pending.len(), 2, "{case}");
        let mut channel = VecDeque::from(frames);
        let (mut deferred, mut late) = (VecDeque::new(), Vec::new());
        wait_late_masks(
            || channel.pop_front().ok_or_else(|| error("the wait outlived its frames")),
            &mut pending,
            &mut state,
            &mut step,
            &mut deferred,
            &mut late,
            false,
            |_, _, _| {},
        )
        .unwrap();
        assert_eq!(late, cancelled, "{case}");
        for &key in &late {
            assert_eq!(sched.cancel(key), Cancelled::Deferred, "{case}");
        }
        run(&mut sched, &plan);
        // The top of the next step: deferred frames first, then the channel.
        let mut masks = 0;
        for frame in deferred.into_iter().chain(channel) {
            match frame {
                Inbound::Mask { key, epoch, rows } => {
                    let taken = accept_mask(&mut state, &mut sched, key, epoch, rows);
                    assert!(taken.unwrap_or_else(|e| panic!("{case}: mask of {key}: {e}")).is_some(), "{case}");
                    masks += 1;
                }
                Inbound::Stop => assert_eq!(case, "stop"),
                _ => panic!("{case}: unexpected frame"),
            }
        }
        assert_eq!(masks, cancelled.len(), "{case}");
        // The cancelled requests retire right after; a mask that comes later still is dropped.
        let retired: Vec<u64> = sched.retire_finished_with_tokens().into_iter().map(|r| r.0).collect();
        assert_eq!(retired, cancelled, "{case}");
        for key in retired {
            state.remove(&key);
            let rows = vec![vec![1u32; MASK_WORDS].into()];
            assert!(accept_mask(&mut state, &mut sched, key, MASK_EPOCH, rows).unwrap().is_none(), "{case}");
        }
    }

    fn late_mask(key: u64) -> Inbound {
        Inbound::Mask { key, epoch: MASK_EPOCH, rows: vec![vec![1u32; MASK_WORDS].into()] }
    }

    /// The mask is read in the same wait: another request's is still pending.
    #[test]
    fn a_mask_after_the_cancel_in_the_same_wait_is_taken() {
        let frames = vec![Inbound::Cancel { key: 10 }, late_mask(10), late_mask(11)];
        mask_after_cancel("cancel, same wait", frames, vec![10]);
    }

    /// The wait ends with the cancel; the mask is read at the top of the next step.
    #[test]
    fn a_mask_after_the_cancel_in_the_next_step_is_taken() {
        let frames = vec![late_mask(11), Inbound::Cancel { key: 10 }, late_mask(10)];
        mask_after_cancel("cancel, next step", frames, vec![10]);
    }

    #[test]
    fn masks_after_the_stop_are_taken() {
        mask_after_cancel("stop", vec![Inbound::Stop, late_mask(10), late_mask(11)], vec![10, 11]);
    }

    #[test]
    fn reasoning_mask_classifier_distinguishes_thinking_and_constrained_rows() {
        let mut thinking = vec![u32::MAX; MASK_WORDS];
        // Blocking EOS tokens (>154,800) still classifies as thinking phase.
        thinking[154_820 / 32] &= !(1u32 << (154_820 % 32));
        thinking[154_827 / 32] &= !(1u32 << (154_827 % 32));
        assert!(is_reasoning_mask(&thinking));

        // An xgrammar JSON constraint disallows thousands of tokens across the vocab.
        let mut constrained = vec![0u32; MASK_WORDS];
        constrained[0] = 0xFFFF_FFFF;
        assert!(!is_reasoning_mask(&constrained));
    }

    #[test]
    fn prompt_boundary_positions_match_retirement_mirror_and_host_tier_hit() {
        // Non-straddling prompt: 8,200 tokens (shift=1 -> prompt_blocks = 64 -> pos 8,192).
        // Even if chunked prefill splits at 4,096 + 4,096 + 8, primary_pos=8192 is in chunk 2.
        let (p, prev) = prompt_boundary_positions(8200, 1);
        assert_eq!((p, prev), (8192, 8064));
        let mirror = select_kda_mirror_boundaries(8200, 8250, 1, None);
        assert!(mirror.contains(&64), "primary prompt boundary must be mirrored: {mirror:?}");
        assert!(mirror.contains(&63), "straddle predecessor must be mirrored: {mirror:?}");

        // Exact 16-token straddle: 10,000 - 9,984 = 16 <= 16 -> includes predecessor 9,856.
        assert_eq!(prompt_boundary_positions(10000, 1), (78 * 128, 77 * 128));
        // Far-from-boundary prompt: 10,050 tokens -> 10,050 - 9,984 = 66 > 16 -> no prev.
        assert_eq!(prompt_boundary_positions(10050, 1), (78 * 128, 0));

        // End-to-end KdaStatePool + KdaTierCache scenario requested by QA:
        // A prefills & pins prompt boundary -> other requests churn GPU pool -> A retires &
        // mirrors to host -> A's next turn hits A's prompt boundary in host tier even after
        // GPU eviction.
        let mut pool = crate::kda_state::KdaStatePool::new(40);
        pool.enable_prefix_cache(4);
        let _active_a = pool.allocate(1).unwrap();
        let snap_a = pool.record_prefix_snapshot(64).unwrap();
        pool.pin_prompt_snapshot(1, snap_a);
        for b in 200u32..230 {
            let _ = pool.record_prefix_snapshot(b).unwrap();
        }
        assert_eq!(pool.snapshot_for_block(64), Some(snap_a));
        // A retires: snapshot is present, so it mirrors cleanly to host tier.
        let prompt_a: Vec<u32> = (1..=8200).collect();
        let hashes = compute_prefix_kda_hashes(None, &prompt_a, &[64]);
        let hash_a = hashes[&64].clone();
        let mut tier = KdaTierCache::new(8, None, 0);
        tier.insert_arc(
            64 * 128,
            hash_a.clone(),
            Arc::new(vec![42u8; crate::kda_state::TOTAL_BYTES_PER_SLOT]),
            false,
            |_| {},
        );
        pool.release(1);
        // Even after A's GPU snapshot is later evicted, A's next turn hits the mirrored host snapshot.
        for b in 300u32..320 {
            let _ = pool.record_prefix_snapshot(b).unwrap();
        }
        assert_eq!(pool.snapshot_for_block(64), None);
        let mut prompt_a2 = prompt_a;
        prompt_a2.extend(9000..9300);
        let next_hashes = compute_prefix_kda_hashes(None, &prompt_a2, &[64]);
        assert_eq!(next_hashes[&64], hash_a);
        assert!(tier.has_host_or_disk(64 * 128, &hash_a));
        assert!(tier.load(64 * 128, &hash_a, |_| {}).is_some());
    }
}

#[cfg(test)]
#[path = "request_bounds_tests.rs"]
mod request_bounds_tests;
