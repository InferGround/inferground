//! Host scheduling for the fixed DSV41F closed-loop workload.

use crate::layer0::KV_ALLOCATION_PAGE;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::ops::Range;

const PREFILL_TOKEN_BUDGET: usize = 1024;
const PREFILL_ATTEMPT_INTERVAL: u64 = 70;
const PREFILL_ANY_ATTEMPT_INTERVAL: u64 = 100;
const OUTPUT_TOKENS: usize = 16;
pub(super) const G1024_OUTPUT_TOKENS: usize = 1024;
const GRAPH_BATCH_SIZE_INTERVAL: usize = 8;
/// Lazy long reservation: a request takes the rest of its reservation this many tokens before it
/// reaches the end of the short tier's (a verify step emits at most the draft depth plus one).
const KV_UPGRADE_MARGIN: usize = 256;

/// `DS41F_LAZY_LONG_KV` (dual geometry): `0` turns lazy long reservations off, so every request
/// reserves its whole prompt plus output at admission ([`DecodeScheduler::lazy_long_tokens`]).
/// On by default.
fn lazy_long_kv() -> bool {
    std::env::var("DS41F_LAZY_LONG_KV").as_deref() != Ok("0")
}
/// First YOCO consumer layer of DSV4.1 (`n_prefill_layer`); layers 20..39 are consumers.
pub(super) const YOCO_BOUNDARY_LAYER: usize = 20;
/// DeepInfer requires KEEP_TOKENS >= window (128) + MAX_BACKTRACKING_TOKENS (12).
const YOCO_MIN_KEEP: usize = 140;
/// The native prefill candidate builder (layer 20) needs a multiple of 8 rows.
const YOCO_TAIL_ROW_MULTIPLE: usize = 8;
/// Rows one tail dispatch may carry: each of them stores a DSpark target-layer feature, whose
/// buffer holds min(prefill budget, 8192) rows (`dspark_feature.rs`). Tails of `yoco_tail_rows`
/// stay far below (32 x 144); a tail moved down to a page boundary (`tail_from`, up to 271 rows)
/// can reach it.
const TAIL_DISPATCH_ROWS_MAX: usize = 8192;

/// Rows of the full tail dispatch for a keep count: the keep rectangle plus up to 7 rows
/// before it, so the dispatch row count is a multiple of 8. The extra rows run the consumer
/// layers attending only to themselves; no kept row reads them and the ring keeps only the
/// last 129 rows, so the kept rows see exactly DeepInfer's `keep`-row rectangle.
pub(super) fn yoco_tail_rows(keep: usize) -> usize {
    keep.next_multiple_of(YOCO_TAIL_ROW_MULTIPLE)
}

/// `DS41F_OSS_MAX_MODEL_LEN`: the context every engine is sized for (pages per slot,
/// RoPE tables, graph block-table width). Unset keeps the frozen sizing `prompt + output`
/// (9216 for the official 8192/1024 plan). A multiple of the 128-row KV page, at most the
/// admitted long-context tier ([`crate::layer0::CONTEXT_TIER_LIMIT`]).
pub(in crate::decode40) fn r11_max_model_len() -> Option<usize> {
    crate::layer0::max_model_len()
}

/// `DS41F_OSS_CHUNK_ALIGN`: the row alignment of a partial producer chunk.
/// Default 1024 (the proven alignment); a multiple of 128 lets a chunk start where a
/// 128-row prefix-cache page ends.
pub(in crate::decode40) fn r11_chunk_align() -> usize {
    static VALUE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| match std::env::var("DS41F_OSS_CHUNK_ALIGN").ok() {
        None => PREFILL_TOKEN_BUDGET,
        Some(text) => {
            let value: usize = text.parse().unwrap_or_else(|_| panic!("DS41F_OSS_CHUNK_ALIGN is not an integer: {text}"));
            assert!(value % 128 == 0 && (128..=PREFILL_TOKEN_BUDGET).contains(&value),
                "DS41F_OSS_CHUNK_ALIGN must be a multiple of 128 in 128..=1024, got {value}");
            value
        }
    })
}

/// Vision budget of one packed prefill dispatch (`DS41F_OSS_VISION_BUDGET_MS=<ms>`, default
/// [`VISION_BUDGET_MS`]; 0: no limit), in estimated vision-tower time: each image a dispatch meets
/// costs `a + b * rows^2` ms (`rows`: the image's prompt rows; `DS41F_OSS_VISION_COST=a,b`, default
/// [`VISION_COST`]). Every image that meets the dispatch's rows counts, also one an earlier dispatch
/// of the request met: the runner keeps those encodings (`ImageEncodings`) unless its cap is full,
/// and the scheduler does not see which, so it counts as if each had to run again. The first
/// request of a dispatch that brings an image is always taken whole, so a request over the budget
/// still runs, alone; after that, a request whose images would pass the budget waits for the next
/// dispatch (a producer chunk stops before the first image that does not fit, as vLLM schedules
/// the text before an encoder input its budget cannot take). Without it a dispatch took every
/// queued image its row budget allowed: after a backlog, 15 images on one rank took 76.7 s in the
/// tower while the other ranks waited at DeepGEMM's 60 s barrier.
fn r11_vision_budget() -> (f64, f64, f64) {
    static VALUE: std::sync::OnceLock<(f64, f64, f64)> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| {
        let ms = match std::env::var("DS41F_OSS_VISION_BUDGET_MS").ok() {
            None => VISION_BUDGET_MS,
            Some(text) => text.trim().parse::<f64>().ok().filter(|ms| *ms >= 0.0)
                .unwrap_or_else(|| panic!("DS41F_OSS_VISION_BUDGET_MS must be a non-negative number of ms, got {text}")),
        };
        let (a, b) = match std::env::var("DS41F_OSS_VISION_COST").ok() {
            None => VISION_COST,
            Some(text) => {
                let parts: Vec<f64> = text.split(',').map(|part| part.trim().parse::<f64>()
                    .unwrap_or_else(|_| panic!("DS41F_OSS_VISION_COST must be a,b (ms, ms per row^2), got {text}"))).collect();
                assert!(parts.len() == 2 && parts.iter().all(|x| *x >= 0.0), "DS41F_OSS_VISION_COST must be a,b >= 0, got {text}");
                (parts[0], parts[1])
            }
        };
        (ms, a, b)
    })
}

/// The default vision budget per packed dispatch, ms of estimated tower time: an interim third of
/// DeepGEMM's 60 s barrier, for the tower as it is (to be re-derived with [`VISION_COST`] once the
/// tower's attention is a fused kernel, toward a few hundred ms).
const VISION_BUDGET_MS: f64 = 20_000.0;

/// The tower's time per image on 8x B200 as `a + b * rows^2` ms, fitted to 494 encodings of a
/// mixed MMMU load (`rows`: the image's prompt rows, 182..1017): 516 ms fixed (the tower's set-up
/// per image) and 6.25 us per row^2 (its unfused attention).
const VISION_COST: (f64, f64) = (516.0, 0.00625);

/// Short-prompt tails (`DS41F_OSS_SHORT_PROMPT_TAIL=1`, default off): admit prompts no longer
/// than the YOCO tail and run each whole as its tail dispatch.
pub(in crate::decode40) fn r11_short_prompt_tail() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_OSS_SHORT_PROMPT_TAIL").as_deref() == Ok("1"))
}

/// Mixed loads (`DS41F_OSS_SHORT_PROMPT_MAX=<rows>`, default 0: off; needs
/// `DS41F_OSS_SHORT_PROMPT_TAIL=1`): a prompt longer than the tail but at most this long runs
/// whole as one tail dispatch (all 40 layers, the consumer layers still seeing only the keep
/// rectangle), as DeepInfer's YOCO compact prefill runs a prompt in one forward, instead of a
/// producer chunk and a tail in two group dispatches. At most `TAIL_DISPATCH_ROWS_MAX`.
pub(in crate::decode40) fn r11_short_prompt_max() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("DS41F_OSS_SHORT_PROMPT_MAX").ok()
            .map(|text| text.trim().parse::<usize>().ok().filter(|&rows| rows <= TAIL_DISPATCH_ROWS_MAX)
                .unwrap_or_else(|| panic!("DS41F_OSS_SHORT_PROMPT_MAX must be a row count of at most {TAIL_DISPATCH_ROWS_MAX}")))
            .unwrap_or(0)
    })
}

/// Producer after tail (`DS41F_OSS_PRODUCER_AFTER_TAIL=1`, default off; packed prefill): right
/// after a tail dispatch a prefill round extends once with a producer dispatch when some rank
/// still has producer work, so a prompt the tail-first election skipped starts in this round
/// instead of waiting for the next 70-step vote. DeepInfer takes every waiting prompt in the one
/// forward of a round, so none is left behind. On a uniform load (every rank with producer work
/// after each tail) the dispatch sequence is the same as without it.
pub(in crate::decode40) fn r11_producer_after_tail() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_OSS_PRODUCER_AFTER_TAIL").as_deref() == Ok("1"))
}

/// Prefill vote intervals (`DS41F_OSS_PREFILL_INTERVAL=<steps>`, default 70;
/// `DS41F_OSS_PREFILL_ANY_INTERVAL=<steps>`, default 100): the decode steps between prefill votes,
/// All and Any (DeepInfer's `prefill_attempt_interval` / `prefill_any_attempt_interval`, 70 /
/// 100). A shorter All interval starts prefill rounds more often: a request waits less for its
/// round (perf.mix: the closed-loop client's new requests arrive early in a round because short
/// outputs finish within about 23 decode steps) at the cost of more prefill dispatches. Every rank
/// reads the same environment, so the votes stay group-wide. Outputs do not depend on it (the
/// deterministic backend gives the same tokens whatever the batch).
fn r11_prefill_intervals() -> (u64, u64) {
    static VALUES: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *VALUES.get_or_init(|| {
        let read = |name: &str, default: u64| {
            std::env::var(name).ok()
                .map(|text| text.trim().parse::<u64>().ok().filter(|&steps| (1..=1000).contains(&steps))
                    .unwrap_or_else(|| panic!("{name} must be a decode step count in 1..=1000")))
                .unwrap_or(default)
        };
        (read("DS41F_OSS_PREFILL_INTERVAL", PREFILL_ATTEMPT_INTERVAL),
         read("DS41F_OSS_PREFILL_ANY_INTERVAL", PREFILL_ANY_ATTEMPT_INTERVAL))
    })
}

/// Event-driven refill (`DS41F_OSS_REFILL_SLOTS=<T>`, default 0: off; packed prefill): between the
/// prefill votes, a rank with at least T free slots and a ready tail at the head of its queue asks
/// for a tail-only prefill round instead of leaving the slots empty until the next 70-step vote (the
/// admission diagnostics: 23-28% of the slots empty between rounds while requests wait). The ask is
/// a bit on the step's decode-round vote (`GroupVotes::offer_refill`), not a vote round of its own,
/// so the group starts the round at the next step boundary after it (one decode step later), and a
/// step costs the same vote rounds as with the switch off. Such a round keeps `decode_step`
/// running, so the regular votes (and the producer work and producer-after-tail extension they
/// bring) come on time; a rank whose queue head still needs its producer rows does not ask, so
/// short prompts do not overtake a longer one (unless `DS41F_OSS_REFILL_OVERTAKE=1`).
fn r11_refill_slots() -> usize {
    static SLOTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SLOTS.get_or_init(|| {
        std::env::var("DS41F_OSS_REFILL_SLOTS").ok()
            .map(|text| text.trim().parse::<usize>().ok().filter(|&slots| slots <= 192)
                .unwrap_or_else(|| panic!("DS41F_OSS_REFILL_SLOTS must be a slot count of at most 192")))
            .unwrap_or(0)
    })
}

/// Refill overtake (`DS41F_OSS_REFILL_OVERTAKE=1`, default 0: off; with `DS41F_OSS_REFILL_SLOTS` and
/// short-prompt tails): a refill no longer needs a ready tail at the queue head. On a mixed load
/// the head is nearly always a prompt that still needs its producer rows, which start only at the
/// regular votes, so the head rule blocks every refill (a mixed-load soak on 8x B200: the same
/// prefill rounds with T=8 or T=4 as without, while 69% of the verify steps had 8 or more free
/// slots and short prompts waiting). With overtake a rank asks when some unstarted ready tail can
/// take a slot and its free slots, less the slots its next producer dispatch would take
/// (`producer_reserve`), are at least T; the refill round starts ready tails only up to that
/// reserve, so the prompts it overtakes still find their slots at the next vote, where their
/// producer rows would start anyway.
fn r11_refill_overtake() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("DS41F_OSS_REFILL_OVERTAKE").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(_) => panic!("DS41F_OSS_REFILL_OVERTAKE must be 0 or 1"),
    })
}

/// Producer slot reserve (`DS41F_OSS_PRODUCER_SLOT_RESERVE=1`, default 0: off; with short-prompt
/// tails): a tail dispatch starts a ready tail only while the free slots left after it cover the
/// unstarted prompts ahead of it in waiting order that still need producer rows (those whose rows
/// start within one packed producer dispatch). Without it the tails-first election hands every
/// free slot to the short prompts of a round, and the producer dispatch after it (the
/// producer-after-tail extension or the next vote) finds none: on a mixed-load soak the prompts
/// longer than 2,048 tokens (2% of the requests) waited 50-53 s for their first token against
/// 0.82 s for the rest, piled up about 15 per rank at the queue heads, and so blocked every
/// event-driven refill. The reserved slots go to the producer dispatch of the same round (the
/// producer-after-tail extension); a ready tail at the head of the queue never waits for one.
fn r11_producer_slot_reserve() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("DS41F_OSS_PRODUCER_SLOT_RESERVE").as_deref() {
        Err(_) | Ok("0") => false,
        Ok("1") => true,
        Ok(_) => panic!("DS41F_OSS_PRODUCER_SLOT_RESERVE must be 0 or 1"),
    })
}

/// Diagnostics (`DS41F_DIAG_ADMISSION=1`, default off; read only): the serving step log appends
/// [`DecodeScheduler::admission_diag`] for every planned dispatch, so a run can tell whether free
/// slots wait for the next prefill round or a round comes and cannot admit (slots, KV budget,
/// the elected kind, the row budget).
#[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
pub(in crate::decode40) fn diag_admission() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_DIAG_ADMISSION").as_deref() == Ok("1"))
}

/// DSpark draft length (`DS41F_R11_NEXTN`, 0 = off, 5 = DeepInfer's fixed 5).
/// As in DeepInfer's cache engine it sizes the SWA ring (window + max(nextn + 1, 1) = 129
/// or 134) and the ratio-2 compressor state ring (ratio + backtracking - 1 = 2 or 7).
pub(super) fn r11_nextn() -> usize {
    static NEXTN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NEXTN.get_or_init(|| match std::env::var("DS41F_R11_NEXTN").as_deref() {
        Err(_) | Ok("0") => 0,
        Ok("5") => 5,
        Ok(other) => panic!("DS41F_R11_NEXTN must be 0 or 5, got {other}"),
    })
}

pub(super) fn r11_backtracking() -> usize {
    r11_nextn() + 1
}

pub(super) fn r11_swa_ring() -> usize {
    128 + r11_backtracking()
}

pub(super) fn r11_compressor_state_ring() -> usize {
    2 + r11_backtracking() - 1
}

/// DeepInfer's prefill budget (`DS41F_R11_PREFILL_BUDGET_TOKENS`,
/// e.g. 65536) lets one engine step prefill whole prompts. The Rust forward keeps 1024-row
/// dispatches, so an elected prefill round continues dispatch after dispatch, with ANY
/// semantics, until no rank has prompt work or the round reaches budget / 1024 dispatches,
/// before decode resumes. Returns the dispatch limit; 0 = off (one dispatch per round).
pub(super) fn r11_prefill_round_dispatches() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| std::env::var("DS41F_R11_PREFILL_BUDGET_TOKENS").ok()
        .and_then(|text| text.parse::<usize>().ok())
        .map_or(0, |tokens| tokens / PREFILL_TOKEN_BUDGET))
}

/// DeepInfer's packed prefill (`DS41F_R11_PACKED_PREFILL=1`, needs YOCO and
/// `DS41F_R11_PREFILL_BUDGET_TOKENS`). A DeepInfer prefill step carries up to `budget` prompt
/// tokens of several requests and compacts each finishing request's kept rows inside the same
/// forward. Here a step is one producer dispatch (the producer rows of up to `budget` prompt
/// tokens, counting the tail rows of every request whose producer part completes) followed by
/// one tail dispatch packing those requests' tails. Returns the budget; 0 = off.
/// Eager prefill (`DS41F_R12_PREFILL_EAGER=1`, full mode): the bits of a rank's eager prefill vote
/// (`DecodeScheduler::eager_bits`), OR-reduced over the group.
pub(super) const EAGER_FULL: u8 = 1;
pub(super) const EAGER_HOLDS: u8 = 2;

/// Eager prefill: when prefill may run off the 70 / 100-step cadence (packed prefill only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillEager {
    Off,
    /// `DS41F_R12_PREFILL_EAGER=idle`: an idle group prefills at once; otherwise the cadence.
    Idle,
    /// `DS41F_R12_PREFILL_EAGER=1`: also a whole round as soon as every rank whose queue fills
    /// a producer dispatch can start one; this replaces the 70-step All vote.
    Full,
}

/// Read once at construction (tests set the mode directly).
fn r12_prefill_eager() -> PrefillEager {
    match std::env::var("DS41F_R12_PREFILL_EAGER").as_deref() {
        Ok("1") | Ok("full") => PrefillEager::Full,
        Ok("idle") => PrefillEager::Idle,
        _ => PrefillEager::Off,
    }
}

/// Packed prefill rows of a dispatch on the short geometry (the process tier's without
/// `layer0::dual_geometry`); 0 when packed prefill is off.
pub(super) fn r11_packed_prefill_budget() -> usize {
    packed_prefill_budget_of(crate::layer0::Geometry::Short)
}

/// Packed prefill rows of a dispatch on `geometry`; 0 when packed prefill is off.
pub(super) fn packed_prefill_budget_of(geometry: crate::layer0::Geometry) -> usize {
    let capacity = crate::layer0::r11_prefill_capacity();
    if std::env::var("DS41F_R11_PACKED_PREFILL").as_deref() == Ok("1") {
        capacity.min(packed_budget_cap(geometry.limit()))
    } else {
        0
    }
}

/// The long prompt rows `DS41F_LONG_PREFILL_INTERVAL` counts its decode steps per, as
/// DeepSeek-V4-Pro's `long_prefill_interval` (decode steps per 2,048 rows of a long prompt).
const LONG_INTERVAL_ROWS: usize = 2048;

/// `DS41F_LONG_PREFILL_INTERVAL` (dual geometry): decode steps per 2,048 rows of a long prompt's
/// prefill while requests decode, in DeepSeek-V4-Pro's unit; default 1, the same pace as Pro's long
/// block wait of 4 decode passes after each 8,192-row long block. 0: no wait.
fn long_prefill_interval_setting() -> u64 {
    std::env::var("DS41F_LONG_PREFILL_INTERVAL").ok()
        .map(|text| text.parse().unwrap_or_else(|_| panic!("DS41F_LONG_PREFILL_INTERVAL is not an integer: {text}")))
        .unwrap_or(1)
}

/// Decode steps a long prompt's next chunk of `long_rows` rows waits while requests decode: the
/// setting per 2,048 rows, rounded up (the 1M tier's 2,048-row chunks: 1 step at the default;
/// the 128K tier's 16,384 rows: 8).
fn long_prefill_interval(long_rows: usize) -> u64 {
    long_interval_of(long_prefill_interval_setting(), long_rows)
}

/// [`long_prefill_interval`] for a setting of `per_rows` decode steps per 2,048 rows (0 only for no
/// wait or no long chunks).
fn long_interval_of(per_rows: u64, long_rows: usize) -> u64 {
    (per_rows * long_rows as u64).div_ceil(LONG_INTERVAL_ROWS as u64)
}

/// Long context: the rows of one packed dispatch whose index logits plane (rows x the context
/// limit, bf16) is no larger than the 32K tier's at the full 65536-row budget (4.3 GB), in
/// 1024-row units: no cap at 16K or 32K, 16384 rows at 128K, 2048 at 1M (65536 rows would
/// need 17 GB and 137 GB). The plane's consumers address it in 64 bits (DeepGEMM's logits rows,
/// DeepSelect's input stride, the candidate kernels), so this bounds memory, not overflow.
/// DeepInfer chunks the same plane by query rows inside the indexer.
pub(super) fn packed_budget_cap(context: usize) -> usize {
    const PLANE_ELEMENTS: usize = 65536 * (32768 + 16);
    let unit = crate::layer0::ENGINE_MAX_TOKENS;
    (PLANE_ELEMENTS / context.max(1)) / unit * unit
}

/// Bucketed verify graphs (`DS41F_R11_VERIFY_BUCKETS=1`). DeepInfer captures one
/// decode graph per batch-size bucket (`DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=8`: 1, 2,
/// 4, 8, 16, 24 and 32 requests); a verify step replays the smallest bucket whose rows
/// (requests x (nextn + 1)) hold its rows. Empty when off: one 192-row graph.
pub(super) fn r11_verify_buckets() -> &'static [usize] {
    static BUCKETS: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    BUCKETS.get_or_init(|| {
        if std::env::var("DS41F_R11_VERIFY_BUCKETS").as_deref() != Ok("1") || r11_nextn() == 0 {
            return Vec::new();
        }
        [1, 2, 4, 8, 16, 24, 32].iter().map(|requests| requests * (r11_nextn() + 1)).collect()
    })
}

/// The kind of one packed prefill dispatch, elected across the DP8 group (tails first:
/// any rank with a ready tail makes the dispatch a tail dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillKind {
    Producer,
    Tail,
}

/// Continuous batching (`DS41F_R11_CONTINUOUS=1`). Decode runs at any local
/// width by replaying the full-width graph with duplicate rows, ranks with and without rows
/// decode in the same step, a rank without prompt work joins an elected prefill with a
/// placeholder prefill, and the YOCO dispatch kind is elected across ranks. Off by default.
pub(super) fn r11_continuous() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_CONTINUOUS").as_deref() == Ok("1"))
}

/// DeepInfer's compact YOCO prefill truncation. `DS41F_R11_YOCO_KEEP=k` makes each prompt's
/// last `k` rows the only rows that run the consumer layers; unset or 0 is off (every prompt
/// row runs all 40 layers). Read once per process; any other value is a startup error.
pub(super) fn r11_yoco_keep() -> Result<usize, String> {
    static KEEP: std::sync::OnceLock<Result<usize, String>> = std::sync::OnceLock::new();
    KEEP.get_or_init(|| match std::env::var("DS41F_R11_YOCO_KEEP") {
        Err(_) => Ok(0),
        Ok(text) => match text.parse::<usize>() {
            Ok(0) => Ok(0),
            Ok(keep) if keep >= YOCO_MIN_KEEP && yoco_tail_rows(keep) <= PREFILL_TOKEN_BUDGET && keep % 2 == 0 => Ok(keep),
            _ => Err(format!("DS41F_R11_YOCO_KEEP must be 0 or an even count in {YOCO_MIN_KEEP}..={PREFILL_TOKEN_BUDGET}")),
        },
    }).clone()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillVote {
    All,
    Any,
}

impl PrefillVote {
    /// Resolve the first collective using the count of ranks voting for prefill.
    pub(super) fn elects_prefill(self, willing_ranks: usize, group_size: usize) -> bool {
        match self {
            Self::All => willing_ranks == group_size,
            Self::Any => willing_ranks != 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    Prefill,
    Decode,
}

impl Phase {
    /// Resolve the second collective using whether any rank scheduled prompt work.
    pub(super) fn after_prefill_votes(prefill_elected: bool, any_scheduled: bool) -> Self {
        if prefill_elected && any_scheduled {
            Self::Prefill
        } else {
            Self::Decode
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PrefillRow {
    pub(super) request: usize,
    pub(super) slot: usize,
    pub(super) tokens: Range<usize>,
    pub(super) finishes_prompt: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct DecodeRow {
    pub(super) request: usize,
    pub(super) slot: usize,
    /// Absolute position of the input token for this decode row.
    pub(super) position: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Work {
    Prefill(Vec<PrefillRow>),
    Decode {
        rows: Vec<DecodeRow>,
        /// Upper bucket for real rows. A rank with no rows runs one placeholder.
        graph_bucket: usize,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Dispatch {
    step: u64,
    at_or_below_cache_watermark: bool,
    pub(super) work: Work,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Finished {
    pub(super) request: usize,
    pub(super) slot: usize,
}

struct Waiting {
    request: usize,
    prompt_tokens: usize,
    output_tokens: usize,
    prefetched: usize,
    slot: Option<usize>,
    /// The prompt rows of each image (its whole span, special rows included).
    images: Vec<Range<usize>>,
    /// Prefix cache (snapshot point): a producer chunk of this request ends here
    /// (128-aligned, before its tail), the point the caller snapshots after that dispatch.
    snapshot_point: Option<usize>,
    /// Prefix cache: the producer rows end at this page boundary below `prompt - tail` (the
    /// deepest snapshot point, or a hit there), so the tail dispatch takes `[tail_from, prompt)`
    /// and the snapshot needs no producer chunk of its own (`submit_cached`).
    tail_from: Option<usize>,
}

/// What [`DecodeScheduler::abort`] did with a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::decode40) enum Aborted {
    /// Not waiting and not running (already finished, or never submitted).
    Unknown,
    /// Removed from the waiting queue. `Some(slot)`: it held that slot with a
    /// partial prefill, which the caller forgets (`PackedPrefillProgress::forget`).
    Waiting(Option<usize>),
    /// Running in this slot: it is planned no more, and the next decode commit
    /// releases the slot as for any finished request.
    Running(usize),
}

/// The KV chunk budget of a long-context tier. Every paged buffer (each source
/// layer's main pages and index-K pages) keeps a contiguous virtual range per slot; physical
/// memory is a pool of `chunks` chunks of `chunk_bytes`, mapped into a slot's ranges for the
/// request it holds. The scheduler only keeps the account: a request holds
/// [`KvBudget::need`] chunks from the plan that gives it a slot until the decode commit that
/// retires the slot, so aborts and retirements need no bookkeeping of their own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::decode40) struct KvBudget {
    pub chunk_bytes: usize,
    /// Bytes of one 128-token allocation page in every paged buffer.
    pub page_bytes: Vec<usize>,
    pub chunks: usize,
    /// Rows a request may write past its prompt and output (the draft lookahead).
    pub lookahead: usize,
    /// The engine's per-slot context capacity.
    pub max_context: usize,
}

impl KvBudget {
    /// Chunks a request of `tokens` (prompt + output) may map: its pages in every buffer,
    /// each buffer's share rounded up to whole chunks plus one for an unaligned start.
    pub(in crate::decode40) fn need(&self, tokens: usize) -> usize {
        let pages = (tokens + self.lookahead).min(self.max_context).div_ceil(KV_ALLOCATION_PAGE);
        // A slot's range starts wherever `slot * pages_per_slot` puts it, so its pages may
        // touch one more chunk than their bytes fill (a chunk shared with the neighbouring slot
        // is mapped once and counted by both: the account never undercounts the mapping).
        self.page_bytes.iter().map(|&bytes| (pages * bytes).div_ceil(self.chunk_bytes) + 1).sum()
    }

    /// The longest request (prompt + output tokens) that `chunks` free chunks admit.
    pub(in crate::decode40) fn tokens_for(&self, chunks: usize) -> usize {
        let (mut low, mut high) = (0, self.max_context.saturating_sub(self.lookahead));
        while low < high {
            let mid = (low + high).div_ceil(2);
            if self.need(mid) <= chunks { low = mid } else { high = mid - 1 }
        }
        low
    }
}

/// The scheduler's KV account, for admission control in the serving layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) struct KvCapacity {
    pub chunks: usize,
    pub free_chunks: usize,
    /// The longest request (prompt + output tokens) the free chunks admit now.
    pub free_tokens: usize,
}

/// Free slots handed to requests that start in one plan, within the KV budget. Without a
/// budget every free slot is granted, as before.
struct SlotGrant<I: Iterator<Item = usize>> {
    free: I,
    chunks_left: Option<usize>,
}

impl<I: Iterator<Item = usize>> SlotGrant<I> {
    fn take(&mut self, need: usize) -> Option<usize> {
        if self.chunks_left.is_some_and(|left| left < need) {
            return None;
        }
        let slot = self.free.next()?;
        if let Some(left) = &mut self.chunks_left {
            *left -= need;
        }
        Some(slot)
    }
}

struct Running {
    request: usize,
    prompt_tokens: usize,
    ready_tokens: usize,
    output_tokens: usize,
    /// Prompt + output tokens the KV account holds for it: all of them, or the short tier's
    /// length until an upgrade ([`DecodeScheduler::grant_upgrades`]). The decode plan skips the
    /// request while it has no room left (`prompt + ready > reserved`).
    reserved_tokens: usize,
    /// It found the arena short of its upgrade once (logged once).
    upgrade_waited: bool,
}

impl Running {
    fn finished(&self) -> bool {
        self.ready_tokens == self.output_tokens
    }
}

pub(super) struct DecodeScheduler {
    waiting: VecDeque<Waiting>,
    running: Vec<Option<Running>>,
    graph_buckets: Vec<usize>,
    step: u64,
    decode_step: u64,
    output_tokens: usize,
    /// YOCO keep: trailing rows per prompt that run the consumer layers; 0 = off.
    yoco_keep: usize,
    /// `DS41F_OSS_MAX_MODEL_LEN`, `DS41F_OSS_SHORT_PROMPT_TAIL`, `DS41F_OSS_CHUNK_ALIGN`,
    /// read once at construction (tests set them directly).
    max_model_len: Option<usize>,
    short_prompt_tail: bool,
    /// `r11_short_prompt_max`: prompts up to this length run as one tail dispatch (0: off).
    short_prompt_max: usize,
    chunk_align: usize,
    /// [`r11_vision_budget`]: the budget (ms, 0: none) and the cost model `a + b * rows^2`.
    vision_budget: (f64, f64, f64),
    /// Cache-hit check: this cycle's forced producer cut (`DS41F_OSS_SPLIT_AT`), if any.
    split_at: Option<usize>,
    /// Consecutive prefill dispatches of the current round (identical on every rank:
    /// all ranks take part in every dispatch, real or placeholder).
    prefill_streak: usize,
    prefill_round_limit: usize,
    /// Packed prefill budget in prompt tokens; 0 = off (1024-row dispatches).
    packed_budget: usize,
    /// The elected kind of the prefill dispatch being planned (cleared on commit).
    prefill_kind: Option<PrefillKind>,
    /// The last committed prefill dispatch was a producer dispatch, so the next vote
    /// is ANY: the tails it made ready run before decode resumes.
    last_prefill_producer: bool,
    /// Producer after tail (`r11_producer_after_tail`): the switch; the last committed prefill
    /// dispatch was a tail dispatch; this round (the prefill dispatches since the last decode
    /// step) already used its one extension vote. All three are identical on every rank.
    producer_after_tail: bool,
    last_prefill_tail: bool,
    round_extended: bool,
    /// `r11_prefill_intervals`: decode steps between All votes and between Any votes.
    prefill_interval: u64,
    prefill_any_interval: u64,
    /// Event-driven refill (`r11_refill_slots`): the free-slot threshold (0: off), and whether the
    /// prefill dispatch being planned is such a round (its commit keeps `decode_step`).
    refill_slots: usize,
    refill_round: bool,
    /// Refill overtake (`r11_refill_overtake`).
    refill_overtake: bool,
    /// Producer slot reserve (`r11_producer_slot_reserve`).
    producer_slot_reserve: bool,
    /// Eager prefill: `DS41F_R12_PREFILL_EAGER` (applies with packed prefill only).
    prefill_eager: PrefillEager,
    /// The long-context tier's KV chunk budget; `None` keeps static slots.
    kv_budget: Option<KvBudget>,
    /// Dual geometry (`layer0::dual_geometry`): prompts longer than `long_threshold` tokens run
    /// their chunks alone on the long geometry, at most `long_budget` rows each; both 0 = off.
    long_threshold: usize,
    long_budget: usize,
    /// Decode steps a long chunk waits while requests decode, and decode steps since the last.
    long_prefill_interval: u64,
    decode_since_long: u64,
    /// Serving: some rank still had a long prompt to prefill after the last prefill dispatch
    /// (`set_group_long_active`, the same on every rank). Then a prefill vote comes every
    /// `long_prefill_interval` decode steps instead of the 70 / 100-step cadence, so the long prompt
    /// gets a chunk each time it has waited (`prefill_vote`).
    group_long_active: bool,
    /// The last decode vote found no rank with decode rows (`set_group_decode_idle`; true until
    /// the first). A prefill dispatch runs on every rank, so a long chunk runs back to back only
    /// while the whole group is idle, not just this rank.
    group_decode_idle: bool,
    /// Lazy long reservation ([`Self::lazy_long_tokens`]): the short tier's length (0 = off, as
    /// without dual geometry), and whether the KV budget admits it (`set_kv_budget`).
    short_reserve_tokens: usize,
    lazy_long: bool,
}

impl DecodeScheduler {
    pub(super) fn new(width: usize) -> Result<Self, String> {
        Self::with_output_tokens(width, OUTPUT_TOKENS)
    }

    pub(super) fn new_g1024() -> Result<Self, String> {
        Self::with_output_tokens(32, G1024_OUTPUT_TOKENS)
    }

    /// G1024 output length at another rank-local width (the batch-invariance checks use 8).
    pub(super) fn new_g1024_width(width: usize) -> Result<Self, String> {
        Self::with_output_tokens(width, G1024_OUTPUT_TOKENS)
    }

    fn with_output_tokens(width: usize, output_tokens: usize) -> Result<Self, String> {
        if !matches!(width, 1 | 8 | 32 | 192) {
            return Err("Closed-loop scheduler requires rank-local width 1, 8, or 32".into());
        }
        let interval = GRAPH_BATCH_SIZE_INTERVAL.min(width);
        let mut graph_buckets = Vec::new();
        let mut power = 1;
        while power < interval {
            graph_buckets.push(power);
            power *= 2;
        }
        graph_buckets.extend((interval..width).step_by(interval));
        graph_buckets.push(width);
        let yoco_keep = r11_yoco_keep()?;
        let packed_budget = r11_packed_prefill_budget();
        if packed_budget != 0 && (yoco_keep == 0 || !r11_continuous()) {
            return Err("DS41F_R11_PACKED_PREFILL needs YOCO truncation and continuous batching".into());
        }
        Ok(Self {
            waiting: VecDeque::new(),
            running: (0..width).map(|_| None).collect(),
            graph_buckets,
            step: 0,
            decode_step: 0,
            output_tokens,
            yoco_keep,
            max_model_len: r11_max_model_len(),
            short_prompt_tail: r11_short_prompt_tail(),
            short_prompt_max: r11_short_prompt_max(),
            chunk_align: r11_chunk_align(),
            vision_budget: r11_vision_budget(),
            split_at: None,
            prefill_streak: 0,
            prefill_round_limit: r11_prefill_round_dispatches(),
            packed_budget,
            prefill_kind: None,
            last_prefill_producer: false,
            producer_after_tail: r11_producer_after_tail(),
            last_prefill_tail: false,
            round_extended: false,
            prefill_interval: r11_prefill_intervals().0,
            prefill_any_interval: r11_prefill_intervals().1,
            refill_slots: r11_refill_slots(),
            refill_round: false,
            refill_overtake: r11_refill_overtake(),
            producer_slot_reserve: r11_producer_slot_reserve(),
            prefill_eager: r12_prefill_eager(),
            kv_budget: None,
            long_threshold: if packed_budget != 0 && crate::layer0::dual_geometry() {
                crate::layer0::Geometry::Short.limit()
            } else {
                0
            },
            long_budget: if packed_budget != 0 && crate::layer0::dual_geometry() {
                packed_prefill_budget_of(crate::layer0::Geometry::Long)
            } else {
                0
            },
            long_prefill_interval: if packed_budget != 0 && crate::layer0::dual_geometry() {
                long_prefill_interval(packed_prefill_budget_of(crate::layer0::Geometry::Long))
            } else {
                0
            },
            decode_since_long: 0,
            group_long_active: false,
            group_decode_idle: true,
            short_reserve_tokens: if packed_budget != 0 && crate::layer0::dual_geometry() {
                crate::layer0::Geometry::Short.tier().max_model_len
            } else {
                0
            },
            lazy_long: false,
        })
        .inspect(|scheduler| {
            if scheduler.long_budget != 0 {
                static LOG: std::sync::Once = std::sync::Once::new();
                LOG.call_once(|| eprintln!(
                    "DS41F-DUAL-GEOMETRY short_limit={} long_limit={} short_packed_rows={} long_packed_rows={} \
                     long_prefill_interval={} (per 2048 rows: {})",
                    crate::layer0::Geometry::Short.limit(), crate::layer0::Geometry::Long.limit(),
                    scheduler.packed_budget, scheduler.long_budget, scheduler.long_prefill_interval,
                    long_prefill_interval_setting(),
                ));
            }
        })
    }

    /// The group's last decode vote: whether no rank had decode rows (the serving loop and the
    /// closed loop pass it on after each decode vote; a prefill dispatch leaves it as it was).
    pub(in crate::decode40) fn set_group_decode_idle(&mut self, idle: bool) {
        self.group_decode_idle = idle;
    }

    /// Serving: whether some rank still has a long prompt to prefill, from the vote after each
    /// prefill dispatch (`Vote::PrefillLong`), or false once a long-paced prefill vote found no rank
    /// with waiting work (`next_phase`).
    pub(in crate::decode40) fn set_group_long_active(&mut self, active: bool) {
        self.group_long_active = active;
    }

    /// This rank's bit for `Vote::PrefillLong`: a long prompt waits whose prefill goes on after this
    /// dispatch of `rows` (none of them finishes its prompt).
    pub(in crate::decode40) fn long_pending_after(&self, rows: &[PrefillRow]) -> bool {
        self.waiting.iter().any(|item| {
            self.is_long(item) && !rows.iter().any(|row| row.request == item.request && row.finishes_prompt)
        })
    }

    /// Long prefill pacing applies: dual geometry with a wait (process-wide, the same on every rank).
    pub(in crate::decode40) fn long_pacing(&self) -> bool {
        self.long_budget != 0 && self.long_prefill_interval != 0 && self.packed()
    }

    /// The prefill vote of this step is the long pacing's (some rank has a long prompt to prefill
    /// and the group has decoded `long_prefill_interval` steps since the last prefill dispatch).
    pub(in crate::decode40) fn long_vote_due(&self) -> bool {
        self.group_long_active && self.long_pacing()
            && self.decode_step != 0 && self.decode_step % self.long_prefill_interval == 0
    }

    /// Override the dual-geometry prefill split (tests): prompts past `threshold` run alone in
    /// dispatches of at most `budget` rows, every `interval` decode steps while requests decode.
    #[cfg(test)]
    pub(super) fn set_long_prefill(&mut self, threshold: usize, budget: usize, interval: u64) {
        self.long_threshold = threshold;
        self.long_budget = budget;
        self.long_prefill_interval = interval;
    }

    /// Override the lazy long reservation's short length (tests; before `set_kv_budget`).
    #[cfg(test)]
    pub(super) fn set_short_reserve(&mut self, tokens: usize) {
        self.short_reserve_tokens = tokens;
    }

    /// Admit requests within this KV chunk budget (the engine's arena). Lazy long reservations
    /// apply when the scheduler runs dual geometry and the arena holds every slot at the short
    /// tier's length plus one request grown to the whole context ([`Self::lazy_long_tokens`]).
    pub(in crate::decode40) fn set_kv_budget(&mut self, budget: Option<KvBudget>) {
        self.lazy_long = lazy_long_kv() && budget.as_ref().is_some_and(|budget| {
            let short = self.short_reserve_tokens;
            short != 0 && short < budget.max_context
                && budget.chunks >= self.running.len() * budget.need(short)
                    + budget.need(budget.max_context).saturating_sub(budget.need(short))
        });
        self.kv_budget = budget;
    }

    /// Chunks a request of `tokens` holds under the budget (0 without one).
    fn kv_need(&self, tokens: usize) -> usize {
        self.kv_budget.as_ref().map_or(0, |budget| budget.need(tokens))
    }

    /// Lazy long reservation: the tokens (prompt + output) a request reserves when it is admitted.
    /// A request that starts on the short geometry but may outgrow it (a prompt shorter than the
    /// short tier, prompt plus output longer) reserves the short tier's length; it takes the rest
    /// when its decode gets there ([`Self::grant_upgrades`]). Any other request reserves all of it.
    ///
    /// Without this, a request that leaves `max_tokens` out reserves the whole 1M context and a
    /// rank runs two of them at a time; on the 32K tier it reserves 32K and every slot runs.
    fn lazy_long_tokens(&self, prompt_tokens: usize, output_tokens: usize) -> usize {
        let total = prompt_tokens + output_tokens;
        if self.lazy_long && prompt_tokens < self.short_reserve_tokens && total > self.short_reserve_tokens {
            self.short_reserve_tokens
        } else {
            total
        }
    }

    /// Chunks a waiting request holds once it has a slot.
    fn held_need(&self, item: &Waiting) -> usize {
        self.kv_need(self.lazy_long_tokens(item.prompt_tokens, item.output_tokens))
    }

    /// Chunks a waiting request needs to be admitted. While a running request waits for its
    /// upgrade, a request that would reserve more than the short tier's length is not admitted:
    /// the upgrade takes the long room first, so a parked request cannot be passed over for good.
    fn admit_need(&self, item: &Waiting) -> usize {
        let tokens = self.lazy_long_tokens(item.prompt_tokens, item.output_tokens);
        match self.kv_budget.as_ref() {
            Some(budget) if self.lazy_long && tokens > self.short_reserve_tokens && self.upgrade_pending() => {
                budget.chunks + 1
            }
            _ => self.kv_need(tokens),
        }
    }

    /// Lazy long reservation: the request is near the end of what it reserved and has more to
    /// generate. `KV_UPGRADE_MARGIN` tokens ahead, so a free long room is taken before the request
    /// reaches the end and no decode step is skipped.
    fn wants_upgrade(active: &Running) -> bool {
        !active.finished()
            && active.reserved_tokens < active.prompt_tokens + active.output_tokens
            && active.prompt_tokens + active.ready_tokens + KV_UPGRADE_MARGIN > active.reserved_tokens
    }

    /// A running request wants an upgrade the arena cannot give yet.
    fn upgrade_pending(&self) -> bool {
        self.running.iter().flatten().any(Self::wants_upgrade)
    }

    /// Lazy long reservation: running requests near the end of their reservation take the rest
    /// (prompt + output) when the arena has the chunks, in slot order. Runs at every commit, so
    /// planning stays a function of the committed state.
    fn grant_upgrades(&mut self) {
        if !self.lazy_long {
            return;
        }
        for slot in 0..self.running.len() {
            let Some(active) = self.running[slot].as_ref().filter(|active| Self::wants_upgrade(active)) else {
                continue;
            };
            let (request, at, full) = (active.request, active.prompt_tokens + active.ready_tokens,
                                       active.prompt_tokens + active.output_tokens);
            let more = self.kv_need(full).saturating_sub(self.kv_need(active.reserved_tokens));
            let free = self.kv_budget.as_ref().map_or(0, |budget| budget.chunks.saturating_sub(self.kv_chunks_in_use()));
            let active = self.running[slot].as_mut().expect("checked above");
            if more <= free {
                active.reserved_tokens = full;
                eprintln!("DS41F-KV-UPGRADE request={request} slot={slot} at={at} tokens={full} chunks={more} \
                           free_chunks={free} waited={}", active.upgrade_waited);
            } else if !active.upgrade_waited {
                active.upgrade_waited = true;
                eprintln!("DS41F-KV-UPGRADE-WAIT request={request} slot={slot} at={at} tokens={full} chunks={more} \
                           free_chunks={free}");
            }
        }
    }

    /// Chunks held by requests with a slot: waiting ones that started a chunked prefill and
    /// every running one, including finished requests until a decode commit retires them.
    fn kv_chunks_in_use(&self) -> usize {
        let waiting = self.waiting.iter().filter(|item| item.slot.is_some())
            .map(|item| self.held_need(item));
        let running = self.running.iter().flatten()
            .map(|active| self.kv_need(active.reserved_tokens));
        waiting.chain(running).sum()
    }

    /// The KV account (`None` without a budget), for the serving layer's
    /// admission (`serve_rank`, on the serving branch).
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn kv_capacity(&self) -> Option<KvCapacity> {
        let budget = self.kv_budget.as_ref()?;
        let free_chunks = budget.chunks.saturating_sub(self.kv_chunks_in_use());
        Some(KvCapacity { chunks: budget.chunks, free_chunks, free_tokens: budget.tokens_for(free_chunks) })
    }

    /// Free slots no waiting request holds, granted within the KV budget.
    fn slot_grant(&self) -> SlotGrant<impl Iterator<Item = usize> + '_> {
        let held: std::collections::BTreeSet<usize> = self.waiting.iter().filter_map(|item| item.slot).collect();
        let free = self.running.iter().enumerate()
            .filter_map(move |(slot, active)| (active.is_none() && !held.contains(&slot)).then_some(slot));
        let chunks_left = self.kv_budget.as_ref().map(|budget| budget.chunks.saturating_sub(self.kv_chunks_in_use()));
        SlotGrant { free, chunks_left }
    }

    /// Override the variable-length switches (tests).
    #[cfg(test)]
    pub(super) fn set_variable_length(&mut self, max_model_len: Option<usize>, short_prompt_tail: bool, chunk_align: usize) {
        self.max_model_len = max_model_len;
        self.short_prompt_tail = short_prompt_tail;
        self.chunk_align = chunk_align;
    }

    /// Cache-hit check: the forced producer cut for the next cycle (`None` or 0 = no cut).
    pub(super) fn set_split_at(&mut self, split_at: Option<usize>) {
        self.split_at = split_at.filter(|&h| h != 0);
    }

    /// Override the process packed-prefill budget (tests).
    pub(super) fn set_packed_budget(&mut self, budget: usize) {
        self.packed_budget = budget;
    }

    pub(super) fn packed(&self) -> bool {
        self.packed_budget != 0
    }

    /// Eager prefill: whether any eager prefill rule applies (the switch, with packed prefill).
    pub(super) fn prefill_eager(&self) -> bool {
        self.prefill_eager != PrefillEager::Off && self.packed()
    }

    /// Eager prefill: whether the whole-round rule (full mode) applies.
    pub(super) fn prefill_eager_full(&self) -> bool {
        self.prefill_eager == PrefillEager::Full && self.packed()
    }

    pub(super) fn prefill_eager_mode(&self) -> PrefillEager {
        self.prefill_eager
    }

    /// Eager prefill: override the process mode (the closed loop keeps its warm-up on the cadence).
    pub(super) fn set_prefill_eager_mode(&mut self, mode: PrefillEager) {
        self.prefill_eager = mode;
    }

    /// Eager prefill: full mode on or off (tests).
    pub(super) fn set_prefill_eager(&mut self, enabled: bool) {
        self.prefill_eager = if enabled { PrefillEager::Full } else { PrefillEager::Off };
    }

    /// Eager prefill (full mode): this rank's bits for the eager prefill vote. Only a queue that fills
    /// a producer dispatch votes: more prompts wait than one dispatch completes (the waiting
    /// prompts, in order, whose remaining producer rows plus tail fit the budget), or those fill
    /// at least 7/8 of it.
    /// - `EAGER_FULL`: all of that dispatch's prompts can start now (at or below the cache
    ///   watermark, each holds a slot or takes a free one);
    /// - `EAGER_HOLDS`: not yet (fewer free slots, or above the watermark).
    ///
    /// A shorter remainder (the queue's last few prompts) votes neither: it joins a round some
    /// other rank starts, or the 100-step cadence. Rounds of one or two prompts each cost about
    /// a full dispatch's fixed overhead (measured: 28 producer rounds instead of
    /// 10 when every remainder could start its own). A finished request keeps its slot until the
    /// next decode step retires it, as for planning.
    pub(super) fn eager_bits(&self, at_or_below_cache_watermark: bool) -> u8 {
        if !self.prefill_eager_full() || self.waiting.is_empty() {
            return 0;
        }
        let mut budget = self.packed_budget;
        let mut cap = 0;
        for item in self.waiting.iter().filter(|item| !self.is_long(item)) {
            let need = self.producer_split(item).saturating_sub(item.prefetched) + self.tail_budget(item);
            if need > budget {
                break;
            }
            budget -= need;
            cap += 1;
        }
        // A prompt longer than the budget makes a (partial-chunk) dispatch of its own.
        let fills = cap == 0 || self.waiting.len() > cap || budget * 8 < self.packed_budget;
        if !fills {
            return 0;
        }
        let cap = cap.max(1);
        let mut startable = 0;
        if self.wants_prefill(at_or_below_cache_watermark) {
            let mut grant = self.slot_grant();
            for item in self.waiting.iter().take(cap) {
                if item.slot.is_none() && grant.take(self.admit_need(item)).is_none() {
                    break;
                }
                startable += 1;
            }
        }
        if startable >= cap { EAGER_FULL } else { EAGER_HOLDS }
    }

    /// Estimated tower time (ms) of `item`'s images that meet the rows `start..end` (also those an
    /// earlier dispatch met: see [`r11_vision_budget`]).
    fn vision_cost(&self, item: &Waiting, start: usize, end: usize) -> f64 {
        let (_, a, b) = self.vision_budget;
        item.images.iter().filter(|span| span.start < end && span.end > start)
            .map(|span| { let rows = (span.end - span.start) as f64; a + b * rows * rows }).sum()
    }

    /// The end of `item`'s producer rows this dispatch may take under the vision budget, given the
    /// estimated tower time `used` so far and whether an earlier request of the dispatch brought images
    /// (`any`): `split` when no budget applies, else the aligned start of the first image that does not
    /// fit (`item.prefetched` when even the first one does not).
    fn vision_end(&self, item: &Waiting, split: usize, used: f64, any: bool) -> usize {
        let (budget, a, b) = self.vision_budget;
        if budget == 0.0 || !any {
            return split;
        }
        let mut used = used;
        for span in item.images.iter().filter(|span| span.start < split && span.end > item.prefetched) {
            let rows = (span.end - span.start) as f64;
            used += a + b * rows * rows;
            if used > budget {
                let align = self.chunk_align.max(1);
                return (span.start / align * align).max(item.prefetched);
            }
        }
        split
    }

    #[cfg(test)]
    pub(super) fn set_vision_budget(&mut self, ms: f64, a: f64, b: f64) {
        self.vision_budget = (ms, a, b);
    }

    fn producer_split(&self, item: &Waiting) -> usize {
        // Short-prompt tails: a prompt no longer than the tail is all tail (split 0).
        item.tail_from.unwrap_or_else(|| item.prompt_tokens.saturating_sub(yoco_tail_rows(self.yoco_keep)))
    }

    /// The budget `item`'s tail dispatch row takes: the tail, or the longer `[tail_from, prompt)`.
    fn tail_budget(&self, item: &Waiting) -> usize {
        let tail = yoco_tail_rows(self.yoco_keep);
        item.tail_from.map_or(tail, |from| tail.max(item.prompt_tokens - from))
    }

    /// This rank has a request whose producer rows are all done and whose tail is not.
    /// With short-prompt tails, a short prompt (split 0) is a ready tail as soon as a slot is
    /// free for it, and so is a prefix-cache hit at its `tail_from`.
    pub(super) fn has_ready_tail(&self) -> bool {
        // Producer slot reserve: a ready tail counts only if the tail dispatch would start it, so a
        // round whose free slots are all reserved elects the producer dispatch.
        if self.packed() && self.producer_slot_reserve && self.short_prompt_tail {
            return !self.packed_rows_of(Some(PrefillKind::Tail)).is_empty();
        }
        self.packed() && self.waiting.iter().any(|item| {
            item.prefetched == self.producer_split(item)
                && (item.slot.is_some() || ((item.prefetched == 0 || item.tail_from == Some(item.prefetched))
                    && self.slot_grant().take(self.admit_need(item)).is_some()))
        })
    }

    /// Record the group's elected kind for the dispatch about to be planned.
    pub(super) fn elect_prefill_kind(&mut self, tail_on_some_rank: bool) {
        self.prefill_kind = Some(if tail_on_some_rank { PrefillKind::Tail } else { PrefillKind::Producer });
    }

    /// Producer after tail: the vote right after a tail dispatch, once per round, may extend the
    /// round with a producer dispatch (the same answer on every rank: the elected kind and
    /// `decode_step` are group-wide).
    pub(super) fn producer_after_tail_pending(&self) -> bool {
        self.producer_after_tail && self.packed() && self.decode_step == 0 && self.last_prefill_tail
            && !self.round_extended
    }

    /// Producer after tail: this round has used its extension vote, whatever the group decided.
    pub(super) fn mark_round_extended(&mut self) {
        self.round_extended = true;
    }

    /// Event-driven refill: the switch is on (with packed prefill).
    pub(super) fn refill_enabled(&self) -> bool {
        self.refill_slots > 0 && self.packed()
    }

    /// Free slots: no running request (finished ones count until a decode commit retires them)
    /// and not held by a waiting request.
    fn free_slot_count(&self) -> usize {
        let held: std::collections::BTreeSet<usize> = self.waiting.iter().filter_map(|item| item.slot).collect();
        self.running.iter().enumerate().filter(|(slot, active)| active.is_none() && !held.contains(slot)).count()
    }

    /// Event-driven refill: this rank has at least the threshold of free slots and the first waiting
    /// request that has not started is a ready tail (a short prompt, or a cache hit at its tail)
    /// the KV budget can take.
    /// With overtake (`r11_refill_overtake`, short-prompt tails), any unstarted ready tail the KV
    /// budget can take qualifies, and the threshold applies to the free slots less
    /// `producer_reserve`.
    pub(super) fn wants_refill(&self, at_or_below_cache_watermark: bool) -> bool {
        if !self.refill_enabled() || !self.wants_prefill(at_or_below_cache_watermark)
            || self.free_slot_count() < self.refill_slots
        {
            return false;
        }
        if self.overtakes() {
            return self.free_slot_count().saturating_sub(self.producer_reserve()) >= self.refill_slots
                && self.waiting.iter().any(|item| {
                    let split = self.producer_split(item);
                    item.slot.is_none() && item.prefetched == split && (split == 0 || item.tail_from == Some(split))
                        && self.slot_grant().take(self.admit_need(item)).is_some()
                });
        }
        let Some(head) = self.waiting.iter().find(|item| item.slot.is_none()) else {
            return false;
        };
        let split = self.producer_split(head);
        head.prefetched == split && (split == 0 || head.tail_from == Some(split))
            && self.slot_grant().take(self.admit_need(head)).is_some()
    }

    /// Refill overtake applies: the switch, and the tail planner skips prompts that are not ready.
    fn overtakes(&self) -> bool {
        self.refill_overtake && self.short_prompt_tail
    }

    /// Refill overtake: the free slots this rank's next producer dispatch would take, the unstarted
    /// prompts that still need producer rows, in waiting order, whose rows start within the packed
    /// budget (as `packed_rows_of(Producer)` walks them; a prompt that does not fit whole takes a
    /// partial chunk and ends the dispatch).
    fn producer_reserve(&self) -> usize {
        let mut budget = self.packed_budget;
        let mut reserve = 0;
        for item in self.waiting.iter().filter(|item| !self.is_long(item)) {
            if budget == 0 {
                break;
            }
            let split = self.producer_split(item);
            if item.prefetched >= split {
                continue;
            }
            reserve += usize::from(item.slot.is_none());
            let need = split - item.prefetched + self.tail_budget(item);
            if need > budget {
                break;
            }
            budget -= need;
        }
        reserve
    }

    /// Event-driven refill: the group elected a tail-only round between the votes.
    pub(super) fn elect_refill(&mut self) {
        self.prefill_kind = Some(PrefillKind::Tail);
        self.refill_round = true;
    }

    /// This rank would plan producer rows now (a free slot and budget for a chunk); asked by the
    /// producer-after-tail vote.
    pub(super) fn has_producer_work(&self, at_or_below_cache_watermark: bool) -> bool {
        self.wants_prefill(at_or_below_cache_watermark)
            && !self.packed_rows_of(Some(PrefillKind::Producer)).is_empty()
    }

    /// Override the process prefill-round limit (tests).
    pub(super) fn set_prefill_round_limit(&mut self, dispatches: usize) {
        self.prefill_round_limit = dispatches;
    }

    /// Override the process setting (tests and explicit plans).
    pub(super) fn set_yoco_keep(&mut self, keep: usize) -> Result<(), String> {
        if keep != 0 && (keep < YOCO_MIN_KEEP || yoco_tail_rows(keep) > PREFILL_TOKEN_BUDGET || keep % 2 != 0) {
            return Err("Invalid YOCO keep count".into());
        }
        if !self.waiting.is_empty() || self.running.iter().any(Option::is_some) {
            return Err("YOCO keep must be set before any request is submitted".into());
        }
        self.yoco_keep = keep;
        Ok(())
    }

    pub(super) fn yoco_keep(&self) -> usize {
        self.yoco_keep
    }

    /// Submit immediately after a client-visible finish. The caller owns tokens and timestamps.
    pub(super) fn submit(&mut self, request: usize, prompt_tokens: usize) -> Result<(), String> {
        self.submit_with_output(request, prompt_tokens, self.output_tokens)
    }

    /// Abort: stop a request (a client cancel or an early stop). A
    /// waiting one leaves the queue at once; a running one is marked finished
    /// at the tokens it has (`output_tokens = ready_tokens`), so the decode plan
    /// skips it and the next decode commit frees its slot and KV like any
    /// finished request. Off the official path: the closed loop never calls it.
    /// Call it only with no dispatch outstanding (after the last `commit`, before the next
    /// `plan`): a planned decode row of the request would find its slot already released
    /// at `commit`, and a planned prefill pops the waiting queue in order.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn abort(&mut self, request: usize) -> Aborted {
        if let Some(index) = self.waiting.iter().position(|w| w.request == request) {
            let waiting = self.waiting.remove(index).expect("index from position");
            return Aborted::Waiting(waiting.slot);
        }
        for (slot, active) in self.running.iter_mut().enumerate() {
            if let Some(active) = active.as_mut().filter(|a| a.request == request && !a.finished()) {
                active.output_tokens = active.ready_tokens;
                return Aborted::Running(slot);
            }
        }
        Aborted::Unknown
    }

    /// A request with its own output length (diagnostic variable-length plans).
    pub(super) fn submit_with_output(
        &mut self,
        request: usize,
        prompt_tokens: usize,
        output_tokens: usize,
    ) -> Result<(), String> {
        // With a model length (`DS41F_OSS_MAX_MODEL_LEN`) a request's prompt plus
        // output must fit it; otherwise the scheduler's output length caps the output.
        let fits = match self.max_model_len {
            Some(max_len) => prompt_tokens + output_tokens <= max_len,
            None => output_tokens <= self.output_tokens,
        };
        if output_tokens == 0 || !fits {
            return Err("Request output length must be positive and fit the scheduler's output or model length".into());
        }
        // Any prompt length; the geometry checks below and the engine's context
        // bound replace the frozen 16 | 512 | 1024 | 8192 whitelist.
        if prompt_tokens == 0 {
            return Err("Request prompt must not be empty".into());
        }
        // A request the whole KV pool cannot hold would block the queue forever.
        if let Some(budget) = &self.kv_budget {
            if budget.need(prompt_tokens + output_tokens) > budget.chunks {
                return Err(format!("Request of {} tokens exceeds the KV pool ({} chunks)",
                    prompt_tokens + output_tokens, budget.chunks));
            }
        }
        let tail = yoco_tail_rows(self.yoco_keep);
        // With `DS41F_OSS_SHORT_PROMPT_TAIL=1` a prompt no longer than the tail runs whole
        // as its tail (all 40 layers; DeepInfer's truncation is the identity when N <= keep).
        // Any length otherwise, odd ones included. A producer/tail split or a prompt
        // end inside a ratio-2 compression group is DeepInfer's own case: the prefill compressor
        // keeps the group's open rows in the slot's state ring and the next dispatch, or the
        // first decode step, completes the group from it (compress_and_update_state_*).
        let short_tail = self.yoco_keep != 0 && prompt_tokens <= tail && self.short_prompt_tail;
        if self.yoco_keep != 0 && !short_tail && prompt_tokens <= tail {
            return Err("YOCO truncation needs a prompt longer than its tail rows".into());
        }
        if self.waiting.iter().any(|item| item.request == request)
            || self
                .running
                .iter()
                .flatten()
                .any(|item| item.request == request)
        {
            return Err(format!("Request {request} is already active"));
        }
        self.waiting.push_back(Waiting {
            request,
            prompt_tokens,
            output_tokens,
            prefetched: 0,
            slot: None,
            images: Vec::new(), snapshot_point: None, tail_from: None });
        // Mixed loads (`DS41F_OSS_SHORT_PROMPT_MAX`): a prompt up to that length runs whole as
        // one tail dispatch; `submit_cached` and `submit_with_images` set their own tail start.
        if self.short_prompt_tail && self.yoco_keep != 0 && prompt_tokens > tail && prompt_tokens <= self.short_prompt_max {
            self.waiting.back_mut().expect("just submitted").tail_from = Some(0);
        }
        Ok(())
    }

    /// Tests: `DS41F_OSS_SHORT_PROMPT_MAX` for this scheduler.
    #[cfg(test)]
    pub(super) fn set_short_prompt_max(&mut self, rows: usize) {
        self.short_prompt_max = rows;
    }

    #[cfg(test)]
    pub(super) fn set_producer_after_tail(&mut self, enabled: bool) {
        self.producer_after_tail = enabled;
    }

    #[cfg(test)]
    pub(super) fn set_refill_slots(&mut self, slots: usize) {
        self.refill_slots = slots;
    }

    #[cfg(test)]
    pub(super) fn set_refill_overtake(&mut self, enabled: bool) {
        self.refill_overtake = enabled;
    }

    #[cfg(test)]
    pub(super) fn set_producer_slot_reserve(&mut self, enabled: bool) {
        self.producer_slot_reserve = enabled;
    }

    #[cfg(test)]
    pub(super) fn set_prefill_intervals(&mut self, all: u64, any: u64) {
        self.prefill_interval = all;
        self.prefill_any_interval = any;
    }

    /// A request with images: `images` are the prompt rows of each image (whole
    /// spans, ascending, disjoint), which no producer chunk boundary may cut.
    #[allow(dead_code)] // called by the image paths of the closed loop and serve_rank
    pub(in crate::decode40) fn submit_with_images(
        &mut self,
        request: usize,
        prompt_tokens: usize,
        output_tokens: usize,
        images: Vec<Range<usize>>,
    ) -> Result<(), String> {
        if images.iter().any(|span| span.is_empty() || span.end > prompt_tokens)
            || images.windows(2).any(|pair| pair[0].end > pair[1].start)
        {
            return Err("Image spans must be ascending, disjoint and inside the prompt".into());
        }
        self.submit_with_output(request, prompt_tokens, output_tokens)?;
        let item = self.waiting.back_mut().expect("just submitted");
        item.images = images;
        // Image prompts keep their producer chunks (image-safe chunk ends).
        item.tail_from = None;
        Ok(())
    }

    /// DeepInfer's `_adjust_chunk_size` (`scheduler.hpp:216-259`) for a producer
    /// chunk `start..end` of `item`: an end inside an image moves to the image's start (the
    /// image goes to the next dispatch), or, for the first chunk of a dispatch
    /// (`make_larger`), past its end; both keep the chunk alignment, and an extended end stops
    /// at the producer split (the YOCO tail boundary may cut an image: each dispatch runs the
    /// whole image through the vision tower and keeps its own rows).
    fn image_safe_end(&self, item: &Waiting, start: usize, end: usize, split: usize, make_larger: bool) -> usize {
        let align = self.chunk_align.max(1);
        let mut end = end;
        while let Some(span) = item.images.iter().find(|span| span.start < end && end < span.end) {
            end = if make_larger {
                span.end.next_multiple_of(align).min(split)
            } else {
                (span.start / align * align).max(start)
            };
            if end == split || end == start {
                break;
            }
        }
        end
    }

    /// Cache-hit check (`DS41F_OSS_SNAPSHOT_REPLAY`, experiment only): a request whose
    /// prompt rows `[0, prefetched)` come from a cached snapshot. It takes a free slot at its
    /// first producer chunk, which starts at `prefetched`; the caller installs the snapshot
    /// into that slot before the dispatch runs.
    pub(super) fn submit_resumed(
        &mut self,
        request: usize,
        prompt_tokens: usize,
        output_tokens: usize,
        prefetched: usize,
    ) -> Result<(), String> {
        let split = prompt_tokens.saturating_sub(yoco_tail_rows(self.yoco_keep));
        if !self.packed() || prefetched == 0 || prefetched % KV_ALLOCATION_PAGE != 0 || prefetched >= split {
            return Err("A resumed request needs packed prefill and a 128-aligned cut before its tail".into());
        }
        self.submit_with_output(request, prompt_tokens, output_tokens)?;
        self.waiting.back_mut().expect("submitted request").prefetched = prefetched;
        Ok(())
    }

    /// Prefix cache (cached submit): queue a request whose prompt rows `[0, hit)` come
    /// from the prefix cache (`hit` 0: none) and whose prefill must end a producer chunk at
    /// `snapshot_point`, the point the caller captures after that dispatch (a dispatch row of
    /// this request with `tokens.end == snapshot_point`). Both are multiples of 128 no later than
    /// the last page boundary at or before the request's tail (`prompt_tokens - yoco_tail_rows`),
    /// with `hit < snapshot_point`. With a hit the caller installs the cached pages before the
    /// request's first prefill row.
    ///
    /// A snapshot point or a hit at that deepest boundary moves the request's tail start down to
    /// it (`tail_from`): the producer rows end there and the tail dispatch takes the rest (up to
    /// 127 more rows than the tail), so the snapshot rides on the producer/tail boundary instead
    /// of a producer chunk of its own, and the packing stays that of an uncached prompt.
    pub(in crate::decode40) fn submit_cached(
        &mut self,
        request: usize,
        prompt_tokens: usize,
        output_tokens: usize,
        hit: usize,
        snapshot_point: Option<usize>,
    ) -> Result<(), String> {
        let deepest = prompt_tokens.saturating_sub(yoco_tail_rows(self.yoco_keep)) / KV_ALLOCATION_PAGE * KV_ALLOCATION_PAGE;
        let aligned = |point: usize| point % KV_ALLOCATION_PAGE == 0 && point <= deepest;
        if !self.packed() || (hit != 0 && !aligned(hit))
            || snapshot_point.is_some_and(|point| point <= hit || !aligned(point))
        {
            return Err("A cached request needs packed prefill and 128-aligned hit and snapshot points before its tail".into());
        }
        self.submit_with_output(request, prompt_tokens, output_tokens)?;
        let item = self.waiting.back_mut().expect("submitted request");
        item.prefetched = hit;
        item.snapshot_point = snapshot_point;
        item.tail_from = (deepest != 0 && (hit == deepest || snapshot_point == Some(deepest))).then_some(deepest);
        Ok(())
    }

    /// Prefix cache with images (interface E3): `submit_cached` for a prompt that holds images
    /// (`images` as for `submit_with_images`). Only the text before the first image can be cached:
    /// `hit` and `snapshot_point` must also be at or below the last page boundary at or before
    /// the first image's start, so no image row is ever in a hit and every image runs through the
    /// vision tower in its own dispatch as for an uncached prompt. The producer chunks stay
    /// image-safe (no `tail_from`, as `submit_with_images`).
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(in crate::decode40) fn submit_cached_with_images(
        &mut self,
        request: usize,
        prompt_tokens: usize,
        output_tokens: usize,
        hit: usize,
        snapshot_point: Option<usize>,
        images: Vec<Range<usize>>,
    ) -> Result<(), String> {
        if images.is_empty() {
            return self.submit_cached(request, prompt_tokens, output_tokens, hit, snapshot_point);
        }
        if images.iter().any(|span| span.is_empty() || span.end > prompt_tokens)
            || images.windows(2).any(|pair| pair[0].end > pair[1].start)
        {
            return Err("Image spans must be ascending, disjoint and inside the prompt".into());
        }
        let before_images = images[0].start / KV_ALLOCATION_PAGE * KV_ALLOCATION_PAGE;
        let deepest = prompt_tokens.saturating_sub(yoco_tail_rows(self.yoco_keep)) / KV_ALLOCATION_PAGE * KV_ALLOCATION_PAGE;
        let limit = deepest.min(before_images);
        let aligned = |point: usize| point % KV_ALLOCATION_PAGE == 0 && point <= limit;
        if !self.packed() || (hit != 0 && !aligned(hit))
            || snapshot_point.is_some_and(|point| point <= hit || !aligned(point))
        {
            return Err("A cached request with images needs packed prefill and 128-aligned hit and snapshot points \
                        before its first image and its tail".into());
        }
        self.submit_with_output(request, prompt_tokens, output_tokens)?;
        let item = self.waiting.back_mut().expect("submitted request");
        item.images = images;
        item.prefetched = hit;
        item.snapshot_point = snapshot_point;
        item.tail_from = None;
        Ok(())
    }

    /// Prefix cache: the deepest snapshot point `submit_cached` accepts for a prompt of
    /// `prompt_tokens` rows (the last page boundary at or before the tail), `None` when the
    /// producer part holds no whole page.
    pub(in crate::decode40) fn deepest_snapshot_point(&self, prompt_tokens: usize) -> Option<usize> {
        let split = prompt_tokens.saturating_sub(yoco_tail_rows(self.yoco_keep));
        Some(split / KV_ALLOCATION_PAGE * KV_ALLOCATION_PAGE).filter(|&point| point > 0)
    }

    pub(super) fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    /// Diagnostics ([`diag_admission`]): this rank's admission view of `dispatch`, planned and not
    /// yet committed, as `key=value` fields. Free slots (no running request, not held by a waiting
    /// one) and free KV chunks (-1 without a budget) before it; the waiting requests that have not
    /// started, by prompt length (up to the tail, up to 2,048, longer) and those mid-prompt. For a
    /// prefill dispatch also the elected kind, the requests it starts, and why each other request
    /// that has not started stays out: the elected kind does not fit it, no slot is left, the KV
    /// budget is short, or the row budget (or waiting order) stops it.
    #[allow(dead_code)] // called by serve_rank (dsv41f-serve), which is on the serving branch
    pub(super) fn admission_diag(&self, dispatch: &Dispatch) -> String {
        let free_slots = self.free_slot_count();
        let kv_free = self.kv_budget.as_ref().map(|budget| budget.chunks.saturating_sub(self.kv_chunks_in_use()));
        let tail = yoco_tail_rows(self.yoco_keep);
        let unstarted = || self.waiting.iter().filter(|item| item.slot.is_none() && item.prefetched == 0);
        let class = |lo: usize, hi: usize| unstarted().filter(|item| item.prompt_tokens > lo && item.prompt_tokens <= hi).count();
        let mut out = format!(
            "admit_free_slots={free_slots} admit_kv_free={} admit_wait_short={} admit_wait_mid={} admit_wait_long={} admit_wait_started={}",
            kv_free.map_or(-1, |chunks| chunks as i64),
            class(0, tail), class(tail, 2048), class(2048, usize::MAX),
            self.waiting.len() - unstarted().count(),
        );
        if let Work::Prefill(rows) = &dispatch.work {
            let planned: std::collections::BTreeSet<usize> = rows.iter().map(|row| row.request).collect();
            let started: Vec<&Waiting> = unstarted().filter(|item| planned.contains(&item.request)).collect();
            let slots_left = free_slots.saturating_sub(started.len());
            let kv_left = kv_free.map(|chunks| {
                chunks.saturating_sub(started.iter().map(|item| self.held_need(item)).sum())
            });
            let (mut kind, mut slot, mut kv, mut budget) = (0, 0, 0, 0);
            for item in unstarted().filter(|item| !planned.contains(&item.request)) {
                let split = self.producer_split(item);
                let tail_ready = item.prefetched == split;
                let wrong_kind = match self.prefill_kind {
                    Some(PrefillKind::Tail) => !tail_ready,
                    Some(PrefillKind::Producer) => tail_ready,
                    None => false,
                };
                let need = self.admit_need(item);
                if wrong_kind {
                    kind += 1;
                } else if slots_left == 0 {
                    slot += 1;
                } else if kv_left.is_some_and(|left| need > left) {
                    kv += 1;
                } else {
                    budget += 1;
                }
            }
            let elected = match self.prefill_kind {
                Some(PrefillKind::Tail) => "tail",
                Some(PrefillKind::Producer) => "producer",
                None => "none",
            };
            out += &format!(
                " admit_kind={elected} admit_started={} admit_skip_kind={kind} admit_skip_slot={slot} admit_skip_kv={kv} admit_skip_budget={budget}",
                started.len()
            );
        }
        out
    }

    pub(super) fn running_count(&self) -> usize {
        self.running
            .iter()
            .flatten()
            .filter(|active| !active.finished())
            .count()
    }

    /// Rank-local blocks occupied by these requests, including those awaiting
    /// decode retirement. DeepInfer allocates a chunked prompt's full table
    /// when it acquires the slot, then extends it when decode inputs cross pages.
    pub(super) fn allocated_kv_blocks(&self) -> usize {
        let prompts = self
            .waiting
            .iter()
            .filter(|waiting| waiting.slot.is_some())
            .map(|waiting| waiting.prompt_tokens.div_ceil(KV_ALLOCATION_PAGE));
        let running = self.running.iter().flatten().map(|active| {
            (active.prompt_tokens + active.ready_tokens - 1).div_ceil(KV_ALLOCATION_PAGE)
        });
        prompts.chain(running).sum()
    }

    /// Feed this vote into the group's unfinished reduction, including empty ranks.
    /// A finished request still occupies its slot until a decode step retires it.
    pub(super) fn has_unfinished(&self) -> bool {
        !self.waiting.is_empty() || self.running.iter().any(Option::is_some)
    }

    pub(super) fn prefill_vote(&self) -> Option<PrefillVote> {
        // A producer dispatch is always followed by the tail dispatch of the requests it
        // completed (DeepInfer compacts them inside the same step).
        let continues = if self.packed() {
            self.last_prefill_producer
        } else {
            // Inside a budgeted prefill round, any rank with prompt work keeps the
            // round going (DeepInfer prefills up to its token budget in one step).
            self.prefill_streak > 0 && self.prefill_streak < self.prefill_round_limit
        };
        if self.decode_step == 0 && continues {
            return Some(PrefillVote::Any);
        }
        if self.long_vote_due() {
            return Some(PrefillVote::Any);
        }
        if self.decode_step != 0 && self.decode_step % self.prefill_any_interval == 0 {
            Some(PrefillVote::Any)
        } else if self.decode_step % self.prefill_interval == 0 {
            Some(PrefillVote::All)
        } else {
            None
        }
    }

    pub(super) fn wants_prefill(&self, at_or_below_cache_watermark: bool) -> bool {
        at_or_below_cache_watermark && !self.waiting.is_empty()
    }

    /// Plan after phase agreement. A rank without local work receives an empty
    /// row list in the elected phase and must still join the model dispatch.
    pub(super) fn plan(&self, phase: Phase, at_or_below_cache_watermark: bool) -> Dispatch {
        let work = match phase {
            Phase::Prefill => Work::Prefill(self.prefill_rows(at_or_below_cache_watermark)),
            Phase::Decode => {
                let mut rows: Vec<_> = self
                    .running
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, active)| {
                        active
                            .as_ref()
                            // Lazy long reservation: a request at the end of its reservation waits
                            // for the upgrade (its KV must not outgrow what the account holds).
                            .filter(|active| {
                                !active.finished() && active.prompt_tokens + active.ready_tokens <= active.reserved_tokens
                            })
                            .map(|active| DecodeRow {
                                request: active.request,
                                slot,
                                position: active.prompt_tokens + active.ready_tokens - 1,
                            })
                    })
                    .collect();
                rows.sort_by_key(|row| (Reverse(row.position), row.slot));
                let bucket = self
                    .graph_buckets
                    .partition_point(|&size| size < rows.len());
                Work::Decode {
                    rows,
                    graph_bucket: self.graph_buckets[bucket],
                }
            }
        };
        Dispatch {
            step: self.step,
            at_or_below_cache_watermark,
            work,
        }
    }

    /// Prepare a rank-local prompt proposal for the second vote. Slot and chunk
    /// ownership only advances after this exact proposal executes successfully.
    pub(super) fn prefill_rows(&self, at_or_below_cache_watermark: bool) -> Vec<PrefillRow> {
        if !self.wants_prefill(at_or_below_cache_watermark) {
            return Vec::new();
        }
        if self.packed() {
            return self.packed_prefill_rows();
        }
        let reserved = self.waiting.front().and_then(|item| item.slot);
        let free_slots = self
            .running
            .iter()
            .enumerate()
            .filter_map(|(slot, active)| {
                (active.is_none() && Some(slot) != reserved).then_some(slot)
            });
        let chunks_left = self.kv_budget.as_ref().map(|budget| budget.chunks.saturating_sub(self.kv_chunks_in_use()));
        let mut grant = SlotGrant { free: free_slots, chunks_left };
        let mut budget = PREFILL_TOKEN_BUDGET;
        let mut rows = Vec::new();
        for item in &self.waiting {
            let need = self.admit_need(item);
            let Some(slot) = item.slot.or_else(|| grant.take(need)) else {
                break;
            };
            // YOCO keep: a prompt first runs its producer rows [0, len - tail) in budget-sized
            // chunks, then its full tail [len - tail, len) as one chunk (`yoco_tail_rows`).
            // Either kind is dispatched alone, so a dispatch never mixes the two.
            let split = if self.yoco_keep == 0 { 0 } else { item.prompt_tokens - yoco_tail_rows(self.yoco_keep) };
            let limit = if item.prefetched < split { split } else { item.prompt_tokens };
            let count = budget.min(limit - item.prefetched);
            let end = item.prefetched + count;
            let finishes_prompt = end == item.prompt_tokens;
            rows.push(PrefillRow {
                request: item.request,
                slot,
                tokens: item.prefetched..end,
                finishes_prompt,
            });
            budget -= count;
            if !finishes_prompt || budget == 0 || self.yoco_keep != 0 {
                break;
            }
        }
        rows
    }

    /// Rows of one packed dispatch of the elected kind, in waiting order.
    fn packed_prefill_rows(&self) -> Vec<PrefillRow> {
        self.packed_rows_of(self.prefill_kind)
    }

    /// Rows of one packed dispatch of `kind` (the producer-after-tail vote asks for producer rows
    /// before the election). A dual-geometry engine (`long_budget` set) runs every short prompt
    /// on the short geometry at the short tier's packed rows, exactly as on that tier, and the
    /// first long prompt's chunks in dispatches of their own on the long geometry (its packed
    /// rows): when no short rows are ready and no request decodes on any rank (a prefill dispatch
    /// stops every rank's decode), or once `long_prefill_interval` decode steps of the group passed
    /// since its last chunk (also ahead of short rows).
    fn packed_rows_of(&self, kind: Option<PrefillKind>) -> Vec<PrefillRow> {
        if self.long_budget == 0 {
            return self.packed_rows_with(kind, self.packed_budget, |_| true);
        }
        let short = self.packed_rows_with(kind, self.packed_budget, |item| !self.is_long(item));
        let waited = self.decode_since_long >= self.long_prefill_interval;
        let idle = self.group_decode_idle && !self.running.iter().flatten().any(|active| !active.finished());
        if waited || (short.is_empty() && idle) {
            if let Some(long) = self.waiting.iter().find(|item| self.is_long(item)) {
                let rows = self.packed_rows_with(kind, self.long_budget, |item| item.request == long.request);
                if !rows.is_empty() {
                    return rows;
                }
            }
        }
        short
    }

    /// A prompt that runs on the long geometry: longer than the short tier.
    fn is_long(&self, item: &Waiting) -> bool {
        self.long_budget != 0 && item.prompt_tokens > self.long_threshold
    }

    /// [`Self::packed_rows_of`] for the waiting requests `admit` keeps, within `dispatch_budget`.
    fn packed_rows_with(
        &self, kind: Option<PrefillKind>, dispatch_budget: usize, admit: impl Fn(&Waiting) -> bool,
    ) -> Vec<PrefillRow> {
        let mut budget = dispatch_budget;
        let mut rows = Vec::new();
        // Vision budget (`r11_vision_budget`): estimated tower time taken so far, and whether a request
        // of this dispatch brought images (the first such request is always taken).
        let (mut vision_used, mut vision_any) = (0.0f64, false);
        match kind {
            None => {}
            Some(PrefillKind::Tail) => {
                budget = budget.min(TAIL_DISPATCH_ROWS_MAX);
                // Short prompts (split 0) take free slots in waiting order.
                let mut free_slots = self.slot_grant();
                // With short-prompt tails a ready tail may sit behind a prompt that has not
                // started, so every ready tail in waiting order is taken (the frozen path keeps
                // stopping at the first item that is not a ready tail).
                let skip = self.short_prompt_tail;
                // Refill overtake: a refill round leaves the next producer dispatch its slots.
                let mut starts_left = if self.refill_round && self.overtakes() {
                    self.free_slot_count().saturating_sub(self.producer_reserve())
                } else {
                    usize::MAX
                };
                // Producer slot reserve: the free slots left, and the unstarted producer prompts
                // seen so far whose rows start within one producer dispatch (`producer_reserve`'s walk).
                let reserve = skip && self.producer_slot_reserve;
                let (mut free_left, mut ahead, mut producer_budget) = (self.free_slot_count(), 0usize, dispatch_budget);
                for item in self.waiting.iter().filter(|item| admit(item)) {
                    if reserve && item.slot.is_none() && producer_budget > 0 {
                        let split = self.producer_split(item);
                        if item.prefetched < split {
                            ahead += 1;
                            producer_budget = producer_budget
                                .saturating_sub(split - item.prefetched + self.tail_budget(item));
                        }
                    }
                    let tail = self.tail_budget(item);
                    if tail > budget {
                        break;
                    }
                    let split = self.producer_split(item);
                    // Vision budget: the estimated tower time of the images this tail meets.
                    let new_images = self.vision_cost(item, split, item.prompt_tokens);
                    if new_images > 0.0 && self.vision_budget.0 != 0.0 && vision_any && vision_used + new_images > self.vision_budget.0 {
                        if skip {
                            continue;
                        }
                        break;
                    }
                    let slot = match item.slot {
                        Some(slot) if item.prefetched == split => slot,
                        // Prefix cache: a hit at its `tail_from` starts with its tail as well.
                        None if item.prefetched == split && (split == 0 || item.tail_from == Some(split))
                            && starts_left > 0 && (!reserve || free_left > ahead) =>
                        {
                            match free_slots.take(self.admit_need(item)) {
                                Some(slot) => {
                                    starts_left -= 1;
                                    free_left -= 1;
                                    slot
                                }
                                None => break,
                            }
                        }
                        _ if skip => continue,
                        _ => break,
                    };
                    rows.push(PrefillRow { request: item.request, slot, tokens: split..item.prompt_tokens, finishes_prompt: true });
                    budget -= tail;
                    if new_images > 0.0 {
                        vision_used += new_images;
                        vision_any = true;
                    }
                }
            }
            Some(PrefillKind::Producer) => {
                let mut free_slots = self.slot_grant();
                for item in self.waiting.iter().filter(|item| admit(item)) {
                    let split = self.producer_split(item);
                    if item.prefetched >= split {
                        // A ready tail waits for the next tail dispatch.
                        continue;
                    }
                    let need = self.admit_need(item);
                    let Some(slot) = item.slot.or_else(|| free_slots.take(need)) else { break };
                    // Cache-hit check (`DS41F_OSS_SPLIT_AT`): a forced cut at H (0 < H < split)
                    // ends the first chunk at H; [H, split) follows in the next dispatch.
                    // Prefix cache (interface B): a request's own snapshot point takes precedence.
                    let cut = item.snapshot_point.or(self.split_at).filter(|&h| item.prefetched < h && h < split);
                    if let Some(h) = cut {
                        let mut count = h - item.prefetched;
                        if count > budget {
                            // A cut beyond this dispatch's budget: an aligned partial chunk toward
                            // it (never past it), as an uncut prompt would take.
                            let align = self.chunk_align;
                            let end = self.image_safe_end(item, item.prefetched,
                                                          item.prefetched + budget / align * align, h, rows.is_empty());
                            count = end - item.prefetched;
                            if count == 0 || count > budget {
                                break;
                            }
                        }
                        budget -= count;
                        rows.push(PrefillRow {
                            request: item.request,
                            slot,
                            tokens: item.prefetched..item.prefetched + count,
                            finishes_prompt: false,
                        });
                        if budget == 0 {
                            break;
                        }
                        continue;
                    }
                    // Vision budget: a later request stops before its first image that does not fit
                    // (FIFO: it, and those behind it, wait for the next dispatch).
                    let limit = self.vision_end(item, split, vision_used, vision_any);
                    if limit == item.prefetched {
                        break;
                    }
                    let need = limit - item.prefetched;
                    // A chunk that completes the producer rows also reserves the tail's budget.
                    let tail = if limit == split { self.tail_budget(item) } else { 0 };
                    let count = if need + tail <= budget {
                        budget -= need + tail;
                        need
                    } else {
                        // A partial chunk keeps the proven 1024-row chunk alignment (or
                        // `DS41F_OSS_CHUNK_ALIGN`: a multiple of 128 for prefix-cache resumes).
                        let align = self.chunk_align;
                        let count = budget.min(need) / align * align;
                        // No chunk boundary inside an image.
                        let end = self.image_safe_end(item, item.prefetched, item.prefetched + count,
                                                      limit, rows.is_empty());
                        let count = end - item.prefetched;
                        budget = budget.saturating_sub(count);
                        count
                    };
                    if count == 0 {
                        break;
                    }
                    let new_images = self.vision_cost(item, item.prefetched, item.prefetched + count);
                    if new_images > 0.0 {
                        vision_used += new_images;
                        vision_any = true;
                    }
                    rows.push(PrefillRow {
                        request: item.request,
                        slot,
                        tokens: item.prefetched..item.prefetched + count,
                        finishes_prompt: false,
                    });
                    if budget == 0 {
                        break;
                    }
                }
            }
        }
        rows
    }

    /// Commit only after the scheduled model outputs can be delivered. The
    /// consumer uses request IDs to publish tokens and refill released slots.
    pub(super) fn commit(&mut self, dispatch: Dispatch) -> Result<Vec<Finished>, String> {
        self.commit_with_counts(dispatch, None)
    }

    /// A verify step emits `counts[i]` tokens for decode row i (accepted drafts plus
    /// the bonus token), capped at the request's output length.
    pub(super) fn commit_with_counts(
        &mut self,
        dispatch: Dispatch,
        counts: Option<&[usize]>,
    ) -> Result<Vec<Finished>, String> {
        if let (Work::Decode { rows, .. }, Some(counts)) = (&dispatch.work, counts) {
            if counts.len() != rows.len() || counts.iter().any(|&count| count == 0) {
                return Err("Verify counts must give one positive count per decode row".into());
            }
        }
        let phase = match &dispatch.work {
            Work::Prefill(_) => Phase::Prefill,
            Work::Decode { .. } => Phase::Decode,
        };
        if dispatch != self.plan(phase, dispatch.at_or_below_cache_watermark) {
            return Err("Scheduler dispatch is stale or does not match local request state".into());
        }
        let mut finished = Vec::new();
        match dispatch.work {
            Work::Prefill(rows) if self.packed() => {
                let long_rows = rows.iter().any(|row| {
                    self.waiting.iter().any(|item| item.request == row.request && self.is_long(item))
                });
                if long_rows {
                    self.decode_since_long = 0;
                }
                // Several requests can be mid-prompt; match rows by request id.
                for row in rows {
                    let index = self.waiting.iter().position(|item| item.request == row.request)
                        .expect("planned pending request");
                    if row.finishes_prompt {
                        let waiting = self.waiting.remove(index).expect("planned pending request");
                        let running = Running {
                            request: waiting.request,
                            prompt_tokens: waiting.prompt_tokens,
                            ready_tokens: 1,
                            output_tokens: waiting.output_tokens,
                            reserved_tokens: self.lazy_long_tokens(waiting.prompt_tokens, waiting.output_tokens),
                            upgrade_waited: false,
                        };
                        // A one-token request completes at its prefill; report it now
                        // (its slot is retired by the next decode step, as for any finished
                        // request). The frozen 1024-token workload never takes this branch.
                        if running.finished() {
                            finished.push(Finished { request: row.request, slot: row.slot });
                        }
                        self.running[row.slot] = Some(running);
                    } else {
                        let waiting = &mut self.waiting[index];
                        waiting.prefetched = row.tokens.end;
                        waiting.slot = Some(row.slot);
                    }
                }
                self.last_prefill_producer = self.prefill_kind == Some(PrefillKind::Producer);
                self.last_prefill_tail = self.prefill_kind == Some(PrefillKind::Tail);
                self.prefill_kind = None;
                // A refill round keeps the vote cadence: the next regular vote comes on time.
                if !std::mem::take(&mut self.refill_round) {
                    self.decode_step = 0;
                }
                self.prefill_streak += 1;
            }
            Work::Prefill(rows) => {
                for row in rows {
                    if row.finishes_prompt {
                        let waiting = self.waiting.pop_front().expect("planned pending request");
                        self.running[row.slot] = Some(Running {
                            request: waiting.request,
                            prompt_tokens: waiting.prompt_tokens,
                            ready_tokens: 1,
                            output_tokens: waiting.output_tokens,
                            reserved_tokens: self.lazy_long_tokens(waiting.prompt_tokens, waiting.output_tokens),
                            upgrade_waited: false,
                        });
                    } else {
                        let waiting = self
                            .waiting
                            .front_mut()
                            .expect("planned prefill continuation");
                        waiting.prefetched = row.tokens.end;
                        waiting.slot = Some(row.slot);
                    }
                }
                self.decode_step = 0;
                self.prefill_streak += 1;
            }
            Work::Decode { rows, .. } => {
                // Every decode dispatch is a decode step of the whole group (a rank without rows
                // runs the placeholder in it), so it counts toward a long chunk's wait.
                self.decode_since_long = self.decode_since_long.saturating_add(1);
                self.prefill_streak = 0;
                self.last_prefill_producer = false;
                self.last_prefill_tail = false;
                self.round_extended = false;
                self.refill_round = false;
                self.prefill_kind = None;
                // The corresponding reference phase removes completed entries
                // before it schedules live rows, including on an empty decode.
                for slot in &mut self.running {
                    if slot.as_ref().is_some_and(Running::finished) {
                        *slot = None;
                    }
                }
                for (index, row) in rows.iter().enumerate() {
                    let active = self.running[row.slot]
                        .as_mut()
                        .expect("planned running slot");
                    let emitted = counts.map_or(1, |counts| counts[index]);
                    active.ready_tokens = (active.ready_tokens + emitted).min(active.output_tokens);
                    if active.finished() {
                        finished.push(Finished {
                            request: row.request,
                            slot: row.slot,
                        });
                    }
                }
                self.decode_step += 1;
            }
        }
        self.grant_upgrades();
        self.step += 1;
        Ok(finished)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abort_drops_waiting_requests_and_finishes_running_ones() {
        let mut scheduler = DecodeScheduler::new(8).unwrap();
        scheduler.submit_with_output(7, 512, 16).unwrap();
        scheduler.submit_with_output(8, 512, 16).unwrap();
        assert_eq!(scheduler.abort(7), Aborted::Waiting(None));
        assert_eq!(scheduler.waiting.iter().map(|w| w.request).collect::<Vec<_>>(), [8]);
        assert_eq!(scheduler.abort(7), Aborted::Unknown);
        // A waiting request that holds a slot hands it back for the progress record.
        scheduler.waiting[0].slot = Some(2);
        assert_eq!(scheduler.abort(8), Aborted::Waiting(Some(2)));
        // A running request is planned no more and freed by the next decode commit.
        scheduler.running[1] = Some(Running { request: 9, prompt_tokens: 512, ready_tokens: 3, output_tokens: 16, reserved_tokens: 528, upgrade_waited: false });
        scheduler.running[3] = Some(Running { request: 10, prompt_tokens: 512, ready_tokens: 3, output_tokens: 16, reserved_tokens: 528, upgrade_waited: false });
        assert_eq!(scheduler.abort(9), Aborted::Running(1));
        assert_eq!(scheduler.abort(9), Aborted::Unknown);
        let Work::Decode { rows, .. } = scheduler.plan(Phase::Decode, true).work else { panic!("decode") };
        assert_eq!(rows.iter().map(|r| r.request).collect::<Vec<_>>(), [10]);
        let dispatch = scheduler.plan(Phase::Decode, true);
        scheduler.commit(dispatch).unwrap();
        assert!(scheduler.running[1].is_none());
        assert!(scheduler.running[3].is_some());
    }

    #[test]
    fn g1024_preserves_full_width_refill_and_idle_steps_across_the_warmup_boundary() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        for (initial_idle, expected_idle) in [(0, 28), (26, 54)] {
            assert!(!scheduler.has_unfinished());
            let (mut issued, mut completed) = (32, 0);
            let (mut prefill, mut real, mut idle, mut peak_blocks) = (0, 0, 0, 0);
            let mut last_position = 0;
            for i in 0..issued {
                scheduler.submit(i, 8192).unwrap();
            }
            while scheduler.has_unfinished() {
                peak_blocks = peak_blocks.max(scheduler.allocated_kv_blocks());
                let phase = match scheduler.prefill_vote() {
                    Some(vote) if vote.elects_prefill(8 * usize::from(scheduler.wants_prefill(true)), 8) =>
                        Phase::after_prefill_votes(true, !scheduler.prefill_rows(true).is_empty()),
                    _ => Phase::Decode,
                };
                let dispatch = scheduler.plan(phase, true);
                match &dispatch.work {
                    Work::Prefill(rows) => {
                        if prefill == 0 { assert_eq!(idle, initial_idle); }
                        assert_eq!(rows.len(), 1);
                        assert_eq!(rows[0].tokens.len(), 1024);
                        prefill += 1;
                    }
                    Work::Decode { rows, graph_bucket: 1 } if rows.is_empty() => idle += 1,
                    Work::Decode { rows, graph_bucket: 32 } => {
                        assert_eq!(rows.len(), 32);
                        last_position = rows[0].position;
                        assert!(rows.iter().all(|row| row.position == last_position));
                        real += 1;
                    }
                    work => panic!("Unexpected partial-width G1024 dispatch: {work:?}"),
                }
                for _ in scheduler.commit(dispatch).unwrap() {
                    assert_eq!(last_position, 9214);
                    completed += 1;
                    if issued < 64 {
                        scheduler.submit(issued, 8192).unwrap();
                        issued += 1;
                    }
                }
            }
            assert_eq!((issued, completed, prefill, real, idle, peak_blocks), (64, 64, 512, 2046, expected_idle, 2304));
        }
    }

    #[test]
    fn r11_yoco_keep_splits_each_prompt_into_producer_chunks_and_one_tail() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        assert!(scheduler.submit(0, 16).is_err());
        for request in 0..32 {
            scheduler.submit(request, 8192).unwrap();
        }
        assert!(scheduler.set_yoco_keep(0).is_err());
        let mut seen = Vec::new();
        while scheduler.waiting_count() != 0 {
            let dispatch = scheduler.plan(Phase::Prefill, true);
            let Work::Prefill(rows) = &dispatch.work else { unreachable!() };
            assert_eq!(rows.len(), 1);
            seen.push((rows[0].request, rows[0].tokens.clone(), rows[0].finishes_prompt));
            scheduler.commit(dispatch).unwrap();
        }
        assert_eq!(seen.len(), 32 * 9);
        for (request, chunks) in seen.chunks(9).enumerate() {
            let mut expected: Vec<_> = (0..7).map(|i| (request, i * 1024..(i + 1) * 1024, false)).collect();
            expected.push((request, 7168..8048, false));
            expected.push((request, 8048..8192, true));
            assert_eq!(chunks, expected.as_slice());
        }
        assert_eq!(scheduler.running_count(), 32);
    }

    #[test]
    fn r11_mixed_output_lengths_complete_with_partial_widths_and_refill() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        let output = |request: usize| 64 + (request * 97) % 961;
        let (mut issued, mut completed, mut partial, mut prefill_rounds) = (0, 0, 0, 0);
        for request in 0..32 {
            scheduler.submit_with_output(request, 8192, output(request)).unwrap();
            issued += 1;
        }
        assert!(scheduler.submit_with_output(99, 8192, 1025).is_err());
        let mut produced = vec![0usize; 64];
        while scheduler.has_unfinished() {
            let phase = match scheduler.prefill_vote() {
                Some(vote) if vote.elects_prefill(8 * usize::from(scheduler.wants_prefill(true)), 8) =>
                    Phase::after_prefill_votes(true, !scheduler.prefill_rows(true).is_empty()),
                _ => Phase::Decode,
            };
            let dispatch = scheduler.plan(phase, true);
            match &dispatch.work {
                Work::Prefill(rows) => {
                    prefill_rounds += 1;
                    for row in rows.iter().filter(|row| row.finishes_prompt) {
                        produced[row.request] += 1;
                    }
                }
                Work::Decode { rows, .. } => {
                    partial += usize::from(!rows.is_empty() && rows.len() < 32);
                    for row in rows {
                        produced[row.request] += 1;
                    }
                }
            }
            for finished in scheduler.commit(dispatch).unwrap() {
                assert_eq!(produced[finished.request], output(finished.request));
                completed += 1;
                if issued < 64 {
                    scheduler.submit_with_output(issued, 8192, output(issued)).unwrap();
                    issued += 1;
                }
            }
        }
        assert_eq!((issued, completed), (64, 64));
        assert!(partial > 100 && prefill_rounds == 64 * 8, "{partial} {prefill_rounds}");
    }

    #[test]
    fn r11_prefill_round_continues_with_any_until_the_budget() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_prefill_round_limit(64);
        assert_eq!(scheduler.prefill_vote(), Some(PrefillVote::All));
        scheduler.submit(0, 8192).unwrap();
        advance(&mut scheduler, Phase::Prefill);
        // Within the round the vote is ANY even at decode step 0.
        for _ in 1..64 {
            assert_eq!(scheduler.prefill_vote(), Some(PrefillVote::Any));
            advance(&mut scheduler, Phase::Prefill);
        }
        // The round ends at the dispatch limit; a decode dispatch also ends it.
        assert_eq!(scheduler.prefill_vote(), Some(PrefillVote::All));
        advance(&mut scheduler, Phase::Decode);
        assert_eq!(scheduler.prefill_vote(), None);
    }

    fn dual_scheduler(interval: u64) -> DecodeScheduler {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(1 << 20), true, 1024);
        scheduler.set_long_prefill(32784, 2048, interval);
        scheduler
    }

    fn prefill_of(scheduler: &mut DecodeScheduler, tail: bool) -> Vec<(usize, Range<usize>)> {
        scheduler.elect_prefill_kind(tail);
        let dispatch = scheduler.plan(Phase::Prefill, true);
        let Work::Prefill(rows) = &dispatch.work else { panic!("prefill") };
        let rows = rows.iter().map(|row| (row.request, row.tokens.clone())).collect();
        scheduler.commit(dispatch).unwrap();
        rows
    }

    fn decode_steps(scheduler: &mut DecodeScheduler, steps: usize) {
        for _ in 0..steps {
            let dispatch = scheduler.plan(Phase::Decode, true);
            scheduler.commit(dispatch).unwrap();
        }
    }

    /// Dual geometry (1M default, 12-04): alone, a long prompt's chunks run back to back at the
    /// long budget (2048 rows on the 1M tier), producer rows then its tail.
    #[test]
    fn dual_geometry_runs_a_lone_long_prompt_back_to_back_at_the_long_budget() {
        let mut scheduler = dual_scheduler(16);
        let prompt = 40_000 + 140;
        scheduler.submit(0, prompt).unwrap();
        let tail = yoco_tail_rows(140);
        let split = prompt - tail;
        let mut end = 0;
        let mut chunks = 0;
        while end < split {
            let rows = prefill_of(&mut scheduler, false);
            // A chunk takes the rest when the rest and the tail fit, else 1024-aligned rows.
            let need = split - end;
            let next = if need + tail <= 2048 { split } else { end + need.min(2048) / 1024 * 1024 };
            assert_eq!(rows, vec![(0, end..next)], "producer chunk");
            end = next;
            chunks += 1;
        }
        assert!(chunks >= 19, "{chunks}");
        assert_eq!(prefill_of(&mut scheduler, true), vec![(0, split..prompt)], "tail");
        assert_eq!(scheduler.running_count(), 1);
    }

    /// Short prompts keep the short tier's packed rows (65,536) and run first, around a long prompt
    /// that waits; once requests decode, the long prompt's next chunk waits the interval of decode
    /// steps, then runs alone (ahead of short rows), and the wait starts again.
    #[test]
    fn dual_geometry_keeps_short_prompts_on_the_short_budget_and_throttles_long_chunks() {
        let mut scheduler = dual_scheduler(4);
        scheduler.submit(0, 40_000).unwrap();
        for request in 1..=8 {
            scheduler.submit(request, 8192).unwrap();
        }
        let split = 8192 - yoco_tail_rows(140);
        // The eight short prompts' producer rows fill one short dispatch; the long prompt waits.
        let rows = prefill_of(&mut scheduler, false);
        assert_eq!(rows, (1..=8).map(|request| (request, 0..split)).collect::<Vec<_>>());
        let rows = prefill_of(&mut scheduler, true);
        assert_eq!(rows.len(), 8, "the short tails");
        assert!(rows.iter().all(|(request, _)| *request != 0));
        // Requests decode now: no short rows are ready, but the long chunk waits 4 decode steps.
        assert!(prefill_of(&mut scheduler, false).is_empty());
        decode_steps(&mut scheduler, 3);
        assert!(prefill_of(&mut scheduler, false).is_empty(), "3 of 4 decode steps");
        decode_steps(&mut scheduler, 1);
        assert_eq!(prefill_of(&mut scheduler, false), vec![(0, 0..2048)]);
        // The wait starts again after a long chunk, also ahead of a short prompt that arrives.
        scheduler.submit(9, 8192).unwrap();
        assert_eq!(prefill_of(&mut scheduler, false), vec![(9, 0..split)], "short rows run while the long chunk waits");
        decode_steps(&mut scheduler, 4);
        scheduler.submit(10, 8192).unwrap();
        assert_eq!(prefill_of(&mut scheduler, false), vec![(0, 2048..4096)], "the long chunk goes first once it waited");
    }

    /// A prefill dispatch stops every rank: while another rank decodes (the group's decode vote is
    /// not idle), a long chunk waits the interval even on a rank with nothing else to do, and every
    /// decode step of the group counts, this rank's placeholder steps too; once the whole group is
    /// idle the chunks run back to back again.
    #[test]
    fn dual_geometry_throttles_long_chunks_while_another_rank_decodes() {
        let mut scheduler = dual_scheduler(4);
        scheduler.submit(0, 40_000).unwrap();
        scheduler.set_group_decode_idle(false);
        assert!(prefill_of(&mut scheduler, false).is_empty(), "another rank decodes");
        decode_steps(&mut scheduler, 3);
        assert!(prefill_of(&mut scheduler, false).is_empty(), "3 of 4 group decode steps");
        decode_steps(&mut scheduler, 1);
        assert_eq!(prefill_of(&mut scheduler, false), vec![(0, 0..2048)]);
        assert!(prefill_of(&mut scheduler, false).is_empty(), "the wait starts again");
        scheduler.set_group_decode_idle(true);
        assert_eq!(prefill_of(&mut scheduler, false), vec![(0, 2048..4096)], "the whole group idle");
    }

    /// The long prefill interval (decode steps per 2,048 rows of a long prompt, DeepSeek-V4-Pro's
    /// unit) in decode steps per long chunk of this engine: the default 1 (Pro's 4 passes per
    /// 8,192-row block) is 1 step for the 1M tier's 2,048-row chunks and 8 for the 128K tier's
    /// 16,384 rows; the earlier default 16 stays 16 per 1M chunk.
    #[test]
    fn long_prefill_interval_converts_to_decode_steps_per_long_chunk() {
        assert_eq!(long_interval_of(1, 2048), 1);
        assert_eq!(long_interval_of(1, 16384), 8);
        assert_eq!(long_interval_of(16, 2048), 16);
        assert_eq!(long_interval_of(1, 1024), 1, "rounded up");
        assert_eq!(long_interval_of(0, 2048), 0, "no wait");
        assert_eq!(long_interval_of(1, 0), 0, "no long chunks");
    }

    /// Serving's long prefill pacing: while some rank has a long prompt to prefill, a prefill vote
    /// (Any) comes every `long_prefill_interval` decode steps instead of the 70 / 100-step cadence;
    /// without one, or with one geometry, the cadence is unchanged.
    #[test]
    fn long_pacing_votes_every_interval_while_a_long_prompt_waits() {
        let votes = |scheduler: &mut DecodeScheduler| (1..=12u64).filter_map(|step| {
            scheduler.decode_step = step;
            scheduler.prefill_vote().map(|vote| (step, vote))
        }).collect::<Vec<_>>();
        let mut scheduler = dual_scheduler(3);
        assert!(scheduler.long_pacing());
        assert!(votes(&mut scheduler).is_empty(), "no long prompt: the 70-step cadence");
        scheduler.set_group_long_active(true);
        assert_eq!(votes(&mut scheduler), [3, 6, 9, 12].map(|step| (step, PrefillVote::Any)));
        scheduler.set_long_prefill(0, 0, 3);
        assert!(!scheduler.long_pacing());
        assert!(votes(&mut scheduler).is_empty(), "one geometry");
    }

    /// With the pacing on, a long prompt beside decoding requests gets a chunk after every
    /// `long_prefill_interval` decode steps through the votes alone (no short prompt arrives, the
    /// 70-step vote is far), its tail included; its pending bit clears once its prompt is done.
    #[test]
    fn long_pacing_gives_a_long_prompt_a_chunk_every_interval() {
        for interval in [1, 3] {
            let mut scheduler = dual_scheduler(interval);
            for request in 1..=4 {
                scheduler.submit_with_output(request, 128, 1000).unwrap();
            }
            assert_eq!(prefill_of(&mut scheduler, true).len(), 4, "the short prompts are all tail");
            scheduler.submit(0, 40_000).unwrap();
            scheduler.set_group_decode_idle(false);
            scheduler.set_group_long_active(scheduler.long_pending_after(&[]));
            let (mut gaps, mut since) = (Vec::new(), 0);
            for _ in 0..1000 {
                let mut ran = false;
                if scheduler.prefill_vote().is_some() && scheduler.wants_prefill(true) {
                    scheduler.elect_prefill_kind(scheduler.has_ready_tail());
                    let dispatch = scheduler.plan(Phase::Prefill, true);
                    let Work::Prefill(rows) = &dispatch.work else { panic!("prefill") };
                    if !rows.is_empty() {
                        assert!(rows.iter().all(|row| row.request == 0), "only the long prompt waits");
                        scheduler.commit(dispatch).unwrap();
                        // The vote after the dispatch (serve_rank, Vote::PrefillLong).
                        scheduler.set_group_long_active(scheduler.long_pending_after(&[]));
                        gaps.push(since);
                        since = 0;
                        ran = true;
                    }
                }
                if !ran {
                    decode_steps(&mut scheduler, 1);
                    since += 1;
                }
                if !scheduler.waiting.iter().any(|item| item.request == 0) {
                    break;
                }
            }
            assert!(gaps.len() >= 20, "{gaps:?}");
            assert!(gaps[1..].iter().all(|&gap| gap == interval as usize), "interval {interval}: {gaps:?}");
            assert!(!scheduler.group_long_active, "cleared with the last chunk");
            assert_eq!(scheduler.running_count(), 5);
        }
    }

    /// Without the split (one geometry) the long prompt shares the dispatch at the process budget.
    #[test]
    fn one_geometry_packs_long_and_short_prompts_together() {
        let mut scheduler = dual_scheduler(4);
        scheduler.set_long_prefill(0, 0, 4);
        scheduler.submit(0, 40_000).unwrap();
        scheduler.submit(1, 8192).unwrap();
        let rows = prefill_of(&mut scheduler, false);
        assert_eq!(rows.iter().map(|(request, _)| *request).collect::<Vec<_>>(), vec![0, 1]);
    }

    fn eager_scheduler() -> DecodeScheduler {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_prefill_eager(true);
        scheduler
    }

    /// Eager prefill: the eager bits follow free slots against one full producer dispatch (8 prompts
    /// of 8192 tokens fit 65,536 rows with their tails); a queue that fills one holds above the
    /// watermark; the bits are silent when off, unpacked or with nothing waiting.
    #[test]
    fn r12opt_eager_bits_follow_free_slots_against_a_full_dispatch() {
        let mut scheduler = eager_scheduler();
        assert_eq!(scheduler.eager_bits(true), 0, "nothing waiting");
        for request in 0..40 {
            scheduler.submit(request, 8192).unwrap();
        }
        // 32 free slots, 40 waiting: a full dispatch can start.
        assert_eq!(scheduler.eager_bits(true), EAGER_FULL);
        assert_eq!(scheduler.eager_bits(false), EAGER_HOLDS, "above the watermark");
        scheduler.set_prefill_eager_mode(PrefillEager::Idle);
        assert_eq!(scheduler.eager_bits(true), 0, "idle mode has no round vote");
        assert!(scheduler.prefill_eager() && !scheduler.prefill_eager_full());
        scheduler.set_prefill_eager(false);
        assert_eq!(scheduler.eager_bits(true), 0, "switch off");
        scheduler.set_prefill_eager(true);
        // Run the four producer + tail rounds that fill the 32 slots.
        let mut rounds = 0;
        while scheduler.running_count() < 32 {
            let (phase, dispatch) = packed_step(&mut scheduler);
            assert_eq!(phase, Phase::Prefill);
            scheduler.commit(dispatch).unwrap();
            rounds += 1;
        }
        assert_eq!(rounds, 8);
        // No free slot, 8 waiting: holds.
        assert_eq!(scheduler.eager_bits(true), EAGER_HOLDS);
        // Finish 5 requests: retired by the next decode step, then 5 of 8 can start: work, holds.
        let mut counts = vec![1; 32];
        let dispatch = scheduler.plan(Phase::Decode, true);
        let Work::Decode { rows, .. } = &dispatch.work else { panic!() };
        for (index, row) in rows.iter().enumerate() {
            if row.request < 5 {
                counts[index] = G1024_OUTPUT_TOKENS;
            }
        }
        assert_eq!(scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap().len(), 5);
        assert_eq!(scheduler.eager_bits(true), EAGER_HOLDS, "finished slots are not retired yet");
        scheduler.commit(scheduler.plan(Phase::Decode, true)).unwrap();
        assert_eq!(scheduler.eager_bits(true), EAGER_HOLDS, "5 of 8 can start");
        // Three more: 8 free slots for the 8 waiting prompts: work, no hold.
        let dispatch = scheduler.plan(Phase::Decode, true);
        let Work::Decode { rows, .. } = &dispatch.work else { panic!() };
        let counts: Vec<usize> = rows.iter().map(|row| if row.request < 8 { G1024_OUTPUT_TOKENS } else { 1 }).collect();
        scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap();
        scheduler.commit(scheduler.plan(Phase::Decode, true)).unwrap();
        assert_eq!(scheduler.eager_bits(true), EAGER_FULL);
        // Unpacked schedulers never vote eagerly.
        scheduler.set_packed_budget(0);
        assert!(!scheduler.prefill_eager());
        assert_eq!(scheduler.eager_bits(true), 0);
    }

    /// Eager prefill: a remainder shorter than a dispatch neither starts a round nor holds one.
    #[test]
    fn r12opt_eager_bits_leave_a_short_remainder_silent() {
        let mut scheduler = eager_scheduler();
        for request in 0..3 {
            scheduler.submit(request, 8192).unwrap();
        }
        assert_eq!(scheduler.eager_bits(true), 0);
        assert_eq!(scheduler.eager_bits(false), 0);
        for request in 3..8 {
            scheduler.submit(request, 8192).unwrap();
        }
        assert_eq!(scheduler.eager_bits(true), EAGER_FULL, "eight fill the dispatch exactly");
    }

    /// Refill overtake: behind prompts that still need their producer rows the head rule asks for no
    /// refill; with overtake a refill round starts the short prompts behind them, but only up to the
    /// slots the next producer dispatch takes (prompts in waiting order whose rows start within the
    /// budget: two whole ones and a partial chunk of the third, not the fourth), and that producer
    /// dispatch then starts all three.
    #[test]
    fn refill_overtake_passes_producer_prompts_and_keeps_their_slots() {
        let make = |overtake: bool| {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            scheduler.set_variable_length(Some(32768), true, 128);
            scheduler.set_refill_slots(8);
            scheduler.set_refill_overtake(overtake);
            for (request, length) in [(1000, 24000), (1001, 16000), (1002, 30000), (1003, 5000)] {
                scheduler.submit_with_output(request, length, 30).unwrap();
            }
            for request in 0..40 {
                scheduler.submit_with_output(request, 100, 30).unwrap();
            }
            scheduler
        };
        assert!(!make(false).wants_refill(true), "the head rule: a producer prompt at the head");
        let mut scheduler = make(true);
        assert_eq!(scheduler.producer_reserve(), 3);
        assert!(scheduler.wants_refill(true));
        scheduler.elect_refill();
        let rows = scheduler.prefill_rows(true);
        assert_eq!(rows.len(), 32 - 3, "the refill leaves the next producer dispatch its three slots");
        assert!(rows.iter().all(|row| row.request < 40 && row.tokens.start == 0 && row.finishes_prompt));
        let dispatch = scheduler.plan(Phase::Prefill, true);
        scheduler.commit(dispatch).unwrap();
        assert!(!scheduler.wants_refill(true), "three free slots, all reserved");
        scheduler.elect_prefill_kind(false);
        let rows = scheduler.prefill_rows(true);
        let started: Vec<usize> = rows.iter().map(|row| row.request).collect();
        assert_eq!(started, vec![1000, 1001, 1002]);
        assert!(rows.iter().all(|row| row.tokens.start == 0 && !row.finishes_prompt));
    }

    /// Producer slot reserve: with eight free slots and a producer prompt at the head, the tail
    /// dispatch leaves it one slot (seven short prompts, not eight) and the producer dispatch then
    /// starts it there; with as many producer prompts ahead as free slots no tail row starts, so the
    /// round elects the producer dispatch (no ready tail counts). A short prompt ahead of the
    /// producer prompts still starts. Off, every free slot goes to the short prompts.
    #[test]
    fn producer_slot_reserve_keeps_slots_for_earlier_producer_prompts() {
        let make = |reserve: bool, longs: usize, short_first: bool| {
            let mut scheduler = DecodeScheduler::new_g1024_width(8).unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            scheduler.set_variable_length(Some(32768), true, 128);
            scheduler.set_producer_slot_reserve(reserve);
            if short_first {
                scheduler.submit_with_output(99, 100, 30).unwrap();
            }
            for request in 0..longs {
                scheduler.submit_with_output(1000 + request, 3000, 30).unwrap();
            }
            for request in 0..10 {
                scheduler.submit_with_output(request, 100, 30).unwrap();
            }
            scheduler
        };
        let tail_rows = |scheduler: &mut DecodeScheduler| {
            scheduler.elect_prefill_kind(true);
            scheduler.prefill_rows(true).iter().map(|row| row.request).collect::<Vec<_>>()
        };
        assert_eq!(tail_rows(&mut make(false, 1, false)), (0..8).collect::<Vec<_>>(), "off: every free slot to the tails");
        let mut scheduler = make(true, 1, false);
        assert!(scheduler.has_ready_tail());
        assert_eq!(tail_rows(&mut scheduler), (0..7).collect::<Vec<_>>(), "one slot kept for the producer prompt ahead");
        let dispatch = scheduler.plan(Phase::Prefill, true);
        scheduler.commit(dispatch).unwrap();
        scheduler.elect_prefill_kind(false);
        let rows = scheduler.prefill_rows(true);
        assert_eq!(rows.iter().map(|row| (row.request, row.tokens.start)).collect::<Vec<_>>(), vec![(1000, 0)]);

        let mut all_reserved = make(true, 8, false);
        assert!(!all_reserved.has_ready_tail(), "every free slot reserved: the round elects the producer dispatch");
        assert!(tail_rows(&mut all_reserved).is_empty());
        all_reserved.elect_prefill_kind(false);
        assert_eq!(all_reserved.prefill_rows(true).len(), 8, "the producer dispatch starts all eight");
        let mut head_short = make(true, 7, true);
        assert_eq!(tail_rows(&mut head_short), vec![99],
                   "the short prompt ahead of the producer prompts starts; the seven slots left are theirs");
    }

    /// One rank of a packed run: the elected kind is this rank's own (tails first).
    fn packed_step(scheduler: &mut DecodeScheduler) -> (Phase, Dispatch) {
        let phase = match scheduler.prefill_vote() {
            Some(vote) if vote.elects_prefill(8 * usize::from(scheduler.wants_prefill(true)), 8) => {
                scheduler.elect_prefill_kind(scheduler.has_ready_tail());
                Phase::after_prefill_votes(true, !scheduler.prefill_rows(true).is_empty())
            }
            _ => Phase::Decode,
        };
        let dispatch = scheduler.plan(phase, true);
        (phase, dispatch)
    }

    /// Rank 0 of the variable-length smoke corpus (lengths 7..16383, outputs 1, 17,
    /// 4096; odd prompts submitted as the closed loop's interim (len - 1, output + 1)) must
    /// drain completely under packed YOCO prefill with short-prompt tails.
    #[test]
    fn r12_variable_length_smoke_rank_drains() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(16384), true, 1024);
        let mut combos = Vec::new();
        for length in [7, 129, 143, 144, 145, 8191, 8193, 16383] {
            for output in [1, 17, 4096] {
                if length + output <= 16384 {
                    combos.push((length, output));
                }
            }
        }
        for rank in 0..8 {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(16384), true, 1024);
        let requests: Vec<(usize, usize)> = (0..64).map(|k| combos[(rank + 8 * k) % combos.len()]).collect();
        let submit = |scheduler: &mut DecodeScheduler, index: usize| {
            let (length, output) = requests[index];
            let interim = length % 2;
            scheduler.submit_with_output(index, length - interim, output + interim).unwrap();
        };
        let (mut issued, mut completed) = (0, 0);
        while issued < 32 {
            submit(&mut scheduler, issued);
            issued += 1;
        }
        let mut iterations = 0;
        while scheduler.has_unfinished() {
            iterations += 1;
            assert!(iterations < 200_000, "stalled: waiting {} running {}", scheduler.waiting_count(), scheduler.running_count());
            let (_, dispatch) = packed_step(&mut scheduler);
            for _finished in scheduler.commit(dispatch).unwrap() {
                completed += 1;
                if issued < 64 {
                    submit(&mut scheduler, issued);
                    issued += 1;
                }
            }
        }
        assert_eq!((issued, completed), (64, 64), "rank {rank}");
        }
    }

    /// The same corpus with every prompt at its own length (odd ones included, no
    /// interim) is admitted and drains, and an odd producer/tail split is planned as is.
    #[test]
    fn r12_odd_lengths_are_admitted_whole_and_drain() {
        let mut combos = Vec::new();
        for length in [1, 7, 129, 143, 144, 145, 146, 147, 8191, 8193, 16383] {
            for output in [1, 17, 4096] {
                if length + output <= 16384 {
                    combos.push((length, output));
                }
            }
        }
        for rank in 0..8 {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            scheduler.set_variable_length(Some(16384), true, 1024);
            let requests: Vec<(usize, usize)> = (0..64).map(|k| combos[(rank + 8 * k) % combos.len()]).collect();
            let submit = |scheduler: &mut DecodeScheduler, index: usize| {
                let (length, output) = requests[index];
                scheduler.submit_with_output(index, length, output).unwrap();
            };
            let (mut issued, mut completed) = (0, 0);
            while issued < 32 {
                submit(&mut scheduler, issued);
                issued += 1;
            }
            let mut iterations = 0;
            while scheduler.has_unfinished() {
                iterations += 1;
                assert!(iterations < 200_000, "stalled: waiting {} running {}", scheduler.waiting_count(), scheduler.running_count());
                let (_, dispatch) = packed_step(&mut scheduler);
                for _finished in scheduler.commit(dispatch).unwrap() {
                    completed += 1;
                    if issued < 64 {
                        submit(&mut scheduler, issued);
                        issued += 1;
                    }
                }
            }
            assert_eq!((issued, completed), (64, 64), "rank {rank}");
        }
        // Without the short-prompt tail, a prompt must still be longer than the tail.
        let mut strict = DecodeScheduler::new_g1024().unwrap();
        strict.set_yoco_keep(140).unwrap();
        strict.set_variable_length(Some(16384), false, 1024);
        assert!(strict.submit_with_output(0, 144, 1).is_err());
        assert!(strict.submit_with_output(1, 145, 1).is_ok());
    }

    /// Prefix cache with images (interface E3): only text before the first image is cached; the
    /// snapshot point still ends a producer chunk and the image spans stay with the request.
    #[test]
    fn submit_cached_with_images_caches_only_the_text_before_the_first_image() {
        let new = || {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            scheduler.set_variable_length(Some(16384), true, 128);
            scheduler
        };
        // An image at rows 700..900 of a 3000-row prompt: the last page boundary before it is 640.
        let images = || vec![std::ops::Range { start: 700, end: 900 }];
        assert!(new().submit_cached_with_images(0, 3000, 8, 0, Some(640), images()).is_ok());
        assert!(new().submit_cached_with_images(0, 3000, 8, 128, Some(512), images()).is_ok());
        assert!(new().submit_cached_with_images(0, 3000, 8, 0, Some(768), images()).is_err(), "point past the image start");
        assert!(new().submit_cached_with_images(0, 3000, 8, 768, None, images()).is_err(), "hit past the image start");
        assert!(new().submit_cached_with_images(0, 3000, 8, 0, Some(600), images()).is_err(), "unaligned");
        // A reversed span on purpose (the validation must refuse it).
        let reversed = vec![std::ops::Range { start: 900, end: 700 }];
        assert!(new().submit_cached_with_images(0, 3000, 8, 0, Some(640), reversed).is_err(), "bad span");
        // No images: the same as submit_cached.
        assert!(new().submit_cached_with_images(0, 1000, 8, 0, Some(512), Vec::new()).is_ok());
        // The snapshot point ends a producer chunk; the image spans stay on the request.
        let mut scheduler = new();
        scheduler.submit_cached_with_images(0, 3000, 8, 0, Some(640), images()).unwrap();
        assert_eq!(scheduler.waiting.back().map(|item| item.images.clone()), Some(images()));
        let mut ends = Vec::new();
        for _ in 0..16 {
            let (_, dispatch) = packed_step(&mut scheduler);
            if let Work::Prefill(rows) = &dispatch.work {
                ends.extend(rows.iter().filter(|row| row.request == 0).map(|row| row.tokens.clone()));
            }
            scheduler.commit(dispatch).unwrap();
            if !scheduler.has_unfinished() {
                break;
            }
        }
        assert_eq!(ends.first(), Some(&(0..640)), "{ends:?}");
        assert!(ends.iter().all(|chunk| !(chunk.start < 700 && 700 < chunk.end && chunk.end < 900)), "{ends:?}");
    }

    /// Prefix cache (interface B): a request's own snapshot point ends a producer chunk there;
    /// hits and points must be 128-aligned before the tail, and a hit resumes at the hit.
    #[test]
    fn submit_cached_ends_a_producer_chunk_at_the_snapshot_point() {
        let new = || {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            scheduler.set_variable_length(Some(16384), true, 128);
            scheduler
        };
        let mut scheduler = new();
        scheduler.submit_cached(0, 1000, 8, 0, Some(512)).unwrap();
        let mut ends = Vec::new();
        for _ in 0..8 {
            let (_, dispatch) = packed_step(&mut scheduler);
            if let Work::Prefill(rows) = &dispatch.work {
                ends.extend(rows.iter().filter(|row| row.request == 0).map(|row| row.tokens.clone()));
            }
            scheduler.commit(dispatch).unwrap();
            if !scheduler.has_unfinished() {
                break;
            }
        }
        assert_eq!(ends.first(), Some(&(0..512)), "{ends:?}");
        // A point beyond one dispatch's budget: aligned chunks up to it, then the cut.
        let mut small = new();
        small.set_packed_budget(512);
        small.submit_cached(0, 3000, 8, 0, Some(1280)).unwrap();
        let mut chunks = Vec::new();
        for _ in 0..64 {
            let (_, dispatch) = packed_step(&mut small);
            if let Work::Prefill(rows) = &dispatch.work {
                chunks.extend(rows.iter().filter(|row| row.request == 0).map(|row| row.tokens.clone()));
            }
            small.commit(dispatch).unwrap();
            if !small.has_unfinished() {
                break;
            }
        }
        assert_eq!(chunks[..3], [0..512, 512..1024, 1024..1280], "{chunks:?}");
        assert!(!small.has_unfinished(), "drains");
        // Invalid points: unaligned, inside the tail, not after the hit.
        let mut bad = new();
        assert!(bad.submit_cached(1, 1000, 8, 0, Some(500)).is_err());
        assert!(bad.submit_cached(2, 1000, 8, 0, Some(896)).is_err());
        assert!(bad.submit_cached(3, 1000, 8, 512, Some(512)).is_err());
        assert!(bad.submit_cached(4, 1000, 8, 128, Some(512)).is_ok());
        // The deepest accepted point (keep 140: a 144-row tail): the official 8192-token prompt
        // snapshots at 7936; a producer part of whole pages at its end; no page, no point.
        assert_eq!(bad.deepest_snapshot_point(8192), Some(7936));
        assert_eq!(bad.deepest_snapshot_point(1024 + 144), Some(1024));
        assert_eq!(bad.deepest_snapshot_point(128 + 144), Some(128));
        assert_eq!(bad.deepest_snapshot_point(127 + 144), None);
        for len in [8192, 1000, 1024 + 144, 1025 + 144] {
            let point = bad.deepest_snapshot_point(len).unwrap();
            assert!(new().submit_cached(9, len, 8, 0, Some(point)).is_ok(), "{len}");
            assert!(new().submit_cached(9, len, 8, 0, Some(point + 128)).is_err(), "{len}");
        }
    }

    /// The serving geometry (32K arena, short-prompt tails, 128-row alignment) with `count`
    /// prompts of `len` rows and 8 outputs, cached ones submitted at their deepest snapshot point
    /// or hit there: every prefill dispatch as (request, rows, finishes_prompt).
    fn prefill_dispatches(len: usize, count: usize, cached: bool, hit: bool) -> Vec<Vec<(usize, Range<usize>, bool)>> {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(32768), true, 128);
        for request in 0..count {
            let point = scheduler.deepest_snapshot_point(len);
            match (cached, hit) {
                (false, _) => scheduler.submit_with_output(request, len, 8).unwrap(),
                (true, false) => scheduler.submit_cached(request, len, 8, 0, point).unwrap(),
                (true, true) => scheduler.submit_cached(request, len, 8, point.unwrap(), None).unwrap(),
            }
        }
        let mut dispatches = Vec::new();
        for _ in 0..100_000 {
            if !scheduler.has_unfinished() {
                return dispatches;
            }
            let (_, dispatch) = packed_step(&mut scheduler);
            if let Work::Prefill(rows) = &dispatch.work {
                dispatches.push(rows.iter().map(|row| (row.request, row.tokens.clone(), row.finishes_prompt)).collect());
            }
            scheduler.commit(dispatch).unwrap();
        }
        panic!("the plan drains");
    }

    /// Prefix cache: a snapshot at the deepest point moves the tail start down to it, so the
    /// official prompt runs a 7936-row producer chunk and a 256-row tail in the dispatches an
    /// uncached run takes (same requests, same order: no chunk of its own for the snapshot, no
    /// partial chunk filling the budget the cut used to free). A hit there starts with its tail.
    #[test]
    fn deepest_snapshot_moves_the_tail_start_and_keeps_the_uncached_packing() {
        let uncached = prefill_dispatches(8192, 64, false, false);
        let cached = prefill_dispatches(8192, 64, true, false);
        let moved: Vec<Vec<_>> = uncached.iter().map(|rows| rows.iter().map(|(request, tokens, finishes)| {
            let tokens = match (tokens.start, tokens.end) {
                (start, 8048) => start..7936,
                (8048, 8192) => 7936..8192,
                _ => tokens.clone(),
            };
            (*request, tokens, *finishes)
        }).collect()).collect();
        assert_eq!(cached, moved);
        assert!(uncached.iter().flatten().all(|(_, tokens, _)| tokens.end == 8048 || *tokens == (8048..8192)), "{uncached:?}");
        // A hit at 7936 takes a slot with its tail; the dispatches are the uncached tails.
        let hits = prefill_dispatches(8192, 64, true, true);
        assert!(hits.iter().flatten().all(|(_, tokens, finishes)| *tokens == (7936..8192) && *finishes), "{hits:?}");
        assert_eq!(hits.iter().flatten().count(), 64);
        // A producer part of whole pages: the deepest point is the uncached boundary.
        assert_eq!(prefill_dispatches(1024 + 144, 40, true, false), prefill_dispatches(1024 + 144, 40, false, false));
        let hits = prefill_dispatches(1024 + 144, 40, true, true);
        assert!(hits.iter().flatten().all(|(_, tokens, finishes)| *tokens == (1024..1168) && *finishes), "{hits:?}");
        // A shallower point still ends a producer chunk of its own.
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(32768), true, 128);
        scheduler.submit_cached(0, 8192, 8, 0, Some(7808)).unwrap();
        let (_, dispatch) = packed_step(&mut scheduler);
        assert!(matches!(&dispatch.work, Work::Prefill(rows) if rows[0].tokens == (0..7808)), "{dispatch:?}");
    }

    /// The serving geometry with `DS41F_OSS_SHORT_PROMPT_MAX = max`: every prefill dispatch of
    /// `count` prompts of `len` rows (8 outputs) as (request, rows, finishes_prompt).
    fn short_max_dispatches(len: usize, count: usize, max: usize) -> Vec<Vec<(usize, Range<usize>, bool)>> {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(32768), true, 128);
        scheduler.set_short_prompt_max(max);
        for request in 0..count {
            scheduler.submit_with_output(request, len, 8).unwrap();
        }
        let mut dispatches = Vec::new();
        for _ in 0..100_000 {
            if !scheduler.has_unfinished() {
                return dispatches;
            }
            let (_, dispatch) = packed_step(&mut scheduler);
            if let Work::Prefill(rows) = &dispatch.work {
                dispatches.push(rows.iter().map(|row| (row.request, row.tokens.clone(), row.finishes_prompt)).collect());
            }
            scheduler.commit(dispatch).unwrap();
        }
        panic!("the plan drains");
    }

    /// Mixed loads: a prompt up to `DS41F_OSS_SHORT_PROMPT_MAX` runs whole as one tail dispatch
    /// (no producer chunk), longer ones keep the producer/tail split, and a tail dispatch keeps
    /// within the DSpark feature buffer.
    #[test]
    fn short_prompt_max_runs_a_prompt_as_one_tail_dispatch() {
        let one = short_max_dispatches(300, 64, 2048);
        assert!(one.iter().flatten().all(|(_, tokens, finishes)| *tokens == (0..300) && *finishes), "{one:?}");
        assert_eq!(one.iter().flatten().count(), 64);
        let split = short_max_dispatches(300, 64, 0);
        assert!(split.iter().flatten().any(|(_, tokens, finishes)| *tokens == (0..156) && !*finishes), "{split:?}");
        // One prefill row per prompt instead of two (its producer chunk and its tail).
        assert_eq!(split.iter().flatten().count(), 2 * 64);
        // Longer than the bound: unchanged.
        assert_eq!(short_max_dispatches(3000, 40, 2048), short_max_dispatches(3000, 40, 0));
        // At the bound: four 2,048-row prompts fill a 8,192-row tail dispatch.
        let full = short_max_dispatches(2048, 32, 2048);
        assert!(full.iter().all(|rows| rows.iter().map(|(_, t, _)| t.len()).sum::<usize>() <= TAIL_DISPATCH_ROWS_MAX), "{full:?}");
        assert_eq!(full.iter().flatten().count(), 32);
    }

    /// A tail dispatch never carries more rows than the DSpark feature buffer: 32 prompts of 399
    /// rows snapshot at 128 (tails of 271 rows, 8,672 together) split over two tail dispatches.
    #[test]
    fn tail_dispatch_rows_stay_within_the_dspark_feature_buffer() {
        let dispatches = prefill_dispatches(128 + 271, 32, true, false);
        let tails: Vec<usize> = dispatches.iter()
            .filter(|rows| rows.iter().all(|(_, _, finishes)| *finishes))
            .map(|rows| rows.iter().map(|(_, tokens, _)| tokens.len()).sum())
            .collect();
        assert!(tails.iter().all(|&rows| rows <= TAIL_DISPATCH_ROWS_MAX), "{tails:?}");
        assert_eq!(tails.iter().sum::<usize>(), 32 * 271, "{tails:?}");
        assert!(tails.len() >= 2, "{tails:?}");
    }

    /// Drains `prompts` (submitted up front, `submit_with_output`) through the packed planner and
    /// digests every planned dispatch with the votes that chose it (FNV-1a of the Debug text).
    fn packed_plan_digest(scheduler: &mut DecodeScheduler, prompts: &[(usize, usize)]) -> (u64, usize) {
        for (request, &(prompt, output)) in prompts.iter().enumerate() {
            scheduler.submit_with_output(request, prompt, output).unwrap();
        }
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut steps = 0;
        while scheduler.has_unfinished() {
            assert!(steps < 1_000_000, "the plan drains");
            let (eager, tail) = (scheduler.eager_bits(true), scheduler.has_ready_tail());
            let (phase, dispatch) = packed_step(scheduler);
            let text = format!("{phase:?}|{eager}|{tail}|{dispatch:?}|");
            let finished = scheduler.commit(dispatch).unwrap();
            for byte in text.bytes().chain(format!("{finished:?}\n").bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
            steps += 1;
        }
        (hash, steps)
    }

    /// Prefix cache off: the packed plans of the frozen workload, the serving geometry, mixed
    /// lengths and the forced cut are the ones recorded before snapshot points could move a
    /// request's tail start (digests taken on the planner before that change and before the
    /// pool-class switch).
    #[test]
    fn cache_off_packed_plans_are_unchanged() {
        let packed = |max_model_len: Option<usize>, align: usize, split_at: Option<usize>| {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            if max_model_len.is_some() {
                scheduler.set_variable_length(max_model_len, true, align);
            }
            scheduler.set_split_at(split_at);
            scheduler
        };
        let official = vec![(8192, 1024); 64];
        let mut mixed = Vec::new();
        for length in [7, 129, 143, 144, 145, 1000, 1168, 8191, 8192, 8193, 16383] {
            for output in [1, 17, 300] {
                mixed.push((length, output));
            }
        }
        let digests = [
            packed_plan_digest(&mut packed(None, 1024, None), &official),
            packed_plan_digest(&mut packed(Some(32768), 128, None), &official),
            packed_plan_digest(&mut packed(Some(32768), 1024, None), &mixed),
            packed_plan_digest(&mut packed(Some(32768), 128, None), &mixed),
            packed_plan_digest(&mut packed(None, 1024, Some(4096)), &official),
        ];
        let expected: [(u64, usize); 5] = [
            (0x8d3a_872b_7c46_c70e, 2090),
            (0x8d3a_872b_7c46_c70e, 2090),
            (0x9c0d_b4d7_0371_aa20, 377),
            (0x4c23_63a6_122c_3830, 377),
            (0x609f_5653_ceac_cbd2, 2086),
        ];
        assert_eq!(digests, expected, "{digests:#x?}");
    }

    #[test]
    fn packed_budget_cap_bounds_the_logits_plane_by_the_32k_tier() {
        // The frozen and 32K tiers keep the full 65536-row budget; longer tiers shrink it.
        assert_eq!(packed_budget_cap(16384), 131072);
        assert_eq!(packed_budget_cap(32768 + 16), 65536);
        assert_eq!(packed_budget_cap(131072 + 16), 16384);
        assert_eq!(packed_budget_cap(1048576 + 16), 2048);
    }

    /// A budget cut never lands inside an image: the first request of a dispatch
    /// extends past the image, a later one stops before it; the rank drains.
    #[test]
    fn image_spans_are_never_cut_by_a_producer_chunk() {
        let mut scheduler = DecodeScheduler::new(32).unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(4096);
        scheduler.set_variable_length(Some(16384), true, 128);
        // Request 0: an image across the first 4096-row cut; request 1: one across its own cut.
        scheduler.submit_with_images(0, 8192, 16, vec![3900..4926]).unwrap();
        scheduler.submit_with_images(1, 8192, 16, vec![800..1826]).unwrap();
        assert!(scheduler.submit_with_images(2, 1000, 16, vec![900..1100]).is_err());
        let mut chunks: Vec<(usize, Range<usize>)> = Vec::new();
        let mut iterations = 0;
        while scheduler.has_unfinished() {
            iterations += 1;
            assert!(iterations < 10_000, "stalled");
            let (phase, dispatch) = packed_step(&mut scheduler);
            if let (Phase::Prefill, Work::Prefill(rows)) = (phase, &dispatch.work) {
                chunks.extend(rows.iter().map(|row| (row.request, row.tokens.clone())));
            }
            scheduler.commit(dispatch).unwrap();
        }
        let images = [3900..4926, 800..1826];
        for (request, tokens) in &chunks {
            let span = &images[*request];
            let split = 8192 - yoco_tail_rows(140);
            if tokens.end < split {
                assert!(!(span.start < tokens.end && tokens.end < span.end), "request {request} cut at {}", tokens.end);
            }
        }
        // The first chunk of request 0 extended past its image (to the next 128-row boundary);
        // request 1's first chunk, second in its dispatch, stopped before its image.
        assert_eq!(chunks[0], (0, 0..4992));
        assert_eq!(chunks.iter().find(|(request, _)| *request == 1).unwrap().1, 0..768);
    }

    /// Runs `scheduler` to completion and returns, per prefill dispatch, the number of images each
    /// row meets (an image an earlier dispatch of the request met counts again, as the budget counts it).
    fn images_met_per_dispatch(scheduler: &mut DecodeScheduler, images: &[Vec<Range<usize>>]) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        let mut iterations = 0;
        while scheduler.has_unfinished() {
            iterations += 1;
            assert!(iterations < 20_000, "stalled");
            let (phase, dispatch) = packed_step(scheduler);
            if let (Phase::Prefill, Work::Prefill(rows)) = (phase, &dispatch.work) {
                let per_row: Vec<usize> = rows.iter()
                    .map(|row| images[row.request].iter().filter(|span| span.start < row.tokens.end && span.end > row.tokens.start).count())
                    .filter(|&met| met > 0)
                    .collect();
                out.push(per_row);
            }
            scheduler.commit(dispatch).unwrap();
        }
        out
    }

    fn budget_scheduler(ms: f64) -> DecodeScheduler {
        let mut scheduler = DecodeScheduler::new(32).unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(16384), true, 128);
        // 1000 ms per image whatever its size: the budget below is then an image count.
        scheduler.set_vision_budget(ms, 1000.0, 0.0);
        scheduler
    }

    /// The vision budget bounds a producer dispatch: the first request with images is always taken
    /// (even one over the budget, alone), a later one waits when its images would pass it, and every
    /// request still finishes; without a budget the first dispatch takes every image.
    #[test]
    fn the_vision_budget_bounds_a_producer_dispatch() {
        let images = vec![vec![100..2100], vec![100..2100], vec![1000..2000], vec![],
                          vec![200..700, 800..1300, 1400..1900, 2000..2500], vec![300..1300, 2000..2900]];
        let submit = |scheduler: &mut DecodeScheduler| {
            for (request, spans) in images.iter().enumerate() {
                if spans.is_empty() {
                    scheduler.submit_with_output(request, 4096, 16).unwrap();
                } else {
                    scheduler.submit_with_images(request, 4096, 16, spans.clone()).unwrap();
                }
            }
        };
        let mut scheduler = budget_scheduler(3000.0);
        submit(&mut scheduler);
        let dispatches = images_met_per_dispatch(&mut scheduler, &images);
        let mut over = 0;
        for per_row in &dispatches {
            if per_row.iter().sum::<usize>() > 3 {
                // Only a lone first request may pass the budget (request 4: four images).
                assert_eq!(per_row.len(), 1, "{dispatches:?}");
                over += 1;
            }
        }
        assert_eq!(over, 1, "{dispatches:?}");
        let mut unbounded = budget_scheduler(0.0);
        submit(&mut unbounded);
        let all = images_met_per_dispatch(&mut unbounded, &images);
        assert_eq!(all[0].iter().sum::<usize>(), 9, "{all:?}");
    }

    /// Tails: the images a tail meets count against the budget, also an image its producer chunk
    /// already met (the tail boundary inside the image: the runner may have to encode it again).
    #[test]
    fn the_vision_budget_bounds_a_tail_dispatch() {
        // Prompts of one tail: all tail (split 0), each image wholly in the tail.
        let tail = yoco_tail_rows(140);
        let images: Vec<Vec<Range<usize>>> = (0..7).map(|_| vec![10..130]).collect();
        let mut scheduler = budget_scheduler(3000.0);
        for (request, spans) in images.iter().enumerate() {
            scheduler.submit_with_images(request, tail, 16, spans.clone()).unwrap();
        }
        let dispatches = images_met_per_dispatch(&mut scheduler, &images);
        assert!(dispatches.iter().all(|per_row| per_row.iter().sum::<usize>() <= 3), "{dispatches:?}");
        assert_eq!(dispatches.iter().map(Vec::len).sum::<usize>(), 7, "{dispatches:?}");
        // An image across the tail boundary: met by the producer chunk and again by the tail; with
        // room for one image per dispatch every dispatch carries at most one image-bearing row.
        let split = 4096 - tail;
        let images: Vec<Vec<Range<usize>>> = (0..4).map(|_| vec![split - 500..split + 100]).collect();
        let mut crossing = budget_scheduler(1500.0);
        for (request, spans) in images.iter().enumerate() {
            crossing.submit_with_images(request, 4096, 16, spans.clone()).unwrap();
        }
        let dispatches = images_met_per_dispatch(&mut crossing, &images);
        assert!(dispatches.iter().all(|per_row| per_row.len() <= 1), "{dispatches:?}");
        assert_eq!(dispatches.iter().map(Vec::len).sum::<usize>(), 8, "{dispatches:?}");
    }

    fn g4_budget(requests: usize) -> KvBudget {
        // Two buffers of 114,048 and 92,160 bytes per page, 8 MiB chunks, 32K context.
        let mut budget = KvBudget { chunk_bytes: 8 << 20, page_bytes: vec![114_048, 92_160], chunks: 0,
                                    lookahead: 16, max_context: 32768 };
        budget.chunks = requests * budget.need(32768);
        budget
    }

    /// Diagnostics: the admission view of a planned dispatch names the free slots and KV, the
    /// waiting requests by length, and why each request that does not start stays out (here the
    /// elected kind, then the KV budget).
    /// The vote cadence follows the configured intervals (defaults 70 / 100, DeepInfer's).
    #[test]
    fn prefill_intervals_set_the_vote_cadence() {
        let votes = |all: Option<(u64, u64)>| {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            if let Some((all, any)) = all {
                scheduler.set_prefill_intervals(all, any);
            }
            let mut out = Vec::new();
            for step in 1..=120u64 {
                scheduler.decode_step = step;
                if let Some(vote) = scheduler.prefill_vote() {
                    out.push((step, vote));
                }
            }
            out
        };
        assert_eq!(votes(None), vec![(70, PrefillVote::All), (100, PrefillVote::Any)]);
        assert_eq!(votes(Some((50, 100))), vec![(50, PrefillVote::All), (100, PrefillVote::Any)]);
        assert_eq!(votes(Some((60, 90))), vec![(60, PrefillVote::All), (90, PrefillVote::Any), (120, PrefillVote::All)]);
    }

    #[test]
    fn admission_diag_names_why_a_request_stays_out() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(32768), true, 128);
        scheduler.submit_with_output(0, 100, 30).unwrap(); // a ready tail
        scheduler.submit_with_output(1, 5000, 30).unwrap(); // needs its producer rows
        scheduler.submit_with_output(2, 1000, 30).unwrap(); // also needs its producer rows
        scheduler.elect_prefill_kind(true);
        let dispatch = scheduler.plan(Phase::Prefill, true);
        let diag = scheduler.admission_diag(&dispatch);
        assert!(diag.starts_with("admit_free_slots=32 admit_kv_free=-1 admit_wait_short=1 admit_wait_mid=1 \
                                  admit_wait_long=1 admit_wait_started=0"), "{diag}");
        assert!(diag.ends_with("admit_kind=tail admit_started=1 admit_skip_kind=2 admit_skip_slot=0 admit_skip_kv=0 \
                                admit_skip_budget=0"), "{diag}");
        // A decode step carries the free view only.
        let decode = scheduler.plan(Phase::Decode, true);
        assert!(!scheduler.admission_diag(&decode).contains("admit_kind"));

        // A KV budget for one long request: the second one is kept out by the budget.
        let mut small = DecodeScheduler::new_g1024().unwrap();
        small.set_yoco_keep(140).unwrap();
        small.set_packed_budget(65536);
        small.set_variable_length(Some(32768), true, 128);
        small.set_kv_budget(Some(g4_budget(1)));
        small.submit_with_output(0, 20_000, 1024).unwrap();
        small.submit_with_output(1, 20_000, 1024).unwrap();
        small.elect_prefill_kind(false);
        let dispatch = small.plan(Phase::Prefill, true);
        let diag = small.admission_diag(&dispatch);
        assert!(diag.contains("admit_wait_long=2"), "{diag}");
        assert!(diag.ends_with("admit_kind=producer admit_started=1 admit_skip_kind=0 admit_skip_slot=0 admit_skip_kv=1 \
                                admit_skip_budget=0"), "{diag}");
    }

    #[test]
    fn g4_need_rounds_each_buffer_to_whole_chunks() {
        let budget = g4_budget(1);
        // 32768 tokens (the lookahead is capped by the 32768 context) = 256 pages:
        // 29,196,288 and 23,592,960 bytes = 4 + 3 chunks, plus one per buffer.
        assert_eq!(budget.need(32768), 9);
        assert_eq!(budget.chunks, 9);
        // 73 pages (9216 + 16): 8,325,504 and 6,727,680 bytes = 1 + 1 chunks, plus two.
        assert_eq!(budget.need(9216), 4);
        assert_eq!(budget.tokens_for(9), 32768 - 16);
        assert!(budget.need(budget.tokens_for(4)) <= 4 && budget.need(budget.tokens_for(4) + 1) > 4);
        assert_eq!(budget.tokens_for(0), 0);
    }

    /// With chunks for three 32K requests a rank of 32 slots never holds more than
    /// the pool, admits in order, drains, and gets every chunk back; aborts give theirs back too.
    #[test]
    fn g4_budget_bounds_admission_and_the_rank_drains() {
        let mut scheduler = DecodeScheduler::new(32).unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(32768), true, 1024);
        scheduler.set_kv_budget(Some(g4_budget(3)));
        for request in 0..12 {
            scheduler.submit_with_output(request, 31744, 1024).unwrap();
        }
        let capacity = scheduler.kv_capacity().unwrap();
        assert_eq!((capacity.chunks, capacity.free_chunks), (27, 27));
        let (mut completed, mut iterations, mut peak) = (0, 0, 0);
        while scheduler.has_unfinished() {
            iterations += 1;
            assert!(iterations < 200_000, "stalled");
            let (_, dispatch) = packed_step(&mut scheduler);
            let held = scheduler.kv_chunks_in_use();
            assert!(held <= 27, "{held} chunks held");
            peak = peak.max(scheduler.running.iter().flatten().count()
                + scheduler.waiting.iter().filter(|item| item.slot.is_some()).count());
            completed += scheduler.commit(dispatch).unwrap().len();
        }
        assert_eq!((completed, peak), (12, 3));
        assert_eq!(scheduler.kv_capacity().unwrap().free_chunks, 27);
        // An aborted waiting request that held a slot returns its chunks at once.
        scheduler.submit_with_output(20, 31744, 1024).unwrap();
        scheduler.waiting[0].slot = Some(0);
        assert_eq!(scheduler.kv_capacity().unwrap().free_chunks, 18);
        assert_eq!(scheduler.abort(20), Aborted::Waiting(Some(0)));
        assert_eq!(scheduler.kv_capacity().unwrap().free_chunks, 27);
        // A request the whole pool cannot hold is refused at submission.
        let mut small = DecodeScheduler::new(32).unwrap();
        small.set_variable_length(Some(32768), true, 1024);
        small.set_kv_budget(Some(g4_budget(1)));
        small.kv_budget.as_mut().unwrap().chunks = 8;
        assert!(small.submit_with_output(1, 31744, 1024).is_err());
        assert!(small.submit_with_output(2, 8192, 1024).is_ok());
    }

    /// A dual-geometry budget: `slots` requests at `short` tokens plus `long` at the whole
    /// `context` (one buffer of a quarter chunk per page).
    fn dual_budget(slots: usize, long: usize, short: usize, context: usize) -> KvBudget {
        let mut budget = KvBudget { chunk_bytes: 1 << 20, page_bytes: vec![1 << 18], chunks: 0, lookahead: 16,
                                    max_context: context };
        budget.chunks = slots * budget.need(short) + long * budget.need(context);
        budget
    }

    /// A rank of 8 slots on a 16K context whose short tier is 2K tokens, its KV arena sized as
    /// the engine's dual geometry sizes it (`long` full-length requests beside the slots).
    fn lazy_scheduler(long: usize) -> DecodeScheduler {
        let mut scheduler = DecodeScheduler::new(8).unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        scheduler.set_variable_length(Some(16384), true, 128);
        scheduler.set_long_prefill(2048 + 16, 1024, 16);
        scheduler.set_short_reserve(2048);
        scheduler.set_kv_budget(Some(dual_budget(8, long, 2048, 16384)));
        scheduler
    }

    /// Run the rank to the end, verify steps emitting up to 6 tokens a row. Every step keeps the
    /// account within the arena and every decode row within its reservation; returns the
    /// committed decode rows of each request in order and the most requests holding more than
    /// the short length at once.
    fn drain_lazy(scheduler: &mut DecodeScheduler, mut check: impl FnMut(&DecodeScheduler))
        -> (std::collections::BTreeMap<usize, usize>, usize)
    {
        let chunks = scheduler.kv_budget.as_ref().unwrap().chunks;
        let (mut rows_of, mut most_long, mut iterations) = (std::collections::BTreeMap::new(), 0, 0);
        while scheduler.has_unfinished() {
            iterations += 1;
            assert!(iterations < 100_000, "stalled");
            check(scheduler);
            let (_, dispatch) = packed_step(scheduler);
            assert!(scheduler.kv_chunks_in_use() <= chunks, "{} of {chunks} chunks", scheduler.kv_chunks_in_use());
            let counts = match &dispatch.work {
                Work::Decode { rows, .. } => {
                    for row in rows {
                        let active = scheduler.running[row.slot].as_ref().unwrap();
                        // The step maps pages through position + lookahead + 1: inside the account.
                        assert!(row.position + 1 <= active.reserved_tokens, "row past its reservation");
                        *rows_of.entry(row.request).or_insert(0) += 1;
                    }
                    Some(vec![6; rows.len()])
                }
                Work::Prefill(_) => None,
            };
            if matches!(dispatch.work, Work::Decode { ref rows, .. } if rows.is_empty()) {
                scheduler.commit(dispatch).unwrap();
            } else {
                scheduler.commit_with_counts(dispatch, counts.as_deref()).unwrap();
            }
            most_long = most_long.max(scheduler.running.iter().flatten().filter(|a| a.reserved_tokens > 2048).count());
        }
        assert_eq!(scheduler.kv_capacity().unwrap().free_chunks, chunks, "every chunk back");
        (rows_of, most_long)
    }

    /// Lazy long reservation: requests that leave their output length to the context (16K here)
    /// all start, each holding the short tier's length; without it two would fit the arena.
    #[test]
    fn lazy_long_admits_every_slot_for_context_length_outputs() {
        let mut scheduler = lazy_scheduler(1);
        assert!(scheduler.lazy_long);
        let budget = scheduler.kv_budget.clone().unwrap();
        assert_eq!(budget.chunks / budget.need(16384), 2, "whole-context reservations: two fit");
        for request in 0..8 {
            scheduler.submit_with_output(request, 512, 16384 - 512).unwrap();
        }
        let mut iterations = 0;
        while !scheduler.waiting.is_empty() {
            iterations += 1;
            assert!(iterations < 1000, "requests stay out: {} running", scheduler.running_count());
            let (_, dispatch) = packed_step(&mut scheduler);
            scheduler.commit(dispatch).unwrap();
        }
        assert_eq!(scheduler.running_count(), 8);
        assert!(scheduler.running.iter().flatten().all(|active| active.reserved_tokens == 2048));
        // Short requests and long prompts reserve all of theirs.
        assert_eq!(scheduler.lazy_long_tokens(512, 1024), 1536);
        assert_eq!(scheduler.lazy_long_tokens(4096, 1024), 5120);
        assert_eq!(scheduler.lazy_long_tokens(2048, 4096), 6144);
    }

    /// Lazy long reservation: two requests outgrow the short tier with room for one upgrade. The
    /// first in slot order takes it ahead of the end and never waits; the second waits at the
    /// end of its reservation (no decode row) until the first finishes, then completes. A short
    /// request decodes throughout.
    #[test]
    fn lazy_long_upgrades_one_at_a_time_and_the_rank_drains() {
        let mut scheduler = lazy_scheduler(1);
        scheduler.submit_with_output(0, 512, 16384 - 512).unwrap();
        scheduler.submit_with_output(1, 512, 16384 - 512).unwrap();
        scheduler.submit_with_output(2, 512, 600).unwrap();
        // Room for these three and one upgrade, as when the other slots hold short requests.
        let budget = scheduler.kv_budget.as_mut().unwrap();
        let (short, full) = (budget.need(2048), budget.need(16384));
        budget.chunks = 2 * short + budget.need(1112) + (full - short) + 5;
        let (rows_of, most_long) = drain_lazy(&mut scheduler, |_| {});
        assert_eq!(most_long, 1, "one upgrade at a time");
        // Every request emitted its whole output in rows of up to 6 tokens.
        assert_eq!(rows_of[&0], (16384_usize - 512 - 1).div_ceil(6));
        assert_eq!(rows_of[&1], (16384_usize - 512 - 1).div_ceil(6));
        assert_eq!(rows_of[&2], (600 - 1_usize).div_ceil(6));
    }

    /// Lazy long reservation: while a request waits for its upgrade, a long prompt is not admitted
    /// (it would take the long room the waiting request needs); short ones still are. Once the
    /// upgrade is granted, the long prompt starts when the rest of the arena holds it.
    #[test]
    fn lazy_long_parked_request_goes_before_a_long_prompt() {
        let mut scheduler = lazy_scheduler(1);
        scheduler.submit_with_output(0, 512, 16384 - 512).unwrap();
        scheduler.submit_with_output(1, 512, 16384 - 512).unwrap();
        // Room for these two and one upgrade, as when the other slots hold short requests.
        let budget = scheduler.kv_budget.as_mut().unwrap();
        let (short, full) = (budget.need(2048), budget.need(16384));
        budget.chunks = 2 * short + (full - short) + 5;
        let mut iterations = 0;
        // Run until request 1 waits for the upgrade request 0 holds.
        while !scheduler.upgrade_pending() {
            iterations += 1;
            assert!(iterations < 100_000, "no upgrade wait");
            let (_, dispatch) = packed_step(&mut scheduler);
            let counts = match &dispatch.work { Work::Decode { rows, .. } => Some(vec![6; rows.len()]), _ => None };
            scheduler.commit_with_counts(dispatch, counts.as_deref()).unwrap();
        }
        assert_eq!(scheduler.running.iter().flatten().filter(|a| a.reserved_tokens > 2048).count(), 1);
        scheduler.submit_with_output(2, 4096, 64).unwrap(); // a long prompt
        scheduler.submit_with_output(3, 256, 64).unwrap(); // a short one
        let long = scheduler.waiting.iter().find(|item| item.request == 2).unwrap();
        let short = scheduler.waiting.iter().find(|item| item.request == 3).unwrap();
        assert!(scheduler.admit_need(long) > scheduler.kv_budget.as_ref().unwrap().chunks);
        assert_eq!(scheduler.admit_need(short), scheduler.kv_need(320));
        let mut waited = 0;
        let (rows_of, _) = drain_lazy(&mut scheduler, |scheduler| {
            if scheduler.upgrade_pending() {
                waited += 1;
                let long = scheduler.waiting.iter().find(|item| item.request == 2);
                assert!(long.is_some_and(|item| item.slot.is_none()), "long prompt admitted during the wait");
            }
        });
        assert!(waited > 0, "the upgrade wait was observed");
        assert_eq!(rows_of.len(), 4, "all four decode");
    }

    /// Lazy long reservation is off when the arena has no room for an upgrade beside every slot
    /// at the short length (the arena was capped below the dual geometry's size): requests
    /// reserve all of theirs, as before.
    #[test]
    fn lazy_long_off_without_room_for_an_upgrade() {
        let mut scheduler = lazy_scheduler(0);
        assert!(!scheduler.lazy_long);
        assert_eq!(scheduler.lazy_long_tokens(512, 16384 - 512), 16384);
        // Without dual geometry (no short length) it stays off as well.
        let mut plain = DecodeScheduler::new(8).unwrap();
        plain.set_kv_budget(Some(dual_budget(8, 1, 2048, 16384)));
        assert!(!plain.lazy_long);
    }

    /// Cache-hit check: under a forced cut at H, request 0's first chunk ends at H; the
    /// replayed request (the first refill) starts at H on a free slot of its own, never
    /// re-prefills `[0, H)`, and the rank drains.
    #[test]
    fn r12_snapshot_replay_resumes_at_the_cut_on_a_free_slot() {
        for h in [128, 1152, 4224, 7936] {
            let mut scheduler = DecodeScheduler::new_g1024().unwrap();
            scheduler.set_yoco_keep(140).unwrap();
            scheduler.set_packed_budget(65536);
            scheduler.set_split_at(Some(h));
            assert!(scheduler.submit_resumed(99, 8192, 1024, 8064).is_err(), "cut inside the tail");
            assert!(scheduler.submit_resumed(99, 8192, 1024, 100).is_err(), "unaligned cut");
            for request in 0..32 {
                scheduler.submit(request, 8192).unwrap();
            }
            let (_, dispatch) = packed_step(&mut scheduler);
            let Work::Prefill(rows) = &dispatch.work else { unreachable!() };
            assert_eq!((rows[0].request, rows[0].tokens.clone()), (0, 0..h));
            let a_slot = rows[0].slot;
            scheduler.commit(dispatch).unwrap();
            let (mut issued, mut completed, mut b_rows) = (32, 0, Vec::new());
            let mut iterations = 0;
            while scheduler.has_unfinished() {
                iterations += 1;
                assert!(iterations < 200_000, "stalled at h {h}");
                let (_, dispatch) = packed_step(&mut scheduler);
                if let Work::Prefill(rows) = &dispatch.work {
                    b_rows.extend(rows.iter().filter(|row| row.request == 32).map(|row| (row.slot, row.tokens.clone())));
                }
                for _finished in scheduler.commit(dispatch).unwrap() {
                    completed += 1;
                    if issued < 64 {
                        if issued == 32 {
                            scheduler.submit_resumed(32, 8192, 1024, h).unwrap();
                        } else {
                            scheduler.submit(issued, 8192).unwrap();
                        }
                        issued += 1;
                    }
                }
            }
            assert_eq!((issued, completed), (64, 64), "h {h}");
            assert_eq!(b_rows.first().map(|(_, tokens)| tokens.start), Some(h), "h {h}");
            assert_eq!(b_rows.last().map(|(_, tokens)| tokens.end), Some(8192), "h {h}");
            assert!(b_rows.windows(2).all(|pair| pair[0].0 == pair[1].0 && pair[0].1.end == pair[1].1.start));
            // The snapshot is held outside the slots, so B may even reuse A's retired slot.
            let _ = a_slot;
        }
    }

    #[test]
    fn r11_packed_prefill_packs_whole_prompts_then_their_tails() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(65536);
        for request in 0..32 {
            scheduler.submit(request, 8192).unwrap();
        }
        for round in 0..4 {
            let (phase, dispatch) = packed_step(&mut scheduler);
            assert_eq!(phase, Phase::Prefill);
            let Work::Prefill(rows) = &dispatch.work else { unreachable!() };
            assert_eq!(rows.len(), 8, "round {round}");
            assert!(rows.iter().enumerate().all(|(k, row)| row.request == round * 8 + k
                && row.tokens == (0..8048) && !row.finishes_prompt));
            assert!(scheduler.commit(dispatch).unwrap().is_empty());
            // The tail dispatch follows at once with ANY.
            assert_eq!(scheduler.prefill_vote(), Some(PrefillVote::Any));
            let (phase, dispatch) = packed_step(&mut scheduler);
            assert_eq!(phase, Phase::Prefill);
            let Work::Prefill(rows) = &dispatch.work else { unreachable!() };
            assert!(rows.len() == 8 && rows.iter().all(|row| row.tokens == (8048..8192) && row.finishes_prompt));
            scheduler.commit(dispatch).unwrap();
            assert_eq!(scheduler.running_count(), 8 * (round + 1));
        }
        assert_eq!(scheduler.waiting_count(), 0);
        assert_eq!(scheduler.prefill_vote(), Some(PrefillVote::All));
        let (phase, _) = packed_step(&mut scheduler);
        assert_eq!(phase, Phase::Decode);
    }

    #[test]
    fn r11_packed_prefill_splits_a_prompt_at_the_budget_and_keeps_its_slot() {
        let mut scheduler = DecodeScheduler::new_g1024().unwrap();
        scheduler.set_yoco_keep(140).unwrap();
        scheduler.set_packed_budget(12288);
        for request in 0..3 {
            scheduler.submit(request, 8192).unwrap();
        }
        let rows = |dispatch: &Dispatch| match &dispatch.work {
            Work::Prefill(rows) => rows.iter().map(|row| (row.request, row.slot, row.tokens.clone())).collect::<Vec<_>>(),
            _ => panic!("expected prefill"),
        };
        let (_, first) = packed_step(&mut scheduler);
        assert_eq!(rows(&first), [(0, 0, 0..8048), (1, 1, 0..4096)]);
        scheduler.commit(first).unwrap();
        let (_, tail) = packed_step(&mut scheduler);
        assert_eq!(rows(&tail), [(0, 0, 8048..8192)]);
        scheduler.commit(tail).unwrap();
        let (_, second) = packed_step(&mut scheduler);
        assert_eq!(rows(&second), [(1, 1, 4096..8048), (2, 2, 0..8048)]);
        scheduler.commit(second).unwrap();
        let (_, tails) = packed_step(&mut scheduler);
        assert_eq!(rows(&tails), [(1, 1, 8048..8192), (2, 2, 8048..8192)]);
        scheduler.commit(tails).unwrap();
        assert_eq!((scheduler.waiting_count(), scheduler.running_count()), (0, 3));
    }

    fn advance(scheduler: &mut DecodeScheduler, phase: Phase) -> Vec<Finished> {
        scheduler.commit(scheduler.plan(phase, true)).unwrap()
    }

    #[test]
    fn phase_votes_match_reference_intervals_and_second_vote() {
        let mut scheduler = DecodeScheduler::new(8).unwrap();
        let vote = scheduler.prefill_vote().unwrap();
        assert_eq!(vote, PrefillVote::All);
        assert!(!vote.elects_prefill(7, 8));
        assert!(vote.elects_prefill(8, 8));
        assert_eq!(Phase::after_prefill_votes(true, false), Phase::Decode);
        assert_eq!(Phase::after_prefill_votes(false, true), Phase::Decode);

        for step in 1..=700 {
            advance(&mut scheduler, Phase::Decode);
            let expected = if step % 100 == 0 {
                Some(PrefillVote::Any)
            } else if step % 70 == 0 {
                Some(PrefillVote::All)
            } else {
                None
            };
            assert_eq!(scheduler.prefill_vote(), expected, "decode step {step}");
        }
        let vote = scheduler.prefill_vote().unwrap();
        assert!(!vote.elects_prefill(0, 8));
        assert!(vote.elects_prefill(1, 8));
        assert_eq!(Phase::after_prefill_votes(true, true), Phase::Prefill);
        assert_eq!(
            scheduler.plan(Phase::Prefill, true).work,
            Work::Prefill(Vec::new())
        );
        advance(&mut scheduler, Phase::Prefill);
        assert_eq!(scheduler.prefill_vote(), Some(PrefillVote::All));
    }

    #[test]
    fn prefill_chunks_keep_the_same_slot_and_obey_the_budget() {
        let mut scheduler = DecodeScheduler::new(8).unwrap();
        scheduler.submit(10, 512).unwrap();
        scheduler.submit(11, 8192).unwrap();
        scheduler.submit(12, 16).unwrap();
        assert!(!scheduler.wants_prefill(false));
        assert!(scheduler.wants_prefill(true));
        assert!(scheduler.prefill_rows(false).is_empty());
        let placeholder = scheduler.plan(Phase::Prefill, false);
        assert_eq!(placeholder.work, Work::Prefill(Vec::new()));
        scheduler.commit(placeholder).unwrap();
        assert_eq!(
            (scheduler.waiting_count(), scheduler.running_count()),
            (3, 0)
        );

        let proposal = scheduler.prefill_rows(true);
        assert_eq!(proposal[0].tokens, 0..512);
        assert!(proposal[0].finishes_prompt);
        assert_eq!(proposal[1].tokens, 0..512);
        assert!(!proposal[1].finishes_prompt);
        let long_slot = proposal[1].slot;
        advance(&mut scheduler, Phase::Prefill);
        assert_eq!(
            (scheduler.waiting_count(), scheduler.running_count()),
            (2, 1)
        );
        assert_eq!(scheduler.allocated_kv_blocks(), 4 + 64);
        for start in (512..7680).step_by(1024) {
            let rows = scheduler.prefill_rows(true);
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].slot, long_slot);
            assert_eq!(rows[0].tokens, start..start + 1024);
            advance(&mut scheduler, Phase::Prefill);
        }
        let last = scheduler.prefill_rows(true);
        assert_eq!(last[0].tokens, 7680..8192);
        assert_eq!(last[0].slot, long_slot);
        assert_eq!(last[1].tokens, 0..16);
        advance(&mut scheduler, Phase::Prefill);
        let Work::Decode { rows, graph_bucket } = scheduler.plan(Phase::Decode, true).work else {
            panic!("expected decode");
        };
        assert_eq!(
            rows.iter().map(|row| row.request).collect::<Vec<_>>(),
            [11, 10, 12]
        );
        assert_eq!(
            rows.iter().map(|row| row.position).collect::<Vec<_>>(),
            [8192, 512, 16]
        );
        assert_eq!(graph_bucket, 4);
    }

    #[test]
    fn decode_finishes_requests_and_refills_without_disturbing_other_slots() {
        let mut scheduler = DecodeScheduler::new(8).unwrap();
        assert!(!scheduler.has_unfinished());
        assert_eq!(
            scheduler.plan(Phase::Decode, true).work,
            Work::Decode {
                rows: Vec::new(),
                graph_bucket: 1
            }
        );

        scheduler.submit(1, 16).unwrap();
        let stale = scheduler.plan(Phase::Prefill, true);
        advance(&mut scheduler, Phase::Prefill);
        assert!(scheduler.commit(stale).is_err());
        assert!(scheduler.submit(1, 16).is_err());

        advance(&mut scheduler, Phase::Decode);
        for request in 2..=8 {
            scheduler.submit(request, 16).unwrap();
        }
        advance(&mut scheduler, Phase::Prefill);
        scheduler.submit(9, 16).unwrap();
        assert!(scheduler.wants_prefill(true));
        assert!(scheduler.prefill_rows(true).is_empty());
        assert_eq!(Phase::after_prefill_votes(true, false), Phase::Decode);

        for _ in 0..13 {
            assert!(advance(&mut scheduler, Phase::Decode).is_empty());
        }
        assert_eq!(
            advance(&mut scheduler, Phase::Decode),
            [Finished {
                request: 1,
                slot: 0
            }]
        );
        assert!(scheduler.prefill_rows(true).is_empty());
        assert_eq!(scheduler.allocated_kv_blocks(), 8);
        let finished = advance(&mut scheduler, Phase::Decode);
        assert_eq!(finished.len(), 7);
        assert_eq!(scheduler.allocated_kv_blocks(), 7);
        let refill = scheduler.prefill_rows(true);
        assert_eq!(refill.len(), 1);
        assert_eq!((refill[0].request, refill[0].slot), (9, 0));
        advance(&mut scheduler, Phase::Prefill);
        assert_eq!(scheduler.running_count(), 1);
        assert!(scheduler.has_unfinished());
    }

    #[test]
    fn final_decode_publishes_then_an_empty_decode_retires_the_slot() {
        let mut scheduler = DecodeScheduler::new(1).unwrap();
        scheduler.submit(7, 512).unwrap();
        advance(&mut scheduler, Phase::Prefill);
        assert_eq!(scheduler.allocated_kv_blocks(), 4);
        for _ in 0..OUTPUT_TOKENS - 2 {
            assert!(advance(&mut scheduler, Phase::Decode).is_empty());
            assert_eq!(scheduler.allocated_kv_blocks(), 5);
        }
        assert_eq!(
            advance(&mut scheduler, Phase::Decode),
            [Finished {
                request: 7,
                slot: 0
            }]
        );
        assert!(scheduler.has_unfinished());
        assert_eq!(scheduler.running_count(), 0);
        assert_eq!(scheduler.allocated_kv_blocks(), 5);
        assert_eq!(
            scheduler.plan(Phase::Decode, true).work,
            Work::Decode {
                rows: Vec::new(),
                graph_bucket: 1,
            }
        );
        assert!(advance(&mut scheduler, Phase::Prefill).is_empty());
        assert!(scheduler.has_unfinished());
        assert!(advance(&mut scheduler, Phase::Decode).is_empty());
        assert!(!scheduler.has_unfinished());
        assert_eq!(scheduler.allocated_kv_blocks(), 0);
    }

    #[test]
    fn graph_buckets_cover_real_and_placeholder_rows() {
        for (width, expected) in [
            (1, vec![1]),
            (8, vec![1, 2, 4, 8]),
            (32, vec![1, 2, 4, 8, 16, 24, 32]),
        ] {
            let mut scheduler = DecodeScheduler::new(width).unwrap();
            assert_eq!(scheduler.graph_buckets, expected);
            for request in 0..width {
                scheduler.submit(request, 16).unwrap();
                advance(&mut scheduler, Phase::Prefill);
                let Work::Decode { rows, graph_bucket } = scheduler.plan(Phase::Decode, true).work
                else {
                    panic!("expected decode");
                };
                assert_eq!(rows.len(), request + 1);
                assert_eq!(
                    graph_bucket,
                    *expected.iter().find(|&&size| size > request).unwrap()
                );
            }
        }
    }
}
