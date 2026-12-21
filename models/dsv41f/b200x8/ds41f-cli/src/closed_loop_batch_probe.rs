//! Exercise the rank-local scheduler and DP8 votes with real model forwards.

use super::{
    batch_width, first_output_since_begin_ns, json, resident_session, BatchDecodeRequest,
    BatchProbeRequest, GenerationModel, MeasuredPhase, NativeDecodeBatch, Plan, Value,
    BATCH_G1024_TIMING_PURPOSE, BATCH_OUTPUT_TOKENS, BATCH_R11_TIMING_PURPOSE, BATCH_TIMING_PURPOSE,
};
use crate::decode40::{
    batch_decode::{g1024_persistent_cache_observer, packed_prefill_baseline_enabled, set_r11_yoco_election, yoco_producer_only, DraftRequest, OssInstall, OssSnapshot, PackedPrefillProgress, PackedPrefillRequest, DSPARK_BLOCK, DSPARK_PLACEHOLDER_DRAFT, R11_PLACEHOLDER_REQUEST},
    decode_batch_trace,
    decode_group_votes::{DecodeRows, GroupVotes, Vote},
    decode_native_sampler::{NativeSampler, RowParams, SamplingRow},
    decode_scheduler::{r11_continuous, r11_nextn, r11_yoco_keep, DecodeRow, DecodeScheduler, Phase, PrefillEager, PrefillVote, Work, EAGER_FULL},
};
#[path = "closed_loop_dispatch_ledger.rs"]
pub(in crate::decode40) mod closed_loop_dispatch_ledger;
use closed_loop_dispatch_ledger::CycleLedger;
#[path = "g1024_sample_observer.rs"]
pub(in crate::decode40) mod g1024_sample_observer;
#[path = "lookup_draft.rs"]
pub(in crate::decode40) mod lookup_draft;
#[path = "draft_skip.rs"]
pub(in crate::decode40) mod draft_skip;
use std::path::Path;
use std::time::{Duration, Instant};

const RANKS: usize = 8;
const GROUP_TIMEOUT: Duration = Duration::from_secs(120);

struct NsightRange {
    active: bool,
}

impl NsightRange {
    fn start() -> Result<Self, String> {
        crate::cudamem::profiler_start()?;
        Ok(Self { active: true })
    }

    fn stop(mut self) -> Result<(), String> {
        self.active = false;
        crate::cudamem::profiler_stop()
    }
}

impl Drop for NsightRange {
    fn drop(&mut self) {
        if self.active {
            let _ = crate::cudamem::profiler_stop();
        }
    }
}

pub(super) fn vote_group(plan: &Plan) -> Result<GroupVotes, String> {
    // The launcher gives all ranks the same run identifier. The explicit control
    // lets local harnesses provide their own process-group-unique name.
    let name = std::env::var("DS41F_R10_BATCH_VOTE_GROUP")
        .or_else(|_| std::env::var("DS41F_RUN_ID"))
        .map_err(|_| "Closed-loop batch requires a shared DP8 vote group")?;
    let tag =
        std::env::var("DS41F_EP_TAG").map_err(|_| "Closed-loop batch requires DS41F_EP_TAG")?;
    GroupVotes::open(
        &format!("ds41f-r10-closed-loop-{name}-{tag}"),
        plan.rank,
        GROUP_TIMEOUT,
    )
    .map_err(|error| format!("Closed-loop batch could not join DP8 scheduler votes: {error}"))
}

fn group_count(votes: &mut GroupVotes, vote: Vote, flag: bool) -> Result<usize, String> {
    votes
        .count(vote, flag)
        .map_err(|error| format!("Closed-loop scheduler vote: {error}"))
}

/// Expert re-placement: the expert re-placement round after an armed producer dispatch; the vote channel
/// is its barrier (every rank reaches each of the three in the same order). The serving
/// adapter calls it at the same point (after every packed prefill dispatch, before the next
/// vote); a no-op unless `DS41F_R12_EXPERT_REPLACE=1` armed it.
pub(in crate::decode40) fn expert_replace_round(model: &mut GenerationModel, votes: &mut GroupVotes) -> Result<Option<Value>, String> {
    let GenerationModel { geo, weights, .. } = model;
    weights.expert_replace_round(geo, &mut || {
        match group_count(votes, Vote::ExpertReplace, true)? {
            RANKS => Ok(()),
            agreed => Err(format!("Expert re-placement barrier: {agreed} of {RANKS} ranks")),
        }
    })
}

pub(in crate::decode40) fn next_phase(
    scheduler: &mut DecodeScheduler,
    votes: &mut GroupVotes,
    below_watermark: bool,
    group_decode_idle: bool,
) -> Result<Phase, String> {
    // Event-driven refill (`DS41F_OSS_REFILL_SLOTS=T`): the group's refill bits from the last decode
    // round, and this rank's bit for this step's decode round (it rides on that vote; no vote round
    // of its own). A refill is elected one step after some rank wanted it.
    let group_refill = scheduler.refill_enabled() && {
        let group = votes.take_group_refill();
        votes.offer_refill(scheduler.wants_refill(below_watermark));
        group
    };
    // Producer after tail (`DS41F_OSS_PRODUCER_AFTER_TAIL=1`): right after a tail dispatch
    // the round extends once with a producer dispatch if some rank has producer work the
    // tail-first election left waiting; otherwise the usual votes follow.
    if scheduler.producer_after_tail_pending() {
        scheduler.mark_round_extended();
        let wanted = group_count(votes, Vote::PrefillProducerAfterTail, scheduler.has_producer_work(below_watermark))?;
        if wanted != 0 {
            scheduler.elect_prefill_kind(false);
            let scheduled = group_count(
                votes,
                Vote::PrefillScheduled,
                !scheduler.prefill_rows(below_watermark).is_empty(),
            )?;
            return Ok(Phase::after_prefill_votes(true, scheduled != 0));
        }
    }
    // Event-driven refill: between the prefill votes, a tail-only round at the step after some rank
    // had T free slots and a ready tail at its queue head (with overtake: any ready tail).
    if group_refill && scheduler.prefill_vote().is_none() {
        scheduler.elect_refill();
        let scheduled = group_count(
            votes,
            Vote::PrefillScheduled,
            !scheduler.prefill_rows(below_watermark).is_empty(),
        )?;
        return Ok(Phase::after_prefill_votes(true, scheduled != 0));
    }
    let rule = match scheduler.prefill_vote() {
        // Eager prefill (full mode): the round vote replaces the 70-step All vote, including the one
        // right after every prefill round, which elects whenever every rank has a waiting prompt
        // and so starts a partial round as soon as one slot is free.
        Some(PrefillVote::All) if scheduler.prefill_eager_full() && !group_decode_idle => None,
        other => other,
    };
    let rule = match rule {
        Some(rule) => rule,
        // Eager prefill (`DS41F_R12_PREFILL_EAGER`, packed prefill): off the cadence an idle group
        // prefills now; in full mode a busy group prefills once some rank can start a whole
        // dispatch and no rank whose queue fills one is still short of slots (one extra OR vote
        // per such decode step).
        None if scheduler.prefill_eager() => {
            if !group_decode_idle {
                if !scheduler.prefill_eager_full() {
                    return Ok(Phase::Decode);
                }
                let bits = votes
                    .prefill_eager(scheduler.eager_bits(below_watermark))
                    .map_err(|error| format!("Closed-loop scheduler vote: {error}"))?;
                if bits != EAGER_FULL {
                    return Ok(Phase::Decode);
                }
            }
            PrefillVote::Any
        }
        None => return Ok(Phase::Decode),
    };
    // With `DS41F_OSS_IDLE_PREFILL_ANY=1`, when the whole group decoded nothing last step,
    // any rank with waiting work starts a prefill round (requests arrive one by one in serving;
    // `All` would idle the group until the next `Any` step). The symmetric plans never see it.
    // Eager prefill does the same.
    let rule = if group_decode_idle && rule == PrefillVote::All && (oss_idle_prefill_any() || scheduler.prefill_eager()) {
        PrefillVote::Any
    } else {
        rule
    };
    let vote = match rule {
        PrefillVote::All => Vote::PrefillAll,
        PrefillVote::Any => Vote::PrefillAny,
    };
    let wanted = group_count(votes, vote, scheduler.wants_prefill(below_watermark))?;
    if !rule.elects_prefill(wanted, RANKS) {
        // Long prefill pacing: a long-paced vote that no rank wanted means no rank has a prompt
        // waiting, the long one included; the 70 / 100-step cadence resumes.
        if scheduler.long_vote_due() {
            scheduler.set_group_long_active(false);
        }
        return Ok(Phase::Decode);
    }
    if scheduler.packed() {
        // Packed prefill: tails first. Every rank plans rows of the elected kind only, so a
        // dispatch is either all producer rows (layers 0..=20) or all tails (all 40 layers).
        let tails = group_count(votes, Vote::PrefillHasTail, scheduler.has_ready_tail())?;
        scheduler.elect_prefill_kind(tails != 0);
    }
    let scheduled = group_count(
        votes,
        Vote::PrefillScheduled,
        !scheduler.prefill_rows(below_watermark).is_empty(),
    )?;
    Ok(Phase::after_prefill_votes(true, scheduled != 0))
}

/// Verification only (`DS41F_R11_FORCE_FULL_ELECTION=1`): every prefill round is
/// elected full, so each producer chunk runs all 40 layers. The kept rows must still match
/// the producer-only run bit for bit.
fn r11_force_full_election() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_FORCE_FULL_ELECTION").as_deref() == Ok("1"))
}

fn r11_oracle_corrupt_permille() -> u64 {
    static VALUE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("DS41F_R11_ORACLE_CORRUPT_PERMILLE").ok()
        .and_then(|text| text.parse().ok()).filter(|&v| v < 1000).unwrap_or(0))
}

#[cfg(test)]
fn decode_is_placeholder(
    votes: &mut GroupVotes,
    rows: usize,
    width: usize,
    compact: bool,
) -> Result<bool, String> {
    decode_vote(votes, rows, width, compact).map(|(placeholder, _)| placeholder)
}

/// The decode placeholder vote plus whether the whole group has no decode rows this step (the
/// exchanged disposition already says so; no extra vote round).
pub(in crate::decode40) fn decode_vote(
    votes: &mut GroupVotes,
    rows: usize,
    width: usize,
    compact: bool,
) -> Result<(bool, bool), String> {
    if r11_continuous() {
        // Continuous batching: a rank with rows replays its full-width graph (duplicate rows
        // fill it), an empty rank replays the placeholder; the two may mix in one step. The
        // vote stays symmetric: every rank exchanges the same disposition round.
        if rows > width {
            return Err("Closed-loop decode rows exceed the rank width".into());
        }
        let local = if rows == 0 { DecodeRows::Empty } else { DecodeRows::Full };
        let group_idle = if compact {
            votes
                .decode_placeholder_any(local)
                .map_err(|error| format!("Closed-loop scheduler vote: {error}"))? == DecodeRows::Empty as u8
        } else {
            group_count(votes, Vote::DecodeExecutable, rows != 0)? == 0
        };
        return Ok((rows == 0, group_idle));
    }
    let disposition = if compact {
        let rows = match rows {
            0 => DecodeRows::Empty,
            n if n == width => DecodeRows::Full,
            _ => DecodeRows::Invalid,
        };
        votes
            .decode_placeholder(rows)
            .map_err(|error| format!("Closed-loop scheduler vote: {error}"))?
    } else {
        match group_count(votes, Vote::DecodeExecutable, rows == width)? {
            RANKS => Some(false),
            0 if group_count(votes, Vote::DecodePlaceholder, rows == 0)? == RANKS => Some(true),
            _ => None,
        }
    };
    disposition.map(|placeholder| (placeholder, placeholder)).ok_or_else(|| {
        "Closed-loop eager decode requires every EP rank to agree on real width or placeholder".into()
    })
}

/// Draft skip (`DS41F_R12_DRAFT_SKIP=1`): the decode round of [`decode_vote`] under
/// `DS41F_R11_CONTINUOUS=1` with the rank's draft bit in the same round. Returns the rank's
/// placeholder disposition, whether the whole group has no decode rows, and whether the group
/// runs the draft step after this decode step.
pub(in crate::decode40) fn decode_vote_draft(
    votes: &mut GroupVotes,
    rows: usize,
    width: usize,
    wants_draft: bool,
) -> Result<(bool, bool, bool), String> {
    if rows > width {
        return Err("Closed-loop decode rows exceed the rank width".into());
    }
    let (any_rows, draft) = votes
        .decode_draft(rows != 0, wants_draft)
        .map_err(|error| format!("Closed-loop scheduler vote: {error}"))?;
    Ok((rows == 0, !any_rows, draft))
}

/// One step's decode round: [`decode_vote`], or [`decode_vote_draft`] when draft skip is active
/// for the cycle (`needs`: every request's draft history). The third value is whether the
/// group runs the draft step after this decode step; without draft skip it always does.
fn decode_round(
    votes: &mut GroupVotes,
    rows: &[DecodeRow],
    width: usize,
    compact: bool,
    needs: Option<&[draft_skip::Need]>,
) -> Result<(bool, bool, bool), String> {
    match needs {
        Some(needs) => {
            let wants = rows.iter().any(|row| needs[row.request].wants(draft_skip::POLICY));
            decode_vote_draft(votes, rows.len(), width, wants)
        }
        None => decode_vote(votes, rows.len(), width, compact).map(|(placeholder, idle)| (placeholder, idle, true)),
    }
}

#[allow(clippy::too_many_arguments)]
fn submit(
    scheduler: &mut DecodeScheduler,
    engine: &mut NativeDecodeBatch,
    requests: &mut [BatchProbeRequest],
    index: usize,
    prompt_tokens: usize,
    output_tokens: usize,
    image: Option<&super::PlanImage>,
    started: Instant,
) -> Result<(), String> {
    requests[index].submitted_ns = first_output_since_begin_ns(started, Instant::now())?;
    // The odd-length interim (retired, see `odd_length_interim`): an odd prompt prefills its
    // first len - 1 rows; its last prompt token is the first verify step's input (one more
    // scheduled "ready" token, never sampled).
    let interim = odd_length_interim(prompt_tokens);
    let Some(image) = image else {
        let rows = prompt_tokens - interim;
        if prefix_capture_all()?.is_some() {
            // Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL`): submitted as the serving layer submits
            // a miss with a cache index, its deepest snapshot point ending a producer chunk.
            let point = scheduler.deepest_snapshot_point(rows);
            return scheduler.submit_cached(index, rows, output_tokens + interim, 0, point);
        }
        return scheduler.submit_with_output(index, rows, output_tokens + interim);
    };
    // Register the image with the engine and its span with the scheduler.
    let rgb = std::fs::read(&image.rgb).map_err(|err| format!("read {}: {err}", image.rgb.display()))?;
    let span = image.start..image.start + image.span;
    if span.end > prompt_tokens - interim {
        return Err("A plan image must lie inside the prefilled prompt rows".into());
    }
    engine.set_request_images(index, vec![crate::decode40::batch_decode::RequestImage {
        start: image.start, rgb: std::sync::Arc::new(rgb), width: image.width, height: image.height,
        source: image.source,
    }]);
    scheduler.submit_with_images(index, prompt_tokens - interim, output_tokens + interim, vec![span])
}

/// The odd-length interim, now retired: `DS41F_OSS_ODD_LENGTH_INTERIM=1` used to prefill an odd
/// prompt's first `len - 1` rows and feed its last token as the first verify step's input.
/// Now an odd prompt prefills all its rows as DeepInfer does (the ratio-2 compressor keeps
/// the open group in the slot's state ring), so the switch is accepted and ignored with one
/// notice until it is removed; this returns 0 for every length.
fn odd_length_interim(_prompt_tokens: usize) -> usize {
    static NOTICE: std::sync::Once = std::sync::Once::new();
    if std::env::var("DS41F_OSS_ODD_LENGTH_INTERIM").as_deref() == Ok("1") {
        NOTICE.call_once(|| eprintln!(
            "DS41F_OSS_ODD_LENGTH_INTERIM=1 is retired and ignored: odd prompts prefill whole"));
    }
    0
}

struct CycleRuntime {
    width: usize,
    output_tokens: usize,
    timing_only: bool,
    direct_index_k: bool,
    packed_prefill: bool,
    prefill_full_logits: bool,
    graph_decode: bool,
    graph_placeholder: bool,
    dispatch_ledger: bool,
    compact_decode_vote: bool,
    sampler: NativeSampler,
    placeholder: Option<NativeDecodeBatch>,
    /// Eager prefill: the process mode `DS41F_R12_PREFILL_EAGER` (read from the scheduler before the
    /// first cycle), and the cycles run so far (identical on every rank).
    prefill_eager: PrefillEager,
    cycles_run: usize,
    /// Continuous batching: private one-slot engine for placeholder prefills.
    prefill_placeholder: Option<NativeDecodeBatch>,
    engine: NativeDecodeBatch,
    votes: GroupVotes,
    scheduler: DecodeScheduler,
    session: Option<Value>,
    /// Cache-hit check: this cycle's forced producer cut and how many dispatches it cut.
    oss_split_at: Option<usize>,
    oss_split_seen: usize,
    /// Cache-hit check: this cycle's snapshot replay mode and its receipt.
    oss_replay: OssReplay,
    oss_replay_report: Option<Value>,
    /// Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL`): this cycle's capture receipt.
    capture_all_report: Option<Value>,
}

/// Idle prefill (`DS41F_OSS_IDLE_PREFILL_ANY=1`, default off): elect prefill with `Any` when the
/// whole group decoded nothing at its last step.
fn oss_idle_prefill_any() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_OSS_IDLE_PREFILL_ANY").as_deref() == Ok("1"))
}

/// Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL`): which copies a capture enqueues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaptureCopies {
    /// Runs of consecutive cache pages (one copy per run, source layer and plane).
    Runs,
    /// No two cache pages adjacent (`frag`): one copy per page, the most a capture can take.
    Pages,
    /// The cut only (`cutonly`): no capture, for the scheduling cost alone.
    CutOnly,
}

/// Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL=<pages>,<slots>[,frag|cutonly]`, default off):
/// the serving layer's prefix-cache cost on a load without hits. The engine reserves `pages`
/// cache pages and `slots` snapshot slots (the serving default is 1680 and 105); every
/// text request is submitted with its deepest snapshot point (`submit_cached`), and right after
/// the dispatch whose chunk ends there its pages and producer rings are captured
/// (`capture_prefix`) into cache pages taken round-robin (older entries are overwritten; nothing
/// is ever installed). Each cycle reports the captures and their host-side enqueue times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CaptureAll {
    pages: usize,
    slots: usize,
    copies: CaptureCopies,
}

fn parse_capture_all(text: &str) -> Result<CaptureAll, String> {
    let fields: Vec<&str> = text.split(',').map(str::trim).collect();
    let number = |field: Option<&&str>| field.and_then(|text| text.parse::<usize>().ok()).filter(|&n| n > 0);
    let copies = match fields.get(2).copied() {
        None => CaptureCopies::Runs,
        Some("frag") => CaptureCopies::Pages,
        Some("cutonly") => CaptureCopies::CutOnly,
        Some(_) => return Err(format!("DS41F_DIAG_PREFIX_CAPTURE_ALL={text}: the third field is frag or cutonly")),
    };
    match (number(fields.first()), number(fields.get(1))) {
        (Some(pages), Some(slots)) if fields.len() <= 3 => Ok(CaptureAll { pages, slots, copies }),
        _ => Err(format!("DS41F_DIAG_PREFIX_CAPTURE_ALL={text} is not <pages>,<slots>[,frag|cutonly]")),
    }
}

fn prefix_capture_all() -> Result<Option<CaptureAll>, String> {
    static PARSED: std::sync::OnceLock<Result<Option<CaptureAll>, String>> = std::sync::OnceLock::new();
    PARSED.get_or_init(|| match std::env::var("DS41F_DIAG_PREFIX_CAPTURE_ALL") {
        Ok(text) if !text.is_empty() && text != "0" => parse_capture_all(&text).map(Some),
        _ => Ok(None),
    }).clone()
}

/// One cycle's `DS41F_DIAG_PREFIX_CAPTURE_ALL` state: where the next capture writes and what
/// the captures took.
struct CaptureAllCycle {
    config: CaptureAll,
    page_cursor: usize,
    slot_cursor: usize,
    cuts: usize,
    skipped: usize,
    enqueue_ns: Vec<u64>,
}

impl CaptureAllCycle {
    fn new(config: CaptureAll) -> Self {
        Self { config, page_cursor: 0, slot_cursor: 0, cuts: 0, skipped: 0, enqueue_ns: Vec::new() }
    }

    /// The cache pages and snapshot slot of the next capture of `count` pages, `None` when the
    /// reservation cannot hold it (or the copies are off).
    fn take(&mut self, count: usize) -> Option<(Vec<u32>, u32)> {
        let total = self.config.pages;
        let pages: Vec<u32> = match self.config.copies {
            CaptureCopies::CutOnly => return None,
            CaptureCopies::Runs if count <= total => {
                if self.page_cursor + count > total {
                    self.page_cursor = 0;
                }
                let first = self.page_cursor;
                self.page_cursor += count;
                (first..first + count).map(|page| page as u32).collect()
            }
            // Every other page of an even ring: never two adjacent, never one twice.
            CaptureCopies::Pages if 2 * count <= (total & !1) => {
                let ring = total & !1;
                let pages = (0..count).map(|k| ((self.page_cursor + 2 * k) % ring) as u32).collect();
                self.page_cursor = (self.page_cursor + 2 * count) % ring;
                pages
            }
            _ => return None,
        };
        let slot = (self.slot_cursor % self.config.slots) as u32;
        self.slot_cursor += 1;
        Some((pages, slot))
    }

    fn report(&self) -> Value {
        let mut sorted = self.enqueue_ns.clone();
        sorted.sort_unstable();
        let at = |q: f64| sorted.get(((sorted.len() as f64 - 1.0) * q).round() as usize).copied();
        json!({
            "pages": self.config.pages, "slots": self.config.slots,
            "copies": match self.config.copies {
                CaptureCopies::Runs => "runs", CaptureCopies::Pages => "frag", CaptureCopies::CutOnly => "cutonly",
            },
            "cuts": self.cuts, "captures": sorted.len(), "skipped": self.skipped,
            "enqueue_ns": {
                "p50": at(0.5), "p90": at(0.9), "max": sorted.last(),
                "sum": sorted.iter().sum::<u64>(),
            },
        })
    }
}

/// Cache-hit check: replay mode of one cycle (`DS41F_OSS_SNAPSHOT_REPLAY`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::decode40) enum OssReplay {
    Off,
    Replay,
    NoRing,
    /// Diagnostic superset (`full`): also the consumer rings and the compressor states.
    Full,
    /// Second negative control (`stale`): the pages only; B's rings keep what the slot's
    /// previous occupant left (a cache that forgot its State component).
    Stale,
    /// The production prefix-cache interfaces (`pool`): A's cut is captured into the engine's
    /// cache pages and snapshot slot (`capture_prefix`), B installs them (`install_prefix`); the
    /// same `[Full, State]` content as `1`.
    Pool,
}

impl OssReplay {
    /// The list element that selects this mode (the receipt's `mode`, as serve-prep's judge reads it).
    fn label(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Replay => "1",
            Self::NoRing => "noring",
            Self::Full => "full",
            Self::Stale => "stale",
            Self::Pool => "pool",
        }
    }

    fn install(self) -> Option<OssInstall> {
        match self {
            Self::Off => None,
            Self::Replay => Some(OssInstall::Spec),
            Self::NoRing => Some(OssInstall::NoRing),
            Self::Full => Some(OssInstall::Full),
            Self::Stale => Some(OssInstall::Stale),
            Self::Pool => Some(OssInstall::Spec),
        }
    }
}

/// Cache-hit check: per-cycle settings from `DS41F_OSS_SPLIT_AT` (0 = no cut) and
/// `DS41F_OSS_SNAPSHOT_REPLAY` (`0`, `1`, `noring`, `stale`, `full`, `pool`), comma lists whose element i applies
/// to cycle i (cycle 0 is the warm-up, never a replay). Both lists, when set, have the same
/// length (at least 2); cuts are multiples of 128 and a replay cycle needs its cut. `None` when
/// neither is set.
pub(in crate::decode40) fn oss_cycle_plan() -> Result<Option<Vec<(usize, OssReplay)>>, String> {
    let split = std::env::var("DS41F_OSS_SPLIT_AT").ok();
    let replay = std::env::var("DS41F_OSS_SNAPSHOT_REPLAY").ok();
    if split.is_none() && replay.is_none() {
        return Ok(None);
    }
    let cuts = match &split {
        Some(text) => text.split(',').map(|item| item.trim().parse::<usize>()
            .map_err(|_| format!("DS41F_OSS_SPLIT_AT has a non-integer element {item:?}")))
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let modes = match &replay {
        Some(text) => text.split(',').map(|item| match item.trim() {
            "0" => Ok(OssReplay::Off),
            "1" => Ok(OssReplay::Replay),
            "noring" => Ok(OssReplay::NoRing),
            "full" => Ok(OssReplay::Full),
            "stale" => Ok(OssReplay::Stale),
            "pool" => Ok(OssReplay::Pool),
            other => Err(format!("DS41F_OSS_SNAPSHOT_REPLAY element {other:?} is not 0, 1, noring, stale, full or pool")),
        }).collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let len = cuts.len().max(modes.len());
    if len < 2 || (split.is_some() && cuts.len() != len) || (replay.is_some() && modes.len() != len) {
        return Err("DS41F_OSS_SPLIT_AT and DS41F_OSS_SNAPSHOT_REPLAY must list the same number (at least 2) of cycles".into());
    }
    if cuts.iter().any(|&h| h % 128 != 0) {
        return Err("DS41F_OSS_SPLIT_AT cuts must be multiples of 128".into());
    }
    let plan: Vec<_> = (0..len)
        .map(|i| (cuts.get(i).copied().unwrap_or(0), modes.get(i).copied().unwrap_or(OssReplay::Off)))
        .collect();
    if plan[0].1 != OssReplay::Off {
        return Err("DS41F_OSS_SNAPSHOT_REPLAY element 0 (the warm-up) must be 0".into());
    }
    if plan.iter().any(|&(cut, replay)| replay != OssReplay::Off && cut == 0) {
        return Err("A DS41F_OSS_SNAPSHOT_REPLAY cycle needs its DS41F_OSS_SPLIT_AT cut".into());
    }
    Ok(Some(plan))
}

impl CycleRuntime {
    /// Cache-hit check: install one cycle's settings before it runs.
    fn set_oss_cycle(&mut self, (split_at, replay): (usize, OssReplay)) -> Result<(), String> {
        if replay != OssReplay::Off && (!self.packed_prefill || !self.timing_only || split_at == 0) {
            return Err("DS41F_OSS_SNAPSHOT_REPLAY needs packed native-sampled prefill and a cut".into());
        }
        self.oss_split_at = (split_at != 0).then_some(split_at);
        self.oss_replay = replay;
        self.oss_replay_report = None;
        // Prefix cache (`pool`): no forced cut for the whole cycle; each pair's A carries its own
        // snapshot point and B its hit (`submit_cached`), as the serving layer submits them.
        self.scheduler.set_split_at(self.oss_split_at.filter(|_| replay != OssReplay::Pool));
        Ok(())
    }

    /// The cycle report fields: `oss_split_at` only for a cut cycle, the dispatch count, and
    /// a replay cycle's `oss_replay` receipt.
    fn oss_fields(&self, report: &mut Value) {
        if let Some(split_at) = self.oss_split_at {
            report["oss_split_at"] = json!(split_at);
        }
        report["oss_dispatch_split_seen"] = json!(self.oss_split_seen);
        if let Some(replay) = &self.oss_replay_report {
            report["oss_replay"] = replay.clone();
        }
    }
}

struct CycleOutcome {
    requests: Vec<BatchProbeRequest>,
    slots: Vec<Option<usize>>,
    dispatches: Vec<Value>,
    decode_dispatches: Vec<Value>,
    replacements: Vec<Value>,
    duration_ns: u64,
    engine_duration_ns: u64,
    peak_allocated_kv_blocks: usize,
    completed: usize,
    max_decode_batch: usize,
    placeholder_calls: usize,
    sampler_calls: usize,
    prompt_sampler_calls: usize,
    prompt_sampled_rows: usize,
    prompt_logits_d2h_bytes: usize,
    sampled_rows: usize,
    copy_staging: Option<Value>,
    dispatch_ledger: Option<CycleLedger>,
    /// The cycle's DSpark verify/draft totals; `None` without model drafts.
    dspark: Option<Value>,
}

/// Decode host gap: the host segments of one verify step outside `step_verify`, in loop order. The
/// draft graph launched by the previous step runs on the GPU from `loop_tail` to `draft_read`;
/// the GPU has nothing to run from the end of `draft_read` until the verify graph is enqueued.
const HOST_SEGMENTS: [&str; 9] = [
    "loop_tail",        // previous step's draft launch returned -> this step's first vote
    "unfinished_vote",  // the group's Unfinished round
    "phase_votes",      // next_phase: the prefill election round(s)
    "plan",             // scheduler.plan
    "early_decode_vote",// Decode host gap: the decode disposition round, when it runs before the draft read
    "draft_read",       // finish_draft: wait for the draft graph and read its tokens
    "decode_vote",      // the decode disposition round, when it runs after the draft read
    "verify_rows",      // row list, draft extension, seeds (up to the step_verify call)
    "post_verify",      // step_verify returned -> draft launch call
];

/// Decode host gap (`DS41F_R12_DECODE_VOTE_EARLY=1`, default off): the decode disposition vote runs
/// before the read-back of the previous step's drafts instead of after it. The vote depends
/// only on the scheduler's row count, and the draft graph is still running on the GPU at that
/// point, so the round trip no longer sits between the draft's end and the verify launch.
/// Every rank runs the same order, so the vote rounds still pair up.
fn r12_decode_vote_early() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R12_DECODE_VOTE_EARLY").as_deref() == Ok("1"))
}

/// The cycle's DSpark verify/draft accounting.
#[derive(Default)]
struct DsparkTotals {
    verify_steps: u64,
    verify_rows: u64,
    verify_requests: u64,
    drafted: u64,
    accepted: u64,
    emitted: u64,
    placeholder_drafts: u64,
    verify_ns: u64,
    draft_steps: u64,
    padding_draft_steps: u64,
    draft_requests: u64,
    draft_ns: u64,
    /// Draft skip: whether the cycle may skip draft steps, and the decode steps of this rank
    /// (verify or placeholder) after which the group ran none.
    draft_skip: bool,
    skipped_draft_steps: u64,
    /// Host time from the verify branch's entry to the `step_verify` call (draft extension,
    /// row and seed lists), and from the loop top to that entry (votes, plan, draft read-back).
    verify_prep_ns: u64,
    loop_to_verify_ns: u64,
    /// Decode host gap: the host time of a verify step outside `step_verify`, by segment
    /// ([`HOST_SEGMENTS`]), summed over the cycle's verify steps.
    host_ns: [u64; HOST_SEGMENTS.len()],
    /// Lookup drafts (`DS41F_R12_LOOKUP_DRAFT=1`): request-steps drafted by prompt lookup, and their
    /// drafted and accepted tokens (included in the totals above).
    lookup_requests: u64,
    lookup_drafted: u64,
    lookup_accepted: u64,
}

impl DsparkTotals {
    fn report(&self) -> Value {
        let per = |total: u64, count: u64| if count == 0 { Value::Null } else { json!(total as f64 / count as f64) };
        json!({
            "drafts": "dspark_model", "nextn": DSPARK_BLOCK,
            "verify_steps": self.verify_steps, "verify_rows": self.verify_rows,
            "verify_requests": self.verify_requests, "drafted": self.drafted,
            "accepted": self.accepted, "emitted": self.emitted,
            "placeholder_drafts": self.placeholder_drafts,
            "accept_per_draft": per(self.accepted, self.drafted),
            "emitted_per_request_step": per(self.emitted, self.verify_requests),
            "verify_ns": self.verify_ns, "verify_ms_per_step": per(self.verify_ns, self.verify_steps * 1_000_000),
            "draft_steps": self.draft_steps, "padding_draft_steps": self.padding_draft_steps,
            "draft_requests": self.draft_requests, "draft_ns": self.draft_ns,
            "draft_ms_per_step": per(self.draft_ns, self.draft_steps * 1_000_000),
            "verify_prep_ms_per_step": per(self.verify_prep_ns, self.verify_steps * 1_000_000),
            "loop_to_verify_ms_per_step": per(self.loop_to_verify_ns, self.verify_steps * 1_000_000),
            "host_us_per_step": HOST_SEGMENTS.iter().zip(self.host_ns)
                .map(|(name, total)| ((*name).to_owned(), per(total, self.verify_steps * 1_000)))
                .collect::<serde_json::Map<_, _>>(),
            "decode_vote_early": r12_decode_vote_early(),
            "draft_skip": self.draft_skip, "skipped_draft_steps": self.skipped_draft_steps,
            "lookup_draft": lookup_draft::enabled(),
            "lookup_requests": self.lookup_requests, "lookup_drafted": self.lookup_drafted,
            "lookup_accepted": self.lookup_accepted,
            "lookup_accept_per_draft": per(self.lookup_accepted, self.lookup_drafted),
        })
    }
}

/// Verify in place (`DS41F_R11_VERIFY_IN_PLACE=1`, default off): verify borrows each
/// request's own history with its drafts appended instead of cloning it per step.
fn r11_verify_in_place() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R11_VERIFY_IN_PLACE").as_deref() == Ok("1"))
}

/// Whether verification uses the DSpark draft model. A plan with oracle drafts keeps the
/// oracle-draft path; every rank's plan has the same form.
fn dspark_model_drafts(oracles: &[Option<Vec<usize>>]) -> bool {
    r11_nextn() != 0 && crate::layer0::r11_draft_layers() != 0 && oracles.iter().all(Option::is_none)
}

const G1024_REQUIRED_GRAPH_FLAGS: &[&str] = &[
    "DS41F_R10_CHUNKED_PREFILL",
    "DS41F_R10_BATCH_PACKED_PREFILL",
    "DS41F_R10_BATCH_DIRECT_K",
    "DS41F_R10_NATIVE_DECODE_KV",
    "DS41F_R10_CLOSED_LOOP_GRAPH",
    "DS41F_R10_CLOSED_LOOP_PLACEHOLDER_GRAPH",
    "DS41F_R10_DISPATCH_LEDGER",
    "DS41F_R10_CAPTURE_TEXT_ENGRAM",
    "DS41F_R10_ORIGINAL_GRAPH_METADATA",
];

const G1024_DIAGNOSTIC_FLAGS: &[&str] = &[
    "DS41F_R10_BATCH_GRAPH_COMPARE",
    "DS41F_R10_BATCH_FIRST_DIFF",
    "DS41F_R10_PACKED_PREFILL_BASELINE",
    "DS41F_R10_PACKED_PREFILL_FULL_LOGITS",
    "DS41F_R10_PACKED_PREFILL_POST_PUBLICATION_RESET",
    "DS41F_R10_GRAPH_REPLAY_EVENTS",
];

pub(super) fn check_g1024_profile(
    measured: bool,
    read: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<(), String> {
    if !measured {
        return Err("G1024 timing requires the broker measured phase".into());
    }
    let enabled = |name| read(name).as_deref() == Some(std::ffi::OsStr::new("1"));
    for name in G1024_REQUIRED_GRAPH_FLAGS {
        if !enabled(name) {
            return Err(format!("G1024 timing requires {name}=1"));
        }
    }
    for name in G1024_DIAGNOSTIC_FLAGS {
        if enabled(name) {
            return Err(format!("G1024 native sampling cannot run with {name}=1"));
        }
    }
    Ok(())
}

pub(super) fn run(
    model: &mut GenerationModel,
    plan: &Plan,
    inputs: Vec<Vec<usize>>,
    plan_bytes: &[u8],
    out: &Path,
    load_ns: u64,
    votes: GroupVotes,
    measured: Option<&MeasuredPhase>,
) -> Result<Value, String> {
    let width = batch_width(plan)?;
    let g1024 = plan.purpose == BATCH_G1024_TIMING_PURPOSE || plan.purpose == BATCH_R11_TIMING_PURPOSE;
    let timing_only = g1024 || plan.purpose == BATCH_TIMING_PURPOSE;
    let (output_tokens, measured_cycles) = if g1024 {
        (crate::decode40::decode_scheduler::G1024_OUTPUT_TOKENS, 1)
    } else {
        (BATCH_OUTPUT_TOKENS, 5)
    };
    // Cache-hit check: per-cycle settings; element 0 is the warm-up.
    let oss_cycles = oss_cycle_plan()?;
    if oss_cycles.is_some() && (!g1024 || measured.is_none()) {
        return Err("DS41F_OSS_SPLIT_AT / DS41F_OSS_SNAPSHOT_REPLAY need a measured G1024 timing plan".into());
    }
    let measured_cycles = oss_cycles.as_ref().map_or(measured_cycles, |cycles| cycles.len() - 1);
    if timing_only
        && (decode_batch_trace::enabled()
            || !crate::layer0::head_f32_enabled()?
            || !crate::layer0::tail_handoff_enabled())
    {
        return Err(
            "Native sampler timing requires an FP32 device head and trace-free tail handoff".into(),
        );
    }
    let direct_index_k = std::env::var("DS41F_R10_BATCH_DIRECT_K").as_deref() == Ok("1");
    let packed_prefill = std::env::var("DS41F_R10_BATCH_PACKED_PREFILL").as_deref() == Ok("1");
    let prefill_full_logits =
        std::env::var("DS41F_R10_PACKED_PREFILL_FULL_LOGITS").as_deref() == Ok("1");
    let post_publication_reset = crate::decode40::batch_decode::packed_prefill_post_publication_reset_enabled();
    if post_publication_reset && !prefill_full_logits {
        return Err("Post-publication packed reset requires full prefill logits".into());
    }
    if prefill_full_logits && !(packed_prefill && timing_only) {
        return Err("Full prefill logits diagnostic requires packed prefill and native sampled decode".into());
    }
    let prefill_baseline = packed_prefill_baseline_enabled();
    if prefill_baseline && !packed_prefill {
        return Err("Packed baseline diagnostic requires packed closed-loop prefill".into());
    }
    if packed_prefill && !direct_index_k {
        return Err("Packed closed-loop prefill requires the native index K pool".into());
    }
    let graph_decode = std::env::var("DS41F_R10_CLOSED_LOOP_GRAPH").as_deref() == Ok("1");
    let graph_placeholder =
        std::env::var("DS41F_R10_CLOSED_LOOP_PLACEHOLDER_GRAPH").as_deref() == Ok("1");
    if graph_placeholder && !graph_decode {
        return Err("Placeholder graph requires closed-loop real decode graph".into());
    }
    if graph_decode
        && (!timing_only
            || !packed_prefill
            || !direct_index_k
            || std::env::var("DS41F_R10_BATCH_GRAPH_COMPARE").as_deref() == Ok("1"))
    {
        return Err("Closed-loop graph requires packed direct-K prefill and native sampled decode".into());
    }
    let dispatch_ledger = std::env::var("DS41F_R10_DISPATCH_LEDGER").as_deref() == Ok("1");
    if dispatch_ledger && (measured.is_none() || !graph_decode || !graph_placeholder) {
        return Err("Dispatch ledger requires warm measured real and placeholder graphs".into());
    }
    let event_profile = std::env::var("DS41F_R10_GRAPH_REPLAY_EVENTS").as_deref() == Ok("1");
    if event_profile && (!cfg!(feature = "cuda-mem") || measured.is_none() || !graph_placeholder
        || (plan.prompt_tokens, width) != (16, 1))
    {
        return Err("Graph replay events require the measured N16 C8 real and placeholder graphs".into());
    }
    // Prefix cache (`DS41F_OSS_SNAPSHOT_REPLAY=pool`): pages and snapshot slots for every pair at
    // the deepest pool cut, reserved before the engine sizes its KV arena.
    if let Some(cycles) = oss_cycle_plan()? {
        let deepest = cycles.iter().filter(|(_, mode)| *mode == OssReplay::Pool).map(|&(h, _)| h).max();
        if let Some(h) = deepest {
            if prefix_capture_all()?.is_some() {
                return Err("DS41F_DIAG_PREFIX_CAPTURE_ALL and pool replay cycles reserve the cache differently".into());
            }
            let pairs = oss_replay_pairs(width)?;
            crate::decode40::batch_decode::reserve_prefix_cache(pairs * (h / crate::layer0::KV_ALLOCATION_PAGE), pairs);
        }
    }
    // Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL`): the serving layer's reservation.
    if let Some(config) = prefix_capture_all()? {
        crate::decode40::batch_decode::reserve_prefix_cache(config.pages, config.slots);
    }
    let mut engine = NativeDecodeBatch::new(
        &model.geo,
        &model.topo,
        width,
        crate::decode40::decode_scheduler::r11_max_model_len().unwrap_or(plan.prompt_tokens + output_tokens),
    )?;
    // Under DSpark nextn 5 the real graph verifies 1 + 5 rows per request.
    let verify_rows = width * (r11_nextn() + 1);
    if graph_decode {
        if r11_nextn() != 0 {
            engine.enable_verify_graph(plan.rank as i32, verify_rows)?;
        } else {
            engine.enable_graph(plan.rank as i32)?;
        }
    } else if r11_nextn() != 0 {
        return Err("DSpark verify requires the closed-loop real decode graph".into());
    }
    let compact_decode_vote =
        std::env::var("DS41F_R10_COMPACT_DECODE_VOTE").as_deref() == Ok("1");
    let mut runtime = CycleRuntime {
        width,
        output_tokens,
        timing_only,
        direct_index_k,
        packed_prefill,
        prefill_full_logits,
        graph_decode,
        graph_placeholder,
        dispatch_ledger,
        compact_decode_vote,
        sampler: NativeSampler::load(verify_rows)?,
        placeholder: None,
        prefill_eager: PrefillEager::Off,
        cycles_run: 0,
        prefill_placeholder: None,
        engine,
        votes,
        scheduler: if g1024 { DecodeScheduler::new_g1024_width(width)? } else { DecodeScheduler::new(width)? },
        session: None,
        oss_split_at: None,
        oss_split_seen: 0,
        oss_replay: OssReplay::Off,
        oss_replay_report: None,
        capture_all_report: None,
    };
    let digest = crate::tapio::sha256_hex(plan_bytes);
    let pass = if graph_decode {
        "CLOSED_LOOP_GRAPH_BATCH_PASS"
    } else {
        "CLOSED_LOOP_EAGER_BATCH_PASS"
    };
    let Some(phase) = measured else {
        let outcome = runtime.run_cycle(model, plan, inputs)?;
        let mut report = runtime.report(outcome, plan, &digest, out, load_ns, None)?;
        runtime.finish_graphs(&mut report)?;
        record_native_kernels(model, &mut report);
        if compact_decode_vote {
            report["compact_decode_vote"] = json!(true);
        }
        return Ok(report);
    };
    let observation_requested = std::env::var_os("DS41F_R10_G1024_SAMPLE_OBSERVATION")
        .is_some_and(|value| value == "1");
    let observe = g1024 && width == 32 && plan.rank == 4 && observation_requested;
    let observation = g1024_sample_observer::WarmScope::start(observe);
    let cache_observation = g1024_persistent_cache_observer::WarmScope::start(observe, out);
    if let Some(cycles) = &oss_cycles {
        runtime.set_oss_cycle(cycles[0])?;
    }
    let first = runtime.run_cycle(model, plan, inputs.clone())?;
    let observation = observation.finish();
    let cache_observation = cache_observation.finish();
    let mut first = runtime.report(first, plan, &digest, out, load_ns, None)?;
    if oss_cycles.is_some() {
        runtime.oss_fields(&mut first);
    }
    if let Some(capture) = runtime.capture_all_report.take() {
        first["prefix_capture_all"] = capture;
    }
    if first["state"] != pass {
        return Err("Closed-loop measured warm-up tokens differ from the frozen plan".into());
    }

    // Keep input copies and final receipt construction outside the guard. Each
    // cycle refills the same scheduler and KV/sampler/EP owners.
    let repeated_inputs: Vec<_> = (0..measured_cycles).map(|_| inputs.clone()).collect();
    let mut outcomes = Vec::with_capacity(measured_cycles);
    let profile_rank =
        plan.rank == 0 && std::env::var("DS41F_R10_BATCH_NSYS_RANGE").as_deref() == Ok("1");
    #[cfg(feature = "cuda-mem")]
    let trace_events = event_profile && plan.rank == 0;
    #[cfg(feature = "cuda-mem")]
    if trace_events {
        runtime.engine.prepare_graph_event_profile(30)?;
        runtime.placeholder.as_mut().ok_or("Missing warmed placeholder graph")?
            .prepare_graph_event_profile(110)?;
    }
    phase.boundary("ready", "go")?;
    let mut oss_reports = Vec::new();
    let mut capture_reports = Vec::new();
    for (cycle, inputs) in repeated_inputs.into_iter().enumerate() {
        let range = (profile_rank && cycle == 0)
            .then(NsightRange::start)
            .transpose()?;
        if let Some(cycles) = &oss_cycles {
            runtime.set_oss_cycle(cycles[cycle + 1])?;
        }
        let outcome = runtime.run_cycle(model, plan, inputs)?;
        capture_reports.push(runtime.capture_all_report.take());
        if oss_cycles.is_some() {
            let mut fields = json!({});
            runtime.oss_fields(&mut fields);
            oss_reports.push(fields);
        }
        if let Some(range) = range {
            range.stop()?;
        }
        #[cfg(feature = "cuda-mem")]
        if trace_events && cycle == 0 {
            runtime.engine.stop_graph_event_profile()?;
            runtime.placeholder.as_mut().ok_or("Missing warmed placeholder graph")?
                .stop_graph_event_profile()?;
        }
        outcomes.push(outcome);
    }
    phase.boundary("done", "closed")?;
    let cycles = outcomes
        .into_iter()
        .enumerate()
        .map(|(index, outcome)| {
            let mut report = runtime.report(outcome, plan, &digest, out, load_ns, Some(index))?;
            report["cycle"] = json!(index);
            if let Some(Some(capture)) = capture_reports.get(index) {
                report["prefix_capture_all"] = capture.clone();
            }
            if let Some(fields) = oss_reports.get(index).and_then(Value::as_object) {
                for (key, value) in fields {
                    report[key] = value.clone();
                }
                mark_oss_roles(&mut report);
            }
            Ok(report)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let exact = cycles.iter().all(|cycle| cycle["state"] == pass);
    let mut report = json!({
        "state": if exact { "CLOSED_LOOP_MEASURED_BATCH_PASS" } else { "CLOSED_LOOP_MEASURED_BATCH_MISMATCH" },
        "purpose": plan.purpose, "rank": plan.rank, "prompt_tokens": plan.prompt_tokens,
        "plan_sha256": digest, "load_ns": load_ns,
        "warmup_cycles": 1, "measured_cycles": measured_cycles,
        "warmup": first, "cycles": cycles, "formal_performance_qualification": false,
    });
    if g1024 {
        report["output_tokens"] = json!(output_tokens);
    }
    runtime.finish_graphs(&mut report)?;
    if let Some(cache_observation) = cache_observation {
        report["g1024_persistent_cache_observation"] = cache_observation;
    }
    if let Some(observation) = observation {
        report["g1024_sample_observation"] = observation.persist(out).unwrap_or_else(|error| {
            json!({"status":"NO_READING", "observer_error":error})
        });
    }
    record_native_kernels(model, &mut report);
    if compact_decode_vote {
        report["compact_decode_vote"] = json!(true);
    }
    if prefill_full_logits {
        report["prefill_full_logits_diagnostic"] = json!(true);
    }
    if dispatch_ledger {
        // The real graph verifies 1 + nextn rows per request.
        let graph_receipts = verify_dispatch_graph_receipts(&report, width * (r11_nextn() + 1))?;
        report["dispatch_ledger"] = json!({
            "schema": "dsv41f-r10-rank-dispatch-ledger-v1",
            "rank": plan.rank, "pid": std::process::id(),
            "loaded_once": true, "warmups_excluded": true,
            "ep_session_identity": runtime.ledger_session_identity()?,
            "token_ready_boundary": "request_output_publication",
            "prefill_boundary": "first_prefill_dispatch_to_first_output_publication",
            "native_graph_receipts": graph_receipts,
        });
    }
    Ok(report)
}

/// Cache-hit check: a replay cycle's A and B requests carry `oss_role` "A" / "B".
fn mark_oss_roles(report: &mut Value) {
    let pairs: Vec<(u64, u64)> = report["oss_replay"]["pairs"].as_array().map_or_else(Vec::new, |pairs| {
        pairs.iter().filter_map(|pair| Some((pair["a_index"].as_u64()?, pair["b_index"].as_u64()?))).collect()
    });
    if let Some(requests) = report["requests"].as_array_mut() {
        for request in requests {
            let Some(index) = request["index"].as_u64() else { continue };
            if pairs.iter().any(|&(a, _)| a == index) {
                request["oss_role"] = json!("A");
            } else if pairs.iter().any(|&(_, b)| b == index) {
                request["oss_role"] = json!("B");
            }
        }
    }
}

/// Cache-hit check (`DS41F_OSS_REPLAY_PAIRS`, default 1): replay pairs per rank in a
/// replay cycle, at most the rank-local width (pair k replays first-wave request k into refill
/// width + k). More pairs give the gate and its negative control statistical power.
pub(in crate::decode40) fn oss_replay_pairs(width: usize) -> Result<usize, String> {
    match std::env::var("DS41F_OSS_REPLAY_PAIRS").ok().as_deref() {
        None | Some("") => Ok(1),
        Some(text) => match text.trim().parse::<usize>() {
            Ok(pairs) if (1..=width).contains(&pairs) => Ok(pairs),
            _ => Err(format!("DS41F_OSS_REPLAY_PAIRS={text} is not in 1..={width}")),
        },
    }
}

fn record_native_kernels(model: &GenerationModel, report: &mut Value) {
    report["original_dg_runtime"] = crate::native_prefill_projection::runtime_profile_report();
    report["native_current_hidden_projection"] = crate::native_prefill_projection::current_hidden_report();
    if let Some(head) = model.weights.native_head_report() {
        report["native_head"] = head;
    }
    for (key, value) in model.weights.native_mhc_reports() {
        if let Some(value) = value {
            report[key] = value;
        }
    }
}

/// The bucketed verify graphs' join with the dispatch ledger. Every real decode
/// dispatch is either an eager warm walk or a replay of one bucket owner at that owner's
/// width; per owner the replays match its receipt, and the eager walks add up to the
/// bucket graphs' warm walks (a discarded warm is walked again).
fn verify_bucket_graph_receipts(report: &Value) -> Result<Vec<Value>, String> {
    let graphs = report["batch_graphs"].as_array().ok_or("Missing verify bucket graph receipts")?;
    let mut owners = std::collections::BTreeMap::new();
    let mut warm_expected = 0;
    for graph in graphs {
        let owner = &graph["owner"];
        let Some(id) = owner["owner_id"].as_u64().filter(|&id| id != 0) else {
            // A bucket warmed but never captured has no owner and no replays.
            warm_expected += graph["warm_eager_steps"].as_u64().unwrap_or(0);
            continue;
        };
        let width = graph["width"].as_u64().ok_or("Missing verify bucket width")?;
        if graph["placeholder"] != false || owners.insert(id.to_string(), (width, owner["real_replays"].as_u64().unwrap_or(0), 0u64)).is_some() {
            return Err("Verify bucket graph owners alias or are placeholders".into());
        }
        warm_expected += graph["warm_eager_steps"].as_u64().unwrap_or(0);
    }
    let mut eager = 0;
    // Dual geometry with `DS41F_LONG_DECODE_GRAPH=0`: a step whose rows reach past the short tier
    // runs eagerly on the long tables (`NativeDecodeBatch::forward`), no warm walk of a bucket
    // graph: counted apart. With long graphs an eager long step is a long graph's warm walk.
    let mut long_eager = 0;
    let cycles = report["cycles"].as_array().ok_or("Missing measured graph cycles")?;
    for cycle in std::iter::once(&report["warmup"]).chain(cycles) {
        let steps = cycle["dispatch_ledger"]["dispatches"].as_array()
            .ok_or("Missing native graph dispatch witnesses")?;
        for step in steps.iter().filter(|step| step["phase"] == "decode") {
            if step["rows"].as_array().ok_or("Missing decode dispatch rows")?.is_empty() {
                continue;
            }
            match step["path"].as_str() {
                Some("eager") => {
                    let longest = step["rows"].as_array().into_iter().flatten()
                        .filter_map(|row| row["context_len"].as_u64()).max().unwrap_or(0) as usize;
                    if crate::layer0::dual_geometry() && !crate::decode40::batch_decode::long_decode_graph()
                        && crate::layer0::Geometry::for_context(longest + crate::decode40::batch_decode::KV_LOOKAHEAD)
                            == crate::layer0::Geometry::Long
                    {
                        long_eager += 1;
                    } else {
                        eager += 1;
                    }
                }
                Some("native_graph") => {
                    let launch = &step["graph_launch"];
                    let key = launch["owner"].as_str().map(str::to_string)
                        .or_else(|| launch["owner"].as_u64().map(|id| id.to_string()))
                        .ok_or("Dispatch witness has no graph owner")?;
                    let entry = owners.get_mut(&key).ok_or("Dispatch witness does not join a verify bucket owner")?;
                    if launch["width"].as_u64() != Some(entry.0) {
                        return Err("Dispatch witness width differs from its bucket owner".into());
                    }
                    entry.2 += 1;
                }
                _ => return Err("Unexpected decode path in graph dispatch ledger".into()),
            }
        }
    }
    if eager != warm_expected || owners.values().any(|&(_, expected, seen)| expected != seen) {
        return Err(format!("Dispatch and verify bucket replay counts differ (eager {eager}, warm walks {warm_expected}, \
                            long-geometry eager {long_eager})"));
    }
    Ok(owners.into_iter().map(|(owner, (width, _, replays))| json!({
        "owner_id": owner, "width": width, "placeholder": false, "native_replays": replays,
    })).collect())
}

fn verify_dispatch_graph_receipts(report: &Value, width: usize) -> Result<Value, String> {
    let mut receipts = Vec::with_capacity(2);
    let buckets = !crate::decode40::decode_scheduler::r11_verify_buckets().is_empty();
    let bucket_receipts = if buckets { verify_bucket_graph_receipts(report)? } else { Vec::new() };
    for (key, expected_width, real) in [
        ("batch_graph", width, true),
        ("placeholder_graph", 1, false),
    ] {
        if real && buckets {
            continue;
        }
        let graph = &report[key];
        let owner = &graph["owner"];
        let id = owner["owner_id"]
            .as_u64()
            .filter(|&id| id != 0)
            .ok_or("Missing native graph owner ID")?;
        let expected_replays = owner["real_replays"]
            .as_u64()
            .filter(|&count| count != 0)
            .ok_or("Missing native graph replay count")?;
        if graph["width"] != expected_width
            || graph["placeholder"] != !real
            || graph["real_replays"] != expected_replays
        {
            return Err("Final native graph owner geometry differs".into());
        }
        let owner_id = id.to_string();
        let mut replays = 0;
        let mut warm_eager = 0;
        let cycles = report["cycles"]
            .as_array()
            .ok_or("Missing measured graph cycles")?;
        for (index, cycle) in std::iter::once(&report["warmup"]).chain(cycles).enumerate() {
            let steps = cycle["dispatch_ledger"]["dispatches"]
                .as_array()
                .ok_or("Missing native graph dispatch witnesses")?;
            for step in steps.iter().filter(|step| step["phase"] == "decode") {
                let rows = step["rows"]
                    .as_array()
                    .ok_or("Missing decode dispatch rows")?;
                if real == rows.is_empty() {
                    continue;
                }
                match step["path"].as_str() {
                    Some("eager") if index == 0 && replays == 0 && warm_eager == 0 => {
                        warm_eager += 1;
                    }
                    Some("native_graph") => {
                        let launch = &step["graph_launch"];
                        if launch["owner"] != owner_id || launch["width"] != expected_width {
                            return Err(
                                "Dispatch witness does not join the native graph owner".into()
                            );
                        }
                        replays += 1;
                    }
                    _ => return Err("Unexpected eager decode in graph dispatch ledger".into()),
                }
            }
        }
        if replays != expected_replays || warm_eager != 1 || graph["warm_eager_steps"] != warm_eager
        {
            return Err("Dispatch and native graph replay counts differ".into());
        }
        receipts.push(json!({
            "owner_id": owner_id, "width": expected_width, "placeholder": !real,
            "native_replays": replays, "warm_eager_steps": warm_eager,
        }));
    }
    if buckets {
        let placeholder = &receipts[0]["owner_id"];
        if bucket_receipts.iter().any(|receipt| &receipt["owner_id"] == placeholder) {
            return Err("Real and placeholder native graph owner IDs alias".into());
        }
        receipts.splice(0..0, bucket_receipts);
    } else if receipts[0]["owner_id"] == receipts[1]["owner_id"] {
        return Err("Real and placeholder native graph owner IDs alias".into());
    }
    Ok(json!(receipts))
}

impl CycleRuntime {
    fn finish_graphs(&mut self, report: &mut Value) -> Result<(), String> {
        if self.graph_decode {
            if crate::decode40::decode_scheduler::r11_verify_buckets().is_empty() {
                report["batch_graph"] = json!(self.engine.finish_graph()?);
            } else {
                // One receipt per verify bucket graph.
                report["batch_graphs"] = json!(self.engine.finish_bucket_graphs()?);
            }
        }
        // One receipt per draft bucket graph.
        if let Some(receipts) = self.engine.finish_draft_graphs()? {
            report["draft_graphs"] = receipts;
        }
        // Diagnostic: large fills per requesting line (`DS41F_R11_MEMSET_CENSUS=1`).
        if let Some(census) = crate::cudamem::memset_census() {
            report["memset_census"] = census;
        }
        if self.graph_placeholder {
            let placeholder = self.placeholder.as_mut().ok_or("Missing placeholder graph")?;
            report["placeholder_graph"] = json!(placeholder.finish_graph()?);
        }
        Ok(())
    }

    fn run_cycle(
        &mut self,
        model: &mut GenerationModel,
        plan: &Plan,
        mut inputs: Vec<Vec<usize>>,
    ) -> Result<CycleOutcome, String> {
        let Self {
            width,
            output_tokens,
            timing_only,
            direct_index_k,
            packed_prefill,
            prefill_full_logits,
            graph_decode,
            graph_placeholder,
            dispatch_ledger,
            compact_decode_vote,
            sampler,
            placeholder,
            prefill_eager,
            cycles_run,
            prefill_placeholder,
            engine,
            votes,
            scheduler,
            session,
            oss_split_at,
            oss_split_seen,
            oss_replay,
            oss_replay_report,
            capture_all_report,
        } = self;
        *oss_split_seen = 0;
        *oss_replay_report = None;
        *capture_all_report = None;
        let (width, timing_only, direct_index_k, packed_prefill) =
            (*width, *timing_only, *direct_index_k, *packed_prefill);
        let mut placeholder_calls = 0;
        let mut sampler_calls = 0;
        let mut prompt_sampler_calls = 0;
        let mut prompt_sampled_rows = 0;
        let mut prompt_logits_d2h_bytes = 0;
        let post_publication_reset = crate::decode40::batch_decode::packed_prefill_post_publication_reset_enabled();
        let mut sampled_rows = 0;
        if scheduler.has_unfinished() {
            return Err("Closed-loop warm cycle began before the prior queue retired".into());
        }
        let copies_before = (*graph_decode
            && std::env::var("DS41F_R10_BATCH_GRAPH_PINNED_IO").as_deref() == Ok("1"))
        .then(crate::copystage::stats);
        let mut packed_progress = PackedPrefillProgress::default();
        let row_bytes = model.geo.vocab * size_of::<f32>();
        // Cache-hit check: in a replay cycle, pair k (k < `DS41F_OSS_REPLAY_PAIRS`, default
        // 1) gives refill B = width + k the prompt of first-wave request A = k. A's chunk ending
        // at the cut H is snapshotted; B starts at H on its own slot from that snapshot.
        let oss_roles = match oss_replay.install() {
            None => None,
            Some(mode) => {
                let h = (*oss_split_at).ok_or("A replay cycle needs its cut")?;
                let pairs = oss_replay_pairs(width)?;
                let output = |index: usize| plan.requests[index].output_tokens.unwrap_or(*output_tokens);
                let mut list = Vec::with_capacity(pairs);
                for a in 0..pairs {
                    let b = width + a;
                    if inputs.len() <= b
                        || inputs[a].len() != inputs[b].len()
                        || output(a) != output(b)
                        || odd_length_interim(inputs[a].len()) != 0
                        || inputs[a].len() <= h
                    {
                        return Err("A replay pair needs a refill with its first-wave request's even prompt and output lengths".into());
                    }
                    inputs[b] = inputs[a].clone();
                    list.push((a, b));
                }
                Some((list, h, mode))
            }
        };
        let mut oss_snapshots: std::collections::BTreeMap<usize, OssSnapshot> = std::collections::BTreeMap::new();
        // Prefix cache (`pool`): pair A's cache pages and snapshot slot, once captured.
        let pool_cut = |a: usize, h: usize| -> (Vec<u32>, u32) {
            let per = h / crate::layer0::KV_ALLOCATION_PAGE;
            (((a * per) as u32..((a + 1) * per) as u32).collect(), a as u32)
        };
        let mut pool_captured: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
        let mut oss_installs: std::collections::BTreeMap<usize, Value> = std::collections::BTreeMap::new();
        // Every request's own prompt length (the plan's when it carries none).
        let prompt_lens: Vec<usize> = inputs.iter().map(Vec::len).collect();
        if !timing_only && prompt_lens.iter().any(|&len| odd_length_interim(len) != 0) {
            return Err("The odd-length interim needs the native-sampled timing path".into());
        }
        // Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL`): every text request's snapshot point.
        let mut capture_all = prefix_capture_all()?.map(CaptureAllCycle::new);
        if capture_all.is_some() && (!packed_prefill || !timing_only || *oss_replay != OssReplay::Off) {
            return Err("DS41F_DIAG_PREFIX_CAPTURE_ALL needs packed native-sampled prefill and no replay cycle".into());
        }
        let capture_points: Vec<Option<usize>> = prompt_lens.iter().enumerate()
            .map(|(index, &len)| scheduler.deepest_snapshot_point(len - odd_length_interim(len))
                .filter(|_| capture_all.is_some() && plan.requests[index].image.is_none()))
            .collect();
        let mut requests: Vec<_> = inputs
            .into_iter()
            .enumerate()
            .map(|(index, ids)| BatchProbeRequest {
                index,
                ids,
                logits: Vec::with_capacity(if timing_only {
                    0
                } else {
                    *output_tokens * row_bytes
                }),
                token_ready_ns: Vec::with_capacity(*output_tokens),
                nonfinite_rows: 0,
                submitted_ns: 0,
                prefill_ns: 0,
            })
            .collect();
        let mut slots = vec![None; requests.len()];
        let mut dispatches = Vec::new();
        let mut decode_dispatches = Vec::new();
        let mut replacements = Vec::new();
        // Minimum physical block capacity measured across the frozen DP8 reference cells.
        const FROZEN_REFERENCE_MIN_BLOCKS: usize = 968_380;
        let mut peak_allocated_kv_blocks = 0;
        let mut max_decode_batch = 0;
        let mut duration_ns = 0;
        let mut completed = 0;
        // Oracle drafts are the reference run's generated tokens per request.
        let oracles = plan.requests.iter().map(|request| request.oracle.as_ref().map(|path| {
            let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
            if bytes.len() % 4 != 0 {
                return Err("Oracle draft file is not a u32 array".to_string());
            }
            Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect::<Vec<_>>())
        }).transpose()).collect::<Result<Vec<_>, String>>()?;
        let verify_width = width * (r11_nextn() + 1);
        // Each request's drafts from its latest draft step; `None` before its
        // first one (DeepInfer verifies the placeholder `vocab - 1` after the prefill).
        let model_drafts = dspark_model_drafts(&oracles);
        if model_drafts && r11_nextn() != DSPARK_BLOCK {
            return Err("DSpark model drafts require nextn equal to the DFlash block".into());
        }
        let mut drafts_by_request: Vec<Option<[usize; DSPARK_BLOCK]>> = vec![None; requests.len()];
        // Lookup drafts: each request's draft-source state (built on its first verify step, dropped
        // when it finishes).
        let lookup_drafts = lookup_draft::enabled() && model_drafts;
        let mut draft_choices: Vec<Option<Box<lookup_draft::DraftChoice>>> = (0..requests.len()).map(|_| None).collect();
        // Draft skip (`DS41F_R12_DRAFT_SKIP=1`): the switch names its ground instead of being
        // ignored where it cannot apply. The lookup source scores the model's drafts every step.
        if draft_skip::enabled() && (!model_drafts || lookup_drafts || !r11_continuous() || *compact_decode_vote) {
            return Err("DS41F_R12_DRAFT_SKIP requires DSpark model drafts and DS41F_R11_CONTINUOUS=1, \
                without DS41F_R12_LOOKUP_DRAFT and DS41F_R10_COMPACT_DECODE_VOTE".into());
        }
        let mut draft_needs = vec![draft_skip::Need::default(); requests.len()];
        let mut dspark = DsparkTotals::default();
        let mut ledger = (*dispatch_ledger)
            .then(|| CycleLedger::begin(requests.len()))
            .transpose()?;
        let started = ledger.as_ref().map_or_else(Instant::now, CycleLedger::started);
        // A long-context plan may hold fewer requests than slots.
        // Diagnostics (`DS41F_DIAG_RANK_INFLIGHT=N`, default off): at most N requests of this rank
        // run at once (each finished one admits the next), e.g. 1 for single-request references.
        let inflight_cap = std::env::var("DS41F_DIAG_RANK_INFLIGHT").ok()
            .and_then(|text| text.parse::<usize>().ok()).filter(|&cap| cap > 0).unwrap_or(usize::MAX);
        let first_wave = width.min(requests.len()).min(inflight_cap);
        for index in 0..first_wave {
            let output = plan.requests[index].output_tokens.unwrap_or(*output_tokens);
            let pool_point = oss_roles.as_ref().filter(|_| *oss_replay == OssReplay::Pool)
                .and_then(|(pairs, h, _)| pairs.iter().any(|&(a, _)| a == index).then_some(*h));
            if let Some(h) = pool_point.filter(|_| plan.requests[index].image.is_none()) {
                requests[index].submitted_ns = first_output_since_begin_ns(started, Instant::now())?;
                scheduler.submit_cached(index, prompt_lens[index], output, 0, Some(h))?;
                continue;
            }
            submit(scheduler, engine, &mut requests, index, prompt_lens[index], output,
                   plan.requests[index].image.as_ref(), started)?;
        }
        let mut issued = first_wave;
        // Deferred draft read (`DS41F_R11_DEFER_DRAFT_READ=1`): the owners of a launched
        // draft step whose drafts are read back after the next dispatch's votes and plan.
        let mut pending_draft: Option<Vec<usize>> = None;
        // Idle prefill: whether the whole group had no decode rows at the last decode step.
        // Eager prefill: the first cycle of the run (the warm-up) keeps the cadence. It captures each
        // verify bucket graph and then the placeholder graph, which needs an already captured
        // real graph and two consecutive placeholder steps (warm, then capture at warm epoch + 1;
        // the dispatch ledger allows exactly one eager walk). The cadence's runs of idle steps
        // give every rank that; eager prefill would leave some ranks only scattered placeholder
        // steps, each a new warm walk. Later cycles prefill eagerly and replay those graphs.
        if *cycles_run == 0 {
            *prefill_eager = scheduler.prefill_eager_mode();
        }
        scheduler.set_prefill_eager_mode(if *cycles_run > 0 { *prefill_eager } else { PrefillEager::Off });
        // Long context: admit requests within the engine's KV arena (static layout: no budget).
        scheduler.set_kv_budget(engine.kv_budget());
        *cycles_run += 1;
        // Draft skip: the first cycle of the run (the warm-up) keeps every draft step and the
        // plain decode round, so each draft bucket graph warms and captures exactly as without
        // the switch; later cycles only replay fewer of them.
        let draft_skip_active = draft_skip::enabled() && *cycles_run > 1;
        dspark.draft_skip = draft_skip_active;
        // Eager prefill: a cycle starts with the whole group idle (the last one drained every slot),
        // so the first prefill does not wait for the cadence carried over from the last cycle.
        let mut group_decode_idle = scheduler.prefill_eager();
        // Eager prefill: some ranks meet no placeholder decode step in the warm-up at all (seen
        // with the deterministic backend: rank 6); under the cadence their first one
        // came in the run of idle steps that opens the next cycle, but eager prefill removes that
        // run, and scattered placeholder steps each start a new warm walk and never capture. So
        // when later cycles prefill eagerly, the warm-up ends with two group placeholder steps,
        // after every verify bucket graph it captures: the placeholder graph warms (if it has not
        // yet) and captures there, inside the warm-up, as the dispatch ledger expects.
        let mut placeholder_tail =
            if *cycles_run == 1 && *prefill_eager != PrefillEager::Off && scheduler.packed() && *graph_placeholder { 2 } else { 0 };
        // Decode host gap: when the previous verify step's draft launch returned (host segment timing).
        let mut draft_launched: Option<Instant> = None;
        loop {
            let vote_start = Instant::now();
            // Only a verify step that directly follows a verify step has a loop tail.
            let previous_draft_launched = draft_launched.take();
            let unfinished = group_count(votes, Vote::Unfinished, scheduler.has_unfinished())? != 0;
            let tail_step = !unfinished && placeholder_tail > 0;
            if !unfinished && !tail_step {
                break;
            }
            if tail_step {
                placeholder_tail -= 1;
            }
            let loop_top = Instant::now();
            let used = scheduler.allocated_kv_blocks();
            peak_allocated_kv_blocks = peak_allocated_kv_blocks.max(used);
            let below_watermark = used * 10 <= FROZEN_REFERENCE_MIN_BLOCKS * 9;
            let phase = if tail_step {
                Phase::Decode
            } else {
                next_phase(scheduler, votes, below_watermark, group_decode_idle)?
            };
            let phase_decided = Instant::now();
            let dispatch = scheduler.plan(phase, below_watermark);
            let planned = Instant::now();
            // Decode host gap: the decode vote while the draft graph is still running.
            let early_decode_vote = match &dispatch.work {
                Work::Decode { rows, .. } if r12_decode_vote_early() => {
                    Some(decode_round(votes, rows, width, *compact_decode_vote, draft_skip_active.then_some(&draft_needs[..]))?)
                }
                _ => None,
            };
            let voted_early = Instant::now();
            if let Some(owners) = pending_draft.take() {
                let wait = Instant::now();
                let drafted = engine.finish_draft()?;
                for (owner, draft) in owners.into_iter().zip(drafted) {
                    drafts_by_request[owner] = Some(draft);
                }
                dspark.draft_ns += first_output_since_begin_ns(wait, Instant::now())?;
            }
            let phase_start = Instant::now();
            let mut verify_counts: Option<Vec<usize>> = None;
            let mut verify_info = Value::Null;
            match &dispatch.work {
                Work::Prefill(rows) => {
                    // Idle prefill: back to the normal cadence once a prefill ran.
                    group_decode_idle = false;
                    let executable = if packed_prefill {
                        !rows.is_empty()
                    } else {
                        rows.len() == width
                            && rows
                                .iter()
                                .all(|r| r.finishes_prompt && r.tokens == (0..prompt_lens[r.request]))
                    };
                    let ready = group_count(votes, Vote::PrefillExecutable, executable)?;
                    // A rank without prompt work joins with a placeholder prefill.
                    let placeholder_prefill = r11_continuous() && packed_prefill && rows.is_empty();
                    if ready != RANKS && !(r11_continuous() && packed_prefill && ready != 0) {
                        return Err(
                            "Closed-loop eager prefill requires a valid proposal on every EP rank"
                                .into(),
                        );
                    }
                    if placeholder_prefill {
                        let mut producer_dispatch = false;
                        if r11_yoco_keep()? != 0 {
                            let agreeing = group_count(votes, Vote::PrefillProducerOnly, true)?;
                            producer_dispatch = agreeing == RANKS && !r11_force_full_election();
                            set_r11_yoco_election(Some(producer_dispatch));
                        }
                        // Expert re-placement: this rank has no prompt rows to count but joins the round.
                        model.weights.expert_replace_arm(producer_dispatch, false);
                        if prefill_placeholder.is_none() {
                            *prefill_placeholder = Some(NativeDecodeBatch::new(&model.geo, &model.topo, 1, 32)?);
                        }
                        const DUMMY_PROMPT: [usize; 16] = [0; 16];
                        let dummy = [PackedPrefillRequest {
                            request: R11_PLACEHOLDER_REQUEST,
                            slot: 0,
                            prompt: &DUMMY_PROMPT,
                            tokens: 0..8,
                        }];
                        let call_start = Instant::now();
                        let result = prefill_placeholder.as_mut().unwrap().prefill_packed_sampled(
                            model, &dummy, &mut PackedPrefillProgress::default(), sampler, &[],
                        );
                        set_r11_yoco_election(None);
                        let (tokens, finished, mut work) = result?;
                        if let Some(receipt) = expert_replace_round(model, votes)? {
                            work["expert_replace"] = receipt;
                        }
                        if !tokens.is_empty() {
                            return Err("Placeholder prefill produced a token".into());
                        }
                        dispatches.push(json!({
                            "phase": "placeholder_prefill", "requests": 0, "actual_rows": 8,
                            "forward_ns": first_output_since_begin_ns(call_start, finished)?,
                            "work": work,
                        }));
                    } else if packed_prefill {
                        if let Some(h) = *oss_split_at {
                            *oss_split_seen += usize::from(rows.iter().any(|row| row.tokens.end == h && !row.finishes_prompt));
                        }
                        if let Some((pairs, h, mode)) = &oss_roles {
                            for &(a, b) in pairs {
                                let Some(row) = rows.iter().find(|row| row.request == b).filter(|_| !oss_installs.contains_key(&b)) else {
                                    continue;
                                };
                                if row.tokens.start != *h {
                                    return Err("Replay request B must start its prefill at the cut".into());
                                }
                                let install_start = Instant::now();
                                let mut receipt = if *oss_replay == OssReplay::Pool {
                                    let Some(a_slot) = pool_captured.remove(&a) else {
                                        return Err("Replay request B was scheduled before A's capture".into());
                                    };
                                    let (pages, state) = pool_cut(a, *h);
                                    engine.install_prefix(row.slot, b, &requests[b].ids[..prompt_lens[b]], &pages, state,
                                                          &mut packed_progress)?;
                                    json!({"mode": "pool", "split_at": *h, "a_index": a, "a_slot": a_slot, "b_index": b,
                                           "b_slot": row.slot, "pages_copied": pages.len(), "state_slot": state,
                                           "ring_layers": (0..crate::decode40::decode_scheduler::YOCO_BOUNDARY_LAYER)
                                               .collect::<Vec<_>>(),
                                           "cleared_ring_bytes": 0, "compressor_bytes": 0, "verified_spans": 0})
                                } else {
                                    // A snapshot serves one install and is released after it.
                                    let snapshot = oss_snapshots.remove(&a).ok_or("Replay request B was scheduled before A's snapshot")?;
                                    engine.oss_install_snapshot(
                                        &snapshot, row.slot, b, &requests[b].ids[..prompt_lens[b]], *mode, &mut packed_progress,
                                    )?
                                };
                                receipt["install_ns"] = json!(first_output_since_begin_ns(install_start, Instant::now())?);
                                oss_installs.insert(b, receipt);
                            }
                        }
                        let packed: Vec<_> = rows
                            .iter()
                            .map(|row| PackedPrefillRequest {
                                request: row.request,
                                slot: row.slot,
                                // An odd-length interim request prefills len - 1 rows.
                                prompt: &requests[row.request].ids[..prompt_lens[row.request]
                                    - odd_length_interim(prompt_lens[row.request])],
                                tokens: row.tokens.clone(),
                            })
                            .collect();
                        let mut producer_dispatch = false;
                        if r11_yoco_keep()? != 0 {
                            // A producer-only dispatch runs 20 of the 40 EP8 MoE
                            // collectives, so all ranks must agree on the dispatch kind.
                            // Continuous batching elects it: producer-only only if every rank is.
                            let agreeing = group_count(votes, Vote::PrefillProducerOnly, yoco_producer_only(&packed)?)?;
                            if r11_continuous() {
                                producer_dispatch = agreeing == RANKS && !r11_force_full_election();
                                set_r11_yoco_election(Some(producer_dispatch));
                            } else if agreeing != 0 && agreeing != RANKS {
                                return Err("Closed-loop YOCO prefill kinds differ across EP ranks".into());
                            }
                        }
                        // Expert re-placement: a producer dispatch is counted while a re-placement round is due.
                        model.weights.expert_replace_arm(producer_dispatch, true);
                        let finished_rows: Vec<_> =
                            rows.iter().filter(|row| row.finishes_prompt).collect();
                        let call_start = Instant::now();
                        let mut fingerprints = Vec::new();
                        let (prefill_ns, mut work, output_bytes) = if timing_only {
                            let (tokens, finished, work, output_bytes, launch_start) = if *prefill_full_logits {
                                let launch_start = ledger.as_ref().map(|_| Instant::now());
                                let (tokens, finished, work, captured) = engine.prefill_packed_full_logits(
                                    model,
                                    &packed,
                                    &mut packed_progress,
                                )?;
                                fingerprints = captured;
                                let output_bytes = work["full_logits_readback"]["bytes"]
                                    .as_u64()
                                    .and_then(|bytes| usize::try_from(bytes).ok())
                                    .ok_or("Missing packed FP32 logits readback receipt")?;
                                prompt_logits_d2h_bytes += output_bytes;
                                (tokens, finished, work, output_bytes, launch_start)
                            } else {
                                let sampling = finished_rows
                                    .iter()
                                    .map(|row| {
                                        Ok(SamplingRow {
                                            seed: plan.requests[row.request]
                                                .sample_seed
                                                .ok_or("Missing native sampler seed")?,
                                            // The prefilled length (an odd-length
                                            // interim request's sample is discarded).
                                            context_len: prompt_lens[row.request]
                                                - odd_length_interim(prompt_lens[row.request]),
                                        })
                                    })
                                    .collect::<Result<Vec<_>, String>>()?;
                                let launch_start = ledger.as_ref().map(|_| Instant::now());
                                let (tokens, finished, work) = engine.prefill_packed_sampled(
                                    model,
                                    &packed,
                                    &mut packed_progress,
                                    sampler,
                                    &sampling,
                                )?;
                                prompt_sampler_calls += usize::from(!finished_rows.is_empty());
                                (tokens, finished, work, finished_rows.len() * size_of::<i32>(), launch_start)
                            };
                            if tokens.len() != finished_rows.len() {
                                return Err(
                                    "Packed prefill did not sample every scheduled request".into(),
                                );
                            }
                            let elapsed = first_output_since_begin_ns(call_start, finished)?;
                            for (row, token) in finished_rows.iter().zip(tokens) {
                                // An odd-length interim request's first token comes
                                // from its first verify step; its prefill sample is discarded.
                                if odd_length_interim(prompt_lens[row.request]) == 0 {
                                    requests[row.request].push_token(token, started)?;
                                }
                            }
                            prompt_sampled_rows += finished_rows.len();
                            if let (Some(ledger), Some(launch_start)) = (&mut ledger, launch_start) {
                                ledger.prefill(launch_start, finished, rows);
                            }
                            (elapsed, work, output_bytes)
                        } else {
                            let (logits, finished, work) =
                                engine.prefill_packed(model, &packed, &mut packed_progress)?;
                            if logits.len() != finished_rows.len() * row_bytes {
                                return Err(
                                    "Packed prefill did not produce every final logits row".into(),
                                );
                            }
                            let elapsed = first_output_since_begin_ns(call_start, finished)?;
                            for (row, logits) in
                                finished_rows.iter().zip(logits.chunks_exact(row_bytes))
                            {
                                requests[row.request].push(logits, started)?;
                            }
                            (elapsed, work, logits.len())
                        };
                        set_r11_yoco_election(None);
                        if let Some(receipt) = expert_replace_round(model, votes)? {
                            work["expert_replace"] = receipt;
                        }
                        if let Some((pairs, h, _)) = &oss_roles {
                            for &(a, b) in pairs {
                                let cut = rows.iter().find(|row| row.request == a && row.tokens.end == *h && !row.finishes_prompt);
                                if let Some(row) = cut.filter(|_| !oss_snapshots.contains_key(&a) && !pool_captured.contains_key(&a)
                                    && !oss_installs.contains_key(&b))
                                {
                                    if *oss_replay == OssReplay::Pool {
                                        let (pages, state) = pool_cut(a, *h);
                                        engine.capture_prefix(row.slot, *h, &pages, state, &packed_progress)?;
                                        pool_captured.insert(a, row.slot);
                                    } else {
                                        oss_snapshots.insert(a, engine.oss_take_snapshot(row.slot, a, &requests[a].ids[..*h])?);
                                    }
                                }
                            }
                        }
                        // Diagnostics (`DS41F_DIAG_PREFIX_CAPTURE_ALL`): right after the dispatch
                        // whose chunk ended at a request's snapshot point, as the serving layer
                        // captures it.
                        if let Some(state) = capture_all.as_mut() {
                            for row in rows.iter().filter(|row| !row.finishes_prompt
                                && capture_points[row.request] == Some(row.tokens.end))
                            {
                                state.cuts += 1;
                                let Some((pages, slot)) = state.take(row.tokens.end / crate::layer0::KV_ALLOCATION_PAGE) else {
                                    state.skipped += 1;
                                    continue;
                                };
                                let enqueue = Instant::now();
                                engine.capture_prefix(row.slot, row.tokens.end, &pages, slot, &packed_progress)?;
                                state.enqueue_ns.push(enqueue.elapsed().as_nanos() as u64);
                            }
                        }
                        if post_publication_reset {
                            let mut resets = Vec::with_capacity(finished_rows.len());
                            if fingerprints.len() != finished_rows.len() {
                                return Err("Packed prefill omitted a completed prompt fingerprint".into());
                            }
                            for (row, capture) in finished_rows.iter().zip(fingerprints) {
                                let started_reset_ns = first_output_since_begin_ns(started, Instant::now())?;
                                // The packed capture stores only the final row of this request.
                                let mut fingerprint =
                                    crate::decode40::row_fingerprint(&capture, 0, model.topo.layers)?;
                                fingerprint["position"] = json!(row.tokens.end - 1);
                                let fingerprint_finished_ns =
                                    first_output_since_begin_ns(started, Instant::now())?;
                                let stage = crate::decode40::verify_cache_layers(&mut model.weights, &model.geo, &model.topo)?;
                                if !crate::decode40::complete_stage_verification(&stage, model.topo.layers) {
                                    return Err("Post-publication expert cache recheck failed".into());
                                }
                                let seed = engine.install_published_packed_seed(row.slot, prompt_lens[row.request])?;
                                resets.push(json!({
                                    "request": row.request,
                                    "published_ns": requests[row.request].token_ready_ns.first().copied(),
                                    "reset_started_ns": started_reset_ns,
                                    "fingerprint_finished_ns": fingerprint_finished_ns,
                                    "prompt_fingerprint": fingerprint,
                                    "reset_finished_ns": first_output_since_begin_ns(started, Instant::now())?,
                                    "stage_verification": stage,
                                    "seed": seed,
                                }));
                            }
                            work["post_publication_reset"] = json!(resets);
                        }
                        for row in rows {
                            requests[row.request].prefill_ns += prefill_ns;
                        }
                        dispatches.push(json!({
                        "phase": "prefill", "scheduled_requests": rows.len(),
                        "actual_launches": [{
                            "requests": rows.len(), "tokens": rows.iter().map(|r| r.tokens.len()).sum::<usize>(),
                            "request_order": rows.iter().map(|r| r.request).collect::<Vec<_>>(),
                            "slot_order": rows.iter().map(|r| r.slot).collect::<Vec<_>>(),
                            "token_ranges": rows.iter().map(|r| [r.tokens.start, r.tokens.end]).collect::<Vec<_>>(),
                            "finished_request_order": finished_rows.iter().map(|r| r.request).collect::<Vec<_>>(),
                            "first_output_ns": finished_rows.iter().map(|r| requests[r.request].token_ready_ns.first().copied()).collect::<Vec<_>>(),
                            "forward_ns": prefill_ns, "output_d2h_bytes": output_bytes,
                            "work": work,
                        }],
                        "elapsed_ns": first_output_since_begin_ns(phase_start, Instant::now())?,
                    }));
                    } else {
                        let mut launches = Vec::with_capacity(rows.len());
                        for row in rows {
                            let request = &mut requests[row.request];
                            let call_start = Instant::now();
                            let output_bytes;
                            if timing_only {
                                let seed = plan.requests[row.request]
                                    .sample_seed
                                    .ok_or("Missing native sampler seed")?;
                                let (token, prefill_finished) = engine
                                    .prefill_and_install_sampled(
                                        row.slot,
                                        model,
                                        &request.ids,
                                        BATCH_OUTPUT_TOKENS,
                                        direct_index_k,
                                        sampler,
                                        seed,
                                    )?;
                                request.prefill_ns =
                                    first_output_since_begin_ns(call_start, prefill_finished)?;
                                request.push_token(token, started)?;
                                prompt_sampler_calls += 1;
                                prompt_sampled_rows += 1;
                                output_bytes = size_of::<i32>();
                            } else {
                                let (logits, prefill_finished) = engine.prefill_and_install(
                                    row.slot,
                                    model,
                                    &request.ids,
                                    BATCH_OUTPUT_TOKENS,
                                    direct_index_k,
                                )?;
                                request.prefill_ns =
                                    first_output_since_begin_ns(call_start, prefill_finished)?;
                                request.push(&logits, started)?;
                                output_bytes = logits.len();
                            }
                            launches.push(json!({
                        "requests": 1, "request": row.request, "slot": row.slot,
                        "tokens": row.tokens.len(), "first_output_ns": request.token_ready_ns.first().copied(),
                        "forward_ns": request.prefill_ns, "output_d2h_bytes": output_bytes,
                    }));
                        }
                        dispatches.push(json!({
                    "phase": "prefill", "scheduled_requests": rows.len(), "actual_launches": launches,
                    "elapsed_ns": first_output_since_begin_ns(phase_start, Instant::now())?,
                }));
                    }
                }
                Work::Decode { rows, graph_bucket } => {
                    // Draft skip: `draft_step` is the group's decision for the draft step after this
                    // decode step (always true without the switch).
                    let (placeholder_step, idle, draft_step) = match early_decode_vote {
                        Some(vote) => vote,
                        None => decode_round(votes, rows, width, *compact_decode_vote, draft_skip_active.then_some(&draft_needs[..]))?,
                    };
                    let decode_voted = Instant::now();
                    group_decode_idle = idle;
                    scheduler.set_group_decode_idle(idle);
                    if placeholder_step {
                        let call_start = Instant::now();
                        if placeholder.is_none() {
                            let mut idle = NativeDecodeBatch::new(
                                &model.geo,
                                &model.topo,
                                1,
                                crate::decode40::decode_scheduler::r11_max_model_len().unwrap_or(plan.prompt_tokens + *output_tokens),
                            )?;
                            if *graph_placeholder {
                                // A rank whose real steps all ran eagerly (a dual-geometry engine
                                // decoding only long rows) has no captured real graph for the
                                // placeholder to keep clear of: its placeholder runs eagerly, as in serve.
                                match idle.enable_placeholder_graph(plan.rank as i32, engine) {
                                    Ok(()) => {}
                                    Err(error)
                                        if crate::decode40::serve_rank::REAL_GRAPH_NOT_CAPTURED.contains(&error.as_str()) => {}
                                    Err(error) => return Err(error),
                                }
                            }
                            *placeholder = Some(idle);
                        }
                        let idle = placeholder.as_mut().unwrap();
                        let launch_start = if ledger.is_some() { Instant::now() } else { call_start };
                        idle.step_placeholder(
                            &model.geo,
                            &model.topo,
                            &mut model.weights,
                            sampler,
                        )?;
                        let returned = Instant::now();
                        let forward_ns = first_output_since_begin_ns(call_start, returned)?;
                        if let Some(ledger) = &mut ledger {
                            ledger.decode(
                                launch_start,
                                returned,
                                1,
                                rows,
                                &requests,
                                idle.take_dispatch_graph_witness(),
                            )?;
                        }
                        // The draft MoE is three EP collectives per decode
                        // step; a rank without rows runs an all-padding draft in lockstep.
                        let draft_ns = if model_drafts && !draft_step {
                            // Draft skip: no rank wants a draft after this step; none runs one.
                            dspark.skipped_draft_steps += 1;
                            Value::Null
                        } else if model_drafts {
                            let draft_start = Instant::now();
                            if crate::decode40::batch_decode::defer_draft_read() {
                                engine.launch_draft(&model.geo, &model.topo, &mut model.weights, sampler, &[])?;
                                pending_draft = Some(Vec::new());
                            } else {
                                engine.step_draft(&model.geo, &model.topo, &mut model.weights, sampler, &[])?;
                            }
                            let elapsed = first_output_since_begin_ns(draft_start, Instant::now())?;
                            dspark.draft_steps += 1;
                            dspark.padding_draft_steps += 1;
                            dspark.draft_ns += elapsed;
                            json!(elapsed)
                        } else {
                            Value::Null
                        };
                        let mut info = json!({
                            "phase": "placeholder_decode", "requests": 0, "actual_rows": 1,
                            "output_d2h_bytes": 0, "forward_ns": forward_ns, "draft_ns": draft_ns,
                        });
                        if !draft_step {
                            info["draft_skipped"] = json!(true);
                        }
                        dispatches.push(info);
                        placeholder_calls += 1;
                        let finished = scheduler.commit(dispatch)?;
                        if !finished.is_empty() {
                            return Err("Decode placeholder advanced a client request".into());
                        }
                        continue;
                    }
                    let mut scheduled = Vec::with_capacity(rows.len());
                    for row in rows {
                        let request = &requests[row.request];
                        if request.ids.len() != row.position + 1 {
                            return Err(
                                "Closed-loop scheduler and live decode position disagree".into()
                            );
                        }
                        scheduled.push(BatchDecodeRequest {
                            slot: row.slot,
                            ids: &request.ids,
                        });
                    }
                    let call_start = Instant::now();
                    let forward_ns;
                    if timing_only && r11_nextn() != 0 {
                        // DSpark verify with oracle drafts. Each request runs
                        // 1 + k rows (k = min(nextn, remaining - 1)): its last token, then its
                        // drafts. Row i's sampled token is the target for position + i + 1;
                        // the accepted prefix plus the bonus token is emitted.
                        let nextn = r11_nextn();
                        // Each request's drafts are appended to its own history for the
                        // call and truncated before the accepted tokens are pushed, instead of
                        // cloning the whole history per row (`DS41F_R11_VERIFY_IN_PLACE=1`).
                        let in_place = r11_verify_in_place();
                        let mut exts: Vec<Vec<usize>> = Vec::with_capacity(rows.len());
                        let mut drafts = Vec::with_capacity(rows.len());
                        let mut sources = Vec::with_capacity(rows.len());
                        // Draft skip: whether the row verifies real drafts (not placeholders).
                        let mut drafted_rows = Vec::with_capacity(rows.len());
                        for row in rows {
                            let request = &requests[row.request];
                            let produced = request.ids.len() - prompt_lens[row.request];
                            let output = plan.requests[row.request].output_tokens.unwrap_or(*output_tokens);
                            let remaining = output.checked_sub(produced).filter(|&r| r > 0)
                                .ok_or("Verify row for a finished request")?;
                            let k = nextn.min(remaining - 1);
                            let mut ext = if in_place {
                                std::mem::take(&mut requests[row.request].ids)
                            } else {
                                request.ids.clone()
                            };
                            let mut source = lookup_draft::Source::Model;
                            if model_drafts {
                                // The request's latest DSpark drafts or, with lookup drafts, its
                                // prompt-lookup drafts, whichever source scored better lately.
                                let chosen = if lookup_drafts {
                                    let choice = draft_choices[row.request].get_or_insert_with(Default::default);
                                    let (chosen, from) = choice.choose(&ext, drafts_by_request[row.request]);
                                    source = from;
                                    chosen
                                } else {
                                    drafts_by_request[row.request]
                                };
                                drafted_rows.push(chosen.is_some());
                                match &chosen {
                                    Some(draft) => ext.extend_from_slice(&draft[..k]),
                                    None => {
                                        ext.extend(std::iter::repeat_n(DSPARK_PLACEHOLDER_DRAFT, k));
                                        dspark.placeholder_drafts += k as u64;
                                    }
                                }
                            } else {
                                let oracle = oracles[row.request].as_ref()
                                    .ok_or("DSpark verify without model drafts requires oracle drafts")?;
                                let draft = oracle.get(produced..produced + k)
                                    .ok_or("Oracle draft history is too short")?;
                                ext.extend_from_slice(draft);
                                drafted_rows.push(true);
                            }
                            // `DS41F_R11_ORACLE_CORRUPT_PERMILLE=p` (verification only) replaces a
                            // draft with a wrong token with probability p/1000, chosen by a fixed
                            // hash of (request, position, draft index). Greedy verification must
                            // still emit exactly the reference tokens; rejected rows' cache writes
                            // are overwritten by later steps (the rollback path).
                            let corrupt = if model_drafts { 0 } else { r11_oracle_corrupt_permille() };
                            if corrupt != 0 {
                                let base = ext.len() - k;
                                for j in 0..k {
                                    let mut h = (row.request as u64) << 40 ^ (produced as u64) << 8 ^ j as u64;
                                    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                    h ^= h >> 29;
                                    if h % 1000 < corrupt {
                                        ext[base + j] = (ext[base + j] + 1) % model.geo.vocab;
                                    }
                                }
                            }
                            exts.push(ext);
                            drafts.push(k);
                            sources.push(source);
                        }
                        let mut verify_requests = Vec::with_capacity(verify_width);
                        let mut verify_seeds = Vec::with_capacity(verify_width);
                        for ((row, ext), &k) in rows.iter().zip(&exts).zip(&drafts) {
                            let seed = plan.requests[row.request].sample_seed.ok_or("Missing native sampler seed")?;
                            for i in 0..=k {
                                verify_requests.push(BatchDecodeRequest { slot: row.slot, ids: &ext[..row.position + 1 + i] });
                                verify_seeds.push(seed);
                            }
                        }
                        let launch_start = ledger.as_ref().map(|_| Instant::now());
                        let prep_end = Instant::now();
                        dspark.verify_prep_ns += prep_end.duration_since(call_start).as_nanos() as u64;
                        dspark.loop_to_verify_ns += call_start.duration_since(loop_top).as_nanos() as u64;
                        // Decode host gap: the same stretch by segment (see HOST_SEGMENTS).
                        let marks = [
                            previous_draft_launched.unwrap_or(vote_start), vote_start, loop_top, phase_decided, planned,
                            voted_early, phase_start, decode_voted, prep_end,
                        ];
                        for (total, pair) in dspark.host_ns.iter_mut().zip(marks.windows(2)) {
                            *total += pair[1].saturating_duration_since(pair[0]).as_nanos() as u64;
                        }
                        let tokens = engine.step_verify(
                            &model.geo, &model.topo, &mut model.weights, &verify_requests, sampler, &verify_seeds,
                        )?;
                        let returned = Instant::now();
                        forward_ns = first_output_since_begin_ns(call_start, returned)?;
                        sampler_calls += 1;
                        sampled_rows += tokens.len();
                        let mut counts = Vec::with_capacity(rows.len());
                        let (mut offset, mut accepted_total, mut drafted_total) = (0, 0, 0);
                        let mut lookup_rows = 0;
                        for ((((row, ext), &k), &source), &drafted) in rows.iter().zip(&exts).zip(&drafts).zip(&sources).zip(&drafted_rows) {
                            let targets = &tokens[offset..offset + k + 1];
                            let draft = &ext[row.position + 1..];
                            let accepted = (0..k).take_while(|&j| draft[j] == targets[j]).count();
                            if draft_skip_active {
                                draft_needs[row.request].verified(drafted, accepted);
                            }
                            counts.push(accepted + 1);
                            accepted_total += accepted;
                            drafted_total += k;
                            if source == lookup_draft::Source::Lookup {
                                lookup_rows += 1;
                                dspark.lookup_requests += 1;
                                dspark.lookup_drafted += k as u64;
                                dspark.lookup_accepted += accepted as u64;
                            }
                            // The emitted tokens score both sources for the next choice.
                            if let Some(choice) = draft_choices[row.request].as_mut() {
                                choice.observe(&targets[..accepted + 1]);
                            }
                            offset += k + 1;
                        }
                        let verify_row_count = verify_requests.len();
                        drop(verify_requests);
                        if in_place {
                            // Hand each history back without its drafts; the accepted tokens are
                            // pushed below exactly as on the cloning path.
                            for (row, mut ext) in rows.iter().zip(exts.drain(..)) {
                                ext.truncate(row.position + 1);
                                requests[row.request].ids = ext;
                            }
                        }
                        if let (Some(ledger), Some(launch_start)) = (&mut ledger, launch_start) {
                            // The bucket the step replayed (192 without buckets).
                            let replayed = engine.verify_graph_rows().unwrap_or(verify_width);
                            ledger.decode(launch_start, returned, replayed, rows, &requests,
                                engine.take_dispatch_graph_witness())?;
                        }
                        offset = 0;
                        for ((row, &k), &count) in rows.iter().zip(&drafts).zip(&counts) {
                            for &token in &tokens[offset..offset + count] {
                                requests[row.request].push_token(token, started)?;
                            }
                            offset += k + 1;
                            engine.commit_verify(row.slot, row.position + count)?;
                        }
                        let emitted: usize = counts.iter().sum();
                        // The next verify's drafts, for every request that
                        // still has tokens to produce (DeepInfer `run_drafts` after the
                        // verification of this step: acc = P + accepted, golden = bonus).
                        let draft_ns = if model_drafts {
                            let mut draft_requests = Vec::with_capacity(rows.len());
                            let mut owners = Vec::with_capacity(rows.len());
                            for (row, &count) in rows.iter().zip(&counts) {
                                let request = &requests[row.request];
                                let output = plan.requests[row.request].output_tokens.unwrap_or(*output_tokens);
                                if request.ids.len() - prompt_lens[row.request] >= output {
                                    drafts_by_request[row.request] = None;
                                    draft_choices[row.request] = None;
                                    continue;
                                }
                                draft_requests.push(DraftRequest {
                                    slot: row.slot,
                                    position: row.position,
                                    accepted: count - 1,
                                    golden: *request.ids.last().ok_or("Verified request has no token")?,
                                    seed: plan.requests[row.request].sample_seed.ok_or("Missing native sampler seed")?,
                                    // The probe decodes greedily and verifies by equality.
                                    params: RowParams::GREEDY,
                                });
                                owners.push(row.request);
                            }
                            let draft_start = Instant::now();
                            dspark.host_ns[8] += draft_start.saturating_duration_since(returned).as_nanos() as u64;
                            if !draft_step {
                                // Draft skip: no rank wants this step's drafts, so no rank runs
                                // the draft step; these requests verify placeholders next.
                                for owner in owners {
                                    drafts_by_request[owner] = None;
                                }
                                dspark.skipped_draft_steps += 1;
                            } else if crate::decode40::batch_decode::defer_draft_read() {
                                engine.launch_draft(&model.geo, &model.topo, &mut model.weights, sampler, &draft_requests)?;
                                pending_draft = Some(owners);
                            } else {
                                let drafted = engine.step_draft(&model.geo, &model.topo, &mut model.weights, sampler, &draft_requests)?;
                                for (owner, draft) in owners.into_iter().zip(drafted) {
                                    drafts_by_request[owner] = Some(draft);
                                }
                            }
                            if draft_skip_active {
                                for row in rows {
                                    draft_needs[row.request].stepped(draft_step);
                                }
                            }
                            draft_launched = Some(Instant::now());
                            let elapsed = first_output_since_begin_ns(draft_start, Instant::now())?;
                            dspark.verify_steps += 1;
                            dspark.verify_rows += verify_row_count as u64;
                            dspark.verify_requests += rows.len() as u64;
                            dspark.drafted += drafted_total as u64;
                            dspark.accepted += accepted_total as u64;
                            dspark.emitted += emitted as u64;
                            dspark.verify_ns += forward_ns;
                            if draft_step {
                                dspark.draft_steps += 1;
                                dspark.padding_draft_steps += u64::from(draft_requests.is_empty());
                                dspark.draft_requests += draft_requests.len() as u64;
                                dspark.draft_ns += elapsed;
                                json!({"draft_ns": elapsed, "draft_requests": draft_requests.len()})
                            } else {
                                json!({"draft_ns": 0, "draft_requests": 0, "skipped": true})
                            }
                        } else {
                            Value::Null
                        };
                        verify_info = json!({
                            "verify_rows": verify_row_count, "drafted": drafted_total,
                            "accepted": accepted_total, "emitted": emitted,
                            "verify_ns": forward_ns, "draft": draft_ns, "lookup_requests": lookup_rows,
                        });
                        verify_counts = Some(counts);
                    } else if timing_only {
                        let seeds = rows
                            .iter()
                            .map(|r| {
                                plan.requests[r.request]
                                    .sample_seed
                                    .ok_or("Missing native sampler seed")
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let launch_start = ledger.as_ref().map(|_| Instant::now());
                        g1024_sample_observer::select(rows, &requests, &seeds);
                        g1024_persistent_cache_observer::select(rows, &seeds, |index, position| {
                            let ids = &requests[index].ids;
                            let prefix: Vec<_> = ids[prompt_lens[index]..].iter()
                                .flat_map(|&id| (id as u32).to_le_bytes()).collect();
                            (ids[position], plan.requests[index].prompt_sha256.clone(), crate::tapio::sha256_hex(&prefix))
                        });
                        let tokens = engine.step_sampled(
                            &model.geo,
                            &model.topo,
                            &mut model.weights,
                            &scheduled,
                            sampler,
                            &seeds,
                        )?;
                        if tokens.len() != rows.len() {
                            return Err("Native sampler IDs do not cover the scheduled rows".into());
                        }
                        let returned = Instant::now();
                        forward_ns = first_output_since_begin_ns(call_start, returned)?;
                        sampler_calls += 1;
                        sampled_rows += tokens.len();
                        for (row, token) in rows.iter().zip(tokens) {
                            requests[row.request].push_token(token, started)?;
                        }
                        if let (Some(ledger), Some(launch_start)) = (&mut ledger, launch_start) {
                            // Continuous batching: a partial width replays the full-width graph.
                            let replayed = if r11_continuous() { width } else { *graph_bucket };
                            ledger.decode(
                                launch_start,
                                returned,
                                replayed,
                                rows,
                                &requests,
                                engine.take_dispatch_graph_witness(),
                            )?;
                        }
                    } else {
                        let logits =
                            engine.step(&model.geo, &model.topo, &mut model.weights, &scheduled)?;
                        if logits.len() != rows.len() * row_bytes {
                            return Err(
                                "Closed-loop decode logits do not cover the scheduled rows".into(),
                            );
                        }
                        forward_ns = first_output_since_begin_ns(call_start, Instant::now())?;
                        for (row, logits) in rows.iter().zip(logits.chunks_exact(row_bytes)) {
                            requests[row.request].push(logits, started)?;
                        }
                    }
                    let host_bytes = rows.len()
                        * if post_publication_reset {
                            ds41f_shim::top2::SCALAR_BYTES
                        } else if timing_only {
                            size_of::<i32>()
                        } else {
                            row_bytes
                        };
                    max_decode_batch = max_decode_batch.max(rows.len());
                    let prediction = rows[0].position - prompt_lens[rows[0].request] + 1;
                    decode_dispatches.push(json!({
                    "wave": rows[0].request / width, "prediction": prediction, "requests": rows.len(),
                    "logits_rows": rows.len(), "forward_ns": forward_ns, "output_d2h_bytes": host_bytes,
                }));
                    dispatches.push(json!({
                        "phase": "decode", "requests": rows.len(), "logits_rows": rows.len(),
                        "output_d2h_bytes": host_bytes, "verify": verify_info,
                        "graph_bucket": graph_bucket, "forward_ns": forward_ns,
                        "request_order": rows.iter().map(|r| r.request).collect::<Vec<_>>(),
                        "slot_order": rows.iter().map(|r| r.slot).collect::<Vec<_>>(),
                    }));
                }
            }
            let finished = scheduler.commit_with_counts(dispatch, verify_counts.as_deref())?;
            let completed_this_dispatch = !finished.is_empty();
            for request in finished {
                slots[request.request] = Some(request.slot);
                // The request is done; its KV chunks go back to the arena.
                engine.release_slot(request.slot);
                completed += 1;
                // Replenish at the completion boundary, before any result hashing
                // or file output, with the next entry in reference issue order.
                if issued < requests.len() {
                    let output = plan.requests[issued].output_tokens.unwrap_or(*output_tokens);
                    let replayed = oss_roles.as_ref().and_then(|(pairs, h, _)| {
                        pairs.iter().find(|&&(_, b)| b == issued).map(|&(a, _)| (a, *h))
                    });
                    match replayed {
                        Some((a, h)) => {
                            if !oss_snapshots.contains_key(&a) && !pool_captured.contains_key(&a) {
                                return Err("Replay request B was issued before A's snapshot".into());
                            }
                            requests[issued].submitted_ns = first_output_since_begin_ns(started, Instant::now())?;
                            if *oss_replay == OssReplay::Pool {
                                scheduler.submit_cached(issued, prompt_lens[issued], output, h, None)?;
                            } else {
                                scheduler.submit_resumed(issued, prompt_lens[issued], output, h)?;
                            }
                        }
                        None => submit(scheduler, engine, &mut requests, issued, prompt_lens[issued], output,
                                       plan.requests[issued].image.as_ref(), started)?,
                    }
                    if let Some(ledger) = &mut ledger {
                        ledger.refill(issued, request.request);
                    }
                    replacements.push(json!({
                        "finished": request.request, "released_slot": request.slot,
                        "submitted": issued, "submitted_ns": requests[issued].submitted_ns,
                    }));
                    issued += 1;
                }
                duration_ns = duration_ns
                    .max(*requests[request.request].token_ready_ns.last().ok_or("Finished request has no token")?);
            }
            // A one-token request can complete at a prefill dispatch before any decode
            // step has observed the engine session; its stability is checked from then on.
            let observed = model.weights.ep_session_json()
                .is_some_and(|value| value["observations"].as_u64().is_some_and(|n| n > 0));
            if completed_this_dispatch && observed {
                let current = resident_session(
                    &model
                        .weights
                        .ep_session_json()
                        .ok_or("Closed-loop batch did not run EP")?,
                    plan.rank,
                )?;
                if session.as_ref().is_some_and(|before| *before != current) {
                    return Err("Closed-loop EP transport pointers changed".into());
                }
                *session = Some(current);
            }
        }
        if pending_draft.take().is_some() {
            // The last step's drafts serve no request; the launched replay still completes.
            engine.finish_draft()?;
        }
        let engine_duration_ns = first_output_since_begin_ns(started, Instant::now())?;
        // A variable-length plan (requests with their own prompt length) need not fill
        // the full decode width at any step (many requests may finish at their prefill).
        let frozen = plan.requests.iter().all(|request| request.prompt_tokens.is_none());
        if issued != requests.len() || completed != requests.len() || (frozen && max_decode_batch != width) {
            return Err(format!("Closed-loop scheduler did not complete the full request plan \
                (issued {issued}, completed {completed}, requests {}, max decode batch {max_decode_batch}, width {width})",
                requests.len()));
        }
        if let Some((pairs, h, _)) = &oss_roles {
            if !oss_snapshots.is_empty() {
                return Err("A replay cycle left a snapshot without its B install".into());
            }
            let generated = |index: usize| &requests[index].ids[prompt_lens[index]..];
            let mut receipts = Vec::with_capacity(pairs.len());
            for &(a, b) in pairs {
                let install = oss_installs.remove(&b).ok_or("The replay cycle never scheduled a request B")?;
                let (from_a, from_b) = (generated(a), generated(b));
                let agreeing = from_a.iter().zip(from_b).filter(|(x, y)| x == y).count();
                let first_difference = from_a.iter().zip(from_b).position(|(x, y)| x != y)
                    .or((from_a.len() != from_b.len()).then_some(from_a.len().min(from_b.len())));
                receipts.push(json!({
                    "a_index": a, "b_index": b, "b_prompt_from": a, "install": install,
                    "generated_tokens": from_a.len(), "agreeing_tokens": agreeing,
                    "b_first_difference": first_difference, "b_matches_a": first_difference.is_none(),
                }));
            }
            // the cache-hit check's judge (dsv41f-serve tools/cache-hit-check) reads split_at, mode, pages_copied,
            // ring_rows_copied, a_index and b_index at the top level: the first pair's.
            let mut report = receipts[0].clone();
            report["split_at"] = json!(h);
            report["mode"] = json!(oss_replay.label());
            report["pages_copied"] = report["install"]["pages_copied"].clone();
            report["ring_rows_copied"] = report["install"]["ring_rows_copied"].clone();
            report["pairs_total"] = json!(receipts.len());
            report["pairs_matching"] = json!(receipts.iter().filter(|r| r["b_matches_a"] == true).count());
            report["pairs"] = json!(receipts);
            *oss_replay_report = Some(report);
        }
        *capture_all_report = capture_all.as_ref().map(CaptureAllCycle::report);
        let copy_staging = copies_before.map(|before| {
            let after = crate::copystage::stats();
            json!({
                "scope": "closed_loop_cycle",
                "pageable_h2d": after.sync_h2d_calls - before.sync_h2d_calls,
                "pinned_h2d": after.async_h2d_calls - before.async_h2d_calls,
                "pageable_d2h": after.sync_d2h_calls - before.sync_d2h_calls,
                "pinned_d2h": after.async_d2h_calls - before.async_d2h_calls,
                "staging_waits": after.staging_waits - before.staging_waits,
            })
        });
        Ok(CycleOutcome {
            requests,
            slots,
            dispatches,
            decode_dispatches,
            replacements,
            duration_ns,
            engine_duration_ns,
            peak_allocated_kv_blocks,
            completed,
            max_decode_batch,
            placeholder_calls,
            sampler_calls,
            prompt_sampler_calls,
            prompt_sampled_rows,
            prompt_logits_d2h_bytes,
            sampled_rows,
            copy_staging,
            dispatch_ledger: ledger,
            dspark: model_drafts.then(|| dspark.report()),
        })
    }

    fn ledger_session_identity(&self) -> Result<String, String> {
        let identity = self.session.as_ref().ok_or("Dispatch ledger has no observed EP session")?;
        let bytes = serde_json::to_vec(identity).map_err(|error| error.to_string())?;
        Ok(crate::tapio::sha256_hex(&bytes))
    }

    fn report(
        &self,
        outcome: CycleOutcome,
        plan: &Plan,
        plan_sha256: &str,
        out: &Path,
        load_ns: u64,
        cycle: Option<usize>,
    ) -> Result<Value, String> {
        let Self {
            width,
            output_tokens,
            timing_only,
            direct_index_k,
            packed_prefill,
            prefill_full_logits,
            graph_decode,
            graph_placeholder,
            ..
        } = self;
        let (width, timing_only, direct_index_k, packed_prefill) =
            (*width, *timing_only, *direct_index_k, *packed_prefill);
        let CycleOutcome {
            requests,
            slots,
            dispatches,
            decode_dispatches,
            replacements,
            duration_ns,
            engine_duration_ns,
            peak_allocated_kv_blocks,
            completed,
            max_decode_batch,
            placeholder_calls,
            sampler_calls,
            prompt_sampler_calls,
            prompt_sampled_rows,
            prompt_logits_d2h_bytes,
            sampled_rows,
            copy_staging,
            dispatch_ledger,
            dspark,
        } = outcome;
        let ledger = dispatch_ledger.map(|ledger| {
            let mut report = ledger.report(cycle, plan, &requests, engine_duration_ns)?;
            report["ep_session_identity"] = json!(self.ledger_session_identity()?);
            Ok::<_, String>(report)
        }).transpose()?;
        let finished = requests
            .into_iter()
            .zip(slots)
            .map(|(request, slot)| {
                let slot = slot.ok_or("Closed-loop completed request has no slot")?;
                if timing_only {
                    let output = plan.requests[request.index].output_tokens.unwrap_or(*output_tokens);
                    request.finish_sampled(slot, plan, output)
                } else {
                    request.finish(slot, plan, out)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let exact = finished.iter().all(|r| {
            r["first_difference"].is_null() && (timing_only || r["nonfinite_logits_rows"] == 0)
        });
        let post_publication_reset = crate::decode40::batch_decode::packed_prefill_post_publication_reset_enabled();
        let sampler_receipt = timing_only.then(|| {
            if post_publication_reset {
                return json!({
                    "kernel": "d41f_top2_row",
                    "calls": sampler_calls,
                    "kernel_launches": sampled_rows,
                    "sampled_rows": sampled_rows,
                    "top2_d2h_bytes": sampled_rows * ds41f_shim::top2::SCALAR_BYTES,
                    "logits_d2h_bytes": 0,
                });
            }
            json!({
                "kernel": "fused_sample_tl(129280,true,false)", "calls": sampler_calls,
                "kernel_launches": sampler_calls * 2, "sampled_rows": sampled_rows,
                "token_d2h_bytes": sampled_rows * size_of::<i32>(),
                "logits_d2h_bytes": 0, "temperature": 1e-5, "top_p": 1.0, "top_k": -1,
            })
        });
        let mut report = json!({
            "state": match (*graph_decode, exact) {
                (true, true) => "CLOSED_LOOP_GRAPH_BATCH_PASS",
                (true, false) => "CLOSED_LOOP_GRAPH_BATCH_MISMATCH",
                (false, true) => "CLOSED_LOOP_EAGER_BATCH_PASS",
                (false, false) => "CLOSED_LOOP_EAGER_BATCH_MISMATCH",
            },
            "purpose": plan.purpose, "rank": plan.rank, "prompt_tokens": plan.prompt_tokens,
            "plan_sha256": plan_sha256, "load_ns": load_ns,
            "duration_ns": duration_ns, "engine_duration_ns": engine_duration_ns,
            "peak_allocated_kv_blocks": peak_allocated_kv_blocks,
            "completed": completed, "peak_inflight": width,
            "max_decode_batch": max_decode_batch, "phase_dispatches": dispatches,
            "decode_dispatches": decode_dispatches, "replacements": replacements,
            "prefill_mode": match (packed_prefill, plan.prompt_tokens) {
                (true, 16) => "packed_n16_eager", (true, _) => "packed_eager", (false, _) => "independent_eager",
            },
            "decode_mode": if *graph_decode { "native_batch_graph" } else { "native_batch_eager" },
            "placeholder_decode_mode": if *graph_placeholder { "native_batch_graph" } else { "native_batch_eager" },
            "copy_staging": copy_staging,
            "dspark_draft": dspark,
            "prompt_sampling": if *prefill_full_logits { "full_f32_logits_host_top2" }
                else if timing_only { "native_fused_sampler" } else { "host_logits_argmax" },
            "prompt_sampler": timing_only.then(|| json!({
                "calls": prompt_sampler_calls, "kernel_launches": prompt_sampler_calls * 2,
                "sampled_rows": prompt_sampled_rows,
                "token_d2h_bytes": if *prefill_full_logits { 0 } else { prompt_sampled_rows * size_of::<i32>() },
                "logits_d2h_bytes": prompt_logits_d2h_bytes,
                "head_rows_per_request": if *prefill_full_logits { plan.prompt_tokens } else { 1 },
            })),
            "decode_sampler": sampler_receipt,
            "placeholder_sampler": {
                "calls": placeholder_calls, "kernel_launches": placeholder_calls * 2,
                "sampled_rows": placeholder_calls, "token_d2h_bytes": 0,
                "logits_d2h_bytes": 0,
            },
            "index_k_handoff": if post_publication_reset {
                "independent_full_slot_host_compare"
            } else if packed_prefill_baseline_enabled() {
                "independent_checked_copy"
            } else if direct_index_k {
                "shared_pool"
            } else {
                "copied"
            },
            "ep_session_stable": true, "requests": finished,
            "formal_performance_qualification": false,
        });
        if let Some(ledger) = ledger {
            report["dispatch_ledger"] = ledger;
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vote group's abstract socket name, unique in the process. Two tests of this module run
    /// the same harness with the same arguments (the refill test and the F3 tests both run the
    /// uniform load without refill and the long-prompt run with F3 and no refill); with a shared
    /// name, when both ran at once, the second root's bind failed (AddrInUse) and both groups
    /// failed with it (their peers saw the connection reset).
    fn vote_name(tag: &str) -> String {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let unique = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        format!("{tag}-{}-{unique}", std::process::id())
    }

    /// `DS41F_DIAG_PREFIX_CAPTURE_ALL`: the knob's forms, and where captures write (runs wrap
    /// to the reservation's start; `frag` never puts two pages side by side or one twice).
    #[test]
    fn prefix_capture_all_parses_and_takes_cache_pages() {
        assert_eq!(parse_capture_all("1680,105"), Ok(CaptureAll { pages: 1680, slots: 105, copies: CaptureCopies::Runs }));
        assert_eq!(parse_capture_all("1680,105,frag").unwrap().copies, CaptureCopies::Pages);
        assert_eq!(parse_capture_all("1680, 105, cutonly").unwrap().copies, CaptureCopies::CutOnly);
        for bad in ["1680", "0,105", "1680,0", "1680,105,all", "1680,105,frag,1", "a,b"] {
            assert!(parse_capture_all(bad).is_err(), "{bad}");
        }
        let mut runs = CaptureAllCycle::new(parse_capture_all("130,2").unwrap());
        assert_eq!(runs.take(62), Some(((0..62).collect(), 0)));
        assert_eq!(runs.take(62), Some(((62..124).collect(), 1)));
        assert_eq!(runs.take(62), Some(((0..62).collect(), 0)), "wraps");
        assert_eq!(runs.take(131), None);
        let mut frag = CaptureAllCycle::new(parse_capture_all("131,3,frag").unwrap());
        for _ in 0..5 {
            let (pages, _) = frag.take(62).unwrap();
            assert_eq!(pages.len(), 62);
            assert!(pages.iter().all(|&page| page < 130));
            assert!(pages.windows(2).all(|pair| pair[0].abs_diff(pair[1]) >= 2), "{pages:?}");
            let mut unique = pages.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), 62);
        }
        assert_eq!(frag.take(66), None);
        let mut cut = CaptureAllCycle::new(parse_capture_all("1680,105,cutonly").unwrap());
        assert_eq!(cut.take(62), None);
        cut.cuts = 3;
        cut.skipped = 3;
        assert_eq!(cut.report()["captures"], 0);
        let mut timed = CaptureAllCycle::new(parse_capture_all("1680,105").unwrap());
        timed.enqueue_ns = vec![30, 10, 20];
        assert_eq!(timed.report()["enqueue_ns"], json!({"p50": 20, "p90": 30, "max": 30, "sum": 60}));
    }

    #[test]
    fn g1024_profile_requires_both_graph_owners_and_rejects_diagnostic_paths() {
        use std::ffi::OsString;
        let original = |name: &str| G1024_REQUIRED_GRAPH_FLAGS.contains(&name).then(|| OsString::from("1"));
        assert!(check_g1024_profile(true, original).is_ok());
        assert!(check_g1024_profile(false, original).is_err());
        for missing in G1024_REQUIRED_GRAPH_FLAGS {
            assert!(check_g1024_profile(true, |name| {
                if name == *missing { None } else { original(name) }
            }).is_err());
        }
        for diagnostic in G1024_DIAGNOSTIC_FLAGS {
            assert!(check_g1024_profile(true, |name| {
                if name == *diagnostic { Some(OsString::from("1")) } else { original(name) }
            }).is_err());
        }
    }

    #[test]
    fn graph_receipts_join_each_dispatch_to_the_native_owner() {
        let real = json!({
            "phase": "decode", "path": "native_graph", "rows": [{"request": 0}],
            "graph_launch": {"owner": "15", "width": 1},
        });
        let idle = json!({
            "phase": "decode", "path": "native_graph", "rows": [],
            "graph_launch": {"owner": "16", "width": 1},
        });
        let mut report = json!({
            "batch_graph": {
                "width": 1, "placeholder": false, "warm_eager_steps": 1, "real_replays": 1,
                "owner": {"owner_id": 15, "real_replays": 1},
            },
            "placeholder_graph": {
                "width": 1, "placeholder": true, "warm_eager_steps": 1, "real_replays": 1,
                "owner": {"owner_id": 16, "real_replays": 1},
            },
            "warmup": {"dispatch_ledger": {"dispatches": [
                {"phase": "decode", "path": "eager", "rows": [{"request": 0}]},
                {"phase": "decode", "path": "eager", "rows": []},
            ]}},
            "cycles": [{"dispatch_ledger": {"dispatches": [real, idle]}}],
        });
        let receipts = verify_dispatch_graph_receipts(&report, 1).unwrap();
        assert_eq!(receipts[0]["owner_id"], "15");
        assert_eq!(receipts[1]["owner_id"], "16");
        report["cycles"][0]["dispatch_ledger"]["dispatches"][0]["graph_launch"]["owner"] =
            json!("16");
        assert!(verify_dispatch_graph_receipts(&report, 1).is_err());
    }

    /// One dispatch of the producer-after-tail harness: prefill or decode, and its rows (request,
    /// slot, first token, finishes the prompt).
    type F3Step = (bool, Vec<(usize, usize, usize, bool)>);

    /// Producer-after-tail harness: every rank's whole dispatch sequence through `next_phase` on
    /// the official shape (40 prompts of 8,192 tokens per rank in 32 slots, 65,536-row budget,
    /// YOCO 140, the serving flags), how often the extension vote was pending, and the vote rounds
    /// the rank ran.
    fn f3_uniform_sequence(f3: bool, refill: usize) -> Vec<(Vec<F3Step>, usize, u64)> {
        f3_uniform_sequence_with(f3, refill, false)
    }

    /// [`f3_uniform_sequence`] with the producer slot reserve switch.
    fn f3_uniform_sequence_with(f3: bool, refill: usize, reserve: bool) -> Vec<(Vec<F3Step>, usize, u64)> {
        let name = vote_name(&format!("ds41f-f3-uniform-{f3}-{refill}-{reserve}"));
        std::thread::scope(|scope| {
            let ranks: Vec<_> = (0..RANKS).map(|rank| {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(5)).unwrap();
                    let mut scheduler = DecodeScheduler::new_g1024().unwrap();
                    scheduler.set_yoco_keep(140).unwrap();
                    scheduler.set_packed_budget(65536);
                    scheduler.set_variable_length(Some(32768), true, 128);
                    scheduler.set_producer_after_tail(f3);
                    scheduler.set_refill_slots(refill);
                    scheduler.set_producer_slot_reserve(reserve);
                    for request in 0..40 {
                        scheduler.submit(request, 8192).unwrap();
                    }
                    let (mut sequence, mut pending, mut steps) = (Vec::new(), 0, vec![0usize; 40]);
                    let mut group_decode_idle = false;
                    while group_count(&mut votes, Vote::Unfinished, scheduler.has_unfinished()).unwrap() != 0 {
                        pending += usize::from(scheduler.producer_after_tail_pending());
                        let phase = next_phase(&mut scheduler, &mut votes, true, group_decode_idle).unwrap();
                        let dispatch = scheduler.plan(phase, true);
                        match &dispatch.work {
                            Work::Prefill(rows) => {
                                group_decode_idle = false;
                                sequence.push((true, rows.iter().map(|row| (row.request, row.slot, row.tokens.start, row.finishes_prompt)).collect()));
                                scheduler.commit(dispatch).unwrap();
                            }
                            Work::Decode { rows, .. } => {
                                group_decode_idle =
                                    group_count(&mut votes, Vote::DecodeExecutable, !rows.is_empty()).unwrap() == 0;
                                sequence.push((false, rows.iter().map(|row| (row.request, row.slot, 0, false)).collect()));
                                // Requests 0..8 finish at their 10th verify step, the rest at
                                // their 171st (six tokens a step), so the last eight refill slots.
                                let counts: Vec<usize> = rows.iter().map(|row| {
                                    steps[row.request] += 1;
                                    if row.request < 8 && steps[row.request] == 10 { crate::decode40::decode_scheduler::G1024_OUTPUT_TOKENS } else { 6 }
                                }).collect();
                                scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap();
                            }
                        }
                    }
                    (sequence, pending, votes.rounds())
                })
            }).collect();
            ranks.into_iter().map(|rank| rank.join().unwrap()).collect()
        })
    }

    /// Producer after tail (`DS41F_OSS_PRODUCER_AFTER_TAIL`): on the official uniform load
    /// every rank has producer work after each tail dispatch, so the extension vote elects the
    /// producer dispatch the All vote would have elected: the whole dispatch sequence (every
    /// row's request, slot, token range) is identical with and without it.
    #[test]
    fn f3_keeps_the_official_dispatch_sequence() {
        let off = f3_uniform_sequence(false, 0);
        let on = f3_uniform_sequence(true, 0);
        for rank in 0..RANKS {
            assert_eq!(off[rank].1, 0);
            assert!(on[rank].1 > 0, "the extension vote ran (rank {rank})");
            assert_eq!(off[rank].0, on[rank].0, "rank {rank}");
        }
        // Producer and tail dispatches alternate: 5 producer chunks of eight prompts, each
        // followed by its tail dispatch.
        let prefills: Vec<_> = off[0].0.iter().filter(|(prefill, _)| *prefill).collect();
        assert_eq!(prefills.len(), 10);
        assert!(prefills.iter().step_by(2).all(|(_, rows)| rows.iter().all(|r| !r.3) && rows.len() == 8));
    }

    /// Producer-after-tail harness: short prompts (100 tokens, 30 output tokens) arrive on
    /// every rank every five decode steps; at decode step 150 rank 0 also gets a 1,000-token
    /// prompt. Returns the prefill rounds (runs of prefill dispatches between decode steps) that
    /// started after the long prompt arrived and before the one that started its producer rows
    /// (`None`: never within the run), and the short prompts every rank completed.
    fn f3_long_prompt_wait(f3: bool) -> (Option<usize>, Vec<usize>) {
        let (wait, done, _, _) = long_prompt_run(f3, 0);
        (wait, done)
    }

    /// The producer-after-tail / refill harness behind [`f3_long_prompt_wait`]: also returns every
    /// rank's per-iteration record (refill wanted before the step, prefill_vote was None, the step
    /// was a prefill), the decode steps each short prompt waited from its submission to its first
    /// prefill row, and the decode steps the long prompt waited for its producer rows.
    #[allow(clippy::type_complexity)]
    fn long_prompt_run(f3: bool, refill: usize)
        -> (Option<usize>, Vec<usize>, Vec<(Vec<(bool, bool, bool)>, Vec<usize>)>, Option<usize>) {
        const LONG: usize = 1_000_000;
        let name = vote_name(&format!("ds41f-f3-starve-{f3}-{refill}"));
        let results: Vec<(Option<usize>, usize, Vec<(bool, bool, bool)>, Vec<usize>, Option<usize>)> = std::thread::scope(|scope| {
            let ranks: Vec<_> = (0..RANKS).map(|rank| {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(5)).unwrap();
                    let mut scheduler = DecodeScheduler::new_g1024().unwrap();
                    scheduler.set_yoco_keep(140).unwrap();
                    scheduler.set_packed_budget(65536);
                    scheduler.set_variable_length(Some(32768), true, 128);
                    scheduler.set_producer_after_tail(f3);
                    scheduler.set_refill_slots(refill);
                    let (mut next_request, mut decode_steps, mut completed) = (0, 0, 0);
                    let (mut rounds, mut last_prefill, mut arrived, mut served) = (0usize, false, None, None);
                    let mut group_decode_idle = true;
                    let (mut record, mut submitted_at, mut waits) = (Vec::new(), std::collections::HashMap::new(), Vec::new());
                    let (mut long_at, mut long_steps) = (None, None);
                    for _ in 0..2000 {
                        let wanted = scheduler.wants_refill(true);
                        let off_cadence = scheduler.prefill_vote().is_none();
                        let phase = next_phase(&mut scheduler, &mut votes, true, group_decode_idle).unwrap();
                        let dispatch = scheduler.plan(phase, true);
                        record.push((wanted, off_cadence, matches!(dispatch.work, Work::Prefill(_))));
                        match &dispatch.work {
                            Work::Prefill(rows) => {
                                for row in rows.iter().filter(|row| row.tokens.start == 0) {
                                    if let Some(at) = submitted_at.remove(&row.request) {
                                        waits.push(decode_steps - at);
                                    }
                                }
                                group_decode_idle = false;
                                if !last_prefill {
                                    rounds += 1;
                                }
                                last_prefill = true;
                                if served.is_none() && rows.iter().any(|row| row.request == LONG && row.tokens.start == 0) {
                                    served = Some(rounds);
                                    long_steps = long_at.map(|at: usize| decode_steps - at);
                                }
                                completed += scheduler.commit(dispatch).unwrap().len();
                            }
                            Work::Decode { rows, .. } => {
                                last_prefill = false;
                                group_decode_idle =
                                    group_count(&mut votes, Vote::DecodeExecutable, !rows.is_empty()).unwrap() == 0;
                                let counts = vec![6; rows.len()];
                                completed += scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap().len();
                                decode_steps += 1;
                                if decode_steps % 5 == 0 {
                                    scheduler.submit_with_output(next_request, 100, 30).unwrap();
                                    submitted_at.insert(next_request, decode_steps);
                                    next_request += 1;
                                }
                                if rank == 0 && decode_steps == 150 {
                                    scheduler.submit_with_output(LONG, 1000, 30).unwrap();
                                    arrived = Some(rounds);
                                    long_at = Some(decode_steps);
                                }
                            }
                        }
                    }
                    let wait = match (arrived, served) {
                        (Some(arrived), Some(served)) => Some(served - arrived - 1),
                        _ => None,
                    };
                    (wait, completed, record, waits, long_steps)
                })
            }).collect();
            ranks.into_iter().map(|rank| rank.join().unwrap()).collect()
        });
        let long_steps = results[0].4;
        (results[0].0, results.iter().map(|r| r.1).collect(), results.into_iter().map(|r| (r.2, r.3)).collect(), long_steps)
    }

    /// Event-driven refill (`DS41F_OSS_REFILL_SLOTS`): on the official uniform load (prompts that all
    /// need their producer rows) nobody asks for a refill, so the dispatch sequence is the one without
    /// it, and so are the vote rounds (the refill bit rides on the decode round's vote; no round of
    /// its own); with short prompts arriving, whenever some rank wants a refill off the vote cadence
    /// at a decode step, the dispatch after it is a prefill (every rank), short prompts wait far
    /// less for their round, and a long prompt among them still starts within about one regular round.
    #[test]
    fn refill_admits_at_the_next_step_and_keeps_the_official_sequence() {
        let off = f3_uniform_sequence(false, 0);
        let on = f3_uniform_sequence(false, 4);
        for rank in 0..RANKS {
            assert_eq!(off[rank].0, on[rank].0, "rank {rank}");
            assert_eq!(off[rank].2, on[rank].2, "vote rounds with the switch on and no refill (rank {rank})");
        }
        assert!(off[0].2 > 100, "the uniform load ran its votes ({})", off[0].2);

        let (_, done_off, runs_off, _) = long_prompt_run(true, 0);
        let (_, done_on, runs_on, long_steps) = long_prompt_run(true, 4);
        let steps = runs_on[0].0.len();
        assert!(runs_on.iter().all(|(record, _)| record.len() == steps));
        let mut refills = 0;
        for i in 0..steps - 1 {
            // Wanted at a decode step (the bit went out on its decode vote), off the cadence next.
            let wanted = runs_on.iter().any(|(record, _)| record[i].0) && !runs_on[0].0[i].2;
            if wanted && runs_on[0].0[i + 1].1 {
                refills += 1;
                assert!(runs_on.iter().all(|(record, _)| record[i + 1].2),
                        "step {i}: a refill wanted at a decode step must be the dispatch after it");
            }
        }
        assert!(refills > 10, "refill rounds ran ({refills})");
        let mean = |runs: &[(Vec<(bool, bool, bool)>, Vec<usize>)]| {
            let waits: Vec<usize> = runs.iter().flat_map(|(_, waits)| waits.iter().copied()).collect();
            waits.iter().sum::<usize>() as f64 / waits.len() as f64
        };
        let (wait_off, wait_on) = (mean(&runs_off), mean(&runs_on));
        assert!(wait_on * 3.0 < wait_off, "short prompts wait {wait_on:.1} decode steps with refill, {wait_off:.1} without");
        // The regular votes still come every 70 decode steps (an Any vote at 100): the long prompt's
        // producer starts at one of them.
        assert!(long_steps.is_some_and(|steps| steps <= 100), "the long prompt waited {long_steps:?} decode steps");
        assert!(done_on.iter().all(|&done| done > 50) && done_off.iter().all(|&done| done > 50));
    }

    /// Refill overtake harness (a soak_mix-like load): on every rank a short prompt (100 tokens, 30
    /// output tokens) arrives every two decode steps and a long one (3,000 tokens, 60 output tokens)
    /// every 25, producer after tail on, refill threshold 4, for 1,500 decode steps. Returns the
    /// off-cadence prefill dispatches (refill rounds), the mean decode steps short prompts waited
    /// for their first row, the mean and the largest decode steps long prompts waited for their
    /// first producer row, and the requests every rank completed.
    fn mixed_refill_run(overtake: bool) -> (usize, f64, f64, usize, Vec<usize>) {
        const LONG_BASE: usize = 1_000_000;
        let name = vote_name(&format!("ds41f-refill-overtake-{overtake}"));
        let results: Vec<(usize, Vec<usize>, Vec<usize>, usize)> = std::thread::scope(|scope| {
            let ranks: Vec<_> = (0..RANKS).map(|rank| {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(5)).unwrap();
                    let mut scheduler = DecodeScheduler::new_g1024().unwrap();
                    scheduler.set_yoco_keep(140).unwrap();
                    scheduler.set_packed_budget(65536);
                    scheduler.set_variable_length(Some(32768), true, 128);
                    scheduler.set_producer_after_tail(true);
                    scheduler.set_refill_slots(4);
                    scheduler.set_refill_overtake(overtake);
                    let (mut next_short, mut next_long, mut decode_steps, mut completed) = (0usize, LONG_BASE, 0usize, 0usize);
                    let mut group_decode_idle = true;
                    let (mut refills, mut submitted_at) = (0, std::collections::HashMap::new());
                    let (mut short_waits, mut long_waits) = (Vec::new(), Vec::new());
                    // A fixed number of decode steps (identical on every rank), not of dispatches:
                    // refill rounds are extra dispatches.
                    while decode_steps < 1500 {
                        let off_cadence = scheduler.prefill_vote().is_none();
                        let phase = next_phase(&mut scheduler, &mut votes, true, group_decode_idle).unwrap();
                        let dispatch = scheduler.plan(phase, true);
                        match &dispatch.work {
                            Work::Prefill(rows) => {
                                refills += usize::from(off_cadence && !group_decode_idle);
                                for row in rows.iter().filter(|row| row.tokens.start == 0) {
                                    if let Some(at) = submitted_at.remove(&row.request) {
                                        let waits = if row.request >= LONG_BASE { &mut long_waits } else { &mut short_waits };
                                        waits.push(decode_steps - at);
                                    }
                                }
                                group_decode_idle = false;
                                completed += scheduler.commit(dispatch).unwrap().len();
                            }
                            Work::Decode { rows, .. } => {
                                group_decode_idle =
                                    group_count(&mut votes, Vote::DecodeExecutable, !rows.is_empty()).unwrap() == 0;
                                let counts = vec![6; rows.len()];
                                completed += scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap().len();
                                decode_steps += 1;
                                if decode_steps % 2 == 0 {
                                    scheduler.submit_with_output(next_short, 100, 30).unwrap();
                                    submitted_at.insert(next_short, decode_steps);
                                    next_short += 1;
                                }
                                if decode_steps % 25 == 0 {
                                    scheduler.submit_with_output(next_long, 3000, 60).unwrap();
                                    submitted_at.insert(next_long, decode_steps);
                                    next_long += 1;
                                }
                            }
                        }
                    }
                    (refills, short_waits, long_waits, completed)
                })
            }).collect();
            ranks.into_iter().map(|rank| rank.join().unwrap()).collect()
        });
        let mean = |waits: Vec<usize>| waits.iter().sum::<usize>() as f64 / waits.len().max(1) as f64;
        let short: Vec<usize> = results.iter().flat_map(|r| r.1.iter().copied()).collect();
        let long: Vec<usize> = results.iter().flat_map(|r| r.2.iter().copied()).collect();
        let long_max = long.iter().copied().max().unwrap_or(0);
        (results[0].0, mean(short), mean(long), long_max, results.iter().map(|r| r.3).collect())
    }

    /// Refill overtake (`DS41F_OSS_REFILL_OVERTAKE`): on a mixed load the head rule leaves almost no
    /// refill, because a long prompt waiting for its producer rows sits at the head between votes;
    /// with overtake refill rounds run, short prompts wait far less, and long prompts start their
    /// producer rows no later (the refill leaves the slots of the next producer dispatch).
    #[test]
    fn refill_overtake_refills_past_a_producer_head_without_delaying_it() {
        let (refills_off, short_off, long_off, long_max_off, done_off) = mixed_refill_run(false);
        let (refills_on, short_on, long_on, long_max_on, done_on) = mixed_refill_run(true);
        eprintln!("refill overtake: off refills {refills_off} short {short_off:.1} long {long_off:.1} (max {long_max_off}) done {done_off:?}");
        eprintln!("refill overtake: on  refills {refills_on} short {short_on:.1} long {long_on:.1} (max {long_max_on}) done {done_on:?}");
        assert!(refills_on > 2 * refills_off + 10, "refill rounds: {refills_off} with the head rule, {refills_on} with overtake");
        assert!(short_on * 2.0 < short_off, "short prompts wait {short_on:.1} decode steps with overtake, {short_off:.1} without");
        assert!(long_on <= long_off + 1.0 && long_max_on <= long_max_off.max(100),
                "long prompts wait {long_on:.1} (max {long_max_on}) with overtake, {long_off:.1} (max {long_max_off}) without");
        assert!(done_on.iter().zip(&done_off).all(|(on, off)| on >= off), "completed in the same decode steps: {done_on:?} {done_off:?}");
    }

    /// Producer slot reserve on the official uniform load (every prompt needs its producer rows; no
    /// short prompt is ever a ready tail without a slot): the whole dispatch sequence and the vote
    /// rounds are the ones without it, with the serving flags (producer after tail, refill T=8).
    #[test]
    fn producer_slot_reserve_keeps_the_official_sequence() {
        let off = f3_uniform_sequence_with(true, 8, false);
        let on = f3_uniform_sequence_with(true, 8, true);
        for rank in 0..RANKS {
            assert_eq!(off[rank].0, on[rank].0, "rank {rank}");
            assert_eq!(off[rank].2, on[rank].2, "vote rounds (rank {rank})");
        }
    }

    /// Producer slot reserve harness (a closed loop shaped like soak_mix): every rank keeps 48 requests
    /// outstanding against 32 slots, each finished request replaced at once, every 40th replacement a
    /// long prompt (3,000 tokens, 64 output tokens), the rest short (100 tokens, 60 output tokens),
    /// producer after tail on, for 1,500 decode steps. Returns the mean and largest decode steps
    /// long prompts waited for their first producer row (`None` waits: never started), the mean
    /// decode steps short prompts waited for their first row, and the requests every rank completed.
    fn soak_like_run(reserve: bool) -> (f64, usize, usize, f64, Vec<usize>) {
        const LONG_BASE: usize = 1_000_000;
        let name = vote_name(&format!("ds41f-slot-reserve-{reserve}"));
        let results: Vec<(Vec<usize>, usize, Vec<usize>, usize)> = std::thread::scope(|scope| {
            let ranks: Vec<_> = (0..RANKS).map(|rank| {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(5)).unwrap();
                    let mut scheduler = DecodeScheduler::new_g1024().unwrap();
                    scheduler.set_yoco_keep(140).unwrap();
                    scheduler.set_packed_budget(65536);
                    scheduler.set_variable_length(Some(32768), true, 128);
                    scheduler.set_producer_after_tail(true);
                    scheduler.set_producer_slot_reserve(reserve);
                    let (mut issued, mut decode_steps, mut completed) = (0usize, 0usize, 0usize);
                    let mut submitted_at = std::collections::HashMap::new();
                    let submit = |scheduler: &mut DecodeScheduler, submitted_at: &mut std::collections::HashMap<usize, usize>,
                                  at: usize, issued: &mut usize| {
                        let request = if (*issued + rank) % 40 == 39 { LONG_BASE + *issued } else { *issued };
                        let (prompt, output) = if request >= LONG_BASE { (3000, 64) } else { (100, 60) };
                        scheduler.submit_with_output(request, prompt, output).unwrap();
                        submitted_at.insert(request, at);
                        *issued += 1;
                    };
                    for _ in 0..48 {
                        submit(&mut scheduler, &mut submitted_at, 0, &mut issued);
                    }
                    let mut group_decode_idle = false;
                    let (mut short_waits, mut long_waits) = (Vec::new(), Vec::new());
                    let mut started = std::collections::HashSet::new();
                    while decode_steps < 1500 {
                        let phase = next_phase(&mut scheduler, &mut votes, true, group_decode_idle).unwrap();
                        let dispatch = scheduler.plan(phase, true);
                        let finished = match &dispatch.work {
                            Work::Prefill(rows) => {
                                for row in rows.iter().filter(|row| row.tokens.start == 0) {
                                    if started.insert(row.request) {
                                        let waits = if row.request >= LONG_BASE { &mut long_waits } else { &mut short_waits };
                                        waits.push(decode_steps - submitted_at[&row.request]);
                                    }
                                }
                                group_decode_idle = false;
                                scheduler.commit(dispatch).unwrap()
                            }
                            Work::Decode { rows, .. } => {
                                group_decode_idle =
                                    group_count(&mut votes, Vote::DecodeExecutable, !rows.is_empty()).unwrap() == 0;
                                let counts = vec![6; rows.len()];
                                decode_steps += 1;
                                scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap()
                            }
                        };
                        for _ in &finished {
                            completed += 1;
                            submit(&mut scheduler, &mut submitted_at, decode_steps, &mut issued);
                        }
                    }
                    let never = submitted_at.keys().filter(|&&request| request >= LONG_BASE && !started.contains(&request)).count();
                    (long_waits, never, short_waits, completed)
                })
            }).collect();
            ranks.into_iter().map(|rank| rank.join().unwrap()).collect()
        });
        let mean = |waits: &[usize]| waits.iter().sum::<usize>() as f64 / waits.len().max(1) as f64;
        let long: Vec<usize> = results.iter().flat_map(|r| r.0.iter().copied()).collect();
        let short: Vec<usize> = results.iter().flat_map(|r| r.2.iter().copied()).collect();
        (mean(&long), long.iter().copied().max().unwrap_or(0), results.iter().map(|r| r.1).sum(), mean(&short),
         results.iter().map(|r| r.3).collect())
    }

    /// Producer slot reserve (`DS41F_OSS_PRODUCER_SLOT_RESERVE`): in a saturated closed loop the
    /// tails-first rounds hand every free slot to short prompts, so long prompts wait far beyond a
    /// vote round (or never start); with the reserve they start within about one round (the 70-step
    /// cadence), and the short prompts keep flowing.
    #[test]
    fn producer_slot_reserve_starts_long_prompts_within_a_round() {
        let (long_off, long_max_off, never_off, short_off, done_off) = soak_like_run(false);
        let (long_on, long_max_on, never_on, short_on, done_on) = soak_like_run(true);
        eprintln!("slot reserve: off long {long_off:.1} (max {long_max_off}, never started {never_off}) short {short_off:.1} done {done_off:?}");
        eprintln!("slot reserve: on  long {long_on:.1} (max {long_max_on}, never started {never_on}) short {short_on:.1} done {done_on:?}");
        assert!(long_off > 3.0 * long_on || never_off > never_on + 8, "long prompts: off {long_off:.1} / {never_off} never, on {long_on:.1} / {never_on} never");
        assert!(long_max_on <= 150, "with the reserve a long prompt waited {long_max_on} decode steps");
        assert!(done_on.iter().zip(&done_off).all(|(on, off)| on * 10 >= off * 9), "{done_on:?} {done_off:?}");
    }

    /// Producer after tail: a long prompt among short prompts that keep arriving on every rank.
    /// Without the extension every round elects a tail dispatch for the short ones and the All
    /// vote after it fails, so the long prompt's producer never starts while short prompts keep
    /// coming; with it the producer starts in the first round after the long prompt arrived (the
    /// requirement is at most one round of waiting).
    #[test]
    fn f3_starts_a_skipped_producer_in_its_first_round() {
        let (off, off_done) = f3_long_prompt_wait(false);
        assert!(off.map_or(true, |rounds| rounds >= 2), "without the extension the long prompt waits: {off:?}");
        let (on, on_done) = f3_long_prompt_wait(true);
        assert_eq!(on, Some(0), "with the extension the long prompt starts in its first round");
        // The short prompts keep flowing either way.
        assert!(off_done.iter().chain(&on_done).all(|&done| done > 50), "{off_done:?} {on_done:?}");
    }

    /// Eager prefill: with eager prefill every cycle starts with its prefill (no placeholders for the
    /// cadence carried over from the last cycle), and the next producer dispatch starts as soon
    /// as every rank can fill one, not at the next 70 / 100-step vote.
    #[test]
    fn r12opt_eager_prefill_skips_the_cadence_wait() {
        let name = vote_name("ds41f-r12opt-eager-test");
        std::thread::scope(|scope| {
            for rank in 0..RANKS {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(5)).unwrap();
                    let mut scheduler = DecodeScheduler::new_g1024().unwrap();
                    scheduler.set_yoco_keep(140).unwrap();
                    scheduler.set_packed_budget(65536);
                    scheduler.set_prefill_eager(true);
                    for _cycle in 0..2 {
                        for request in 0..40 {
                            scheduler.submit(request, 8192).unwrap();
                        }
                        let mut group_decode_idle = scheduler.prefill_eager();
                        let mut steps = vec![0usize; 40];
                        let mut prefills = Vec::new(); // decode steps before each prefill dispatch
                        let (mut since, mut completed) = (0, 0);
                        while group_count(&mut votes, Vote::Unfinished, scheduler.has_unfinished()).unwrap() != 0 {
                            let phase = next_phase(&mut scheduler, &mut votes, true, group_decode_idle).unwrap();
                            let dispatch = scheduler.plan(phase, true);
                            let counts: Vec<usize> = match &dispatch.work {
                                Work::Prefill(_) => {
                                    group_decode_idle = false;
                                    prefills.push(since);
                                    since = 0;
                                    completed += scheduler.commit(dispatch).unwrap().len();
                                    continue;
                                }
                                Work::Decode { rows, .. } => {
                                    group_decode_idle =
                                        group_count(&mut votes, Vote::DecodeExecutable, !rows.is_empty()).unwrap() == 0;
                                    since += 1;
                                    // Requests 0..8 finish at their 10th verify step, the rest at
                                    // their 171st (six tokens a step).
                                    rows.iter().map(|row| {
                                        steps[row.request] += 1;
                                        if row.request < 8 && steps[row.request] == 10 { crate::decode40::decode_scheduler::G1024_OUTPUT_TOKENS } else { 6 }
                                    }).collect()
                                }
                            };
                            completed += scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap().len();
                        }
                        assert_eq!(completed, 40);
                        // Four producer + tail pairs fill the 32 slots straight away; the eight
                        // finished at step 10 are retired by step 11, and the refill follows at once.
                        assert_eq!(prefills, [0, 0, 0, 0, 0, 0, 0, 0, 11, 0], "rank {rank}");
                    }
                });
            }
        });
    }

    /// Draft skip: the draft bit rides the decode round. Eight ranks with eight requests each; the
    /// drafts of rank 6's request 5 are never accepted (one token a step, 1,023 steps), every
    /// other request accepts all five (172 steps). While any other request is live the group
    /// drafts every step; once the dead request is alone it drafts only at the probes, and no
    /// request needs more steps than it would with a draft at every step.
    #[test]
    fn r12opt10_draft_step_runs_only_when_some_rank_wants_it() {
        let name = vote_name("ds41f-r12opt10-test");
        let logs: Vec<Vec<(usize, bool, bool)>> = std::thread::scope(|scope| {
            let ranks: Vec<_> = (0..RANKS).map(|rank| {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(5)).unwrap();
                    let mut scheduler = DecodeScheduler::new_g1024().unwrap();
                    scheduler.set_yoco_keep(140).unwrap();
                    scheduler.set_packed_budget(65536);
                    for request in 0..8 {
                        scheduler.submit(request, 8192).unwrap();
                    }
                    let mut needs = vec![draft_skip::Need::default(); 8];
                    let mut have_draft = [false; 8];
                    // The prefill emits the first of the 1,024 tokens.
                    let mut left = [crate::decode40::decode_scheduler::G1024_OUTPUT_TOKENS - 1; 8];
                    let mut log = Vec::new(); // per decode step: rows, this rank's bit, the group's decision
                    let mut group_decode_idle = false;
                    while group_count(&mut votes, Vote::Unfinished, scheduler.has_unfinished()).unwrap() != 0 {
                        let phase = next_phase(&mut scheduler, &mut votes, true, group_decode_idle).unwrap();
                        let dispatch = scheduler.plan(phase, true);
                        let counts: Vec<usize> = match &dispatch.work {
                            Work::Prefill(_) => {
                                group_decode_idle = false;
                                scheduler.commit(dispatch).unwrap();
                                continue;
                            }
                            Work::Decode { rows, .. } => {
                                let wants = rows.iter().any(|row| needs[row.request].wants(draft_skip::POLICY));
                                let (placeholder, idle, draft) =
                                    decode_round(&mut votes, rows, 32, false, Some(&needs)).unwrap();
                                assert_eq!(placeholder, rows.is_empty());
                                group_decode_idle = idle;
                                log.push((rows.len(), wants, draft));
                                rows.iter().map(|row| {
                                    let request = row.request;
                                    let dead = rank == 6 && request == 5;
                                    let accepted = if have_draft[request] && !dead { DSPARK_BLOCK.min(left[request] - 1) } else { 0 };
                                    needs[request].verified(have_draft[request], accepted);
                                    needs[request].stepped(draft);
                                    have_draft[request] = draft;
                                    left[request] -= accepted + 1;
                                    accepted + 1
                                }).collect()
                            }
                        };
                        scheduler.commit_with_counts(dispatch, Some(counts.as_slice())).unwrap();
                    }
                    assert_eq!(left, [0; 8], "rank {rank}");
                    log
                })
            }).collect();
            ranks.into_iter().map(|rank| rank.join().unwrap()).collect()
        });
        let steps = logs[0].len();
        assert!(logs.iter().all(|log| log.len() == steps));
        let (mut busy, mut solo, mut solo_drafts, mut idle_drafts) = (0, 0, 0, 0);
        for step in 0..steps {
            let live: usize = logs.iter().map(|log| log[step].0).sum();
            let wanted = logs.iter().any(|log| log[step].1);
            assert!(logs.iter().all(|log| log[step].2 == wanted), "step {step}: one decision for the group");
            match live {
                0 => idle_drafts += usize::from(wanted),
                1 => {
                    assert_eq!(logs[6][step].0, 1);
                    solo += 1;
                    solo_drafts += usize::from(wanted);
                }
                _ => {
                    busy += 1;
                    assert!(wanted, "step {step}: live requests keep the draft step");
                }
            }
        }
        // First step on placeholders (one token), then six a step: 1 + 6 * 170 + 2 = 1,023.
        assert_eq!(busy, 172);
        assert_eq!(logs[0].iter().filter(|step| step.0 != 0).count(), 172);
        // The dead request: one token a step, alone for the rest.
        assert_eq!(logs[6].iter().filter(|step| step.0 != 0).count(), 1023);
        assert_eq!(solo, 1023 - 172);
        // Alone, it gets one draft step after every `probe` skipped ones.
        assert_eq!(solo_drafts, solo / (draft_skip::POLICY.probe as usize + 1));
        assert_eq!(idle_drafts, 0, "a group without rows runs no draft step");
    }

    #[test]
    fn synchronized_refill_preserves_the_reference_idle_decode_cadence() {
        for compact in [false, true] {
            check_reference_idle_decode_cadence(compact);
        }
    }

    fn check_reference_idle_decode_cadence(compact: bool) {
        let name = vote_name(&format!("ds41f-r10-closed-loop-test-{compact}"));
        std::thread::scope(|scope| {
            for rank in 0..RANKS {
                let name = &name;
                scope.spawn(move || {
                    let mut votes = GroupVotes::open(name, rank, Duration::from_secs(3)).unwrap();
                    let width = 8;
                    let mut scheduler = DecodeScheduler::new(width).unwrap();
                    for cycle in 0..2 {
                        for request in 0..width {
                            scheduler.submit(request, 16).unwrap();
                        }
                        let mut issued = width;
                        let mut completed = 0;
                        let mut phases = Vec::new();
                        while group_count(&mut votes, Vote::Unfinished, scheduler.has_unfinished())
                            .unwrap()
                            != 0
                        {
                            let phase = next_phase(&mut scheduler, &mut votes, true, false).unwrap();
                            let proposal = scheduler.plan(phase, true);
                            match &proposal.work {
                                Work::Prefill(rows) => {
                                    assert_eq!(rows.len(), width);
                                    phases.push((Phase::Prefill, rows.len()));
                                }
                                Work::Decode { rows, .. } => {
                                    assert_eq!(
                                        decode_is_placeholder(&mut votes, rows.len(), width, compact)
                                            .unwrap(),
                                        rows.is_empty()
                                    );
                                    phases.push((Phase::Decode, rows.len()));
                                }
                            }
                            for _ in scheduler.commit(proposal).unwrap() {
                                completed += 1;
                                if issued < 2 * width {
                                    scheduler.submit(issued, 16).unwrap();
                                    issued += 1;
                                }
                            }
                        }
                        assert_eq!(completed, 2 * width);
                        let leading_placeholders = if cycle == 0 { 0 } else { 54 };
                        assert_eq!(phases.len(), 88 + leading_placeholders);
                        assert_eq!(
                            &phases[..leading_placeholders],
                            vec![(Phase::Decode, 0); leading_placeholders]
                        );
                        let phases = &phases[leading_placeholders..];
                        assert_eq!(phases[0], (Phase::Prefill, width));
                        assert_eq!(phases[1..16], [(Phase::Decode, width); 15]);
                        assert_eq!(phases[16..71], [(Phase::Decode, 0); 55]);
                        assert_eq!(phases[71], (Phase::Prefill, width));
                        assert_eq!(phases[72..87], [(Phase::Decode, width); 15]);
                        assert_eq!(phases[87..], [(Phase::Decode, 0)]);
                    }
                });
            }
        });
    }
}
