//! Tier ladder: the 128K -> 256K interim for the real 1M tiered-KV forward.
//!
//! The deliverable asks for a 1M single sequence whose KV is tiered between the card and the
//! host tier. A real 1M forward far exceeds the 30 minute lease rule, so the accepted
//! interim is a **ladder**: every rung is well under the rule, and each rung runs the
//! eager KV path with the tier wired in. The 256K -> 1M segment (where the spill actually
//! has to carry a third of the KV) stays deferred and needs explicit approval.
//!
//! # The tiering is the B7 arithmetic, not a second opinion
//!
//! A rung's split is decided by [`RankTierBudget::place`] (the same call the per-rank
//! ledger uses), never by a local rule: the device tier is filled first and the overflow
//! is spilled into the host tier. The rung's budgets are **derived**, not typed:
//!
//! * blocks = tokens / 128 ([`BLOCK_TOKENS`]);
//! * the 1M configuration's own device:host ratio (`6842` of `8192` blocks, from
//!   [`OneMCapacity`]) is applied to the rung, so a rung is a scaled-down 1M split rather
//!   than a new policy;
//! * `tier_budget = resident_blocks * block_bytes`, `host_budget = host_blocks *
//!   block_bytes`, and their sum is the rung's exact footprint
//!   (`tokens * (78 * 656 + 21 * 132)`), because one 128-token block is `128 *
//!   per_token` bytes exactly.
//!
//! A rung whose split the policy cannot place is refused **by name** with the tier and the
//! arithmetic (`p5d2: tier <T> ...`); the context is never silently shrunk.
//!
//! # What a rung measures, and what it does not
//!
//! The rung writes every packed MLA row and every full-layer indexer-K row of its
//! footprint through the tier (device blocks stay in the arena, overflow blocks are
//! spilled to the host tier at the block boundary), then re-reads the last
//! **device-resident** position's rows byte-exactly and hash-checks the last spilled
//! block's host payload against the bytes it had on the device. `ms` is that eager loop.
//!
//! # The write path is batched, and the batch size is witnessed
//!
//! The first 128K+256K lane attempt stalled after `leg=stage ms=67 total_ms=8655` with no
//! rung line. The suspect was this loop: `write_mla` + `write_indexer_k` are **per-row**
//! calls, so one block is 128 x 78 + 128 x 21 = 12,672 calls and the two default rungs are
//! ~39M calls in total. [`KvHost`] also offers a block-granular bulk entry
//! ([`KvHost::fill_blocks`], the host twin's H2D restore path), so the rung now builds one
//! whole block payload and writes it in **one** `fill_blocks` call per block: 12,672 ->
//! 1 call per block, ~3072 calls for both rungs. The line witnesses this with
//! `write_api=fill_blocks calls_per_block=1 write_calls=<blocks>`; the unit suite pins the
//! call count, so a regression to per-row writes fails locally instead of on a lease.
//!
//! The rung's wall clock is split into `write_ms` / `spill_ms` / `readback_ms` so the next
//! lease can say where the time went instead of only how long the rung took; `write_ms` is
//! itself split into `build_ms` (payload construction) and `fill_ms` (the `fill_blocks`
//! call), so a node stall can be attributed to one of the two stages.
//! It does **not** pay the transformer forward for the rung's context: that is the part
//! the 256K -> 1M segment still owes. When the opt-in forward runs, the line carries its
//! last-position `top1`/`logits_sha` for the lane's prompt with
//! `logits_basis=prompt-host-decode`, and `forward_tokens=`, so a 3-token forward can
//! never be read as a 256K-context one.
//!
//! # The forward is optional, and a skipped one says so
//!
//! The rung evidence (`device_row_sha`, `spill_roundtrip`, per-tier bytes) does not need a
//! real prompt decode. The `p5d2` lane stalled with **zero** rung lines because the producer
//! ran one real 78-layer host decode of the lane prompt **before** the first rung, with no
//! phase line in between: the forward cost was invisible and could consume the lease by
//! itself. The ladder is now forward-free by default ([`FORWARD_SWITCH_ENV`] is `0`): the
//! producer prints one `mimo26f-p5d2-forward SKIP reason=forward-disabled switch=...` line and
//! every rung says `logits_basis=skipped reason=no-forward` with **no** `top1`/`logits_sha`
//! claim. A skipped basis is accepted only when the explicit switch witness is on the log;
//! a rung that claims logits while the switch was off is a defect.
//!
//! # A 1M-class skip is a deferral, and it must name the work item
//!
//! The approved 1M run submitted with `IG_MIMO26F_P5D2_FORWARD=1` stalled at `p5d2_forward`:
//! the log reached `leg=p5d2_load ms=297` and the `leg=p5d2_forward phase=begin` marker,
//! then stopped growing for 50+ minutes. The 3 x 78-layer host decode is not a usable forward, so a
//! forward-off 1M rung is the only way to measure its byte accounting. Its skip is
//! admitted **only** with the approved long lease **and** the explicit
//! `logits_deferred=P6-W5` marker: the marker says the logits belong to the work item's efficient
//! rung-context forward (one pass + hidden-state reuse), not to this ladder. A 1M skip
//! without the lease is refused before it starts by [`TierPlan::plan`]; without the marker
//! it is red even with the lease. Every rung at or below [`LADDER_CEILING_TOKENS`] rejects
//! the marker, so the deferral can never be borrowed by an ordinary rung.
//!
//! # The forward is one pass, so a 1M rung carries real logits
//!
//! The deferred marker existed because [`forward_evidence`] ran one 78-layer host decode per
//! prompt token (for the lane prompt: 3 x 78 walks), and the approved 1M lane never returned
//! from it. The efficient form runs the trunk **once** over the packed prompt rows
//! ([`crate::Model::forward_prefill`]), reuses the hidden state that pass produced for the
//! scored row's `lm_head`, and reports `forward_passes=1` plus the measured `forward_ms` on
//! the forward and rung lines. A 1M rung whose producer ran this forward therefore prints
//! its real `top1`/`logits_sha` and carries **no** `logits_deferred=P6-W5`; the judge accepts
//! either an approved+marker skip (the recorded byte-accounting lane) or real logits
//! with `forward_passes=1`, and refuses both at once.
//!
//! # The anchor is basis-aware
//!
//! The anchor assertion used to compare the lane prompt's digest with
//! `mimo26f-e2e-device-forward`'s `logits_sha=46f1ad7d95361ef6`. That is the wrong frame of
//! reference for a host row: the p5d2 rung-context forward is `Model::forward_prefill`
//! (host), and host and device
//! logits are **not** bitwise equal by design -- the MATH-EQ `2e-5` band exists
//! precisely because they differ. The observed lane (`forward_passes=1`,
//! `top1=64 logits_sha=787e2a096e1d68ee` from the host forward vs the recorded device
//! `46f1ad7d95361ef6`) therefore agreed on the **token** and differed on the **digest**, which
//! a digest equality cannot express. [`check_lane_anchor`] is now basis-aware
//! ([`LogitsBasis`]): a host row must be reproduced bitwise by the same host path in-process
//! ([`ForwardEvidence::reference_sha`], printed as `anchor=host-in-process`), and only a device
//! row is anchored to the recorded device fingerprint (`anchor=device-46f1ad7d`). The forward
//! witness line prints `logits_basis=host-prefill|device-forward` and its `anchor=`, so the two
//! bases can never be mistaken for one another; `top1=64` stays the token anchor on both.
//!
//! # The rung streams its host spills
//!
//! The earlier rung materialised the whole `demand` in [`KvHost`] first and spilled at
//! block boundaries. 128K/256K were fine, but the 1M class needs
//! `56 560 189 440 B` (~52.7 GiB) and its lane froze at
//! `leg=p5d2_tier_1048576 phase=begin` with no rung line. The rung now
//! writes every overflow block into a one-block streaming stage through the same
//! `fill_blocks` path, spills it immediately, and verifies the spill against the bytes the
//! stage block had. The spill boundary, the `spills`/`spill_bytes` ledger, the
//! `spilled == host_bytes == spill_bytes` arithmetic and the readback evidence are
//! unchanged.
//!
//! # The device tier is simulated sparsely
//!
//! Streaming was not enough: the first streaming shape still twinned the **whole device tier** in
//! [`HostTwinArena`] (`47 239 357 440 B` for the 1M rung), so the lane froze again at the
//! same 6 762-byte point. The device tier is *simulated*, so it does not
//! need a physical twin at all. [`DeviceSim::Sparse`] keeps only what a rung reads or
//! moves:
//!
//! * the **one-block streaming stage** every block's bytes are written through,
//! * the **last device-resident block**, the `device_row_sha` readback target,
//! * the **real spill payload** ([`TierPlan::host_budget`] bytes, 1M =
//!   `9 320 832 000 B`), which the host tier actually retains,
//!
//! and accounts for the rest of the device tier **arithmetically** only: `resident_blocks`,
//! `block_bytes`, the B7 budgets, and the residency predicate
//! (`block < resident_blocks`, the same predicate [`KvTier`] keeps in its bitmap). The
//! peak is therefore `host_budget + 2 * block_bytes` (`9 334 640 640 B` for the 1M rung,
//! ~8.7 GiB) instead of `tier_budget + 2 * block_bytes`.
//! [`TierOutcome::peak_host_bytes`] is measured from the buffers the rung actually holds
//! (the physical arenas' own block counts plus the tier's retained payload bytes), so a
//! regression to a full device twin reports `peak_host_bytes ~ tier_budget` and is refused
//! by [`check_tier_line`]. [`DeviceSim::Full`] is that earlier whole-tier twin: it is
//! refused **by name** for a 1M-class rung before a byte is allocated, and its rung line is
//! refused by [`check_tier_line`], so the shape that froze two lanes cannot come back as a
//! "measurement".
//!
//! Every byte field the recorded 128K/256K lane carries is unchanged; only
//! [`TierOutcome::peak_host_bytes`] moves (down), and the line states the shape with
//! `device_sim=sparse`. `resident_host_bytes` stays the device tier's **accounted** bytes
//! (`resident_blocks * block_bytes`), not a physically held copy: that is why its value
//! does not change while the allocation does.
//!
//! # The block loop says where it is
//!
//! All three 1M freezes stopped at the same 6 762-byte log point, after
//! `leg=p5d2_tier_1048576 phase=begin` and before any rung line, so the block loop had no
//! visibility inside it. Every rung now prints one flushed `mimo26f-p5d2-progress detail
//! tier=... block=<i>/<blocks> at_ms=... write_ms=... build_ms=... fill_ms=...
//! spill_ms=... resident=... host=...` line every `IG_MIMO26F_P5D2_PROGRESS_BLOCKS` completed
//! blocks (default 256), so a killed run's last line names the exact block it reached.
//! `write_ms` keeps its meaning and is now exactly `build_ms + fill_ms`: payload
//! construction (allocation + pattern fill) is timed apart from the one `fill_blocks` call
//! per block. If no block completes within `IG_MIMO26F_P5D2_STALL_MS` (default 300 000 ms), the
//! rung prints `mimo26f-p5d2-stall detail ... last_stage=build|fill|spill ...` and refuses
//! with `mimo26f-p5d2-budget FAIL reason=stalled-block-loop ...`; a watchdog thread emits the
//! same witness even when the in-flight call has not returned, so a wedged lease is named
//! instead of silent. `0` disables either knob. The progress lines are additive: the rung
//! line keeps every recorded field (the 128K/256K byte fields and `device_row_sha`
//! included), and [`check_tier_line`] refuses a split that does not add up.
//!
//! # The tier step rhythm
//!
//! [`KvTier`] allows **at most one batch between two `refresh()` calls** (its
//! "one batch per step" guard); `refresh()` is the only thing that advances the tier
//! step clock and reopens the batch slot. A rung's spill is exactly one batch, so a rung
//! advances the tier clock exactly once immediately before each spill and issues no
//! other move. The outcome reports `move_batches` and `tier_steps`, which must be equal:
//! one batch per step, one step per batch. The 1024-token gate is the smallest rung with
//! two spills, so a rhythm regression fails the suite instead of the lease.
//!
//! # Named refusals
//!
//! * a tier above [`LADDER_CEILING_TOKENS`] without an approved long lease
//!   ([`LADDER_APPROVAL_ENV`]) -- the 1M claim is refused by name, so the scope stays
//!   honest;
//! * a tier that is not a multiple of 128, is zero, or is below two blocks;
//! * a split the budget cannot place (device/host/total), naming the tier and the numbers;
//! * a rung over its wall budget ([`budget_refusal`]), so a slow rung stops the run instead
//!   of burning the lease.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

use crate::kv::{KvConfig, KvHost};
use crate::kv_ledger::{RankTierBudget, SpillPolicy, TierPlacement};
use crate::kv_tier::{BlockMover, HostTwinArena, KvTier, KvTierConfig};
use crate::kv_tier_1m::{
    one_m_kv_config, OneMCapacity, BLOCK_TOKENS, MLA_LAYERS, ONE_M_TOKENS, TRUNK_LAYERS,
};
use crate::{Error, Result};

/// The accepted interim ceiling of the ladder: 256K tokens (2^18). The 256K -> 1M segment
/// is deferred to Phase 6 and needs explicit human approval (see the module docs).
pub const LADDER_CEILING_TOKENS: u32 = 262_144;

/// The explicit approval switch for a rung above [`LADDER_CEILING_TOKENS`].
pub const LADDER_APPROVAL_ENV: &str = "IG_MIMO26F_P5D2_APPROVED_LONG_LEASE";

/// The ladder's tier list (`--kv-tiers 131072,262144` overrides it).
pub const LADDER_TIERS_ENV: &str = "IG_MIMO26F_P5D2_TIERS";

/// The default ladder: 128K then 256K.
pub const DEFAULT_TIERS: [u32; 2] = [131_072, 262_144];

/// The default per-tier wall budget (10 minutes), the same shape as the e5 legs.
pub const LADDER_TIER_BUDGET_MS: u128 = 600_000;

/// The default ladder total wall budget (25 minutes).
pub const LADDER_TOTAL_BUDGET_MS: u128 = 1_500_000;

/// The explicit opt-in switch for the ladder's real host decode (`0`/`1`, default `0`).
///
/// The rung evidence does not need a prompt forward, and one real 78-layer host decode of
/// the lane prompt is a multi-minute cost that used to run before every rung with no
/// phase line. The forward is therefore opt-in: `0` (the default) prints the explicit
/// `mimo26f-p5d2-forward SKIP reason=forward-disabled switch=IG_MIMO26F_P5D2_FORWARD=0` witness
/// and every rung says `logits_basis=skipped reason=no-forward`.
pub const FORWARD_SWITCH_ENV: &str = "IG_MIMO26F_P5D2_FORWARD";

/// The reason a rung with `logits_basis=skipped` must carry: no forward was requested.
pub const FORWARD_SKIP_REASON: &str = "no-forward";

/// The machine-checkable marker a 1M-class rung carries when its logits are deferred.
///
/// The 3x78-layer host decode currently stalls at `p5d2_forward` (the approved 1M run), so a 1M
/// rung measured with `IG_MIMO26F_P5D2_FORWARD=0` states on its own line that the logits are
/// owed by the efficient rung-context forward (one pass + hidden-state reuse). The
/// marker is admitted only on the 1M class with the approved long lease; every other rung
/// still has to produce the real forward or stay red.
pub const LOGITS_DEFERRED_KEY: &str = "logits_deferred";
pub const LOGITS_DEFERRED_WORK_ITEM: &str = "P6-W5";

/// The number of trunk passes the efficient rung-context forward spends on the scored
/// position: **one**. The earlier per-token path called [`crate::Model::forward_decode`] once per
/// prompt token (3 x 78 layers for the lane prompt); the efficient path runs the trunk once
/// over the whole prompt and reuses the final hidden state / KV for the scored row.
pub const FORWARD_PASSES_ONE: u32 = 1;

/// The rung line's witness that the forward is the one-pass form (`forward_passes=<n>`).
pub const FORWARD_PASSES_KEY: &str = "forward_passes";

/// The rung line's measured trunk-pass clock (`forward_ms=<n>`).
pub const FORWARD_MS_KEY: &str = "forward_ms";

/// The lane prompt the recorded anchor belongs to (`prompt=3,5,7`).
pub const LANE_PROMPT: [u32; 3] = [3, 5, 7];

/// The top-1 the lane prompt must reproduce on **either** basis: the token is the anchor a
/// host forward and a device forward share (they agree on `top1=64` and differ in the digest
/// by design, the MATH-EQ band).
pub const LANE_ANCHOR_TOP1: u32 = 64;

/// The **device** forward's logits fingerprint for the lane prompt
/// (`mimo26f-e2e-device-forward`). It is the anchor of a **device-basis** row only; a host
/// `forward_prefill` row is not bitwise equal to it by design, so a digest comparison cannot
/// express "equal within a band" and must never be the host row's gate.
pub const LANE_ANCHOR_LOGITS_SHA: u64 = 0x46f1_ad7d_9536_1ef6;

/// The `logits_basis=` word of a row produced by the host `Model::forward_prefill` path (the
/// p5d2 rung-context forward). Its anchor is a host row, not [`LANE_ANCHOR_LOGITS_SHA`].
pub const LOGITS_BASIS_HOST_PREFILL: &str = "host-prefill";

/// The `logits_basis=` word of a row produced by the device forward
/// (`mimo26f-e2e-device-forward`). Only this basis is anchored to `device-46f1ad7d`.
pub const LOGITS_BASIS_DEVICE_FORWARD: &str = "device-forward";

/// The `anchor=` word of a host-basis row reproduced bitwise by the same host path in the
/// same process. This is the only host anchor that exists: no host digest was ever recorded.
pub const ANCHOR_HOST_IN_PROCESS: &str = "host-in-process";

/// The `anchor=` word of a device-basis row equal to the recorded device fingerprint.
pub const ANCHOR_DEVICE: &str = "device-46f1ad7d";

/// The `anchor=` word of a row that has no anchor (not the lane prompt, or a device row whose
/// digest is not the recorded one).
pub const ANCHOR_NONE: &str = "none";

/// How often the in-flight forward prints a heartbeat (`IG_MIMO26F_P5D2_FORWARD_PROGRESS_MS`).
/// `0` disables the heartbeat; the begin/end lines stay.
pub const FORWARD_PROGRESS_MS_ENV: &str = "IG_MIMO26F_P5D2_FORWARD_PROGRESS_MS";
pub const FORWARD_PROGRESS_MS_DEFAULT: u128 = 30_000;

/// The class cost of the opt-in forward leg, used to refuse it **before** it starts when
/// the section's remaining budget cannot hold it. The producer's `host_ref` prompt phase
/// (the per-token 78-layer host decode loop) is ~445 s on the node (measured); the guard
/// stays at the measured class cost even though the one-pass form is expected to be cheaper,
/// so it can only refuse a forward that would not fit (a lease pins the real `forward_ms`).
pub const FORWARD_PROJECT_MS: u128 = 450_000;

// ---------------------------------------------------------------------------
// Block-loop instrumentation
// ---------------------------------------------------------------------------
//
// The three 1M freezes all stopped at the same 6 762-byte log point with no line inside
// `run_tier`'s block loop, so the next lease has to say **where**
// the loop is. The loop emits one cheap progress line every N completed blocks, splits the
// write clock into payload construction (`build_ms`) and the `fill_blocks` call (`fill_ms`)
// without changing `write_ms`, and refuses a loop that makes no block progress within
// `IG_MIMO26F_P5D2_STALL_MS` by name (`mimo26f-p5d2-budget FAIL reason=stalled-block-loop`). A
// watchdog thread prints the stall line at the threshold even when the in-flight
// `fill_blocks` call has not returned yet, so a wedged node lease is never silent.

/// How often a rung prints a progress line (`IG_MIMO26F_P5D2_PROGRESS_BLOCKS`, default 256).
/// `0` disables the periodic lines; the stall guard stays on.
pub const PROGRESS_BLOCKS_ENV: &str = "IG_MIMO26F_P5D2_PROGRESS_BLOCKS";
pub const PROGRESS_BLOCKS_DEFAULT: u32 = 256;

/// How long a block may stay incomplete before the rung is refused by name
/// (`IG_MIMO26F_P5D2_STALL_MS`, default 300 000 ms = 5 min). `0` disables the guard.
pub const STALL_MS_ENV: &str = "IG_MIMO26F_P5D2_STALL_MS";
pub const STALL_MS_DEFAULT: u128 = 300_000;

/// The block loop's two knobs, resolved once per rung.
///
/// `from_env` is the production path (the env values above); tests construct the struct
/// directly so no process-global environment is mutated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LoopInstrumentation {
    progress_blocks: u32,
    stall_ms: u128,
}

impl LoopInstrumentation {
    const DEFAULT: Self =
        Self { progress_blocks: PROGRESS_BLOCKS_DEFAULT, stall_ms: STALL_MS_DEFAULT };

    fn from_env() -> Self {
        let progress = std::env::var(PROGRESS_BLOCKS_ENV).ok();
        let stall = std::env::var(STALL_MS_ENV).ok();
        Self::resolve(progress.as_deref(), stall.as_deref())
    }

    /// Resolve the two raw values; a missing or unparsable value is the documented default,
    /// never a silent zero (a typo must not turn the stall guard off).
    fn resolve(progress: Option<&str>, stall: Option<&str>) -> Self {
        let mut resolved = Self::DEFAULT;
        if let Some(value) = progress.and_then(|value| value.trim().parse::<u32>().ok()) {
            resolved.progress_blocks = value;
        }
        if let Some(value) = stall.and_then(|value| value.trim().parse::<u128>().ok()) {
            resolved.stall_ms = value;
        }
        resolved
    }
}

/// The stage of the block loop that was running when the clock was sampled. The names are
/// the `last_stage=` values of the stall line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopStage {
    Build,
    Fill,
    Spill,
}

impl LoopStage {
    fn name(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Fill => "fill",
            Self::Spill => "spill",
        }
    }

    fn code(self) -> u8 {
        match self {
            Self::Build => 0,
            Self::Fill => 1,
            Self::Spill => 2,
        }
    }

    fn from_code(code: u8) -> Self {
        match code {
            1 => Self::Fill,
            2 => Self::Spill,
            _ => Self::Build,
        }
    }
}

/// One progress line's numbers: the completed block count and the cumulative clocks.
///
/// `resident_bytes` is the device tier's **accounted** bytes written so far
/// (`min(completed, resident_blocks) * block_bytes`), `host_bytes` is the bytes spilled so
/// far (`max(0, completed - resident_blocks) * block_bytes`). Both are monotone, cheap
/// arithmetic (no I/O), and at `completed == blocks` they equal the rung line's
/// `resident_host_bytes` / `host_budget`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockProgress {
    tier: u32,
    block: u32,
    blocks: u32,
    at_ms: u128,
    write_ms: u128,
    build_ms: u128,
    fill_ms: u128,
    spill_ms: u128,
    resident_bytes: u64,
    host_bytes: u64,
}

impl BlockProgress {
    fn line(&self) -> String {
        format!(
            "mimo26f-p5d2-progress detail tier={} block={}/{} at_ms={} write_ms={} build_ms={} \
             fill_ms={} spill_ms={} resident={} host={}",
            self.tier,
            self.block,
            self.blocks,
            self.at_ms,
            self.write_ms,
            self.build_ms,
            self.fill_ms,
            self.spill_ms,
            self.resident_bytes,
            self.host_bytes
        )
    }
}

/// The stall witness: it names the in-flight block and the stage the loop was in.
fn stall_line(tier: u32, block: u32, blocks: u32, stage: LoopStage, at_ms: u128) -> String {
    format!(
        "mimo26f-p5d2-stall detail tier={tier} block={block}/{blocks} last_stage={} at_ms={at_ms}",
        stage.name()
    )
}

/// The named refusal body: the producer prefixes it as the `mimo26f-p5d2-budget FAIL` line and
/// carries the same `reason=` into the terminal ladder line.
fn stalled_block_loop_refusal(
    tier: u32,
    block: u32,
    blocks: u32,
    stage: LoopStage,
    at_ms: u128,
    stall_ms: u128,
) -> String {
    format!(
        "stalled-block-loop tier={tier} block={block}/{blocks} last_stage={} at_ms={at_ms} \
         stall_ms={stall_ms}",
        stage.name()
    )
}

/// Where the rung's progress/stall lines go: a flushed stdout line in production, a buffer
/// in the unit tests (the lines are values, not side effects).
trait LadderLog: Send + 'static {
    fn emit(&mut self, line: &str);
}

/// The production sink: one line, then a flush, so a killed run's last line is on disk.
struct StdoutLog;

impl LadderLog for StdoutLog {
    fn emit(&mut self, line: &str) {
        use std::io::Write;
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

/// The shared sink: the loop and the watchdog thread both write through it.
type SharedLog = std::sync::Arc<std::sync::Mutex<Box<dyn LadderLog>>>;

fn log_emit(log: &SharedLog, line: &str) {
    if let Ok(mut sink) = log.lock() {
        sink.emit(line);
    }
}

/// The stall clock shared by the loop and its watchdog thread.
///
/// The loop stores the stage it is about to run and the millisecond of its last completed
/// block; the watchdog samples those atomics. `reported` makes the stall line + the
/// `mimo26f-p5d2-budget FAIL` line appear exactly once, whether the watchdog or the loop
/// notices the threshold first.
struct StallState {
    tier: u32,
    blocks: u32,
    stall_ms: u128,
    start: Instant,
    last_completed_ms: AtomicU64,
    completed: AtomicU32,
    stage: AtomicU8,
    reported: AtomicBool,
    stopped: AtomicBool,
}

impl StallState {
    fn new(tier: u32, blocks: u32, stall_ms: u128) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            tier,
            blocks,
            stall_ms,
            start: Instant::now(),
            last_completed_ms: AtomicU64::new(0),
            completed: AtomicU32::new(0),
            stage: AtomicU8::new(LoopStage::Build.code()),
            reported: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
        })
    }

    fn set_stage(&self, stage: LoopStage) {
        self.stage.store(stage.code(), Ordering::Relaxed);
    }

    /// Mark one block complete. `last_completed_ms` is stored before `completed` so a
    /// watchdog sample can never pair a new count with an old completion time.
    fn mark_completed(&self, block: u32) {
        let now = self.start.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.last_completed_ms.store(now, Ordering::Relaxed);
        self.completed.store(block, Ordering::Relaxed);
    }

    fn idle_ms(&self) -> u128 {
        let now = self.start.elapsed().as_millis();
        now.saturating_sub(self.last_completed_ms.load(Ordering::Relaxed) as u128)
    }

    fn timed_out(&self) -> bool {
        self.stall_ms > 0 && self.idle_ms() >= self.stall_ms
    }

    fn in_flight_block(&self) -> u32 {
        self.completed.load(Ordering::Relaxed).saturating_add(1).min(self.blocks)
    }

    fn stage(&self) -> LoopStage {
        LoopStage::from_code(self.stage.load(Ordering::Relaxed))
    }

    /// Emit the two stall lines once. The caller still returns the named refusal.
    fn report_once(&self, log: &SharedLog) {
        if self.reported.swap(true, Ordering::SeqCst) {
            return;
        }
        let at_ms = self.start.elapsed().as_millis();
        let block = self.in_flight_block();
        let stage = self.stage();
        log_emit(log, &stall_line(self.tier, block, self.blocks, stage, at_ms));
        log_emit(
            log,
            &format!(
                "mimo26f-p5d2-budget FAIL reason={}",
                stalled_block_loop_refusal(
                    self.tier, block, self.blocks, stage, at_ms, self.stall_ms
                )
            ),
        );
    }

    /// The loop's checkpoint: `Some(refusal)` when no block completed within `stall_ms`.
    fn checkpoint(&self, log: &SharedLog) -> Option<Error> {
        if !self.timed_out() {
            return None;
        }
        self.report_once(log);
        let at_ms = self.start.elapsed().as_millis();
        let block = self.in_flight_block();
        Some(named(stalled_block_loop_refusal(
            self.tier,
            block,
            self.blocks,
            self.stage(),
            at_ms,
            self.stall_ms,
        )))
    }
}

/// The watchdog: samples the stall clock even while the loop is inside a call that has not
/// returned, so the threshold produces the named stall line on the log (the loop's own
/// checkpoint refuses the rung as soon as control comes back).
struct StallWatch {
    state: std::sync::Arc<StallState>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl StallWatch {
    fn spawn(state: std::sync::Arc<StallState>, log: SharedLog) -> Self {
        let watch_state = std::sync::Arc::clone(&state);
        let handle = std::thread::spawn(move || {
            let poll_ms = (watch_state.stall_ms / 4).clamp(5, 100) as u64;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(poll_ms));
                if watch_state.stopped.load(Ordering::Relaxed) {
                    break;
                }
                if watch_state.timed_out() {
                    watch_state.report_once(&log);
                }
            }
        });
        Self { state, handle: Some(handle) }
    }
}

impl Drop for StallWatch {
    fn drop(&mut self) {
        self.state.stopped.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn named(message: String) -> Error {
    Error::new(message)
}

/// The [`KvConfig`] of one rung: the real 1M geometry, with `max_tokens` set to the rung.
pub fn tier_kv_config(tokens: u32) -> Result<KvConfig> {
    let mut cfg = one_m_kv_config();
    cfg.max_tokens = tokens;
    cfg.validate()?;
    Ok(cfg)
}

// ---------------------------------------------------------------------------
// One rung's arithmetic
// ---------------------------------------------------------------------------

/// Everything a rung's split is made of. Every field is derived from the B7 geometry, the
/// 1M configuration and the rung's token count; nothing is typed twice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierPlan {
    pub tier: u32,
    /// Whether the approved long lease admitted this rung above the interim ceiling.
    pub approved: bool,
    pub blocks: u32,
    pub resident_blocks: u32,
    pub host_blocks: u32,
    pub layers: u32,
    pub full_layers: u32,
    pub kv_row_bytes: u64,
    pub indexer_row_bytes: u64,
    pub kv_rows: u64,
    pub kv_bytes: u64,
    pub indexer_k_rows: u64,
    pub indexer_bytes: u64,
    pub demand_bytes: u64,
    pub tier_budget: u64,
    pub host_budget: u64,
    pub block_bytes: u64,
}

impl TierPlan {
    /// Derive the rung's split. `approved` admits a rung above the interim ceiling.
    pub fn plan(tokens: u32, approved: bool) -> Result<Self> {
        if tokens == 0 {
            return Err(named("p5d2: a zero-token tier is not a ladder rung".to_string()));
        }
        if !tokens.is_multiple_of(BLOCK_TOKENS) {
            return Err(named(format!(
                "p5d2: tier {tokens} is not a multiple of {BLOCK_TOKENS} tokens (the KV arena \
                 is block-granular, so a partial block cannot be tiered)"
            )));
        }
        if tokens > ONE_M_TOKENS {
            return Err(named(format!(
                "p5d2: tier {tokens} exceeds the 1M ceiling {ONE_M_TOKENS}"
            )));
        }
        if tokens > LADDER_CEILING_TOKENS && !approved {
            return Err(named(format!(
                "p5d2: tier {tokens} is above the {LADDER_CEILING_TOKENS}-token ladder ceiling \
                 (the 256K->1M segment changes the scope and needs an approved long lease: set \
                 {LADDER_APPROVAL_ENV}=1 only after explicit human approval). The rung is \
                 refused by name instead of being run as if it were part of the interim ladder"
            )));
        }
        let cfg = tier_kv_config(tokens)?;
        let one_m = OneMCapacity::from_config(&one_m_kv_config())?;
        let kv_row_bytes =
            (cfg.dtype.k_pass_bytes() + cfg.dtype.mla_scale_bytes() + cfg.dtype.k_rot_bytes())
                as u64;
        let indexer_row_bytes = cfg.dtype.indexer_row_bytes() as u64;
        let per_token = cfg.per_token_bytes().total;
        if kv_row_bytes * MLA_LAYERS as u64 + indexer_row_bytes * cfg.full_layers.len() as u64
            != per_token
        {
            return Err(named(format!(
                "p5d2: the rung geometry does not add up: {MLA_LAYERS} MLA rows of \
                 {kv_row_bytes} B plus {} indexer rows of {indexer_row_bytes} B is not the \
                 {per_token} B per token the arena charges",
                cfg.full_layers.len()
            )));
        }
        let blocks = cfg.blocks_per_request();
        if blocks < 2 {
            return Err(named(format!(
                "p5d2: tier {tokens} is a single block ({blocks}); the 1M device:host ratio \
                 would split it into 0 resident blocks, so a split cannot be exercised"
            )));
        }
        // The 1M configuration's own split (6842 of 8192 blocks), applied to this rung with
        // a floor and never below one block so `RankTierBudget` keeps a real device tier.
        let resident_blocks =
            ((blocks as u64 * one_m.resident_blocks) / one_m.blocks).max(1) as u32;
        if resident_blocks >= blocks {
            return Err(named(format!(
                "p5d2: tier {tokens} has {blocks} block(s) and the ratio leaves \
                 {resident_blocks} resident, so no block spills; the rung would not exercise \
                 the host tier"
            )));
        }
        let host_blocks = blocks - resident_blocks;
        let block_bytes = cfg.block_bytes();
        let kv_rows = tokens as u64 * MLA_LAYERS as u64;
        let kv_bytes = kv_rows * kv_row_bytes;
        let indexer_k_rows = tokens as u64 * cfg.full_layers.len() as u64;
        let indexer_bytes = indexer_k_rows * indexer_row_bytes;
        let demand_bytes = kv_bytes + indexer_bytes;
        let tier_budget = resident_blocks as u64 * block_bytes;
        let host_budget = host_blocks as u64 * block_bytes;
        if tier_budget + host_budget != demand_bytes {
            return Err(named(format!(
                "p5d2: tier {tokens} demand {demand_bytes} B is not the {blocks}-block footprint \
                 {} B (budget device={tier_budget} host={host_budget})",
                blocks as u64 * block_bytes
            )));
        }
        Ok(TierPlan {
            tier: tokens,
            approved,
            blocks,
            resident_blocks,
            host_blocks,
            layers: TRUNK_LAYERS,
            full_layers: cfg.full_layers.len() as u32,
            kv_row_bytes,
            indexer_row_bytes,
            kv_rows,
            kv_bytes,
            indexer_k_rows,
            indexer_bytes,
            demand_bytes,
            tier_budget,
            host_budget,
            block_bytes,
        })
    }

    /// The rung's tier budget, built from the derived device and host caps only.
    pub fn budget(&self) -> Result<RankTierBudget> {
        RankTierBudget::new(self.tier_budget, self.host_budget)
            .map_err(|e| named(format!("p5d2: tier {}: {e}", self.tier)))
    }

    /// Place the rung's bytes through B7's [`RankTierBudget::place`] and require the
    /// placement to be the block split the rung was planned from. The ledger is the
    /// arithmetic authority: a placement that disagrees is a named refusal, never a
    /// warning.
    pub fn place(&self) -> Result<TierPlacement> {
        let budget = self.budget()?;
        let placement = budget
            .place(0, self.kv_bytes, self.indexer_bytes, SpillPolicy::Spill)
            .map_err(|e| named(format!("p5d2: tier {}: {e}", self.tier)))?;
        if placement.device_bytes() != self.tier_budget
            || placement.host_bytes() != self.host_budget
            || placement.spilled_bytes() != self.host_budget
            || placement.total_bytes() != self.demand_bytes
        {
            return Err(named(format!(
                "p5d2: tier {} placed device={} host={} spilled={} total={}, but the block split \
                 is device={} host={} total={}",
                self.tier,
                placement.device_bytes(),
                placement.host_bytes(),
                placement.spilled_bytes(),
                placement.total_bytes(),
                self.tier_budget,
                self.host_budget,
                self.demand_bytes
            )));
        }
        Ok(placement)
    }

    /// The **un-tiered reference** shape: the same 1M rung with every block
    /// resident and no host tier at all.
    ///
    /// The ladder's split is replaced by its own total: `resident_blocks = blocks`,
    /// `host_blocks = 0`, `tier_budget = demand_bytes`, `host_budget = 0`. Everything else
    /// (geometry, row widths, demand) is the same derivation as [`TierPlan::plan`], so the two
    /// arms differ only in placement. A 1M-class plan still needs the approved long lease.
    pub fn all_resident(tokens: u32, approved: bool) -> Result<Self> {
        let mut plan = Self::plan(tokens, approved)?;
        plan.resident_blocks = plan.blocks;
        plan.host_blocks = 0;
        plan.tier_budget = plan.demand_bytes;
        plan.host_budget = 0;
        Ok(plan)
    }

    /// Place the all-resident plan through B7's [`SpillPolicy::Refuse`]: the device tier must
    /// hold the whole demand, so an overflow is refused by name instead of spilled. The
    /// placement is required to be `device == demand`, `host == 0`, `spilled == 0`.
    pub fn place_all_resident(&self) -> Result<TierPlacement> {
        if self.host_blocks != 0 || self.host_budget != 0 || self.tier_budget != self.demand_bytes
        {
            return Err(named(format!(
                "p5d2: tier {} is not the all-resident reference shape (host_blocks={}, \
                 host_budget={}, tier_budget={}, demand={})",
                self.tier, self.host_blocks, self.host_budget, self.tier_budget, self.demand_bytes
            )));
        }
        let budget = RankTierBudget::new(self.tier_budget, 0)
            .map_err(|e| named(format!("p5d2: reference tier {}: {e}", self.tier)))?;
        let placement = budget
            .place(0, self.kv_bytes, self.indexer_bytes, SpillPolicy::Refuse)
            .map_err(|e| named(format!("p5d2: reference tier {}: {e}", self.tier)))?;
        if placement.device_bytes() != self.demand_bytes
            || placement.host_bytes() != 0
            || placement.spilled_bytes() != 0
            || placement.total_bytes() != self.demand_bytes
        {
            return Err(named(format!(
                "p5d2: the all-resident reference placed device={} host={} spilled={} total={}; \
                 the un-tiered shape is device=total={} and zero spill",
                placement.device_bytes(),
                placement.host_bytes(),
                placement.spilled_bytes(),
                placement.total_bytes(),
                self.demand_bytes
            )));
        }
        Ok(placement)
    }
}

/// The ladder's requested tiers plus the approval flag, parsed strictly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LadderConfig {
    tiers: Vec<u32>,
    approved_long_lease: bool,
}

impl LadderConfig {
    /// Parse `131072,262144`. An empty list, a duplicate, a descending pair or a
    /// non-numeric token is a named refusal (the producer never guesses the ladder).
    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_with(text, false)
    }

    pub fn parse_with(text: &str, approved_long_lease: bool) -> Result<Self> {
        let mut tiers = Vec::new();
        for part in text.split(',') {
            let part = part.trim();
            if part.is_empty() {
                return Err(named(format!("p5d2: the tier list {text:?} has an empty entry")));
            }
            let tier = part
                .parse::<u32>()
                .map_err(|_| named(format!("p5d2: the tier {part:?} is not a token count")))?;
            if let Some(&last) = tiers.last() {
                if tier <= last {
                    return Err(named(format!(
                        "p5d2: the tier list {text:?} must be strictly ascending (got {last} then \
                         {tier}); a ladder's slope is only defined on an ascending ladder"
                    )));
                }
            }
            tiers.push(tier);
        }
        if tiers.is_empty() {
            return Err(named("p5d2: the tier list is empty".to_string()));
        }
        Ok(LadderConfig { tiers, approved_long_lease })
    }

    pub fn default_ladder() -> Self {
        LadderConfig { tiers: DEFAULT_TIERS.to_vec(), approved_long_lease: false }
    }

    pub fn tiers(&self) -> &[u32] {
        &self.tiers
    }

    pub fn approved_long_lease(&self) -> bool {
        self.approved_long_lease
    }

    /// Every rung's plan, in ladder order; the first refusal stops the ladder *before*
    /// any lease time is spent.
    pub fn plans(&self) -> Result<Vec<TierPlan>> {
        self.tiers.iter().map(|&t| TierPlan::plan(t, self.approved_long_lease)).collect()
    }
}

// ---------------------------------------------------------------------------
// Forward evidence (the real last-position logits, once per ladder)
// ---------------------------------------------------------------------------

/// Which code path produced a logits row. The two are **not** bitwise equal by design
/// (the MATH-EQ band covers exactly that difference), so a row may only be anchored
/// against a reference produced by its **own** basis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsBasis {
    /// `Model::forward_prefill`, one trunk pass over the prompt (the p5d2 rung-context path).
    HostPrefill,
    /// The device forward (`mimo26f-e2e-device-forward`).
    DeviceForward,
}

impl LogitsBasis {
    /// The value the line prints after `logits_basis=`.
    pub fn name(self) -> &'static str {
        match self {
            LogitsBasis::HostPrefill => LOGITS_BASIS_HOST_PREFILL,
            LogitsBasis::DeviceForward => LOGITS_BASIS_DEVICE_FORWARD,
        }
    }

    /// Whether a row of this basis may be anchored to the recorded **device** fingerprint.
    pub fn is_device(self) -> bool {
        matches!(self, LogitsBasis::DeviceForward)
    }
}

/// The real forward's last-position evidence a rung carries.
///
/// `forward_tokens` is the prompt the forward actually ran, never the rung's token count:
/// the line states which quantity `top1`/`logits_sha` belong to. `forward_passes` is the
/// number of trunk passes spent on the scored position (one for the efficient form), and
/// `forward_ms` is the measured trunk-pass clock.
///
/// `basis` says which code path produced the row, and `reference_sha`/`reference_ms` carry
/// the row the **same** path produced on a second in-process pass. A host row's anchor is
/// that reference (bitwise equality); the device fingerprint is not comparable to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardEvidence {
    pub prompt: Vec<u32>,
    pub top1: u32,
    pub logits_sha: u64,
    pub forward_tokens: u32,
    /// Trunk passes over the prompt; [`FORWARD_PASSES_ONE`] for the efficient form.
    pub forward_passes: u32,
    /// Measured wall clock of the one trunk pass (ms); `0` only in fixture constructors.
    pub forward_ms: u128,
    /// Which code path produced `logits_sha`.
    pub basis: LogitsBasis,
    /// The digest the **same host path** produced on its in-process reference pass, or `None`
    /// when no reference pass ran (a device-basis row, or a non-anchored prompt).
    pub reference_sha: Option<u64>,
    /// Measured clock of the reference pass (ms); `0` when no reference ran.
    pub reference_ms: u128,
}

impl ForwardEvidence {
    /// Fixture constructor: a one-pass host evidence record with no measured clock.
    ///
    /// The production path is [`forward_evidence`], which times the real one-pass forward
    /// and carries that `forward_ms`; this constructor exists for the line/checker tests so
    /// they never pretend to have measured a node.
    pub fn new(prompt: &[u32], top1: u32, logits_sha: u64) -> Result<Self> {
        Self::one_pass(prompt, top1, logits_sha, 0)
    }

    /// The production evidence: one trunk pass, with its measured clock.
    pub fn one_pass(
        prompt: &[u32],
        top1: u32,
        logits_sha: u64,
        forward_ms: u128,
    ) -> Result<Self> {
        if prompt.is_empty() {
            return Err(named("p5d2: the forward prompt is empty".to_string()));
        }
        if logits_sha == 0 {
            return Err(named(
                "p5d2: a zero logits_sha is a placeholder, not evidence".to_string(),
            ));
        }
        Ok(ForwardEvidence {
            prompt: prompt.to_vec(),
            top1,
            logits_sha,
            forward_tokens: prompt.len() as u32,
            forward_passes: FORWARD_PASSES_ONE,
            forward_ms,
            basis: LogitsBasis::HostPrefill,
            reference_sha: None,
            reference_ms: 0,
        })
    }

    /// A **device-basis** row (the `mimo26f-e2e-device-forward` code path).
    pub fn device_forward(prompt: &[u32], top1: u32, logits_sha: u64) -> Result<Self> {
        let mut evidence = Self::one_pass(prompt, top1, logits_sha, 0)?;
        evidence.basis = LogitsBasis::DeviceForward;
        Ok(evidence)
    }

    /// Attach the in-process reference row the same host path produced, with its clock.
    pub fn with_reference(mut self, reference_sha: u64, reference_ms: u128) -> Self {
        self.reference_sha = Some(reference_sha);
        self.reference_ms = reference_ms;
        self
    }

    /// The `anchor=` word this row can honestly claim: `host-in-process` only when the same
    /// host path reproduced the row bitwise, `device-46f1ad7d` only for a device row at the
    /// recorded fingerprint, and `none` otherwise.
    pub fn anchor_name(&self) -> &'static str {
        match self.basis {
            LogitsBasis::HostPrefill => match self.reference_sha {
                Some(reference) if reference == self.logits_sha => ANCHOR_HOST_IN_PROCESS,
                _ => ANCHOR_NONE,
            },
            LogitsBasis::DeviceForward => {
                if self.logits_sha == LANE_ANCHOR_LOGITS_SHA {
                    ANCHOR_DEVICE
                } else {
                    ANCHOR_NONE
                }
            }
        }
    }

    /// The `logits_basis=`/`anchor=` fields of a forward witness line (plus the reference
    /// row's digest and clock when one ran), so no reader can mistake a host row for a device
    /// row or the reverse.
    pub fn anchor_fields(&self) -> String {
        let mut fields =
            format!("logits_basis={} anchor={}", self.basis.name(), self.anchor_name());
        if let Some(reference) = self.reference_sha {
            fields.push_str(&format!(
                " reference_sha={reference:016x} reference_ms={}",
                self.reference_ms
            ));
        }
        fields
    }
}

/// Refuse a lane-prompt forward that does not reproduce its **own** basis's anchor.
///
/// The lane prompt is `prompt=3,5,7`. `top1=64` is the token anchor on both bases. The digest
/// anchor is basis-specific:
///
/// * a **device** row must equal the recorded `mimo26f-e2e-device-forward` fingerprint
///   `46f1ad7d95361ef6` -- it is the same code path, so the digest is comparable;
/// * a **host** row must be reproduced bitwise by the same host path in the same process
///   ([`ForwardEvidence::reference_sha`]). It may **not** be compared to the device digest:
///   host and device logits are not bitwise equal by design, so a digest equality is the
///   wrong gate for it (the defect this replaces: a host `forward_prefill` row with
///   `top1=64` was refused for not matching a device digest).
///
/// Any other prompt is accepted as-is (it has no recorded anchor).
pub fn check_lane_anchor(evidence: &ForwardEvidence) -> Result<()> {
    if evidence.prompt != LANE_PROMPT {
        return Ok(());
    }
    if evidence.top1 != LANE_ANCHOR_TOP1 {
        return Err(named(format!(
            "p5d2: the {} forward on the lane prompt produced top1={} but the recorded token \
             anchor is top1={LANE_ANCHOR_TOP1}; the scored-position logits must be the real \
             lm_head output of the same prompt",
            evidence.basis.name(),
            evidence.top1
        )));
    }
    if evidence.basis.is_device() {
        if evidence.logits_sha != LANE_ANCHOR_LOGITS_SHA {
            return Err(named(format!(
                "p5d2: the device forward on the lane prompt produced logits_sha={:016x} but \
                 the recorded device anchor is logits_sha={LANE_ANCHOR_LOGITS_SHA:016x}; a \
                 device-basis row is the same code path, so its digest must be reproduced \
                 exactly",
                evidence.logits_sha
            )));
        }
        return Ok(());
    }
    match evidence.reference_sha {
        None => Err(named(format!(
            "p5d2: the host forward on the lane prompt produced logits_sha={:016x} with no \
             in-process reference row; a host row is anchored by the same host path \
             reproducing it bitwise (the device digest {LANE_ANCHOR_LOGITS_SHA:016x} is not \
             this basis's anchor: host and device logits are not bitwise equal by design)",
            evidence.logits_sha
        ))),
        Some(reference) if reference != evidence.logits_sha => Err(named(format!(
            "p5d2: the host forward on the lane prompt produced logits_sha={:016x} but the \
             same host path's in-process reference row is logits_sha={reference:016x}; the \
             same code path must reproduce itself bitwise",
            evidence.logits_sha
        ))),
        Some(_) => Ok(()),
    }
}

/// Print one forward-progress line and flush it.
///
/// The 1M lane's apparent freeze was an **unflushed** log, so every
/// heartbeat line here is flushed explicitly: a slow forward is distinguishable from a
/// wedged one by the growing `at_ms`.
fn emit_forward_line(line: &str) {
    use std::io::Write as _;
    println!("{line}");
    let _ = std::io::stdout().flush();
}

fn forward_progress_line(prompt: &[u32], phase: &str, at_ms: u128) -> String {
    format!(
        "mimo26f-p5d2-forward-progress detail phase={phase} prompt={} forward_tokens={} \
         layers={TRUNK_LAYERS} forward_passes={FORWARD_PASSES_ONE} at_ms={at_ms} judge=none",
        prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","),
        prompt.len()
    )
}

/// Resolve the heartbeat interval; an unparsable value is a named refusal.
fn forward_progress_ms() -> Result<u128> {
    let raw = std::env::var(FORWARD_PROGRESS_MS_ENV).ok();
    resolve_forward_progress(raw.as_deref())
}

/// The pure resolver behind [`forward_progress_ms`] (tests never mutate the process env).
fn resolve_forward_progress(raw: Option<&str>) -> Result<u128> {
    match raw {
        Some(text) => text.trim().parse::<u128>().map_err(|_| {
            named(format!(
                "p5d2: {FORWARD_PROGRESS_MS_ENV}={text:?} is not a millisecond count"
            ))
        }),
        None => Ok(FORWARD_PROGRESS_MS_DEFAULT),
    }
}

/// The forward's heartbeat: a `begin` line, periodic `running` lines from a watchdog thread,
/// and one `end` line when the pass returns (or fails). The thread is joined on drop.
struct ForwardProgress {
    stop: std::sync::Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
    prompt: Vec<u32>,
    started: Instant,
}

impl ForwardProgress {
    fn start(prompt: &[u32], interval_ms: u128) -> Self {
        let started = Instant::now();
        emit_forward_line(&forward_progress_line(prompt, "begin", 0));
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let handle = if interval_ms == 0 {
            None
        } else {
            let flag = stop.clone();
            let prompt = prompt.to_vec();
            Some(std::thread::spawn(move || {
                // Sleep in small slices so the stop flag is honoured promptly even when the
                // configured interval is minutes.
                let slice = std::time::Duration::from_millis(250);
                let mut waited = 0u128;
                while !flag.load(Ordering::Relaxed) {
                    std::thread::sleep(slice);
                    waited += slice.as_millis();
                    if waited >= interval_ms {
                        waited = 0;
                        emit_forward_line(&forward_progress_line(
                            &prompt,
                            "running",
                            started.elapsed().as_millis(),
                        ));
                    }
                }
            }))
        };
        ForwardProgress { stop, handle, prompt: prompt.to_vec(), started }
    }

    fn finish(mut self) {
        self.stop_and_join();
        let at_ms = self.started.elapsed().as_millis();
        emit_forward_line(&forward_progress_line(&self.prompt, "end", at_ms));
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ForwardProgress {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// Run the real one-pass decode for `prompt` and return the scored (last) position's logits
/// evidence. One call per ladder (the prompt is the same on every rung, which the line
/// states with `logits_basis=prompt-host-decode`).
///
/// # One pass, not one walk per token
///
/// The earlier body called [`crate::Model::forward_decode`] once per prompt token: for the
/// lane prompt that is `3 x 78` layer walks, and the approved 1M lane never
/// returned from it. [`crate::Model::forward_prefill`] instead walks the 78 layers **once**
/// over the packed prompt rows (`S = prompt.len()`), writes each row's KV in that pass, and
/// runs `lm_head` only on the last row: the scored position reuses the hidden state the
/// pass just produced. `S == 1` routes to the decode step, so that case is still one pass.
///
/// The returned logits are the real `lm_head` output; [`check_lane_anchor`] is the producer's
/// anchor assertion for the lane prompt, and the heartbeat lines make a slow pass visible.
///
/// # The host basis is anchored against itself
///
/// For the lane prompt the same host path runs a **second** pass and its row is attached as
/// [`ForwardEvidence::reference_sha`], so the host anchor is "the same code path reproduced the
/// row bitwise", never "the row equals the device digest". That costs one extra trunk pass on
/// the lane prompt only (the reference clock is reported as `reference_ms`); every other prompt
/// skips it because it has no anchor. The second pass reuses the attached request and rewrites
/// the same KV positions with the same inputs, which is exactly the reproduction being claimed.
pub fn forward_evidence(model: &mut crate::Model, prompt: &[u32]) -> Result<ForwardEvidence> {
    if prompt.is_empty() {
        return Err(named("p5d2: the forward prompt is empty".to_string()));
    }
    // The arena is sized from the model's own KV geometry and the prompt, not from the 1M
    // tier: the forward only addresses positions `0..prompt.len()`. One block covers the
    // lane prompt; the 1M tier's arena size has nothing to do with the scored row.
    let cfg = model
        .kv_config(
            crate::kv::KvDtype::Bf16,
            (prompt.len() as u32).max(crate::forward::E2_BLOCK_TOKENS),
            crate::forward::E2_BLOCK_TOKENS,
        )
        .map_err(|e| named(format!("p5d2: forward kv config: {e}")))?;
    let kv = KvHost::with_blocks(cfg, 1).map_err(|e| named(format!("p5d2: host kv: {e}")))?;
    model
        .init_decode(kv)
        .map_err(|e| named(format!("p5d2: init_decode: {e}")))?;
    let req = model
        .attach_request(vec![0])
        .map_err(|e| named(format!("p5d2: attach_request: {e}")))?;
    let interval = forward_progress_ms()?;
    let progress = ForwardProgress::start(prompt, interval);
    let pass_clock = Instant::now();
    let logits = host_prefill_logits(model, req, prompt)?;
    let forward_ms = pass_clock.elapsed().as_millis();
    progress.finish();
    let top1 = crate::sampling::argmax(&logits).map_err(|e| named(format!("p5d2: argmax: {e}")))?;
    let mut evidence = ForwardEvidence::one_pass(prompt, top1, logits_row_sha(&logits), forward_ms)?;
    // The lane prompt has no recorded **host** anchor: the recorded digest belongs to the
    // device forward, and a host row is not bitwise equal to it by design. The honest host
    // anchor is the same host path reproducing its own row bitwise in this process, so the
    // reference pass runs only where it is the anchor (the lane prompt) and costs one more
    // trunk pass there. Any other prompt has no anchor, so it spends nothing extra.
    if prompt == LANE_PROMPT {
        let reference_clock = Instant::now();
        let reference = host_prefill_logits(model, req, prompt)?;
        evidence = evidence.with_reference(
            logits_row_sha(&reference),
            reference_clock.elapsed().as_millis(),
        );
    }
    Ok(evidence)
}

/// One `Model::forward_prefill` pass over `prompt` on the already-attached `req`, returning the
/// scored (last) position's logits. This is the **same** call the reference pass repeats, so a
/// host anchor compares one code path with itself rather than with a device row.
fn host_prefill_logits(model: &mut crate::Model, req: u32, prompt: &[u32]) -> Result<Vec<f32>> {
    let mut out = model.forward_prefill(&[crate::forward::PrefillSeq {
        request: req,
        tokens: prompt,
        pos: 0,
    }]);
    out.as_mut()
        .map_err(|e| named(format!("p5d2: one-pass prefill: {e}")))?
        .pop()
        .ok_or_else(|| named("p5d2: the one-pass prefill returned no logits".to_string()))
}

/// FNV-1a over a logits row's little-endian `f32` bytes (the digest the evidence lines print).
pub fn logits_row_sha(logits: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fnv1a64(&bytes)
}

/// FNV-1a over the logits' little-endian `f32` bytes (the same hash family the producer's
/// other evidence lines use).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------------------
// The 1M-context greedy comparison
// ---------------------------------------------------------------------------
//
// Item 3 asks for the tiered 1M placement (6842 resident + 1350 host-spilled blocks) and an
// **un-tiered** reference (all 8192 blocks resident, no spill) to be driven over the same 1M
// context in one process/lease, and for the greedy tokens of the two arms to be compared step
// by step for a bounded number of decode steps.
//
// # Why every run is bounded, and what the reference arm is
//
// A full 1M greedy sweep is enormous, so the comparison is a bounded walk
// ([`GREEDY_STEPS_DEFAULT`] steps, `IG_MIMO26F_P5D2_GREEDY_STEPS`). The reference arm is the same
// ladder rung with **all blocks resident**: `host_blocks=0`, a device tier budget equal to the
// full 1M demand, and B7's `SpillPolicy::Refuse` so a placement that would spill is refused
// by name. It is simulated sparsely like the tiered arm (`DeviceSim::Sparse`): the accounted
// device tier is `demand_bytes` (56.5 GB for 1M) but only the block the walk reads is
// physical, so the reference needs no ~52.7 GiB allocation.
//
// # The seam (and its honest boundary)
//
// Neither arm runs a model forward. A real 1M-context prefill/decode of the checkpoint is far
// outside a lane's few-minute budget and is owed by the separate item 2 forward work; what
// item 3 can isolate here is the **placement**: a decode that reads the 1M context's KV
// through the tier must see exactly the bytes an all-resident reference sees, token after
// token. [`seam_logits`] is a documented, deterministic head over the bytes read through the
// placement (an FNV-1a-seeded 256-way argmax), so a lost/half-filled block changes the token
// stream while a byte-exact placement reproduces it. The evidence line therefore says
// `basis=kv-readback-seam` and `tiered_forward_passes=0 ref_forward_passes=0`; it can never
// be read as a model-logits comparison. The judge (`G-E5-21`) recomputes `identical` from the
// two id lists instead of trusting the claim.
//
// # What the walk actually reads
//
// The context's last block (`blocks - 1`) is the block a decode step's nearest position lives
// in. In the tiered arm it is **host-spilled** (blocks 6842..8191 are), so every step fills it
// back through the tier's `move_to_device`, reads one position's 98 rows through the same row
// geometry a forward uses, and re-spills it through `move_to_host`; the reference arm reads
// the same block directly because all 8192 blocks are resident. The arm line carries the
// split, the fill/spill counts and the readback hash so a walk that never touched the host
// tier is visible.

/// How many greedy steps the 1M comparison walks (`IG_MIMO26F_P5D2_GREEDY_STEPS`, default 8).
pub const GREEDY_STEPS_ENV: &str = "IG_MIMO26F_P5D2_GREEDY_STEPS";
pub const GREEDY_STEPS_DEFAULT: u32 = 8;
/// The cap: the seam head is a small deterministic function, but the line carries both id
/// lists, so the walk is capped to keep the evidence line addressable.
pub const GREEDY_STEPS_MAX: u32 = 64;

/// The seam head's width. It is a seam, not the model vocabulary: the line says so.
pub const GREEDY_SEAM_VOCAB: usize = 256;

/// The evidence-line prefixes (the judge keys on the whole line).
pub const GREEDY_EQUIV_PREFIX: &str = "mimo26f-p5d2-greedy-equiv detail ";
pub const GREEDY_ARM_PREFIX: &str = "mimo26f-p5d2-greedy-arm detail ";

/// Resolve `IG_MIMO26F_P5D2_GREEDY_STEPS`; the pure resolver behind
/// [`greedy_steps_from_env`] so tests never mutate the process environment.
pub fn resolve_greedy_steps(raw: Option<&str>) -> Result<u32> {
    let steps = match raw {
        Some(text) => text.trim().parse::<u32>().map_err(|_| {
            named(format!(
                "p5d2: {GREEDY_STEPS_ENV}={text:?} is not a decode-step count"
            ))
        })?,
        None => GREEDY_STEPS_DEFAULT,
    };
    if steps == 0 {
        return Err(named(format!(
            "p5d2: {GREEDY_STEPS_ENV}=0 asks for no comparison; item 3 needs at least one \
             greedy token on each arm"
        )));
    }
    if steps > GREEDY_STEPS_MAX {
        return Err(named(format!(
            "p5d2: {GREEDY_STEPS_ENV}={steps} is above the {GREEDY_STEPS_MAX}-step cap; the \
             1M comparison is bounded on purpose (a full 1M greedy sweep is enormous)"
        )));
    }
    Ok(steps)
}

/// The production resolver: the env value, or the default when unset.
pub fn greedy_steps_from_env() -> Result<u32> {
    resolve_greedy_steps(std::env::var(GREEDY_STEPS_ENV).ok().as_deref())
}

/// Which arm a [`GreedyWalk`] belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GreedyArm {
    /// The ladder's tiered placement (resident + host-spilled blocks).
    Tiered,
    /// The un-tiered reference: all blocks resident, `SpillPolicy::Refuse`, no spill.
    Reference,
}

impl GreedyArm {
    pub fn name(self) -> &'static str {
        match self {
            GreedyArm::Tiered => "tiered",
            GreedyArm::Reference => "reference",
        }
    }

    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "tiered" => Ok(GreedyArm::Tiered),
            "reference" => Ok(GreedyArm::Reference),
            other => Err(named(format!(
                "p5d2: the greedy arm line's arm={other} is neither `tiered` nor `reference`"
            ))),
        }
    }
}

/// One round of the seam mixer (a 64-bit finalizer; deterministic on every platform).
fn seam_mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The seam head: a deterministic 256-way logit vector over `(row_sha, step, previous)`.
///
/// This is **not** the model's `lm_head`: it is the documented stand-in that lets item 3
/// compare a **decode that reads the 1M context through the placement** without paying for a
/// 1M-context forward. The scored row's bytes are the input; a placement that loses or
/// truncates the row's bytes produces a different vector (and therefore a different token).
pub fn seam_logits(row_sha: u64, step: u32, previous: u32) -> Vec<f32> {
    let mut x = row_sha
        ^ (step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (previous as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let mut out = Vec::with_capacity(GREEDY_SEAM_VOCAB);
    for _ in 0..GREEDY_SEAM_VOCAB {
        x = seam_mix(x);
        // 24 high bits -> [0, 1); finite, platform-independent, and never a tie in practice
        // (the argmax keeps the first index on an exact tie).
        out.push(((x >> 40) as f32) * (1.0 / 16_777_216.0));
    }
    out
}

/// The seam's greedy token and its FNV-1a logits fingerprint for one step.
pub fn seam_token(row_sha: u64, step: u32, previous: u32) -> (u32, u64) {
    let logits = seam_logits(row_sha, step, previous);
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &value) in logits.iter().enumerate() {
        if value > best_value {
            best_value = value;
            best = i;
        }
    }
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in &logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    (best as u32, fnv1a64(&bytes))
}

/// The FNV-1a 64 of a token list's comma-separated text (the `ids_sha` both lines carry).
pub fn greedy_ids_sha(ids: &[u32]) -> u64 {
    fnv1a64(ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",").as_bytes())
}

fn greedy_ids_csv(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn parse_id_list(text: &str) -> Result<Vec<u32>> {
    let mut out = Vec::new();
    for part in text.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(named(format!("p5d2: the id list {text:?} has an empty entry")));
        }
        out.push(
            part.parse::<u32>()
                .map_err(|_| named(format!("p5d2: the id {part:?} is not a token id")))?,
        );
    }
    Ok(out)
}

/// One arm's bounded greedy walk over the 1M context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreedyWalk {
    pub arm: GreedyArm,
    pub tier: u32,
    pub steps: u32,
    pub ids: Vec<u32>,
    /// The FNV-1a hash of the 98 row bytes read at each step (the scored context row).
    pub row_shas: Vec<u64>,
    /// The seam logits fingerprint of each step.
    pub logits_shas: Vec<u64>,
    /// Host -> device fills the walk issued (the tiered arm's decode fill-back).
    pub fill_backs: u64,
    /// Device -> host re-spills the walk issued to restore the placement after each read.
    pub re_spills: u64,
    pub ms: u128,
}

impl GreedyWalk {
    /// The walk's own token-list fingerprint.
    pub fn ids_sha(&self) -> u64 {
        greedy_ids_sha(&self.ids)
    }

    /// The FNV-1a over every step's logits fingerprint, in order.
    pub fn logits_sha(&self) -> u64 {
        let mut bytes = Vec::with_capacity(self.logits_shas.len() * 8);
        for sha in &self.logits_shas {
            bytes.extend_from_slice(&sha.to_le_bytes());
        }
        fnv1a64(&bytes)
    }

    /// The FNV-1a over every step's readback rows, in order.
    pub fn readback_sha(&self) -> u64 {
        let mut bytes = Vec::with_capacity(self.row_shas.len() * 8);
        for sha in &self.row_shas {
            bytes.extend_from_slice(&sha.to_le_bytes());
        }
        fnv1a64(&bytes)
    }

    /// The judged one-arm line. The split is the arm's own plan: the reference says
    /// `host_blocks=0 spills=0`, the tiered arm says the ladder's 1350 spills.
    pub fn arm_line(&self, plan: &TierPlan) -> String {
        let (spills, spill_bytes) = match self.arm {
            GreedyArm::Tiered => (plan.host_blocks as u64, plan.host_budget),
            GreedyArm::Reference => (0u64, 0u64),
        };
        format!(
            "{GREEDY_ARM_PREFIX}arm={} tier={} steps={} blocks={} resident_blocks={} \
             host_blocks={} demand_bytes={} tier_budget={} host_budget={} spills={} \
             spill_bytes={} fill_backs={} re_spills={} readback_block={} ids={} \
             ids_sha={:016x} logits_sha={:016x} readback_sha={:016x} walk_ms={} \
             device_sim={} judge=fit",
            self.arm.name(),
            self.tier,
            self.steps,
            plan.blocks,
            plan.resident_blocks,
            plan.host_blocks,
            plan.demand_bytes,
            plan.tier_budget,
            plan.host_budget,
            spills,
            spill_bytes,
            self.fill_backs,
            self.re_spills,
            plan.blocks.saturating_sub(1),
            greedy_ids_csv(&self.ids),
            self.ids_sha(),
            self.logits_sha(),
            self.readback_sha(),
            self.ms,
            DeviceSim::PRODUCTION.name()
        )
    }
}

/// The two-arm comparison: everything the `mimo26f-p5d2-greedy-equiv` line states.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GreedyEvidence {
    pub tiered: GreedyWalk,
    pub reference: GreedyWalk,
    pub tier: u32,
    pub job: String,
    pub weights_sha: String,
    pub same_lease: bool,
}

impl GreedyEvidence {
    /// Pair the two arms. Both arms must describe the same context and step count; a mismatch
    /// is refused by name instead of being compared as if it were one walk.
    pub fn compare(
        tiered: GreedyWalk,
        reference: GreedyWalk,
        job: String,
        weights_sha: String,
        same_lease: bool,
    ) -> Result<Self> {
        if tiered.arm != GreedyArm::Tiered || reference.arm != GreedyArm::Reference {
            return Err(named(format!(
                "p5d2: the greedy comparison got arms {} and {}; it compares a tiered walk \
                 against a reference walk",
                tiered.arm.name(),
                reference.arm.name()
            )));
        }
        if tiered.tier != reference.tier || tiered.steps != reference.steps {
            return Err(named(format!(
                "p5d2: the greedy arms describe different contexts (tier {} / {} steps vs tier \
                 {} / {} steps)",
                tiered.tier, tiered.steps, reference.tier, reference.steps
            )));
        }
        if tiered.steps == 0 {
            return Err(named("p5d2: a zero-step greedy comparison is not evidence".to_string()));
        }
        Ok(GreedyEvidence { tier: tiered.tier, tiered, reference, job, weights_sha, same_lease })
    }

    /// The first differing token index, or `None` when the lists are element-wise equal.
    pub fn first_diff(&self) -> Option<usize> {
        let common = self.tiered.ids.len().min(self.reference.ids.len());
        for i in 0..common {
            if self.tiered.ids[i] != self.reference.ids[i] {
                return Some(i);
            }
        }
        if self.tiered.ids.len() != self.reference.ids.len() {
            Some(common)
        } else {
            None
        }
    }

    /// The first step whose seam logits fingerprint differs, or `None`.
    pub fn logits_first_diff(&self) -> Option<usize> {
        let common = self.tiered.logits_shas.len().min(self.reference.logits_shas.len());
        for i in 0..common {
            if self.tiered.logits_shas[i] != self.reference.logits_shas[i] {
                return Some(i);
            }
        }
        if self.tiered.logits_shas.len() != self.reference.logits_shas.len() {
            Some(common)
        } else {
            None
        }
    }

    pub fn identical(&self) -> bool {
        self.first_diff().is_none()
    }

    /// The judged comparison line. `judge=fit` only when the ids really match; a mismatch
    /// prints `judge=mismatch` and names the first difference (never a silent `yes`).
    pub fn line(&self) -> String {
        let first_diff = match self.first_diff() {
            None => "none".to_string(),
            Some(i) => i.to_string(),
        };
        let logits_diff = match self.logits_first_diff() {
            None => "none".to_string(),
            Some(i) => i.to_string(),
        };
        format!(
            "{GREEDY_EQUIV_PREFIX}tier={} tokens={} tiered_ids={} ref_ids={} \
             tiered_ids_sha={:016x} ref_ids_sha={:016x} identical={} first_diff={} \
             tiered_forward_passes=0 ref_forward_passes=0 tiered_logits_sha={:016x} \
             ref_logits_sha={:016x} logits_sha_diff={} basis=kv-readback-seam \
             same_lease={} job={} weights_sha={} judge={}",
            self.tier,
            self.tiered.steps,
            greedy_ids_csv(&self.tiered.ids),
            greedy_ids_csv(&self.reference.ids),
            self.tiered.ids_sha(),
            self.reference.ids_sha(),
            if self.identical() { "yes" } else { "no" },
            first_diff,
            self.tiered.logits_sha(),
            self.reference.logits_sha(),
            logits_diff,
            if self.same_lease { "yes" } else { "no" },
            self.job,
            self.weights_sha,
            if self.identical() { "fit" } else { "mismatch" }
        )
    }
}

/// A comparison line that was recomputed and accepted (the producer-side mirror of the
/// judge).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedGreedy {
    pub tier: u32,
    pub tokens: u32,
}

/// Recompute a `mimo26f-p5d2-greedy-equiv` line and refuse it unless the two id lists really
/// match and every declared field agrees with them. `identical=yes` is never trusted: the
/// lists are the authority.
pub fn check_greedy_line(line: &str) -> Result<CheckedGreedy> {
    if !line.starts_with(GREEDY_EQUIV_PREFIX) {
        return Err(named(format!("p5d2: not a `{GREEDY_EQUIV_PREFIX}` line: {line}")));
    }
    let fields = parse_fields(line);
    if field(&fields, "judge")? != "fit" {
        return Err(named(format!(
            "p5d2: the greedy comparison line's judge={} is not `fit`",
            field(&fields, "judge")?
        )));
    }
    let tier = number(&fields, "tier")?;
    if tier != ONE_M_TOKENS as u64 {
        return Err(named(format!(
            "p5d2: the greedy comparison line's tier={tier} is not the 1M context \
             ({ONE_M_TOKENS}); item 3 is the 1M rung"
        )));
    }
    let tokens = number(&fields, "tokens")?;
    if tokens < 1 || tokens > GREEDY_STEPS_MAX as u64 {
        return Err(named(format!(
            "p5d2: the greedy comparison line's tokens={tokens} is outside 1..={GREEDY_STEPS_MAX}"
        )));
    }
    let tiered = parse_id_list(&field(&fields, "tiered_ids")?)?;
    let reference = parse_id_list(&field(&fields, "ref_ids")?)?;
    if tiered.len() as u64 != tokens || reference.len() as u64 != tokens {
        return Err(named(format!(
            "p5d2: the greedy comparison line claims tokens={tokens} but the lists carry {} and \
             {} ids",
            tiered.len(),
            reference.len()
        )));
    }
    let first = tiered
        .iter()
        .zip(reference.iter())
        .position(|(a, b)| a != b)
        .unwrap_or(tiered.len());
    let identical = first == tiered.len() && tiered.len() == reference.len();
    if !identical {
        return Err(named(format!(
            "p5d2: the greedy comparison line's arms differ at token {first} (tiered={} \
             ref={}); item 3 requires element-wise identity and the line may not claim fit",
            tiered.get(first).copied().unwrap_or(u32::MAX),
            reference.get(first).copied().unwrap_or(u32::MAX)
        )));
    }
    if field(&fields, "identical")? != "yes" {
        return Err(named(format!(
            "p5d2: the greedy comparison line's lists are equal but identical={}",
            field(&fields, "identical")?
        )));
    }
    if field(&fields, "first_diff")? != "none" {
        return Err(named(format!(
            "p5d2: the greedy comparison line's lists are equal but first_diff={}",
            field(&fields, "first_diff")?
        )));
    }
    let tiered_ids_sha = hex_number(&fields, "tiered_ids_sha")?;
    let ref_ids_sha = hex_number(&fields, "ref_ids_sha")?;
    if tiered_ids_sha != greedy_ids_sha(&tiered) || ref_ids_sha != greedy_ids_sha(&reference) {
        return Err(named(
            "p5d2: the greedy comparison line's ids_sha does not match its own id lists"
                .to_string(),
        ));
    }
    if tiered_ids_sha != ref_ids_sha {
        return Err(named(format!(
            "p5d2: the greedy comparison line's ids_sha differ ({tiered_ids_sha:016x} vs \
             {ref_ids_sha:016x}) while the lists are claimed equal"
        )));
    }
    if number(&fields, "tiered_forward_passes")? != 0
        || number(&fields, "ref_forward_passes")? != 0
    {
        return Err(named(
            "p5d2: the greedy comparison line claims a model forward pass; item 3's arms run \
             the sparse placement and a documented readback seam, no trunk forward"
                .to_string(),
        ));
    }
    if field(&fields, "basis")? != "kv-readback-seam" {
        return Err(named(format!(
            "p5d2: the greedy comparison line's basis={} is not `kv-readback-seam`; the seam is \
             the only token source these arms have",
            field(&fields, "basis")?
        )));
    }
    let tiered_logits = hex_number(&fields, "tiered_logits_sha")?;
    let ref_logits = hex_number(&fields, "ref_logits_sha")?;
    if tiered_logits == 0 || tiered_logits != ref_logits {
        return Err(named(format!(
            "p5d2: the greedy comparison line's logits fingerprints are {tiered_logits:016x} / \
             {ref_logits:016x}; a zero or differing value cannot carry fit"
        )));
    }
    if field(&fields, "logits_sha_diff")? != "none" {
        return Err(named(
            "p5d2: the greedy comparison line declares a logits difference while its ids match"
                .to_string(),
        ));
    }
    match field(&fields, "same_lease")?.as_str() {
        "yes" | "no" => {}
        other => {
            return Err(named(format!(
                "p5d2: the greedy comparison line's same_lease={other} is not `yes` or `no`"
            )));
        }
    }
    let job = field(&fields, "job")?;
    if job.is_empty() {
        return Err(named("p5d2: the greedy comparison line carries no job".to_string()));
    }
    let weights = field(&fields, "weights_sha")?;
    if weights.len() != 16 || !weights.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(named(format!(
            "p5d2: the greedy comparison line's weights_sha={weights} is not 16 hex digits"
        )));
    }
    if u64::from_str_radix(&weights, 16).unwrap_or(0) == 0 {
        return Err(named(
            "p5d2: the greedy comparison line's weights_sha is zero (a placeholder)".to_string(),
        ));
    }
    Ok(CheckedGreedy { tier: tier as u32, tokens: tokens as u32 })
}

// ---------------------------------------------------------------------------
// The rung
// ---------------------------------------------------------------------------

/// How a rung represents its **device tier**.
///
/// The rung has no device: the device tier is simulated. [`DeviceSim::Sparse`] is the
/// production shape. It accounts for `resident_blocks * block_bytes` arithmetically and
/// keeps only the three things a rung actually reads or moves: the one-block streaming
/// stage every block's bytes are written through, the **last** device-resident block (the
/// `device_row_sha` readback target), and the real spill payload the host tier retains.
///
/// [`DeviceSim::Full`] is the earlier whole-tier twin (`resident_blocks` physical blocks).
/// It exists only so the refused shape is a **construction** rather than a claim: a 1M-class
/// rung is refused by name before one byte is allocated, and a full twin's rung line is
/// refused by [`check_tier_line`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DeviceSim {
    /// Account the device tier; allocate the stage, the last resident block and the spill.
    Sparse,
    /// Twin the whole device tier in host memory (the earlier shape). Refused for a 1M-class rung.
    Full,
}

impl DeviceSim {
    /// The field name the rung line witnesses the shape with.
    pub const FIELD: &str = "device_sim";

    /// The production shape [`run_tier`] always uses.
    pub const PRODUCTION: DeviceSim = DeviceSim::Sparse;

    /// The witness value the line carries.
    pub fn name(self) -> &'static str {
        match self {
            DeviceSim::Sparse => "sparse",
            DeviceSim::Full => "full",
        }
    }

    /// The parse of a `device_sim=` value; a shape that is neither is a named refusal.
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "sparse" => Ok(DeviceSim::Sparse),
            "full" => Ok(DeviceSim::Full),
            other => Err(named(format!(
                "p5d2: the rung line's {}=`{other}` is neither `sparse` nor `full`",
                DeviceSim::FIELD
            ))),
        }
    }

    /// Physical device-tier bytes this shape allocates.
    ///
    /// Sparse holds one block (the last resident block); full holds the whole tier.
    pub fn device_physical_bytes(self, plan: &TierPlan) -> u64 {
        match self {
            DeviceSim::Sparse => plan.block_bytes,
            DeviceSim::Full => plan.tier_budget,
        }
    }

    /// The peak the shape is allowed to report.
    ///
    /// Sparse: the real spill payload plus the one-block stage and the last resident block.
    /// Full: the whole-tier bound, kept so a report can name what was removed; no full line is
    /// accepted by [`check_tier_line`].
    pub fn peak_bound(self, plan: &TierPlan) -> u64 {
        match self {
            DeviceSim::Sparse => plan.host_budget + 2 * plan.block_bytes,
            DeviceSim::Full => plan.tier_budget + 2 * plan.block_bytes,
        }
    }

    /// The named refusal of a full device twin.
    ///
    /// The 1M class gets the historical text (the shape that froze two lanes); every other
    /// tier states that the producer has no full path at all.
    pub fn refusal(self, tier: u32) -> Error {
        if tier > LADDER_CEILING_TOKENS {
            named(format!(
                "p5d2: tier {tier} is 1M-class and may only be simulated sparsely \
                 ({}=sparse): a full device twin allocates the whole tier and is the shape that \
                 froze both 1M lanes, while the sparse twin keeps the last \
                 resident block plus the real spill payload",
                DeviceSim::FIELD
            ))
        } else {
            named(format!(
                "p5d2: tier {tier} was planned with a full device twin ({}=full); the producer \
                 only has the sparse simulation, which accounts for the device tier instead of \
                 allocating it",
                DeviceSim::FIELD
            ))
        }
    }
}

/// What one rung observed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TierOutcome {
    pub plan: TierPlan,
    pub ms: u128,
    pub spills: u64,
    pub spill_bytes: u64,
    /// The first block the rung spilled: the device tier's block boundary.
    pub first_spilled_block: Option<u32>,
    /// Move batches the rung issued (one per spilled block).
    pub move_batches: u64,
    /// Tier step advances the rung made; must equal `move_batches`.
    pub tier_steps: u64,
    /// Packed MLA rows written: one per position per trunk layer (`tokens x 78`).
    pub mla_rows_written: u64,
    /// Full-layer indexer-K rows written (`tokens x full_layers`).
    pub indexer_k_rows_written: u64,
    /// Block-granular write calls the rung issued (one `fill_blocks` call per block).
    pub write_calls: u64,
    /// Write calls per block (the batching witness: 1 means the bulk path is in use).
    pub calls_per_block: u64,
    /// Wall clock spent writing block payloads (pattern generation + `fill_blocks`). It is
    /// the sum of [`TierOutcome::build_ms`] and [`TierOutcome::fill_ms`], so every existing
    /// `write_ms` gate keeps its meaning.
    pub write_ms: u128,
    /// Wall clock spent constructing the block payload (allocation + pattern fill).
    pub build_ms: u128,
    /// Wall clock spent inside the one block-granular `fill_blocks` call per block.
    pub fill_ms: u128,
    /// Wall clock spent hashing and spilling overflow blocks.
    pub spill_ms: u128,
    /// Wall clock spent re-reading the last device-resident row and the spilled block.
    pub readback_ms: u128,
    /// The device tier's **accounted** bytes for the whole run:
    /// `resident_blocks * block_bytes`. The sparse shape accounts them without allocating
    /// them (only the last resident block is physical), so the field keeps the earlier
    /// value while [`TierOutcome::peak_host_bytes`] no longer contains it.
    pub resident_host_bytes: u64,
    /// The high-water mark of the host bytes the rung **physically** held: the real spill
    /// payload the host tier retains ([`TierPlan::host_budget`]), the one-block streaming
    /// stage, the last device-resident block, and the one block being built. Measured from
    /// the arenas' own block counts plus the tier's retained payload bytes, never derived
    /// from `demand_bytes`. The sparse bound is
    /// `host_budget + 2 * block_bytes`; a full device twin reports
    /// `peak_host_bytes ~ tier_budget` and is refused by [`check_tier_line`].
    pub peak_host_bytes: u64,
    /// How the device tier was represented (the `device_sim=sparse|full` witness).
    pub device_sim: DeviceSim,
    /// Hash of the last device-resident position's rows, re-read after every spill.
    pub device_row_sha: u64,
    /// Whether the last spilled block's host payload still equals the bytes it had on the
    /// device when it was spilled.
    pub spill_roundtrip: bool,
    /// The real forward's logits evidence, or `None` when the forward was explicitly
    /// disabled ([`FORWARD_SWITCH_ENV`] = 0, the default). `None` must never be rendered as
    /// a `top1`/`logits_sha` claim.
    pub forward: Option<ForwardEvidence>,
    /// The bounded 1M-context greedy walk for this arm, when the producer
    /// asked for it. The walk runs **after** every byte field above was captured, so it can
    /// never move the recorded rung line.
    pub greedy: Option<GreedyWalk>,
}

/// The `logits_*` fields of one rung line.
///
/// A forward-free rung says `logits_basis=skipped reason=no-forward`; the 1M class (which
/// [`TierPlan::plan`] only admits with the approved long lease) additionally carries
/// `logits_deferred=P6-W5`, the machine-checkable statement that the rung-context forward
/// is owed by the efficient one-pass forward. No other rung may borrow that marker.
pub fn logits_fields(tier: u32, approved: bool, forward: Option<&ForwardEvidence>) -> String {
    match forward {
        Some(forward) => format!(
            "top1={} logits_sha={:016x} logits_basis=prompt-host-decode forward_tokens={} \
             {FORWARD_PASSES_KEY}={} {FORWARD_MS_KEY}={} prompt={}",
            forward.top1,
            forward.logits_sha,
            forward.forward_tokens,
            forward.forward_passes,
            forward.forward_ms,
            forward.prompt.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",")
        ),
        None => {
            let mut fields = format!("logits_basis=skipped reason={FORWARD_SKIP_REASON}");
            if tier > LADDER_CEILING_TOKENS && approved {
                fields.push_str(&format!(" {LOGITS_DEFERRED_KEY}={LOGITS_DEFERRED_WORK_ITEM}"));
            }
            fields
        }
    }
}

impl TierOutcome {
    /// The judged rung line. The judge recomputes every byte from `tier` and the B7
    /// geometry; [`check_tier_line`] is the producer-side check of the very same rule.
    pub fn line(&self, budget_ms: u128, judge: &str) -> String {
        let logits =
            logits_fields(self.plan.tier, self.plan.approved, self.forward.as_ref());
        format!(
            "mimo26f-p5d2-tier detail tier={} layers={} full_layers={} blocks={} resident_blocks={} \
             host_blocks={} kv_row_bytes={} indexer_row_bytes={} kv_rows={} kv_bytes={} \
             indexer_k_rows={} indexer_bytes={} demand_bytes={} device_bytes={} host_bytes={} \
             spilled={} tier_budget={} host_budget={} spills={} spill_bytes={} \
             resident_host_bytes={} peak_host_bytes={} device_sim={} ms={} \
             budget_ms={} write_api=fill_blocks calls_per_block={} write_calls={} write_ms={} \
             build_ms={} fill_ms={} spill_ms={} readback_ms={} {logits} device_row_sha={:016x} \
             spill_roundtrip={} judge={}",
            self.plan.tier,
            self.plan.layers,
            self.plan.full_layers,
            self.plan.blocks,
            self.plan.resident_blocks,
            self.plan.host_blocks,
            self.plan.kv_row_bytes,
            self.plan.indexer_row_bytes,
            self.plan.kv_rows,
            self.plan.kv_bytes,
            self.plan.indexer_k_rows,
            self.plan.indexer_bytes,
            self.plan.demand_bytes,
            self.plan.tier_budget,
            self.plan.host_budget,
            self.plan.host_budget,
            self.plan.tier_budget,
            self.plan.host_budget,
            self.spills,
            self.spill_bytes,
            self.resident_host_bytes,
            self.peak_host_bytes,
            self.device_sim.name(),
            self.ms,
            budget_ms,
            self.calls_per_block,
            self.write_calls,
            self.write_ms,
            self.build_ms,
            self.fill_ms,
            self.spill_ms,
            self.readback_ms,
            self.device_row_sha,
            if self.spill_roundtrip { "exact" } else { "lost" },
            judge
        )
    }
}

/// The row-sized scratch buffers one rung reuses for every write and read (one allocation per
/// rung, not one per row).
struct RowBuffers {
    pass: Vec<u8>,
    scale: Vec<u8>,
    rot: Vec<u8>,
    indexer: Vec<u8>,
}

impl RowBuffers {
    fn new(cfg: &KvConfig) -> Self {
        RowBuffers {
            pass: vec![0u8; cfg.dtype.k_pass_bytes() as usize],
            scale: vec![0u8; cfg.dtype.mla_scale_bytes() as usize],
            rot: vec![0u8; cfg.dtype.k_rot_bytes() as usize],
            indexer: vec![0u8; cfg.dtype.indexer_row_bytes() as usize],
        }
    }
}

/// One deterministic row pattern: `seed` mixes the block, the row tag and the offset.
fn fill_row(buf: &mut [u8], seed: u64) {
    for (i, byte) in buf.iter_mut().enumerate() {
        let mut x = seed ^ (i as u64).wrapping_mul(0xA24B_AED4_963E_E407);
        x ^= x >> 31;
        *byte = ((x >> 17) as u8) | 1;
    }
}

fn row_seed(block: u32, tag: u64) -> u64 {
    (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ tag.wrapping_mul(0xD6E8_FEB8_6659_FD93)
}

fn mla_tag(layer: u32, within: u32) -> u64 {
    0x4D4C_4100_0000_0000 ^ ((layer as u64) << 24) ^ ((within as u64) << 8)
}

fn indexer_tag(layer: u16, within: u32) -> u64 {
    0x494E_4400_0000_0000 ^ (layer as u64) << 32 ^ ((within as u64) << 8)
}

/// A whole-block hash (the same 64-bit mixing the 1M capacity exercise uses).
fn block_hash(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for chunk in bytes.chunks_exact(8) {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Build one block's payload in place (the pattern fill), returning
/// `(mla_rows, indexer_k_rows)`.
///
/// The block payload is the exact layout [`KvHost::write_mla`] / [`KvHost::write_indexer_k`]
/// address: the MLA region is `(within * layers + layer) * mla_bytes`, the indexer region
/// follows at `mla_region_bytes + (within * full_layers + fi) * indexer_row_bytes`.
/// `seed_block` is the logical block whose row pattern is written.
fn build_block_payload(
    cfg: &KvConfig,
    seed_block: u32,
    payload: &mut [u8],
) -> Result<(u64, u64)> {
    let want = cfg.block_bytes() as usize;
    if payload.len() != want {
        return Err(named(format!(
            "p5d2: the block write buffer is {} B, the geometry is {want} B",
            payload.len()
        )));
    }
    let mla_region = cfg.mla_region_bytes() as usize;
    let mla = cfg.dtype.mla_bytes() as usize;
    let pass = cfg.dtype.k_pass_bytes() as usize;
    let scale = cfg.dtype.mla_scale_bytes() as usize;
    let row = cfg.dtype.indexer_row_bytes() as usize;
    let full = cfg.full_layers.len();
    for within in 0..cfg.block_tokens {
        for layer in 0..cfg.layers {
            let off = (within as usize * cfg.layers as usize + layer as usize) * mla;
            let tag = mla_tag(layer, within);
            fill_row(&mut payload[off..off + pass], row_seed(seed_block, tag));
            fill_row(
                &mut payload[off + pass..off + pass + scale],
                row_seed(seed_block, tag ^ 1),
            );
            fill_row(&mut payload[off + pass + scale..off + mla], row_seed(seed_block, tag ^ 2));
        }
        // One indexer-K row per token per full layer: the whole indexer region of the block,
        // not just its first position (the rung's footprint is the real one).
        for (fi, &layer) in cfg.full_layers.iter().enumerate() {
            let off = mla_region + (within as usize * full + fi) * row;
            fill_row(
                &mut payload[off..off + row],
                row_seed(seed_block, indexer_tag(layer, within)),
            );
        }
    }
    Ok((
        cfg.layers as u64 * cfg.block_tokens as u64,
        cfg.full_layers.len() as u64 * cfg.block_tokens as u64,
    ))
}

/// Write one built block payload through the block-granular bulk entry.
///
/// `seed_block` is the logical block the error names; `slot` is the logical block the arena
/// resolves (the sparse twin addresses its single physical block as slot `0`).
fn fill_block(
    arena: &mut HostTwinArena,
    req: u32,
    seed_block: u32,
    slot: u32,
    payload: &mut Vec<u8>,
) -> Result<()> {
    arena
        .host_mut()
        .fill_blocks(req, &[slot], std::slice::from_ref(&*payload))
        .map_err(|e| named(format!("p5d2: tier write block {seed_block}: {e}")))
}

/// Write one whole block's rows in **one** bulk call.
///
/// [`KvHost::fill_blocks`] is the block-granular bulk entry (the host twin's H2D restore
/// path), so a block costs one call instead of one per row: 12,672 -> 1. Returns
/// `(mla_rows, indexer_k_rows, write_calls)`. The rung itself uses
/// [`build_block_payload`] and [`fill_block`] separately so it can time the two stages; this
/// wrapper keeps the single-call shape for the direct tests.
///
/// `seed_block` is the logical block whose row pattern is written; `slot` is the logical
/// block the arena resolves (the sparse twin addresses its single physical block as slot
/// `0`). Keeping them apart is what lets the sparse device tier hold the last resident
/// block's real pattern in one block instead of `resident_blocks` blocks.
#[cfg(test)]
fn write_block(
    arena: &mut HostTwinArena,
    req: u32,
    cfg: &KvConfig,
    seed_block: u32,
    slot: u32,
    payload: &mut Vec<u8>,
) -> Result<(u64, u64, u64)> {
    let (mla_rows, indexer_rows) = build_block_payload(cfg, seed_block, payload)?;
    fill_block(arena, req, seed_block, slot, payload)?;
    Ok((mla_rows, indexer_rows, 1))
}

/// Re-read one position's rows (all trunk layers plus every full layer's indexer row) and
/// return a hash of them; a row that does not match its pattern is a named refusal.
fn read_position_rows(
    arena: &HostTwinArena,
    req: u32,
    cfg: &KvConfig,
    physical: u32,
    pos: u32,
    rows: &mut RowBuffers,
) -> Result<u64> {
    let RowBuffers { pass, scale, rot, indexer } = rows;
    let mut bytes = Vec::with_capacity(cfg.per_token_bytes().total as usize);
    for layer in 0..cfg.layers {
        arena
            .host()
            .read_mla(req, layer, pos, pass, scale, rot)
            .map_err(|e| named(format!("p5d2: tier read mla layer {layer} pos {pos}: {e}")))?;
        let within = pos % cfg.block_tokens;
        let mut want = vec![0u8; pass.len()];
        fill_row(&mut want, row_seed(physical, mla_tag(layer, within)));
        if pass != want.as_slice() {
            return Err(named(format!(
                "p5d2: the packed MLA row of layer {layer} at position {pos} (block {physical}) \
                 did not survive the tier"
            )));
        }
        bytes.extend_from_slice(pass);
        bytes.extend_from_slice(scale);
        bytes.extend_from_slice(rot);
    }
    for &layer in &cfg.full_layers {
        arena
            .host()
            .read_indexer_k(req, layer, pos, indexer)
            .map_err(|e| named(format!("p5d2: tier read indexer layer {layer}: {e}")))?;
        let mut want = vec![0u8; indexer.len()];
        fill_row(&mut want, row_seed(physical, indexer_tag(layer, pos % cfg.block_tokens)));
        if indexer != want.as_slice() {
            return Err(named(format!(
                "p5d2: the indexer-K row of layer {layer} at position {pos} (block {physical}) \
                 did not survive the tier"
            )));
        }
        bytes.extend_from_slice(indexer);
    }
    Ok(fnv1a64(&bytes))
}

/// Spill one block as exactly one batch in a fresh tier step.
///
/// This is the whole call discipline of [`KvTier`]: `refresh()` advances the step clock
/// once and reopens the per-step batch slot, the single `move_to_host` consumes it, and
/// nothing else is moved until the next rung block. Two spills without the `refresh`
/// in between would (rightly) be refused by the tier with
/// `kv-tier: step <N> already moved a batch (one batch per step)`.
fn spill_one_batch<M: BlockMover>(
    tier: &mut KvTier,
    mover: &mut M,
    req: u32,
    block: u32,
) -> Result<()> {
    let step = tier.step();
    tier.refresh();
    if tier.step() != step + 1 || tier.moved_this_step() {
        return Err(named(format!(
            "p5d2: the tier step did not reopen one batch slot for block {block} (step {step} \
             -> {})",
            tier.step()
        )));
    }
    tier.move_to_host(mover, req, &[block])?;
    if !tier.moved_this_step() {
        return Err(named(format!(
            "p5d2: block {block} was spilled but the tier did not consume its step's batch slot"
        )));
    }
    Ok(())
}

/// The spill round trip: does the host slot still hold the bytes the streamed block had?
///
/// The comparison is against the bytes the block had **before the spill** (the stage
/// block the rung just wrote through `fill_blocks`), never against a retained full twin:
/// a streamed rung does not keep one. `before` is that block's hash, so a payload that
/// lost a region on the way out is `spill_roundtrip=lost`, not a printed `exact`.
fn spill_roundtrip_exact(tier: &KvTier, block: u32, before: u64) -> bool {
    tier.host_slot(block)
        .map(|slot| block_hash(&slot.payload) == before)
        .unwrap_or(false)
}

/// The spill mover: one block, already built and written through the stage, handed to the
/// tier as the batch payload.
///
/// The payload is **moved** into the host tier (`mem::take`), not copied out of the stage:
/// a copy would hold two blocks at once and the rung's peak would be
/// `host_budget + 3 * block_bytes` instead of `host_budget + 2 * block_bytes`. The
/// `physical_blocks` translation is the rung's own block table, so the host slot a spill
/// lands in is keyed by the logical block the rung spilled (the identity table the arena
/// attached).
struct SpillMover<'a> {
    payload: Vec<u8>,
    table: &'a [u32],
}

impl BlockMover for SpillMover<'_> {
    fn physical_blocks(&self, _req: u32, logical: &[u32]) -> Result<Vec<u32>> {
        logical
            .iter()
            .map(|&l| {
                self.table.get(l as usize).copied().ok_or_else(|| {
                    named(format!("p5d2: logical block {l} is outside the rung's block table"))
                })
            })
            .collect()
    }

    fn spill_blocks(&mut self, _req: u32, logical: &[u32]) -> Result<Vec<Vec<u8>>> {
        if logical.len() != 1 {
            return Err(named(format!(
                "p5d2: the streaming spill moves one block per batch (got {})",
                logical.len()
            )));
        }
        Ok(vec![std::mem::take(&mut self.payload)])
    }

    fn fill_blocks(&mut self, _req: u32, _logical: &[u32], _payloads: &[Vec<u8>]) -> Result<()> {
        Err(named(
            "p5d2: the streaming spill mover never fills a block back to the device".to_string(),
        ))
    }
}

/// Run one rung: the eager KV append loop with the tier wired in.
///
/// Device rows first, host spill at the block boundary once the device tier is full, and
/// every spill checked against the bytes its block had. Each spill is one batch in its
/// own tier step; the rung's `ms` is the loop's wall clock.
///
/// The device tier is **simulated sparsely** ([`DeviceSim::Sparse`]): one
/// block remembers the last device-resident position (the readback target), every other
/// block is written through the one-block stage, and the overflow blocks' real payload is
/// what the host tier retains. The device tier's byte count, block range and residency
/// predicate are arithmetic only, so a 1M rung holds `host_budget + 2 * block_bytes`
/// instead of its 47.2 GB twin.
pub fn run_tier(
    tokens: u32,
    approved: bool,
    forward: Option<&ForwardEvidence>,
) -> Result<TierOutcome> {
    run_tier_with(tokens, approved, forward, DeviceSim::PRODUCTION, RungPlacement::Tiered, None)
}

/// Run the tiered rung **and** its bounded 1M-context greedy walk (the tiered arm).
///
/// Everything up to and including the rung's byte fields is [`run_tier`]'s own loop; the walk
/// runs afterwards (so the recorded rung line cannot move) and is attached to the outcome.
pub fn run_tier_greedy(
    tokens: u32,
    approved: bool,
    forward: Option<&ForwardEvidence>,
    steps: u32,
) -> Result<TierOutcome> {
    run_tier_with(
        tokens,
        approved,
        forward,
        DeviceSim::PRODUCTION,
        RungPlacement::Tiered,
        Some(steps),
    )
}

/// Run the **un-tiered reference** arm: the same loop with every block
/// resident, `SpillPolicy::Refuse`, no host tier, and its own bounded greedy walk.
///
/// The shape is sparse as well: `tier_budget = demand_bytes` is **accounted** (56.5 GB for
/// 1M), while only the one block the walk reads is physical.
pub fn run_tier_reference(tokens: u32, approved: bool, steps: u32) -> Result<TierOutcome> {
    run_tier_with(
        tokens,
        approved,
        None,
        DeviceSim::PRODUCTION,
        RungPlacement::AllResident,
        Some(steps),
    )
}

/// How a run places its KV blocks: the ladder's tiered split, or the un-tiered reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RungPlacement {
    Tiered,
    AllResident,
}

impl RungPlacement {
    fn arm(self) -> GreedyArm {
        match self {
            RungPlacement::Tiered => GreedyArm::Tiered,
            RungPlacement::AllResident => GreedyArm::Reference,
        }
    }
}

/// The production entry: sparse shape, env-resolved knobs, flushed stdout progress lines.
fn run_tier_with(
    tokens: u32,
    approved: bool,
    forward: Option<&ForwardEvidence>,
    sim: DeviceSim,
    placement: RungPlacement,
    greedy_steps: Option<u32>,
) -> Result<TierOutcome> {
    let log: SharedLog =
        std::sync::Arc::new(std::sync::Mutex::new(Box::new(StdoutLog)));
    let mut no_hook = |_stage: LoopStage| {};
    run_tier_instrumented(
        tokens,
        approved,
        forward,
        sim,
        placement,
        greedy_steps,
        LoopInstrumentation::from_env(),
        &log,
        &mut no_hook,
    )
}

/// The rung with its instrumentation injected: the loop writes progress/stall lines through
/// `log`, and `stage_hook` runs at the start of every stage (the stall guard's test injects
/// a sleeping stub there; production passes a no-op).
#[allow(clippy::too_many_arguments)]
fn run_tier_instrumented(
    tokens: u32,
    approved: bool,
    forward: Option<&ForwardEvidence>,
    sim: DeviceSim,
    rung_placement: RungPlacement,
    greedy_steps: Option<u32>,
    instrument: LoopInstrumentation,
    log: &SharedLog,
    stage_hook: &mut dyn FnMut(LoopStage),
) -> Result<TierOutcome> {
    let plan = match rung_placement {
        RungPlacement::Tiered => TierPlan::plan(tokens, approved)?,
        RungPlacement::AllResident => TierPlan::all_resident(tokens, approved)?,
    };
    // A full device twin is the shape that froze both 1M lanes: refuse
    // it by name before the first byte of the 47.2 GB is allocated.
    if sim == DeviceSim::Full && plan.tier > LADDER_CEILING_TOKENS {
        return Err(sim.refusal(plan.tier));
    }
    let placement = match rung_placement {
        RungPlacement::Tiered => plan.place()?,
        RungPlacement::AllResident => plan.place_all_resident()?,
    };
    let cfg = tier_kv_config(tokens)?;
    let block_bytes = cfg.block_bytes();
    // The sparse shape allocates exactly one device block: the last device-resident block,
    // which the `device_row_sha` readback addresses. The full shape (red counterpart only)
    // twins the whole tier.
    let device_blocks = match sim {
        DeviceSim::Sparse => 1,
        DeviceSim::Full => plan.resident_blocks,
    };
    let mut device = HostTwinArena::new(cfg.clone(), device_blocks)?;
    let device_table: Vec<u32> = (0..device_blocks).collect();
    let device_req = device.attach_request(&device_table)?;
    // The one-block streaming stage: every block's bytes are written here with the same bulk
    // `fill_blocks` call, and an overflow block is spilled from the bytes it holds.
    let mut stage = HostTwinArena::new(cfg.clone(), 1)?;
    let stage_req = stage.attach_request(&[0])?;
    // The host tier retains the **real** spill payload: one slot per spilled block, so the
    // 1M rung holds `host_budget` (9 320 832 000 B) rather than recycling a single slot.
    // The un-tiered reference has `host_blocks == 0`: `KvTierConfig` requires a non-zero host
    // geometry, so it gets one **unused** slot, and every spill gate below still requires that
    // nothing was spilled (the slot never holds a payload).
    let mut tier =
        KvTier::new(KvTierConfig::for_kv(&cfg, plan.blocks, plan.host_blocks.max(1))?)?;
    tier.verify_queue_integrity()?;
    // The rung's own block table: logical block -> physical block, the identity the arena
    // attaches (kept whole so the tier's slot ids are the logical blocks the rung spilled).
    let table: Vec<u32> = (0..plan.blocks).collect();

    // The readback still uses the per-row readers (that is the point: the bytes are read
    // back through the same row geometry a forward would use, not through the write path).
    let mut rows = RowBuffers::new(&cfg);

    // The device tier's accounted bytes: every recorded 128K/256K byte field (including
    // `resident_host_bytes`) keeps the earlier full-twin value; only the physical peak moves.
    let resident_host_bytes = plan.tier_budget;
    let device_physical_bytes = sim.device_physical_bytes(&plan);
    let stage_host_bytes = stage.host().physical_blocks() as u64 * block_bytes;
    let mut peak_host_bytes = device_physical_bytes + stage_host_bytes;

    let clock = Instant::now();
    // The stall clock starts with the rung (the arena setup above is not block work). The
    // watchdog is spawned only when the guard is enabled; it prints the stall witness at the
    // threshold even if a `fill_blocks` call has not returned yet.
    let stall = StallState::new(plan.tier, plan.blocks, instrument.stall_ms);
    let _watch = (instrument.stall_ms > 0).then(|| {
        StallWatch::spawn(std::sync::Arc::clone(&stall), std::sync::Arc::clone(log))
    });
    let mut spills = 0u64;
    let mut first_spilled_block = None;
    let mut mla_rows_written = 0u64;
    let mut indexer_k_rows_written = 0u64;
    let mut write_calls = 0u64;
    let mut write_ms = 0u128;
    let mut build_ms = 0u128;
    let mut fill_ms = 0u128;
    let mut spill_ms = 0u128;
    let mut spill_roundtrip = true;
    for block in 0..plan.blocks {
        let resident = block < plan.resident_blocks;
        let in_flight = block + 1;

        // Stage 1, `build`: the one block being built right now. The sparse shape holds one
        // build buffer at a time; an overflow block's buffer is moved into the host tier.
        stall.set_stage(LoopStage::Build);
        stage_hook(LoopStage::Build);
        let build_clock = Instant::now();
        let mut payload = vec![0u8; block_bytes as usize];
        let (mla_rows, indexer_rows) = build_block_payload(&cfg, block, &mut payload)?;
        let build = build_clock.elapsed().as_millis();
        build_ms += build;
        write_ms += build;
        if let Some(err) = stall.checkpoint(log) {
            return Err(err);
        }

        // Stage 2, `fill`: one `fill_blocks` call for the whole block (the batching witness).
        stall.set_stage(LoopStage::Fill);
        stage_hook(LoopStage::Fill);
        let fill_clock = Instant::now();
        // The bytes the block had before the spill: the stage block's hash, taken after the
        // bulk write (the round trip compares the host payload with these bytes).
        let mut before = None;
        if resident {
            if sim == DeviceSim::Full {
                // The red counterpart: every resident block has its own twin slot.
                fill_block(&mut device, device_req, block, block, &mut payload)?;
            } else if block + 1 == plan.resident_blocks {
                // The sparse twin's one physical device block: the readback target.
                fill_block(&mut device, device_req, block, 0, &mut payload)?;
            } else {
                // Accounted resident: written through the one-block stage, so the write path
                // (and its call count) is the real one while the bytes are not retained.
                fill_block(&mut stage, stage_req, block, 0, &mut payload)?;
            }
        } else {
            fill_block(&mut stage, stage_req, block, 0, &mut payload)?;
            let stage_bytes = stage
                .host()
                .block_bytes(0)
                .map_err(|e| named(format!("p5d2: stage block hash: {e}")))?;
            before = Some(block_hash(stage_bytes));
        }
        let fill = fill_clock.elapsed().as_millis();
        fill_ms += fill;
        write_ms += fill;
        write_calls += 1;
        mla_rows_written += mla_rows;
        indexer_k_rows_written += indexer_rows;
        peak_host_bytes = peak_host_bytes.max(
            device_physical_bytes
                + stage_host_bytes
                + payload.len() as u64
                + tier.host_payload_bytes(),
        );
        if let Some(err) = stall.checkpoint(log) {
            return Err(err);
        }
        if let Some(before) = before {
            // Stage 3, `spill`: the block just written is the spill payload, moved into the
            // tier, and checked against the bytes it had on the stage.
            stall.set_stage(LoopStage::Spill);
            stage_hook(LoopStage::Spill);
            let spill_clock = Instant::now();
            let mut mover = SpillMover { payload: std::mem::take(&mut payload), table: &table };
            spill_one_batch(&mut tier, &mut mover, stage_req, block)?;
            drop(mover);
            peak_host_bytes = peak_host_bytes.max(
                device_physical_bytes
                    + stage_host_bytes
                    + payload.len() as u64
                    + tier.host_payload_bytes(),
            );
            // The host payload must be the bytes the stage block had, checked now, not
            // against a retained twin at the end of the rung.
            spill_roundtrip &= spill_roundtrip_exact(&tier, block, before);
            if !spill_roundtrip {
                return Err(named(format!(
                    "p5d2: tier {} spilled block {block} but the host payload is not the bytes the \
                     streamed block had (spill_roundtrip=lost)",
                    plan.tier
                )));
            }
            spill_ms += spill_clock.elapsed().as_millis();
            spills += 1;
            first_spilled_block.get_or_insert(block);
            if let Some(err) = stall.checkpoint(log) {
                return Err(err);
            }
        }

        // The block completed: advance the stall clock, and every N blocks emit the one cheap
        // progress line (cumulative counters only, no per-block I/O). When progress is
        // enabled, the final block also emits one so the last line reconciles with the rung.
        stall.mark_completed(in_flight);
        if instrument.progress_blocks > 0
            && (in_flight % instrument.progress_blocks == 0 || in_flight == plan.blocks)
        {
            let resident_blocks_done = in_flight.min(plan.resident_blocks);
            let host_blocks_done = in_flight - resident_blocks_done;
            log_emit(
                log,
                &BlockProgress {
                    tier: plan.tier,
                    block: in_flight,
                    blocks: plan.blocks,
                    at_ms: clock.elapsed().as_millis(),
                    write_ms,
                    build_ms,
                    fill_ms,
                    spill_ms,
                    resident_bytes: resident_blocks_done as u64 * block_bytes,
                    host_bytes: host_blocks_done as u64 * block_bytes,
                }
                .line(),
            );
        }
    }
    // The batching witness: one bulk `fill_blocks` call per block, never one per row.
    let calls_per_block = write_calls / plan.blocks as u64;
    if !write_calls.is_multiple_of(plan.blocks as u64) || calls_per_block != 1 {
        return Err(named(format!(
            "p5d2: tier {} has {} block(s) but {write_calls} write call(s) ({calls_per_block} \
             per block); the bulk path is one fill_blocks call per block",
            plan.tier, plan.blocks
        )));
    }
    tier.verify_queue_integrity()?;
    // The rhythm gate: one batch per step, one step per batch, and the first spill exactly at
    // the device tier's block boundary. A rung that moved twice in a step could not get here
    // (the tier refuses it), and a rung that advanced an extra step would fail these counts.
    let move_batches = tier.batch_log().len() as u64;
    let tier_steps = tier.step();
    if move_batches != spills || tier_steps != move_batches {
        return Err(named(format!(
            "p5d2: tier {} moved {move_batches} batch(es) over {tier_steps} step(s) for {spills} \
             spill(s); the tier contract is one batch per step",
            plan.tier
        )));
    }
    if plan.host_blocks == 0 {
        // The un-tiered reference: every block is resident, so nothing may
        // spill, the host tier stays empty and the first-spill boundary does not exist.
        if spills != 0
            || first_spilled_block.is_some()
            || tier.ledger().spills != 0
            || tier.ledger().evictions != 0
            || tier.host_blocks() != 0
            || tier.host_payload_bytes() != 0
        {
            return Err(named(format!(
                "p5d2: the tier {} reference arm is all-resident but reports {spills} spill(s), \
                 {:?} as its first spilled block and {} host block(s); the un-tiered reference \
                 must not spill",
                plan.tier,
                first_spilled_block,
                tier.host_blocks()
            )));
        }
    } else if first_spilled_block != Some(plan.resident_blocks) {
        return Err(named(format!(
            "p5d2: tier {} first spilled block {:?}, the device tier's boundary is {}",
            plan.tier, first_spilled_block, plan.resident_blocks
        )));
    }
    if mla_rows_written != plan.kv_rows || indexer_k_rows_written != plan.indexer_k_rows {
        return Err(named(format!(
            "p5d2: tier {} wrote {mla_rows_written} MLA row(s) and {indexer_k_rows_written} \
             indexer-K row(s); the rung's footprint is {} and {}",
            plan.tier, plan.kv_rows, plan.indexer_k_rows
        )));
    }
    // The host tier holds the real spill payload: one slot per spilled block, no eviction, so
    // its residency number is the host budget while `spill_bytes` accounts for the same bytes.
    if tier.ledger().spills != plan.host_blocks as u64
        || tier.ledger().evictions != 0
        || tier.host_blocks() != plan.host_blocks
        || tier.host_payload_bytes() != plan.host_budget
    {
        return Err(named(format!(
            "p5d2: tier {} spilled {} block(s), evicted {} and retains {} block(s) / {} B; the \
             sparse rung keeps the real spill payload (host_budget={})",
            plan.tier,
            tier.ledger().spills,
            tier.ledger().evictions,
            tier.host_blocks(),
            tier.host_payload_bytes(),
            plan.host_budget
        )));
    }
    if tier.ledger().spill_bytes != plan.host_budget || placement.spilled_bytes() != plan.host_budget
    {
        return Err(named(format!(
            "p5d2: tier {} spill bytes are {} (tier ledger) / {} (B7 place), the host budget is {}",
            plan.tier,
            tier.ledger().spill_bytes,
            placement.spilled_bytes(),
            plan.host_budget
        )));
    }

    // The last device-resident position must still read back byte-exactly: the rung proves
    // the rows of the block it retained survived every spill that followed. The readback and
    // the final spill-hash check are their own wall-clock slice.
    //
    // The sparse twin holds exactly one block, so the position is that block's last row. The
    // row bytes and the pattern seed are the ones a full twin reads at
    // `resident_blocks * BLOCK_TOKENS - 1` (`within == BLOCK_TOKENS - 1` either way, and the
    // seed is the physical block index), which is why `device_row_sha` is unchanged.
    let readback_clock = Instant::now();
    let last_pos = match sim {
        DeviceSim::Sparse => BLOCK_TOKENS - 1,
        DeviceSim::Full => plan.resident_blocks * BLOCK_TOKENS - 1,
    };
    let device_row_sha = read_position_rows(
        &device,
        device_req,
        &cfg,
        plan.resident_blocks - 1,
        last_pos,
        &mut rows,
    )?;
    let readback_ms = readback_clock.elapsed().as_millis();
    let ms = clock.elapsed().as_millis();

    let mut outcome = TierOutcome {
        plan,
        ms,
        spills,
        spill_bytes: tier.ledger().spill_bytes,
        first_spilled_block,
        move_batches,
        tier_steps,
        mla_rows_written,
        indexer_k_rows_written,
        write_calls,
        calls_per_block,
        write_ms,
        build_ms,
        fill_ms,
        spill_ms,
        readback_ms,
        resident_host_bytes,
        peak_host_bytes,
        device_sim: sim,
        device_row_sha,
        spill_roundtrip,
        forward: forward.cloned(),
        greedy: None,
    };
    // The bounded greedy walk runs **after** every byte field above was
    // captured, so its fill-backs/re-spills (which move the tier's own counters) can never
    // change the recorded rung line.
    if let Some(steps) = greedy_steps {
        let walk = greedy_walk(
            rung_placement.arm(),
            &cfg,
            &outcome.plan,
            &mut tier,
            &device,
            device_req,
            steps,
        )?;
        outcome.greedy = Some(walk);
    }
    Ok(outcome)
}

/// Read one context block's scored row through the arm's placement and return its 98-row
/// hash (all trunk-layer MLA rows plus every full layer's indexer row).
///
/// The walk reads the context's **last** block. The tiered arm must fill that block back from
/// the host tier first (the ladder spills it), the reference arm has it resident. Re-spilling
/// after the read restores the placement, so the next step pays the same fill-back.
fn greedy_walk(
    arm: GreedyArm,
    cfg: &KvConfig,
    plan: &TierPlan,
    tier: &mut KvTier,
    device: &HostTwinArena,
    device_req: u32,
    steps: u32,
) -> Result<GreedyWalk> {
    if steps == 0 || steps > GREEDY_STEPS_MAX {
        return Err(named(format!(
            "p5d2: the greedy walk is {steps} step(s), outside 1..={GREEDY_STEPS_MAX}"
        )));
    }
    let block = plan.blocks.saturating_sub(1);
    if plan.blocks < 2 {
        return Err(named("p5d2: a one-block rung has no separate context block".to_string()));
    }
    let clock = Instant::now();
    let mut rows = RowBuffers::new(cfg);
    let mut ids = Vec::with_capacity(steps as usize);
    let mut row_shas = Vec::with_capacity(steps as usize);
    let mut logits_shas = Vec::with_capacity(steps as usize);
    let mut fill_backs = 0u64;
    let mut re_spills = 0u64;
    match arm {
        GreedyArm::Reference => {
            for step in 0..steps {
                let row_sha = read_position_rows(device, device_req, cfg, block, step, &mut rows)?;
                let (id, logits_sha) = seam_token(row_sha, step, ids.last().copied().unwrap_or(0));
                ids.push(id);
                row_shas.push(row_sha);
                logits_shas.push(logits_sha);
            }
        }
        GreedyArm::Tiered => {
            // The one-block decode arena the spilled context block is filled back into.
            let mut decode = HostTwinArena::new(cfg.clone(), 1)?;
            let decode_req = decode.attach_request(&[0])?;
            for step in 0..steps {
                {
                    let mut fill = DecodeFill { arena: &mut decode };
                    tier.refresh();
                    tier.move_to_device(&mut fill, decode_req, &[block])?;
                }
                fill_backs += 1;
                let row_sha =
                    read_position_rows(&decode, decode_req, cfg, block, step, &mut rows)?;
                let (id, logits_sha) = seam_token(row_sha, step, ids.last().copied().unwrap_or(0));
                ids.push(id);
                row_shas.push(row_sha);
                logits_shas.push(logits_sha);
                {
                    let mut spill = DecodeSpill { arena: &decode };
                    tier.refresh();
                    tier.move_to_host(&mut spill, decode_req, &[block])?;
                }
                re_spills += 1;
            }
            tier.verify_queue_integrity()?;
        }
    }
    Ok(GreedyWalk {
        arm,
        tier: plan.tier,
        steps,
        ids,
        row_shas,
        logits_shas,
        fill_backs,
        re_spills,
        ms: clock.elapsed().as_millis(),
    })
}

/// The decode fill mover: the tiered walk's logical->physical table is the rung's identity
/// table, while the payload lands in the one-block decode arena's slot 0.
struct DecodeFill<'a> {
    arena: &'a mut HostTwinArena,
}

impl BlockMover for DecodeFill<'_> {
    fn physical_blocks(&self, _req: u32, logical: &[u32]) -> Result<Vec<u32>> {
        Ok(logical.to_vec())
    }

    fn spill_blocks(&mut self, _req: u32, _logical: &[u32]) -> Result<Vec<Vec<u8>>> {
        Err(named("p5d2: the decode fill mover never spills".to_string()))
    }

    fn fill_blocks(&mut self, req: u32, _logical: &[u32], payloads: &[Vec<u8>]) -> Result<()> {
        self.arena
            .host_mut()
            .fill_blocks(req, &[0], payloads)
            .map_err(|e| named(format!("p5d2: decode fill-back: {e}")))
    }
}

/// The decode spill mover: hands the decode arena's block back to the tier.
struct DecodeSpill<'a> {
    arena: &'a HostTwinArena,
}

impl BlockMover for DecodeSpill<'_> {
    fn physical_blocks(&self, _req: u32, logical: &[u32]) -> Result<Vec<u32>> {
        Ok(logical.to_vec())
    }

    fn spill_blocks(&mut self, _req: u32, _logical: &[u32]) -> Result<Vec<Vec<u8>>> {
        let bytes = self
            .arena
            .host()
            .block_bytes(0)
            .map_err(|e| named(format!("p5d2: decode spill: {e}")))?;
        Ok(vec![bytes.to_vec()])
    }

    fn fill_blocks(&mut self, _req: u32, _logical: &[u32], _payloads: &[Vec<u8>]) -> Result<()> {
        Err(named("p5d2: the decode spill mover never fills".to_string()))
    }
}

// ---------------------------------------------------------------------------
// The line checker (the producer-side mirror of the judge)
// ---------------------------------------------------------------------------

/// A rung line that was recomputed and accepted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedTier {
    pub tier: u32,
    pub ms: u64,
    pub kv_bytes: u64,
    pub demand_bytes: u64,
}

const TIER_PREFIX: &str = "mimo26f-p5d2-tier detail ";

fn parse_fields(line: &str) -> std::collections::BTreeMap<String, String> {
    let mut out = std::collections::BTreeMap::new();
    for token in line.split_whitespace() {
        if let Some((key, value)) = token.split_once('=') {
            out.insert(key.to_string(), value.to_string());
        }
    }
    out
}

fn field(fields: &std::collections::BTreeMap<String, String>, key: &str) -> Result<String> {
    fields
        .get(key)
        .cloned()
        .ok_or_else(|| named(format!("p5d2: the rung line is missing {key}")))
}

fn number(fields: &std::collections::BTreeMap<String, String>, key: &str) -> Result<u64> {
    let raw = field(fields, key)?;
    raw.parse::<u64>()
        .map_err(|_| named(format!("p5d2: the rung line's {key}={raw} is not a number")))
}

/// A 16-hex-digit field (the `*_sha` fingerprints): decimal-only [`number`] would refuse it.
fn hex_number(fields: &std::collections::BTreeMap<String, String>, key: &str) -> Result<u64> {
    let raw = field(fields, key)?;
    if raw.len() != 16 || !raw.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(named(format!(
            "p5d2: the line's {key}={raw} is not 16 hex digits"
        )));
    }
    u64::from_str_radix(&raw, 16)
        .map_err(|_| named(format!("p5d2: the line's {key}={raw} is not a 64-bit hash")))
}

/// The logits claim of one rung: either the real prompt decode's, or an explicit
/// switch-backed skip. `skipped` may never carry a `top1`/`logits_sha`/`forward_tokens`/
/// `prompt` field.
///
/// A skipped rung is admitted only when it states why the logits are absent. A rung at or
/// below [`LADDER_CEILING_TOKENS`] has no deferral to state (`logits_deferred` there is a
/// defect). A 1M-class rung needs the approved long lease **and** the explicit
/// `logits_deferred=P6-W5` marker; without the marker the skip is red even when approved.
fn check_logits_fields(
    fields: &std::collections::BTreeMap<String, String>,
    tier: u32,
    approved: bool,
) -> Result<()> {
    let basis = field(fields, "logits_basis")?;
    // The contradiction the one-pass forward makes possible: a line that
    // defers its logits while its own `forward_passes` says the producer already
    // ran the trunk cannot be honest. This is checked before the basis branches so neither
    // shape can hide it.
    if fields.contains_key(LOGITS_DEFERRED_KEY) {
        if let Some(raw) = fields.get(FORWARD_PASSES_KEY) {
            if number(fields, FORWARD_PASSES_KEY)? > 0 {
                return Err(named(format!(
                    "p5d2: the rung line carries {LOGITS_DEFERRED_KEY} while \
                     {FORWARD_PASSES_KEY}={raw}: the producer demonstrably ran the forward, so \
                     the logits cannot be deferred"
                )));
            }
        }
    }
    match basis.as_str() {
        "prompt-host-decode" => {
            if fields.contains_key(LOGITS_DEFERRED_KEY) {
                return Err(named(format!(
                    "p5d2: the rung line claims {} while logits_basis=prompt-host-decode; the \
                     marker exists only for a skipped 1M rung",
                    LOGITS_DEFERRED_KEY
                )));
            }
            let _ = number(fields, "top1")?;
            let logits_sha = field(fields, "logits_sha")?;
            if logits_sha.len() != 16 || !logits_sha.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(named(format!(
                    "p5d2: the rung line's logits_sha={logits_sha} is not 16 hex digits"
                )));
            }
            if u64::from_str_radix(&logits_sha, 16).unwrap_or(0) == 0 {
                return Err(named(
                    "p5d2: the rung line's logits_sha is zero (a placeholder)".to_string(),
                ));
            }
            let forward_tokens = number(fields, "forward_tokens")?;
            if forward_tokens == 0 {
                return Err(named(
                    "p5d2: the rung line's forward_tokens=0 claims a prompt basis without a \
                     prompt"
                        .to_string(),
                ));
            }
            let _ = field(fields, "prompt")?;
            // The efficient rung-context forward is one trunk pass over the prompt. A line
            // that reports another count is either the retired per-token walk (3) or a
            // placeholder; both are refused.
            let passes = number(fields, FORWARD_PASSES_KEY)?;
            if passes != FORWARD_PASSES_ONE as u64 {
                return Err(named(format!(
                    "p5d2: the rung line's {FORWARD_PASSES_KEY}={passes} is not the efficient \
                     one-pass forward (want {FORWARD_PASSES_ONE}); the per-token full walk is \
                     retired"
                )));
            }
            let _ = number(fields, FORWARD_MS_KEY)?;
        }
        "skipped" => {
            if field(fields, "reason")? != FORWARD_SKIP_REASON {
                return Err(named(format!(
                    "p5d2: the rung line's logits_basis=skipped reason must be \
                     `{FORWARD_SKIP_REASON}` (got {})",
                    field(fields, "reason")?
                )));
            }
            for key in [
                "top1",
                "logits_sha",
                "forward_tokens",
                "prompt",
                FORWARD_PASSES_KEY,
                FORWARD_MS_KEY,
            ] {
                if fields.contains_key(key) {
                    return Err(named(format!(
                        "p5d2: the rung line claims {key} while logits_basis=skipped; the \
                         forward was explicitly disabled, so the rung has no logits to report"
                    )));
                }
            }
            if tier > LADDER_CEILING_TOKENS {
                if !approved {
                    return Err(named(format!(
                        "p5d2: rung {tier} is above the {LADDER_CEILING_TOKENS}-token interim \
                         ceiling and claims logits_basis=skipped; the deferred 1M forward needs \
                         an approved long lease (set {LADDER_APPROVAL_ENV}=1 only after explicit \
                         human approval)"
                    )));
                }
                match fields.get(LOGITS_DEFERRED_KEY).map(String::as_str) {
                    Some(LOGITS_DEFERRED_WORK_ITEM) => {}
                    Some(other) => {
                        return Err(named(format!(
                            "p5d2: the 1M rung's {LOGITS_DEFERRED_KEY}={other} must be \
                             `{LOGITS_DEFERRED_WORK_ITEM}`, the work item that owes the \
                             efficient rung-context forward"
                        )));
                    }
                    None => {
                        return Err(named(format!(
                            "p5d2: the 1M rung claims logits_basis=skipped but carries no \
                             {LOGITS_DEFERRED_KEY}={LOGITS_DEFERRED_WORK_ITEM} marker; the \
                             deferral must name the work item that owes the forward"
                        )));
                    }
                }
            } else if fields.contains_key(LOGITS_DEFERRED_KEY) {
                return Err(named(format!(
                    "p5d2: rung {tier} is not 1M-class but claims {LOGITS_DEFERRED_KEY}; only the \
                     approved 1M rung may defer its logits"
                )));
            }
        }
        other => {
            return Err(named(format!(
                "p5d2: the rung line's logits_basis={other} is neither `prompt-host-decode` \
                 nor `skipped`"
            )));
        }
    }
    Ok(())
}

/// Recompute a rung line from its `tier` and the B7 geometry and refuse it unless every
/// byte adds up: `device + host == kv + indexer`, `spilled == host`, the budget is the
/// block split, and `judge=fit` is not a claim the line's own numbers contradict.
pub fn check_tier_line(line: &str, approved: bool) -> Result<CheckedTier> {
    if !line.starts_with(TIER_PREFIX) {
        return Err(named(format!("p5d2: not a `{TIER_PREFIX}` line: {line}")));
    }
    let fields = parse_fields(line);
    if field(&fields, "judge")? != "fit" {
        return Err(named(format!(
            "p5d2: the rung line's judge={} is not `fit`",
            field(&fields, "judge")?
        )));
    }
    let tier = number(&fields, "tier")?;
    if tier > u32::MAX as u64 {
        return Err(named(format!("p5d2: tier {tier} does not fit a u32")));
    }
    let plan = TierPlan::plan(tier as u32, approved)?;
    let wants: [(&str, u64); 16] = [
        ("layers", plan.layers as u64),
        ("full_layers", plan.full_layers as u64),
        ("blocks", plan.blocks as u64),
        ("resident_blocks", plan.resident_blocks as u64),
        ("host_blocks", plan.host_blocks as u64),
        ("kv_row_bytes", plan.kv_row_bytes),
        ("indexer_row_bytes", plan.indexer_row_bytes),
        ("kv_rows", plan.kv_rows),
        ("kv_bytes", plan.kv_bytes),
        ("indexer_k_rows", plan.indexer_k_rows),
        ("indexer_bytes", plan.indexer_bytes),
        ("demand_bytes", plan.demand_bytes),
        ("tier_budget", plan.tier_budget),
        ("host_budget", plan.host_budget),
        ("device_bytes", plan.tier_budget),
        ("spilled", plan.host_budget),
    ];
    for (key, want) in wants {
        let got = number(&fields, key)?;
        if got != want {
            return Err(named(format!(
                "p5d2: the rung line's {key}={got}, the geometry recomputes {want} for tier {tier}"
            )));
        }
    }
    let host_bytes = number(&fields, "host_bytes")?;
    if host_bytes != plan.host_budget {
        return Err(named(format!(
            "p5d2: the rung line's host_bytes={host_bytes}, the host budget is {}",
            plan.host_budget
        )));
    }
    if number(&fields, "device_bytes")? + host_bytes != plan.demand_bytes {
        return Err(named(format!(
            "p5d2: the rung line's device+host is not kv+indexer ({} + {host_bytes} vs {})",
            number(&fields, "device_bytes")?,
            plan.demand_bytes
        )));
    }
    let spilled = number(&fields, "spilled")?;
    if spilled != host_bytes {
        return Err(named(format!(
            "p5d2: the rung line claims fit with spilled={spilled} but host={host_bytes}; \
             spilled must equal host"
        )));
    }
    if spilled > number(&fields, "tier_budget")? {
        return Err(named(format!(
            "p5d2: the rung line claims fit with spilled={spilled} > tier_budget={}; the host \
             overflow is larger than the device tier it spilled from",
            number(&fields, "tier_budget")?
        )));
    }
    let spill_bytes = number(&fields, "spill_bytes")?;
    if spill_bytes != spilled {
        return Err(named(format!(
            "p5d2: the rung line's spill_bytes={spill_bytes} is not its spilled={spilled}"
        )));
    }
    // The sparse-device witness: the device tier is accounted, not twinned, so
    // the peak is the real spill payload plus the one-block stage and the last resident
    // block. A full twin is refused **by name** (the 1M class first, because that shape froze
    // two lanes); a sparse line whose peak is anywhere near `tier_budget` or `demand_bytes`
    // is refused by the bound instead of being printed as fit.
    let sim = DeviceSim::parse(&field(&fields, DeviceSim::FIELD)?)?;
    if sim != DeviceSim::Sparse {
        return Err(sim.refusal(plan.tier));
    }
    let resident_host_bytes = number(&fields, "resident_host_bytes")?;
    if resident_host_bytes != plan.tier_budget {
        return Err(named(format!(
            "p5d2: the rung line's resident_host_bytes={resident_host_bytes}, the accounted \
             device tier is {} B (demand_bytes={})",
            plan.tier_budget, plan.demand_bytes
        )));
    }
    let peak_host_bytes = number(&fields, "peak_host_bytes")?;
    let sparse_bound = sim.peak_bound(&plan);
    if peak_host_bytes > sparse_bound {
        return Err(named(format!(
            "p5d2: the rung line's peak_host_bytes={peak_host_bytes} is over the sparse bound \
             {sparse_bound} (host_bytes={} + 2 x block_bytes={}); a rung that twins the device \
             tier reports peak_host_bytes ~ device_bytes={} and is refused here instead of on a \
             lease",
            plan.host_budget, plan.block_bytes, plan.tier_budget
        )));
    }
    if peak_host_bytes < plan.host_budget + plan.block_bytes {
        return Err(named(format!(
            "p5d2: the rung line's peak_host_bytes={peak_host_bytes} is below its \
             host_bytes={} plus one {}-byte block; a sparse rung always holds the real spill \
             payload and the block it is streaming",
            plan.host_budget, plan.block_bytes
        )));
    }
    // The batching witness: one block-granular bulk call per block, never one per row.
    if field(&fields, "write_api")? != "fill_blocks" {
        return Err(named(format!(
            "p5d2: the rung line's write_api={} is not `fill_blocks` (the block-granular bulk entry)",
            field(&fields, "write_api")?
        )));
    }
    let calls_per_block = number(&fields, "calls_per_block")?;
    if calls_per_block != 1 {
        return Err(named(format!(
            "p5d2: the rung line's calls_per_block={calls_per_block}, the bulk path writes one block per call (a per-row regression would be 12,672)"
        )));
    }
    let write_calls = number(&fields, "write_calls")?;
    if write_calls != plan.blocks as u64 {
        return Err(named(format!(
            "p5d2: the rung line's write_calls={write_calls}, one call per block means {} for tier {tier}",
            plan.blocks
        )));
    }
    let write_ms = number(&fields, "write_ms")?;
    let build_ms = number(&fields, "build_ms")?;
    let fill_ms = number(&fields, "fill_ms")?;
    if build_ms + fill_ms != write_ms {
        return Err(named(format!(
            "p5d2: the rung line's build_ms={build_ms} + fill_ms={fill_ms} is not its \
             write_ms={write_ms}; the two stage clocks must add up to the write clock"
        )));
    }
    let spill_ms = number(&fields, "spill_ms")?;
    let readback_ms = number(&fields, "readback_ms")?;
    check_logits_fields(&fields, plan.tier, approved)?;
    let device_row_sha = field(&fields, "device_row_sha")?;
    if device_row_sha.len() != 16 || !device_row_sha.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(named(format!(
            "p5d2: the rung line's device_row_sha={device_row_sha} is not 16 hex digits"
        )));
    }
    if u64::from_str_radix(&device_row_sha, 16).unwrap_or(0) == 0 {
        return Err(named(
            "p5d2: the rung line's device_row_sha is zero (a placeholder)".to_string(),
        ));
    }
    if field(&fields, "spill_roundtrip")? != "exact" {
        return Err(named(format!(
            "p5d2: the rung line's spill_roundtrip={} is not `exact`",
            field(&fields, "spill_roundtrip")?
        )));
    }
    let ms = number(&fields, "ms")?;
    let budget_ms = number(&fields, "budget_ms")?;
    if write_ms + spill_ms + readback_ms > ms {
        return Err(named(format!(
            "p5d2: the rung line's write_ms={write_ms} + spill_ms={spill_ms} + readback_ms={readback_ms} exceeds its own ms={ms}"
        )));
    }
    if budget_ms > 0 && ms > budget_ms {
        return Err(named(format!(
            "p5d2: tier {tier} took {ms} ms, over its {budget_ms} ms budget; the rung must stop \
             instead of being printed as fit"
        )));
    }
    Ok(CheckedTier { tier: tier as u32, ms, kv_bytes: plan.kv_bytes, demand_bytes: plan.demand_bytes })
}

/// The terminal ladder line the judge keys on.
pub fn ladder_ok_line(tiers: &[u32], total_ms: u128, approved: bool) -> String {
    format!(
        "mimo26f-p5d2-ladder OK tiers={} tokens={} total_ms={} long_lease={} judge=fit",
        tiers.len(),
        tiers.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","),
        total_ms,
        if approved { "approved" } else { "none" }
    )
}

pub fn ladder_fail_line(reason: &str) -> String {
    format!("mimo26f-p5d2-ladder FAIL reason={reason}")
}

/// The named per-rung budget refusal (the e5 leg-budget shape).
pub fn budget_refusal(tier: u32, ms: u128, budget_ms: u128) -> String {
    format!(
        "p5d2: tier {tier} exceeded its {} min budget ({ms} ms > {budget_ms} ms); the ladder stops \
         here instead of burning the lease",
        budget_ms / 60_000
    )
}

/// The named total-budget refusal.
pub fn total_budget_refusal(total_ms: u128, budget_ms: u128) -> String {
    format!(
        "p5d2: the ladder total exceeded its {} min budget ({total_ms} ms > {budget_ms} ms); the \
         next rung is not started",
        budget_ms / 60_000
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_128k_and_256k_rungs_are_the_b7_geometry_and_the_1m_split() {
        // 128K: 1024 blocks, 855 resident / 169 host (6842/8192 of 1024 = 855.25, a floor).
        let a = TierPlan::plan(131_072, false).expect("128K plans");
        assert_eq!(a.blocks, 1024);
        assert_eq!(a.resident_blocks, 855);
        assert_eq!(a.host_blocks, 169);
        assert_eq!(a.kv_row_bytes, 656);
        assert_eq!(a.indexer_row_bytes, 132);
        assert_eq!(a.kv_rows, 131_072 * 78);
        assert_eq!(a.kv_bytes, 131_072 * 78 * 656);
        assert_eq!(a.indexer_k_rows, 131_072 * 21);
        assert_eq!(a.indexer_bytes, 131_072 * 21 * 132);
        assert_eq!(a.demand_bytes, 131_072 * 53_940);
        assert_eq!(a.tier_budget + a.host_budget, a.demand_bytes);
        let b = TierPlan::plan(262_144, false).expect("256K plans");
        assert_eq!(b.blocks, 2048);
        assert_eq!(b.resident_blocks, 1710);
        assert_eq!(b.host_blocks, 338);
        assert_eq!(b.demand_bytes, 2 * a.demand_bytes);
        // The B7 placement is the block split, in both rungs.
        for plan in [&a, &b] {
            let placement = plan.place().expect("the ledger places the split");
            assert_eq!(placement.device_bytes(), plan.tier_budget);
            assert_eq!(placement.spilled_bytes(), plan.host_budget);
        }
    }

    #[test]
    fn a_tier_above_the_ceiling_is_refused_by_name_without_an_approved_long_lease() {
        let err = TierPlan::plan(1 << 20, false).expect_err("1M needs approval");
        let text = err.to_string();
        assert!(text.contains("1048576"), "{text}");
        assert!(text.contains("approved long lease"), "{text}");
        assert!(text.contains(LADDER_APPROVAL_ENV), "{text}");
        // With the approval the same rung plans, and its split is the spec's 6842/1350.
        let plan = TierPlan::plan(1 << 20, true).expect("an approved 1M rung plans");
        assert_eq!(plan.blocks, 8192);
        assert_eq!(plan.resident_blocks, 6842);
        assert_eq!(plan.host_blocks, 1350);
        assert_eq!(plan.demand_bytes, 56_560_189_440);
        assert_eq!(plan.place().expect("placed").spilled_bytes(), 1350 * 6_904_320);
    }

    #[test]
    fn a_tier_that_cannot_be_split_or_tiered_is_refused_by_name() {
        for (tokens, want) in [
            (0u32, "zero-token"),
            (100, "not a multiple of 128"),
            (1 << 21, "exceeds the 1M ceiling"),
            (128, "single block"),
        ] {
            let err = TierPlan::plan(tokens, true).expect_err("refused");
            assert!(err.to_string().contains(want), "tier {tokens}: {err}");
        }
        // A budget that cannot hold the overflow is the ledger's named refusal, not a
        // silently widened one. 2048 blocks at a 1-block device tier: the spill is 2047
        // blocks against a host cap of 1 block.
        let plan = TierPlan::plan(262_144, false).expect("plans");
        let too_small = RankTierBudget::new(plan.block_bytes, plan.block_bytes).expect("budget");
        let err = too_small
            .place(0, plan.kv_bytes, plan.indexer_bytes, SpillPolicy::Spill)
            .expect_err("the host tier cannot hold the overflow");
        let text = err.to_string();
        assert!(text.contains("rank 0"), "{text}");
        assert!(text.contains("host tier budget"), "{text}");
    }

    #[test]
    fn a_ladder_rung_moves_one_batch_per_tier_step_and_spills_at_the_boundary() {
        // 1024 tokens is the smallest rung with two host blocks (8 blocks, 6 resident,
        // 2 spilled). The 256-token rung has one spill, so it cannot see the step rhythm:
        // that is why the missing `refresh` escaped the suite and died on the lease.
        let forward = ForwardEvidence::new(&[3, 5, 7], 64, 0x46f1_ad7d_9536_1ef6).expect("fwd");
        let plan = TierPlan::plan(1024, false).expect("1024 plans");
        assert_eq!(plan.blocks, 8);
        assert_eq!(plan.resident_blocks, 6);
        assert_eq!(plan.host_blocks, 2);
        let outcome = run_tier(1024, false, Some(&forward)).expect("a two-spill rung runs");

        // The split and the spill boundary: nothing spills early or late.
        assert_eq!(outcome.spills, plan.host_blocks as u64);
        assert_eq!(outcome.first_spilled_block, Some(plan.resident_blocks));
        assert_eq!(outcome.spill_bytes, plan.host_budget);
        assert!(outcome.spill_roundtrip, "the last spilled block round-trips exactly");
        assert_ne!(outcome.device_row_sha, 0);

        // The rhythm: one batch per tier step and one step per batch.
        assert_eq!(outcome.move_batches, plan.host_blocks as u64);
        assert_eq!(outcome.tier_steps, outcome.move_batches);

        // Every packed row was written: positions x 78 MLA, positions x 21 indexer-K.
        assert_eq!(outcome.mla_rows_written, 1024 * 78);
        assert_eq!(outcome.indexer_k_rows_written, 1024 * 21);
        assert_eq!(outcome.mla_rows_written, plan.kv_rows);
        assert_eq!(outcome.indexer_k_rows_written, plan.indexer_k_rows);

        // The batching witness: one block-granular bulk call per block. A regression to the
        // per-row path (12,672 calls per block) fails here, before a lease can stall on it.
        assert_eq!(outcome.calls_per_block, 1);
        assert_eq!(outcome.write_calls, plan.blocks as u64);
        assert!(
            outcome.write_ms + outcome.spill_ms + outcome.readback_ms <= outcome.ms,
            "the phase clock must be a partition of the rung wallpaper: {} + {} + {} > {}",
            outcome.write_ms,
            outcome.spill_ms,
            outcome.readback_ms,
            outcome.ms
        );
        let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
        assert!(line.contains("write_api=fill_blocks calls_per_block=1"), "{line}");
        assert!(line.contains(&format!("write_calls={}", plan.blocks)), "{line}");

        // The reported line still says spilled == host_bytes == spill_bytes, and its
        // arithmetic is unchanged (the checker recomputes it from the geometry).
        let checked = check_tier_line(&line, false).expect("the line recomputes");
        assert_eq!(checked.tier, 1024);
        assert_eq!(checked.kv_bytes, 1024 * 78 * 656);
        let fields = super::parse_fields(&line);
        let spilled = super::number(&fields, "spilled").expect("spilled");
        let host_bytes = super::number(&fields, "host_bytes").expect("host_bytes");
        let spill_bytes = super::number(&fields, "spill_bytes").expect("spill_bytes");
        assert_eq!(spilled, plan.host_budget);
        assert_eq!(host_bytes, spilled);
        assert_eq!(spill_bytes, spilled);
        assert!(line.contains("spill_roundtrip=exact"), "{line}");

        // The contract the rhythm rests on, exercised directly: `refresh` opens exactly
        // one batch slot, and a second move before the next refresh is the tier's own
        // named refusal. A ladder that forgot the refresh is therefore refused, never
        // silently double-spilled.
        use crate::kv_tier::{HostTwinArena, KvTierConfig};
        let cfg = tier_kv_config(256).expect("the 256-token geometry");
        let mut arena = HostTwinArena::new(cfg.clone(), 2).expect("two-block arena");
        let table: Vec<u32> = (0..2).collect();
        let req = arena.attach_request(&table).expect("request");
        let mut tier = KvTier::new(KvTierConfig::for_kv(&cfg, 2, 2).expect("tier config"))
            .expect("tier");
        assert_eq!(tier.step(), 0);
        assert!(!tier.moved_this_step());
        tier.move_to_host(&mut arena, req, &[0]).expect("step 0's one batch");
        assert!(tier.moved_this_step());
        let err = tier
            .move_to_host(&mut arena, req, &[1])
            .expect_err("a second batch in the same step is refused");
        assert_eq!(
            err.to_string(),
            "kv-tier: step 0 already moved a batch (one batch per step)",
            "the ladder rhythm must honour the tier's exact one-batch-per-step refusal"
        );
        // The step boundary reopens exactly one slot; the next batch then succeeds.
        tier.refresh();
        assert_eq!(tier.step(), 1);
        assert!(!tier.moved_this_step());
        tier.move_to_host(&mut arena, req, &[1]).expect("step 1's one batch");
        assert_eq!(tier.batch_log().len(), 2);
        tier.verify_queue_integrity().expect("integrity after the two steps");
    }

    #[test]
    fn the_line_checker_refuses_each_contradiction() {
        let forward = ForwardEvidence::new(&[3, 5, 7], 64, 0x46f1_ad7d_9536_1ef6).expect("fwd");
        let outcome = run_tier(256, false, Some(&forward)).expect("runs");
        let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
        check_tier_line(&line, false).expect("the good line is accepted");
        // (1) a rung whose arithmetic does not add up.
        let shifted = line.replace("device_bytes=6904320", "device_bytes=6904319");
        assert!(check_tier_line(&shifted, false).is_err(), "device+host must add up");
        // (2) a rung that claims fit while its spill exceeds the device tier.
        let over = line.replace("spilled=6904320", "spilled=9904320");
        let err = check_tier_line(&over, false).expect_err("spilled > budget is refused");
        assert!(err.to_string().contains("spilled"), "{err}");
        // (3) a rung whose spill did not round-trip.
        let lost = line.replace("spill_roundtrip=exact", "spill_roundtrip=lost");
        assert!(check_tier_line(&lost, false).is_err());
        // (4) a rung with a placeholder logits hash.
        let zero = line.replace("logits_sha=46f1ad7d95361ef6", "logits_sha=0000000000000000");
        assert!(check_tier_line(&zero, false).is_err());
        // (5) a rung over its own budget is not `fit`.
        let slow = line.replace(" ms=", " ms=700000");
        assert!(check_tier_line(&slow, false).is_err());
        // (6) a per-row regression is refused by the calls_per_block witness.
        let per_row = line.replace("calls_per_block=1", "calls_per_block=12672");
        let err = check_tier_line(&per_row, false).expect_err("per-row writes are refused");
        assert!(err.to_string().contains("calls_per_block"), "{err}");
        // (7) the phase clock may not exceed the rung's own wall clock.
        let split = line.replace("write_ms=", "write_ms=700000");
        assert!(check_tier_line(&split, false).is_err());
        // (8) a 1M rung line is refused without the approval.
        let one_m = TierPlan::plan(1 << 20, true).expect("plans");
        assert!(TierPlan::plan(one_m.tier, false).is_err());
        // (9) a line without the device-sim witness is not a judged shape.
        let no_sim = line.replace("device_sim=sparse ", "");
        let err = check_tier_line(&no_sim, false).expect_err("the shape witness is required");
        assert!(err.to_string().contains("device_sim"), "{err}");
        // (10) an unknown shape is refused by name.
        let half = line.replace("device_sim=sparse", "device_sim=half");
        let err = check_tier_line(&half, false).expect_err("an unknown shape is refused");
        assert!(err.to_string().contains("neither `sparse` nor `full`"), "{err}");
        // (11) the build/fill split is the write clock: a line whose two stage clocks do not
        // add up to `write_ms` is refused, so the split cannot become decoration.
        let bad_split = line.replace("fill_ms=", "fill_ms=9");
        let err = check_tier_line(&bad_split, false).expect_err("a split that does not add up");
        assert!(err.to_string().contains("build_ms"), "{err}");
        assert!(err.to_string().contains("fill_ms"), "{err}");
    }

    /// A test sink: the rung's progress/stall lines are values the test can judge.
    #[derive(Clone, Default)]
    struct LineLog {
        lines: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    }

    impl LadderLog for LineLog {
        fn emit(&mut self, line: &str) {
            self.lines.lock().expect("line log").push(line.to_string());
        }
    }

    impl LineLog {
        fn lines(&self) -> Vec<String> {
            self.lines.lock().expect("line log").clone()
        }
    }

    /// Run one rung with injected instrumentation and a stage hook, and return its lines.
    fn run_with_lines(
        tier: u32,
        instrument: LoopInstrumentation,
        hook: &mut dyn FnMut(LoopStage),
    ) -> (Result<TierOutcome>, Vec<String>) {
        let sink = LineLog::default();
        let handle = sink.clone();
        let log: SharedLog = std::sync::Arc::new(std::sync::Mutex::new(Box::new(sink)));
        let outcome = run_tier_instrumented(
            tier,
            false,
            None,
            DeviceSim::Sparse,
            RungPlacement::Tiered,
            None,
            instrument,
            &log,
            hook,
        );
        (outcome, handle.lines())
    }

    #[test]
    fn the_progress_lines_land_on_the_boundaries_and_reconcile_with_the_final_rung() {
        // Gate (a), block-loop progress: the 8-block rung with N=2 must emit one line at 2/8, 4/8,
        // 6/8 and 8/8, with monotone counters whose final values are the rung's own.
        let instrument = LoopInstrumentation { progress_blocks: 2, stall_ms: 0 };
        let mut no_hook = |_stage: LoopStage| {};
        let (outcome, lines) = run_with_lines(1024, instrument, &mut no_hook);
        let outcome = outcome.expect("the instrumented rung runs");
        let plan = TierPlan::plan(1024, false).expect("the rung plans");
        assert_eq!(plan.blocks, 8);
        assert!(
            lines.iter().all(|line| line.starts_with("mimo26f-p5d2-progress detail ")),
            "only the periodic lines are emitted on a healthy rung: {lines:?}"
        );
        assert_eq!(lines.len(), 4, "8 blocks / every 2 = 4 boundary lines: {lines:?}");

        let mut previous = [0u64; 6];
        let mut previous_at = 0u64;
        for (index, line) in lines.iter().enumerate() {
            let fields = parse_fields(line);
            let want_block = 2 * (index as u64 + 1);
            assert_eq!(field(&fields, "tier").expect("tier"), "1024", "{line}");
            assert_eq!(
                field(&fields, "block").expect("block"),
                format!("{want_block}/{}", plan.blocks),
                "{line}"
            );
            let at = number(&fields, "at_ms").expect("at_ms");
            let write = number(&fields, "write_ms").expect("write_ms");
            let build = number(&fields, "build_ms").expect("build_ms");
            let fill = number(&fields, "fill_ms").expect("fill_ms");
            let spill = number(&fields, "spill_ms").expect("spill_ms");
            let resident = number(&fields, "resident").expect("resident");
            let host = number(&fields, "host").expect("host");
            // The split is the write clock, and the resident/host bytes are the completed
            // blocks' arithmetic (the device tier fills first, then the overflow spills).
            assert_eq!(build + fill, write, "the split must add up: {line}");
            let resident_blocks = want_block.min(plan.resident_blocks as u64);
            let host_blocks = want_block - resident_blocks;
            assert_eq!(resident, resident_blocks * plan.block_bytes, "{line}");
            assert_eq!(host, host_blocks * plan.block_bytes, "{line}");
            assert!(at >= previous_at, "at_ms must be monotone: {line}");
            let counters = [write, build, fill, spill, resident, host];
            for (got, before) in counters.iter().zip(previous) {
                assert!(*got >= before, "counters must be monotone: {line}");
            }
            previous = counters;
            previous_at = at;
        }

        // The final progress line is the rung's own numbers.
        let last = parse_fields(lines.last().expect("a final progress line"));
        assert_eq!(field(&last, "block").expect("block"), "8/8");
        assert_eq!(number(&last, "write_ms").expect("write"), outcome.write_ms as u64);
        assert_eq!(number(&last, "build_ms").expect("build"), outcome.build_ms as u64);
        assert_eq!(number(&last, "fill_ms").expect("fill"), outcome.fill_ms as u64);
        assert_eq!(number(&last, "spill_ms").expect("spill"), outcome.spill_ms as u64);
        assert_eq!(number(&last, "resident").expect("resident"), plan.tier_budget);
        assert_eq!(number(&last, "host").expect("host"), plan.host_budget);
        assert_eq!(outcome.build_ms + outcome.fill_ms, outcome.write_ms);

        // Gate (d): the final rung line keeps every earlier field and adds the split; the
        // checker still recomputes the whole line.
        let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
        for key in [
            "tier=1024 ",
            "layers=78",
            "full_layers=21",
            "blocks=8 ",
            "resident_blocks=6",
            "host_blocks=2",
            "kv_row_bytes=656",
            "indexer_row_bytes=132",
            "kv_rows=",
            "kv_bytes=",
            "indexer_k_rows=",
            "indexer_bytes=",
            "demand_bytes=",
            "device_bytes=",
            "host_bytes=",
            "spilled=",
            "tier_budget=",
            "host_budget=",
            "spills=2",
            "spill_bytes=",
            "resident_host_bytes=",
            "peak_host_bytes=",
            "device_sim=sparse",
            "write_api=fill_blocks",
            "calls_per_block=1",
            "write_calls=8 ",
            "spill_ms=",
            "readback_ms=",
            "device_row_sha=",
            "spill_roundtrip=exact",
            "judge=fit",
            "build_ms=",
            "fill_ms=",
        ] {
            assert!(line.contains(key), "the final rung line dropped {key}: {line}");
        }
        let rung = parse_fields(&line);
        assert_eq!(
            number(&rung, "build_ms").expect("build"),
            number(&last, "build_ms").expect("progress build")
        );
        assert_eq!(
            number(&rung, "fill_ms").expect("fill"),
            number(&last, "fill_ms").expect("progress fill")
        );
        check_tier_line(&line, false).expect("the additive fields do not move the judged line");
    }

    #[test]
    fn the_stall_guard_fires_by_name_with_a_tiny_stall_ms_and_a_sleeping_stub() {
        // Gate (b), block-loop stall guard: `IG_MIMO26F_P5D2_STALL_MS` resolves into `stall_ms` in
        // production; the test sets the tiny threshold directly (no process-global env) and
        // sleeps inside `build` so the stall line must name that stage and the in-flight
        // block. 512 tokens = 4 blocks, 3 resident / 1 host.
        let instrument = LoopInstrumentation { progress_blocks: 1, stall_ms: 25 };
        let mut slept = false;
        let mut stub = |stage: LoopStage| {
            if stage == LoopStage::Build && !slept {
                slept = true;
                std::thread::sleep(std::time::Duration::from_millis(150));
            }
        };
        let (outcome, lines) = run_with_lines(512, instrument, &mut stub);
        let err = outcome.expect_err("the stalled block loop is refused");
        let text = err.to_string();
        assert!(text.contains("stalled-block-loop"), "{text}");
        assert!(text.contains("last_stage=build"), "{text}");
        assert!(text.contains("tier=512 block=1/4"), "{text}");

        let stall_lines: Vec<_> =
            lines.iter().filter(|line| line.starts_with("mimo26f-p5d2-stall detail ")).collect();
        assert_eq!(stall_lines.len(), 1, "one stall witness: {lines:?}");
        assert!(
            stall_lines[0].contains("tier=512 block=1/4 last_stage=build"),
            "{}",
            stall_lines[0]
        );
        let budget_lines: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("mimo26f-p5d2-budget FAIL reason=stalled-block-loop"))
            .collect();
        assert_eq!(budget_lines.len(), 1, "the refusal is named once: {lines:?}");
        assert!(slept, "the sleeping stub ran");
    }

    #[test]
    fn the_progress_and_stall_knobs_resolve_with_the_documented_defaults() {
        assert_eq!(LoopInstrumentation::resolve(None, None), LoopInstrumentation::DEFAULT);
        assert_eq!(
            LoopInstrumentation::resolve(Some("4"), Some("250")),
            LoopInstrumentation { progress_blocks: 4, stall_ms: 250 }
        );
        assert_eq!(
            LoopInstrumentation::resolve(Some("0"), Some("0")),
            LoopInstrumentation { progress_blocks: 0, stall_ms: 0 }
        );
        // A blank or unparsable value is the default, never a silent zero: a typo must not
        // turn the stall guard off.
        for bad in ["", " ", "abc", "-1", "1.5"] {
            assert_eq!(
                LoopInstrumentation::resolve(Some(bad), Some(bad)),
                LoopInstrumentation::DEFAULT,
                "{bad:?}"
            );
        }
    }


    #[test]
    fn a_skipped_forward_rung_reports_no_logits_and_the_checker_refuses_each_claim() {
        // The default ladder is forward-free: the rung proves its tier movement and says
        // honestly that no logits were produced.
        let outcome = run_tier(256, false, None).expect("a forward-free rung runs");
        let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
        assert!(line.contains("logits_basis=skipped reason=no-forward"), "{line}");
        for key in ["top1=", "logits_sha=", "forward_tokens=", "prompt="] {
            assert!(!line.contains(key), "a skipped rung must not claim {key}: {line}");
        }
        check_tier_line(&line, false).expect("the skipped line recomputes");

        // A skipped rung that smuggles a logits claim back in is refused by name.
        let claims_top1 = line.replace("logits_basis=skipped", "top1=64 logits_basis=skipped");
        let err = check_tier_line(&claims_top1, false).expect_err("top1 while skipped is red");
        assert!(err.to_string().contains("claims top1"), "{err}");
        let wrong_reason = line.replace("reason=no-forward", "reason=disabled");
        assert!(check_tier_line(&wrong_reason, false).is_err());
        // The tier movement evidence is still load-bearing: a zero device-row hash is a
        // placeholder, not a readback.
        let zero_row = line.replace("device_row_sha=", "device_row_sha=000000000000");
        assert!(check_tier_line(&zero_row, false).is_err(), "{zero_row}");
        let lost = line.replace("spill_roundtrip=exact", "spill_roundtrip=lost");
        assert!(check_tier_line(&lost, false).is_err());
    }

    #[test]
    fn a_one_m_class_skip_needs_the_approved_lease_and_the_deferred_marker() {
        // The 1M class may skip the real forward only when the long lease is approved and
        // the line names the work item that owes the logits. This is the
        // helper the line checker uses, exercised directly so no 56 GB arena is allocated.
        let missing = super::parse_fields(
            "tier=1048576 logits_basis=skipped reason=no-forward device_row_sha=0123456789abcdef",
        );
        let err =
            check_logits_fields(&missing, 1_048_576, true).expect_err("1M skip needs the marker");
        assert!(err.to_string().contains("logits_deferred=P6-W5"), "{err}");

        // Without the approved long lease the skip is red even when the marker is present.
        let unapproved = super::parse_fields(
            "tier=1048576 logits_basis=skipped reason=no-forward logits_deferred=P6-W5 \
             device_row_sha=0123456789abcdef",
        );
        let err = check_logits_fields(&unapproved, 1_048_576, false)
            .expect_err("1M skip needs approval");
        assert!(err.to_string().contains("approved long lease"), "{err}");

        // The approved deferral is the one accepted shape; any other marker value is red.
        let deferred = super::parse_fields(
            "tier=1048576 logits_basis=skipped reason=no-forward logits_deferred=P6-W5 \
             device_row_sha=0123456789abcdef",
        );
        check_logits_fields(&deferred, 1_048_576, true).expect("the approved deferral is accepted");
        let wrong = super::parse_fields(
            "tier=1048576 logits_basis=skipped reason=no-forward logits_deferred=P6-W4 \
             device_row_sha=0123456789abcdef",
        );
        let err = check_logits_fields(&wrong, 1_048_576, true)
            .expect_err("a different work item is red");
        assert!(err.to_string().contains("must be `P6-W5`"), "{err}");

        // The marker is a 1M-class statement: a normal rung may never borrow it.
        let borrowed = super::parse_fields(
            "tier=262144 logits_basis=skipped reason=no-forward logits_deferred=P6-W5 \
             device_row_sha=0123456789abcdef",
        );
        let err =
            check_logits_fields(&borrowed, 262_144, false).expect_err("a low rung cannot defer");
        assert!(err.to_string().contains("not 1M-class"), "{err}");

        // Gate (b), one-pass forward: a 1M rung with the one-pass forward's real logits and no
        // deferral marker is the accepted shape.
        let ok = super::parse_fields(
            "tier=1048576 logits_basis=prompt-host-decode forward_tokens=3 prompt=3,5,7 \
             top1=64 logits_sha=46f1ad7d95361ef6 forward_passes=1 forward_ms=1200 \
             device_row_sha=0123456789abcdef",
        );
        check_logits_fields(&ok, 1_048_576, true).expect("the real-forward 1M claim is accepted");
        // Gate (c): the real basis and the deferral marker cannot both be true.
        let real_with_marker = super::parse_fields(
            "tier=1048576 logits_basis=prompt-host-decode forward_tokens=3 prompt=3,5,7 \
             top1=64 logits_sha=46f1ad7d95361ef6 forward_passes=1 forward_ms=1200 \
             logits_deferred=P6-W5 device_row_sha=0123456789abcdef",
        );
        let err = check_logits_fields(&real_with_marker, 1_048_576, true)
            .expect_err("a real forward cannot also defer");
        assert!(err.to_string().contains("logits_deferred"), "{err}");
        // The retired per-token walk is not a valid pass count; neither is a missing one.
        let no_passes = super::parse_fields(
            "tier=1048576 logits_basis=prompt-host-decode forward_tokens=3 prompt=3,5,7 \
             top1=64 logits_sha=46f1ad7d95361ef6 forward_ms=1200 \
             device_row_sha=0123456789abcdef",
        );
        let err = check_logits_fields(&no_passes, 1_048_576, true)
            .expect_err("a real basis needs forward_passes");
        assert!(err.to_string().contains("forward_passes"), "{err}");
        let walked = super::parse_fields(
            "tier=1048576 logits_basis=prompt-host-decode forward_tokens=3 prompt=3,5,7 \
             top1=64 logits_sha=46f1ad7d95361ef6 forward_passes=3 forward_ms=1200 \
             device_row_sha=0123456789abcdef",
        );
        let err = check_logits_fields(&walked, 1_048_576, true)
            .expect_err("the per-token walk is retired");
        assert!(err.to_string().contains("one-pass"), "{err}");
        // Gate (d): a skip that points at the deferral while claiming the forward ran is a
        // contradiction even before the skip's own field rules apply.
        let deferred_with_forward = super::parse_fields(
            "tier=1048576 logits_basis=skipped reason=no-forward logits_deferred=P6-W5 \
             forward_passes=1 device_row_sha=0123456789abcdef",
        );
        let err = check_logits_fields(&deferred_with_forward, 1_048_576, true)
            .expect_err("the marker and a run forward cannot coexist");
        assert!(err.to_string().contains("demonstrably ran the forward"), "{err}");
    }

    #[test]
    fn a_one_pass_forward_reports_one_pass_and_the_lane_anchor_is_checked() {
        let fit = ForwardEvidence::new(&[3, 5, 7], 64, 0x46f1_ad7d_9536_1ef6).expect("fwd");
        assert_eq!(fit.forward_passes, FORWARD_PASSES_ONE);
        assert_eq!(fit.forward_tokens, 3);
        let fields = logits_fields(1_048_576, true, Some(&fit));
        for key in [
            "forward_passes=1",
            "forward_ms=0",
            "logits_basis=prompt-host-decode",
            "top1=64",
            "logits_sha=46f1ad7d95361ef6",
        ] {
            assert!(fields.contains(key), "the real basis must state {key}: {fields}");
        }
        assert!(!fields.contains("logits_deferred"), "{fields}");
        // Gate (a): a host row with the token anchor and an in-process reference row that
        // matches bitwise is accepted. The digest is the live lane's host digest
        // (`787e2a096e1d68ee`), which the retired device-digest gate refused by design.
        let host = ForwardEvidence::one_pass(&[3, 5, 7], 64, 0x787e_2a09_6e1d_68ee, 9)
            .expect("fwd")
            .with_reference(0x787e_2a09_6e1d_68ee, 7);
        assert_eq!(host.anchor_name(), ANCHOR_HOST_IN_PROCESS);
        let host_fields = host.anchor_fields();
        for want in [
            "logits_basis=host-prefill",
            "anchor=host-in-process",
            "reference_sha=787e2a096e1d68ee",
        ] {
            assert!(host_fields.contains(want), "the host line states {want}: {host_fields}");
        }
        assert!(
            !host_fields.contains(ANCHOR_DEVICE),
            "a host row may never claim the device anchor: {host_fields}"
        );
        check_lane_anchor(&host).expect("a host row is anchored against its own reference");

        // Gate (d): the same host path must reproduce itself bitwise, or the run stops.
        let divergent = ForwardEvidence::one_pass(&[3, 5, 7], 64, 0x787e_2a09_6e1d_68ee, 9)
            .expect("fwd")
            .with_reference(0x787e_2a09_6e1d_68ef, 7);
        let err = check_lane_anchor(&divergent).expect_err("a divergent reference row is red");
        assert!(err.to_string().contains("787e2a096e1d68ee"), "{err}");
        assert!(err.to_string().contains("787e2a096e1d68ef"), "{err}");
        assert!(err.to_string().contains("bitwise"), "{err}");

        // A host row with no reference row has no host anchor at all, so it is refused
        // instead of being compared to the device digest.
        let unanchored = ForwardEvidence::one_pass(&[3, 5, 7], 64, 0x787e_2a09_6e1d_68ee, 9)
            .expect("fwd");
        let err = check_lane_anchor(&unanchored).expect_err("no reference row is not an anchor");
        assert!(err.to_string().contains("no in-process reference row"), "{err}");
        // The token anchor is basis-independent: `top1=64` is the shared coordinate.
        let moved_top1 = ForwardEvidence::one_pass(&[3, 5, 7], 65, 0x787e_2a09_6e1d_68ee, 9)
            .expect("fwd")
            .with_reference(0x787e_2a09_6e1d_68ee, 7);
        assert!(check_lane_anchor(&moved_top1).is_err(), "a moved lane top-1 is refused");

        // The device basis keeps its recorded digest: it *is* the same code path as the
        // anchor, so a digest equality is the right gate there.
        let device =
            ForwardEvidence::device_forward(&[3, 5, 7], 64, LANE_ANCHOR_LOGITS_SHA).expect("fwd");
        assert_eq!(device.basis, LogitsBasis::DeviceForward);
        assert_eq!(device.anchor_name(), ANCHOR_DEVICE);
        assert!(device
            .anchor_fields()
            .contains("logits_basis=device-forward anchor=device-46f1ad7d"));
        check_lane_anchor(&device).expect("the device row reproduces the recorded anchor");
        let moved =
            ForwardEvidence::device_forward(&[3, 5, 7], 64, LANE_ANCHOR_LOGITS_SHA ^ 1)
                .expect("fwd");
        let err = check_lane_anchor(&moved).expect_err("a moved device digest stops the run");
        assert!(err.to_string().contains("46f1ad7d95361ef6"), "{err}");

        let other = ForwardEvidence::new(&[1, 2, 3], 7, 0x0123_4567_89ab_cdef).expect("fwd");
        check_lane_anchor(&other).expect("another prompt has no recorded anchor");
        // The producer's measured clock is carried, not synthesised.
        let timed = ForwardEvidence::one_pass(&[3, 5, 7], 64, 0x46f1_ad7d_9536_1ef6, 1234)
            .expect("fwd");
        assert_eq!(timed.forward_ms, 1234);
        assert!(logits_fields(262_144, false, Some(&timed)).contains("forward_ms=1234"));
    }

    #[test]
    fn the_forward_progress_knob_resolves_with_the_documented_default() {
        // The production value is env-backed; the pure resolver is what the producer and the
        // fixtures share. `0` disables only the heartbeat, never the begin/end lines.
        assert_eq!(super::resolve_forward_progress(None).expect("default"), FORWARD_PROGRESS_MS_DEFAULT);
        assert_eq!(super::resolve_forward_progress(Some("0")).expect("off"), 0);
        assert_eq!(super::resolve_forward_progress(Some("1500")).expect("custom"), 1500);
        assert!(super::resolve_forward_progress(Some("soon")).is_err());
        let line = super::forward_progress_line(&[3, 5, 7], "begin", 0);
        for want in [
            "phase=begin",
            "prompt=3,5,7",
            "forward_tokens=3",
            "layers=78",
            "forward_passes=1",
            "at_ms=0",
            "judge=none",
        ] {
            assert!(line.contains(want), "the heartbeat names {want}: {line}");
        }
    }

    #[test]
    fn the_deferred_marker_is_emitted_only_for_an_approved_one_m_skip() {
        let forward = ForwardEvidence::new(&[3, 5, 7], 64, 0x46f1_ad7d_9536_1ef6).expect("fwd");
        let one_m = logits_fields(1_048_576, true, None);
        assert!(one_m.contains("logits_basis=skipped reason=no-forward"), "{one_m}");
        assert!(one_m.contains("logits_deferred=P6-W5"), "{one_m}");
        // The same tier without the lease or with a real forward carries no deferral marker.
        assert!(!logits_fields(1_048_576, false, None).contains("logits_deferred"));
        assert!(!logits_fields(1_048_576, true, Some(&forward)).contains("logits_deferred"));
        // And an ordinary rung never gets the marker, approved or not.
        assert!(!logits_fields(262_144, true, None).contains("logits_deferred"));
        assert!(!logits_fields(262_144, false, None).contains("logits_deferred"));

        // The producer-side line checker accepts the exact 1M deferred shape the producer
        // emits and refuses it without the marker or without the approval: the judge and the
        // producer cannot drift apart on the shape of the relaxed line. The peak is the
        // sparse bound (`host_bytes + 2 x block_bytes`), not the 47.2 GB device twin.
        let line = "mimo26f-p5d2-tier detail tier=1048576 layers=78 full_layers=21 blocks=8192 \
                    resident_blocks=6842 host_blocks=1350 kv_row_bytes=656 indexer_row_bytes=132 \
                    kv_rows=81788928 kv_bytes=53653536768 indexer_k_rows=22020096 \
                    indexer_bytes=2906652672 demand_bytes=56560189440 device_bytes=47239357440 \
                    host_bytes=9320832000 spilled=9320832000 tier_budget=47239357440 \
                    host_budget=9320832000 spills=1350 spill_bytes=9320832000 \
                    resident_host_bytes=47239357440 peak_host_bytes=9334640640 device_sim=sparse \
                    ms=8000 budget_ms=600000 write_api=fill_blocks calls_per_block=1 \
                    write_calls=8192 write_ms=5333 build_ms=3600 fill_ms=1733 spill_ms=1333 \
                    readback_ms=400 \
                    logits_basis=skipped reason=no-forward logits_deferred=P6-W5 \
                    device_row_sha=0123456789abcdef spill_roundtrip=exact judge=fit";
        check_tier_line(line, true).expect("the deferred 1M line is accepted");
        let no_marker = line.replace(" logits_deferred=P6-W5", "");
        let err =
            check_tier_line(&no_marker, true).expect_err("the 1M line needs the marker");
        assert!(err.to_string().contains("logits_deferred=P6-W5"), "{err}");
        assert!(check_tier_line(line, false).is_err(), "1M needs the approval");

        // Gate (c): the 1M-class full twin is refused **by name**, and the refusal says what
        // the sparse shape keeps. The pre-#172 peak is also refused by the bound, so the old
        // number cannot be pasted in with a full twin either.
        let full = line.replace("device_sim=sparse", "device_sim=full");
        let err = check_tier_line(&full, true).expect_err("a 1M full twin is refused by name");
        assert!(err.to_string().contains("1M-class"), "{err}");
        assert!(err.to_string().contains("device_sim=sparse"), "{err}");
        let old_peak = line.replace("peak_host_bytes=9334640640", "peak_host_bytes=47253166080");
        let err = check_tier_line(&old_peak, true).expect_err("the full-twin peak is too high");
        assert!(err.to_string().contains("sparse bound"), "{err}");
    }

    #[test]
    fn the_two_default_rungs_produce_their_lines_in_process_in_seconds() {
        // The host-twin arena is the sandbox stand-in for the lease: `run_tier` is the exact
        // code the producer runs, so the default 128K/256K rung lines must be produced here
        // in-process in seconds, never only on a lease. This is the regression gate for
        // "the lane emitted no rung line": a rung that stalls or a line that
        // stops parsing fails locally.
        let forward = ForwardEvidence::new(&[3, 5, 7], 64, 0x46f1_ad7d_9536_1ef6).expect("fwd");
        // A debug build of this byte loop path is ~8x slower than the release lane (the
        // host-twin measurement and `scripts/mimo26f/unit-suite.sh` are release). The debug
        // suite therefore exercises the identical two-rung shape at 1024/2048 tokens and the
        // release suite runs the actual default 128K/256K rungs; either way two rung lines
        // are produced and recounted in-process, in seconds.
        let tiers: &[u32] = if cfg!(debug_assertions) {
            &[1024, 2048]
        } else {
            &DEFAULT_TIERS
        };
        let mut total_ms = 0u128;
        for &tier in tiers {
            let clock = Instant::now();
            let outcome = run_tier(tier, false, Some(&forward)).expect("the rung runs");
            let wall_ms = clock.elapsed().as_millis();
            let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
            check_tier_line(&line, false).expect("the rung line recomputes");
            assert!(line.contains(&format!("tier={tier} ")), "{line}");
            assert!(line.contains("spill_roundtrip=exact"), "{line}");
            assert!(line.contains("calls_per_block=1"), "{line}");
            assert!(
                wall_ms < 120_000,
                "the {tier}-token rung took {wall_ms} ms in-process (the host twin measured \
                 ~9.7 s / ~20.4 s)"
            );
            total_ms += outcome.ms;
        }
        assert!(total_ms > 0, "the two rungs must report a wall clock");
    }

    #[test]
    fn a_sparse_rung_peaks_at_the_spill_payload_plus_two_blocks() {
        // Gate (a), sparse device tier: the rung's host peak is the **real spill payload**
        // plus the one-block stage and the last resident block, never the device tier or the
        // demand. 2048 tokens = 16 blocks, 13 resident / 3 host, so the sparse bound (3 host
        // blocks + 2) is far below the full-twin bound (13 device blocks + 2): the shapes are
        // distinguishable at this size.
        let plan = TierPlan::plan(2048, false).expect("the rung plans");
        assert_eq!(plan.blocks, 16);
        assert_eq!(plan.resident_blocks, 13);
        assert_eq!(plan.host_blocks, 3);
        let outcome = run_tier(2048, false, None).expect("the sparse rung runs");
        assert_eq!(outcome.device_sim, DeviceSim::Sparse, "the production rung is sparse");
        assert_eq!(
            outcome.resident_host_bytes, plan.tier_budget,
            "the byte field still accounts for the whole device tier"
        );
        let bound = plan.host_budget + 2 * plan.block_bytes;
        assert_eq!(
            outcome.peak_host_bytes, bound,
            "the sparse peak is exactly host_bytes + 2 x block_bytes (host {} + 2 x {})",
            plan.host_budget, plan.block_bytes
        );
        assert!(
            outcome.peak_host_bytes < plan.tier_budget,
            "the sparse peak {} must stay below the device tier {} it no longer twins",
            outcome.peak_host_bytes,
            plan.tier_budget
        );
        // The byte fields are the pre-change values for this rung: blocks * block_bytes is
        // the demand, the 6842:8192 split is the device/host budget, and the spill ledger
        // is the host budget. Only the peak witness (and the shape field) is new.
        let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
        let fields = super::parse_fields(&line);
        for (key, want) in [
            ("blocks", plan.blocks as u64),
            ("resident_blocks", plan.resident_blocks as u64),
            ("host_blocks", plan.host_blocks as u64),
            ("kv_rows", plan.kv_rows),
            ("kv_bytes", plan.kv_bytes),
            ("indexer_k_rows", plan.indexer_k_rows),
            ("indexer_bytes", plan.indexer_bytes),
            ("demand_bytes", plan.demand_bytes),
            ("device_bytes", plan.tier_budget),
            ("host_bytes", plan.host_budget),
            ("spilled", plan.host_budget),
            ("spill_bytes", plan.host_budget),
            ("spills", plan.host_blocks as u64),
            ("tier_budget", plan.tier_budget),
            ("host_budget", plan.host_budget),
            ("resident_host_bytes", plan.tier_budget),
        ] {
            assert_eq!(
                fields.get(key).map(String::as_str),
                Some(want.to_string().as_str()),
                "the sparse rung moved {key}: {line}"
            );
        }
        assert_eq!(fields.get("device_sim").map(String::as_str), Some("sparse"), "{line}");
        assert_eq!(plan.demand_bytes, plan.blocks as u64 * plan.block_bytes);
        check_tier_line(&line, false).expect("the sparse line recomputes");
        assert!(line.contains("spill_roundtrip=exact"), "{line}");
        assert!(line.contains("calls_per_block=1"), "{line}");
    }

    #[test]
    fn a_full_device_twin_is_refused_by_name_and_by_the_sparse_bound() {
        // Gate (c), full-twin refusal: the full device twin is the shape that froze both 1M lanes.
        // It is a construction, not a story: (1) the 1M class is refused before a byte is
        // allocated, (2) a low-tier full run reports `peak_host_bytes ~ tier_budget`, and its
        // line is refused by name, (3) a sparse line with a full-tier peak is refused by the
        // bound, so no measured full twin can be printed as fit.
        let one_m = TierPlan::plan(1 << 20, true).expect("the approved 1M plan");
        let err =
            run_tier_with(1 << 20, true, None, DeviceSim::Full, RungPlacement::Tiered, None)
            .expect_err("a 1M-class full twin is refused before it allocates");
        let text = err.to_string();
        assert!(text.contains("1M-class"), "{text}");
        assert!(text.contains("device_sim=sparse"), "{text}");
        assert!(text.contains("sparsely"), "{text}");

        let plan = TierPlan::plan(2048, false).expect("the low rung plans");
        let full =
            run_tier_with(2048, false, None, DeviceSim::Full, RungPlacement::Tiered, None)
            .expect("the low-tier full twin runs");
        assert_eq!(full.device_sim, DeviceSim::Full);
        assert!(
            full.peak_host_bytes >= plan.tier_budget,
            "the full twin must hold at least the device tier: {} < {}",
            full.peak_host_bytes,
            plan.tier_budget
        );
        assert!(
            full.peak_host_bytes > DeviceSim::Sparse.peak_bound(&plan),
            "the full twin reported peak_host_bytes={} against the sparse bound {}; the witness \
             is not measuring the device twin",
            full.peak_host_bytes,
            DeviceSim::Sparse.peak_bound(&plan)
        );
        let full_line = full.line(LADDER_TIER_BUDGET_MS, "fit");
        assert!(full_line.contains("device_sim=full"), "{full_line}");
        let err = check_tier_line(&full_line, false).expect_err("the full-twin line is refused");
        assert!(err.to_string().contains("device_sim=full"), "{err}");
        assert!(err.to_string().contains("sparse"), "{err}");

        // The sparse bound itself is load-bearing: the same sparse line with a peak at the
        // device tier (what a full twin measures) is refused by the bound, naming the tier.
        let sparse = run_tier(2048, false, None).expect("the sparse rung runs");
        let line = sparse.line(LADDER_TIER_BUDGET_MS, "fit");
        let forged = line.replace(
            &format!("peak_host_bytes={}", sparse.peak_host_bytes),
            &format!("peak_host_bytes={}", plan.tier_budget),
        );
        let err = check_tier_line(&forged, false).expect_err("a device-tier-sized peak is refused");
        assert!(err.to_string().contains("peak_host_bytes"), "{err}");
        assert!(err.to_string().contains("sparse bound"), "{err}");

        // And a sparse line whose payload is smaller than the real spill is refused too, so
        // the lower bound is a statement about the retained payload, not decoration.
        let thin = line.replace(
            &format!("peak_host_bytes={}", sparse.peak_host_bytes),
            &format!("peak_host_bytes={}", plan.block_bytes),
        );
        let err = check_tier_line(&thin, false).expect_err("a peak below the spill is refused");
        assert!(err.to_string().contains("host_bytes"), "{err}");
        let _ = one_m;
    }

    #[test]
    fn a_one_m_shaped_rung_is_sparse_and_costs_about_nine_gigabytes() {
        // Gate (b), 1M sparse cost: the 1M rung is the one the two frozen lanes could not pay
        // for. Its plan is recomputed here without allocating the 9.3 GB spill payload, and
        // the same code path is measured end to end on a scaled sink (1024 tokens: the same
        // 6842:8192 split, 78/21 layers and 6 904 320 B blocks, with 13.8 MB of host
        // payload and a 27.6 MB peak), so the bound is a construction plus a real
        // measurement, not a promise.
        let plan = TierPlan::plan(1 << 20, true).expect("the approved 1M plan");
        assert_eq!(plan.host_budget, 9_320_832_000, "the real 1M spill payload");
        assert_eq!(plan.tier_budget, 47_239_357_440, "the device tier it no longer twins");
        let sparse = DeviceSim::Sparse.peak_bound(&plan);
        assert_eq!(sparse, 9_334_640_640, "host_bytes + 2 x block_bytes");
        assert_eq!(sparse, plan.host_budget + 2 * plan.block_bytes);
        assert!(sparse < 9_400_000_000, "the 1M sparse peak must stay under ~9.4 GB: {sparse}");
        assert!(
            sparse * 5 < plan.tier_budget,
            "the sparse peak {sparse} must be far below the 47.2 GB device twin"
        );
        assert!(sparse * 6 < plan.demand_bytes, "and far below the 56.6 GB demand");
        // The earlier full-twin bound is what the frozen lane paid; the report names both.
        assert_eq!(DeviceSim::Full.peak_bound(&plan), 47_253_166_080);
        // The production shape and its physical device footprint.
        assert_eq!(DeviceSim::PRODUCTION, DeviceSim::Sparse);
        assert_eq!(DeviceSim::Sparse.device_physical_bytes(&plan), plan.block_bytes);
        assert_eq!(DeviceSim::Full.device_physical_bytes(&plan), plan.tier_budget);
        assert_eq!(DeviceSim::Sparse.name(), DeviceSim::FIELD.replace("device_sim", "sparse"));
        assert_eq!(DeviceSim::parse("sparse").expect("parses"), DeviceSim::Sparse);
        assert_eq!(DeviceSim::parse("full").expect("parses"), DeviceSim::Full);
        let err = DeviceSim::parse("half").expect_err("an unknown shape is refused");
        assert!(err.to_string().contains("neither `sparse` nor `full`"), "{err}");

        // The scaled sink: the same shape at 1024 tokens is measured, not just computed.
        let small = TierPlan::plan(1024, false).expect("the scaled rung plans");
        assert_eq!(
            (small.blocks, small.resident_blocks, small.host_blocks),
            (8, 6, 2),
            "the scaled rung is the same 6842:8192 shape"
        );
        let outcome = run_tier(1024, false, None).expect("the scaled rung runs");
        assert_eq!(outcome.device_sim, DeviceSim::Sparse);
        assert_eq!(outcome.peak_host_bytes, small.host_budget + 2 * small.block_bytes);
        assert!(
            outcome.peak_host_bytes <= 28_000_000,
            "the scaled sink stays small: {} B",
            outcome.peak_host_bytes
        );
        check_tier_line(&outcome.line(LADDER_TIER_BUDGET_MS, "fit"), false)
            .expect("the scaled line recomputes");
    }

    #[test]
    fn the_sparse_peak_bound_is_the_spill_payload_plus_two_blocks_for_every_rung() {
        // The bound is a property of the shape, not of one rung: for every ladder rung the
        // sparse peak is the real spill payload plus the stage and the retained block, and it
        // is strictly below the device tier the earlier full twin allocated. No arena is
        // allocated here, so the 1M rung is included.
        for (tier, approved) in
            [(1024u32, false), (2048, false), (131_072, false), (262_144, false), (1 << 20, true)]
        {
            let plan = TierPlan::plan(tier, approved).expect("the rung plans");
            let bound = DeviceSim::Sparse.peak_bound(&plan);
            assert_eq!(bound, plan.host_budget + 2 * plan.block_bytes, "tier {tier}");
            assert_eq!(DeviceSim::Sparse.device_physical_bytes(&plan), plan.block_bytes);
            assert!(
                bound < plan.tier_budget,
                "tier {tier}: sparse bound {bound} must stay below the device tier {}",
                plan.tier_budget
            );
            assert!(bound < plan.demand_bytes, "tier {tier}: and below the demand");
            assert!(
                DeviceSim::Full.peak_bound(&plan) > bound,
                "tier {tier}: the refused full twin bound must be the larger number"
            );
            // A full twin is refused by name on every rung, not silently planned.
            let err = DeviceSim::Full.refusal(tier).to_string();
            assert!(err.contains("device_sim="), "tier {tier}: {err}");
            if tier > LADDER_CEILING_TOKENS {
                assert!(err.contains("1M-class"), "tier {tier}: {err}");
                assert!(err.contains("sparsely"), "tier {tier}: {err}");
            } else {
                assert!(err.contains("only has the sparse simulation"), "tier {tier}: {err}");
            }
        }
    }

    /// The real 1M rung, as a manual witness: it allocates the real spill payload
    /// (9 320 832 000 B) and writes the whole 56.6 GB footprint through the tier, so it is
    /// ignored by default and run by hand when a host has ~10 GB of RAM:
    ///
    /// ```text
    /// cargo test --release --lib -- --ignored --nocapture the_one_m_rung
    /// ```
    ///
    /// It is the only test that can show the full 1M line end to end without a lease: the
    /// suite's gates use the scaled sink above.
    #[test]
    #[ignore = "manual 1M witness: allocates the real 9.3 GB spill payload"]
    fn the_one_m_rung_reports_the_sparse_peak_without_a_lease() {
        let plan = TierPlan::plan(1 << 20, true).expect("the approved 1M plan");
        let outcome = run_tier(1 << 20, true, None).expect("the 1M sparse rung runs");
        let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
        println!("{line}");
        assert_eq!(outcome.device_sim, DeviceSim::Sparse);
        assert_eq!(outcome.resident_host_bytes, plan.tier_budget);
        assert_eq!(outcome.peak_host_bytes, plan.host_budget + 2 * plan.block_bytes);
        assert!(outcome.peak_host_bytes < 9_400_000_000);
        assert!(outcome.spill_roundtrip);
        assert!(line.contains("device_sim=sparse"));
        check_tier_line(&line, true).expect("the 1M line recomputes");
    }

    #[test]
    fn a_corrupted_spill_fails_the_roundtrip_check() {
        // Gate (d): `spill_roundtrip=exact` is a comparison against the bytes the streamed
        // block had, so a spill that loses or changes a byte must be refused, not printed
        // as exact.
        let cfg = tier_kv_config(256).expect("the 256-token geometry");
        let mut stage = HostTwinArena::new(cfg.clone(), 1).expect("one-block stage");
        let req = stage.attach_request(&[0]).expect("stage request");
        let mut good = vec![0u8; cfg.block_bytes() as usize];
        write_block(&mut stage, req, &cfg, 0, 0, &mut good).expect("the stage write");
        let before = block_hash(&good);
        let table = [0u32, 1];

        // Positive control: the bytes the block had round-trip through the real spill path.
        let mut tier = KvTier::new(KvTierConfig::for_kv(&cfg, 2, 1).expect("tier config"))
            .expect("tier");
        let mut mover = SpillMover { payload: good.clone(), table: &table };
        spill_one_batch(&mut tier, &mut mover, req, 1).expect("the block spills");
        assert!(
            spill_roundtrip_exact(&tier, 1, before),
            "the exact spill must round-trip"
        );

        // A corrupted payload the tier installs for the same block is `lost`.
        let mut tier = KvTier::new(KvTierConfig::for_kv(&cfg, 2, 1).expect("tier config"))
            .expect("tier");
        let mut corrupt = good.clone();
        corrupt[7] ^= 0xff;
        let mut mover = SpillMover { payload: corrupt, table: &table };
        spill_one_batch(&mut tier, &mut mover, req, 1).expect("the tier moves the block");
        assert!(
            !spill_roundtrip_exact(&tier, 1, before),
            "a corrupted spill must be lost"
        );
        // The tier itself still thinks the block is a whole block: only the byte comparison
        // is what makes `exact` a claim.
        tier.verify_queue_integrity().expect("the corrupted slot is still a whole block");
    }

    #[test]
    fn the_recorded_128k_and_256k_byte_fields_do_not_move() {
        // Gate (b), recorded byte fields: the rung lines recorded on the B200 lease are
        // pinned here.
        // The streaming/sparse rewrites may change `ms` and add the peak/shape witnesses;
        // they may not move a byte field, a spill count, or the last device-resident row's
        // hash.
        const RECORDED: [(u32, [u64; 10], &str); 2] = [
            (
                131_072,
                [
                    1024,          // blocks
                    855,           // resident_blocks
                    169,           // host_blocks
                    10_223_616,    // kv_rows
                    6_706_692_096, // kv_bytes
                    2_752_512,     // indexer_k_rows
                    363_331_584,   // indexer_bytes
                    7_070_023_680, // demand_bytes
                    5_903_193_600, // tier_budget == device_bytes
                    1_166_830_080, // host_budget == host_bytes == spilled == spill_bytes
                ],
                "85dcfc4d97686419",
            ),
            (
                262_144,
                [
                    2048,
                    1710,
                    338,
                    20_447_232,
                    13_413_384_192,
                    5_505_024,
                    726_663_168,
                    14_140_047_360,
                    11_806_387_200,
                    2_333_660_160,
                ],
                "906b45dc284a9359",
            ),
        ];
        for &(tier, want, row_sha) in &RECORDED {
            let plan = TierPlan::plan(tier, false).expect("the recorded rung plans");
            let got = [
                plan.blocks as u64,
                plan.resident_blocks as u64,
                plan.host_blocks as u64,
                plan.kv_rows,
                plan.kv_bytes,
                plan.indexer_k_rows,
                plan.indexer_bytes,
                plan.demand_bytes,
                plan.tier_budget,
                plan.host_budget,
            ];
            assert_eq!(got, want, "the recorded byte fields of tier {tier} moved");
            // The rung really runs only in the release suite: a debug build of this byte loop
            // is ~8x slower, and the release run now holds the real spill payload (1.17 GB /
            // 2.33 GB) instead of the earlier full device twin (5.9 GB / 11.8 GB).
            if cfg!(debug_assertions) {
                continue;
            }
            let outcome = run_tier(tier, false, None).expect("the recorded rung runs");
            let line = outcome.line(LADDER_TIER_BUDGET_MS, "fit");
            check_tier_line(&line, false).expect("the recorded line still recomputes");
            // The twin's witness line: byte-for-byte comparable with the lease's line.
            println!("{line}");
            let fields = super::parse_fields(&line);
            for (key, value) in [
                ("blocks", want[0]),
                ("resident_blocks", want[1]),
                ("host_blocks", want[2]),
                ("kv_rows", want[3]),
                ("kv_bytes", want[4]),
                ("indexer_k_rows", want[5]),
                ("indexer_bytes", want[6]),
                ("demand_bytes", want[7]),
                ("device_bytes", want[8]),
                ("tier_budget", want[8]),
                ("host_bytes", want[9]),
                ("host_budget", want[9]),
                ("spilled", want[9]),
                ("spill_bytes", want[9]),
                ("spills", want[2]),
                ("write_calls", want[0]),
                ("resident_host_bytes", want[8]),
            ] {
                assert_eq!(
                    fields.get(key).map(String::as_str),
                    Some(value.to_string().as_str()),
                    "tier {tier} moved {key}: {line}"
                );
            }
            // The readback is the same position with the same pattern: the hash is pinned.
            assert_eq!(
                fields.get("device_row_sha").map(String::as_str),
                Some(row_sha),
                "tier {tier} moved device_row_sha: {line}"
            );
            // Only the peak moved: the real spill payload plus two blocks, not the device
            // twin (which the earlier full-twin lanes could not even allocate for 1M).
            assert_eq!(fields.get("device_sim").map(String::as_str), Some("sparse"), "{line}");
            assert_eq!(
                outcome.peak_host_bytes,
                plan.host_budget + 2 * plan.block_bytes,
                "tier {tier} sparse peak"
            );
            assert!(outcome.peak_host_bytes < plan.tier_budget, "tier {tier} peak vs device tier");
        }
    }

    #[test]
    fn the_ladder_config_requires_an_ascending_strict_list() {
        let ladder = LadderConfig::parse("131072,262144").expect("parses");
        assert_eq!(ladder.tiers(), &[131_072, 262_144]);
        assert!(!ladder.approved_long_lease());
        assert_eq!(ladder.plans().expect("plans").len(), 2);
        for bad in ["", "131072,", "262144,131072", "131072,131072", "abc"] {
            assert!(LadderConfig::parse(bad).is_err(), "{bad:?} must be refused");
        }
        let approved = LadderConfig::parse_with("262144,1048576", true).expect("approved");
        assert!(approved.approved_long_lease());
        assert_eq!(approved.plans().expect("plans").len(), 2);
        assert!(
            LadderConfig::parse("262144,1048576")
                .expect("the list parses")
                .plans()
                .is_err(),
            "1M needs approval"
        );
    }

    #[test]
    fn the_un_tiered_reference_holds_the_whole_1m_demand_without_spilling() {
        let plan = TierPlan::all_resident(1 << 20, true).expect("the approved 1M reference plans");
        assert_eq!(plan.blocks, 8192);
        assert_eq!(plan.resident_blocks, 8192);
        assert_eq!(plan.host_blocks, 0);
        assert_eq!(plan.tier_budget, plan.demand_bytes);
        assert_eq!(plan.demand_bytes, 56_560_189_440);
        assert_eq!(plan.host_budget, 0);
        // The same total demand as the tiered 1M plan: the arms differ only in placement.
        let tiered = TierPlan::plan(1 << 20, true).expect("the tiered 1M plan");
        assert_eq!(tiered.demand_bytes, plan.demand_bytes);
        assert_eq!(tiered.tier_budget + tiered.host_budget, plan.tier_budget);
        assert!(tiered.place_all_resident().is_err(), "the tiered plan is not all-resident");
        let placed = plan.place_all_resident().expect("SpillPolicy::Refuse places it");
        assert_eq!(placed.device_bytes(), plan.demand_bytes);
        assert_eq!(placed.host_bytes(), 0);
        assert_eq!(placed.spilled_bytes(), 0);
        // Sparse accounting only: the peak bound is two blocks, never the 52.7 GiB demand.
        assert_eq!(DeviceSim::Sparse.peak_bound(&plan), 2 * plan.block_bytes);
        assert!(DeviceSim::Sparse.peak_bound(&plan) < 14_000_000);
        assert!(TierPlan::all_resident(1 << 20, false).is_err(), "1M still needs the lease");
        assert_eq!(resolve_greedy_steps(None).expect("default"), GREEDY_STEPS_DEFAULT);
        assert_eq!(resolve_greedy_steps(Some("1")).expect("one step"), 1);
        assert_eq!(resolve_greedy_steps(Some("64")).expect("the cap"), GREEDY_STEPS_MAX);
        for bad in ["0", "65", "abc"] {
            assert!(resolve_greedy_steps(Some(bad)).is_err(), "{bad:?} must be refused");
        }
    }

    fn greedy_fixture(tier: u32, ids: &[u32]) -> GreedyWalk {
        GreedyWalk {
            arm: GreedyArm::Tiered,
            tier,
            steps: ids.len() as u32,
            ids: ids.to_vec(),
            row_shas: (0..ids.len() as u64).map(|i| 0x1111_0000 + i).collect(),
            logits_shas: (0..ids.len() as u64).map(|i| 0x2222_0000 + i).collect(),
            fill_backs: ids.len() as u64,
            re_spills: ids.len() as u64,
            ms: 1,
        }
    }

    #[test]
    fn both_arms_walk_the_same_context_and_produce_the_same_greedy_tokens() {
        let tier = 1024;
        let steps = 3;
        let tiered = run_tier_greedy(tier, false, None, steps).expect("the tiered arm runs");
        let reference = run_tier_reference(tier, false, steps).expect("the reference arm runs");
        assert_eq!(tiered.plan.host_blocks, 2);
        assert_eq!(tiered.spills, 2);
        assert_eq!(reference.plan.host_blocks, 0);
        assert_eq!(reference.spills, 0);
        assert_eq!(reference.first_spilled_block, None);
        let tw = tiered.greedy.clone().expect("the tiered walk is attached");
        let rw = reference.greedy.clone().expect("the reference walk is attached");
        assert_eq!(tw.arm, GreedyArm::Tiered);
        assert_eq!(rw.arm, GreedyArm::Reference);
        assert_eq!(tw.steps, steps);
        assert_eq!(tw.ids.len(), steps as usize);
        assert_eq!(tw.ids, rw.ids, "the tiered read must reproduce the reference token stream");
        assert_eq!(tw.logits_shas, rw.logits_shas);
        assert_eq!(tw.row_shas, rw.row_shas);
        // Every tiered step fills the spilled context block back and re-spills it; the
        // reference reads its resident copy with no tier move at all.
        assert_eq!(tw.fill_backs, steps as u64);
        assert_eq!(tw.re_spills, steps as u64);
        assert_eq!(rw.fill_backs, 0);
        assert_eq!(rw.re_spills, 0);
        let tiered_line = tw.arm_line(&tiered.plan);
        assert!(tiered_line.starts_with(GREEDY_ARM_PREFIX), "{tiered_line}");
        assert!(tiered_line.contains("arm=tiered"), "{tiered_line}");
        assert!(tiered_line.contains("resident_blocks=6"), "{tiered_line}");
        assert!(tiered_line.contains("host_blocks=2"), "{tiered_line}");
        assert!(tiered_line.contains("spills=2"), "{tiered_line}");
        let reference_line = rw.arm_line(&reference.plan);
        assert!(reference_line.contains("arm=reference"), "{reference_line}");
        assert!(reference_line.contains("resident_blocks=8"), "{reference_line}");
        assert!(reference_line.contains("host_blocks=0"), "{reference_line}");
        assert!(reference_line.contains("spills=0"), "{reference_line}");
        assert!(reference_line.contains("fill_backs=0 re_spills=0"), "{reference_line}");
        assert!(
            reference_line.contains("device_sim=sparse"),
            "the reference is sparse accounting too: {reference_line}"
        );
    }

    #[test]
    fn the_greedy_comparison_line_is_recomputed_and_a_mismatch_never_claims_fit() {
        let tier = 1 << 20;
        let tiered = greedy_fixture(tier, &[3, 5, 7, 9]);
        let mut reference = GreedyWalk { arm: GreedyArm::Reference, ..greedy_fixture(tier, &[3, 5, 7, 9]) };
        reference.fill_backs = 0;
        reference.re_spills = 0;
        let evidence = GreedyEvidence::compare(
            tiered.clone(),
            reference.clone(),
            "job-test".to_string(),
            "0123456789abcdef".to_string(),
            true,
        )
        .expect("the arms compare");
        let line = evidence.line();
        assert!(line.contains("identical=yes"), "{line}");
        assert!(line.contains("first_diff=none"), "{line}");
        assert!(line.contains("judge=fit"), "{line}");
        assert!(line.contains("tiered_forward_passes=0 ref_forward_passes=0"), "{line}");
        let checked =
            check_greedy_line(&line).expect("the producer-side checker accepts its own line");
        assert_eq!(checked.tokens, 4);
        assert_eq!(checked.tier, tier);

        // The negative: one moved token is a mismatch, and the line says so (never `yes`).
        let mut moved = reference;
        moved.ids[2] ^= 1;
        moved.logits_shas[2] ^= 1;
        let bad = GreedyEvidence::compare(
            tiered,
            moved,
            "job-test".to_string(),
            "0123456789abcdef".to_string(),
            true,
        )
        .expect("the arms compare");
        assert_eq!(bad.first_diff(), Some(2));
        let bad_line = bad.line();
        assert!(bad_line.contains("identical=no"), "{bad_line}");
        assert!(bad_line.contains("first_diff=2"), "{bad_line}");
        assert!(bad_line.contains("judge=mismatch"), "{bad_line}");
        assert!(check_greedy_line(&bad_line).is_err(), "a mismatch must never be accepted");
    }

    #[test]
    fn the_greedy_line_checker_refuses_each_contradiction() {
        let tier = 1 << 20;
        let tiered = greedy_fixture(tier, &[3, 5, 7, 9]);
        let reference = GreedyWalk { arm: GreedyArm::Reference, ..greedy_fixture(tier, &[3, 5, 7, 9]) };
        let line = GreedyEvidence::compare(
            tiered,
            reference,
            "job-test".to_string(),
            "0123456789abcdef".to_string(),
            true,
        )
        .expect("the arms compare")
        .line();
        check_greedy_line(&line).expect("the baseline line is accepted");
        let tiered_sha = format!("{:016x}", greedy_ids_sha(&[3, 5, 7, 9]));
        let logits_sha = format!("{:016x}", greedy_fixture(tier, &[3, 5, 7, 9]).logits_sha());
        let cases = [
            line.replace("identical=yes", "identical=no"),
            line.replace("judge=fit", "judge=mismatch"),
            line.replace("tokens=4", "tokens=0"),
            line.replace("tokens=4", "tokens=5"),
            line.replace("first_diff=none", "first_diff=1"),
            line.replace("ref_ids=3,5,7,9", "ref_ids=3,5,7,8"),
            line.replace(&format!("tiered_ids_sha={tiered_sha}"), "tiered_ids_sha=0000000000000001"),
            line.replace(&format!("tiered_logits_sha={logits_sha}"), "tiered_logits_sha=0000000000000000"),
            line.replace("logits_sha_diff=none", "logits_sha_diff=2"),
            line.replace("tiered_forward_passes=0", "tiered_forward_passes=1"),
            line.replace("basis=kv-readback-seam", "basis=model-logits"),
            line.replace("same_lease=yes", "same_lease=maybe"),
            line.replace("weights_sha=0123456789abcdef", "weights_sha=0000000000000000"),
            line.replace("tier=1048576", "tier=1024"),
        ];
        for (i, case) in cases.iter().enumerate() {
            assert!(check_greedy_line(case).is_err(), "contradiction {i} was accepted: {case}");
        }
        // A missing id list is refused rather than read as an empty one.
        let no_list = line
            .split_whitespace()
            .filter(|field| !field.starts_with("tiered_ids="))
            .collect::<Vec<_>>()
            .join(" ");
        assert!(check_greedy_line(&no_list).is_err(), "a line without tiered_ids must be red");
    }
}
