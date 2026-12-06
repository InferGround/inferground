//! Stage-2 round-6 M2 (perf, switch-gated, IG_BATCH_DISPATCH_SINGLE=1): stop
//! issuing the continuous-batch driver's split-pre dispatch that nothing
//! consumes. Stage-2 round-7 A (IG_BATCH_DISPATCH_PRECHARGE=1, default off): the
//! inverse wiring -- issue ONCE from the pre hook (before the shared expert) and
//! let the split post hook consume it.
//!
//! Why this exists. run_dp_batch_n hands the engine TWO block-level closures per
//! layer: a pre-shared-expert hook (ep_layer_deepep_dev_pre_scratch, which calls
//! deep_ep_dispatch_issue on the DeepEP side stream) and a post hook. The post
//! hook it passes is the MONOLITHIC device hook (ep_layer_deepep_dev_scratch ->
//! ep_layer_deepep_dev_tgt), which issues its own deep_ep_dispatch and consumes
//! that result. The split post half that would consume the pre-issued result
//! (ep_layer_deepep_dev_post_scratch -> deep_ep_dispatch_wait on d.split_out) has
//! NO call site in the CLI, so on this driver every MoE layer issues TWO dispatch
//! kernels on the same side stream (the dead one first, serialised in front of
//! the real one) and ~half the lane's ep_disp_wait.
//!
//! Mode 1 - SUPPRESS (shipped IG_BATCH_DISPATCH_SINGLE=1, precharge off). The
//! batch driver passes None for the pre hook, so the layer runs exactly ONE
//! dispatch - the monolithic hook's, which is the one whose result the experts
//! consume. Nothing else changes: no kernel is touched, no launch order inside
//! the surviving path changes, and the surviving dispatch reads exactly the
//! buffers it read before (the monolithic hook packs its own inputs, uploads its
//! own routing from the device views and zeroes its own receive bounds).
//!
//! Mode 2 - PRECHARGE (IG_BATCH_DISPATCH_SINGLE=1 plus
//! IG_BATCH_DISPATCH_PRECHARGE=1). The dead half is not dropped but INVERTED: the
//! driver passes the pre hook (one deep_ep_dispatch_issue per layer, issued before
//! the shared expert) and the split post hook (ep_layer_deepep_dev_post_scratch ->
//! deep_ep_dispatch_wait on d.split_out) as the block hook, so the shared expert
//! runs between the issue and the wait instead of after both. The monolithic
//! hook's deep_ep_dispatch (issue + wait in one C call) never runs on a decode
//! layer, so the layer still issues exactly ONE dispatch - just earlier.
//!
//! Lane proof (which lanes consume the pre-issue, hence why the suppress mode is
//! default OFF and scoped to the batch driver):
//!   * single-sequence split lane (forward_step ->
//!     forward_with_moe_state_dev_split, ig-ep-cli.rs:5273) passes
//!     ep_layer_deepep_dev_post as its post hook, which DOES deep_ep_dispatch_wait
//!     on d.split_out (:5686). Consumed -> untouched.
//!   * DP single-item lane (forward_step dp branch -> forward_dp_batch, :5165)
//!     passes the same pair. Consumed -> untouched.
//!   * the R=1 single-sequence arms do not arm IG_EP_DISPATCH_SPLIT at all, so
//!     they never pass a pre hook. Untouched.
//!   * continuous-batch driver (run_dp_batch_n, :2335 prefill / :2449 decode)
//!     passes the monolithic hook as its post half -> the pre-issue is dead EVERY
//!     layer. Both modes are scoped to this driver.
//!
//! Numeric contract and the gates that prove it. The surviving dispatch is the
//! one that fills the handle the experts' combine consumes, and the dead one also
//! pushed rows/advanced the peer-side bookkeeping; changing the wiring must leave
//! the ids bit-identical (the payload's own ids gate is the arbiter, and the
//! change is refused unless IG_EP_CUDA_GRAPH capture still succeeds). The
//! in-process gates are cheap witnesses, armed only:
//!   suppress mode, at the monolithic hook:
//!   1. no split-pre dispatch was issued on this lane (pre_issues == 0);
//!   2. no pre-issued metadata exists (split_out.num_recv_tokens == 0);
//!   3. the handle the combine consumes is the one this hook's dispatch filled.
//!   precharge mode, at the pre hook and the split post hook:
//!   4. every layer pre-issued exactly once (pre_issues == layers), every
//!      pre-issue produced one dispatch (dispatches == pre_issues) and every
//!      pre-issue was consumed (consumed == layers);
//!   5. the post half waits only on the dispatch THIS layer's pre hook issued
//!      (layer-number pairing, not just a count) and reads the metadata that
//!      dispatch wrote (split_out.num_recv_tokens == bound under the fixed
//!      receive bound);
//!   6. the handle the combine consumes is the handle the pre hook issued.
//!
//! Default off (unset / "" / "0"): every call site pays one cached bool, and the
//! suppression line the lease greps is byte for byte the shipped one.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// The switch. Unset / "" / "0" keeps the lane byte for byte.
pub const BATCH_DISPATCH_SINGLE_SWITCH: &str = "IG_BATCH_DISPATCH_SINGLE";
/// The one line printed per process when the switch took effect (or refused).
pub const BATCH_DISPATCH_SINGLE_ARMED_LINE: &str = "BATCH_DISPATCH_SINGLE_ARMED";
/// Named failure of the in-process gate (loud, never a silent clamp).
pub const BATCH_DISPATCH_SINGLE_FAIL_LINE: &str = "BATCH_DISPATCH_SINGLE_FAIL";
/// Named fallback when the switch is set on a lane this driver does not own.
pub const BATCH_DISPATCH_SINGLE_IGNORED_LINE: &str = "BATCH_DISPATCH_SINGLE_IGNORED";

/// Stage-2 round-7 A (perf, switch-gated, IG_BATCH_DISPATCH_PRECHARGE=1): invert
/// the single-dispatch wiring so the pre hook issues and the split post hook
/// consumes. Only meaningful together with IG_BATCH_DISPATCH_SINGLE=1 (refused by
/// name otherwise).
pub const BATCH_DISPATCH_PRECHARGE_SWITCH: &str = "IG_BATCH_DISPATCH_PRECHARGE";
/// Printed once when the precharge switch is explicitly off.
pub const BATCH_DISPATCH_PRECHARGE_OFF_LINE: &str = "BATCH_DISPATCH_PRECHARGE_OFF";
/// Named refusal of the switch value / combination (never silently ignored).
pub const BATCH_DISPATCH_PRECHARGE_REFUSED_LINE: &str = "BATCH_DISPATCH_PRECHARGE_REFUSED";
/// Named failure of the precharge accounting (loud, never a silent fallback).
pub const BATCH_DISPATCH_PRECHARGE_FAIL_LINE: &str = "BATCH_DISPATCH_PRECHARGE_FAIL";
/// Named fallback when the switch is set on a lane this driver does not own.
pub const BATCH_DISPATCH_PRECHARGE_IGNORED_LINE: &str = "BATCH_DISPATCH_PRECHARGE_IGNORED";

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Which wiring of the continuous-batch driver's per-layer dispatch is active.
///
/// The three states are total and exclusive, so a call site reads one cached
/// value and never has to re-derive the combination.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BatchDispatchMode {
    /// IG_BATCH_DISPATCH_SINGLE off: the driver keeps its split pre-issue and its
    /// monolithic post hook (the shipped pre-M2 lane).
    Off,
    /// SINGLE=1, precharge off: the pre hook is suppressed and the monolithic post
    /// hook issues the layer's one dispatch (the shipped M2 lane).
    Suppressed,
    /// SINGLE=1 and PRECHARGE=1: the pre hook issues the layer's one dispatch and
    /// the split post hook consumes it.
    Precharged,
}

/// Pure value contract of IG_BATCH_DISPATCH_SINGLE (unit-testable without a
/// device).
///
/// Ok(None) = off (unset / "" / "0"), Ok(Some(())) = armed, Err = a value outside
/// the contract. No clamping and no silent fallback: a typo must not read as
/// "off".
pub fn batch_dispatch_single_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "BATCH_DISPATCH_SINGLE_REFUSED: IG_BATCH_DISPATCH_SINGLE={other} is not in {{0,1}} \
             (0 = keep the batch driver's split pre-issue, 1 = issue one dispatch per layer; no \
             clamping, no silent fallback)"
        )
        .into()),
    }
}

/// Pure value contract of the precharge switch, and the combination rule that
/// ties it to IG_BATCH_DISPATCH_SINGLE.
///
/// The combination is refused by name rather than silently downgraded: with
/// SINGLE off the monolithic post hook issues AND consumes its own dispatch, so a
/// pre-issued one would be a second dispatch that nothing consumes.
pub fn batch_dispatch_mode_parse(
    single: Option<&str>,
    precharge: Option<&str>,
) -> Res<BatchDispatchMode> {
    let single_on = batch_dispatch_single_parse(single)?.is_some();
    let precharge_on = match precharge.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => {
            return Err(format!(
                "{BATCH_DISPATCH_PRECHARGE_REFUSED_LINE}: IG_BATCH_DISPATCH_PRECHARGE={other} is \
                 not in {{0,1}} (0 = keep the shipped single dispatch issued by the monolithic post \
                 hook, 1 = issue once from the pre hook and consume it in the split post hook; no \
                 clamping, no silent fallback)"
            )
            .into())
        }
    };
    match (single_on, precharge_on) {
        (false, false) => Ok(BatchDispatchMode::Off),
        (true, false) => Ok(BatchDispatchMode::Suppressed),
        (true, true) => Ok(BatchDispatchMode::Precharged),
        (false, true) => Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_REFUSED_LINE}: IG_BATCH_DISPATCH_PRECHARGE=1 needs \
             IG_BATCH_DISPATCH_SINGLE=1 (precharge INVERTS the single-dispatch wiring; with SINGLE \
             off the monolithic post hook issues and consumes its own dispatch, so the pre-issued \
             one would be a second dispatch that nothing consumes)"
        )
        .into()),
    }
}

fn raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(BATCH_DISPATCH_SINGLE_SWITCH).ok())
        .clone()
}

fn precharge_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(BATCH_DISPATCH_PRECHARGE_SWITCH).ok())
        .clone()
}

/// Validate both switches once, before any model or device work.
///
/// Same fail-loud-first discipline as the other round switches: an out-of-range
/// value - and an illegal combination - must be discovered at startup, never
/// inside a captured graph.
fn validate_once() -> Res<()> {
    static CHECKED: OnceLock<()> = OnceLock::new();
    if CHECKED.get().is_none() {
        let mode = batch_dispatch_mode_parse(raw().as_deref(), precharge_raw().as_deref())?;
        if mode == BatchDispatchMode::Off && raw().is_some() {
            eprintln!(
                "ds: BATCH_DISPATCH_SINGLE_OFF switch={BATCH_DISPATCH_SINGLE_SWITCH}=0 \
                 (explicitly off: the batch driver keeps its per-layer split pre-issue)"
            );
        }
        if precharge_raw().is_some() && mode != BatchDispatchMode::Precharged {
            eprintln!(
                "ds: {BATCH_DISPATCH_PRECHARGE_OFF_LINE} \
                 switch={BATCH_DISPATCH_PRECHARGE_SWITCH}=0 (explicitly off: the batch driver keeps \
                 the shipped single dispatch issued by its monolithic post hook)"
            );
        }
        let _ = CHECKED.set(());
    }
    Ok(())
}

/// Validate IG_BATCH_DISPATCH_SINGLE (and the precharge combination) once.
pub fn batch_dispatch_single_startup() -> Res<()> {
    validate_once()
}

/// Validate the precharge switch and its combination rule once. Both entry points
/// run the same validation, so the order the CLI calls them in cannot change the
/// verdict.
pub fn batch_dispatch_precharge_startup() -> Res<()> {
    validate_once()
}

/// Cached mode latch (validated at startup, so a typo can never read as "off"
/// here).
pub fn mode() -> BatchDispatchMode {
    static MODE: OnceLock<BatchDispatchMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        batch_dispatch_mode_parse(raw().as_deref(), precharge_raw().as_deref())
            .expect("the batch dispatch switches are validated by the *_startup functions")
    })
}

/// Cached latch. True only when IG_BATCH_DISPATCH_SINGLE is exactly "1".
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        batch_dispatch_single_parse(raw().as_deref())
            .expect("IG_BATCH_DISPATCH_SINGLE is validated by batch_dispatch_single_startup")
            .is_some()
    })
}

/// True only for the precharge wiring (SINGLE=1 AND PRECHARGE=1).
pub fn precharge_on() -> bool {
    mode() == BatchDispatchMode::Precharged
}

/// Counters of the two dispatch sites. Only touched while the switch is armed, so
/// the default path pays no store.
static PRE_ISSUES: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static LAST_DISPATCH_HANDLE: AtomicU64 = AtomicU64::new(0);
/// Precharge accounting: the layer whose pre-issue is outstanding, the number of
/// split post consumptions, and the layer of the last one. All three are "none"
/// (u64::MAX) until the first armed call.
static PRE_ISSUE_LAYER: AtomicU64 = AtomicU64::new(u64::MAX);
static CONSUMED: AtomicU64 = AtomicU64::new(0);
static CONSUMED_LAYER: AtomicU64 = AtomicU64::new(u64::MAX);
/// MoE layers that finished one dispatch (and, in suppress mode, the number of
/// pre-hook invocations the driver avoided). Counted here rather than read from
/// the DeepEP context's own n_calls, which the profiler's host-phase take resets
/// mid-run. Suppress mode counts the monolithic hook's tail; precharge mode
/// counts the split post hook's consumption (see note_consumed), so the field
/// means "layers that finished a dispatch this process" in both modes.
static LAYERS: AtomicU64 = AtomicU64::new(0);
/// Set by the batch driver the first time it actually suppresses a pre-issue.
/// Only then do the monolithic hook's suppression gates enforce: arming the
/// switch on a lane that legitimately keeps its pre hook (the single-sequence
/// split lane) must never trip them, it only prints the IGNORED line.
static ENFORCING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The batch driver suppressed a pre-issue: from here the suppression gates are
/// live (in precharge mode they are not - the wiring is inverted, not dropped).
pub fn note_suppressed_forward() {
    if on() {
        ENFORCING.store(true, Ordering::Relaxed);
    }
}

/// Whether the SUPPRESSION gates must be enforced right now (switch armed, this
/// process really suppressed a pre-issue, and the precharge inversion is off). In
/// precharge mode the monolithic hook's gates would be exactly backwards, so they
/// are not armed at all; the pre/post halves carry their own witnesses.
pub fn enforcing() -> bool {
    on() && ENFORCING.load(Ordering::Relaxed) && !precharge_on()
}

/// One split-pre deep_ep_dispatch_issue (il = the MoE layer that issued it).
///
/// In suppress mode any count > 0 while the gates are armed is a failure; in
/// precharge mode this is the expected one-per-layer issue, and the layer number
/// is what pairs it with the post half that consumes it.
pub fn note_pre_issue(il: usize) {
    if on() {
        PRE_ISSUES.fetch_add(1, Ordering::Relaxed);
        PRE_ISSUE_LAYER.store(il as u64, Ordering::Relaxed);
    }
}

/// One dispatch whose handle the experts' combine must consume: the PRE hook's
/// deep_ep_dispatch_issue (precharge mode). This is the site the inverted
/// accounting pairs with note_pre_issue.
pub fn note_dispatch(handle: usize) {
    if on() {
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        LAST_DISPATCH_HANDLE.store(handle as u64, Ordering::Relaxed);
    }
}

/// One MONOLITHIC deep_ep_dispatch (the SUPPRESS mode's surviving dispatch).
///
/// In precharge mode the monolithic hook still runs - the driver's PREFILL still
/// pairs it with no pre hook - but those dispatches are not part of the
/// inversion's accounting: the divisor there is the split post hook, and counting
/// a prefill dispatch would read as "a layer issued twice". The handle is not
/// recorded either, so the precharge pair can only ever see the handle its own
/// pre hook issued.
pub fn note_monolithic_dispatch(handle: usize) {
    if on() && !precharge_on() {
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        LAST_DISPATCH_HANDLE.store(handle as u64, Ordering::Relaxed);
    }
}

/// Split-pre issues seen so far (0 while the suppression does its job).
pub fn pre_issues() -> u64 {
    PRE_ISSUES.load(Ordering::Relaxed)
}

/// The layer whose pre-issue is outstanding (u64::MAX = none yet).
pub fn pre_issue_layer() -> u64 {
    PRE_ISSUE_LAYER.load(Ordering::Relaxed)
}

/// Surviving dispatches seen so far (must equal the layer count: one dispatch per
/// MoE layer).
pub fn dispatches() -> u64 {
    DISPATCHES.load(Ordering::Relaxed)
}

/// One layer that finished a dispatch on the MONOLITHIC hook's tail (suppress
/// mode). Precharge mode counts the split post hook instead (note_split_layer),
/// so the monolithic hook's prefill layers cannot inflate the divisor.
pub fn note_layer() {
    if on() && !precharge_on() {
        LAYERS.fetch_add(1, Ordering::Relaxed);
    }
}

/// MoE layers that finished one dispatch so far. Suppress mode: monolithic hook
/// calls; precharge mode: split post hook consumptions.
pub fn layers() -> u64 {
    LAYERS.load(Ordering::Relaxed)
}

/// Precharge mode: one split post hook has waited on (and will reduce) the
/// dispatch this layer's pre hook issued. Called right after deep_ep_dispatch_wait
/// returns and its metadata validates - NOT at the hook tail, so the pair
/// (consumed, layers) can prove the post half also ran to completion.
pub fn note_consumed(il: usize) {
    if on() && precharge_on() {
        CONSUMED.fetch_add(1, Ordering::Relaxed);
        CONSUMED_LAYER.store(il as u64, Ordering::Relaxed);
    }
}

/// Precharge mode: the split post hook finished its layer (the tail). This is the
/// divisor of the inversion gate: `consumed == layers` holds only when every
/// consumption also completed, so a post half that aborted between the wait and
/// the combine cannot pass as green.
pub fn note_split_layer() {
    if on() && precharge_on() {
        LAYERS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Pre-issued dispatches consumed by the split post hook so far.
pub fn consumed() -> u64 {
    CONSUMED.load(Ordering::Relaxed)
}

/// The layer of the last consumption (u64::MAX = none yet).
pub fn consumed_layer() -> u64 {
    CONSUMED_LAYER.load(Ordering::Relaxed)
}

/// Suppression gate 1+2: no pre-issue may have run, and no pre-issued metadata may
/// exist.
///
/// split_out_recv is DeepEpCtx::split_out.num_recv_tokens, which only the split
/// post ever writes; a non-zero value means a pre-issued dispatch is being
/// produced (and wasted) again.
pub fn check_no_pre_issue(pre_issues: u64, split_out_recv: i32) -> Res<()> {
    if pre_issues != 0 {
        return Err(format!(
            "{BATCH_DISPATCH_SINGLE_FAIL_LINE} reason=pre_issue_seen pre_issues={pre_issues} \
             (the batch driver suppresses the split pre-issue; a pre hook ran anyway, so the dead \
             dispatch is back)"
        )
        .into());
    }
    if split_out_recv != 0 {
        return Err(format!(
            "{BATCH_DISPATCH_SINGLE_FAIL_LINE} reason=pre_issued_metadata_present \
             split_out_num_recv_tokens={split_out_recv} (nobody may consume a pre-issued dispatch \
             on this lane)"
        )
        .into());
    }
    Ok(())
}

/// Precharge gate: the split post hook may only wait on a dispatch THIS layer's
/// pre hook issued, and only once.
///
/// This is the named refusal the inverted wiring owes: if the pre hook did not run
/// (the driver passed None, or the engine skipped it) the post half would
/// otherwise wait on d.split_out, which still carries the PREVIOUS layer's
/// metadata - a wrong result, not a hang. There is no silent fallback to the
/// monolithic hook.
pub fn check_precharge_pending(
    pre_issues: u64,
    pre_layer: u64,
    consumed_layer: u64,
    il: usize,
) -> Res<()> {
    if pre_issues == 0 {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=no_pre_issue_seen layer={il} (the split \
             post hook is about to consume a dispatch the pre hook never issued: the driver did not \
             pass the pre hook, or the engine skipped it; waiting on d.split_out would read the \
             previous layer's metadata)"
        )
        .into());
    }
    if pre_layer != il as u64 {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=layer_mismatch layer={il} \
             pre_issued_layer={pre_layer} (the outstanding pre-issue belongs to another layer; two \
             dispatches would be in flight over one set of receive buffers)"
        )
        .into());
    }
    if consumed_layer == il as u64 {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=layer_already_consumed layer={il} (this \
             layer's pre-issue was already consumed; a second wait would read stale split_out \
             metadata)"
        )
        .into());
    }
    Ok(())
}

/// Precharge gate: the consumed dispatch reports the receive rows the bound told it
/// to reserve.
///
/// With IG_EP_FIXED_RECV=1 (required by the multi-sequence batch lane) DeepEP
/// returns exactly the padded bound, so any other count means the post half waited
/// on a dispatch issued with a different bound - i.e. another layer's. Without the
/// fixed bound the bound is a ceiling and only an over-run is a violation.
pub fn check_precharge_recv(split_out_recv: i32, bound: i32, fixed_recv: bool) -> Res<()> {
    if fixed_recv {
        if split_out_recv != bound {
            return Err(format!(
                "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=split_out_recv_not_bound \
                 split_out_num_recv_tokens={split_out_recv} bound={bound} (with the fixed receive \
                 bound armed the consumed dispatch must report exactly the padded bound; any other \
                 count means the post half waited on a dispatch another layer issued)"
            )
            .into());
        }
        return Ok(());
    }
    if split_out_recv < 0 || (bound >= 0 && split_out_recv > bound) {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=split_out_recv_over_bound \
             split_out_num_recv_tokens={split_out_recv} bound={bound} (fixed receive is off, so the \
             bound is a ceiling: a consumed dispatch can never report more rows than it reserved)"
        )
        .into());
    }
    Ok(())
}

/// Precharge gate at the end of the run: the inversion is proven only when every
/// MoE layer issued exactly one dispatch (pre_issues == layers), that issue
/// produced that dispatch (dispatches == pre_issues) and the split post hook
/// consumed one per layer (consumed == layers). A deficit names a pre hook that
/// did not run; a surplus names a second dispatch (the dead one is back).
pub fn check_precharge_gate(
    pre_issues: u64,
    consumed: u64,
    layers: u64,
    dispatches: u64,
) -> Res<()> {
    if dispatches != pre_issues {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=dispatch_count_mismatch \
             dispatches={dispatches} pre_issues={pre_issues} layers={layers} (every pre issue must \
             produce exactly one dispatch)"
        )
        .into());
    }
    if pre_issues != layers {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=pre_issue_count_mismatch \
             pre_issues={pre_issues} layers={layers} consumed={consumed} (every MoE layer must \
             pre-issue exactly once; a deficit means the pre hook did not run on every layer, a \
             surplus means a layer issued twice)"
        )
        .into());
    }
    if consumed != layers {
        return Err(format!(
            "{BATCH_DISPATCH_PRECHARGE_FAIL_LINE} reason=consumed_count_mismatch \
             consumed={consumed} layers={layers} pre_issues={pre_issues} (every pre-issued dispatch \
             must be consumed by exactly one split post hook)"
        )
        .into());
    }
    Ok(())
}

/// Handle witness: the handle the combine consumes is the one the surviving
/// dispatch filled (last_dispatch_handle). Used by both modes - the handle is
/// recorded by whichever hook issued the dispatch (note_dispatch).
pub fn check_consumed_handle(last_dispatch_handle: u64, consumed: usize) -> Res<()> {
    if last_dispatch_handle == 0 {
        return Err(format!(
            "{BATCH_DISPATCH_SINGLE_FAIL_LINE} reason=no_dispatch_recorded \
             consumed_handle={consumed:#x} (the combine cannot consume a dispatch this lane did not \
             issue)"
        )
        .into());
    }
    if last_dispatch_handle != consumed as u64 {
        return Err(format!(
            "{BATCH_DISPATCH_SINGLE_FAIL_LINE} reason=handle_mismatch issued={last_dispatch_handle:#x} \
             consumed={consumed:#x} (the experts would read another dispatch's rows)"
        )
        .into());
    }
    Ok(())
}

/// The handle of the last surviving dispatch (0 when none was recorded).
pub fn last_dispatch_handle() -> u64 {
    LAST_DISPATCH_HANDLE.load(Ordering::Relaxed)
}

/// The one line per process: what the switch did and the counts that prove it.
///
/// skipped_pre_issue is the number of pre-hook invocations avoided (the monolithic
/// hook's own call count, which is exactly the number of MoE layers the engine
/// would have called the pre hook for); split records whether the arm armed
/// IG_EP_DISPATCH_SPLIT in the first place (0 => nothing was being skipped, the
/// switch is a no-op on that arm).
///
/// Suppress mode: the shipped line, byte for byte (the lease greps it). Precharge
/// mode: the same prefix plus mode=preissued_consumed and the consumed count,
/// because the proof there is the opposite one (every layer issued once AND every
/// issue was consumed).
#[allow(clippy::too_many_arguments)]
pub fn armed_line(
    rank: u32,
    split: bool,
    skipped_pre_issue: u64,
    dispatches: u64,
    layers: u64,
    pre_issues: u64,
    mode: BatchDispatchMode,
    consumed: u64,
) -> String {
    if mode == BatchDispatchMode::Precharged {
        return format!(
            "{BATCH_DISPATCH_SINGLE_ARMED_LINE} rank={rank} skipped_pre_issue=0 \
             dispatch_per_layer=1 split={} dispatches={dispatches} layers={layers} \
             pre_issues={pre_issues} consumed={consumed} split_out_recv=bound \
             switch={BATCH_DISPATCH_SINGLE_SWITCH}=1 mode=preissued_consumed \
             switch_precharge={BATCH_DISPATCH_PRECHARGE_SWITCH}=1 \
             gate=pre_issues==layers,consumed==layers,split_out_recv==bound,handle_match",
            u8::from(split),
        );
    }
    format!(
        "{BATCH_DISPATCH_SINGLE_ARMED_LINE} rank={rank} skipped_pre_issue={skipped_pre_issue} \
         dispatch_per_layer=1 split={} dispatches={dispatches} layers={layers} \
         pre_issues={pre_issues} switch={BATCH_DISPATCH_SINGLE_SWITCH}=1 \
         gate=pre_issues==0,split_out_empty,handle_match",
        u8::from(split),
    )
}

/// The named fallback line for a lane this driver does not own.
pub fn ignored_line(rank: u32, reason: &str) -> String {
    format!(
        "{BATCH_DISPATCH_SINGLE_IGNORED_LINE} rank={rank} reason={reason} \
         switch={BATCH_DISPATCH_SINGLE_SWITCH}=1 (only the continuous-batch driver \
         (IG_DP_BATCH>=2) has the dead split pre-issue; unset the switch for this arm)"
    )
}

/// The same named fallback for the precharge switch.
pub fn precharge_ignored_line(rank: u32, reason: &str) -> String {
    format!(
        "{BATCH_DISPATCH_PRECHARGE_IGNORED_LINE} rank={rank} reason={reason} \
         switch={BATCH_DISPATCH_PRECHARGE_SWITCH}=1 (only the continuous-batch driver \
         (IG_DP_BATCH>=2) owns the per-layer dispatch wiring this switch inverts; unset it for this \
         arm)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(batch_dispatch_single_parse(None).unwrap().is_none());
        assert!(batch_dispatch_single_parse(Some("")).unwrap().is_none());
        assert!(batch_dispatch_single_parse(Some("0")).unwrap().is_none());
        assert!(batch_dispatch_single_parse(Some(" 0 ")).unwrap().is_none());
        assert!(batch_dispatch_single_parse(Some("1")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01", "single"] {
            let e = batch_dispatch_single_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("BATCH_DISPATCH_SINGLE_REFUSED"), "{bad}: {e}");
            assert!(e.contains("IG_BATCH_DISPATCH_SINGLE"), "{bad}: {e}");
        }
    }

    /// The new switch is strict 0/1 AND only meaningful with SINGLE=1: the
    /// combination is refused by name, never silently downgraded.
    #[test]
    fn precharge_switch_is_strict_and_requires_single() {
        assert_eq!(batch_dispatch_mode_parse(None, None).unwrap(), BatchDispatchMode::Off);
        assert_eq!(batch_dispatch_mode_parse(Some("0"), Some("0")).unwrap(), BatchDispatchMode::Off);
        assert_eq!(batch_dispatch_mode_parse(Some(""), Some("")).unwrap(), BatchDispatchMode::Off);
        assert_eq!(
            batch_dispatch_mode_parse(Some("1"), None).unwrap(),
            BatchDispatchMode::Suppressed
        );
        assert_eq!(
            batch_dispatch_mode_parse(Some("1"), Some("0")).unwrap(),
            BatchDispatchMode::Suppressed
        );
        assert_eq!(
            batch_dispatch_mode_parse(Some("1"), Some(" 1 ")).unwrap(),
            BatchDispatchMode::Precharged
        );
        // SINGLE=0 (or unset) plus PRECHARGE=1: named refusal.
        for single in [None, Some(""), Some("0")] {
            let e = batch_dispatch_mode_parse(single, Some("1")).unwrap_err().to_string();
            assert!(e.contains("BATCH_DISPATCH_PRECHARGE_REFUSED"), "{single:?}: {e}");
            assert!(e.contains("IG_BATCH_DISPATCH_SINGLE=1"), "{single:?}: {e}");
        }
        // Out-of-range precharge values: named refusal, no clamping.
        for bad in ["2", "true", "on", "yes", "01", "precharge"] {
            let e = batch_dispatch_mode_parse(Some("1"), Some(bad)).unwrap_err().to_string();
            assert!(e.contains("BATCH_DISPATCH_PRECHARGE_REFUSED"), "{bad}: {e}");
            assert!(e.contains("IG_BATCH_DISPATCH_PRECHARGE"), "{bad}: {e}");
        }
        // A bad SINGLE value keeps its own shipped refusal (the modes never
        // mask each other's contract).
        let e = batch_dispatch_mode_parse(Some("yes"), Some("1")).unwrap_err().to_string();
        assert!(e.contains("BATCH_DISPATCH_SINGLE_REFUSED"), "{e}");
    }

    #[test]
    fn gate_rejects_a_returning_pre_issue_and_stale_metadata() {
        assert!(check_no_pre_issue(0, 0).is_ok());
        let e = check_no_pre_issue(1, 0).unwrap_err().to_string();
        assert!(e.contains("BATCH_DISPATCH_SINGLE_FAIL"), "{e}");
        assert!(e.contains("reason=pre_issue_seen"), "{e}");
        let e = check_no_pre_issue(0, 8).unwrap_err().to_string();
        assert!(e.contains("reason=pre_issued_metadata_present"), "{e}");
    }

    /// The inverted gate: the run is green only when every layer issued once,
    /// that issue produced one dispatch, and the split post consumed one per
    /// layer. Each failure names the count that broke.
    #[test]
    fn precharge_accounting_proves_the_inversion() {
        assert!(check_precharge_gate(1, 1, 1, 1).is_ok());
        assert!(check_precharge_gate(43, 43, 43, 43).is_ok());
        // More dispatches than pre issues: the one-dispatch-per-issue rule broke.
        let e = check_precharge_gate(42, 42, 43, 43).unwrap_err().to_string();
        assert!(e.contains("BATCH_DISPATCH_PRECHARGE_FAIL"), "{e}");
        assert!(e.contains("reason=dispatch_count_mismatch"), "{e}");
        // The pre hook did not run on every layer: a deficit is named.
        let e = check_precharge_gate(42, 42, 43, 42).unwrap_err().to_string();
        assert!(e.contains("reason=pre_issue_count_mismatch"), "{e}");
        assert!(e.contains("pre_issues=42"), "{e}");
        // A second dispatch per layer (the dead one is back): a surplus.
        let e = check_precharge_gate(86, 43, 43, 86).unwrap_err().to_string();
        assert!(e.contains("reason=pre_issue_count_mismatch"), "{e}");
        // A pre-issue nobody consumed.
        let e = check_precharge_gate(44, 43, 43, 44).unwrap_err().to_string();
        assert!(e.contains("reason=pre_issue_count_mismatch"), "{e}");
        // A consume that never finished its layer.
        let e = check_precharge_gate(43, 42, 43, 43).unwrap_err().to_string();
        assert!(e.contains("reason=consumed_count_mismatch"), "{e}");
    }

    /// The per-layer pair: the post half may only wait on THIS layer's issue,
    /// and a missing pre hook is refused by name (never a silent fallback).
    #[test]
    fn precharge_pending_refuses_a_missing_or_mismatched_pre_hook() {
        assert!(check_precharge_pending(1, 7, u64::MAX, 7).is_ok());
        // A second pass over the same layer (the previous consume is recorded).
        assert!(check_precharge_pending(2, 7, 6, 7).is_ok());
        let e = check_precharge_pending(0, u64::MAX, u64::MAX, 7).unwrap_err().to_string();
        assert!(e.contains("BATCH_DISPATCH_PRECHARGE_FAIL"), "{e}");
        assert!(e.contains("reason=no_pre_issue_seen"), "{e}");
        assert!(e.contains("layer=7"), "{e}");
        let e = check_precharge_pending(2, 6, 5, 7).unwrap_err().to_string();
        assert!(e.contains("reason=layer_mismatch"), "{e}");
        assert!(e.contains("pre_issued_layer=6"), "{e}");
        let e = check_precharge_pending(2, 7, 7, 7).unwrap_err().to_string();
        assert!(e.contains("reason=layer_already_consumed"), "{e}");
    }

    /// split_out.num_recv_tokens is the second half of the proof: the consumed
    /// dispatch must report the bound it reserved (fixed receive) or stay under
    /// it (ceiling).
    #[test]
    fn precharge_recv_gate_requires_the_padded_bound() {
        assert!(check_precharge_recv(64, 64, true).is_ok());
        assert!(check_precharge_recv(0, 0, true).is_ok());
        let e = check_precharge_recv(8, 64, true).unwrap_err().to_string();
        assert!(e.contains("BATCH_DISPATCH_PRECHARGE_FAIL"), "{e}");
        assert!(e.contains("reason=split_out_recv_not_bound"), "{e}");
        assert!(e.contains("bound=64"), "{e}");
        // Fixed receive off: the bound is a ceiling only.
        assert!(check_precharge_recv(8, 64, false).is_ok());
        assert!(check_precharge_recv(0, 64, false).is_ok());
        let e = check_precharge_recv(65, 64, false).unwrap_err().to_string();
        assert!(e.contains("reason=split_out_recv_over_bound"), "{e}");
        let e = check_precharge_recv(-1, 64, false).unwrap_err().to_string();
        assert!(e.contains("reason=split_out_recv_over_bound"), "{e}");
    }

    #[test]
    fn gate_rejects_a_handle_that_is_not_the_issued_one() {
        assert!(check_consumed_handle(0x1000, 0x1000).is_ok());
        let e = check_consumed_handle(0, 0x1000).unwrap_err().to_string();
        assert!(e.contains("reason=no_dispatch_recorded"), "{e}");
        let e = check_consumed_handle(0x1000, 0x2000).unwrap_err().to_string();
        assert!(e.contains("reason=handle_mismatch"), "{e}");
        assert!(e.contains("0x1000"), "{e}");
        assert!(e.contains("0x2000"), "{e}");
    }

    /// The line contract the lease greps: the mandated prefix and fields come
    /// first and in order, the witnesses follow. The suppress line is pinned to
    /// the shipped bytes so default-off stays byte-identical.
    #[test]
    fn armed_line_field_order_is_pinned() {
        let line = armed_line(
            3,
            true,
            688,
            688,
            688,
            0,
            BatchDispatchMode::Suppressed,
            0,
        );
        assert_eq!(
            line,
            "BATCH_DISPATCH_SINGLE_ARMED rank=3 skipped_pre_issue=688 dispatch_per_layer=1 \
             split=1 dispatches=688 layers=688 pre_issues=0 \
             switch=IG_BATCH_DISPATCH_SINGLE=1 gate=pre_issues==0,split_out_empty,handle_match"
        );
        // An arm that never armed the split has nothing to skip: report 0, not
        // the hook count.
        let line = armed_line(1, false, 0, 43, 43, 0, BatchDispatchMode::Suppressed, 0);
        assert!(line.contains("skipped_pre_issue=0"), "{line}");
        assert!(line.contains("split=0"), "{line}");
        // The precharge line keeps the same prefix and adds the inverted proof.
        let line = armed_line(2, true, 0, 43, 43, 43, BatchDispatchMode::Precharged, 43);
        assert!(
            line.starts_with("BATCH_DISPATCH_SINGLE_ARMED rank=2 skipped_pre_issue=0"),
            "{line}"
        );
        assert!(line.contains("pre_issues=43"), "{line}");
        assert!(line.contains("consumed=43"), "{line}");
        assert!(line.contains("mode=preissued_consumed"), "{line}");
        assert!(line.contains("switch_precharge=IG_BATCH_DISPATCH_PRECHARGE=1"), "{line}");
        assert!(line.contains("gate=pre_issues==layers,consumed==layers"), "{line}");
    }

    #[test]
    fn ignored_and_fail_lines_are_named() {
        let line = ignored_line(2, "not_the_continuous_batch_driver");
        assert!(line.starts_with("BATCH_DISPATCH_SINGLE_IGNORED rank=2 "), "{line}");
        assert!(line.contains("reason=not_the_continuous_batch_driver"), "{line}");
        assert!(line.contains("IG_BATCH_DISPATCH_SINGLE=1"), "{line}");
        let line = precharge_ignored_line(2, "not_the_continuous_batch_driver");
        assert!(line.starts_with("BATCH_DISPATCH_PRECHARGE_IGNORED rank=2 "), "{line}");
        assert!(line.contains("reason=not_the_continuous_batch_driver"), "{line}");
        assert!(line.contains("IG_BATCH_DISPATCH_PRECHARGE=1"), "{line}");
    }

    /// No test sets the switches, so this binary IS the disarmed path: the
    /// shipped suppression contract must still be the one that is enforced, and
    /// the precharge accounting must contribute nothing.
    #[test]
    fn disarmed_default_keeps_the_shipped_contract() {
        assert_eq!(mode(), BatchDispatchMode::Off);
        assert!(!on());
        assert!(!precharge_on());
        assert!(!enforcing());
        assert_eq!(pre_issues(), 0);
        assert_eq!(dispatches(), 0);
        assert_eq!(layers(), 0);
        assert_eq!(consumed(), 0);
        assert_eq!(pre_issue_layer(), u64::MAX);
        assert_eq!(consumed_layer(), u64::MAX);
        // The armed-only note functions are inert while disarmed (both dispatch
        // sites included: the precharge pre issue and the monolithic hook).
        note_pre_issue(0);
        note_dispatch(0x1000);
        note_monolithic_dispatch(0x2000);
        note_consumed(0);
        note_layer();
        note_split_layer();
        assert_eq!(pre_issues(), 0);
        assert_eq!(dispatches(), 0);
        assert_eq!(layers(), 0);
        assert_eq!(consumed(), 0);
        assert_eq!(last_dispatch_handle(), 0);
    }
}
