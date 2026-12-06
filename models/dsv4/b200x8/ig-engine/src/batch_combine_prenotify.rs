//! Stage-2 round-6 M1 (perf, switch-gated, `IG_BATCH_COMBINE_PRENOTIFY=1`):
//! pre-issue the batch lane's combine-side notify so its two system-scope
//! cross-rank barriers overlap the local expert chain.
//!
//! Why this exists. On the continuous-batch driver every layer's combine is the
//! vendored path `combine_impl(do_notify=1)` (deep_ep_cabi.cpp:1482): it first
//! launches `cached_notify_combine` (deep_ep_cabi.cpp:1554-1557 ->
//! intranode.cu:559-573) and then the combine kernel (deep_ep_cabi.cpp:1606 ->
//! intranode.cu:893-929). The notify kernel is short but collective: its block 0
//! runs `barrier_block<kNumRanks, true>` (intranode.cu:516), then memsets the
//! channel-metadata region, then runs the fenced `barrier_block<kNumRanks>`
//! (intranode.cu:525) - two SYSTEM-scope `atomicAdd_system`/`atomicSub_system`
//! barriers (utils.cuh:488-518). Everything else in the notify (blocks
//! 1..num_channels) only rewrites `send_head` entries that are already final.
//! Because the notify sits immediately before the combine kernel on the same
//! stream, those two barriers serialise AFTER the local expert chain: the layer
//! pays the whole cross-rank arrival skew there, invisibly to the in-kernel
//! combine trace (which is why the kernel reads 34.8 us/layer while the
//! `ep_comb_wait` window reads ~140 us/layer).
//!
//! What the switch does. In the MONOLITHIC device hook the batch driver actually
//! runs (`ep_layer_deepep_dev_tgt`), right after `deep_ep_dispatch` has returned
//! and its result is ordered on the side stream, the hook calls
//! `deep_ep_combine_prepare(buf, handle, side)` - the same notify kernel, no
//! wait - sets `combine_prepared`, and later launches the combine with
//! `deep_ep_combine_go(..., skip_notify=1)`. The notify's barriers therefore
//! overlap the local expert chain (~hundreds of us) instead of following it, and
//! the combine call itself becomes one kernel instead of two.
//!
//! Ordering argument (why the clean may move earlier). The notify publishes
//! exactly what is final at that point:
//!   * its first barrier (intranode.cu:516) waits until every rank's DISPATCH
//!     SENDERS are quiescent, and those senders are the only writers of the
//!     `send_head` / channel-metadata region the clean then memsets; on this hook
//!     the prepare is issued after `deep_ep_dispatch` returned, i.e. after this
//!     rank's own senders are done and its metadata is final - strictly later
//!     than the Stage-1.4 prefill variant, which issues the same call right after
//!     the async dispatch issue;
//!   * the clean only touches `buffer_ptrs[rank]` (num_channels * num_ranks * 2
//!     ints of channel metadata), never the receive rows the local experts read;
//!   * the second, fenced barrier (intranode.cu:525) publishes the clean before
//!     any rank's combine senders can write that metadata again, so moving the
//!     clean earlier cannot race a peer's combine;
//!   * the combine senders read `send_head` on the same stream, after the notify,
//!     so stream order still covers them.
//! If the metadata were NOT final when the clean ran (i.e. a peer still pushing
//! dispatch data for this layer), the clean would zero live channel state and the
//! fenced barrier would then publish that zeroed state to the senders: the
//! combine would reduce an incomplete row set - a wrong result, not a hang. That
//! is exactly what the first barrier prevents, and why the prepare is placed
//! after the dispatch completes.
//!
//! Collective contract. `cached_notify_combine` is a cross-rank handshake: if one
//! rank pre-issues and another does not, the first rank's barrier waits for an
//! arrival that never comes. There is no host-side flag word for this switch (the
//! DeepEP handshake only carries the carrier flags), so the detector is the
//! barrier itself: after `NUM_TIMEOUT_CYCLES` the kernel prints `DeepEP timeout
//! check failed: rank = N, thread = .., value = ..` and `trap()`s (utils.cuh:510),
//! which the payload's `run_faults` gate turns red with the rank named. Uniform
//! arming is by construction otherwise: the switch is read once per process from
//! the lease environment (inherited by all ranks), and the per-layer gate depends
//! only on `n_tok` and on which carrier that width selects - both identical on
//! every rank of a batch block (the carrier switches are read once at buffer
//! create and exchanged 8/8 in the handshake word). The local fallbacks are the
//! carriers that have no notify to pre-issue (the AgRs / counted / adoption-lane
//! branches, see `CombineCarrier`); `n_tok == 1` keeps the historical fallback
//! too, and every fallback is visible in the armed line as
//! `notify_preissued < layers`.
//!
//! Default off (unset / "" / "0"): the hook keeps `deep_ep_combine` exactly as
//! shipped - same bytes, same two launches, one cached `bool` per layer.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

/// The switch.
pub const BATCH_COMBINE_PRENOTIFY_SWITCH: &str = "IG_BATCH_COMBINE_PRENOTIFY";
/// The one line per process when the switch took effect.
pub const BATCH_COMBINE_PRENOTIFY_ARMED_LINE: &str = "BATCH_COMBINE_PRENOTIFY_ARMED";
/// Named failure of a pre-notify witness (loud, never a silent downgrade).
pub const BATCH_COMBINE_PRENOTIFY_FAIL_LINE: &str = "BATCH_COMBINE_PRENOTIFY_FAIL";
/// Named refusal of the unsupported combination: the switch is armed on the
/// owning lane, the layer is wider than one row, and its carrier has no notify
/// to pre-issue. One line per process; the layer keeps the shipped monolithic
/// combine, so this is a reported fallback, not a run failure.
pub const BATCH_COMBINE_PRENOTIFY_REFUSED_LINE: &str = "BATCH_COMBINE_PRENOTIFY_REFUSED";
/// Named fallback when the switch is set on a lane this hook does not serve.
pub const BATCH_COMBINE_PRENOTIFY_IGNORED_LINE: &str = "BATCH_COMBINE_PRENOTIFY_IGNORED";
/// Printed once when the switch is explicitly off.
pub const BATCH_COMBINE_PRENOTIFY_OFF_LINE: &str = "BATCH_COMBINE_PRENOTIFY_OFF";

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pure value contract of `IG_BATCH_COMBINE_PRENOTIFY` (unit-testable without a
/// device). `Ok(None)` = off, `Ok(Some(()))` = armed, `Err` = outside the
/// contract (never clamped, never silently off).
pub fn batch_combine_prenotify_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "{BATCH_COMBINE_PRENOTIFY_REFUSED_LINE}: IG_BATCH_COMBINE_PRENOTIFY={other} is not in {{0,1}} \
             (0 = the shipped monolithic combine with its inline notify, 1 = pre-issue the notify \
             before the expert chain; no clamping, no silent fallback)"
        )
        .into()),
    }
}

fn raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(BATCH_COMBINE_PRENOTIFY_SWITCH).ok())
        .clone()
}

/// Validate the switch once, before any model or device work.
pub fn batch_combine_prenotify_startup() -> Res<()> {
    static CHECKED: OnceLock<()> = OnceLock::new();
    if CHECKED.get().is_none() {
        let parsed = batch_combine_prenotify_parse(raw().as_deref())?;
        if parsed.is_none() && raw().is_some() {
            eprintln!(
                "ds: {BATCH_COMBINE_PRENOTIFY_OFF_LINE} switch={BATCH_COMBINE_PRENOTIFY_SWITCH}=0 \
                 (explicitly off: the batch lane keeps its inline combine notify)"
            );
        }
        let _ = CHECKED.set(());
    }
    Ok(())
}

/// Cached latch: `true` only when the switch is exactly "1" (validated at
/// startup, so a typo can never read as "off").
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        batch_combine_prenotify_parse(raw().as_deref())
            .expect("IG_BATCH_COMBINE_PRENOTIFY is validated by batch_combine_prenotify_startup")
            .is_some()
    })
}

/// Which combine carrier a layer runs, read from the C ABI's own phase
/// predicates (the three `deep_ep_combine_prepare` / `combine_impl` branch on,
/// deep_ep_cabi.cpp:1501-1530 and :1640-1651).
///
/// It decides whether a pre-issued notify exists at all: only the vendored
/// DeepEP intranode path launches `cached_notify_combine` (:1554-1559) and
/// accepts `combine_go(skip_notify=1)` (:1532+). Every other carrier has no
/// notify: its `combine_prepare` is a no-op (:1640-1651) and its
/// `combine_go(skip_notify=1)` is refused by name (:1507-1510 counted,
/// :1515-1518 adoption lane, :1525-1528 AgRs).
///
/// The order in [`CombineCarrier::from_phases`] mirrors `combine_impl` (the
/// entry point that refuses `skip_notify`), not `combine_prepare` (which only
/// has to answer "is there a notify to issue"): counted first (:1501), then the
/// NCCL AG/RS lane (:1514), then AgRs (:1522). A new carrier MUST add a variant
/// here and a branch in `from_phases` in the same commit that adds its C ABI
/// phase query; otherwise it would be classified as the vendored path and the
/// pre-notify would only be refused later, at the combine.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CombineCarrier {
    /// Vendored DeepEP intranode transport: `cached_notify_combine` +
    /// `intranode::combine`. The only carrier with a pre-issuable notify.
    DeepEp,
    /// Counted completion carrier (`IG_EP_CFT_COUNTED=1`,
    /// `deep_ep_cft_counted.h:291-293`: `num_tokens == 1`).
    CftCounted,
    /// NCCL all-gather / reduce-scatter adoption lane
    /// (`deep_ep_nccl_ag_rs_lane.inc:339-343`: armed and
    /// `0 < num_tokens <= max_tokens`; only in a `--lane-agrs` build).
    NcclAgRsLane,
    /// AgRs reduce-scatter decode carrier (`deep_ep_agrs.h:145`:
    /// `num_tokens == 1`).
    AgRs,
}

impl CombineCarrier {
    /// The carrier for one call width, from the C ABI's three exported phase
    /// predicates (deep_ep_cabi.cpp:2193-2244). Order = `combine_impl`'s branch
    /// order; the predicates select at most one non-vendored carrier per legal
    /// arm (the counted carrier requires AgRs armed and is checked first, the
    /// adoption lane is a separate build), so the order only decides the name in
    /// the refusal.
    pub const fn from_phases(cft_counted: bool, nccl_agrs_lane: bool, agrs_decode: bool) -> Self {
        if cft_counted {
            Self::CftCounted
        } else if nccl_agrs_lane {
            Self::NcclAgRsLane
        } else if agrs_decode {
            Self::AgRs
        } else {
            Self::DeepEp
        }
    }

    /// Whether this carrier launches a combine-side notify that can be
    /// pre-issued. Only the vendored DeepEP path does.
    pub const fn has_preissuable_notify(self) -> bool {
        matches!(self, Self::DeepEp)
    }

    /// Log token: what the refusal line names and what the C ABI calls the
    /// carrier in its own errors.
    pub const fn name(self) -> &'static str {
        match self {
            Self::DeepEp => "deep_ep",
            Self::CftCounted => "cft_counted",
            Self::NcclAgRsLane => "nccl_agrs_lane",
            Self::AgRs => "agrs",
        }
    }
}

/// Whether this layer may pre-issue the notify.
///
/// Keyed on the carrier identity, not on width alone: only a carrier that
/// actually launches `cached_notify_combine` can be pre-issued. Today's R=1
/// decode carriers happen to be selected by `num_tokens == 1`, but that is a
/// property of those carriers, not of the width: the Step-2 counted block
/// carrier selects on width (`IG_EP_CFT_BLOCK_TOKENS=8`) and was mis-armed by
/// the old `n_tok > 1`-only gate, which then failed at the combine with
/// `BATCH_COMBINE_PRENOTIFY_FAIL reason=prepare_refused`.
///
/// `n_tok > 1` is kept as the historical width floor (a width-1 layer keeps the
/// shipped path byte for byte); it is no longer the carrier test.
pub fn layer_applies(carrier: CombineCarrier, n_tok: usize) -> bool {
    should_pre_issue(on(), lane_owned(), carrier, n_tok)
}

/// The pure form of [`layer_applies`] (unit-testable without env or device).
pub const fn should_pre_issue(
    switch_on: bool,
    lane_owned: bool,
    carrier: CombineCarrier,
    n_tok: usize,
) -> bool {
    switch_on && lane_owned && n_tok > 1 && carrier.has_preissuable_notify()
}

/// The pure form of the refusal predicate: the unsupported combination is a
/// width>1 layer on the owning lane whose carrier has no notify to pre-issue.
pub const fn should_refuse(
    switch_on: bool,
    lane_owned: bool,
    carrier: CombineCarrier,
    n_tok: usize,
) -> bool {
    switch_on && lane_owned && n_tok > 1 && !carrier.has_preissuable_notify()
}

/// The refusal line: names the reason and the carrier, and says what the layer
/// does instead (the shipped monolithic combine keeps its inline notify, so the
/// run proceeds - this is never the `reason=prepare_refused` failure it
/// prevents).
pub fn carrier_refused_line(rank: u32, carrier: CombineCarrier, n_tok: usize) -> String {
    format!(
        "{BATCH_COMBINE_PRENOTIFY_REFUSED_LINE} rank={rank} \
         reason=carrier_has_no_preissuable_notify carrier={} n_tok={n_tok} \
         switch={BATCH_COMBINE_PRENOTIFY_SWITCH}=1 (that carrier has no \
         cached_notify_combine: combine_prepare is a no-op on it and \
         combine_go(skip_notify=1) is refused by name, so this layer falls back to \
         the shipped monolithic combine with its inline notify; unset the switch \
         for this arm)",
        carrier.name()
    )
}

/// Record the first layer that hit the unsupported combination; returns the line
/// to print exactly once (`None` afterwards, and whenever the switch is off, the
/// lane is not owned, the carrier can pre-issue, or the layer is width 1).
pub fn note_carrier_refused(rank: u32, carrier: CombineCarrier, n_tok: usize) -> Option<String> {
    if !should_refuse(on(), lane_owned(), carrier, n_tok) {
        return None;
    }
    if CARRIER_REFUSED.swap(true, Ordering::Relaxed) {
        return None;
    }
    Some(carrier_refused_line(rank, carrier, n_tok))
}

/// Set once by the continuous-batch driver: the switch is scoped to its
/// monolithic hook, so another lane that happens to run the same hook (the
/// single-sequence non-split lane, whose prefill chunks are `n_tok > 1`) must not
/// silently inherit it.
static OWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The continuous-batch driver owns this lane; the per-layer gate may apply.
pub fn note_lane_owned() {
    if on() {
        OWNED.store(true, Ordering::Relaxed);
    }
}

/// Whether the owning driver has taken the switch.
pub fn lane_owned() -> bool {
    on() && OWNED.load(Ordering::Relaxed)
}

static LAYERS: AtomicU64 = AtomicU64::new(0);
static PREISSUED: AtomicU64 = AtomicU64::new(0);
/// One-shot latch for the unsupported-combination refusal (never per layer).
static CARRIER_REFUSED: AtomicBool = AtomicBool::new(false);
static PREPARE_HANDLE: AtomicU64 = AtomicU64::new(0);

/// One layer this hook saw while the switch was armed (the divisor of
/// `notify_preissued`).
pub fn note_layer() {
    if on() {
        LAYERS.fetch_add(1, Ordering::Relaxed);
    }
}

/// One successfully pre-issued notify, with the handle it was issued against.
pub fn note_preissued(handle: usize) {
    if on() {
        PREISSUED.fetch_add(1, Ordering::Relaxed);
        PREPARE_HANDLE.store(handle as u64, Ordering::Relaxed);
    }
}

/// Layers seen while armed.
pub fn layers() -> u64 {
    LAYERS.load(Ordering::Relaxed)
}

/// Notifies pre-issued so far.
pub fn preissued() -> u64 {
    PREISSUED.load(Ordering::Relaxed)
}

/// Witness 1: a layer that pre-issued must still carry `combine_prepared` when it
/// reaches the combine. Without it the combine would launch with
/// `skip_notify=1` and no notify would ever have run on this rank - the peers
/// would wait for it forever.
pub fn check_prepared(prepared: bool, layer: usize) -> Res<()> {
    if !prepared {
        return Err(format!(
            "{BATCH_COMBINE_PRENOTIFY_FAIL_LINE} reason=missing_prepared_flag layer={layer} \
             (the layer pre-issued the notify but the flag is clear at the combine; \
             skip_notify=1 would launch the combine without any notify on this rank)"
        )
        .into());
    }
    Ok(())
}

/// Witness 2: the combine consumes the handle the notify was issued against.
pub fn check_handle(prepare_handle: u64, consumed: usize) -> Res<()> {
    if prepare_handle == 0 {
        return Err(format!(
            "{BATCH_COMBINE_PRENOTIFY_FAIL_LINE} reason=no_prepare_handle \
             consumed_handle={consumed:#x} (no pre-issued notify is recorded for this lane)"
        )
        .into());
    }
    if prepare_handle != consumed as u64 {
        return Err(format!(
            "{BATCH_COMBINE_PRENOTIFY_FAIL_LINE} reason=handle_mismatch \
             prepared={prepare_handle:#x} consumed={consumed:#x} (the notify would have cleaned \
             another layer's handle)"
        )
        .into());
    }
    Ok(())
}

/// The handle of the last pre-issued notify (0 when none was recorded).
pub fn prepare_handle() -> u64 {
    PREPARE_HANDLE.load(Ordering::Relaxed)
}

/// The one line per process: how many layers pre-issued and how many the hook
/// saw. `notify_preissued < layers` is legal and means some layer fell back to
/// the shipped monolithic call (a carrier without a pre-issuable notify, or a
/// width-1 layer; the width>1 carrier case is also named by
/// [`BATCH_COMBINE_PRENOTIFY_REFUSED_LINE`]). It is reported, not hidden, and
/// never silently spread over the real layers.
pub fn armed_line(rank: u32, layers: u64, preissued: u64) -> String {
    let fallback = layers.saturating_sub(preissued);
    format!(
        "{BATCH_COMBINE_PRENOTIFY_ARMED_LINE} rank={rank} layers={layers} \
         launches_per_layer_expected=1 notify_preissued={preissued} \
         combine_launches={preissued} fallback_layers={fallback} \
         switch={BATCH_COMBINE_PRENOTIFY_SWITCH}=1 \
         gate=prepared_flag,handle_match collective=all_ranks_required \
         ordering=notify_after_dispatch_complete_before_experts"
    )
}

/// The named fallback line for a lane this hook does not serve.
pub fn ignored_line(rank: u32, reason: &str) -> String {
    format!(
        "{BATCH_COMBINE_PRENOTIFY_IGNORED_LINE} rank={rank} reason={reason} \
         switch={BATCH_COMBINE_PRENOTIFY_SWITCH}=1 (only the continuous-batch driver's monolithic \
         device hook has the inline-notify combine this switch pre-issues; unset it for this arm)"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(batch_combine_prenotify_parse(None).unwrap().is_none());
        assert!(batch_combine_prenotify_parse(Some("")).unwrap().is_none());
        assert!(batch_combine_prenotify_parse(Some("0")).unwrap().is_none());
        assert!(batch_combine_prenotify_parse(Some(" 0 ")).unwrap().is_none());
        assert!(batch_combine_prenotify_parse(Some("1")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01", "pre"] {
            let e = batch_combine_prenotify_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("BATCH_COMBINE_PRENOTIFY_REFUSED"), "{bad}: {e}");
            assert!(e.contains("IG_BATCH_COMBINE_PRENOTIFY"), "{bad}: {e}");
        }
    }

    /// The gate is keyed on the carrier: the vendored DeepEP carrier still
    /// pre-issues at the batch-8 width exactly as today, and a carrier that has
    /// no notify does not pre-issue at ANY width - including the width>1 case
    /// (the Step-2 counted block carrier, T=8) that the old `n_tok > 1`-only gate
    /// mis-armed and then failed with `reason=prepare_refused`.
    #[test]
    fn gate_keys_on_the_carrier_not_only_the_width() {
        for c in [
            CombineCarrier::CftCounted,
            CombineCarrier::NcclAgRsLane,
            CombineCarrier::AgRs,
        ] {
            assert!(!c.has_preissuable_notify(), "{}", c.name());
            // Width>1 on a non-notify carrier is the defect: never pre-issue...
            assert!(!should_pre_issue(true, true, c, 8), "{}", c.name());
            // ...and name it as the unsupported combination instead.
            assert!(should_refuse(true, true, c, 8), "{}", c.name());
            // Width 1 was already falling back; it is not the new refusal.
            assert!(!should_refuse(true, true, c, 1), "{}", c.name());
        }
        // The current carrier still pre-issues, exactly as today.
        assert!(CombineCarrier::DeepEp.has_preissuable_notify());
        assert!(should_pre_issue(true, true, CombineCarrier::DeepEp, 8));
        assert!(!should_refuse(true, true, CombineCarrier::DeepEp, 8));
        // Armed on the owning lane, the two predicates partition the width>1
        // domain (pre-issue XOR refuse) - no silent third state.
        for c in [
            CombineCarrier::DeepEp,
            CombineCarrier::CftCounted,
            CombineCarrier::NcclAgRsLane,
            CombineCarrier::AgRs,
        ] {
            assert_ne!(
                should_pre_issue(true, true, c, 8),
                should_refuse(true, true, c, 8),
                "{}",
                c.name()
            );
        }
    }

    /// The default-off path is unchanged: no pre-issue, no refusal, whatever the
    /// carrier or the width. The lane scoping and the historical `n_tok == 1`
    /// floor are unchanged too.
    #[test]
    fn default_off_path_is_unchanged() {
        for c in [
            CombineCarrier::DeepEp,
            CombineCarrier::CftCounted,
            CombineCarrier::NcclAgRsLane,
            CombineCarrier::AgRs,
        ] {
            assert!(!should_pre_issue(false, true, c, 8), "{}", c.name());
            assert!(!should_pre_issue(false, false, c, 8), "{}", c.name());
            assert!(!should_refuse(false, true, c, 8), "{}", c.name());
            assert!(!should_pre_issue(false, true, c, 1), "{}", c.name());
        }
        // Switch on, lane not owned: the lane scoping is untouched.
        assert!(!should_pre_issue(true, false, CombineCarrier::DeepEp, 8));
        // The historical width floor is untouched (it is a floor, no longer the
        // carrier test): a width-1 vendored layer keeps the shipped path.
        assert!(!should_pre_issue(true, true, CombineCarrier::DeepEp, 1));
        assert!(!should_pre_issue(true, true, CombineCarrier::DeepEp, 0));
        // In this test binary `on()` is false, so the real entry point agrees
        // for every carrier.
        for c in [
            CombineCarrier::DeepEp,
            CombineCarrier::CftCounted,
            CombineCarrier::NcclAgRsLane,
            CombineCarrier::AgRs,
        ] {
            assert!(!layer_applies(c, 8), "{}", c.name());
            assert!(!layer_applies(c, 1), "{}", c.name());
        }
    }

    /// The carrier identity is the C ABI's branch order, not a second opinion:
    /// counted first (deep_ep_cabi.cpp:1501), then the adoption lane (:1514),
    /// then AgRs (:1522), vendored otherwise.
    #[test]
    fn carrier_identity_mirrors_the_cabi_branch_order() {
        use CombineCarrier::*;
        assert_eq!(CombineCarrier::from_phases(false, false, false), DeepEp);
        assert_eq!(CombineCarrier::from_phases(false, false, true), AgRs);
        assert_eq!(CombineCarrier::from_phases(false, true, false), NcclAgRsLane);
        assert_eq!(CombineCarrier::from_phases(false, true, true), NcclAgRsLane);
        assert_eq!(CombineCarrier::from_phases(true, false, false), CftCounted);
        assert_eq!(CombineCarrier::from_phases(true, false, true), CftCounted);
        assert_eq!(CombineCarrier::from_phases(true, true, true), CftCounted);
        assert_eq!(DeepEp.name(), "deep_ep");
        assert_eq!(CftCounted.name(), "cft_counted");
        assert_eq!(NcclAgRsLane.name(), "nccl_agrs_lane");
        assert_eq!(AgRs.name(), "agrs");
    }

    /// The refusal names the reason and the carrier, and is distinct from the
    /// hard-failure tokens (it is a reported fallback, not a run failure).
    #[test]
    fn refusal_names_the_reason_and_the_carrier() {
        let line = carrier_refused_line(3, CombineCarrier::CftCounted, 8);
        assert!(
            line.starts_with("BATCH_COMBINE_PRENOTIFY_REFUSED rank=3 "),
            "{line}"
        );
        assert!(
            line.contains("reason=carrier_has_no_preissuable_notify"),
            "{line}"
        );
        assert!(line.contains("carrier=cft_counted"), "{line}");
        assert!(line.contains("n_tok=8"), "{line}");
        assert!(
            line.contains("switch=IG_BATCH_COMBINE_PRENOTIFY=1"),
            "{line}"
        );
        assert!(line.contains("monolithic combine"), "{line}");
        assert!(!line.contains("  "), "double space in {line}");
        assert!(!line.contains("BATCH_COMBINE_PRENOTIFY_FAIL"), "{line}");
        assert!(!line.contains("reason=prepare_refused"), "{line}");
        // The line is only emitted for the unsupported combination; the switch is
        // off in this binary, so the one-shot emitter stays silent here.
        assert!(note_carrier_refused(0, CombineCarrier::CftCounted, 8).is_none());
    }

    #[test]
    fn witnesses_are_named() {
        assert!(check_prepared(true, 7).is_ok());
        let e = check_prepared(false, 7).unwrap_err().to_string();
        assert!(e.contains("BATCH_COMBINE_PRENOTIFY_FAIL"), "{e}");
        assert!(e.contains("reason=missing_prepared_flag"), "{e}");
        assert!(e.contains("layer=7"), "{e}");

        assert!(check_handle(0x2000, 0x2000).is_ok());
        let e = check_handle(0, 0x2000).unwrap_err().to_string();
        assert!(e.contains("reason=no_prepare_handle"), "{e}");
        let e = check_handle(0x1000, 0x2000).unwrap_err().to_string();
        assert!(e.contains("reason=handle_mismatch"), "{e}");
        assert!(e.contains("0x1000"), "{e}");
        assert!(e.contains("0x2000"), "{e}");
    }

    #[test]
    fn armed_line_field_order_is_pinned() {
        let line = armed_line(5, 1376, 1376);
        assert_eq!(
            line,
            "BATCH_COMBINE_PRENOTIFY_ARMED rank=5 layers=1376 launches_per_layer_expected=1 \
             notify_preissued=1376 combine_launches=1376 fallback_layers=0 \
             switch=IG_BATCH_COMBINE_PRENOTIFY=1 gate=prepared_flag,handle_match \
             collective=all_ranks_required ordering=notify_after_dispatch_complete_before_experts"
        );
        // A partial arming (layers without a pre-issuable notify fell back) is
        // reported.
        let line = armed_line(1, 1376, 1300);
        assert!(line.contains("notify_preissued=1300"), "{line}");
        assert!(line.contains("fallback_layers=76"), "{line}");
    }

    #[test]
    fn ignored_line_is_named() {
        let line = ignored_line(2, "not_the_continuous_batch_driver");
        assert!(line.starts_with("BATCH_COMBINE_PRENOTIFY_IGNORED rank=2 "), "{line}");
        assert!(line.contains("reason=not_the_continuous_batch_driver"), "{line}");
        assert!(line.contains("IG_BATCH_COMBINE_PRENOTIFY=1"), "{line}");
    }
}
