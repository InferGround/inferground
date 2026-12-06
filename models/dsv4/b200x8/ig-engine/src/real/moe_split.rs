//! Stage-2 round-5 D6 (measurement only, default off, env `IG_MOE_SPLIT=1`):
//! split the long lane's per-slot expert cost into sort / gate+up GEMM /
//! swiglu / down GEMM / weighted accumulate, and carry the weight bytes of the
//! two GEMM windows so the caller can price them in GB/s.
//!
//! Why this exists. Round-5 D4 closed the long cell's EP wait as eager
//! expert 58.6% / combine 29.7% / dispatch 11.1%. That left the expert share as
//! one number (~29.19 ms/token eager, ~6.98 ms graph-projected) against an
//! addressed weight budget of 17.1 GB/step (32 local MXFP4 experts x 3
//! matrices x 4.25 MiB x 43 layers), i.e. ~2.45 TB/s = 41% of the 6 TB/s
//! ceiling, while the DG masked chain measured 5.10 TB/s (85%) in isolation. A
//! single number cannot say which phase is inefficient, so this instrument
//! splits it.
//!
//! What it measures. Six timing-enabled CUDA events per layer are created once
//! (at [`arm`]) and recorded on the lane's per-thread stream at the boundaries
//! of the only code path that has these five phases, `dsv4_moe_static_mmq`
//! (models/dsv4/b200x8/ig-engine/src/real/dsv4.rs:17914, the grouped-MMQ static chain
//! reached from `run_routed_moe_dev_sel` via the split-device hook):
//!
//!   SORT_BEGIN   entry of the grouped-sort block, before `moe_mmq_sort`
//!   SORT_END     after `moe_mmq_sort` (the <<<1,1>>> device CSR build)
//!   GATEUP_END   after the second of the gate|up `mmq_ep_gemm` pair
//!   SWIGLU_END   after `swiglu_rows` (the weighted silu-mul per pair)
//!   DOWN_END     after the down `mmq_ep_gemm`
//!   ACCUM_END    after `moe_slot_sum_masked` (the weighted accumulate)
//!
//! The five windows are the deltas between consecutive slots:
//!
//!   sort    SORT_BEGIN -> SORT_END     device CSR + ids_dst/bounds build
//!   gateup  SORT_END   -> GATEUP_END   activation q8 scatter + gate GEMM + up
//!                                      GEMM (both inside the MMQ entry)
//!   swiglu  GATEUP_END -> SWIGLU_END   weighted swiglu over n_tok*n_used rows
//!   down    SWIGLU_END -> DOWN_END     mid q8 scatter + down GEMM
//!   accum   DOWN_END   -> ACCUM_END    masked per-token slot sum into moe_out
//!
//! Where the numbers come from. Every window is stream GPU time (event
//! elapsed), not host wall clock, so a launch gap inside a window shows up as
//! idle time in that window and nothing is hidden.
//!
//! Weights addressed. The two GEMM windows are the only ones whose cost should
//! be weight-bandwidth bound, so the instrument also accumulates
//!
//!   bytes_gateup = n_local * (gate_bytes + up_bytes)   per layer
//!   bytes_down   = n_local * down_bytes                per layer
//!
//! with `n_local` the number of locally owned routed experts and the per-matrix
//! byte counts the MMQ channel stride of the slab. This is the *addressed*
//! local-shard budget (what a step would read if every local expert had rows),
//! which is the same denominator the round-5 D4 byte estimate used. It is an
//! upper bound on the DRAM traffic: the MMQ kernel tests `jt*J >= col_diff` and
//! returns before the K loop, so an expert group with no valid row is skipped.
//! Bytes are counted on the host once per layer and folded per *read* layer in
//! [`take_step`], so a replayed step (host body not run) still books the same
//! per-layer bytes as the capture step.
//!
//! Non-perturbation contract:
//!   * default off: unset / "" / "0" arms nothing; every call site pays one
//!     cached atomic load before it touches an event;
//!   * events only: no kernel, no host sync, no D2H, no launch-order change, no
//!     numeric change -- an armed run must produce bit-identical ids;
//!   * one read per decode step, at the take point where the logits readback
//!     has already drained the stream, so no extra synchronization point is
//!     added;
//!   * armed immediately before the R=1 decode loop, so prefill rows can never
//!     enter either the event ring or the byte accumulator.
//!
//! CUDA-graph replay. The five windows do survive whole-step capture: an event
//! record inside the captured region becomes an event record node, and every
//! replay re-stamps it with the replay's device time. This is the same
//! mechanism the shipped `IG_PROF` GPU segments already rely on (GpuProf's
//! events are recorded in the same captured layer body; dsv4.rs:9566 states the
//! contract for the graph envelope). What does NOT run on a replay step is the
//! host body, so [`mark`] is not called: the per-layer "recorded at least once"
//! bit is sticky (set on the capture/eager host run, never cleared), exactly
//! like the round-5 D4 EP decomposition, and [`take_step`] reads every sticky
//! layer each step. A layer that falls back to the legacy chain clears its
//! sticky bit ([`abandon`]), so a stale timestamp can never be printed as a
//! fresh one.
//!
//! Refusals are by name (never a silent zero line): bad switch value, missing
//! `IG_PROF`, a lane that is not the split-device hook, R > 1, or a lane whose
//! expert chain is not the grouped MMQ one (`IG_MOE_MMQ_EP`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// The switch. Unset / "" / "0" keeps the historical lane byte for byte.
pub const MOE_SPLIT_SWITCH: &str = "IG_MOE_SPLIT";

/// Event slots per layer.
pub const MOE_SPLIT_SLOTS: usize = 6;
/// Entry of the grouped-sort block (before `moe_mmq_sort`).
pub const MOE_SPLIT_SORT_BEGIN: usize = 0;
/// After `moe_mmq_sort`.
pub const MOE_SPLIT_SORT_END: usize = 1;
/// After the gate|up `mmq_ep_gemm` pair.
pub const MOE_SPLIT_GATEUP_END: usize = 2;
/// After `swiglu_rows`.
pub const MOE_SPLIT_SWIGLU_END: usize = 3;
/// After the down `mmq_ep_gemm`.
pub const MOE_SPLIT_DOWN_END: usize = 4;
/// After `moe_slot_sum_masked` (also the sticky "this layer is complete" bit).
pub const MOE_SPLIT_ACCUM_END: usize = 5;

/// The five additive windows derived from the six slots.
pub const MOE_SPLIT_WINDOWS: usize = 5;
pub const MOE_SPLIT_WINDOW_NAMES: [&str; MOE_SPLIT_WINDOWS] =
    ["sort", "gateup", "swiglu", "down", "accum"];

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pure value contract of `IG_MOE_SPLIT` (unit-testable without a device).
///
/// `Ok(None)` = off (unset / "" / "0"), `Ok(Some(()))` = armed, `Err` = a value
/// outside the contract. No clamping and no silent fallback: a typo must not
/// read as "off".
pub fn moe_split_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "MOE_SPLIT_REFUSED: {MOE_SPLIT_SWITCH}={other} is not in {{0,1}} (diagnostic only: the \
             value arms the event-only split of the long lane's per-slot expert cost; no clamping, \
             no silent fallback)"
        )
        .into()),
    }
}

/// Cached `IG_MOE_SPLIT` read. Latched once at process start.
fn moe_split_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(MOE_SPLIT_SWITCH).ok())
        .clone()
}

/// Fast path for every call site: false unless the instrument is armed.
static ARMED: AtomicBool = AtomicBool::new(false);

/// True when the split instrument is armed (one relaxed load).
pub fn armed() -> bool {
    ARMED.load(Ordering::Relaxed)
}

/// One decode step's split. All values are nanoseconds except the two byte
/// totals.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeSplitStep {
    /// The five additive windows, in [`MOE_SPLIT_WINDOW_NAMES`] order.
    pub win_ns: [u64; MOE_SPLIT_WINDOWS],
    /// Addressed gate+up weight bytes of this step.
    pub bytes_gateup: u64,
    /// Addressed down weight bytes of this step.
    pub bytes_down: u64,
    /// Layers whose five windows were readable in this step.
    pub layers: u32,
    /// Layers skipped because they never completed a set (dense layer, or a
    /// layer whose MMQ entry fell back to the legacy chain).
    pub skipped: u32,
    /// Layers skipped because an event read failed (e.g. not re-recorded yet).
    pub bad: u32,
}

impl MoeSplitStep {
    /// Sum of the five children.
    pub fn total_ns(&self) -> u64 {
        self.win_ns.iter().sum()
    }
}

/// Run-level accumulator (pure host; the values are already-taken step sums).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MoeSplitAcc {
    pub steps: u64,
    pub sums_ns: [u64; MOE_SPLIT_WINDOWS],
    pub bytes_gateup: u64,
    pub bytes_down: u64,
    pub layers: u64,
    pub skipped: u64,
    pub bad: u64,
    /// Locally owned routed experts of the grouped slab (0 until noted).
    pub n_local: u32,
}

impl MoeSplitAcc {
    /// Fold one step in.
    pub fn add(&mut self, s: &MoeSplitStep) {
        self.steps += 1;
        for (dst, v) in self.sums_ns.iter_mut().zip(s.win_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        self.bytes_gateup = self.bytes_gateup.saturating_add(s.bytes_gateup);
        self.bytes_down = self.bytes_down.saturating_add(s.bytes_down);
        self.layers = self.layers.saturating_add(s.layers as u64);
        self.skipped = self.skipped.saturating_add(s.skipped as u64);
        self.bad = self.bad.saturating_add(s.bad as u64);
    }

    /// Mean of the five windows per decode step, in microseconds.
    pub fn mean_per_step_us(&self) -> [f64; MOE_SPLIT_WINDOWS] {
        let d = self.steps.max(1) as f64;
        let mut out = [0.0f64; MOE_SPLIT_WINDOWS];
        for (o, v) in out.iter_mut().zip(self.sums_ns.iter()) {
            *o = *v as f64 / 1e3 / d;
        }
        out
    }

    /// Mean total per decode step, in microseconds.
    pub fn mean_total_per_step_us(&self) -> f64 {
        self.sums_ns.iter().sum::<u64>() as f64 / 1e3 / self.steps.max(1) as f64
    }

    /// Share of each window in the summed five (percent; 0 when empty).
    pub fn shares_pct(&self) -> [f64; MOE_SPLIT_WINDOWS] {
        let total: u64 = self.sums_ns.iter().sum();
        let mut out = [0.0f64; MOE_SPLIT_WINDOWS];
        if total == 0 {
            return out;
        }
        for (o, v) in out.iter_mut().zip(self.sums_ns.iter()) {
            *o = 100.0 * *v as f64 / total as f64;
        }
        out
    }

    /// Addressed-bandwidth of one GEMM window in GB/s (0 when the window is
    /// empty). `bytes / (ns * 1e-9) / 1e9` = `bytes / ns`.
    pub fn gbps(bytes: u64, ns: u64) -> f64 {
        if ns == 0 {
            0.0
        } else {
            bytes as f64 / ns as f64
        }
    }

    /// The run summary line. `rank` only labels the line (the caller knows its
    /// rank; the engine does not).
    ///
    /// Field contract (so a reader never has to guess):
    ///   * `sort_us` .. `accum_us` are RUN TOTALS of stream GPU time;
    ///   * `total_us` is their sum; `per_step_us` is `total_us / steps`;
    ///   * `share_pct` are percentages of `total_us`;
    ///   * `bytes_gateup` / `bytes_down` are RUN TOTALS of addressed weight
    ///     bytes, so GB/s = bytes / us / 1000 directly (see [`Self::gbps`]);
    ///   * `layers` is the total number of layer reads (steps x layers), so a
    ///     per-layer mean is `sort_us / layers`;
    ///   * `skipped` / `bad` are the layer reads left out of the partition: a
    ///     layer that never completed a set (dense layer, or an MMQ fallback to
    ///     the legacy chain) and a layer whose event pair did not read. A
    ///     nonzero `bad` with `layers=0` is an instrument defect, never a
    ///     result.
    pub fn summary_line(&self, rank: u32) -> String {
        let sh = self.shares_pct();
        format!(
            "ds: MOE_SPLIT_SUMMARY rank={rank} steps={} layers={} sort_us={:.3} gateup_us={:.3} \
             swiglu_us={:.3} down_us={:.3} accum_us={:.3} total_us={:.3} per_step_us={:.3} \
             share_pct sort={:.1} gateup={:.1} swiglu={:.1} down={:.1} accum={:.1} \
             bytes_gateup={} bytes_down={} n_local={} skipped={} bad={}",
            self.steps,
            self.layers,
            self.sums_ns[0] as f64 / 1e3,
            self.sums_ns[1] as f64 / 1e3,
            self.sums_ns[2] as f64 / 1e3,
            self.sums_ns[3] as f64 / 1e3,
            self.sums_ns[4] as f64 / 1e3,
            self.sums_ns.iter().sum::<u64>() as f64 / 1e3,
            self.mean_total_per_step_us(),
            sh[0],
            sh[1],
            sh[2],
            sh[3],
            sh[4],
            self.bytes_gateup,
            self.bytes_down,
            self.n_local,
            self.skipped,
            self.bad,
        )
    }
}

/// The armed instrument: the per-layer event ring plus the step/run
/// accumulators and the per-layer byte contract.
pub struct MoeSplit {
    n_layer: usize,
    /// `n_layer * MOE_SPLIT_SLOTS` timing events, created once and reused.
    ev: Vec<ig_kernels::XTimeEvent>,
    /// Per layer: the six slots completed at least once. Never cleared by a
    /// step, because a captured graph replays the event records without running
    /// the host marks. Cleared by [`Self::abandon`] when the layer's MMQ entry
    /// refused and the legacy chain ran instead.
    sticky: Vec<bool>,
    /// Per layer: addressed gate+up / down weight bytes (host-side constant).
    layer_bytes: Vec<(u64, u64)>,
    /// Locally owned routed experts of the slab.
    n_local: u32,
    acc: MoeSplitAcc,
}

impl MoeSplit {
    fn new(n_layer: usize) -> Res<Self> {
        if n_layer == 0 {
            return Err("MOE_SPLIT_REFUSED: IG_MOE_SPLIT=1 needs a model layer count > 0".into());
        }
        let mut ev = Vec::with_capacity(n_layer * MOE_SPLIT_SLOTS);
        for _ in 0..n_layer * MOE_SPLIT_SLOTS {
            ev.push(
                ig_kernels::XTimeEvent::new()
                    .map_err(|e| format!("MOE_SPLIT event create: {e}"))?,
            );
        }
        Ok(MoeSplit {
            n_layer,
            ev,
            sticky: vec![false; n_layer],
            layer_bytes: vec![(0, 0); n_layer],
            n_local: 0,
            acc: MoeSplitAcc::default(),
        })
    }

    /// Record one slot of one layer.
    fn mark(&mut self, il: usize, slot: usize) -> Res<()> {
        if il >= self.n_layer || slot >= MOE_SPLIT_SLOTS {
            return Ok(());
        }
        let idx = il * MOE_SPLIT_SLOTS + slot;
        self.ev[idx]
            .record()
            .map_err(|e| format!("MOE_SPLIT record layer {il} slot {slot}: {e}"))?;
        if slot == MOE_SPLIT_ACCUM_END {
            self.sticky[il] = true;
        }
        Ok(())
    }

    /// Book one layer's addressed weight bytes (host-side constant; idempotent
    /// across steps and capture/replay because it is only stored, never summed
    /// here).
    fn note_bytes(&mut self, il: usize, gateup: u64, down: u64, n_local: u32) {
        if il >= self.n_layer {
            return;
        }
        self.layer_bytes[il] = (gateup, down);
        self.n_local = n_local;
    }

    /// The layer's MMQ entry refused and the legacy chain ran: its five slots
    /// are no longer a complete set, so a stale timestamp must never be read.
    fn abandon(&mut self, il: usize) {
        if il < self.n_layer {
            self.sticky[il] = false;
        }
    }

    /// Read the whole ring once and fold it into the run accumulator. No
    /// synchronization is added: the caller runs this where the step's logits
    /// readback has already drained the stream. A sticky layer whose event set
    /// does not read is counted in `bad` and left out of the partition, so a
    /// partial sum is never printed as a total.
    fn take(&mut self) -> MoeSplitStep {
        let mut st = MoeSplitStep::default();
        for il in 0..self.n_layer {
            if !self.sticky[il] {
                st.skipped += 1;
                continue;
            }
            let base = il * MOE_SPLIT_SLOTS;
            let mut win = [0u64; MOE_SPLIT_WINDOWS];
            let mut ok = true;
            for (w, slot) in win.iter_mut().enumerate() {
                match self.ev[base + w + 1].elapsed(&self.ev[base + w]) {
                    Ok(us) => *slot = (us * 1e3).round() as u64,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                for (dst, v) in st.win_ns.iter_mut().zip(win.iter()) {
                    *dst = dst.saturating_add(*v);
                }
                st.bytes_gateup = st.bytes_gateup.saturating_add(self.layer_bytes[il].0);
                st.bytes_down = st.bytes_down.saturating_add(self.layer_bytes[il].1);
                st.layers += 1;
            } else {
                st.bad += 1;
            }
        }
        self.acc.add(&st);
        self.acc.n_local = self.n_local;
        st
    }
}

fn store() -> &'static std::sync::Mutex<Option<MoeSplit>> {
    &super::owner_ctx::owner_stores().moe_split
}

/// Arm the instrument, or return `Ok(())` doing nothing when the switch is off.
///
/// `recordable` must be true only on the split-device hook lane (DeepEP C ABI +
/// device resident + dispatch split), `decode_rows` is the per-rank decode width
/// of this lane, `prof_on` is `IG_PROF`. The grouped-MMQ build is checked too:
/// the five windows exist only in `dsv4_moe_static_mmq`, so any other expert
/// chain would print a zero line.
pub fn arm(n_layer: usize, recordable: bool, decode_rows: usize, prof_on: bool) -> Res<()> {
    if moe_split_parse(moe_split_raw().as_deref())?.is_none() {
        return Ok(());
    }
    if !prof_on {
        return Err(format!(
            "MOE_SPLIT_REFUSED: {MOE_SPLIT_SWITCH}=1 requires IG_PROF=1 (the switch is an \
             attribution of the profiled lane; an unprofiled run has no segment table to read it \
             next to)"
        )
        .into());
    }
    if decode_rows > 1 {
        return Err(format!(
            "MOE_SPLIT_REFUSED: {MOE_SPLIT_SWITCH}=1 supports one decode row per rank (R=1) but \
             this lane is running rows={decode_rows} (the per-step take is wired into the R=1 \
             decode loop only)"
        )
        .into());
    }
    if !recordable {
        return Err(format!(
            "MOE_SPLIT_REFUSED: {MOE_SPLIT_SWITCH}=1 requires the split device hook \
             (IG_EP_DEEPE_CABI=1 + IG_EP_DEVICE_RESIDENT=1 + IG_EP_DISPATCH_SPLIT=1): the five \
             windows live in dsv4_moe_static_mmq, reached from ep_layer_deepep_dev_post_tgt -> \
             run_sel, so any other lane would print zeros. No silent fallback."
        )
        .into());
    }
    if !super::ep_shard::mmq_ep_enabled() {
        return Err(format!(
            "MOE_SPLIT_REFUSED: {MOE_SPLIT_SWITCH}=1 requires IG_MOE_MMQ_EP=1: the five windows are \
             the grouped-MMQ static chain's sort / gate+up / swiglu / down / accumulate; the \
             legacy dp4a chain has no sort and no accumulate phase, so the line would be zeros. \
             No silent fallback."
        )
        .into());
    }
    let ms = MoeSplit::new(n_layer)?;
    let mut g = store()
        .lock()
        .map_err(|_| "MOE_SPLIT poisoned".to_string())?;
    *g = Some(ms);
    ARMED.store(true, Ordering::Release);
    eprintln!(
        "ds: MOE_SPLIT_ARMED layers={n_layer} events={} windows={} switch={MOE_SPLIT_SWITCH}=1 \
         read=one_per_decode_step syncs_added=0 ids=identical_to_uninstrumented \
         bytes=addressed_local_slab (upper bound: the MMQ kernel skips empty expert groups) \
         crosscheck=sum_of_the_five_windows_is_the_expert_chain_of_dsv4_moe_static_mmq \
         (skipped>0 with layers=0 names an MMQ fallback to the legacy chain - grep the \
         IG_MOE_MMQ_EP refused line; bad>0 names a failed event read - either is a defect, \
         never a result)",
        n_layer * MOE_SPLIT_SLOTS,
        MOE_SPLIT_WINDOW_NAMES.join(","),
    );
    Ok(())
}

/// Record one slot of one layer (no-op unless armed).
pub fn mark(il: usize, slot: usize) -> super::Result<()> {
    if !armed() {
        return Ok(());
    }
    let mut g = store()
        .lock()
        .map_err(|_| "MOE_SPLIT poisoned".to_string())?;
    if let Some(ms) = g.as_mut() {
        ms.mark(il, slot)?;
    }
    Ok(())
}

/// Book one layer's addressed gate+up / down weight bytes (no-op unless armed).
pub fn note_bytes(il: usize, gateup: u64, down: u64, n_local: u32) {
    if !armed() {
        return;
    }
    if let Ok(mut g) = store().lock() {
        if let Some(ms) = g.as_mut() {
            ms.note_bytes(il, gateup, down, n_local);
        }
    }
}

/// Drop one layer's sticky bit because its MMQ entry refused (no-op unless
/// armed).
pub fn abandon(il: usize) {
    if !armed() {
        return;
    }
    if let Ok(mut g) = store().lock() {
        if let Some(ms) = g.as_mut() {
            ms.abandon(il);
        }
    }
}

/// Read the ring once and fold it into the run accumulator. Returns the
/// finished step when armed (the caller may ignore it; the console line is the
/// run summary printed by [`summary`]).
pub fn take_step() -> Option<MoeSplitStep> {
    if !armed() {
        return None;
    }
    let mut g = store().lock().ok()?;
    g.as_mut().map(|ms| ms.take())
}

/// The one run-summary line (see [`MoeSplitAcc::summary_line`]), or `None` when
/// the instrument is not armed.
pub fn summary(rank: u32) -> Option<String> {
    if !armed() {
        return None;
    }
    let g = store().lock().ok()?;
    g.as_ref().map(|ms| ms.acc.summary_line(rank))
}

/// Disarm and drop the ring (process teardown / a second carrier in one
/// process). Safe to call when never armed.
pub fn disarm() {
    ARMED.store(false, Ordering::Release);
    if let Ok(mut g) = store().lock() {
        *g = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(moe_split_parse(None).unwrap().is_none());
        assert!(moe_split_parse(Some("")).unwrap().is_none());
        assert!(moe_split_parse(Some("0")).unwrap().is_none());
        assert!(moe_split_parse(Some(" 0 ")).unwrap().is_none());
        assert!(moe_split_parse(Some("1")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01"] {
            let e = moe_split_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("MOE_SPLIT_REFUSED"), "{bad}: {e}");
            assert!(e.contains("IG_MOE_SPLIT"), "{bad}: {e}");
        }
    }

    #[test]
    fn acc_means_shares_and_summary_fields() {
        let mut acc = MoeSplitAcc::default();
        assert_eq!(acc.mean_per_step_us(), [0.0; MOE_SPLIT_WINDOWS]);
        assert_eq!(acc.shares_pct(), [0.0; MOE_SPLIT_WINDOWS]);
        assert_eq!(acc.mean_total_per_step_us(), 0.0);
        let empty = acc.summary_line(3);
        assert!(empty.starts_with("ds: MOE_SPLIT_SUMMARY rank=3 steps=0 layers=0 "));
        assert!(empty.contains("total_us=0.000 per_step_us=0.000"), "{empty}");
        assert!(empty.contains("bytes_gateup=0 bytes_down=0"), "{empty}");

        // Two steps, 43 layers each, 100/50/30/20/10 us per step.
        for _ in 0..2 {
            acc.add(&MoeSplitStep {
                win_ns: [100_000, 50_000, 30_000, 20_000, 10_000],
                bytes_gateup: 1_000,
                bytes_down: 500,
                layers: 43,
                skipped: 0,
                bad: 0,
            });
        }
        acc.n_local = 32;
        assert_eq!(acc.steps, 2);
        assert_eq!(acc.layers, 86);
        assert_eq!(acc.mean_per_step_us(), [100.0, 50.0, 30.0, 20.0, 10.0]);
        assert!((acc.mean_total_per_step_us() - 210.0).abs() < 1e-9);
        let sh = acc.shares_pct();
        // 210 us/step total: 100/210, 50/210, ...
        for (got, want) in sh.iter().zip([100.0, 50.0, 30.0, 20.0, 10.0].iter()) {
            assert!((got - want / 210.0 * 100.0).abs() < 1e-9, "{sh:?}");
        }
        // Bytes / ns is GB/s (1 B/ns = 1e9 B/s = 1 GB/s): 2000 B over the
        // 100_000 ns gateup sum = 0.02 GB/s. The unit-test value is tiny on
        // purpose; the conversion is what is asserted.
        assert!((MoeSplitAcc::gbps(acc.bytes_gateup, acc.sums_ns[1]) - 0.02).abs() < 1e-12);
        // A real-shaped point: 17.1e9 B over 6.98e6 us (= 6.98e9 ns) = 2.45 GB/s
        // per the round-5 D4 byte estimate -- asserted as the identity the
        // report uses, so the line's units cannot drift silently.
        assert!((MoeSplitAcc::gbps(17_100_000_000, 6_980_000_000) - 2.4498).abs() < 1e-3);
        assert_eq!(MoeSplitAcc::gbps(0, 0), 0.0);

        let line = acc.summary_line(7);
        assert!(line.starts_with("ds: MOE_SPLIT_SUMMARY rank=7 steps=2 layers=86 "), "{line}");
        assert!(line.contains(" sort_us=200.000 gateup_us=100.000 swiglu_us=60.000 "), "{line}");
        assert!(line.contains(" down_us=40.000 accum_us=20.000 total_us=420.000 "), "{line}");
        assert!(line.contains(" per_step_us=210.000 "), "{line}");
        assert!(line.contains(" share_pct sort="), "{line}");
        assert!(line.contains(" bytes_gateup=2000 bytes_down=1000 n_local=32 skipped=0 bad=0"), "{line}");
        // The five shares add up to 100 (within formatting).
        let shares: Vec<f64> = line
            .split("share_pct ")
            .nth(1)
            .unwrap()
            .split(" bytes_gateup=")
            .next()
            .unwrap()
            .split(' ')
            .map(|kv| kv.split('=').nth(1).unwrap().parse::<f64>().unwrap())
            .collect();
        assert_eq!(shares.len(), MOE_SPLIT_WINDOWS);
        assert!((shares.iter().sum::<f64>() - 100.0).abs() < 0.11, "{shares:?}");
        assert!(line.ends_with("n_local=32 skipped=0 bad=0"), "{line}");
    }

    #[test]
    fn step_total_is_the_sum_of_the_children() {
        let st = MoeSplitStep {
            win_ns: [7, 11, 13, 17, 19],
            ..MoeSplitStep::default()
        };
        assert_eq!(st.total_ns(), 67);
    }
}
