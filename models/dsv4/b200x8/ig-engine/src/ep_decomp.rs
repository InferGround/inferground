//! Stage-2 round-5 D4 (measurement only, default off): decompose the long
//! cell's per-layer EP wait into dispatch-wait / expert / combine / other.
//!
//! Why this exists. The long cell (R=1, arm `o_r1_long_gemv_big`, E2+E3) reports
//! `seg_ep_wait` = 12.11 ms/step (282 us over its 43 layers) while the
//! profiler's `seg_ep_expert` reads exactly 0.000000. That zero does NOT mean
//! "no expert time": the four-way EP sub-window split of the token-attribution
//! pool (`IG_PROF_EP`) is a second opt-in on top of `IG_PROF`, and the long-cell
//! payload profile deliberately leaves it off (its seven stamp nodes per MoE
//! layer change both the measurement and the capture regime). The 282 us/layer
//! therefore has never been attributed. This module adds a *separate*,
//! event-only instrument that does not touch the stamp pool.
//!
//! What it measures. Five timing-enabled CUDA events per layer are recorded on
//! the lane's own per-thread stream at the boundaries of the split device hook
//! (`ep_layer_deepep_dev_pre_tgt` / `ep_layer_deepep_dev_post_tgt`):
//!
//!   WAIT_IN  entry of the post hook, i.e. the engine's B2 point: the shared
//!            expert is done on the default stream (this opens `ep_wait`)
//!   READY    dispatch data consumable: after `deep_ep_dispatch_wait` and the
//!            side-stream completion event the default stream waits on
//!   EXPERT   local expert chain done: receive-row unpack + remap + the routed
//!            expert kernels + the receive-row repack
//!   COMB     combine done: after `deep_ep_combine` and its completion event
//!   TAIL     hook done: the combine-output unpack into the caller's view
//!            (this closes `ep_wait`)
//!
//! The four windows partition the post hook, so `ep_wait` = their sum:
//!
//!   disp_wait  WAIT_IN -> READY    cross-rank dispatch data / barrier wait
//!   expert     READY   -> EXPERT   this rank's routed-expert compute
//!   comb       EXPERT  -> COMB     combine transport + the peer rendezvous
//!                                  (the "slowest rank's expert" shows up here)
//!   other      COMB    -> TAIL     the combine-output unpack (ep_tail)
//!
//! Host issue cost. `disp_issue` is the HOST clock of the pre hook (pack the
//! input rows, widen the routing ids, zero the fixed-receive buffers, submit
//! `deep_ep_dispatch_issue`). It is outside the `ep_wait` window (it belongs to
//! `seg_ep_issue`), and it can only be measured when the host actually runs the
//! hook: under whole-step graph replay the hook does not run, so a replay step
//! legitimately reports `disp_issue=0.0` with `host_layers=0`. That is reported
//! instead of being papered over.
//!
//! Non-perturbation contract:
//!   * default off: unset / "" / "0" arms nothing, and every call site pays one
//!     cached boolean before it touches an event;
//!   * events only: no device kernel, no host sync, no D2H, no launch-order
//!     change, no numeric change -- an armed run must produce bit-identical ids
//!     to the uninstrumented run;
//!   * one read per decode step, at the step end where the logits readback has
//!     already drained the stream, so no extra synchronization point is added;
//!   * prefill rows (n_tok != 1) record nothing, so the decode-only caliber is
//!     not diluted and the prefill phase is untouched.
//!
//! Nested-window discipline (AGENTS / GUIDE): `ep_wait` is the parent and these
//! four are its children. They are additive among themselves and are NEVER
//! added to the eight top-level segments.
//!
//! Validity criterion (read this before trusting a line). The engine's
//! `seg_ep_wait` and the sum of these four windows bracket the same span of the
//! same stream, so they must agree to a few percent on every step. Two failure
//! signatures are named instead of hidden: (a) `layers=0` with `bad>0` means the
//! event ring could not be read back (an event pair not completed, or a
//! whole-step capture that did not carry the event-record nodes), and (b) a
//! persistent gap between the two sums means the instrument is not measuring
//! what it claims. In both cases the numbers are NOT a result. The read never
//! fabricates: a layer whose pair does not read is dropped from `layers` and
//! counted in `bad`, so a partial sum can never be printed as a total.

use std::sync::OnceLock;

/// The switch. Unset / "" / "0" keeps the historical lane byte for byte.
pub const EP_DECOMP_SWITCH: &str = "IG_EP_DECOMP";

/// Event slots per layer.
pub const EP_DECOMP_SLOTS: usize = 5;
/// Post-hook entry: opens `ep_wait` (the engine's B2 point).
pub const EP_DECOMP_WAIT_IN: usize = 0;
/// Dispatch data consumable on this rank.
pub const EP_DECOMP_READY: usize = 1;
/// Local routed-expert chain done (including the receive-row repack).
pub const EP_DECOMP_EXPERT: usize = 2;
/// Combine done (kernel + completion event).
pub const EP_DECOMP_COMB: usize = 3;
/// Hook done: the combine-output unpack finished (closes `ep_wait`).
pub const EP_DECOMP_TAIL: usize = 4;

/// The four additive windows derived from the five slots.
pub const EP_DECOMP_WINDOWS: usize = 4;
pub const EP_DECOMP_WINDOW_NAMES: [&str; EP_DECOMP_WINDOWS] =
    ["disp_wait", "expert", "comb", "other"];

/// Stable tag of the per-step line in the profiler sink file: the file line is
/// `ep_decomp step=<n> <same fields as the console line>`. Lower case and free
/// of the `ds: ` prefix on purpose: the sink is the profiler's own
/// `key=value` file (`IG_EP_PROF_OUT`), so the instrument's rows must be
/// distinguishable from a profiler key by one anchored grep
/// (`^ep_decomp step=` counts exactly the decode steps).
pub const EP_DECOMP_SINK_STEP_TAG: &str = "ep_decomp";
/// Stable tag of the run summary in the profiler sink file:
/// `ep_decomp_summary steps=<n> ...`, one line per run and per rank.
pub const EP_DECOMP_SINK_SUMMARY_TAG: &str = "ep_decomp_summary";

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pure value contract of `IG_EP_DECOMP` (unit-testable without a device).
///
/// `Ok(None)` = off (unset / "" / "0"), `Ok(Some(()))` = armed, `Err` = a value
/// outside the contract. No clamping and no silent fallback: a typo must not
/// read as "off".
pub fn ep_decomp_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "EP_DECOMP_REFUSED: IG_EP_DECOMP={other} is not in {{0,1}} (diagnostic only: the \
             value arms the event-only decomposition of the long-lane EP wait; no clamping, no \
             silent fallback)"
        )
        .into()),
    }
}

/// Cached `IG_EP_DECOMP` read. Latched once at process start by [`EpDecomp::arm`].
fn ep_decomp_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(EP_DECOMP_SWITCH).ok())
        .clone()
}

/// One decode step's decomposition. All values are nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EpDecompStep {
    /// The four additive windows, in [`EP_DECOMP_WINDOW_NAMES`] order.
    pub win_ns: [u64; EP_DECOMP_WINDOWS],
    /// Host issue clock summed over the layers whose pre hook ran on the host
    /// (0 on a graph-replay step: the host hook does not run there).
    pub issue_ns: u64,
    /// Layers whose five events were all readable in this step.
    pub layers: u32,
    /// Layers whose pre hook (hence the host issue clock) ran in this step.
    pub host_layers: u32,
    /// Layers skipped because the event set was never complete (a dense layer,
    /// or a step that recorded nothing).
    pub skipped: u32,
    /// Layers skipped because an event read failed (e.g. not yet re-recorded).
    pub bad: u32,
}

impl EpDecompStep {
    /// `ep_wait` as this instrument sees it (the sum of the four children).
    pub fn total_ns(&self) -> u64 {
        self.win_ns.iter().sum()
    }

    /// Mean `ep_wait` per layer in ns (0 when no layer was readable).
    pub fn per_layer_ns(&self) -> f64 {
        if self.layers == 0 {
            0.0
        } else {
            self.total_ns() as f64 / self.layers as f64
        }
    }

    /// The field body shared by the console line and the profiler sink line.
    /// The seven fields the round-5 D4 work order names come first and in
    /// order; the trailing `total=` / `layers=` / `host_layers=` / `skipped=` /
    /// `bad=` fields are the accounting that makes the line checkable offline
    /// (`total` = sum of the four children, `layers` = the divisor of
    /// `per_layer`).
    fn body(&self, step: u64) -> String {
        format!(
            "step={step} disp_issue={:.3} disp_wait={:.3} expert={:.3} comb={:.3} \
             other={:.3} per_layer={:.3} total={:.3} layers={} host_layers={} skipped={} bad={}",
            self.issue_ns as f64 / 1e3,
            self.win_ns[0] as f64 / 1e3,
            self.win_ns[1] as f64 / 1e3,
            self.win_ns[2] as f64 / 1e3,
            self.win_ns[3] as f64 / 1e3,
            self.per_layer_ns() / 1e3,
            self.total_ns() as f64 / 1e3,
            self.layers,
            self.host_layers,
            self.skipped,
            self.bad,
        )
    }

    /// The one line per decode step on the console (historical form, unchanged).
    pub fn line(&self, step: u64) -> String {
        format!("ds: EP_DECOMP {}", self.body(step))
    }

    /// The same line for the profiler sink file (`IG_EP_PROF_OUT`):
    /// `ep_decomp step=<n> ...` (see [`EP_DECOMP_SINK_STEP_TAG`]). Byte for
    /// byte the console fields, only the tag differs, so a reader can diff the
    /// file line against the log line directly.
    pub fn sink_line(&self, step: u64) -> String {
        format!("{EP_DECOMP_SINK_STEP_TAG} {}", self.body(step))
    }
}

/// Run-level accumulator (pure host; the values are already-taken step sums).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EpDecompAcc {
    pub steps: u64,
    pub sums_ns: [u64; EP_DECOMP_WINDOWS],
    pub issue_ns: u64,
    pub layers: u64,
    pub host_layers: u64,
    pub skipped: u64,
    pub bad: u64,
}

impl EpDecompAcc {
    /// Fold one step in.
    pub fn add(&mut self, s: &EpDecompStep) {
        self.steps += 1;
        for (dst, v) in self.sums_ns.iter_mut().zip(s.win_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        self.issue_ns = self.issue_ns.saturating_add(s.issue_ns);
        self.layers = self.layers.saturating_add(s.layers as u64);
        self.host_layers = self.host_layers.saturating_add(s.host_layers as u64);
        self.skipped = self.skipped.saturating_add(s.skipped as u64);
        self.bad = self.bad.saturating_add(s.bad as u64);
    }

    /// Whether the recorded steps ran the host hook (eager), were replayed by a
    /// captured graph (no host hook), or both.
    pub fn regime(&self) -> &'static str {
        if self.steps == 0 || self.layers == 0 {
            "none"
        } else if self.host_layers == 0 {
            "graph"
        } else if self.host_layers == self.layers {
            "eager"
        } else {
            "mixed"
        }
    }

    /// Per-step mean of the four windows in microseconds.
    pub fn mean_per_step_us(&self) -> [f64; EP_DECOMP_WINDOWS] {
        let d = self.steps.max(1) as f64;
        let mut out = [0.0f64; EP_DECOMP_WINDOWS];
        for (o, v) in out.iter_mut().zip(self.sums_ns.iter()) {
            *o = *v as f64 / 1e3 / d;
        }
        out
    }

    /// Mean `ep_wait` per layer in microseconds.
    pub fn mean_per_layer_us(&self) -> f64 {
        if self.layers == 0 {
            0.0
        } else {
            self.sums_ns.iter().sum::<u64>() as f64 / 1e3 / self.layers as f64
        }
    }

    /// Share of each window in the summed `ep_wait` (percent; 0 when empty).
    pub fn shares_pct(&self) -> [f64; EP_DECOMP_WINDOWS] {
        let total: u64 = self.sums_ns.iter().sum();
        let mut out = [0.0f64; EP_DECOMP_WINDOWS];
        if total == 0 {
            return out;
        }
        for (o, v) in out.iter_mut().zip(self.sums_ns.iter()) {
            *o = 100.0 * *v as f64 / total as f64;
        }
        out
    }

    /// The run-summary field body shared by the console line and the sink line.
    /// `disp_issue_us_per_step` is the host clock of the issue path divided by
    /// the step count, so a graph arm (no host hook) reads 0 together with
    /// `regime=graph` and `host_layers_per_step=0`.
    fn summary_body(&self) -> String {
        let m = self.mean_per_step_us();
        let sh = self.shares_pct();
        let d = self.steps.max(1) as f64;
        format!(
            "steps={} regime={} per_step_us disp_wait={:.3} expert={:.3} \
             comb={:.3} other={:.3} total={:.3} per_layer_us={:.3} share_pct disp_wait={:.1} \
             expert={:.1} comb={:.1} other={:.1} disp_issue_us_per_step={:.3} \
             layers_per_step={:.2} host_layers_per_step={:.2} skipped={} bad={}",
            self.steps,
            self.regime(),
            m[0],
            m[1],
            m[2],
            m[3],
            m.iter().sum::<f64>(),
            self.mean_per_layer_us(),
            sh[0],
            sh[1],
            sh[2],
            sh[3],
            self.issue_ns as f64 / 1e3 / d,
            self.layers as f64 / d,
            self.host_layers as f64 / d,
            self.skipped,
            self.bad,
        )
    }

    /// The one run-summary line on the console (historical form, unchanged).
    pub fn summary_line(&self) -> String {
        format!("ds: EP_DECOMP_SUMMARY {}", self.summary_body())
    }

    /// The same summary for the profiler sink file (`IG_EP_PROF_OUT`):
    /// `ep_decomp_summary steps=<n> ...` (see [`EP_DECOMP_SINK_SUMMARY_TAG`]).
    pub fn summary_sink_line(&self) -> String {
        format!("{EP_DECOMP_SINK_SUMMARY_TAG} {}", self.summary_body())
    }
}

/// The armed instrument: the per-layer event ring plus the step/run
/// accumulators. `None` (the default) means the switch is off.
pub struct EpDecomp {
    n_layer: usize,
    /// `n_layer * EP_DECOMP_SLOTS` timing events, created once and reused.
    ev: Vec<ig_kernels::XTimeEvent>,
    /// Per layer: the five slots have been recorded at least once. Never
    /// cleared, because a captured graph replays the event records without
    /// running the host marks.
    sticky: Vec<bool>,
    /// Accumulating current step.
    cur: EpDecompStep,
    acc: EpDecompAcc,
}

impl EpDecomp {
    /// Arm the instrument, or return `Ok(None)` when the switch is off.
    ///
    /// `recordable` must be true only when the split device hook that carries
    /// the five recording points is the live path (DeepEP C ABI + device
    /// resident + dispatch split). `decode_rows` is the per-rank decode width of
    /// this lane (R=1 only). `prof_on` is `IG_PROF`.
    pub fn arm(
        n_layer: usize,
        recordable: bool,
        decode_rows: usize,
        prof_on: bool,
    ) -> Res<Option<EpDecomp>> {
        if ep_decomp_parse(ep_decomp_raw().as_deref())?.is_none() {
            return Ok(None);
        }
        if n_layer == 0 {
            return Err("EP_DECOMP_REFUSED: IG_EP_DECOMP=1 needs a model layer count > 0".into());
        }
        if !prof_on {
            return Err(
                "EP_DECOMP_REFUSED: IG_EP_DECOMP=1 requires IG_PROF=1 (the same-profiler A/B \
                 contract: the decomposition must be read next to seg_ep_wait of the same run)"
                    .into(),
            );
        }
        if decode_rows > 1 {
            return Err(format!(
                "EP_DECOMP_REFUSED: IG_EP_DECOMP=1 supports one decode row per rank (R=1) but \
                 this lane is running rows={decode_rows} (the per-step take is wired into the \
                 R=1 decode loop only)"
            )
            .into());
        }
        if !recordable {
            return Err(
                "EP_DECOMP_REFUSED: IG_EP_DECOMP=1 requires the split device hook \
                 (IG_EP_DEEPE_CABI=1 + IG_EP_DEVICE_RESIDENT=1 + IG_EP_DISPATCH_SPLIT=1): the five \
                 event records live in ep_layer_deepep_dev_pre_tgt / ep_layer_deepep_dev_post_tgt, \
                 so any other lane would print zeros. No silent fallback."
                    .into(),
            );
        }
        let mut ev = Vec::with_capacity(n_layer * EP_DECOMP_SLOTS);
        for _ in 0..n_layer * EP_DECOMP_SLOTS {
            ev.push(ig_kernels::XTimeEvent::new()?);
        }
        eprintln!(
            "ds: EP_DECOMP_ARMED layers={n_layer} events={} windows={} switch={EP_DECOMP_SWITCH}=1 \
             ids=identical_to_uninstrumented (event records only: no numeric change, no \
             launch-order change, no kernel added) read=one_per_decode_step syncs_added=0 \
             disp_issue=host_clock (0 on a graph-replay step: the host hook does not run) \
             crosscheck=sum_of_the_four_windows_must_match_seg_ep_wait_of_the_same_step \
             (a persistent layers=0 or a >2% gap is an instrument defect, not a result: the \
             engine's ep_wait and these four windows cover the same stream span)",
            n_layer * EP_DECOMP_SLOTS,
            EP_DECOMP_WINDOW_NAMES.join(","),
        );
        Ok(Some(EpDecomp {
            n_layer,
            ev,
            sticky: vec![false; n_layer],
            cur: EpDecompStep::default(),
            acc: EpDecompAcc::default(),
        }))
    }

    /// Record one slot of one layer. Decode rows only (`n_tok == 1`): a prefill
    /// row records nothing, so the decode caliber is not diluted.
    pub fn mark(&mut self, il: usize, slot: usize, n_tok: usize) -> Res<()> {
        if n_tok != 1 || il >= self.n_layer || slot >= EP_DECOMP_SLOTS {
            return Ok(());
        }
        let idx = il * EP_DECOMP_SLOTS + slot;
        self.ev[idx]
            .record()
            .map_err(|e| format!("EP_DECOMP record layer {il} slot {slot}: {e}"))?;
        if slot == EP_DECOMP_TAIL {
            self.sticky[il] = true;
        }
        Ok(())
    }

    /// Add this layer's host issue clock to the current step.
    pub fn note_issue(&mut self, il: usize, ns: u64, n_tok: usize) {
        if n_tok != 1 || il >= self.n_layer {
            return;
        }
        self.cur.issue_ns = self.cur.issue_ns.saturating_add(ns);
        self.cur.host_layers += 1;
    }

    /// Read the whole ring once, fold it into the run accumulator and return the
    /// finished step. No synchronization is added: the caller runs this where the
    /// step's logits readback has already drained the stream. A layer whose event
    /// pair is not readable yet is counted in `bad` and left out of the
    /// partition, so a step can never report a partial sum as a total.
    pub fn finish_step(&mut self) -> EpDecompStep {
        let mut st = EpDecompStep {
            issue_ns: self.cur.issue_ns,
            host_layers: self.cur.host_layers,
            ..EpDecompStep::default()
        };
        for il in 0..self.n_layer {
            if self.sticky[il] {
                let base = il * EP_DECOMP_SLOTS;
                let mut win = [0u64; EP_DECOMP_WINDOWS];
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
                    st.layers += 1;
                } else {
                    st.bad += 1;
                }
            } else {
                st.skipped += 1;
            }
        }
        self.cur = EpDecompStep::default();
        self.acc.add(&st);
        st
    }

    /// The run summary line (see [`EpDecompAcc::summary_line`]).
    pub fn summary_line(&self) -> String {
        self.acc.summary_line()
    }

    /// The run summary line for the profiler sink file (see
    /// [`EpDecompAcc::summary_sink_line`]).
    pub fn summary_sink_line(&self) -> String {
        self.acc.summary_sink_line()
    }

    /// The run accumulator (for a caller that wants the numbers, not the line).
    pub fn acc(&self) -> EpDecompAcc {
        self.acc
    }
}

/// Append the decomposition to the profiler's sink file (`IG_EP_PROF_OUT`) and
/// flush it.
///
/// Why the file and not stdout: the long-cell lane replays a captured
/// whole-step graph, and a replay lane's per-step console output does not reach
/// the collected rank log (a measured run collected only
/// the 52 startup lines). The profiler file is the channel that survives, so
/// the per-step lines and the run summary are written there as well while the
/// console copy keeps its historical form. The caller must invoke this AFTER
/// the profiler's own `fs::write` of that path, otherwise that write (which
/// truncates) would drop the block.
///
/// The append never creates a measurement effect: it runs once, after the
/// decode loop, on the host, and writes one line per decode step plus the
/// summary. The file is created when absent (`create` + `append`), so a lane
/// that never wrote a profiler file still gets a named, non-empty sink.
pub fn ep_decomp_sink_append(
    path: &std::path::Path,
    step_lines: &[String],
    summary: &str,
) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)?;
    // Exactly one line per decode step, then the summary -- no header, so the
    // block adds no line a reader has to skip (`grep -c '^ep_decomp'` on the
    // file counts the steps plus the summary and nothing else).
    for l in step_lines {
        f.write_all(l.as_bytes())?;
        f.write_all(b"\n")?;
    }
    f.write_all(summary.as_bytes())?;
    f.write_all(b"\n")?;
    f.flush()?;
    Ok(())
}

/// Cheap end-of-run self-check of the sink (round-5 D4, item 3): print exactly
/// one line naming the file that was written when it exists and is non-empty,
/// `EP_DECOMP_SINK <path>`, and `EP_DECOMP_SINK_FAIL <path> ...` otherwise.
/// Returns whether the check passed, so a caller can fold it into its own
/// verdict without re-reading the file.
pub fn ep_decomp_sink_check(path: &std::path::Path) -> bool {
    let len = std::fs::metadata(path)
        .map(|m| if m.is_file() { m.len() } else { 0 })
        .unwrap_or(0);
    if len > 0 {
        eprintln!("EP_DECOMP_SINK {}", path.display());
        true
    } else {
        eprintln!(
            "EP_DECOMP_SINK_FAIL {} (file missing or empty)",
            path.display()
        );
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(ep_decomp_parse(None).unwrap().is_none());
        assert!(ep_decomp_parse(Some("")).unwrap().is_none());
        assert!(ep_decomp_parse(Some("0")).unwrap().is_none());
        assert!(ep_decomp_parse(Some(" 0 ")).unwrap().is_none());
        assert!(ep_decomp_parse(Some("1")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01"] {
            let e = ep_decomp_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("EP_DECOMP_REFUSED"), "{bad}: {e}");
            assert!(e.contains("IG_EP_DECOMP"), "{bad}: {e}");
        }
    }

    #[test]
    fn step_line_partitions_and_per_layer_divides_by_readable_layers() {
        // 43 layers, 2 of them unreadable: the four children must still sum to
        // `total`, and `per_layer` must divide by the readable count only.
        let st = EpDecompStep {
            win_ns: [120_000, 96_000, 60_000, 4_000],
            issue_ns: 2_490_000,
            layers: 41,
            host_layers: 43,
            skipped: 0,
            bad: 2,
        };
        assert_eq!(st.total_ns(), 280_000);
        assert!((st.per_layer_ns() - 280_000.0 / 41.0).abs() < 1e-9);
        let line = st.line(7);
        assert!(line.starts_with("ds: EP_DECOMP step=7 disp_issue=2490.000 disp_wait=120.000 "));
        assert!(line.contains(" expert=96.000 comb=60.000 other=4.000 "));
        assert!(line.contains(" per_layer=6.829 total=280.000 layers=41 host_layers=43 "));
        assert!(line.ends_with(" skipped=0 bad=2"), "{line}");
    }

    #[test]
    fn empty_step_reports_zero_not_a_division_error() {
        let st = EpDecompStep::default();
        assert_eq!(st.total_ns(), 0);
        assert_eq!(st.per_layer_ns(), 0.0);
        assert!(st.line(0).contains("per_layer=0.000 total=0.000 layers=0"));
    }

    #[test]
    fn acc_means_shares_and_regime() {
        let mut acc = EpDecompAcc::default();
        assert_eq!(acc.regime(), "none");
        assert_eq!(acc.mean_per_layer_us(), 0.0);
        assert_eq!(acc.shares_pct(), [0.0; EP_DECOMP_WINDOWS]);

        // Two eager steps of 43 layers each: 100/50/30/20 us per step.
        for _ in 0..2 {
            acc.add(&EpDecompStep {
                win_ns: [100_000, 50_000, 30_000, 20_000],
                issue_ns: 1_000_000,
                layers: 43,
                host_layers: 43,
                skipped: 0,
                bad: 0,
            });
        }
        assert_eq!(acc.steps, 2);
        assert_eq!(acc.regime(), "eager");
        assert_eq!(acc.mean_per_step_us(), [100.0, 50.0, 30.0, 20.0]);
        // 200 us/step over 43 layers.
        assert!((acc.mean_per_layer_us() - 200.0 / 43.0).abs() < 1e-9);
        let sh = acc.shares_pct();
        assert!((sh[0] - 50.0).abs() < 1e-9);
        assert!((sh[1] - 25.0).abs() < 1e-9);
        assert!((sh[2] - 15.0).abs() < 1e-9);
        assert!((sh[3] - 10.0).abs() < 1e-9);
        let line = acc.summary_line();
        assert!(line.starts_with("ds: EP_DECOMP_SUMMARY steps=2 regime=eager "));
        assert!(line.contains("per_step_us disp_wait=100.000 expert=50.000 comb=30.000 other=20.000 total=200.000"));
        assert!(line.contains("disp_issue_us_per_step=1000.000"));
        assert!(line.contains("layers_per_step=43.00 host_layers_per_step=43.00"));

        // A replayed step adds device windows but no host issue clock: the regime
        // is the tell, and disp_issue must fall rather than read as a real value.
        acc.add(&EpDecompStep {
            win_ns: [100_000, 50_000, 30_000, 20_000],
            issue_ns: 0,
            layers: 43,
            host_layers: 0,
            skipped: 0,
            bad: 0,
        });
        assert_eq!(acc.regime(), "mixed");
        assert!((acc.summary_line().contains("regime=mixed")));
        assert!(acc.summary_line().contains("host_layers_per_step=28.67"));
        assert!((acc.mean_per_step_us()[0] - 100.0).abs() < 1e-9);
    }

    #[test]
    fn sink_lines_keep_the_console_fields_and_only_change_the_tag() {
        let st = EpDecompStep {
            win_ns: [120_000, 96_000, 60_000, 4_000],
            issue_ns: 2_490_000,
            layers: 41,
            host_layers: 43,
            skipped: 0,
            bad: 2,
        };
        let console = st.line(7);
        let sink = st.sink_line(7);
        assert!(sink.starts_with("ep_decomp step=7 disp_issue=2490.000 disp_wait=120.000 "));
        assert_eq!(sink, console.replacen("ds: EP_DECOMP ", "ep_decomp ", 1));
        assert!(!sink.contains("ds: "), "{sink}");
        assert!(!sink.contains("EP_DECOMP"), "{sink}");

        let mut acc = EpDecompAcc::default();
        acc.add(&st);
        let sc = acc.summary_line();
        let ss = acc.summary_sink_line();
        // The fixture's two unreadable layers make host_layers != layers.
        assert!(ss.starts_with("ep_decomp_summary steps=1 regime=mixed "));
        assert_eq!(
            ss,
            sc.replacen("ds: EP_DECOMP_SUMMARY ", "ep_decomp_summary ", 1)
        );
        assert!(!ss.contains("EP_DECOMP"), "{ss}");
    }

    #[test]
    fn sink_append_is_one_line_per_step_plus_the_summary_and_the_check_sees_it() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "ig_ep_decomp_sink_{}_{}.txt",
            std::process::id(),
            line!()
        ));
        let _ = std::fs::remove_file(&path);
        // The check must fail loud (and name the file) before anything is written.
        assert!(!ep_decomp_sink_check(&path));

        let step = EpDecompStep {
            win_ns: [100_000, 50_000, 30_000, 20_000],
            issue_ns: 1_000_000,
            layers: 43,
            host_layers: 43,
            skipped: 0,
            bad: 0,
        };
        let lines: Vec<String> = (0..3).map(|i| step.sink_line(i)).collect();
        let mut acc = EpDecompAcc::default();
        for _ in 0..3 {
            acc.add(&step);
        }
        ep_decomp_sink_append(&path, &lines, &acc.summary_sink_line()).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text.lines()
                .filter(|l| l.starts_with("ep_decomp step="))
                .count(),
            lines.len(),
            "{text}"
        );
        assert_eq!(
            text.lines()
                .filter(|l| l.starts_with("ep_decomp_summary "))
                .count(),
            1,
            "{text}"
        );
        // The appended block must not break the profiler's anchored `key=value`
        // readers: no line of the block may start like one of their keys.
        assert!(!text
            .lines()
            .any(|l| l.starts_with("seg_") || l.starts_with("tail_")));
        assert!(ep_decomp_sink_check(&path));
        let _ = std::fs::remove_file(&path);
    }
}
