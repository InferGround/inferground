//! Stage-2 round-6 C-2 (measurement only, default off, `IG_COMBINE_HOST_SPLIT=1`):
//! split the short cell's per-layer combine hand-off into host-side and
//! on-stream spans.
//!
//! Why this exists. The short cell (`o_r8_short_g1dg_rc_nm`) reports
//! `seg_ep_comb_wait` = 6.08 ms/step = 141 us over its 43 MoE layers, while the
//! vendored `intranode::combine` KERNEL is only 34.8 us/layer (in-kernel
//! `%globaltimer` trace, a measured run). The ~106 us/layer that is
//! NOT the kernel has never been attributed: it can sit in host-side
//! preparation, in the event record/wait pairs that order the caller stream
//! against the DeepEP side stream, in the launch submission, in a second launch
//! (`deep_ep_combine` launches `cached_notify_combine` before the kernel when
//! `do_notify=1`, deep_ep_cabi.cpp:1555), or in the device-side gap between the
//! expert chain's end and the combine kernel's start. This module measures which.
//!
//! What it measures, per layer, at the call site that performs the combine. There
//! are two of them and the instrument is recorded in both, armed in either:
//! `ep_layer_deepep_dev_post_tgt` (the split post half used by the single-sequence
//! split lane) and `ep_layer_deepep_dev_tgt` (the MONOLITHIC hook the
//! continuous-batch driver actually runs, which is the short cell's hook).
//!
//!   host spans (host monotonic clock; only where the host actually runs):
//!     prep      expert-chain end            -> first pre-launch event operation
//!     pre_evt   ev_rowout.record + ev_rowout.wait_on(side)
//!     submit    the `deep_ep_combine` C ABI call itself
//!     post_evt  ev_combine.record_on(side) + ev_combine.wait
//!
//!   device spans (one `%globaltimer` stamp per point, the IG_PROF mechanism):
//!     EXPERT_END  caller stream, at the expert chain's last op
//!     SIDE_PRE    combine (side) stream, immediately before the C ABI call
//!     SIDE_POST   combine (side) stream, immediately after the C ABI call
//!     DONE        caller stream, after the combine completion event was waited
//!
//!   gap   = SIDE_PRE  - EXPERT_END   the device-side hand-off: how long after
//!                                    the expert chain ended the combine stream
//!                                    reached the launch point (event record +
//!                                    cross-stream wait + stream scheduling)
//!     side  = SIDE_POST - SIDE_PRE   the span of the work the call launched
//!                                    (`cached_notify_combine` + launch gap +
//!                                    `intranode::combine`)
//!     back  = DONE      - SIDE_POST  the join back to the caller stream
//!     total = DONE      - EXPERT_END (gap + side + back, additive)
//!
//!   `side - kernel` is the part of the hand-off the in-kernel trace cannot see;
//!   when `IG_INTRANODE_COMBINE_TRACE=1` is armed in the same run the trace dump
//!   carries the kernel total, so the notify kernel + launch gap can be read as
//!   `side_us_median - kernel_total_us`.
//!
//!   counts, per layer: launches (2 for the shipped combine call:
//!   `cached_notify_combine` then `intranode::combine`; 1 when
//!   `IG_BATCH_COMBINE_PRENOTIFY=1` consumed the notify earlier), event records
//!   (2: ev_rowout on the caller stream, ev_combine on the side stream), stream
//!   waits (2: the side stream waiting for ev_rowout, the caller stream waiting
//!   for ev_combine), and whether the combine runs on the same stream as the
//!   expert chain.
//!
//!   `notify_us` additionally reports the pre-issued notify's own device span on
//!   the layers where it is a separate launch (`IG_BATCH_COMBINE_PRENOTIFY=1`);
//!   without that switch the notify still rides inside `side`, and the line says
//!   `notify_us_median=na`.
//!
//! Why device stamps and not CUDA events. The shipped short lane replays a
//! whole-step captured graph (a measured run: graph_ns/step_ns =
//! 92%), and `cudaEventElapsedTime` on an event recorded inside the capture is
//! not a usable reading. A 1-thread `%globaltimer` stamp kernel is a
//! stream-ordered node that the graph re-stamps on every replay, which is
//! exactly why the IG_PROF pool survives capture. The cost of the stamps is
//! disclosed, not hidden: this probe adds SLOTS nodes per layer while armed.
//!
//! What a graph-replay step reports. Under whole-step graph replay the host
//! never runs the hook, so `host_layers=0` and the four host medians are 0: the
//! host spans of the shipped lane are the CAPTURE step's one-off cost, not a
//! per-step cost. The device spans are real on every replay step. That is
//! reported (`regime=graph`) instead of being papered over, and it is the
//! difference between "hoist host work" and "the device really is idle here".
//!
//! Non-perturbation contract:
//!   * default off: unset / "" / "0" arms nothing; every call site pays one
//!     `Option` test, no env read, no device call, no allocation, no stamp;
//!   * measurement only: no kernel is touched (no .cu/.cuh change, PTX
//!     unchanged), no numeric change, no launch-order change beyond the probe's
//!     own stamp nodes while armed;
//!   * one device read per decode step, at the step boundary where the logits
//!     readback has already drained the stream (the IG_PROF `take` point), so no
//!     extra synchronization point is introduced;
//!   * a layer whose four stamps are not all non-zero is dropped from the
//!     medians and counted (`skipped` = never stamped, e.g. the capture step;
//!     `bad` = a partial set), so a partial layer set can never be printed as a
//!     total;
//!   * the instrument checks itself: [`closure_line`] compares the run's
//!     `total_us_median` against the token pool's `ep_comb_wait` window of the
//!     same run and prints `result=OK|MISS` with both numbers, so a probe that
//!     does not cover the window it claims is visible in the log, not in a
//!     post-processing step.

use std::sync::OnceLock;

/// The switch. Unset / "" / "0" keeps the lane byte for byte.
pub const COMBINE_SPLIT_SWITCH: &str = "IG_COMBINE_HOST_SPLIT";

/// Device stamp slots per layer.
pub const COMBINE_SPLIT_SLOTS: usize = 6;
/// Caller stream: the expert chain's last op (the combine's input is ready).
pub const COMBINE_SPLIT_EXPERT_END: usize = 0;
/// Combine stream: immediately before the C ABI call (launch point reached).
pub const COMBINE_SPLIT_SIDE_PRE: usize = 1;
/// Combine stream: immediately after the C ABI call (both kernels done).
pub const COMBINE_SPLIT_SIDE_POST: usize = 2;
/// Caller stream: after the combine completion event was waited for.
pub const COMBINE_SPLIT_DONE: usize = 3;
/// Combine stream, immediately before the pre-issued notify (arms only when the
/// layer pre-issues it, i.e. `IG_BATCH_COMBINE_PRENOTIFY=1`): splits the notify
/// kernel's own device time out of `side` for the layers where the notify is a
/// separate launch.
pub const COMBINE_SPLIT_NOTIFY_PRE: usize = 4;
/// Combine stream, immediately after the pre-issued notify.
pub const COMBINE_SPLIT_NOTIFY_POST: usize = 5;

/// Host spans, in the order they are accumulated.
pub const COMBINE_SPLIT_HOST_SPANS: usize = 4;
/// Device spans derived per layer, in the order they are accumulated.
pub const COMBINE_SPLIT_DEV_SPANS: usize = 4;
/// Names of the host spans (also the median field order on the line).
pub const COMBINE_SPLIT_HOST_NAMES: [&str; COMBINE_SPLIT_HOST_SPANS] =
    ["prep", "pre_evt", "submit", "post_evt"];
/// Names of the device spans. `total` is the sum of the other three.
pub const COMBINE_SPLIT_DEV_NAMES: [&str; COMBINE_SPLIT_DEV_SPANS] = ["gap", "side", "back", "total"];

/// Stable tag of the per-step line in the profiler sink file: the file line is
/// `combine_host_split step=<n> ...`. Lower case so one anchored grep separates
/// the instrument's rows from a profiler key.
pub const COMBINE_SPLIT_SINK_STEP_TAG: &str = "combine_host_split";
/// Stable tag of the run summary in the profiler sink file.
pub const COMBINE_SPLIT_SINK_SUMMARY_TAG: &str = "combine_host_split_summary";
/// The line every reader greps: both the per-step line and the run summary start
/// with it, and `steps=1` identifies a per-step line.
pub const COMBINE_SPLIT_LINE_TAG: &str = "COMBINE_HOST_SPLIT";

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pure value contract of `IG_COMBINE_HOST_SPLIT` (unit-testable without a
/// device).
///
/// `Ok(None)` = off (unset / "" / "0"), `Ok(Some(()))` = armed, `Err` = a value
/// outside the contract. No clamping and no silent fallback: a typo must not
/// read as "off".
pub fn combine_split_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "COMBINE_HOST_SPLIT_REFUSED: IG_COMBINE_HOST_SPLIT={other} is not in {{0,1}} \
             (diagnostic only: the value arms the per-layer host/device split of the short-lane \
             combine hand-off; no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// Cached `IG_COMBINE_HOST_SPLIT` read. Latched once at process start by
/// [`CombineSplit::arm`], so no call site reads the environment.
fn combine_split_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(COMBINE_SPLIT_SWITCH).ok())
        .clone()
}

/// The per-layer counts of the hand-off on this path. They are constants of the
/// call site, recorded so the printed line proves what was priced instead of
/// assuming it: see `ep_layer_deepep_dev_post_tgt` (two launches unless the
/// prefill-overlap prepare consumed the notify), `ev_rowout` (record +
/// cross-stream wait) and `ev_combine` (record + wait).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CombineSplitCounts {
    pub launches: u32,
    pub evt_recs: u32,
    pub stream_waits: u32,
    /// Whether the combine ran on the same stream as the expert chain.
    pub same_stream: bool,
}

/// One layer's raw sample: what the hook recorded on the host and on the device.
/// A device span set is valid only when all four stamps are non-zero (an
/// unstamped slot would otherwise read as a negative span against an earlier
/// replay).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CombineSplitSample {
    /// `COMBINE_SPLIT_HOST_SPANS` host spans in ns; all zero when the host hook
    /// did not run for this layer (graph replay).
    pub host_ns: [u64; COMBINE_SPLIT_HOST_SPANS],
    /// True when the four host spans were recorded for this layer.
    pub host_recorded: bool,
    /// `COMBINE_SPLIT_DEV_SPANS` spans in ns (gap, side, back, total).
    pub dev_ns: [u64; COMBINE_SPLIT_DEV_SPANS],
    /// True when the four device stamps were all present.
    pub dev_valid: bool,
    /// The pre-issued notify's own device span (ns), when this layer had one.
    pub notify_ns: Option<u64>,
    /// What this layer's call site issued (see [`CombineSplitCounts`]).
    pub counts: CombineSplitCounts,
}

/// One decode step's split. Host and device values are per layer; the medians on
/// the line are over this step's layers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CombineSplitStep {
    pub step: u64,
    /// Layers whose four device stamps were all present (the divisor of the
    /// device medians).
    pub layers: u32,
    /// Layers whose host hook ran (the divisor of the host medians).
    pub host_layers: u32,
    /// Layers with no stamp at all (a layer that never recorded).
    pub skipped: u32,
    /// Layers with a partial stamp set.
    pub bad: u32,
    pub launches: u64,
    pub evt_recs: u64,
    pub stream_waits: u64,
    /// Layers whose call site reported the combine on the expert chain's stream.
    pub same_stream_layers: u64,
    /// True only when every readable layer ran the combine on the caller stream.
    pub same_stream: bool,
    /// Host spans summed over `host_layers` (ns).
    pub host_sum_ns: [u64; COMBINE_SPLIT_HOST_SPANS],
    /// Per-layer device spans of this step (us), in `COMBINE_SPLIT_DEV_NAMES`
    /// order; empty when no layer was readable.
    pub dev_us: Vec<[f64; COMBINE_SPLIT_DEV_SPANS]>,
    /// Per-layer host spans of this step (us); empty on a graph-replay step.
    pub host_us: Vec<[f64; COMBINE_SPLIT_HOST_SPANS]>,
    /// Per-layer pre-issued-notify spans of this step (us); empty when no layer
    /// pre-issued (which is the shipped lane).
    pub notify_us: Vec<f64>,
}

impl CombineSplitStep {
    /// Median of one device span over this step's layers (us; 0 when empty).
    pub fn dev_median_us(&self, k: usize) -> f64 {
        median_us(self.dev_us.iter().map(|v| v[k]))
    }

    /// Median of one host span over this step's host-recorded layers.
    pub fn host_median_us(&self, k: usize) -> f64 {
        median_us(self.host_us.iter().map(|v| v[k]))
    }

    /// Median pre-issued-notify span over this step's layers that had one
    /// (`None` when none did, so the line can print `na` instead of a fake 0).
    pub fn notify_median_us(&self) -> Option<f64> {
        (!self.notify_us.is_empty()).then(|| median_us(self.notify_us.iter().copied()))
    }

    /// Whether the recorded layers ran the host hook (eager), were replayed by a
    /// captured graph (no host hook), or both.
    pub fn regime(&self) -> &'static str {
        if self.layers == 0 || self.host_layers == 0 {
            if self.layers == 0 {
                "none"
            } else {
                "graph"
            }
        } else if self.host_layers == self.layers {
            "eager"
        } else {
            "mixed"
        }
    }

    /// The one line per decode step, and (with `steps` set to the run count and
    /// the run's medians) the run summary. The field order up to
    /// `total_us_median` is the work order's, so one parser reads both lines;
    /// the trailing fields are the accounting that makes the line checkable.
    fn body(
        &self,
        rank: u32,
        steps: u64,
        layers: u64,
        host_layers: u64,
        dev_med: &[f64; COMBINE_SPLIT_DEV_SPANS],
        host_med: &[f64; COMBINE_SPLIT_HOST_SPANS],
        notify_med: Option<f64>,
        step: &str,
    ) -> String {
        let per_layer = |sum: u64| {
            if layers == 0 {
                0.0
            } else {
                sum as f64 / layers as f64
            }
        };
        format!(
            "{COMBINE_SPLIT_LINE_TAG} rank={rank} steps={steps} layers={layers} \
             launches_per_layer={:.2} evt_recs_per_layer={:.2} stream_waits_per_layer={:.2} \
             prep_us_median={:.3} pre_evt_us_median={:.3} submit_us_median={:.3} \
             post_evt_us_median={:.3} gap_us_median={:.3} total_us_median={:.3} \
             side_us_median={:.3} back_us_median={:.3} notify_us_median={} \
             host_layers={host_layers} same_stream={} regime={} step={step}",
            per_layer(self.launches),
            per_layer(self.evt_recs),
            per_layer(self.stream_waits),
            host_med[0],
            host_med[1],
            host_med[2],
            host_med[3],
            dev_med[0],
            dev_med[3],
            dev_med[1],
            dev_med[2],
            match notify_med {
                Some(v) => format!("{v:.3}"),
                None => "na".to_string(),
            },
            u8::from(self.same_stream),
            self.regime(),
        )
    }

    /// The one line per decode step on the console.
    pub fn line(&self, rank: u32) -> String {
        let mut dev = [0.0f64; COMBINE_SPLIT_DEV_SPANS];
        for (k, o) in dev.iter_mut().enumerate() {
            *o = self.dev_median_us(k);
        }
        let mut host = [0.0f64; COMBINE_SPLIT_HOST_SPANS];
        for (k, o) in host.iter_mut().enumerate() {
            *o = self.host_median_us(k);
        }
        let step = self.step.to_string();
        format!(
            "ds: {}",
            self.body(
                rank,
                1,
                self.layers as u64,
                self.host_layers as u64,
                &dev,
                &host,
                self.notify_median_us(),
                &step
            )
        )
    }

    /// The same line for the profiler sink file (`IG_EP_PROF_OUT`), one tag
    /// lower than the console copy.
    pub fn sink_line(&self, rank: u32) -> String {
        let line = self.line(rank);
        let body = line
            .strip_prefix("ds: ")
            .unwrap_or(line.as_str())
            .to_string();
        body.replacen(
            COMBINE_SPLIT_LINE_TAG,
            COMBINE_SPLIT_SINK_STEP_TAG,
            1,
        )
    }
}

/// Run-level accumulator (pure host: the per-layer values are already taken).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CombineSplitAcc {
    pub rank: u32,
    pub steps: u64,
    pub layers: u64,
    pub host_layers: u64,
    pub skipped: u64,
    pub bad: u64,
    pub launches: u64,
    pub evt_recs: u64,
    pub stream_waits: u64,
    pub same_stream_layers: u64,
    /// Every per-layer value of the run, so the summary medians are medians over
    /// layers and not an average of per-step medians.
    pub dev_us: Vec<[f64; COMBINE_SPLIT_DEV_SPANS]>,
    pub host_us: Vec<[f64; COMBINE_SPLIT_HOST_SPANS]>,
    /// Per-layer pre-issued-notify spans of the run (us); empty unless a layer
    /// pre-issued the notify.
    pub notify_us: Vec<f64>,
}

impl CombineSplitAcc {
    /// Fold one step in. Per-layer values are appended, never averaged.
    pub fn add(&mut self, s: &CombineSplitStep) {
        self.steps += 1;
        self.layers = self.layers.saturating_add(s.layers as u64);
        self.host_layers = self.host_layers.saturating_add(s.host_layers as u64);
        self.skipped = self.skipped.saturating_add(s.skipped as u64);
        self.bad = self.bad.saturating_add(s.bad as u64);
        self.launches = self.launches.saturating_add(s.launches);
        self.evt_recs = self.evt_recs.saturating_add(s.evt_recs);
        self.stream_waits = self.stream_waits.saturating_add(s.stream_waits);
        self.same_stream_layers = self
            .same_stream_layers
            .saturating_add(s.same_stream_layers);
        self.dev_us.extend_from_slice(&s.dev_us);
        self.host_us.extend_from_slice(&s.host_us);
        self.notify_us.extend_from_slice(&s.notify_us);
    }

    /// Median of one device span over every layer of the run (us; 0 when empty).
    pub fn median_dev_us(&self, k: usize) -> f64 {
        median_us(self.dev_us.iter().map(|v| v[k]))
    }

    /// Median pre-issued-notify span over the run (`None` when none was
    /// measured).
    pub fn median_notify_us(&self) -> Option<f64> {
        (!self.notify_us.is_empty()).then(|| median_us(self.notify_us.iter().copied()))
    }

    /// The run summary line (console form).
    pub fn summary_line(&self) -> String {
        let mut dev = [0.0f64; COMBINE_SPLIT_DEV_SPANS];
        for (k, o) in dev.iter_mut().enumerate() {
            *o = median_us(self.dev_us.iter().map(|v| v[k]));
        }
        let mut host = [0.0f64; COMBINE_SPLIT_HOST_SPANS];
        for (k, o) in host.iter_mut().enumerate() {
            *o = median_us(self.host_us.iter().map(|v| v[k]));
        }
        let probe = CombineSplitStep {
            step: u64::MAX,
            layers: self.layers.min(u32::MAX as u64) as u32,
            host_layers: self.host_layers.min(u32::MAX as u64) as u32,
            launches: self.launches,
            evt_recs: self.evt_recs,
            stream_waits: self.stream_waits,
            same_stream_layers: self.same_stream_layers,
            same_stream: self.layers > 0 && self.same_stream_layers == self.layers,
            ..CombineSplitStep::default()
        };
        // The summary has no single step; `step=-` names that instead of
        // printing a fabricated index.
        let body = probe.body(
            self.rank,
            self.steps,
            self.layers,
            self.host_layers,
            &dev,
            &host,
            self.median_notify_us(),
            "-",
        );
        format!("ds: {body}")
    }

    /// The same summary for the profiler sink file.
    pub fn summary_sink_line(&self) -> String {
        let line = self.summary_line();
        let body = line
            .strip_prefix("ds: ")
            .unwrap_or(line.as_str())
            .to_string();
        body.replacen(
            COMBINE_SPLIT_LINE_TAG,
            COMBINE_SPLIT_SINK_SUMMARY_TAG,
            1,
        )
    }
}

/// Median of an iterator of microsecond values (0 when empty; an even count
/// averages the two middle values). Pure, so the printed medians are testable.
pub fn median_us<I: Iterator<Item = f64>>(values: I) -> f64 {
    let mut v: Vec<f64> = values.filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Build one step's split from per-layer samples. Pure: no device, no clock. The
/// device spans are validated here so an unstamped (never recorded) layer is
/// `skipped`, not a negative span.
pub fn combine_split_step(step: u64, samples: &[CombineSplitSample]) -> CombineSplitStep {
    let mut st = CombineSplitStep {
        step,
        ..CombineSplitStep::default()
    };
    for s in samples {
        if s.dev_valid {
            let dev = s.dev_ns.map(|v| v as f64 / 1e3);
            st.dev_us.push(dev);
            st.layers += 1;
            st.launches = st.launches.saturating_add(s.counts.launches as u64);
            st.evt_recs = st.evt_recs.saturating_add(s.counts.evt_recs as u64);
            st.stream_waits = st
                .stream_waits
                .saturating_add(s.counts.stream_waits as u64);
            if s.counts.same_stream {
                st.same_stream_layers += 1;
            }
        } else if s.host_recorded || s.dev_ns != [0; COMBINE_SPLIT_DEV_SPANS] {
            // A partial stamp set is a real recording defect: name it, never
            // fold it into a total.
            st.bad += 1;
        } else {
            st.skipped += 1;
        }
        if let Some(ns) = s.notify_ns {
            st.notify_us.push(ns as f64 / 1e3);
        }
        if s.host_recorded {
            st.host_layers += 1;
            for k in 0..COMBINE_SPLIT_HOST_SPANS {
                st.host_sum_ns[k] = st.host_sum_ns[k].saturating_add(s.host_ns[k]);
            }
            st.host_us.push(s.host_ns.map(|v| v as f64 / 1e3));
        }
    }
    st.same_stream = st.layers > 0 && st.same_stream_layers == st.layers as u64;
    st
}

/// The armed instrument: the per-layer stamp pool plus the step/run
/// accumulators. `None` (the default) means the switch is off.
pub struct CombineSplit {
    n_layer: usize,
    /// `n_layer * COMBINE_SPLIT_SLOTS` `%globaltimer` slots, written by a
    /// 1-thread stamp kernel per point (a graph node under capture, re-stamped
    /// on every replay).
    stamp: ig_kernels::DeviceBuf,
    /// Per layer: the four host spans of the layer the host is currently
    /// running (0 when the host hook does not run).
    host_cur: Vec<[u64; COMBINE_SPLIT_HOST_SPANS]>,
    /// Per layer: what the call site issued on the layer the host is currently
    /// running. Sticky, because a graph replay re-runs the launches but not the
    /// host hook that counted them.
    counts_cur: Vec<CombineSplitCounts>,
    /// Per layer: the host hook ran at least once for this layer. Sticky,
    /// because a captured graph replays the stamps without running the host.
    host_sticky: Vec<bool>,
    /// Accumulating current step.
    cur: Vec<CombineSplitSample>,
    acc: CombineSplitAcc,
}

impl CombineSplit {
    /// Arm the instrument, or return `Ok(None)` when the switch is off.
    ///
    /// `recordable` must be true only when the split device hook that carries
    /// the four recording points is the live path (DeepEP C ABI + device
    /// resident + dispatch split). `rank` only labels the lines. `prof_on` is
    /// `IG_PROF`: the per-step read must sit at the profiler take's own drain
    /// point, so no synchronization point is added to the lane.
    pub fn arm(n_layer: usize, recordable: bool, rank: u32, prof_on: bool) -> Res<Option<Self>> {
        let raw = combine_split_raw();
        if combine_split_parse(raw.as_deref())?.is_none() {
            if raw.is_some() {
                eprintln!(
                    "ds: COMBINE_SPLIT_OFF switch={COMBINE_SPLIT_SWITCH}=0 (explicitly off: no \
                     stamp pool, no stamp node, no per-step read)"
                );
            }
            return Ok(None);
        }
        if n_layer == 0 {
            return Err(format!(
                "COMBINE_HOST_SPLIT_REFUSED: IG_COMBINE_HOST_SPLIT=1 needs a model layer count > 0"
            )
            .into());
        }
        if !prof_on {
            return Err(
                "COMBINE_HOST_SPLIT_REFUSED: IG_COMBINE_HOST_SPLIT=1 requires IG_PROF=1 (the \
                 per-step read must land at the profiler take's own drain point, so the probe \
                 adds no synchronization point, and `total_us_median` is comparable to \
                 `seg_ep_comb_wait` of the same step)"
                    .into(),
            );
        }
        if !recordable {
            return Err(
                "COMBINE_HOST_SPLIT_REFUSED: IG_COMBINE_HOST_SPLIT=1 requires a device hook that \
                 carries the four stamp points (the split post half \
                 ep_layer_deepep_dev_post_tgt or the monolithic ep_layer_deepep_dev_tgt); any \
                 other lane would print zeros. No silent fallback."
                    .into(),
            );
        }
        let slots = n_layer * COMBINE_SPLIT_SLOTS;
        let mut stamp = ig_kernels::DeviceBuf::alloc(slots * 8)
            .map_err(|e| format!("COMBINE_HOST_SPLIT stamp pool alloc: {}", e.0))?;
        // Zero the pool so an unstamped slot is unambiguous.
        stamp
            .write(0, &vec![0u8; slots * 8])
            .map_err(|e| format!("COMBINE_HOST_SPLIT stamp pool clear: {}", e.0))?;
        eprintln!(
            "ds: COMBINE_SPLIT_ARMED rank={rank} layers={n_layer} slots={} stamps=globaltimer \
             switch={COMBINE_SPLIT_SWITCH}=1 read=one_per_decode_step \
             device_spans=gap(expert_end->side_pre),side(side_pre->side_post),\
             back(side_post->done),total(additive) \
             host_spans=prep,pre_evt,submit,post_evt (host clock; 0 on a graph-replay step: the \
             host hook does not run there) counts=launches,evt_recs,stream_waits,same_stream \
             crosscheck=total_us_median should match seg_ep_comb_wait of the same step; \
             side_us_median - the IG_INTRANODE_COMBINE_TRACE kernel total = the second launch + \
             launch gap",
            slots,
        );
        Ok(Some(CombineSplit {
            n_layer,
            stamp,
            host_cur: vec![[0u64; COMBINE_SPLIT_HOST_SPANS]; n_layer],
            counts_cur: vec![CombineSplitCounts::default(); n_layer],
            host_sticky: vec![false; n_layer],
            cur: vec![CombineSplitSample::default(); n_layer],
            acc: CombineSplitAcc {
                rank,
                ..CombineSplitAcc::default()
            },
        }))
    }

    /// Record one device stamp of one layer on the caller stream.
    pub fn mark(&mut self, il: usize, slot: usize) -> Res<()> {
        if il >= self.n_layer || slot >= COMBINE_SPLIT_SLOTS {
            return Ok(());
        }
        let idx = (il * COMBINE_SPLIT_SLOTS + slot) as u32;
        ig_kernels::prof_stamp(&self.stamp, idx)
            .map_err(|e| format!("COMBINE_HOST_SPLIT stamp {il}:{slot}: {}", e.0))?;
        Ok(())
    }

    /// Record one device stamp of one layer on an explicit stream (the DeepEP
    /// side stream the combine runs on).
    pub fn mark_on(
        &mut self,
        il: usize,
        slot: usize,
        stream: &ig_kernels::SideStream,
    ) -> Res<()> {
        if il >= self.n_layer || slot >= COMBINE_SPLIT_SLOTS {
            return Ok(());
        }
        let idx = (il * COMBINE_SPLIT_SLOTS + slot) as u32;
        ig_kernels::prof_stamp_on(&self.stamp, idx, stream)
            .map_err(|e| format!("COMBINE_HOST_SPLIT stamp_on {il}:{slot}: {}", e.0))?;
        Ok(())
    }

    /// Record one layer's four host spans (ns, in `COMBINE_SPLIT_HOST_NAMES`
    /// order). Only the layer the host hook is running gets a value; a layer
    /// without this call is a graph-replay layer and contributes no host span.
    pub fn note_host(&mut self, il: usize, host_ns: [u64; COMBINE_SPLIT_HOST_SPANS]) {
        if il >= self.n_layer {
            return;
        }
        self.host_cur[il] = host_ns;
        self.host_sticky[il] = true;
    }

    /// Record what one layer's call site issued (launches, event records,
    /// stream waits, and whether the combine shares the expert chain's stream).
    pub fn note_counts(&mut self, il: usize, counts: CombineSplitCounts) {
        if il < self.n_layer {
            self.counts_cur[il] = counts;
        }
    }

    /// Read the whole pool once, fold the step into the run accumulator and
    /// return the finished step. The caller runs this where the step's logits
    /// readback has already drained the stream, so no synchronization point is
    /// added. A layer whose four stamps are not all present is dropped from the
    /// device medians and counted, so a partial set can never be printed as a
    /// total.
    pub fn finish_step(&mut self, step: u64) -> Res<CombineSplitStep> {
        let n = self.n_layer * COMBINE_SPLIT_SLOTS;
        let raw = self
            .stamp
            .read_u64(n)
            .map_err(|e| format!("COMBINE_HOST_SPLIT stamp read: {}", e.0))?;
        let mut samples = std::mem::take(&mut self.cur);
        for il in 0..self.n_layer {
            let base = il * COMBINE_SPLIT_SLOTS;
            let t = [
                raw[base],
                raw[base + 1],
                raw[base + 2],
                raw[base + 3],
            ];
            let notify = [raw[base + 4], raw[base + 5]];
            let all = t.iter().all(|&v| v != 0);
            // The stamps are absolute %globaltimer values; a stale value from an
            // earlier replay can only make a span negative, and a negative span
            // is a defect, not a measurement -- mark it invalid.
            let ordered = t[0] <= t[1] && t[1] <= t[2] && t[2] <= t[3];
            let sample = &mut samples[il];
            sample.dev_valid = all && ordered;
            if sample.dev_valid {
                sample.dev_ns = [
                    t[1].saturating_sub(t[0]),
                    t[2].saturating_sub(t[1]),
                    t[3].saturating_sub(t[2]),
                    t[3].saturating_sub(t[0]),
                ];
            }
            let host = self.host_cur[il];
            sample.host_recorded = self.host_sticky[il] && host.iter().any(|&v| v != 0);
            if sample.host_recorded {
                sample.host_ns = host;
            }
            // The pre-issued notify is a separate launch only when
            // IG_BATCH_COMBINE_PRENOTIFY=1; both stamps present and ordered means
            // this layer's notify span is measurable.
            sample.notify_ns = (notify[0] != 0 && notify[1] > notify[0])
                .then(|| notify[1] - notify[0]);
            sample.counts = self.counts_cur[il];
            // Consume the host sample: a layer's host clock belongs to the step
            // it ran in.
            self.host_cur[il] = [0u64; COMBINE_SPLIT_HOST_SPANS];
        }
        let st = combine_split_step(step, &samples);
        self.cur = samples;
        for s in self.cur.iter_mut() {
            s.host_recorded = false;
            s.host_ns = [0u64; COMBINE_SPLIT_HOST_SPANS];
        }
        self.acc.add(&st);
        Ok(st)
    }

    /// The run summary line (see [`CombineSplitAcc::summary_line`]).
    pub fn summary_line(&self) -> String {
        self.acc.summary_line()
    }

    /// The run summary line for the profiler sink file.
    pub fn summary_sink_line(&self) -> String {
        self.acc.summary_sink_line()
    }

    /// The run accumulator (for a caller that wants the numbers, not the line).
    pub fn acc(&self) -> &CombineSplitAcc {
        &self.acc
    }
}

/// Stable tag of the instrument's own closure check: the probe's run-level
/// `total_us_median` must agree with the token pool's `ep_comb_wait` window of
/// the same run, so a miss is visible in the log without post-processing.
pub const COMBINE_SPLIT_CLOSURE_LINE: &str = "COMBINE_SPLIT_CLOSURE";

/// The closure check, computed and printed by the tool itself.
///
/// `seg_comb_wait_ns` is the token pool's `ep_comb_wait` segment summed over the
/// run's takes (ns over `tokens` tokens), `layers` is the model's MoE layer
/// count. The expected per-layer window is `seg / tokens / layers`; the probe's
/// `total_us_median` covers the same span on the same stream, so the two must
/// agree to within the stated band (10%). A miss names both numbers and says so:
/// it means the instrument is NOT measuring the window it claims, and the run
/// must not be used to attribute anything.
pub fn closure_line(
    rank: u32,
    total_us_median: f64,
    seg_comb_wait_ns: u64,
    takes: u64,
    tokens: u64,
    layers: u64,
) -> String {
    let band_pct = 10.0f64;
    if takes == 0 || tokens == 0 || layers == 0 || seg_comb_wait_ns == 0 {
        return format!(
            "{COMBINE_SPLIT_CLOSURE_LINE} rank={rank} result=NA \
             reason=no_prof_segments takes={takes} tokens={tokens} layers={layers} \
             seg_ep_comb_wait_ns={seg_comb_wait_ns} total_us_median={total_us_median:.3} \
             (the closure check needs IG_PROF's ep_comb_wait window of the same run)"
        );
    }
    // One take covers one forward = one window per MoE layer, so the pool's sum
    // over `takes` takes covers `takes * layers` layer windows; `tokens` only
    // enters the per-token caliber the profiler file reports.
    let per_token_ns = seg_comb_wait_ns as f64 / tokens as f64;
    let expect_us = seg_comb_wait_ns as f64 / (takes as f64 * layers as f64) / 1e3;
    let delta_pct = if expect_us > 0.0 {
        100.0 * (total_us_median - expect_us) / expect_us
    } else {
        0.0
    };
    let ok = delta_pct.abs() <= band_pct;
    format!(
        "{COMBINE_SPLIT_CLOSURE_LINE} rank={rank} result={} total_us_median={:.3} \
         expect_us={:.3} delta_pct={:+.1} band_pct={:.0} \
         seg_ep_comb_wait_ms_per_token={:.6} takes={takes} tokens={tokens} \
         layers={layers} basis=median_vs_mean{}",
        if ok { "OK" } else { "MISS" },
        total_us_median,
        expect_us,
        delta_pct,
        band_pct,
        per_token_ns / 1e6,
        if ok {
            ""
        } else {
            " (the probe does NOT cover the window it claims; do not attribute with this run)"
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped short-lane call site: two launches (the combine-side notify
    /// then the combine kernel), two event records, two stream waits, and the
    /// combine on the DeepEP side stream (not the expert chain's stream).
    const SHIPPED: CombineSplitCounts = CombineSplitCounts {
        launches: 2,
        evt_recs: 2,
        stream_waits: 2,
        same_stream: false,
    };

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(combine_split_parse(None).unwrap().is_none());
        assert!(combine_split_parse(Some("")).unwrap().is_none());
        assert!(combine_split_parse(Some("0")).unwrap().is_none());
        assert!(combine_split_parse(Some(" 0 ")).unwrap().is_none());
        assert!(combine_split_parse(Some("1")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01", "armed"] {
            let e = combine_split_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("COMBINE_HOST_SPLIT_REFUSED"), "{bad}: {e}");
            assert!(e.contains("IG_COMBINE_HOST_SPLIT"), "{bad}: {e}");
        }
    }

    #[test]
    fn median_is_the_middle_and_even_counts_average() {
        assert_eq!(median_us(std::iter::empty()), 0.0);
        assert_eq!(median_us([5.0].into_iter()), 5.0);
        assert_eq!(median_us([3.0, 1.0, 2.0].into_iter()), 2.0);
        assert_eq!(median_us([4.0, 1.0, 3.0, 2.0].into_iter()), 2.5);
        // A NaN is dropped, never propagated into a printed median: the median
        // of the two finite values is their mean, not a NaN and not a panic.
        assert_eq!(median_us([f64::NAN, 7.0, 9.0].into_iter()), 8.0);
    }

    /// The line contract: the mandated fields come first and in the mandated
    /// order, the accounting fields follow, and `steps=1` marks a step line.
    #[test]
    fn step_line_field_order_is_pinned() {
        let samples = [
            CombineSplitSample {
                host_ns: [1_000, 2_000, 3_000, 4_000],
                host_recorded: true,
                dev_ns: [10_000, 20_000, 30_000, 60_000],
                dev_valid: true,
                notify_ns: None,
                counts: SHIPPED,
            },
            CombineSplitSample {
                host_ns: [3_000, 6_000, 9_000, 12_000],
                host_recorded: true,
                dev_ns: [30_000, 40_000, 50_000, 120_000],
                dev_valid: true,
                notify_ns: None,
                counts: SHIPPED,
            },
        ];
        let st = combine_split_step(7, &samples);
        assert_eq!(st.layers, 2);
        assert_eq!(st.host_layers, 2);
        assert_eq!(st.notify_median_us(), None);
        assert!((st.dev_median_us(0) - 20.0).abs() < 1e-9);
        assert!((st.dev_median_us(1) - 30.0).abs() < 1e-9);
        assert!((st.dev_median_us(2) - 40.0).abs() < 1e-9);
        assert!((st.dev_median_us(3) - 90.0).abs() < 1e-9);
        let line = st.line(3);
        let want = "ds: COMBINE_HOST_SPLIT rank=3 steps=1 layers=2 launches_per_layer=2.00 \
                    evt_recs_per_layer=2.00 stream_waits_per_layer=2.00 prep_us_median=2.000 \
                    pre_evt_us_median=4.000 submit_us_median=6.000 post_evt_us_median=8.000 \
                    gap_us_median=20.000 total_us_median=90.000 side_us_median=30.000 \
                    back_us_median=40.000 notify_us_median=na host_layers=2 same_stream=0 \
                    regime=eager step=7";
        assert_eq!(line, want);
        // The sink copy is the same body under the lower-case step tag.
        let sink = st.sink_line(3);
        assert!(sink.starts_with("combine_host_split rank=3 steps=1 layers=2 "), "{sink}");
        assert!(!sink.contains("COMBINE_HOST_SPLIT"), "{sink}");
        assert!(sink.ends_with(" step=7"), "{sink}");
    }

    /// The pre-issued notify span is reported when a layer had one and stays
    /// `na` (never a fabricated 0) when the lane did not pre-issue.
    #[test]
    fn notify_span_is_reported_only_when_measured() {
        let with = [CombineSplitSample {
            dev_ns: [1_000, 40_000, 3_000, 44_000],
            dev_valid: true,
            notify_ns: Some(6_000),
            counts: SHIPPED,
            ..CombineSplitSample::default()
        }];
        let st = combine_split_step(0, &with);
        assert_eq!(st.notify_median_us(), Some(6.0));
        assert!(st.line(0).contains(" notify_us_median=6.000 "), "{}", st.line(0));
        let without = [CombineSplitSample {
            dev_ns: [1_000, 40_000, 3_000, 44_000],
            dev_valid: true,
            counts: SHIPPED,
            ..CombineSplitSample::default()
        }];
        assert_eq!(combine_split_step(0, &without).notify_median_us(), None);
        assert!(combine_split_step(0, &without).line(0).contains(" notify_us_median=na "));
    }

    /// The closure check names both numbers and flags a >10% miss.
    #[test]
    fn closure_check_brackets_the_prof_window() {
        // 127 takes over 43 layers, 1016 tokens; the pool's sum is
        // 121.5 us/layer * 127 * 43.
        let seg_ns = 121_500u64 * 127 * 43;
        let ok = closure_line(3, 121.5, seg_ns, 127, 1016, 43);
        assert!(ok.starts_with("COMBINE_SPLIT_CLOSURE rank=3 result=OK "), "{ok}");
        assert!(ok.contains("total_us_median=121.500"), "{ok}");
        assert!(ok.contains("expect_us=121.500"), "{ok}");
        assert!(ok.contains("delta_pct=+0.0"), "{ok}");
        assert!(ok.contains("takes=127 tokens=1016 layers=43"), "{ok}");
        let miss = closure_line(3, 300.0, seg_ns, 127, 1016, 43);
        assert!(miss.contains("result=MISS"), "{miss}");
        assert!(miss.contains("do not attribute"), "{miss}");
        let na = closure_line(3, 1.0, 0, 127, 1016, 43);
        assert!(na.contains("result=NA"), "{na}");
        assert!(na.contains("reason=no_prof_segments"), "{na}");
    }

    #[test]
    fn partial_and_missing_stamps_are_counted_not_folded_in() {
        let samples = [
            CombineSplitSample::default(), // never stamped (the capture step)
            CombineSplitSample {
                dev_ns: [1, 0, 0, 0],
                dev_valid: false,
                ..CombineSplitSample::default()
            },
            CombineSplitSample {
                dev_ns: [10, 20, 30, 60],
                dev_valid: true,
                counts: SHIPPED,
                ..CombineSplitSample::default()
            },
        ];
        let st = combine_split_step(1, &samples);
        assert_eq!(st.layers, 1);
        assert_eq!(st.skipped, 1);
        assert_eq!(st.bad, 1);
        assert!((st.dev_median_us(3) - 0.060).abs() < 1e-9);
        assert_eq!(st.regime(), "graph");
    }

    #[test]
    fn graph_and_eager_regimes_are_named() {
        let no_host = [CombineSplitSample {
            dev_ns: [1, 2, 3, 6],
            dev_valid: true,
            ..CombineSplitSample::default()
        }];
        let st = combine_split_step(0, &no_host);
        assert_eq!(st.regime(), "graph");
        assert_eq!(st.host_median_us(0), 0.0);

        let host = [CombineSplitSample {
            host_ns: [1, 2, 3, 4],
            host_recorded: true,
            dev_ns: [1, 2, 3, 6],
            dev_valid: true,
            notify_ns: None,
            counts: SHIPPED,
        }];
        assert_eq!(
            combine_split_step(0, &host).regime(),
            "eager"
        );
        assert_eq!(
            combine_split_step(0, &[]).regime(),
            "none"
        );
    }

    /// The run summary keeps per-layer values, so its medians are medians over
    /// layers and not an average of per-step medians.
    #[test]
    fn run_summary_is_a_median_over_layers() {
        let mut acc = CombineSplitAcc {
            rank: 1,
            ..CombineSplitAcc::default()
        };
        // Step A: gap 10, 90 us; step B: gap 20 us. Median over all three = 20.
        let a = [
            CombineSplitSample {
                dev_ns: [10_000, 30_000, 5_000, 45_000],
                dev_valid: true,
                counts: SHIPPED,
                ..CombineSplitSample::default()
            },
            CombineSplitSample {
                dev_ns: [90_000, 30_000, 5_000, 125_000],
                dev_valid: true,
                counts: SHIPPED,
                ..CombineSplitSample::default()
            },
        ];
        let b = [CombineSplitSample {
            dev_ns: [20_000, 30_000, 5_000, 55_000],
            dev_valid: true,
            counts: SHIPPED,
            ..CombineSplitSample::default()
        }];
        acc.add(&combine_split_step(0, &a));
        acc.add(&combine_split_step(1, &b));
        assert_eq!(acc.steps, 2);
        assert_eq!(acc.layers, 3);
        // Mean of the per-step medians would be (50 + 20) / 2 = 35; the median
        // over the three layers is 20.
        assert!((median_us([10.0, 90.0].into_iter()) - 50.0).abs() < 1e-9);
        let line = acc.summary_line();
        assert!(line.starts_with("ds: COMBINE_HOST_SPLIT rank=1 steps=2 layers=3 "), "{line}");
        assert!(line.contains(" gap_us_median=20.000 total_us_median=55.000 "), "{line}");
        assert!(line.contains("launches_per_layer=2.00"), "{line}");
        assert!(line.ends_with(" step=-"), "{line}");
        let sink = acc.summary_sink_line();
        assert!(sink.starts_with("combine_host_split_summary rank=1 steps=2 layers=3 "), "{sink}");
    }

    /// A layer whose host clock did not run must not dilute the host medians.
    #[test]
    fn host_medians_divide_by_the_host_layer_count() {
        let st = CombineSplitStep {
            layers: 3,
            host_layers: 1,
            host_us: vec![[100.0, 10.0, 20.0, 30.0]],
            dev_us: vec![[1.0, 2.0, 3.0, 6.0]; 3],
            ..CombineSplitStep::default()
        };
        assert!((st.host_median_us(0) - 100.0).abs() < 1e-9);
        assert_eq!(st.regime(), "mixed");
    }
}
