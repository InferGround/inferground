//! ABI-class host timing for the DeepEP device lane (Stage-2 Q3, diagnostic only).
//!
//! Why: the host_gap accounting lease needs the per-call-site host latency and
//! the per-step call count of the six DeepEP/engine entries that dominate the
//! device hook. Before this module the only counters were the four B7 classes
//! (set_device / pack_input / zero_idle_input / zero_recv), which are exactly
//! the items B7 already handles, while the suspicious classes stayed invisible.
//!
//! Classes (per phase: 0 = decode, 1 = prefill):
//!   dispatch      deep_ep_dispatch (monolithic) or deep_ep_dispatch_issue
//!   dispatch_wait deep_ep_dispatch_wait -- separable on the split lane only;
//!                 the monolithic entry folds issue and wait into one call and
//!                 that is reported as such, not split by guess
//!   combine       deep_ep_combine / deep_ep_combine_go
//!   unpack        the two bf16 -> f32 unpack launches (receive rows, output)
//!   remap         deepep_remap (device-side local -> global id widening)
//!   expert        the engine routed-expert entry (run_routed_moe_dev_sel /
//!                 run_routed_moe_dev_in / the caller-owned-scratch variant)
//! plus a D2H read count station (host readbacks only; the copies inside the C
//! ABI are not observable from here and stay a declared gap).
//!
//! Default off by construction: the whole accumulator is inert unless
//! IG_A5B_TIMING_OUT is set (the same gate the existing per-phase flush uses).
//! When it is off, `enter()` returns None without reading a clock and
//! `leave()` no-ops, so the hot path only pays one cached boolean. The
//! report line is emitted from the same env-gated flush, so with the switch off
//! the process writes byte for byte the same files as before this module.
//!
//! Pure host module: no CUDA call, no device work.

use std::sync::OnceLock;
use std::time::Instant;

/// Number of ABI classes tracked.
pub const N_CLASSES: usize = 6;
/// Number of phases (0 = decode, 1 = prefill).
pub const N_PHASES: usize = 2;

/// One ABI class of the device hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum AbiClass {
    /// DeepEP dispatch entry (issue, or issue+wait when monolithic).
    Dispatch,
    /// DeepEP dispatch wait entry (split lane only).
    DispatchWait,
    /// DeepEP combine entry.
    Combine,
    /// bf16 -> f32 unpack launches.
    Unpack,
    /// Local -> global top-k id remap.
    Remap,
    /// Engine routed-expert entry.
    Expert,
}

impl AbiClass {
    /// Stable short name used in the diagnostic line and by the gate.
    pub fn as_str(self) -> &'static str {
        match self {
            AbiClass::Dispatch => "dispatch",
            AbiClass::DispatchWait => "dispatch_wait",
            AbiClass::Combine => "combine",
            AbiClass::Unpack => "unpack",
            AbiClass::Remap => "remap",
            AbiClass::Expert => "expert",
        }
    }

    /// All classes in reporting order.
    pub fn all() -> [AbiClass; N_CLASSES] {
        [
            AbiClass::Dispatch,
            AbiClass::DispatchWait,
            AbiClass::Combine,
            AbiClass::Unpack,
            AbiClass::Remap,
            AbiClass::Expert,
        ]
    }

    fn index(self) -> usize {
        match self {
            AbiClass::Dispatch => 0,
            AbiClass::DispatchWait => 1,
            AbiClass::Combine => 2,
            AbiClass::Unpack => 3,
            AbiClass::Remap => 4,
            AbiClass::Expert => 5,
        }
    }

    fn parse(s: &str) -> Option<AbiClass> {
        AbiClass::all().into_iter().find(|c| c.as_str() == s)
    }
}

/// True when IG_A5B_TIMING_OUT is set. Cached: read once per process.
pub fn armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| std::env::var_os("IG_A5B_TIMING_OUT").is_some())
}

/// Accumulator of per-class call counts and host wall clock, per phase.
#[derive(Debug, Clone)]
pub struct AbiTiming {
    armed: bool,
    calls: [[u64; N_CLASSES]; N_PHASES],
    ns: [[u128; N_CLASSES]; N_PHASES],
    d2h_reads: [u64; N_PHASES],
}

impl Default for AbiTiming {
    fn default() -> Self {
        AbiTiming::new()
    }
}

impl AbiTiming {
    /// Inert unless the timing switch is on.
    pub fn new() -> AbiTiming {
        AbiTiming {
            armed: armed(),
            calls: [[0; N_CLASSES]; N_PHASES],
            ns: [[0; N_CLASSES]; N_PHASES],
            d2h_reads: [0; N_PHASES],
        }
    }

    /// True when this accumulator records anything.
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Start a timed region. Returns None (and reads no clock) when off.
    pub fn enter(&self) -> Option<Instant> {
        self.armed.then(Instant::now)
    }

    /// Close a timed region opened by enter().
    pub fn leave(&mut self, phase: usize, class: AbiClass, t0: Option<Instant>) {
        if let Some(t0) = t0 {
            let p = phase.min(N_PHASES - 1);
            let i = class.index();
            self.calls[p][i] += 1;
            self.ns[p][i] = self.ns[p][i].saturating_add(t0.elapsed().as_nanos());
        }
    }

    /// Note one host-side D2H readback of the device hook.
    pub fn note_d2h(&mut self, phase: usize) {
        if self.armed {
            self.d2h_reads[phase.min(N_PHASES - 1)] += 1;
        }
    }

    /// Per-class call count of one phase.
    pub fn calls(&self, phase: usize, class: AbiClass) -> u64 {
        self.calls[phase.min(N_PHASES - 1)][class.index()]
    }

    /// Per-class host wall clock of one phase, in nanoseconds.
    pub fn ns(&self, phase: usize, class: AbiClass) -> u128 {
        self.ns[phase.min(N_PHASES - 1)][class.index()]
    }

    /// Host D2H readback count of one phase.
    pub fn d2h_reads(&self, phase: usize) -> u64 {
        self.d2h_reads[phase.min(N_PHASES - 1)]
    }

    /// One diagnostic line per phase, prefixed abi_timing= so existing parsers
    /// of the historical keys cannot be confused by it.
    pub fn report_lines(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(N_PHASES);
        for (p, name) in [(0usize, "decode"), (1usize, "prefill")] {
            let mut parts: Vec<String> = Vec::with_capacity(N_CLASSES + 2);
            let mut total_calls = 0u64;
            let mut total_ns = 0u128;
            for c in AbiClass::all() {
                let i = c.index();
                total_calls += self.calls[p][i];
                total_ns = total_ns.saturating_add(self.ns[p][i]);
                parts.push(format!(
                    "abi[{}]={}/{}",
                    c.as_str(),
                    self.calls[p][i],
                    self.ns[p][i] as f64 / 1e6
                ));
            }
            out.push(format!(
                "abi_timing=1 phase={} calls={} total_ms={:.3} d2h_reads={} {}",
                name,
                total_calls,
                total_ns as f64 / 1e6,
                self.d2h_reads[p],
                parts.join(" ")
            ));
        }
        out
    }
}

/// One parsed diagnostic row (what the gate consumes).
#[derive(Debug, Clone, PartialEq)]
pub struct AbiRow {
    /// Phase name as printed.
    pub phase: String,
    /// Per-class call counts, in AbiClass::all order.
    pub calls: [u64; N_CLASSES],
    /// Per-class host wall clock in milliseconds, in the same order.
    pub ms: [f64; N_CLASSES],
    /// Host D2H readback count.
    pub d2h_reads: u64,
}

/// Parse one abi_timing=1 line. Returns None for any other line.
pub fn parse_line(line: &str) -> Option<AbiRow> {
    let line = line.trim();
    let rest = line.strip_prefix("abi_timing=1")?;
    let mut row = AbiRow {
        phase: String::new(),
        calls: [0; N_CLASSES],
        ms: [0.0; N_CLASSES],
        d2h_reads: 0,
    };
    let mut seen = [false; N_CLASSES];
    for tok in rest.split_whitespace() {
        if let Some(v) = tok.strip_prefix("phase=") {
            row.phase = v.to_string();
        } else if let Some(v) = tok.strip_prefix("d2h_reads=") {
            row.d2h_reads = v.parse().unwrap_or(0);
        } else if let Some(inner) = tok.strip_prefix("abi[") {
            // abi[<class>]=<calls>/<ms>
            if let Some((class, vals)) = inner.split_once("]=") {
                let class = AbiClass::parse(class)?;
                let (c, m) = vals.split_once('/')?;
                let i = class.index();
                row.calls[i] = c.parse().unwrap_or(0);
                row.ms[i] = m.parse().unwrap_or(0.0);
                seen[i] = true;
            }
        }
    }
    if seen.iter().any(|s| !s) {
        return None;
    }
    Some(row)
}

/// Gate rules of the ABI timing instrument. Each rule can be disarmed so the
/// sensitivity calibration can prove it is load-bearing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateRule {
    /// Every class must have been seen (calls > 0).
    CallsPositive,
    /// Every class must carry a non-zero host wall clock.
    NsPositive,
    /// Two consecutive take-and-reset reads must both grow (the counter moves).
    CountGrows,
}

/// Run the gate over one or two parsed rows.
///
/// prev is the previous take of the same phase (None on the first read).
/// Failures are returned as readable tokens; an empty list means PASS.
pub fn gate(row: &AbiRow, prev: Option<&AbiRow>, disarm: &[GateRule]) -> Vec<String> {
    let mut bad = Vec::new();
    let dis = |r: GateRule| disarm.contains(&r);
    if !dis(GateRule::CallsPositive) {
        for c in AbiClass::all() {
            if row.calls[c.index()] == 0 {
                bad.push(format!(
                    "Q3_ABI_CLASS_UNSEEN: class {} has zero calls in phase {}",
                    c.as_str(),
                    row.phase
                ));
            }
        }
    }
    if !dis(GateRule::NsPositive) {
        for c in AbiClass::all() {
            if row.calls[c.index()] > 0 && row.ms[c.index()] <= 0.0 {
                bad.push(format!(
                    "Q3_ABI_CLASS_ZERO_NS: class {} reports zero host wall clock in phase {}",
                    c.as_str(),
                    row.phase
                ));
            }
        }
    }
    if !dis(GateRule::CountGrows) {
        if let Some(p) = prev {
            for c in AbiClass::all() {
                if row.calls[c.index()] <= p.calls[c.index()] {
                    bad.push(format!(
                        "Q3_ABI_COUNT_STUCK: class {} did not grow across takes in phase {}",
                        c.as_str(),
                        row.phase
                    ));
                }
            }
        }
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inert() -> AbiTiming {
        AbiTiming {
            armed: false,
            calls: [[0; N_CLASSES]; N_PHASES],
            ns: [[0; N_CLASSES]; N_PHASES],
            d2h_reads: [0; N_PHASES],
        }
    }

    fn live() -> AbiTiming {
        AbiTiming {
            armed: true,
            calls: [[0; N_CLASSES]; N_PHASES],
            ns: [[0; N_CLASSES]; N_PHASES],
            d2h_reads: [0; N_PHASES],
        }
    }

    fn good_row() -> AbiRow {
        let mut calls = [0u64; N_CLASSES];
        let mut ms = [0f64; N_CLASSES];
        for c in AbiClass::all() {
            calls[c.index()] = 688;
            ms[c.index()] = 1.5;
        }
        AbiRow {
            phase: "prefill".into(),
            calls,
            ms,
            d2h_reads: 0,
        }
    }

    fn row_without(class: AbiClass) -> AbiRow {
        let mut r = good_row();
        r.calls[class.index()] = 0;
        r.ms[class.index()] = 0.0;
        r
    }

    fn row_zero_ns(class: AbiClass) -> AbiRow {
        let mut r = good_row();
        r.ms[class.index()] = 0.0;
        r
    }

    #[test]
    fn off_accumulates_nothing_and_reads_no_clock() {
        let mut t = inert();
        let tok = t.enter();
        assert!(tok.is_none(), "off must not read the clock");
        t.leave(1, AbiClass::Dispatch, tok);
        t.note_d2h(1);
        assert_eq!(t.calls(1, AbiClass::Dispatch), 0);
        assert_eq!(t.ns(1, AbiClass::Dispatch), 0);
        assert_eq!(t.d2h_reads(1), 0);
    }

    #[test]
    fn armed_accumulates_per_class_and_phase() {
        let mut t = live();
        for c in AbiClass::all() {
            let tok = t.enter();
            std::hint::black_box(1u64);
            t.leave(1, c, tok);
            assert_eq!(t.calls(1, c), 1, "class {} must count", c.as_str());
            assert_eq!(t.calls(0, c), 0, "phase split must hold");
        }
        t.note_d2h(1);
        assert_eq!(t.d2h_reads(1), 1);
        assert_eq!(t.d2h_reads(0), 0);
    }

    #[test]
    fn report_line_round_trips_through_the_parser() {
        // This test prints the six class names so the scaffold can assert the
        // opened instrument is readable class by class.
        let mut t = live();
        for c in AbiClass::all() {
            t.calls[1][c.index()] = 688;
            t.ns[1][c.index()] = 2_000_000;
        }
        let line = t.report_lines().remove(1);
        println!("ABI_TIMING_LINE {}", line);
        let row = parse_line(&line).expect("line must parse");
        assert_eq!(row.phase, "prefill");
        for c in AbiClass::all() {
            assert_eq!(row.calls[c.index()], 688, "{} count", c.as_str());
            assert!((row.ms[c.index()] - 2.0).abs() < 1e-6, "{} ms", c.as_str());
        }
        // First read of the line: no growth rule yet, so the good row passes.
        assert!(gate(&row, None, &[]).is_empty(), "good row must pass");
    }

    #[test]
    fn structural_negatives_fire() {
        // N1: a class that was never seen.
        let bad = row_without(AbiClass::Expert);
        let f = gate(&bad, None, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_ABI_CLASS_UNSEEN")), "{f:?}");
        // N2: a class with a count but zero wall clock.
        let bad = row_zero_ns(AbiClass::Combine);
        let f = gate(&bad, None, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_ABI_CLASS_ZERO_NS")), "{f:?}");
        // N3: a counter that does not grow across takes.
        let prev = good_row();
        let f = gate(&prev, Some(&prev), &[]);
        assert!(f.iter().any(|m| m.contains("Q3_ABI_COUNT_STUCK")), "{f:?}");
        // Positive control: the good row passes.
        assert!(gate(&good_row(), None, &[]).is_empty());
    }

    #[test]
    fn sensitivity_each_rule_is_load_bearing() {
        // Disarming a rule must drop its own failure; a rule whose negative
        // still fires when disarmed is not the rule that caught it.
        let cases: [(GateRule, AbiRow, &str); 3] = [
            (GateRule::CallsPositive, row_without(AbiClass::Expert), "Q3_ABI_CLASS_UNSEEN"),
            (GateRule::NsPositive, row_zero_ns(AbiClass::Combine), "Q3_ABI_CLASS_ZERO_NS"),
            (GateRule::CountGrows, good_row(), "Q3_ABI_COUNT_STUCK"),
        ];
        for (rule, row, token) in cases {
            let prev = good_row();
            // The growth rule needs a previous take; the other two do not, and
            // passing one would make the growth rule fire collaterally.
            let prev_ref = if rule == GateRule::CountGrows { Some(&prev) } else { None };
            let armed = gate(&row, prev_ref, &[]);
            assert!(armed.iter().any(|m| m.contains(token)), "{rule:?} must fire when armed: {armed:?}");
            let disarmed = gate(&row, prev_ref, &[rule]);
            assert!(
                !disarmed.iter().any(|m| m.contains(token)),
                "{rule:?} disarmed but its own token still fired: {disarmed:?}"
            );
        }
    }

    #[test]
    fn parser_rejects_foreign_lines() {
        assert!(parse_line("calls=688\ttotal_ms=1.000").is_none());
        assert!(parse_line("abi_timing=1 phase=prefill abi[dispatch]=1/1.0").is_none());
        assert!(parse_line(
            "abi_timing=1 phase=prefill d2h_reads=0 abi[dispatch]=1/1.0 \
             abi[dispatch_wait]=1/1.0 abi[combine]=1/1.0 abi[unpack]=1/1.0 \
             abi[remap]=1/1.0 abi[expert]=1/1.0"
        )
        .is_some());
    }
}

// --- Stage-2 Q3 host_gap decomposition: the three stamps --------------------
//
// host_gap is a derived residual (stage2-parity-p0-analyze.py:816). The three
// stamps below turn it into additive real terms:
//   host_gap = host_issue + host_wait + host_sync + host_unattributed
// All three are HOST wall clock of the same caliber and must never be added to
// the seg_ep_* device windows.
//
// Boundaries declared instead of guessed:
//   - host_issue covers the six ABI classes only (their timed regions). The B7
//     classes are counted by host_align but their time is NOT in this stamp, so
//     it lands in host_unattributed.
//   - host_wait covers the host readbacks we perform (the D2H read sites); the
//     copies inside the C ABI stay unobservable.
//   - host_sync covers explicit device synchronisations on the hooks; it is
//     structurally zero on a timing arm (they only run under IG_A5B_TIMING_SYNC).

/// Per-phase host stamps. Inert unless IG_A5B_TIMING_OUT is set.
#[derive(Debug, Clone)]
pub struct HostStamps {
    armed: bool,
    issue_ns: [u128; N_PHASES],
    issue_from_abi_ns: [u128; N_PHASES],
    wait_ns: [u128; N_PHASES],
    wait_calls: [u64; N_PHASES],
    sync_ns: [u128; N_PHASES],
    sync_calls: [u64; N_PHASES],
}

impl Default for HostStamps {
    fn default() -> Self {
        HostStamps::new()
    }
}

impl HostStamps {
    /// Inert unless the timing switch is on.
    pub fn new() -> HostStamps {
        HostStamps {
            armed: armed(),
            issue_ns: [0; N_PHASES],
            issue_from_abi_ns: [0; N_PHASES],
            wait_ns: [0; N_PHASES],
            wait_calls: [0; N_PHASES],
            sync_ns: [0; N_PHASES],
            sync_calls: [0; N_PHASES],
        }
    }

    /// True when the stamps record anything.
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Start a timed region (None and no clock read when off).
    pub fn enter(&self) -> Option<Instant> {
        self.armed.then(Instant::now)
    }

    /// The issuing stamp is taken from the ABI accumulator: call this after the
    /// six classes of one phase have been accumulated and it mirrors their sum.
    pub fn set_issue_from_abi(&mut self, phase: usize, abi: &AbiTiming) {
        if !self.armed {
            return;
        }
        let p = phase.min(N_PHASES - 1);
        let total: u128 = AbiClass::all().into_iter().map(|c| abi.ns(p, c)).sum();
        self.issue_from_abi_ns[p] = total;
        self.issue_ns[p] = total;
    }

    /// Close a host wait region (blocking readback).
    pub fn wait(&mut self, phase: usize, t0: Option<Instant>) {
        if let Some(t0) = t0 {
            let p = phase.min(N_PHASES - 1);
            self.wait_ns[p] = self.wait_ns[p].saturating_add(t0.elapsed().as_nanos());
            self.wait_calls[p] += 1;
        }
    }

    /// Close a device synchronisation region.
    pub fn sync(&mut self, phase: usize, t0: Option<Instant>) {
        if let Some(t0) = t0 {
            let p = phase.min(N_PHASES - 1);
            self.sync_ns[p] = self.sync_ns[p].saturating_add(t0.elapsed().as_nanos());
            self.sync_calls[p] += 1;
        }
    }

    /// One diagnostic line per phase, prefixed host_stamp=1 (kept separate from
    /// abi_timing= so existing parsers cannot be disturbed).
    pub fn report_lines(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(N_PHASES);
        for (p, name) in [(0usize, "decode"), (1usize, "prefill")] {
            out.push(format!(
                "host_stamp=1 phase={} host_issue_ms={:.3} calls_issue={} host_wait_ms={:.3} calls_wait={} host_sync_ms={:.3} calls_sync={} abi_issue_ms={:.3}",
                name,
                self.issue_ns[p] as f64 / 1e6,
                AbiClass::all().len(),
                self.wait_ns[p] as f64 / 1e6,
                self.wait_calls[p],
                self.sync_ns[p] as f64 / 1e6,
                self.sync_calls[p],
                self.issue_from_abi_ns[p] as f64 / 1e6
            ));
        }
        out
    }
}

/// One parsed host_stamp line.
#[derive(Debug, Clone, PartialEq)]
pub struct HostStampRow {
    /// Phase name.
    pub phase: String,
    /// Issuing wall clock (ms).
    pub issue_ms: f64,
    /// Number of issuing classes covered.
    pub calls_issue: u64,
    /// Blocking-wait wall clock (ms).
    pub wait_ms: f64,
    /// Wait regions closed.
    pub calls_wait: u64,
    /// Device-sync wall clock (ms).
    pub sync_ms: f64,
    /// Sync regions closed.
    pub calls_sync: u64,
    /// The ABI accumulator sum, for the consistency rule.
    pub abi_issue_ms: f64,
    /// Host D2H readbacks of the same phase (from abi_timing).
    pub d2h_reads: u64,
}

/// Parse one host_stamp=1 line.
pub fn parse_host_stamp(line: &str, d2h_reads: u64) -> Option<HostStampRow> {
    let rest = line.trim().strip_prefix("host_stamp=1")?;
    let mut row = HostStampRow {
        phase: String::new(),
        issue_ms: 0.0,
        calls_issue: 0,
        wait_ms: 0.0,
        calls_wait: 0,
        sync_ms: 0.0,
        calls_sync: 0,
        abi_issue_ms: 0.0,
        d2h_reads,
    };
    let mut seen = 0;
    for tok in rest.split_whitespace() {
        let (k, v) = match tok.split_once('=') {
            Some(kv) => kv,
            None => continue,
        };
        match k {
            "phase" => row.phase = v.to_string(),
            "host_issue_ms" => row.issue_ms = v.parse().unwrap_or(0.0),
            "calls_issue" => row.calls_issue = v.parse().unwrap_or(0),
            "host_wait_ms" => row.wait_ms = v.parse().unwrap_or(0.0),
            "calls_wait" => row.calls_wait = v.parse().unwrap_or(0),
            "host_sync_ms" => row.sync_ms = v.parse().unwrap_or(0.0),
            "calls_sync" => row.calls_sync = v.parse().unwrap_or(0),
            "abi_issue_ms" => row.abi_issue_ms = v.parse().unwrap_or(0.0),
            _ => continue,
        }
        seen += 1;
    }
    if seen < 8 {
        return None;
    }
    Some(row)
}

/// Rules of the host-stamp gate; each can be disarmed for calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StampRule {
    /// G1: issue + wait + sync must not exceed host_gap (no double counting).
    SumWithinGap,
    /// The issue stamp must equal the ABI accumulator (same timed regions).
    IssueMatchesAbi,
    /// A phase with readbacks cannot report zero wait.
    WaitZeroWithRead,
    /// A timing arm must not synchronise.
    SyncOnTimingArm,
    /// The issuing stamp must cover the ABI classes (none missing).
    IssueCoversClasses,
}

/// Run the host-stamp gate.
///
/// gap_ms is the host_gap of the same phase (None when not yet computed, in
/// which case SumWithinGap is reported as not applicable). timing_arm states
/// whether this run is a timing arm (SyncOnTimingArm only applies then).
pub fn host_stamp_gate(
    row: &HostStampRow,
    gap_ms: Option<f64>,
    timing_arm: bool,
    disarm: &[StampRule],
) -> Vec<String> {
    let mut bad = Vec::new();
    let dis = |r: StampRule| disarm.contains(&r);
    if !dis(StampRule::SumWithinGap) {
        if let Some(gap) = gap_ms {
            let sum = row.issue_ms + row.wait_ms + row.sync_ms;
            if sum > gap {
                bad.push(format!(
                    "Q3_HOSTSTAMP_OVER_GAP: phase {} issue+wait+sync {:.3} ms > host_gap {:.3} ms",
                    row.phase, sum, gap
                ));
            }
        }
    }
    if !dis(StampRule::IssueMatchesAbi) && (row.issue_ms - row.abi_issue_ms).abs() > 1e-6 {
        bad.push(format!(
            "Q3_HOSTSTAMP_ISSUE_ABI_MISMATCH: phase {} issue {:.3} ms != abi {:.3} ms",
            row.phase, row.issue_ms, row.abi_issue_ms
        ));
    }
    if !dis(StampRule::WaitZeroWithRead) && row.d2h_reads > 0 && row.wait_ms <= 0.0 {
        bad.push(format!(
            "Q3_HOSTSTAMP_WAIT_ZERO_WITH_READ: phase {} has {} readbacks but zero wait",
            row.phase, row.d2h_reads
        ));
    }
    if !dis(StampRule::SyncOnTimingArm) && timing_arm && row.sync_ms > 0.0 {
        bad.push(format!(
            "Q3_HOSTSTAMP_SYNC_ON_TIMING_ARM: phase {} reports {:.3} ms of sync",
            row.phase, row.sync_ms
        ));
    }
    if !dis(StampRule::IssueCoversClasses) && row.calls_issue == 0 && row.abi_issue_ms > 0.0 {
        bad.push(format!(
            "Q3_HOSTSTAMP_ISSUE_MISSING_CLASS: phase {} covers zero ABI classes",
            row.phase
        ));
    }
    bad
}

#[cfg(test)]
mod host_stamp_tests {
    use super::*;

    fn good() -> HostStampRow {
        HostStampRow {
            phase: "prefill".into(),
            issue_ms: 9.9,
            calls_issue: 6,
            wait_ms: 1.5,
            calls_wait: 2,
            sync_ms: 0.0,
            calls_sync: 0,
            abi_issue_ms: 9.9,
            d2h_reads: 2,
        }
    }

    #[test]
    fn positive_control_passes() {
        assert!(host_stamp_gate(&good(), Some(100.0), true, &[]).is_empty());
    }

    #[test]
    fn n1_issue_missing_class_fires() {
        let mut r = good();
        r.calls_issue = 0;
        let f = host_stamp_gate(&r, Some(100.0), true, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_HOSTSTAMP_ISSUE_MISSING_CLASS")), "{f:?}");
    }

    #[test]
    fn n2_wait_zero_with_read_fires() {
        let mut r = good();
        r.wait_ms = 0.0;
        let f = host_stamp_gate(&r, Some(100.0), true, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_HOSTSTAMP_WAIT_ZERO_WITH_READ")), "{f:?}");
    }

    #[test]
    fn n3_sync_on_timing_arm_fires() {
        let mut r = good();
        r.sync_ms = 0.4;
        let f = host_stamp_gate(&r, Some(100.0), true, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_HOSTSTAMP_SYNC_ON_TIMING_ARM")), "{f:?}");
    }

    #[test]
    fn g1_over_gap_fires() {
        let mut r = good();
        r.wait_ms = 200.0;
        let f = host_stamp_gate(&r, Some(100.0), true, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_HOSTSTAMP_OVER_GAP")), "{f:?}");
    }

    #[test]
    fn issue_abi_consistency_fires() {
        let mut r = good();
        r.abi_issue_ms = 8.0;
        let f = host_stamp_gate(&r, Some(100.0), true, &[]);
        assert!(f.iter().any(|m| m.contains("Q3_HOSTSTAMP_ISSUE_ABI_MISMATCH")), "{f:?}");
    }

    #[test]
    fn sensitivity_each_rule_is_load_bearing() {
        let cases: [(StampRule, HostStampRow, Option<f64>, &str); 5] = [
            (StampRule::SumWithinGap, { let mut r = good(); r.wait_ms = 200.0; r }, Some(100.0), "Q3_HOSTSTAMP_OVER_GAP"),
            (StampRule::IssueMatchesAbi, { let mut r = good(); r.abi_issue_ms = 8.0; r }, Some(100.0), "Q3_HOSTSTAMP_ISSUE_ABI_MISMATCH"),
            (StampRule::WaitZeroWithRead, { let mut r = good(); r.wait_ms = 0.0; r }, Some(100.0), "Q3_HOSTSTAMP_WAIT_ZERO_WITH_READ"),
            (StampRule::SyncOnTimingArm, { let mut r = good(); r.sync_ms = 0.4; r }, Some(100.0), "Q3_HOSTSTAMP_SYNC_ON_TIMING_ARM"),
            (StampRule::IssueCoversClasses, { let mut r = good(); r.calls_issue = 0; r }, Some(100.0), "Q3_HOSTSTAMP_ISSUE_MISSING_CLASS"),
        ];
        for (rule, row, gap, token) in cases {
            let armed = host_stamp_gate(&row, gap, true, &[]);
            assert!(armed.iter().any(|m| m.contains(token)), "armed must fire {token}: {armed:?}");
            let disarmed = host_stamp_gate(&row, gap, true, &[rule]);
            assert!(
                !disarmed.iter().any(|m| m.contains(token)),
                "disarming {rule:?} left {token}: {disarmed:?}"
            );
        }
    }

    #[test]
    fn line_round_trips_and_is_inert_when_off() {
        let st = HostStamps {
            armed: false,
            issue_ns: [0; N_PHASES],
            issue_from_abi_ns: [0; N_PHASES],
            wait_ns: [0; N_PHASES],
            wait_calls: [0; N_PHASES],
            sync_ns: [0; N_PHASES],
            sync_calls: [0; N_PHASES],
        };
        assert!(st.enter().is_none(), "off must not read the clock");
        let mut live = HostStamps { armed: true, ..st.clone() };
        let abi = AbiTiming::new();
        live.set_issue_from_abi(1, &abi);
        live.wait(1, Some(Instant::now()));
        let line = live.report_lines().remove(1);
        println!("HOST_STAMP_LINE {}", line);
        let row = parse_host_stamp(&line, 0).expect("line must parse");
        assert_eq!(row.phase, "prefill");
        assert!(row.calls_wait >= 1);
    }
}
