//! Stage-2 prefill B (measurement only, default off, env
//! `IG_PREFILL_HOST_PROF`): the host-side segmented wall-clock probe of the
//! continuous-batch prefill lane.
//!
//! Why it exists. The merged batch-cell prefill (8 sequences x 128 tokens,
//! `IG_BATCH_MAX=1024` + `IG_BATCH_PREFILL_MERGE=1`) takes 10.7 s of host wall
//! while the device is busy 6.32 s, so about 6.4 s is idle with no attribution.
//! The two cheaper hypotheses are already ruled out on the same lease: the
//! per-layer staged uploads drain 26 times instead of ~1700 with an unchanged
//! wall (A1, +0.01%), and the four page tables are ~50k host scalars per
//! prefill (A2 arithmetic, sub-millisecond). What is left is *where the host
//! blocks or spins*, and only a host-side bracket can name it: the segments
//! below are disjoint spans of the driver and of the engine's batch forward,
//! accumulated with `std::time::Instant` so the TSV is a plain wall-clock
//! budget against the same `prefill_ms` the driver already prints.
//!
//! Contract.
//!   * `IG_PREFILL_HOST_PROF` unset / empty / `0` / `false` keeps the shipped
//!     path byte for byte -- unless the stage switch arms the probe (the
//!     switch-interaction bullet below): one cached `bool`, no `Instant` is
//!     constructed and no counter is touched (`stamp()` returns `None` and
//!     `lap()` does nothing).
//!   * `IG_PREFILL_HOST_PROF=1` arms the probe. Any other value is refused
//!     loudly at the first read (never silently treated as off), the same
//!     rule the engine's other measurement switches follow.
//!   * `IG_PREFILL_STAGE_PROFILE=1` (the section/stage instrument in
//!     [`crate::prefill_stage`]) IMPLIES this probe, so one measurement run
//!     needs one env var: the stage lease asks for the device-side split and
//!     the host-side TSV at once, and a prefill section measured without the
//!     host segments would have to be run twice on the same cell. The exact
//!     interaction (`resolve_armed` is the whole rule, and it is unit-tested):
//!       - own switch unset / empty: armed exactly when the stage switch is
//!         armed. An explicit `IG_PREFILL_HOST_PROF=0` does NOT veto the stage
//!         switch -- the stage switch is the run selector for the whole
//!         measurement, and its contract is "one line per section, one TSV per
//!         rank", not "stage lines only";
//!       - own switch `1`: armed, whatever the stage switch says;
//!       - own switch invalid: refused by name at the first read, before the
//!         stage switch is even consulted;
//!       - stage switch invalid (and own not armed): the stage latch's own
//!         named refusal is surfaced here, never read as off (the engine's
//!         stage latch refuses the run anyway);
//!       - both unset: off, byte for byte as before (one cached `bool`).
//!     Armed through the stage switch, the probe prints one
//!     `HOST_PROF_IMPLIED` line at the first read so a lease log states why
//!     the TSV appeared, and the rest of the run is identical to an own-switch
//!     run.
//!   * Armed runs add host-only clock reads. No kernel, no copy, no upload
//!     order, no computation changes; a run with the switch armed must produce
//!     the same ids as one with it unset.
//!   * One file per rank, written when the driver's prefill section ends
//!     (before decode): `${IG_PREFILL_HOST_PROF_OUT:-/tmp/ig_prefill_host_prof.tsv}`
//!     with `.rank<N>` appended, or `{rank}` substituted when the base contains
//!     that placeholder (see [`out_path`]). The 8 DP ranks are 8 processes on
//!     one node, so a bare shared path would clobber.
//!
//! TSV columns: `segment  sum_ms  calls  pct`, one row per segment in the
//! fixed [`SEG_NAMES`] order, then one row per [`SUB_NAMES`] sub-segment, then
//! `TOTAL` (the sum of the eight top-level segments), the reference row
//! `ref_forward_call` (the wall of one batch forward, which *contains*
//! S2/S3/S4/S5/S6/S8 and is therefore not additive) and `prefill_wall` (the
//! driver's `prefill_ms`, the `pct` denominator). `pct` is
//! `100 * sum_ms / prefill_wall`; the gap between `TOTAL.pct` and 100 is the
//! part of the prefill wall no segment owns, which is itself a result.
//!
//! Sub-segments (the `s2a..s2f` rows). The first measurement round pinned
//! 10296.9 ms of the 10734.8 ms prefill wall on `s2_attn_host` alone, which is
//! more wall than the device is busy inside that segment, so the question moved
//! from "which of the eight segments" to "which part of the attention host
//! path". The six sub-segments tile `phase_a` (`real/dsv4.rs`, the body of the
//! `hp_attn` bracket) **disjointly**: prologue, projection chain, the tokloop's
//! batch-path dispatch, the tokloop's per-token fallback dispatch, the back half
//! plus ffn, and the dispatch/seam tail. Their sum is therefore an independent
//! estimate of how much of `s2_attn_host` is attributed: a large `s2` with a
//! small sub-sum means the cost sits outside every sub-span (a graph replay
//! never runs the span body, and a capture runs it inside the wrapper).
//! `TOTAL` deliberately keeps summing the eight top-level segments only, so the
//! sub rows can never be double counted into the prefill budget.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The arming switch.
pub const SWITCH: &str = "IG_PREFILL_HOST_PROF";
/// The witness line printed once when the probe is armed by the stage switch
/// instead of its own ([`SWITCH`]).
pub const IMPLIED_LINE: &str = "HOST_PROF_IMPLIED";
/// Overrides the output base path.
pub const OUT_ENV: &str = "IG_PREFILL_HOST_PROF_OUT";
/// Output base path when [`OUT_ENV`] is unset or empty.
pub const DEFAULT_OUT: &str = "/tmp/ig_prefill_host_prof.tsv";
/// TSV header, exactly the declared column order.
pub const TSV_HEADER: &str = "segment\tsum_ms\tcalls\tpct";

/// Driver host work around one `forward_dp_batch_states` call: the per-call
/// preparation (`dp_prefill_bound_rows` / `bound_r` / chunk token staging) plus
/// the post-call logits retrieval and `argmax`. Disjoint from the forward
/// itself; two spans per call land in the same accumulator.
pub const S1_DRIVER: usize = 0;
/// Per-layer attention host preparation: the whole `layer_a` bracket (page
/// tables, descriptor build/upload, FMHA entry). On the monolithic hook lane
/// this is attention only.
pub const S2_ATTN: usize = 1;
/// Per-layer MoE pre-hook, inside the DeepEP device hook: device switch, input
/// pack, selection upload, dispatch issue and the dispatch-complete wait.
pub const S3_MOE_PRE: usize = 2;
/// Per-layer MoE expert chain, inside the same hook: receive unpack, id remap
/// and the local expert launches (plus the legacy lane's D2H waits). With
/// `IG_BATCH_COMBINE_PRENOTIFY=1` the pre-issued combine notify also lands
/// here.
pub const S4_MOE_EXPERT: usize = 3;
/// Per-layer MoE post half, inside the same hook: row-out pack, the
/// row-out/combine event waits, the combine launch and the unpack into the
/// hook's output view.
pub const S5_MOE_POST: usize = 4;
/// Epilogue output head (`batch_head_tail`): the batched head, or the per-seq
/// head plus `read_logits_out` (which contains the logits D2H sync).
pub const S6_HEAD_TAIL: usize = 5;
/// The driver's final prefill drain (`ig_kernels::sync()` right before
/// `prefill_ms` is read): a large value here means the host outran the device.
pub const S7_PREFILL_SYNC: usize = 6;
/// Engine prologue inside the forward, outside the layer loop:
/// `phase_prologue` + `block_prologue` (row plan, KV slots, block state).
pub const S8_ENGINE_PROLOGUE: usize = 7;

/// Number of accumulated segments.
pub const N_SEGS: usize = 8;

/// Segment names, in TSV row order. Index == the `S*` constant above.
pub const SEG_NAMES: [&str; N_SEGS] = [
    "s1_driver_host",
    "s2_attn_host",
    "s3_moe_pre",
    "s4_moe_expert",
    "s5_moe_post",
    "s6_head_tail",
    "s7_prefill_sync",
    "s8_engine_prologue",
];

/// Reference row: one batch forward call wall (contains S2..S6 and S8).
pub const REF_FORWARD_NAME: &str = "ref_forward_call";
/// Sum-of-segments row.
pub const TOTAL_NAME: &str = "TOTAL";
/// The driver's prefill wall row and `pct` denominator.
pub const WALL_NAME: &str = "prefill_wall";

/// Sub-segment of [`S2_ATTN`]: the `phase_a` prologue up to the graph/span
/// dispatch -- the comp A-side ensure, the decode-batch descriptor build and its
/// H2D, the fusion-lane decisions and the graph-cache lookup. Only the H2D can
/// block here, and only on the decode-batch lane.
pub const S2A_PREP: usize = 0;
/// Sub-segment of [`S2_ATTN`]: the attention front half of the span -- the
/// hc-pre batch GEMM group, `attn_norm`, the q/kv/compressor/indexer
/// projections. Holds the lane's only front-half D2H (the indexer `q`/`w` host
/// mirrors, armed only when an indexer gate is open).
pub const S2B_FRONT: usize = 1;
/// Sub-segment of [`S2_ATTN`]: the tokloop block with the per-token fallback
/// runs removed -- Phase A (block-wide qrot/rope), the batch-path runs (B0 kv
/// stage, B1 comp/idx step, B2 batched attention, B3 ring push) and the part of
/// the block outside any run. Phase C (the block-wide un-rope) is outside that
/// block and therefore lands in [`S2E_BACK_FFN`].
pub const S2C_TOKLOOP_BATCH: usize = 2;
/// Sub-segment of [`S2_ATTN`]: the tokloop's per-token fallback runs, i.e. the
/// runs whose indexer gate is open. This is the only sub-span that pays the
/// host `allowed` mask H2D write plus D2H read per token, and the per-emit
/// indexer host resync.
pub const S2D_TOKLOOP_TOKEN: usize = 3;
/// Sub-segment of [`S2_ATTN`]: everything from the end of the tokloop block to
/// the end of the span -- Phase C (block-wide un-rope), the attention back half
/// (o-projection plus its grouped-MMQ index uploads), hc-pre for the ffn,
/// `ffn_norm` and the router GEMM.
pub const S2E_BACK_FFN: usize = 4;
/// Sub-segment of [`S2_ATTN`]: everything after the span body -- the graph
/// capture/instantiate/replay wrapper, the route seam (the device hash-topk, or
/// the host seam's D2H issue), the shared-expert GEMMs, the seam harvest and the
/// layer-tail bookkeeping.
pub const S2F_TAIL: usize = 5;

/// Number of accumulated sub-segments of [`S2_ATTN`].
pub const N_SUBS: usize = 6;

/// Sub-segment names, in TSV row order. Index == the `S2*` constant above.
pub const SUB_NAMES: [&str; N_SUBS] = [
    "s2a_attn_prep",
    "s2b_attn_front",
    "s2c_tokloop_batch",
    "s2d_tokloop_token",
    "s2e_attn_back_ffn",
    "s2f_dispatch_tail",
];

/// Pure switch parse (the env read is split out so the semantics are
/// unit-testable without touching the process environment). `None` / empty /
/// `0` / `false` is off; `1` is on; anything else is refused by name.
pub fn parse_switch(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("false") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{SWITCH}_REFUSED: {SWITCH}={other:?} is not a boolean (unset/empty/0/false keeps \
             the probe off, 1 arms it); refusing instead of guessing whether a measurement run \
             is being asked for"
        )),
    }
}

/// Why (and whether) the probe is armed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Armed {
    /// Both switches off (or unset): the shipped path byte for byte.
    Off,
    /// The probe's own switch ([`SWITCH`]) is 1.
    Own,
    /// The stage switch ([`crate::prefill_stage::PREFILL_STAGE_SWITCH`]) is 1
    /// and the probe's own switch did not arm or refuse it: the probe is
    /// implied, exactly like an own-switch run from the first counter on.
    Stage,
}

impl Armed {
    /// Whether the driver should reset, bracket, write the TSV and print the
    /// witness line. This is the whole "only when armed" rule.
    pub fn is_on(self) -> bool {
        !matches!(self, Armed::Off)
    }
}

/// The pure resolution of the two switches, split out so the interaction is
/// unit-testable without touching the process environment. The rule, in order:
///
/// 1. the probe's own switch is parsed first and is authoritative: 1 arms it
///    ([`Armed::Own`]) whatever the stage switch says; 0/false/unset/empty do
///    not arm it here, and anything else is refused by name;
/// 2. only then is the stage switch consulted: 1 implies the probe
///    ([`Armed::Stage`]) -- an explicit 0 on the own switch does not veto it;
///    0/false/unset/empty leaves it off, and anything else is refused by name
///    (the stage latch refuses the same run anyway, so the refusal is reported
///    rather than hidden).
pub fn resolve_armed(own: Option<&str>, stage: Option<&str>) -> Result<Armed, String> {
    if parse_switch(own)? {
        return Ok(Armed::Own);
    }
    let stage_on = crate::prefill_stage::parse_switch(stage)?;
    Ok(if stage_on { Armed::Stage } else { Armed::Off })
}

/// The cached arming bit. The environment is read exactly once per process;
/// an invalid value panics at that first read (fail loud, never silently off).
/// An arm through the stage switch is announced once ([`IMPLIED_LINE`]) so a
/// lease log can tell why a TSV appeared without [`SWITCH`] being set.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let own = std::env::var(SWITCH).ok();
        let stage = std::env::var(crate::prefill_stage::PREFILL_STAGE_SWITCH).ok();
        match resolve_armed(own.as_deref(), stage.as_deref()) {
            Ok(Armed::Off) => false,
            Ok(Armed::Own) => true,
            Ok(Armed::Stage) => {
                eprintln!(
                    "ds: {IMPLIED_LINE} switch={}=1 host_prof={SWITCH} out_base={} (the stage switch implies the host probe: no second env is needed and {SWITCH}=0 does not veto it; the per-rank TSV and the HOST_PROF witness line below belong to this stage run; set {SWITCH}=1 alone to run the probe without the stage lines)",
                    crate::prefill_stage::PREFILL_STAGE_SWITCH,
                    out_base()
                );
                true
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// One `Instant` when armed, `None` when off. The off path is a cached bool
/// test and a branch: no clock is read and nothing is allocated, which is what
/// keeps the default run byte for byte.
#[inline]
pub fn stamp() -> Option<Instant> {
    if on() {
        Some(Instant::now())
    } else {
        None
    }
}

/// Close one segment span. `None` (the off path) does nothing at all.
#[inline]
pub fn lap(seg: usize, t0: Option<Instant>) {
    if let Some(t0) = t0 {
        add(seg, t0.elapsed());
    }
}

/// Close the reference forward-call span.
#[inline]
pub fn lap_forward(t0: Option<Instant>) {
    if let Some(t0) = t0 {
        note_forward(t0.elapsed());
    }
}

fn to_ns(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

// The counters are process-global (one process == one rank on this lane) and
// atomic so a probe never claims a lock. `Relaxed` is enough: the TSV is read
// after the prefill section, from the same process.
static SEG_NS: [AtomicU64; N_SEGS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static SEG_CALLS: [AtomicU64; N_SEGS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static REF_FORWARD_NS: AtomicU64 = AtomicU64::new(0);
static REF_FORWARD_CALLS: AtomicU64 = AtomicU64::new(0);
static WALL_NS: AtomicU64 = AtomicU64::new(0);

// The sub-segment counters of `S2_ATTN`, same discipline as the eight above:
// process-global, atomic, and separate from them so `TOTAL` stays the sum of the
// top-level segments only.
static SUB_NS: [AtomicU64; N_SUBS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static SUB_CALLS: [AtomicU64; N_SUBS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
// Largest single span per sub-segment. The sums cannot tell a per-layer cost
// from a one-time first-touch of the same total, and the first prefill forward
// of a shape is exactly where one-time work lands, so the witness line reports
// the worst call beside the sums.
static SUB_MAX_NS: [AtomicU64; N_SUBS] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Accumulate one completed segment span. Out-of-range indices are ignored so a
/// probe can never panic a run.
pub fn add(seg: usize, d: Duration) {
    if seg < N_SEGS {
        SEG_NS[seg].fetch_add(to_ns(d), Ordering::Relaxed);
        SEG_CALLS[seg].fetch_add(1, Ordering::Relaxed);
    }
}

/// Accumulate one completed [`S2_ATTN`] sub-segment span. Out-of-range indices
/// are ignored, same rule as [`add`].
pub fn add_sub(sub: usize, d: Duration) {
    if sub < N_SUBS {
        let ns = to_ns(d);
        SUB_NS[sub].fetch_add(ns, Ordering::Relaxed);
        SUB_CALLS[sub].fetch_add(1, Ordering::Relaxed);
        SUB_MAX_NS[sub].fetch_max(ns, Ordering::Relaxed);
    }
}

/// Close one sub-segment span. `None` (the off path) does nothing at all.
#[inline]
pub fn lap_sub(sub: usize, t0: Option<Instant>) {
    if let Some(t0) = t0 {
        add_sub(sub, t0.elapsed());
    }
}

/// Accumulate one completed reference forward span.
pub fn note_forward(d: Duration) {
    REF_FORWARD_NS.fetch_add(to_ns(d), Ordering::Relaxed);
    REF_FORWARD_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// Record the measured prefill wall, i.e. the `pct` denominator. The driver
/// calls this right before [`flush_armed`] with the same number it prints.
pub fn set_wall_ms(ms: f64) {
    let ns = if ms.is_finite() && ms > 0.0 { ms * 1e6 } else { 0.0 };
    WALL_NS.store(ns as u64, Ordering::Relaxed);
}

/// Clear every counter (unit tests; the driver never calls it).
pub fn reset() {
    for (ns, calls) in SEG_NS.iter().zip(SEG_CALLS.iter()) {
        ns.store(0, Ordering::Relaxed);
        calls.store(0, Ordering::Relaxed);
    }
    for ((ns, calls), max) in SUB_NS.iter().zip(SUB_CALLS.iter()).zip(SUB_MAX_NS.iter()) {
        ns.store(0, Ordering::Relaxed);
        calls.store(0, Ordering::Relaxed);
        max.store(0, Ordering::Relaxed);
    }
    REF_FORWARD_NS.store(0, Ordering::Relaxed);
    REF_FORWARD_CALLS.store(0, Ordering::Relaxed);
    WALL_NS.store(0, Ordering::Relaxed);
}

/// One immutable read of all counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// Per-segment accumulated nanoseconds, indexed like [`SEG_NAMES`].
    pub seg_ns: [u64; N_SEGS],
    /// Per-segment completed spans.
    pub seg_calls: [u64; N_SEGS],
    /// Per-sub-segment accumulated nanoseconds, indexed like [`SUB_NAMES`].
    /// These are *inside* [`S2_ATTN`] and are never added to [`Self::total_ns`].
    pub sub_ns: [u64; N_SUBS],
    /// Per-sub-segment completed spans.
    pub sub_calls: [u64; N_SUBS],
    /// Largest single span per sub-segment (0 = no span).
    pub sub_max_ns: [u64; N_SUBS],
    /// Accumulated reference forward-call nanoseconds.
    pub ref_forward_ns: u64,
    /// Number of reference forward calls.
    pub ref_forward_calls: u64,
    /// The measured prefill wall in nanoseconds (0 = not recorded).
    pub wall_ns: u64,
}

/// One TSV row.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// Segment (or reference) name.
    pub name: &'static str,
    /// Accumulated wall time, milliseconds.
    pub sum_ms: f64,
    /// Completed spans.
    pub calls: u64,
    /// `100 * sum_ms / pct denominator`.
    pub pct: f64,
}

fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn pct_of(ns: u64, denom: u64) -> f64 {
    if denom == 0 {
        0.0
    } else {
        ns as f64 * 100.0 / denom as f64
    }
}

impl Snapshot {
    /// Read the process-global counters.
    pub fn take() -> Self {
        let mut seg_ns = [0u64; N_SEGS];
        let mut seg_calls = [0u64; N_SEGS];
        for (i, (ns, calls)) in SEG_NS.iter().zip(SEG_CALLS.iter()).enumerate() {
            seg_ns[i] = ns.load(Ordering::Relaxed);
            seg_calls[i] = calls.load(Ordering::Relaxed);
        }
        let mut sub_ns = [0u64; N_SUBS];
        let mut sub_calls = [0u64; N_SUBS];
        let mut sub_max_ns = [0u64; N_SUBS];
        for (i, ((ns, calls), max)) in SUB_NS
            .iter()
            .zip(SUB_CALLS.iter())
            .zip(SUB_MAX_NS.iter())
            .enumerate()
        {
            sub_ns[i] = ns.load(Ordering::Relaxed);
            sub_calls[i] = calls.load(Ordering::Relaxed);
            sub_max_ns[i] = max.load(Ordering::Relaxed);
        }
        Snapshot {
            seg_ns,
            seg_calls,
            sub_ns,
            sub_calls,
            sub_max_ns,
            ref_forward_ns: REF_FORWARD_NS.load(Ordering::Relaxed),
            ref_forward_calls: REF_FORWARD_CALLS.load(Ordering::Relaxed),
            wall_ns: WALL_NS.load(Ordering::Relaxed),
        }
    }

    /// Sum of the segment accumulators.
    pub fn total_ns(&self) -> u64 {
        self.seg_ns.iter().sum()
    }

    /// Sum of the sub-segment accumulators. Deliberately excluded from
    /// [`Self::total_ns`]: these rows are a decomposition of `S2_ATTN`, so
    /// adding them to the top-level sum would count attention twice.
    pub fn sub_total_ns(&self) -> u64 {
        self.sub_ns.iter().sum()
    }

    /// The `pct` denominator: the recorded prefill wall, or the segment sum when
    /// no wall was recorded (the unit-test shape).
    pub fn denom_ns(&self) -> u64 {
        if self.wall_ns > 0 {
            self.wall_ns
        } else {
            self.total_ns()
        }
    }

    /// The TSV rows in the declared order: one per segment, one per `S2_ATTN`
    /// sub-segment, `TOTAL`, the reference forward call, then the prefill wall.
    pub fn rows(&self) -> Vec<Row> {
        let denom = self.denom_ns();
        let mut out: Vec<Row> = SEG_NAMES
            .iter()
            .copied()
            .enumerate()
            .map(|(i, name)| Row {
                name,
                sum_ms: ns_to_ms(self.seg_ns[i]),
                calls: self.seg_calls[i],
                pct: pct_of(self.seg_ns[i], denom),
            })
            .collect();
        out.extend(
            SUB_NAMES
                .iter()
                .copied()
                .enumerate()
                .map(|(i, name)| Row {
                    name,
                    sum_ms: ns_to_ms(self.sub_ns[i]),
                    calls: self.sub_calls[i],
                    pct: pct_of(self.sub_ns[i], denom),
                }),
        );
        out.push(Row {
            name: TOTAL_NAME,
            sum_ms: ns_to_ms(self.total_ns()),
            calls: self.seg_calls.iter().sum(),
            pct: pct_of(self.total_ns(), denom),
        });
        out.push(Row {
            name: REF_FORWARD_NAME,
            sum_ms: ns_to_ms(self.ref_forward_ns),
            calls: self.ref_forward_calls,
            pct: pct_of(self.ref_forward_ns, denom),
        });
        out.push(Row {
            name: WALL_NAME,
            sum_ms: ns_to_ms(self.wall_ns),
            calls: u64::from(self.wall_ns > 0),
            pct: if self.wall_ns > 0 { 100.0 } else { 0.0 },
        });
        out
    }

    /// The TSV document (header plus rows, trailing newline).
    pub fn tsv(&self) -> String {
        use std::fmt::Write as _;
        let mut s = String::from(TSV_HEADER);
        s.push('\n');
        for r in self.rows() {
            // Every field is written from a fixed-arity format, so the column
            // order can never drift with a name change.
            let _ = writeln!(s, "{}\t{:.3}\t{}\t{:.3}", r.name, r.sum_ms, r.calls, r.pct);
        }
        s
    }

    /// One operator-facing line: where the file went, the wall it is measured
    /// against, how much of the wall the segments own, the three largest
    /// segments by wall time and the largest `S2_ATTN` sub-segment (the one the
    /// follow-up decision reads first).
    pub fn witness(&self, path: &std::path::Path) -> String {
        use std::fmt::Write as _;
        let mut segs: Vec<(usize, u64)> = self.seg_ns.iter().copied().enumerate().collect();
        segs.sort_by_key(|&(_, ns)| std::cmp::Reverse(ns));
        let top: Vec<String> = segs
            .iter()
            .take(3)
            .map(|&(i, ns)| format!("{}={:.3}", SEG_NAMES[i], ns_to_ms(ns)))
            .collect();
        let mut subs: Vec<(usize, u64)> = self.sub_ns.iter().copied().enumerate().collect();
        subs.sort_by_key(|&(_, ns)| std::cmp::Reverse(ns));
        let top_sub = match subs.first() {
            Some(&(i, ns)) if ns > 0 => format!("{}={:.3}", SUB_NAMES[i], ns_to_ms(ns)),
            _ => "none".to_string(),
        };
        let mut worst: Vec<(usize, u64)> = self.sub_max_ns.iter().copied().enumerate().collect();
        worst.sort_by_key(|&(_, ns)| std::cmp::Reverse(ns));
        let worst_sub = match worst.first() {
            Some(&(i, ns)) if ns > 0 => format!("{}={:.3}", SUB_NAMES[i], ns_to_ms(ns)),
            _ => "none".to_string(),
        };
        let mut s = String::new();
        let _ = write!(
            s,
            "HOST_PROF wrote={} wall_ms={:.3} covered_ms={:.3} covered_pct={:.3} sub_ms={:.3} \
             forward_calls={} top3={} top_sub={} worst_sub={}",
            path.display(),
            ns_to_ms(self.wall_ns),
            ns_to_ms(self.total_ns()),
            pct_of(self.total_ns(), self.denom_ns()),
            ns_to_ms(self.sub_total_ns()),
            self.ref_forward_calls,
            top.join(","),
            top_sub,
            worst_sub
        );
        s
    }
}

/// Substitute the per-rank output path. A base containing `{rank}` is
/// substituted; any other base gets `.rank<N>` appended, so the 8 DP rank
/// processes never write to the same file.
pub fn out_path(base: &str, rank: u32) -> String {
    if base.contains("{rank}") {
        base.replace("{rank}", &rank.to_string())
    } else {
        format!("{base}.rank{rank}")
    }
}

/// The output base path: [`OUT_ENV`] when set and non-empty, else
/// [`DEFAULT_OUT`].
pub fn out_base() -> String {
    std::env::var(OUT_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_OUT.to_string())
}

/// Write the TSV when armed. The gating is a parameter so the off path can be
/// pinned by a unit test without touching the process environment: an unarmed
/// call never creates, truncates or writes the file.
pub fn flush_if_armed(
    armed: bool,
    path: &std::path::Path,
    snap: &Snapshot,
) -> std::io::Result<bool> {
    if !armed {
        return Ok(false);
    }
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir)?;
        }
    }
    std::fs::write(path, snap.tsv())?;
    Ok(true)
}

/// [`flush_if_armed`] against the process-global counters and the cached
/// arming bit: the call the driver makes once the prefill section ends.
pub fn flush_armed(path: &std::path::Path) -> std::io::Result<bool> {
    flush_if_armed(on(), path, &Snapshot::take())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_defaults_off() {
        assert_eq!(parse_switch(None), Ok(false));
        assert_eq!(parse_switch(Some("")), Ok(false));
        assert_eq!(parse_switch(Some("  ")), Ok(false));
        assert_eq!(parse_switch(Some("0")), Ok(false));
        assert_eq!(parse_switch(Some("false")), Ok(false));
        assert_eq!(parse_switch(Some(" false ")), Ok(false));
    }

    #[test]
    fn switch_arms_only_on_one() {
        assert_eq!(parse_switch(Some("1")), Ok(true));
        assert_eq!(parse_switch(Some(" 1 ")), Ok(true));
    }

    #[test]
    fn switch_refuses_anything_else() {
        for bad in ["true", "2", "-1", "yes", "on", "01", "1.0"] {
            let e = parse_switch(Some(bad)).expect_err(bad);
            assert!(
                e.contains("IG_PREFILL_HOST_PROF_REFUSED"),
                "refusal must name the switch: {e}"
            );
            assert!(
                e.contains(&format!("{bad:?}")),
                "refusal must quote the offending value: {e}"
            );
        }
    }

    #[test]
    fn the_stage_switch_implies_the_probe_and_nothing_else() {
        // The whole interaction, one row per combination: the own switch is
        // authoritative when it arms, the stage switch implies the probe
        // otherwise, and an explicit 0 does not veto the implication.
        assert_eq!(resolve_armed(None, None), Ok(Armed::Off));
        assert_eq!(resolve_armed(Some(""), Some("")), Ok(Armed::Off));
        assert_eq!(resolve_armed(Some("0"), None), Ok(Armed::Off));
        assert_eq!(resolve_armed(Some("false"), None), Ok(Armed::Off));
        assert_eq!(resolve_armed(None, Some("0")), Ok(Armed::Off));
        assert_eq!(resolve_armed(None, Some("1")), Ok(Armed::Stage));
        assert_eq!(resolve_armed(Some(""), Some("1")), Ok(Armed::Stage));
        // No veto: a stage run is one measurement, so the stage switch wins
        // over an explicit 0 on the probe's own switch.
        assert_eq!(resolve_armed(Some("0"), Some("1")), Ok(Armed::Stage));
        assert_eq!(resolve_armed(Some("1"), None), Ok(Armed::Own));
        assert_eq!(resolve_armed(Some("1"), Some("0")), Ok(Armed::Own));
        assert_eq!(resolve_armed(Some("1"), Some("1")), Ok(Armed::Own));
        // "Armed" is exactly the driver's reset/bracket/flush/witness gate:
        // only a non-Off resolution may write the per-rank TSV, and the
        // unarmed flush of the same value creates no file at all.
        assert!(!Armed::Off.is_on());
        assert!(Armed::Own.is_on());
        assert!(Armed::Stage.is_on());
        let dir = std::env::temp_dir().join(format!("ig-host-prof-implied-{}", std::process::id()));
        let path = dir.join("never.tsv");
        let snap = Snapshot::default();
        assert_eq!(flush_if_armed(Armed::Off.is_on(), &path, &snap).ok(), Some(false));
        assert!(!path.exists(), "an unarmed probe must request no TSV and no witness");
        assert!(!dir.exists(), "an unarmed probe must not even create the directory");
    }

    #[test]
    fn an_invalid_stage_switch_is_refused_only_when_the_own_switch_is_off() {
        // The own switch is parsed first: when it arms, the stage value is not
        // consulted (its own latch refuses the run); when it does not arm, the
        // stage refusal is surfaced here by name instead of reading as off.
        let e = resolve_armed(None, Some("yes")).expect_err("a bad stage value must refuse");
        assert!(
            e.contains(crate::prefill_stage::PREFILL_STAGE_REFUSED),
            "the stage refusal must be named: {e}"
        );
        assert!(e.contains(crate::prefill_stage::PREFILL_STAGE_SWITCH), "{e}");
        let e = resolve_armed(Some("0"), Some("2")).expect_err("a bad stage value must refuse");
        assert!(e.contains(crate::prefill_stage::PREFILL_STAGE_REFUSED), "{e}");
        // An own-switch refusal keeps its own name and never mentions the
        // stage switch.
        let e = resolve_armed(Some("true"), Some("1")).expect_err("a bad own value must refuse");
        assert!(e.contains("IG_PREFILL_HOST_PROF_REFUSED"), "{e}");
        // The own switch armed: the stage value is not consulted.
        assert_eq!(resolve_armed(Some("1"), Some("yes")), Ok(Armed::Own));
    }

    #[test]
    fn unarmed_lap_is_a_no_op() {
        reset();
        lap(S2_ATTN, None);
        lap_forward(None);
        // The off path is the same `None` for the sub-segments: no clock, no
        // counter, no row.
        lap_sub(S2A_PREP, None);
        lap_sub(S2D_TOKLOOP_TOKEN, None);
        let snap = Snapshot::take();
        assert_eq!(snap.total_ns(), 0);
        assert_eq!(snap.ref_forward_ns, 0);
        assert_eq!(snap.ref_forward_calls, 0);
        assert_eq!(snap.seg_calls, [0u64; N_SEGS]);
        assert_eq!(snap.sub_total_ns(), 0);
        assert_eq!(snap.sub_calls, [0u64; N_SUBS]);
    }

    #[test]
    fn accumulator_sums_ms_calls_and_pct() {
        let snap = Snapshot {
            seg_ns: [1_000_000, 2_000_000, 0, 0, 4_000_000, 0, 3_000_000, 0],
            seg_calls: [2, 1, 0, 0, 4, 0, 3, 0],
            sub_ns: [0; N_SUBS],
            sub_calls: [0; N_SUBS],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 20_000_000,
            ref_forward_calls: 1,
            wall_ns: 10_000_000,
        };
        assert_eq!(snap.total_ns(), 10_000_000);
        assert_eq!(snap.sub_total_ns(), 0);
        assert_eq!(snap.denom_ns(), 10_000_000);
        let rows = snap.rows();
        assert_eq!(rows.len(), N_SEGS + N_SUBS + 3);
        assert_eq!(rows[S2_ATTN].sum_ms, 2.0);
        assert_eq!(rows[S2_ATTN].calls, 1);
        assert_eq!(rows[S2_ATTN].pct, 20.0);
        assert_eq!(rows[S5_MOE_POST].sum_ms, 4.0);
        assert_eq!(rows[S5_MOE_POST].pct, 40.0);
        assert_eq!(rows[S1_DRIVER].calls, 2);
        // The six sub-segments sit between the segments and TOTAL.
        assert_eq!(rows[N_SEGS + S2A_PREP].name, SUB_NAMES[S2A_PREP]);
        assert_eq!(rows[N_SEGS + S2F_TAIL].name, SUB_NAMES[S2F_TAIL]);
        // TOTAL: sum 10 ms of a 10 ms wall, all segments present.
        assert_eq!(rows[N_SEGS + N_SUBS].name, TOTAL_NAME);
        assert_eq!(rows[N_SEGS + N_SUBS].sum_ms, 10.0);
        assert_eq!(rows[N_SEGS + N_SUBS].calls, 10);
        assert_eq!(rows[N_SEGS + N_SUBS].pct, 100.0);
        // The reference forward is 2x the wall (it contains the segments).
        assert_eq!(rows[N_SEGS + N_SUBS + 1].name, REF_FORWARD_NAME);
        assert_eq!(rows[N_SEGS + N_SUBS + 1].sum_ms, 20.0);
        assert_eq!(rows[N_SEGS + N_SUBS + 1].pct, 200.0);
        assert_eq!(rows[N_SEGS + N_SUBS + 2].name, WALL_NAME);
        assert_eq!(rows[N_SEGS + N_SUBS + 2].sum_ms, 10.0);
        assert_eq!(rows[N_SEGS + N_SUBS + 2].pct, 100.0);
    }

    #[test]
    fn pct_falls_back_to_the_segment_sum_without_a_wall() {
        let snap = Snapshot {
            seg_ns: [1_000_000, 3_000_000, 0, 0, 0, 0, 0, 0],
            seg_calls: [1, 1, 0, 0, 0, 0, 0, 0],
            sub_ns: [0; N_SUBS],
            sub_calls: [0; N_SUBS],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 0,
            ref_forward_calls: 0,
            wall_ns: 0,
        };
        assert_eq!(snap.denom_ns(), 4_000_000);
        let rows = snap.rows();
        assert_eq!(rows[S1_DRIVER].pct, 25.0);
        assert_eq!(rows[S2_ATTN].pct, 75.0);
        assert_eq!(rows[N_SEGS + N_SUBS].pct, 100.0);
        // No wall recorded: the wall row is present but empty.
        assert_eq!(rows[N_SEGS + N_SUBS + 2].sum_ms, 0.0);
        assert_eq!(rows[N_SEGS + N_SUBS + 2].calls, 0);
        assert_eq!(rows[N_SEGS + N_SUBS + 2].pct, 0.0);
    }

    #[test]
    fn empty_snapshot_never_divides_by_zero() {
        let snap = Snapshot::default();
        for r in snap.rows() {
            assert_eq!(r.pct, 0.0, "{}", r.name);
        }
    }

    #[test]
    fn tsv_column_order_and_row_order() {
        let snap = Snapshot {
            seg_ns: [1_500_000, 0, 0, 0, 0, 0, 0, 0],
            seg_calls: [3, 0, 0, 0, 0, 0, 0, 0],
            sub_ns: [0; N_SUBS],
            sub_calls: [0; N_SUBS],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 2_000_000,
            ref_forward_calls: 1,
            wall_ns: 3_000_000,
        };
        let tsv = snap.tsv();
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 1 + N_SEGS + N_SUBS + 3);
        assert_eq!(lines[0], "segment\tsum_ms\tcalls\tpct");
        // Fixed row order: the eight segments, the six sub-segments, then
        // TOTAL/ref/wall.
        for (i, name) in SEG_NAMES.iter().enumerate() {
            assert_eq!(lines[1 + i].split('\t').next(), Some(*name));
        }
        for (i, name) in SUB_NAMES.iter().enumerate() {
            assert_eq!(lines[1 + N_SEGS + i].split('\t').next(), Some(*name));
        }
        assert_eq!(lines[1 + N_SEGS + N_SUBS].split('\t').next(), Some(TOTAL_NAME));
        assert_eq!(lines[2 + N_SEGS + N_SUBS].split('\t').next(), Some(REF_FORWARD_NAME));
        assert_eq!(lines[3 + N_SEGS + N_SUBS].split('\t').next(), Some(WALL_NAME));
        // Four columns on every data row, in the declared order.
        for line in &lines[1..] {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 4, "row {line:?}");
            assert!(cols[1].parse::<f64>().is_ok(), "sum_ms {line:?}");
            assert!(cols[2].parse::<u64>().is_ok(), "calls {line:?}");
            assert!(cols[3].parse::<f64>().is_ok(), "pct {line:?}");
        }
        assert_eq!(lines[1], "s1_driver_host\t1.500\t3\t50.000");
        assert_eq!(lines[1 + N_SEGS], "s2a_attn_prep\t0.000\t0\t0.000");
        assert_eq!(lines[1 + N_SEGS + N_SUBS], "TOTAL\t1.500\t3\t50.000");
        assert_eq!(lines[2 + N_SEGS + N_SUBS], "ref_forward_call\t2.000\t1\t66.667");
        assert_eq!(lines[3 + N_SEGS + N_SUBS], "prefill_wall\t3.000\t1\t100.000");
    }

    #[test]
    fn unarmed_flush_writes_no_file() {
        let dir = std::env::temp_dir().join(format!("ig-host-prof-off-{}", std::process::id()));
        let path = dir.join("never.tsv");
        let snap = Snapshot::default();
        assert_eq!(flush_if_armed(false, &path, &snap).ok(), Some(false));
        assert!(!path.exists(), "an unarmed flush must not create the file");
        assert!(!dir.exists(), "an unarmed flush must not even create the directory");
    }

    #[test]
    fn armed_flush_writes_the_header_and_the_rows() {
        let dir = std::env::temp_dir().join(format!("ig-host-prof-on-{}", std::process::id()));
        let path = dir.join("probe.tsv");
        let snap = Snapshot {
            seg_ns: [0, 2_000_000, 0, 0, 0, 0, 0, 0],
            seg_calls: [0, 1, 0, 0, 0, 0, 0, 0],
            sub_ns: [0, 0, 0, 1_500_000, 0, 0],
            sub_calls: [0, 0, 0, 3, 0, 0],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 4_000_000,
            ref_forward_calls: 1,
            wall_ns: 4_000_000,
        };
        assert_eq!(flush_if_armed(true, &path, &snap).ok(), Some(true));
        let body = std::fs::read_to_string(&path).expect("armed flush writes the file");
        assert!(body.starts_with("segment\tsum_ms\tcalls\tpct\n"));
        assert!(body.contains("s2_attn_host\t2.000\t1\t50.000\n"));
        assert!(body.contains("s2d_tokloop_token\t1.500\t3\t37.500\n"));
        assert!(body.contains("prefill_wall\t4.000\t1\t100.000\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn witness_names_the_file_and_the_top_segments() {
        let snap = Snapshot {
            seg_ns: [0, 5_000_000, 0, 0, 9_000_000, 0, 1_000_000, 0],
            seg_calls: [0, 1, 0, 0, 1, 0, 1, 0],
            sub_ns: [0, 0, 0, 4_000_000, 1_000_000, 0],
            sub_calls: [0, 0, 0, 1, 1, 0],
            // One call of the projection row dominates its own sum: the shape
            // that says "a single first-touch", not a per-layer cost.
            sub_max_ns: [0, 3_500_000, 0, 4_000_000, 1_000_000, 0],
            ref_forward_ns: 20_000_000,
            ref_forward_calls: 1,
            wall_ns: 20_000_000,
        };
        let line = snap.witness(std::path::Path::new("/tmp/x.tsv.rank3"));
        assert!(line.contains("wrote=/tmp/x.tsv.rank3"), "{line}");
        assert!(line.contains("wall_ms=20.000"), "{line}");
        assert!(line.contains("covered_ms=15.000"), "{line}");
        assert!(line.contains("covered_pct=75.000"), "{line}");
        assert!(line.contains("sub_ms=5.000"), "{line}");
        assert!(line.contains("forward_calls=1"), "{line}");
        // Largest first.
        assert!(line.contains("top3=s5_moe_post=9.000,s2_attn_host=5.000,s7_prefill_sync=1.000"), "{line}");
        // The sub-summary names the largest sub-segment.
        assert!(line.contains("top_sub=s2d_tokloop_token=4.000"), "{line}");
        // ... and the largest single call, which distinguishes a per-layer cost
        // from a one-time first-touch of the same per-segment sum.
        assert!(line.contains("worst_sub=s2d_tokloop_token=4.000"), "{line}");
        assert!(line.contains("sub_ms=5.000"), "{line}");
    }

    #[test]
    fn worst_sub_is_none_without_armed_spans() {
        let snap = Snapshot {
            seg_ns: [1_000_000, 0, 0, 0, 0, 0, 0, 0],
            seg_calls: [1, 0, 0, 0, 0, 0, 0, 0],
            sub_ns: [0; N_SUBS],
            sub_calls: [0; N_SUBS],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 0,
            ref_forward_calls: 0,
            wall_ns: 2_000_000,
        };
        let line = snap.witness(std::path::Path::new("/tmp/y.tsv.rank1"));
        assert!(line.contains("sub_ms=0.000"), "{line}");
        assert!(line.contains("top_sub=none"), "{line}");
        assert!(line.contains("worst_sub=none"), "{line}");
    }

    #[test]
    fn sub_accumulators_stay_out_of_the_total() {
        // The sub rows decompose S2_ATTN; adding them to TOTAL would count
        // attention twice, so total_ns must ignore them and TOTAL must not move.
        let snap = Snapshot {
            seg_ns: [0, 8_000_000, 0, 0, 0, 0, 0, 0],
            seg_calls: [0, 43, 0, 0, 0, 0, 0, 0],
            sub_ns: [200_000, 1_000_000, 0, 6_000_000, 700_000, 100_000],
            sub_calls: [43, 43, 0, 43, 43, 43],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 9_000_000,
            ref_forward_calls: 1,
            wall_ns: 10_000_000,
        };
        assert_eq!(snap.total_ns(), 8_000_000);
        assert_eq!(snap.sub_total_ns(), 8_000_000);
        let rows = snap.rows();
        assert_eq!(rows[N_SEGS + N_SUBS].name, TOTAL_NAME);
        assert_eq!(rows[N_SEGS + N_SUBS].sum_ms, 8.0);
        assert_eq!(rows[N_SEGS + N_SUBS].calls, 43);
        assert_eq!(rows[N_SEGS + N_SUBS].pct, 80.0);
        // Every sub row is inside s2 and carries the same wall denominator.
        let sub_sum: f64 = rows[N_SEGS..N_SEGS + N_SUBS].iter().map(|r| r.sum_ms).sum();
        assert_eq!(sub_sum, rows[S2_ATTN].sum_ms);
        for r in &rows[N_SEGS..N_SEGS + N_SUBS] {
            assert!(r.pct <= rows[S2_ATTN].pct, "{}", r.name);
        }
        assert_eq!(rows[N_SEGS + S2D_TOKLOOP_TOKEN].pct, 60.0);
        assert_eq!(rows[N_SEGS + S2D_TOKLOOP_TOKEN].calls, 43);
        // The dispatch/tail sub-row stays separate from the eight segments.
        assert_eq!(rows[N_SEGS + S2F_TAIL].sum_ms, 0.1);
    }

    #[test]
    fn sub_rows_keep_the_four_column_contract() {
        let snap = Snapshot {
            seg_ns: [0, 1_000_000, 0, 0, 0, 0, 0, 0],
            seg_calls: [0, 1, 0, 0, 0, 0, 0, 0],
            sub_ns: [0, 250_000, 0, 0, 0, 0],
            sub_calls: [0, 2, 0, 0, 0, 0],
            sub_max_ns: [0; N_SUBS],
            ref_forward_ns: 0,
            ref_forward_calls: 1,
            wall_ns: 0,
        };
        let tsv = snap.tsv();
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines[1 + N_SEGS + S2B_FRONT], "s2b_attn_front\t0.250\t2\t25.000");
        // Without a wall the sub rows fall back to the segment sum, exactly
        // like the top-level rows.
        for line in &lines[1..] {
            let cols: Vec<&str> = line.split('\t').collect();
            assert_eq!(cols.len(), 4, "row {line:?}");
            assert!(cols[1].parse::<f64>().is_ok(), "sum_ms {line:?}");
            assert!(cols[2].parse::<u64>().is_ok(), "calls {line:?}");
            assert!(cols[3].parse::<f64>().is_ok(), "pct {line:?}");
        }
    }

    #[test]
    fn add_sub_ignores_an_out_of_range_index() {
        // A probe must never panic a run: an unknown sub index accumulates
        // nothing. Out of range is a no-op, so this test touches no counter.
        add_sub(N_SUBS, Duration::from_millis(1));
        add_sub(usize::MAX, Duration::from_millis(1));
        lap_sub(N_SUBS, None);
    }

    #[test]
    fn out_path_is_per_rank() {
        assert_eq!(out_path("/tmp/p.tsv", 0), "/tmp/p.tsv.rank0");
        assert_eq!(out_path("/tmp/p.tsv", 7), "/tmp/p.tsv.rank7");
        assert_eq!(out_path("/tmp/p.{rank}.tsv", 3), "/tmp/p.3.tsv");
        // A base that already carries a rank token is left alone.
        assert_eq!(out_path("/tmp/p.rank3.tsv", 3), "/tmp/p.rank3.tsv.rank3");
    }

    #[test]
    fn default_out_base_is_the_declared_path() {
        assert_eq!(DEFAULT_OUT, "/tmp/ig_prefill_host_prof.tsv");
        // out_base() reads the environment; only the fallback shape is pinned
        // here (the armed lease runs with OUT_ENV unset).
        let base = out_base();
        assert!(!base.is_empty());
        assert!(!base.trim().is_empty());
    }
}
