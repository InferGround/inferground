//! Stage-2 round-6 (`IG_MOE_GEOM_PROBE=1`, DIAGNOSTIC ONLY, default off): pin
//! the LEGACY per-slot expert chain's geometry and byte accounting.
//!
//! Why this exists. The long cell's routed-MoE segment is ~7.0 ms/step, and the
//! legacy chain (`gather_ptrs -> moe_pair_swiglu[_geom] -> quantize_q8_k ->
//! moe_down[_geom]`, i.e. `dsv4_moe_static_v`) streams one full expert per
//! (token, slot) pair: gate|up `2 * n_ff_exp * gate_row_bytes` plus down
//! `n_embd * down_row_bytes` = 13,369,344 B at the production shape. That makes
//! the byte count `n_tok * n_used * 13,369,344` per layer, and two readings of
//! the same 7.0 ms disagree by 8x:
//!
//!   - if the chain sees `n_tok=1` and `n_used=8`: 8 pairs/layer -> 107 MB/layer
//!     -> 4.6 GB/step -> 0.66 TB/s (11% of the 6 TB/s ceiling) = "the kernel is
//!     inefficient";
//!   - if it sees `n_tok=8` (the received rows) and `n_used=8`: 64 pairs/layer
//!     -> 855 MB/layer -> 36.8 GB/step -> 5.3 TB/s (88%) = "the kernel is
//!     already at the roofline".
//!
//! Both cannot be true, and the isolation bench's tok1/tok8 cells differ by
//! exactly that factor, which is the ambiguity this probe resolves by MEASURING
//! the call the engine really makes. Pure measurement: nothing here changes a
//! number, a buffer, a launch order or a timing path.
//!
//! What is measured, per call of the chain body (one call = one MoE layer):
//!   - `n_tok` (the receive-row count the chain is handed) and `n_used`
//!     (`shape.n_expert_used`) -- host values, latched per call;
//!   - the number of DISTINCT experts the call references. It is counted on the
//!     device with the ALREADY SHIPPED `ig_moe_align` bounds kernel: for each
//!     call, `expert_bounds[e]..expert_bounds[e+1]` is the slot run of expert
//!     `e` over the in-range selected ids, so the distinct count is the number
//!     of non-empty buckets. The bounds row is staged per call on the device
//!     and folded on the host at the step end. On this lane the selection is
//!     the DeepEP device remap, whose in-range ids are the locally owned
//!     experts `gather_ptrs` resolves to non-NULL pointers, so the bounds
//!     count is the expert count the two GEMMs actually stream. (No selection
//!     readback, no per-element host loop, no new CUDA kernel.)
//!
//! Byte accounting, per call: `pairs = n_tok * n_used` and
//! `bytes_upper = pairs * expert_bytes`; `bytes_lower = distinct * expert_bytes`
//! with `expert_bytes = 2 * n_ff_exp * gate_row_bytes + n_embd *
//! down_row_bytes` (13,369,344 B at the production shape; reported in the line
//! so it can never be assumed). `bytes_lower` is a LOWER bound because one
//! expert's weights are streamed once per call regardless of how many slots
//! reference it; `bytes_upper` is what the kernel walks, one pair at a time.
//!
//! Non-perturbation contract (default off):
//!   - unset / "" / "0": no allocation, no kernel, no copy, no sync, no
//!     readback, no line; every call site pays one cached atomic load;
//!   - "1": one `ig_moe_align` (+ one 1 KiB D2D stage copy) per chain call,
//!     recorded inside the captured region like the CSR builds it mirrors, and
//!     ONE async D2H of the step's bounds rows plus ONE `sync` at the step end
//!     (outside every capture). The readback perturbs step timing, so this arm
//!     is diagnostic only and never a timing candidate;
//!   - anything else: refused by name (`MOE_GEOM_PROBE_REFUSED`) before any
//!     model or device work; never clamped, never silently off.
//!
//! CUDA-graph replay. A whole-step graph does not run the host body on replay,
//! so the per-call host latches (`n_tok`, `n_used`, `expert_bytes`) are filled
//! by the capture/eager step and reused for every replay: the graph key pins
//! the call shape, so that is exactly the geometry the recorded kernels execute.
//! The device staging is re-written by every replay at the same offsets, so the
//! bounds folded at the step end are that step's bytes, not the capture step's
//! leftovers. A step whose host body did run (eager lane, or a recapture)
//! refreshes the latches first.
//!
//! Where it is wired:
//!   - `run_routed_moe_dev_sel` and `run_routed_moe_dev_scratch` entries count
//!     the routed-MoE calls (`outer_calls`), so a lane whose routed-MoE entry
//!     exists but never reaches the legacy chain (`DS_EXPERT_DG` masked chain,
//!     native FP8 lane) reads as `calls=0 outer_calls>0`, never as "no MoE";
//!   - `dsv4_moe_static_v` counts the legacy chain calls and stages the bounds.
//!     Both the `State` entry and the caller-owned `MoeDevScratch` entry reach
//!     this one body, so the R=1 long cell and the continuous-batch short cell
//!     are measured by the same code;
//!   - `ig-ep-cli` arms it before the decode loop (after prefill, so no prefill
//!     row can enter the accounting) and flushes it once per decode step in
//!     both lanes. The short cell is therefore armed at no extra cost, but on
//!     the round-6 short arm the expert chain is the DG masked chain, so its
//!     legacy `calls` are 0; `outer_calls`/`outer_n_tok_*` still pin the
//!     geometry that lane hands its routed-MoE entry.
//!
//! Round-6 extension: the DG masked chain (the one the short arm and the R=1
//! `IG_DG_T1` arm run) is measured by the same summary line. On that chain the
//! "distinct" table is not `ig_moe_align`'s bounds row but the CSR `masked_m`
//! counts row the build step already wrote -- `counts[e] > 0` means expert `e`
//! is referenced -- so [`note_dg`] stages those rows with one 128 B D2D copy per
//! chain and the step end folds the UNION over the layer's chains into one
//! geometry call. The line's `chain=dg|legacy|mixed|none` field says which chain
//! the fields describe, and `reads_upper_sum` names the byte model that ran: the
//! legacy chain books one expert read per (token, slot) pair, the DG chain one
//! per local expert per chain. That is exactly the de-duplication the two
//! numbers must be compared on, and it is why the same probe can price both.
//!
//!   - `run_routed_moe_dg_scratch` (the `r1_lane` and `batch_scratch` DG entry)
//!     calls [`note_dg`] right after its device CSR build, per chain: the
//!     per-slot arm uses `dg.counts[slot]`, the merged arm the counts field of
//!     each chain region inside `mtab`. One D2D copy per chain, no readback, no
//!     sync -- the step end's existing single D2H also carries these rows (one
//!     copy of `n_layer * n_used * n_expert * 4` bytes, 264 KiB at the
//!     production shape, chosen at arm time so nothing is allocated inside a
//!     capture).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// The switch. Unset / "" / "0" keeps the historical lane byte for byte.
pub const MOE_GEOM_SWITCH: &str = "IG_MOE_GEOM_PROBE";

/// Per-(token, slot) expert bytes at the production shape
/// (`2 * 2048 * 2176 + 4096 * 1088`): the constant the dispute quotes. The
/// probe derives the value from the live tensors and prints it; this constant
/// exists so the unit tests pin the arithmetic to the documented number.
pub const PRODUCTION_EXPERT_BYTES: u64 = 13_369_344;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pure value contract of `IG_MOE_GEOM_PROBE` (unit-testable without a device).
///
/// `Ok(None)` = off, `Ok(Some(()))` = armed, `Err` = a value outside the
/// contract. No clamping and no silent fallback: a typo must not read as "off".
pub fn moe_geom_probe_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "MOE_GEOM_PROBE_REFUSED: {MOE_GEOM_SWITCH}={other} is not in {{0,1}} (unset/0 keeps \
             the geometry probe off and the legacy expert chain byte-identical; no clamping, no \
             silent fallback)"
        )
        .into()),
    }
}

/// Cached `IG_MOE_GEOM_PROBE` read. Latched once at process start.
fn moe_geom_probe_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(MOE_GEOM_SWITCH).ok()).clone()
}

/// Fast path for every call site: true only when the switch is armed.
///
/// The first call parses the value; a bad value fails loud there (the same
/// discipline as `IG_EXPERT_STATS`), never inside a captured graph.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match moe_geom_probe_parse(moe_geom_probe_raw().as_deref()) {
        Ok(v) => v.is_some(),
        Err(e) => panic!("{e}"),
    })
}

/// The startup line. Returns the latched switch value and prints exactly one
/// `MOE_GEOM_PROBE_ARMED` / `MOE_GEOM_PROBE_OFF` line per process.
pub fn startup() -> bool {
    static DONE: std::sync::Once = std::sync::Once::new();
    let on = on();
    DONE.call_once(|| {
        if on {
            eprintln!(
                "ds: MOE_GEOM_PROBE_ARMED switch={MOE_GEOM_SWITCH}=1 (pure measurement: the legacy \
                 per-slot expert chain latches n_tok/n_used per call and stages the existing \
                 ig_moe_align expert_bounds row on the device; ONE D2H plus ONE sync per decode \
                 step at the step end, outside every capture. Nothing is allocated, launched, \
                 copied or read back while the switch is off)"
            );
        } else {
            eprintln!(
                "ds: MOE_GEOM_PROBE_OFF switch={MOE_GEOM_SWITCH} unset (no allocation, no kernel, \
                 no copy, no sync, no readback; every call site pays one cached atomic load and \
                 the legacy expert chain is byte-identical)"
            );
        }
    });
    on
}

/// One chain call's geometry, as latched on the host while the call ran.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CallGeom {
    /// Receive-row count handed to the chain.
    pub n_tok: u32,
    /// Routed slots per token (`shape.n_expert_used`).
    pub n_used: u32,
    /// Bytes the two expert GEMMs stream for ONE expert at this shape.
    pub expert_bytes: u64,
    /// Distinct in-range expert ids referenced by this call (0 when the call
    /// could not be staged; `staged=false` names that).
    pub distinct: u32,
    /// Whether this call's distinct row was staged on the device.
    pub staged: bool,
    /// True for a DG masked chain call (distinct counted from the CSR
    /// `masked_m` counts row), false for a legacy per-slot chain call (distinct
    /// counted from the `ig_moe_align` bounds row).
    pub dg: bool,
    /// Expert-weight reads this call's launches address, i.e. the multiplier of
    /// the `bytes_upper` model: `n_tok * n_used` on the legacy per-slot chain
    /// (one read per (token, slot) pair) and `chains * n_local` on the DG masked
    /// chain (one read per local expert per chain, whatever the routing). 0 means
    /// "same as pairs" so a caller that only knows the legacy model cannot
    /// silently change the arithmetic.
    pub reads_upper: u64,
}

impl CallGeom {
    /// The `bytes_upper` multiplier: `reads_upper` when the caller named one,
    /// else the legacy `n_tok * n_used` pairs.
    pub fn upper_reads(&self) -> u64 {
        if self.reads_upper == 0 {
            self.n_tok as u64 * self.n_used as u64
        } else {
            self.reads_upper
        }
    }
}

/// Which chain the accumulated calls came from. Printed on the summary line so
/// the two readings can never be confused: the legacy per-slot chain re-reads an
/// expert once per (token, slot) pair, the DG masked chain once per local expert
/// per chain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChainKind {
    /// No chain call was folded (names the case, never a silent zero).
    #[default]
    None,
    Legacy,
    Dg,
    /// Both chains served layers in this process; the geometry fields are then
    /// the sum of the two and `calls`/`dg_calls` split them.
    Mixed,
}

impl ChainKind {
    pub fn label(self) -> &'static str {
        match self {
            ChainKind::None => "none",
            ChainKind::Legacy => "legacy",
            ChainKind::Dg => "dg",
            ChainKind::Mixed => "mixed",
        }
    }
}

/// Run-level accumulator (pure host; unit-testable without a device).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProbeAcc {
    pub steps: u64,
    pub calls: u64,
    /// DG masked chain calls folded in (`calls` counts the legacy chain; the two
    /// are disjoint).
    pub dg_calls: u64,
    pub outer_calls: u64,
    pub n_tok_sum: u64,
    pub n_tok_max: u32,
    /// 0 until the first call.
    pub n_tok_min: u32,
    pub outer_n_tok_sum: u64,
    pub outer_n_tok_max: u32,
    /// Largest `n_used` seen; `n_used_mixed` is set when two calls disagreed.
    pub n_used: u32,
    pub n_used_mixed: bool,
    pub distinct_sum: u64,
    pub distinct_max: u32,
    pub pairs_sum: u64,
    /// Sum of [`CallGeom::upper_reads`] over the calls: the expert-weight read
    /// count of the byte model that actually ran.
    pub reads_upper_sum: u64,
    pub bytes_lower: u64,
    pub bytes_upper: u64,
    pub expert_bytes: u64,
    /// Calls whose distinct row could not be staged (distinct excluded).
    pub skipped_stage: u64,
    /// Steps whose call count exceeded the host-static call capacity.
    pub overflow_steps: u64,
}

impl ProbeAcc {
    /// Fold one chain call in. `pairs = n_tok * n_used`;
    /// `bytes_lower = distinct * expert_bytes`; `bytes_upper = upper_reads *
    /// expert_bytes` (the legacy chain's `upper_reads` is `pairs`, the DG masked
    /// chain's is `chains * n_local`).
    pub fn add_call(&mut self, g: &CallGeom) {
        let first = self.calls + self.dg_calls == 0;
        if g.dg {
            self.dg_calls += 1;
        } else {
            self.calls += 1;
        }
        self.n_tok_sum = self.n_tok_sum.saturating_add(g.n_tok as u64);
        self.n_tok_max = self.n_tok_max.max(g.n_tok);
        self.n_tok_min = if first { g.n_tok } else { self.n_tok_min.min(g.n_tok) };
        if first {
            self.n_used = g.n_used;
        } else if self.n_used != g.n_used {
            self.n_used_mixed = true;
            self.n_used = self.n_used.max(g.n_used);
        }
        let pairs = g.n_tok as u64 * g.n_used as u64;
        self.pairs_sum = self.pairs_sum.saturating_add(pairs);
        self.expert_bytes = g.expert_bytes;
        let reads = g.upper_reads();
        self.reads_upper_sum = self.reads_upper_sum.saturating_add(reads);
        if g.staged {
            self.distinct_sum = self.distinct_sum.saturating_add(g.distinct as u64);
            self.distinct_max = self.distinct_max.max(g.distinct);
            self.bytes_lower = self
                .bytes_lower
                .saturating_add(g.distinct as u64 * g.expert_bytes);
        } else {
            self.skipped_stage += 1;
        }
        self.bytes_upper = self.bytes_upper.saturating_add(reads * g.expert_bytes);
    }

    /// Which chain produced the folded calls.
    pub fn chain_kind(&self) -> ChainKind {
        match (self.calls, self.dg_calls) {
            (0, 0) => ChainKind::None,
            (_, 0) => ChainKind::Legacy,
            (0, _) => ChainKind::Dg,
            _ => ChainKind::Mixed,
        }
    }

    /// Fold one routed-MoE entry call (the outer entry; no bytes).
    pub fn add_outer(&mut self, n_tok: u32) {
        self.outer_calls += 1;
        self.outer_n_tok_sum = self.outer_n_tok_sum.saturating_add(n_tok as u64);
        self.outer_n_tok_max = self.outer_n_tok_max.max(n_tok);
    }

    /// The one run-summary line.
    ///
    /// Field contract so a reader never has to guess:
    ///   * `chain=legacy|dg|mixed|none` names WHICH expert chain the geometry
    ///     fields describe; `calls` counts the legacy chain's calls (one per
    ///     layer per step), `dg_calls` the DG masked chain's calls (also one per
    ///     layer per step, its k chains folded into one call). The two counts are
    ///     disjoint and the geometry fields are the sum of both;
    ///   * `steps` = decode steps flushed, `layers` = distinct MoE layers the
    ///     chain ran;
    ///   * `outer_calls` = calls into the routed-MoE entry (`run_routed_moe_
    ///     dev_sel` / `..._dev_scratch`), which is > `calls` when another
    ///     expert chain (DG masked / native FP8) served those layers;
    ///   * `n_tok_*` / `n_used` describe the chain calls; `outer_n_tok_*` the
    ///     routed-MoE entry calls;
    ///   * `distinct_experts_*` = distinct experts one call references: the
    ///     non-empty `ig_moe_align` bounds buckets on the legacy chain, the
    ///     non-zero CSR `masked_m` counts (UNION over the layer's chains) on the
    ///     DG masked chain; summed / maxed over calls;
    ///   * `pairs_sum = sum(n_tok * n_used)`;
    ///   * `reads_upper_sum` = the expert-weight reads the byte model books:
    ///     `pairs` per call on the legacy chain (one read per pair), `chains *
    ///     n_local` per call on the DG masked chain (one read per local expert
    ///     per chain, whatever the routing);
    ///   * `bytes_lower = distinct_experts_sum * expert_bytes`,
    ///     `bytes_upper = reads_upper_sum * expert_bytes`;
    ///   * `per_step *` are the run totals divided by `steps` (integer means);
    ///   * `skipped_stage > 0` names calls whose distinct count is missing (a
    ///     receive wider than the armed slot capacity), never a silent zero;
    ///   * `distinct_source` names the device table the distinct count came
    ///     from, so a `chain=` label can never be read against the wrong table.
    pub fn summary_line(&self, rank: u32, layers: u64, staging: bool) -> String {
        let d = self.steps.max(1);
        let per = |v: u64| v / d;
        format!(
            "ds: MOE_GEOM_PROBE rank={rank} chain={} steps={} layers={layers} calls={} \
             dg_calls={} outer_calls={} n_tok_sum={} n_tok_max={} n_tok_min={} \
             outer_n_tok_sum={} outer_n_tok_max={} n_used={} n_used_mixed={} \
             distinct_experts_sum={} distinct_experts_max={} pairs_sum={} reads_upper_sum={} \
             bytes_lower={} bytes_upper={} expert_bytes={} per_step calls={} n_tok_sum={} \
             pairs_sum={} bytes_lower={} bytes_upper={} distinct_experts_sum={} skipped_stage={} \
             overflow_steps={} distinct_source={}",
            self.chain_kind().label(),
            self.steps,
            self.calls,
            self.dg_calls,
            self.outer_calls,
            self.n_tok_sum,
            self.n_tok_max,
            self.n_tok_min,
            self.outer_n_tok_sum,
            self.outer_n_tok_max,
            self.n_used,
            u8::from(self.n_used_mixed),
            self.distinct_sum,
            self.distinct_max,
            self.pairs_sum,
            self.reads_upper_sum,
            self.bytes_lower,
            self.bytes_upper,
            self.expert_bytes,
            per(self.calls),
            per(self.n_tok_sum),
            per(self.pairs_sum),
            per(self.bytes_lower),
            per(self.bytes_upper),
            per(self.distinct_sum),
            self.skipped_stage,
            self.overflow_steps,
            if staging {
                match self.chain_kind() {
                    ChainKind::Dg => {
                        "counts_nonzero (device CSR masked_m row, union over the layer's chains)"
                    }
                    ChainKind::Mixed => {
                        "mixed (legacy: ig_moe_align expert_bounds non-empty; dg: CSR masked_m \
                         nonzero)"
                    }
                    _ => "bounds_nonempty (ig_moe_align expert_bounds, one row per call)",
                }
            } else {
                "absent (no staging was armed; distinct is unavailable)"
            },
        )
    }
}

/// The armed instrument: device staging for one step's bounds rows plus the
/// host latches and the run accumulator.
pub(super) struct Probe {
    n_layer: usize,
    n_expert: usize,
    /// Largest calls per step the staging holds (one call per layer).
    call_cap: usize,
    /// Largest `n_tok * n_used` the bounds kernel is handed.
    slot_cap: usize,
    /// `(n_expert + 1) * 4` bytes per call.
    bounds_row: usize,
    /// `call_cap * bounds_row`: one bounds row per call ordinal.
    stage: ig_kernels::DeviceBuf,
    /// Pinned host mirror of `stage` (the one D2H destination per step).
    host: ig_kernels::DeviceBuf,
    /// Scratch the bounds kernel writes for the current call.
    align_bounds: ig_kernels::DeviceBuf,
    align_pairs: ig_kernels::DeviceBuf,
    align_valid: ig_kernels::DeviceBuf,
    /// Host latches of the calls of the current step; a graph replay does not
    /// re-run the host body, so the last host step's values stay valid.
    chain_geo: Vec<CallGeom>,
    chain_host_calls: usize,
    chain_latched: usize,
    /// DG masked chain staging (round-6 extension). One `n_local` u32 counts
    /// row per (layer, chain) is staged right after the CSR build that wrote it,
    /// and the whole prefix is read back with the same ONE D2H + sync the legacy
    /// rows use. `dg_row` is that row's byte width, `dg_rows_per_layer` the
    /// layer's maximum chain count (`n_expert_used`).
    dg_stage: ig_kernels::DeviceBuf,
    dg_host: ig_kernels::DeviceBuf,
    /// Bytes one chain's counts row really uses (`n_local * 4`), fixed by the
    /// first chain call.
    dg_row: usize,
    /// Byte stride between consecutive chain rows in the staging (an upper
    /// bound: the global expert count's width).
    dg_stride: usize,
    dg_rows_per_layer: usize,
    n_local: usize,
    /// Per layer: chain count and `n_tok`/`n_used`/`expert_bytes` of the DG call
    /// (host latches, valid on a replay for the same reason as `chain_geo`).
    dg_layer: Vec<DgLayerGeom>,
    /// Highest layer index latched on a host step (+1), sticky so a replay step
    /// still reads the rows the recorded copies re-staged.
    dg_hi: usize,
    /// The same two values for the step currently being accumulated, cleared by
    /// [`Probe::take`] (the legacy path's `*_host_calls` discipline).
    dg_hi_step: usize,
    dg_chains_step: Vec<u32>,
    /// Outer routed-MoE entry calls of the current step (n_tok only).
    outer_n_tok: Vec<u32>,
    outer_host_calls: usize,
    outer_latched: usize,
    /// Layers the legacy chain ran at least once (a capture-step host latch).
    layer_seen: Vec<bool>,
    layers: u64,
    acc: ProbeAcc,
}

/// Host latch of one layer's DG masked chain call: the k per-slot chains of a
/// layer fold into ONE geometry call (pairs = `n_tok * n_used`, distinct = the
/// union of the chains' non-zero CSR counts).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct DgLayerGeom {
    chains: u32,
    n_tok: u32,
    n_used: u32,
    expert_bytes: u64,
}

impl Probe {
    fn new(n_layer: usize, n_expert: usize, n_slot_cap: usize, n_chain_cap: usize) -> Res<Self> {
        let call_cap = n_layer.max(1);
        let bounds_row = (n_expert + 1) * 4;
        let stage = ig_kernels::DeviceBuf::alloc(call_cap * bounds_row)?;
        let host = ig_kernels::DeviceBuf::alloc_pinned(call_cap * bounds_row)?;
        let align_bounds = ig_kernels::DeviceBuf::alloc(bounds_row)?;
        let align_pairs = ig_kernels::DeviceBuf::alloc(n_slot_cap.max(1) * 4)?;
        let align_valid = ig_kernels::DeviceBuf::alloc(4)?;
        // The DG rows are one counts row per (layer, chain). The row's used
        // width is `n_local * 4`, which the lane only reveals at the first chain
        // call, so the staging stride is the global expert count's width (an
        // upper bound: `n_local <= n_expert` on every EP lane). That keeps the
        // allocation at arm time, before the first captured step -- a lazy
        // allocation here would land inside the capture and be refused.
        // The DG staging holds one counts row per (layer, chain), so its depth is
        // the routed slot count (a layer can issue at most one chain per slot),
        // NOT the legacy `n_tok * n_used` capacity: at the R=1 long shape that is
        // 6 rows of 1 KiB per layer instead of 48, i.e. a 264 KiB step read
        // instead of 2 MiB.
        let dg_rows_per_layer = n_chain_cap.max(1);
        let dg_stride = n_expert * 4;
        let dg_bytes = n_layer.max(1) * dg_rows_per_layer * dg_stride;
        let dg_stage = ig_kernels::DeviceBuf::alloc(dg_bytes)?;
        let dg_host = ig_kernels::DeviceBuf::alloc_pinned(dg_bytes)?;
        Ok(Probe {
            n_layer,
            n_expert,
            call_cap,
            slot_cap: n_slot_cap,
            bounds_row,
            stage,
            host,
            align_bounds,
            align_pairs,
            align_valid,
            chain_geo: vec![CallGeom::default(); call_cap],
            chain_host_calls: 0,
            chain_latched: 0,
            dg_stage,
            dg_host,
            dg_row: 0,
            dg_stride,
            dg_rows_per_layer,
            n_local: 0,
            dg_layer: vec![DgLayerGeom::default(); call_cap],
            dg_hi: 0,
            dg_hi_step: 0,
            dg_chains_step: vec![0u32; call_cap],
            outer_n_tok: vec![0u32; call_cap],
            outer_host_calls: 0,
            outer_latched: 0,
            layer_seen: vec![false; n_layer],
            layers: 0,
            acc: ProbeAcc::default(),
        })
    }

    /// Fold the step's outer-entry geometry from the latched host calls.
    fn fold_outer(&mut self, calls: usize) {
        for c in 0..calls.min(self.outer_n_tok.len()) {
            let n_tok = self.outer_n_tok[c];
            self.acc.add_outer(n_tok);
        }
    }

    /// Fold one step from the device staging plus the host latches.
    fn take(&mut self, host_step: bool) -> Res<()> {
        let chain_calls = if self.chain_host_calls > 0 {
            self.chain_host_calls
        } else {
            self.chain_latched
        };
        let outer_calls = if self.outer_host_calls > 0 {
            self.outer_host_calls
        } else {
            self.outer_latched
        };
        // DG masked chain (round-6 extension): the step's chain count comes from
        // the host latches when the host body ran, else from the sticky value a
        // replay re-executes.
        let dg_hi = if self.dg_hi_step > 0 {
            self.dg_hi_step
        } else {
            self.dg_hi
        };
        if host_step {
            // A host-executed step (eager lane, capture step, or a recapture)
            // is the authority for the host-static geometry of this graph.
            self.chain_latched = self.chain_host_calls;
            self.outer_latched = self.outer_host_calls;
            self.dg_hi = self.dg_hi.max(self.dg_hi_step);
            for il in 0..self.n_layer.min(self.dg_chains_step.len()) {
                if self.dg_chains_step[il] > 0 {
                    self.dg_layer[il].chains = self.dg_chains_step[il];
                }
            }
        }
        self.fold_outer(outer_calls);
        let staged_calls = chain_calls.min(self.call_cap);
        // Read only up to the last call whose bounds row was actually staged
        // (the rows past it hold no data for this step).
        let read_calls = self.chain_geo[..staged_calls]
            .iter()
            .rposition(|g| g.staged)
            .map_or(0, |i| i + 1);
        let dg_bytes = dg_hi.min(self.n_layer) * self.dg_rows_per_layer * self.dg_stride;
        // ONE D2H for both staging areas, ONE sync. The DG byte count is the
        // layer prefix, so the copy is 43 * k * n_local * 4 bytes at the
        // production shape (33 KiB), still dwarfed by the step's own traffic.
        let legacy_bytes = if read_calls > 0 {
            read_calls * self.bounds_row
        } else {
            0
        };
        if legacy_bytes > 0 {
            ig_kernels::d2h_async(&self.host, 0, &self.stage, 0, legacy_bytes)?;
        }
        if dg_bytes > 0 {
            ig_kernels::d2h_async(&self.dg_host, 0, &self.dg_stage, 0, dg_bytes)?;
        }
        if legacy_bytes > 0 || dg_bytes > 0 {
            ig_kernels::sync()?;
        }
        if read_calls > 0 {
            let raw = self
                .host
                .host_bytes(legacy_bytes)
                .ok_or("MOE_GEOM_PROBE_REFUSED reason=host_stage: the pinned D2H stage is not host-mapped")?;
            for c in 0..staged_calls {
                let mut g = self.chain_geo[c];
                if g.staged {
                    let row = &raw[c * self.bounds_row..(c + 1) * self.bounds_row];
                    g.distinct = count_distinct(row, self.n_expert);
                } else {
                    g.distinct = 0;
                }
                self.acc.add_call(&g);
            }
        } else {
            for g in &self.chain_geo[..staged_calls] {
                self.acc.add_call(g);
            }
        }
        if dg_bytes > 0 {
            let raw = self.dg_host.host_bytes(dg_bytes).ok_or(
                "MOE_GEOM_PROBE_REFUSED reason=host_stage_dg: the pinned DG D2H stage is not \
                 host-mapped",
            )?;
            let row = self.dg_row;
            let stride = self.dg_stride;
            let n_local = self.n_local;
            if row > 0 && n_local > 0 {
                for il in 0..dg_hi.min(self.n_layer) {
                    let latched = self.dg_layer[il];
                    let chains = latched.chains as usize;
                    if chains == 0 || chains > self.dg_rows_per_layer {
                        continue;
                    }
                    let distinct = count_dg_distinct(
                        raw,
                        il * self.dg_rows_per_layer * stride,
                        stride,
                        row,
                        chains,
                        n_local,
                    );
                    self.acc.add_call(&CallGeom {
                        n_tok: latched.n_tok,
                        n_used: latched.n_used,
                        expert_bytes: latched.expert_bytes,
                        distinct,
                        staged: true,
                        dg: true,
                        // One weight read per local expert per chain, whatever
                        // the routing -- the DG masked chain's own byte model.
                        reads_upper: (chains * n_local) as u64,
                    });
                }
            }
        }
        // Calls beyond the host-static capacity were never latched: name the
        // step instead of fabricating n_tok=0 calls.
        if chain_calls > self.call_cap {
            self.acc.overflow_steps += 1;
        }
        self.acc.steps += 1;
        self.chain_host_calls = 0;
        self.outer_host_calls = 0;
        self.dg_hi_step = 0;
        for v in self.dg_chains_step.iter_mut() {
            *v = 0;
        }
        Ok(())
    }
}

/// Number of non-empty `expert_bounds` buckets in one staged `(n_expert+1)`
/// i32 row: `bounds[e + 1] > bounds[e]` means expert `e` was referenced.
fn count_distinct(row: &[u8], n_expert: usize) -> u32 {
    let mut distinct = 0u32;
    let mut prev = 0i32;
    for e in 0..n_expert {
        let off = (e + 1) * 4;
        let Some(b) = row.get(off..off + 4) else {
            break;
        };
        let cur = i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if cur > prev {
            distinct += 1;
        }
        prev = cur;
    }
    distinct
}

/// Number of experts a DG layer's staged `masked_m` counts rows reference: an
/// expert counts once when ANY of the layer's chains reports a non-zero count
/// for it. `base` is the layer's first row inside the staged buffer, `stride` the
/// byte distance between two chain rows, `row` the used width of one row
/// (`n_local * 4`).
fn count_dg_distinct(
    raw: &[u8],
    base: usize,
    stride: usize,
    row: usize,
    chains: usize,
    n_local: usize,
) -> u32 {
    let mut distinct = 0u32;
    for e in 0..n_local {
        let off = e * 4;
        if off + 4 > row {
            break;
        }
        let mut hit = false;
        for c in 0..chains {
            let at = base + c * stride + off;
            let Some(b) = raw.get(at..at + 4) else {
                return distinct;
            };
            if i32::from_le_bytes([b[0], b[1], b[2], b[3]]) > 0 {
                hit = true;
                break;
            }
        }
        if hit {
            distinct += 1;
        }
    }
    distinct
}

fn store() -> &'static std::sync::Mutex<Option<Probe>> {
    &super::owner_ctx::owner_stores().moe_geom_probe
}

/// True once the calling lane's decode loop has begun (set by
/// [`decode_start`] right before that loop, on both the R=1 and the batch
/// lane). Before it the arm deliberately has not run yet -- the staging is
/// armed after prefill so no prefill row enters the accounting -- and a chain
/// call that finds no staging is the expected prefill state, not a defect.
/// After it, a missing staging area IS a defect and is reported by name.
static DECODE_ARMED: AtomicBool = AtomicBool::new(false);

/// Mark the start of this lane's decode phase (see [`DECODE_ARMED`]). Called by
/// the CLI immediately before the decode loop of the lane, after the prefill.
pub fn decode_start() {
    DECODE_ARMED.store(true, Ordering::Relaxed);
}

fn decode_armed() -> bool {
    DECODE_ARMED.load(Ordering::Relaxed)
}

/// The one arm argument set both decode lanes use, so the R=1 stager and the
/// batch stager can never disagree about the geometry contract.
///
/// `recv_rows` is the lane's receive-row width (the R=1 site passes
/// `State::moe_recv_rows`, the batch site the `world * max(prefill step, live
/// sequences)` width its caller-owned scratch was sized for) and `n_used` is
/// `shape.n_expert_used`. Returns `(n_layer, n_expert, n_slot_cap, n_chain_cap)`
/// where the slot cap is the largest `n_tok * n_used` this lane can hand the
/// chain and the chain cap is the most DG masked chains one layer can issue (at
/// most `n_used`). Pure host arithmetic so it is unit-testable without a device.
pub fn lane_arm_args(
    n_layer: usize,
    n_expert: usize,
    recv_rows: usize,
    n_used: usize,
) -> (usize, usize, usize, usize) {
    (
        n_layer,
        n_expert,
        recv_rows.max(1) * n_used.max(1),
        n_used.max(1),
    )
}

/// Arm the instrument, or do nothing when the switch is off.
///
/// `n_layer` is the model layer count (the staging holds one bounds row per
/// layer per step), `n_expert` the global expert count of the bounds row,
/// `n_slot_cap` the largest `n_tok * n_used` this lane can hand the chain and
/// `n_chain_cap` the routed slots per token, i.e. the most DG chains one layer
/// can issue (the depth of the DG counts staging). Both decode lanes pass the
/// values of [`lane_arm_args`], so the geometry contract is one function.
pub fn arm(
    n_layer: usize,
    n_expert: usize,
    n_slot_cap: usize,
    n_chain_cap: usize,
) -> Res<()> {
    if !on() {
        return Ok(());
    }
    if n_layer == 0 || n_expert == 0 || n_expert > 1024 || n_slot_cap == 0 || n_chain_cap == 0 {
        return Err(format!(
            "MOE_GEOM_PROBE_REFUSED reason=arm_shape n_layer={n_layer} n_expert={n_expert} \
             n_slot_cap={n_slot_cap} n_chain_cap={n_chain_cap} (the bounds row is n_expert+1 ints \
             and the align kernel caps \
             n_expert at 1024; no silent fallback)"
        )
        .into());
    }
    let p = Probe::new(n_layer, n_expert, n_slot_cap, n_chain_cap)?;
    eprintln!(
        "ds: MOE_GEOM_PROBE_STAGING layers={n_layer} n_expert={n_expert} call_cap={} \
         slot_cap={n_slot_cap} bounds_row_bytes={} stage_bytes={} dg_stage_bytes={} \
         dg_row_stride_bytes={} copies_per_step=1 syncs_per_step=1 \
         distinct_source=legacy:ig_moe_align_bounds_nonempty,dg:csr_masked_m_nonzero (one row per \
         chain call, folded on the host at the step end; the chain= label of the summary line says \
         which one ran; diagnostic only, never a timing candidate)",
        p.call_cap,
        p.bounds_row,
        p.call_cap * p.bounds_row,
        p.n_layer.max(1) * p.dg_rows_per_layer * p.dg_stride,
        p.dg_stride,
    );
    let mut g = store()
        .lock()
        .map_err(|_| "MOE_GEOM_PROBE_REFUSED reason=poisoned: the probe store lock was poisoned")?;
    *g = Some(p);
    Ok(())
}

/// Count one routed-MoE entry call (no-op unless armed). Called at the entry of
/// `run_routed_moe_dev_sel` / `run_routed_moe_dev_scratch`, before the expert
/// chain branches, so a lane served by another chain still proves it ran MoE.
pub fn note_outer(n_tok: u32) {
    if !on() {
        return;
    }
    if let Ok(mut g) = store().lock() {
        if let Some(p) = g.as_mut() {
            let ord = p.outer_host_calls;
            if let Some(slot) = p.outer_n_tok.get_mut(ord) {
                *slot = n_tok;
            }
            p.outer_host_calls += 1;
        }
    }
}

/// Count one legacy chain call and stage its `ig_moe_align` bounds row
/// (no-op unless armed). `selected` is the same `[n_slot]` i32 device array the
/// chain's `gather_ptrs` consumes; `expert_bytes` is the live per-expert byte
/// count the two GEMMs stream at this shape.
pub fn note_chain(
    il: usize,
    n_tok: u32,
    n_used: u32,
    selected: &ig_kernels::DeviceBuf,
    n_slot: u32,
    expert_bytes: u64,
) -> Res<()> {
    if !on() {
        return Ok(());
    }
    let mut g = store()
        .lock()
        .map_err(|_| "MOE_GEOM_PROBE_REFUSED reason=poisoned: the probe store lock was poisoned")?;
    let Some(p) = g.as_mut() else {
        // Prefill runs the legacy chain before the decode loop arms the probe
        // (deliberately: no prefill row may enter the accounting), so a miss
        // before `decode_start` is the expected state and prints nothing. A
        // miss after it means arm() never ran on a decode lane -- report it
        // once, by name, exactly as before.
        static ABSENT_WARNED: AtomicBool = AtomicBool::new(false);
        if decode_armed() && !ABSENT_WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "ds: MOE_GEOM_PROBE_REFUSED reason=staging_absent (the switch is on and this lane's \
                 decode loop has begun, but arm() never ran on it; the n_tok/n_used geometry is \
                 still counted, the distinct-expert and byte fields stay unavailable -- never a \
                 silent zero)"
            );
        }
        return Ok(());
    };
    let ord = p.chain_host_calls;
    if let Some(slot) = p.chain_geo.get_mut(ord) {
        let staged = n_slot as usize <= p.slot_cap;
        *slot = CallGeom {
            n_tok,
            n_used,
            expert_bytes,
            distinct: 0,
            staged,
            dg: false,
            reads_upper: 0,
        };
        if staged {
            ig_kernels::moe_align(
                selected,
                n_slot,
                p.n_expert as u32,
                &mut p.align_bounds,
                &mut p.align_pairs,
                &mut p.align_valid,
            )?;
            ig_kernels::copy_d2d_async(
                &mut p.stage,
                ord * p.bounds_row,
                &p.align_bounds,
                0,
                p.bounds_row,
            )?;
        }
        if il < p.n_layer && !p.layer_seen[il] {
            p.layer_seen[il] = true;
            p.layers += 1;
        }
    }
    p.chain_host_calls += 1;
    Ok(())
}

/// Count one DG masked chain call's geometry on the R=1 lane (no-op unless
/// armed): `n_tok` receive rows, `n_used` routed slots, and the chain's device
/// `masked_m` counts row -- the DG chain's own "distinct" table, exactly the
/// operand both masked GEMMs consume.
///
/// `counts` is one chain's `[n_local]` i32 row (the per-slot `dg.counts` slice,
/// or one merged chain's counts region inside `mtab`). The hook stages it with
/// ONE device-to-device copy -- the same 128 B row the GEMM scheduler reads -- so
/// no host readback, no sync and no new launch shape enters the captured region;
/// the whole step's prefix is folded by [`step_end`] with the SAME single
/// D2H + sync the legacy path already pays.
///
/// `slot` is the chain ordinal inside the layer (0..`n_used`): the layer's
/// distinct count is the UNION over its chains, which is the number a reader
/// must compare with the legacy chain's per-pair reads.
pub fn note_dg(
    il: usize,
    slot: usize,
    n_tok: u32,
    n_used: u32,
    counts: &ig_kernels::DeviceBuf,
    expert_bytes: u64,
) -> Res<()> {
    if !on() {
        return Ok(());
    }
    let mut g = store()
        .lock()
        .map_err(|_| "MOE_GEOM_PROBE_REFUSED reason=poisoned: the probe store lock was poisoned")?;
    let Some(p) = g.as_mut() else {
        // See `note_chain`: before the decode loop this lane has not armed yet
        // by design; only a post-`decode_start` miss is a defect.
        static ABSENT_WARNED: AtomicBool = AtomicBool::new(false);
        if decode_armed() && !ABSENT_WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "ds: MOE_GEOM_PROBE_REFUSED reason=staging_absent_dg (the switch is on and this \
                 lane's decode loop has begun, but arm() never ran on it; the DG geometry stays \
                 unavailable -- never a silent zero)"
            );
        }
        return Ok(());
    };
    if il >= p.n_layer {
        return Ok(());
    }
    if slot >= p.dg_rows_per_layer {
        // A chain beyond the armed depth would lose its geometry silently, so
        // name the shortfall once instead. The chain cap is `n_used` on both
        // lanes, so this can only fire if a future chain layout issues more
        // chains than routed slots.
        static SLOT_WARNED: AtomicBool = AtomicBool::new(false);
        if decode_armed() && !SLOT_WARNED.swap(true, Ordering::Relaxed) {
            eprintln!(
                "ds: MOE_GEOM_PROBE_DG_SLOT_SKIPPED layer={il} chain={slot} chain_cap={} (the DG \
                 staging was armed for at most `n_expert_used` chains per layer; this chain's \
                 geometry is not counted -- never a silent zero)",
                p.dg_rows_per_layer
            );
        }
        return Ok(());
    }
    let row = counts.bytes();
    if row == 0 {
        return Ok(());
    }
    if row > p.dg_stride {
        return Err(format!(
            "MOE_GEOM_PROBE_REFUSED reason=dg_counts_wide: the staged counts row is {row} B and the \
             DG staging stride is {} B (n_local cannot exceed n_expert; layer={il} chain={slot})",
            p.dg_stride
        )
        .into());
    }
    if p.dg_row == 0 {
        p.dg_row = row;
        p.n_local = row / 4;
    } else if p.dg_row != row {
        return Err(format!(
            "MOE_GEOM_PROBE_REFUSED reason=dg_counts_width_changed: the DG staging was sized for \
             {} B rows and this chain reports {row} B (no reallocation is allowed inside a capture; \
             layer={il} chain={slot})",
            p.dg_row
        )
        .into());
    }
    ig_kernels::copy_d2d_async(
        &mut p.dg_stage,
        (il * p.dg_rows_per_layer + slot) * p.dg_stride,
        counts,
        0,
        p.dg_row,
    )?;
    let chains = (slot + 1) as u32;
    if p.dg_chains_step[il] < chains {
        p.dg_chains_step[il] = chains;
    }
    p.dg_layer[il] = DgLayerGeom {
        chains: p.dg_layer[il].chains.max(chains),
        n_tok,
        n_used,
        expert_bytes,
    };
    p.dg_hi_step = p.dg_hi_step.max(il + 1);
    if !p.layer_seen[il] {
        p.layer_seen[il] = true;
        p.layers += 1;
    }
    Ok(())
}

/// Close one decode step: one D2H of the staged bounds rows, one sync, then the
/// host fold. Returns immediately when the switch is off (no device access).
pub fn step_end() -> Res<()> {
    if !on() {
        return Ok(());
    }
    let mut g = store()
        .lock()
        .map_err(|_| "MOE_GEOM_PROBE_REFUSED reason=poisoned: the probe store lock was poisoned")?;
    let Some(p) = g.as_mut() else {
        return Ok(());
    };
    let host_step = p.chain_host_calls > 0 || p.outer_host_calls > 0;
    p.take(host_step)?;
    Ok(())
}

/// The one run-summary line, or `None` when the switch is off.
pub fn summary(rank: u32) -> Option<String> {
    if !on() {
        return None;
    }
    let g = store().lock().ok()?;
    match g.as_ref() {
        Some(p) => Some(p.acc.summary_line(rank, p.layers, true)),
        None => Some(ProbeAcc::default().summary_line(rank, 0, false)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geom(n_tok: u32, n_used: u32, distinct: u32) -> CallGeom {
        CallGeom {
            n_tok,
            n_used,
            expert_bytes: PRODUCTION_EXPERT_BYTES,
            distinct,
            staged: true,
            dg: false,
            reads_upper: 0,
        }
    }

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(moe_geom_probe_parse(None).unwrap().is_none());
        assert!(moe_geom_probe_parse(Some("")).unwrap().is_none());
        assert!(moe_geom_probe_parse(Some("0")).unwrap().is_none());
        assert!(moe_geom_probe_parse(Some(" 0 ")).unwrap().is_none());
        assert!(moe_geom_probe_parse(Some("1")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01"] {
            let e = moe_geom_probe_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("MOE_GEOM_PROBE_REFUSED"), "{bad}: {e}");
            assert!(e.contains(MOE_GEOM_SWITCH), "{bad}: {e}");
        }
    }

    #[test]
    fn production_expert_bytes_are_the_documented_constant() {
        // 2 * n_ff_exp * gate_row_bytes + n_embd * down_row_bytes with the
        // production MXFP4 strides: 2 * 2048 * 2176 + 4096 * 1088.
        assert_eq!(2 * 2048 * 2176 + 4096 * 1088, PRODUCTION_EXPERT_BYTES as usize);
        // The native FP4 masked lane's own decomposition of the same expert
        // (interleaved gate|up MXFP4 + its packed UE8M0 words + down MXFP4 + its
        // words) must be the SAME constant, otherwise the DG arm's byte model
        // would be priced against a different denominator than the legacy one:
        //   2 * (2048 * 4096/2)          gate|up 4-bit slab, two roles
        // + 2 * (2048 * ceil(4096/32/4) * 4)   gate|up packed scale bytes
        // + 4096 * (2048/2)              down 4-bit slab
        // + 4096 * ceil(2048/32/4) * 4   down packed scale bytes
        let gate_up_b = 2 * (2048usize * (4096 / 2));
        let gate_up_sf = 2 * (2048 * (4096usize / 32).div_ceil(4) * 4);
        let down_b = 4096 * (2048 / 2);
        let down_sf = 4096 * (2048usize / 32).div_ceil(4) * 4;
        assert_eq!(
            gate_up_b + gate_up_sf + down_b + down_sf,
            PRODUCTION_EXPERT_BYTES as usize
        );
    }

    #[test]
    fn tok1_reading_is_8_pairs_per_layer() {
        // The "our kernel is inefficient" reading: n_tok=1, n_used=8.
        let mut acc = ProbeAcc::default();
        for _ in 0..43 {
            acc.add_call(&geom(1, 8, 8));
        }
        assert_eq!(acc.calls, 43);
        assert_eq!(acc.pairs_sum, 43 * 8);
        assert_eq!(acc.n_tok_sum, 43);
        assert_eq!(acc.n_tok_max, 1);
        assert_eq!(acc.n_tok_min, 1);
        assert_eq!(acc.n_used, 8);
        assert!(!acc.n_used_mixed);
        // With n_tok=1 the distinct view and the pair view coincide: 8.
        assert_eq!(acc.distinct_sum, 43 * 8);
        assert_eq!(acc.bytes_lower, 4_599_054_336);
        assert_eq!(acc.bytes_upper, 4_599_054_336);
        assert_eq!(acc.bytes_upper, acc.pairs_sum * PRODUCTION_EXPERT_BYTES);
    }

    #[test]
    fn tok8_reading_is_64_pairs_per_layer_but_maybe_8_distinct() {
        // The "already at the roofline" reading: n_tok=8, n_used=8 -> 64 pairs,
        // while only 8 distinct experts are referenced (one per token slot).
        let mut acc = ProbeAcc::default();
        for _ in 0..43 {
            acc.add_call(&geom(8, 8, 8));
        }
        assert_eq!(acc.pairs_sum, 43 * 64);
        assert_eq!(acc.bytes_upper, 36_792_434_688);
        assert_eq!(acc.bytes_lower, 4_599_054_336);
        assert_eq!(acc.distinct_max, 8);
        assert_eq!(acc.n_tok_min, 8);
    }

    #[test]
    fn per_step_means_and_field_contract() {
        let mut acc = ProbeAcc::default();
        for _ in 0..4 {
            acc.add_outer(8);
            for _ in 0..43 {
                acc.add_call(&geom(8, 8, 6));
            }
            acc.steps += 1;
        }
        assert_eq!(acc.steps, 4);
        assert_eq!(acc.calls, 4 * 43);
        assert_eq!(acc.outer_calls, 4);
        assert_eq!(acc.outer_n_tok_sum, 32);
        assert_eq!(acc.outer_n_tok_max, 8);
        let line = acc.summary_line(7, 43, true);
        assert!(
            line.starts_with("ds: MOE_GEOM_PROBE rank=7 chain=legacy steps=4 layers=43 calls=172 "),
            "{line}"
        );
        assert!(line.contains(" dg_calls=0 outer_calls=4 "), "{line}");
        assert!(line.contains(" outer_calls=4 "), "{line}");
        assert!(line.contains(" n_tok_sum=1376 n_tok_max=8 n_tok_min=8 "), "{line}");
        assert!(line.contains(" outer_n_tok_sum=32 outer_n_tok_max=8 "), "{line}");
        assert!(line.contains(" n_used=8 n_used_mixed=0 "), "{line}");
        assert!(line.contains(" distinct_experts_sum=1032 distinct_experts_max=6 "), "{line}");
        assert!(line.contains(" pairs_sum=11008 reads_upper_sum=11008 "), "{line}");
        assert!(line.contains(" per_step calls=43 n_tok_sum=344 pairs_sum=2752 "), "{line}");
        assert!(line.contains(" bytes_lower="), "{line}");
        assert!(line.contains(" distinct_source=bounds_nonempty"), "{line}");
        let absent = ProbeAcc::default().summary_line(1, 0, false);
        assert!(absent.contains(" steps=0 layers=0 calls=0 "), "{absent}");
        assert!(absent.contains(" distinct_source=absent"), "{absent}");
    }

    #[test]
    fn unstaged_calls_are_counted_never_silently_zeroed() {
        let mut acc = ProbeAcc::default();
        acc.add_call(&CallGeom {
            n_tok: 8,
            n_used: 8,
            expert_bytes: PRODUCTION_EXPERT_BYTES,
            distinct: 0,
            staged: false,
            dg: false,
            reads_upper: 0,
        });
        assert_eq!(acc.calls, 1);
        assert_eq!(acc.skipped_stage, 1);
        assert_eq!(acc.distinct_sum, 0);
        assert_eq!(acc.bytes_lower, 0);
        // The pair view is still exact: the weights are walked one pair at a
        // time even when this probe could not stage the bounds row.
        assert_eq!(acc.bytes_upper, 64 * PRODUCTION_EXPERT_BYTES);
        assert!(acc.summary_line(0, 1, true).contains(" skipped_stage=1 "));
    }

    #[test]
    fn mixed_n_used_is_flagged() {
        let mut acc = ProbeAcc::default();
        acc.add_call(&geom(1, 8, 8));
        acc.add_call(&geom(1, 4, 4));
        assert!(acc.n_used_mixed);
        assert_eq!(acc.n_used, 8);
        assert!(acc.summary_line(0, 1, true).contains(" n_used_mixed=1 "));
    }

    #[test]
    fn count_distinct_reads_nonempty_buckets() {
        // 3 experts, counts [2, 0, 1] -> bounds [0, 2, 2, 3] -> 2 non-empty.
        let mut row = Vec::new();
        for v in [0i32, 2, 2, 3] {
            row.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(count_distinct(&row, 3), 2);
        // Short row: reads what is there and stops (never panics).
        assert_eq!(count_distinct(&row[..8], 3), 1);
        // All-empty bounds.
        let mut empty = Vec::new();
        for _ in 0..4 {
            empty.extend_from_slice(&0i32.to_le_bytes());
        }
        assert_eq!(count_distinct(&empty, 3), 0);
    }
}

/// DG masked chain tests (round-6 extension): the geometry of the de-duplicated
/// chain, its byte model, and the table the distinct count is read from.
#[cfg(test)]
mod dg_tests {
    use super::*;

    /// A legacy per-slot chain call, so the `mixed` label can be exercised
    /// without reaching into the sibling test module.
    fn legacy_call(n_tok: u32, n_used: u32, distinct: u32) -> CallGeom {
        CallGeom {
            n_tok,
            n_used,
            expert_bytes: PRODUCTION_EXPERT_BYTES,
            distinct,
            staged: true,
            dg: false,
            reads_upper: 0,
        }
    }

    fn dg_call(n_tok: u32, n_used: u32, distinct: u32, chains: u32, n_local: u32) -> CallGeom {
        CallGeom {
            n_tok,
            n_used,
            expert_bytes: PRODUCTION_EXPERT_BYTES,
            distinct,
            staged: true,
            dg: true,
            reads_upper: (chains * n_local) as u64,
        }
    }

    #[test]
    fn dg_byte_model_is_one_read_per_expert_per_chain() {
        // The R=1 long cell: 8 recv rows, 6 slots, 43 layers, 32 local experts.
        // Pairs = 48/layer, but the masked chain addresses 6 * 32 = 192 expert
        // reads/layer, and only 4.44 experts are really referenced (the probe
        // measures the distinct count; the constant here is the round-6 value).
        let mut acc = ProbeAcc::default();
        for _ in 0..43 {
            acc.add_call(&dg_call(8, 6, 4, 6, 32));
        }
        assert_eq!(acc.calls, 0);
        assert_eq!(acc.dg_calls, 43);
        assert_eq!(acc.chain_kind(), ChainKind::Dg);
        assert_eq!(acc.pairs_sum, 43 * 48);
        assert_eq!(acc.reads_upper_sum, 43 * 192);
        assert_eq!(acc.bytes_upper, 43 * 192 * PRODUCTION_EXPERT_BYTES);
        assert_eq!(acc.bytes_lower, 43 * 4 * PRODUCTION_EXPERT_BYTES);
        // The legacy per-pair model would have booked 43 * 48 reads; the DG
        // model books 4x that, which is exactly the difference the report must
        // read off this line.
        assert_ne!(acc.bytes_upper, acc.pairs_sum * PRODUCTION_EXPERT_BYTES);
        let line = acc.summary_line(3, 43, true);
        assert!(line.contains("chain=dg"), "{line}");
        assert!(line.contains(" dg_calls=43 outer_calls=0 "), "{line}");
        assert!(line.contains(" reads_upper_sum=8256 "), "{line}");
        assert!(
            line.contains(" distinct_source=counts_nonzero (device CSR masked_m row"),
            "{line}"
        );
    }

    #[test]
    fn chain_label_names_which_chain_ran() {
        let none = ProbeAcc::default();
        assert_eq!(none.chain_kind(), ChainKind::None);
        assert!(none.summary_line(0, 0, false).contains("chain=none"));
        let mut legacy = ProbeAcc::default();
        legacy.add_call(&legacy_call(8, 6, 4));
        assert_eq!(legacy.chain_kind(), ChainKind::Legacy);
        assert!(legacy.summary_line(0, 1, true).contains("chain=legacy"));
        let mut mixed = ProbeAcc::default();
        mixed.add_call(&legacy_call(8, 6, 4));
        mixed.add_call(&dg_call(8, 6, 4, 6, 32));
        assert_eq!(mixed.chain_kind(), ChainKind::Mixed);
        assert_eq!(mixed.calls, 1);
        assert_eq!(mixed.dg_calls, 1);
        let line = mixed.summary_line(0, 2, true);
        assert!(line.contains("chain=mixed"), "{line}");
        assert!(line.contains("distinct_source=mixed (legacy: ig_moe_align"), "{line}");
    }

    #[test]
    fn both_decode_lanes_share_one_arm_argument_set() {
        // Both decode lanes call `lane_arm_args`, so the R=1 stager and the
        // continuous-batch stager cannot drift again (the round-6 defect was a
        // batch lane whose arm looked unreachable, while the prefill chain's
        // pre-arm miss printed a misleading REFUSED line).
        // n_layer=43, n_expert=256, n_used=6 and the 4096-row receive width the
        // production lanes size their staging for.
        assert_eq!(lane_arm_args(43, 256, 4096, 6), (43, 256, 24576, 6));
        // A degenerate width can never disarm the staging silently.
        assert_eq!(lane_arm_args(43, 256, 0, 0), (43, 256, 1, 1));
    }

    #[test]
    fn count_dg_distinct_is_the_union_over_the_layer_chains() {
        // n_local = 4 experts, 3 chains, staged with a stride wider than the
        // used row (the buffer's stride is n_expert * 4).
        let n_local = 4usize;
        let row = n_local * 4;
        let stride = 8 * 4;
        let chains = 3usize;
        let mut raw = vec![0u8; stride * chains];
        // chain 0 touches experts 0 and 3, chain 1 touches 2, chain 2 touches 0.
        for (c, es) in [(0usize, &[0usize, 3][..]), (1, &[2][..]), (2, &[0][..])] {
            for &e in es {
                let at = c * stride + e * 4;
                raw[at..at + 4].copy_from_slice(&(2i32).to_le_bytes());
            }
        }
        // Union = {0, 2, 3} = 3.
        assert_eq!(count_dg_distinct(&raw, 0, stride, row, chains, n_local), 3);
        // Only the first chain: {0, 3} = 2.
        assert_eq!(count_dg_distinct(&raw, 0, stride, row, 1, n_local), 2);
        // A layer whose first chain is chain 1 reads chains 1 and 2: experts
        // {0, 2} = 2 distinct.
        assert_eq!(count_dg_distinct(&raw, stride, stride, row, 2, n_local), 2);
        // A truncated buffer stops instead of panicking.
        assert_eq!(count_dg_distinct(&raw[..4], 0, stride, row, chains, n_local), 1);
        // Empty counts -> 0 distinct, which the line reports as a measured zero.
        assert_eq!(count_dg_distinct(&vec![0u8; stride * chains], 0, stride, row, chains, n_local), 0);
    }

    #[test]
    fn dg_reads_upper_defaults_to_pairs_when_not_named() {
        // A caller that only knows the legacy model cannot silently change the
        // arithmetic: reads_upper = 0 means "same as pairs".
        let g = CallGeom {
            n_tok: 8,
            n_used: 6,
            expert_bytes: PRODUCTION_EXPERT_BYTES,
            distinct: 4,
            staged: true,
            dg: true,
            reads_upper: 0,
        };
        assert_eq!(g.upper_reads(), 48);
        let mut acc = ProbeAcc::default();
        acc.add_call(&g);
        assert_eq!(acc.reads_upper_sum, 48);
        assert_eq!(acc.bytes_upper, 48 * PRODUCTION_EXPERT_BYTES);
    }
}
