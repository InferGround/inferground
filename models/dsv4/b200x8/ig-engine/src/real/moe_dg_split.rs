//! Stage-2 round-6 (measurement only, default off, env `IG_DG_SPLIT=1`): split
//! the DG masked expert chain's per-layer cost on the long (R=1) lane into
//! copies / csr / gateup / actquant / down / finalize, and let the caller price
//! the remainder as `other`.
//!
//! Why this exists. Round-6 measured the legacy per-slot dp4a chain at
//! 12.1 ms/token of EP wait on the long cell (`o_r1_long_gemv_big`, lease
//! a measured run) and the DG masked chain on the same lane at 31.1 ms
//! (`o_r1_long_dg`, +19.0 ms), while the isolated `w0-dg-masked-bench` measures
//! ONE merged masked chain (`gate|up` + `down`) at 102 us, i.e. 4.4 ms/step for
//! 43 layers. The two readings cannot both be the whole story, and no existing
//! instrument can tell which phase the difference lives in: `IG_MOE_SPLIT`
//! instruments `dsv4_moe_static_mmq` (the grouped-MMQ chain) and the DG chain
//! never enters it, and the geometry probe only reports geometry, not time.
//! So this instrument splits the DG chain itself.
//!
//! What it measures. Six windows, all of them stream GPU time (event elapsed),
//! not host wall clock, so a launch gap inside a window shows up as idle time in
//! that window instead of hiding:
//!
//!   copies    the three dispatch staging D2D copies (normed / selected /
//!             weights) plus the one `moe_out` copy back to the State buffer
//!             (`run_routed_moe_dg_t1`, dsv4.rs:17253-17259 and :17279-17281)
//!   csr       the per-layer device CSR / masked-table build (`dev_csr` for the
//!             k per-slot chains, dsv4.rs:17809, or `dev_csr_merged` for the
//!             merged/one-chain arms, dsv4.rs:17603)
//!   gateup    the masked gate|up GEMM, once per chain (`dg::gemm_1d1d`,
//!             dsv4.rs:31503)
//!   actquant  the two elementwise activation passes, once per chain: the recv
//!             gather+quant into the masked A (`dg::quant_masked_on` /
//!             `quant_masked_chains_on`, dsv4.rs:31419 / :31398) and the fused
//!             silu-mul-fp8-quant into the down GEMM's A
//!             (`dg::expert_fused_silu_mul_quant`, dsv4.rs:31569)
//!   down      the masked down GEMM, once per chain (`dg::gemm_1d1d`,
//!             dsv4.rs:31636)
//!   finalize  the chain's emit: the per-slot weighted scatter
//!             (`dg::scatter_rows_contig`, dsv4.rs:31699) or the merged
//!             slot-ordered accumulate (`dg::accum_rows_slots`, dsv4.rs:31757),
//!             and -- on the per-slot arm -- the `add_assign` that folds the
//!             slot partial into the layer accumulator (dsv4.rs:17893)
//!
//! `other` is not a seventh measurement: it is `total - (the six children)` for
//! the same layer, where `total` is the layer's own bracket (entry of
//! `run_routed_moe_dg_t1` .. after the `moe_out` copy). It therefore carries
//! exactly what the six windows do not: the per-layer accumulator clear, the
//! per-slot `zero_async` of the scratch partial, the chain prologue
//! (`fp8_buf` size checks, `dg_init` latch), and every host-side launch gap. If
//! `IG_MOE_GEOM_PROBE=1` is armed in the same run, its per-chain 128 B counts-row
//! staging copies also land in `other` (six tiny copies per layer).
//!
//! Ring discipline. One timing-enabled `XTimeEvent` per slot, all created once
//! at [`arm`] and reused for every layer and every step: `DG_L_LEAD` layer slots
//! plus `DG_C_SLOTS` per routed slot (`n_expert_used` of them, the maximum
//! number of chains one layer can issue). Lay-out per layer:
//!
//!   [0] L_BEGIN       entry of the stage-2 T1 helper, before the staging copies
//!   [1] L_COPIES_END  after the three staging copies
//!   [2] L_CSR_BEGIN   before the device CSR build
//!   [3] L_CSR_END     after it
//!   [4] L_OUT_BEGIN   before the `sc.moe_out -> st.moe_out` copy
//!   [5] L_END         after it (also the sticky "this layer is complete" bit)
//!   [6 + c*7 + s]     chain c's seven slots (see [`DG_C_BEGIN`] .. [`DG_C_FINAL_END`])
//!
//! One read per decode step, at the [`take_step`] point the decode loop already
//! uses for `IG_MOE_SPLIT` / `IG_MOE_GEOM_PROBE` (after the step's logits
//! readback drained the stream), so no extra synchronization point and no
//! per-layer sync is introduced. `cudaEventElapsedTime` on completed events does
//! not block.
//!
//! CUDA-graph replay. Every event record is inside the captured whole-step
//! region, so it becomes an event-record node and each replay re-stamps it with
//! the replay's device time -- the same mechanism `IG_MOE_SPLIT` and the
//! shipped `IG_PROF` GPU segments rely on. The host body does not run on a
//! replay, so the per-layer "complete set" bit and the per-layer chain count are
//! latched on the capture/eager run and reused; a layer that falls back to the
//! legacy chain clears its bit ([`abandon`]), so a stale timestamp can never be
//! printed as a fresh one.
//!
//! Non-perturbation contract (default off):
//!   * unset / "" / "0": no allocation, no event, no kernel, no copy, no
//!     readback, no line; every call site pays one relaxed atomic load;
//!   * "1": `n_layer * (DG_L_LEAD + n_used * DG_C_SLOTS)` events created once,
//!     recorded inside the captured region like the CSR builds they bracket, and
//!     ONE ring read per decode step (no sync, no D2H, no host-blocking call).
//!     The read is `~n_layer * (6 + k*7)` `cudaEventElapsedTime` calls of host
//!     time per step (about 2k at the production shape), so it inflates the
//!     step's WALL time by roughly 0.5-2 ms while leaving every window's device
//!     timestamp, and therefore the phase split itself, untouched;
//!   * anything else: refused by name (`DG_SPLIT_REFUSED`) before any model or
//!     device work; never clamped, never silently off.
//!
//! Refusals by name (never a silent zero line): a bad switch value, a build
//! without `IG_FP8_GEMM`, a lane that is not the R=1 DG chain
//! (`IG_DG_T1=1`), a process where `DS_EXPERT_DG=1` / `IG_EP_STATIC_DEV=1` is
//! not set (the chain cannot run), `IG_FP8_ACT_PER_ROW=1` (the chain refuses),
//! `IG_EXPERT_FUSE_PASS=1` (the hoisted activation quantiser is a per-layer
//! launch outside every chain, so it would land in `other` while being an
//! `actquant` cost), and a zero layer/slot/chain shape.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// The switch. Unset / "" / "0" keeps the historical lane byte for byte.
pub const DG_SPLIT_SWITCH: &str = "IG_DG_SPLIT";

/// Layer slots per layer (see the module docs for the exact lay-out).
pub const DG_L_BEGIN: usize = 0;
pub const DG_L_COPIES_END: usize = 1;
pub const DG_L_CSR_BEGIN: usize = 2;
pub const DG_L_CSR_END: usize = 3;
pub const DG_L_OUT_BEGIN: usize = 4;
pub const DG_L_END: usize = 5;
/// Layer slots per layer, before the per-chain slots.
pub const DG_L_LEAD: usize = 6;

/// Chain slots.
pub const DG_C_BEGIN: usize = 0;
/// After the chain prologue (buffer size checks, `dg_init` latch).
pub const DG_C_PREP_END: usize = 1;
/// After the recv gather+quant into the masked A.
pub const DG_C_QUANT_END: usize = 2;
/// After the masked gate|up GEMM.
pub const DG_C_GATEUP_END: usize = 3;
/// After the fused silu-mul-fp8-quant.
pub const DG_C_SILU_END: usize = 4;
/// After the masked down GEMM.
pub const DG_C_DOWN_END: usize = 5;
/// After the chain's emit (scatter / accumulate / `add_assign`).
pub const DG_C_FINAL_END: usize = 6;
/// Slots per chain.
pub const DG_C_SLOTS: usize = 7;

/// The six additive windows.
pub const DG_W_COPIES: usize = 0;
pub const DG_W_CSR: usize = 1;
pub const DG_W_GATEUP: usize = 2;
pub const DG_W_ACTQUANT: usize = 3;
pub const DG_W_DOWN: usize = 4;
pub const DG_W_FINALIZE: usize = 5;
pub const DG_WINDOWS: usize = 6;
pub const DG_WINDOW_NAMES: [&str; DG_WINDOWS] =
    ["copies", "csr", "gateup", "actquant", "down", "finalize"];

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Pure value contract of `IG_DG_SPLIT` (unit-testable without a device).
///
/// `Ok(None)` = off (unset / "" / "0"), `Ok(Some(()))` = armed, `Err` = a value
/// outside the contract. No clamping and no silent fallback: a typo must not
/// read as "off".
pub fn dg_split_parse(value: Option<&str>) -> Res<Option<()>> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some("1") => Ok(Some(())),
        Some(other) => Err(format!(
            "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}={other} is not in {{0,1}} (diagnostic only: the \
             value arms the event-only phase split of the DG masked expert chain on the R=1 lane; \
             no clamping, no silent fallback)"
        )
        .into()),
    }
}

/// Cached `IG_DG_SPLIT` read. Latched once at process start.
fn dg_split_raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(DG_SPLIT_SWITCH).ok()).clone()
}

/// Fast path for every call site: false unless the instrument is armed.
static ARMED: AtomicBool = AtomicBool::new(false);

/// True when the split instrument is armed (one relaxed load).
pub fn armed() -> bool {
    ARMED.load(Ordering::Relaxed)
}

thread_local! {
    /// `(layer, chain)` of the chain body currently running on this thread, or
    /// `None`. Written only while armed (so the off path never touches TLS);
    /// the inner phase marks read it. A CUDA-graph replay does not run the host
    /// body, so a replay never reads or writes it.
    static CHAIN_CTX: Cell<Option<(u32, u32)>> = const { Cell::new(None) };
}

/// One decode step's split. All values are nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DgSplitStep {
    /// The six additive windows, in [`DG_WINDOW_NAMES`] order.
    pub win_ns: [u64; DG_WINDOWS],
    /// `total - sum(win_ns)` for the same layer reads (saturating).
    pub other_ns: u64,
    /// Layers whose full slot set was readable in this step.
    pub layers: u32,
    /// Chain bodies covered by those layers (k for the per-slot arm, fewer for
    /// a merged arm).
    pub chains: u32,
    /// Layers skipped because they never completed a set (dense layer, or a
    /// layer whose DG entry refused and the legacy chain ran).
    pub skipped: u32,
    /// Layers skipped because an event pair did not read.
    pub bad: u32,
}

impl DgSplitStep {
    /// Sum of the six windows.
    pub fn children_ns(&self) -> u64 {
        self.win_ns.iter().sum()
    }

    /// The layer bracket total: the six children plus `other`.
    pub fn total_ns(&self) -> u64 {
        self.children_ns().saturating_add(self.other_ns)
    }
}

/// Run-level accumulator (pure host; the values are already-taken step sums).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DgSplitAcc {
    pub steps: u64,
    pub sums_ns: [u64; DG_WINDOWS],
    pub other_ns: u64,
    pub layers: u64,
    pub chains: u64,
    pub skipped: u64,
    pub bad: u64,
    /// Expert-weight bytes ONE expert streams at this shape (host constant of
    /// the lane, latched once; 0 until noted).
    pub expert_bytes: u64,
    /// `sum over layers of n_chain * n_local`: the expert-weight reads the DG
    /// launches ADDRESS (every local expert of every chain), i.e. the upper
    /// bound of the byte model. The masked_m>0 lower bound is the geometry
    /// probe's `distinct_experts_*` (same lease, `chain=dg`).
    pub reads_upper: u64,
    /// Chain calls whose per-expert byte constant disagreed with the latched one
    /// (0 on every healthy run; nonzero is an instrument defect, never a result).
    pub expert_bytes_mismatch: u64,
}

impl DgSplitAcc {
    /// Fold one step in.
    pub fn add(&mut self, s: &DgSplitStep) {
        self.steps += 1;
        for (dst, v) in self.sums_ns.iter_mut().zip(s.win_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        self.other_ns = self.other_ns.saturating_add(s.other_ns);
        self.layers = self.layers.saturating_add(s.layers as u64);
        self.chains = self.chains.saturating_add(s.chains as u64);
        self.skipped = self.skipped.saturating_add(s.skipped as u64);
        self.bad = self.bad.saturating_add(s.bad as u64);
    }

    /// Mean of the six windows per decode step, in microseconds.
    pub fn mean_per_step_us(&self) -> [f64; DG_WINDOWS] {
        let d = self.steps.max(1) as f64;
        let mut out = [0.0f64; DG_WINDOWS];
        for (o, v) in out.iter_mut().zip(self.sums_ns.iter()) {
            *o = *v as f64 / 1e3 / d;
        }
        out
    }

    /// Mean of one window per decode step, in microseconds.
    pub fn mean_window_per_step_us(&self, w: usize) -> f64 {
        self.sums_ns.get(w).copied().unwrap_or(0) as f64 / 1e3 / self.steps.max(1) as f64
    }

    /// Mean `other` per decode step, in microseconds.
    pub fn mean_other_per_step_us(&self) -> f64 {
        self.other_ns as f64 / 1e3 / self.steps.max(1) as f64
    }

    /// Run total of the layer bracket (children + other), saturating so a
    /// corrupted counter can never wrap into a small "measurement".
    pub fn total_ns(&self) -> u64 {
        self.sums_ns
            .iter()
            .fold(self.other_ns, |a, v| a.saturating_add(*v))
    }

    /// Mean layer-bracket total per decode step, in microseconds (children +
    /// other).
    pub fn mean_total_per_step_us(&self) -> f64 {
        self.total_ns() as f64 / 1e3 / self.steps.max(1) as f64
    }

    /// Share of each window in the layer-bracket total (percent; 0 when empty).
    /// The seven shares (`six windows + other`) add up to 100 within formatting
    /// because `other` is defined as the residual of the same bracket.
    pub fn shares_pct(&self) -> [f64; DG_WINDOWS + 1] {
        let total = self.total_ns() as f64;
        let mut out = [0.0f64; DG_WINDOWS + 1];
        if total == 0.0 {
            return out;
        }
        for (o, v) in out.iter_mut().zip(self.sums_ns.iter()) {
            *o = 100.0 * *v as f64 / total;
        }
        out[DG_WINDOWS] = 100.0 * self.other_ns as f64 / total;
        out
    }

    /// Addressed-bandwidth of one window in GB/s (0 when the window is empty).
    /// `bytes / (ns * 1e-9) / 1e9` = `bytes / ns`.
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
    ///   * `copies_us` .. `finalize_us` are RUN TOTALS of stream GPU time over
    ///     the DG chain's windows (see the module docs for what each covers);
    ///   * `other_us` is the run total of `total - sum(the six)` per layer, so
    ///     `total_us = six + other` exactly (integer ns, saturating);
    ///   * `per_step_us = total_us / steps`;
    ///   * `share_pct` are percentages of `total_us` and add up to 100;
    ///   * `layers` is the total number of layer reads (steps x layers), so a
    ///     per-layer mean is `copies_us / layers`; `chains` is the total number
    ///     of chain bodies covered (k per layer on the per-slot arm, i.e. the
    ///     multiplier that makes the engine differ from a one-chain bench);
    ///   * `skipped` / `bad` are the layer reads left out of the partition: a
    ///     layer that never completed a set (dense layer, or a DG refusal that
    ///     fell back to the legacy chain) and a layer whose event set did not
    ///     read. A nonzero `bad` with `layers=0` is an instrument defect, never
    ///     a result;
    ///   * `bytes_note` states the byte model: the expert-weight reads the DG
    ///     launches address (`sum n_chain*n_local`) times the lane's per-expert
    ///     byte constant, which is an UPPER bound (masked groups with
    ///     `masked_m[g] == 0` may contribute no weight traffic); the lower bound
    ///     is the geometry probe's `distinct_experts_*` on the same lease.
    pub fn summary_line(&self, rank: u32) -> String {
        let sh = self.shares_pct();
        let per = |v: u64| v as f64 / 1e3;
        format!(
            "ds: DG_SPLIT_SUMMARY rank={rank} steps={} layers={} copies_us={:.3} csr_us={:.3} \
             gateup_us={:.3} actquant_us={:.3} down_us={:.3} finalize_us={:.3} other_us={:.3} \
             total_us={:.3} per_step_us={:.3} share_pct copies={:.1} csr={:.1} gateup={:.1} \
             actquant={:.1} down={:.1} finalize={:.1} other={:.1} chains={} skipped={} bad={} \
             expert_bytes_mismatch={} bytes_note=addressed_local_slab: reads_upper={} expert_reads x expert_bytes={} = \
             {} B (upper bound: every local expert of every chain; masked_m>0 distinct lower \
             bound is MOE_GEOM_PROBE chain=dg)",
            self.steps,
            self.layers,
            per(self.sums_ns[DG_W_COPIES]),
            per(self.sums_ns[DG_W_CSR]),
            per(self.sums_ns[DG_W_GATEUP]),
            per(self.sums_ns[DG_W_ACTQUANT]),
            per(self.sums_ns[DG_W_DOWN]),
            per(self.sums_ns[DG_W_FINALIZE]),
            per(self.other_ns),
            per(self.total_ns()),
            self.mean_total_per_step_us(),
            sh[DG_W_COPIES],
            sh[DG_W_CSR],
            sh[DG_W_GATEUP],
            sh[DG_W_ACTQUANT],
            sh[DG_W_DOWN],
            sh[DG_W_FINALIZE],
            sh[DG_WINDOWS],
            self.chains,
            self.skipped,
            self.bad,
            self.expert_bytes_mismatch,
            self.reads_upper,
            self.expert_bytes,
            self.reads_upper.saturating_mul(self.expert_bytes),
        )
    }
}

/// The armed instrument: the per-layer event ring, the per-layer sticky bits
/// and the run accumulator.
pub struct DgSplit {
    n_layer: usize,
    /// Routed slots per token (`shape.n_expert_used`): the per-layer chain cap.
    k: usize,
    /// `n_layer * (DG_L_LEAD + k * DG_C_SLOTS)` timing events, created once.
    ev: Vec<ig_kernels::XTimeEvent>,
    /// Per layer: the full slot set completed at least once. Never cleared by a
    /// step, because a captured graph replays the event records without running
    /// the host marks. Cleared by [`Self::abandon`] when the DG entry refused
    /// and the legacy chain served the layer instead.
    sticky: Vec<bool>,
    /// Per layer: chain bodies this layer issued, latched on the host run.
    layer_chains: Vec<u32>,
    /// Per layer: `n_chain * n_local` expert-weight reads the launches address.
    layer_reads: Vec<u64>,
    /// Per-expert weight bytes of the native FP4 lane (host constant).
    expert_bytes: u64,
    /// Chain calls that reported a DIFFERENT per-expert byte constant than the
    /// latched one (an instrument defect, named on the line).
    mismatched_expert_bytes: u64,
    acc: DgSplitAcc,
}

impl DgSplit {
    /// The ring is only ever built by [`arm`], whose body is `IG_FP8_GEMM`-gated
    /// (the chain it instruments is compiled out of a default build).
    #[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
    fn new(n_layer: usize, k: usize) -> Res<Self> {
        if n_layer == 0 || k == 0 {
            return Err(format!(
                "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 needs a model layer count > 0 and a routed \
                 slot count > 0 (got layers={n_layer} slots={k})"
            )
            .into());
        }
        let per_layer = DG_L_LEAD + k * DG_C_SLOTS;
        let total = n_layer * per_layer;
        let mut ev = Vec::with_capacity(total);
        for i in 0..total {
            ev.push(
                ig_kernels::XTimeEvent::new()
                    .map_err(|e| format!("DG_SPLIT_REFUSED: event create {i}/{total}: {e}"))?,
            );
        }
        Ok(DgSplit {
            n_layer,
            k,
            ev,
            sticky: vec![false; n_layer],
            layer_chains: vec![0u32; n_layer],
            layer_reads: vec![0u64; n_layer],
            expert_bytes: 0,
            mismatched_expert_bytes: 0,
            acc: DgSplitAcc::default(),
        })
    }

    fn slot(&self, il: usize, s: usize) -> Option<usize> {
        if il >= self.n_layer || s >= DG_L_LEAD + self.k * DG_C_SLOTS {
            return None;
        }
        Some(il * (DG_L_LEAD + self.k * DG_C_SLOTS) + s)
    }

    fn record(&self, il: usize, s: usize) -> Res<()> {
        let Some(idx) = self.slot(il, s) else {
            return Ok(());
        };
        self.ev[idx]
            .record()
            .map_err(|e| format!("DG_SPLIT_REFUSED: record layer {il} slot {s}: {e}").into())
    }

    fn record_chain(&self, il: usize, c: usize, s: usize) -> Res<()> {
        if c >= self.k {
            return Ok(());
        }
        self.record(il, DG_L_LEAD + c * DG_C_SLOTS + s)
    }

    fn elapsed(&self, il: usize, a: usize, b: usize) -> Option<u64> {
        let ia = self.slot(il, a)?;
        let ib = self.slot(il, b)?;
        self.ev[ib].elapsed(&self.ev[ia]).ok().map(add_signed)
    }

    fn elapsed_chain(&self, il: usize, c: usize, a: usize, b: usize) -> Option<u64> {
        if c >= self.k {
            return None;
        }
        let base = DG_L_LEAD + c * DG_C_SLOTS;
        self.elapsed(il, base + a, base + b)
    }

    /// Latch the layer's chain count and addressed expert reads (host-side
    /// constants; idempotent across steps and replays because they are only
    /// stored, never accumulated here).
    fn note_build(&mut self, il: usize, chains: u32, reads: u64) {
        if il >= self.n_layer {
            return;
        }
        self.layer_chains[il] = chains;
        self.layer_reads[il] = reads;
    }

    /// Read the whole ring once and fold it into the run accumulator. No
    /// synchronization is added: the caller runs this where the step's logits
    /// readback has already drained the stream.
    fn take(&mut self) -> DgSplitStep {
        let mut st = DgSplitStep::default();
        for il in 0..self.n_layer {
            if !self.sticky[il] {
                st.skipped += 1;
                continue;
            }
            let chains = self.layer_chains[il] as usize;
            let total = self.elapsed(il, DG_L_BEGIN, DG_L_END);
            let copies = self
                .elapsed(il, DG_L_BEGIN, DG_L_COPIES_END)
                .zip(self.elapsed(il, DG_L_OUT_BEGIN, DG_L_END))
                .map(|(a, b)| a.saturating_add(b));
            let csr = self.elapsed(il, DG_L_CSR_BEGIN, DG_L_CSR_END);
            let (Some(total), Some(copies), Some(csr)) = (total, copies, csr) else {
                st.bad += 1;
                continue;
            };
            if chains == 0 || chains > self.k {
                st.bad += 1;
                continue;
            }
            let mut win = [0u64; DG_WINDOWS];
            win[DG_W_COPIES] = copies;
            win[DG_W_CSR] = csr;
            let mut ok = true;
            for c in 0..chains {
                let prep = self.elapsed_chain(il, c, DG_C_BEGIN, DG_C_PREP_END);
                let quant = self.elapsed_chain(il, c, DG_C_PREP_END, DG_C_QUANT_END);
                let gateup = self.elapsed_chain(il, c, DG_C_QUANT_END, DG_C_GATEUP_END);
                let silu = self.elapsed_chain(il, c, DG_C_GATEUP_END, DG_C_SILU_END);
                let down = self.elapsed_chain(il, c, DG_C_SILU_END, DG_C_DOWN_END);
                let fin = self.elapsed_chain(il, c, DG_C_DOWN_END, DG_C_FINAL_END);
                let (Some(prep), Some(quant), Some(gateup), Some(silu), Some(down), Some(fin)) =
                    (prep, quant, gateup, silu, down, fin)
                else {
                    ok = false;
                    break;
                };
                // `prep` (the chain prologue) is not a window: it belongs to
                // `other`, which is the residual of the same bracket.
                let _ = prep;
                win[DG_W_ACTQUANT] = win[DG_W_ACTQUANT].saturating_add(quant).saturating_add(silu);
                win[DG_W_GATEUP] = win[DG_W_GATEUP].saturating_add(gateup);
                win[DG_W_DOWN] = win[DG_W_DOWN].saturating_add(down);
                win[DG_W_FINALIZE] = win[DG_W_FINALIZE].saturating_add(fin);
            }
            if !ok {
                st.bad += 1;
                continue;
            }
            let children: u64 = win.iter().sum();
            let other = total.saturating_sub(children);
            if total < children {
                // The layer bracket is smaller than the sum of its own parts:
                // an event pair is not from the same step. Never print a
                // negative `other` as if it were a measurement.
                st.bad += 1;
                continue;
            }
            for (dst, v) in st.win_ns.iter_mut().zip(win.iter()) {
                *dst = dst.saturating_add(*v);
            }
            st.other_ns = st.other_ns.saturating_add(other);
            st.layers += 1;
            st.chains += chains as u32;
        }
        self.acc.add(&st);
        // The byte model is a per-run constant: published on every step so the
        // summary line always names the lane it measured.
        self.acc.expert_bytes = self.expert_bytes;
        self.acc.expert_bytes_mismatch = self.mismatched_expert_bytes;
        for il in 0..self.n_layer {
            if self.sticky[il] {
                self.acc.reads_upper = self.acc.reads_upper.saturating_add(self.layer_reads[il]);
            }
        }
        st
    }
}

/// Event elapsed is `f64` microseconds; a round to integer nanoseconds keeps the
/// accumulator exact in ns (and can never go negative for a valid pair).
fn add_signed(us: f64) -> u64 {
    if us <= 0.0 {
        0
    } else {
        (us * 1e3).round() as u64
    }
}

fn store() -> &'static std::sync::Mutex<Option<DgSplit>> {
    &super::owner_ctx::owner_stores().moe_dg_split
}

/// Arm the instrument, or return `Ok(())` doing nothing when the switch is off.
///
/// `n_layer` is the model layer count and `k` the routed slots per token (the
/// maximum number of chain bodies one layer can issue, hence the ring's per-layer
/// width). The per-expert byte constant is NOT needed here: it is a property of
/// the adopted arena and is latched by [`note_expert_bytes`] on the chain's first
/// layer, so arming cannot disagree with the lane that actually runs.
pub fn arm(n_layer: usize, k: usize) -> Res<()> {
    if dg_split_parse(dg_split_raw().as_deref())?.is_none() {
        static DONE: std::sync::Once = std::sync::Once::new();
        DONE.call_once(|| {
            eprintln!(
                "ds: DG_SPLIT_OFF switch={DG_SPLIT_SWITCH} unset (no timing event is created, no \
                 ring is read, no buffer is allocated; every call site pays one cached atomic load \
                 and the DG masked expert chain is byte-identical)"
            )
        });
        return Ok(());
    }
    if n_layer == 0 || k == 0 {
        return Err(format!(
            "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 needs layers and routed slots both > 0 (got \
             layers={n_layer} slots={k}); no silent fallback"
        )
        .into());
    }
    if !super::ep_shard::static_dev_enabled() {
        return Err(format!(
            "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 requires IG_EP_STATIC_DEV=1 (the DG masked \
             chain's device selection is its SSOT; without it the layer keeps the legacy Q8/dp4a \
             chain and the six windows would all read zero)"
        )
        .into());
    }
    #[cfg(not(ig_fp8_gemm))]
    {
        Err(format!(
            "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 requires a IG_FP8_GEMM=1 build (the DG masked \
             chain is compiled out otherwise, so the six windows would all read zero)"
        )
        .into())
    }
    #[cfg(ig_fp8_gemm)]
    {
        if !super::dsv4::dg_t1_armed() {
            return Err(format!(
                "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 requires IG_DG_T1=1 (the R=1 lane's DG \
                 masked chain); this lane would run the legacy per-slot dp4a chain, which has none \
                 of the six windows. Arm IG_DG_T1=1 for this arm or unset IG_DG_SPLIT"
            )
            .into());
        }
        if !super::dsv4::expert_dg_armed() {
            return Err(format!(
                "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 requires DS_EXPERT_DG=1 (the masked expert \
                 chain's C entry points re-check it on every call, so the chain cannot run)"
            )
            .into());
        }
    }
    #[cfg(ig_fp8_gemm)]
    if super::dsv4::fp8_act_per_row_enabled() {
        return Err(format!(
            "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 requires IG_FP8_ACT_PER_ROW=0 (the masked \
             chain refuses the per-row scale, so no chain body would run)"
        )
        .into());
    }
    #[cfg(ig_fp8_gemm)]
    if super::dsv4::expert_fuse_pass_armed() {
        return Err(format!(
            "DG_SPLIT_REFUSED: {DG_SPLIT_SWITCH}=1 does not instrument IG_EXPERT_FUSE_PASS=1: the \
             hoisted activation quantiser is then ONE per-layer launch outside every chain, so an \
             actquant cost would be booked into `other` and the split would be wrong. Unset \
             IG_EXPERT_FUSE_PASS for a split arm"
        )
        .into());
    }
    #[cfg(ig_fp8_gemm)]
    {
        let d = DgSplit::new(n_layer, k)?;
        eprintln!(
            "ds: DG_SPLIT_ARMED layers={n_layer} slots={k} events={} windows={} \
         switch={DG_SPLIT_SWITCH}=1 read=one_per_decode_step syncs_added=0 d2h_added=0 \
         ids=identical_to_uninstrumented byte_model=addressed_local_slab \
         (windows=copies,csr,gateup,actquant,down,finalize; other=layer_bracket_minus_them; \
         skipped>0 with layers=0 names a DG fallback to the legacy chain - grep the \
         EXPERT_DG_REFUSED/EXPERT_DG_T1_REFUSED lines; bad>0 names a failed event read - either is \
             a defect, never a result)",
            n_layer * (DG_L_LEAD + k * DG_C_SLOTS),
            DG_WINDOW_NAMES.join(","),
        );
        let mut g = store()
            .lock()
            .map_err(|_| "DG_SPLIT_REFUSED: the probe store lock was poisoned")?;
        *g = Some(d);
        ARMED.store(true, Ordering::Release);
        Ok(())
    }
}

/// Disarm and drop the ring (process teardown / a second carrier in one
/// process). Safe to call when never armed.
pub fn disarm() {
    ARMED.store(false, Ordering::Release);
    CHAIN_CTX.with(|c| c.set(None));
    if let Ok(mut g) = store().lock() {
        *g = None;
    }
}

/// Record one layer slot (no-op unless armed).
fn mark_lead(il: usize, slot: usize) {
    if !armed() {
        return;
    }
    if let Ok(g) = store().lock() {
        if let Some(d) = g.as_ref() {
            let _ = d.record(il, slot);
        }
    }
}

/// Record one chain slot of the chain body currently running (no-op unless
/// armed and inside an [`enter_chain`] bracket).
fn mark_chain(slot: usize) {
    if !armed() {
        return;
    }
    let Some((il, c)) = CHAIN_CTX.with(|x| x.get()) else {
        return;
    };
    if let Ok(g) = store().lock() {
        if let Some(d) = g.as_ref() {
            let _ = d.record_chain(il as usize, c as usize, slot);
        }
    }
}

/// Entry of the layer's DG contribution, before the dispatch staging copies.
pub fn layer_begin(il: usize) {
    mark_lead(il, DG_L_BEGIN);
}

/// After the three dispatch staging D2D copies.
pub fn copies_end(il: usize) {
    mark_lead(il, DG_L_COPIES_END);
}

/// Before the per-layer device CSR / masked-table build.
pub fn csr_begin(il: usize) {
    mark_lead(il, DG_L_CSR_BEGIN);
}

/// After the per-layer device CSR build. `chains` is the layer's host-static
/// chain count and `reads` the addressed expert reads (`n_chain * n_local`).
pub fn csr_end(il: usize, chains: u32, reads: u64) {
    if !armed() {
        return;
    }
    if let Ok(mut g) = store().lock() {
        if let Some(d) = g.as_mut() {
            d.note_build(il, chains, reads);
            let _ = d.record(il, DG_L_CSR_END);
        }
    }
}

/// Latch the lane's per-expert weight byte constant once (host value of the
/// adopted native arena; idempotent, and a change is refused by name because it
/// would mean two different arenas ran in one process).
pub fn note_expert_bytes(expert_bytes: u64) {
    if !armed() {
        return;
    }
    let mut warned = false;
    if let Ok(mut g) = store().lock() {
        if let Some(d) = g.as_mut() {
            if d.expert_bytes == 0 {
                d.expert_bytes = expert_bytes;
            } else if d.expert_bytes != expert_bytes {
                d.mismatched_expert_bytes += 1;
                warned = true;
            }
        }
    }
    if warned {
        eprintln!(
            "ds: DG_SPLIT_WARN reason=expert_bytes_changed (the DG chain reported a different \
             per-expert byte constant than the one this run already latched; reads_upper is still \
             printed against the latched value -- reads as an instrument defect, not a result)"
        );
    }
}

/// Before the `sc.moe_out -> st.moe_out` copy back.
pub fn out_begin(il: usize) {
    mark_lead(il, DG_L_OUT_BEGIN);
}

/// After that copy: the layer's bracket closes and the set counts as complete.
pub fn layer_end(il: usize) {
    if !armed() {
        return;
    }
    if let Ok(mut g) = store().lock() {
        if let Some(d) = g.as_mut() {
            let _ = d.record(il, DG_L_END);
            if il < d.n_layer {
                d.sticky[il] = true;
            }
        }
    }
}

/// Enter one chain body: records its `DG_C_BEGIN` slot and publishes
/// `(layer, chain)` for the inner phase marks.
pub fn enter_chain(il: usize, c: usize) {
    if !armed() {
        return;
    }
    CHAIN_CTX.with(|x| x.set(Some((il as u32, c as u32))));
    mark_chain(DG_C_BEGIN);
}

/// Leave the chain body (clears the thread-local context).
pub fn exit_chain() {
    if !armed() {
        return;
    }
    CHAIN_CTX.with(|x| x.set(None));
}

/// After the chain prologue (buffer size checks, `dg_init` latch).
pub fn prep_end() {
    mark_chain(DG_C_PREP_END);
}

/// After the recv gather+quant into the masked A.
pub fn quant_end() {
    mark_chain(DG_C_QUANT_END);
}

/// After the masked gate|up GEMM.
pub fn gateup_end() {
    mark_chain(DG_C_GATEUP_END);
}

/// After the fused silu-mul-fp8-quant.
pub fn silu_end() {
    mark_chain(DG_C_SILU_END);
}

/// After the masked down GEMM.
pub fn down_end() {
    mark_chain(DG_C_DOWN_END);
}

/// After the chain's emit (scatter / accumulate / `add_assign`).
pub fn final_end() {
    mark_chain(DG_C_FINAL_END);
}

/// The layer's DG entry refused and the legacy chain ran: its slot set is no
/// longer complete, so a stale timestamp must never be read as a fresh one.
pub fn abandon(il: usize) {
    if !armed() {
        return;
    }
    CHAIN_CTX.with(|x| x.set(None));
    if let Ok(mut g) = store().lock() {
        if let Some(d) = g.as_mut() {
            if il < d.n_layer {
                d.sticky[il] = false;
            }
        }
    }
}

/// Read the ring once and fold it into the run accumulator. Returns the finished
/// step when armed (the console line is the run summary printed by [`summary`]).
pub fn take_step() -> Option<DgSplitStep> {
    if !armed() {
        return None;
    }
    let mut g = store().lock().ok()?;
    g.as_mut().map(|d| d.take())
}

/// The one run-summary line (see [`DgSplitAcc::summary_line`]), or `None` when
/// the instrument is not armed.
pub fn summary(rank: u32) -> Option<String> {
    if !armed() {
        return None;
    }
    let g = store().lock().ok()?;
    g.as_ref().map(|d| d.acc.summary_line(rank))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_value_contract_is_exact() {
        assert!(dg_split_parse(None).unwrap().is_none());
        assert!(dg_split_parse(Some("")).unwrap().is_none());
        assert!(dg_split_parse(Some("0")).unwrap().is_none());
        assert!(dg_split_parse(Some(" 0 ")).unwrap().is_none());
        assert!(dg_split_parse(Some("1")).unwrap().is_some());
        // A padded "1" is trimmed to the armed value (the same `str::trim`
        // contract the other switches use), so it is not a bad value.
        assert!(dg_split_parse(Some(" 1 ")).unwrap().is_some());
        for bad in ["2", "true", "on", "yes", "01", "-1", "one"] {
            let e = dg_split_parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("DG_SPLIT_REFUSED"), "{bad}: {e}");
            assert!(e.contains(DG_SPLIT_SWITCH), "{bad}: {e}");
        }
    }

    #[test]
    fn disarmed_instrument_reads_and_marks_nothing() {
        // The default-off contract, pinned: with the switch unset there is no
        // ring, no step take and no summary line, and every mark is a no-op --
        // so a caller can leave the calls in place on the hot path.
        // Only the atomic is observed here: the mark/take/summary bodies reach
        // the CUDA event FFI, which a IG_NO_CUDA build deliberately does not
        // link (the engine's own hot path is what exercises them). The point of
        // the test is that a parse of a valid value does NOT arm anything by
        // itself -- `arm` is the only writer -- so the default lane has no ring.
        disarm();
        assert!(!armed());
        assert!(dg_split_parse(Some("1")).unwrap().is_some());
        assert!(!armed());
    }

    #[test]
    fn step_total_is_children_plus_other() {
        let st = DgSplitStep {
            win_ns: [7, 11, 13, 17, 19, 23],
            other_ns: 29,
            ..DgSplitStep::default()
        };
        assert_eq!(st.children_ns(), 90);
        assert_eq!(st.total_ns(), 119);
    }

    #[test]
    fn share_maths_are_a_partition_of_the_layer_bracket() {
        let mut acc = DgSplitAcc::default();
        assert_eq!(acc.mean_per_step_us(), [0.0; DG_WINDOWS]);
        assert_eq!(acc.shares_pct(), [0.0; DG_WINDOWS + 1]);
        assert_eq!(acc.mean_total_per_step_us(), 0.0);
        let empty = acc.summary_line(0);
        assert!(empty.starts_with("ds: DG_SPLIT_SUMMARY rank=0 steps=0 layers=0 "), "{empty}");
        assert!(empty.contains(" total_us=0.000 per_step_us=0.000 "), "{empty}");
        assert!(empty.contains(" share_pct copies=0.0 "), "{empty}");

        // Two steps, 43 layer reads each: 60/40/30/10/20/5 us children and a
        // 25 us residual, per STEP (so per-layer is 43x smaller).
        for _ in 0..2 {
            acc.add(&DgSplitStep {
                win_ns: [60_000, 40_000, 30_000, 10_000, 20_000, 5_000],
                other_ns: 25_000,
                layers: 43,
                chains: 258,
                skipped: 0,
                bad: 0,
            });
        }
        assert_eq!(acc.steps, 2);
        assert_eq!(acc.layers, 86);
        assert_eq!(acc.chains, 516);
        assert_eq!(acc.mean_per_step_us(), [60.0, 40.0, 30.0, 10.0, 20.0, 5.0]);
        assert!((acc.mean_window_per_step_us(DG_W_CSR) - 40.0).abs() < 1e-9);
        assert!((acc.mean_other_per_step_us() - 25.0).abs() < 1e-9);
        assert!((acc.mean_total_per_step_us() - 190.0).abs() < 1e-9);
        // total_us is the six children plus other, so the seven shares are a
        // partition and add up to 100.
        let sh = acc.shares_pct();
        assert_eq!(sh.len(), DG_WINDOWS + 1);
        for (got, want) in sh.iter().zip([60.0, 40.0, 30.0, 10.0, 20.0, 5.0, 25.0].iter()) {
            assert!((got - want / 190.0 * 100.0).abs() < 1e-9, "{sh:?}");
        }
        assert!((sh.iter().sum::<f64>() - 100.0).abs() < 1e-9, "{sh:?}");

        // Bytes / ns is GB/s (1 B/ns = 1e9 B/s = 1 GB/s).
        assert!((DgSplitAcc::gbps(2000, 100_000) - 0.02).abs() < 1e-12);
        assert!((DgSplitAcc::gbps(17_100_000_000, 6_980_000_000) - 2.4498).abs() < 1e-3);
        assert_eq!(DgSplitAcc::gbps(0, 0), 0.0);

        acc.expert_bytes = 13_369_344;
        acc.reads_upper = 43 * 6 * 32;
        let line = acc.summary_line(5);
        assert!(line.starts_with("ds: DG_SPLIT_SUMMARY rank=5 steps=2 layers=86 "), "{line}");
        assert!(
            line.contains(
                " copies_us=120.000 csr_us=80.000 gateup_us=60.000 actquant_us=20.000 \
                 down_us=40.000 finalize_us=10.000 other_us=50.000 total_us=380.000 \
                 per_step_us=190.000 "
            ),
            "{line}"
        );
        assert!(line.contains(" share_pct copies=31.6 csr=21.1 gateup=15.8 "), "{line}");
        assert!(line.contains(" actquant=5.3 down=10.5 finalize=2.6 other=13.2 "), "{line}");
        assert!(line.contains(" chains=516 skipped=0 bad=0 "), "{line}");
        // The byte model is named, and its arithmetic is the line's own:
        // reads_upper * expert_bytes.
        assert!(
            line.contains(&format!(
                " bytes_note=addressed_local_slab: reads_upper={} expert_reads x \
                 expert_bytes=13369344 = {} B",
                43 * 6 * 32,
                43 * 6 * 32 * 13_369_344u64
            )),
            "{line}"
        );
        assert!(line.ends_with("lower bound is MOE_GEOM_PROBE chain=dg)"), "{line}");
        // The seven shares parsed back out of the line add up to 100.
        let shares: Vec<f64> = line
            .split("share_pct ")
            .nth(1)
            .unwrap()
            .split(" chains=")
            .next()
            .unwrap()
            .split(' ')
            .map(|kv| kv.split('=').nth(1).unwrap().parse::<f64>().unwrap())
            .collect();
        assert_eq!(shares.len(), DG_WINDOWS + 1);
        assert!((shares.iter().sum::<f64>() - 100.0).abs() < 0.15, "{shares:?}");
    }

    #[test]
    fn acc_counters_saturate_instead_of_wrapping() {
        let mut acc = DgSplitAcc::default();
        acc.add(&DgSplitStep {
            win_ns: [u64::MAX, 1, 0, 0, 0, 0],
            other_ns: u64::MAX,
            layers: 1,
            chains: 1,
            skipped: 0,
            bad: 0,
        });
        acc.add(&DgSplitStep {
            win_ns: [u64::MAX, 1, 0, 0, 0, 0],
            other_ns: 0,
            layers: 1,
            chains: 1,
            skipped: 0,
            bad: 0,
        });
        assert_eq!(acc.sums_ns[0], u64::MAX);
        assert_eq!(acc.other_ns, u64::MAX);
        assert_eq!(acc.layers, 2);
        // A line built from saturated counters must still be a number, never a
        // wrapped small value that reads like a measurement.
        let line = acc.summary_line(1);
        assert!(line.contains("share_pct copies="), "{line}");
    }
}
