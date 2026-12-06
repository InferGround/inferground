//! DeepSeek-V4-Flash (deepseek4) forward path, task #22.
//!
//! Reference: antirez ds4.c @ 80ebbc3.
//! Split of labor: big matvecs and attention run on the GPU through the
//! existing kernel set plus the dsv4 kernels; the control-heavy small
//! math (Sinkhorn hyper-connection gates, sqrt-softplus router, the
//! streaming KV compressor, indexer QAT + top-k selection) runs on the
//! host in exact reference f32 form. Decode-only graph: prefill loops
//! tokens because the SWA ring and compressor are sequential state
//! machines. ponytail: no tiers/prefetch/batched prefill yet - fold
//! dsv4 into the shared MoE resolve when the perf pass starts.

use super::owner_ctx::OwnerCtx;
use super::{dense_bf16_on, dense_int8_on, dense_lt_on, dense_mmq_on, Attn, Dsv4W, Ffn, LayerW, Result, Shape, SLAB_SLACK};
use super::moe_kernel_log;
use super::moe_trtllm::EpGraphPolicy;
use ig_kernels::DeviceBuf;
use super::paged_kv::{F3Ctx, SWA_WINDOW};


/// N1-S8 (device-resident): per-layer MoE **dev hook** callback type (passed through from
/// `Model::forward_multi_state_with_moe_dev` to `forward_dsv4_batch_impl`). `(layer, hook) -> ()`;
/// the hook carries by value main-card device buffer views (`input`/`out`, see
/// `super::MoeLayerHookDev`); the callback writes the routed-expert partial sum **directly into
/// `hook.out`** (strategy-layer d2d glue, no D2H/H2D).
type MoeHookDev<'a> = dyn FnMut(usize, super::MoeLayerHookDev) -> Result<()> + 'a;



/// Stage-1.4 S1-T1 (A-2): one rank-local DP step = one sequence's tokens.
///
/// The DP lane's per-rank entry is a *list* of these (batch entry, not a
/// single-sequence call). seq carries the request identity so a future
/// scheduler hook (A-1, Stage-2) can keep request affinity; C1 uses one item.
pub struct DpBatchItem<'a> {
    /// Stable sequence id (request identity; affinity is the caller's duty).
    pub seq: u64,
    /// This step's token ids for the sequence.
    pub tokens: &'a [u32],
    /// Absolute position of tokens[0] inside the sequence.
    pub pos0: u32,
    /// Logits rows to return (1 = a decode step).
    pub rows: u32,
}


/// Pure body of [`check_moe_recv_rows`], unit-testable without a device State.
fn check_moe_recv_rows_cap(rows: usize, cap: u32, where_: &str) -> Result<()> {
    if rows <= cap as usize {
        return Ok(());
    }
    Err(format!(
        "EP_RECV_OVERFLOW: {where_} receive rows {rows} > MoE receive scratch {cap} (moe_recv_rows); the EP static receive bound (world * bound_r) must be pinned to the per-dispatch row width (moe_dispatch_rows), not the outer prefill chunk"
    )
    .into())
}

/// Stage-1.4 S2-T1 P0: the per-rank prefill send bound (`bound_r`).
///
/// The engine dispatches the routed MoE once per `t_max()`-row sub-chunk, so
/// the static receive bound must be pinned to that dispatch width -- never to
/// the outer prefill chunk, whose size (up to `State::max_batch`) times the
/// world would overrun the slot-indexed MoE scratch. `env_override`
/// (IG_DP_BOUND_PREFILL) is honored as declared and then checked at dispatch
/// time (`EP_RECV_BOUND_OVERFLOW`, fail loud, no clamp).
pub fn dp_prefill_bound_rows(
    chunk_len: usize,
    step_rows: usize,
    env_override: Option<usize>,
) -> usize {
    let step = step_rows.max(1);
    env_override.unwrap_or(chunk_len.min(step)).max(1)
}

/// The widest per-dispatch send bound a batch prefill section will hand the
/// lane, i.e. the receive the trtllm plan's row capacity is checked against.
///
/// WHY THIS IS NOT THE SCRATCH CAPACITY. The batch driver allocates its DeepEP
/// receive scratch for `world * max(step, decode, merge_rows)`, because the
/// scratch must hold EVERY bound the lane can raise. Each dispatch then states
/// its own `bound_r`: the merged first-chunk call states `merge_rows` directly
/// and every per-sequence call states
/// `dp_prefill_bound_rows(chunk, step, None)`. The layer's `n_tok` is the
/// receive of the CURRENT call (`world * bound_r`, fixed-recv padding), so the
/// plan's refusal is about THIS maximum, not about the scratch. Comparing the
/// scratch instead would refuse an arm that runs today: the 128-token prompt
/// cell allocates 4096 scratch rows (`8 * 512`) and dispatches 1024
/// (`8 * 128`), which is exactly the cap.
///
/// `prompt_lens` are the per-sequence prompt lengths, `step_rows` the chunk
/// width, `merge_on`/`merge_rows` the merged first-chunk call (`merge_rows` is
/// its row count and is ignored when `merge_on` is false), `decode_bound` the
/// decode loop's bound (`seqs`). The decode bound is included because a decode
/// block wider than one masked alignment step enters the SAME prefill check
/// (`rows > align` in `run_routed_moe_dg_scratch`); when it is narrower the plan
/// always holds more rows than `align`, so including it cannot invent a refusal
/// the run would not also hit.
///
/// Pure: no env, no device, no state. The preflight's verdict is
/// `moe_trtllm::rows_over_cap(world * this, cap)`, so the max is the whole of
/// the "refuses iff a dispatch is refused" argument.
pub fn dp_prefill_widest_bound_rows(
    prompt_lens: &[usize],
    step_rows: usize,
    merge_on: bool,
    merge_rows: usize,
    decode_bound: usize,
) -> usize {
    let step = step_rows.max(1);
    // The merged call consumes one step-wide first chunk per sequence and states
    // its own row count as the bound.
    let mut widest = if merge_on { merge_rows } else { 0 };
    for &len in prompt_lens {
        let first = len.min(step);
        // With the merge on, the remaining chunks start after that first chunk,
        // so their widest is `len - first` clipped to one step. With it off the
        // whole prompt is chunked from 0.
        let chunk = if merge_on {
            (len - first).min(step)
        } else {
            first
        };
        widest = widest.max(chunk);
    }
    widest.max(decode_bound).max(1)
}

/// R4-5d-1b (M8-6a R4-5d-1): products of phase A (first half of attention) that cross into B/C.
struct LayerAOut {
    epu: usize,
    selected_all: Vec<i32>,
    weights_all: Vec<f32>,
    dev_route: bool,
    seam_t0: Option<std::time::Instant>,
    hc_layer: u32,
}

/// R4-5d-2b-1 (M8-6a R4-5d-1 S14.6): products of layer_a -- per-layer state carried from phase A
/// into B/C.
/// Pure refactor: the default single-owner path consumes it field by field inside this file's
/// layer loop; behavior is bit-for-bit unchanged.
struct LayerAState {
    a: LayerAOut,
    emits: Vec<u32>,
    dec_batch: bool,
    gp: Option<GpuProfGuard>,
}


/// Stage-2 W1b: block-level routed-MoE scratch view for the device legs.
///
/// The routed-MoE device entries historically read and write `State` fields
/// directly; the DP continuous-batch lane drives ONE block-level MoE hook per
/// layer (see `layer_moe`) whose callback cannot borrow any single sequence's
/// `State`. This view carries exactly the buffers the static device leg touches
/// (`IG_EP_STATIC_DEV=1`), so the same kernel chain runs from a caller-owned
/// scratch instead. `State` supplies the same buffers in `dsv4_moe_static`;
/// no math is duplicated.
struct MoeStaticScratch<'a> {
    expert_ptrs: &'a mut ig_kernels::DeviceBuf,
    router_selected: &'a mut ig_kernels::DeviceBuf,
    router_weights: &'a mut ig_kernels::DeviceBuf,
    xq: &'a mut ig_kernels::DeviceBuf,
    moe_mid: &'a mut ig_kernels::DeviceBuf,
    midq: &'a mut ig_kernels::DeviceBuf,
}

/// Stage-2 W1b: self-owned device scratch for the block-level routed-MoE
/// device leg (the `moerunner::run_device_cached_dist_resident_dev` precedent:
/// the caller owns the scratch, the hook owns no sequence state).
///
/// Row capacity = the RECEIVE-row capacity of one dispatch (the static receive
/// bound `world * bound_r`), because that is the row count the routed-MoE
/// device entries walk (`expert_ptrs` / `midq` are slot-indexed by it). The
/// buffers mirror the `State` allocation of the same names:
///   normed / router_selected / router_weights / xq   (dispatch staging)
///   expert_ptrs / moe_mid / midq                     (static device leg)
/// `moe_out` is the RECEIVE-row expert partial: the serial State lane writes
/// `State::moe_out` (sized `max_batch * world`) and the block hook packs that
/// buffer for the combine; the batch lane therefore needs its own receive-row
/// output buffer, because `MoeLayerHookDev::outs[0]` (`bc.moe_blk`) is only
/// block-row sized. The combined block rows are unpacked into `outs[0]` after
/// the combine, exactly like the State lane.
pub struct MoeDevScratch {
    rows: usize,
    normed: ig_kernels::DeviceBuf,
    router_selected: ig_kernels::DeviceBuf,
    router_weights: ig_kernels::DeviceBuf,
    xq: ig_kernels::DeviceBuf,
    expert_ptrs: ig_kernels::DeviceBuf,
    moe_mid: ig_kernels::DeviceBuf,
    midq: ig_kernels::DeviceBuf,
    moe_out: ig_kernels::DeviceBuf,
    /// Stage-2 P2s (DS_EXPERT_DG=1 only): the adopted native FP8 lane plus the
    /// small device dispatch tables the masked expert chain consumes. `None`
    /// on the default path, where the Q8/dp4a static chain is untouched.
    #[cfg(ig_fp8_gemm)]
    dg: Option<DgBatchScratch>,
}

/// P2-M4 prefill (`IG_EXPERT_TRTLLM_PREFILL=1`, default off): the dispatch
/// tables of a receive that does NOT fit the masked capacity.
///
/// The masked lane's merged tables are sized and DG-encoded at `T` (one
/// alignment step), and the plan decodes `expert * T + i`. A batch prefill block
/// is up to the prepare capacity, so it needs its own set, encoded at `cap`
/// instead: the plan is told that exact stride through
/// `dg_trtllm_fp4_launch`'s `t_cap`. Nothing here is shared with the decode arm,
/// so arming the switch cannot perturb the decode path's table bytes.
#[cfg(ig_fp8_gemm)]
struct DgPrefillTables {
    /// Receive capacity the tables are sized for: the PREFILL capacity
    /// (`moe_trtllm::prefill_rows_cap()`), which equals the prepared `rows_cap`
    /// only when `IG_EXPERT_TRTLLM_PHASE_CAP` is off (with it on, the plan is
    /// prepared at the decode width and grown at the prefill seam).
    cap: usize,
    /// `bounds | ids | slot_off | slot_counts | counts` per chain plus the
    /// shared `src_row`, both at the capacity stride.
    merge: DgMergeTables,
    /// Router weights `[k][cap]`, written by `dev_csr_merged` at the REAL rows
    /// stride and read the same way by the finalize.
    wslot: ig_kernels::DeviceBuf,
}

/// Stage-2 P2s: per-receive-step state of the DG masked expert chain on the
/// block-level device lane.
///
/// `run_routed_moe_dev_scratch` cannot borrow a `State` (the block hook spans
/// several sequences), so the caller hands the scratch the primary sequence's
/// already-built [`Fp8DevInLane`] via [`MoeDevScratch::adopt_fp8_lane`]. That
/// lane is dead weight on this path -- every routed MoE layer runs from the
/// scratch -- so adopting it costs no second copy of the expert arena.
///
/// What this adds beyond the lane is only the DeepGEMM device dispatch table
/// the masked chain reads: one `bounds | ids` row per routed slot, the matching
/// per-expert `masked_m` counts, the per-slot router weights and the per-slot
/// partial the accumulate consumes. All of it is sized and written on the host
/// before the forward, so a recorded step never allocates or reads back.
#[cfg(ig_fp8_gemm)]
struct DgBatchScratch {
    /// Adopted native FP8 lane: per-layer merged gate|up arenas plus the
    /// preallocated masked-chain scratch buffers.
    lane: Box<Fp8DevInLane>,
    /// Global -> local expert map `[n_expert]` the device CSR build consumes
    /// (-1 = not owned by this rank).
    local_dev: ig_kernels::DeviceBuf,
    /// Per-slot masked dispatch table `[k][2*(n_local+1) + rows_cap + 2]` ints:
    /// `bounds[n_local+1] | ids[rows_cap]`.
    tab: ig_kernels::DeviceBuf,
    /// Per-slot per-expert row counts `[k][n_local]`, i.e. the masked_m operand
    /// of the merged gate|up and down masked GEMMs. Device data; empty experts
    /// stay represented by a count of 0.
    counts: ig_kernels::DeviceBuf,
    /// Per-slot router weights `[k][rows_cap]` the weighted scatter applies.
    wslot: ig_kernels::DeviceBuf,
    /// Per-slot padded-source gather `[k][rows_cap]`; the device CSR kernel
    /// writes it for the contiguous lane's mid quantiser, which the masked
    /// chain does not run.
    ids_pad: ig_kernels::DeviceBuf,
    /// One slot's weighted scatter destination `[rows_cap][n_embd]` f32.
    out: ig_kernels::DeviceBuf,
    /// Local experts of the adopted lane (groups of the masked layout).
    n_local: usize,
    /// Fixed masked capacity T = `mk_alignment` (the decode receive bound).
    t: usize,
    /// Routed slots per token (`n_expert_used`).
    k: usize,
    /// Row capacity the table views are sized for (== `t`; a decode step's
    /// receive width provably fits, a larger prefill chunk keeps Q8).
    rows_cap: usize,
    /// Stage-2 S1 merged-chain tables (`IG_EXPERT_CHAIN_MERGE=1` or
    /// `IG_EXPERT_ONE_CHAIN=1`); `None` when both arms are off, so the default
    /// lane allocates nothing new.
    merge: Option<DgMergeTables>,
    /// P2-M4 prefill (`IG_EXPERT_TRTLLM_PREFILL=1`, default off): the same
    /// tables for a receive WIDER than the masked capacity, encoded at the
    /// prepare capacity. `None` unless the switch is armed, so the default lane
    /// allocates exactly what it did before.
    prefill: Option<DgPrefillTables>,
    /// Stage-2 round-6 (`IG_EXPERT_CHAIN_STREAMS=n>=2`, default off): one
    /// masked-chain scratch per overlapped chain, so two chains running at the
    /// same time never share the activation / gate|up / mid / down buffers. The
    /// deferred accumulate reads each chain's `down_d` (the bf16 emit) after the
    /// join, which is why the buffers are per chain and not reused per wave.
    /// Empty unless the switch is armed, so the default lane allocates nothing.
    chain_scratch: Vec<Fp8FfnScratch>,
    /// The n side streams the wave's chains run on (one chain per stream).
    chain_streams: Vec<ig_kernels::SideStream>,
    /// One fork event per stream: recorded on the caller stream, waited on the
    /// chain's stream (the shipped combine side-stream pattern, ig-ep-cli.rs
    /// `ev_rowout.record` / `wait_on(&side)`).
    chain_fork: Vec<ig_kernels::XEvent>,
    /// One join event per stream: recorded on the chain's stream, waited on the
    /// caller stream before the ordered accumulate (the same pattern's
    /// `ev_combine.record_on(&side)` / `wait`).
    chain_join: Vec<ig_kernels::XEvent>,
    /// Stage-2 SO-3: per-layer eligibility of the single-chain arm, `[n_layer]`
    /// (`one_chain_layer_eligibility`). Empty unless `IG_EXPERT_ONE_CHAIN=1`, so
    /// the default lane carries no host state either.
    one_chain_layer_ok: Vec<bool>,
    /// Stage-2 round-5 W0 (`IG_EXPERT_STATS=1`, diagnostic only): the per-step
    /// expert-touch staging. `None` unless the probe is armed, so the default
    /// lane allocates no buffer, issues no copy and reads nothing back.
    stats: Option<DgStatsScratch>,
}

/// Stage-2 round-5 W0 (`IG_EXPERT_STATS=1`, DIAGNOSTIC ONLY): the per-step
/// expert-touch staging of the merged DG masked chain.
///
/// The chain's `masked_m` operand is the device-written per-expert count row
/// (`DgBatchScratch::counts` on the per-slot arm, the merged table's per-chain
/// `counts` region on this one). It is device data on every shipped path and is
/// never read back; this staging exists only while the probe is armed:
///   - `counts_dev` holds one `n_local`-u32 copy per (layer, chain), written by
///     ONE device-to-device copy per chain immediately after the layer's CSR
///     build -- inside the recorded region, like the CSR build it reads, so the
///     step body stays host-free and a replay stages exactly what it recorded;
///   - `host` is the single pinned D2H destination: ONE async copy of the whole
///     step (`n_layer * k * n_local * 4` bytes) plus ONE sync at the step end
///     builds the histogram on the host;
///   - `ran` records, per layer, how many chains the host-executed step staged,
///     so the histogram folds exactly the slots that ran. It is host-static per
///     call shape (the same property the whole-step graph key pins), and the
///     flush refuses to read it when the receive exceeds the masked capacity T
///     (then no layer staged anything and the slots would be stale).
#[cfg(ig_fp8_gemm)]
struct DgStatsScratch {
    /// Per-(layer, chain) `n_local`-u32 copies of the chain's `masked_m` row.
    counts_dev: ig_kernels::DeviceBuf,
    /// Pinned host mirror of `counts_dev` (the one D2H destination per step).
    host: ig_kernels::DeviceBuf,
    /// Chains staged by the last host-executed step, per layer (`0` = none).
    ran: Vec<u32>,
    /// Bytes of `counts_dev` / `host` (the one per-step readback size).
    bytes: usize,
    /// Routed slots per token (the staging stride's chain axis). A layer never
    /// runs more merged chains than slots.
    k: usize,
    /// Local experts of the adopted lane (`n_local`).
    n_local: usize,
    /// Masked capacity T (a receive wider than T cannot run the chain).
    t: usize,
    /// Decode steps flushed so far (0 = the summary has nothing to report).
    steps: u64,
    /// Cumulative (layer, expert) accumulator over every flushed step.
    total: ExpertStatsAcc,
    /// Layers staged over the run (the per-layer denominators).
    layers_total: u64,
    /// Largest per-layer touched-expert count over the run.
    tl_max: u64,
    /// CHAIN-level accumulator over the run: the `masked_m` operands the
    /// per-chain masked GEMMs actually consume. An expert touched by two chains
    /// of the same layer is counted (and its weights are read) twice, so this is
    /// the BYTE view of the probe; `total` is the distinct-expert (union) view.
    ch_total: ExpertStatsAcc,
}

/// Stage-2 S1b: the merged-chain dispatch tables of one layer's DG lane.
///
/// One layer runs `n_chain = ceil(k / g_slots)` merged chains of `g_slots`
/// routed slots each. `g_slots` is free as long as the receive fits the masked
/// capacity (`rows <= T`), because a chain's per-expert merged count is bounded
/// by `rows` (distinct experts inside a recv row): S1b uses
/// `g_slots = floor(T / rows)`, the SO-3 single-chain arm uses `k`. `mtab`
/// therefore carries `k` regions (the worst case `g_slots == 1`, i.e. one chain
/// per slot), each sized from the host-static shapes (`k`, `rows_cap = T`,
/// `n_local`) and laid out as `bounds | ids | slot_off | slot_counts | counts`;
/// `src_row` is shared by all chains and indexed by GLOBAL slot, so a chain is
/// handed a window of it and the accumulate reads the slots of its chain in
/// global slot order.
///
/// Everything is allocated once in `adopt_fp8_lane` and only ever written
/// device-side: a recorded step allocates nothing and reads nothing back, and
/// the number of chains (hence of launches) is a function of the same host-static
/// call shape (`rows`) the lane's graph key pins.
#[cfg(ig_fp8_gemm)]
struct DgMergeTables {
    /// `k` chain regions of [`Self::region_ints`] ints each.
    mtab: ig_kernels::DeviceBuf,
    /// Per-(global slot, recv row) masked row map, `k * rows_cap` ints.
    src_row: ig_kernels::DeviceBuf,
}

/// One chain's non-owning views into [`DgMergeTables`] plus the slot window of
/// the shared `src_row` / `wslot` arrays the chain owns.
#[cfg(ig_fp8_gemm)]
struct DgMergeChainView {
    bounds: DeviceBuf,
    ids: DeviceBuf,
    counts: DeviceBuf,
    src_row: DeviceBuf,
    wslot: DeviceBuf,
}

/// One chain region's layout, in ints. Pure host arithmetic so the stride and
/// the field offsets can be unit-tested without a device (a wrong stride is a
/// silent cross-chain table corruption, not a crash).
#[allow(dead_code)]
struct DgMergeRegion {
    /// `bounds` ints (`n_local + 1`).
    nb: usize,
    /// `ids` ints, sized for the WORST case (`k` slots in one chain).
    ids_cap: usize,
    /// `slot_off` / `slot_counts` ints each (`k * n_local`).
    slot_n: usize,
    /// Ints per region: bounds | ids | slot_off | slot_counts | counts.
    ints: usize,
}

#[allow(dead_code)]
fn dg_merge_region(k: usize, n_local: usize, rows_cap: usize) -> DgMergeRegion {
    let k = k.max(1);
    let n_local = n_local.max(1);
    let nb = n_local + 1;
    let ids_cap = k * rows_cap.max(1);
    let slot_n = k * n_local;
    DgMergeRegion {
        nb,
        ids_cap,
        slot_n,
        ints: nb + ids_cap + 2 * slot_n + n_local,
    }
}

#[cfg(ig_fp8_gemm)]
impl DgMergeTables {
    /// Ints per chain region (see [`dg_merge_region`]).
    fn region_ints(k: usize, n_local: usize, rows_cap: usize) -> usize {
        dg_merge_region(k, n_local, rows_cap).ints
    }

    fn alloc(k: usize, n_local: usize, rows_cap: usize) -> Result<Self> {
        let regions = k.max(1) * Self::region_ints(k, n_local, rows_cap);
        Ok(Self {
            mtab: ig_kernels::DeviceBuf::alloc(regions * 4)?,
            src_row: ig_kernels::DeviceBuf::alloc(k.max(1) * rows_cap.max(1) * 4)?,
        })
    }

    /// Views of chain `c` (its first global slot is `slot0 = c * g_slots`) and
    /// of that chain's `ns` slots of the shared `src_row` / `wslot` arrays.
    #[allow(clippy::too_many_arguments)]
    fn chain_view(
        &self,
        c: usize,
        k: usize,
        n_local: usize,
        rows_cap: usize,
        rows: usize,
        slot0: usize,
        ns: usize,
        wslot: &DeviceBuf,
    ) -> DgMergeChainView {
        let r = dg_merge_region(k, n_local, rows_cap);
        let base = c * r.ints * 4;
        let view = |off: usize, bytes: usize| {
            DeviceBuf::from_dev_ptr(self.mtab.ptr_at(off) as *mut std::ffi::c_void, bytes)
        };
        DgMergeChainView {
            bounds: view(base, r.nb * 4),
            ids: view(base + r.nb * 4, r.ids_cap * 4),
            counts: view(base + (r.nb + r.ids_cap + 2 * r.slot_n) * 4, n_local.max(1) * 4),
            src_row: DeviceBuf::from_dev_ptr(
                self.src_row.ptr_at(slot0 * rows * 4) as *mut std::ffi::c_void,
                ns * rows * 4,
            ),
            wslot: DeviceBuf::from_dev_ptr(
                wslot.ptr_at(slot0 * rows * 4) as *mut std::ffi::c_void,
                ns * rows * 4,
            ),
        }
    }
}

/// Stage-2 S1b: how many routed slots one merged chain may cover.
///
/// `g_slots = clamp(floor(T / rows), 1, k)` keeps every S1b chain's table budget
/// at `g_slots * rows <= T`, i.e. it is the grouping the pre-SO-3 table sizing
/// was derived from, and it provably fits the masked layout's `T` rows per
/// expert with no readback and no dependence on the routing. The tighter
/// per-expert bound this model's router allows is `rows` (see
/// [`one_chain_group_slots`]); the SO-3 single-chain arm uses that to merge all
/// `k` slots. `rows > T` (a receive the masked chain cannot hold at all) returns
/// 0, which the layer path reports as the named capacity skip and serves with
/// the per-slot chains.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn merge_group_slots(t: usize, rows: usize, k: usize) -> usize {
    if t == 0 || rows == 0 || k == 0 || rows > t {
        return 0;
    }
    (t / rows).clamp(1, k)
}

/// Chains per layer for a group of `g_slots` slots: `ceil(k / g_slots)`.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn merge_chain_count(k: usize, g_slots: usize) -> usize {
    if k == 0 || g_slots == 0 {
        return 0;
    }
    k.div_ceil(g_slots)
}

/// Stage-2 SO-3: how many routed slots ONE masked chain may cover.
///
/// `IG_EXPERT_ONE_CHAIN=1` puts every routed slot of the layer into a single
/// masked chain, i.e. the grouping is `k` (never `floor(T/rows)`), so the whole
/// layer is one `quant -> gate|up -> silu -> down -> accumulate` sequence
/// instead of `ceil(k / g_slots)` of them. The masked layout still gives each
/// expert `T` rows, so the admission test is the per-expert merged count bound.
///
/// For this model's router that bound is `rows`, not `g_slots * rows`: the k
/// selected experts of one recv row are DISTINCT (`router_select_kernel` clears
/// every winner before it searches for the next one, ig_kernels.cu:1737), so a
/// recv row can name a given expert in at most one slot and an expert's merged
/// count over ALL k slots is at most the number of recv rows. A hash layer
/// replaces that selection with the checkpoint's `tid2eid` row, so the premise is
/// checked against the host table at adopt (`one_chain_layer_eligibility`).
///
/// Returns `k` when the bound provably fits (`rows <= T`), else 0: the layer
/// path then reports the named skip and keeps the current path. `rows > T` is
/// the R=8 lane's 64-row receive at `DS_EXPERT_T=32`, where one expert can hold
/// more rows than a masked group has.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn one_chain_group_slots(t: usize, rows: usize, k: usize) -> usize {
    if t == 0 || rows == 0 || k == 0 || rows > t {
        return 0;
    }
    k
}

/// Compare one device-written i32 table field against the host reference and
/// name the first difference.
#[allow(dead_code)]
fn dg_merge_table_diff(field: &str, got: &[i32], want: &[i32]) -> Option<String> {
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g != w {
            return Some(format!(
                "EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=table_selfcheck field={field} index={i} device={g} host={w}"
            ));
        }
    }
    None
}

/// Same for the per-pair router weights (compared on the f32 bit pattern, so a
/// sign of zero would also be a mismatch).
#[allow(dead_code)]
fn dg_merge_table_diff_f32(field: &str, got: &[f32], want: &[f32]) -> Option<String> {
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if g.to_bits() != w.to_bits() {
            return Some(format!(
                "EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=table_selfcheck field={field} index={i} device={} host={}",
                g.to_bits(),
                w.to_bits()
            ));
        }
    }
    None
}

/// One chain's device tables after the readback: the comparison input of the
/// adopt-time self-check. Host data only, so the verification below is
/// unit-testable without a device.
#[allow(dead_code)]
#[derive(Default)]
struct DgMergeChainGot {
    bounds: Vec<i32>,
    ids: Vec<i32>,
    counts: Vec<i32>,
    src_row: Vec<i32>,
    wslot: Vec<f32>,
}

/// Stage-2 S1b/C: compare one chain's read-back tables with the host reference.
///
/// Both sides are CHAIN-LOCAL: the reference's `src_row` / `wslot` hold exactly
/// the chain's `ns * rows` pairs, and `chain_view` narrows the shared,
/// global-slot indexed device arrays to that same window before the readback, so
/// no global-slot offset may be applied here. Applying one is what panicked in
/// the S1b lease at the 64-row shape (`range end index 256 out of range for
/// slice of length 128`, chain 1 of 3): the check sliced a chain-local reference
/// with a global pair window. Lengths are asserted explicitly so a sizing
/// mistake is a named refusal, never an index panic.
#[allow(dead_code)]
fn dg_merge_chain_verify(got: &DgMergeChainGot, want: &MergedSlotCsr) -> Option<String> {
    let lens = [
        ("bounds", got.bounds.len(), want.bounds.len()),
        ("ids", got.ids.len(), want.ids.len()),
        ("counts", got.counts.len(), want.counts.len()),
        ("src_row", got.src_row.len(), want.src_row.len()),
        ("wslot", got.wslot.len(), want.wslot.len()),
    ];
    for (field, device, host) in lens {
        if device != host {
            return Some(format!(
                "EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=table_selfcheck_len field={field} device={device} host={host}"
            ));
        }
    }
    let checks = [
        dg_merge_table_diff("bounds", &got.bounds, &want.bounds),
        dg_merge_table_diff("ids", &got.ids, &want.ids),
        dg_merge_table_diff("counts", &got.counts, &want.counts),
        dg_merge_table_diff("src_row", &got.src_row, &want.src_row),
        dg_merge_table_diff_f32("wslot", &got.wslot, &want.wslot),
    ];
    checks.into_iter().flatten().next()
}

/// Stage-2 S1b: prove the device chain-table build against the host reference
/// before any step is recorded.
///
/// The merged arm's correctness rests on device-written tables (per-chain merged
/// counts, group-major/slot-major row order, the global-slot `src_row` map and
/// per-slot weights); a wrong table would silently mis-route expert rows on the
/// GPU, which no sandbox test can catch. This builds the tables for one shape
/// with the real device kernel during `adopt_fp8_lane` -- host side, outside any
/// capture -- reads them back once and compares every chain against
/// [`merged_slot_chain_csr`]. A mismatch refuses the arm loudly instead of
/// producing wrong tokens; a match is the constructive evidence that the two
/// writers agree. Three receives are checked so every grouping regime the lane
/// can see is covered: `rows = 8` (the widest group, one chain), `rows = 64` (the
/// short lane's receive at T=128/256, i.e. 2/4 slots per chain) and `rows = T`
/// (the narrowest, one chain per slot).
///
/// `one_chain` additionally checks the SO-3 grouping (`g_slots = k`, one chain
/// for the whole layer) on every receive that passes its capacity proof, so the
/// single chain's table is verified with the same constructive evidence before a
/// captured step can replay it.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
fn fp8_dg_merge_table_selfcheck(
    m: &mut DgMergeTables,
    local_dev: &DeviceBuf,
    local_host: &[i32],
    wslot: &mut DeviceBuf,
    n_expert: usize,
    n_local: usize,
    k: usize,
    t: usize,
    one_chain: bool,
) -> Result<()> {
    let mut shapes = vec![8usize.min(t), 64usize.min(t), t];
    shapes.sort_unstable();
    shapes.dedup();
    // (rows, g_slots, one_chain) pairs to verify: the S1b grouping of every
    // receive, plus the SO-3 single chain wherever its `rows <= T` admission test
    // holds.
    let mut cases: Vec<(usize, usize, bool)> = Vec::new();
    for &rows in &shapes {
        let g_slots = merge_group_slots(t, rows, k);
        if g_slots > 0 {
            cases.push((rows, g_slots, false));
        }
        if one_chain {
            let g = one_chain_group_slots(t, rows, k);
            if g > 0 && !cases.iter().any(|&(r, s, _)| r == rows && s == g) {
                cases.push((rows, g, true));
            }
        }
    }
    for (rows, g_slots, one_chain_case) in cases {
        let n_chain = merge_chain_count(k, g_slots);
        let pairs = rows * k;
        let mut owned = vec![-1i32; n_local.max(1)];
        for (g, &l) in local_host.iter().enumerate() {
            if l >= 0 && (l as usize) < n_local {
                owned[l as usize] = g as i32;
            }
        }
        let remote = local_host
            .iter()
            .position(|&l| l < 0)
            .map_or(-1i32, |g| g as i32);
        let mut sel = vec![-1i32; pairs];
        let mut wt = vec![0f32; pairs];
        for i in 0..pairs {
            sel[i] = if i % 7 == 3 {
                -1
            } else if i % 5 == 2 {
                remote
            } else {
                owned[i % n_local.max(1)]
            };
            wt[i] = 0.0625 * (i as f32 + 1.0);
        }
        let mut sel_d = DeviceBuf::alloc(pairs * 4)?;
        let mut wt_d = DeviceBuf::alloc(pairs * 4)?;
        sel_d.write(0, ig_kernels::as_bytes(&sel))?;
        wt_d.write(0, ig_kernels::as_bytes(&wt))?;
        ig_kernels::deepgemm_abi::dev_csr_merged(
            &sel_d,
            &wt_d,
            local_dev,
            n_expert,
            rows,
            k,
            0,
            g_slots,
            n_local,
            t,
            t,
            &mut m.mtab,
            &mut m.src_row,
            wslot,
            n_chain,
            std::ptr::null_mut(),
        )
        .map_err(|e| {
            format!("EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=table_selfcheck_dev_csr: {e}")
        })?;
        ig_kernels::sync()?;
        for c in 0..n_chain {
            let slot0 = c * g_slots;
            let ns = g_slots.min(k - slot0);
            let Some(want) =
                merged_slot_chain_csr(&sel, &wt, local_host, n_expert, rows, k, slot0, ns, n_local, t)
            else {
                return Err(
                    "EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=table_selfcheck_reference: the host reference refused the self-check shapes"
                        .into(),
                );
            };
            // `chain_view` narrows the shared src_row/wslot arrays to this
            // chain's slot window, so every read below is chain-local: the read
            // lengths are exactly the lengths the host reference produced for
            // THIS chain (verified explicitly, never indexed by a global slot).
            let v = m.chain_view(c, k, n_local, t, rows, slot0, ns, wslot);
            let got = DgMergeChainGot {
                bounds: v.bounds.read_i32(n_local + 1)?,
                ids: v.ids.read_i32(want.ids.len())?,
                counts: v.counts.read_i32(n_local)?,
                src_row: v.src_row.read_i32(ns * rows)?,
                wslot: v.wslot.read_f32(ns * rows)?,
            };
            if let Some(msg) = dg_merge_chain_verify(&got, &want) {
                return Err(msg.into());
            }
        }
        eprintln!(
            "ds: EXPERT_CHAIN_MERGE table selfcheck OK (device dev_csr_merged vs host reference: bounds/ids/counts/src_row/wslot, rows={rows} slots={k} T={t} g_slots={g_slots} chains={n_chain} grouping={})",
            if one_chain_case { "one_chain" } else { "s1b" }
        );
    }
    Ok(())
}


/// Packed byte width of one quantized latent row for the given kvq codec.
/// Mirrors the `kv_row` closure in engine lib.rs (setup) so the per-token
/// ring/comp writes agree with the cache allocation.
const fn kv_row(hd: usize, kvq: u32) -> usize {
    match kvq {
        0 => hd * 4,
        1 | 3 => hd + 4,       // fp8/int8: per-row f32 scale
        2 => hd * 2,           // fp16
        4 => (hd / 32) * 34,   // q8_0: 34 B / 32 elems
        5 => (hd / 32) * 18,   // q4_0: 18 B / 32 elems
        6 => (hd / 32) * 14,   // turbo3: f16 norm + 8B qs + 4B signs / 32 elems
        7 => (hd / 32) * 10,   // turbo2: f16 norm + 8B qs / 32 elems
        8 => (hd / 128) * 52,  // turbo3_tcq: f16 norm + 49B packed / 128 elems
        9 => (hd / 128) * 36,  // turbo2_tcq: f16 norm + 33B packed / 128 elems
        10 => (hd / 128) * 20, // turbo1_tcq: f16 norm + 17B packed / 128 elems
        _ => hd * 4,
    }
}

const NEG_INF: f32 = -1.0e30; // DS4_NEG_INF (finite on purpose)
/// Batched prefill chunk width (the per-token interleave keeps the SWA
/// ring correct within a chunk).
/// RC2-C: default is 64 (was 16). `IG_T_MAX` still
/// overrides it at runtime (16..512). EP8 8-card evidence: prefill 16->64 is
/// 1.83-2.19x with unchanged TPOT, peak VRAM +4.9%/card, and the full-vocab TF
/// drift gate PASSes (max|dlogit| 1.474 <= precedent 2.4736). Accepted cost:
/// real greedy output may diverge in the first 1-2 tokens (8/12 configs, LEGACY
/// reference). Rollback is zero-code: `IG_T_MAX=16`.
const T_MAX: usize = 64;

/// Stage-1.4 PREFILL-A: hard ceiling of the routed-MoE prefill step
/// (`IG_PREFILL_MOE_STEP`). The EP static receive bound is `world * step`
/// padded rows and the slot-indexed routed-MoE scratch is sized for exactly
/// that, so a step above this ceiling is refused loudly, never clamped.
///
/// Stage-2 T-1 (route 3 / TTFT: chunk capacity, 0-lease audit): this constant is
/// the FACTORY TIER of `IG_PREFILL_MOE_STEP_CAP` (unset keeps it). Raising the
/// ceiling is a tier decision, not a free knob: the step width also lifts the
/// `State::max_batch` floor (lib.rs `mb`), the row basis (`prefill_alloc_rows`)
/// and therefore every row-sized prefill buffer, the receive scratch and the
/// decode graph key. Each tier therefore carries its own validation record.
///
/// Parent order 2026-10-12 (B-1): raised 512 -> 2048, because the long-cell x
/// tier-2048 combination was blocked by this ceiling: `fp8_devcsr_max_rows()` is
/// `world * step`, so rows 16384 (step 2048) were reachable only through
/// `IG_PREFILL_MOE_STEP_CAP`, while the width itself needs `IG_PREFILL_MOE_STEP`.
/// 2048 is the A-prime usable ceiling: a measured bisect of the mechanism ran
/// tier 4096 on the A-prime lane and it failed on all 8 ranks with an illegal
/// access in the device-CSR chain (`IG_FP8_DEVCSR=0` cleared it), so 4096 stays
/// out of reach and above the factory ceiling. Unset keeps
/// t_max (64) bit for bit; a value above this ceiling still panics with
/// `IG_PREFILL_MOE_STEP_REFUSED` (never clamped).
pub const PREFILL_MOE_STEP_MAX: usize = 2048;

/// Stage-2 T-1: the declared ceiling tiers of `IG_PREFILL_MOE_STEP_CAP`. A
/// value outside this set is refused loudly and never clamped: an undeclared
/// ceiling would move the batch floor, the row basis and the graph key without
/// its own same-lease validation (the whole point of the tier list). Adding a
/// tier = adding it here plus giving it its own A/B record.
pub const PREFILL_MOE_STEP_TIERS: [usize; 3] = [512, 2048, 4096];

/// Stage-2 T-1: the ceiling-tier selector (env-driven, same `IG_` family as the
/// step it bounds). Unset / empty keeps `PREFILL_MOE_STEP_MAX` (2048) bit for bit.
pub const PREFILL_MOE_STEP_CAP_ENV: &str = "IG_PREFILL_MOE_STEP_CAP";

/// Stage-2 T-1: the A-prime short-cell guard arm-witness
/// (`IG_PREFILL_STEP_MIN_PROMPT`, tokens). It is REQUIRED whenever a raised
/// ceiling is armed and ignored at the factory tier.
///
/// Why a witness and not a gate: the A-prime native lane is slower on the short
/// cell (TTFT 1.29x fast / 1.80x det) and the suspected
/// cause is exactly the prefill chunk configuration this ceiling moves
/// (`ep_expert` cell-invariant term 2445.8 ms, 98.5% of the short-cell expert
/// window). The threshold VALUE must come from a same-lease cell scan and must
/// never be an inferred number, so the engine can only require
/// that a threshold has been declared -- it cannot validate the value. Arming a
/// raised ceiling without the witness is refused loudly.
pub const PREFILL_STEP_MIN_PROMPT_ENV: &str = "IG_PREFILL_STEP_MIN_PROMPT";

/// Stage-2 T-1: pure parse of `IG_PREFILL_MOE_STEP_CAP` (the env read is split
/// out so the decision is unit-testable without touching the process env).
/// `None` / empty -> the factory tier; a value outside `PREFILL_MOE_STEP_TIERS`
/// is refused, never clamped.
pub fn parse_step_cap(raw: Option<&str>) -> std::result::Result<usize, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(PREFILL_MOE_STEP_MAX),
        Some(s) => match s.parse::<usize>() {
            Ok(n) if PREFILL_MOE_STEP_TIERS.contains(&n) => Ok(n),
            _ => Err(format!(
                "IG_PREFILL_MOE_STEP_CAP_REFUSED: IG_PREFILL_MOE_STEP_CAP={s:?} is not a declared tier {PREFILL_MOE_STEP_TIERS:?} (unset keeps {PREFILL_MOE_STEP_MAX}); refusing instead of clamping - a ceiling moves the batch floor, the row basis and the graph key, so each tier is validated on its own"
            )),
        },
    }
}

/// Stage-2 T-1: pure parse of `IG_PREFILL_STEP_MIN_PROMPT`. `None` / empty /
/// "0" -> no witness declared; a non-numeric value is refused (a silently
/// different short-cell boundary would look like the default lane).
pub fn parse_step_min_prompt(
    raw: Option<&str>,
) -> std::result::Result<Option<usize>, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(None),
        Some(s) => match s.parse::<usize>() {
            Ok(n) => Ok(Some(n)),
            Err(_) => Err(format!(
                "IG_PREFILL_STEP_MIN_PROMPT_REFUSED: IG_PREFILL_STEP_MIN_PROMPT={s:?} is not a token count; refusing (unset = no short-cell boundary declared)"
            )),
        },
    }
}

/// Stage-2 T-1: pure tier resolution plus the A-prime short-cell guard coupling.
/// Returns `(ceiling, min_prompt)` with `min_prompt == 0` meaning "no witness".
pub fn resolve_step_cap(
    cap_raw: Option<&str>,
    guard_raw: Option<&str>,
) -> std::result::Result<(usize, usize), String> {
    let cap = parse_step_cap(cap_raw)?;
    let guard = parse_step_min_prompt(guard_raw)?;
    // B-1 (parent order 2026-10-12): only a ceiling ABOVE the factory raises the
    // prefill chunk configuration, so only that direction needs the witness.
    // Arming a lower tier (e.g. 512 while the factory is 2048) is a narrowing and
    // stays free, which also keeps the historical tier-512 arms runnable.
    if cap > PREFILL_MOE_STEP_MAX && guard.is_none() {
        return Err(format!(
            "IG_PREFILL_MOE_STEP_CAP_REFUSED: ceiling {cap} (factory {PREFILL_MOE_STEP_MAX}) requires the A-prime short-cell guard arm-witness {PREFILL_STEP_MIN_PROMPT_ENV}=<N tokens>; the raised ceiling moves the prefill chunk configuration, which is the suspected cause of the A-prime short-cell regression (TTFT 1.29x fast / 1.80x det), so it is refused until a short-cell boundary is declared - the threshold value itself comes from the same-lease cell scan"
        ));
    }
    Ok((cap, guard.unwrap_or(0)))
}

/// Stage-2 T-1: resolve the tier once per process (both accessors share one
/// latch, so the ceiling and the witness can never disagree with themselves).
fn step_tier() -> (usize, usize) {
    static V: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let cap_raw = std::env::var(PREFILL_MOE_STEP_CAP_ENV).ok();
        let guard_raw = std::env::var(PREFILL_STEP_MIN_PROMPT_ENV).ok();
        match resolve_step_cap(cap_raw.as_deref(), guard_raw.as_deref()) {
            Ok((cap, guard)) => {
                if cap != PREFILL_MOE_STEP_MAX {
                    let dir = if cap > PREFILL_MOE_STEP_MAX { "raised" } else { "lowered" };
                    eprintln!(
                        "ds: {PREFILL_MOE_STEP_CAP_ENV}={cap} (factory {PREFILL_MOE_STEP_MAX}); prefill step ceiling {dir} to tier {cap} on rows, A-prime short-cell guard {PREFILL_STEP_MIN_PROMPT_ENV}={guard} declared (the kernel set below the threshold is the lease criterion, not checked here)"
                    );
                }
                (cap, guard)
            }
            Err(e) => panic!("{e}"),
        }
    })
}

/// Stage-2 T-1: the armed ceiling tier (rows). Read once per process.
pub fn prefill_step_cap() -> usize {
    step_tier().0
}

/// Stage-2 T-1: the declared short-cell boundary in tokens (0 = none declared;
/// always 0 at the factory tier).
pub fn prefill_step_min_prompt() -> usize {
    step_tier().1
}

/// Stage-1.4 PREFILL-A: the pure step resolver behind `prefill_moe_step()`.
/// Unset / empty / "0" keeps the historical width `t_max`; a set value must be
/// a power of two in `[t_max, cap]` and is refused (never clamped) otherwise.
pub fn resolve_prefill_moe_step(
    raw: Option<&str>,
    tm: usize,
    cap: usize,
) -> std::result::Result<usize, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(tm),
        Some(s) => match s.parse::<usize>() {
            Ok(n) if (tm..=cap).contains(&n) && n.is_power_of_two() => Ok(n),
            _ => Err(format!(
                "IG_PREFILL_MOE_STEP_REFUSED: IG_PREFILL_MOE_STEP={s:?} is not a power of two in [{tm}, {cap}] (unset/0 keeps t_max); refusing instead of clamping"
            )),
        },
    }
}

/// F5.4-R4 rollback O(1) (B2-single): row cap for verify projection capture. Upper bound on draft
/// block_size (default 5); a verify above the cap is not captured and rollback falls back to the
/// old
/// ckpt+forward_rows path (behavior correct, it just does not get O(1)).
const VERIFY_CAP_ROWS: usize = 16;

/// F5.4-R4 bisection/fallback switches (default on):
/// - `IG_R4_CAPTURE=0`: skip per-layer projection capture during verify (rollback falls back to
///   the old replay);
/// - `IG_R4_POOLSNAP=0`: skip the comp5b pool snapshot in dspark_checkpoint;
/// - `IG_R4_SYNCCOPY=1`: capture/snapshot uses synchronous `copy_d2d` (first-version behavior;
///   used to
///   bisect and prove that "the per-layer, per-seq `sync_per_thread()` draining the pipeline" is
///   the
///   root cause of the 15.5x verify regression, not the KB-scale copy bytes).
fn r4_capture_on() -> bool {
    std::env::var("IG_R4_CAPTURE").ok().as_deref() != Some("0")
}
fn r4_poolsnap_on() -> bool {
    std::env::var("IG_R4_POOLSNAP").ok().as_deref() != Some("0")
}
fn r4_synccopy() -> bool {
    std::env::var("IG_R4_SYNCCOPY").ok().as_deref() == Some("1")
}

/// W-ING-2/3: the decode-width launch-count fusions of the attention/FFN
/// chain. The fused entries reproduce the legacy arithmetic exactly (device
/// selftest + end-to-end ids), so an armed run is bitwise identical.
///
/// **Default off** (the 2026-10-08 promotion was reverted the
/// same day): the second lease showed the fused arms were anchor-identical and
/// the target-segment shares fell, but end-to-end per-seq was neutral
/// (0.00% / -0.05%) and only the EP native lane was measured, so under the
/// "new switches default off / no step without a net gain" rule the fused chain
/// stays behind an explicit `IG_ATTN_FUSE=1`. Re-evaluation is gated on the
/// EP-overlap item.
///
/// The chain is split into two independently switchable halves so an A/B can
/// attribute a timing or id change to one side:
///   * `IG_ATTN_FUSE_ATTN=1|0` forces the attention half (shared q8_0
///     pre-quantized q_a/kv lane, q_rank lane, fused q head rms+rope, V chain,
///     compressor and indexer projections);
///   * `IG_ATTN_FUSE_FFN=1|0` forces the ffn half (shared-expert rms+quant
///     lane, gate|up pair, swiglu+quant, down preq GEMV);
///   * an explicit half value wins over the `IG_ATTN_FUSE` master, so
///     "both minus one" and "master off, one half on" need no rebuild.
///
/// Applicability is structural: the fused pre-quantized GEMV is the n_tok == 1
/// warp8 route, so only the single-row decode step is armed; the quantization
/// kernels place one q8_0 block per warp and therefore need a row width that
/// is a multiple of 256; and IG_UPMMQ=1 (forced MMQ) would leave the legacy
/// route reduction order, so the fusion refuses to arm there.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FuseHalf {
    Attn,
    Ffn,
}

/// Pure per-half arm decision (the env read is split out so the switch
/// semantics are unit-testable without process-wide env mutation): an explicit
/// 0/1 for the half wins; otherwise only an explicit master `1` arms, so an
/// unset master is OFF and `IG_ATTN_FUSE=0` pins the
/// legacy lane.
fn fuse_half_on(master: Option<&str>, half: Option<&str>) -> bool {
    match half.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => master.map(str::trim) == Some("1"),
    }
}

/// Stage-1.4 P2: `IG_PROJ_LAUNCH_TRIM=1` collapses the
/// *projection* launch chain of the single-row decode step -- the front segment
/// (q_a/q_b/kv/indexer/compressor GEMV lane) and the tail segment (o projections)
/// -- by arming the pre-quantized GEMV entries that the W-ING-2/3 attention half
/// already ships: one rms_norm+quantize per row set instead of a norm plus one
/// re-quantization per projection, the fused q-head/V rope entries, and the
/// paired o-projection launch. Every merged entry reproduces the legacy
/// arithmetic bit for bit (device selftest plus end-to-end ids), so an armed run
/// is anchor-identical.
///
/// Scope is deliberately narrower than `IG_ATTN_FUSE`: the FFN half, the EP
/// side-stream schedule and the elementwise (`IG_FUSE_EW`) merges stay exactly
/// as they are, so an A/B isolates the projection segments, to which a measured
/// attribution charged 1.325 ms/token of uncovered time. **Default off**: with the
/// switch unset (or any value but "1") no merged entry is taken and the default
/// lane stays byte-identical.
fn proj_launch_trim_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some("1") => true,
        Some("") | None | Some("0") => false,
        Some(other) => {
            eprintln!(
                "ds: IG_PROJ_LAUNCH_TRIM={other} ignored (expected 0..1, reference path kept)"
            );
            false
        }
    }
}

fn proj_launch_trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = proj_launch_trim_value(std::env::var("IG_PROJ_LAUNCH_TRIM").ok().as_deref());
        if on {
            eprintln!(
                "ds: IG_PROJ_LAUNCH_TRIM armed (projection-half launch merge: shared q8_0 lane, \
                 fused q-head/V rope, paired o projection)"
            );
        }
        on
    })
}

/// Stage-1.4 catch-up (3): `IG_FUSE_EW=1` arms the elementwise/norm/quant
/// launch merges of the decode spine (plan item 3 of the device-side matrix,
/// row 5.1). Each merge joins two launches the engine already issues back to
/// back on the same rows and reproduces both kernels' arithmetic bit for bit,
/// so an armed run is anchor-identical to the legacy sequence.
/// **Default off**: with the switch unset (or any value but "1") every merged
/// entry is bypassed and the default lane stays byte-identical.
fn fuse_ew_value(v: Option<&str>) -> bool {
    v.map(str::trim) == Some("1")
}

fn fuse_ew_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = fuse_ew_value(std::env::var("IG_FUSE_EW").ok().as_deref());
        if on {
            eprintln!("ds: IG_FUSE_EW armed (merged elementwise/norm/quant launches)");
        }
        on
    })
}

/// Stage-2 W1: `IG_MHC_FUSE=1` fuses the **batch decode lane's** whole mHC
/// segment into two launches per half-layer (four per layer), replacing the
/// five-launch pre group (gather + control GEMM + bf16 mirror + vendored
/// prenorm + unpack) and the three-launch post group (pack + post + slot
/// scatter). The two entries (`ig_mhc_fuse_pre` / `ig_mhc_fuse_post`) reproduce
/// every per-element formula AND every reduction order of the launches they
/// replace, so an armed run is bitwise identical to the sequence it collapses
/// (in-process device gate: `MHC_FUSE_SELFTEST_OK`).
///
/// **Default off**: unset (or "" / "0") leaves every call site on the shipped
/// path, byte for byte. Any other value is refused loud (no clamping, no silent
/// fallback) — a typo must never arm a perf lane on the shared test host. The
/// value is latched once per process and copied into `BatchCtx` at alloc time,
/// so the recorded graph body never re-reads the environment.
fn mhc_fuse_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some("1") => true,
        Some("0") | Some("") | None => false,
        Some(other) => panic!(
            "ds: IG_MHC_FUSE={other:?} refused (expected unset, 0 or 1; the Stage-2 W1 mHC fusion switch is strict)"
        ),
    }
}

pub(super) fn mhc_fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = mhc_fuse_value(std::env::var("IG_MHC_FUSE").ok().as_deref());
        if on {
            eprintln!(
                "ds: MHC_FUSE_ARMED (batch lane mHC segment: pre = gather+control GEMM+mirror+prenorm+unpack, post = pack+post+scatter, each ONE launch -> 2 per half-layer / 4 per layer)"
            );
        }
        on
    })
}

/// Stage-2 S2a: batch-lane (t > 1, the continuous-batch decode lane) launch
/// merges, all **default off**. The serial lane (t == 1) already ships the same
/// fused kernels behind `IG_ATTN_FUSE` / `IG_PROJ_LAUNCH_TRIM` / `IG_FUSE_EW`;
/// the batch lane's `phase_a` / `phase_c` still issue the unfused sequences.
///
/// Items (each also gated by `IG_BATCH_FUSE_ALL=1`):
///   `IG_BATCH_FUSE_NORM`    S2.1  q-head rms+rope (2 -> 1) and the V chain
///                                 (rms + rope + e4m3 sim + f16 round, 4 -> 1).
///   `IG_BATCH_FUSE_QUANT1`  S2.2  one q8_0 quantization of `bc.normed` per
///                                 layer, shared by every consumer whose GEMM
///                                 route is the legacy q8_0 one (`mmq_route_on`
///                                 is false). MMQ consumers keep their own
///                                 q8_1 quantize: different codec, no share.
///   `IG_BATCH_FUSE_HC`      S2.3  hc segment: gather+control-GEMM+bf16 mirror
///                                 in one launch (was gather + GEMM + pack),
///                                 unpack+rms_norm in one launch, and the
///                                 layer-end `ff_out` add carrying the post
///                                 half's bf16 mirror.
///   `IG_BATCH_FUSE_KVSTORE` S2.5  the decode-batch SWA page-row store as ONE
///                                 launch instead of one per live sequence.
///
/// Every replaced launch is bitwise-reproduced (device A/B gate:
/// `ig_batch_fuse_selftest`), every site is capture-safe (host-static shapes,
/// no sync / alloc / H2D inside the recorded region) and the switch values are
/// latched once, outside any capture. Unarmed runs take none of these branches
/// and stay byte-identical.
#[derive(Clone, Copy, Default)]
pub(super) struct BatchFuse {
    pub norm: bool,
    pub quant1: bool,
    pub hc: bool,
    pub kv_store: bool,
}

impl BatchFuse {
    pub(super) fn any(self) -> bool {
        self.norm || self.quant1 || self.hc || self.kv_store
    }
}

/// Strict parse of one batch-fuse switch: only unset / "" / "0" / "1" are
/// accepted; anything else is refused loud at startup (never clamped).
fn batch_fuse_value(v: Option<&str>, name: &str) -> bool {
    match v.map(str::trim) {
        Some("1") => true,
        Some("0") | Some("") | None => false,
        Some(other) => panic!(
            "ds: {name}={other:?} refused (expected unset, 0 or 1; the Stage-2 S2a batch-fuse switches are strict)"
        ),
    }
}

fn batch_fuse() -> BatchFuse {
    static V: std::sync::OnceLock<BatchFuse> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let all = batch_fuse_value(
            std::env::var("IG_BATCH_FUSE_ALL").ok().as_deref(),
            "IG_BATCH_FUSE_ALL",
        );
        let item = |name: &str| all || batch_fuse_value(std::env::var(name).ok().as_deref(), name);
        BatchFuse {
            norm: item("IG_BATCH_FUSE_NORM"),
            quant1: item("IG_BATCH_FUSE_QUANT1"),
            hc: item("IG_BATCH_FUSE_HC"),
            kv_store: item("IG_BATCH_FUSE_KVSTORE"),
        }
    })
}

/// Stage-2 round-5 D1 (`IG_NORMQ_FUSE=1`, default off): the **independent**
/// form of the batch lane's per-layer norm+quant fusion.
///
/// S2a's `IG_BATCH_FUSE_QUANT1` already turns the two `bc.normed` norm sites
/// into `rms_norm_quant_q8_0` / `unpack_rms_norm_quant_q8_0` launches, but only
/// while its own master (`IG_BATCH_FUSE_ALL`) or W3's `nm_lane` is armed. This
/// switch is the same fusion on a switch of its own, so the pair can be priced
/// (and enabled) without the rest of S2a, and it additionally covers the one
/// per-layer norm site S2a never claimed: `bc.q_rank_norm` (the q_b /
/// idx_q_b lane). With the switch unset (or "" / "0") every site keeps the
/// launch it issues today, byte for byte; any other value is refused loud, and
/// the value is latched once at pool construction so a captured graph records
/// the branch its replay takes.
///
/// Bitwise: `ig_rms_norm_quant_q8_0` runs the RMS reduction of
/// `rms_norm_weight_kernel` (same 256-thread `+=` order, same shared-memory
/// tree, same `rsqrtf(sum/n + eps)`, same `x*scale*w`) and the q8_0 segment of
/// `quantize_q8_0_f32_kernel` (same per-32 `fmaxf` maximum, same
/// `d = max/127`, same `d == 0 => id = 0`, same `lrintf` + clamp), so its
/// (normed, xq, xscale) bytes equal the separate pair. The device gate
/// `ig_normq_fuse_selftest` proves it per shape and per edge row; a mismatch is
/// fatal at init, never a silent fallback.
fn normq_fuse_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some("1") => true,
        Some("0") | Some("") | None => false,
        Some(other) => panic!(
            "ds: IG_NORMQ_FUSE={other:?} refused (expected unset, 0 or 1; the D1 norm+quant switch is strict)"
        ),
    }
}

fn normq_fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = normq_fuse_value(std::env::var("IG_NORMQ_FUSE").ok().as_deref());
        if on {
            eprintln!(
                "ds: NORMQ_FUSE_ARMED (batch lane: one rms_norm+quant_q8_0 launch per norm site instead of \
                 rms_norm then a q8_0 quantize; the q_rank_norm lane is fused too)"
            );
        }
        on
    })
}

/* ---- IG_ATTN_AUX_STREAM: the decode attention front's auxiliary stream ----
 *
 * Ported scheduling structure (not a kernel) from SGLang's
 * _forward_prepare_multi_stream
 * (refs/sglang-git/python/sglang/srt/models/deepseek_v4.py:1657-1704): the
 * compressor and indexer sub-chains run on auxiliary streams that wait on an
 * event recorded where their last input is produced, and the main stream joins
 * all of them before it reads their outputs (1695-1704). Nothing on the
 * critical path (the q chain) moves.
 *
 * OURS: the batch decode lane's attn_front window A0 -> A1 (the layer entry's
 * token_prof_mark(il, 0) to the phase_a mark) brackets hc_pre + the q/kv
 * projections + the compressor/indexer projections. The window is bimodal: the
 * 21 layers whose compress_ratio != 0 carry the comp+idx block and measure
 * 198.8 us, the rest measure 105.5 us, L0 87.4 us; the delta is 93.3 us per
 * layer = 1.959 ms/step.
 * The block reads only bc.normed / bc.xq_normed (both the layer's attn_norm
 * lane) and bc.q_rank_norm (the layer's q_a_norm lane) and writes only
 * layer-private buffers (kv_score, bc.idx_kv, bc.idx_sc, bc.low, bc.idx_w) that
 * nothing reads before the tokloop.
 *
 * TWO ARMS, one switch (value-strict, latched once per process):
 *   1  the shipped single lane: the compressor block followed by the four
 *      indexer projections serially on ONE auxiliary stream (130.3 us/layer).
 *      This arm is the lease's control and must stay byte for byte what it was:
 *      same one stream, same two fork events, same one join, no extra wait.
 *   3  the three-lane split (round-3 AF-1): (a) comp, (b) idx_kv + idx_score,
 *      (c) idx_q_b + idx_proj, one stream each, forked off the same two events
 *      after the main-stream prologue and joined before the window closes. The
 *      main stream still has ~68.6 us of work after the fork, and the longest
 *      group is 51.4 us, so the three run concurrently instead of back to back.
 *
 * **Default off**: unset (or "" / "0") leaves every call site on the shipped
 * path, byte for byte (no stream, no event, no stamp, no extra kernel). Any
 * other value -- including 2, which is neither arm -- is refused loud by name
 * (no clamping): a typo must never arm a perf lane on the shared host.
 */
fn attn_aux_value(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("3") => 3,
        Some("1") => 1,
        Some("0") | Some("") | None => 0,
        Some(other) => panic!(
            "ds: IG_ATTN_AUX_STREAM={other:?} refused (expected unset, 0, 1 or 3; the attn_front \
             auxiliary-stream switch is strict -- 1 = the shipped single aux lane, 3 = the three-lane \
             split, and nothing else is clamped to either)"
        ),
    }
}

/// The latched lane count of the arm: 0 = off, 1 = the shipped single lane (one
/// aux stream carrying the compressor block plus the four indexer projections
/// serially), 3 = the three-lane split (comp | idx_kv+idx_score |
/// idx_q_b+idx_proj, each on its own stream). Latched once per process, so a
/// captured graph records the same arm a replay takes and no call site reads the
/// environment at run time.
pub fn attn_aux_lanes() -> u8 {
    static LANES: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LANES.get_or_init(|| {
        let lanes = attn_aux_value(std::env::var("IG_ATTN_AUX_STREAM").ok().as_deref());
        if lanes != 0 {
            eprintln!("{}", attn_aux_armed_line(lanes));
        }
        lanes
    })
}

/// The once-per-process witness line: one line per process, and it always names
/// the lane count. The lease reads `lanes=3` to prove the switch reached the
/// engine on the AUX3 arm and `lanes=1` to prove AUXA ran the shipped single
/// lane. Pure, so the unit test pins the text
/// without a device or the environment.
fn attn_aux_armed_line(lanes: u8) -> String {
    let shape = match lanes {
        3 => "three concurrent lanes (comp / idx_kv+idx_score / idx_q_b+idx_proj), each issued on \
              its own stream and joined before the tokloop",
        _ => "one auxiliary lane carrying the compressor block and the four indexer projections \
              serially, joined before the tokloop",
    };
    format!(
        "ds: ATTN_AUX_STREAM_ARMED lanes={lanes} (decode batch front: {shape}; both fork events are \
         recorded on the main stream after its prologue; the q chain stays on the main stream; three \
         stamp pairs per comp layer split the front delta into kernel time vs gap)"
    )
}

pub fn attn_aux_on() -> bool {
    attn_aux_lanes() != 0
}

/// The named line an armed lane prints when a block falls outside the split's
/// envelope. One line per process, never one per layer: the first refused block
/// is the whole message, and the shipped serial launches (byte for byte) stay in
/// place for it.
const ATTN_AUX_REFUSED_LINE: &str = "ATTN_AUX_STREAM_REFUSED";

fn attn_aux_refuse_once(note: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: {ATTN_AUX_REFUSED_LINE} reason=block_outside_envelope {note}; the armed \
             IG_ATTN_AUX_STREAM keeps the shipped serial launches for that block (named refusal, \
             never a silent split and never a crash)"
        );
    });
}

/// One decode-batch front's stream plan: which independent sub-chains the
/// auxiliary stream takes. A pure function of the block shape, the layer's chain
/// presence and the latched switches (never of the environment at run time), so
/// a captured graph records the same plan a replay takes (the S2a/W3/W3b
/// discipline the two batch-lane switches above are built on).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AttnAuxPlan {
    /// The compressor projection block (the first group: `if let Some(c) = comp`).
    pub(super) comp: bool,
    /// The indexer projection block (groups (b) and (c) below it).
    pub(super) idx: bool,
    /// The indexer's q_b projection (bc.low) and dsv4_idx_qprep read
    /// bc.q_rank_norm, so the aux stream needs a second fork event after that
    /// launch (the fork-2 record right after the q_a_norm site).
    pub(super) idx_after_qrank: bool,
    /// The lanes the arm runs: 1 (the shipped single lane, every group on lane
    /// 0) or 3 (one lane per group). Latched from the same switch.
    pub(super) lanes: u8,
}

/// The structural envelope the split can serve, as data (so the unit test can
/// drive every refusal without a device).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct AttnAuxScope {
    /// Only the decode batch lane has the measured front (and only it holds the
    /// per-layer descriptor prewrite the split relies on).
    pub(super) dec_batch: bool,
    pub(super) t: u32,
    /// The layer's S2.2/D1 shared q8_0 activation lane (q1 || nq): with it
    /// armed every aux GEMM routes to matmul_q8_0_preqn or the MMQ entry, the
    /// two stream-routed entries. Without it the block reaches ig_q8_0_matmul,
    /// which is NOT stream-routed, so the split refuses.
    pub(super) shared_lane: bool,
    pub(super) comp: bool,
    pub(super) idx: bool,
    /// F5.4-R4 per-seq verify capture copies (r4_copy inside the groups) are plain
    /// multi-row D2D copies with no stream-routed entry; they exist only under
    /// serial_verify && r4_capture_on.
    pub(super) cap_ok: bool,
    /// A gate-open run takes the per-token indexer path with a host readback
    /// (read_f32 inside group (c)): a D2H inside the aux region is exactly what this arm
    /// must not add (and the decode batch lane never has one).
    pub(super) any_gate: bool,
    /// IG_DENSE_INT8 / IG_DENSE_BF16 / IG_DENSE_LT route the same GEMMs
    /// through cuBLASLt / cast entries that are not stream-routed.
    pub(super) dense_conflict: bool,
    /// The auxiliary stream/events were created on the device this layer runs
    /// on (the dense-split prefills can move attn_dev).
    pub(super) device_ok: bool,
}

/// The plan for one block, or None = keep the shipped serial launches.
/// `lanes` is the latched arm (0 = off, 1 = the shipped single lane, 3 = the
/// three-lane split); it only rides into the plan once the envelope holds.
pub(super) fn attn_aux_plan(lanes: u8, sc: &AttnAuxScope) -> Option<AttnAuxPlan> {
    if lanes == 0
        || !sc.dec_batch
        || sc.t < 2
        || !sc.shared_lane
        || sc.cap_ok
        || sc.any_gate
        || sc.dense_conflict
        || !sc.device_ok
    {
        return None;
    }
    if !sc.comp && !sc.idx {
        return None;
    }
    Some(AttnAuxPlan {
        comp: sc.comp,
        idx: sc.idx,
        idx_after_qrank: sc.idx,
        lanes,
    })
}

/// The attn_front aux block's three independent groups, in host issue order.
/// SGLang's `_forward_prepare_multi_stream` splits the same three
/// (refs/sglang-git/python/sglang/srt/models/deepseek_v4.py:1655-1700: the
/// compressor chain, the indexer kv|score pair, the indexer q_b|proj pair).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AuxGroup {
    /// The compressor projection (the fused kv|score GEMM) that writes kv_score.
    Comp,
    /// The indexer kv and score projections (both read bc.normed/xq_normed).
    IdxKvSc,
    /// The indexer q_b projection (bc.low) and proj (bc.idx_w).
    IdxQbProj,
}

impl AuxGroup {
    fn index(self) -> usize {
        match self {
            AuxGroup::Comp => 0,
            AuxGroup::IdxKvSc => 1,
            AuxGroup::IdxQbProj => 2,
        }
    }
}

/// What a group must wait for on its own lane before its first launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AuxFork {
    /// fork_norm: recorded on the main stream right after the attn_norm lane
    /// launched (bc.normed / bc.xq_normed).
    Norm,
    /// fork_qrank: recorded on the main stream right after q_a_norm launched
    /// (bc.q_rank_norm).
    Qrank,
}

const AUX_FORK_NORM: [AuxFork; 1] = [AuxFork::Norm];
const AUX_FORK_NONE: [AuxFork; 0] = [];
const AUX_FORK_NORM_QRANK: [AuxFork; 2] = [AuxFork::Norm, AuxFork::Qrank];
const AUX_FORK_QRANK: [AuxFork; 1] = [AuxFork::Qrank];

/// The lane a group is issued on. Value 1 keeps every group on lane 0 (today's
/// single serial chain, byte for byte); value 3 gives each group its own lane,
/// which is the whole point of the arm: the three groups then run concurrently
/// instead of back to back at 130.3 us/layer.
pub(super) fn attn_aux_group_lane(lanes: u8, g: AuxGroup) -> usize {
    if lanes > 1 {
        g.index()
    } else {
        0
    }
}

/// The fork events a group needs on its own lane. Every group reads the
/// attn_norm lane (bc.normed / bc.xq_normed) and the third also reads the
/// q_a_norm lane (bc.q_rank_norm). On the single lane the first two groups share
/// one wait -- the shipped arm records it once, before the compressor block --
/// so value 1 must not gain a second one: splitting the groups puts the same
/// wait on the second lane, which is why it appears there only when
/// `lanes > 1`.
pub(super) fn attn_aux_group_forks(lanes: u8, g: AuxGroup) -> &'static [AuxFork] {
    match g {
        AuxGroup::Comp => &AUX_FORK_NORM,
        AuxGroup::IdxKvSc => {
            if lanes > 1 {
                &AUX_FORK_NORM
            } else {
                &AUX_FORK_NONE
            }
        }
        AuxGroup::IdxQbProj => {
            if lanes > 1 {
                &AUX_FORK_NORM_QRANK
            } else {
                &AUX_FORK_QRANK
            }
        }
    }
}

/// The lanes a plan actually issues on, lane 0 first: the compressor lane is
/// always used (a block with no group at all is refused by the plan), and lanes
/// 1 and 2 only exist with the indexer block. The join records only these, so a
/// comp-only layer on the three-lane arm pays no event pair for the two idle
/// lanes (20 of the 41 comp layers are comp-only).
pub(super) fn attn_aux_used_lanes(lanes: u8, plan: &AttnAuxPlan) -> [bool; 3] {
    [true, lanes > 1 && plan.idx, lanes > 1 && plan.idx]
}

/// The lanes whose single-flight preq arena must exist before a capture: one
/// per armed lane, reserved whether or not this particular layer uses it (the
/// capture is per layer and the arenas are process-wide, so the cheap idempotent
/// reserve runs for all of them). Value 1 sizes exactly the one arena it always
/// had; value 3 sizes three, because two lanes in flight at once must not bump
/// the same staging block (ig_kernels.cu's arena note).
pub(super) fn attn_aux_arena_lanes(lanes: u8) -> std::ops::Range<usize> {
    0..lanes.max(1) as usize
}

/// One step of the aux block in host issue order. Test-only: the execution code
/// consults [`attn_aux_group_lane`] and [`attn_aux_group_forks`] for the lane
/// and the waits, and [`attn_aux_schedule`] turns those two tables plus the
/// group order below into the sequence the unit test pins. What the pin can and
/// cannot prove: it pins the
/// schedule the code is built from and its literal shipped value-1 order, not
/// the device command stream (that is the lease's AUXA control arm).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AuxStep {
    WaitNorm,
    CompIn,
    CompKernel,
    CompOut,
    IdxIn,
    IdxKv,
    IdxScore,
    IdxOut,
    WaitQrank,
    QbIn,
    IdxQb,
    IdxProj,
    QbOut,
}

/// The aux block's host issue order under one arm: (lane, step). `stamps` is
/// IG_PROF plus the same switch (no stamp step exists without it); `plan` says
/// which groups run. The launch steps are the device calls that must not move
/// under value 1; the waits and stamps are pinned too, because a moved event
/// wait changes what the aux lane sees before its first launch. Test-only; see
/// [`AuxStep`].
#[cfg(test)]
pub(super) fn attn_aux_schedule(
    lanes: u8,
    plan: &AttnAuxPlan,
    stamps: bool,
) -> Vec<(usize, AuxStep)> {
    let mut v: Vec<(usize, AuxStep)> = Vec::new();
    let comp_lane = attn_aux_group_lane(lanes, AuxGroup::Comp);
    if attn_aux_group_forks(lanes, AuxGroup::Comp).contains(&AuxFork::Norm) {
        v.push((comp_lane, AuxStep::WaitNorm));
    }
    if stamps {
        v.push((comp_lane, AuxStep::CompIn));
    }
    v.push((comp_lane, AuxStep::CompKernel));
    if stamps {
        // COMP_OUT and IDX_IN are unconditional on the armed lane (the stamp
        // pool brackets the block, not the group), so a comp-only layer emits
        // both even though it has no indexer.
        v.push((comp_lane, AuxStep::CompOut));
    }
    let mut cur = comp_lane;
    if plan.idx {
        cur = attn_aux_group_lane(lanes, AuxGroup::IdxKvSc);
        if attn_aux_group_forks(lanes, AuxGroup::IdxKvSc).contains(&AuxFork::Norm) {
            v.push((cur, AuxStep::WaitNorm));
        }
    }
    if stamps {
        v.push((cur, AuxStep::IdxIn));
    }
    if !plan.idx {
        return v;
    }
    let idx_lane = attn_aux_group_lane(lanes, AuxGroup::IdxKvSc);
    v.push((idx_lane, AuxStep::IdxKv));
    v.push((idx_lane, AuxStep::IdxScore));
    if stamps {
        v.push((idx_lane, AuxStep::IdxOut));
    }
    let qb_lane = attn_aux_group_lane(lanes, AuxGroup::IdxQbProj);
    if attn_aux_group_forks(lanes, AuxGroup::IdxQbProj).contains(&AuxFork::Norm) {
        v.push((qb_lane, AuxStep::WaitNorm));
    }
    if stamps {
        v.push((qb_lane, AuxStep::QbIn));
    }
    if plan.idx_after_qrank
        && attn_aux_group_forks(lanes, AuxGroup::IdxQbProj).contains(&AuxFork::Qrank)
    {
        // The q_rank_norm wait sits AFTER the QB_IN stamp, where the shipped
        // single-lane arm placed it (the two indexer kv|score GEMMs above are
        // deliberately not behind it).
        v.push((qb_lane, AuxStep::WaitQrank));
    }
    v.push((qb_lane, AuxStep::IdxQb));
    v.push((qb_lane, AuxStep::IdxProj));
    if stamps {
        v.push((qb_lane, AuxStep::QbOut));
    }
    v
}

/// Why the armed lane kept the shipped launches for this block (None = it took
/// it). Same order as attn_aux_plan, so the line names the first blocking
/// condition.
pub(super) fn attn_aux_scope_note(sc: &AttnAuxScope) -> Option<String> {
    if !sc.dec_batch {
        return Some(format!(
            "dec_batch=false t={} (the split serves the decode batch front only; prefill blocks and single-row runs keep the serial launches)",
            sc.t
        ));
    }
    if sc.t < 2 {
        return Some(format!("t={} (no batch rows to overlap)", sc.t));
    }
    if !sc.shared_lane {
        return Some(format!(
            "t={} without the S2.2/D1 shared q8_0 lane (IG_BATCH_FUSE_QUANT1 / IG_NORMQ_FUSE): the block would reach ig_q8_0_matmul, which is not stream-routed",
            sc.t
        ));
    }
    if sc.cap_ok {
        return Some(
            "F5.4-R4 verify capture is on (serial_verify && r4_capture_on): the per-seq r4_copy rows are not stream-routed"
                .to_string(),
        );
    }
    if sc.any_gate {
        return Some(
            "an indexer gate is open for this block (the per-token path does a host readback, which the aux region must not add)"
                .to_string(),
        );
    }
    if sc.dense_conflict {
        return Some(
            "IG_DENSE_INT8 / IG_DENSE_BF16 / IG_DENSE_LT is armed (those aux GEMM routes are not stream-routed)"
                .to_string(),
        );
    }
    if !sc.device_ok {
        return Some(
            "the auxiliary stream was created on another device (the split needs the layer's own device)"
                .to_string(),
        );
    }
    None
}

/// Largest dense q8_0 MMQ scratch one aux-lane call borrows from the preq
/// arena, in bytes. `ig_mmq_q8_0_impl` sizes its borrow as
///   y   = n_tok * (ceil(in_dim/512)*512 / 128) * 144
///                                        (block_q8_1_mmq rows, MATRIX_ROW_PADDING)
///       + J_max * 144                    (mmq.cu tail guard, J_max <= 512)
///   fix = nsm * 128 * 128 * 4            (stream-K fixup, J, I <= 128)
/// so this bound covers every call with in_dim <= `in_dim_max` and
/// n_tok <= `n_tok`. The 256-SM ceiling matches the EP grouped-MMQ reserve;
/// a B200 has 148, and over-reserving only spends floor capacity.
fn attn_aux_mmq_scratch_bytes(n_tok: u32, in_dim_max: u64) -> u64 {
    let padded = in_dim_max.div_ceil(512) * 512;
    let y = n_tok as u64 * (padded / 128) * 144;
    let j_tail = 512 * 144;
    let fixup = 256 * 128 * 128 * 4;
    y + j_tail + fixup
}

/// One aux lane's pre-capture reserve: the shipped q8_0 staging bound or the
/// dense MMQ bound, whichever is larger. Each lane owns its own preq arena
/// (selected by the launch-stream redirect plus the lane selector), so the main
/// lane's reserve does not cover it even though all of them are requested
/// through the same entry.
fn attn_aux_scratch_reserve(n_tok: u32, in_dim_max: u64) -> u64 {
    (n_tok as u64 * in_dim_max * 9 / 8 + 64)
        .max(attn_aux_mmq_scratch_bytes(n_tok, in_dim_max))
}

/// Pre-capture reserve of the aux lanes' single-flight preq arenas, one arena
/// per armed lane, each reserved under that lane's redirect and then asserted on
/// the host. Three lanes need three: with one shared block the two lanes in
/// flight at once would hand out overlapping staging bytes (ig_kernels.cu's
/// arena note). The assertion is what keeps a missing arena a host error
/// (`ATTN_AUX_MMQ_SCRATCH_UNRESERVED`) instead of a mid-capture ig_mmq_q8_0
/// refusal, which would kill the captured step.
fn attn_aux_reserve_arenas(
    a: &AttnAuxStreams,
    t: u32,
    in_dim_max: u64,
    when: &str,
) -> Result {
    let need = attn_aux_scratch_reserve(t, in_dim_max);
    for lane in attn_aux_arena_lanes(a.lanes) {
        let _lane = ig_kernels::LaunchStreamScope::on_lane(a.stream(lane), lane);
        if !ig_kernels::launch_stream_active() {
            return Err(format!(
                "ATTN_AUX_MMQ_SCRATCH_UNRESERVED t={t} lane={lane} (the launch-stream redirect \
                 is inactive, so the reserve would target the main slot; the aux lane's MMQ \
                 scratch would stay at cap 0 and ig_mmq_q8_0 would refuse inside the capture)"
            )
            .into());
        }
        // WP1a: allocate the lane scratch (including the stream-K handshake slice)
        // BEFORE any graph capture; without this the in-kernel split-K fold is inert inside a capture.
        ig_kernels::lane_prewarm();
        ig_kernels::preq_scratch_reserve(need)?;
        if !ig_kernels::preq_scratch_covers(need) {
            return Err(format!(
                "ATTN_AUX_MMQ_SCRATCH_UNRESERVED t={t} lane={lane} need={need} (the aux lane's \
                 preq/MMQ arena is not presized before the {when} capture; a first-use allocation \
                 inside the capture would make ig_mmq_q8_0 refuse)"
            )
            .into());
        }
    }
    Ok(())
}

/// The three stamp pairs of IG_ATTN_AUX_STREAM (measurement only, same switch):
/// the comp projection group, the indexer kv|score group and the indexer
/// q_b|proj group -- i.e. exactly the three groups the three-lane arm puts on
/// three streams, so the same table measures both arms. Together with A0 (the
/// layer entry) and A1 (the phase_a mark) they split the front delta into
/// kernel time (the three spans) and gap (A0->in, between groups, out->A1)
/// without a new switch and without a per-kernel profiler.
///
/// The lead-in (A0 -> first aux kernel) is measured as TWO stamps, because the
/// 2026-10-30 layer table could not tell a producer wait from a cross-stream
/// handoff: COMP_READY is recorded on the MAIN stream immediately after the
/// fork event (i.e. where the producer chain ends), so
///   lead_producer = COMP_READY - A0   (hc_pre + attn_norm, the data the aux
///                                      chain genuinely waits for)
///   lead_handoff  = COMP_IN - COMP_READY (event record -> aux wait resolution
///                                      -> first aux launch)
/// and the old lead_in is their sum. The READY node rides the same armed aux
/// path as the six stamps (IG_PROF + the aux switch), so a timing lane with
/// IG_PROF=0 pays nothing for it.
pub const TOK_PROF_AUX_POINTS: usize = 7;
pub const TOK_PROF_AUX_COMP_IN: usize = 0;
pub const TOK_PROF_AUX_COMP_OUT: usize = 1;
pub const TOK_PROF_AUX_IDX_IN: usize = 2;
pub const TOK_PROF_AUX_IDX_OUT: usize = 3;
pub const TOK_PROF_AUX_QB_IN: usize = 4;
pub const TOK_PROF_AUX_QB_OUT: usize = 5;
pub const TOK_PROF_AUX_COMP_READY: usize = 6;
/// Derived spans per layer (kernel groups 0..2, then lead producer / lead
/// handoff / two gaps / tail).
pub const TOK_PROF_AUX_SPANS: usize = 8;
pub const TOK_PROF_AUX_SPAN_COMP: usize = 0;
pub const TOK_PROF_AUX_SPAN_IDX: usize = 1;
pub const TOK_PROF_AUX_SPAN_QB: usize = 2;
pub const TOK_PROF_AUX_SPAN_LEAD_PRODUCER: usize = 3;
pub const TOK_PROF_AUX_SPAN_LEAD_HANDOFF: usize = 4;
pub const TOK_PROF_AUX_SPAN_GAP_COMP_IDX: usize = 5;
pub const TOK_PROF_AUX_SPAN_GAP_IDX_QB: usize = 6;
pub const TOK_PROF_AUX_SPAN_TAIL: usize = 7;
pub const TOK_PROF_AUX_SPAN_NAMES: [&str; TOK_PROF_AUX_SPANS] = [
    "comp_kernel",
    "idx_kv_sc_kernel",
    "idx_qb_proj_qprep_kernel",
    "lead_producer",
    "lead_handoff",
    "gap_comp_idx",
    "gap_idx_qb",
    "tail",
];

/// The decode front's one auxiliary stream plus its fork/join events. Created at
/// model construction (outside any capture) when the switch is armed; the engine
/// never allocates a stream inside a captured region.
pub struct AttnAuxStreams {
    /// Device the handles were created on (a layer that runs elsewhere refuses).
    pub(super) dev: i32,
    /// Lanes this arm runs: 1 (the shipped single lane) or 3 (the split).
    pub(super) lanes: u8,
    /// One stream per lane. Lanes 1 and 2 exist only on the three-lane arm.
    pub(super) lane0: ig_kernels::SideStream,
    pub(super) lane1: Option<ig_kernels::SideStream>,
    pub(super) lane2: Option<ig_kernels::SideStream>,
    /// Fork 1: the layer's attn_norm lane (bc.normed / bc.xq_normed). Recorded
    /// once on the main stream; every lane that reads those rows waits on it.
    pub(super) fork_norm: ig_kernels::XEvent,
    /// Fork 2: the layer's q_a_norm lane (bc.q_rank_norm).
    pub(super) fork_qrank: ig_kernels::XEvent,
    /// One join per lane: recorded on that lane's stream, waited by the main
    /// stream before the first consumer (the tokloop) and before the A1 stamp.
    pub(super) join0: ig_kernels::XEvent,
    pub(super) join1: Option<ig_kernels::XEvent>,
    pub(super) join2: Option<ig_kernels::XEvent>,
    /// One front in flight at a time. The handles are model-level, so a second
    /// concurrent front (two owners on one Model) would interleave its fork and
    /// join with the first one's. Armed and busy = the block keeps the serial
    /// launches and says so once, instead of racing. Taken at the plan and
    /// released at the join, i.e. exactly the fork/join window.
    ///
    /// Still ONE flag on the three-lane arm, not one per stream: the lanes are
    /// taken and released together as a single front (the fork events are
    /// shared and the joins are waited as one set), so a per-front flag already
    /// covers every lane. A second front would interleave all three lanes'
    /// events exactly as it would one lane's.
    pub(super) busy: std::sync::atomic::AtomicBool,
}

impl AttnAuxStreams {
    /// Creates the handles for the latched arm (outside any capture). The lane
    /// count is re-read from the same latched switch, never from the
    /// environment at run time.
    pub fn new() -> Result<Self> {
        let lanes = attn_aux_lanes();
        debug_assert!(
            lanes == 1 || lanes == 3,
            "the switch is value-strict: only 1 and 3 reach construction"
        );
        let wide = lanes > 1;
        Ok(AttnAuxStreams {
            dev: ig_kernels::get_device(),
            lanes,
            lane0: ig_kernels::SideStream::new()?,
            lane1: if wide {
                Some(ig_kernels::SideStream::new()?)
            } else {
                None
            },
            lane2: if wide {
                Some(ig_kernels::SideStream::new()?)
            } else {
                None
            },
            fork_norm: ig_kernels::XEvent::new()?,
            fork_qrank: ig_kernels::XEvent::new()?,
            join0: ig_kernels::XEvent::new()?,
            join1: if wide {
                Some(ig_kernels::XEvent::new()?)
            } else {
                None
            },
            join2: if wide {
                Some(ig_kernels::XEvent::new()?)
            } else {
                None
            },
            busy: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Lanes the arm runs (1 or 3).
    pub(super) fn lane_count(&self) -> usize {
        self.lanes as usize
    }

    /// One lane's launch stream. Only lanes < lane_count() are ever asked for.
    pub(super) fn stream(&self, lane: usize) -> &ig_kernels::SideStream {
        match lane {
            0 => &self.lane0,
            1 => self.lane1.as_ref().expect("lane 1 exists on the three-lane arm"),
            _ => self.lane2.as_ref().expect("lane 2 exists on the three-lane arm"),
        }
    }

    /// One lane's join event (recorded on that lane, waited by the main stream).
    pub(super) fn join_event(&self, lane: usize) -> &ig_kernels::XEvent {
        match lane {
            0 => &self.join0,
            1 => self.join1.as_ref().expect("lane 1 exists on the three-lane arm"),
            _ => self.join2.as_ref().expect("lane 2 exists on the three-lane arm"),
        }
    }
}

/// The front's lane cursor: owns the thread's launch-stream redirect for the
/// lane the group being issued belongs to, so a group boundary is one
/// `switch_to` -- drop the old redirect, install the new one -- and the lane's
/// single-flight preq arena follows it (LaunchStreamScope::on_lane carries
/// both). Value 1 never switches: every group resolves to lane 0 and the cursor
/// holds the one redirect the shipped arm had for the whole block.
struct AuxLaneCursor<'a> {
    streams: &'a AttnAuxStreams,
    lane: usize,
    /// Dropped before the new redirect is installed on a switch, so restoring
    /// lands on the thread default rather than on the previous lane.
    _guard: Option<ig_kernels::LaunchStreamScope>,
}

impl<'a> AuxLaneCursor<'a> {
    fn enter(streams: &'a AttnAuxStreams) -> Self {
        AuxLaneCursor {
            streams,
            lane: 0,
            _guard: Some(ig_kernels::LaunchStreamScope::on_lane(streams.stream(0), 0)),
        }
    }

    fn aux(&self) -> &'a AttnAuxStreams {
        self.streams
    }

    fn lanes(&self) -> u8 {
        self.streams.lanes
    }

    fn stream(&self) -> &'a ig_kernels::SideStream {
        self.streams.stream(self.lane)
    }

    fn switch_to(&mut self, lane: usize) {
        if lane == self.lane {
            return;
        }
        self._guard = None;
        self.lane = lane;
        self._guard = Some(ig_kernels::LaunchStreamScope::on_lane(
            self.streams.stream(lane),
            lane,
        ));
    }
}

/// True when any of the cuBLASLt/cast dense lanes that the aux block would use
/// is armed. They are not stream-routed, so the split refuses (named) instead
/// of mixing streams inside the block.
fn attn_aux_dense_conflict() -> bool {
    if dense_bf16_on() || dense_int8_on() {
        return true;
    }
    #[cfg(ig_dense_lt)]
    if dense_lt_on() {
        return true;
    }
    false
}
/// The batch-lane row/width envelope of [`normq_fuse_on`]: the fused entry needs
/// `n % 256 == 0` (every 32-wide q8_0 block inside one warp) and the consumer
/// entries need `t <= 8` (the `preqn` bitwise envelope). A pure function of the
/// latched switch plus the call shape, so capture and replay agree; the refusal
/// is reported once by the caller.
fn normq_fuse_rows_ok(t: u32, n: u32) -> bool {
    normq_fuse_on() && t <= 8 && n.is_multiple_of(256)
}

/// Round-6 close-out: the named line the armed lane prints when it cannot take a
/// block (shape envelope, or a refused fused entry). The same token is what the
/// two C entries print, so one grep on a rank log answers "did the armed lane
/// refuse anything, and why".
const NORMQ_FUSE_REFUSED_LINE: &str = "NORMQ_FUSE_REFUSED";

/// Round-6 close-out: WHY the armed D1 lane keeps the shipped launches for one
/// block (`None` = the lane can take it). Pure, so the unit test pins the text
/// without a device. This converts the one silent fallback the lane had left
/// (`nq = false` for any out-of-envelope block, indistinguishable from
/// "switch off") into a named line: the fusion covers the decode-width lane
/// only, and a prefill block or a width that cannot keep one q8_0 block per
/// warp must say so instead of quietly doing something else.
fn normq_fuse_scope_note(t: u32, n: u32) -> Option<String> {
    if t > 8 {
        Some(format!(
            "t={t} > 8 (the fused entry is the decode-width lane; wider blocks keep the shipped \
             rms_norm + q8_0 quantize pair)"
        ))
    } else if !n.is_multiple_of(256) {
        Some(format!(
            "n_embd={n} is not a multiple of 256 (the fused entry keeps every 32-wide q8_0 block \
             inside one warp)"
        ))
    } else {
        None
    }
}

/// One line per process, never one per layer: the layer loop evaluates the
/// envelope for every block, and the FIRST block outside it is the whole message
/// (on the short cell that is the prefill block, which is expected).
fn normq_fuse_refuse_once(note: &str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: {NORMQ_FUSE_REFUSED_LINE} reason=shape_outside_lane {note}; the armed \
             IG_NORMQ_FUSE keeps the shipped launches for that block (named refusal, never a \
             silent fallback and never a crash)"
        );
    });
}

/// Stage-2 S2a S2.2: one `bc.normed` consumer launch. `shared` means the
/// layer's single q8_0 lane already holds this row set AND this projection's
/// route is the legacy q8_0 one (`mmq_route_on` false), so the GEMV consumes it
/// instead of deriving the same bytes again. Otherwise the unarmed entry runs.
#[allow(clippy::too_many_arguments)]
fn batch_normed_gemm(
    dst: &mut DeviceBuf,
    w: &DeviceBuf,
    normed: &DeviceBuf,
    xq: &DeviceBuf,
    xscale: &DeviceBuf,
    in_dim: u32,
    out_dim: u32,
    t: u32,
    shared: bool,
) -> Result {
    if shared {
        ig_kernels::matmul_q8_0_preqn(dst, w, xq, xscale, in_dim, out_dim, t)?;
    } else {
        ig_kernels::matmul_q8_0(dst, w, normed, in_dim, out_dim, t)?;
    }
    Ok(())
}

/// SO-4'' (`IG_DENSE_MMQ=1`, default off): the batch lane's o-projection as
/// `n_bank` strided dense q8_0 MMQ launches (one weight sweep per bank)
/// instead of the banked DP4A kernel (which sweeps every bank once per row,
/// i.e. `t * n_bank` sweeps for `t` rows).
///
/// The (token, bank) rows live in `heads` / `low` with the bank index fastest,
/// so bank `b` owns rows `b, b+n_bank, ...` on both sides; the strided MMQ
/// entry takes exactly that row stride, so this needs no host-side index table
/// and no graph-unfriendly launch (unlike the grouped ids_dst form, which is
/// gated at `t >= 32` for capture safety).
///
/// `Ok(false)` means "keep the shipped kernel": t < 2, the batch-invariant
/// lane (bitwise warp8 order), a device without int8 tensor cores, a geometry
/// the entry cannot serve, a buffer that does not cover the rows, or an entry
/// refusal on a bank (checked before that bank writes). The caller logs it once
/// and runs the banked kernel for the whole site, so a refusal never leaves a
/// partially written output.
#[allow(clippy::too_many_arguments)]
fn dense_mmq_o_a(
    low: &mut DeviceBuf,
    w: &DeviceBuf,
    heads: &DeviceBuf,
    group_dim: u32,
    rank: u32,
    n_bank: u32,
    t: u32,
) -> Result<bool> {
    if t < 2 || n_bank == 0 || rank == 0 || group_dim == 0 || !group_dim.is_multiple_of(32) {
        return Ok(false);
    }
    if ig_kernels::batch_invariant() || ig_kernels::cc_major() < 8 {
        return Ok(false);
    }
    let blocks = (group_dim / 32) as u64;
    let w_row_bytes = blocks * 34;
    // The strided entry refuses an unaligned row stride (the MMQ quantizer
    // reads x as float4); group_dim % 32 == 0 makes n_bank*group_dim a multiple
    // of 32, so this is a belt-and-braces check, not a live branch.
    if !(n_bank as u64 * group_dim as u64).is_multiple_of(4) {
        return Ok(false);
    }
    let rows = t as u64 * n_bank as u64;
    if (low.bytes() as u64) < rows * rank as u64 * 4
        || (heads.bytes() as u64) < rows * group_dim as u64 * 4
        || (w.bytes() as u64) < n_bank as u64 * rank as u64 * w_row_bytes
    {
        return Ok(false);
    }
    for bank in 0..n_bank {
        let out_off = bank as usize * rank as usize * 4;
        let w_off = bank as usize * rank as usize * w_row_bytes as usize;
        let x_off = bank as usize * group_dim as usize * 4;
        let ok = ig_kernels::mmq_q8_0_strided(
            low,
            out_off,
            w,
            w_off,
            heads,
            x_off,
            group_dim,
            rank,
            t,
            n_bank * group_dim,
            n_bank * rank,
        );
        if !ok {
            // Identical geometry on every bank, so the first refusal is the
            // site's refusal; bail out and let the caller rewrite all rows
            // with the shipped kernel.
            return Ok(false);
        }
    }
    Ok(true)
}

/// SO-4 third round (IG_DENSE_LT=1, default off): the fixed per-tensor
/// ACTIVATION encoding multiplier the cuBLASLt fp8 ABI expects. It matches
/// `kActEncode` in cuda/dense_lt_plan.h: the batch lane's activation rows are
/// RMS-normalised (RMS ~= 1) or O(1) GEMM outputs, and e4m3's relative
/// precision is scale-invariant while its absolute floor is not, so encoding by
/// 8 puts the subnormal floor at 2.4e-4 and the saturation clip at 56. The
/// dequant factor 1/8 is folded into the GEMM alpha alongside the per-tensor
/// weight scale.
#[cfg(ig_dense_lt)]
const DENSE_LT_ACT_ENCODE: f32 = 8.0;
#[cfg(ig_dense_lt)]
const DENSE_LT_ACT_DEQUANT: f32 = 1.0 / DENSE_LT_ACT_ENCODE;

/// SO-4: the row-count gate shared by every served projection and by the ABI's
/// warmed plan range. t == 1 is the E2/E3 decode lane's shape (explicitly not
/// this task), t > 16 is a prefill block above `DENSE_LT_MAX_M`: both keep the
/// legacy kernel. Pure and host-testable (the engine unit tests pin it).
#[cfg_attr(not(ig_dense_lt), allow(dead_code))]
fn dense_lt_rows_ok(t: u32) -> bool {
    (2..=super::DENSE_LT_MAX_M).contains(&t)
}

/// SO-4: the GEMM alpha for one projection. The activation tile was encoded
/// with `DENSE_LT_ACT_ENCODE`, so it dequantizes by the reciprocal. The weights
/// carry one dequantization factor PER OUTPUT CHANNEL (SO-4 v2), which a scalar
/// alpha cannot express: those factors are applied by the post-scale epilogue
/// right after the matmul (see `dense_lt_post_scale`), so alpha is the same
/// constant for every projection.
#[cfg(ig_dense_lt)]
const DENSE_LT_ALPHA: f32 = DENSE_LT_ACT_DEQUANT;

/// SO-4: quantize one activation tile (f32 [rows][k] row-major) into the fp8
/// scratch the ABI's GEMM reads. Stream-ordered, allocation-free, no sync, so
/// it is safe inside a captured region. `dst` is a pool-resident buffer (sized
/// batch_max*k at pool construction).
#[cfg(ig_dense_lt)]
fn dense_lt_quant_act(dst: &mut DeviceBuf, src: &DeviceBuf, rows: u32, k: u32) -> Result<()> {
    let need = rows as usize * k as usize;
    if dst.bytes() < need || src.bytes() < need * 4 {
        return Err(format!(
            "DENSE_LT_ACT_FAIL bounds rows={rows} k={k} dst={} src={}",
            dst.bytes(),
            src.bytes()
        )
        .into());
    }
    // SAFETY: the bounds check above proves dst/src cover rows*k elements on
    // the current device; the call allocates nothing and does not sync, so it
    // is capture-safe.
    unsafe {
        ig_kernels::dense_lt_abi::quant_act(
            dst.ptr_mut(),
            src.ptr(),
            rows,
            k,
            DENSE_LT_ACT_ENCODE,
        )
    }
    .map_err(|e| format!("DENSE_LT_ACT_FAIL rows={rows} k={k}: {e}"))?;
    Ok(())
}

/// SO-4: try the cuBLASLt fp8 GEMM for one eligible dense projection.
///
/// Returns true when the fp8 GEMM was issued (the caller skips its legacy
/// launch), false when the caller must keep the legacy path:
///   * the switch is off, or this projection has no cache (None),
///   * the row count is outside the warmed [2, 16] range (t == 1 belongs to the
///     E2/E3 decode lanes, t > 16 is a prefill block: both keep the legacy
///     kernel by design).
/// A cache/geometry mismatch or a bounds violation is an error (fail-loud): the
/// armed lane only ever reaches the call sites with the plan it warmed at load.
#[cfg(ig_dense_lt)]
fn dense_lt_gemm(
    dst: &mut DeviceBuf,
    dst_off_bytes: usize,
    ldd: u32,
    lw: Option<&super::LtW>,
    aq: &DeviceBuf,
    a_ld: u32,
    m: u32,
) -> Result<bool> {
    let Some(lw) = lw else { return Ok(false) };
    if !super::dense_lt_on() || !dense_lt_rows_ok(m) {
        return Ok(false);
    }
    let n = lw.n;
    let k = lw.k;
    if ldd < n || a_ld < k {
        return Err(format!(
            "DENSE_LT_GEMM_FAIL geometry ldd={ldd} n={n} a_ld={a_ld} k={k}"
        )
        .into());
    }
    let d_end = dst_off_bytes
        .checked_add((m as usize - 1) * ldd as usize * 2 + n as usize * 2)
        .ok_or("DENSE_LT_GEMM_FAIL d offset overflow")?;
    if d_end > dst.bytes() {
        return Err(format!(
            "DENSE_LT_GEMM_FAIL d out of bounds end={d_end} cap={} (m={m} n={n} ldd={ldd})",
            dst.bytes()
        )
        .into());
    }
    let a_end = (m as usize - 1) * a_ld as usize + k as usize;
    if a_end > aq.bytes() {
        return Err(format!(
            "DENSE_LT_GEMM_FAIL a out of bounds end={a_end} cap={} (m={m} k={k} a_ld={a_ld})",
            aq.bytes()
        )
        .into());
    }
    // SAFETY: both buffers are pool-resident device allocations owned by `bc`
    // and the bounds above prove the ABI's descriptors address inside them.
    let d_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off_bytes) } as *mut std::ffi::c_void;
    let a_ptr = aq.ptr() as *const std::ffi::c_void;
    // SAFETY: the bounds checks above prove the descriptors address inside
    // both pool buffers and the weight cache; the plan was warmed at load.
    unsafe {
        ig_kernels::dense_lt_abi::gemm(
            d_ptr,
            a_ptr,
            lw.w.ptr(),
            m,
            n,
            k,
            a_ld,
            ldd,
            DENSE_LT_ALPHA,
        )
    }
    .map_err(|e| {
        format!("DENSE_LT_GEMM_FAIL m={m} n={n} k={k} a_ld={a_ld} ldd={ldd}: {e}")
    })?;
    // The per-output-channel weight factors, applied in the same stream before
    // any consumer reads the bf16 output (one kernel, no allocation, no sync).
    // SAFETY: `d_ptr` addresses (m-1)*ldd + n bf16 elements inside `dst` and
    // `lw.scale` holds exactly n f32 factors, both pool-resident and stable
    // across steps, so the launch is CUDA-graph capture-safe.
    unsafe {
        ig_kernels::dense_lt_abi::post_scale(
            d_ptr,
            lw.scale.ptr(),
            m,
            n,
            ldd,
        )
    }
    .map_err(|e| {
        format!("DENSE_LT_GEMM_FAIL post-scale m={m} n={n} ldd={ldd}: {e}")
    })?;
    Ok(true)
}

/// Default build: the lane does not exist, every call site keeps the shipped
/// launch. Same signature so the call sites read identically in both builds.
#[cfg(not(ig_dense_lt))]
fn dense_lt_gemm(
    _dst: &mut DeviceBuf,
    _dst_off_bytes: usize,
    _ldd: u32,
    _lw: Option<&super::LtW>,
    _aq: &DeviceBuf,
    _a_ld: u32,
    _m: u32,
) -> Result<bool> {
    Ok(false)
}

/// W0 (IG_DENSE_INT8=1, default off): the row-count gate of the int8 path.
///
/// t == 1 is the E2/E3 decode lane's shape and a prefill block (t > 16) is the
/// tiled kernel's: both keep the shipped launch. t > 1 and within the warmed
/// batch width is the R=8 lane this path exists for. Kept as its own predicate
/// (not shared with the fp8 gate) so the two switches can never move each
/// other's served set. Pure and host-testable.
#[cfg_attr(not(ig_dense_lt), allow(dead_code))]
fn dense_int8_rows_ok(t: u32) -> bool {
    (2..=super::DENSE_LT_MAX_M).contains(&t)
}

/// W0: quantize one activation tile (f32 [rows][k] row-major) into the int8
/// scratch the ABI's GEMM reads, with the ABI deriving that call's per-tensor
/// factor on the device (two stream-ordered launches, no host round trip, no
/// sync). `dst` is a pool-resident buffer sized batch_max*k and `scale` one
/// 4-byte slot; both are stable across steps, so the lane is capture-safe.
#[cfg(ig_dense_lt)]
fn dense_int8_quant_act(
    dst: &mut DeviceBuf,
    scale: &mut DeviceBuf,
    src: &DeviceBuf,
    rows: u32,
    k: u32,
) -> Result<()> {
    let need = rows as usize * k as usize;
    if dst.bytes() < need || src.bytes() < need * 4 || scale.bytes() < 4 {
        return Err(format!(
            "DENSE_INT8_ACT_FAIL bounds rows={rows} k={k} dst={} src={} scale={}",
            dst.bytes(),
            src.bytes(),
            scale.bytes()
        )
        .into());
    }
    // SAFETY: the bounds check above proves dst covers rows*k int8 codes, src the
    // same number of f32 elements and scale one f32, on the current device; the
    // call allocates nothing and does not sync, so it is capture-safe.
    unsafe {
        ig_kernels::dense_lt_abi::i8_quant_act(
            dst.ptr_mut(),
            src.ptr(),
            rows,
            k,
            scale.ptr_mut(),
        )
    }
    .map_err(|e| format!("DENSE_INT8_ACT_FAIL rows={rows} k={k}: {e}"))?;
    Ok(())
}

/// W0: try the cuBLASLt int8 GEMM + fused epilogue for one eligible legacy q8_0
/// projection.
///
/// Returns true when the int8 GEMM was issued (the caller skips its legacy
/// launch), false when the caller must keep the shipped path:
///   * the switch is off, or this projection has no cache (None),
///   * the row count is outside [2, 16] (t == 1 belongs to the E2/E3 decode
///     lanes, t > 16 is a prefill block: both keep the legacy kernel).
/// A cache/geometry mismatch or a bounds violation is an error (fail-loud): the
/// armed lane only ever reaches the call sites with the plan it warmed at load.
/// The destination is the caller's f32 buffer (the ABI's epilogue converts the
/// s32 accumulator directly, so no bf16 staging and no second pass are needed).
#[cfg(ig_dense_lt)]
fn dense_int8_gemm(
    dst: &mut DeviceBuf,
    dst_off_bytes: usize,
    ldd: u32,
    lw: Option<&super::Lt8W>,
    aq: &DeviceBuf,
    a_scale: &DeviceBuf,
    a_ld: u32,
    m: u32,
) -> Result<bool> {
    let Some(lw) = lw else { return Ok(false) };
    if !super::dense_int8_on() || !dense_int8_rows_ok(m) {
        return Ok(false);
    }
    let n = lw.n;
    let k = lw.k;
    if ldd < n || a_ld < k {
        return Err(format!(
            "DENSE_INT8_GEMM_FAIL geometry ldd={ldd} n={n} a_ld={a_ld} k={k}"
        )
        .into());
    }
    // f32 output: 4 bytes per element, addressed as [m][ldd].
    let d_end = dst_off_bytes
        .checked_add((m as usize - 1) * ldd as usize * 4 + n as usize * 4)
        .ok_or("DENSE_INT8_GEMM_FAIL d offset overflow")?;
    if d_end > dst.bytes() {
        return Err(format!(
            "DENSE_INT8_GEMM_FAIL d out of bounds end={d_end} cap={} (m={m} n={n} ldd={ldd})",
            dst.bytes()
        )
        .into());
    }
    let a_end = (m as usize - 1) * a_ld as usize + k as usize;
    if a_end > aq.bytes() {
        return Err(format!(
            "DENSE_INT8_GEMM_FAIL a out of bounds end={a_end} cap={} (m={m} k={k} a_ld={a_ld})",
            aq.bytes()
        )
        .into());
    }
    if a_scale.bytes() < 4 {
        return Err(format!("DENSE_INT8_GEMM_FAIL scale bytes={}", a_scale.bytes()).into());
    }
    // SAFETY: both buffers are pool-resident device allocations owned by `bc`,
    // the bounds above prove the ABI's descriptors address inside them, the
    // weight cache and its n f32 factors are pool/layer-resident and stable
    // across steps, and the plan was warmed at load.
    let d_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off_bytes) } as *mut std::ffi::c_void;
    let a_ptr = aq.ptr() as *const std::ffi::c_void;
    unsafe {
        ig_kernels::dense_lt_abi::i8_gemm(
            d_ptr,
            a_ptr,
            lw.w.ptr(),
            m,
            n,
            k,
            a_ld,
            ldd,
            a_scale.ptr(),
            lw.scale.ptr(),
        )
    }
    .map_err(|e| {
        format!("DENSE_INT8_GEMM_FAIL m={m} n={n} k={k} a_ld={a_ld} ldd={ldd}: {e}")
    })?;
    Ok(true)
}

/// Default build: the lane does not exist, every call site keeps the shipped
/// launch. Same signature so the call sites read identically in both builds.
#[cfg(not(ig_dense_lt))]
fn dense_int8_quant_act(
    _dst: &mut DeviceBuf,
    _scale: &mut DeviceBuf,
    _src: &DeviceBuf,
    _rows: u32,
    _k: u32,
) -> Result<()> {
    Ok(())
}

/// S-Fr3 (IG_DENSE_BF16=1, default off): the row-count gate of the bf16 path.
///
/// Rows 2..=max_m are the R=8 batch lane this path was planned for; a prefill
/// block (t > 16) stays on the tiled kernel. Stage-2 W5-L1 adds exactly one
/// row: t == 1 (the long cell's single-token decode lane) is served when the
/// separate `IG_DENSE_BF16_T1=1` sub-switch is armed, through the same caches
/// and the same m=1-warmed cuBLASLt plan. With the sub-switch unset, t == 1 is
/// refused by this gate exactly as before (the E2/E3 decode lanes keep it),
/// so the default lane is byte-identical. Its own predicate (not shared with
/// the int8 or fp8 gates) so the switches can never move each other's served
/// set. Pure and host-testable (`dense_bf16_rows_ok_t`).
#[cfg_attr(not(ig_dense_lt), allow(dead_code))]
fn dense_bf16_rows_ok(t: u32) -> bool {
    dense_bf16_rows_ok_t(t, super::dense_bf16_t1_on())
}

/// S-Fr3 / W5-L1: the pure row predicate, with the t==1 sub-switch passed in
/// so a unit test can pin both sides without touching the process environment.
#[cfg_attr(not(ig_dense_lt), allow(dead_code))]
fn dense_bf16_rows_ok_t(t: u32, t1: bool) -> bool {
    (2..=super::DENSE_LT_MAX_M).contains(&t) || (t == 1 && t1)
}

/// S-Fr3: cast one activation tile (f32 [rows][k] row-major) into the bf16
/// scratch the ABI's GEMM reads. One launch, no host round trip, no sync, so
/// the lane is capture-safe; all four served sites share the one tile because
/// they all read `bc.normed`. `dst` is a pool-resident buffer sized
/// batch_max*k*2.
#[cfg(ig_dense_lt)]
fn dense_bf16_cast_act(
    dst: &mut DeviceBuf,
    src: &DeviceBuf,
    rows: u32,
    k: u32,
) -> Result<()> {
    let need = rows as usize * k as usize;
    if dst.bytes() < need * 2 || src.bytes() < need * 4 {
        return Err(format!(
            "DENSE_BF16_ACT_FAIL bounds rows={rows} k={k} dst={} src={}",
            dst.bytes(),
            src.bytes()
        )
        .into());
    }
    // SAFETY: the bounds check above proves dst covers rows*k bf16 elements and
    // src the same number of f32 elements, on the current device; the call
    // allocates nothing and does not sync, so it is capture-safe.
    unsafe {
        ig_kernels::dense_lt_abi::bf16_cast_act(dst.ptr_mut(), src.ptr(), rows, k)
    }
    .map_err(|e| format!("DENSE_BF16_ACT_FAIL rows={rows} k={k}: {e}"))?;
    Ok(())
}

/// S-Fr3: try the cuBLASLt bf16 GEMM for one eligible legacy projection.
///
/// Returns true when the GEMM was issued (the caller skips its legacy launch),
/// false when the caller must keep the shipped path:
///   * the switch is off, or this projection has no cache (None),
///   * the row count is outside [2, 16] and is not the W5-L1 t==1 row (t == 1
///     needs `IG_DENSE_BF16_T1=1`; prefill blocks keep the legacy kernel).
///
/// A cache/geometry mismatch or a bounds violation is an error (fail-loud): the
/// armed lane only ever reaches the call site with the plan it warmed at load
/// (rows 2..=16 always, m == 1 when the T1 sub-switch is armed). The destination
/// is the caller's f32 buffer and the ABI writes it directly (no epilogue, no
/// staging, no second pass).
#[cfg(ig_dense_lt)]
#[allow(clippy::too_many_arguments)]
fn dense_bf16_gemm_ptr(
    dst: &mut DeviceBuf,
    dst_off_bytes: usize,
    ldd: u32,
    w: &DeviceBuf,
    n: u32,
    k: u32,
    a_bf16: &DeviceBuf,
    a_off_bytes: usize,
    a_ld: u32,
    m: u32,
) -> Result<()> {
    if ldd < n || a_ld < k {
        return Err(format!(
            "DENSE_BF16_GEMM_FAIL geometry ldd={ldd} n={n} a_ld={a_ld} k={k}"
        )
        .into());
    }
    let d_end = dst_off_bytes
        .checked_add((m as usize - 1) * ldd as usize * 4 + n as usize * 4)
        .ok_or("DENSE_BF16_GEMM_FAIL d offset overflow")?;
    if d_end > dst.bytes() {
        return Err(format!(
            "DENSE_BF16_GEMM_FAIL d out of bounds end={d_end} cap={} (m={m} n={n} ldd={ldd} off={dst_off_bytes})",
            dst.bytes()
        )
        .into());
    }
    let a_end = a_off_bytes
        .checked_add(((m as usize - 1) * a_ld as usize + k as usize) * 2)
        .ok_or("DENSE_BF16_GEMM_FAIL a offset overflow")?;
    if a_end > a_bf16.bytes() {
        return Err(format!(
            "DENSE_BF16_GEMM_FAIL a out of bounds end={a_end} cap={} (m={m} k={k} a_ld={a_ld} off={a_off_bytes})",
            a_bf16.bytes()
        )
        .into());
    }
    // SAFETY: both offsets are bounds-checked against the pool buffers above,
    // the weight cache is layer-resident and stable across steps, and the plan
    // was warmed at load for every m the caller's gate admits.
    let d_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off_bytes) } as *mut std::ffi::c_void;
    let a_ptr = unsafe { (a_bf16.ptr() as *const u8).add(a_off_bytes) } as *const std::ffi::c_void;
    unsafe {
        ig_kernels::dense_lt_abi::bf16_gemm(d_ptr, a_ptr, w.ptr(), m, n, k, a_ld, ldd)
    }
    .map_err(|e| {
        format!("DENSE_BF16_GEMM_FAIL m={m} n={n} k={k} a_ld={a_ld} ldd={ldd}: {e}")
    })?;
    Ok(())
}

#[cfg(ig_dense_lt)]
#[allow(clippy::too_many_arguments)]
fn dense_bf16_gemm(
    dst: &mut DeviceBuf,
    dst_off_bytes: usize,
    ldd: u32,
    lw: Option<&super::Bf16W>,
    a_bf16: &DeviceBuf,
    a_ld: u32,
    m: u32,
) -> Result<bool> {
    let Some(lw) = lw else { return Ok(false) };
    if !super::dense_bf16_on() || !dense_bf16_rows_ok(m) {
        return Ok(false);
    }
    dense_bf16_gemm_ptr(dst, dst_off_bytes, ldd, &lw.w, lw.n, lw.k, a_bf16, 0, a_ld, m)?;
    Ok(true)
}

/// Stage-2 W5-L2: the pure row predicate of the MAIN lane -- one row only. Kept
/// separate from the loud refusal below so a host test can pin the contract
/// without a device or a print.
#[cfg_attr(not(any(ig_dense_lt, test)), allow(dead_code))]
fn dense_bf16_main_rows_ok(t: u32) -> bool {
    t == 1
}

/// Stage-2 W5-L2: the loud gate. Returns true only for the single-token row; a
/// prefill block (t > 16) prints one refusal per process and falls back to the
/// legacy launch. `t == 0` and every other width fall back quietly (the MAIN
/// lane was never planned for them). No environment, no allocation.
#[cfg(ig_dense_lt)]
fn dense_bf16_main_t_ok(t: u32, site: &str) -> bool {
    if dense_bf16_main_rows_ok(t) {
        return true;
    }
    if t > super::DENSE_LT_MAX_M {
        static ONCE: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "ds: DENSE_BF16_MAIN_REFUSED site={site} t={t} > {}: the MAIN bf16 lane plans only m==1; the legacy kernel serves this block (the refusal is printed once per process)",
                super::DENSE_LT_MAX_M
            );
        }
    }
    false
}

/// Stage-2 W5-L2: one MAIN t==1 projection through the same cuBLASLt bf16
/// entry as the W5-L1 sites, with an explicit expected (n, k) so a wrong cache
/// geometry is a loud per-site fallback instead of a silent wrong stride.
/// A missing cache (the load-time conversion refused) also falls back: the
/// refusal line was printed at load and the legacy launch keeps the lane
/// correct. No allocation, no sync, no host round trip.
///
/// Stage-2 W5-L3: the gate is "either t==1 projection lane armed" because the
/// five single-GEMM sites (q_b, comp fused, o_b, shexp down, idx_q_b) are
/// served by the lean sub-switch too; the merged / o_a / hc / router helpers
/// keep their MAIN-only gates, and every caller passes `None` when its cache
/// was not built, so the lean lane can only reach the five sites.
#[cfg(ig_dense_lt)]
#[allow(clippy::too_many_arguments)]
fn dense_bf16_main_gemm(
    dst: &mut DeviceBuf,
    dst_off_bytes: usize,
    ldd: u32,
    lw: Option<&super::Bf16W>,
    a_bf16: &DeviceBuf,
    a_ld: u32,
    n: u32,
    k: u32,
    t: u32,
    site: &str,
) -> Result<bool> {
    if !super::dense_bf16_on() || !super::dense_bf16_t1_sites_on() {
        return Ok(false);
    }
    if !dense_bf16_main_t_ok(t, site) {
        return Ok(false);
    }
    let Some(lw) = lw else { return Ok(false) };
    if lw.n != n || lw.k != k {
        eprintln!(
            "ds: DENSE_BF16_MAIN_SHAPE_REFUSED site={site} cache n={} k={} expected n={n} k={k}; legacy kernel kept",
            lw.n, lw.k
        );
        return Ok(false);
    }
    dense_bf16_gemm_ptr(dst, dst_off_bytes, ldd, &lw.w, lw.n, lw.k, a_bf16, 0, a_ld, 1)?;
    Ok(true)
}

/// Stage-2 W5-L2: one MERGED GEMM for an E3 group whose two outputs are
/// separate buffers. The merged cache is [n0 + n1][k]; the GEMM writes one
/// contiguous f32 row into `scratch`, then ONE split2 launch copies
/// [0, n0) -> dst0 and [n0, n0+n1) -> dst1. That keeps the E3 merge (one
/// tensor-core GEMM instead of two) while the split costs exactly one launch,
/// not two memcpys.
#[cfg(ig_dense_lt)]
#[allow(clippy::too_many_arguments)]
fn dense_bf16_main_merged2(
    dst0: &mut DeviceBuf,
    dst1: &mut DeviceBuf,
    lw: Option<&super::Bf16W>,
    a_bf16: &DeviceBuf,
    a_ld: u32,
    scratch: &mut DeviceBuf,
    n0: u32,
    n1: u32,
    t: u32,
    site: &str,
) -> Result<bool> {
    if !super::dense_bf16_on() || !super::dense_bf16_t1_main_on() {
        return Ok(false);
    }
    if !dense_bf16_main_t_ok(t, site) {
        return Ok(false);
    }
    let Some(lw) = lw else { return Ok(false) };
    let n = n0 + n1;
    if lw.n != n || lw.k != a_ld {
        eprintln!(
            "ds: DENSE_BF16_MAIN_SHAPE_REFUSED site={site} cache n={} k={} expected n={n} k={a_ld}; legacy kernels kept",
            lw.n, lw.k
        );
        return Ok(false);
    }
    if scratch.bytes() < n as usize * 4 {
        return Err(format!(
            "DENSE_BF16_MAIN_SPLIT_FAIL site={site} scratch={} B < {} B",
            scratch.bytes(),
            n as usize * 4
        )
        .into());
    }
    if dst0.bytes() < n0 as usize * 4 || dst1.bytes() < n1 as usize * 4 {
        return Err(format!(
            "DENSE_BF16_MAIN_SPLIT_FAIL site={site} dst0={} dst1={} need {n0}/{n1} f32",
            dst0.bytes(),
            dst1.bytes()
        )
        .into());
    }
    dense_bf16_gemm_ptr(scratch, 0, n, &lw.w, lw.n, lw.k, a_bf16, 0, a_ld, 1)?;
    // SAFETY: the capacity checks above prove dst0/dst1 cover n0/n1 f32 and
    // scratch covers n f32; all are pool-resident and step-stable, and the
    // split entry allocates nothing and never syncs (capture-safe).
    unsafe {
        ig_kernels::dense_lt_abi::bf16_split2(
            dst0.ptr_mut(),
            dst1.ptr_mut(),
            scratch.ptr(),
            n0,
            n1,
        )
    }
    .map_err(|e| format!("DENSE_BF16_MAIN_SPLIT_FAIL site={site}: {e}"))?;
    Ok(true)
}

/// Stage-2 W5-L2: the eight banked o_a GEMMs. Bank b reads A at element offset
/// b*group_dim (A row stride is n_out_group*group_dim) and writes D columns
/// [b*rank, (b+1)*rank) (D row stride is n_out_group*rank), exactly the views
/// the legacy banked kernel wrote. One cuBLASLt GEMM per bank, like the fp8
/// banked ladder; no post-scale (the bf16 values carry the q8_0 scales).
#[cfg(ig_dense_lt)]
fn dense_bf16_main_o_a(
    dst: &mut DeviceBuf,
    banks: Option<&super::Bf16Banks>,
    a_bf16: &DeviceBuf,
    a_ld: u32,
    ldd: u32,
    t: u32,
    site: &str,
) -> Result<bool> {
    if !super::dense_bf16_on() || !super::dense_bf16_t1_main_on() {
        return Ok(false);
    }
    if !dense_bf16_main_t_ok(t, site) {
        return Ok(false);
    }
    let Some(banks) = banks else { return Ok(false) };
    let n_stacked = banks.banks.len() as u32 * banks.n;
    if ldd < n_stacked {
        return Err(format!(
            "DENSE_BF16_MAIN_O_A_FAIL site={site} ldd={ldd} < n_bank*rank={n_stacked}"
        )
        .into());
    }
    for (b, bank) in banks.banks.iter().enumerate() {
        if bank.n != banks.n || bank.k != banks.k {
            return Err(format!(
                "DENSE_BF16_MAIN_O_A_FAIL site={site} bank={b} cache n={} k={} expected n={} k={}",
                bank.n, bank.k, banks.n, banks.k
            )
            .into());
        }
        dense_bf16_gemm_ptr(
            dst,
            b * bank.n as usize * 4,
            ldd,
            &bank.w,
            bank.n,
            bank.k,
            a_bf16,
            b * bank.k as usize * 2,
            a_ld,
            1,
        )?;
    }
    Ok(true)
}

/// Default build: the lane does not exist, every call site keeps the shipped
/// launch. Same signature so the call sites read identically in both builds.
#[cfg(not(ig_dense_lt))]
fn dense_bf16_cast_act(
    _dst: &mut DeviceBuf,
    _src: &DeviceBuf,
    _rows: u32,
    _k: u32,
) -> Result<()> {
    Ok(())
}

/// Default build: no cache type, no call -- the legacy sites keep the tiled
/// q8_0 kernel and the launch sequence is unchanged.
#[cfg(not(ig_dense_lt))]
fn dense_bf16_gemm(
    _dst: &mut DeviceBuf,
    _dst_off_bytes: usize,
    _ldd: u32,
    _lw: Option<&super::Bf16W>,
    _a_bf16: &DeviceBuf,
    _a_ld: u32,
    _m: u32,
) -> Result<bool> {
    Ok(false)
}

/// Default build: the W5-L2 MAIN lane does not exist; every call site keeps its
/// legacy launch.
#[cfg(not(ig_dense_lt))]
#[allow(clippy::too_many_arguments)]
fn dense_bf16_main_gemm(
    _dst: &mut DeviceBuf,
    _dst_off_bytes: usize,
    _ldd: u32,
    _lw: Option<&super::Bf16W>,
    _a_bf16: &DeviceBuf,
    _a_ld: u32,
    _n: u32,
    _k: u32,
    _t: u32,
    _site: &str,
) -> Result<bool> {
    Ok(false)
}

/// Default build: the W5-L2 merged lane does not exist; both legacy launches
/// stay.
#[cfg(not(ig_dense_lt))]
#[allow(clippy::too_many_arguments)]
fn dense_bf16_main_merged2(
    _dst0: &mut DeviceBuf,
    _dst1: &mut DeviceBuf,
    _lw: Option<&super::Bf16W>,
    _a_bf16: &DeviceBuf,
    _a_ld: u32,
    _scratch: &mut DeviceBuf,
    _n0: u32,
    _n1: u32,
    _t: u32,
    _site: &str,
) -> Result<bool> {
    Ok(false)
}

/// Default build: the W5-L2 banked o_a lane does not exist; the banked q8_0
/// kernel stays.
#[cfg(not(ig_dense_lt))]
fn dense_bf16_main_o_a(
    _dst: &mut DeviceBuf,
    _banks: Option<&super::Bf16Banks>,
    _a_bf16: &DeviceBuf,
    _a_ld: u32,
    _ldd: u32,
    _t: u32,
    _site: &str,
) -> Result<bool> {
    Ok(false)
}

/// Default build: no cache type, no call -- the three sites keep the tiled
/// q8_0 kernel and the launch sequence is unchanged.
#[cfg(not(ig_dense_lt))]
fn dense_int8_gemm(
    _dst: &mut DeviceBuf,
    _dst_off_bytes: usize,
    _ldd: u32,
    _lw: Option<&super::Lt8W>,
    _aq: &DeviceBuf,
    _a_scale: &DeviceBuf,
    _a_ld: u32,
    _m: u32,
) -> Result<bool> {
    Ok(false)
}

/// SO-4: the banked o_a ladder -- one cuBLASLt GEMM per output group against
/// the strided views the batch lane owns: A rows at stride `lda` (the heads
/// block [t][n_out_group][group_dim]) and D rows at stride `ldd` (the low
/// block [t][n_out_group][rank]), bank b at element offset b*k in A and b*n in
/// D. Returns false when the lane must keep the legacy banked/MMQ kernel.
#[cfg(ig_dense_lt)]
fn dense_lt_o_a(
    dst: &mut DeviceBuf,
    banks: &super::LtBanks,
    aq: &DeviceBuf,
    m: u32,
) -> Result<bool> {
    if !super::dense_lt_on() || !dense_lt_rows_ok(m) {
        return Ok(false);
    }
    for (b, w) in banks.banks.iter().enumerate() {
        let dst_off = b * banks.n as usize * 2;
        let a_off = b * banks.k as usize;
        if dst_off + (m as usize - 1) * banks.ldd as usize * 2 + banks.n as usize * 2
            > dst.bytes()
            || a_off + (m as usize - 1) * banks.lda as usize + banks.k as usize
                > aq.bytes()
        {
            return Err(format!(
                "DENSE_LT_GEMM_FAIL o_a bank {b} out of bounds (m={m})"
            )
            .into());
        }
        // SAFETY: offsets are bounds-checked against both pool buffers above.
        let d_ptr = unsafe { (dst.ptr_mut() as *mut u8).add(dst_off) } as *mut std::ffi::c_void;
        let a_ptr = unsafe { (aq.ptr() as *const u8).add(a_off) } as *const std::ffi::c_void;
        // SAFETY: the offsets were bounds-checked against both pool buffers.
        unsafe {
            ig_kernels::dense_lt_abi::gemm(
                d_ptr,
                a_ptr,
                w.ptr(),
                m,
                banks.n,
                banks.k,
                banks.lda,
                banks.ldd,
                DENSE_LT_ALPHA,
            )
        }
        .map_err(|e| format!("DENSE_LT_GEMM_FAIL o_a bank {b} m={m}: {e}"))?;
    }
    // One post-scale for all eight banks: bank b owns columns [b*rank,..) of the
    // low row and the scale array is stacked in that same order, so the epilogue
    // is a single launch over n = ldd = n_out_group*rank (not eight tiny ones).
    let n_stacked = banks.banks.len() * banks.n as usize;
    let d_end = (m as usize - 1) * banks.ldd as usize + n_stacked;
    if d_end * 2 > dst.bytes() {
        return Err(format!(
            "DENSE_LT_GEMM_FAIL o_a post-scale out of bounds end={d_end} cap={} (m={m})",
            dst.bytes()
        )
        .into());
    }
    // SAFETY: the bounds check above proves the epilogue's [m][n_out_group*rank]
    // window lies inside `dst`, and `banks.scale` holds exactly n_stacked f32
    // factors; both are pool-resident and step-stable (capture-safe).
    unsafe {
        ig_kernels::dense_lt_abi::post_scale(
            dst.ptr_mut(),
            banks.scale.ptr(),
            m,
            n_stacked as u32,
            banks.ldd,
        )
    }
    .map_err(|e| format!("DENSE_LT_GEMM_FAIL o_a post-scale m={m}: {e}"))?;
    Ok(true)
}

/// Stage-2 S2a S2.3: the number of hc launches one batch layer must issue.
/// The `IG_HC_LAUNCH=1` diagnostic prints this next to the counted launches,
/// so an armed run proves the merge set actually fired (and a partial merge
/// cannot pass unnoticed).
///
///   unarmed, mhc_dev         16 = 2 x (gather + GEMM + gather_pack + prenorm
///                                  + unpack) + 2 x (pack + post + scatter)
///   armed,  mhc_dev      9 or 10 = 2 x (gather+GEMM+mirror + prenorm)
///                                  + (pack + post + scatter)          [attn]
///                                  + (post + scatter)                 [ffn: the
///                                    layer-end add wrote its pack]
///                                  (10 when that add is not the producer)
///   fused (W1), mhc_dev       4 = 2 x (fused pre) + 2 x (fused post)
///   legacy (non-mhc_dev)     10 = 2 x 4 + 2 x 1
fn hc_launch_expect(mhc_dev: bool, hc_fuse: bool, hc_pack_done: bool, mhc_fuse: bool) -> u32 {
    if !mhc_dev {
        10
    } else if mhc_fuse {
        /* Stage-2 W1: `IG_MHC_FUSE` subsume both halves of the group merge --
         * the fused post packs the block output itself when the layer-end add
         * did not, so `hc_pack_done` does not change the count. */
        4
    } else if hc_fuse {
        16 - 6 - u32::from(hc_pack_done)
    } else {
        16
    }
}

/// One loud line per rank per armed S2a switch (greppable tokens), and one
/// line per refusal. Called once per batch forward outside any capture region;
/// the process prints it once.
pub(super) fn batch_fuse_markers(rank: u32) {
    let f = batch_fuse();
    if !f.any() {
        return;
    }
    static MARKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if MARKED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if f.norm {
        eprintln!(
            "ds: rank {rank} BATCH_FUSE_NORM_ARMED (S2.1 batch lane: q-head rms+rope 2->1, V chain rms+rope+e4m3+f16 4->1)"
        );
    }
    if f.quant1 {
        eprintln!(
            "ds: rank {rank} BATCH_FUSE_QUANT1_ARMED (S2.2 batch lane: one q8_0 lane for bc.normed shared by its legacy-route consumers)"
        );
    }
    if f.hc {
        eprintln!(
            "ds: rank {rank} BATCH_FUSE_HC_ARMED (S2.3 batch lane: hc gather+GEMM+mirror 3->1, unpack+rms_norm 2->1, ff_out add+pack 2->1)"
        );
    }
    if f.kv_store {
        eprintln!(
            "ds: rank {rank} BATCH_FUSE_KVSTORE_ARMED (S2.5 batch lane: SWA page-row store n_seq launches -> 1)"
        );
    }
}

/// Once-flag per S2a item, so a refusal prints (and formats) exactly once.
fn batch_fuse_refusal_slot(item: &str) -> &'static std::sync::atomic::AtomicBool {
    static NORM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static QUANT1: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static HC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static KV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    match item {
        "NORM" => &NORM,
        "QUANT1" => &QUANT1,
        "HC" => &HC,
        _ => &KV,
    }
}

/// Loud, once-per-item refusal: the item is armed but this layer/shape cannot
/// take it, so the legacy launches run instead (never a silent skip).
fn batch_fuse_refuse(item: &str, why: &str) {
    if batch_fuse_refusal_slot(item).swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    eprintln!("ds: BATCH_FUSE_{item}_REFUSED {why}; the legacy launches run for this lane");
}

/// [`batch_fuse_refuse`] with a message built only on the first refusal, so the
/// per-layer path carries no formatting/allocation once it has been reported.
fn batch_fuse_refuse_lazy(item: &str, why: impl FnOnce() -> String) {
    if batch_fuse_refusal_slot(item).load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    batch_fuse_refuse(item, &why());
}

/// Stage-2 W1: the fused hc segment's shape gate. The two entries hard-code the
/// vendored lane's geometry -- four residual streams (`in_dim = 4 * n_embd`), a
/// vectorizable row width (`n_embd % 8`, `in_dim % 16` for the float4 GEMM body
/// and the 8-wide mix stores), the control projection's 24 outputs
/// (`6 * n_hc`) and a real Sinkhorn pass -- so every site that would issue them
/// consults this one predicate (a refusal is reported once by
/// [`mhc_fuse_refuse`]).
fn mhc_fuse_shape_ok(s: &Shape) -> bool {
    s.n_hc == 4
        && (s.n_hc * s.n_embd).is_multiple_of(16)
        && s.n_embd.is_multiple_of(8)
        && s.hc_sinkhorn >= 1
}

/// Stage-2 W1 (`IG_MHC_FUSE=1`): loud, once-per-process refusal of the fused hc
/// segment for a lane/shape it does not cover (legacy hc lane, n_hc != 4, a
/// geometry the fused kernels refuse). The shipped per-op launches then run --
/// never a silent partial fusion, and never a fallback kernel.
fn mhc_fuse_refuse(why: impl FnOnce() -> String) {
    static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if REFUSED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    eprintln!(
        "ds: MHC_FUSE_REFUSED {}; the shipped per-op hc launches run for this lane",
        why()
    );
}

fn attn_fuse_attn(s: &Shape, t: u32) -> bool {
    attn_fuse_half(s, t, FuseHalf::Attn)
}

fn attn_fuse_ffn(s: &Shape, t: u32) -> bool {
    attn_fuse_half(s, t, FuseHalf::Ffn)
}

fn attn_fuse_half(s: &Shape, t: u32, half: FuseHalf) -> bool {
    if t != 1
        || s.n_embd % 256 != 0
        || s.n_lora_q % 256 != 0
        || s.n_ff_exp % 256 != 0
        || ig_kernels::cc_major() < 8
    {
        return false;
    }
    // One cache per half. The structural gate above stays per call, so a wider
    // chunk can never take the cached true.
    static ATTN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static FFN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (slot, half_env, half_name) = match half {
        FuseHalf::Attn => (&ATTN, "IG_ATTN_FUSE_ATTN", "attn"),
        FuseHalf::Ffn => (&FFN, "IG_ATTN_FUSE_FFN", "ffn"),
    };
    *slot.get_or_init(|| {
        let master = std::env::var("IG_ATTN_FUSE").ok();
        let half_v = std::env::var(half_env).ok();
        // Stage-1.4 P2: the projection trim arms the attention half on its own
        // switch, without touching the FFN half or the master.
        let trim = half == FuseHalf::Attn && proj_launch_trim_on();
        if !trim && !fuse_half_on(master.as_deref(), half_v.as_deref()) {
            return false;
        }
        if std::env::var("IG_UPMMQ").ok().as_deref() == Some("1") {
            eprintln!(
                "ds: IG_ATTN_FUSE ignored: the fused preq path keeps the legacy warp8 route (IG_UPMMQ=1 forces MMQ)"
            );
            return false;
        }
        if !trim {
            eprintln!("ds: IG_ATTN_FUSE half={half_name} armed (fused decode launch chain)");
        }
        true
    })
}


/// Negative control (`IG_WING23_SHEXP_UNQUANT=1`, default off) read by
/// [`ffn_lane::acquire`]; cached so the capture-region path never re-reads the
/// environment.
fn wing23_shexp_unquant() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_WING23_SHEXP_UNQUANT").ok().as_deref() == Some("1"))
}

/// Cell-4 D2c: the dense GEMV fp4 decode switch. Armed once per process by
/// `crate::dense_fp8_startup` (value validation, DENSE_FP8_ARMED marker and
/// fail-loud availability all live there); the decode region only reads this
/// cached bool, so a captured CUDA graph never touches the environment. The
/// fp4 path serves single-row steps (n_tok == 1) only. The default build
/// compiles none of this and its call sites bind a plain `false`.
#[cfg(ig_dense_fp8)]
fn dense_fp8_on() -> bool {
    super::dense_fp8_armed()
}

/// Stage-2 P4e2: the fp8 dense weight switch and its gate sub-switch. Armed
/// once per process by `crate::dense_wq_startup` (value validation,
/// DENSE_WQ_ARMED marker and the DENSE_WQ_GATE config check all live there);
/// the decode region only reads these cached bools, so a captured CUDA graph
/// never touches the environment. Both serve single-row steps (t == 1) only:
/// the wider prefill/batch lanes keep the f32 weights byte for byte.
fn dense_wq_on() -> bool {
    super::dense_wq_armed()
}

fn dense_wq_gate_on() -> bool {
    super::dense_wq_gate_armed()
}

/// Stage-2 P4e3: the dense GEMV N-merge switch. Armed once per process by
/// `crate::dense_nmerge_startup` (value validation and the
/// DENSE_NMERGE_ARMED marker live there); the decode region only reads the
/// cached bool, so a captured CUDA graph never touches the environment. It
/// serves single-row steps (t == 1) only: prefill and the batch lane keep the
/// separate launches and the original weight buffers.
fn dense_nmerge_on() -> bool {
    super::dense_nmerge_armed()
}

/// Stage-2 P4e2: one dense projection (n_tok == 1) through the fp8 e4m3
/// weight GEMV. `wq` is the load-time cache of the *same* f32 weight the
/// matmul_f32 site consumes; the activation row stays f32 (only the weight is
/// quantized), so this replaces one launch with one launch and adds no
/// activation quantization. A missing cache is a loud error, never a silent
/// fallback to f32.
fn dense_wq_gemv1(
    dst: &mut DeviceBuf,
    wq: Option<&super::WqW>,
    src: &DeviceBuf,
    k: u32,
    n: u32,
) -> Result {
    let q = wq.ok_or_else(|| {
        format!("dense wq: fp8 weight cache missing for k={k} n={n} (load conversion skipped?)")
    })?;
    ig_kernels::dense_wq_gemv(dst, &q.w, &q.s, src, k, n)?;
    Ok(())
}


/// Stage-2 W3: the t > 1 half of the dense N-merge switch. Armed once per
/// process by `dense_nmerge_t8_startup` (value validation, the ARMED marker
/// and the IG_DENSE_FP8 refusal live in `lib.rs`); the batch region only reads
/// the cached bool, so a captured CUDA graph never touches the environment.
fn dense_nmerge_t8_on() -> bool {
    super::dense_nmerge_t8_armed()
}

/// Stage-2 W3b (`IG_NMERGE_T8_PREQ=1`, default off): the same two merged
/// pairs, on the W4 one-weight-read `preq8` body instead of W3's legacy tiled
/// body (the W3 measurement showed the tiled body is slower than the MMQ GEMMs
/// it replaces). Latched with the W3 switch by the same startup check, so the
/// two can never be armed together.
fn dense_nmerge_t8_preq_on() -> bool {
    super::dense_nmerge_t8_preq_armed()
}

/// Stage-2 W3/W3b: is any t > 1 N-merge lane armed? The two switches are
/// mutually exclusive at startup, so one predicate selects the family.
fn dense_nmerge_batch_on() -> bool {
    dense_nmerge_t8_on() || dense_nmerge_t8_preq_on()
}

/// Stage-2 W3: the merged GEMM's row scope. t == 1 belongs to the E3 one-row
/// entry; blocks wider than the 16-token tile (prefill) keep the separate
/// launches. Kept next to the entry's C guard (`dense_nmerge_rows_scope_ok`).
fn dense_nmerge_t8_rows_ok(t: u32) -> bool {
    (2..=16).contains(&t)
}

/// Stage-2 W3b: the preq8 body's row scope (3..=8). t == 1 is the E3 one-row
/// entry, t == 2 routes to the warp8v7b two-token kernel whose reduction order
/// differs, and t >= 9 is outside the preq8 entry's instantiation set; all of
/// them keep the separate launches. Kept next to the C guard
/// (`dense_nmerge_rows8_scope_ok`).
fn dense_nmerge_t8_preq_rows_ok(t: u32) -> bool {
    (3..=8).contains(&t)
}

/// Stage-2 W3/W3b: the row scope of the armed family. A pure function of t
/// plus the latched switches, so a captured graph's branch matches its replay.
fn dense_nmerge_batch_rows_ok(t: u32) -> bool {
    if dense_nmerge_t8_preq_on() {
        dense_nmerge_t8_preq_rows_ok(t)
    } else {
        dense_nmerge_t8_rows_ok(t)
    }
}

/// Stage-2 W3: one loud, once-per-(pair, reason) refusal line. A pair the
/// merged lane cannot serve keeps both separate launches; this line is the
/// only observable, so it is emitted as soon as the pair is first evaluated
/// (capture/plain execution), never on graph replay.
fn dense_nmerge_t8_refuse(what: &'static str, why: &'static str, detail: &str) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<Vec<(&'static str, &'static str)>>> =
        std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut seen = match seen.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if seen.contains(&(what, why)) {
        return;
    }
    seen.push((what, why));
    drop(seen);
    eprintln!(
        "ds: NMERGE_T8_REFUSED {what}: {why} ({detail}); separate launches kept"
    );
}

/// Stage-2 W3 (`IG_NMERGE_T8=1`, t in 2..=16) / W3b
/// (`IG_NMERGE_T8_PREQ=1`, t in 3..=8): one merged q8_0 GEMM for a same-K
/// dense pair (q_a + kv, shared-expert gate + up). `wq` is the load-time
/// merged [n0 + n1, in_dim] q8_0 matrix (the E3 layout: the two source
/// matrices' rows memcpy'd verbatim). The segmented epilogue writes rows below
/// n0 to `dst0` and the rest to `dst1`, so every element is bitwise identical
/// to the separate legacy launches the pair replaces. Which body runs is the
/// armed family: W3's legacy 16-token tiled body, or W3b's one-weight-read
/// preq8 body (the same arithmetic, one launch instead of two, and no shared
/// staging / bank conflict). `preq` selects the fused norm/quant activation
/// lane (`xq`/`xscale`); otherwise the f32 rows are quantized inside the
/// entry, exactly like the separate path.
///
/// Returns Ok(false) after a loud refusal for any case outside the lane's
/// envelope: switch off, t outside the armed family's rows, missing merged
/// layout, shape or buffer mismatch, or a launch refusal. The caller then runs
/// both separate launches, so a refusal never leaves a partially written
/// output.
#[allow(clippy::too_many_arguments)]
fn dense_nmerge_t8_pair(
    dst0: &mut DeviceBuf,
    dst1: &mut DeviceBuf,
    wq: Option<&DeviceBuf>,
    normed: &DeviceBuf,
    xq: &DeviceBuf,
    xscale: &DeviceBuf,
    preq: bool,
    in_dim: u32,
    n0: u32,
    n1: u32,
    t: u32,
    what: &'static str,
) -> Result<bool> {
    if !dense_nmerge_batch_on() {
        return Ok(false);
    }
    if !dense_nmerge_batch_rows_ok(t) {
        let why = if dense_nmerge_t8_preq_on() {
            "t outside 3..=8"
        } else {
            "t outside 2..=16"
        };
        dense_nmerge_t8_refuse(what, why, &format!("t={t}"));
        return Ok(false);
    }
    let Some(wq) = wq else {
        dense_nmerge_t8_refuse(
            what,
            "merged weight layout unavailable",
            "the load-time buffers are only built when IG_DENSE_NMERGE=1, IG_NMERGE_T8=1 or IG_NMERGE_T8_PREQ=1 is set before the weight load",
        );
        return Ok(false);
    };
    if in_dim == 0 || in_dim % 32 != 0 || n0 == 0 || n1 == 0 {
        dense_nmerge_t8_refuse(
            what,
            "shape does not fit the merged q8_0 GEMM",
            &format!("in_dim={in_dim} n0={n0} n1={n1}"),
        );
        return Ok(false);
    }
    let row_bytes = (in_dim as usize / 32) * 34;
    let rows = match (n0 as usize).checked_add(n1 as usize) {
        Some(v) => v,
        None => {
            dense_nmerge_t8_refuse(what, "row count overflow", &format!("n0={n0} n1={n1}"));
            return Ok(false);
        }
    };
    let need_w = match rows.checked_mul(row_bytes) {
        Some(v) => v,
        None => {
            dense_nmerge_t8_refuse(what, "weight byte count overflow", &format!("rows={rows}"));
            return Ok(false);
        }
    };
    if wq.bytes() < need_w {
        dense_nmerge_t8_refuse(
            what,
            "merged weight buffer is shorter than the rows it must cover",
            &format!("bytes={} need={need_w} rows={rows} row_bytes={row_bytes}", wq.bytes()),
        );
        return Ok(false);
    }
    let need0 = (t as usize).checked_mul(n0 as usize).and_then(|v| v.checked_mul(4));
    let need1 = (t as usize).checked_mul(n1 as usize).and_then(|v| v.checked_mul(4));
    match (need0, need1) {
        (Some(a), Some(b)) if dst0.bytes() >= a && dst1.bytes() >= b => {}
        _ => {
            dense_nmerge_t8_refuse(
                what,
                "destination buffers do not cover t rows",
                &format!(
                    "t={t} n0={n0} n1={n1} dst0={} dst1={}",
                    dst0.bytes(),
                    dst1.bytes()
                ),
            );
            return Ok(false);
        }
    }
    // W3b's entries answer Ok(false) on a shape/geometry refusal (the caller
    // then keeps the separate launches); W3's entries only fail hard. Both map
    // into the same Ok(true) = "the pair is served" contract.
    let launched: ig_kernels::Result<bool> = if dense_nmerge_t8_preq_on() {
        if preq {
            ig_kernels::matmul_q8_0_seg2_rows8_preq(dst0, dst1, wq, xq, xscale, in_dim, n0, n1, t)
        } else {
            ig_kernels::matmul_q8_0_seg2_rows8(dst0, dst1, wq, normed, in_dim, n0, n1, t)
        }
    } else if preq {
        ig_kernels::matmul_q8_0_seg2_rows_preq(dst0, dst1, wq, xq, xscale, in_dim, n0, n1, t)
            .map(|_| true)
    } else {
        ig_kernels::matmul_q8_0_seg2_rows(dst0, dst1, wq, normed, in_dim, n0, n1, t).map(|_| true)
    };
    match launched {
        Ok(true) => Ok(true),
        Ok(false) => {
            dense_nmerge_t8_refuse(what, "merged entry refused the shape", &format!("t={t}"));
            Ok(false)
        }
        Err(e) => {
            dense_nmerge_t8_refuse(what, "merged entry refused", &format!("{e}"));
            Ok(false)
        }
    }
}

/// Cell-4 D2c: one dense projection through the fp4 path (n_tok == 1):
/// quantize the f32 activation row (the pre-quantization row the q8_0 lane
/// consumes), then write the f32 result straight into the original
/// destination buffer (batch == 1).
#[cfg(ig_dense_fp8)]
fn dense_fp4_gemv1(
    dst: &mut DeviceBuf,
    wfp: Option<&super::Fp4W>,
    src: &DeviceBuf,
    k: u32,
    n: u32,
) -> Result {
    let fp =
        wfp.ok_or_else(|| "dense fp4: weight cache missing (load conversion skipped?)".to_string())?;
    let slots = super::DENSE_FP4_SCRATCH
        .get()
        .ok_or_else(|| "dense fp4: scratch not armed (load conversion skipped?)".to_string())?;
    let mut v = slots.lock().unwrap();
    let s = v
        .iter_mut()
        .find(|s| s.k == k && s.n == n && s.batch == 1)
        .ok_or_else(|| format!("dense fp4: no scratch for k={k} n={n} batch=1"))?;
    ig_kernels::dense_gemv_abi::quant_act(s.xq.ptr_mut(), s.xs.ptr_mut(), src.ptr(), k)?;
    ig_kernels::dense_gemv_abi::gemv_fp4_batched(
        dst.ptr_mut(),
        fp.w.ptr(),
        fp.s.ptr(),
        s.xq.ptr(),
        s.xs.ptr(),
        k,
        n,
        1,
    )?;
    Ok(())
}

/// Cell-4 D2c: a batch-2 pair (same K, same N, same activation row):
/// quantize once per member slot, gemv into the scratch batch output, then
/// two d2d copies into the original destination buffers.
#[cfg(ig_dense_fp8)]
fn dense_fp4_gemv2(
    dst0: &mut DeviceBuf,
    dst1: &mut DeviceBuf,
    wfp: Option<&super::Fp4W>,
    src: &DeviceBuf,
    k: u32,
    n: u32,
) -> Result {
    let fp =
        wfp.ok_or_else(|| "dense fp4: weight cache missing (load conversion skipped?)".to_string())?;
    let slots = super::DENSE_FP4_SCRATCH
        .get()
        .ok_or_else(|| "dense fp4: scratch not armed (load conversion skipped?)".to_string())?;
    let mut v = slots.lock().unwrap();
    let s = v
        .iter_mut()
        .find(|s| s.k == k && s.n == n && s.batch == 2)
        .ok_or_else(|| format!("dense fp4: no scratch for k={k} n={n} batch=2"))?;
    // Member stride must equal the gemv ABI's batch_stride_B (k elements =
    // k/2 bytes); Fp4Scratch.xq rounds only the LAST member's allocation up
    // to the full-block write footprint (latent guard; k % 32 == 0 in the
    // real shapes).
    let kbytes = k as usize / 2;
    let sbytes = ((k as usize + 63) / 64) * 512;
    for b in 0..2usize {
        ig_kernels::dense_gemv_abi::quant_act(
            unsafe { s.xq.ptr_mut().add(b * kbytes) },
            unsafe { s.xs.ptr_mut().add(b * sbytes) },
            src.ptr(),
            k,
        )?;
    }
    ig_kernels::dense_gemv_abi::gemv_fp4_batched(
        s.out.ptr_mut(),
        fp.w.ptr(),
        fp.s.ptr(),
        s.xq.ptr(),
        s.xs.ptr(),
        k,
        n,
        2,
    )?;
    ig_kernels::copy_d2d(dst0, 0, &s.out, 0, n as usize * 4)?;
    ig_kernels::copy_d2d(dst1, 0, &s.out, n as usize * 4, n as usize * 4)?;
    Ok(())
}

/// Bytes touched by one launch-timing control fill. The perturbing cost is the
/// launch itself (~1-2 us), so the fill stays small: `IG_EP_LAUNCH_PAD` adds
/// one default-stream launch per fill and shifts the EP overlap window without
/// burning bandwidth.
const PAD_SCRATCH_BYTES: usize = 256 << 10;

/// `IG_EP_LAUNCH_PAD` (default 0): number of default-stream device fills
/// inserted before the EP dispatch issue, the launch-timing control of the
/// W-ING-2/3 explicit-dependency work. Frozen with the capture (see
/// `forward_dsv4_ep_graph`'s snapshot list) so a replay reproduces the
/// recorded schedule.
fn ep_pad_launches() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_EP_LAUNCH_PAD")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
    })
}

/// F5.4-R4: capture/snapshot D2D copy. Default async (enqueued only, FIFO
/// ordered on the same stream as the kernels); `IG_R4_SYNCCOPY=1` falls back to
/// the synchronous `copy_d2d` (bisection control).
fn r4_copy(
    dst: &mut DeviceBuf,
    dst_off: usize,
    src: &DeviceBuf,
    src_off: usize,
    bytes: usize,
) -> Result {
    if r4_synccopy() {
        Ok(ig_kernels::copy_d2d(dst, dst_off, src, src_off, bytes)?)
    } else {
        Ok(ig_kernels::copy_d2d_async(dst, dst_off, src, src_off, bytes)?)
    }
}

/// O2 f2c / Q2b: max number of sequences in one batched forward (concurrency cap).
/// `BatchCtx`'s resident `hc_pool` is sized to `conc_max() * batch_max()` (provable
/// upper bound: `n_seq <= conc_max()` and `hc_stride <= batch_max()`). Runtime knob
/// `IG_CONC_MAX` (default `CONC_MAX_DEFAULT`, range [1, 256]) parsed once via
/// `OnceLock`; illegal values fail fast, non-default values print a banner. The
/// batch path also fails fast when an incoming batch exceeds the cap. Lane conc
/// measurements were 8/16/32; 64 covered them with margin.
const CONC_MAX_DEFAULT: usize = 64;

/// Runtime concurrency cap (`IG_CONC_MAX`, default `CONC_MAX_DEFAULT`, valid
/// range [1, 256]). `OnceLock` parses it once; illegal values fail fast.
pub(super) fn conc_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let n = parse_conc_max(std::env::var("IG_CONC_MAX").ok().as_deref());
        if n != CONC_MAX_DEFAULT {
            eprintln!("ds: IG_CONC_MAX={n} (default {CONC_MAX_DEFAULT})");
        }
        n
    })
}

/// Pure parse of `IG_CONC_MAX` (env read split out so the decision is
/// unit-testable without process-wide env mutation).
fn parse_conc_max(v: Option<&str>) -> usize {
    match v {
        None => CONC_MAX_DEFAULT,
        Some(s) => match s.trim().parse::<usize>() {
            Ok(n) if (1..=256).contains(&n) => n,
            _ => panic!("IG_CONC_MAX must be an integer in [1, 256], got {s:?}"),
        },
    }
}

/// `hc_pool` slot count (rows summed over all sequences) for the batch path.
/// Upper bound: `n_seq <= conc_max` and `hc_stride <= batch_max`.
fn hc_pool_slots(conc_max: usize, batch_max: usize) -> usize {
    conc_max * batch_max
}

/// `hc_pool` byte size for the batch path: each slot holds `n_hc * n_embd` f32.
/// Scales linearly with `IG_CONC_MAX`, so raising it covers conc > 64.
fn hc_pool_bytes(conc_max: usize, batch_max: usize, n_hc: usize, n_embd: usize) -> usize {
    hc_pool_slots(conc_max, batch_max) * n_hc * n_embd * 4
}

/// comp5b slot-space dimension. The compressor pool is indexed by the KV slot
/// (`rt.kv_slot`, allocated from a `SlotBits` of `pool_slots()` entries), while
/// the per-step block tables are indexed by the batch run (<= `batch_max()`).
/// Both share `max_seq`, so it must cover the larger of the two. Sizing it to
/// `batch_max()` alone is the conc > batch_max() overflow (Q4-715): a KV slot at
/// `pool_slots() - 1` indexes a row past a `batch_max()`-row pool.
fn comp5b_slot_space(batch_max: usize, pool_slots: u32) -> u32 {
    batch_max.max(pool_slots as usize) as u32
}

/// Process-stable device budget for the DSV4 batch path (seam S-Q4-001). The
/// axes come from the once-parsed env knobs (IG_BATCH_MAX / IG_CONC_MAX /
/// IG_POOL_SLOTS) and the model shape, so the budget is frozen (lock) at first
/// use and the startup banner is printed once.
///
/// n_seq_max = min(conc_max, pool_slots): a live sequence needs both an hc_pool
/// slot and a KV slot, so the smaller space bounds the batch.
pub(crate) fn device_budget_for(s: &Shape) -> &'static crate::DeviceBudget {
    static B: std::sync::OnceLock<crate::DeviceBudget> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        let mut b = crate::DeviceBudget::derive(
            conc_max().min(pool_slots() as usize),
            batch_max(),
            s.n_expert_used as usize,
            s.n_embd as usize,
            s.n_ff_exp as usize,
            pool_slots() as usize,
        );
        b.lock();
        if std::env::var_os("IG_QUIET").is_none() {
            eprintln!("{}", b.banner());
        }
        b
    })
}

/// `hc_pool` slot index for one row: `seq_idx * hc_stride + local_pos`.
#[inline]
fn hc_slot(seq_idx: usize, hc_stride: usize, local_pos: usize) -> usize {
    seq_idx * hc_stride + local_pos
}

/// A10 v0.41b: the o-proj intermediate scratch zeroing flag. It is resolved
/// ONCE, outside the captured region (the capture guard rejects env reads
/// that happen while recording), and then only read from the cache inside
/// the body.
static A10_OPROJ_LOW_ZERO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Resolve the flag from the environment (call this OUTSIDE any capture).
fn a10_oproj_low_zero() -> bool {
    *A10_OPROJ_LOW_ZERO.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_OPROJ_LOW_ZERO")
            .map(|v| v != "0")
            .unwrap_or(false)
    })
}

/// K1-oproj: minimum token count for the grouped-MMQ out-projection. Historically
/// hard-coded to 32 because grouped MMQ was CUDA-graph-incompatible and crashed at
/// small t (o2g batch-a t=3, cudaError 700). `IG_OPROJ_MMQ_MIN_T` lowers it for
/// controlled experiments only; default 32 keeps the historical behaviour.
fn oproj_mmq_min_t() -> usize {
    std::env::var("IG_OPROJ_MMQ_MIN_T")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32)
}

/// N1-S3: runtime knob for `T_MAX` (`IG_T_MAX` in {16,32,64,128,256,512}; default is
/// now 64 per RC2-C decision A, was 16; illegal values
/// fail-fast). Parsed once via OnceLock; the first call (first State creation / first forward)
/// fixes the tier. The increase
/// applies to all of:
/// (1) the chunked-prefill sub-block width shared by the serial and batch paths -- MoE calls
///    `dsv4_moe` once per chunk
///    and its n_tok scales accordingly; both sides use the same width -> call granularity stays
///    identical and equivalence is unchanged (self-consistent under A/B comparison);
/// (2) the batch-block row cap `batch_max()` (rows per block when packing across seqs; the
///    BatchCtx host buffers scale accordingly,
///    sharing a one-time allocation, so the cost is small);
/// (3) per-State `Dsv4Rt` scratch (hc_cur/hc_next etc. sized by T_MAX, scaling linearly with the
///    number of seqs --
///    this is the main cost on the "buffer growth" side; at T_MAX=64 it is about 4x per seq of
///    the 16 setting).
/// All kernel FFIs take n_tok as a runtime parameter (row-parallel grid), with no compile-time
/// <=64 assumption; the >64 tiers
/// (opened for the 20260907 block-width experiment) have an equivalence argument isomorphic to
/// 32/64 (tokens within a chunk are independent),
/// numeric A/B comparison covers 32/64 (n1s3 lane); 128-512 are throughput-experiment tiers.
/// `pub(super)`: the spec_rows lower bound in lib.rs follows this value (dsv4 verify is
/// constrained by T_MAX sub-batching).
pub(super) fn t_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let n = match std::env::var("IG_T_MAX") {
            Ok(v) => match v.parse::<usize>() {
                Ok(n) if (16..=512).contains(&n) && n.is_power_of_two() => n,
                _ => panic!("IG_T_MAX only supports powers of 2 in 16-512, got {v:?}"),
            },
            Err(_) => T_MAX,
        };
        if n != T_MAX {
            eprintln!("ds: IG_T_MAX={n} (default {T_MAX}; chunk width and batch-block row cap scale together)");
        }
        n
    })
}

/// Stage-1.4 PREFILL-A (default off, `IG_PREFILL_MOE_STEP`): the routed-MoE
/// step width of the chunked prefill -- the number of token rows one engine MoE
/// dispatch carries.
///
/// Unset / empty / `0` keeps the historical width `t_max()` (64 by default)
/// bit for bit. A set value must be a power of two in `[t_max(),
/// PREFILL_MOE_STEP_MAX]` (2048 since parent order B-1); any other value panics with
/// `IG_PREFILL_MOE_STEP_REFUSED` instead of being clamped, because an
/// over-wide step pushes the EP static receive bound `world * step` past the
/// slot-indexed routed-MoE scratch (`moe_recv_rows`).
///
/// Scope: only the prefill sub-chunk width moves. The decode step (t == 1), the
/// captured decode graph, the attention width and the KV layout are untouched;
/// the row-sized buffers the prefill path walks follow `prefill_alloc_rows()`.
/// vLLM v0.29.0 `ParallelConfig.dbo_prefill_token_threshold` default
/// (`vllm/config/parallel.py:228`); `ubatch_utils.check_ubatch_thresholds`
/// splits a prefill batch at or above it when DBO is armed. Kept as a named
/// constant so the M-sweep arms and the lease criteria share one number.
pub(super) const PREFILL_DBO_SPLIT_THRESHOLD: usize = 512;

pub(super) fn prefill_moe_step() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let tm = t_max();
        let raw = std::env::var("IG_PREFILL_MOE_STEP").ok();
        // Stage-2 T-1: the accepted range follows the armed ceiling tier. The
        // factory tier keeps [t_max, PREFILL_MOE_STEP_MAX] (2048 since parent
        // order B-1, 2026-10-12) and the historical refusal message byte for
        // byte (the resolver owns that string).
        let step = match resolve_prefill_moe_step(raw.as_deref(), tm, prefill_step_cap()) {
            Ok(n) => n,
            Err(e) => panic!("{e}"),
        };
        if step > tm && prefill_attn_batch() {
            // The two prefill switches are not composable: the batched lane's
            // ring is sized SWA_WINDOW + t_max (paged_kv.rs), so a sub-chunk
            // wider than t_max would clobber the rows its own first queries
            // still read. Refuse loudly instead of silently corrupting.
            panic!(
                "IG_PREFILL_MOE_STEP_REFUSED: IG_PREFILL_MOE_STEP={step} > t_max {tm} cannot be combined with IG_PREFILL_ATTN_BATCH (ring cap SWA_WINDOW + t_max); refusing"
            );
        }
        if step != tm {
            eprintln!(
                "ds: IG_PREFILL_MOE_STEP on step={step} rows (t_max {tm}); prefill MoE dispatch width {step}, slot scratch lifted to world*{step}"
            );
            // Stage-2 S1: the A/B baseline is a vLLM arm, and
            // vLLM's DBO ubatching splits a prefill chunk at
            // `dbo_prefill_token_threshold` (512 in v0.29.0). A chunk at or above that threshold would be run as
            // two ubatches there while we run it as one step, i.e. "large M"
            // would silently become "two medium M" on one side of the
            // comparison. Our engine has no DBO, so there is nothing to switch
            // off here; warn loud and make the lease criteria check it instead.
            if step >= PREFILL_DBO_SPLIT_THRESHOLD {
                eprintln!(
                    "ds: IG_PREFILL_MOE_STEP WARNING prefill step {step} >= {PREFILL_DBO_SPLIT_THRESHOLD}: the vLLM arm of any M-sweep A/B MUST keep DBO off (enable_dbo=False / ubatch_size=1), otherwise its chunk is split into 2 ubatches at dbo_prefill_token_threshold and the comparison is no longer same-shape"
                );
            }
        }
        step
    })
}

/// Stage-2 T-1: the `State::max_batch` floor of the DSV4 family, owned in one
/// place so the runtime (lib.rs State construction) and the CPU capacity
/// self-check lane read the same expression instead of two copies that can
/// drift. `step_rows` is the prefill MoE step (0 for the non-DSV4 families,
/// which keep the historical floor).
///
/// Stage-2 T-1 note: this is why a raised ceiling is a tier and not a free
/// knob -- `mb` is the floor every `mb`-sized State buffer and the receive
/// scratch are built from, so widening the step lifts the whole State layout.
pub fn state_batch_floor(step_rows: usize) -> usize {
    parse_batch_floor(
        std::env::var("IG_BATCH").ok().as_deref(),
        super::dspark::chunk_max(),
        step_rows,
    )
}

/// Pure body of [`state_batch_floor`] (env-free, unit-testable). Faithful to the
/// pre-T-1 inline expression: `IG_BATCH` unset or unparsable -> 256, floor 1.
pub fn parse_batch_floor(ig_batch: Option<&str>, chunk_max: usize, step_rows: usize) -> usize {
    let mb = match ig_batch.map(str::trim) {
        None | Some("") => 256u32,
        Some(s) => s.parse::<u32>().unwrap_or(256).max(1),
    };
    mb.max(chunk_max as u32).max(step_rows as u32) as usize
}

/// Stage-2 T-1: `State::moe_recv_rows` (the slot-indexed routed-MoE receive
/// scratch) owned in one place. With a raised step the receive path may hand
/// the scratch `world * step` rows, which is exactly the `mb_moe` the A2.5b
/// switch already gives the other MoE buffers; at the factory step the
/// historical `mb` is kept bit for bit.
pub fn state_recv_rows(mb_moe: u32, mb: u32) -> u32 {
    if prefill_moe_step() > t_max() {
        mb_moe
    } else {
        mb
    }
}

/// Stage-2 round-5 D6: row capacity of the grouped-MMQ selection scratch
/// (`State::mmq_inv` / `State::mmq_dst`, i.e. the `ids_src1_inv` / `ids_dst`
/// maps).
///
/// `dsv4_moe_static_mmq` indexes that pair map by `n_tok * n_expert_used`, and
/// on the static-device EP lane `n_tok` is the RECEIVE row count (fixed-recv
/// pads it to `world * dispatch width`), not the token count. The capacity
/// therefore has to follow `recv_rows` -- the same bound the slot-indexed MoE
/// scratch (`router_selected` / `expert_ptrs` / `moe_mid`) is built from --
/// while the default (switch unset) keeps the historical `mb` capacity.
pub fn mmq_scratch_rows(mmq_ep: bool, mb: u32, recv_rows: u32) -> u32 {
    if mmq_ep {
        recv_rows.max(mb)
    } else {
        mb
    }
}
/// Stage-2 T-1: `t_max()` for the capacity self-check lane (the serial chunk
/// width the step is measured against).
pub fn prefill_t_max() -> usize {
    t_max()
}
/// Stage-1.4 PREFILL-A: row-sized allocation basis for everything the prefill
/// path walks (the per-State `Dsv4Rt` streams, `State` scratch, the routed-MoE
/// slot tables). Unset `IG_PREFILL_MOE_STEP` keeps it `t_max()`, so the default
/// layout is byte-identical.
///
/// Stage-2 T-1: `pub` so the CPU self-check lane
/// (`ig-prefill-step-plan`) reads the engine's own basis instead of
/// re-deriving it; the ceiling tier is the only way this value can exceed the
/// factory row basis.
///
/// Stage-2 P1-2 (S-2 ratchet): a ceiling tier ABOVE the factory tier
/// (`IG_PREFILL_MOE_STEP_CAP=4096`) lifts the basis to that tier even while the
/// armed step is narrower, so the capacity the tier table can request is
/// allocated before that tier is requested. Factory / narrowed tiers are
/// unchanged (see the `ratchet_alloc_rows` body below).
pub fn prefill_alloc_rows() -> usize {
    ratchet_alloc_rows(t_max(), prefill_moe_step(), prefill_step_cap())
}

/// Stage-2 P1-2 (S-2 capacity ratchet): allocate the prefill row basis from the
/// DECLARED ceiling, not only from the width actually armed.
///
/// Why: `fp8_devcsr_max_rows()` is
/// `world * prefill_alloc_rows()`, so a declared tier that the row basis does not
/// cover is a structural overrun the moment that tier is requested. The
/// allocation must therefore be derived from the upper bound, the way upstream
/// `get_prefill_workspace_size(max_model_len)` pre-allocates from the static
/// bound. The ratchet is armed ONLY by a ceiling ABOVE the factory tier
/// (`ceiling > PREFILL_MOE_STEP_MAX`): unset and explicit 2048 keep the
/// historical `max(t_max, step)` basis bit for bit, and a narrowing (512) is not
/// a reservation either, so the default layout and the reachable 512/2048 arms
/// do not move. At the raised 4096 tier the basis becomes
/// `max(t_max, step, 4096)`, hence `world * 4096 = 32 768` rows of device-CSR
/// capacity.
///
/// Pure body: the env latches are read by [`prefill_alloc_rows`] only, so this
/// arithmetic is unit-testable without mutating process-global env (the latch is
/// process-wide and parallel tests must not race on `set_var`).
fn ratchet_alloc_rows(tm: usize, step: usize, ceiling: usize) -> usize {
    let base = tm.max(step);
    if ceiling > PREFILL_MOE_STEP_MAX {
        base.max(ceiling)
    } else {
        base
    }
}

/// Stage-2 S0: the row basis every **per-step comp emitter** must be sized by.
///
/// `batch_max()` bounds the *batch* rows (multi-seq / decode-batch shapes);
/// `prefill_alloc_rows()` bounds the *prefill sub-chunk* rows. A prefill step
/// is one or the other depending on the lane, so the capacity is the larger of
/// the two. With every knob unset both are `t_max()` and this is the historical
/// value, i.e. the default allocation is byte-identical.
pub fn comp5b_rows() -> u32 {
    batch_max().max(prefill_alloc_rows()) as u32
}

/// The widest receive a batch lane PREFILL block can hand an expert path, i.e.
/// `max(prefill_alloc_rows(), batch_max())`.
///
/// The two numbers are the two ways a block grows: `IG_PREFILL_MOE_STEP` widens
/// one sequence's chunk (and is the row basis the scratch is allocated from),
/// `IG_BATCH_MAX` packs several sequences into one block. A prefill admission
/// gate must bound the larger, and it has to be answerable before any `State`
/// exists -- hence this accessor instead of the private `batch_max()`.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub fn prefill_block_rows() -> usize {
    prefill_alloc_rows().max(batch_max())
}

/// RC2-B1: block row limit for the multi-seq batch path, decoupled from the unit
/// width `t_max()`.
///
/// Default = `t_max()` (legacy behavior, bit-identical). `IG_BATCH_MAX` may raise it
/// (integer, `>= t_max()`, `<= 4096`) so `pack_units` can pack several units into one
/// block -- i.e. cross-seq packing for prefill, which cuts the number of
/// `(block, layer)` steps and their per-step host seams. `t_max()` (the per-seq chunk
/// width consumed by the comp/indexer recursion) is unchanged.
///
/// Memory: `BatchCtx::alloc` sizes ~40 buffers by this value, the largest being
/// `hc_pool = conc_max() * batch_max() * n_hc * n_embd * 4`; therefore raising it is
/// opt-in and validated against a cap.
fn batch_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let tm = t_max();
        match std::env::var("IG_BATCH_MAX") {
            Ok(v) => match v.parse::<usize>() {
                Ok(n) if n >= tm && n <= 4096 => n,
                _ => panic!("IG_BATCH_MAX must be an integer in [{tm}, 4096], got {v:?}"),
            },
            Err(_) => tm,
        }
    })
}

/// Decode-batch descriptor blob row width (the attn + comp + idx descriptor
/// rows). Allocation (dec_desc/DEC_STAGE) and blob construction (decode batch
/// path) share this one expression: the k25af4 c16 H2D overflow came from a
/// magic-number drift (144 vs the actual 160). S12-0 raises the row to 224B/t
/// by extending the multi-row suffix; keep this the single width owner.
///
fn dec_desc_row_bytes() -> usize {
    std::mem::size_of::<ig_kernels::Dsv4DecAttn>()
        + 2 * std::mem::size_of::<ig_kernels::Dsv4DecCstep>()
}

/// Stage-2 P3 (W1c-2): byte offset of layer `il`'s decode-descriptor segment
/// in the widened `bc.dec_desc` (one segment per execution layer). The eager
/// body keeps uploading into segment 0 exactly as before; the whole-step batch
/// graph lane prewrites every layer's segment outside the recorded region, so
/// the recorded body reads per-layer descriptors without any in-region H2D.
fn dec_desc_layer_off(il: usize) -> usize {
    il * batch_max() * dec_desc_row_bytes()
}

/// N1-S12c: S12 prefill-attention batching gate. DEFAULT OFF: while this is
/// false the multi-row varlen path (S12-1) is never selected, so dec_batch /
/// dec_shaped and every emitted plan stay bit-identical to the per-token
/// path. S12-1 relaxes the `dec_batch` gate under this flag.
///
/// S4-lite-P2 wires this same default-off gate into the eager serial prefill
/// (`eval_dsv4_layer`): with it on, one sub-chunk's FMHA is deferred into a
/// single `fmha_attend_batch` launch per (layer, sub-chunk) over the enlarged
/// SWA ring, instead of one `fmha_attend_row` launch + staging drain per
/// token. Unset keeps the historical per-row path bit for bit.
fn prefill_attn_batch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PREFILL_ATTN_BATCH").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// S4-lite-P2 (default off, IG_PREFILL_MASK_BATCH): defer the per-token
/// indexer-mask readback in the eager prefill lanes. The device select writes
/// one mask per token; each token's mask is parked in its own slice of
/// \`allowed_t\` (device-to-device, stream-ordered, no drain) and the single
/// blocking readback happens once per (layer, sub-chunk) instead of once per
/// (layer, token).
///
/// Covered lanes:
/// - serial single-sequence prefill (\`eval_dsv4_layer\`), since S4-lite-P2;
/// - multi-sequence batch prefill (\`run_gate\`-open runs of the batch lane):
///   the same parking, one readback per (layer, run). That lane can only defer
///   when every row of the run already goes to the single post-loop
///   \`fmha_attend_batch\` launch (\`pfb\`), because the mask is the input of the
///   host dense page-row half that is built after the loop; the legacy
///   per-token attention kernel consumes the mask on the device inside the
///   loop and stays on the historical path ([mask_readback_batched]).
///
/// Off => the historical per-token readback, bit for bit. The value is parsed
/// strictly: unset / empty / "0" / "false" keep the lane off, "1" / "true" arm
/// it, and any other value panics at the first read (never a silent guess).
fn prefill_mask_batch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        match parse_prefill_mask_batch(std::env::var("IG_PREFILL_MASK_BATCH").ok().as_deref()) {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        }
    })
}

/// Strict parser for \`IG_PREFILL_MASK_BATCH\` (unit-tested): unset, empty, "0"
/// and "false" are off; "1" and "true" are on; every other value is refused by
/// name instead of being read as "on" or silently ignored.
fn parse_prefill_mask_batch(v: Option<&str>) -> std::result::Result<bool, String> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some(s) if s.eq_ignore_ascii_case("false") => Ok(false),
        Some(s) if s.eq_ignore_ascii_case("true") => Ok(true),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "IG_PREFILL_MASK_BATCH_REFUSED: IG_PREFILL_MASK_BATCH={other:?} is not a boolean \
             (unset/empty/0/false keeps the historical per-token mask readback, 1/true parks the \
             masks in allowed_t and reads them back once per (layer, sub-chunk)); refusing \
             instead of guessing"
        )),
    }
}

/// Pure lane decision for the batched mask readback (unit-tested; no env, no
/// device). The switch alone never changes the loop: the mask is the input of
/// the host dense page-row half, so every row of the run must already be
/// deferred to the post-loop batched FMHA launch (\`pfb\`), and the FMHA lane
/// must be the one in use (the legacy per-token attention kernel consumes the
/// mask on the device inside the loop).
fn mask_readback_batched(switch_on: bool, pfb: bool, fmha: bool) -> bool {
    switch_on && pfb && fmha
}

/// P3-A (default off, IG_PREFILL_KVSTORE_BATCH): batch the eager serial
/// prefill's per-token KV row stores. The raw ring rows of the whole sub-chunk
/// are quantized by ONE `dsv4_kv_store_block` launch into a linear scratch
/// (N1-S11c-2, already used by the batch lane) and each row is then pushed into
/// its ring slot by a stream-ordered d2d copy instead of a per-token kernel
/// launch. When the deferred-attention lane is also on
/// (IG_PREFILL_ATTN_BATCH), the SWA pool mirror is written by at most two
/// `paged_kv_store_bf16_block` launches into the enlarged ring, replacing one
/// launch per token. Off => the historical per-token stores, byte for byte.
fn prefill_kvstore_batch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PREFILL_KVSTORE_BATCH").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// P3-A (default off, IG_PREFILL_COMP_BATCH): batch the indexer-lane compressor
/// recurrence. Every token of a sub-chunk walks the same device-side serial
/// recurrence, so the whole run goes through ONE `dsv4_comp_step_run` launch
/// (N1-S11c-3, already used by the batch lane) issued before the per-token loop;
/// the per-token causal compressed-row count is then read off the emit schedule
/// (same source as the kernel: (pos + 1) / ratio). Requires the device-select
/// lane (rt.idx_dev), because the host selector keeps a per-emit host mirror
/// that only the per-token loop can append to. Off => the historical per-token
/// steps, byte for byte.
fn prefill_comp_batch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PREFILL_COMP_BATCH").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// S-4 M1 (default off, IG_PREFILL_IDX_SELECT_BATCH): make the eager serial
/// prefill's indexer top-k selection independent of the top-k gate state.
///
/// Without it, a sub-chunk's selection is emitted PER TOKEN (score -> radix
/// top-k -> mask scatter, three launches) and only for the tokens whose causal
/// compressed-row width crossed `n_idx_topk`; the launch count of a sub-chunk
/// therefore depends on how many of its rows crossed the gate, and a sub-chunk
/// that straddles the gate pays the whole per-token interleave for its
/// selection (the pathology the S-4 selection mapped to vLLM's gate-free
/// indexer). With it, one fixed set of launches (row-batched score ->
/// row-batched radix top-k -> row-batched mask scatter, per
/// `idx_sel_group_rows` group) covers EVERY row of the sub-chunk: the gate
/// state only changes each row's causal width (the vLLM `topk` buffer `-1`
/// prefill + valid-count consumption form), never the launch structure. A row
/// that has not crossed the gate receives the identity selection, and the
/// row's own width decides whether its mask or the historical dense prefix is
/// consumed, so every row keeps its numbers.
///
/// Prerequisites, all refused loudly (never a silent fallback): device
/// selector lane (`rt.idx_dev`), FMHA lane, `t >= 2`, no graph capture, and the
/// row-batched top-k must land on the same dispatch tier as the single-row
/// call (`idx_sel_batch_precheck`). Rows of a `t == 1` step have no sub-chunk
/// to batch and keep the historical per-token selection.
/// Off => the historical per-token selection, bit for bit.
fn prefill_idx_select_batch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        parse_prefill_idx_select_batch(
            std::env::var("IG_PREFILL_IDX_SELECT_BATCH").ok().as_deref(),
        )
    })
}

/// Pure parser for `IG_PREFILL_IDX_SELECT_BATCH` (unit-tested): unset, empty,
/// "0" and "false" are off; every other value is on.
fn parse_prefill_idx_select_batch(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some(s) => !s.eq_ignore_ascii_case("false"),
    }
}

/// Round five (`IG_PREFILL_IDX_LAYER`, default off): run the layer's indexer
/// recursion as ONE launch with `grid = n_runs` (blockIdx.x = run, one block per
/// run) over a 48 B per-run descriptor, instead of one
/// `dsv4_comp_step_run` launch per run.
///
/// The eight runs of a layer are independent by construction (per-run state
/// rows, per-run emit rows, per-run input rows), so the launch form is a
/// SHAPE change, not a math change: both forms run the same device body over
/// the same rows. A typo reads
/// as off, never as a silently different shape, and the armed lane proves the
/// bit-exactness claim on the device before any forward
/// (`IDX_LAYER_SELFTEST_OK`).
fn idx_layer_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var("IG_PREFILL_IDX_LAYER").ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// S-1 4a (default off, `IG_PREFILL_PAGEROW_DEV`): write the eager masked
/// per-token prefill page row on the device instead of building it on the host.
///
/// Today the eager masked lane does one blocking mask readback per (token,
/// indexer layer) (`rt.allowed.read`), then `fill_page_row` builds the row and
/// an inline H2D uploads it. With this gate on, the same bytes are written by
/// two stream-ordered launches from the device top-k index set
/// (`route_p1_write` for the dense half + lens, `pagerow_dev_swa` for the SWA
/// half + tail padding), so the readback and the host build disappear for the
/// masked rows this lane covers.
///
/// Scope, fail-loud: only the per-token eager lane with the device selector and
/// the chunk-hoisted compressed rows is covered. Arming the gate on a shape
/// that would need any uncovered lane refuses instead of silently falling back
/// (`pagerow_dev_lane` / `pagerow_dev_geometry`); the table below is uploaded
/// once per (layer, sub-chunk) and never re-uploaded per token.
///
/// Off => the historical readback + host build + H2D path runs bit for bit.
///
/// Round five extends the SAME switch to the batched prefill call: there the
/// page table is a dense prefix (not an indexer selection), and it is written by
/// one grid = b launch from the device block table. One switch, two covered call
/// shapes, and either lane refuses the shapes it does not cover.
fn prefill_pagerow_dev() -> bool {
    crate::pagerow_dev::on()
}

/// Pure parser for `IG_PREFILL_PAGEROW_DEV` (unit-tested): unset, empty, "0"
/// and "false" are off; every other value is on. Kept as the local name of the
/// module's contract so the two lanes cannot drift apart.
#[cfg(test)]
fn parse_prefill_pagerow_dev(v: Option<&str>) -> bool {
    crate::pagerow_dev::parse(v)
}

/// Pure lane decision for the S-1 4a device page row (unit-tested; no env, no
/// device). Returns whether this layer's eager per-token loop may hand each
/// masked row to the device writer.
///
/// `mask_possible` is the chunk-level upper bound of the indexer width. When it
/// is false the lane is inert (`Ok(false)`, the loop keeps the historical host
/// path for the unmasked rows). When it is true the gate requires every input
/// the device writer consumes: the FMHA lane, the device selector (so
/// `rt.idx_ix` holds this token's set), the per-token selection (not the
/// row-batched selector, whose indices live in `idx_sel_ix`), the per-token
/// attention (not the deferred batched launch), and the chunk-hoisted dense
/// rows (`comp_new`, so the block table is complete before the loop and can be
/// uploaded once). Anything missing is refused loudly, never a silent fallback
/// that would turn the A/B into a half-device run.
#[allow(clippy::too_many_arguments)]
fn pagerow_dev_lane(
    gate: bool,
    body_only: bool,
    fmha: bool,
    has_idx: bool,
    idx_dev: bool,
    sel_batch: bool,
    batch_attn: bool,
    comp_new: bool,
    mask_possible: bool,
) -> Result<bool> {
    if !gate || body_only || !fmha || !has_idx || !mask_possible {
        return Ok(false);
    }
    if !idx_dev {
        return Err(
            "IG_PREFILL_PAGEROW_DEV: needs the device indexer selector (rt.idx_dev); the host selector has no device top-k index set to write the page row from"
                .into(),
        );
    }
    if sel_batch {
        return Err(
            "IG_PREFILL_PAGEROW_DEV: IG_PREFILL_IDX_SELECT_BATCH keeps its indices in idx_sel_ix, not rt.idx_ix; refusing to half-cover the masked rows"
                .into(),
        );
    }
    if batch_attn {
        return Err(
            "IG_PREFILL_PAGEROW_DEV: IG_PREFILL_ATTN_BATCH defers the page row to fmha_attend_batch, which this lane does not cover"
                .into(),
        );
    }
    if !comp_new {
        return Err(
            "IG_PREFILL_PAGEROW_DEV: the chunk-hoisted compressed rows are not armed for this layer (comp_new false), so the dense block table is grown inside the token loop and cannot be uploaded once; refusing to half-cover the masked rows"
                .into(),
        );
    }
    Ok(true)
}

/// One-shot latch for the S-1 4a first-row on-device A/B: true exactly once per
/// process. Only the gated device lane calls it, so the default path never
/// touches it (and the historical host lane stays byte-identical).
fn pagerow_dev_verify_take() -> bool {
    static TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    !TAKEN.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Scratch budget of one batched selection group: `rows` score rows
/// (`cap` f32 each), `rows` mask rows (`cap` u8 each), `rows` top-k index rows
/// and the split-work aux pair. The group row count shrinks as the context
/// grows, so the allocation stays bounded instead of scaling with ctx * t_max.
const IDX_SEL_GROUP_BYTES: usize = 8 << 20;

/// Split-work blocks-per-row tiers the batched lane may land on. The aux pair
/// is sized for this many blocks per row; a shape that dispatches higher is
/// refused loudly by `idx_sel_batch_precheck` rather than silently changing
/// the selection's dispatch.
const IDX_SEL_MAX_BP: i32 = 2;

/// Bytes of device scratch one batched selection row needs (scores + mask +
/// top-k indices + the split-work aux pair).
fn idx_sel_row_bytes(cap: u32, top_k: u32) -> usize {
    let cap = cap.max(1) as usize;
    let top_k = top_k.max(1) as usize;
    cap * 5 + top_k * 4 * (1 + 2 * IDX_SEL_MAX_BP as usize)
}

/// Rows per batched selection group for a sub-chunk of `t` rows (0 for t == 0).
/// Pure, so the launch-count contract is unit-testable without a device.
fn idx_sel_group_rows(t: u32, cap: u32, top_k: u32) -> u32 {
    if t == 0 {
        return 0;
    }
    let per_row = idx_sel_row_bytes(cap, top_k).max(1);
    let rows = (IDX_SEL_GROUP_BYTES / per_row).max(1) as u32;
    rows.min(t)
}

/// Number of batched selection groups a sub-chunk of `t` rows needs.
fn idx_sel_groups(t: u32, cap: u32, top_k: u32) -> u32 {
    let g = idx_sel_group_rows(t, cap, top_k);
    if g == 0 {
        0
    } else {
        t.div_ceil(g)
    }
}

/// Launches the batched lane emits for a sub-chunk of `t` rows: three per
/// group (score, top-k, mask scatter). Note the signature carries NO gate
/// input: the launch count is a pure function of the shape, which is the
/// constructive form of judgment G5 ("launch count independent of the gate
/// state").
fn idx_sel_launches(t: u32, cap: u32, top_k: u32) -> u64 {
    3 * idx_sel_groups(t, cap, top_k) as u64
}

/// Per-row causal compressed-row widths of a sub-chunk, with the exact integer
/// expression the emit schedule uses for `n_idx_comp` ([`Self::eval_dsv4_layer`]
/// `n_idx_comp_tok`): `base + ((pos + 1) / ratio - pos0 / ratio)` where
/// `base = n_idx_comp` at `pos0`.
fn idx_sel_widths(pos0: u32, t: u32, ratio: u32, base: u32) -> Vec<u32> {
    if ratio == 0 {
        return vec![0; t as usize];
    }
    (0..t)
        .map(|i| base + (pos0 + i + 1) / ratio - pos0 / ratio)
        .collect()
}

/// Historical (per-token) selection launch count for the same sub-chunk: three
/// launches per row whose own width crossed the gate, none otherwise. This is
/// the contrast term of the gate-invariance contract: the historical count is
/// a function of the gate state, [`idx_sel_launches`] is not. Test-only: the
/// engine never emits it, it exists so the contract can be exercised on CPU.
#[cfg(test)]
fn idx_sel_legacy_launches(pos0: u32, t: u32, ratio: u32, base: u32, top_k: u32) -> u64 {
    3 * idx_sel_widths(pos0, t, ratio, base)
        .into_iter()
        .filter(|&w| w > top_k)
        .count() as u64
}

/// Byte span of one row's mask slice for the batched consumption: the row's
/// visible compressed rows out of a `cap`-byte mask row. A width beyond the row
/// capacity is a loud refusal - never a silent truncation (judgment G3).
fn idx_sel_mask_span(n_comp: u32, cap: u32) -> Result<usize> {
    if n_comp > cap {
        return Err(format!(
            "IG_PREFILL_IDX_SELECT_BATCH: row consumes {n_comp} mask bytes but the row stride is \
             {cap}; refusing to truncate"
        )
        .into());
    }
    Ok(n_comp as usize)
}

/// Pure prerequisite check of the batched selection lane. Returns Ok(true) when
/// the lane must be used, Ok(false) when it is inert (gate off, no indexer
/// layer, or a `t == 1` step), and Err when the gate is on but the shape /
/// lane cannot carry the batched launch. Every Err is a loud refusal: the
/// caller propagates it, nothing falls back silently (judgment G3).
///
/// `top_k_eff` = `min(n_idx_topk, cap)`: a mask row is `cap` bytes wide, so a
/// capacity below the gate's top-k width means the gate can never open and the
/// effective selection width is the capacity itself.
///
/// `bp_single` = blocks-per-row a ONE-row top-k call with `num_columns =
/// ncols` dispatches to, `bp_open_min` = the same for the smallest gate-open
/// row's width, `bp_batch` = the row-batched dispatch for the widest group.
/// Equal values are the constructive proof that the batched launch runs the
/// same kernel instantiation as every per-row call it replaces (the vendored
/// dispatcher's bin/sub-block quantum is a common divisor of its insertion
/// crossover, so one shared tier also puts all involved widths on the same
/// side of the insertion/radix crossover - see indexerTopK.cu).
#[allow(clippy::too_many_arguments)]
fn idx_sel_batch_precheck(
    on: bool,
    has_idx: bool,
    t: u32,
    ratio: u32,
    fmha: bool,
    idx_dev: bool,
    body_only: bool,
    cap: u32,
    top_k_eff: u32,
    ncols: u32,
    bp_single: i32,
    bp_open_min: i32,
    bp_batch: i32,
) -> Result<bool> {
    if !on || !has_idx {
        return Ok(false);
    }
    if t < 2 {
        // A single-row step has no sub-chunk to batch; the historical
        // per-token selection is the only shape and stays untouched.
        return Ok(false);
    }
    if ratio == 0 {
        return Err(
            "IG_PREFILL_IDX_SELECT_BATCH: indexer lane ratio is 0 (no emit schedule to derive              the per-row causal width from)"
                .into(),
        );
    }
    if body_only {
        return Err(
            "IG_PREFILL_IDX_SELECT_BATCH: refusing inside a graph capture (the batched \
             selection is a host-decision lane and the recorded body would bake this step's \
             group plan)"
                .into(),
        );
    }
    if !fmha {
        return Err(
            "IG_PREFILL_IDX_SELECT_BATCH: needs the FMHA lane (the legacy per-token attention \
             consumes one mask buffer, not per-row mask slices)"
                .into(),
        );
    }
    if !idx_dev {
        return Err(
            "IG_PREFILL_IDX_SELECT_BATCH: needs the device selector lane (rt.idx_dev); the host \
             selector only advances with the per-token loop"
                .into(),
        );
    }
    if cap == 0 || top_k_eff == 0 || top_k_eff > cap || ncols == 0 || ncols > cap {
        return Err(format!(
            "IG_PREFILL_IDX_SELECT_BATCH: bad selection geometry cap={cap} ncols={ncols} \
             top_k_eff={top_k_eff}"
        )
        .into());
    }
    if bp_single <= 0 || bp_open_min <= 0 || bp_batch <= 0 {
        return Err(format!(
            "IG_PREFILL_IDX_SELECT_BATCH: top-k dispatch tier unavailable (single={bp_single} \
             open_min={bp_open_min} batched={bp_batch}); refusing instead of guessing"
        )
        .into());
    }
    if bp_single != bp_batch || bp_open_min != bp_single {
        return Err(format!(
            "IG_PREFILL_IDX_SELECT_BATCH: row-batched top-k would change the dispatch tier \
             (single={bp_single} open_min={bp_open_min} batched={bp_batch}, ncols={ncols}, \
             cap={cap}); the selection's tie-break could move, so this shape is refused"
        )
        .into());
    }
    if bp_batch > IDX_SEL_MAX_BP {
        return Err(format!(
            "IG_PREFILL_IDX_SELECT_BATCH: dispatch tier bp={bp_batch} exceeds the aux pair budget \
             (bp <= {IDX_SEL_MAX_BP})"
        )
        .into());
    }
    Ok(true)
}

/// S-4 M1: the three dispatch tiers the precheck compares, in (single-row,
/// smallest gate-open row, row-batched) order. The queries are shape-only host
/// calls into the vendored dispatcher; a build/device without the CUDA lane
/// returns zeros, which the precheck turns into a loud refusal.
fn idx_sel_dispatch_tiers(rows: u32, ncols: u32, open_min: u32) -> (i32, i32, i32) {
    if ig_kernels::cc_major() < 9 || ncols == 0 || rows == 0 {
        return (0, 0, 0);
    }
    let ncols = ncols as i32;
    let open_min = open_min.max(1) as i32;
    let rows = rows.max(1) as i32;
    (
        ig_kernels::idx_topk_radix_blocks_per_row(ncols),
        ig_kernels::idx_topk_radix_blocks_per_row(open_min),
        ig_kernels::idx_topk_radix_rows_blocks_per_row(rows, ncols),
    )
}

/// S4-lite-P2: context ceiling for the new eager batched-prefill lane, in the
/// same sense as `prefill_fmha_batch_ctx_max()` (the position of the last row
/// a launch covers). Default = the S12-2 batched-FMHA ceiling: the batched
/// launch changes the multi-CTA reduction schedule and the S12 external anchor
/// showed the default batch path disagreeing with the
/// official top-1 at in=7757 while the per-row path matched. Raising it is an
/// explicit experiment (IG_PREFILL_ATTN_BATCH_CTX), never a silent default.
fn prefill_attn_batch_ctx_max() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("IG_PREFILL_ATTN_BATCH_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(prefill_fmha_batch_ctx_max)
    })
}

/// N1-S12-2: batch the FMHA prefill attention over all rows of a run through
/// `fmha_attend_batch` (one launch + one staging drain per run instead of one
/// per row). Default OFF: while this is false the per-row `fmha_attend_row`
/// path is untouched.
fn prefill_fmha_batch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("IG_PREFILL_FMHA_BATCH") {
        // Default ON (2026-09-22, S12-2): short-context prefill uses the
        // batched FMHA path. IG_PREFILL_FMHA_BATCH=0 (or false/empty) reverts
        // to the per-row path. Long context is separately capped by
        // prefill_fmha_batch_ctx_max().
        Ok(v) => !(v == "0" || v.is_empty() || v.eq_ignore_ascii_case("false")),
        Err(_) => true,
    })
}

/// N1-S12-2: context ceiling for the batched prefill FMHA path. The batched
/// launch changes the multi-CTA reduction schedule; at long context the extra
/// divergence grows past the path's own run-to-run noise (measured at in=4096:
/// across ~2x within) and can flip the argmax. The clean
/// external anchor showed the default batch path
/// disagreeing with the official top-1 at in=7757 while the same ids on the
/// per-row path matched, so the ceiling was lowered from 8192 to 4096
/// (2026-09-23). Runs whose last row sits
/// past this position fall back to the per-row path.
fn prefill_fmha_batch_ctx_max() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("IG_PREFILL_FMHA_BATCH_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096)
    })
}

/// N1-S12c: pure host layout for a multi-row (varlen) prefill attention
/// batch, mirroring vLLM's `query_start_loc` shape. One run is `run_len[r]`
/// consecutive query rows of one sequence, the first at absolute position
/// `run_pos0[r]`; `run_block_row[r]` is the run's row index in the paged
/// block table. `cum_q_row` has `n_runs + 1` entries; `query_pos` /
/// `row_to_run` have one entry per query row. Pure host math: the S12-1
/// seam stamps this onto the per-row `Dsv4DecAttn` multi-row suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // consumed by S12-1
struct PrefillAttnLayout {
    cum_q_row: Vec<u32>,
    run_len: Vec<u32>,
    query_pos: Vec<u32>,
    row_to_run: Vec<u32>,
    run_block_row: Vec<u32>,
}

/// N1-S12c: build the multi-row layout for a synthetic batch. Rejects
/// mismatched run arrays and empty runs (a run always owns >= 1 query row).
#[allow(dead_code)] // consumed by S12-1
fn build_prefill_attn_layout(
    run_len: &[u32],
    run_pos0: &[u32],
    run_block_row: &[u32],
) -> std::result::Result<PrefillAttnLayout, String> {
    if run_len.len() != run_pos0.len() || run_len.len() != run_block_row.len() {
        return Err(format!(
            "prefill attn layout: run_len {} vs run_pos0 {} vs run_block_row {}",
            run_len.len(),
            run_pos0.len(),
            run_block_row.len()
        ));
    }
    let mut cum_q_row = Vec::with_capacity(run_len.len() + 1);
    cum_q_row.push(0u32);
    for (r, &len) in run_len.iter().enumerate() {
        if len == 0 {
            return Err(format!("prefill attn layout: run {r} has zero rows"));
        }
        let next = cum_q_row[r]
            .checked_add(len)
            .ok_or_else(|| format!("prefill attn layout: row count overflow at run {r}"))?;
        cum_q_row.push(next);
    }
    let total = cum_q_row[run_len.len()] as usize;
    let mut query_pos = Vec::with_capacity(total);
    let mut row_to_run = Vec::with_capacity(total);
    for (r, &len) in run_len.iter().enumerate() {
        for j in 0..len {
            query_pos.push(run_pos0[r] + j);
            row_to_run.push(r as u32);
        }
    }
    Ok(PrefillAttnLayout {
        cum_q_row,
        run_len: run_len.to_vec(),
        query_pos,
        row_to_run,
        run_block_row: run_block_row.to_vec(),
    })
}

/// N1-S12c: stamp the multi-row suffix of every per-row descriptor from the
/// pure layout. `run_block_row_ptr[r]` is run r's block-table row base; the
/// single-row fields already set by the decode path are left untouched.
#[allow(dead_code)] // consumed by S12-1
fn apply_prefill_attn_layout(
    desc: &mut [ig_kernels::Dsv4DecAttn],
    layout: &PrefillAttnLayout,
    run_block_row_ptr: &[*const std::ffi::c_void],
    window: u32,
    causal: bool,
) {
    debug_assert_eq!(layout.query_pos.len(), desc.len());
    for (gq, d) in desc.iter_mut().enumerate() {
        let r = layout.row_to_run[gq] as usize;
        d.query_pos = layout.query_pos[gq];
        d.row_to_run = r as u32;
        d.cum_q_row = layout.cum_q_row[r];
        d.row_len = layout.run_len[r];
        d.window = window;
        d.causal = causal as u32;
        d.block_row = run_block_row_ptr.get(r).copied().unwrap_or(std::ptr::null());
    }
}

const ROUTER_FLOOR: f32 = 6.103_515_6e-5;

/* ---- host float helpers (reference math) ------------------------------- */

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus_stable(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// f32 -> f16 bits, round-to-nearest-even (matches __float2half; the
/// requant module's converter truncates, which is fine for scales but
/// not for cache-value parity).
#[allow(dead_code)] // host reference, exercised by the unit tests
fn f32_to_f16_rte(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | (((man != 0) as u16) << 9);
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m24 = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let halfway = 1u32 << (shift - 1);
        let rem = m24 & ((1u32 << shift) - 1);
        let mut m = m24 >> shift;
        if rem > halfway || (rem == halfway && (m & 1) == 1) {
            m += 1;
        }
        return sign | m as u16;
    }
    let rem = man & 0x1fff;
    let mut m = man >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    let mut e = e as u32;
    if m == 0x400 {
        m = 0;
        e += 1;
        if e >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((e << 10) as u16) | m as u16
}


/// e4m3fn decode (mirrors e4m3_dec_common in the CUDA side).
#[allow(dead_code)] // host reference, exercised by the unit tests
fn e4m3_dec(b: u8) -> f32 {
    let e = (b >> 3) & 0xf;
    let m = (b & 7) as f32;
    let v = if e == 0 {
        m * 0.001953125 // 2^-9 subnormal step
    } else {
        f32::from_bits((((e as u32) + 120) << 23) | ((b as u32 & 7) << 20))
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// Round-half-to-even for non-negative x (avoids the round_ties_even
/// MSRV dependency; matches __float2int_rn on this domain).
#[allow(dead_code)] // host reference, exercised by the unit tests
fn round_half_even(x: f32) -> i32 {
    let f = x.floor();
    let diff = x - f;
    if diff > 0.5 {
        f as i32 + 1
    } else if diff < 0.5 {
        f as i32
    } else {
        let i = f as i32;
        if i % 2 == 0 {
            i
        } else {
            i + 1
        }
    }
}

/// e4m3fn encode, nearest-even (mirrors e4m3_enc in the CUDA side).
#[allow(dead_code)] // host reference, exercised by the unit tests
fn e4m3_enc(x: f32) -> u8 {
    let (s, x) = if x < 0.0 { (0x80u8, -x) } else { (0u8, x) };
    if x == 0.0 || x.is_nan() {
        return s;
    }
    if x >= 448.0 {
        return s | 0x7e;
    }
    if x < 0.0009765625 {
        let m = round_half_even(x * 512.0);
        return if m >= 8 { s | 0x08 } else { s | m as u8 };
    }
    let e = ((x.to_bits() >> 23) as i32) - 127;
    let mut q = round_half_even(x * (2.0f32).powi(3 - e));
    let mut e = e;
    if q == 16 {
        q = 8;
        e += 1;
    }
    if e < -6 {
        let m = round_half_even(x * 512.0);
        return if m >= 8 { s | 0x08 } else { s | m as u8 };
    }
    if e > 8 {
        return s | 0x7e;
    }
    s | ((((e + 7) << 3) | (q - 8)) as u8)
}

/// ds4's fp8 sim: e4m3 round-trip on the first head_dim-n_rot dims,
/// 64-wide blocks, power-of-2 scale, clamp +-448 (host lane).
#[allow(dead_code)] // host reference, exercised by the unit tests
fn fp8_sim_row(x: &mut [f32], n_rot: usize) {
    let n_nope = x.len() - n_rot;
    for blk in x[..n_nope].chunks_mut(64) {
        let mut amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        if amax < 1.0e-4 {
            amax = 1.0e-4;
        }
        let scale = (amax / 448.0).log2().ceil().exp2();
        for v in blk {
            let c = (*v / scale).clamp(-448.0, 448.0);
            *v = e4m3_dec(e4m3_enc(c)) * scale;
        }
    }
}

/// 128-wide Hadamard transform, orthonormal (scale 1/sqrt(128)).
fn hadamard128(x: &mut [f32; 128]) {
    let mut stride = 1;
    while stride < 128 {
        let mut base = 0;
        while base < 128 {
            for i in 0..stride {
                let a = x[base + i];
                let b = x[base + stride + i];
                x[base + i] = a + b;
                x[base + stride + i] = a - b;
            }
            base += 2 * stride;
        }
        stride <<= 1;
    }
    for v in x.iter_mut() {
        *v *= 0.088_388_35;
    }
}

const E2M1_VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// e2m1 round-trip: nearest value, ties toward the even table index.
fn e2m1_roundtrip(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs().min(6.0);
    let mut best = 0usize;
    let mut best_diff = (ax - E2M1_VALUES[0]).abs();
    for (i, &v) in E2M1_VALUES.iter().enumerate().skip(1) {
        let diff = (ax - v).abs();
        if diff < best_diff || (diff == best_diff && i % 2 == 0 && best % 2 == 1) {
            best = i;
            best_diff = diff;
        }
    }
    sign * E2M1_VALUES[best]
}

/// fp4 activation sim: 32-wide blocks, power-of-2 scale, clamp +-6.
fn fp4_sim_row(x: &mut [f32]) {
    debug_assert_eq!(x.len() % 32, 0);
    for blk in x.chunks_mut(32) {
        let mut amax = blk.iter().fold(0f32, |a, &v| a.max(v.abs()));
        if amax < 7.052_966e-38 {
            amax = 7.052_966e-38;
        }
        let scale = (amax / 6.0).log2().ceil().exp2();
        for v in blk {
            let c = (*v / scale).clamp(-6.0, 6.0);
            *v = e2m1_roundtrip(c) * scale;
        }
    }
}

/// Indexer QAT: hadamard128 + fp4 round-trip per 128-wide row (applies
/// to indexer Q and indexer compressor rows - selection parity needs it).
fn qat_row(x: &mut [f32]) {
    debug_assert_eq!(x.len(), 128);
    let mut buf = [0f32; 128];
    buf.copy_from_slice(x);
    hadamard128(&mut buf);
    fp4_sim_row(&mut buf);
    x.copy_from_slice(&buf);
}

/* ---- host rope (ds4's rope_tail_ext_inplace) --------------------------- */

fn rope_ramp(low: f32, high: f32, i0: u32) -> f32 {
    let y = ((i0 / 2) as f32 - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

fn rope_corr_dims(
    n_dims: u32,
    n_ctx_orig: u32,
    base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> (f32, f32) {
    let dim = |beta: f32| {
        n_dims as f32 * (n_ctx_orig as f32 / (beta * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * base.ln())
    };
    (
        dim(beta_fast).floor().max(0.0),
        dim(beta_slow).ceil().min(n_dims as f32 - 1.0),
    )
}

/// Rotate the last n_rot dims of each head (compressed-layer YaRN when
/// r.ext_factor != 0). Matches the device rope tail.
fn rope_tail_host(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    r: &ig_kernels::RopeCfg,
) {
    let n_nope = head_dim - n_rot;
    let theta_scale = r.freq_base.powf(-2.0 / n_rot as f32);
    let (c0, c1) = if r.ext_factor != 0.0 {
        rope_corr_dims(
            n_rot as u32,
            r.n_ctx_orig,
            r.freq_base,
            r.beta_fast,
            r.beta_slow,
        )
    } else {
        (0.0, 0.0)
    };
    for h in 0..n_head {
        let tail = &mut x[h * head_dim + n_nope..h * head_dim + head_dim];
        let mut theta_extrap = pos as f32;
        let mut i = 0;
        while i < n_rot {
            let theta_interp = r.freq_scale * theta_extrap;
            let mut theta = theta_interp;
            let mut mscale = r.attn_factor;
            if r.ext_factor != 0.0 {
                let ramp = rope_ramp(c0, c1, i as u32) * r.ext_factor;
                theta = theta_interp * (1.0 - ramp) + theta_extrap * ramp;
                mscale *= 1.0 + 0.1 * (1.0 / r.freq_scale).ln();
            }
            let c = theta.cos() * mscale;
            let s = theta.sin() * mscale;
            let x0 = tail[i];
            let x1 = tail[i + 1];
            tail[i] = x0 * c - x1 * s;
            tail[i + 1] = x0 * s + x1 * c;
            theta_extrap *= theta_scale;
            i += 2;
        }
    }
}

/// K2-5b F3 pull-back probe row formatting (CPR5B dump, comma-separated, 5 decimal places).
fn cpr5b_row(v: &[f32]) -> String {
    v.iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>().join(",")
}

/// CPR5B-G golden row formatting (%.9e full precision -- the input surface for recomputing the
/// fp64 upstream formula,
/// consumed by scripts/hw/cpr5b-golden.py; 5 decimal places are not enough to carry attribution
/// within the 1e-4~1e-3 noise band).
fn cpr5b_g_row(v: &[f32]) -> String {
    v.iter()
        .map(|x| format!("{x:.9e}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Per-layer rope config: dense (ratio 0) layers run plain base-10000
/// rope; compressed layers run YaRN on the long-context base with the
/// magnitude factor cancelled (V4 interpolates without mscale).
pub(super) fn rope_cfg(s: &Shape, ratio: u32) -> ig_kernels::RopeCfg {
    if ratio == 0 {
        ig_kernels::RopeCfg {
            n_ctx_orig: 0,
            freq_base: s.rope_freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 0.0,
            beta_slow: 0.0,
            kq_mult: 1.0,
        }
    } else {
        let f = s.rope_scale_factor;
        ig_kernels::RopeCfg {
            n_ctx_orig: s.rope_orig_ctx,
            freq_base: s.compress_rope_base,
            freq_scale: 1.0 / f,
            ext_factor: 1.0,
            attn_factor: 1.0 / (1.0 + 0.1 * f.ln()),
            beta_fast: 32.0,
            beta_slow: 1.0,
            kq_mult: 1.0,
        }
    }
}

/* ---- Sinkhorn hyper-connection gates (hc_split_sinkhorn_one) ----------- */

/// mix[6*n_hc] + scale[3] + base[6*n_hc] -> (pre[n_hc], post[n_hc],
/// comb_k[n_hc*n_hc]). comb_k is already in the kernel's [dst*n_hc+src]
/// layout: the reference's post step reads its row-softmax matrix
/// TRANSPOSED (comb[dst + src*n_hc]), so the transpose happens here.
#[allow(dead_code)] // host reference, exercised by the unit tests
fn sinkhorn_split(
    mix: &[f32],
    scale: &[f32],
    base: &[f32],
    n_hc: usize,
    iters: u32,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut pre = vec![0f32; n_hc];
    let mut post = vec![0f32; n_hc];
    for i in 0..n_hc {
        pre[i] = sigmoid(mix[i] * scale[0] + base[i]) + eps;
        post[i] = 2.0 * sigmoid(mix[n_hc + i] * scale[1] + base[n_hc + i]);
    }
    // c[src + dst*n_hc], row (dst) softmax + eps
    let mut c = vec![0f32; n_hc * n_hc];
    for dst in 0..n_hc {
        let mut row_max = f32::NEG_INFINITY;
        for src in 0..n_hc {
            let idx = src + dst * n_hc;
            let off = 2 * n_hc + idx;
            c[idx] = mix[off] * scale[2] + base[off];
            row_max = row_max.max(c[idx]);
        }
        let mut sum = 0f32;
        for src in 0..n_hc {
            let idx = src + dst * n_hc;
            c[idx] = (c[idx] - row_max).exp();
            sum += c[idx];
        }
        let inv = 1.0 / sum;
        for src in 0..n_hc {
            c[src + dst * n_hc] = c[src + dst * n_hc] * inv + eps;
        }
    }
    // first column pass, then (iters-1) row+column rounds - the exact
    // reference order (the initial row softmax counts as the first row pass)
    let col_pass = |c: &mut [f32]| {
        for src in 0..n_hc {
            let sum: f32 = (0..n_hc).map(|dst| c[src + dst * n_hc]).sum();
            let inv = 1.0 / (sum + eps);
            for dst in 0..n_hc {
                c[src + dst * n_hc] *= inv;
            }
        }
    };
    let row_pass = |c: &mut [f32]| {
        for dst in 0..n_hc {
            let sum: f32 = (0..n_hc).map(|src| c[src + dst * n_hc]).sum();
            let inv = 1.0 / (sum + eps);
            for src in 0..n_hc {
                c[src + dst * n_hc] *= inv;
            }
        }
    };
    col_pass(&mut c);
    for _ in 1..iters {
        row_pass(&mut c);
        col_pass(&mut c);
    }
    // kernel layout: coefficient for (out dst, in src) = c[dst + src*n_hc]
    // (the reference post step's transposed read)
    let mut comb_k = vec![0f32; n_hc * n_hc];
    for dst in 0..n_hc {
        for src in 0..n_hc {
            comb_k[dst * n_hc + src] = c[dst + src * n_hc];
        }
    }
    (pre, post, comb_k)
}

/* ---- router (sqrt-softplus, biased top-k / tid2eid hash) --------------- */

fn topk_desc(score: &[f32], k: usize) -> Vec<i32> {
    let mut idx = vec![-1i32; k];
    for (i, &s) in score.iter().enumerate() {
        for j in 0..k {
            if idx[j] < 0 || s > score[idx[j] as usize] {
                for m in (j + 1..k).rev() {
                    idx[m] = idx[m - 1];
                }
                idx[j] = i as i32;
                break;
            }
        }
    }
    idx
}

/// probs = sqrt(softplus(logits)); selection = biased top-k (or the
/// tid2eid row on hash layers); weights = unbiased probs of the winners,
/// sum-normalized (floored) and scaled.
fn route(
    logits: &[f32],
    bias: &[f32],
    tid2eid: Option<&Vec<i32>>,
    token: u32,
    k: usize,
    weight_scale: f32,
) -> Result<(Vec<i32>, Vec<f32>)> {
    let n = logits.len();
    let probs: Vec<f32> = logits.iter().map(|&l| softplus_stable(l).sqrt()).collect();
    let selected = match tid2eid {
        Some(table) => {
            let row = &table[token as usize * k..token as usize * k + k];
            for &e in row {
                if e < 0 || e as usize >= n {
                    return Err("hash-selected expert outside router range".into());
                }
            }
            row.to_vec()
        }
        None => {
            let sel_score: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
            topk_desc(&sel_score, k)
        }
    };
    let mut weights: Vec<f32> = selected.iter().map(|&e| probs[e as usize]).collect();
    let sum: f32 = weights.iter().sum::<f32>().max(ROUTER_FLOOR);
    for w in &mut weights {
        *w = *w / sum * weight_scale;
    }
    Ok((selected, weights))
}

/* ---- streaming compressor (compressor_decode_one) ---------------------- */

/// One compressor lane's rolling state.
#[allow(dead_code)] // host reference, exercised by the unit tests
pub(super) struct CompLane {
    st_kv: Vec<f32>,
    st_sc: Vec<f32>,
    width: usize,
    head_dim: usize,
    ratio: usize,
}


/// Per-layer host state.
/// Device-resident compressor lane state (the host CompLane stays as
/// the unit-test reference).
struct DevLane {
    st_kv: DeviceBuf, // [rows][width]
    st_sc: DeviceBuf,
    ratio: u32,
}

impl DevLane {
    fn new(ratio: u32, head_dim: u32) -> Result<DevLane> {
        let coff = if ratio == 4 { 2u32 } else { 1 };
        let width = coff * head_dim;
        let rows = coff * ratio;
        let mut l = DevLane {
            st_kv: DeviceBuf::alloc((rows * width) as usize * 4)?,
            st_sc: DeviceBuf::alloc((rows * width) as usize * 4)?,
            ratio,
        };
        l.reset()?;
        Ok(l)
    }

    fn reset(&mut self) -> Result {
        let n = self.st_kv.bytes();
        ig_kernels::zero(&mut self.st_kv, n)?;
        ig_kernels::fill_row_tail(&mut self.st_sc, 1, (n / 4) as u32, 0, NEG_INF)?;
        Ok(())
    }
}

pub(super) struct LayerRt {
    comp: Option<DevLane>,
    pub n_comp: u32,
    idx: Option<DevLane>,
    /// device indexer compressed cache [cap][n_idx_dim] (read back to
    /// the host only when top-k selection fires, past 512 comp rows)
    idx_cache: DeviceBuf,
    /// host mirror of idx_cache (N1-S11b lazy sync): selection reads it
    /// instead of re-reading the whole device cache per token
    idx_cache_host: Vec<f32>,
    pub n_idx_comp: u32,
}

impl LayerRt {
    /// N1-S11b: lazy sync of the indexer host mirror -- fills the missing rows [have, n_idx_comp).
    ///
    /// The mirror is consumed only inside the top-k gate (`n_idx_comp > n_idx_topk`, same gate as
    /// `indexer_allowed`)
    /// (the docs of `idx_cache` already say "read back only when top-k
    /// selection fires"); with the gate closed, the synchronous per-emit D2H is pure waste --
    /// S11a-3 measured
    /// that readback (rd segment) at 42-46% of wall clock, while in short-context scenarios the
    /// gate never opens and the data is never consumed.
    /// Missing rows are stored contiguously in the device cache in emit order, so one batched read
    /// fills them, with content
    /// bit-identical to per-emit extend.
    fn sync_idx_host(&mut self, nd: usize) -> Result {
        let have = self.idx_cache_host.len();
        let need = self.n_idx_comp as usize * nd;
        if need > have {
            let tail = self.idx_cache.read_f32_at(have, need - have)?;
            self.idx_cache_host.extend_from_slice(&tail);
        }
        Ok(())
    }
}

/// Rolling window of captured hidden states for the DSpark draft.
///
/// The reference (`inference/config.json`) captures
/// `dspark_target_layer_ids = [40, 41, 42]`, the OUTPUTS of the last three
/// layers. The file writes those as `target_layers = [41, 42, 43]`, the
/// same points in the "residual entering layer il" convention ds and
/// HF `hidden_states` both use. So the first two are read entering layers
/// 41 and 42, and the third is the final residual after layer 42, which no
/// layer entry can supply: it is the model's own hc reduction, the vector
/// the output head mixes before `output_norm`.
///
/// Layout matches what the draft's `fc` expects: one row per position
/// holding the three hidden states concatenated, so `fc` [3*n_embd ->
/// n_embd] consumes a row directly.
pub(super) struct Dsv4Dflash {
    /// [RING_CAP][n_capture * n_embd], indexed by absolute position % cap
    pub ring: DeviceBuf,
    /// capture points in "entering layer il" terms, ascending
    pub layer_ids: Vec<usize>,
    /// slot of the post-final-layer capture (layer_ids entry == n_layer),
    /// None when the draft does not ask for it
    pub tail_slot: Option<usize>,
    /// [T_MAX][6*n_hc] of 1/n_hc, so hc_mix_dev computes the plain stream
    /// mean the reference takes (`h.mean(dim=2)`), not a gated reduction
    pub mean_coef: DeviceBuf,
}

/// O2 f2c-6: Model-level dsv4 CUDA Graph cache. `ig_kernels::Graph` itself already has
/// `unsafe impl Send` (single-device exec; launch-side thread affinity is guaranteed by the
/// engine's single forward-thread model),
/// so the HashMap is auto-Send too -- Model stays auto-Send without extra wrapping.
/// The cache is only accessed via a short RefCell borrow at dispatch points on the forward thread.
/// key = (t, il, kvq, kvq_rot): t/il = shape; kvq/kvq_rot are uniform within a batch
/// (checked by S11c) but may differ across forwards; they are scalar kernel params baked into the
/// graph and must be part of the key.
#[derive(Default)]
pub struct Dsv4Graphs(
    pub std::collections::HashMap<(u32, u32, u32, bool), ig_kernels::Graph>,
);

/// O2 P0-1: graph firing counters (prerequisite for o2g lane gate 4). `capture` = number of span
/// graphs
/// successfully captured and stored; `launch` = number of `Graph::launch` calls (cache-hit
/// replays + post-capture catch-up runs).
/// `launch > capture > 0` means "graphs really built and really used"; a counter stuck at 0 = the
/// false-positive guard (same lesson as k25d
/// "never fired"). The summary is printed to stderr when `Dsv4Graphs` is dropped.
pub static O2_GRAPH_CAPTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static O2_GRAPH_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static O2_GRAPH_SUMMARY_PRINTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

impl Drop for Dsv4Graphs {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if O2_GRAPH_SUMMARY_PRINTED.swap(true, Ordering::SeqCst) {
            return;
        }
        eprintln!(
            "ds: o2 graph counters captures={} launches={}",
            O2_GRAPH_CAPTURES.load(Ordering::Relaxed),
            O2_GRAPH_LAUNCHES.load(Ordering::Relaxed)
        );
    }
}
/// A2.10 5-1: per-layer EP environment snapshotted immediately before the
/// whole-step capture. `std::env::var` must not run inside the recorded
/// closure: capture records host decisions once while replay re-runs only the
/// device side, so an env read in-region would freeze a capture-time choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpGraphEnv {
    /// `IG_EP_STATIC_DEV` (static per-slot expert table armed).
    pub static_dev: bool,
    /// `IG_EP_DEVICE_ROUTE` (device router, no per-layer logits D2H).
    pub device_route: bool,
}

/// A2.10 5-1: EP8 decode whole-step CUDA graph cache. Deliberately separate
/// from the O2 per-layer span cache [`Dsv4Graphs`]: the two graph domains must
/// not evict or epoch-reset each other. Key = (n_tok, rows, n_layer): 5-1
/// captures only the decode bucket (1, 0|1, n_layer); the remaining shape
/// dimensions (kvq/world/fixed-recv rows) are a 5-3 item.
#[derive(Default)]
/// Key = (n_tok, rows, n_layer, mask_live, owner): the mask_live component is
/// the A2.10 5-5 mask MODE (0 = unmasked capture without compaction nodes,
/// 1 = masked capture with them); the width itself is a device scalar read at
/// replay time, so the monotonic growth of the context does not recapture.
/// Stage-1.4 S1-T1 adds the owner (rank) id: a graph baked with one owner's
/// pool addresses must never replay for another owner (S0.3.2 item 2). On the
/// default single-owner path the id is constant 0, so the key set is unchanged.
pub struct EpGraphs(
    pub std::collections::HashMap<(u32, u32, u32, u64, u32), ig_kernels::Graph>,
);

/// A2.10 5-1 counters, mirroring the O2 pattern (k25d "never fired" lesson):
/// `captures > 0 && launches > captures` is the 5-2 anti-false-positive gate;
/// `illegal` counts capture-time graph-hostile calls (config-gate refusals +
/// capture/launch failures) and must stay 0 for a real, replaying graph.
pub static EP_GRAPH_CAPTURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static EP_GRAPH_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static EP_GRAPH_ILLEGAL_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static EP_GRAPH_SUMMARY_PRINTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Stage-2 W1c-0 (instrumentation only, no behavior change): process-level
/// per-category `ep_capture_guard` hit histogram. The capture site takes (and
/// clears) the thread-local histogram of one capture, so the hit evidence used
/// to exist only inside a refusal message; folding the values into this total
/// keeps it readable after the capture returned. The W1c hard gate is "every
/// category stays 0"; the line is printed by the
/// drop summary below and mirrored into the per-rank profile file by ig-ep-cli.
static EP_GRAPH_GUARD_HIST: [std::sync::atomic::AtomicU64; ig_kernels::ep_capture_guard::N_CATS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; ig_kernels::ep_capture_guard::N_CATS];

fn ep_graph_guard_note(hits: &[u64; ig_kernels::ep_capture_guard::N_CATS]) {
    use std::sync::atomic::Ordering;
    for (i, n) in hits.iter().enumerate() {
        if *n > 0 {
            EP_GRAPH_GUARD_HIST[i].fetch_add(*n, Ordering::Relaxed);
        }
    }
}

/// Per-category capture-guard histogram of this process (W1c-0 gate input).
/// Index order = `ig_kernels::ep_capture_guard::NAMES`
/// (sync, d2h, h2d, poll, file-io, env, alloc).
pub fn ep_graph_guard_histogram() -> [u64; ig_kernels::ep_capture_guard::N_CATS] {
    use std::sync::atomic::Ordering;
    let mut out = [0u64; ig_kernels::ep_capture_guard::N_CATS];
    for (i, c) in EP_GRAPH_GUARD_HIST.iter().enumerate() {
        out[i] = c.load(Ordering::Relaxed);
    }
    out
}

/// Captures / launches / illegal-call counters of this process. The drop
/// summary prints the same three numbers; ig-ep-cli mirrors them into the
/// per-rank profile file so a lease can gate per rank, not only per line.
pub fn ep_graph_counters() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering;
    (
        EP_GRAPH_CAPTURES.load(Ordering::Relaxed),
        EP_GRAPH_LAUNCHES.load(Ordering::Relaxed),
        EP_GRAPH_ILLEGAL_CALLS.load(Ordering::Relaxed),
    )
}

/// Shape-set names of the batch-graph contract (Stage-2 W1c-0). See
/// `parse_ep_graph_shapes`.
pub const EP_GRAPH_SHAPES_F1: &str = "F1";
pub const EP_GRAPH_SHAPES_F2: &str = "F2";

/// Stage-2 W1c-0: the declared graph shape set (`IG_EP_GRAPH_SHAPES`) this
/// process reports. `F1` = one shape per process (the armed live width),
/// `F2` = the three exact widths {2,4,8}. The capture side lands in W1c-2;
/// what exists here is the declaration, its fail-loud validation at the batch
/// admission table and the provenance echo, so a lease can never read an arm
/// whose declared shape set does not cover it. Unset keeps the historical
/// behavior and reports F1.
pub fn ep_graph_shapes_decl() -> &'static str {
    static V: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        std::env::var("IG_EP_GRAPH_SHAPES").unwrap_or_else(|_| EP_GRAPH_SHAPES_F1.to_string())
    })
    .as_str()
}

/// Pure validator behind the batch admission table (unit-testable without
/// touching the process environment). Returns the normalized shape set or the
/// fail-loud reason; never clamps and never pads.
pub fn parse_ep_graph_shapes(
    raw: Option<&str>,
    live: usize,
) -> std::result::Result<&'static str, String> {
    match raw.map(str::trim) {
        None | Some("") => Ok(EP_GRAPH_SHAPES_F1),
        Some(v) if v.eq_ignore_ascii_case(EP_GRAPH_SHAPES_F1) => Ok(EP_GRAPH_SHAPES_F1),
        Some(v) if v.eq_ignore_ascii_case(EP_GRAPH_SHAPES_F2) => {
            if matches!(live, 2 | 4 | 8) {
                Ok(EP_GRAPH_SHAPES_F2)
            } else {
                Err(format!(
                    "IG_EP_GRAPH_SHAPES=F2 covers exactly the widths {{2,4,8}} but the live sequence count is {live}: the declared shape set cannot cover this arm; refusing instead of re-capturing, padding or falling back silently"
                ))
            }
        }
        Some(v) => Err(format!(
            "IG_EP_GRAPH_SHAPES={v:?} is not a supported shape set (F1 = one shape per process, F2 = the exact widths {{2,4,8}}); refusing instead of clamping"
        )),
    }
}

/// A2.10 5-4 fail-loud accounting: the distinct capture-refusal reasons seen in
/// this process, with counts (insertion order, bounded to 8 entries). The
/// whole-step graph falls back to eager permanently on the first refusal, which
/// used to be visible only as `captures=0 illegal=1` -- the *reason* (which
/// hoist boundary was crossed, with the runtime values that crossed it) is what
/// turns "the graph silently vanished on this shape" into a diagnosable, gated
/// event. Printed in the drop summary so a payload gate can grep it.
static EP_GRAPH_REFUSALS: std::sync::Mutex<Vec<(String, u32)>> =
    std::sync::Mutex::new(Vec::new());

fn ep_graph_refusal_note(what: &str) {
    let mut g = EP_GRAPH_REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = g.iter_mut().find(|(w, _)| w == what) {
        e.1 = e.1.saturating_add(1);
    } else if g.len() < 8 {
        g.push((what.to_string(), 1));
    }
}

fn ep_graph_refusal_summary() -> String {
    let g = EP_GRAPH_REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    g.iter()
        .map(|(w, n)| format!("{w} x{n}"))
        .collect::<Vec<_>>()
        .join(" | ")
}

/// A2.10 5-4 (fail-loud gate, default off): `IG_EP_GRAPH_STRICT=1` turns a
/// whole-step capture refusal into a hard error instead of the silent permanent
/// eager fallback. The default stays exactly as before (loud stderr line +
/// eager) so every existing default-path measurement is untouched; a capture
/// coverage payload sets it so an eager run can no longer be read as a graph
/// run. This is the third instance of the same class (A2.10 counters, W-ING
/// fused lane, now the long grid): a capture that quietly disappears.
fn ep_graph_strict() -> bool {
    // Value-aware: `IG_EP_GRAPH_STRICT=0` must be able to turn the gate off per
    // arm (the payload runs an eager reference arm beside the captured one), so
    // an explicit 0 wins over a globally exported 1.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("IG_EP_GRAPH_STRICT")
            .map(|v| v != "0")
            .unwrap_or(false)
    })
}

/// A2.10 5-4 / Stage-1.4 defaults: the long-grid mask
/// compaction is ON unless it is explicitly turned off. `IG_EP_GRAPH_MASK_COMPACT`
/// lifts the long-grid hoist boundary. With it the page-row prewrite no longer
/// refuses a layer whose indexer top-k mask is live; it writes the same full
/// dense prefix the unmasked path writes and records the mask width, and the
/// recorded body folds the prefix down to the selected rows on the device
/// (`ig_paged_row_mask_compact`), in the eager branch order, before the FMHA
/// launch. An explicit `IG_EP_GRAPH_MASK_COMPACT=0` keeps the pre-write
/// boundary and the eager fallback exactly as before, so the pre-flip path
/// stays bit-identical (this is the escape hatch the default flip must keep).
/// It is flipped as a PAIR with `IG_EP_MASK_COMPACT_MT`: the lane alone only
/// changes which compaction kernel the recorded body launches (the serial one),
/// and an MT-thread count without this lane is inert.
fn parse_graph_mask_compact(v: Option<&str>) -> bool {
    match v {
        None => true,
        Some(s) => s.is_empty() || s != "0",
    }
}

fn ep_graph_mask_compact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_graph_mask_compact(std::env::var("IG_EP_GRAPH_MASK_COMPACT").ok().as_deref())
    })
}

/// S4-lite-C2 / Stage-1.4 defaults: `IG_EP_MASK_COMPACT_MT`
/// selects the block-parallel masked page-row compaction and defaults ON at
/// MASK_COMPACT_MT_DEFAULT threads when unset or empty. An explicit `0` keeps
/// the historical single-thread launch (the pre-flip path, bit-identical);
/// `1` (or any non-numeric value) selects the default thread count; a numeric
/// value `>= 32` is used as the thread count (the launcher clamps it to
/// [32, 1024]); a numeric value below 32 falls back to the default. The value is
/// read once: the launch shape is baked into the captured graph, so it must come
/// from the process environment and not from a per-step decision.
/// S4-lite-C2 negative-test hook: `IG_MASK_COMPACT_TEST_OOB=1` forces the
/// width check below one row past the mask capacity so the fail-loud branch is
/// reachable on the real lane (default off, read once).
fn mask_compact_test_oob() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("IG_MASK_COMPACT_TEST_OOB").is_some())
}

pub(crate) const MASK_COMPACT_MT_DEFAULT: u32 = 256;

fn ep_mask_compact_threads() -> u32 {
    static THREADS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        let n = parse_mask_compact_threads(std::env::var("IG_EP_MASK_COMPACT_MT").ok().as_deref());
        if n == 0 && ep_graph_mask_compact() {
            // Known-bad pairing, called out once: the escape hatch that turns
            // the threads off leaves the graph lane on, which selects the
            // measured-slower serial in-graph compaction. The paired escape is
            // IG_EP_GRAPH_MASK_COMPACT=0.
            eprintln!(
                "ds: IG_EP_MASK_COMPACT_MT=0 with the graph mask-compact lane on: serial in-graph compaction (the paired default is {MASK_COMPACT_MT_DEFAULT} threads); set IG_EP_GRAPH_MASK_COMPACT=0 for the pre-flip path"
            );
        }
        n
    })
}

/// S4-lite-C2 / Stage-1.4 defaults: pure parser behind
/// [ep_mask_compact_threads]. Unset and empty select MASK_COMPACT_MT_DEFAULT
/// threads (the paired default with the graph mask-compact lane); an explicit
/// "0" keeps the historical serial launch; "1" and any non-numeric value mean
/// the default thread count; a numeric value below 32 falls back to the default
/// (the launcher clamps the upper end to 1024 and rounds up to a multiple of
/// 32).
fn parse_mask_compact_threads(v: Option<&str>) -> u32 {
    match v {
        None => MASK_COMPACT_MT_DEFAULT,
        Some(s) if s.is_empty() => MASK_COMPACT_MT_DEFAULT,
        Some(s) if s == "0" => 0,
        Some(s) => s
            .parse::<u32>()
            .map_or(MASK_COMPACT_MT_DEFAULT, |n| if n >= 32 { n } else { MASK_COMPACT_MT_DEFAULT }),
    }
}


/// Stage-1.4 token-779 diagnostics.
///
/// Appends one `argmax=<best> logits_hash=<fnv1a> n=<len> lane=<lane>` line per
/// single-token decode step to `$IG_EP_GRAPH_LOGITS_DUMP`. Measurement only: no
/// numeric change, no default change, one env read per step and (when armed) one
/// file append. The hash is FNV-1a over the row's f32 bits in order and the argmax
/// is the same first-max scan `ig_engine::argmax` uses, so the calibers of the
/// graph-replay lane (row read outside the captured region) and the eager lane
/// (the row the eager readback already produced, no extra D2H) are identical by
/// construction; scripts/dsv4/stage1.4-token779-analyze.py reads either lane.
fn logits_row_dump(row: &[f32], rows: usize, vocab: u32, lane: &str) {
    let Some(path) = std::env::var_os("IG_EP_GRAPH_LOGITS_DUMP") else {
        return;
    };
    if rows == 0 {
        return;
    }
    let want = rows.saturating_mul(vocab as usize);
    let row = if row.len() >= want { &row[..want] } else { row };
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in row {
        h = h
            .wrapping_mul(0x0000_0100_0000_01b3)
            .wrapping_add(v.to_bits() as u64);
    }
    let mut best = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "argmax={best} logits_hash={h:016x} n={} lane={lane}", row.len());
    }
}

/// A2.10 5-3: default policy for the whole-step EP decode CUDA graph. The graph
/// is default ON only for the verified decode configuration -- DeepEP cabi +
/// device-resident MoE hook + split dispatch + static expert table + device
/// router + fixed receive -- where captures>0 && launches>captures and the
/// 2/4/8-card replay-bitwise gate were measured. Every other configuration
/// stays eager. An explicit IG_EP_CUDA_GRAPH=0 forces eager (the historical
/// default) and =1 forces the graph on; the capture gate still enforces the
/// static-device/device-route and shape requirements and falls back loud+eager
/// on any capture failure.

/// Stage-1.4 S4-lite-K1: IG_MOE_GEOM_MT selects the geometry/ILP variant of the
/// Q8 static expert kernels. Stage-1.4 defaults (after the prerequisite-1
/// interleaved A/B and the graph-time gate): the factory
/// default is mode 2, so unset (or empty) selects the aligned-window dot with 8
/// rows per CTA; IG_MOE_GEOM_MT=0 restores the reference kernels bit for bit.
/// 1 = unroll 2 with the reference byte loads, 8 rows per CTA; 2 = as 1 but the
/// unaligned 17-byte mxfp4 block reads go through 4-byte aligned windows; 3 =
/// unroll 4 with windows, 8 rows per CTA; 4 = unroll 2 with windows and the
/// reference 4-row CTA (isolates the ILP term from the geometry term). An
/// unparseable or out-of-range value is NOT accepted silently: with the default
/// now on, a typo must not quietly select the reference kernels, so such a value
/// maps to the kernel-side refusal (IG_MOE_GEOM_MT_REFUSED, nonzero exit, no
/// token) exactly like the OOB hook below.
/// IG_MOE_GEOM_MT_TEST_OOB=1 forces an invalid mode so the kernel-side
/// fail-loud refusal can be exercised deterministically; it must never silently
/// fall back.
pub(crate) const MOE_GEOM_MT_DEFAULT: u32 = 2;

/// Stage-1.4 P1 / Stage-1.4 defaults2: IG_PROJ_GEOM_MT selects the aligned-window
/// weight read for the projection GEMV family (warp8 dense GEMV and the banked
/// grouped o_proj). Stage-1.4 defaults2 flips the
/// factory default to mode 2, the best tier measured through every gate:
/// short graph_ms/token 34.105 vs 34.301 for mode 1, short
/// TPOT 36.406 vs 36.562 and long TPOT 50.215 vs 50.723; mode 3 (banked only)
/// was never an arm and covers a strict subset of mode 2, so it cannot be the
/// default. An explicit IG_PROJ_GEOM_MT=0 keeps the reference byte-load kernels
/// bit-identical to the historical path. The kernel side reads the variable
/// itself and this constant exists so the decode-graph key freezes the
/// *effective* value (unset now freezes "2", so a pre-flip "0" key can never
/// stand for the window kernels). See
/// models/dsv4/b200x8/ig-kernels/cuda/ig_kernels.cu.
pub(crate) const PROJ_GEOM_MT_DEFAULT: u32 = 2;

/// Stage-1.4 P2 factory default of the projection launch trim: OFF. The graph key
/// freezes this effective value, so a pre-flip capture can never be replayed
/// against the trimmed kernel sequence (see `proj_launch_trim_on`).
pub(crate) const PROJ_LAUNCH_TRIM_DEFAULT: &str = "0";

pub(crate) fn moe_geom_mt() -> u32 {
    static MODE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if ig_kernels::ep_capture_guard::env("IG_MOE_GEOM_MT_TEST_OOB")
            .is_some_and(|v| v != "0" && !v.is_empty())
        {
            eprintln!("ds: IG_MOE_GEOM_MT_TEST_OOB on: forcing an out-of-range geometry mode");
            return 99;
        }
        let raw = ig_kernels::ep_capture_guard::env("IG_MOE_GEOM_MT");
        let text = raw.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let Some(text) = text else {
            // Stage-1.4 factory default: mode 2 (see MOE_GEOM_MT_DEFAULT).
            return MOE_GEOM_MT_DEFAULT;
        };
        match text.parse::<u32>() {
            Ok(v) if v <= 4 => v,
            _ => {
                eprintln!(
                    "ds: IG_MOE_GEOM_MT={raw:?} refused (expected 0..4); forcing the fail-loud out-of-range mode"
                );
                99
            }
        }
    })
}

/// CTA row block per IG_MOE_GEOM_MT mode. Mode 4 keeps the reference 4-row
/// CTA so the ILP change can be attributed separately from the geometry one.
pub(crate) fn moe_geom_rows(geom: u32) -> u32 {
    match geom {
        4 => 4,
        _ => 8,
    }
}

/// A2.10 5-3: default policy for the whole-step EP decode CUDA graph. The graph
/// is default ON only for the verified decode configuration -- DeepEP cabi +
/// device-resident MoE hook + split dispatch + static expert table + device
/// router + fixed receive -- where captures>0 && launches>captures and the
/// 2/4/8-card replay-bitwise gate were measured. Every other configuration
/// stays eager. An explicit IG_EP_CUDA_GRAPH=0 forces eager (the historical
/// default) and =1 forces the graph on; the capture gate still enforces the
/// static-device/device-route and shape requirements and falls back loud+eager
/// on any capture failure.
///
/// Trtllm interaction: the FP4 expert path's plan is built and read ON THE
/// DEVICE every step (dg_trtllm_fp4_dev_plan + plan_read). The 719 that made
/// this guard absolute was later proven a self-check false negative on a legal
/// all-padding receive, so the
/// DECODE-phase plan is capture-legal behind the default-off opt-in
/// IG_EP_GRAPH_TRTLLM_OK. The PREFILL plan remains the uncapturable part, but an
/// armed prefill BLOCK only runs eager, so the opt-in still legalises the decode
/// capture next to IG_EXPERT_TRTLLM_PREFILL=1; the pair is refused by name
/// (EXPERT_TRTLLM_GRAPH_PREFILL_REFUSED) only when the prefill graph lane
/// IG_PREFILL_CUDA_GRAPH is armed as well. With the opt-in unset this function
/// keeps the pre-opt-in lane byte for byte: armed => forced eager, explicit
/// graph=1 => EXPERT_TRTLLM_GRAPH_REFUSED.
pub(crate) fn ep_graph_default_on() -> bool {
    let trtllm_decode = std::env::var(super::moe_trtllm::TRTLLM_SWITCH)
        .ok()
        .as_deref()
        == Some("1");
    let trtllm_prefill = std::env::var(super::moe_trtllm::PREFILL_SWITCH)
        .ok()
        .as_deref()
        == Some("1");
    // Exact "1": the prefill graph lane's own strict parser owns the bad-value
    // refusal; this guard only needs to know whether that lane is armed, because
    // only then would the uncapturable prefill plan have to be captured.
    let prefill_graph = std::env::var("IG_PREFILL_CUDA_GRAPH").ok().as_deref() == Some("1");
    let opt_in = match super::moe_trtllm::ep_graph_ok() {
        Ok(v) => v,
        Err(why) => panic!("{why}"),
    };
    let default_on_lane = [
        "IG_EP_DEEPE_CABI",
        "IG_EP_DEVICE_RESIDENT",
        "IG_EP_DISPATCH_SPLIT",
        "IG_EP_STATIC_DEV",
        "IG_EP_DEVICE_ROUTE",
        "IG_EP_FIXED_RECV",
    ]
    .iter()
    .all(|k| std::env::var(k).ok().as_deref() == Some("1"));
    match super::moe_trtllm::ep_graph_policy(
        std::env::var("IG_EP_CUDA_GRAPH").ok().as_deref(),
        trtllm_decode,
        trtllm_prefill,
        prefill_graph,
        opt_in,
        default_on_lane,
    ) {
        EpGraphPolicy::Eager => false,
        EpGraphPolicy::EagerForcedTrtllm => {
            eprintln!("{}", super::moe_trtllm::EP_GRAPH_FORCED_EAGER);
            false
        }
        EpGraphPolicy::EagerPrefillRefused => {
            eprintln!("{}", super::moe_trtllm::EP_GRAPH_PREFILL_EAGER);
            false
        }
        EpGraphPolicy::Graph => true,
        EpGraphPolicy::GraphTrtllm => {
            // One provenance line per process: a lease log must show that the
            // opt-in actually armed the decode graph (and its residual risk).
            static NOTICE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            NOTICE.get_or_init(|| eprintln!("{}", super::moe_trtllm::EP_GRAPH_TRTLLM_OK_LINE));
            true
        }
        EpGraphPolicy::GraphTrtllmPrefill => {
            // Same line, different scope: the prefill block is armed and stays
            // eager, so a lease log can tell exactly which scope was captured.
            static NOTICE: std::sync::OnceLock<()> = std::sync::OnceLock::new();
            NOTICE.get_or_init(|| {
                eprintln!("{}", super::moe_trtllm::EP_GRAPH_TRTLLM_OK_PREFILL_LINE)
            });
            true
        }
        EpGraphPolicy::RefuseTrtllm => {
            panic!("{}", super::moe_trtllm::EP_GRAPH_TRTLLM_REFUSAL)
        }
        EpGraphPolicy::RefusePrefill => {
            panic!("{}", super::moe_trtllm::EP_GRAPH_PREFILL_REFUSAL)
        }
    }
}

/// A10 (Stage-2 S-4): strict parser of the prefill graph gate. Pure, so it is
/// unit-testable without touching the process environment; any value other
/// than the documented 0/1 is an error, so a typo can never be read as an
/// armed lane (the "silent eager" lesson).
pub(crate) fn parse_prefill_graph_env(raw: Option<&str>) -> std::result::Result<bool, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(format!("expected 0 or 1, got {v:?}")),
    }
}

/// A10 (Stage-2 S-4): default policy of the prefill sub-chunk CUDA graph lane
/// (IG_PREFILL_CUDA_GRAPH). Default OFF: unset (or empty / 0) keeps the
/// historical eager prefill bit for bit. An explicit 1 arms the lane; the
/// capture gate still enforces the lane requirements and falls back loud+eager
/// (permanently) on any refusal, mirroring A2.10.
pub(crate) fn prefill_graph_default_on() -> bool {
    match parse_prefill_graph_env(std::env::var("IG_PREFILL_CUDA_GRAPH").ok().as_deref()) {
        Ok(true) => {
            // Provenance line: an armed lane must be visible in the rank log,
            // so "captures=0" can never be read as "the gate was off".
            eprintln!("ds: prefill cuda graph gate on (IG_PREFILL_CUDA_GRAPH=1)");
            true
        }
        Ok(v) => v,
        Err(why) => {
            eprintln!("ds: IG_PREFILL_CUDA_GRAPH refused ({why}); the prefill graph lane stays off");
            false
        }
    }
}

/// A10 v0.20 diagnostic (default off, read-only): print the shared dense block
/// table's length and first logical block at the prewrite and inside the layer
/// loop, to decide whether the table advances during the loop (the prime
/// suspect behind the graph lane's numeric divergence). Adds only reads and
/// stderr prints; no control flow, no device call.
fn table_diag_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("IG_PREFILL_TABLE_DIAG").is_ok_and(|v| v == "1"))
}

/// A10 v0.33 diagnostic (default off): dump the whole hc_snap buffer as raw
/// f32 into the payload output dir, so rows can be compared offline instead
/// of via per-row device reads (those panicked).
fn snap_dump_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("IG_PREFILL_SNAP_DUMP").is_ok_and(|v| v == "1"))
}

/// A10 v0.29 diagnostic (default off): record each layer's hc stream rows 0..1
/// into a per-layer scratch so the graph and eager lanes can bisect the first
/// diverging layer after the run (a d2d copy; no numeric effect).
fn hc_snap_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("IG_PREFILL_HC_SNAP").is_ok_and(|v| v == "1"))
}

/// A10 v0.22 diagnostic: digest of one row of a device f32 buffer. Read-only;
/// called OUTSIDE the recorded region (the guard is disarmed there), so it can
/// localise the graph lane's numeric divergence to a half (attention vs FFN/MoE
/// vs head) by comparing the same digest across the on/esame arms.
fn state_row_digest(buf: &ig_kernels::DeviceBuf, row: usize, n: usize) -> Result<String> {
    let off = row * n * 4;
    // Keep the read inside the buffer: an out-of-range row would otherwise
    // sample a neighbouring allocation and make three buffers look identical
    // (the v0.22b/c "all three equal" symptom).
    let in_range = off + n * 4 <= buf.bytes();
    let v = if in_range {
        buf.read_f32_at(off, n)?
    } else {
        Vec::new()
    };
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    for x in v.iter() {
        a ^= x.to_bits() as u64;
        a = a.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // ptr/bytes/first-floats disambiguate "same data" from "same memory" and
    // from "read out of range".
    Ok(format!(
        "{a:016x} ptr={:x} bytes={} off={off} n={n} in_range={in_range} f0={:?} f1={:?} f2={:?}",
        buf.ptr() as usize,
        buf.bytes(),
        v.first().copied(),
        v.get(1).copied(),
        v.get(2).copied(),
    ))
}

/// A10 v0.21 diagnostic helper: order-independent digest of a selected-row
/// slice, printed alongside the width so the prewrite's and the eager path's
/// row construction can be compared field by field (read-only).
fn table_diag_digest(sel: &[u32]) -> u64 {
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in sel {
        a ^= x as u64;
        a = a.wrapping_mul(0x0000_0100_0000_01b3);
    }
    a
}

/// A10 v0.7: debug/log switches that must never be silently baked into a
/// recorded region. Freezing them would hide their effect, so an armed graph
/// lane refuses loudly by name instead (see graph_debug_key_refused).
pub(crate) const GRAPH_DEBUG_ENV_KEYS: [&str; 9] = [
    "IG_HID_LOG",
    "IG_L0_LOG",
    "IG_MASK_LOG",
    "IG_ROUTE_AUDIT",
    "IG_SEL_AUDIT",
    "IG_COMP_PROBE",
    "IG_EP_DEEPE_DEBUG",
    "IG_A5B_BF16_INPUT",
    "IG_EP_DP_ROUTE_CENSUS",
];

/// Pure classifier: the first non-empty debug key from get(), or None. Unit-
/// testable without touching the process environment; the matching negative on
/// device is the lane-level refusal GRAPH_ENV_DEBUG_KEY_REFUSED.
pub(crate) fn graph_debug_key_refused<F: Fn(&str) -> Option<String>>(
    get: F,
) -> Option<&'static str> {
    GRAPH_DEBUG_ENV_KEYS
        .iter()
        .copied()
        .find(|k| get(k).is_some_and(|v| !v.is_empty()))
}

/// A10: least common multiple of the active compression / indexer ratios.
/// Returns 1 when nothing is active, so the phase term degenerates to 0 (the
/// historical no-compressor shape). Computed in u64: the model ratio sets are
/// small, and a saturated value could only split the cache, never merge two
/// differently recorded shapes.
pub(crate) fn prefill_graph_lcm(ratios: &[u32]) -> u32 {
    fn gcd(mut a: u64, mut b: u64) -> u64 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }
    let mut l: u64 = 1;
    for &r in ratios {
        if r == 0 {
            continue;
        }
        let r = r as u64;
        l = l / gcd(l, r) * r;
        if l > u32::MAX as u64 {
            return u32::MAX;
        }
    }
    l as u32
}

/// A10: the position phase of a sub-chunk = \`pos0 % lcm(active ratios)\`. The
/// comp / indexer emit schedule is host-decided per token from
/// \`(pos + 1) % ratio == 0\` and is baked into the recorded launch chain, so
/// two sub-chunks whose start positions differ modulo the ratio lcm are
/// different graphs even at the same width.
pub(crate) fn prefill_graph_phase(pos0: u32, ratios: &[u32]) -> u32 {
    let l = prefill_graph_lcm(ratios);
    if l == 0 {
        0
    } else {
        pos0 % l
    }
}

/// A10: the prefill sub-chunk graph key. Every component is a recorded shape
/// (t, n_layer), a recorded host branch mode (mask_live, phase) or an
/// address-space identity (owner); the frozen env switches are already in the
/// \`ep_capture_guard\` snapshot set (see \`snapshot_graph_env\`). No padding
/// buckets: an uncovered width runs eager instead of being padded, so a cache
/// hit always replays a body recorded at exactly this shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefillGraphKey {
    /// sub-chunk width (the routed-MoE dispatch width)
    pub t: u32,
    /// number of layers (geometry)
    pub n_layer: u32,
    /// indexer mask MODE as in the decode key (v0.1 records only 0)
    pub mask_live: u64,
    /// owner (rank) identity: a graph baked with one owner's pool addresses
    /// must never replay for another
    pub owner: u32,
    /// \`pos0 % lcm(active ratios)\`: the recorded emit-schedule phase
    pub phase: u32,
}

/// A10: prefill sub-chunk graph cache. Deliberately separate from
/// [\`EpGraphs\`] (decode whole-step) and [\`Dsv4Graphs\`] (O2 per-layer
/// spans): the three graph domains must not evict or epoch-reset each other,
/// and a lease gate has to read the decode lane and the prefill lane apart.
#[derive(Default)]
pub struct PrefillGraphs(pub std::collections::HashMap<PrefillGraphKey, ig_kernels::Graph>);

/// A10 counters, mirroring the A2.10 pattern: \`captures > 0 && launches >
/// captures\` is the anti-false-positive gate; \`illegal\` counts capture-time
/// refusals (host-hostile lane, capture/launch failure) and must stay 0 for a
/// real, replaying prefill graph.
pub static PRE_GRAPH_CAPTURES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PRE_GRAPH_LAUNCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PRE_GRAPH_ILLEGAL_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// A10: calls that reached the armed lane but fell back to eager on the SHAPE
/// alone (t == 1, rows > t, multi sub-chunk, ...). Silent by design, counted
/// here so a lease can tell "gate off" from "gate on, shape not covered".
pub static PRE_GRAPH_SHAPE_MISSES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static PRE_GRAPH_SUMMARY_PRINTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

impl Drop for PrefillGraphs {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if PRE_GRAPH_SUMMARY_PRINTED.swap(true, Ordering::SeqCst) {
            return;
        }
        let gh = ep_graph_guard_histogram();
        let guard_total: u64 = gh.iter().sum();
        eprintln!(
            "ds: prefill cuda graph counters captures={} launches={} illegal={} shape_misses={} guard_total={guard_total} refusals=[{}]",
            PRE_GRAPH_CAPTURES.load(Ordering::Relaxed),
            PRE_GRAPH_LAUNCHES.load(Ordering::Relaxed),
            PRE_GRAPH_ILLEGAL_CALLS.load(Ordering::Relaxed),
            PRE_GRAPH_SHAPE_MISSES.load(Ordering::Relaxed),
            ep_graph_refusal_summary()
        );
    }
}

/// Captures / launches / illegal-call counters of this process (same triple as
/// the decode lane, kept separate so a lease can gate the two lanes apart).
/// Shape-only eager fallbacks of the armed prefill lane (see
/// PRE_GRAPH_SHAPE_MISSES): 0 with captures == 0 means the gate was never
/// armed; > 0 means the lane was armed and the shape was not covered.
/// A10 v0.10: capture-time CUDA error probe. Armed only around the recorded
/// prefill region; the body then names the first layer/point whose operation
/// poisoned the capture instead of the later victim launch (the invalidation
/// error surfaces as "previous error during capture" on every following call).
pub static PRE_GRAPH_PROBE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Packed (point << 32) | layer of the first poisoned point; u64::MAX = none.
pub static PRE_GRAPH_FIRST_ERR: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);
pub static PRE_GRAPH_FIRST_CODE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// A10 v0.13: probe calls made (proves the ladder ran) and the last capture
/// status a host query returned (informational; v0.12 showed it can stay 0
/// while the next real launch already fails).
pub static PRE_GRAPH_PROBE_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PRE_GRAPH_LAST_STATUS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX);

thread_local! {
    /// A10 v0.16: probe scratch, allocated by the lane BEFORE the capture so the
    /// launch-based probe is callable from any crate (the CLI hooks included).
    static PRE_GRAPH_PROBE_BUF: std::cell::RefCell<Option<ig_kernels::DeviceBuf>> =
        const { std::cell::RefCell::new(None) };
}

/// A10 v0.16: allocate the probe scratch outside the capture (idempotent).
pub fn pre_graph_probe_init() -> Result<()> {
    PRE_GRAPH_PROBE_BUF.with(|b| {
        let mut b = b.borrow_mut();
        if b.is_none() {
            *b = Some(ig_kernels::DeviceBuf::alloc(64)?);
        }
        Ok(())
    })
}

/// A10 v0.16: launch-based probe usable outside this module (CLI hooks).
pub fn pre_graph_probe(il: usize, point: u32) -> Result<()> {
    PRE_GRAPH_PROBE_BUF.with(|b| {
        let mut b = b.borrow_mut();
        match b.as_mut() {
            Some(buf) => pre_graph_cuda_probe(il, point, buf),
            None => Ok(()),
        }
    })
}

/// A10 v0.13: (probe calls, last capture status as i64; i64::MIN = never).
pub fn pre_graph_probe_stats() -> (u64, i64) {
    (
        PRE_GRAPH_PROBE_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        PRE_GRAPH_LAST_STATUS.load(std::sync::atomic::Ordering::Relaxed) as i64,
    )
}

/// A10 v0.10: human-readable first poisoned point ("none" when clean).
pub fn pre_graph_first_cuda_err_string() -> String {
    let v = PRE_GRAPH_FIRST_ERR.load(std::sync::atomic::Ordering::Relaxed);
    if v == u64::MAX {
        return "none".to_string();
    }
    let code = PRE_GRAPH_FIRST_CODE.load(std::sync::atomic::Ordering::Relaxed);
    format!("layer={} point={} code={code}", v & 0xffff_ffff, v >> 32)
}

/// A10 v0.10/v0.12/v0.13: no-op unless the capture probe is armed. The launch
/// is the ground truth: a host status query can stay optimistic (v0.12 observed
/// status 0 while the next real launch already reported the victim error), but a
/// captured no-op returns cudaErrorStreamCaptureInvalidated the moment the
/// capture is poisoned, so the first failing probe names the interval.
#[inline]
pub(crate) fn pre_graph_cuda_probe(
    il: usize,
    point: u32,
    scratch: &mut ig_kernels::DeviceBuf,
) -> Result<()> {
    if !PRE_GRAPH_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(());
    }
    PRE_GRAPH_PROBE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let st = ig_kernels::capture_status();
    PRE_GRAPH_LAST_STATUS.store(st as u64, std::sync::atomic::Ordering::Relaxed);
    match ig_kernels::zero_async(scratch, 8) {
        Ok(()) => Ok(()),
        Err(e) => {
            PRE_GRAPH_FIRST_ERR.store(
                ((point as u64) << 32) | il as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            PRE_GRAPH_FIRST_CODE.store(st as u64, std::sync::atomic::Ordering::Relaxed);
            Err(format!(
                "capture invalid at layer {il} point {point} (probe memset: {e}; host status {st})"
            )
            .into())
        }
    }
}

pub fn pre_graph_shape_misses() -> u64 {
    PRE_GRAPH_SHAPE_MISSES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn pre_graph_counters() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering;
    (
        PRE_GRAPH_CAPTURES.load(Ordering::Relaxed),
        PRE_GRAPH_LAUNCHES.load(Ordering::Relaxed),
        PRE_GRAPH_ILLEGAL_CALLS.load(Ordering::Relaxed),
    )
}

impl Drop for EpGraphs {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        if EP_GRAPH_SUMMARY_PRINTED.swap(true, Ordering::SeqCst) {
            return;
        }
        let refusals = ep_graph_refusal_summary();
        // W1c-0: the guard histogram is part of the exit line so a gate can
        // read it without parsing the refusal text; the three counters stay in
        // their historical positions (the epgraph gate greps them by name).
        let gh = ep_graph_guard_histogram();
        let guard_total: u64 = gh.iter().sum();
        let guard_line = ig_kernels::ep_capture_guard::NAMES
            .iter()
            .zip(gh.iter())
            .map(|(n, v)| format!("{n}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "ds: ep cuda graph counters captures={} launches={} illegal={} nodes={} refusals=[{refusals}] shapes={} guard_total={guard_total} guard=[{guard_line}]",
            EP_GRAPH_CAPTURES.load(Ordering::Relaxed),
            EP_GRAPH_LAUNCHES.load(Ordering::Relaxed),
            EP_GRAPH_ILLEGAL_CALLS.load(Ordering::Relaxed),
            self.0.values().map(|g| g.nodes()).sum::<usize>(),
            ep_graph_shapes_decl()
        );
    }
}

/// A2.10 5-1: `IG_EP_DEVICE_ROUTE` read through a capture-time snapshot. 0 =
/// live env (the default; never set unless the graph is armed), 1 = forced off,
/// 2 = forced on. With the graph off this is a plain live env read and the
/// default path is bit-identical.
static EP_DEVICE_ROUTE_SNAP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn ep_device_route_enabled() -> bool {
    match EP_DEVICE_ROUTE_SNAP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var_os("IG_EP_DEVICE_ROUTE").is_some(),
    }
}

/// Freeze `IG_EP_DEVICE_ROUTE` for the capture window and return its value.
fn snapshot_ep_device_route() -> bool {
    let on = std::env::var_os("IG_EP_DEVICE_ROUTE").is_some();
    EP_DEVICE_ROUTE_SNAP.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    on
}

/// A2.10 5-3 P0-1: `IG_NO_DEEP_BATCH` read through the same capture-time
/// snapshot contract as `EP_DEVICE_ROUTE_SNAP` (0 = live env, the default;
/// 1 = frozen absent, 2 = frozen present). `forward_dsv4_inner` used to read
/// the live env through the capture guard, which counted the read as a
/// graph-hostile host access; freezing it before the capture makes the decode
/// step read a plain value and removes the last `env` hit from the recorded
/// region. With the graph off the snapshot is never set, so the eager default
/// path keeps reading the live env bit-identically.
static EP_NO_DEEP_BATCH_SNAP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn ep_no_deep_batch() -> bool {
    match EP_NO_DEEP_BATCH_SNAP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => std::env::var_os("IG_NO_DEEP_BATCH").is_some(),
    }
}

/// Freeze `IG_NO_DEEP_BATCH` for the capture window and return its value.
fn snapshot_ep_no_deep_batch() -> bool {
    let on = std::env::var_os("IG_NO_DEEP_BATCH").is_some();
    EP_NO_DEEP_BATCH_SNAP.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    on
}

/// Cell-4 S1: `IG_ROUTE_P1` read through the same capture-time snapshot
/// contract as `EP_DEVICE_ROUTE_SNAP` (0 = live env, the default; 1 = frozen
/// off, 2 = frozen on). The switch selects a different kernel sequence per
/// masked layer (merged topk->pagerow write vs scatter + compact), so the
/// recorded body must replay the captured value. The live value is the
/// startup-validated latch (the strict 0/1 refusal ran in the bins before
/// any model or device work); with the graph off the snapshot is never set
/// and the default path stays bit-identical.
static EP_ROUTE_P1_SNAP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn route_p1_on() -> bool {
    match EP_ROUTE_P1_SNAP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => super::route_p1_armed(),
    }
}

/// Freeze `IG_ROUTE_P1` for the capture window and return its value.
fn snapshot_route_p1() -> bool {
    let on = super::route_p1_armed();
    EP_ROUTE_P1_SNAP.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    on
}

/// Stage-2 P2b: `IG_NORM_FUSE` read through the same capture-time snapshot
/// contract as `EP_ROUTE_P1_SNAP` (0 = live env, the default; 1 = frozen
/// off, 2 = frozen on). The switch selects a different kernel sequence per
/// decode step (one fused launch vs the eight-launch legacy chain), so the
/// recorded body must replay the captured value. The live value is the
/// startup-validated latch (the strict 0/1 refusal ran in the bins before
/// any model or device work); with the graph off the snapshot is never set
/// and the default path stays bit-identical.
static EP_NORM_FUSE_SNAP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn norm_fuse_on() -> bool {
    match EP_NORM_FUSE_SNAP.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => super::norm_fuse_armed(),
    }
}

/// Freeze `IG_NORM_FUSE` for the capture window and return its value.
fn snapshot_norm_fuse() -> bool {
    let on = super::norm_fuse_armed();
    EP_NORM_FUSE_SNAP.store(
        if on { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    on
}

/// Stage-2 P2b: run the on-device drift-gate selftest at most once per
/// process (the Dsv4Rt constructor runs once per model load; a two-model
/// process must not repeat it).
static NORM_FUSE_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Stage-2 S2a: run the batch-lane launch-merge device gate at most once per
/// process (same contract as the P2b gate above).
static BATCH_FUSE_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Stage-2 round-5 D1: run the fused norm+quant device gate at most once per
/// process (same contract as the gates above).
static NORMQ_FUSE_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Stage-2 W1: run the fused mHC entry device gate at most once per process
/// (same contract as the S2a gate above).
static MHC_FUSE_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Round five (`IG_PREFILL_IDX_LAYER`): run the per-layer descriptor launch's
/// bitwise A/B against the shipped per-run loop at most once per process
/// (same contract as the gates above).
static IDX_LAYER_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// Round five (`IG_PREFILL_PAGEROW_DEV`, batch lane): run the device page-row
/// writer's row-for-row A/B against the shipped host builder at most once per
/// process, before any forward.
static PAGEROW_PREFIX_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Cell-4 S1: run the on-device A/B selftest at most once per process (the
/// Dsv4Rt constructor runs once per model load; a two-model process must not
/// repeat it).
static ROUTE_P1_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Stage-2 round-5 D5 step 1 (`IG_DENSE_T1_SEG2=1`): once-per-process guard for
/// the armed lane's on-device bitwise gate of the merged three-segment entry.
static DENSE_T1_SEG2_SELFTEST_RAN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A2.10 5-1: fail-loud accounting for capture-time graph-hostile calls. The
/// caller disables the graph permanently; this never stays silent (capture
/// failure is an error to report, not an optimization to drop quietly).
fn ep_graph_illegal(what: &str) {
    EP_GRAPH_ILLEGAL_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    ep_graph_refusal_note(what);
    eprintln!("ds: ep cuda graph: illegal capture call ({what}); permanent eager fallback");
}

/// Stage-2 round-6 (`IG_EXPERT_CHAIN_STREAMS=n>=2`, default off): refuse by name
/// when the whole-step capture this arm depends on cannot be taken.
///
/// The overlapped masked chains put a fork/join (events, side streams) inside
/// the captured region. The eager path is still numerically identical, but a
/// lease must never read an eager replay as "the overlapped arm ran": the switch
/// therefore turns every batch capture refusal into a named hard error instead
/// of the (strict-gated) silent eager fallback. Unset switch: `Ok(())`, one
/// cached bool, no env read, no line.
fn ep_chain_streams_capture_refuse(what: &str) -> Result<()> {
    if expert_chain_streams() < 2 {
        return Ok(());
    }
    let rank =
        ig_kernels::ep_capture_guard::env("IG_EP_RANK").unwrap_or_else(|| "-".to_string());
    Err(format!(
        "EXPERT_CHAIN_STREAMS_CAPTURE_REFUSED rank={rank} reason={what} (IG_EXPERT_CHAIN_STREAMS>=2 puts the masked chains' fork/join inside the captured whole-step graph; a step that cannot be captured must not silently run this arm eagerly -- unset the switch for the eager lane)"
    )
    .into())
}

/// deepseek4 runtime: HC stream buffers + per-layer compressor state.
pub(super) struct Dsv4Rt {
    /// 4 residual streams [n_hc][n_embd]
    hc_cur: DeviceBuf,
    /// double-duty: hc_post output AND the [n_hc*n_embd] flat-norm scratch
    hc_next: DeviceBuf,
    /// A10 v0.29 (default off): per-layer snapshot of hc_cur rows 0..1.
    hc_snap: DeviceBuf,
    mix: DeviceBuf,     // [6*n_hc] control projection
    low: DeviceBuf,     // [n_out_group*rank] grouped-out low; idx-q scratch
    comp_kv: DeviceBuf, // [max width] compressor projections
    comp_sc: DeviceBuf,
    idx_kv: DeviceBuf, // [T][idx width] indexer-lane projections
    idx_sc: DeviceBuf,
    idx_w: DeviceBuf,   // [T][n_idx_head] indexer proj
    allowed: DeviceBuf, // [comp cap] u8 visibility mask
    /// S4-lite-P2 (default off, IG_PREFILL_MASK_BATCH): per-row slices of the
    /// indexer visibility mask for the eager batched prefill. The device select
    /// writes `allowed` once per token; instead of a blocking D2H per token
    /// (the loop's single biggest host segment, ~39% at p8192) the mask is
    /// copied into slice `i` on the same stream and read back once per
    /// (layer, sub-chunk). Sized T_MAX * allowed cap; 4 bytes when the gate is
    /// off so the default path allocates nothing new.
    allowed_t: DeviceBuf,
    /// P3-A (default off, IG_PREFILL_KVSTORE_BATCH): linear scratch holding one
    /// sub-chunk's raw KV rows quantized by a single dsv4_kv_store_block
    /// launch, with the same per-row byte layout the ring uses; the per-token
    /// step then only pushes each row into its ring slot (d2d). Sized t_max x
    /// the widest (f32) row; 4 bytes when the gate is off.
    pf_kv_lin: DeviceBuf,
    /// S-4 M1 (default off, IG_PREFILL_IDX_SELECT_BATCH): scratch of the
    /// row-batched indexer selection. One group holds `rows` score rows of
    /// `cap` f32 (`idx_sel_scores`), `rows` top-k index rows (`idx_sel_ix`), the
    /// split-work aux pair (`idx_sel_aux_f`/`idx_sel_aux_i`) and the per-row
    /// causal widths the scorer publishes as the top-k valid counts
    /// (`idx_sel_widths`, sized t_max because the batched mask rows accumulate
    /// in `allowed_t` across the whole sub-chunk). 4 bytes each when the gate is
    /// off, so the default path allocates nothing new.
    idx_sel_scores: DeviceBuf,
    idx_sel_ix: DeviceBuf,
    idx_sel_aux_f: DeviceBuf,
    idx_sel_aux_i: DeviceBuf,
    idx_sel_widths: DeviceBuf,
    /// A2.10 5-5: live indexer width (compressed rows visible this step) as a
    /// device scalar. The prewrite publishes it outside the capture, so the
    /// recorded indexer chain and page-row compaction read the current step's
    /// width at replay time instead of the capture step's baked value; the
    /// graph key therefore no longer carries the width fingerprint.
    idx_rows: DeviceBuf, // [1] i32
    /// A2.10 5-5: shared dense block table [comp cap] i32 -- logical compressed
    /// row -> physical block (host `pk.dense_blocks_of(0)`), uploaded outside
    /// the capture each step. The row's own dense half cannot hold the full
    /// masked prefix (sparse_topk width < live width once the mask is live), so
    /// the compaction kernel rebuilds it from this table.
    dense_tab: DeviceBuf, // [comp cap] i32
    /// Host mirror of the last value published to `idx_rows` (eager path: one
    /// store launch per token instead of one per layer).
    idx_rows_synced: u32,
    /// A2.10 5-4: per-layer indexer-mask width recorded by the page-row
    /// prewrite (0 = this layer is not masked at this step). The width is no
    /// longer part of the graph key; only "is any layer masked" is, so the
    /// recorded body's per-layer compaction set is still consistent.
    masked_layers: Vec<u32>,
    /// K2-1 device-side indexer selection scratch (debt v3: the host `indexer_allowed`
    /// O(n_comp x n_idx_head x n_idx_dim) single-core scoring is the top long-context blocker --
    /// c1 measured
    /// 191ms/token, c16 prefill O(T^2) on the order of hours). Chain: qprep (rt/bc.low in-place
    /// rope tail + QAT) -> score (f32 compressed cache, [max_ratio_cap] f32; block 0 also
    /// writes seq_lens[0]=n_rows, saving one blocking H2D) -> TRT-LLM IndexerTopK three-tier
    /// radix (indices [n_idx_topk] i32 + aux pairs [10 x n_idx_topk], 10 =
    /// upstream kMaxBlocksPerRowDecode bound, bp<=10 for any n_rows) -> mask
    /// scattered into `allowed`. Fully streamed launches, zero host syncs, zero D2H.
    idx_scores: DeviceBuf,
    idx_seq: DeviceBuf,
    idx_ix: DeviceBuf,
    idx_aux_f: DeviceBuf,
    idx_aux_i: DeviceBuf,
    /// K2-1: device selection armed bit (cc >= 90 + shape gate + no IG_IDX_HOST=1). When false
    /// every call site takes the original host path (including idx mirror sync_idx_host / D2H
    /// readback).
    idx_dev: bool,
    /// device Sinkhorn coefficient buffers [6*n_hc] (attn / ffn halves)
    coef_attn: DeviceBuf,
    coef_ffn: DeviceBuf,
    /// K2-5c: wiring buffers for vendored mHC (K2-4, ported directly from FlashInfer). The stream
    /// itself stays
    /// f32 (hc_cur/hc_next and all downstream consumers untouched); vendored kernels consume bf16 --
    /// dtype decision: cast at segment boundaries. mhc_hc_bf16 [T,4H] (shared by pre/post as the
    /// residual mirror; packed in the pre segment, and hc_cur is read-only between pre and post,
    /// so post reuses it
    /// directly); mhc_out_bf16 [T,4H] (post output -- separate buffer, since each out row reads
    /// all
    /// residual rows and an in-place write is unsafe); mhc_layer_bf16 [T,H] (pre layer_input
    /// output, reused by the post segment as x packing scratch); mhc_post/comb_{attn,ffn}
    /// [T,4]/[T,16]
    /// (vendored compact coefficient outputs; layout differs from the segmented legacy coef
    /// [T,24], so both
    /// coexist). All idle when IG_MHC_LEGACY=1.
    mhc_hc_bf16: DeviceBuf,
    mhc_out_bf16: DeviceBuf,
    mhc_layer_bf16: DeviceBuf,
    mhc_post_attn: DeviceBuf,
    mhc_comb_attn: DeviceBuf,
    mhc_post_ffn: DeviceBuf,
    mhc_comb_ffn: DeviceBuf,
    /// K2-5c: vendored mHC armed bit (default on -- the K2-4 lane already validated the kernel
    /// itself on real B200
    /// hardware; IG_MHC_LEGACY=1 forces fallback to the old sinkhorn+hc_mix path, the lane's
    /// B-side A/B reference).
    mhc_dev: bool,
    layers: Vec<LayerRt>,
    /// DSpark feature capture, armed by enable_dflash before prefill
    pub(super) dflash: Option<Dsv4Dflash>,
    /// O2 f2b-1: a persistent buffer of posids/seq metadata (vLLM's `InputBuffers`
    /// pattern). A decode step's positions [pos0, pos0+t) are written outside the
    /// graph into this device's u32 array, and the rope/idx kernels in the layers
    /// read them from the device (`dsv4_rope_tail_pos` / `dsv4_idx_qprep` pos_arr),
    /// so the host pos0 argument is no longer baked into the replayed graph (a
    /// host scalar baked into a replayed graph goes stale; contiguous posids run the
    /// same kernel and the same math as the pos0 path, bit for bit). Same mechanism as the comp chain's
    /// existing device posids (`probe_posids`).
    posids: DeviceBuf,
    /// K2-5a F3: FMHA launch surface (batch=1 single token; buffer shapes fixed by sparse_topk,
    /// overwritten and reused across calls -- the per-token path is serial across layers, so the
    /// sync cost is roughly zero)
    f3: F3Ctx,
    /// F2-C3: stable seq->slot -- the PAGED_KV page-table slot owned exclusively by this rt. The
    /// in-batch index changes with
    /// batch composition/budget reordering (step.rs puts decode/verify first and appends prefill
    /// after, and
    /// breaks early when the token budget is exhausted), so it cannot serve as a slot (slot
    /// mismatch -> reads another seq's
    /// page table / blocks<n_comp fail-fast). Allocated via alloc_kv_slot when fresh,
    /// returned lock-free when the seq finishes (this rt is dropped). u32::MAX = not yet allocated
    /// (unused for E1 single sequence).
    kv_slot: u32,
    /// (13) R2a-2 step 3: **slot bitmap handle of the owner this rt belongs to** (rule 2).
    /// `Dsv4Rt` has no lifetime parameter and lives in `State` (`Send`, survives across steps), so
    /// when `Drop` uses
    /// it to return the slot it can only clone an `Arc` handle -- it cannot borrow `OwnerCtx` (the
    /// lifetime would run through
    /// `State`). The construction site takes it from `owner_stores().kv_slot_used.clone()`; **the
    /// construction path
    /// does not need OwnerCtx** (this is exactly the payoff of the (D) split).
    kv_slot_used: std::sync::Arc<SlotBits>,
    /* ---- F5.4-R4 rollback O(1) (B2-single): verify projection capture ----------
     * Rollback of the positional raw pool needs "every per-layer projection row used by verify"
     * to replay the lane with accepted=a.
     * The projection buffers (comp5b kv_score / idx_kv/sc) are per-layer shared scratch
     * during verify; after forward only the last layer remains -- they must be captured at each
     * layer's launch point.
     * Capture is stored per seq (this rt); a None layer = not that lane type.
     */
    /// This rt just completed a verify and the projections were captured (the gate for rollback via
    /// B2).
    verify_captured: bool,
    /// O4-PR3b: read-only snapshot of the per-seq token history, copied from
    /// State.dense_hist at every forward entry (single and batch). The emit
    /// sites use it to compute the dense chain hash; read-only, so the durable
    /// history stays on State. Unused until the PR-4 wiring lands.
    #[allow(dead_code)]
    hist: Vec<u32>,
    /// O4-PR3b: memoized chain hash per full dense row (index = logical row).
    /// Reset together with `hist` at batch entry; layer-independent.
    #[allow(dead_code)]
    hist_hashes: Vec<u64>,
    /// per comp layer: captured kv_score rows [t_max][2*state_dim] f32.
    verify_comp: Vec<Option<DeviceBuf>>,
    /// per idx layer: captured idx_kv/idx_sc rows [t_max][width] f32.
    verify_idx: Vec<Option<(DeviceBuf, DeviceBuf)>>,
    /// Serial verify flag (set by dspark_step before forward_rows; always false on the batch path,
    /// which uses verify_rows.is_some() instead).
    serial_verify: bool,
    /* ---- W-ING-2/3 launch-count fusions (IG_ATTN_FUSE=1, default off) ----
     * Pre-quantized activation lanes for the decode-width chain. One q8_0
     * quantization of a row is shared by every projection that consumes the
     * same row (attn lane: q_a / kv / compressor / shared-expert gate+up;
     * q_rank lane: q_b; ffn lane: shared-expert gate+up; ffn_mid lane: the
     * routed add-down projection). Allocated up front so the pointers stay
     * stable across the A2.10 whole-step graph capture; unused (and never
     * armed) while the switch is off. */
    xq_a: DeviceBuf,
    xq_a_scale: DeviceBuf,
    xq_b: DeviceBuf,
    xq_b_scale: DeviceBuf,
    xq_c: DeviceBuf,
    xq_c_scale: DeviceBuf,
    /// Stage-2 W5-L1 (default off, `IG_DENSE_BF16_T1=1`): the bf16 tile of the
    /// serial decode lane's normed row, shared by the four legacy projections
    /// (kv_a / idx_kv / idx_sc / idx_proj) that all read `st.normed`. One row
    /// (`n_embd` bf16, 8 KiB on this model) is all the t==1 lane needs; a small
    /// placeholder while the sub-switch is off so the default footprint is
    /// unchanged.
    xq_bf16: DeviceBuf,
    /// Stage-2 W5-L2/L3 (default off, `IG_DENSE_BF16_T1_MAIN=1` or
    /// `IG_DENSE_BF16_T1_LEAN=1`): the per-row bf16 tiles shared by the t==1
    /// projection sites -- one row each, allocated up front so every pointer is
    /// stable across a captured decode region. The cast of a normalized row is
    /// issued ONCE per layer and consumed by every site reading that row:
    ///   xq_rb_bf16     q_rank_norm  -> q_b and idx_q_b
    ///   xq_heads_bf16  st.heads     -> the eight o_a banks (MAIN only)
    ///   xq_low_bf16    rt.low       -> o_b / attn_output
    ///   xq_mid_bf16    st.ffn_mid   -> shexp down
    ///   xq_hc_bf16     hc flat row  -> hc control (MAIN only; the mhc_dev path
    ///                                 reuses the mirror pack)
    /// `merge_f32` is the one contiguous f32 row a merged GEMM writes before
    /// the single split2 launch scatters it into the two legacy buffers (MAIN
    /// only: the lean set has no merged site). 4-byte placeholders while both
    /// t==1 projection switches are off.
    xq_rb_bf16: DeviceBuf,
    xq_heads_bf16: DeviceBuf,
    xq_low_bf16: DeviceBuf,
    xq_mid_bf16: DeviceBuf,
    xq_hc_bf16: DeviceBuf,
    merge_f32: DeviceBuf,
    /// W-ING-2/3 (2) launch-timing control scratch (`IG_EP_LAUNCH_PAD`): the
    /// default-stream fills that delay the EP dispatch issue must never touch a
    /// live activation lane, so they get their own buffer.
    pad_scratch: DeviceBuf,
    /// Stage-2 P2b (IG_NORM_FUSE=1, default off): per-ratio device YaRN
    /// cos/sin tables [ctx][rot_dim] fp32 (cos half || sin half) the fused
    /// kernel reads instead of the legacy inline computation. Filled with
    /// the legacy rope's own device expression, so the c/s values are
    /// bitwise identical. Empty (no allocation) while the switch is off.
    norm_cos_sin: Vec<(u32, DeviceBuf)>,
}

/// F2-C2 / Q2: default `PAGED_KV` pool slot cap. Every `paged_kv_ensure`
/// call site shares it so the in-process pool reaches full size once and later
/// `n_seq` changes do not rebuild and clear the page tables.
pub(super) const POOL_SLOTS_DEFAULT: u32 = 16;

/// Q2: runtime pool-slot cap (`IG_POOL_SLOTS`, default `POOL_SLOTS_DEFAULT`,
/// valid range [1, 256]). Parsed once via `OnceLock`; illegal values fail fast.
/// `pub(super)` so `owner_ctx` sizes the per-owner bitmap from the same value.
pub(super) fn pool_slots() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let n = parse_pool_slots(std::env::var("IG_POOL_SLOTS").ok().as_deref());
        if n != POOL_SLOTS_DEFAULT {
            eprintln!("ds: IG_POOL_SLOTS={n} (default {POOL_SLOTS_DEFAULT})");
        }
        n
    })
}

/// Pure parse of `IG_POOL_SLOTS` (env read split out so the decision is
/// unit-testable without touching process env). `None` -> default; illegal
/// values panic (fail fast, same shape as `t_max()`).
fn parse_pool_slots(v: Option<&str>) -> u32 {
    match v {
        None => POOL_SLOTS_DEFAULT,
        Some(s) => match s.trim().parse::<u32>() {
            Ok(n) if (1..=256).contains(&n) => n,
            _ => panic!("IG_POOL_SLOTS must be an integer in [1, 256], got {s:?}"),
        },
    }
}

/// Q2: lock-free seq->slot occupancy bitmap. Word `i/64`, bit `i%64` marks
/// slot `i` held by a live `Dsv4Rt`; `words = ceil(slots/64)`. This replaces
/// the old single `AtomicU32` mask that capped the pool at 32 slots. Tail
/// padding bits (when `slots` is not a multiple of 64) are never assigned.
///
/// Carry-over from R2a-2: stored per-owner as
/// `OwnerStores.kv_slot_used: Arc<SlotBits>` and taken **by field** (rule 1)
/// because `alloc_kv_slot` runs while `pk` (a `&mut Dsv4PagedKv`) is live.
pub(super) struct SlotBits {
    words: Vec<std::sync::atomic::AtomicU64>,
    slots: u32,
}

impl SlotBits {
    /// Zeroed bitmap covering `slots` slots (must be >= 1).
    pub(super) fn new(slots: u32) -> Self {
        debug_assert!(slots >= 1, "SlotBits needs at least one slot");
        let n_words = slots.div_ceil(64) as usize;
        Self {
            words: (0..n_words)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            slots,
        }
    }

    /// Capacity in slots (the bitmap may cover up to 63 unused padding bits).
    pub(super) fn slots(&self) -> u32 {
        self.slots
    }

    /// Claim the lowest free slot; `None` when every slot is held.
    pub(super) fn try_alloc(&self) -> Option<u32> {
        use std::sync::atomic::Ordering;
        for (wi, word) in self.words.iter().enumerate() {
            loop {
                let cur = word.load(Ordering::Acquire);
                let free = !cur;
                if free == 0 {
                    break;
                }
                let bit = free.trailing_zeros();
                let slot = wi as u32 * 64 + bit;
                if slot >= self.slots {
                    // Tail word: the remaining set bits are padding, not slots.
                    break;
                }
                let next = cur | (1u64 << bit);
                if word
                    .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return Some(slot);
                }
            }
        }
        None
    }

    /// Clear `slot` (`slot >= slots` is a no-op, so `u32::MAX` = unassigned).
    pub(super) fn release(&self, slot: u32) {
        use std::sync::atomic::Ordering;
        if slot >= self.slots {
            return;
        }
        let wi = (slot / 64) as usize;
        let bit = slot % 64;
        self.words[wi].fetch_and(!(1u64 << bit), Ordering::AcqRel);
    }

    /// Raw word snapshot (test-only: pins the exact bit layout).
    #[cfg(test)]
    fn word(&self, i: usize) -> u64 {
        self.words[i].load(std::sync::atomic::Ordering::Acquire)
    }
}

/// Q2: KV pool byte estimate
/// `n_layers * (slots*SWA_WINDOW + slots*(ctx/min_ratio + 2)) * head_dim * 2`.
/// Pure so the gate is unit-testable without a model.
fn kv_pool_bytes(n_layers: u32, slots: u32, ctx: u32, min_ratio: u32, head_dim: u32) -> u64 {
    let rows = slots as u64 * (SWA_WINDOW as u64 + (ctx / min_ratio + 2) as u64);
    n_layers as u64 * rows * head_dim as u64 * 2
}

/// Q2: default KV pool budget in GiB (`IG_KV_BUDGET_GIB`).
const KV_BUDGET_GIB_DEFAULT: u64 = 150;

/// Q2: parse `IG_KV_BUDGET_GIB` (positive integer GiB; default 150).
fn parse_kv_budget_gib(v: Option<&str>) -> u64 {
    match v {
        None => KV_BUDGET_GIB_DEFAULT,
        Some(s) => match s.trim().parse::<u64>() {
            Ok(n) if n >= 1 => n,
            _ => panic!("IG_KV_BUDGET_GIB must be a positive integer (GiB), got {s:?}"),
        },
    }
}

/// Q2: runtime KV budget in GiB, parsed once via `OnceLock`.
fn kv_budget_gib() -> u64 {
    static V: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let n = parse_kv_budget_gib(std::env::var("IG_KV_BUDGET_GIB").ok().as_deref());
        if n != KV_BUDGET_GIB_DEFAULT {
            eprintln!("ds: IG_KV_BUDGET_GIB={n} (default {KV_BUDGET_GIB_DEFAULT})");
        }
        n
    })
}

/// Q2: fail fast when the estimated KV pool exceeds `budget_gib` GiB, naming
/// the mitigations (lower ctx / lower slots / raise the budget). Returns the
/// estimate on success.
fn kv_budget_check(
    n_layers: u32,
    slots: u32,
    ctx: u32,
    min_ratio: u32,
    head_dim: u32,
    budget_gib: u64,
) -> Result<u64> {
    let bytes = kv_pool_bytes(n_layers, slots, ctx, min_ratio, head_dim);
    let budget = budget_gib.saturating_mul(1u64 << 30);
    if bytes > budget {
        return Err(format!(
            "paged_kv: KV pool budget exceeded: {:.2} GiB > IG_KV_BUDGET_GIB={budget_gib} GiB \
             (slots={slots} ctx={ctx} n_layers={n_layers}); lower ctx, lower IG_POOL_SLOTS, \
             or raise IG_KV_BUDGET_GIB",
            bytes as f64 / (1u64 << 30) as f64
        )
        .into());
    }
    Ok(bytes)
}

/// F2-C3: allocate a stable PAGED_KV page-table slot for a fresh seq (no free
/// slot -> error rather than reuse, avoiding clobbering a live seq's table).
/// `u` = this owner's bitmap (**passed by field**, owner_ctx rule 1).
fn alloc_kv_slot(u: &SlotBits) -> Result<u32> {
    u.try_alloc()
        .ok_or_else(|| format!("paged_kv: no free seq slot (live seqs >= {})", u.slots()).into())
}

/// F2-C3: return a slot (`u32::MAX` = unassigned, no-op). `u` = owner bitmap.
fn release_kv_slot(u: &SlotBits, slot: u32) {
    u.release(slot);
}

impl Drop for Dsv4Rt {
    fn drop(&mut self) {
        release_kv_slot(&self.kv_slot_used, self.kv_slot);
    }
}


/// One layer's recurrent snapshot (dsv4).
pub struct Dsv4LayerCkpt {
    comp: Option<(DeviceBuf, DeviceBuf)>,
    n_comp: u32,
    idx: Option<(DeviceBuf, DeviceBuf)>,
    n_idx_comp: u32,
    host_len: usize,
}

/* ---- indexer top-k selection (indexer_allowed_decode_one) --------------- */

/// Score compressed rows with the QAT'd indexer query and pick top-k.
/// Returns None when every row is visible (n_comp <= top_k).
#[allow(clippy::too_many_arguments)]
fn indexer_allowed(
    q: &mut [f32],
    weights: &[f32],
    idx_cache: &[f32],
    n_comp: usize,
    n_head: usize,
    head_dim: usize,
    top_k: usize,
    pos: u32,
    rope: &ig_kernels::RopeCfg,
    n_rot: usize,
) -> Option<Vec<u8>> {
    if n_comp <= top_k {
        return None;
    }
    rope_tail_host(q, n_head, head_dim, n_rot, pos, rope);
    for h in 0..n_head {
        qat_row(&mut q[h * head_dim..(h + 1) * head_dim]);
    }
    let scale = 1.0 / ((head_dim * n_head) as f32).sqrt();
    let mut scores = vec![0f32; n_comp];
    for (c, sc) in scores.iter_mut().enumerate() {
        let kv = &idx_cache[c * head_dim..(c + 1) * head_dim];
        let mut s = 0f32;
        for h in 0..n_head {
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let dot: f32 = qh.iter().zip(kv).map(|(a, b)| a * b).sum();
            s += dot.max(0.0) * weights[h] * scale;
        }
        *sc = s;
    }
    // top-k by (score desc, index asc): identical set to the repeated
    // strict-argmax it replaces (which picked the earliest max each
    // round), O(n log n) instead of O(top_k * n)
    let mut order: Vec<u32> = (0..n_comp as u32).collect();
    order.sort_unstable_by(|&a, &b| {
        scores[b as usize]
            .partial_cmp(&scores[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut allowed = vec![0u8; n_comp];
    for &c in &order[..top_k] {
        allowed[c as usize] = 1;
    }
    Some(allowed)
}

/// K2-1 (debt v3): single-token device-side indexer selection -- the zero-sync device twin of
/// `indexer_allowed`.
/// Chain: score (f32 compressed cache rows [0, n_rows); block 0 also writes
/// seq_lens[0]=n_rows) -> TRT-LLM IndexerTopK three-tier radix top-k -> mask scattered into
/// `allowed`. All three launches are async (launched per token inside the per-token loops of both
/// the serial and batch call sites,
/// ordered on the same stream as comp_step's recurrent dependency). Free function + explicit
/// buffer parameters: at the call
/// site the q/w rows and the scratch belong to the same `Dsv4Rt`; a `&mut self` method signature
/// would conflict with the
/// shared borrow of q/w, and field-level split borrowing only works on separate parameters. The
/// caller guarantees: gate open
/// (n_rows > top_k) and the q rows are already qprep'd (`dsv4_idx_qprep`: rope tail + QAT in
/// place).
/// Stage-1.4 idx_select kernel switch. Stage-1.4 defaults2 flips the factory
/// default ON: a measurement put the
/// batched warp-per-row f32 scorer at 3.4251 -> 0.7869 ms/step (-77.03%) on
/// the long grid with bit-identical ids and the same arithmetic order, so it
/// only changes the parallel decomposition. Unset or empty selects it; an
/// explicit `IG_IDX_SCORE_BATCH=0` keeps the shipped kernel bit for bit, and
/// `=1` stays explicit.
pub(crate) const IDX_SCORE_BATCH_DEFAULT: &str = "1";

fn idx_score_batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_idx_score_batch(ig_kernels::ep_capture_guard::env("IG_IDX_SCORE_BATCH").as_deref())
    })
}

/// Pure parser behind [idx_score_batch_on], split out so the switch semantics
/// are unit-testable without process-wide env mutation: an explicit "0" (or
/// "0" with surrounding whitespace) selects the historical kernel; unset,
/// empty and "1" keep the shipped default, i.e. the batched scorer.
fn parse_idx_score_batch(v: Option<&str>) -> bool {
    !matches!(v.map(str::trim), Some("0"))
}

/// Negative-test hook for the batched scorer's shape guard: when
/// `IG_IDX_SCORE_BATCH_DIM` is set it overrides the width handed to the
/// batched kernel, so the head_dim == 128 refusal can be exercised fail-loud
/// on a real lane. Unset = the real indexer width; it never affects the
/// default path.
fn idx_score_batch_dim(head_dim: u32) -> u32 {
    static DIM: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    DIM.get_or_init(|| {
        std::env::var("IG_IDX_SCORE_BATCH_DIM")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
    })
    .unwrap_or(head_dim)
}

#[allow(clippy::too_many_arguments)]
fn idx_select_dev(
    scores: &mut ig_kernels::DeviceBuf,
    seq: &mut ig_kernels::DeviceBuf,
    ix: &mut ig_kernels::DeviceBuf,
    aux_f: &mut ig_kernels::DeviceBuf,
    aux_i: &mut ig_kernels::DeviceBuf,
    allowed: &mut ig_kernels::DeviceBuf,
    rows_dev: &ig_kernels::DeviceBuf,
    cache: &ig_kernels::DeviceBuf,
    cap: u32,
    q: &ig_kernels::DeviceBuf,
    q_off: usize,
    w: &ig_kernels::DeviceBuf,
    w_off: usize,
    n_head: u32,
    head_dim: u32,
    top_k: u32,
    // Cell-4 S1: true only on the routing-P1 recorded body, where the
    // merged topk->pagerow kernel consumes the index set directly and the
    // u8 mask scatter has no consumer (the one saved launch per masked
    // layer). Every eager path passes false and keeps the historical
    // dispatch byte-identical.
    skip_scatter: bool,
) -> Result {
    let scale = 1.0f32 / ((head_dim * n_head) as f32).sqrt();
    // A2.10 5-5: the live width is rows_dev (written outside the capture on
    // this stream); cap is the constant launch capacity. The eager path passes
    // cap == rows, which reproduces the pre-5-5 dispatch exactly.
    //
    // Stage-1.4 / Stage-1.4 defaults2: the batched
    // warp-per-row kernel is the factory default; its arithmetic order is
    // identical, so the scores stay bit-for-bit equal and the ids cannot move.
    // An explicit IG_IDX_SCORE_BATCH=0 reproduces the shipped dispatch exactly.
    if idx_score_batch_on() {
        ig_kernels::idx_score_one_f32_batched(
            scores,
            seq,
            rows_dev,
            q,
            q_off,
            w,
            w_off,
            cache,
            cap,
            n_head,
            idx_score_batch_dim(head_dim),
            scale,
        )?;
    } else {
        ig_kernels::idx_score_one_f32(
            scores, seq, rows_dev, q, q_off, w, w_off, cache, cap, n_head, head_dim, scale,
        )?;
    }
    ig_kernels::idx_topk_radix(ix, scores, seq, aux_f, aux_i, cap as i32, top_k as i32)?;
    if skip_scatter {
        // Cell-4 S1: on the routing-P1 recorded body the top-k index set is
        // consumed directly by the merged write kernel (no u8 mask round
        // trip); the mask buffer is left untouched and nothing in the body
        // reads it.
        return Ok(());
    }
    Ok(ig_kernels::idx_mask_scatter(allowed, ix, rows_dev, cap, top_k)?)
}

/* ---- forward ------------------------------------------------------------ */

/// task #39 probe: fnv hash of `n` f32 rows in `buf` (IG_L0_LOG).
fn l0_hash(buf: &ig_kernels::DeviceBuf, n: usize) -> u64 {
    let v = buf.read_f32(n).unwrap_or_default();
    let mut h = 0u64;
    for x in v {
        h = h
            .wrapping_mul(1099511628211)
            .wrapping_add(x.to_bits() as u64);
    }
    h
}

// N1-S4b: process-wide ENGINE view of the route seam, counted ONCE per
// seam (serial chunk or batch block) at the three seam sites. `Prof`'s
// per-State attribution counts a batch block once per participating seq
// (so summing States double counts) and a State only sees blocks it sits
// in (so seq0's view misses other seqs' prefill blocks / later decode
// blocks) - fine for per-State diagnostics, wrong for "how much host time
// did the whole run spend in route seams". Take-and-reset via
// `route_engine_take()` (bench prints it per conc).
// N1-S4d: `dev_seams` counts the seams served by the DEVICE router
// (router_select mode 3 + gather_ptrs; host_ns/d2h_ns stay 0 there).
#[derive(Default)]
pub struct RouteEngineAcc {
    /// D1 Step3 observation: seam wall clock (**same start point** `RouteSeam::t0` as `host_ns`, end
    /// point after
    /// hook/dispatch completes). `wall_ns - (host_ns + d2h_ns)` = GPU/other work overlapping that
    /// seam;
    /// comparing `wall_avg` with `(host+d2h)_avg` tells whether host is critical.
    /// **Timing only**: must not introduce any sync point for this (that would change the
    /// measured object).
    pub wall_ns: u64,
    /// D1 Step3b: **GPU busy time within the host seam window** (`w0`=after router GEMM -> `w1`=dev
    /// glue
    /// entry). Savable upper bound = `host_ns − ingpu_ns` (subtracting the wait already filled by
    /// GPU work).
    pub ingpu_ns: u64,
    pub host_ns: u64,
    pub d2h_ns: u64,
    pub seams: u64,
    pub rows: u64,
    pub bytes: u64,
    pub dev_seams: u64,
    /// D1 Step3b-2: **device window count** -- number of seams that obtained a w0/w1 pair (moe_dev
    /// hook
    /// path). Single, necessary purpose: savable = host − ingpu is only meaningful for seams
    /// **with a device window**
    /// => the printer uses win_seams > 0 && ingpu_ns == 0 to flag a "suspicious zero", avoiding
    /// false reports on windowless paths.
    pub win_seams: u64,
    /// S9a-2: wall clock of the attn first half (hc_pre batch GEMM + indexer sync readback +
    /// per-token loop),
    /// recorded once per (block, layer) (calls == seams).
    pub front_ns: u64,
    /// S9a-2: wall clock of the serial per-token loop within it (~10 n_tok=1 launches per token:
    /// RoPE/
    /// SWA ring append/compression step/per-row attention + the `read_f32_at` sync readback of
    /// indexer emit)
    /// -- the top prefill suspect segment located by the block-width experiment.
    pub tok_ns: u64,
    /// S9a-2: wall clock of attn second half + ffn first half (from batch GEMM up to router GEMM).
    pub back_ns: u64,
    /// N1-S11a: "stateless row processing" segment within tokloop -- Q/V gather + RoPE + fp8/f16
    /// emulation +
    /// SWA ring kv_store (with contiguous pos all of it can be batched by seq group, launching
    /// n_tok=group width).
    pub tok_gf_ns: u64,
    /// N1-S11a: "recurrent state" segment within tokloop -- compressor/indexer comp_step
    /// (recurrent across tokens,
    /// the hard point for batching) + the sync D2H of indexer emit and host `indexer_allowed`.
    pub tok_comp_ns: u64,
    /// N1-S11a: "attention" segment within tokloop -- per-row attention_at + un-rope + scatter back
    /// to the batch.
    pub tok_attn_ns: u64,
    /// N1-S11a-3: wall clock of the two comp_step launches in the comp segment (the async kernel
    /// launches themselves).
    pub cs_step_ns: u64,
    /// N1-S11a-3: the `read_f32_at` sync D2H + host extend of indexer emit within the comp segment
    /// -- each emit blocks until the stream drains; top suspect.
    pub cs_rd_ns: u64,
    /// N1-S11a-3: host `indexer_allowed` lookup + `allowed.write` within the comp segment.
    pub cs_allow_ns: u64,
}

/// N1-S13a: main-card stream GPU segment counters (gated by `IG_PROF`) -- 9 events per layer
/// (layer entry / after hc segment / before tokloop / end of attn first half / after o_proj /
/// after hc_ffn segment /
/// after router GEMM / dev glue entry / after layer-tail add) cut 7 elapsed segments. Coarse
/// segments (S13a
/// first profile): `attn_pre` (front+tokloop) / `back` (o_proj..router GEMM) / `dev`
/// (main-card part of dev glue, including cross-card waits -- the main-card stream blocks at
/// gather on `wait ev_out` until all 8 cards
/// finish). Fine segments (S13a-2, subdivided after attributing attn_pre 64.5%/back 26.9%):
/// attn_pre = `hc` (hc_pre glue: rms_norm_slot+hc_attn_fn f32 GEMM+sinkhorn+
/// hc_mix+rms_norm) + `proj` (q8 GEMM chain of q_a/q_b/kv/comp/idx) + `tok`
/// (all kernels of tokloop Phase A/B/C); back = `oproj` (o_proj two-stage q8 GEMM+
/// hc_post inplace) + `hcffn` (rms+hc_ffn_fn f32 GEMM+sinkhorn+hc_mix+ffn_norm)
/// + `router` (router f32 GEMM). Complements the host launch wall clock of [`RouteEngineAcc`]
/// -- event elapsed is **GPU execution time on the stream**. The dev segment is read one layer
/// late: after the layer-tail add
/// there is no host sync, and it only completes after the next layer's route seam
/// (`route_ev.sync`) drains the main-card stream --
/// dev0 is recorded at the dev glue entry (after the read point), so at read time dev0/dev1 are
/// still the previous layer's
/// record timestamps. First layer dev≈0, last layer's dev segment is missed (1/calls each,
/// negligible).
#[derive(Default)]
pub struct GpuProfAcc {
    pub attn_pre_ns: u64,
    pub back_ns: u64,
    pub dev_ns: u64,
    /// S13a-2 fine segments: attn_pre split three ways.
    pub hc_ns: u64,
    pub proj_ns: u64,
    pub tok_ns: u64,
    /// S13a-2 fine segments: back split three ways.
    pub oproj_ns: u64,
    pub hcffn_ns: u64,
    pub router_ns: u64,
    pub calls: u64,
}

// S13a: `GpuProf` has moved to **per-owner** (attached at `OwnerStores.gpu_prof`, one independent
// event stream per owner/card; with multiple owners the events must land on their own device -- a
// process-wide singleton would make cross-device
// `elapsed` illegal and hang). Reading: see `gpu_prof_take_all`.

/// S13a: main-card stream GPU segment timing state (see [`GPU_PROF`]).
pub struct GpuProf {
    /// Layer entry (before attn first half timer starts).
    pub ev0: ig_kernels::XTimeEvent,
    /// End of hc segment (before attn projection GEMM chain timer starts).
    pub evA: ig_kernels::XTimeEvent,
    /// End of projection GEMM chain (before tokloop timer starts).
    pub evT: ig_kernels::XTimeEvent,
    /// End of attn first half (before back timer starts).
    pub ev1: ig_kernels::XTimeEvent,
    /// After o_proj (after the attn_post dump, before the hc_ffn segment timer starts).
    pub evC: ig_kernels::XTimeEvent,
    /// End of hc_ffn segment (after the ffn_pre dump, before router GEMM).
    pub evD: ig_kernels::XTimeEvent,
    /// After router GEMM (before route seam).
    pub ev2: ig_kernels::XTimeEvent,
    /// dev segment start = dev glue entry (recorded after the seam, later than the read point --
    /// does not overwrite the previous
    /// layer's dev segment start timestamp).
    pub dev0: ig_kernels::XTimeEvent,
    /// dev segment end = after the layer-tail add.
    pub dev1: ig_kernels::XTimeEvent,
    /// D1 Step3b-2: **window start** (after router GEMM = route seam start), **double-buffered**
    /// (slot = this window's index & 1). Written in this layer, **read in the next layer** => must
    /// be double-buffered, otherwise this layer's
    /// start would overwrite the previous layer's not-yet-read pair. The first Step3b version had
    /// exactly this bug: the read point was "this layer's w0 (already written)
    /// − previous layer's w1", reversed in stream order => `elapsed` was **negative**, saturated to
    /// 0 by `as u64`
    /// => `ingpu_avg` stuck at 0 across all four tiers (same family as rule 8 "be able to express
    /// the counterexample": negative values silently flattened).
    pub w0: [ig_kernels::XTimeEvent; 2],
    /// D1 Step3b-2: **window end** (dev glue entry, same point as `dev0`); slot same as `w0`.
    pub w1: [ig_kernels::XTimeEvent; 2],
    /// D1 Step3b-2: **monotonic window index** -- incremented after each `w0/w1` pair is recorded.
    /// Write slot =
    /// `win_slot(wseq)`, read previous window = `win_prev_slot(wseq)`. Uses a monotonic index
    /// rather than
    /// `il % 2`: when one forward contains multiple sub-blocks `il` resets and parity goes out of
    /// sync (`dev_armed`
    /// and `wseq` both advance continuously across blocks).
    pub wseq: u64,
    /// Previous layer's dev0 already recorded (cleared after read; non-dev-hook layers keep false
    /// and skip the dev segment).
    pub dev_armed: bool,
    pub acc: GpuProfAcc,
}

/// D1 Step3b-2: double-buffer slots for window `w0/w1` (pure function, guarded by a host unit test
/// -- see
/// `route_window_double_buffer_slots_never_alias`). `wseq` = current window index;
/// this window writes `wseq & 1`; the previous window (which must be intact **before** this
/// layer's start is written) reads `(wseq-1) & 1`.
fn win_slot(wseq: u64) -> usize {
    (wseq & 1) as usize
}
/// Slot of the previous window (used at the read point; by then `wseq` has been incremented by the
/// previous window's end).
fn win_prev_slot(wseq: u64) -> usize {
    (wseq.wrapping_sub(1) & 1) as usize
}

impl GpuProfAcc {
    /// Accumulate another owner's acc (used by `gpu_prof_take_all` for aggregation; one per owner).
    pub fn merge(&mut self, o: &GpuProfAcc) {
        self.attn_pre_ns += o.attn_pre_ns;
        self.back_ns += o.back_ns;
        self.dev_ns += o.dev_ns;
        self.hc_ns += o.hc_ns;
        self.proj_ns += o.proj_ns;
        self.tok_ns += o.tok_ns;
        self.oproj_ns += o.oproj_ns;
        self.hcffn_ns += o.hcffn_ns;
        self.router_ns += o.router_ns;
        self.calls += o.calls;
    }
}

/// S13a per-owner take-reset: returns the segment ledger of every owner that is **initialized and
/// has calls>0**.
/// Each owner's events are on its own device => both per-owner detail (structural gate: whether
/// dense is evenly split)
/// and the aggregate (`gpu_prof_take`) can be derived from it.
pub fn gpu_prof_take_all() -> Vec<(u32, GpuProfAcc)> {
    let mut out = Vec::new();
    for (id, store) in super::owner_ctx::initialized_owner_stores() {
        let mut g = store.gpu_prof.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = g.as_mut() {
            let a = std::mem::take(&mut p.acc);
            if a.calls > 0 {
                out.push((id, a));
            }
        }
    }
    out
}

impl TailProfAcc {
    /// Accumulate another owner's step-tail acc (same as `GpuProfAcc::merge`).
    pub fn merge(&mut self, o: &TailProfAcc) {
        self.gather_ns += o.gather_ns;
        self.norm_ns += o.norm_ns;
        self.lm_ns += o.lm_ns;
        self.read_ns += o.read_ns;
        self.calls += o.calls;
    }
}

/// O1 per-owner take-reset (same as `gpu_prof_take_all`).
pub fn tail_prof_take_all() -> Vec<(u32, TailProfAcc)> {
    let mut out = Vec::new();
    for (id, store) in super::owner_ctx::initialized_owner_stores() {
        let mut g = store.tail_prof.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = g.as_mut() {
            let a = std::mem::take(&mut p.acc);
            if a.calls > 0 {
                out.push((id, a));
            }
        }
    }
    out
}

/// `IG_PROF` gate (ig-engine side; same semantics as `inferground_engine::prof::enabled`;
/// ig-engine does not depend on the engine crate).
fn gpu_prof_enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var_os("IG_PROF").is_some_and(|v| v != "0" && !v.is_empty()))
}

/// Round-four ffn measurement, default OFF: read the S13a-2 seats on the
/// DEVICE-ROUTE lane too. The read block below is gated on `!dev_route` because
/// that lane carries no host seam (the route `D2H` + sync) before the read, so
/// `cudaEventElapsedTime` would be asked for a pending event; with this switch
/// armed the recorder drains `ev2` once per layer and then reads, which is an
/// instrument-only cost (one `cudaEventSynchronize` per layer, IG_PROF gated).
/// Unset/0 keeps the shipped lane byte for byte: no clock read, no sync, no
/// print.
fn gpu_prof_dev_route_enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| {
        std::env::var_os("IG_PROF_DEV_ROUTE").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

/// Guard wrapper for [`GPU_PROF`]: Deref goes straight to [`GpuProf`] (the inner `Option` is
/// already Some after lazy allocation in [`gpu_prof`],
/// so call sites `g.ev0.record()` need not unwrap another Option layer).
pub struct GpuProfGuard(std::sync::MutexGuard<'static, Option<GpuProf>>);
impl std::ops::Deref for GpuProfGuard {
    type Target = GpuProf;
    fn deref(&self) -> &GpuProf {
        self.0.as_ref().expect("gpu_prof guard: GpuProf inited")
    }
}
impl std::ops::DerefMut for GpuProfGuard {
    fn deref_mut(&mut self) -> &mut GpuProf {
        self.0.as_mut().expect("gpu_prof guard: GpuProf inited")
    }
}

/// Lock [`GPU_PROF`] and lazily allocate (once at the first layer; the init records of the 9
/// events land on
/// the empty stream at model entry, so the first layer's seam reading dev≈0 is harmless).
fn gpu_prof() -> std::result::Result<GpuProfGuard, String> {
    let mut g = super::owner_ctx::owner_stores()
        .gpu_prof
        .lock()
        .map_err(|_| "GPU_PROF poisoned".to_string())?;
    if g.is_none() {
        let p = GpuProf {
            ev0: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu ev0: {}", e.0))?,
            evA: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu evA: {}", e.0))?,
            evT: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu evT: {}", e.0))?,
            ev1: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu ev1: {}", e.0))?,
            evC: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu evC: {}", e.0))?,
            evD: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu evD: {}", e.0))?,
            ev2: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu ev2: {}", e.0))?,
            dev0: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu dev0: {}", e.0))?,
            dev1: ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu dev1: {}", e.0))?,
            w0: [
                ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu w0a: {}", e.0))?,
                ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu w0b: {}", e.0))?,
            ],
            w1: [
                ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu w1a: {}", e.0))?,
                ig_kernels::XTimeEvent::new().map_err(|e| format!("gpu w1b: {}", e.0))?,
            ],
            wseq: 0,
            dev_armed: false,
            acc: GpuProfAcc::default(),
        };
        for (name, ev) in [
            ("ev0", &p.ev0),
            ("evA", &p.evA),
            ("evT", &p.evT),
            ("ev1", &p.ev1),
            ("evC", &p.evC),
            ("evD", &p.evD),
            ("ev2", &p.ev2),
            ("dev0", &p.dev0),
            ("dev1", &p.dev1),
            ("w0a", &p.w0[0]),
            ("w0b", &p.w0[1]),
            ("w1a", &p.w1[0]),
            ("w1b", &p.w1[1]),
        ] {
            ev.record()
                .map_err(|e| format!("gpu {name} init record: {}", e.0))?;
        }
        *g = Some(p);
    }
    Ok(GpuProfGuard(g))
}

/// O1: attribution of the uninstrumented step-tail region (gated by `IG_PROF`) -- four GPU
/// segments of the output head outside the layer loop
/// (gather+gates / output_norm / lm_head / argmax+readback). GpuProf covers the layer body;
/// the step tail (c16 profile ~120ms/step, 31.6% of TPOT, the largest single bucket) previously had
/// zero events -- this fills that in.
/// Pure measurement, zero behavior change (the one exception on the O line that may be done
/// directly); fixes after attribution go through O-1/O-2/O-3.
#[derive(Default)]
pub struct TailProfAcc {
    /// t0..t1: stream-row gather (copy_d2d / rms_norm_slot) + hc_head gates
    /// (fn_w matmul + pre D2H + sigmoid coefs + hc_mix).
    pub gather_ns: u64,
    /// t1..t2: output_norm.
    pub norm_ns: u64,
    /// t2..t3: lm_head GEMM (the bulk of head_logits).
    pub lm_ns: u64,
    /// t3..t4: argmax + sync + on-demand logits readback (the readback-free path does only a small
    /// D2H).
    pub read_ns: u64,
    /// (P2-1 tail) host-clock wall of the batch capture section
    /// (`dspark_capture_batch`), which sits BEFORE the output head and is not
    /// covered by the ev0..ev4 chain. Measurement only.
    pub capture_ns: u64,
    pub calls: u64,
}

// O1: `TailProf` has moved to **per-owner** (attached at `OwnerStores.tail_prof`, same as
// `GpuProf`).

/// O1: step-tail GPU segment timing state (see [`TAIL_PROF`]).
pub struct TailProf {
    /// output head entry (before gather timer starts).
    pub ev0: ig_kernels::XTimeEvent,
    /// End of hc_head gates (before output_norm timer starts).
    pub ev1: ig_kernels::XTimeEvent,
    /// End of output_norm (before lm_head timer starts).
    pub ev2: ig_kernels::XTimeEvent,
    /// End of lm_head (before read segment timer starts).
    pub ev3: ig_kernels::XTimeEvent,
    /// End of argmax/readback (before reading -- the read segment includes a sync, so all events
    /// have drained, no garbage values).
    pub ev4: ig_kernels::XTimeEvent,
    pub acc: TailProfAcc,
}

/// Guard wrapper for [`TAIL_PROF`] (Deref goes straight to [`TailProf`], same as
/// [`GpuProfGuard`]).
pub struct TailProfGuard(std::sync::MutexGuard<'static, Option<TailProf>>);
impl std::ops::Deref for TailProfGuard {
    type Target = TailProf;
    fn deref(&self) -> &TailProf {
        self.0.as_ref().expect("tail prof guard: TailProf inited")
    }
}
impl std::ops::DerefMut for TailProfGuard {
    fn deref_mut(&mut self) -> &mut TailProf {
        self.0.as_mut().expect("tail prof guard: TailProf inited")
    }
}

/// Lock [`TAIL_PROF`] and lazily allocate (once at the first output head; the init records of the
/// 5 events land on
/// the empty stream at model entry, so the first step reading ev0≈0 is harmless -- same as
/// [`gpu_prof`]).
/// (P2-1 tail) accumulate the host-clock wall of the batch capture section into
/// the tail accumulator. Measurement only; the call site gates it on the same
/// IG_PROF switch the rest of the tail profiler uses, so the default path pays
/// nothing but the timer read.
pub fn tail_prof_add_capture_ns(ns: u64) {
    if let Ok(mut g) = super::owner_ctx::owner_stores().tail_prof.lock() {
        if let Some(p) = g.as_mut() {
            p.acc.capture_ns = p.acc.capture_ns.saturating_add(ns);
        }
    }
}

/* ---- SO-5 T2: host-phase timers of the whole-step graph lane ----
 *
 * `step_ns - graph_ns` (the SO-5 wall gap) is host time spent inside the step
 * window. For the batch graph lane the pre-graph half of that window
 * (`head_gap` = step_in -> the first node of the recorded body) is the host
 * prefix `forward_dp_batch_ep_graph` runs outside the region:
 *
 *   prologue   preflight + phase_prologue (device budget, paged_kv_ensure,
 *              fmha runner, rt extraction, RowPlan/unit packing) plus the
 *              post-prologue shape/comp checks;
 *   block      block_prologue (token/slot H2D, hc slot rebuild, comp5b upload,
 *              the 43-layer FMHA page-table prewrites with their 43 stream
 *              syncs and 172 H2D);
 *   desc       the 43-layer descriptor blob build + upload loop;
 *   launch     the o-projection/epoch/cache-lookup neighbours plus the
 *              `cudaGraphLaunch` itself. SO-5 T2 splits this bracket four ways
 *              (oproj / gate+key+lookup / graph launch / first launch after
 *              instantiate) because the measured 1.34 ms/step was far above
 *              the "async launch" assumption and the split names the part.
 *
 * Measurement only. Every mark brackets host code that runs OUTSIDE the
 * recorded region, so no numerics, no graph node and no graph key change (the
 * key never reads any of this). Armed by IG_PROF (=1), or independently by
 * IG_HEAD_TIMERS=1 (so the launch split can be measured with the profiler's
 * stamp nodes removed from the graph): with both gates unset every mark is a
 * bool test, nothing is accumulated and nothing prints. No allocation is added
 * to the step loop.
 */
static SO5_PROLOGUE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_BLOCK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_DESC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_LAUNCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_OPROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_GATE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_LOOKUP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_GL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_GL_FIRST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_GRAPH_NODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_PREFETCH_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_PREFETCH_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_CAPTURE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SO5_CAPTURE_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// SO-5 T2: the SO5 timers are armed by the profiler gate (historical E1
/// behaviour) or independently by `IG_HEAD_TIMERS=1`. The independent gate is
/// what lets a lease compare `cudaGraphLaunch` host cost with and without the
/// profiler's graph nodes (the IG_PROF=0 release-path number) without changing
/// any other switch.
pub fn head_timers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_HEAD_TIMERS").is_ok_and(|v| v == "1"))
}

fn so5_armed() -> bool {
    gpu_prof_enabled() || head_timers()
}

/// SO-5 T2: ns elapsed since the previous mark, re-arming the mark for the next
/// phase. Returns 0 while the timers are disarmed, so the default path pays one
/// bool test per phase boundary and nothing else.
fn so5_mark(t: &mut Option<std::time::Instant>) -> u64 {
    match t.as_mut() {
        Some(i) => {
            let ns = i.elapsed().as_nanos() as u64;
            *i = std::time::Instant::now();
            ns
        }
        None => 0,
    }
}

/// SO-5 T2: the batch graph lane's host-phase accumulators. `launch` is the
/// outer bracket (oproj + gate + lookup + graph launch); the inner fields split
/// it so a lease can name the blocking part instead of guessing.
#[derive(Default, Clone, Copy)]
pub struct So5PhaseNs {
    pub prologue: u64,
    pub block: u64,
    pub desc: u64,
    pub launch: u64,
    pub oproj: u64,
    pub gate: u64,
    pub lookup: u64,
    pub graph_launch: u64,
    pub first_launch: u64,
    pub launches: u64,
    pub graph_nodes: u64,
    pub prefetch_hits: u64,
    pub prefetch_misses: u64,
    pub steps: u64,
    pub capture_ns: u64,
    pub capture_steps: u64,
}

/// SO-5 T2: take and reset the host-phase accumulators of the batch graph lane.
/// The capture step's one-off recording body is carried apart from the phases
/// so it can never be read as a per-step cost.
pub fn so5_phase_take_ns() -> So5PhaseNs {
    use std::sync::atomic::Ordering::Relaxed;
    So5PhaseNs {
        prologue: SO5_PROLOGUE_NS.swap(0, Relaxed),
        block: SO5_BLOCK_NS.swap(0, Relaxed),
        desc: SO5_DESC_NS.swap(0, Relaxed),
        launch: SO5_LAUNCH_NS.swap(0, Relaxed),
        oproj: SO5_OPROJ_NS.swap(0, Relaxed),
        gate: SO5_GATE_NS.swap(0, Relaxed),
        lookup: SO5_LOOKUP_NS.swap(0, Relaxed),
        graph_launch: SO5_GL_NS.swap(0, Relaxed),
        first_launch: SO5_GL_FIRST_NS.swap(0, Relaxed),
        launches: SO5_LAUNCHES.swap(0, Relaxed),
        graph_nodes: SO5_GRAPH_NODES.swap(0, Relaxed),
        prefetch_hits: SO5_PREFETCH_HITS.swap(0, Relaxed),
        prefetch_misses: SO5_PREFETCH_MISSES.swap(0, Relaxed),
        steps: SO5_STEPS.swap(0, Relaxed),
        capture_ns: SO5_CAPTURE_NS.swap(0, Relaxed),
        capture_steps: SO5_CAPTURE_STEPS.swap(0, Relaxed),
    }
}

/// SO-5 T2: print the batch graph lane's host phases once, at the end of a
/// decode run (IG_PROF or IG_HEAD_TIMERS gated). `sum` is the steady-state
/// pre-graph prefix the lease measures as `head_gap`. The launch line splits
/// the measured bracket four ways; the values are also appended to the caller's
/// prof file (`IG_EP_PROF_OUT`) as `so5_*` keys.
pub fn so5_phase_flush() {
    if !so5_armed() {
        return;
    }
    let p = so5_phase_take_ns();
    let sum = p.prologue + p.block + p.desc + p.launch;
    let per_step = |ns: u64| -> f64 {
        if p.steps == 0 {
            0.0
        } else {
            ns as f64 / p.steps as f64 / 1e6
        }
    };
    let p_ms = per_step(p.prologue);
    let b_ms = per_step(p.block);
    let d_ms = per_step(p.desc);
    let l_ms = per_step(p.launch);
    let s_ms = per_step(sum);
    let o_ms = per_step(p.oproj);
    let g_ms = per_step(p.gate);
    let k_ms = per_step(p.lookup);
    let gl_ms = per_step(p.graph_launch);
    let fl_ms = per_step(p.first_launch);
    let launch_calls = p.launches;
    let steady_gl_ms = if p.steps > 0 {
        p.graph_launch.saturating_sub(p.first_launch) as f64 / p.steps as f64 / 1e6
    } else {
        0.0
    };
    eprintln!(
        "ds: SO5_PHASE_NS prologue={} block={} desc={} launch={} sum={sum} steps={} capture_steps={} capture_ns={}",
        p.prologue, p.block, p.desc, p.launch, p.steps, p.capture_steps, p.capture_ns
    );
    eprintln!(
        "ds: SO5_PHASE_MS_PER_STEP prologue={p_ms:.6} block={b_ms:.6} desc={d_ms:.6} launch={l_ms:.6} sum={s_ms:.6} steps={}",
        p.steps
    );
    eprintln!(
        "ds: SO5_LAUNCH_NS oproj={} gate={} lookup={} graph_launch={} first_launch={} launches={launch_calls} graph_nodes={} prefetch_hits={} prefetch_misses={}",
        p.oproj, p.gate, p.lookup, p.graph_launch, p.first_launch, p.graph_nodes, p.prefetch_hits,
        p.prefetch_misses
    );
    eprintln!(
        "ds: SO5_LAUNCH_MS_PER_STEP oproj={o_ms:.6} gate={g_ms:.6} lookup={k_ms:.6} graph_launch={gl_ms:.6} graph_launch_steady={steady_gl_ms:.6} launch_outer={l_ms:.6} first_launch_total={fl_ms:.6} steps={}",
        p.steps
    );
    if let Ok(path) = std::env::var("IG_EP_PROF_OUT") {
        use std::io::Write as _;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
        {
            let keys = format!(
                "so5_prologue_ns={}\nso5_block_ns={}\nso5_desc_ns={}\nso5_launch_ns={}\nso5_sum_ns={}\nso5_steps={}\nso5_capture_ns={}\nso5_capture_steps={}\nso5_prologue_ms_per_step={p_ms:.6}\nso5_block_ms_per_step={b_ms:.6}\nso5_desc_ms_per_step={d_ms:.6}\nso5_launch_ms_per_step={l_ms:.6}\nso5_sum_ms_per_step={s_ms:.6}\nso5_oproj_ms_per_step={o_ms:.6}\nso5_gate_ms_per_step={g_ms:.6}\nso5_lookup_ms_per_step={k_ms:.6}\nso5_graph_launch_ms_per_step={gl_ms:.6}\nso5_graph_launch_steady_ms_per_step={steady_gl_ms:.6}\nso5_first_launch_total_ms={fl_ms:.6}\nso5_launches={launch_calls}\nso5_graph_nodes={}\nso5_prefetch_hits={}\nso5_prefetch_misses={}\n",
                p.prologue, p.block, p.desc, p.launch, sum, p.steps, p.capture_ns,
                p.capture_steps, p.graph_nodes, p.prefetch_hits, p.prefetch_misses
            );
            let _ = f.write_all(keys.as_bytes());
        }
    }
}

fn tail_prof() -> std::result::Result<TailProfGuard, String> {
    // IG_PROF gate: the change that added this probe documented the gate but did not check it, so
    // the legs without IG_PROF (tf/gen/batch/full) were instrumented too and all ten crashed on an
    // unsynchronized ev4 read (fixed in tail_prof_read_done). Gated as gpu_prof: zero cost off PROF.
    if !gpu_prof_enabled() {
        return Err("tail prof disabled (IG_PROF not set)".to_string());
    }
    let mut g = super::owner_ctx::owner_stores()
        .tail_prof
        .lock()
        .map_err(|_| "TAIL_PROF poisoned".to_string())?;
    if g.is_none() {
        let p = TailProf {
            ev0: ig_kernels::XTimeEvent::new().map_err(|e| format!("tail ev0: {}", e.0))?,
            ev1: ig_kernels::XTimeEvent::new().map_err(|e| format!("tail ev1: {}", e.0))?,
            ev2: ig_kernels::XTimeEvent::new().map_err(|e| format!("tail ev2: {}", e.0))?,
            ev3: ig_kernels::XTimeEvent::new().map_err(|e| format!("tail ev3: {}", e.0))?,
            ev4: ig_kernels::XTimeEvent::new().map_err(|e| format!("tail ev4: {}", e.0))?,
            acc: TailProfAcc::default(),
        };
        for (name, ev) in [
            ("ev0", &p.ev0),
            ("ev1", &p.ev1),
            ("ev2", &p.ev2),
            ("ev3", &p.ev3),
            ("ev4", &p.ev4),
        ] {
            ev.record()
                .map_err(|e| format!("tail {name} init record: {}", e.0))?;
        }
        *g = Some(p);
    }
    Ok(TailProfGuard(g))
}

/// Step-tail read (called after the read-segment sync; same-stream FIFO, so once ev4 drains all
/// four segments are done). Host
/// step bookkeeping (sampling/pos advance/KV ring/dense emit bookkeeping) is a wall-clock segment
/// and is not counted in the first version -- the attribution
/// focus is the four GPU segments; if bookkeeping turns out significant, it will later be folded
/// into an RouteEngineAcc extension.
pub(super) fn tail_prof_take(tp: &mut TailProfGuard) -> Result {
    let gather = tp.ev1.elapsed(&tp.ev0)?;
    let norm = tp.ev2.elapsed(&tp.ev1)?;
    let lm = tp.ev3.elapsed(&tp.ev2)?;
    let read = tp.ev4.elapsed(&tp.ev3)?;
    tp.acc.gather_ns = tp.acc.gather_ns.saturating_add((gather * 1000.0) as u64);
    tp.acc.norm_ns = tp.acc.norm_ns.saturating_add((norm * 1000.0) as u64);
    tp.acc.lm_ns = tp.acc.lm_ns.saturating_add((lm * 1000.0) as u64);
    tp.acc.read_ns = tp.acc.read_ns.saturating_add((read * 1000.0) as u64);
    tp.acc.calls += 1;
    Ok(())
}

/// Read-segment wrap-up: ev4 record + read (argmax/readback includes a sync, events already
/// drained).
pub(super) fn tail_prof_read_done(tp: &mut TailProfGuard) -> Result {
    tp.ev4.record()?;
    // ev4 is enqueued only **after** the read section syncs: record is asynchronous, so ev4 must
    // drain before it is read (cudaEventElapsedTime on an unfinished event returns cudaError 600
    // NOT_READY, the k25d ten-leg crash at the first output head that this probe introduced; GpuProf
    // reads after the route-seam sync and never hit it). The sync costs about nothing (stream empty).
    tp.ev4.synchronize()?;
    tail_prof_take(tp)
}

/* ---- P0b: single-sequence token attribution (IG_PROF + token_prof_arm) ----
 *
 * The batch lane takes GpuProf at the host route seam; the single-sequence
 * lane (eval_dsv4_layer -> dsv4_ffn_half_hooked) has no such seam, so it stamps
 * 8 points per layer into a device timestamp pool instead (one 1-thread kernel
 * per point, writing %globaltimer). Every decode token takes the whole pool
 * once, right after the logits readback has drained the stream: the D2H
 * readback of the small pool then adds no synchronization point, and under the
 * A2.10 whole-step graph capture each stamp launch becomes a graph node that
 * re-stamps on every replay (cudaEventRecord does not: measured 2026-10-06,
 * the graph node count is unchanged with event records, and the first take
 * afterwards surfaced a stale cudaErrorInvalidValue as a spurious rms_norm
 * launch failure).
 * Segments (7 + 1 dense fallback), point map:
 *   A0 layer entry | A1 before tokloop | A2 after tokloop | A3 before ffn half
 *   A4 after ffn half | B1 before the MoE hook | B2 after the shared expert
 *   B3 after the MoE hook
 *   0 attn_front A0->A1  hc_pre + q/kv projections + rope prep
 *   1 kv_attn    A1->A2  SWA ring append + compressor/indexer + per-row MLA
 *   2 attn_tail  A2->A3  un-rope + grouped o_proj + hc_post
 *   3 ffn_pre    A3->B1  hc_ffn gates + router GEMM + device route
 *   4 ep_issue   B1->B2  dispatch issue + shared expert (overlap window)
 *   5 ep_wait    B2->B3  device hook: cross-rank wait + routed experts + combine
 *   6 ffn_tail   B3->A4  routed/shared add + hc_post
 *   7 dense_ffn  A3->A4  layers without a MoE hook (points 5..7 absent)
 *
 * W-ING-1 EP-wait diagnosis (points 8..14, recorded only when IG_PROF_EP=1).
 * For a MoE-hook layer they split segment 5 ep_wait into four additive windows
 * on the default stream and measure the two transport kernels that run on the
 * DeepEP side stream:
 *   8  ep_disp_wait  B2->S8   post-callback entry to dispatch data ready
 *   9  ep_expert     S8->S9   unpack/remap + routed experts + rowout pack
 *   10 ep_comb_wait  S9->S10  rowout event + combine launch + combine ready
 *   11 ep_tail       S10->B3  final combine unpack
 *   12/13 dispatch kernel start/end on the side stream (not additive)
 *   14/15 combine kernel start/end on the side stream (not additive)
 */
pub const TOK_PROF_POINTS: usize = 16;
pub const TOK_PROF_SEGS: usize = 12;
pub const TOK_PROF_SEG_NAMES: [&str; TOK_PROF_SEGS] = [
    "attn_front",
    "kv_attn",
    "attn_tail",
    "ffn_pre",
    "ep_issue",
    "ep_wait",
    "ffn_tail",
    "dense_ffn",
    "ep_disp_wait",
    "ep_expert",
    "ep_comb_wait",
    "ep_tail",
];
/// EP sub-stamp point indices (see the block comment above).
pub const TOK_PROF_EP_DISP_READY: usize = 8;
pub const TOK_PROF_EP_EXPERT_DONE: usize = 9;
pub const TOK_PROF_EP_COMB_DONE: usize = 10;
pub const TOK_PROF_EP_DISP_KERN_IN: usize = 11;
pub const TOK_PROF_EP_DISP_KERN_OUT: usize = 12;
pub const TOK_PROF_EP_COMB_KERN_IN: usize = 13;
pub const TOK_PROF_EP_COMB_KERN_OUT: usize = 14;
/// Number of the twelve segments that partition the step: the four EP
/// sub-windows refine ep_wait, so they must not be added to seg_sum.
pub const TOK_PROF_SEGS_TOP: usize = 8;

/// Stage-2 parity P0 (b) (measurement only, IG_PROF_LAYERS gated): the three
/// per-layer gaps the eight top segments do not cover. They are DERIVED from
/// the stamps the pool already carries (A0/A4 plus the two envelopes), so no
/// device node is added, no launch changes and the default path stays
/// bit-identical. Together with the eight top segments they partition the whole
/// forward:
///   head_gap  step_in -> A0[0]     pre-layer head (embedding / host work)
///   layer_gap A4[i]   -> A0[i+1]   inter-layer gap (i < layers-1)
///   tail_gap  A4[L-1] -> step_out  final norm + head + logits readback
/// A gap is only accumulated when both of its stamps exist, so a missing stamp
/// leaves the span unattributed instead of inventing time.
pub const TOK_PROF_GAPS: usize = 3;
pub const TOK_PROF_GAP_LAYER: usize = 0;
pub const TOK_PROF_GAP_HEAD: usize = 1;
pub const TOK_PROF_GAP_TAIL: usize = 2;
pub const TOK_PROF_GAP_NAMES: [&str; TOK_PROF_GAPS] = ["layer_gap", "head_gap", "tail_gap"];
/// Bit per gap inside the `gap_valid` provenance column: bit k is set on a layer
/// when that gap was derived from a PRESENT stamp pair in at least one take. This
/// is the static witness that the gap columns are stamp differences and NOT a
/// residual ("step minus the named segments"): a residual definition has no
/// stamp precondition to report, and it would stay non-zero even when a stamp is
/// missing. Expected per-layer pattern: layer 0 -> HEAD|LAYER, layers 1..L-2 ->
/// LAYER, layer L-1 -> TAIL.
pub const TOK_PROF_GAP_BIT_LAYER: u64 = 1 << 0;
pub const TOK_PROF_GAP_BIT_HEAD: u64 = 1 << 1;
pub const TOK_PROF_GAP_BIT_TAIL: u64 = 1 << 2;

/// (b) raw-stamp dump (measurement only, IG_PROF_LAYERS gated): the first
/// IG_PROF_RAW_STEPS takes copy the WHOLE stamp pool so the boundary spans can be
/// re-derived offline instead of trusted. This is what decides whether the
/// missing share sits in the boundary spans at all, whether those spans are
/// NEGATIVE (overlapping stamps, which `saturating_sub` would hide) or whether
/// the envelope ends are not adjacent to the layer windows. Long format
/// (take/key/value) keeps the file small: (2 + layers*16) rows per take.
pub const TOK_PROF_RAW_STEPS_DEFAULT: usize = 8;

/// Armed flag: keeps `token_prof_mark` a plain atomic read when the pool is
/// not in use (the default path pays nothing).
static TOK_PROF_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// One take of the pool: ns per segment plus layer counters for this token.
#[derive(Default, Clone, Copy)]
pub struct TokProfTake {
    pub seg_ns: [u64; TOK_PROF_SEGS],
    pub layers: u64,
    pub dense_layers: u64,
    pub missed: u64,
    /// Device time between the graph-body envelope events (0 in the eager lane).
    pub graph_ns: u64,
    /// Stream time of the whole forward, graph launch and out-of-graph head
    /// included (0 only if the envelope was never recorded).
    pub step_ns: u64,
    /// True when this take belongs to the step that performed the capture.
    pub captured: bool,
    /// IG_ATTN_AUX_STREAM=1 only: the per-take sums of the three aux stamp
    /// pairs' kernel groups plus the three gaps and the tail (see
    /// TOK_PROF_AUX_SPAN_NAMES). All zero when the switch is off, because the
    /// pool is not allocated and no stamp is launched.
    pub aux: [u64; TOK_PROF_AUX_SPANS],
}

/// Per-layer detail of one take (W-ING-1 EP-wait diagnosis): the same twelve
/// additive segments plus the two side-stream transport kernel spans. The kernel
/// spans lie inside ep_disp_wait/ep_comb_wait, so they are NOT additive with
/// them; the detail exists to attribute the waits to transport vs residual.
#[derive(Default, Clone, Copy)]
pub struct TokProfLayer {
    pub segs: [u64; TOK_PROF_SEGS],
    pub disp_kern_ns: u64,
    pub comb_kern_ns: u64,
    /// Raw %globaltimer stamps of this layer (the pool slots). Absolute and on
    /// the GPU global clock, so the same layer's stamps are comparable across
    /// the world: that is what the W-ING-1 cross-rank alignment reads.
    pub raw: [u64; TOK_PROF_POINTS],
    pub valid: bool,
}

/// Number of envelope slots appended after the per-point pool.
const TOK_PROF_SPANS: usize = 4;
/// Envelope slot order inside the stamp pool: whole-forward begin/end, then
/// graph-body begin/end.
const TOK_PROF_SPAN_STEP_IN: usize = 0;
const TOK_PROF_SPAN_STEP_OUT: usize = 1;
const TOK_PROF_SPAN_GRAPH_IN: usize = 2;
const TOK_PROF_SPAN_GRAPH_OUT: usize = 3;

/// Device timestamp pool + per-layer recorded-point bitmask (see the block
/// comment). Each mark launches a 1-thread stamp kernel writing %globaltimer at
/// its slot: a stream-ordered node, so in the eager lane it measures stream time
/// directly and under CUDA graph capture it becomes a graph node re-stamped on
/// every replay. The capture step's point mask is kept sticky for the
/// replay-only steps (the host marks never run again), and four extra slots
/// bracket the graph body (device work) and the whole forward (stream time,
/// graph launch and the out-of-graph head included).
pub struct TokProf {
    stamp: ig_kernels::DeviceBuf,
    mask: Vec<u16>,
    /// Capture-step point mask, reused by every replay-only take.
    sticky: Vec<u16>,
    /// Set once a step captured a graph; switches the take to sticky.
    graph_mode: bool,
    /// True for the take of the step that performed the capture (its
    /// whole-forward envelope carries the host capture cost).
    captured_step: bool,
    layers: usize,
    armed: bool,
    /// IG_PROF_LAYERS gated: per-layer accumulated segment ns plus the number of
    /// takes that covered the layer, so the rank-skew analysis can read a
    /// per-layer distribution instead of only the per-token totals. Both vectors
    /// stay empty and untouched when the env var is unset.
    layer_dump: bool,
    layer_sum: Vec<[u64; TOK_PROF_SEGS]>,
    layer_steps: Vec<u64>,
    /// Stage-2 parity P0 (measurement only, IG_PROF_LAYERS gated): per-layer
    /// accumulated device spans of the two collective kernels (dispatch and
    /// combine), read from the same EP sub-stamps the single-sequence .layers
    /// table uses, so the BATCH lane per-layer table carries them too (audit
    /// item M-2). Empty and untouched when the gate is unset.
    layer_disp_kern: Vec<u64>,
    layer_comb_kern: Vec<u64>,
    /// (b) derived per-layer gaps [inter-layer, head, tail] (see
    /// TOK_PROF_GAPS). Empty and untouched when IG_PROF_LAYERS is unset.
    layer_gaps: Vec<[u64; TOK_PROF_GAPS]>,
    /// (b) per-layer bitmask of the gaps that were derived from present stamp
    /// pairs (TOK_PROF_GAP_BIT_*): the provenance witness that separates a stamp
    /// difference from a residual without trusting the value alone.
    layer_gap_valid: Vec<u64>,
    /// (b) raw-stamp dump: the first `layer_raw_cap` takes of the stamp pool as
    /// (take index, step_in, step_out, pool). Empty unless the layer dump is on.
    layer_raw: Vec<(u64, u64, u64, u64, Vec<u64>)>,
    layer_raw_cap: usize,
    /// Long-context attribution (measurement only, default off): per-layer
    /// device accumulator [4] u64 published by the compaction kernel (scanned
    /// rows, candidate rows, kernel ns, launches) plus the host-side row count
    /// of every layer's page-row prewrite (the kernel does not run on unmasked
    /// layers, so their candidate width must come from the host). All three
    /// vectors stay empty and no device buffer is allocated when the env gate
    /// is unset, so the default path is untouched.
    ctr: Option<ig_kernels::DeviceBuf>,
    ctr_sum: Vec<[u64; 4]>,
    /// Per unmasked layer: [candidate page rows, compressed rows, host readback
    /// ns]. The third slot carries the eager lane's per-layer mask readback
    /// (D2H of the device indexer mask, the shipped default's long-context
    /// prewrite cost); it is 0 on the graph lane, where the mask stays on the
    /// device.
    host_rows: Vec<[u64; 3]>,
    /// IG_ATTN_AUX_STREAM=1 only (the same default-off switch, no second gate):
    /// the six aux stamp slots per layer. The stamps are 1-thread %globaltimer
    /// kernels like the point pool, issued on whichever stream the aux block's
    /// launches went to, so their differences are stream time of the three
    /// groups. None (and no allocation, no launch) when the switch is off.
    aux: Option<ig_kernels::DeviceBuf>,
    /// Per-layer accumulated aux spans (TOK_PROF_AUX_SPANS): the three kernel
    /// groups plus lead-in / two gaps / tail, sums over every take. Empty when
    /// the switch is off.
    layer_aux_sum: Vec<[u64; TOK_PROF_AUX_SPANS]>,
}

/// Arm the pool for a decode phase over `layers` layers. Allocates the device
/// stamp pool once and zeroes it (an unstamped slot stays 0, which the mask
/// logic never reads).
pub fn token_prof_arm(layers: usize) -> Result<()> {
    if layers == 0 {
        return Err("token_prof_arm: layers must be > 0".into());
    }
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    if g.as_ref().is_none_or(|p| p.layers != layers) {
        let slots = layers * TOK_PROF_POINTS + TOK_PROF_SPANS;
        let stamp = ig_kernels::DeviceBuf::alloc(slots * 8)
            .map_err(|e| format!("tok stamp alloc: {}", e.0))?;
        *g = Some(TokProf {
            stamp,
            mask: vec![0u16; layers],
            sticky: vec![0u16; layers],
            graph_mode: false,
            captured_step: false,
            layers,
            armed: false,
            layer_dump: false,
            layer_sum: Vec::new(),
            layer_steps: Vec::new(),
            layer_gaps: Vec::new(),
            layer_gap_valid: Vec::new(),
            layer_raw: Vec::new(),
            layer_raw_cap: 0,
            layer_disp_kern: Vec::new(),
            layer_comb_kern: Vec::new(),
            ctr: None,
            ctr_sum: Vec::new(),
            host_rows: Vec::new(),
            aux: None,
            layer_aux_sum: Vec::new(),
        });
    }
    let p = g.as_mut().expect("tok_prof inited");
    let slots = layers * TOK_PROF_POINTS + TOK_PROF_SPANS;
    p.stamp
        .write(0, &vec![0u8; slots * 8])
        .map_err(|e| format!("tok stamp clear: {}", e.0))?;
    for m in p.mask.iter_mut() {
        *m = 0;
    }
    for m in p.sticky.iter_mut() {
        *m = 0;
    }
    p.graph_mode = false;
    p.captured_step = false;
    // IG_ATTN_AUX_STREAM=1 (same switch as the split, no second gate): the six
    // aux stamp slots per layer. Allocated here, before any capture, so the
    // stamp launches inside the captured span only write into an existing
    // buffer. Unarmed: no buffer, no launch, byte-identical off path.
    if attn_aux_on() {
        let mut aux = ig_kernels::DeviceBuf::alloc(layers * TOK_PROF_AUX_POINTS * 8)
            .map_err(|e| format!("tok aux stamp alloc: {}", e.0))?;
        aux.write(0, &vec![0u8; layers * TOK_PROF_AUX_POINTS * 8])
            .map_err(|e| format!("tok aux stamp clear: {}", e.0))?;
        p.aux = Some(aux);
        p.layer_aux_sum = vec![[0u64; TOK_PROF_AUX_SPANS]; layers];
    } else {
        p.aux = None;
        p.layer_aux_sum = Vec::new();
    }
    // IG_PROF_LAYERS=<path>: keep the per-layer accumulator. Unset (default)
    // leaves the two vectors empty so token_prof_take stays on its old path.
    p.layer_dump = std::env::var_os("IG_PROF_LAYERS").is_some_and(|v| !v.is_empty());
    if p.layer_dump {
        p.layer_sum = vec![[0u64; TOK_PROF_SEGS]; layers];
        p.layer_steps = vec![0u64; layers];
        p.layer_disp_kern = vec![0u64; layers];
        p.layer_comb_kern = vec![0u64; layers];
        p.layer_gaps = vec![[0u64; TOK_PROF_GAPS]; layers];
        p.layer_gap_valid = vec![0u64; layers];
        // Raw-stamp dump capacity: IG_PROF_RAW_STEPS (0 disables the dump).
        p.layer_raw_cap = std::env::var("IG_PROF_RAW_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(TOK_PROF_RAW_STEPS_DEFAULT);
        p.layer_raw = Vec::new();
    } else {
        p.layer_sum = Vec::new();
        p.layer_steps = Vec::new();
        p.layer_disp_kern = Vec::new();
        p.layer_comb_kern = Vec::new();
        p.layer_gaps = Vec::new();
        p.layer_gap_valid = Vec::new();
    }
    // IG_LONGCTX_CTR=1 (or IG_PROF_LAYERS): arm the long-context row/byte
    // counters. Their device accumulator is a fresh [layers][4] u64 block; with
    // the gate unset the field stays None and the compaction kernel is launched
    // with a NULL counter pointer (bit-identical default path).
    let ctr_on = p.layer_dump
        || std::env::var("IG_LONGCTX_CTR").is_ok_and(|v| v != "0" && !v.is_empty());
    if ctr_on {
        let buf = ig_kernels::DeviceBuf::alloc(layers * 4 * 8)
            .map_err(|e| format!("longctx ctr alloc: {}", e.0))?;
        p.ctr = Some(buf);
        if let Some(c) = p.ctr.as_mut() {
            c.write(0, &vec![0u8; layers * 4 * 8])
                .map_err(|e| format!("longctx ctr clear: {}", e.0))?;
        }
        p.ctr_sum = vec![[0u64; 4]; layers];
        p.host_rows = vec![[0u64; 3]; layers];
    } else {
        p.ctr = None;
        p.ctr_sum = Vec::new();
        p.host_rows = Vec::new();
    }
    p.armed = true;
    TOK_PROF_ARMED.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Whether the pool is armed (atomic; safe on the hot path).
pub fn token_prof_armed() -> bool {
    TOK_PROF_ARMED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Disarm the pool (take() stays callable; marks become no-ops).
pub fn token_prof_disarm() {
    TOK_PROF_ARMED.store(false, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut g) = super::owner_ctx::owner_stores().tok_prof.lock() {
        if let Some(p) = g.as_mut() {
            p.armed = false;
        }
    }
}

/// EP sub-stamp gate: the four-way ep_wait split adds seven nodes per MoE
/// layer, so it is a separate opt-in on top of IG_PROF (default off).
fn tok_prof_ep_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PROF_EP").is_ok_and(|v| v != "0" && !v.is_empty()))
}

/// Record one point for layer il (no-op unless armed).
pub fn token_prof_mark(il: usize, point: usize) -> Result<()> {
    token_prof_mark_common(il, point, None)
}

/// Record one point for layer il on an explicit stream (the DeepEP side
/// stream): the span between two of these brackets the kernel launched between
/// them. Same gating as token_prof_mark; measurement only.
pub fn token_prof_mark_on(
    il: usize,
    point: usize,
    stream: &ig_kernels::SideStream,
) -> Result<()> {
    token_prof_mark_common(il, point, Some(stream))
}

fn token_prof_mark_common(
    il: usize,
    point: usize,
    stream: Option<&ig_kernels::SideStream>,
) -> Result<()> {
    if !token_prof_armed() {
        return Ok(());
    }
    if point >= TOK_PROF_EP_DISP_READY && !tok_prof_ep_enabled() {
        return Ok(());
    }
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    if let Some(p) = g.as_mut() {
        if !p.armed || il >= p.layers || point >= TOK_PROF_POINTS {
            return Ok(());
        }
        let slot = (il * TOK_PROF_POINTS + point) as u32;
        match stream {
            None => ig_kernels::prof_stamp(&p.stamp, slot)
                .map_err(|e| format!("tok stamp {il}:{point}: {}", e.0))?,
            Some(s) => ig_kernels::prof_stamp_on(&p.stamp, slot, s)
                .map_err(|e| format!("tok stamp on {il}:{point}: {}", e.0))?,
        }
        p.mask[il] |= 1u16 << point;
        p.sticky[il] |= 1u16 << point;
    }
    Ok(())
}

/// IG_ATTN_AUX_STREAM=1 (measurement only, the same default-off switch): one of
/// the six aux stamp slots of layer `il`, on the stream the aux block's launches
/// went to (`None` = the main stream, i.e. the split was refused and the three
/// pairs bracket the serialized groups instead). A no-op unless the pool is
/// armed AND the switch allocated the aux slots, so an unarmed run pays one
/// atomic read and launches nothing.
pub fn token_prof_aux_mark(
    il: usize,
    slot: usize,
    stream: Option<&ig_kernels::SideStream>,
) -> Result<()> {
    if !token_prof_armed() {
        return Ok(());
    }
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    let Some(p) = g.as_mut() else {
        return Ok(());
    };
    if !p.armed || il >= p.layers || slot >= TOK_PROF_AUX_POINTS {
        return Ok(());
    }
    let Some(buf) = p.aux.as_ref() else {
        return Ok(());
    };
    let idx = (il * TOK_PROF_AUX_POINTS + slot) as u32;
    match stream {
        None => ig_kernels::prof_stamp(buf, idx)
            .map_err(|e| format!("aux stamp {il}:{slot}: {}", e.0))?,
        Some(s) => ig_kernels::prof_stamp_on(buf, idx, s)
            .map_err(|e| format!("aux stamp on {il}:{slot}: {}", e.0))?,
    }
    Ok(())
}

/// One segment (ns) between two stamped points of the same layer.
fn tok_prof_seg(raw: &[u64], base: usize, a: usize, b: usize) -> u64 {
    raw[base + b].saturating_sub(raw[base + a])
}

/// Long-context attribution (measurement only, default off): record the
/// host-side page-row width of one layer's prewrite -- the number of dense page
/// rows the FMHA will actually read on a layer where the in-graph compaction
/// kernel does not run (unmasked dense layers), plus that layer's compressed row
/// count. The kernel-side counters cover the masked layers. A no-op unless the
/// counter gate armed the pool.
pub fn token_prof_host_rows(il: usize, cand_rows: u64, n_comp: u64) -> Result<()> {
    token_prof_host_rows_ns(il, cand_rows, n_comp, 0)
}

/// Same, with the per-layer host cost that produced the row count (the eager
/// lane's mask readback). Measurement only; a no-op unless armed.
pub fn token_prof_host_rows_ns(
    il: usize,
    cand_rows: u64,
    n_comp: u64,
    host_ns: u64,
) -> Result<()> {
    if !token_prof_armed() {
        return Ok(());
    }
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    if let Some(p) = g.as_mut() {
        if p.armed && il < p.host_rows.len() {
            p.host_rows[il][0] = p.host_rows[il][0].saturating_add(cand_rows);
            p.host_rows[il][1] = p.host_rows[il][1].saturating_add(n_comp);
            p.host_rows[il][2] = p.host_rows[il][2].saturating_add(host_ns);
        }
    }
    Ok(())
}

/// Take and reset the per-token records. Points A0..A4 are mandatory; points
/// 5..7 must be either all present (MoE hook) or all absent (dense fallback),
/// otherwise the layer is counted as missed rather than mis-attributed.
pub fn token_prof_take() -> Result<TokProfTake> {
    Ok(token_prof_take_detailed()?.0)
}

/// Take plus the per-layer detail (rows indexed by layer; valid marks the layers
/// whose core mask was complete). The detail is what the W-ING-1 EP-wait
/// diagnosis reads: per-layer, per-rank windows instead of token sums.
pub fn token_prof_take_detailed() -> Result<(TokProfTake, Vec<TokProfLayer>)> {
    let mut out = TokProfTake::default();
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    let Some(p) = g.as_mut() else {
        return Ok((out, Vec::new()));
    };
    if !p.armed {
        return Ok((out, Vec::new()));
    }
    let layers = p.layers;
    let mut detail = vec![TokProfLayer::default(); layers];
    // One small D2H per step (post-sync, outside any capture): the raw
    // %globaltimer values of every point and envelope slot.
    let spans = layers * TOK_PROF_POINTS;
    let raw = p
        .stamp
        .read_u64(spans + TOK_PROF_SPANS)
        .map_err(|e| format!("tok stamp read: {}", e.0))?;
    // Long-context counters: read the per-layer [4] u64 accumulator block and
    // reset it, so each take covers exactly the steps since the previous take
    // (the prefill chunk loop accumulates the same way).
    if let Some(c) = p.ctr.as_mut() {
        let n = layers * 4;
        let raw_ctr = c
            .read_u64(n)
            .map_err(|e| format!("longctx ctr read: {}", e.0))?;
        for il in 0..layers {
            for k in 0..4 {
                p.ctr_sum[il][k] = p.ctr_sum[il][k].saturating_add(raw_ctr[il * 4 + k]);
            }
        }
        c.write(0, &vec![0u8; n * 8])
            .map_err(|e| format!("longctx ctr clear: {}", e.0))?;
    }
    // (b): the derived gaps need the NEXT layer's mask, but the loop below
    // clears p.mask as it walks, so snapshot the per-layer masks and read the two
    // step envelopes once (both are read-only afterwards).
    // The snapshot is only built when the layer dump is armed: with the gate off
    // (the default) this stays an empty vector and no allocation is added to the
    // per-step path.
    let masks: Vec<u16> = if p.layer_dump {
        (0..layers)
            .map(|il| if p.graph_mode { p.sticky[il] } else { p.mask[il] })
            .collect()
    } else {
        Vec::new()
    };
    let step_in = raw[spans + TOK_PROF_SPAN_STEP_IN];
    let step_out = raw[spans + TOK_PROF_SPAN_STEP_OUT];
    // Per-take named-segment sum for the raw companion table (see the push below).
    let mut take_seg_sum: u64 = 0;
    for il in 0..layers {
        // Graph replay does not run the host marks, so the capture step's mask
        // is kept sticky and reused for every replay-only take.
        let m = if p.layer_dump {
            masks[il]
        } else if p.graph_mode {
            p.sticky[il]
        } else {
            p.mask[il]
        };
        p.mask[il] = 0;
        let base = il * TOK_PROF_POINTS;
        let has_core = m & 0x000f == 0x000f;
        let has_hook = m & 0x00e0 == 0x00e0;
        let has_ep = m & 0x0700 == 0x0700;
        let no_hook = m & 0x00e0 == 0;
        if !has_core || !(has_hook || no_hook) {
            out.missed += 1;
            continue;
        }
        let mut v = [0u64; TOK_PROF_SEGS];
        if has_hook {
            v[0] = tok_prof_seg(&raw, base, 0, 1);
            v[1] = tok_prof_seg(&raw, base, 1, 2);
            v[2] = tok_prof_seg(&raw, base, 2, 3);
            v[3] = tok_prof_seg(&raw, base, 3, 5);
            v[4] = tok_prof_seg(&raw, base, 5, 6);
            v[5] = tok_prof_seg(&raw, base, 6, 7);
            v[6] = tok_prof_seg(&raw, base, 7, 4);
            if has_ep {
                v[8] = tok_prof_seg(&raw, base, 6, TOK_PROF_EP_DISP_READY);
                v[9] = tok_prof_seg(&raw, base, TOK_PROF_EP_DISP_READY, TOK_PROF_EP_EXPERT_DONE);
                v[10] = tok_prof_seg(&raw, base, TOK_PROF_EP_EXPERT_DONE, TOK_PROF_EP_COMB_DONE);
                v[11] = raw[base + 7].saturating_sub(raw[base + TOK_PROF_EP_COMB_DONE]);
            }
        } else {
            v[7] = tok_prof_seg(&raw, base, 3, 4);
        }
        for i in 0..TOK_PROF_SEGS {
            out.seg_ns[i] = out.seg_ns[i].saturating_add(v[i]);
            if p.layer_dump {
                p.layer_sum[il][i] = p.layer_sum[il][i].saturating_add(v[i]);
            }
        }
        if p.layer_dump {
            p.layer_steps[il] = p.layer_steps[il].saturating_add(1);
        }
        if p.layer_dump && p.layer_gaps.len() == layers {
            // (b) derived gaps: three spans computed from the stamps the pool
            // already carries, so no device node and no default-path change. A
            // gap is accumulated only when both of its stamps are present.
            let core_ok = |j: usize| masks.get(j).is_some_and(|m| m & 0x000f == 0x000f);
            let a4 = raw[base + 4];
            if il == 0 && step_in > 0 && raw[base] >= step_in {
                p.layer_gaps[il][TOK_PROF_GAP_HEAD] = p.layer_gaps[il][TOK_PROF_GAP_HEAD]
                    .saturating_add(raw[base].saturating_sub(step_in));
                p.layer_gap_valid[il] |= TOK_PROF_GAP_BIT_HEAD;
            }
            if il + 1 < layers && core_ok(il + 1) && raw[(il + 1) * TOK_PROF_POINTS] >= a4 {
                let next_a0 = raw[(il + 1) * TOK_PROF_POINTS];
                p.layer_gaps[il][TOK_PROF_GAP_LAYER] = p.layer_gaps[il][TOK_PROF_GAP_LAYER]
                    .saturating_add(next_a0.saturating_sub(a4));
                p.layer_gap_valid[il] |= TOK_PROF_GAP_BIT_LAYER;
            }
            // A negative span (overlapping stamps) is accumulated as 0 here, but
            // the raw companion table records the sign, so the violation stays
            // visible offline instead of being silently clamped.
            if il + 1 == layers && step_out >= a4 {
                p.layer_gaps[il][TOK_PROF_GAP_TAIL] = p.layer_gaps[il][TOK_PROF_GAP_TAIL]
                    .saturating_add(step_out.saturating_sub(a4));
                p.layer_gap_valid[il] |= TOK_PROF_GAP_BIT_TAIL;
            }
        }
        // (b) raw-stamp dump: copy the whole pool for the first N takes so the
        // boundary spans and their SIGNS are available offline, together with this
        // take's own named-segment sum so the closure can be tested PER TAKE
        // (same window on both sides) instead of against the whole-run mean.
        if p.layer_dump {
            take_seg_sum = take_seg_sum
                .saturating_add(v.iter().take(TOK_PROF_SEGS_TOP).sum::<u64>());
            if il + 1 == layers && p.layer_raw.len() < p.layer_raw_cap {
                let take_idx = p.layer_raw.len() as u64;
                p.layer_raw
                    .push((take_idx, step_in, step_out, take_seg_sum, raw.to_vec()));
                take_seg_sum = 0;
            }
        }
        let mut raw_layer = [0u64; TOK_PROF_POINTS];
        raw_layer.copy_from_slice(&raw[base..base + TOK_PROF_POINTS]);
        detail[il] = TokProfLayer {
            segs: v,
            disp_kern_ns: raw[base + TOK_PROF_EP_DISP_KERN_OUT]
                .saturating_sub(raw[base + TOK_PROF_EP_DISP_KERN_IN]),
            comb_kern_ns: raw[base + TOK_PROF_EP_COMB_KERN_OUT]
                .saturating_sub(raw[base + TOK_PROF_EP_COMB_KERN_IN]),
            raw: raw_layer,
            valid: has_hook,
        };
        if p.layer_dump {
            let dk = detail[il].disp_kern_ns;
            let ck = detail[il].comb_kern_ns;
            if let Some(v) = p.layer_disp_kern.get_mut(il) {
                *v = v.saturating_add(dk);
            }
            if let Some(v) = p.layer_comb_kern.get_mut(il) {
                *v = v.saturating_add(ck);
            }
        }
        out.layers += 1;
        if !has_hook {
            out.dense_layers += 1;
        }
    }
    out.graph_ns = raw[spans + TOK_PROF_SPAN_GRAPH_OUT]
        .saturating_sub(raw[spans + TOK_PROF_SPAN_GRAPH_IN]);
    out.step_ns = raw[spans + TOK_PROF_SPAN_STEP_OUT]
        .saturating_sub(raw[spans + TOK_PROF_SPAN_STEP_IN]);
    // IG_ATTN_AUX_STREAM=1 (same default-off switch): the three aux stamp pairs.
    // One small D2H at the same post-sync point as the pool read above, then the
    // derived spans. The window ends come from the point pool (main stream) and
    // the aux stamps from the aux stream, but both are %globaltimer, i.e. the
    // same GPU global clock, so mixing them is exactly what makes the
    // kernel-vs-gap split possible.
    if let Some(aux_buf) = p.aux.as_mut() {
        let n = layers * TOK_PROF_AUX_POINTS;
        let aux_raw = aux_buf
            .read_u64(n)
            .map_err(|e| format!("aux stamp read: {}", e.0))?;
        for il in 0..layers {
            let ab = il * TOK_PROF_AUX_POINTS;
            let comp_in = aux_raw[ab + TOK_PROF_AUX_COMP_IN];
            let comp_out = aux_raw[ab + TOK_PROF_AUX_COMP_OUT];
            let idx_in = aux_raw[ab + TOK_PROF_AUX_IDX_IN];
            let idx_out = aux_raw[ab + TOK_PROF_AUX_IDX_OUT];
            let qb_in = aux_raw[ab + TOK_PROF_AUX_QB_IN];
            let qb_out = aux_raw[ab + TOK_PROF_AUX_QB_OUT];
            let ready = aux_raw[ab + TOK_PROF_AUX_COMP_READY];
            // A group exists only when both of its stamps are present (an
            // unstamped slot stays 0), so a layer whose compressor or indexer
            // is absent contributes nothing instead of inventing a span.
            if comp_in == 0 || comp_out == 0 {
                continue;
            }
            let base = il * TOK_PROF_POINTS;
            let a0 = raw[base];
            let a1 = raw[base + 1];
            let mut v = [0u64; TOK_PROF_AUX_SPANS];
            v[TOK_PROF_AUX_SPAN_COMP] = comp_out.saturating_sub(comp_in);
            // The lead is split at COMP_READY (main stream, right after the
            // fork event): producer = hc_pre + attn_norm, handoff = event
            // record -> aux wait resolution -> first aux launch. A READY stamp
            // outside the A0..COMP_IN window leaves the lead unattributed
            // instead of inventing a span from two clocks that did not bracket
            // it.
            if ready != 0 && a0 != 0 && a0 <= ready && ready <= comp_in {
                v[TOK_PROF_AUX_SPAN_LEAD_PRODUCER] = ready - a0;
                v[TOK_PROF_AUX_SPAN_LEAD_HANDOFF] = comp_in - ready;
            }
            if idx_in != 0 && idx_out != 0 {
                v[TOK_PROF_AUX_SPAN_IDX] = idx_out.saturating_sub(idx_in);
                if comp_out <= idx_in {
                    v[TOK_PROF_AUX_SPAN_GAP_COMP_IDX] = idx_in - comp_out;
                }
            }
            if qb_in != 0 && qb_out != 0 {
                v[TOK_PROF_AUX_SPAN_QB] = qb_out.saturating_sub(qb_in);
                if idx_out != 0 && idx_out <= qb_in {
                    v[TOK_PROF_AUX_SPAN_GAP_IDX_QB] = qb_in - idx_out;
                }
                if a1 != 0 && qb_out <= a1 {
                    v[TOK_PROF_AUX_SPAN_TAIL] = a1 - qb_out;
                }
            }
            for k in 0..TOK_PROF_AUX_SPANS {
                out.aux[k] = out.aux[k].saturating_add(v[k]);
                if let Some(slot) = p.layer_aux_sum.get_mut(il) {
                    slot[k] = slot[k].saturating_add(v[k]);
                }
            }
        }
        aux_buf
            .write(0, &vec![0u8; n * 8])
            .map_err(|e| format!("aux stamp clear: {}", e.0))?;
    }
    out.captured = p.captured_step;
    p.captured_step = false;
    Ok((out, detail))
}

/// IG_PROF_LAYERS gated: write the per-layer accumulated segment time (ns) and
/// the take count of every layer, one row per layer, as a TSV under `path`. Each
/// rank of a world run writes its own file, which is exactly the per-layer
/// per-rank distribution the rank-skew analysis needs. A no-op when the pool was
/// armed without IG_PROF_LAYERS.
pub fn token_prof_layer_dump(path: &str) -> Result<()> {
    let store = super::owner_ctx::owner_stores();
    let g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    let Some(p) = g.as_ref() else {
        return Ok(());
    };
    if !p.layer_dump {
        return Ok(());
    }
    let mut s = String::from("layer\tsteps");
    for n in TOK_PROF_SEG_NAMES.iter() {
        s.push('\t');
        s.push_str(n);
    }
    // Long-context attribution columns (IG_LONGCTX_CTR=1 or IG_PROF_LAYERS):
    // scanned_rows / cand_rows_dev / compact_ns / compact_launch_sum come from
    // the compaction kernel (masked layers), host_rows / host_ncomp from the
    // page-row prewrite (unmasked layers). Zero when the counter gate is off.
    s.push_str("\tscanned_rows\tcand_rows_dev\tcompact_ns\tcompact_launches\thost_rows\thost_ncomp\thost_read_ns");
    // Stage-2 parity P0 (audit M-2): the two collective kernel spans per layer.
    // (b) derived gap columns (see TOK_PROF_GAP_NAMES): the three per-layer
    // spans the eight top segments do not cover, so the partition can be closed
    // (module doc block above). Measurement only, IG_PROF_LAYERS gated.
    for n in TOK_PROF_GAP_NAMES.iter() {
        s.push('\t');
        s.push_str(n);
    }
    // Provenance witness for the three columns above (TOK_PROF_GAP_BIT_*): a
    // residual definition has no stamp precondition and cannot produce it.
    s.push_str("\tgap_valid");
    s.push_str("\tlayer_disp_kern_ns\tlayer_comb_kern_ns");
    s.push('\n');
    for il in 0..p.layers {
        s.push_str(&format!("{}\t{}", il, p.layer_steps[il]));
        for i in 0..TOK_PROF_SEGS {
            s.push_str(&format!("\t{}", p.layer_sum[il][i]));
        }
        let gp = p.layer_gaps.get(il).copied().unwrap_or([0u64; TOK_PROF_GAPS]);
        for k in 0..TOK_PROF_GAPS {
            s.push_str(&format!("\t{}", gp[k]));
        }
        s.push_str(&format!(
            "\t{}",
            p.layer_gap_valid.get(il).copied().unwrap_or(0)
        ));
        let c = p.ctr_sum.get(il).copied().unwrap_or([0; 4]);
        let h = p.host_rows.get(il).copied().unwrap_or([0; 3]);
        s.push_str(&format!(
            "\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c[0], c[1], c[2], c[3], h[0], h[1], h[2]
        ));
        let dk = p.layer_disp_kern.get(il).copied().unwrap_or(0);
        let ck = p.layer_comb_kern.get(il).copied().unwrap_or(0);
        s.push_str(&format!("\t{}\t{}", dk, ck));
        s.push('\n');
    }
    std::fs::write(path, s).map_err(|e| format!("tok layer dump {path}: {e}"))?;
    // IG_ATTN_AUX_STREAM=1 (same switch): the per-layer aux split, written as a
    // companion table next to the .layers one so the existing reader keeps its
    // column contract. Kernel groups and gaps are separate columns: the lease
    // reads the 93.3 us front delta as (sum of the three groups) + (the gaps),
    // which is exactly the open item the survey listed (93.3 us not splittable
    // into kernel time vs gap with A0/A1 alone).
    if !p.layer_aux_sum.is_empty() {
        let mut a = String::from("layer\tsteps");
        for n in TOK_PROF_AUX_SPAN_NAMES.iter() {
            a.push('\t');
            a.push_str(n);
        }
        a.push('\n');
        for il in 0..p.layer_aux_sum.len() {
            a.push_str(&format!("{}\t{}", il, p.layer_steps.get(il).copied().unwrap_or(0)));
            for k in 0..TOK_PROF_AUX_SPANS {
                a.push_str(&format!("\t{}", p.layer_aux_sum[il][k]));
            }
            a.push('\n');
        }
        let aux_path = format!("{path}.aux");
        std::fs::write(&aux_path, a)
            .map_err(|e| format!("tok aux layer dump {aux_path}: {e}"))?;
    }
    // (b) raw-stamp companion table: long format (take/key/value) so the boundary
    // spans can be re-derived offline with their signs, instead of trusting the
    // saturating accumulators above.
    if !p.layer_raw.is_empty() {
        let layers_n = p.layer_sum.len();
        let mut r = String::from("take\tkey\tvalue\n");
        for (idx, step_in, step_out, seg_sum, pool) in p.layer_raw.iter() {
            r.push_str(&format!("{}\tstep_in\t{}\n", idx, step_in));
            r.push_str(&format!("{}\tstep_out\t{}\n", idx, step_out));
            r.push_str(&format!("{}\tseg_sum\t{}\n", idx, seg_sum));
            for il in 0..layers_n {
                for k in 0..TOK_PROF_POINTS {
                    let v = pool
                        .get(il * TOK_PROF_POINTS + k)
                        .copied()
                        .unwrap_or(0);
                    r.push_str(&format!("{}\tL{}.P{}\t{}\n", idx, il, k, v));
                }
            }
        }
        let raw_path = format!("{path}.raw.tsv");
        std::fs::write(&raw_path, r)
            .map_err(|e| format!("tok layer raw dump {raw_path}: {e}"))?;
    }
    Ok(())
}

/// IG_PROF_LAYERS gated: reset the per-layer accumulators (segment sums, take
/// counts and the long-context counters) without touching the device pool. The
/// prefill chunk loop calls layer_dump + this reset once before decode starts,
/// so the prefill and decode per-layer distributions stay separable.
pub fn token_prof_layer_reset() -> Result<()> {
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    if let Some(p) = g.as_mut() {
        if !p.layer_dump {
            return Ok(());
        }
        for v in p.layer_sum.iter_mut() {
            *v = [0u64; TOK_PROF_SEGS];
        }
        for v in p.layer_steps.iter_mut() {
            *v = 0;
        }
        for v in p.layer_gaps.iter_mut() {
            *v = [0u64; TOK_PROF_GAPS];
        }
        for v in p.layer_gap_valid.iter_mut() {
            *v = 0;
        }
        p.layer_raw.clear();
        for v in p.layer_disp_kern.iter_mut() {
            *v = 0;
        }
        for v in p.layer_comb_kern.iter_mut() {
            *v = 0;
        }
        for v in p.ctr_sum.iter_mut() {
            *v = [0u64; 4];
        }
        for v in p.host_rows.iter_mut() {
            *v = [0u64; 3];
        }
    }
    Ok(())
}

/// Whole-forward envelope, stamped on the stream in both lanes (no-op unless
/// armed). Called around the graph/eager dispatcher.
pub fn token_prof_step_begin() -> Result<()> {
    tok_prof_record_span(TOK_PROF_SPAN_STEP_IN)
}

/// Whole-forward envelope end (see token_prof_step_begin).
pub fn token_prof_step_end() -> Result<()> {
    tok_prof_record_span(TOK_PROF_SPAN_STEP_OUT)
}

/// Graph-body envelope begin: stamped inside the captured region, so the launch
/// becomes a graph node and re-stamps on every replay.
pub fn token_prof_graph_begin() -> Result<()> {
    tok_prof_record_span(TOK_PROF_SPAN_GRAPH_IN)
}

/// Graph-body envelope end (see token_prof_graph_begin).
pub fn token_prof_graph_end() -> Result<()> {
    tok_prof_record_span(TOK_PROF_SPAN_GRAPH_OUT)
}

/// Note that this step captured a graph: replay-only steps keep the capture
/// step's point mask and the capture take is flagged as host-polluted.
pub fn token_prof_note_capture() -> Result<()> {
    if !token_prof_armed() {
        return Ok(());
    }
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    if let Some(p) = g.as_mut() {
        if p.armed {
            p.graph_mode = true;
            p.captured_step = true;
        }
    }
    Ok(())
}

/// Record one of the four envelope stamps (no-op unless armed).
fn tok_prof_record_span(which: usize) -> Result<()> {
    if !token_prof_armed() {
        return Ok(());
    }
    let store = super::owner_ctx::owner_stores();
    let mut g = store
        .tok_prof
        .lock()
        .map_err(|_| "TOK_PROF poisoned".to_string())?;
    if let Some(p) = g.as_mut() {
        if !p.armed {
            return Ok(());
        }
        ig_kernels::prof_stamp(&p.stamp, (p.layers * TOK_PROF_POINTS + which) as u32)
            .map_err(|e| format!("tok span {which}: {}", e.0))?;
    }
    Ok(())
}

pub static ROUTE_ENGINE: std::sync::Mutex<RouteEngineAcc> = std::sync::Mutex::new(RouteEngineAcc {
    wall_ns: 0,
    ingpu_ns: 0,
    host_ns: 0,
    d2h_ns: 0,
    seams: 0,
    rows: 0,
    bytes: 0,
    dev_seams: 0,
    win_seams: 0,
    front_ns: 0,
    tok_ns: 0,
    back_ns: 0,
    tok_gf_ns: 0,
    tok_comp_ns: 0,
    tok_attn_ns: 0,
    cs_step_ns: 0,
    cs_rd_ns: 0,
    cs_allow_ns: 0,
});

/// S4-lite-P (measurement only, default off): host-wall accumulators for the
/// phases that can dominate a serial prefill chunk. The device segment table
/// stamps stream time between GPU events, so on a host-bound chunk it cannot
/// say where the host went; these counters split it. Armed by the same gate the
/// CLI prefill dump uses (IG_PROF_PREFILL_OUT); unset => host_phase_on() is
/// false, no clock is read, and the default path is untouched.
#[derive(Default)]
pub struct HostPhaseAcc {
    /// Per-token interleave loop of eval_dsv4_layer (ring append, comp steps,
    /// indexer emit, per-row attention): the decode-shaped loop that prefill
    /// runs once per token per layer.
    pub attn_tok_ns: u64,
    /// fmha_prewrite_serial host wall (one call per forward, loops layers).
    pub prewrite_ns: u64,
    /// comp5b_prepare_serial host wall (one call per forward).
    pub comp5b_prep_ns: u64,
    /// MoE/FFN half call host wall (router GEMM + seam + hook issue); the
    /// route seam inside it is also counted by ROUTE_ENGINE.
    pub ffn_half_ns: u64,
    // --- Stage-2 Q3: the host work that lives
    // outside the four phases above. Armed only by IG_PROF_HOST_PHASES so the
    // default path stays byte for byte identical; each counter is a separate
    // field so the existing one-field-per-line parser is unaffected.
    /// Request preparation before the first layer (tokenise-adjacent setup).
    pub req_prep_ns: u64,
    /// Allocation and buffer acquisition on the host path.
    pub alloc_ns: u64,
    /// Sampling plus the logits readback.
    pub sample_logits_ns: u64,
    /// Scheduler and admission work.
    pub sched_ns: u64,
    /// Chunk switch between prefill chunks.
    pub chunk_switch_ns: u64,
}

pub static HOST_PHASE: std::sync::Mutex<HostPhaseAcc> =
    std::sync::Mutex::new(HostPhaseAcc {
        attn_tok_ns: 0,
        prewrite_ns: 0,
        comp5b_prep_ns: 0,
        ffn_half_ns: 0,
        req_prep_ns: 0,
        alloc_ns: 0,
        sample_logits_ns: 0,
        sched_ns: 0,
        chunk_switch_ns: 0,
    });

/// True when the prefill host-phase counters are armed (IG_PROF_PREFILL_OUT
/// set). Cached once: the env is read at most once per process.
pub(crate) fn host_phase_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PROF_PREFILL_OUT").is_some_and(|v| !v.is_empty())
    })
}

/// True when the extra host-phase counters are armed (IG_PROF_HOST_PHASES).
/// Cached once; when unset nothing extra is timed or printed.
pub fn host_phases_extra_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PROF_HOST_PHASES").is_some_and(|v| !v.is_empty())
    })
}

/// Add one extra phase wall time; slots 4 req_prep, 5 alloc, 6 sample_logits,
/// 7 sched, 8 chunk_switch. Gated on IG_PROF_HOST_PHASES and on a live t0.
pub fn host_phase_extra_mark(slot: u8, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else { return };
    if !host_phases_extra_on() {
        return;
    }
    let ns = t0.elapsed().as_nanos() as u64;
    if let Ok(mut g) = HOST_PHASE.lock() {
        let f = match slot {
            4 => &mut g.req_prep_ns,
            5 => &mut g.alloc_ns,
            6 => &mut g.sample_logits_ns,
            7 => &mut g.sched_ns,
            _ => &mut g.chunk_switch_ns,
        };
        *f = f.saturating_add(ns);
    }
}

/// Read and clear the five extra counters (all zero unless armed).
pub fn host_phase_extra_take() -> [u64; 5] {
    let Ok(mut g) = HOST_PHASE.lock() else {
        return [0; 5];
    };
    let out = [
        g.req_prep_ns,
        g.alloc_ns,
        g.sample_logits_ns,
        g.sched_ns,
        g.chunk_switch_ns,
    ];
    g.req_prep_ns = 0;
    g.alloc_ns = 0;
    g.sample_logits_ns = 0;
    g.sched_ns = 0;
    g.chunk_switch_ns = 0;
    out
}

/// Add one phase wall time; slot 0 attn_tok, 1 prewrite, 2 comp5b_prep,
/// 3 ffn_half. t0 is None when the counters are off (the caller guard).
pub(crate) fn host_phase_mark(slot: u8, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else { return };
    let ns = t0.elapsed().as_nanos() as u64;
    if let Ok(mut g) = HOST_PHASE.lock() {
        let f = match slot {
            0 => &mut g.attn_tok_ns,
            1 => &mut g.prewrite_ns,
            2 => &mut g.comp5b_prep_ns,
            _ => &mut g.ffn_half_ns,
        };
        *f = f.saturating_add(ns);
    }
}

/// S4-lite-P2 (measurement only, armed by IG_PROF_PREFILL_OUT): batch-size
/// statistics of the eager batched-prefill attention. One note per
/// (layer, sub-chunk) launch; the histogram is the constructive evidence that
/// each launch really covers more than one query row (a renamed per-token loop
/// would leave bucket 0 empty and put everything in the b == 1 bucket).
#[derive(Default)]
pub struct AttnBatchAcc {
    /// fmha_attend_batch launches issued by the eager batched prefill.
    pub launches: u64,
    /// query rows those launches covered.
    pub rows: u64,
    /// largest single-launch batch.
    pub max_rows: u64,
    /// batch-size histogram: 1 / 2-4 / 5-16 / 17-32 / 33-64 / >64.
    pub hist: [u64; 6],
}

pub static ATTN_BATCH: std::sync::Mutex<AttnBatchAcc> = std::sync::Mutex::new(AttnBatchAcc {
    launches: 0,
    rows: 0,
    max_rows: 0,
    hist: [0; 6],
});

/// Take-and-reset the eager batched-prefill counters: (launches, rows, max,
/// histogram). Measurement only; the counters are not even touched unless the
/// prefill host-phase gate armed them.
pub fn attn_batch_take() -> (u64, u64, u64, [u64; 6]) {
    let mut g = ATTN_BATCH.lock().unwrap_or_else(|e| e.into_inner());
    let s = std::mem::take(&mut *g);
    (s.launches, s.rows, s.max_rows, s.hist)
}

/// Record one batched attention launch of `b` query rows. No-op (not even a
/// lock) unless the prefill host-phase gate is armed.
fn attn_batch_note(b: u64) {
    if !host_phase_on() {
        return;
    }
    let slot = match b {
        0 | 1 => 0,
        2..=4 => 1,
        5..=16 => 2,
        17..=32 => 3,
        33..=64 => 4,
        _ => 5,
    };
    if let Ok(mut g) = ATTN_BATCH.lock() {
        g.launches += 1;
        g.rows += b;
        g.max_rows = g.max_rows.max(b);
        g.hist[slot] += 1;
    }
}

/// P3-A (measurement only, armed by IG_PROF_PREFILL_OUT): host-wall split of
/// the per-token interleave loop, one slot per segment plus a launch count and
/// a covered-row count. The segment table decides which segment the next
/// batching step attacks (the P3 work order requires the ranking to come from
/// the instrumented run, not from an estimate). Slots:
/// 0 kv (ring append / batched quantize + push), 1 paged (SWA pool mirror),
/// 2 comp (compressor / indexer recursion), 3 idxsel (device select: score +
/// radix top-k + mask scatter), 4 maskread (blocking mask D2H), 5 pagerow
/// (host dense page-row build), 6 fmha (per-row attention launch + drain),
/// 7 other (residual loop overhead; no separate call site).
pub const PREFILL_SEG_SLOTS: usize = 8;
/// Launch slots: 0 kv (per-token store OR the batched quantize kernel),
/// 1 paged (SWA pool mirror), 2 comp (recursion), 3 idxsel (score + radix
/// top-k + mask scatter chain), 4 fmha, 5 kvpush (the batched lane's per-token
/// ring push d2d copies; 0 in the historical path, where the ring write is the
/// store kernel itself). Slot 0's rows/launches is the constructive batch-size
/// evidence: the batched lane must show rows/launches == the sub-chunk width.
pub const PREFILL_SEG_LAUNCH_SLOTS: usize = 6;

#[derive(Default)]
pub struct PrefillSegAcc {
    pub host_ns: [u64; PREFILL_SEG_SLOTS],
    pub launches: [u64; PREFILL_SEG_LAUNCH_SLOTS],
    pub rows: [u64; PREFILL_SEG_LAUNCH_SLOTS],
    /// Host-built dense page rows (one per token that built a page row).
    pub pagerow_rows: u64,
    /// Compressed rows scanned by those host builds (the O(n_comp) part).
    pub pagerow_scanned: u64,
}

pub static PREFILL_SEG: std::sync::Mutex<PrefillSegAcc> = std::sync::Mutex::new(PrefillSegAcc {
    host_ns: [0; PREFILL_SEG_SLOTS],
    launches: [0; PREFILL_SEG_LAUNCH_SLOTS],
    rows: [0; PREFILL_SEG_LAUNCH_SLOTS],
    pagerow_rows: 0,
    pagerow_scanned: 0,
});

/// Add one segment's host wall time. No-op (not even a lock) unless the prefill
/// host-phase gate armed the counters, so the default path pays one atomic read.
fn prefill_seg_mark(slot: usize, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else { return };
    let ns = t0.elapsed().as_nanos() as u64;
    if let Ok(mut g) = PREFILL_SEG.lock() {
        g.host_ns[slot] = g.host_ns[slot].saturating_add(ns);
    }
}

/// Add a segment's host wall minus a part that another slot already charged.
/// The eager page-row window contains the blocking mask readback (slot 4), so
/// charging the whole window to slot 5 would double count it and break the
/// additivity the self-check gates on (measured on the first P3-A lease: the
/// raw slot sum exceeded host_attn_tok by the readback). No-op unless armed.
fn prefill_seg_mark_less(slot: usize, t0: Option<std::time::Instant>, already_ns: u64) {
    let Some(t0) = t0 else { return };
    let ns = (t0.elapsed().as_nanos() as u64).saturating_sub(already_ns);
    if let Ok(mut g) = PREFILL_SEG.lock() {
        g.host_ns[slot] = g.host_ns[slot].saturating_add(ns);
    }
}

/// Count `n` launches covering `rows` rows in one segment slot.
fn prefill_seg_launch(slot: usize, n: u64, rows: u64) {
    if !host_phase_on() || n == 0 {
        return;
    }
    if let Ok(mut g) = PREFILL_SEG.lock() {
        g.launches[slot] = g.launches[slot].saturating_add(n);
        g.rows[slot] = g.rows[slot].saturating_add(rows);
    }
}

/// Count host-built dense page rows and the compressed rows scanned to build
/// them (the O(n_comp) host cost of the eager prewrite).
fn prefill_seg_pagerow(rows: u64, scanned: u64) {
    if !host_phase_on() {
        return;
    }
    if let Ok(mut g) = PREFILL_SEG.lock() {
        g.pagerow_rows = g.pagerow_rows.saturating_add(rows);
        g.pagerow_scanned = g.pagerow_scanned.saturating_add(scanned);
    }
}

/// Take-and-reset the per-segment prefill table.
pub fn prefill_seg_take() -> PrefillSegAcc {
    let mut g = PREFILL_SEG.lock().unwrap_or_else(|e| e.into_inner());
    std::mem::take(&mut *g)
}

/// Take-and-reset the host-phase counters as nanoseconds:
/// (attn_tok, prewrite, comp5b_prep, ffn_half).
pub fn host_phase_take() -> (u64, u64, u64, u64) {
    let mut g = HOST_PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let s = std::mem::take(&mut *g);
    (s.attn_tok_ns, s.prewrite_ns, s.comp5b_prep_ns, s.ffn_half_ns)
}

/// S4-lite-P fix (1), default off: route prefill-width chunks on the device
/// router. IG_PREFILL_DEV_ROUTE=1 lifts the t < 16 width gate in the hooked
/// MoE path; unset keeps the historical host seam bit for bit.
fn prefill_dev_route_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var_os("IG_PREFILL_DEV_ROUTE").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

// N1-S4d: IG_ROUTE_CHECK=1 accumulator - the device router (CUDA
// expf/log1pf) vs the host reference (glibc) on the SAME logits. A flip
// is a selected-slot disagreement; wdiff tracks the max |weight delta|.
// Purely a diagnostics channel (it re-reads logits to the host, so it
// reintroduces the sync it exists to remove); the n1s4 lane reads it
// out per conc to gate the ULP-drift risk.
#[derive(Default)]
pub struct RouteCheckAcc {
    pub flips: u64,
    pub slots: u64,
    pub seams: u64,
    pub max_wdiff: f32,
    /// P0: split by layer class -- hash layers (`w.tid2eid.is_some()`) vs the rest. **Their sum ==
    /// `flips`/`slots`**.
    /// Purpose: P0 gate A3 requires "non-hash-layer flips must not increase"; without the split the
    /// counterexample **cannot be expressed** (rule 8).
    /// Output is one `ig-bench route-check-split` line in `route_check_take()` (return tuple
    /// unchanged => zero changes in crates).
    pub flips_hash: u64,
    pub slots_hash: u64,
    pub flips_nonhash: u64,
    pub slots_nonhash: u64,
}

pub static ROUTE_CHECK: std::sync::Mutex<RouteCheckAcc> = std::sync::Mutex::new(RouteCheckAcc {
    flips: 0,
    slots: 0,
    seams: 0,
    max_wdiff: 0.0,
    flips_hash: 0,
    slots_hash: 0,
    flips_nonhash: 0,
    slots_nonhash: 0,
});

/// N1-S4d: take-and-reset the IG_ROUTE_CHECK accumulator
/// (flips, slots, seams, max_wdiff).
pub fn route_check_take() -> (u64, u64, u64, f32) {
    let mut g = ROUTE_CHECK.lock().unwrap_or_else(|e| e.into_inner());
    let s = std::mem::replace(
        &mut *g,
        RouteCheckAcc {
            flips: 0,
            slots: 0,
            seams: 0,
            max_wdiff: 0.0,
            flips_hash: 0,
            slots_hash: 0,
            flips_nonhash: 0,
            slots_nonhash: 0,
        },
    );
    // Data output for P0 gate A3: split (hash / non-hash). **Return tuple unchanged** (it is the
    // 4-tuple destructured by `ig-cli`
    // on the crates side) => zero crates changes; the line is printed by `ig-cli` right after
    // calling this function and before its `route-check conc=` line,
    // so this line comes first (the gate script assigns split to the next conc in that order).
    if std::env::var_os("IG_ROUTE_CHECK").is_some() {
        eprintln!(
            "ig-bench route-check-split hash={}/{} nonhash={}/{}",
            s.flips_hash, s.slots_hash, s.flips_nonhash, s.slots_nonhash
        );
    }
    (s.flips, s.slots, s.seams, s.max_wdiff)
}

// N1-S4d: device-side routing assets for the tier-routed decode path.
// Built ONCE at State::new from the tier maps (placement never changes
// after build_tiers - no invalidation to handle). See build_tier_route.
pub struct TierRouteDev {
    /// per tier: [n_layer][n_expert] ig_expert_ptrs table on THAT tier's
    /// device; all-NULL rows outside the tier's full layers. Layout is
    /// flat so the layer row is a byte offset (il * n_expert * 48).
    pub tables: Vec<ig_kernels::DeviceBuf>,
    /// per tier: [mb * n_expert_used] i32 selected scratch (tier device);
    /// copy_across from st.router_selected then gather_ptrs consumes it.
    pub sel: Vec<ig_kernels::DeviceBuf>,
    /// tier_full[il] = Some(ti): every routed expert triple of layer il
    /// resides in tier ti AND the layer is top-k. **Hash layers participate too** (since K1
    /// domain E;
    /// see the comments inside `build_tier_route`) -- routed by `hash_topk` in decode.
    /// An old comment said "hash layers excluded at build", **the opposite of this function's
    /// real behavior**, and that was very likely
    /// exactly why batch `dev_route` originally missed updating the hash branch (static gate S3
    /// guards "comments and code agree").
    /// None -> the layer keeps the host seam.
    pub full: Vec<Option<usize>>,
}




/* ---- prefix persistence (serve --prefix-file) --------------------------- */

/* ---- DSpark speculative decode ----------------------------------------- */
/* The draft is a full 3-layer deepseek4 Model (scripts/convert-dspark-
 * dsv4.py rewrites the unsloth `dflash` file); these are the five head
 * tensors it carries beyond a plain stack, plus the block metadata.
 * Reference: DeepSeek inference/model.py DSparkBlock (fetched 2026-08-14).
 */

/// DSpark head weights riding on a converted draft file.
pub(super) struct DsparkW {
    /// q8_0 [n_capture*n_embd -> n_embd] context-feature projection
    /// (reference main_proj)
    fc: DeviceBuf,
    /// f32 [n_embd] rms weight over fc's output (file enc.output_norm,
    /// reference main_norm)
    main_norm: DeviceBuf,
    /// q8_0 [n_vocab x rank] markov bigram embedding / vocab projection
    w1: DeviceBuf,
    w2: DeviceBuf,
    rank: u32,
    /// host f32 [n_embd + rank] acceptance-confidence projection (the
    /// draft file ships no bias tensor for it)
    conf_w: Vec<f32>,
    block_size: usize,
    noise_id: u32,
    target_layers: Vec<usize>,
}


/// Round scratch for the DSpark draft forward, sized once per generate
/// call. The window K is recomputed from the capture ring every round,
/// so the draft is stateless: no draft cache, nothing to roll back.
pub struct DsparkSpec {
    // deepseek4.block_size from the draft file (canonical K = this - 1)
    block_size: usize,
    // tokenizer.ggml.mask_token_id: the noise token the block pads with
    noise_id: u32,
    // deepseek4.target_layers, 'entering layer il' capture points
    target_layers: Vec<usize>,
    feat_in: DeviceBuf, // [n_swa][n_capture*n_embd] ring gather
    main_x: DeviceBuf,  // [n_swa][n_embd] fc-projected context
    kcat: DeviceBuf,    // [n_swa+block][head_dim] window+block K(=V) rows
    state: DeviceBuf,   // [rank] markov w1[prev]
    scratch: DeviceBuf, // per-block argmax winners
    out_id: DeviceBuf,  // 4B argmax result
}


/// A recurrent-state snapshot of the target's DSpark rollback surface
/// (compressor/indexer lanes + counters). Opaque: the caller only passes it
/// back to Model::dspark_rollback.
pub struct DsparkCkpt {
    layers: Vec<Dsv4LayerCkpt>,
    /// F5.4-R4 B2-single: pre-verify per-seq comp5b raw pool snapshot
    /// (layer, kv, score). Empty = this ckpt does not satisfy B2 (rollback falls back to the old
    /// path).
    pool: Vec<(u32, DeviceBuf, DeviceBuf)>,
}

/// One DSpark speculative step: draft -> batched verify -> greedy accept ->
/// rollback. draft_tokens[0] is the committed seed; target_tokens[i] is the
/// target argmax that predicts the token after draft row i.
pub struct DsparkStep {
    pub draft_tokens: Vec<u32>,
    pub target_tokens: Vec<u32>,
    /// accepted prefix length, always >= 1 (the seed)
    pub accept_n: usize,
    /// the next seed: target_tokens[accept_n - 1]
    pub next_tok: u32,
    /// a partial accept restored the lanes and replayed the prefix
    pub rolled_back: bool,
    pub draft_us: u64,
    pub verify_us: u64,
    pub replay_us: u64,
}

impl DsparkStep {
    /// The accepted tokens, seed included. The caller emits these and
    /// advances committed by accepted().len().
    pub fn accepted(&self) -> &[u32] {
        &self.draft_tokens[..self.accept_n]
    }
}

/// Greedy exact-match acceptance (SGLang DSPARK temperature == 0
/// semantics): draft row i predicts the token after draft[i], so
/// draft[i + 1] is accepted while it equals the target's argmax for row i.
/// The seed (draft[0]) is always accepted.
pub fn dspark_accept_prefix(draft_tokens: &[u32], target_tokens: &[u32]) -> usize {
    if draft_tokens.is_empty() {
        return 0;
    }
    let mut accept_n = 1usize;
    while accept_n < draft_tokens.len()
        && accept_n <= target_tokens.len()
        && draft_tokens[accept_n] == target_tokens[accept_n - 1]
    {
        accept_n += 1;
    }
    accept_n
}

/// What a partial accept must replay: Some(accepted) (restore the lanes and
/// replay the accepted prefix) when the verify tail was rejected, None on a
/// full accept (the lanes already saw exactly the accepted tokens, so
/// skipping restore+replay is bit-identical and cheap).
pub fn dspark_rollback_plan(accepted: &[u32], nrows: usize) -> Option<&[u32]> {
    (accepted.len() < nrows).then_some(accepted)
}

/// F5.4-R4: number of **complete compression windows** advanced from `committed` by accepted
/// prefix a (= newly added
/// comp rows). Literally the same source as the new_comp formula of verify-side `prepare_step`
/// and the batch-path
/// emit_run formula (`(pos0+run)/ratio - pos0/ratio`); rollback's
/// n_comp/n_idx_comp step uses the same formula as the span's kv_len=committed+a -- this is the
/// criterion for B2
/// replay matching the counts of a "rows_per_seq=a forward". ratio==0 (dense layer) is always 0.
pub fn dsv4_comp_n_new(ratio: u32, committed: u32, a: u32) -> u32 {
    if ratio == 0 {
        0
    } else {
        (committed + a) / ratio - committed / ratio
    }
}

/// Confidence-head prefix length (number of passing draft slots): slot i
/// pairs pre-norm output row i with the markov embed that produced
/// out[i + 1]. Returns depth when the cut is off (thr = -inf).
fn dspark_conf_prefix(
    conf_w: &[f32],
    x_rows: &[f32],
    states: &[Vec<f32>],
    n_embd: usize,
    depth: usize,
    thr: f32,
) -> usize {
    if thr <= f32::NEG_INFINITY {
        return depth;
    }
    let mut keep = 0usize;
    for (i, st) in states.iter().enumerate().take(depth) {
        let xrow = &x_rows[i * n_embd..(i + 1) * n_embd];
        let mut acc = 0.0f32; // conf_proj ships no bias
        for (a, b) in conf_w[..n_embd].iter().zip(xrow) {
            acc += a * b;
        }
        for (a, b) in conf_w[n_embd..].iter().zip(st) {
            acc += a * b;
        }
        if acc < thr {
            break;
        }
        keep += 1;
    }
    keep
}

fn argmax(row: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as u32
}



fn put_buf(out: &mut Vec<u8>, b: &DeviceBuf, bytes: usize) -> Result {
    let mut host = vec![0u8; bytes];
    b.read(0, &mut host)?;
    out.extend_from_slice(&(bytes as u64).to_le_bytes());
    out.extend_from_slice(&host);
    Ok(())
}

fn take_buf(inp: &mut &[u8], b: &mut DeviceBuf) -> Result {
    let n = u64::from_le_bytes(inp[..8].try_into().unwrap()) as usize;
    *inp = &inp[8..];
    if n > b.bytes() {
        return Err("prefix file: buffer larger than allocation".into());
    }
    b.write(0, &inp[..n])?;
    *inp = &inp[n..];
    Ok(())
}

fn put_lane(out: &mut Vec<u8>, lane: &Option<DevLane>) -> Result {
    match lane {
        Some(l) => {
            out.push(1);
            put_buf(out, &l.st_kv, l.st_kv.bytes())?;
            put_buf(out, &l.st_sc, l.st_sc.bytes())?;
        }
        None => out.push(0),
    }
    Ok(())
}

fn take_lane(inp: &mut &[u8], lane: &mut Option<DevLane>) -> Result {
    let has = inp[0] == 1;
    *inp = &inp[1..];
    if has {
        let l = lane.as_mut().ok_or("prefix file: lane mismatch")?;
        take_buf(inp, &mut l.st_kv)?;
        take_buf(inp, &mut l.st_sc)?;
    }
    Ok(())
}

/// ckpt lanes ride the same wire format; DeviceBuf pairs in RecurrentCkpt
/// entries are full-size copies, so put_buf/take_buf apply unchanged.
pub(super) fn ckpt_write(out: &mut Vec<u8>, ck: &[Dsv4LayerCkpt]) -> Result {
    out.extend_from_slice(&(ck.len() as u32).to_le_bytes());
    for c in ck {
        match &c.comp {
            Some((kv, sc)) => {
                out.push(1);
                put_buf(out, kv, kv.bytes())?;
                put_buf(out, sc, sc.bytes())?;
            }
            None => out.push(0),
        }
        out.extend_from_slice(&c.n_comp.to_le_bytes());
        match &c.idx {
            Some((kv, sc)) => {
                out.push(1);
                put_buf(out, kv, kv.bytes())?;
                put_buf(out, sc, sc.bytes())?;
            }
            None => out.push(0),
        }
        out.extend_from_slice(&c.n_idx_comp.to_le_bytes());
        out.extend_from_slice(&(c.host_len as u64).to_le_bytes());
    }
    Ok(())
}

pub(super) fn ckpt_read(inp: &mut &[u8]) -> Result<Vec<Dsv4LayerCkpt>> {
    let n = u32::from_le_bytes(inp[..4].try_into().unwrap()) as usize;
    *inp = &inp[4..];
    let mut out = Vec::with_capacity(n);
    let pair = |inp: &mut &[u8]| -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        let has = inp[0] == 1;
        *inp = &inp[1..];
        if !has {
            return Ok(None);
        }
        let rd = |inp: &mut &[u8]| -> Result<DeviceBuf> {
            let bytes = u64::from_le_bytes(inp[..8].try_into().unwrap()) as usize;
            *inp = &inp[8..];
            let mut b = DeviceBuf::alloc(bytes.max(4))?;
            b.write(0, &inp[..bytes])?;
            *inp = &inp[bytes..];
            Ok(b)
        };
        Ok(Some((rd(inp)?, rd(inp)?)))
    };
    for _ in 0..n {
        let comp = pair(inp)?;
        let n_comp = u32::from_le_bytes(inp[..4].try_into().unwrap());
        *inp = &inp[4..];
        let idx = pair(inp)?;
        let n_idx_comp = u32::from_le_bytes(inp[..4].try_into().unwrap());
        *inp = &inp[4..];
        let host_len = u64::from_le_bytes(inp[..8].try_into().unwrap()) as usize;
        *inp = &inp[8..];
        out.push(Dsv4LayerCkpt {
            comp,
            n_comp,
            idx,
            n_idx_comp,
            host_len,
        });
    }
    Ok(out)
}


/// SO-5 T1 (default off): `IG_OUTPUT_HEAD_BATCH=1` selects the batched decode
/// output head of the per-rank batch lane -- one gather, one control
/// projection, one M=R q8_0 lm-head GEMM, one device argmax and ONE
/// (value,index) readback per step, instead of one full output head (and one
/// whole-vocabulary logits readback) per sequence.
///
/// Unset/empty/any value other than exactly "1" keeps the shipped
/// per-sequence head byte for byte, and the switch never reaches the
/// single-sequence lane (only the batch lane's head tail reads it). Read once
/// per process: the head's launch shapes and the batch pool sizing depend on
/// it, so a mid-run flip would silently be a different arm.
pub fn output_head_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_OUTPUT_HEAD_BATCH").is_ok_and(|v| v == "1"))
}

/// SO-5 T1 (default off, diagnostic arm): `IG_OUTPUT_HEAD_BATCH_VERIFY=1`
/// replays ONE row of the batched head through the shipped per-sequence head
/// after every step and requires the two rows to be bitwise identical (every
/// vocabulary logit) with the same token id, aborting the run on the first
/// differing index. It shares `IG_OUTPUT_HEAD_BATCH`'s latch style and costs one
/// extra per-sequence head + a full-vocabulary readback per step, so it is a
/// correctness arm, never a timed one. This is the logits-level drift gate: if
/// the ids of an armed arm differ from the baseline, arming this on the same arm
/// names the row and the index where the batched row diverges instead of leaving
/// it to a token-level bisect.
pub fn output_head_batch_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_OUTPUT_HEAD_BATCH_VERIFY").is_ok_and(|v| v == "1"))
}

/// Stage-2 W4 (default off): `IG_HEAD_CUT2=1` trims the T1 batched decode
/// output head's remaining device tail. It only changes the T1 arm (the switch
/// is read from the T1 head body, which is never entered with
/// `IG_OUTPUT_HEAD_BATCH` unset), so every other lane stays byte for byte:
///
///   * the head's `output_norm` is folded into the q8_0 activation quantize
///     with `rms_norm_quant_q8_0` (the same norm reduction and the same
///     per-block q8_0 expression as the two separate launches, one launch
///     less and no 128 KB norm round trip);
///   * the M=R lm-head GEMM takes `matmul_q8_0_preq8`, a one-warp-per-row
///     body that loads each 34-byte weight block once and reuses it for all R
///     tokens instead of paying the tiled body's 32 byte-granular shared loads
///     per token (measured tail: the M=8 head GEMM is 2.08 ms/step, on the
///     order of the eight per-sequence GEMVs it replaced, i.e. the shared
///     traffic -- not the 529 MB weight read -- dominates);
///   * the argmax and the 8 B/row readback are unchanged (a full-vocabulary
///     argmax cannot be an epilogue of the 16160-block GEMM without a second
///     reduction launch, so the launch count would not drop).
///
/// The per-row arithmetic is unchanged: the preq8 body reproduces the tiled
/// body's rounding (`FMUL; FFMA(+0); FADD` per block, same lane -> block
/// order, same warp tree), so the ids are expected bitwise identical; the
/// optional `IG_HEAD_CUT2_VERIFY=1` arm proves it on device by replaying the
/// same xq/xscale lane through the shipped `matmul_q8_0_preqn` launch and
/// requiring every logit bit to match. Unset / empty / any value other than
/// exactly "1" keeps the T1 path exactly as shipped.
pub fn output_head_cut2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_HEAD_CUT2").is_ok_and(|v| v == "1"))
}

/// Decode lever B, site lm_head (default off): `IG_HEAD_PREQ8_REPACK=1`
/// switches the W4 head GEMM from the shipped 34-byte-block body to the
/// load-time repacked split-plane body with the multi-stage cp.async staging
/// (`cuda/q8_preq8_repack.cuh`).
///
/// The repack is lossless by construction and audited at weight load (byte
/// multiset + per-block (d, qs) bijection, `ig-kernels/src/q8_repack.rs`), and
/// the body keeps the shipped arithmetic statement for statement -- same int8
/// dot, same per-32-K accumulator dump, same lane -> block order, same warp
/// reduction tree -- so the logits are required to be bit-identical, not close.
/// The switch gates BOTH the load-time repack and the call site: unset builds
/// no planes, allocates no extra device memory and leaves the shipped launch
/// byte for byte. It is read from the T1 head body only, so every other lane is
/// untouched even when it is on.
pub fn head_preq8_repack() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_HEAD_PREQ8_REPACK").is_ok_and(|v| v == "1"))
}


/// Stage-2 W4 (default off, diagnostic arm): `IG_HEAD_CUT2_VERIFY=1` replays
/// the batched head's q8_0 GEMM through the shipped `matmul_q8_0_preqn` launch
/// into a second logits buffer after every step and aborts on the first
/// differing f32 bit. It is the logits-level gate for the W4 kernel (the ids
/// are a deterministic argmax of those logits), costs one extra ~2 ms GEMM and
/// two full-vocabulary readbacks per step, and is never a timed arm. Latching
/// style matches `IG_OUTPUT_HEAD_BATCH_VERIFY`; it implies nothing unless both
/// `IG_OUTPUT_HEAD_BATCH=1` and `IG_HEAD_CUT2=1` are armed.
pub fn output_head_cut2_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_HEAD_CUT2_VERIFY").is_ok_and(|v| v == "1"))
}

/// SO-5 T2 (default off): `IG_HEAD_COMPACT=1` compacts the figure-external
/// per-step prefix of the whole-step batch graph lane.
///
/// The shipped prefix rebuilds 43 layers of FMHA page rows and 43 layer
/// descriptor blobs one layer at a time: 172 + 43 tiny pinned H2D copies,
/// 43 `cudaStreamSynchronize` calls (the single pinned stage cannot be
/// rewritten before the previous copy retires), and 172 temporary Vec
/// allocations. The contents depend only on the step-start host mirror plus
/// the deterministic emit schedule, never on the step's tokens, so with the
/// switch on:
///
///   * T2a -- one contiguous host arena per buffer family: FOUR
///     stream-ordered page-table copies + ONE drain (instead of 172/43), and
///     ONE descriptor copy (instead of 43), built into pool-resident scratch
///     (zero per-layer Vec allocations in the steady state);
///   * T2b -- the page-row/descriptor bytes for step n+1 are built during
///     step n, after the launch, while the recorded body runs; the next
///     step's prefix is then a pure upload. The dense pool is never touched
///     early: a step whose pool does not yet cover n+1 rebuilds its page rows
///     in place, exactly as shipped.
///
/// Every device byte the recorded body consumes is unchanged. Unset / empty /
/// any value other than exactly "1" keeps the shipped path byte for byte.
pub fn head_compact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_HEAD_COMPACT").is_ok_and(|v| v == "1"))
}

/// SO-5 T2 (default off, diagnostic arm): `IG_HEAD_COMPACT_VERIFY=1` rebuilds
/// the shipped per-layer descriptor blob next to the compact one on every step
/// and aborts on the first differing consumed byte or emit flag. The page-row
/// identity is pinned by the host unit test
/// `so5_head_compact_page_rows_byte_match`, which exercises the same builder
/// over a synthetic dense table and compares the compact arena with the shipped
/// per-layer arenas byte for byte. This arm costs the whole shipped descriptor
/// pass in addition to the compact one, so it is a correctness arm, never a
/// timed one.
pub fn head_compact_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_HEAD_COMPACT_VERIFY").is_ok_and(|v| v == "1"))
}

/* ---- N1 stage 2 batch host activation buffers + row routing + multi-seq true batch forward ------ */

/// Batch host activation buffers: hold cross-seq stateless (row-level) activations, allocated
/// for batch_max() rows.
/// Separate from `Dsv4Rt` (per-seq sequential state: hc stream, compressor/indexer lanes, SWA
/// ring, KV)
/// -- the batch buffers only hold "per-token row" intermediates, so large in-layer GEMMs/stream
/// processing can cover the whole batch's rows in one launch;
/// parts that need per-token order (SWA ring, compressor step, indexer Comp,
/// visibility mask, attention, MoE expert resolution) are still routed back to the State of the
/// seq they belong to.
pub(super) struct BatchCtx {
    tok: DeviceBuf,           // [T][1] i32 token id
    cur: DeviceBuf,           // [T][n_embd]  embed / hc_pre reduce target / residual
    normed: DeviceBuf,        // [T][n_embd]
    q_rank: DeviceBuf,        // [T][n_lora_q]
    q_rank_norm: DeviceBuf,   // [T][n_lora_q]
    q: DeviceBuf,             // [T][q_dim]
    k: DeviceBuf,             // [T][head_dim]
    v: DeviceBuf,             // [T][head_dim]
    heads: DeviceBuf,         // [T][q_dim] attention output after per-row un-rope
    attn_out: DeviceBuf,      // [T][n_embd]
    ff_out: DeviceBuf,        // [T][n_embd]  merged after per-token-hc_post scatter back
    ff_half: DeviceBuf,       // [T][n_embd]  shared-expert down output scratch
    shared_out: DeviceBuf,    // [T][n_embd]
    moe_blk: DeviceBuf,       // [T][n_embd]  N1-S8 device-resident hook output (written directly by the strategy layer's 8-card gather)
    gate_act: DeviceBuf,      // [T][n_ff_exp]
    up_act: DeviceBuf,        // [T][n_ff_exp]
    ffn_mid: DeviceBuf,       // [T][n_ff_exp]
    router_logits: DeviceBuf, // [T][n_expert]
    // D1: block-level outputs of device-twin routing (written directly by
    // router_select/hash_topk).
    // Replaces the hook throughput path "D2H logits(t x n_expert) + host top-k": host only sees
    // selected/weights (2 x t x k), cutting D2H volume by n_expert/(2k)x.
    route_sel: DeviceBuf, // [batch_max][n_expert_used] i32
    route_wts: DeviceBuf, // [batch_max][n_expert_used] f32
    low: DeviceBuf,           // [T][max(n_out_group*rank, n_idx_head*n_idx_dim)]
    // K1-oproj: grouped-MMQ indices for the 8-bank grouped out projection (IG_OPROJ_MMQ=1).
    // oproj_t/oproj_ncols cache the grouping for the most recent t (the mapping depends only on
    // t).
    oproj_bounds: DeviceBuf,
    oproj_inv: DeviceBuf,
    oproj_dst: DeviceBuf,
    oproj_t: u32,
    oproj_ncols: u32,
    comp_kv: DeviceBuf,       // [T][max comp width]
    comp_sc: DeviceBuf,       // [T][max comp width]
    idx_kv: DeviceBuf,        // [T][idx width]
    idx_sc: DeviceBuf,        // [T][idx width]
    idx_w: DeviceBuf,         // [T][n_idx_head]
    hc_pool: DeviceBuf, // v2 [n_seq*HC_STRIDE][n_hc*n_embd] flat hc state pool, slot = seq_idx*HC_STRIDE + local_pos
    hc_norm: DeviceBuf, // v2 [T][n_hc*n_embd] hc_pre flat-norm output (control projection input, token-major)
    slots: DeviceBuf,   // v2 [T][1] u32 per-row hc slot slots[li] = seq_idx*HC_STRIDE + local_pos
    pos_arr: DeviceBuf, // N1-S11c-1 [T][1] u32 per-row absolute position -- per-row pos index for whole-block RoPE/un-rope
    kv_blk: DeviceBuf, // N1-S11c-2 [batch_max][kv_row(f32)] run-row linear quantization scratch (blk source for batch attention)
    comp_cnt: DeviceBuf, // N1-S11c-2 [T][1] u32 per-row visible comp row count (cumulative emit count within the run)
    qrot_blk: DeviceBuf, // N1-S12a [batch_max][qd] f32 decode-batch turbo qrot output (linear, per-row Pi)
    // N1-S12a [batch_max] descriptor area (attn | cstep_comp | cstep_idx per row).
    // Root cause of the first k25af4 run (20260912-092041): after F3 added the bf16_row/pi
    // fields to Dsv4DecCstep
    // the row width went 40->48B, but the old magic number 144B/row (64+40+40) was not updated
    // -> c16 blob
    // 2560B > 2304B blew the h2d assert (c1 160B happened not to trigger it). Changed to a
    // size_of expression
    // with the same source as blob construction (same-source allocation discipline, prevents
    // further field drift).
    dec_desc: DeviceBuf,
    /// Round five (`IG_PREFILL_IDX_LAYER`, default off): [batch_max] x 48 B
    /// per-run descriptors of the per-layer indexer launch, rebuilt and
    /// uploaded once per layer on the forward's own stream. Allocated at
    /// `size_of` width so the ABI has ONE source in this file (the k25af4
    /// 144/152 drift lesson); untouched while the switch is off.
    idx_desc: DeviceBuf,
    /// The latched switch (`idx_layer_on()`), read once at pool construction
    /// so the layer body never reads the environment inside a batch.
    idx_layer: bool,
    pi_arr: DeviceBuf, // N1-S12a [batch_max][*const f32] per-seq Pi device pointer array (qrot_block input)
    mix: DeviceBuf,    // [T][6*n_hc] control projection
    coef_attn: DeviceBuf, // [T][6*n_hc]
    coef_ffn: DeviceBuf, // [T][6*n_hc]
    /// K2-5c vendored mHC wiring buffers (same as the single-sequence path Dsv4Rt, see its docs);
    /// hc_norm is reused as the raw-stream gather target ([T][4H] f32, same size -- gather
    /// writes the raw stream for the control GEMM to consume; under legacy it is still the
    /// flat-norm output, so the semantics follow the
    /// mhc_dev branch). mhc_dev uses the same gate as Dsv4Rt::new (IG_MHC_LEGACY=1 falls back).
    mhc_hc_bf16: DeviceBuf,   // [T][4H] bf16 residual mirror (shared by pre/post)
    mhc_out_bf16: DeviceBuf,  // [T][4H] bf16 post output (separate, unpack+scatter back to pool)
    mhc_layer_bf16: DeviceBuf, // [T][H] bf16 layer_input out / post x in
    mhc_post_attn: DeviceBuf, // [T][4] f32
    mhc_comb_attn: DeviceBuf, // [T][16] f32
    mhc_post_ffn: DeviceBuf,  // [T][4] f32
    mhc_comb_ffn: DeviceBuf,  // [T][16] f32
    mhc_dev: bool,
    /// Stage-2 W1 (`IG_MHC_FUSE=1`, default off): latched at pool construction
    /// (never read inside a recorded region), so the recorded body replays the
    /// arm it was captured with. False => every hc site keeps the shipped path.
    mhc_fuse: bool,
    /// Stage-2 W1: [batch_max] i32 threadfence-reduction ticket for
    /// `ig_mhc_fuse_pre`. Zeroed here once; the kernel's finisher block leaves
    /// it zeroed after every launch (graph replays included).
    mhc_ctr: DeviceBuf,
    // F5.4: DSpark batch-path hidden capture scratch. dsp_hc = one contiguous
    // run's hc streams gathered ([batch_max][n_hc*n_embd]); dsp_red = plain-mean
    // reduce output ([batch_max][n_embd]), scattered into that seq's
    // Dsv4Dflash.ring. Only emitted when a draft-loaded seq hits a capture layer
    // (zero per-layer cost otherwise).
    dsp_hc: DeviceBuf,
    dsp_red: DeviceBuf,
    // ---- Stage-2 S2a (batch-lane launch merges, all default off) ----
    /// Latched switch set (parsed once at pool construction, never inside a
    /// recorded region). All false => none of the S2a sites is taken.
    fuse: BatchFuse,
    /// S2.2: one q8_0 activation lane for `bc.normed`
    /// ([batch_max][n_embd] int8 bytes + [batch_max][n_embd/32] f32 scales).
    /// Written by the fused norm+quant launch, read by every consumer whose
    /// GEMM route is the legacy q8_0 one.
    xq_normed: DeviceBuf,
    xscale_normed: DeviceBuf,
    /// S2.5: per-row SWA pool slot (`seq` argument of the single-row store).
    /// Written in the block prologue (outside any capture), so the batched
    /// store kernel needs no per-row host work inside the region.
    row_seq: DeviceBuf,
    /// SO-5 T1 (default off, `IG_OUTPUT_HEAD_BATCH=1`): batched decode output
    /// head logits, one contiguous [batch_max][n_vocab] f32 block so ONE
    /// `argmax_rows` launch covers every live row of the step. Pool-resident:
    /// allocated with the rest of the pool (first forward), never inside the
    /// step loop, and a 1-byte placeholder while the switch is off so the
    /// default footprint is unchanged.
    head_logits: DeviceBuf,
    /// SO-5 T1: `argmax_rows` result scratch, one (value, index) pair per row
    /// (8 B/row). Same switch-gated sizing as `head_logits`.
    head_amax: DeviceBuf,
    /// Stage-2 W4 (default off, `IG_HEAD_CUT2_VERIFY=1` + both head switches):
    /// the shipped-`preqn` replay the W4 verify arm diffs against
    /// `head_logits`. Allocated only for that diagnostic arm; a 1-byte
    /// placeholder otherwise so no timed arm pays the extra [batch_max]
    /// [n_vocab] f32 block.
    head_logits_ref: DeviceBuf,
    /// SO-4 third round (default off, `IG_DENSE_LT=1`): e4m3 activation tiles
    /// the cuBLASLt fp8 GEMMs read. One tile per distinct producer in the
    /// layer -- `bc.normed` (q_a/kv/comp kv|score/idx kv|score/gate/up),
    /// `bc.q_rank_norm` (q_b/idx_q_b), `bc.heads` (o_a x8), `bc.low` (o_b) and
    /// `bc.ffn_mid` (down). Pool-resident, allocated with the rest of the pool;
    /// 1-byte placeholders while the switch is off so the default footprint is
    /// unchanged.
    xq_normed_f8: DeviceBuf,
    xq_rank_norm_f8: DeviceBuf,
    xq_heads_f8: DeviceBuf,
    xq_low_f8: DeviceBuf,
    xq_ffn_mid_f8: DeviceBuf,
    /// W0 (default off, `IG_DENSE_INT8=1`): the int8 activation tile the three
    /// legacy q8_0 projections (kv_a, idx_kv, idx_sc) share -- they all read
    /// `bc.normed` -- plus the one-f32 slot the ABI publishes that call's
    /// per-tensor factor in. Pool-resident; 1-byte placeholders while the switch
    /// is off so the default footprint is unchanged.
    xq_normed_i8: DeviceBuf,
    xq_normed_i8_scale: DeviceBuf,
    /// S-Fr3 (default off, `IG_DENSE_BF16=1`): the bf16 activation tile the four
    /// legacy projections (kv_a, idx_kv, idx_sc, idx_proj) share -- they all read
    /// `bc.normed`. Pool-resident; a 1-byte placeholder while the switch is off
    /// so the default footprint is unchanged.
    xq_normed_bf16: DeviceBuf,
    /// Stage-2 round-5 D1 (default off, `IG_NORMQ_FUSE=1`): the fused
    /// `rms_norm_quant_q8_0` lane of `bc.q_rank_norm`
    /// ([batch_max][n_lora_q] int8 bytes + [batch_max][n_lora_q/32] f32
    /// scales), shared by the two consumers of those rows (q_b and idx_q_b)
    /// whose GEMM route is the legacy q8_0 one. Pool-resident; 1-byte
    /// placeholders while the switch is off so the default footprint is
    /// unchanged.
    xq_rank_norm: DeviceBuf,
    xscale_rank_norm: DeviceBuf,
    /// SO-5 T2a (default off, `IG_HEAD_COMPACT=1`): pool-resident descriptor
    /// staging. The shipped prewrite builds one `Vec<u8>` per layer (43 blobs
    /// + 172 temporary Vec allocations) and issues 43 tiny pinned H2Ds; with
    /// the switch on the same blobs are built at their final segment offsets
    /// inside ONE host buffer and uploaded with ONE copy. `None` while the
    /// switch is off, so the default path allocates exactly what it did.
    desc_compact: Option<DescCompact>,
}

/// SO-5 T2a: host + pinned scratch for the whole-block descriptor upload.
/// Every layer's blob is written at `il * batch_max * dec_desc_row_bytes()`
/// (its final device segment offset) and the gaps the shipped per-layer copies
/// never touch are zero. Only the consumed bytes (`..blob.len()` of each
/// segment) are compared by the verify gate.
struct DescCompact {
    /// `[n_layers * batch_max * dec_desc_row_bytes()]` upload image.
    out: Vec<u8>,
    /// One layer's descriptor vectors, cleared and refilled per layer so the
    /// steady state allocates nothing.
    attn: Vec<ig_kernels::Dsv4DecAttn>,
    comp: Vec<ig_kernels::Dsv4DecCstep>,
    idx: Vec<ig_kernels::Dsv4DecCstep>,
    /// `[n_layers][n_runs]` per-layer emit flags (flattened, run order).
    emits: Vec<u32>,
    /// Pinned arena matching `out` (sized `n_layers * batch_max * row_bytes`).
    pin: DeviceBuf,
    /// T2b: the run slots/positions the host image currently describes and
    /// whether it is built for them (`true` = upload-only at the next step).
    built_slots: Vec<u32>,
    built_poss: Vec<u32>,
    built: bool,
}

// The descriptor structs carry raw device pointers by value; like `Graph`,
// `DescCompact` only ever lives in the single batch-lane thread's pool, so it
// is safe to move between threads (it is never dereferenced off-thread).
unsafe impl Send for DescCompact {}

impl DescCompact {
    fn new(n_layers: usize, batch_max: usize, row_bytes: usize) -> Result<DescCompact> {
        Ok(DescCompact {
            out: vec![0u8; n_layers * batch_max * row_bytes],
            attn: Vec::with_capacity(batch_max),
            comp: Vec::with_capacity(batch_max),
            idx: Vec::with_capacity(batch_max),
            emits: Vec::with_capacity(n_layers * batch_max),
            pin: DeviceBuf::alloc_pinned(n_layers * batch_max * row_bytes)?,
            built_slots: vec![0u32; batch_max],
            built_poss: vec![0u32; batch_max],
            built: false,
        })
    }

    fn begin(&mut self) {
        self.attn.clear();
        self.comp.clear();
        self.idx.clear();
        self.emits.clear();
        self.built = false;
    }

    fn ready_for_runs<F, G>(&self, b: usize, slot: F, pos: G) -> bool
    where
        F: Fn(usize) -> u32,
        G: Fn(usize) -> u32,
    {
        if !self.built || b == 0 || b > self.built_slots.len() {
            return false;
        }
        for i in 0..b {
            if self.built_slots[i] != slot(i) || self.built_poss[i] != pos(i) {
                return false;
            }
        }
        true
    }

    fn mark_built_runs<F, G>(&mut self, b: usize, slot: F, pos: G)
    where
        F: Fn(usize) -> u32,
        G: Fn(usize) -> u32,
    {
        for i in 0..b {
            self.built_slots[i] = slot(i);
            self.built_poss[i] = pos(i);
        }
        self.built_slots[b..].fill(0);
        self.built_poss[b..].fill(0);
        self.built = true;
    }
}

impl BatchCtx {
    /// O2 f2c: resident pool allocation (aligned with TRT-LLM BufferManager -- fixed at startup,
    /// zero
    /// allocations at runtime). All row buffers use the `batch_max()` upper bound (unchanged at
    /// runtime once `t_max()` fixes the tier);
    /// hc_pool is sized to the `conc_max() * batch_max()` upper bound
    /// (`n_seq <= conc_max()`, `hc_stride <= batch_max()`, see [`conc_max`]).
    /// Slot addressing still uses the actual hc_stride within a segment; unused
    /// slots are never touched, decoupling the allocation bound from lookup.
    /// Overwrite-style reuse is safe: every forward fully overwrites the rows in use, same pattern
    /// as DEC_STAGE.
    fn alloc(s: &Shape) -> Result<BatchCtx> {
        let qd = s.n_head as usize * s.head_dim as usize;
        let rank = 1024usize; // output_lora_rank (V4 Flash and Pro)
        let comp_w = 2 * s.head_dim as usize; // same cap as Dsv4Rt::new
        let idx_w = 2 * s.n_idx_dim.max(1) as usize;
        let mut g: Result<BatchCtx> = Ok(BatchCtx {
            tok: DeviceBuf::alloc(batch_max() * 4)?,
            cur: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            normed: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            q_rank: DeviceBuf::alloc(batch_max() * s.n_lora_q as usize * 4)?,
            q_rank_norm: DeviceBuf::alloc(batch_max() * s.n_lora_q as usize * 4)?,
            q: DeviceBuf::alloc(batch_max() * qd * 4)?,
            k: DeviceBuf::alloc(batch_max() * s.head_dim as usize * 4)?,
            v: DeviceBuf::alloc(batch_max() * s.head_dim as usize * 4)?,
            heads: DeviceBuf::alloc(batch_max() * qd * 4)?,
            attn_out: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            ff_out: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            ff_half: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            shared_out: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            moe_blk: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            gate_act: DeviceBuf::alloc(batch_max() * s.n_ff_exp as usize * 4)?,
            up_act: DeviceBuf::alloc(batch_max() * s.n_ff_exp as usize * 4)?,
            ffn_mid: DeviceBuf::alloc(batch_max() * s.n_ff_exp as usize * 4)?,
            router_logits: DeviceBuf::alloc(batch_max() * s.n_expert as usize * 4)?,
            route_sel: DeviceBuf::alloc(batch_max() * s.n_expert_used as usize * 4)?,
            route_wts: DeviceBuf::alloc(batch_max() * s.n_expert_used as usize * 4)?,
            low: DeviceBuf::alloc(
                batch_max()
                    * (s.n_out_group as usize * rank)
                        .max(s.n_idx_head as usize * s.n_idx_dim as usize)
                    * 4,
            )?,
            oproj_bounds: DeviceBuf::alloc((s.n_out_group as usize + 1) * 4)?,
            oproj_inv: DeviceBuf::alloc(batch_max() * s.n_out_group as usize * 4)?,
            oproj_dst: DeviceBuf::alloc(batch_max() * s.n_out_group as usize * 4 + 1024)?,
            oproj_t: u32::MAX,
            oproj_ncols: 0,
            comp_kv: DeviceBuf::alloc(batch_max() * comp_w * 4)?,
            comp_sc: DeviceBuf::alloc(batch_max() * comp_w * 4)?,
            idx_kv: DeviceBuf::alloc(batch_max() * idx_w * 4)?,
            idx_sc: DeviceBuf::alloc(batch_max() * idx_w * 4)?,
            idx_w: DeviceBuf::alloc(batch_max() * s.n_idx_head.max(1) as usize * 4)?,
            hc_pool: DeviceBuf::alloc(hc_pool_bytes(
                conc_max(),
                batch_max(),
                s.n_hc as usize,
                s.n_embd as usize,
            ))?,
            hc_norm: DeviceBuf::alloc(batch_max() * (s.n_hc * s.n_embd) as usize * 4)?,
            slots: DeviceBuf::alloc(batch_max() * 4)?,
            pos_arr: DeviceBuf::alloc(batch_max() * 4)?,
            kv_blk: DeviceBuf::alloc(batch_max() * s.head_dim as usize * 4)?, // allocated for the max row width at kvq=0 (f32)
            comp_cnt: DeviceBuf::alloc(batch_max() * 4)?,
            qrot_blk: DeviceBuf::alloc(batch_max() * qd * 4)?,
            // P3 (W1c-2): widened to one segment per execution layer
            // (dec_desc_layer_off) exactly when the whole-step batch graph
            // gate is on at alloc time (the same value Model::load latches),
            // so the graph lane can prewrite every layer's descriptor outside
            // the recorded region. With the gate off the pre-P3 single-segment
            // allocation is kept byte for byte, and the eager body still
            // writes segment 0 either way.
            dec_desc: DeviceBuf::alloc(
                batch_max()
                    * dec_desc_row_bytes()
                    * if ep_graph_default_on() {
                        s.n_exec_layer as usize
                    } else {
                        1
                    },
            )?,
            idx_desc: DeviceBuf::alloc(
                batch_max() * std::mem::size_of::<ig_kernels::Dsv4IdxLayerDesc>(),
            )?,
            idx_layer: idx_layer_on(),
            pi_arr: DeviceBuf::alloc(batch_max() * 8)?,
            mix: DeviceBuf::alloc(batch_max() * 6 * s.n_hc as usize * 4)?,
            coef_attn: DeviceBuf::alloc(batch_max() * 6 * s.n_hc as usize * 4)?,
            coef_ffn: DeviceBuf::alloc(batch_max() * 6 * s.n_hc as usize * 4)?,
            mhc_hc_bf16: DeviceBuf::alloc(batch_max() * (s.n_hc * s.n_embd) as usize * 2)?,
            mhc_out_bf16: DeviceBuf::alloc(batch_max() * (s.n_hc * s.n_embd) as usize * 2)?,
            mhc_layer_bf16: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 2)?,
            mhc_fuse: mhc_fuse_on() && std::env::var_os("IG_MHC_LEGACY").is_none(),
            mhc_ctr: DeviceBuf::alloc(batch_max() * 4)?,
            mhc_post_attn: DeviceBuf::alloc(batch_max() * s.n_hc as usize * 4)?,
            mhc_comb_attn: DeviceBuf::alloc(batch_max() * 16 * 4)?,
            mhc_post_ffn: DeviceBuf::alloc(batch_max() * s.n_hc as usize * 4)?,
            mhc_comb_ffn: DeviceBuf::alloc(batch_max() * 16 * 4)?,
            mhc_dev: std::env::var_os("IG_MHC_LEGACY").is_none(),
            dsp_hc: DeviceBuf::alloc(batch_max() * (s.n_hc * s.n_embd) as usize * 4)?,
            dsp_red: DeviceBuf::alloc(batch_max() * s.n_embd as usize * 4)?,
            fuse: batch_fuse(),
            xq_normed: DeviceBuf::alloc(batch_max() * s.n_embd as usize)?,
            xscale_normed: DeviceBuf::alloc(
                batch_max() * (s.n_embd as usize / 32).max(1) * 4,
            )?,
            row_seq: DeviceBuf::alloc(batch_max() * 4)?,
            // SO-5 T1 (default off): the batched head's logits/argmax scratch.
            // Sized once with the pool; the 1-byte placeholders keep the default
            // (switch off) allocation footprint exactly as it was.
            head_logits: if output_head_batch() {
                DeviceBuf::alloc(batch_max() * s.n_vocab as usize * 4)?
            } else {
                DeviceBuf::alloc(1)?
            },
            head_amax: if output_head_batch() {
                DeviceBuf::alloc(batch_max() * 8)?
            } else {
                DeviceBuf::alloc(1)?
            },
            // Stage-2 W4 verify arm only: a second logits block the shipped
            // preqn replay writes; no timed arm allocates it.
            head_logits_ref: if output_head_batch()
                && output_head_cut2()
                && output_head_cut2_verify()
            {
                DeviceBuf::alloc(batch_max() * s.n_vocab as usize * 4)?
            } else {
                DeviceBuf::alloc(1)?
            },
            // SO-5 T2a (default off): the whole-block descriptor staging.
            // Pool-resident, sized to the same per-layer segments `dec_desc`
            // carries; off => None and the shipped per-layer path is byte for
            // byte.
            desc_compact: if head_compact() && ep_graph_default_on() {
                Some(DescCompact::new(
                    s.n_exec_layer as usize,
                    batch_max() as usize,
                    dec_desc_row_bytes(),
                )?)
            } else {
                None
            },
            // SO-4 third round (default off): the fp8 activation tiles. Sized
            // once with the pool at the widest producer of each kind; the
            // 1-byte placeholders keep the switch-off footprint exactly as it
            // was.
            xq_normed_f8: if dense_lt_on() {
                DeviceBuf::alloc(batch_max() * s.n_embd as usize)?
            } else {
                DeviceBuf::alloc(1)?
            },
            xq_rank_norm_f8: if dense_lt_on() {
                DeviceBuf::alloc(batch_max() * s.n_lora_q as usize)?
            } else {
                DeviceBuf::alloc(1)?
            },
            xq_heads_f8: if dense_lt_on() {
                DeviceBuf::alloc(batch_max() * qd)?
            } else {
                DeviceBuf::alloc(1)?
            },
            xq_low_f8: if dense_lt_on() {
                DeviceBuf::alloc(
                    batch_max()
                        * (s.n_out_group as usize * rank)
                            .max(s.n_idx_head as usize * s.n_idx_dim as usize),
                )?
            } else {
                DeviceBuf::alloc(1)?
            },
            xq_ffn_mid_f8: if dense_lt_on() {
                DeviceBuf::alloc(batch_max() * s.n_ff_exp as usize)?
            } else {
                DeviceBuf::alloc(1)?
            },
            // W0 (default off): the int8 activation tile + its per-call factor
            // slot. Same switch-gated sizing discipline as the fp8 tiles above.
            xq_normed_i8: if dense_int8_on() {
                DeviceBuf::alloc(batch_max() * s.n_embd as usize)?
            } else {
                DeviceBuf::alloc(1)?
            },
            xq_normed_i8_scale: if dense_int8_on() {
                DeviceBuf::alloc(8)?
            } else {
                DeviceBuf::alloc(1)?
            },
            // S-Fr3 (default off): the bf16 activation tile. Same switch-gated
            // sizing discipline as the int8 tile above (2 B per element).
            xq_normed_bf16: if dense_bf16_on() {
                DeviceBuf::alloc(batch_max() * s.n_embd as usize * 2)?
            } else {
                DeviceBuf::alloc(1)?
            },
            // Stage-2 round-5 D1 (default off): the fused q_rank_norm lane.
            // Same switch-gated sizing discipline as the tiles above.
            xq_rank_norm: if normq_fuse_on() {
                DeviceBuf::alloc(batch_max() * s.n_lora_q as usize)?
            } else {
                DeviceBuf::alloc(1)?
            },
            xscale_rank_norm: if normq_fuse_on() {
                DeviceBuf::alloc(batch_max() * (s.n_lora_q as usize / 32).max(1) * 4)?
            } else {
                DeviceBuf::alloc(1)?
            },
        });
        // Stage-2 W1: the fused pre entry's ticket buffer starts zeroed. Every
        // launch restores it (the finisher block), so this is the only clear a
        // process ever needs -- a captured graph replay must find exactly the
        // state a fresh launch does.
        let mut g = g.map_err(|e| format!("BATCH_CTX alloc: {e}"))?;
        if g.mhc_fuse {
            ig_kernels::mhc_fuse_ctr_clear(&mut g.mhc_ctr, batch_max() as u32)
                .map_err(|e| format!("MHC_FUSE ctr clear: {e}"))?;
        }
        Ok(g)
    }
}

// N1-S9c: pinned D2H scratch + event for the batch-path host route seam. `BatchCtx` is rebuilt
// every forward,
// so this is reused across forwards with capacity grown on demand (not repeating the lesson of
// `DistScratch` being rebuilt every forward at 27-47ms);
// size = block rows x n_expert x 4 (64KB at in=512/IG_T_MAX=64). One
// record + one sync per seam, so overwrite-style reuse is safe.
// Mutex (not thread_local): the guard must live across the three phases "issue -> shared
// experts -> harvest",
// and a `Ref` cannot escape `LocalKey::with`; forward is single-threaded, the lock only guards
// against future reentrancy.
//
// **R2a-2 (S7): the former `static ROUTE_STAGE` has moved to per-owner
// `owner_ctx::OwnerStores::route_stage`**, semantics unchanged -- during the single-owner phase
// `owner_stores()` is still the unique `&'static` instance, so the guard is still
// `MutexGuard<'static, Option<(DeviceBuf, XEvent)>>`, and the type of `RouteSeam.stage` is
// unchanged.

/// Stage-2 round-2 A1 (`IG_BATCH_UPLOAD_BATCH`, default off): one small-table
/// upload on the continuous-batch prefill path.
///
/// Switch off: exactly the shipped `DeviceBuf::write` (pageable source, drains
/// the per-thread stream) -- the off path stays byte for byte, including the
/// error text.
///
/// Switch on: staged into this owner's pinned arena at a fresh offset and
/// queued as one asynchronous H2D, with NO drain. The arena's disjoint regions
/// are what make that sound (the shipped paths reuse a single pinned stage and
/// therefore have to drain before the next upload overwrites it); the caller
/// drains once at its chunk boundary (`upload_chunk_drain`).
fn upload_table(dst: &mut DeviceBuf, off: usize, data: &[u8]) -> Result<()> {
    if !crate::batch_upload::on() {
        return Ok(dst.write(off, data)?);
    }
    super::owner_ctx::OwnerStores::upload_stage_write(dst, off, data)?;
    Ok(())
}

/// Stage-2 round-2 A1: the chunk boundary. ONE stream drain retires every
/// staged upload of the block; a no-op while the switch is off (the shipped
/// path already drained per upload) and when nothing is pending.
fn upload_chunk_drain() -> Result<()> {
    if !crate::batch_upload::on() {
        return Ok(());
    }
    super::owner_ctx::OwnerStores::upload_flush_and_sync()?;
    Ok(())
}

/// N1-S12γ: pinned scratch for decode batch-path descriptor upload (dec_desc blob / pi_arr),
/// a process-level static reused across forwards (`BatchCtx` is rebuilt every forward, and
/// `cudaHostAlloc` is ms-scale
/// page locking; paying it every forward would eat all the gain -- same lesson as
/// `ROUTE_STAGE`). Fixed capacity
/// `batch_max()*(dec_desc_row_bytes()+8)`B: [0, row*max) = dec_desc blob,
/// [row*max, +8*max) = pi_arr; `batch_max()` is constant at runtime so one allocation covers
/// the whole run
/// (row width shares its source with the dec_desc allocation, `dec_desc_row_bytes()` -- the
/// first k25af4 run's
/// c16 overrun was the two magic numbers 144/152 drifting apart; now unified). Overwrite safety
/// (sync-point argument):
/// both kinds of copy are on the main-card per-thread stream, and the layer-tail route seam (the
/// per-layer router D2H, a synchronous
/// drain) guarantees a seam is ordered between any dec_desc copy and the next layer's overwrite;
/// cross-step
/// pi_arr overwrites are covered by the step-tail sampling logits readback drain (likewise
/// between prefill blocks by the per-layer seam).
/// A synchronous `write` (before the S12 re-measurement) drained the whole main-card stream each
/// time -- the bulk of the c16 gen comp segment's
/// 3.03ms/layer was exactly this.
/// Lock per-owner `owner_ctx::OwnerStores::dec_stage` and lazily allocate (once on the first
/// forward).
fn dec_stage() -> std::result::Result<std::sync::MutexGuard<'static, Option<DeviceBuf>>, String> {
    let mut g = super::owner_ctx::owner_stores()
        .dec_stage
        .lock()
        .map_err(|_| "DEC_STAGE poisoned".to_string())?;
    if g.is_none() {
        *g = Some(
            DeviceBuf::alloc_pinned(batch_max() * (dec_desc_row_bytes() + 8))
                .map_err(|e| format!("DEC_STAGE alloc: {}", e.0))?,
        );
    }
    Ok(g)
}

/// O2 f2c: BatchCtx resident pool. `BatchCtx::alloc` rebuilt every forward -> every cudaMalloc
/// gives a new
/// address -> pointers baked during CUDA Graph capture become invalid at replay. Aligned with
/// TRT-LLM BufferManager's
/// build-time fixing: allocate once on the first forward, reuse at runtime, zero allocations and
/// zero branches (project philosophy "no
/// dynamism, fix at startup"). Same pattern as the pre-migration DEC_STAGE/ROUTE_STAGE (now all
/// per-owner
/// `Mutex<Option<..>>`): overwrite-style reuse is safe. Forward is single-threaded; the lock only
/// guards against future reentrancy.
/// Lock per-owner `owner_ctx::OwnerStores::batch_ctx_stage` and lazily allocate (once on the
/// first forward).
fn batch_ctx_stage(
    s: &Shape,
) -> std::result::Result<std::sync::MutexGuard<'static, Option<BatchCtx>>, String> {
    let mut g = super::owner_ctx::owner_stores()
        .batch_ctx_stage
        .lock()
        .map_err(|_| "BATCH_CTX_STAGE poisoned".to_string())?;
    if g.is_none() {
        *g = Some(
            BatchCtx::alloc(s).map_err(|e| format!("BATCH_CTX_STAGE alloc: {e}"))?,
        );
    }
    Ok(g)
}

/// N1-S9c: state held after a seam is issued and before it is harvested (issue time / f32
/// element count / scratch guard).
struct RouteSeam {
    t0: std::time::Instant,
    f32s: usize,
    /// D1: for a device-twin seam (true) the stage layout = [selected(i32 bits) | weights(f32)],
    /// `n_slot` 4-byte entries each; false = old host-logits seam (first `f32s` f32 = t x
    /// n_expert).
    dev: bool,
    /// D1: t * n_expert_used -- element count of each of the device-twin seam's two buffers.
    n_slot: usize,
    stage: std::sync::MutexGuard<'static, Option<(DeviceBuf, ig_kernels::XEvent)>>,
}

/// Row -> seq routing: each token row records its seq, absolute position and token id (needed
/// for MoE routing).
/// In-batch row order = construction order (seqs contiguous); the forward cuts sub-batches by
/// batch_max() and routes rows within layers.
pub(super) struct RowPlan {
    pub seq: usize, // seq index of the row (index into the batch tuple)
    pub pos: u32,   // absolute position of the row
    pub tok: u32,   // token id of the row
}

/// N1-S3 cross-seq packing (pure function, covered by host unit tests): input is the row count of
/// each unit in construction order
/// (unit = maximal contiguous row segment (seq, T_MAX sub-block), rows <= `batch_max`); output is
/// a list of **unit-index**
/// ranges. Greedy: close a block only when adding the next unit would exceed `batch_max`.
/// Invariants: units within a block
/// are contiguous (units are never split across blocks, keeping MoE n_tok identical to serial
/// per-block), block rows <= `batch_max`,
/// total rows conserved; adjacent units of the same seq always sum to > `batch_max` (a
/// non-final chunk always has a full T_MAX rows),
/// so contiguous rows of the same seq within a block always belong to the same chunk -- the
/// group boundary of batch-path MoE grouping by seq == chunk boundary.
fn pack_units(units: &[usize], batch_max: usize) -> Vec<(usize, usize)> {
    let mut blocks = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_rows = 0usize;
    for (ui, &ulen) in units.iter().enumerate() {
        debug_assert!(
            ulen <= batch_max,
            "unit rows {ulen} exceed batch_max {batch_max} (requires batch_max >= t_max)"
        );
        if cur_rows > 0 && cur_rows + ulen > batch_max {
            blocks.push((cur_start, ui));
            cur_start = ui;
            cur_rows = 0;
        }
        cur_rows += ulen;
    }
    if cur_start < units.len() {
        blocks.push((cur_start, units.len()));
    }
    blocks
}

// ===== k2v5dbg10 FAULTPIN forensics (diagnostic only, zero overhead by default) =====
// Chain of lessons: dbg8/dbg9 showed that every "drain-type" switch (cudaDeviceSynchronize)
// cures the race through
// host stalls (all four drain points pass, the block-head drain does not), so it cannot tell
// "ordering fix"
// from "timing perturbation". FAULTPIN instead uses a **zero-stall** probe: record an XEvent at
// batch-path segment boundaries
// + non-blocking cudaEventQuery (0=done/600=NotReady/700=context corrupted).
// Sticky 700 makes any later call on a corrupted context fail immediately, so per-segment
// record+query
// can locate the faulting segment **without perturbing race timing**. Segment boundaries
// (in time order):
//   emb (block-level embed/hc rebuild) -> pre (layer attn half + hc_post attn) -> router (GEMM)
//   -> group loop [stg (group staging) -> ev_in (primary inbound) -> tier kernels ->
//   ev_out (tier gather-back) -> postmoe (primary consumer)] -> hc (layer hc_post
//   ffn) -> head (no pin before head -- rc=1 with no FAULTPIN line points to the head segment).
// ev_in/ev_out reuse the handshake events (queried right after each group's moe call inside
// the group loop, so the event is always
// that group's latest record); other pin events are re-recorded per segment.
thread_local! {
    static FAULTPIN: std::cell::RefCell<Option<FaultPins>> =
        const { std::cell::RefCell::new(None) };
}

struct FaultPins {
    emb: ig_kernels::XEvent,
    pre: ig_kernels::XEvent,
    router: ig_kernels::XEvent,
    stg: ig_kernels::XEvent,
    postmoe: ig_kernels::XEvent,
    hc: ig_kernels::XEvent,
}

/// FAULTPIN segment boundary: record + non-blocking query + **full trace printout**.
/// Trace reading (sticky 700 = context-level; the first 700 pin only gives the host position
/// where "the fault has already fired";
/// the fault's **launch** point is earlier -- host lead = launch queue depth, so a single 700
/// is not enough to pin the segment): pins land on PTDS (= the kernel compute stream), so
/// stream order is meaningful --
///   rc=0   device has passed this pin: **all earlier work completed healthily** -> the last rc=0
///          pin = lower bound of the faulting kernel in stream order (hard evidence);
///   rc=600 device not there yet (host ahead) -> the 0->600 transition within a block = the point
///          where host overtook,
///          length of the 600 region = measured lead;
///   rc=700 context already broken -> first hit = host position when the fault fired (upper
///          bound).
/// Faulting segment ∈ (last 0, first 700/crash point], width <= lead -- intersect over multiple
/// reps
/// to tighten (the crash point is structurally fixed: dbg3 6/6 at the same point).
fn fp_pin(e: &ig_kernels::XEvent, layer: i64, seg: &str, ctx: &str) -> Result {
    if let Err(err) = e.record() {
        println!("FAULTPIN hit seg={seg} layer={layer} {ctx} phase=record err={err}");
        return Err(format!("FAULTPIN seg={seg} layer={layer} {ctx} (record) {err}").into());
    }
    let rc = e.query_raw();
    if rc == 0 || rc == 600 {
        println!("FAULTPIN pin seg={seg} layer={layer} {ctx} rc={rc}");
        Ok(())
    } else {
        println!("FAULTPIN hit seg={seg} layer={layer} {ctx} phase=query rc={rc}");
        Err(format!("FAULTPIN seg={seg} layer={layer} {ctx} (query) rc={rc}").into())
    }
}

/// FAULTPIN runs the pin on the existing closure (skipped if uninitialized -- the zero-overhead
/// path in off mode).
fn fp_with(f: impl FnOnce(&FaultPins) -> Result) -> Result {
    FAULTPIN.with(|c| match c.borrow().as_ref() {
        Some(p) => f(p),
        None => Ok(()),
    })
}


/// The multi-seq true-batch forward (v2).
///
/// `batch[i] = (that seq's State, that seq's incremental tokens, absolute start position of the
/// increment)`. Each seq's
/// hc stream / SWA ring / compressor / indexer state stays in its own `State.dsv4`; batch host
/// activations (embed,
/// attn projections, ffn inputs and other large GEMMs) run on `BatchCtx` in one launch over
/// rows across seqs, and the in-layer
/// sequential state machines (RoPE/ring append/compression step/attention/MoE expert
/// resolution) are routed by row back to their seq.
///
/// N1-S3: rows are cut into sub-batches by **cross-seq packing** -- unit = (seq, T_MAX sub-block)
/// (the call granularity of one serial dsv4_moe),
/// block = complete units greedily packed into <= `batch_max()` rows; decode with conc <=
/// `batch_max()`
/// is always a single block (the old behavior cut hard at unit boundaries, so conc=8 decode was 8
/// single-row t=1 blocks).
///
/// the hc stream is rebuilt per row into its seq's hc slot (`slot = seq_idx*HC_STRIDE + local_pos`),
/// hc_pre/hc_post address slots in batch; no shared batch hc buffer and no
/// gather/scatter at the forward boundary.
///
/// returns per-seq **last-token** vocabulary logits, as long as `forward_batch(..., want_logits=true)`.
#[allow(clippy::too_many_arguments)]
/// R4-5d-2a P2: block setup products (extracted from forward_dsv4_batch_impl block head).
struct BlockState<'a> {
    block: &'a [RowPlan],
    t: u32,
    fp_mode: u8,
    slots: Vec<u32>,
    runs: Vec<(usize, usize, usize)>,
    kvq: u32,
    kvq_rot: bool,
    dec_shaped: bool,
    graphable: Box<dyn Fn(usize) -> bool + 'a>,
    gates_all_closed: bool,
    f3g: Option<std::sync::MutexGuard<'static, Option<super::paged_kv::F3Ctx>>>,
}


/// SO-5 T1: the first index at which two logit rows differ by BITS, or `None`.
/// Bit comparison (not `==`) so `-0.0` vs `0.0` and a NaN payload count as drift
/// instead of hiding; a length mismatch reports the shorter length as the index.
fn first_logit_drift(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
}

/// SO-5 T1: the width gate of the batched output head. `rows` block rows cover
/// `live` sequences; the head needs exactly one row per sequence (a multi-seq
/// decode block), between 2 and [`super::DP_BATCH_MAX_SEQS`] rows, and never the
/// 2-row width (see [`Model::output_head_batch_plan`]).
///
/// The 1-row call is refused on purpose: the R=1 control arm and a
/// single-sequence prefill chunk share that shape (`forward_dp_batch_states`
/// admits both), and this head has no way to tell them apart, while the prefill
/// caller reads the logits it gets back. A 1-row decode step therefore keeps the
/// shipped head -- the batched arm is the multi-sequence step this item is about.
fn head_batch_rows_ok(rows: usize, live: usize) -> bool {
    rows == live && (2..=super::DP_BATCH_MAX_SEQS).contains(&rows) && rows != 2
}

/// SO-5 T1: row -> sequence map of the batched output head, or `None` when the
/// block is not a one-row-per-sequence decode block (`last[li]` is the block
/// row's "incremental last row of its sequence" predicate). Pure host: the
/// per-row scatter of the device ids and the per-sequence equivalence of the
/// batched GEMM rows are both decided here, so a host test can drive it.
fn head_batch_row_map(block: &[RowPlan], live: usize, last: &[bool]) -> Option<Vec<usize>> {
    if block.is_empty() || block.len() != live || last.len() != block.len() {
        return None;
    }
    let mut row_seq = vec![usize::MAX; block.len()];
    let mut seen = vec![false; live];
    for (li, rp) in block.iter().enumerate() {
        if rp.seq >= live || seen[rp.seq] || !last[li] {
            return None;
        }
        seen[rp.seq] = true;
        row_seq[li] = rp.seq;
    }
    Some(row_seq)
}

/// SO-5 T1 (host test): the reduction-order argument behind the bitwise claim,
/// as an executable invariant. Both the n_tok = 1 warp8 kernel and the tiled
/// kernel accumulate one lane's block terms in this order
///
/// ```text
/// lane L: blocks L, L+32, L+64, ...   (left-associated, in that order)
/// ```
///
/// because a tiled slab is 32 blocks wide (`DS_Q8_SLAB_BLOCKS`) and each lane
/// handles exactly one block per slab (`for b = lane; b < bn; b += 32` with
/// `bn <= 32` is one iteration), so the tiled `acc[t] += a` chain visits the
/// same blocks in the same order. The terminal reduction is the same
/// `warp_sum_f32` shuffle-down chain in both kernels, modelled here as well, so
/// this returns whether the row's final f32 is bit-identical under both orders.
/// `blocks` = 128 is the production q8_0 head (`in_dim` 4096, block 32).
#[cfg(test)]
fn q8_batch_row_order_matches_warp8(terms: &[f32], blocks: usize) -> bool {
    debug_assert_eq!(terms.len(), blocks);
    // n_tok = 1 warp8: `for b in (lane..blocks).step_by(32) { acc += terms[b] }`.
    let warp8 = |lane: usize| -> f32 {
        let mut acc = 0.0f32;
        let mut b = lane;
        while b < blocks {
            acc += terms[b];
            b += 32;
        }
        acc
    };
    // Tiled: one 32-block slab per iteration, one term per lane per slab,
    // `acc += a` with `a = 0 + term` -- the same left-associated order.
    let tiled = |lane: usize| -> f32 {
        let mut acc = 0.0f32;
        for s in 0..blocks.div_ceil(32) {
            let mut a = 0.0f32;
            let b = s * 32 + lane;
            if b < blocks {
                a += terms[b];
            }
            acc += a;
        }
        acc
    };
    // `warp_sum_f32`: for offset 16,8,4,2,1: v[lane] += v[lane + offset] (all
    // lanes read the pre-step values, hence the copy).
    let warp_sum = |lane_acc: &dyn Fn(usize) -> f32| -> f32 {
        let mut v: Vec<f32> = (0..32).map(lane_acc).collect();
        for off in [16usize, 8, 4, 2, 1] {
            let prev = v.clone();
            for i in 0..off {
                v[i] = prev[i] + prev[i + off];
            }
        }
        v[0]
    };
    let w8: Vec<f32> = (0..32).map(warp8).collect();
    let tl: Vec<f32> = (0..32).map(tiled).collect();
    w8.iter().zip(&tl).all(|(a, b)| a.to_bits() == b.to_bits())
        && warp_sum(&warp8).to_bits() == warp_sum(&tiled).to_bits()
}

/* ---- N1-S1 diag: IG_TRACE read-only diagnostic dump (off by default, zero overhead) ------------------------
 *
 * Purpose: locate the first operator with a nonzero difference when an A/B comparison FAILs.
 * When enabled, forward_dsv4_batch dumps, at each (block, layer, key
 * operator) point, the first K floats of the row's main buffer (tok-major) and of its hc_pool
 * slot content (slot-major)
 * to a text file, for aligned comparison of conc=N vs conc=1 at the same (pos,tok). Read-only,
 * changes no values, does not affect the A/B comparison.
 *
 * Environment variables:
 *   IG_TRACE=1          enable (default off)
 *   IG_TRACE_OUT=path   output file (default /tmp/ig_trace_batch.log, appended)
 *   IG_TRACE_SEQ=n      only dump this seq (default all)
 *   IG_TRACE_K=n        first K floats per row (default 8)
 *   IG_TRACE_LAYERS=n   only dump layers <= n (default 2)
 * ------------------------------------------------------------------------------- */
struct BatchTrace {
    on: bool,
    f: Option<std::fs::File>,
    seq: usize,
    k: usize,
    max_layer: i64,
    n_hc: usize,
    n_embd: usize,
}

impl BatchTrace {
    fn new(s: &Shape) -> BatchTrace {
        let on = std::env::var_os("IG_TRACE")
            .map(|v| v != "0")
            .unwrap_or(false);
        let f = if on {
            let p = std::env::var("IG_TRACE_OUT")
                .unwrap_or_else(|_| "/tmp/ig_trace_batch.log".to_string());
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
        } else {
            None
        };
        let seq = std::env::var("IG_TRACE_SEQ")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let k = std::env::var("IG_TRACE_K")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let max_layer = std::env::var("IG_TRACE_LAYERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        BatchTrace {
            on,
            f,
            seq,
            k,
            max_layer,
            n_hc: s.n_hc as usize,
            n_embd: s.n_embd as usize,
        }
    }

    fn header(&mut self, n_seq: usize, hc_stride: u32, toks: &[usize], blocks: usize) {
        if !self.on {
            return;
        }
        use std::io::Write as _;
        let f = self.f.as_mut().unwrap();
        let _ = writeln!(
            f,
            "CALL n_seq={n_seq} hc_stride={hc_stride} toks={toks:?} blocks={blocks}"
        );
    }

    /// Dump the main buffer and hc_pool slot content of every row (in-block row order li).
    /// `buf` is tok-major (`row_stride` elements/row); hc_pool is read by slot slots[li].
    fn dump(
        &mut self,
        bc: &BatchCtx,
        block: &[RowPlan],
        slots: &[u32],
        layer: i64,
        tag: &str,
        buf: &DeviceBuf,
        row_stride: usize,
    ) -> Result {
        if !self.on || layer > self.max_layer {
            return Ok(());
        }
        use std::fmt::Write as _;
        use std::io::Write as _;
        ig_kernels::sync()?;
        let s = self.n_hc * self.n_embd;
        let k = self.k.min(s);
        let f = self.f.as_mut().unwrap();
        for (li, rp) in block.iter().enumerate() {
            if self.seq != usize::MAX && rp.seq != self.seq {
                continue;
            }
            let slot = slots[li] as usize;
            let bv = buf.read_f32_at(li * row_stride, k)?;
            let pv = bc.hc_pool.read_f32_at(slot * s, k)?;
            let mut line = String::new();
            let _ = write!(
                line,
                "tag={tag} layer={layer} seq={} pos={} tok={} slot={slot} buf=[",
                rp.seq, rp.pos, rp.tok
            );
            for (j, x) in bv.iter().enumerate() {
                if j > 0 {
                    line.push(',');
                }
                let _ = write!(line, "{x:.6}");
            }
            line.push_str("] pool=[");
            for (j, x) in pv.iter().enumerate() {
                if j > 0 {
                    line.push(',');
                }
                let _ = write!(line, "{x:.6}");
            }
            line.push_str("]");
            let _ = writeln!(f, "{line}");
        }
        Ok(())
    }
}

/// K3: one grouped MMQ (dispatching to the MXFP4 / Q8_0 entry by weight quantization). All call
/// sites are inside
/// the single-card staging path (`w_slab` is `st.staging`, `w_off` is the byte offset of the
/// expert tensor's first block);
/// when the entry rejects (arg/scratch) it returns false and the caller falls back to legacy.
#[allow(clippy::too_many_arguments)]
fn moe_mmq_pair(
    out: &mut DeviceBuf,
    w_slab: &DeviceBuf,
    w_off: usize,
    x: &DeviceBuf,
    x_off: usize,
    quant: u32,
    ids_src1_inv: &DeviceBuf,
    ids_dst: &DeviceBuf,
    expert_bounds: &DeviceBuf,
    in_dim: u32,
    out_dim: u32,
    n_tok: u32,
    n_used: u32,
    n_expert: u32,
    ncols_max: u32,
    // W-C: number of valid compact rows (`ids_dst.len()`); the scatter
    // contraction and y scratch size to this, masked pairs excluded.
    n_valid_rows: u32,
) -> bool {
    if quant == ig_kernels::QUANT_MXFP4 {
        ig_kernels::mmq_mxfp4_grouped_at(
            out, 0, w_slab, w_off, x, x_off, ids_src1_inv, ids_dst, expert_bounds, in_dim, out_dim,
            n_tok, n_used, n_expert, ncols_max, n_valid_rows,
        )
    } else {
        ig_kernels::mmq_q8_0_grouped_at(
            out, 0, w_slab, w_off, x, x_off, ids_src1_inv, ids_dst, expert_bounds, in_dim, out_dim,
            n_tok, n_used, n_expert, ncols_max, n_valid_rows,
        )
    }
}

/// S4-lite-K2 (a): pinned MMQ tile width for the grouped Q8-static expert
/// chain (`IG_MOE_MMQ_EP_J`). Unset/invalid keeps 8 columns, the narrowest
/// MXFP4/Q8_0 tile the vendored configs have; a pinned narrow tile lets the
/// empty column tiles exit immediately instead of sweeping the padded budget.
/// Read through the capture guard so a frozen value is what the graph replays.
fn moe_mmq_ep_j() -> u32 {
    ig_kernels::ep_capture_guard::env_os("IG_MOE_MMQ_EP_J")
        .and_then(|v| v.to_str().and_then(|s| s.trim().parse::<u32>().ok()))
        .filter(|&j| (8..=128).contains(&j) && j % 8 == 0)
        .unwrap_or(8)
}

/// S4-lite-K2 (a) negative-test injector (`IG_MOE_MMQ_EP_TEST_OOB=1`): hands
/// the MMQ entry an out-of-range compact-row count so the S6 fail-loud guard
/// is exercised on real hardware. The refusal must print IG_MOE_MMQ_EP_OOB and
/// keep the legacy result; a silently truncated layer is the failure signature.
fn moe_mmq_ep_test_oob() -> bool {
    ig_kernels::ep_capture_guard::env_os("IG_MOE_MMQ_EP_TEST_OOB")
        .and_then(|v| v.to_str().map(|s| s != "0"))
        .unwrap_or(false)
}

/// One-shot loud refusal marker, so a lane that falls back does not spam 43
/// lines per token while still leaving an unambiguous diagnostic.
fn mmq_ep_refused(which: &str) {
    use std::sync::atomic::{AtomicBool, Ordering};
    static REFUSED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    let idx = if which == "gate/up" { 0 } else { 1 };
    if !REFUSED[idx].swap(true, Ordering::Relaxed) {
        if moe_mmq_ep_test_oob() {
            eprintln!(
                "ds: IG_MOE_MMQ_EP_OOB injected out-of-range row count refused by the {which} entry - fail-loud, legacy result kept, nothing truncated"
            );
        } else {
            eprintln!("ds: IG_MOE_MMQ_EP {which} refused - legacy fallback");
        }
    }
}

/// S4-lite-K2 (a): dispatch one grouped-MMQ GEMM to the entry matching the
/// slab weight quant. Both entries share the
/// (in_dim, out_dim, n_tok, n_used, n_expert, ncols_max, n_valid_rows, j_force)
/// contract and return false on a refusal, so the caller keeps the legacy
/// kernel for that layer.
#[allow(clippy::too_many_arguments)]
fn mmq_ep_gemm(
    out: &mut ig_kernels::DeviceBuf,
    quant: u32,
    w: &ig_kernels::DeviceBuf,
    w_off: usize,
    x: &ig_kernels::DeviceBuf,
    x_off: usize,
    inv: &ig_kernels::DeviceBuf,
    dst: &ig_kernels::DeviceBuf,
    bounds: &ig_kernels::DeviceBuf,
    in_dim: u32,
    out_dim: u32,
    n_tok: u32,
    n_used: u32,
    n_expert: u32,
    ncols_max: u32,
    n_valid_rows: u32,
    j_force: u32,
) -> bool {
    if quant == ig_kernels::QUANT_MXFP4 {
        ig_kernels::mmq_mxfp4_grouped_at_j(
            out, 0, w, w_off, x, x_off, inv, dst, bounds, in_dim, out_dim, n_tok, n_used,
            n_expert, ncols_max, n_valid_rows, j_force,
        )
    } else {
        ig_kernels::mmq_q8_0_grouped_at_j(
            out, 0, w, w_off, x, x_off, inv, dst, bounds, in_dim, out_dim, n_tok, n_used,
            n_expert, ncols_max, n_valid_rows, j_force,
        )
    }
}

/// K3 S1′: map each (token,slot) expert in `selected` to its local index in `distinct`
/// (ascending, deduplicated)
/// -- i.e. the MMQ grouped channel index, which is also the layout order of S1′ staging.
/// The caller already guarantees via the `IG_MOE_MMQ` gate that all of `selected` falls within
/// `distinct`.
pub fn moe_mmq_local_ids(distinct: &[i32], selected: &[i32]) -> Vec<u32> {
    selected
        .iter()
        .map(|&e| {
            distinct
                .binary_search(&e)
                .expect("selected expert missing from distinct") as u32
        })
        .collect()
}

/// Masked sibling of [`moe_mmq_local_ids`]: a negative `selected` slot (the
/// fixed-receive padding rows use `-1`) carries through as `-1` and never
/// reaches the `distinct` binary search. Valid slots map to the same local
/// channel as the dense variant.
pub fn moe_mmq_local_ids_masked(distinct: &[i32], selected: &[i32]) -> Vec<i32> {
    selected
        .iter()
        .map(|&e| {
            if e < 0 {
                -1
            } else {
                distinct
                    .binary_search(&e)
                    .expect("selected expert missing from distinct") as i32
            }
        })
        .collect()
}

/// K3: build MMQ grouped indices from per-(token,slot) expert ids (compare llama.cpp
/// `ggml_cuda_mul_mat_id`: compressed rows grouped by expert, original pair order kept within
/// an expert).
/// `expert_of_pair` has length N = n_tok*n_used, values ∈ 0..n_expert.
/// Returns `(expert_bounds[n_expert+1], ids_dst[N], ids_src1_inv[N], ncols_max)`.
pub fn moe_mmq_group(
    expert_of_pair: &[u32],
    n_expert: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, u32) {
    let n = expert_of_pair.len();
    let mut counts = vec![0u32; n_expert];
    for &e in expert_of_pair {
        debug_assert!((e as usize) < n_expert, "expert id out of range");
        counts[e as usize] += 1;
    }
    let mut bounds = vec![0i32; n_expert + 1];
    for e in 0..n_expert {
        bounds[e + 1] = bounds[e] + counts[e] as i32;
    }
    let mut ids_dst = vec![0i32; n];
    let mut ids_src1_inv = vec![0i32; n];
    let mut cursor: Vec<i32> = bounds[..n_expert].to_vec();
    for (pair, &e) in expert_of_pair.iter().enumerate() {
        let c = cursor[e as usize];
        ids_dst[c as usize] = pair as i32;
        ids_src1_inv[pair] = c;
        cursor[e as usize] += 1;
    }
    let ncols_max = (0..n_expert)
        .map(|e| (bounds[e + 1] - bounds[e]) as u32)
        .max()
        .unwrap_or(0);
    (bounds, ids_dst, ids_src1_inv, ncols_max)
}

/// Masked sibling of `moe_mmq_group` for routes whose padding rows carry a
/// negative expert id (DeepEP fixed receive writes `-1`). Only valid pairs
/// consume a compact row: `bounds[e]..bounds[e+1]` counts the valid pairs of
/// channel `e`, `ids_dst[c]` is the original pair (so the grouped GEMM writes
/// back the original row) and `ids_src1_inv[pair]` is the compact row, `-1` at
/// masked pairs (the activation scatter skips those). `ncols_max` is the
/// largest valid group, so the activation scratch shrinks to the valid rows.
pub fn moe_mmq_group_masked(
    expert_of_pair: &[i32],
    n_expert: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, u32) {
    let n = expert_of_pair.len();
    let mut counts = vec![0u32; n_expert];
    let mut n_valid = 0usize;
    for &e in expert_of_pair {
        if e >= 0 {
            debug_assert!((e as usize) < n_expert, "expert id out of range");
            counts[e as usize] += 1;
            n_valid += 1;
        }
    }
    let mut bounds = vec![0i32; n_expert + 1];
    for e in 0..n_expert {
        bounds[e + 1] = bounds[e] + counts[e] as i32;
    }
    let mut ids_dst = vec![0i32; n_valid];
    let mut ids_src1_inv = vec![-1i32; n];
    let mut cursor: Vec<i32> = bounds[..n_expert].to_vec();
    for (pair, &e) in expert_of_pair.iter().enumerate() {
        if e < 0 {
            continue;
        }
        let c = cursor[e as usize];
        ids_dst[c as usize] = pair as i32;
        ids_src1_inv[pair] = c;
        cursor[e as usize] += 1;
    }
    let ncols_max = (0..n_expert)
        .map(|e| (bounds[e + 1] - bounds[e]) as u32)
        .max()
        .unwrap_or(0);
    (bounds, ids_dst, ids_src1_inv, ncols_max)
}

/// A2.11 LL: prefix-sum the device packed_recv_count into expert_bounds.
///
/// This is the semantic twin of ig_moe_align's bounds/n_valid output:
/// expert_bounds[e]..expert_bounds[e+1] is expert e's
/// valid-slot range and expert_bounds[E] the total valid count. Pure host so
/// the CPU red line can lock the arithmetic; the LL consume path uses it to
/// walk each local expert's valid rows in dispatch order.
pub fn ll_expert_bounds(counts: &[i32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(counts.len() + 1);
    out.push(0);
    let mut acc = 0i32;
    for &c in counts {
        acc += c.max(0);
        out.push(acc);
    }
    out
}

/// A2.11 LL unit-gate reference: the weighted combine the LL kernel performs
/// (internode_ll.cu:862-892), out[t] = sum_k w[t,k] * x[t,k] with a negative
/// topk id contributing nothing. The CPU red line pins this identity so the
/// engine never re-applies the router weight before the LL combine.
pub fn ll_combine_reference(
    n_tok: usize,
    k: usize,
    x: &[f32],
    topk_idx: &[i32],
    topk_weights: &[f32],
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; n_tok * out_dim];
    for t in 0..n_tok {
        for s in 0..k {
            if topk_idx[t * k + s] < 0 {
                continue;
            }
            let w = topk_weights[t * k + s];
            for i in 0..out_dim {
                out[t * out_dim + i] += w * x[(t * k + s) * out_dim + i];
            }
        }
    }
    out
}

/// K3 3d: **local** MMQ grouped full FFN on an EP8 expert card. Each row is a dispatched
/// (token,slot); `expert_of_row[row]` is the **local** channel of that row's expert in this
/// card's contiguous arena
/// (= `gate_off[e]/expert_bytes`; the arena is packed by owner-card global id in ascending
/// order,
/// with uniform `expert_bytes` stride). `gate/up/down` are this card's contiguous arenas
/// (`WeightArena::gate[c]`
/// etc.), `weights` are per-row router weights. Returns `Ok(false)` when shape/quantization is
/// not satisfied, and the caller
/// keeps the legacy per-slot `moe_pair_swiglu`+`moe_down`.
#[allow(clippy::too_many_arguments)]
pub fn ep8_card_mmq_ffn(
    gate_arena: &DeviceBuf,
    gate_quant: u32,
    up_arena: &DeviceBuf,
    up_quant: u32,
    down_arena: &DeviceBuf,
    down_quant: u32,
    expert_of_row: &[u32],
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    mid: &mut DeviceBuf,
    out: &mut DeviceBuf,
    mmq_gate: &mut DeviceBuf,
    mmq_up: &mut DeviceBuf,
    mmq_bounds: &mut DeviceBuf,
    mmq_inv: &mut DeviceBuf,
    mmq_dst: &mut DeviceBuf,
    mmq_stage: &DeviceBuf,
    ev_mmq: &ig_kernels::XEvent,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
) -> Result<bool> {
    // W-C (4): the dense public entry stays for callers that hold u32 local
    // ids; every row is valid, which the
    // moe_mmq_group_masked_dense_is_bit_identical host test pins to the dense
    // moe_mmq_group result byte for byte.
    let ids: Vec<i32> = expert_of_row.iter().map(|&e| e as i32).collect();
    ep8_card_mmq_ffn_masked(
        gate_arena, gate_quant, up_arena, up_quant, down_arena, down_quant, &ids, n_local, recv,
        recv_rows, weights, mid, out, mmq_gate, mmq_up, mmq_bounds, mmq_inv, mmq_dst, mmq_stage,
        ev_mmq, in_dim, mid_dim, act_op,
    )
}

/// W-C (4): masked sibling of ep8_card_mmq_ffn for the EP card-local path.
/// expert_of_row[row] < 0 marks a DeepEP fixed-receive padding row; the grouped
/// CSR built by moe_mmq_group_masked drops those pairs, so the kernels only see
/// valid rows and the activation scatter skips the masked slots. The grouping
/// stays on the host (no device table inverse); the device-CSR variant is a
/// separate S1 follow-up (D-S1-WC-CSR).
#[allow(clippy::too_many_arguments)]
pub fn ep8_card_mmq_ffn_masked(
    gate_arena: &DeviceBuf,
    gate_quant: u32,
    up_arena: &DeviceBuf,
    up_quant: u32,
    down_arena: &DeviceBuf,
    down_quant: u32,
    expert_of_row: &[i32],
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    mid: &mut DeviceBuf,
    out: &mut DeviceBuf,
    mmq_gate: &mut DeviceBuf,
    mmq_up: &mut DeviceBuf,
    mmq_bounds: &mut DeviceBuf,
    mmq_inv: &mut DeviceBuf,
    mmq_dst: &mut DeviceBuf,
    // D2 stage zero: pinned scratch for the async upload of the three bounds/inv/dst tables (held
    // by the caller's DistScratch).
    mmq_stage: &DeviceBuf,
    // D2 stage zero: overwrite-safety event for the scratch above.
    ev_mmq: &ig_kernels::XEvent,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
) -> Result<bool> {
    if !(gate_quant == up_quant
        && matches!(gate_quant, ig_kernels::QUANT_Q8_0 | ig_kernels::QUANT_MXFP4)
        && matches!(down_quant, ig_kernels::QUANT_Q8_0 | ig_kernels::QUANT_MXFP4))
        || n_local == 0
        || recv_rows == 0
    {
        return Ok(false);
    }
    let npair = recv_rows as usize;
    let pbytes = npair * mid_dim as usize * 4;
    if mmq_gate.bytes() < pbytes {
        *mmq_gate = DeviceBuf::alloc(pbytes)?;
    }
    if mmq_up.bytes() < pbytes {
        *mmq_up = DeviceBuf::alloc(pbytes)?;
    }
    let (bounds, ids_dst, ids_inv, ncols_max) = moe_mmq_group_masked(expert_of_row, n_local);
    // Index buffers grow lazily: `n_local` varies with owner card assignment, so it is not part of
    // DistScratch::ensure's fixed sizing.
    let bounds_b = bounds.len() * 4;
    let inv_b = ids_inv.len() * 4;
    // +256 ints: the last `mul_mat_q` block may over-read up to J-2 ids_dst (see the mmq_dst
    // comment in ig_mmq.cu)
    let dst_b = ids_dst.len() * 4 + 1024;
    if mmq_bounds.bytes() < bounds_b {
        *mmq_bounds = DeviceBuf::alloc(bounds_b)?;
    }
    if mmq_inv.bytes() < inv_b {
        *mmq_inv = DeviceBuf::alloc(inv_b)?;
    }
    if mmq_dst.bytes() < dst_b {
        *mmq_dst = DeviceBuf::alloc(dst_b)?;
    }
    // D2 stage zero: gated by `IG_MMQ_ASYNC` (default off = original synchronous write, faithful
    // fallback).
    // When on: the three tables use pinned scratch + per-thread stream async H2D -- eliminating
    // the stream drain of the non-pinned
    // `DeviceBuf::write`'s `cudaStreamSynchronize` (3 per card per layer,
    // ~24 per layer in total, the bulk of the 42% ffn_kern measured by D2). Overwrite safety:
    // `ev_mmq` is recorded after the three
    // uploads and synced before the next layer's overwrite (never-recorded returns immediately;
    // usually zero wait --
    // the upload is queued after this layer's xq and before the moe kernels, and when the host
    // lead is under one layer the event has already fired).
    // Default async (real-hardware A/B gate D2G_OK: ffn_kern -20.1%,
    // total -7.9%, numerics top1 0.8788 / p95 0.0520); `IG_MMQ_ASYNC=0`/empty = fall back to the
    // original synchronous write
    // (faithful A/B and rollback).
    let mmq_async = !std::env::var_os("IG_MMQ_ASYNC")
        .is_some_and(|v| v == "0" || v.is_empty());
    if mmq_async {
        ev_mmq.sync()?;
        ig_kernels::h2d_async(mmq_bounds, 0, ig_kernels::as_bytes(&bounds), mmq_stage, 0)?;
        ig_kernels::h2d_async(mmq_inv, 0, ig_kernels::as_bytes(&ids_inv), mmq_stage, bounds_b)?;
        ig_kernels::h2d_async(
            mmq_dst,
            0,
            ig_kernels::as_bytes(&ids_dst),
            mmq_stage,
            bounds_b + inv_b,
        )?;
        ev_mmq.record()?;
    } else {
        mmq_bounds.write(0, ig_kernels::as_bytes(&bounds))?;
        mmq_inv.write(0, ig_kernels::as_bytes(&ids_inv))?;
        mmq_dst.write(0, ig_kernels::as_bytes(&ids_dst))?;
    }
    let ok_g = moe_mmq_pair(
        mmq_gate, gate_arena, 0, recv, 0, gate_quant, mmq_inv, mmq_dst, mmq_bounds, in_dim, mid_dim,
        recv_rows, 1, n_local as u32, ncols_max, ids_dst.len() as u32,
    );
    let ok_u = moe_mmq_pair(
        mmq_up, up_arena, 0, recv, 0, up_quant, mmq_inv, mmq_dst, mmq_bounds, in_dim, mid_dim,
        recv_rows, 1, n_local as u32, ncols_max, ids_dst.len() as u32,
    );
    if !(ok_g && ok_u) {
        return Ok(false);
    }
    ig_kernels::swiglu_rows(mid, mmq_gate, mmq_up, weights, mid_dim, recv_rows, 0.0, act_op)?;
    Ok(moe_mmq_pair(
        out, down_arena, 0, mid, 0, down_quant, mmq_inv, mmq_dst, mmq_bounds, mid_dim, in_dim,
        recv_rows, 1, n_local as u32, ncols_max, ids_dst.len() as u32,
    ))
}

/// S1 W-E (D-S1-WE-FP8-ACT): per-card device scratch for the FP8/FP4 masked
/// FFN. Every buffer grows lazily on first use; Default touches no CUDA.
#[derive(Default)]
pub struct Fp8FfnScratch {
    a: Option<DeviceBuf>,
    a_sf: Option<DeviceBuf>,
    gate_d: Option<DeviceBuf>,
    up_d: Option<DeviceBuf>,
    mid_g: Option<DeviceBuf>,
    mid_q: Option<DeviceBuf>,
    mid_sf: Option<DeviceBuf>,
    down_d: Option<DeviceBuf>,
    idx: Option<DeviceBuf>,
    /// S1 M8 contiguous path: m_indices[m_total] (row -> group, padding -1).
    m_idx: Option<DeviceBuf>,
    /// Stage-2 P2w masked chain: the scatter's row base per expert, i.e.
    /// abounds[g] = g * T of the masked D layout (host constant, written once).
    #[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
    masked_abounds: Option<DeviceBuf>,
    /// Stage-2 P1 diagnostic (`IG_EXPERT_ABLATE=quant|both`): `a`/`a_sf` were
    /// primed once with the fixed pre-quantised activation; every later chain
    /// call skips the quantiser and reads those bytes. Always false on the
    /// default path.
    ablate_quant_primed: bool,
    /// Stage-2 P1 diagnostic (`IG_EXPERT_ABLATE=silu|both`): `mid_q`/`mid_sf`
    /// were primed once; every later chain call copies the raw gate|up bytes
    /// into `mid_q` instead of launching the fused silu-mul-fp8-quant. Always
    /// false on the default path.
    ablate_silu_primed: bool,
}

impl Fp8FfnScratch {
    /// Alignment-B: true when every lazily grown buffer already fits the
    /// fixed contiguous layout of a device-CSR layer, i.e. the layer path
    /// cannot cudaMalloc (a capture rejects allocation). False on the default
    /// path, where nothing was preallocated.
    #[cfg(ig_fp8_gemm)]
    fn devcsr_fits(&self, m: usize, ne: usize, nff: usize) -> bool {
        let packed = |d: usize| d.div_ceil(128).div_ceil(4) * 4;
        let ok = |b: &Option<DeviceBuf>, n: usize| b.as_ref().is_some_and(|x| x.bytes() >= n);
        ok(&self.a, m * ne)
            && ok(&self.a_sf, m * packed(ne))
            && ok(&self.gate_d, m * nff * 4)
            && ok(&self.up_d, m * nff * 4)
            && ok(&self.mid_g, m * nff * 4)
            && ok(&self.mid_q, m * nff)
            && ok(&self.mid_sf, m * packed(nff))
            && ok(&self.down_d, m * ne * 4)
            && ok(&self.m_idx, m * 4)
    }
}

/// Stage-2 round-6 (`IG_EXPERT_CHAIN_STREAMS=n>=2`): the device bytes one masked
/// chain scratch holds, i.e. the exact extra residency of one overlapped chain.
/// Read once by the arm's startup line (`EXPERT_CHAIN_STREAMS_PREALLOC`); the
/// default path never calls it.
#[cfg(ig_fp8_gemm)]
fn fp8_scratch_bytes(sc: &Fp8FfnScratch) -> usize {
    [
        &sc.a,
        &sc.a_sf,
        &sc.gate_d,
        &sc.up_d,
        &sc.mid_g,
        &sc.mid_q,
        &sc.mid_sf,
        &sc.down_d,
        &sc.m_idx,
        &sc.masked_abounds,
    ]
    .into_iter()
    .filter_map(|b| b.as_ref())
    .map(|b| b.bytes())
    .sum()
}

/// Grow one FP8 scratch buffer to at least bytes (lazy, per-card).
fn fp8_buf<'a>(buf: &'a mut Option<DeviceBuf>, bytes: usize) -> Result<&'a mut DeviceBuf> {
    if buf.as_ref().map_or(true, |b| b.bytes() < bytes) {
        *buf = Some(DeviceBuf::alloc(bytes.max(1))?);
    }
    Ok(buf.as_mut().expect("fp8 scratch grown"))
}

/// Stage-2 P2w: ensure the masked-chain scatter table abounds[g] = g*T.
///
/// The masked D layout puts expert g's rows at `g*T`, so the scatter needs a
/// row-base table that the contiguous lane's CSR abounds cannot express. T and
/// n_local are process constants, so the table is written exactly once, when
/// the buffer is grown; the decode graph lane preallocates it at lane build
/// and every replay finds the bytes already correct (no H2D inside a capture).
#[cfg(ig_fp8_gemm)]
fn fp8_masked_abounds(scratch: &mut Fp8FfnScratch, n_local: usize, t: usize) -> Result<()> {
    let need = n_local.max(1) * 4;
    let grow = scratch.masked_abounds.as_ref().map_or(true, |b| b.bytes() < need);
    if grow {
        let table: Vec<i32> = (0..n_local.max(1)).map(|g| (g * t) as i32).collect();
        let mut b = DeviceBuf::alloc(need)?;
        b.write(0, ig_kernels::as_bytes(&table))?;
        scratch.masked_abounds = Some(b);
    }
    Ok(())
}

/// True when the preallocated P2 scratch can carry the masked chain without a
/// capture-hostile allocation: the P2 chain sizes are those of a contiguous
/// layout with m = n_local*T (see `fp8_devcsr_scratch`), so `devcsr_fits` with
/// that m covers every buffer except the small scatter table checked here.
#[cfg(ig_fp8_gemm)]
fn fp8_dg_scratch_fits(scratch: &Fp8FfnScratch, n_local: usize, ne: usize, nff: usize) -> bool {
    let t = dg_masked_align();
    let m = n_local.max(1) * t;
    // Stage-2 W2: the fused pass reserves one A slice per masked chain of a
    // hoisted launch, so the readiness gate must cover that region too (it is
    // 1 slice, i.e. no change, when the switch is off).
    let slices = expert_fuse_pass_slices();
    let packed = |d: usize| d.div_ceil(128).div_ceil(4) * 4;
    let ok = |b: &Option<DeviceBuf>, n: usize| b.as_ref().is_some_and(|x| x.bytes() >= n);
    scratch.devcsr_fits(m, ne, nff)
        && ok(&scratch.a, m * ne * slices)
        && ok(&scratch.a_sf, m * packed(ne) * slices)
        && scratch
            .masked_abounds
            .as_ref()
            .is_some_and(|b| b.bytes() >= n_local.max(1) * 4)
}

/// Stage-2 P2s: grow the adopted lane's masked-chain buffers to the fixed
/// `G x T` layout of the batch scratch lane.
///
/// The sizes are exactly the ones `ep8_card_mmq_ffn_fp8_dg_masked` asks for
/// (see its `fp8_buf` calls), so the layer path never allocates -- the caller
/// runs this once on the host, before the first forward / capture.
#[cfg(ig_fp8_gemm)]
fn fp8_dg_chain_ensure(
    scratch: &mut Fp8FfnScratch,
    n_local: usize,
    t: usize,
    ne: usize,
    nff: usize,
    slices: usize,
) -> Result<()> {
    let grp = n_local.max(1);
    let m = grp * t;
    let slices = slices.max(1);
    let packed_a = (ne / 128).div_ceil(4);
    // Stage-2 W2 (`IG_EXPERT_FUSE_PASS=1`): the hoisted quantiser writes one A
    // slice per masked chain, so the pass reserves `slices` of them. Only the
    // activation tile grows: the gate|up output, the mid tile and the down
    // output stay per chain, because the chain loop still reuses them.
    let grown_a = scratch.a.as_ref().map_or(true, |b| b.bytes() < m * ne * slices);
    fp8_buf(&mut scratch.a, m * ne * slices)?;
    fp8_buf(&mut scratch.a_sf, m * packed_a * 4 * slices)?;
    if slices > 1 && grown_a {
        // The hoisted launch never touches a padded row, so the initial zero is
        // what keeps those bytes identical to the padded kernel's zero fill
        // (the masked GEMM contract leaves them free, this is for the A/B byte
        // comparison). One clear, outside any capture.
        let a = scratch.a.as_mut().expect("a");
        ig_kernels::zero_async(a, m * ne * slices)?;
    }
    fp8_buf(&mut scratch.gate_d, m * 2 * nff * 2)?;
    let packed_m = (nff / 128).div_ceil(4);
    let grown_mid = scratch.mid_q.as_ref().map_or(true, |b| b.bytes() < m * nff);
    fp8_buf(&mut scratch.mid_q, m * nff)?;
    fp8_buf(&mut scratch.mid_sf, m * packed_m * 4)?;
    if slices > 1 && grown_mid {
        // Same reasoning as `a`: the fused silu kernel writes valid rows only,
        // so the initial zero keeps the padded rows equal to the padded
        // kernel's zero fill for an A/B byte comparison.
        let mid_q = scratch.mid_q.as_mut().expect("mid_q");
        ig_kernels::zero_async(mid_q, m * nff)?;
    }
    fp8_buf(&mut scratch.down_d, m * ne * 4)?;
    fp8_masked_abounds(scratch, n_local, t)
}

/// True when [`fp8_dg_chain_ensure`] has already sized every buffer the masked
/// chain reads. Checked inside the layer step so a missing buffer is a named
/// refusal, never a capture-hostile allocation.
#[cfg(ig_fp8_gemm)]
fn fp8_dg_chain_fits(
    scratch: &Fp8FfnScratch,
    n_local: usize,
    t: usize,
    ne: usize,
    nff: usize,
    slices: usize,
) -> bool {
    let m = n_local.max(1) * t;
    let slices = slices.max(1);
    let packed = |d: usize| d.div_ceil(128).div_ceil(4) * 4;
    let ok = |b: &Option<DeviceBuf>, n: usize| b.as_ref().is_some_and(|x| x.bytes() >= n);
    ok(&scratch.a, m * ne * slices)
        && ok(&scratch.a_sf, m * packed(ne) * slices)
        && ok(&scratch.gate_d, m * 2 * nff * 2)
        && ok(&scratch.mid_q, m * nff)
        && ok(&scratch.mid_sf, m * packed(nff))
        && ok(&scratch.down_d, m * ne * 4)
        && scratch
            .masked_abounds
            .as_ref()
            .is_some_and(|b| b.bytes() >= n_local.max(1) * 4)
}

/// Stage-2 P2s: compile the masked expert chain's shapes on dummy zero data
/// before the batch lane records any step.
///
/// DeepGEMM compiles a kernel on the first launch of a shape and its lazy init
/// is not documented to work inside a stream capture. Zero counts mean every
/// masked group is empty, so no real data is touched while the host launcher
/// still builds and launches the exact shapes a decode step will replay.
///
/// `merge` is `Some` only under `IG_EXPERT_CHAIN_MERGE=1`: the merged arm then
/// runs its own chain once on the same dummy tables, because its down GEMM asks
/// for a bf16 D (a different DeepGEMM kernel identity than the per-slot arm's
/// f32 one) and that compile must also happen outside the capture.
#[cfg(ig_fp8_gemm)]
fn fp8_dg_batch_prewarm(
    lane: &mut Fp8DevInLane,
    t: usize,
    ne: usize,
    nff: usize,
    k_prewarm: usize,
    merge: Option<&mut DgMergeTables>,
) -> Result<()> {
    let n_local = lane.owned.len();
    let Some(arena) = lane.arenas.first().and_then(|a| a.as_ref()) else {
        return Err(
            "EXPERT_DG_REFUSED leg=batch_scratch reason=arena_absent: no layer-0 arena to prewarm the masked chain"
                .into(),
        );
    };
    if !fp8_dg_chain_fits(
        &lane.scratch,
        n_local,
        t,
        ne,
        nff,
        expert_fuse_pass_slices(),
    ) {
        return Err(
            "EXPERT_DG_REFUSED leg=batch_scratch reason=dg_scratch: the masked-chain scratch is smaller than G x T"
                .into(),
        );
    }
    let mut recv = DeviceBuf::alloc(t * ne * 4)?;
    let mut weights = DeviceBuf::alloc(t * 4)?;
    let mut out = DeviceBuf::alloc(t * ne * 4)?;
    let mut bounds = DeviceBuf::alloc((n_local + 1) * 4)?;
    let mut ids = DeviceBuf::alloc(t * 4)?;
    let mut counts = DeviceBuf::alloc(n_local * 4)?;
    ig_kernels::zero_async(&mut recv, t * ne * 4)?;
    ig_kernels::zero_async(&mut weights, t * 4)?;
    ig_kernels::zero_async(&mut out, t * ne * 4)?;
    ig_kernels::zero_async(&mut bounds, (n_local + 1) * 4)?;
    ig_kernels::zero_async(&mut ids, t * 4)?;
    ig_kernels::zero_async(&mut counts, n_local * 4)?;
    let ab = DeviceBuf::from_dev_ptr(
        lane.scratch
            .masked_abounds
            .as_ref()
            .expect("dg scratch checked")
            .ptr_at(0) as *mut std::ffi::c_void,
        n_local * 4,
    );
    let done = ep8_card_mmq_ffn_fp8_dg_masked(
        arena,
        n_local,
        &recv,
        t as u32,
        &weights,
        &bounds,
        &ids,
        &ab,
        &counts,
        &mut lane.scratch,
        &mut out,
        ne as u32,
        nff as u32,
        3,
        None,
        std::ptr::null_mut(),
    )?;
    ig_kernels::sync()?;
    if !done {
        return Err(
            "EXPERT_DG_REFUSED leg=batch_scratch reason=prewarm_refused: the masked chain refused its dummy shape"
                .into(),
        );
    }
    if let Some(mt) = merge {
        // The dummy selection maps every pair onto local expert 0 with a zeroed
        // recv, so the chain runs one full-T group of zeros: the DeepGEMM shapes
        // are compiled (its bf16 down D is a kernel identity the per-slot arm
        // never asks for) while no real row is read or written. One chain is
        // enough -- the shapes depend on (G, T, K, H) only, never on the slot
        // grouping, so the kernel the layer path replays is exactly this one.
        let mut sel_dummy = DeviceBuf::alloc(t.max(1) * k_prewarm.max(1) * 4)?;
        let mut wt_dummy = DeviceBuf::alloc(t.max(1) * k_prewarm.max(1) * 4)?;
        let mut local0 = DeviceBuf::alloc(4)?;
        let mut wslot = DeviceBuf::alloc(t.max(1) * 4)?;
        ig_kernels::zero_async(&mut sel_dummy, t * k_prewarm * 4)?;
        ig_kernels::zero_async(&mut wt_dummy, t * k_prewarm * 4)?;
        ig_kernels::zero_async(&mut local0, 4)?;
        ig_kernels::zero_async(&mut wslot, t * 4)?;
        // All-zero selection + a global->local map whose entry 0 is expert 0:
        // every dummy pair lands on local expert 0, i.e. one full-T group, which
        // is exactly the masked_m shape the decode path can produce.
        ig_kernels::deepgemm_abi::dev_csr_merged(
            &sel_dummy,
            &wt_dummy,
            &local0,
            1,
            t,
            k_prewarm,
            0,
            1,
            n_local,
            t,
            t,
            &mut mt.mtab,
            &mut mt.src_row,
            &mut wslot,
            1,
            std::ptr::null_mut(),
        )
        .map_err(|e| {
            format!("EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=prewarm_dev_csr: {e}")
        })?;
        let v = mt.chain_view(0, k_prewarm, n_local, t, t, 0, 1, &wslot);
        // Stage-2 W2: with the fused pass armed the layer path's elementwise
        // launches are the real-row ones, so the prewarm exercises exactly that
        // pair too (the hoisted quantiser over one dummy chain, then the chain
        // against its slice).
        let fuse = expert_fuse_pass_armed();
        if fuse {
            ig_kernels::deepgemm_abi::quant_masked_chains_on(
                &recv,
                ig_kernels::deepgemm_abi::ACT_DTYPE_F32,
                ne as u32,
                &v.bounds,
                (n_local + 1) as u32,
                &v.ids,
                1,
                n_local as u32,
                t as u32,
                1,
                lane.scratch.a.as_mut().expect("a"),
                n_local * t * ne,
                lane.scratch.a_sf.as_mut().expect("a_sf"),
                n_local * t * (ne / 128).div_ceil(4) * 4,
                false,
                std::ptr::null_mut(),
            )?;
        }
        let merged_done = ep8_card_mmq_ffn_fp8_dg_merged(
            arena,
            n_local,
            &recv,
            t as u32,
            &v.wslot,
            &v.bounds,
            &v.ids,
            &v.counts,
            &v.src_row,
            &mut lane.scratch,
            &mut out,
            ne as u32,
            nff as u32,
            3,
            1,
            if fuse { Some(0) } else { None },
            std::ptr::null_mut(),
        )?;
        ig_kernels::sync()?;
        if !merged_done {
            return Err(
                "EXPERT_CHAIN_MERGE_REFUSED leg=batch_scratch reason=prewarm_refused: the merged chain refused its dummy shape"
                    .into(),
            );
        }
        eprintln!(
            "ds: EXPERT_CHAIN_MERGE prewarm done (merged chain compiled outside any capture: one quant + one masked gate|up GEMM + one fused silu-mul-quant + one masked down GEMM bf16 + one slot-ordered accumulate, rows={t} T={t} n_local={n_local})"
        );
    }
    eprintln!(
        "ds: EXPERT_DG prewarm done (batch scratch lane: merged N=2H masked GEMM + fused silu-mul-quant + down masked GEMM, rows={t} T={t} n_local={n_local})"
    );
    Ok(())
}

/// S1 WO-B: native FP8/FP4 lane for the EP dev-in path. Holds this rank
/// per-layer native expert arenas plus the FP8 scratch and the small per-slot
/// buffers the masked/contiguous dispatch consumes. Built once per State,
/// before the timed forward, only when IG_FP8_GEMM=1 and the native checkpoint
/// is present; None on every default path.
pub(crate) struct Fp8DevInLane {
    pub(crate) owned: Vec<u32>,
    pub(crate) local: std::collections::HashMap<u32, i32>,
    pub(crate) arenas: Vec<Option<super::DeviceNativeExpertArena>>,
    pub(crate) scratch: Fp8FfnScratch,
    pub(crate) w: DeviceBuf,
    pub(crate) out: DeviceBuf,
    pub(crate) mid: DeviceBuf,
    pub(crate) bounds: DeviceBuf,
    pub(crate) stage: DeviceBuf,
    pub(crate) ev: ig_kernels::XEvent,
    // ---- alignment-A de-blocking (IG_FP8_DEBLOCK=1, default off) ----------
    /// Per-layer batched slot-major router weights [n_active_slots][rows].
    pub(crate) w_all: DeviceBuf,
    /// Per-layer batched contiguous CSR tables [n_active_slots][table_len].
    pub(crate) idx_all: DeviceBuf,
    /// Pinned staging for the two batched H2Ds (reused once per layer).
    pub(crate) w_stage: DeviceBuf,
    pub(crate) idx_stage: DeviceBuf,
    /// Pinned staging for the batched selection / weights D2H.
    pub(crate) sel_stage: DeviceBuf,
    pub(crate) wt_stage: DeviceBuf,
    /// Completed when the batched H2Ds have retired from the staging bytes.
    pub(crate) stage_ev: ig_kernels::XEvent,
    /// Completed when the batched D2H bytes are visible to the host.
    pub(crate) sel_ev: ig_kernels::XEvent,
    // ---- alignment-B device-side selection/CSR (IG_FP8_DEVCSR=1) ----------
    /// Per-slot DeepGEMM contiguous dispatch tables, built on the device:
    /// [bounds | ids | abounds | dense] per slot, ids padded to csr_rows_cap.
    pub(crate) csr_tab: DeviceBuf,
    /// Per-slot per-expert row counts [k][n_local].
    pub(crate) csr_counts: DeviceBuf,
    /// Per-slot padded-source gather [k][rows] for the grouped mid quant.
    pub(crate) csr_ids_pad: DeviceBuf,
    /// Per-slot router weights [k][rows] the scatter applies.
    pub(crate) csr_wslot: DeviceBuf,
    /// Global -> local expert table [n_expert] (-1 = owned by another rank).
    pub(crate) local_dev: DeviceBuf,
    /// Slots (n_expert_used) and rows the device tables are sized for.
    pub(crate) csr_k: usize,
    pub(crate) csr_rows_cap: usize,
    // ---- EP overlap lane (IG_EP_SLOT_STREAMS=P, default off) --------------
    /// P per-stream copies of the contiguous FP8 scratch; empty unless the
    /// overlap gate is armed.
    pub(crate) slot_scratch: Vec<Fp8FfnScratch>,
    /// Per-slot partial outputs [k][csr_rows_cap][n_embd], so concurrent
    /// chains never share the destination the ordered accumulate reads.
    pub(crate) slot_out: Option<DeviceBuf>,
    /// P side streams carrying the per-slot chains, one fork/join event pair
    /// each; empty unless the overlap gate is armed.
    pub(crate) slot_streams: Vec<ig_kernels::SideStream>,
    pub(crate) slot_fork: Vec<ig_kernels::XEvent>,
    pub(crate) slot_join: Vec<ig_kernels::XEvent>,
    // ---- EP slot fan-out diagnosis (IG_EP_SLOT_PROF=1, default off) -------
    /// [n_layer][k] non-empty-group sums the device-CSR kernel accumulates.
    pub(crate) slot_fan: Option<DeviceBuf>,
}

/// P2-M4: the shape one process prepares for the trtllm-gen expert path.
///
/// `rows_cap` is the largest receive `run_routed_moe_dg_scratch` will ever hand
/// it, so a plan built for it can never be asked for more rows. It is the masked
/// lane's own admission bound (`dg_masked_align`) on the shipped decode-only
/// form, and the prefill capacity when `IG_EXPERT_TRTLLM_PREFILL=1` raises the
/// scope (a prefill block is wider than one alignment step by construction, so
/// a plan prepared at the masked capacity can never serve it). The number is
/// decided once, here, and `prepare` derives `max_ctas` / `rows_buf` / the R8c4
/// SfC extent from it.
///
/// With `IG_EXPERT_TRTLLM_PHASE_CAP=1` (default off) this is ALWAYS the decode
/// capacity, even with the prefill arm armed: the capacity-sized plan group is
/// then allocated at the decode width inside the adopt sequence (so every
/// address after it matches the no-prefill arm), and `moe_trtllm`'s prefill
/// seam grows it once before the first prefill forward. The prefill-side
/// capacity the dispatch tables are sized for comes from
/// `moe_trtllm::prefill_rows_cap()`, not from this number.
#[cfg(all(ig_fp8_gemm, ig_trtllm_fp4))]
fn trtllm_shape_for(m: &super::Model, n_local: usize) -> super::moe_trtllm::ShapeSpec {
    let top_k = m.shape.n_expert_used as i32;
    super::moe_trtllm::ShapeSpec {
        // The kernel's numBatches is the LOCAL expert count: this rank's arena
        // is the only weight stack it ever reads.
        experts: n_local as i32,
        hidden: m.shape.n_embd as i32,
        inter: m.shape.n_ff_exp as i32,
        top_k,
        rows_cap: super::moe_trtllm::prepare_rows_cap(
            dg_masked_align() as i32,
            top_k,
            n_local as i32,
        ),
    }
}

impl Fp8DevInLane {
}

/// Alignment-A: opt-in de-blocking of the native FP8 dev-in lane. Unset (or
/// any value other than 1/true) keeps the historical blocking transfer chain
/// byte for byte; IG_FP8_DEBLOCK=1 switches the per-slot blocking H2D/D2H and
/// the three per-layer D2D copies to pinned-staging asynchronous forms.
pub(crate) fn fp8_deblock_enabled() -> bool {
    std::env::var("IG_FP8_DEBLOCK").is_ok_and(|v| v == "1" || v == "true")
}

/// S1 WO-NATIVE-DEV-IN-STALE-OUT gate G1 (default off, IG_FP8_DEV_IN_CANARY=1):
/// run-time canary for the dev-in per-slot partial.
///
/// `dsv4_moe_fp8_dev_in` accumulates the whole `lane.out` once per slot, while
/// the FP8 FFN scatter writes only the rows its CSR table covers: the non-local
/// pairs are dropped by `moe_mmq_group_masked` (`-1`) and
/// `scatter_rows_contig` writes CSR rows only. Every other row of the partial
/// must therefore be zero before the accumulate; it used to hold the previous
/// slot's value, or uninitialized memory from the raw cudaMalloc on the first
/// slot. The canary poisons the partial with 0xFF (NaN) bytes before the
/// production clear and then asserts on a device readback that (a) the clear
/// zeroed the complete partial and (b) the FFN left every hole row at zero.
/// Hole rows are counted so that a vacuous canary (no non-local row in this
/// layer) is visible instead of passing silently.
#[cfg(ig_fp8_gemm)]
pub(crate) fn fp8_dev_in_canary_enabled() -> bool {
    std::env::var("IG_FP8_DEV_IN_CANARY").is_ok_and(|v| v == "1" || v == "true")
}

/// The canary performs two device-to-host readbacks of the whole per-slot
/// partial, so it is confined to small batches; a larger batch is reported and
/// skipped rather than stalling a long-context prefill.
#[cfg(ig_fp8_gemm)]
const FP8_DEV_IN_CANARY_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Consume the one-shot canary window: the first forward that reaches layer 0
/// with a partial inside the byte cap. A skipped oversized batch does not
/// consume it, so the probe still fires on the next small step.
#[cfg(ig_fp8_gemm)]
fn fp8_dev_in_canary_take_first_forward() -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    static FIRST: AtomicBool = AtomicBool::new(true);
    FIRST.swap(false, Ordering::Relaxed)
}

#[cfg(ig_fp8_gemm)]
fn fp8_dev_in_canary_note_skip(rows: usize, ne: usize) {
    static NOTE: std::sync::Once = std::sync::Once::new();
    NOTE.call_once(|| {
        eprintln!(
            "ds: DEV_IN_CANARY_SKIP reason=partial_too_large rows={rows} ne={ne} limit_bytes={FP8_DEV_IN_CANARY_MAX_BYTES}"
        )
    });
}

/// Canary step 1: poison the partial with a non-zero byte pattern, so the
/// readback below cannot pass on memory that merely happened to be zero.
#[cfg(ig_fp8_gemm)]
fn fp8_dev_in_canary_poison(out: &mut DeviceBuf, bytes: usize) -> Result {
    Ok(ig_kernels::fill_bytes(out, 0xFF, bytes)?)
}

/// Canary step 2/3: read the partial back and count the rows it does not cover
/// (`holes`) plus the non-zero elements in the inspected rows (`bad`). With
/// `holes_only = false` every row is inspected (after the clear); with
/// `holes_only = true` only the rows this slot does not own are inspected
/// (after the FFN scatter).
#[cfg(ig_fp8_gemm)]
fn fp8_dev_in_canary_scan(
    out: &DeviceBuf,
    eor: &[i32],
    rows: usize,
    ne: usize,
    holes_only: bool,
) -> Result<(usize, usize)> {
    let host = out.read_f32(rows * ne)?;
    let mut holes = 0usize;
    let mut bad = 0usize;
    for t in 0..rows {
        let hole = eor[t] < 0;
        if hole {
            holes += 1;
        } else if holes_only {
            continue;
        }
        for &v in &host[t * ne..(t + 1) * ne] {
            if v != 0.0 {
                bad += 1;
            }
        }
    }
    Ok((holes, bad))
}

/// Alignment-B: opt-in device-side selection/CSR for the native FP8 dev-in
/// lane. Unset (or any value other than 1/true) keeps the historical host
/// readback chain byte for byte; IG_FP8_DEVCSR=1 builds the per-slot expert
/// CSR on the device and dispatches the DeepGEMM contiguous FFN with a
/// host-static layout, so the layer path holds no host readback and is
/// CUDA-graph capturable.
pub(crate) fn fp8_devcsr_enabled() -> bool {
    std::env::var("IG_FP8_DEVCSR").is_ok_and(|v| v == "1" || v == "true")
}

/// Stage-2 P2w: DS_EXPERT_DG arms the masked m-grouped expert deep_gemm chain
/// (gate|up merged N=2H masked GEMM -> fused silu-mul-fp8-quant -> down masked
/// GEMM). Default OFF. The strict 0/1 value contract, the EXPERT_DG_REFUSED
/// line and the one-shot EXPERT_DG_ARMED marker are enforced once at process
/// start by `expert_dg_startup`; this cached read is what the decode dispatch
/// branches on, so a replay never re-parses the environment.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_dg_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(ig_kernels::deepgemm_abi::expert_dg_enabled)
}

/// Stage-2 round-5 D6: `IG_DG_T1` moves the DG masked expert chain onto the
/// R=1 (single-sequence) split-device lane.
///
/// The long cell's routed-MoE device hook (`run_routed_moe_dev_sel`) owns a
/// `State`, not the caller-owned scratch the DG chain consumes, so this switch
/// makes the R=1 lane build and adopt a `MoeDevScratch` with `dg` at setup
/// (after the prefill loop, before the first captured decode step) and route
/// the layer through `run_routed_moe_dg_scratch` whenever the receive width
/// fits the masked capacity T. Default OFF: unset/""/0 allocates nothing and
/// leaves the legacy per-slot dp4a chain byte-identical.
///
/// Value contract (same discipline as `DS_EXPERT_DG` / `IG_EXPERT_CHAIN_MERGE`):
///   unset / "" / "0"  the shipped legacy chain, byte-identical.
///   "1"               DG masked chain on the R=1 lane (requires
///                     DS_EXPERT_DG=1: the chain's C entry points re-check that
///                     switch on every call, so `dg_t1_startup` refuses the
///                     combination loudly before any model or device work).
///   anything else     refused loudly (EXPERT_DG_T1_REFUSED), never clamped and
///                     never silently off.
/// Latched once so a captured launch body can never re-read the environment.
#[cfg(ig_fp8_gemm)]
pub(crate) fn dg_t1_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dg_t1_parse(ig_kernels::ep_capture_guard::env("IG_DG_T1").as_deref()))
}

/// Pure value contract of `IG_DG_T1` (unit-testable without touching the
/// process environment). Panics on any value outside {unset, "", "0", "1"}.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn dg_t1_parse(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!(
            "EXPERT_DG_T1_REFUSED: IG_DG_T1={other} is not in {{0,1}} (unset/0 keeps the legacy per-slot dp4a chain on the R=1 lane; no clamping, no silent fallback)"
        ),
    }
}

/// Stage-2 S1: `IG_EXPERT_CHAIN_MERGE` folds the k per-slot DG expert chains of
/// one layer into ONE merged chain (variant A, order-preserving).
///
/// Value contract (same discipline as `DS_EXPERT_T` / `DS_EXPERT_DG`):
///   unset / "" / "0"  the historical k serial per-slot chains, byte-identical.
///   "1"               merged arm: one device CSR build over all k slots, one
///                     activation quant, one masked gate|up GEMM, one fused
///                     silu-mul-fp8-quant, one masked down GEMM (bf16 emit) and
///                     one slot-ordered weighted accumulate per layer.
///   anything else     refused loudly (EXPERT_CHAIN_MERGE_REFUSED), never
///                     clamped and never silently off.
/// A value other than 0 requires `DS_EXPERT_DG=1` (the masked chain is its only
/// consumer); `expert_dg_startup` enforces that before any model or device
/// work. Latched once so a captured launch body can never re-read the
/// environment.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_chain_merge_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        expert_chain_merge_parse(ig_kernels::ep_capture_guard::env("IG_EXPERT_CHAIN_MERGE").as_deref())
    })
}

/// Pure value contract of `IG_EXPERT_CHAIN_MERGE` (unit-testable without
/// touching the process environment). Panics on any value outside {unset, "",
/// "0", "1"}.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_chain_merge_parse(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!(
            "EXPERT_CHAIN_MERGE_REFUSED: IG_EXPERT_CHAIN_MERGE={other} is not in {{0,1}} (unset/0 keeps the k serial per-slot expert chains; no clamping, no silent fallback)"
        ),
    }
}

/// Stage-2 SO-3: `IG_EXPERT_ONE_CHAIN` folds the layer's routed slots into ONE
/// masked expert chain at the current masked capacity T.
///
/// Value contract (same discipline as `IG_EXPERT_CHAIN_MERGE` / `DS_EXPERT_T`):
///   unset / "" / "0"  the current path, byte-identical (S1b's merge grouping
///                     when `IG_EXPERT_CHAIN_MERGE=1`, else the k per-slot
///                     chains); nothing is allocated and no DG call moves.
///   "1"               one masked chain over ALL k routed slots per layer, i.e.
///                     one activation quant, one masked gate|up GEMM, one fused
///                     silu-mul-fp8-quant, one masked down GEMM (bf16 emit) and
///                     one slot-ordered weighted accumulate, whenever the
///                     host-static capacity proof holds (`rows <= T`); otherwise
///                     the layer prints EXPERT_ONE_CHAIN_SKIP and keeps the
///                     current path.
///   anything else     refused loudly (EXPERT_ONE_CHAIN_REFUSED), never clamped
///                     and never silently off.
/// A value other than 0 requires `DS_EXPERT_DG=1` (the masked chain is its only
/// consumer); `expert_dg_startup` enforces that before any model or device
/// work. Latched once so a captured launch body can never re-read the
/// environment.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_one_chain_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        expert_one_chain_parse(ig_kernels::ep_capture_guard::env("IG_EXPERT_ONE_CHAIN").as_deref())
    })
}

/// Pure value contract of `IG_EXPERT_ONE_CHAIN` (unit-testable without touching
/// the process environment). Panics on any value outside {unset, "", "0", "1"}.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_one_chain_parse(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!(
            "EXPERT_ONE_CHAIN_REFUSED: IG_EXPERT_ONE_CHAIN={other} is not in {{0,1}} (unset/0 keeps the current expert chain set; no clamping, no silent fallback)"
        ),
    }
}

/// Stage-2 P1 (diagnostic only): which of the DG masked chain's two per-chain
/// elementwise passes `IG_EXPERT_ABLATE` drops so one same-lease A/B can price
/// them without nsys. An ablated run's numerics (and top-1 ids) are invalid by
/// construction, so the switch is refused when a numeric drift gate is armed
/// and it only exists in a `IG_FP8_GEMM=1` build (the chain itself is compiled
/// out otherwise, so a default build never reads the variable).
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ExpertAblateMode {
    /// unset / "" / "0": nothing is skipped; the default path is byte-identical.
    #[default]
    Off,
    /// "quant": no recv activation quantiser launch; both masked GEMMs read the
    /// fixed, pre-quantised A / A-SF buffer primed once on the first armed call
    /// (adopt's prewarm, outside every capture).
    Quant,
    /// "silu": no fused silu-mul-fp8-quant launch; one D2D copy writes the raw
    /// gate|up bytes into the down GEMM's A buffer instead (mid-SF stays primed).
    Silu,
    /// "both": neither per-chain elementwise pass launches.
    Both,
}

#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
impl ExpertAblateMode {
    /// The value spelled in `IG_EXPERT_ABLATE` / the one loud armed line.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Quant => "quant",
            Self::Silu => "silu",
            Self::Both => "both",
        }
    }

    /// True when the recv activation quantiser must not launch.
    pub(crate) fn skips_quant(self) -> bool {
        matches!(self, Self::Quant | Self::Both)
    }

    /// True when the fused silu-mul-fp8-quant must not launch.
    pub(crate) fn skips_silu(self) -> bool {
        matches!(self, Self::Silu | Self::Both)
    }
}

/// Pure value contract of `IG_EXPERT_ABLATE` (unit-testable without touching the
/// process environment). Panics on any value outside {unset, "", "0", "quant",
/// "silu", "both"}; no clamping and no truthy aliases, because every accepted
/// value makes the lane produce invalid numerics on purpose.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_ablate_parse(raw: Option<&str>) -> ExpertAblateMode {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => ExpertAblateMode::Off,
        Some("quant") => ExpertAblateMode::Quant,
        Some("silu") => ExpertAblateMode::Silu,
        Some("both") => ExpertAblateMode::Both,
        Some(other) => panic!(
            "EXPERT_ABLATE_REFUSED: IG_EXPERT_ABLATE={other} is not in {{0,quant,silu,both}} (diagnostic only: the value names the per-chain elementwise pass to skip; no clamping, no silent fallback)"
        ),
    }
}

/// Cached `IG_EXPERT_ABLATE` read. Latched once at process start by
/// `expert_dg_startup` (before any model or device work), so the captured
/// decode region never re-reads the environment and the default path pays one
/// cached compare per chain.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_ablate_mode() -> ExpertAblateMode {
    static MODE: std::sync::OnceLock<ExpertAblateMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        expert_ablate_parse(ig_kernels::ep_capture_guard::env("IG_EXPERT_ABLATE").as_deref())
    })
}

/// Stage-2 W2: `IG_EXPERT_FUSE_PASS=1` replaces the DG masked chain's padded
/// per-chain elementwise passes with the hoisted real-row ones.
///
/// Value contract (same discipline as `IG_EXPERT_CHAIN_MERGE` /
/// `DS_EXPERT_T`):
///   unset / "" / "0"  the historical padded per-chain passes, byte-identical.
///   "1"               the fused pass:
///                     (a) the activation quantiser is hoisted out of the chain
///                         loop: ONE launch quantises every masked chain of the
///                         layer into its own A slice (each chain keeps its own
///                         gather table and its 128x128 tile scale, so every
///                         consumed byte is unchanged);
///                     (b) the silu-mul-quant kernel computes the activation
///                         once and caches it (single pass instead of the amax
///                         pass plus the quantise pass);
///                     (c) both elementwise kernels walk the chain's real
///                         `masked_m` rows instead of the padded T grid, so a
///                         decode step stops quantising the empty capacity
///                         (SGLang's persistent-kernel note: most of the padded
///                         capacity is empty).
///   anything else     refused loudly (EXPERT_FUSE_PASS_REFUSED), never clamped
///                     and never silently off.
/// A value other than 0 requires `DS_EXPERT_DG=1` (the masked chain is its only
/// consumer); `expert_dg_startup` enforces that before any model or device
/// work. Latched once so a captured launch body can never re-read the
/// environment.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_fuse_pass_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        expert_fuse_pass_parse(ig_kernels::ep_capture_guard::env("IG_EXPERT_FUSE_PASS").as_deref())
    })
}

/// Pure value contract of `IG_EXPERT_FUSE_PASS` (unit-testable without touching
/// the process environment). Panics on any value outside {unset, "", "0", "1"}.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_fuse_pass_parse(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!(
            "EXPERT_FUSE_PASS_REFUSED: IG_EXPERT_FUSE_PASS={other} is not in {{0,1}} (unset/0 keeps the padded per-chain elementwise passes; no clamping, no silent fallback)"
        ),
    }
}

/* ---- Stage-2 round-5 W0: expert-touch statistics of the merged DG chain ----
 *
 * DIAGNOSTIC ONLY (`IG_EXPERT_STATS=1`, default off). The round-5 desk probe
 * (a W0 expert probe) showed
 * the short cell's expert segment (14.77 ms/step) is 4.8x above the worst-case
 * MXFP4 weight-bandwidth
 * floor (all 32 local experts touched = 18.4 GB/step = 3.07 ms at 6 TB/s), so
 * the open question is the ACTUAL touched-expert count and row distribution:
 * a small touched count means the per-expert GEMM scheduling is the bottleneck
 * (W0 = one grouped GEMM), a large one means the segment is bandwidth-bound.
 *
 * The probe reads the merged chain's `masked_m` operand (the device-written
 * per-expert count row) without touching any computation:
 *   - one device-to-device copy per chain per layer stages the counts row into
 *     a per-(layer, chain) slot right after the layer's CSR build (inside the
 *     recorded region, like the CSR build itself: no readback, no sync);
 *   - ONE async D2H copy of the whole step plus ONE sync at the step end build
 *     the histogram on the host and print one line per step.
 * The default path allocates nothing, copies nothing and reads nothing back.
 */

/// Stage-2 round-5 W0: `IG_EXPERT_STATS=1` arms the per-step expert-touch
/// statistics of the merged DG masked chain.
///
/// Value contract (same discipline as `IG_EXPERT_CHAIN_MERGE` / `DS_EXPERT_T`):
///   unset / "" / "0"  no instrumentation at all, byte-identical default path
///                     (no allocation, no copy, no readback, no extra launch).
///   "1"               armed: per-step histogram of the chain's `masked_m` rows
///                     (one async D2H copy + one sync per step, so this arm is
///                     diagnostic only and never a timing candidate).
///   anything else     refused loudly (EXPERT_STATS_REFUSED), never clamped and
///                     never silently off.
/// A value other than 0 requires `IG_EXPERT_CHAIN_MERGE=1` (the counters are
/// that merged chain's per-expert `masked_m` rows) and the per-rank continuous
/// batch lane (`IG_DP_BATCH>=2`, the only lane that adopts the DG masked
/// scratch); `expert_dg_startup` enforces both before any model or device work.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_stats_armed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        expert_stats_parse(ig_kernels::ep_capture_guard::env("IG_EXPERT_STATS").as_deref())
    })
}

/// Pure value contract of `IG_EXPERT_STATS` (unit-testable without touching the
/// process environment). Panics on any value outside {unset, "", "0", "1"}.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_stats_parse(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => false,
        Some("1") => true,
        Some(other) => panic!(
            "EXPERT_STATS_REFUSED: IG_EXPERT_STATS={other} is not in {{0,1}} (unset/0 keeps the expert-touch probe off and the default path byte-identical; no clamping, no silent fallback)"
        ),
    }
}

/// Stage-2 round-5 W0: the startup admission gate of `IG_EXPERT_STATS`.
///
/// The counts buffer exists ONLY on the merged DG masked scratch lane (the
/// per-rank continuous batch lane adopts it), so an armed probe on any other
/// lane would be a silent no-op -- exactly the failure mode the engine's
/// fail-loud discipline forbids. Pure host predicate (returns the refusal
/// message) so both refusals are unit-testable without a device.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_stats_gate(
    armed: bool,
    chain_merge: bool,
    dg: bool,
    dp_batch: usize,
) -> std::result::Result<(), String> {
    if !armed {
        return Ok(());
    }
    if !chain_merge {
        return Err(
            "EXPERT_STATS_REFUSED: IG_EXPERT_STATS=1 requires IG_EXPERT_CHAIN_MERGE=1 (the probe reads the merged masked chain's per-expert masked_m rows; the per-slot chains have no merged counts region; no silent fallback)"
                .to_string(),
        );
    }
    if !dg {
        return Err(
            "EXPERT_STATS_REFUSED: IG_EXPERT_STATS=1 requires DS_EXPERT_DG=1 (the counts buffer exists only on the DG masked lane; no silent fallback)"
                .to_string(),
        );
    }
    if dp_batch < 2 {
        return Err(format!(
            "EXPERT_STATS_REFUSED: IG_EXPERT_STATS=1 requires the per-rank continuous batch lane (IG_DP_BATCH>=2, got {dp_batch}; adopt_fp8_lane is the only place the counts buffer exists; no silent fallback)"
        ));
    }
    Ok(())
}

/// Stage-2 round-5 W0: coarse bins of the per-expert `masked_m` distribution:
/// count 0, 1, 2, 3-4, 5-8, 9-16, >16. Pure host arithmetic so the histogram is
/// unit-testable without a device.
pub(crate) const EXPERT_STATS_BINS: usize = 7;

/// Stage-2 round-5 W0: the bin index of one `masked_m` count.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_stats_bin(count: u32) -> usize {
    match count {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        9..=16 => 5,
        _ => 6,
    }
}

/// Stage-2 round-5 W0: one step's (or one run's) expert-touch accumulator.
///
/// `experts` is the number of folded (layer, expert) entries INCLUDING the empty
/// ones (count 0), so `hist` sums to `experts` and `mean` is the mean `masked_m`
/// over every local expert of the folded layers. `touched` counts only the
/// entries with rows, and `rows` is their row sum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExpertStatsAcc {
    /// Entries with `masked_m > 0`.
    pub touched: u64,
    /// Entries folded in (touched + empty), i.e. the histogram total.
    pub experts: u64,
    /// Summed `masked_m` (expert rows).
    pub rows: u64,
    /// Largest `masked_m` seen.
    pub max: u32,
    /// `hist[b]` = entries in bin `b` (see [`expert_stats_bin`]).
    pub hist: [u64; EXPERT_STATS_BINS],
}

#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
impl ExpertStatsAcc {
    /// Fold one expert's `masked_m` count.
    pub(crate) fn push(&mut self, count: u32) {
        self.hist[expert_stats_bin(count)] += 1;
        self.experts += 1;
        if count > 0 {
            self.touched += 1;
            self.rows += count as u64;
            self.max = self.max.max(count);
        }
    }

    /// Fold a whole count row (one chain's `n_local` `masked_m` values).
    pub(crate) fn fold(&mut self, counts: &[u32]) {
        for &c in counts {
            self.push(c);
        }
    }

    /// Add another accumulator (one layer's, another step's or another run's).
    pub(crate) fn merge(&mut self, other: &Self) {
        self.touched += other.touched;
        self.experts += other.experts;
        self.rows += other.rows;
        self.max = self.max.max(other.max);
        for (a, b) in self.hist.iter_mut().zip(other.hist.iter()) {
            *a += *b;
        }
    }

    /// Mean `masked_m` over every folded entry (empty experts included).
    pub(crate) fn mean(&self) -> f64 {
        if self.experts == 0 {
            0.0
        } else {
            self.rows as f64 / self.experts as f64
        }
    }

    /// Mean rows per TOUCHED expert (the bandwidth-view row count).
    pub(crate) fn rows_per_touched(&self) -> f64 {
        if self.touched == 0 {
            0.0
        } else {
            self.rows as f64 / self.touched as f64
        }
    }

    /// The coarse distribution in the probe line's `hist=[0:a,1:b,...]` form.
    pub(crate) fn hist_str(&self) -> String {
        format!(
            "[0:{},1:{},2:{},3-4:{},5-8:{},9-16:{},>16:{}]",
            self.hist[0],
            self.hist[1],
            self.hist[2],
            self.hist[3],
            self.hist[4],
            self.hist[5],
            self.hist[6]
        )
    }
}

/// Stage-2 W2: how many masked chains ONE hoisted activation-quant launch can
/// cover, i.e. how many `[G, T, K]` A slices the fused pass reserves.
///
/// The R=8 batch lane's merged arm splits its k slots into 3 chains of
/// `g_slots = floor(T / rows)` slots (`T = 128`, `rows = 64`), so its whole
/// layer is one launch. A wider grouping (a receive at the masked capacity,
/// where `g_slots` collapses to 1 and the merged arm needs `k` chains) is
/// chunked into `ceil(n_chain / FUSE_QUANT_SLICES)` launches, still far below
/// the per-chain count, and the chunk count is a host-static function of the
/// same call shape the graph key pins, so a replay re-issues exactly the
/// launches it recorded.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) const FUSE_QUANT_SLICES: usize = 3;

/// Chunk count of the hoisted quantiser for `n_chain` masked chains: 1 for the
/// R=8 lane's 3-chain grouping, `ceil(n_chain / FUSE_QUANT_SLICES)` otherwise.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn fuse_quant_chunks(n_chain: usize) -> usize {
    n_chain.div_ceil(FUSE_QUANT_SLICES.max(1)).max(1)
}

/// Stage-2 W2: how many A slices the fused pass reserves for the masked-chain
/// scratch.
///
/// 1 when the pass is off (every default-path preallocation and fit check is
/// unchanged) AND 1 when no merged arm is armed: the hoist only exists because
/// `IG_EXPERT_CHAIN_MERGE=1` / `IG_EXPERT_ONE_CHAIN=1` produce sibling chains,
/// so the per-slot arm keeps its single tile and pays no memory. Read at adopt,
/// before any capture.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_fuse_pass_slices() -> usize {
    if expert_fuse_pass_armed() && (expert_chain_merge_armed() || expert_one_chain_armed()) {
        FUSE_QUANT_SLICES
    } else {
        1
    }
}

/// The cross-run numeric drift gate the ablation must not run under. It compares
/// prefill last-row logits and top-1 ids between two arms (so4-lt-gate.py reads
/// the `IG_PREFILL_LOGIT_DUMP` snapshot; `W2_LT_GATE=1` is the payload that
/// turns that dump on). An ablated arm's ids are invalid, so arming both is
/// refused at startup instead of silently recording them as gate evidence.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_ablate_drift_gate() -> Option<&'static str> {
    let dump_on = std::env::var_os("IG_PREFILL_LOGIT_DUMP").is_some_and(|v| !v.is_empty());
    if dump_on {
        return Some("IG_PREFILL_LOGIT_DUMP");
    }
    if std::env::var("W2_LT_GATE").is_ok_and(|v| v.trim() == "1") {
        return Some("W2_LT_GATE");
    }
    None
}

/// SO-3 eligibility premise: does this layer's routing guarantee that a recv
/// row names a given expert in at most one slot?
///
/// That is what makes the single chain's merged per-expert count bounded by
/// `rows` (`one_chain_group_slots`). The biased top-k router guarantees it by
/// construction; a hash layer replaces the selection with the checkpoint's
/// `tid2eid` row, so its HOST table is scanned once at adopt. Returns the
/// per-layer eligibility plus `(hash_layers, dup_rows, first_dup_layer)` for the
/// one adopt-time line.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
fn one_chain_layer_eligibility(
    hash_tables: &[Option<&[i32]>],
    k: usize,
) -> (Vec<bool>, usize, usize, Option<usize>) {
    let mut ok = Vec::with_capacity(hash_tables.len());
    let mut hash_layers = 0usize;
    let mut dup_rows = 0usize;
    let mut first_dup = None;
    for (layer, table) in hash_tables.iter().enumerate() {
        let Some(t) = table else {
            // Biased top-k: distinct winners by construction.
            ok.push(true);
            continue;
        };
        hash_layers += 1;
        let mut dup = false;
        if k > 0 {
            for row in t.chunks_exact(k) {
                if (0..k).any(|i| row[i + 1..].contains(&row[i])) {
                    dup_rows += 1;
                    dup = true;
                }
            }
        }
        if dup && first_dup.is_none() {
            first_dup = Some(layer);
        }
        ok.push(!dup);
    }
    (ok, hash_layers, dup_rows, first_dup)
}


/// Stage-2 S1/S1b: one merged chain's masked dispatch table (host reference).
///
/// Semantic twin of `fp8_dev_csr_merged_kernel` in
/// ig-kernels/cuda/ig_fp8_act_quant.cu for the chain of `g_slots` routed slots
/// starting at global slot `slot0`: same group-major / slot-major ordering, same
/// `src_row` map, same `slot_off` prefixes, same `wslot`, same per-chain region.
/// The device kernel is the production writer (no host readback, capture-safe);
/// this struct plus [`merged_slot_chain_csr`] exist so the mapping is
/// unit-testable without a GPU and so both orders are written down in exactly
/// one host-readable place. Slot indices here are the CHAIN's local slots
/// (`0..g_slots`); the chain's local slot `s` is global slot `slot0 + s`.
///
/// Only the tests and the adopt-time table self-check call this; the production
/// writer is the device kernel, so the item is allowed to be dead code in a
/// non-test build of either arm.
#[allow(dead_code)]
pub(crate) struct MergedSlotCsr {
    /// Per-expert start of its row block in `ids` (exclusive scan of `counts`).
    pub bounds: Vec<i32>,
    /// Destination recv row of every valid pair, group-major, and inside a
    /// group slot-major (local slot 0's rows first).
    pub ids: Vec<i32>,
    /// `slot_off[s * n_local + e]`: rows of expert `e` contributed by the
    /// chain's local slots before `s`, i.e. local slot `s`'s row offset inside
    /// group `e`.
    pub slot_off: Vec<i32>,
    /// `slot_counts[s * n_local + e]`: the chain's per-slot histogram.
    pub slot_counts: Vec<i32>,
    /// `src_row[s * rows + r]`: masked row (`g*T + i`) of the pair (local slot
    /// `s`, recv row `r`), or -1 when that slot's expert is not local.
    pub src_row: Vec<i32>,
    /// Merged per-expert count: the `masked_m` operand of both masked GEMMs and
    /// the valid-row count of both fused quantisers.
    pub counts: Vec<i32>,
    /// `wslot[s * rows + r]`: the router weight the slot-ordered accumulate
    /// multiplies that pair's down row by.
    pub wslot: Vec<f32>,
}

/// Build one chain's merged table on the host. `None` when the shapes cannot
/// form one merged chain: no rows/slots/experts, a slot range outside `0..k`, a
/// short selection buffer, or a receive wider than the masked capacity
/// (`rows > t`). The last one is the loud admission test the layer path runs
/// before it arms a chain: a chain's per-expert merged count is bounded by
/// `rows` (a recv row names any one expert in at most one slot, because its k
/// selected experts are distinct), so one expert can hold at most `rows` rows and
/// the masked layout gives it `t`. That is the same bound for the S1b grouping
/// and for the SO-3 single chain (`g_slots = k`).
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn merged_slot_chain_csr(
    sel: &[i32],
    wt: &[f32],
    local_of_global: &[i32],
    n_expert: usize,
    rows: usize,
    k: usize,
    slot0: usize,
    g_slots: usize,
    n_local: usize,
    t: usize,
) -> Option<MergedSlotCsr> {
    if rows == 0 || k == 0 || g_slots == 0 || n_local == 0 || t == 0 {
        return None;
    }
    if slot0.checked_add(g_slots)? > k {
        return None;
    }
    if sel.len() < rows * k || wt.len() < rows * k || local_of_global.len() < n_expert {
        return None;
    }
    if rows > t {
        return None;
    }
    let ns = g_slots;
    let expert_of = |s: usize, r: usize| -> i32 {
        let gid = sel[r * k + slot0 + s];
        if gid < 0 || gid as usize >= n_expert {
            return -1;
        }
        let e = local_of_global[gid as usize];
        if e < 0 || e as usize >= n_local { -1 } else { e }
    };
    let mut slot_counts = vec![0i32; ns * n_local];
    let mut wslot = vec![0f32; ns * rows];
    for s in 0..ns {
        for r in 0..rows {
            wslot[s * rows + r] = wt[r * k + slot0 + s];
            let e = expert_of(s, r);
            if e >= 0 {
                slot_counts[s * n_local + e as usize] += 1;
            }
        }
    }
    let mut bounds = vec![0i32; n_local + 1];
    let mut slot_off = vec![0i32; ns * n_local];
    let mut counts = vec![0i32; n_local];
    let mut acc = 0i32;
    for e in 0..n_local {
        bounds[e] = acc;
        let mut inner = 0i32;
        for s in 0..ns {
            slot_off[s * n_local + e] = inner;
            inner += slot_counts[s * n_local + e];
        }
        counts[e] = inner;
        acc += inner;
    }
    bounds[n_local] = acc;
    let mut ids = vec![0i32; acc as usize];
    let mut src_row = vec![-1i32; ns * rows];
    let mut widx = 0usize;
    for e in 0..n_local {
        let group_base = widx;
        for s in 0..ns {
            for r in 0..rows {
                if expert_of(s, r) != e as i32 {
                    continue;
                }
                ids[widx] = r as i32;
                src_row[s * rows + r] = (e * t) as i32 + (widx - group_base) as i32;
                widx += 1;
            }
        }
    }
    Some(MergedSlotCsr {
        bounds,
        ids,
        slot_off,
        slot_counts,
        src_row,
        counts,
        wslot,
    })
}

/// Stage-2 P2w: the masked capacity T of the P2 chain for a decode step.
///
/// The decode lane's fixed receive bound gives `rows <= mk_alignment`, so one
/// alignment step is a host constant that every per-expert count provably
/// fits (a group can hold at most `rows` entries). Deriving T from the same
/// bound the current lane uses for `m_fixed` keeps masked_m CUDA-graph-static:
/// the counts themselves stay device data, only their upper bound is a host
/// constant. Rows above one alignment step keep the current contiguous chain
/// (the masked capacity would otherwise have to grow with the batch).
///
/// `align` is the DG m-grouped alignment: 128 by default, or the Stage-2 W2a
/// `DS_EXPERT_T` arm (16/32/64) once [`dg_masked_align`] has applied it through
/// `dg_set_mk_alignment`. T is exactly that alignment.
pub fn dg_masked_capacity(rows: usize, align: usize) -> Option<usize> {
    if rows == 0 || align == 0 || align % 4 != 0 || rows > align {
        return None;
    }
    Some(align)
}

/// Stage-2 W2a (G2 falsification gate): `DS_EXPERT_T` selects the masked
/// expert tile capacity T, i.e. the rows one expert occupies in the DG masked
/// layout AND the expected_m handed to the masked GEMM.
///
/// Contract: unset/empty/"0" => 128 (the historical 128-row chain, byte
/// identical); {16, 32, 64, 128} => that capacity; anything else is refused
/// loudly (EXPERT_T_REFUSED) before any model or device work. A value other
/// than 128 requires DS_EXPERT_DG=1 because the masked expert chain is the only
/// consumer. Latched once (OnceLock) so a captured launch shape is host-static.
///
/// Why the knob also moves the DG alignment: on the pinned DeepGEMM
/// (057ca5964) the masked launcher's BLOCK_M is the runtime
/// `mk_alignment_for_contiguous_layout`, and `expected_m` is ignored by
/// `get_theoretical_mk_alignment_for_contiguous_layout` (see
/// `dg_expert_moe_planner.cpp`). Passing T as expected_m alone cannot shrink
/// the tile, so [`dg_masked_align`] sets the alignment to T once and every
/// derived quantity (tile capacity, SF row stride, group abounds, scratch
/// G*T rows) follows the alignment DG reports.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_tile_t() -> usize {
    static T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        // Guarded read (see ep_capture_guard): latched before any capture by
        // the lane build / prewarm / startup path, so a late read would be
        // counted as the graph-hostile env read it is.
        expert_t_parse(ig_kernels::ep_capture_guard::env("DS_EXPERT_T").as_deref())
    })
}

/// Pure value contract of `DS_EXPERT_T` (unit-testable without touching the
/// process environment): unset/empty/"0" => 128, the four G2 arms 16/32/64/128,
/// everything else panics. Not cfg-gated on the DG ABI so the value contract is
/// exercised by the default CPU test leg; unused (and silenced) when the
/// IG_FP8_GEMM build switch is off.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_t_parse(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") | Some("0") => 128,
        Some("16") => 16,
        Some("32") => 32,
        Some("64") => 64,
        Some("128") => 128,
        // Stage-2 S1b: 256 is the largest alignment the DG C ABI accepts
        // (dg_set_mk_alignment: a multiple of 16 in [16, 256]). It doubles the
        // masked group capacity, so a 64-row receive can merge 4 slots per chain
        // instead of 2; the lease measures it, the default stays 128.
        Some("256") => 256,
        Some(other) => panic!(
            "EXPERT_T_REFUSED: DS_EXPERT_T={other} is not in {{0,16,32,64,128,256}} (the DG masked tile capacity; unset/0 = 128 keeps the historical 128-row chain; no clamping, no silent fallback)"
        ),
    }
}

/// True when `DS_EXPERT_T` asks for a reported arm (present, non-empty, and not
/// "0", which is the default). Keeps the unarmed log byte-identical.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_t_requested() -> bool {
    static REQ: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *REQ.get_or_init(|| {
        matches!(
            ig_kernels::ep_capture_guard::env("DS_EXPERT_T")
                .as_deref()
                .map(str::trim),
            Some(v) if !v.is_empty() && v != "0"
        )
    })
}

/// Stage-2 W2a: apply `DS_EXPERT_T` to the DG planner exactly once and return
/// the alignment DG reports afterwards (== the masked launcher BLOCK_M).
///
/// t == 128 never calls the C ABI, so the default path stays byte-identical and
/// still returns whatever DG itself defaults to. t != 128 calls
/// `dg_set_mk_alignment(t)` and hard-fails if DG keeps a different value: a
/// silent 128-row tile under a 16-row knob would make the G2 measurement lie.
#[cfg(ig_fp8_gemm)]
fn dg_masked_align() -> usize {
    use ig_kernels::deepgemm_abi as dg;
    static ALIGN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ALIGN.get_or_init(|| {
        let t = expert_tile_t();
        if t != 128 {
            // Defense in depth for binaries that never call
            // expert_dg_startup: a non-default tile is only meaningful with the
            // masked chain armed, and it must never move DG's global alignment
            // in a process that does not use it.
            if !expert_dg_armed() {
                panic!(
                    "EXPERT_T_REFUSED: DS_EXPERT_T={t} requires DS_EXPERT_DG=1 (the masked expert chain is its only consumer; no silent fallback)"
                );
            }
            if let Err(e) = dg::set_mk_alignment(t) {
                panic!(
                    "EXPERT_T_REFUSED: DS_EXPERT_T={t}: dg_set_mk_alignment failed: {e} (the pinned DG could not move the masked BLOCK_M)"
                );
            }
        }
        let align = (dg::mk_alignment().max(1)) as usize;
        if t != 128 && align != t {
            panic!(
                "EXPERT_T_REFUSED: DS_EXPERT_T={t}: DG still reports mk_alignment={align} after dg_set_mk_alignment; the masked tile would not be T, refusing to measure a lie"
            );
        }
        align
    })
}

/// Stage-2 W2a: one diagnostic per process (i.e. per rank) carrying the
/// effective masked tile capacity, the expected_m the chain passes, the
/// alignment DG reports, and the BLOCK_M the DG planner actually returns for
/// the wired shape.
///
/// Printed only when `DS_EXPERT_T` is set (including the explicit 128 arm), so
/// the unarmed default log is untouched. The planner probe is host-only but
/// needs the DG host runtime and does env reads, so it is skipped while the
/// capture guard is armed and retried on the next (eager) chain call; both the
/// eager R=1 lane and the batch lane's adopt/prewarm call this outside capture.
#[cfg(ig_fp8_gemm)]
fn expert_t_report_once(grp: usize, ne: usize, nff: usize) {
    use ig_kernels::deepgemm_abi as dg;
    static ONCE: std::sync::Once = std::sync::Once::new();
    // Check the capture guard first: on the default path this function is
    // reached from every masked chain call, and it must not perform the one
    // lazy DS_EXPERT_T env read inside a recorded region.
    if ig_kernels::ep_capture_guard::armed() || !expert_t_requested() {
        return;
    }
    ONCE.call_once(|| {
        let t = expert_tile_t();
        let align = dg_masked_align();
        let rank = ig_kernels::ep_capture_guard::env("IG_EP_RANK").unwrap_or_else(|| "-".to_string());
        eprintln!(
            "ds: EXPERT_T dev={} rank={rank} effective_t={t} expected_m={t} mk_alignment={align} source=DS_EXPERT_T (masked DG tile capacity; the chain passes m=expected_m=T)",
            ig_kernels::get_device()
        );
        match dg::expert_moe_block_m(grp, t, nff, ne) {
            Ok(block_m_up) => match dg::expert_moe_block_m(grp, t, ne, nff) {
                Ok(block_m_down) => eprintln!(
                    "ds: EXPERT_T_PLANNER shape=(E={grp},T={t},H={nff},K={ne}) gate_up_block_m={block_m_up} down_block_m={block_m_down} expected_m={t} mk_alignment={align}"
                ),
                Err(e) => eprintln!(
                    "ds: EXPERT_T_PLANNER shape=(E={grp},T={t},H={ne},K={nff}) down probe failed: {e}"
                ),
            },
            Err(e) => eprintln!(
                "ds: EXPERT_T_PLANNER shape=(E={grp},T={t},H={nff},K={ne}) gate_up probe failed: {e}"
            ),
        }
    });
}

/// Stage-2 round-6: `IG_EXPERT_EXPECTED_M=<n>` overrides the `expected_m`
/// heuristic input of the two DG masked expert GEMMs (the merged gate|up GEMM
/// and the down GEMM), i.e. of both the merged and the per-slot arm (they share
/// `dg_masked_chain_abcd`).
///
/// Contract: unset/empty => `None`, so the chain keeps passing today's value
/// `expected_m = T` (the masked tile capacity) byte for byte -- the switch is
/// silent off (no line, no arm). Otherwise the value must be a strict positive
/// decimal (digits only, 1..=i32::MAX) and is refused by name
/// (`EXPERT_EXPECTED_M_REFUSED`) for anything else; it must also not exceed the
/// masked tile capacity T, because one expert holds at most T rows and a larger
/// estimate would lie to the heuristic.
///
/// The switch is inert unless the DG masked lane is active: with
/// `DS_EXPERT_DG` unset this function is never called (no env read, no
/// refusal), and no other GEMM path consumes the value -- the S1 masked
/// fallback (`ep8_card_mmq_ffn_fp8_masked`) keeps its exact descriptors.
///
/// Only the heuristic input moves: the launch still passes `m = T` and
/// `masked_m` stays device data. DeepGEMM's layout ranking reads `expected_m`
/// through `GemmDesc::get_expected_m` (`csrc/jit_kernels/heuristics/config.hpp:29-30`
/// in the pinned DG 057ca5964) inside `get_layout_info`:
///
/// ```text
/// num_blocks = ceil_div(expected_m, block_m) * ceil_div(expected_n, block_n)
///              * expected_num_groups
/// ```
///
/// (`csrc/jit_kernels/heuristics/sm100.hpp:263-272`).
///
/// Honest scope on the pinned DG: `get_layout_candidates` has a SINGLE
/// candidate for `GemmType::MGroupedMasked`, whose `block_m` is the runtime
/// `mk_alignment` (`sm100.hpp:35-45`, see `deep_gemm_expert_moe.h`), and the
/// JIT source template in `sm100_fp8_fp4_gemm_1d1d.hpp` never substitutes
/// `expected_m`. So on this pin the override cannot change the selected tile or
/// the codegen; it is a falsification arm whose only observable effect would be
/// the printed `GemmDesc` under `DG_PRINT_CONFIGS`. It becomes a real lever only
/// if a later DG adds masked layout candidates (then a smaller `expected_m` can
/// shrink `num_blocks`/`num_waves` and change the winner, with one recompile of
/// the shape). The arm marker is `expert_expected_m_report_once`.
#[cfg(ig_fp8_gemm)]
pub(crate) fn expert_expected_m() -> Option<i32> {
    static M: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        expert_expected_m_parse(
            ig_kernels::ep_capture_guard::env("IG_EXPERT_EXPECTED_M").as_deref(),
        )
    })
}

/// Pure value contract of `IG_EXPERT_EXPECTED_M` (unit-testable without
/// touching the process environment): unset/empty => `None` (the historical
/// `expected_m = T`), digits-only positive decimal => `Some(n)`, everything
/// else panics by name. Not cfg-gated on the DG ABI so the value contract is
/// exercised by the default CPU test leg; unused (and silenced) when the
/// IG_FP8_GEMM build switch is off.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_expected_m_parse(raw: Option<&str>) -> Option<i32> {
    match raw.map(str::trim) {
        None | Some("") => None,
        Some(other) => match other.parse::<i32>() {
            Ok(n) if n > 0 && other.bytes().all(|b| b.is_ascii_digit()) => Some(n),
            _ => panic!(
                "EXPERT_EXPECTED_M_REFUSED: IG_EXPERT_EXPECTED_M={other} is not a strict positive decimal (the DG masked GEMM expected_m heuristic input; unset/empty keeps today's expected_m = the masked tile capacity T; no clamping, no silent fallback)"
            ),
        },
    }
}

/// Bound the override by the masked tile capacity: `expected_m` is a per-group
/// row estimate and one expert can hold at most T rows, so a larger value is a
/// lie about the shape (it would only inflate DeepGEMM's `num_blocks`) and is
/// refused by name rather than silently accepted.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_expected_m_check(value: Option<i32>, tile_capacity: usize) -> Option<i32> {
    if let Some(n) = value {
        if n as usize > tile_capacity {
            panic!(
                "EXPERT_EXPECTED_M_REFUSED: IG_EXPERT_EXPECTED_M={n} exceeds the masked tile capacity {tile_capacity} (expected_m is a per-group row estimate and one expert holds at most T rows; pass a value <= T, or unset for expected_m=T)"
            );
        }
    }
    value
}

/// Stage-2 round-6: one diagnostic per process (rank) carrying the masked
/// GEMMs' heuristic input, the tile capacity it is bounded by, and the chain's
/// shape context. Printed only while `IG_EXPERT_EXPECTED_M` is set, so the
/// unset default log stays byte-identical (silent off, no arm line).
///
/// `rows` is this chain's receive-row count and `groups` is `n_local`, the value
/// DeepGEMM uses as `expected_num_groups`; the per-group `masked_m` counts stay
/// device data. The batch lane's first eager chain is its adopt prewarm (dummy
/// rows = T), so that lane reports `rows = T` here; the R=1 lane reports its
/// live receive. Skipped while the capture guard is armed and retried on the
/// next eager chain call.
#[cfg(ig_fp8_gemm)]
fn expert_expected_m_report_once(
    grp: usize,
    rows: usize,
    tile_capacity: usize,
    override_m: Option<i32>,
) {
    if ig_kernels::ep_capture_guard::armed() {
        return;
    }
    let Some(expected_m) = override_m else {
        return;
    };
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let rank =
            ig_kernels::ep_capture_guard::env("IG_EP_RANK").unwrap_or_else(|| "-".to_string());
        eprintln!(
            "ds: EXPERT_EXPECTED_M_ARMED rank={rank} expected_m={expected_m} tile_capacity={tile_capacity} rows={rows} groups={grp} source=IG_EXPERT_EXPECTED_M (m stays the masked capacity T and masked_m stays device data; only the DeepGEMM layout-ranking input moves; rows=this chain's receive rows, groups=n_local=expected_num_groups)"
        );
    });
}

/// Stage-2 T3 A-double-prime: IG_FP8_ACT_PER_ROW selects the row axis of the
/// FP8 activation scale (the A operand of the expert GEMMs).
///
///   unset / "" / "0"  one E8M0 exponent per 128x128 (row, K) tile: the
///                     historical in-tree semantics, byte for byte.
///   "1" / "true"      one E8M0 exponent per row, K edge still 128 (A-double-
///                     prime). Same A bytes array, same packed SF words, same
///                     buffers; only the reduction grouping changes.
///   anything else     refused loudly (IG_FP8_ACT_PER_ROW_REFUSED): a typo
///                     must never silently select one of the two granularities.
///
/// Graph contract: the value is latched once (OnceLock) at lane build, i.e.
/// before the capture guard is armed, and the dispatcher freezes it in the
/// graph key, so a recorded body can never replay under the other value.
pub(crate) fn fp8_act_per_row_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        match ig_kernels::ep_capture_guard::env("IG_FP8_ACT_PER_ROW") {
            None => false,
            Some(v) => {
                let t = v.trim();
                if t.is_empty() || t == "0" {
                    false
                } else if t == "1" || t == "true" {
                    true
                } else {
                    panic!(
                        "IG_FP8_ACT_PER_ROW_REFUSED value=[{t}] (accepts unset/empty/0 = the historical 128x128 tile scale, 1/true = per-row A-double-prime); refusing to guess a scale granularity"
                    );
                }
            }
        }
    })
}

/// Stage-2 T3 A-double-prime: measurement-only L1 dump.
///
/// IG_FP8_L1_STATS=<path> makes the device-CSR lane copy at most
/// IG_FP8_L1_ROWS (default 512) rows of the f32 activation operand to the host
/// ONCE per process, while the capture guard is disarmed, and evaluate the
/// three scale granularities of the SAME activation rows with the host
/// reference: A-prime = one E8M0 exponent per 128x128 (row, K) tile,
/// A-double-prime = per-row with the K edge at 128, A = per-row with the K
/// edge at 32 (the faithful MXFP8 grain). The file holds the encoding
/// statistics (P2/P3), each granularity's dequantised RMS against the f32
/// source, the cross-granularity RMS differences (P4) and the per-row scale
/// inflation the row axis introduces (U-b). No numeric change and no default
/// change: unset costs one cached Option read per layer.
fn fp8_l1_stats_path() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_FP8_L1_STATS")
            .filter(|v| !v.trim().is_empty())
            .map(|v| Box::leak(v.into_boxed_str()) as &'static str)
    })
}

/// Row cap of the L1 activation dump (default 512).
fn fp8_l1_stats_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_FP8_L1_ROWS")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(512)
    })
}

/// Stage-2 T3 determinism-lane package: the device-vs-host byte gate on the
/// real tile is opt-in (IG_FP8_L1_DEVICE_GATE=1) because it costs a H2D/D2H
/// round trip per process; the host-reference statistics never need it.
fn fp8_l1_device_gate_enabled() -> bool {
    ig_kernels::ep_capture_guard::env("IG_FP8_L1_DEVICE_GATE")
        .is_some_and(|v| v == "1" || v == "true")
}

/// The device-vs-host byte gate on the real tile, for the two granularities the
/// lane can select. Only the K edge the device quantiser actually implements
/// (128) has a counterpart; the faithful row-32 reference is recorded as a
/// caliber note, not gated.
#[cfg(ig_fp8_gemm)]
fn fp8_l1_device_gates(x: &[f32], rows: usize, cols: usize) -> serde_json::Value {
    let mut g = serde_json::Map::new();
    for (per_row, name) in [(false, "aprime_tile_128x128"), (true, "adprime_row_k128")] {
        let v = super::native_layout::fp8_act_quant_device_gate_tile(x, rows, cols, per_row)
            .unwrap_or_else(|e| serde_json::json!({ "verdict": "ERROR", "error": e.to_string() }));
        g.insert(name.to_string(), v);
    }
    g.insert(
        "a_faithful_row_k32".to_string(),
        serde_json::json!({
            "gate": "no device counterpart (the dev-CSR quantiser K edge is 128)",
            "verdict": "NA",
        }),
    );
    serde_json::Value::Object(g)
}

#[cfg(not(ig_fp8_gemm))]
fn fp8_l1_device_gates(_x: &[f32], _rows: usize, _cols: usize) -> serde_json::Value {
    serde_json::json!({ "note": "ig_fp8_gemm not compiled in: no device counterpart" })
}

/// The L1 dump itself (once per process; the caller checks the guard).
fn fp8_l1_stats_dump(
    path: &str,
    x: &[f32],
    layer: usize,
    chunk_rows: usize,
    rows: usize,
    cols: usize,
) -> Result<()> {
    let device_gate = fp8_l1_device_gate_enabled();
    use std::sync::atomic::{AtomicBool, Ordering};
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    let variants: [(usize, usize, &str); 3] = [
        (128, 128, "aprime_tile_128x128"),
        (1, 128, "adprime_row_k128"),
        (1, 32, "a_faithful_row_k32"),
    ];
    let mut deq: Vec<Vec<f32>> = Vec::with_capacity(variants.len());
    let mut vmap = serde_json::Map::new();
    for (gm, gk, name) in variants {
        let (s, d) = super::native_layout::fp8_act_gran_stats(x, rows, cols, gm, gk)?;
        vmap.insert(
            name.to_string(),
            serde_json::json!({
                "gran_mn": s.gran_mn,
                "gran_k": s.gran_k,
                "frac_subnormal": s.frac_subnormal,
                "frac_flushed": s.frac_flushed,
                "rms_vs_fp32": s.rms_vs_fp32,
                // P3 caliber: the counts and the |x|/scale
                // ratios behind the fractions. A flush is a real E4M3
                // rounding-to-zero boundary iff every flushed input sits below
                // 2^-10 of its own block scale.
                "n_nonzero": s.n_nonzero,
                "n_subnormal": s.n_subnormal,
                "n_flushed": s.n_flushed,
                "flush_ratio_max": s.flush_ratio_max,
                "subnormal_ratio_max": s.subnormal_ratio_max,
                "e4m3_zero_boundary_ratio": 0.0009765625f64,
            }),
        );
        deq.push(d);
    }
    let cross = serde_json::json!({
        "a_prime_minus_a_dprime": super::native_layout::rms_diff(&deq[0], &deq[1]),
        "a_dprime_minus_a_faithful": super::native_layout::rms_diff(&deq[1], &deq[2]),
        "a_prime_minus_a_faithful": super::native_layout::rms_diff(&deq[0], &deq[2]),
    });
    // Per-row scale inflation: the 128-row tile amax divided by each row's own
    // amax inside that tile, i.e. how much wider the shared scale is for the
    // row (the row-axis dynamic range the A-prime deviation risks).
    let mut infl: Vec<f64> = Vec::new();
    let mut rb = 0usize;
    while rb * 128 < rows {
        let r0 = rb * 128;
        let r1 = (r0 + 128).min(rows);
        let mut tile_amax = 0f32;
        for r in r0..r1 {
            for c in 0..cols {
                tile_amax = tile_amax.max(x[r * cols + c].abs());
            }
        }
        for r in r0..r1 {
            let mut a = 0f32;
            for c in 0..cols {
                a = a.max(x[r * cols + c].abs());
            }
            if a > 0.0 {
                infl.push((tile_amax / a) as f64);
            }
        }
        rb += 1;
    }
    infl.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pick = |q: f64| -> f64 {
        if infl.is_empty() {
            0.0
        } else {
            infl[(((infl.len() - 1) as f64) * q) as usize]
        }
    };
    let mean = if infl.is_empty() {
        0.0
    } else {
        infl.iter().sum::<f64>() / infl.len() as f64
    };
    // Stage-2 T3 determinism-lane package: the
    // device-vs-host byte check on THIS tile. The host-reference cross RMS
    // cannot separate the granularities (an E8M0 scale is a power of two, so
    // the E4M3 grid is invariant); the device gate on the same bytes can.
    let device = if device_gate {
        fp8_l1_device_gates(x, rows, cols)
    } else {
        serde_json::Value::Null
    };
    let doc = serde_json::json!({
        "caliber": "L1 host reference on the device-CSR f32 activation operand",
        "layer": layer,
        "chunk_rows": chunk_rows,
        "rows": rows,
        "cols": cols,
        "per_row": fp8_act_per_row_enabled(),
        "variants": serde_json::Value::Object(vmap),
        "cross_rms": cross,
        "device_gate": device,
        "row_inflation": {
            "n": infl.len(),
            "mean": mean,
            "p50": pick(0.50),
            "p95": pick(0.95),
            "max": infl.last().copied().unwrap_or(0.0),
        },
    });
    std::fs::write(path, serde_json::to_string_pretty(&doc).unwrap_or_default())
        .map_err(|e| format!("FP8_L1_STATS write {path}: {e}"))?;
    eprintln!(
        "ds: FP8_L1_STATS layer={layer} chunk_rows={chunk_rows} rows={rows} cols={cols} device_gate={} -> {path}",
        device_gate
    );
    Ok(())
}

/// Stage-2 T3 determinism-lane package: per-layer divergence trace path
/// (IG_ACT_TRACE, default off). Unset costs one cached Option read per layer.
fn act_trace_path() -> Option<&'static str> {
    static P: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_ACT_TRACE")
            .filter(|v| !v.trim().is_empty())
            .map(|v| Box::leak(v.into_boxed_str()) as &'static str)
    })
}

/// Restrict the trace to the chunk that starts at this absolute position
/// (IG_ACT_TRACE_POS0). The long cell prefills in several chunks; pinning the
/// position turns the trace into one line per layer for one fixed token (the
/// last prefill row, whose logits the numeric gates compare).
fn act_trace_pos0() -> Option<u32> {
    static N: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_ACT_TRACE_POS0")
            .and_then(|v| v.trim().parse::<u32>().ok())
    })
}

/// Minimum chunk width the trace records (IG_ACT_TRACE_MIN_T, default 16). The
/// decode phase calls the same function with t = 1 once per token, which would
/// turn the trace into tens of megabytes; the profile only needs the prefill
/// chunks.
fn act_trace_min_t() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_ACT_TRACE_MIN_T")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(16)
    })
}

/// One row of a device buffer: RMS, amax, a bit-exact FNV-1a hash of the row and
/// the first 32 values as hex bit patterns (so a cross-arm diff can be computed
/// offline without shipping the whole row).
fn act_trace_row(
    buf: &ig_kernels::DeviceBuf,
    row: usize,
    cols: usize,
) -> Result<(f64, f32, u64, String)> {
    let v = buf.read_f32_at(row * cols, cols)?;
    let mut se = 0f64;
    let mut amax = 0f32;
    let mut h = 0u64;
    for x in &v {
        se += (*x as f64) * (*x as f64);
        amax = amax.max(x.abs());
        h = h.wrapping_mul(1099511628211).wrapping_add(x.to_bits() as u64);
    }
    let n = cols.min(32);
    let mut hex = String::with_capacity(n * 9);
    for x in &v[..n] {
        hex.push_str(&format!("{:08x},", x.to_bits()));
    }
    Ok(((se / cols.max(1) as f64).sqrt(), amax, h, hex))
}

/// The trace line set of one layer call (see the act_trace_path doc above).
#[allow(clippy::too_many_arguments)]
fn act_trace_dump(
    path: &str,
    il: usize,
    pos0: u32,
    t: u32,
    nembd: usize,
    normed: &ig_kernels::DeviceBuf,
    moe_out: &ig_kernels::DeviceBuf,
    sel: &[i32],
    k: usize,
) -> Result<()> {
    use std::io::Write;
    let row = (t as usize).saturating_sub(1);
    let mut line = String::new();
    for (kind, buf) in [("N", normed), ("M", moe_out)] {
        let (rms, amax, hash, hex) = act_trace_row(buf, row, nembd)?;
        line.push_str(&format!(
            "{kind}	{il}	{pos0}	{t}	{nembd}	{rms:.9e}	{amax:.9e}	{hash:016x}	{hex}
"
        ));
    }
    if !sel.is_empty() {
        let ids: Vec<String> = sel.iter().map(|v| v.to_string()).collect();
        line.push_str(&format!("R	{il}	{pos0}	{t}	{k}	{}
", ids.join(",")));
    }
    let mut fh = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("IG_ACT_TRACE open {path}: {e}"))?;
    fh.write_all(line.as_bytes())
        .map_err(|e| format!("IG_ACT_TRACE write {path}: {e}"))?;
    Ok(())
}

/// Alignment-B: opt-in one-shot device-vs-oracle diff of the selection/CSR
/// tables (default off; the lease payload enables it for the device-CSR arms,
/// and the check refuses to run while a capture region is armed).
pub(crate) fn fp8_devcsr_check_enabled() -> bool {
    std::env::var("IG_FP8_DEVCSR_CHECK").is_ok_and(|v| v == "1" || v == "true")
}

/// Alignment-B: the decode row bound the device-CSR tables are sized for.
/// One aligned block per non-empty group is enough while rows <= the DeepGEMM
/// contiguous alignment (128 on SM100), which is what makes the layout total
/// a host constant.
///
/// W-ING-1 align trial (default off): IG_FP8_DEVCSR_MAX_ROWS=64 halves the
/// per-slot padded row bound so the masked FFN's M padding shrinks. The lane
/// keeps its row-bound guard (rows > cap falls back to the host-CSR chain), so
/// a halved cap is a performance-only knob and cannot change the numerics of
/// the rows the lane still serves.
pub(crate) const FP8_DEVCSR_MAX_ROWS: usize = 128;

/// The row bound actually used: IG_FP8_DEVCSR_MAX_ROWS when it parses to a
/// supported value (64 or 128), else the 128 default. Latching happens at lane
/// build time (once per process), matching the other device-CSR knobs.
/// Stage-2 S2: lift the
/// historical `rows > align` refusal of the device-CSR lane so a chunk-level
/// prefill step can reach the block-scale lane at all. Default off: unset or
/// `0` keeps the historical refusal and the historical allocation, i.e. the
/// lane's behaviour and its buffers stay byte-identical.
///
/// Graph contract: `dsv4_moe_fp8_dev_csr` consults this per layer, i.e. from
/// inside the EP whole-step capture region, so the read goes through the
/// capture guard like `ep_pad_launches` does. The dispatcher freezes
/// `IG_FP8_DEVCSR_S2` (effective value, `"0"` = off) before arming the guard,
/// so an in-region read returns the frozen value without counting a
/// graph-hostile env hit; without the freeze the capture would be refused
/// (guard_total > 0 -> permanent loud eager fallback). The OnceLock is
/// initialized by `fp8_devcsr_max_rows` at lane build, before any capture, so
/// the frozen value and the lane the buffers were sized for cannot disagree.
pub(crate) fn fp8_devcsr_s2_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        ig_kernels::ep_capture_guard::env("IG_FP8_DEVCSR_S2")
            .is_some_and(|v| !v.trim().is_empty() && v.trim() != "0")
    })
}

/// Rows of the aligned m-grouped layout bounding box (the launcher's M).
///
/// `rows` is the token-row count of the step. Every group holds at most
/// `rows` entries and at most `min(rows, n_local)` groups are non-empty, so
/// every non-empty group needs at most `ceil(rows / align)` alignment blocks
/// and `align * ceil(rows / align) * min(rows, n_local)` bounds the layout for
/// ANY `rows`. The historical `align * min(rows, n_local)` is only valid while
/// `rows <= align` (then every group needs exactly one block); above that it
/// under-estimates, e.g. rows=256 / n_local=32 admits
/// `[256, 42 x 31]` pairs = 256 + 31*128 = 4224 > 4096 = the old bound.
/// Covered by the unit test `devcsr_m_fixed_covers_any_rows`.
pub(crate) fn devcsr_m_fixed(rows: usize, align: usize, n_local: usize) -> usize {
    let a = align.max(1);
    rows.div_ceil(a).max(1) * a * rows.min(n_local.max(1))
}

/// Stage-2 S3:
/// the tight, still host-static aligned layout bound.
///
/// The device kernel builds `abounds` as the aligned cumulative sum of the
/// per-expert counts and then stretches the last non-empty group to `m_fixed`
/// (ig_fp8_act_quant.cu:310-326), so `m_fixed` is BOTH the launcher M and a
/// hard scratch bound: it must never be smaller than
///
///   L = sum over non-empty groups g of align * ceil(cnt_g / align)
///
/// A smaller value overwrites abounds entries and corrupts the layout
/// silently, so every tier below is a provable upper bound, never a guess.
///
/// The bound is PER SLOT: the kernel runs one block per routed slot
/// (ig_fp8_act_quant.cu:274,356) and `m_fixed` sizes that slot's own table and
/// its own GEMM M. Within one slot a row contributes at most one pair, so
///
///   P = sum_g cnt_g <= rows               (one pair per row per slot)
///   G = #non-empty groups <= min(n_local, P)
///   align * ceil(x / align) <= x + align - 1
///   L = sum_g align * ceil(cnt_g / align) <= P + G * (align - 1)
///   L <= (rows + min(n_local, rows) * (align - 1)) / align blocks
///
/// The division is exact-integer (floor of a real upper bound), so the value
/// is already a whole number of alignment blocks -- which the launcher needs
/// anyway (`ig_fp8_quant_contiguous` refuses `m_total % 128 != 0`,
/// ig_fp8_act_quant.cu:404). At the DSV4 working point (n_local=32, align=128)
/// this is 16.25x tighter than the S2 general bound at rows=4096 (8064 vs
/// 131072 rows) and still covers the worst-case skew, e.g. 31 groups of one
/// row plus one group holding the remaining 4065 rows (63 blocks = 8064
/// rows). It degenerates to the historical decode bound for rows <= align
/// (rows=8 -> 1024) and is never smaller than the true layout.
pub(crate) fn devcsr_m_fixed_tight(rows: usize, align: usize, n_local: usize) -> usize {
    let a = align.max(1);
    let rows = rows.max(1);
    let groups = n_local.max(1).min(rows);
    let blocks = rows.saturating_add(groups.saturating_mul(a - 1)) / a;
    a * blocks.max(1)
}

/// Layout-bound tier of the device-CSR lane (Stage-2 S3). `tight` (default)
/// is [`devcsr_m_fixed_tight`]; `general` is the S2 [`devcsr_m_fixed`] and is
/// kept as the configurable conservative tier. Parsed once per process through
/// the capture guard, like the S2 switch, so a capture can never see it move.
pub(crate) const FP8_DEVCSR_BOUND_TIGHT: &str = "tight";
pub(crate) const FP8_DEVCSR_BOUND_GENERAL: &str = "general";

pub(crate) fn fp8_devcsr_bound_tier() -> &'static str {
    static V: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    V.get_or_init(|| match ig_kernels::ep_capture_guard::env("IG_FP8_DEVCSR_BOUND") {
        Some(v) if v.trim().eq_ignore_ascii_case(FP8_DEVCSR_BOUND_GENERAL) => {
            FP8_DEVCSR_BOUND_GENERAL
        }
        _ => FP8_DEVCSR_BOUND_TIGHT,
    })
}

/// The layout bound selected for this process (see [`devcsr_m_fixed_tight`]).
pub(crate) fn devcsr_m_fixed_for(rows: usize, align: usize, n_local: usize) -> usize {
    if fp8_devcsr_bound_tier() == FP8_DEVCSR_BOUND_GENERAL {
        devcsr_m_fixed(rows, align, n_local)
    } else {
        devcsr_m_fixed_tight(rows, align, n_local)
    }
}

/// Stage-2 S3: the lane row cap is the engine real receive width, not the
/// local `t_max`.
///
/// With fixed receive the routed-MoE hook hands the FFN exactly the padded
/// receive bound as its row count (`num_recv_tokens = num_worst_tokens`,
/// deep_ep_cabi.cpp; ig-ep-cli.rs `bound_rows`), and that bound is
/// `world * bound_r` with `bound_r = min(outer_chunk, moe_dispatch_rows()) <=
/// prefill_alloc_rows()`. The device-CSR lane is offered those rows, so its
/// cap must cover `world * prefill_alloc_rows()`; the S2 form (the local step
/// alone) made every prefill step fall through to the host-readback lane
/// (measured: rows=512 at step 64 = 4x the S2 cap of 128, archived census job
/// a measured run).
pub fn devcsr_rows_cap(world: usize, alloc_rows: usize, floor_rows: usize) -> usize {
    alloc_rows.max(1).saturating_mul(world.max(1)).max(floor_rows)
}

/// EP world of the receive bound (`IG_EP_WORLD`, default 1 = the single-card
/// lane, whose cap keeps the historical floor).
fn devcsr_ep_world() -> usize {
    std::env::var("IG_EP_WORLD")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|w| w.max(1))
        .unwrap_or(1)
}

/// Stage-2 S3 J8 lane self-proof counters: served layers (the lane really ran),
/// over-cap refusals and the widest row count the lane was offered. Read by
/// ig-ep-cli at the end of a run so a lease can prove the device-CSR lane was
/// exercised instead of silently falling back (ticket J8).
static FP8_DEVCSR_SERVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FP8_DEVCSR_OVER_CAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FP8_DEVCSR_MAX_ROWS_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn fp8_devcsr_lane_stats() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering;
    (
        FP8_DEVCSR_SERVED.load(Ordering::Relaxed),
        FP8_DEVCSR_OVER_CAP.load(Ordering::Relaxed),
        FP8_DEVCSR_MAX_ROWS_SEEN.load(Ordering::Relaxed),
    )
}

fn fp8_devcsr_note_rows(rows: usize) {
    use std::sync::atomic::Ordering;
    FP8_DEVCSR_MAX_ROWS_SEEN.fetch_max(rows as u64, Ordering::Relaxed);
}

fn fp8_devcsr_note_served(rows: usize) {
    use std::sync::atomic::Ordering;
    FP8_DEVCSR_SERVED.fetch_add(1, Ordering::Relaxed);
    FP8_DEVCSR_MAX_ROWS_SEEN.fetch_max(rows as u64, Ordering::Relaxed);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: FP8 device-CSR lane SERVED its first layer (rows {rows}); J8 lane self-proof counter armed"
        )
    });
}

/// Stage-2 S3 loud marker: a prefill step above the lane cap used to return
/// `Ok(false)` with no trace and let the host-readback chain carry the work
/// (see the lane entry). A silent demotion is exactly what the repository
/// forbids, so the event is counted, printed once with the formula and the
/// remedy, and reported through `fp8_devcsr_lane_stats`.
fn fp8_devcsr_over_cap_note(il: usize, rows: usize, cap: usize) {
    use std::sync::atomic::Ordering;
    FP8_DEVCSR_OVER_CAP.fetch_add(1, Ordering::Relaxed);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: FP8 dev-CSR lane OVER ROW CAP (first at layer {il}): rows {rows} > cap {cap}; the lane is bypassed and the host-readback chain carries the layer. cap = IG_EP_WORLD x prefill_alloc_rows() = world x max(t_max, IG_PREFILL_MOE_STEP); remedy: lower IG_EP_WORLD / IG_PREFILL_MOE_STEP, or raise the cap together with the receive bound -- Stage-2 S3, ticket J8"
        )
    });
}

pub(crate) fn fp8_devcsr_max_rows() -> usize {
    // S2/S3: the cap follows the real receive width (`world * step`), otherwise
    // the lifted alignment bound would still be blocked by `rows > csr_rows_cap`.
    if fp8_devcsr_s2_enabled() {
        return devcsr_rows_cap(devcsr_ep_world(), prefill_alloc_rows(), FP8_DEVCSR_MAX_ROWS);
    }
    match std::env::var("IG_FP8_DEVCSR_MAX_ROWS") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if n == 64 || n == 128 => n,
            _ => FP8_DEVCSR_MAX_ROWS,
        },
        Err(_) => FP8_DEVCSR_MAX_ROWS,
    }
}

/// EP overlap lane (IG_EP_SLOT_STREAMS=P, default off): the k independent
/// per-slot routed-expert chains of the FP8 device-CSR path run on P side
/// streams instead of serially on one. 0/1 (or an unparsable value) keeps the
/// historical serial loop byte for byte; 2..=8 arms the overlapped lane.
/// Parsed once per process.
pub(crate) fn ep_slot_streams() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| parse_slot_streams(std::env::var("IG_EP_SLOT_STREAMS").ok().as_deref()))
}

/// Pure parse of the IG_EP_SLOT_STREAMS value (unit-tested without a device).
fn parse_slot_streams(v: Option<&str>) -> usize {
    match v.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(n) if (2..=8).contains(&n) => n,
        _ => 0,
    }
}

/// Slot s runs on side stream s % p; with p streams every slot lands on
/// exactly one stream and the per-slot partials stay disjoint.
fn slot_stream_index(slot: usize, p: usize) -> usize {
    debug_assert!(p > 0);
    slot % p
}

/// Stage-2 round-6: `IG_EXPERT_CHAIN_STREAMS=n` runs the SHORT cell's merged
/// masked expert chains on n side streams instead of serially on the caller
/// stream (default off; `1` is today's behaviour, spelled out).
///
/// Why. The short cell's expert segment is 9.58 ms/step for ~3.62 GB/step =
/// 0.38 TB/s, i.e. latency bound, while the layer's three masked chains are
/// independent: each covers a disjoint `g_slots` subset of the k routed slots,
/// builds its own masked dispatch table region, and (with this switch) owns its
/// own scratch and partial. Running them on three streams lets the three
/// small-M masked GEMMs occupy different SMs instead of queueing behind each
/// other on one stream.
///
/// Value contract (same discipline as `DS_EXPERT_T` / `IG_EXPERT_CHAIN_MERGE`):
///   unset / "" / "0"  the shipped serial chain loop, byte-identical (the switch
///                     is not read on the layer path; the lane allocates
///                     nothing and creates no stream).
///   "1"               today's behaviour, stated explicitly (no streams armed).
///   "2".."8"          arm n side streams (clamped to the layer's chain count
///                     and to `k`, the maximum possible chain count; the
///                     effective number is printed once as
///                     `EXPERT_CHAIN_STREAMS_ARMED ... chains=.. streams=..`).
///   anything else     refused by name (EXPERT_CHAIN_STREAMS_REFUSED), never
///                     clamped and never silently off.
/// Numerics do not change with n: the chains write into per-chain partials and
/// every chain's own weighted accumulate is replayed in ascending chain order
/// after the join, i.e. the serial arm's own f32 add sequence (see
/// `chain_slot_windows` and the `overlapped_accumulate_keeps_the_serial_add_order`
/// unit test). Latched once so a captured launch body can never re-read the
/// environment.
pub(crate) fn expert_chain_streams() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        expert_chain_streams_parse(ig_kernels::ep_capture_guard::env("IG_EXPERT_CHAIN_STREAMS").as_deref())
            .unwrap_or_else(|e| panic!("{e}"))
    })
}

/// Widest value `IG_EXPERT_CHAIN_STREAMS` accepts. The real bound is the
/// layer's chain count (`<= k`); this is only the typo guard at parse time, so a
/// value above the model's slot count is clamped at adopt (and reported in the
/// PREALLOC line) instead of silently changing the arm.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) const EXPERT_CHAIN_STREAMS_MAX: usize = 8;

/// Pure value contract of `IG_EXPERT_CHAIN_STREAMS` (unit-testable without
/// touching the device or the process environment). `Ok(0)` means "serial"
/// (unset, empty, "0" and "1"); `Ok(n)` means n side streams; `Err` carries the
/// named refusal for every other value.
pub(crate) fn expert_chain_streams_parse(
    raw: Option<&str>,
) -> std::result::Result<usize, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("0") | Some("1") => Ok(0),
        Some(s) => match s.parse::<usize>() {
            Ok(n) if (2..=EXPERT_CHAIN_STREAMS_MAX).contains(&n) => Ok(n),
            _ => Err(format!(
                "EXPERT_CHAIN_STREAMS_REFUSED: IG_EXPERT_CHAIN_STREAMS={s} is not in {{0,1}} (today's serial masked chains) or {{2..={EXPERT_CHAIN_STREAMS_MAX}}} (that many concurrent chains); no clamping, no silent fallback"
            )),
        },
    }
}

/// Stage-2 round-6: the startup admission gate of `IG_EXPERT_CHAIN_STREAMS`.
///
/// The overlapped chain loop lives in `run_routed_moe_dg_scratch`'s merged arm,
/// i.e. it needs the DG masked lane, one of the two merged groupings, and the
/// per-rank continuous batch lane that adopts the scratch (the R=1 leg's merged
/// grouping is a single chain, so the switch can never overlap anything there).
/// An armed switch on any other lane would be a silent no-op -- the failure mode
/// the engine's fail-loud discipline forbids. Pure host predicate (returns the
/// refusal message) so every refusal is unit-testable without a device.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn expert_chain_streams_gate(
    streams: usize,
    merged: bool,
    dg: bool,
    dp_batch: usize,
) -> std::result::Result<(), String> {
    if streams < 2 {
        return Ok(());
    }
    if !dg {
        return Err(format!(
            "EXPERT_CHAIN_STREAMS_REFUSED: IG_EXPERT_CHAIN_STREAMS={streams} requires DS_EXPERT_DG=1 (the switch overlaps the DG masked expert chains; no silent fallback)"
        ));
    }
    if !merged {
        return Err(format!(
            "EXPERT_CHAIN_STREAMS_REFUSED: IG_EXPERT_CHAIN_STREAMS={streams} requires IG_EXPERT_CHAIN_MERGE=1 or IG_EXPERT_ONE_CHAIN=1 (the switch overlaps the merged chain loop; the per-slot arm has its own IG_EP_SLOT_STREAMS; no silent fallback)"
        ));
    }
    if dp_batch < 2 {
        return Err(format!(
            "EXPERT_CHAIN_STREAMS_REFUSED: IG_EXPERT_CHAIN_STREAMS={streams} requires the per-rank continuous batch lane (IG_DP_BATCH>=2, got {dp_batch}; the R=1 leg's merged grouping is one chain, so the switch would be a silent no-op there; no silent fallback)"
        ));
    }
    Ok(())
}

/// The layer's merged chains as `(slot0, ns)` windows, i.e. the mask every chain
/// covers and therefore the order the weighted accumulate must replay.
///
/// The serial arm walks exactly these windows in this order (`for c in
/// 0..n_chain`, slots `slot0..slot0+ns` inside each), and the overlapped arm
/// replays the same windows in the same ascending order after the join, so the
/// f32 add sequence per output element is a function of `(k, g_slots)` alone and
/// cannot depend on the stream count.
#[cfg_attr(not(ig_fp8_gemm), allow(dead_code))]
pub(crate) fn chain_slot_windows(k: usize, g_slots: usize) -> Vec<(usize, usize)> {
    if k == 0 || g_slots == 0 {
        return Vec::new();
    }
    (0..merge_chain_count(k, g_slots))
        .map(|c| {
            let slot0 = c * g_slots;
            (slot0, g_slots.min(k - slot0))
        })
        .collect()
}

/// Fail-loud switch for the native FP8 dev-CSR lane: a structural refusal
/// (mis-sized or unallocated lane buffers) must not silently fall back to the
/// Q8 static MoE. Default on; IG_EP_LANE_STRICT=0 restores the historical
/// silent fallback for experiments.
pub(crate) fn ep_lane_strict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("IG_EP_LANE_STRICT").is_ok_and(|v| v == "0"))
}

/// EP slot fan-out diagnosis (IG_EP_SLOT_PROF=1, default off): arm the
/// per-layer per-slot non-empty-group accumulator inside the device-CSR
/// kernel. Measurement only; nothing else reads it.
pub(crate) fn ep_slot_prof_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_EP_SLOT_PROF").is_ok_and(|v| v != "0" && !v.is_empty()))
}

/// Alignment-B: the fixed contiguous-layout scratch one FP8/FP4 chain needs
/// for m_max padded rows. Every buffer is grown up front so a capture never
/// allocates; shared by the primary lane scratch and the EP overlap lane's
/// per-stream copies.
#[cfg(ig_fp8_gemm)]
fn fp8_devcsr_scratch(m_max: usize, ne: usize, nff: usize) -> Result<Fp8FfnScratch> {
    let mut sc = Fp8FfnScratch::default();
    fp8_buf(&mut sc.a, m_max * ne)?;
    fp8_buf(&mut sc.a_sf, m_max * ne.div_ceil(128).div_ceil(4) * 4)?;
    fp8_buf(&mut sc.gate_d, m_max * nff * 4)?;
    fp8_buf(&mut sc.up_d, m_max * nff * 4)?;
    fp8_buf(&mut sc.mid_g, m_max * nff * 4)?;
    fp8_buf(&mut sc.mid_q, m_max * nff)?;
    fp8_buf(&mut sc.mid_sf, m_max * nff.div_ceil(128).div_ceil(4) * 4)?;
    fp8_buf(&mut sc.down_d, m_max * ne * 4)?;
    fp8_buf(&mut sc.m_idx, m_max * 4)?;
    // The contiguous launcher reads m_indices before the first quantiser
    // write only when no group is non-empty; seed it with -1 so that path
    // stays inside the expert-table range.
    let m_idx = sc.m_idx.as_mut().expect("m_idx seeded");
    ig_kernels::fill_bytes(m_idx, 0xFF, m_idx.bytes())?;
    Ok(sc)
}

/// Process-wide DeepGEMM init. It MUST run outside any stream capture:
/// deep_jit constructs its Runtime through a lazy global that re-installs on
/// every dg_init call (the C ABI has no early return), and the constructor
/// calls cudaFree(nullptr), which CUDA refuses on a capturing stream. The
/// EP dev-CSR lane therefore initializes this once at lane build; the chain
/// callers read the cached result instead of calling dg_init again (a second
/// call inside the capture aborts the runtime construction -- measured on
/// a measured run).
#[cfg(ig_fp8_gemm)]
fn dg_init_cached() -> std::result::Result<(), String> {
    static DG_INIT: std::sync::OnceLock<std::result::Result<(), String>> =
        std::sync::OnceLock::new();
    DG_INIT
        .get_or_init(|| fp8_gemm_pkg().and_then(|pkg| ig_kernels::deepgemm_abi::init(&pkg)))
        .clone()
}

/// S1 W-E: DeepGEMM package root, resolved once per process: `IG_GEMM_PKG`,
/// else `$DEEPGEMM_CABI_OUT/pkg`. Neither set is an error (there is no
/// default location).
#[cfg(ig_fp8_gemm)]
fn fp8_gemm_pkg() -> std::result::Result<String, String> {
    if let Ok(p) = std::env::var("IG_GEMM_PKG") {
        if !p.is_empty() {
            return Ok(p);
        }
    }
    if let Ok(out) = std::env::var("DEEPGEMM_CABI_OUT") {
        if !out.is_empty() {
            return Ok(format!("{out}/pkg"));
        }
    }
    Err("the DeepGEMM package root is not set: export IG_GEMM_PKG (or DEEPGEMM_CABI_OUT)".into())
}

/// S1 W-E: one DeepGEMM tensor record over a device pointer.
#[cfg(ig_fp8_gemm)]
fn fp8_dt(
    data: *const std::ffi::c_void,
    sizes: [i64; 3],
    strides: [i64; 3],
    ndim: i32,
    dtype: i32,
) -> ig_kernels::deepgemm_abi::dg_tensor {
    ig_kernels::deepgemm_abi::dg_tensor {
        data: data as *mut std::ffi::c_void,
        sizes,
        strides,
        ndim,
        dtype,
    }
}

/// S1 M8: D2H min/max/NaN probe for one FP8 FFN stage (IG_FP8_DEBUG_NAN=1).
#[cfg(ig_fp8_gemm)]
fn fp8_dbg_f32(buf: &DeviceBuf, n: usize, tag: &str) {
    if std::env::var_os("IG_FP8_DEBUG_NAN").is_none() {
        return;
    }
    match buf.read_f32(n) {
        Ok(v) => {
            let mut nan = 0usize;
            let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
            for &x in &v {
                if x.is_nan() { nan += 1; }
                else { if x < mn { mn = x; } if x > mx { mx = x; } }
            }
            eprintln!("[fp8-nan] {tag} n={n} nan={nan} min={mn:.6e} max={mx:.6e}");
        }
        Err(e) => eprintln!("[fp8-nan] {tag} read failed: {}", e.0),
    }
}

/// S1 M8: D2H zero/max probe for an E4M3 byte buffer.
#[cfg(ig_fp8_gemm)]
fn fp8_dbg_u8(buf: &DeviceBuf, n: usize, tag: &str) {
    if std::env::var_os("IG_FP8_DEBUG_NAN").is_none() {
        return;
    }
    let mut v = vec![0u8; n];
    match buf.read(0, &mut v) {
        Ok(()) => {
            let zero = v.iter().filter(|&&x| x == 0).count();
            let mx = v.iter().copied().max().unwrap_or(0);
            eprintln!("[fp8-nan] {tag} n={n} zero={zero} max_u8={mx}");
        }
        Err(e) => eprintln!("[fp8-nan] {tag} read failed: {}", e.0),
    }
}

/// S1 M8: count NaN rows among the valid rows (i < masked[g]) of an F32 buffer.
#[cfg(ig_fp8_gemm)]
fn fp8_dbg_valid(buf: &DeviceBuf, masked: &DeviceBuf, grp: usize, m: usize, dim: usize, tag: &str) {
    if std::env::var_os("IG_FP8_DEBUG_NAN").is_none() {
        return;
    }
    let vals = match buf.read_f32(grp * m * dim) { Ok(v) => v, Err(_) => return };
    let mut mb = vec![0u8; grp * 4];
    if masked.read(0, &mut mb).is_err() {
        return;
    }
    let masked: Vec<i32> = mb
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (mut valid, mut nan_rows) = (0usize, 0usize);
    for g in 0..grp {
        for i in 0..masked[g].max(0) as usize {
            valid += 1;
            let base = (g * m + i) * dim;
            if vals[base..base + dim].iter().any(|x| x.is_nan()) {
                nan_rows += 1;
            }
        }
    }
    eprintln!("[fp8-nan] {tag} valid_rows={valid} nan_rows={nan_rows}");
}

/// S1 M8: D2H min/max/head probe for an i32 table.
#[cfg(ig_fp8_gemm)]
fn fp8_dbg_i32(buf: &DeviceBuf, n: usize, tag: &str) {
    if std::env::var_os("IG_FP8_DEBUG_NAN").is_none() {
        return;
    }
    let mut v = vec![0u8; n * 4];
    match buf.read(0, &mut v) {
        Ok(()) => {
            let vals: Vec<i32> = v
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mn = vals.iter().copied().min().unwrap_or(0);
            let mx = vals.iter().copied().max().unwrap_or(0);
            let head: Vec<i32> = vals.iter().copied().take(12).collect();
            eprintln!("[fp8-nan] {tag} n={n} min={mn} max={mx} head={head:?}");
        }
        Err(e) => eprintln!("[fp8-nan] {tag} read failed: {}", e.0),
    }
}

/// S1 W-E: default-off stub. With IG_FP8_GEMM unset the native arena is never
/// published, so this only documents the dispatch shape.
#[cfg(not(ig_fp8_gemm))]
#[allow(clippy::too_many_arguments)]
pub fn ep8_card_mmq_ffn_fp8(
    _gate: &super::DeviceNativeWeight,
    _up: &super::DeviceNativeWeight,
    _down: &super::DeviceNativeWeight,
    _expert_of_row: &[i32],
    _n_local: usize,
    _recv: &DeviceBuf,
    _recv_rows: u32,
    _weights: &DeviceBuf,
    _scratch: &mut Fp8FfnScratch,
    _mid: &mut DeviceBuf,
    _out: &mut DeviceBuf,
    _mmq_bounds: &mut DeviceBuf,
    _mmq_sf_stage: &DeviceBuf,
    _ev_mmq: &ig_kernels::XEvent,
    _in_dim: u32,
    _mid_dim: u32,
    _act_op: u32,
) -> Result<bool> {
    Ok(false)
}

/// Alignment-A: one slot's prebuilt contiguous table, handed to the launcher
/// by the de-blocking lane. The table bytes already live in device memory
/// (uploaded with the layer's other slots through pinned staging), so the
/// launcher neither rebuilds the host CSR table nor performs a pageable idx
/// H2D that would drain the stream.
#[cfg(ig_fp8_gemm)]
pub(crate) struct Fp8ContigPlan {
    /// Full i32 table: bounds ++ ids_dst ++ abounds ++ (0, m_total).
    pub(crate) idx: DeviceBuf,
    pub(crate) n_valid: usize,
    pub(crate) m_total: usize,
    pub(crate) max_tiles: usize,
    pub(crate) max_count: usize,
    /// Alignment-B device tables: the padded-source gather for the mid stage.
    /// When present the launcher keeps the mid quantisation grouped (it reads
    /// only the valid rows) and masks the swiglu, so both passes stay
    /// proportional to the valid rows instead of the padded layout. None on
    /// every host-built (alignment-A) plan.
    pub(crate) ids_pad: Option<DeviceBuf>,
}

/// Alignment-A: host build of one slot's contiguous table. Identical
/// arithmetic to the block inside ep8_card_mmq_ffn_fp8_contiguous, extracted
/// so the de-blocking lane can build every slot's table in one pre-pass.
/// Returns None on the same conditions that make the launcher return
/// Ok(false) before any kernel runs (no valid rows / empty aligned layout).
#[cfg(ig_fp8_gemm)]
pub(crate) fn fp8_contig_plan(
    expert_of_row: &[i32],
    n_local: usize,
) -> Option<(Vec<i32>, usize, usize, usize, usize)> {
    let grp = n_local;
    let (bounds, ids_dst, _ids_inv, _ncols_max) = moe_mmq_group_masked(expert_of_row, n_local);
    if ids_dst.is_empty() {
        return None;
    }
    let n_valid = ids_dst.len();
    let align = dg_masked_align();
    let mut abounds: Vec<i32> = Vec::with_capacity(grp + 1);
    abounds.push(0);
    let mut acc = 0usize;
    let mut max_tiles = 0usize;
    let mut max_count = 0usize;
    for g in 0..grp {
        let cnt = (bounds[g + 1] - bounds[g]).max(0) as usize;
        max_count = max_count.max(cnt);
        let aligned = cnt.div_ceil(align) * align;
        max_tiles = max_tiles.max(aligned / align);
        acc += aligned;
        abounds.push(acc as i32);
    }
    let m_total = acc;
    if m_total == 0 || max_tiles == 0 {
        return None;
    }
    let mut idx_host: Vec<i32> = Vec::with_capacity(grp + 1 + n_valid + grp + 1 + 2);
    idx_host.extend_from_slice(&bounds);
    idx_host.extend_from_slice(&ids_dst);
    idx_host.extend_from_slice(&abounds);
    idx_host.push(0);
    idx_host.push(m_total as i32);
    Some((idx_host, n_valid, m_total, max_tiles, max_count))
}

/// Alignment-B: host oracle for the device selection/CSR kernel
/// (\`ig_fp8_dev_csr\`). Returns one slot's flat dispatch table
/// (bounds | ids padded to rows | abounds | dense), that slot's padded-source
/// gather and its router weights, byte for byte what the kernel must write.
/// Pure CPU, so the local unit tests cover the layout contract and the lease
/// selftest (IG_FP8_DEVCSR_CHECK=1) diffs the kernel against it.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fp8_devcsr_oracle(
    sel: &[i32],
    wt: &[f32],
    local_of_global: &[i32],
    rows: usize,
    k: usize,
    n_local: usize,
    m_fixed: usize,
    align: usize,
    slot: usize,
) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
    let nb = n_local + 1;
    let n_expert = local_of_global.len();
    let local_of = |t: usize| -> i32 {
        let gid = sel[t * k + slot];
        if gid >= 0 && (gid as usize) < n_expert {
            local_of_global[gid as usize]
        } else {
            -1
        }
    };
    let mut hist = vec![0i32; n_local];
    let mut wslot = vec![0f32; rows];
    for t in 0..rows {
        let e = local_of(t);
        if e >= 0 && (e as usize) < n_local {
            hist[e as usize] += 1;
        }
        wslot[t] = wt[t * k + slot];
    }
    let mut bounds = vec![0i32; nb];
    let mut acc = 0i32;
    for e in 0..n_local {
        bounds[e] = acc;
        acc += hist[e];
    }
    bounds[n_local] = acc;
    let mut abounds = vec![0i32; nb];
    let mut base = 0i32;
    let mut last: i32 = -1;
    for e in 0..n_local {
        abounds[e] = base;
        if hist[e] > 0 {
            last = e as i32;
            base += (hist[e] + align as i32 - 1) / align as i32 * align as i32;
        }
    }
    if last >= 0 {
        for e in (last as usize + 1)..=n_local {
            abounds[e] = m_fixed as i32;
        }
    } else {
        abounds[n_local] = 0;
    }
    let mut ids = vec![0i32; rows];
    let mut ids_pad = vec![0i32; rows];
    let mut cur = bounds.clone();
    for t in 0..rows {
        let e = local_of(t);
        if e < 0 || (e as usize) >= n_local {
            continue;
        }
        let pos = cur[e as usize] as usize;
        cur[e as usize] += 1;
        ids[pos] = t as i32;
        ids_pad[pos] = abounds[e as usize] + (pos as i32 - bounds[e as usize]);
    }
    let mut tab = Vec::with_capacity(2 * nb + rows + 2);
    tab.extend_from_slice(&bounds);
    tab.extend_from_slice(&ids);
    tab.extend_from_slice(&abounds);
    tab.push(0);
    tab.push(m_fixed as i32);
    (tab, ids_pad, wslot)
}

/// Alignment-B: one-shot device-vs-oracle diff of the selection/CSR tables
/// (IG_FP8_DEVCSR_CHECK=1, default off, eager steps only). Prints
/// "ds: IG_FP8_DEVCSR_CHECK ok=<0|1> ..." so the lease log carries the verdict.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
fn fp8_devcsr_check(
    sel: &DeviceBuf,
    wt: &DeviceBuf,
    local: &DeviceBuf,
    tab: &DeviceBuf,
    ids_pad: &DeviceBuf,
    wslot: &DeviceBuf,
    n_expert: usize,
    rows: usize,
    k: usize,
    n_local: usize,
    m_fixed: usize,
    align: usize,
    tab_stride: usize,
) -> Result {
    let mut raw = vec![0u8; rows * k * 4];
    sel.read(0, &mut raw)?;
    let sel_v: Vec<i32> = raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let wt_v = wt.read_f32(rows * k)?;
    let mut lraw = vec![0u8; n_expert * 4];
    local.read(0, &mut lraw)?;
    let local_v: Vec<i32> = lraw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut traw = vec![0u8; k * tab_stride * 4];
    tab.read(0, &mut traw)?;
    let tab_v: Vec<i32> = traw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut praw = vec![0u8; k * rows * 4];
    ids_pad.read(0, &mut praw)?;
    let pad_v: Vec<i32> = praw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let w_v = wslot.read_f32(k * rows)?;
    let mut bad = 0usize;
    let mut first = String::new();
    for slot in 0..k {
        let (tab_o, pad_o, w_o) =
            fp8_devcsr_oracle(&sel_v, &wt_v, &local_v, rows, k, n_local, m_fixed, align, slot);
        let base = slot * tab_stride;
        for (i, &want) in tab_o.iter().enumerate() {
            if tab_v[base + i] != want {
                bad += 1;
                if first.is_empty() {
                    first = format!("tab slot={slot} i={i} got={} want={want}", tab_v[base + i]);
                }
            }
        }
        for i in 0..rows {
            if pad_v[slot * rows + i] != pad_o[i] {
                bad += 1;
                if first.is_empty() {
                    first = format!(
                        "ids_pad slot={slot} i={i} got={} want={}",
                        pad_v[slot * rows + i], pad_o[i]
                    );
                }
            }
            if w_v[slot * rows + i].to_bits() != w_o[i].to_bits() {
                bad += 1;
                if first.is_empty() {
                    first = format!(
                        "wslot slot={slot} i={i} got={} want={}",
                        w_v[slot * rows + i], w_o[i]
                    );
                }
            }
        }
    }
    eprintln!(
        "ds: IG_FP8_DEVCSR_CHECK ok={} mismatch={bad} slots={k} rows={rows} n_local={n_local} m_fixed={m_fixed} first=[{first}]",
        u8::from(bad == 0)
    );
    Ok(())
}

/// S1 M8: contiguous/masked dispatch for the FP8/FP4 grouped FFN.
///
/// `IG_FP8_GEMM_MODE` selects the m-grouped launcher: "masked" runs the masked
/// path only; anything else (the default, "contiguous") runs the contiguous
/// path and falls back to masked on any shape/JIT failure, so the masked arm
/// stays available for A/B and rollback.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
pub fn ep8_card_mmq_ffn_fp8(
    gate: &super::DeviceNativeWeight,
    up: &super::DeviceNativeWeight,
    down: &super::DeviceNativeWeight,
    expert_of_row: &[i32],
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    mid: &mut DeviceBuf,
    out: &mut DeviceBuf,
    mmq_bounds: &mut DeviceBuf,
    mmq_sf_stage: &DeviceBuf,
    ev_mmq: &ig_kernels::XEvent,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
) -> Result<bool> {
    ep8_card_mmq_ffn_fp8_planned(
        gate, up, down, expert_of_row, n_local, recv, recv_rows, weights, scratch, mid, out,
        mmq_bounds, mmq_sf_stage, ev_mmq, in_dim, mid_dim, act_op, None,
    )
}

/// Alignment-A sibling of ep8_card_mmq_ffn_fp8 that carries an optional
/// prebuilt contiguous table. Every other argument and every kernel is
/// unchanged, so a None plan is byte for byte the historical dispatch.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ep8_card_mmq_ffn_fp8_planned(
    gate: &super::DeviceNativeWeight,
    up: &super::DeviceNativeWeight,
    down: &super::DeviceNativeWeight,
    expert_of_row: &[i32],
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    mid: &mut DeviceBuf,
    out: &mut DeviceBuf,
    mmq_bounds: &mut DeviceBuf,
    mmq_sf_stage: &DeviceBuf,
    ev_mmq: &ig_kernels::XEvent,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
    plan: Option<&Fp8ContigPlan>,
) -> Result<bool> {
    let mode = std::env::var("IG_FP8_GEMM_MODE").unwrap_or_default();
    if mode == "masked" {
        return ep8_card_mmq_ffn_fp8_masked(
            gate, up, down, expert_of_row, n_local, recv, recv_rows, weights, scratch, mid, out,
            mmq_bounds, mmq_sf_stage, ev_mmq, in_dim, mid_dim, act_op,
        );
    }
    match ep8_card_mmq_ffn_fp8_contiguous(
        gate, up, down, expert_of_row, n_local, recv, recv_rows, weights, scratch, out, in_dim,
        mid_dim, act_op, plan, None,
    ) {
        Ok(true) => {
            // S1 WO-D: prove in the lease log that the contiguous launcher --
            // not the masked fallback -- actually ran. Printed once per process.
            static CONTIG_ACTIVE: std::sync::Once = std::sync::Once::new();
            CONTIG_ACTIVE.call_once(|| {
                eprintln!("ds: contiguous FP8 FFN ACTIVE (m-grouped contiguous launcher)")
            });
            Ok(true)
        }
        Ok(false) => {
            // S1 WO-D: the empty-group / unsupported-shape case is distinct from
            // a real launcher error; splitting the markers is what makes the
            // "contiguous unavailable" root cause visible in one lease.
            static CONTIG_UNSUPPORTED: std::sync::Once = std::sync::Once::new();
            CONTIG_UNSUPPORTED.call_once(|| {
                eprintln!(
                    "ds: contiguous FP8 FFN unsupported shape (Ok(false)), falling back to masked"
                )
            });
            ep8_card_mmq_ffn_fp8_masked(
                gate, up, down, expert_of_row, n_local, recv, recv_rows, weights, scratch, mid,
                out, mmq_bounds, mmq_sf_stage, ev_mmq, in_dim, mid_dim, act_op,
            )
        }
        Err(e) => {
            static CONTIG_ERROR: std::sync::Once = std::sync::Once::new();
            CONTIG_ERROR.call_once(|| {
                eprintln!("ds: contiguous FP8 FFN error: {e}; falling back to masked")
            });
            ep8_card_mmq_ffn_fp8_masked(
                gate, up, down, expert_of_row, n_local, recv, recv_rows, weights, scratch, mid,
                out, mmq_bounds, mmq_sf_stage, ev_mmq, in_dim, mid_dim, act_op,
            )
        }
    }
}

/// S1 W-E: FP8/FP4 tensor-core sibling of ep8_card_mmq_ffn_masked.
///
/// Gathers the W-C grouped rows, quantises recv to E4M3 + packed UE8M0, runs
/// the masked m-grouped gate/up GEMMs (E4M3 x MXFP4), applies SwiGLU,
/// quantises the grouped mid, runs the down GEMM, and scatters the weighted
/// rows back to the original recv order. Any shape/JIT failure returns
/// Ok(false) so the caller keeps the Q8_0/MXFP4 masked fallback.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
fn ep8_card_mmq_ffn_fp8_masked(
    gate: &super::DeviceNativeWeight,
    up: &super::DeviceNativeWeight,
    down: &super::DeviceNativeWeight,
    expert_of_row: &[i32],
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    _mid: &mut DeviceBuf,
    out: &mut DeviceBuf,
    _mmq_bounds: &mut DeviceBuf,
    _mmq_sf_stage: &DeviceBuf,
    _ev_mmq: &ig_kernels::XEvent,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
) -> Result<bool> {
    use ig_kernels::deepgemm_abi as dg;
    if n_local == 0 || recv_rows == 0 {
        return Ok(false);
    }
    let in_dim = in_dim as usize;
    let mid_dim = mid_dim as usize;
    if in_dim == 0 || mid_dim == 0 || in_dim % 128 != 0 || mid_dim % 128 != 0 {
        return Ok(false);
    }
    // Stage-2 T3 A-double-prime: the activation scale granularity is latched
    // once at lane build (before capture), so this read is a cached bool.
    let per_row = fp8_act_per_row_enabled();
    // Cached process-wide init (see dg_init_cached): never call dg_init from
    // inside a capture, and never re-install the JIT runtime.
    if let Err(e) = dg_init_cached() {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| eprintln!("ds: IG_FP8_GEMM dg_init failed, FP8 FFN falls back: {e}"));
        return Ok(false);
    }

    let (bounds, ids_dst, _ids_inv, ncols_max) = moe_mmq_group_masked(expert_of_row, n_local);
    if ncols_max == 0 {
        return Ok(false);
    }
    let grp = n_local;
    let m = ncols_max as usize;
    let n_valid = ids_dst.len();
    // S1 M8 (the M8 research note): the masked m-grouped path uses
    // BLOCK_M = get_mk_alignment_for_contiguous_layout() (128
    // by default; heuristics/sm100.hpp:35-46), NOT the dense m<=32/64 ladder
    // (:63-67). m < BLOCK_M makes the flattened 2D TMA store overrun the next
    // group (upstream issue #15). Use the launcher's own alignment via the C ABI
    // so Rust and C++ cannot drift; masked_m keeps the real per-group counts and
    // only valid rows are scattered. Vendor SHA unchanged; the Stage-2 W2a
    // DS_EXPERT_T arm moves this alignment to 16/32/64 through the additive
    // dg_set_mk_alignment entry point, and the default 128 stays byte-identical.
    let block_m = dg_masked_align();
    let m_pad = m.div_ceil(block_m) * block_m;
    let tma_m = m_pad;

    // bounds ++ ids_dst ++ masked_m in one i32 table.
    let mut idx_host: Vec<i32> = Vec::with_capacity(grp + 1 + n_valid + grp);
    idx_host.extend_from_slice(&bounds);
    idx_host.extend_from_slice(&ids_dst);
    for g in 0..grp {
        idx_host.push(bounds[g + 1] - bounds[g]);
    }
    fp8_buf(&mut scratch.idx, idx_host.len() * 4)?
        .write(0, ig_kernels::as_bytes(&idx_host))?;

    let idx_ref = scratch.idx.as_ref().expect("idx ensured");
    let bounds_view = DeviceBuf::from_dev_ptr(
        idx_ref.ptr_at(0) as *mut std::ffi::c_void,
        (grp + 1) * 4,
    );
    let ids_view = DeviceBuf::from_dev_ptr(
        idx_ref.ptr_at((grp + 1) * 4) as *mut std::ffi::c_void,
        n_valid * 4,
    );
    let masked_view = DeviceBuf::from_dev_ptr(
        idx_ref.ptr_at((grp + 1 + n_valid) * 4) as *mut std::ffi::c_void,
        grp * 4,
    );

    // Stage 1: gather + quantise recv -> A(E4M3) + SF.
    let sf_k_a = in_dim.div_ceil(128);
    let packed_a = sf_k_a.div_ceil(4);
    fp8_buf(&mut scratch.a, grp * m_pad * in_dim)?;
    fp8_buf(&mut scratch.a_sf, grp * tma_m * packed_a * 4)?;
    {
        let a = scratch.a.as_mut().expect("a");
        let a_sf = scratch.a_sf.as_mut().expect("a_sf");
        dg::quant_masked(
            recv, dg::ACT_DTYPE_F32, in_dim as u32, Some(&ids_view), &bounds_view,
            grp as u32, m_pad as u32, a, a_sf, per_row,
        )?;
    }
    if std::env::var_os("IG_FP8_DEBUG_NAN").is_some() {
        eprintln!("[fp8-nan] grp={grp} m={m} m_pad={m_pad} ncols_max={ncols_max} n_valid={n_valid} in_dim={in_dim} mid_dim={mid_dim}");
        fp8_dbg_i32(idx_ref, grp + 1 + n_valid + grp, "idx(bounds|ids|masked)");
        fp8_dbg_i32(&masked_view, grp, "masked_m");
        fp8_dbg_u8(scratch.a.as_ref().expect("a"), grp * m_pad * in_dim as usize, "a_u8");
        fp8_dbg_i32(scratch.a_sf.as_ref().expect("a_sf"), grp * tma_m * packed_a, "a_sf");
    }

    // Gate/up masked GEMMs: A[G,m,in] E4M3 x W[G,mid,in] MXFP4 -> D[G,m,mid].
    let g_sf_k = in_dim / 32;
    let g_packed = g_sf_k.div_ceil(4);
    let g_tma = mid_dim.div_ceil(4) * 4;
    fp8_buf(&mut scratch.gate_d, grp * m_pad * mid_dim * 4)?;
    fp8_buf(&mut scratch.up_d, grp * m_pad * mid_dim * 4)?;
    ig_kernels::zero(scratch.gate_d.as_mut().expect("gate_d"), grp * m_pad * mid_dim * 4)?;
    ig_kernels::zero(scratch.up_d.as_mut().expect("up_d"), grp * m_pad * mid_dim * 4)?;
    let a_t = fp8_dt(
        scratch.a.as_ref().expect("a").ptr(),
        [grp as i64, m_pad as i64, in_dim as i64],
        [(m_pad * in_dim) as i64, in_dim as i64, 1],
        3, dg::DG_DTYPE_F8_E4M3,
    );
    let a_sf_t = fp8_dt(
        scratch.a_sf.as_ref().expect("a_sf").ptr(),
        [grp as i64, m_pad as i64, packed_a as i64],
        [(tma_m * packed_a) as i64, 1, tma_m as i64],
        3, dg::DG_DTYPE_INT32,
    );
    let masked_t = fp8_dt(
        masked_view.ptr(),
        [grp as i64, 1, 1], [1, 1, 1], 1, dg::DG_DTYPE_INT32,
    );
    let g_sf_t = fp8_dt(
        gate.sf.ptr(),
        [grp as i64, mid_dim as i64, g_packed as i64],
        [(g_tma * g_packed) as i64, 1, g_tma as i64],
        3, dg::DG_DTYPE_INT32,
    );
    let u_sf_t = fp8_dt(
        up.sf.ptr(),
        [grp as i64, mid_dim as i64, g_packed as i64],
        [(g_tma * g_packed) as i64, 1, g_tma as i64],
        3, dg::DG_DTYPE_INT32,
    );
    let g_b_t = fp8_dt(
        gate.weight.ptr(),
        [grp as i64, mid_dim as i64, in_dim as i64],
        [(mid_dim * (in_dim / 2)) as i64, (in_dim / 2) as i64, 1],
        3, dg::DG_DTYPE_FP4,
    );
    let u_b_t = fp8_dt(
        up.weight.ptr(),
        [grp as i64, mid_dim as i64, in_dim as i64],
        [(mid_dim * (in_dim / 2)) as i64, (in_dim / 2) as i64, 1],
        3, dg::DG_DTYPE_FP4,
    );
    let g_d_t = fp8_dt(
        scratch.gate_d.as_ref().expect("gate_d").ptr(),
        [grp as i64, m_pad as i64, mid_dim as i64],
        [(m_pad * mid_dim) as i64, mid_dim as i64, 1],
        3, dg::DG_DTYPE_F32,
    );
    let u_d_t = fp8_dt(
        scratch.up_d.as_ref().expect("up_d").ptr(),
        [grp as i64, m_pad as i64, mid_dim as i64],
        [(m_pad * mid_dim) as i64, mid_dim as i64, 1],
        3, dg::DG_DTYPE_F32,
    );
    dg::gemm_1d1d(
        &a_t, &a_sf_t, &g_b_t, &g_sf_t, &g_d_t, Some(&masked_t),
        grp as i32, m_pad as i32, mid_dim as i32, in_dim as i32, m_pad as i32,
        128, 32, std::ptr::null_mut(),
    )?;
    dg::gemm_1d1d(
        &a_t, &a_sf_t, &u_b_t, &u_sf_t, &u_d_t, Some(&masked_t),
        grp as i32, m_pad as i32, mid_dim as i32, in_dim as i32, m_pad as i32,
        128, 32, std::ptr::null_mut(),
    )?;
    fp8_dbg_f32(scratch.gate_d.as_ref().expect("gate_d"), grp * m_pad * mid_dim as usize, "gate_d");
    fp8_dbg_f32(scratch.up_d.as_ref().expect("up_d"), grp * m_pad * mid_dim as usize, "up_d");

    // SwiGLU over the grouped layout (router weight is applied at scatter).
    fp8_buf(&mut scratch.mid_g, grp * m_pad * mid_dim * 4)?;
    ig_kernels::swiglu(
        scratch.mid_g.as_mut().expect("mid_g"),
        scratch.gate_d.as_ref().expect("gate_d"),
        scratch.up_d.as_ref().expect("up_d"),
        (grp * m_pad * mid_dim) as u32, 0.0, 1.0, act_op,
    )?;
    fp8_dbg_f32(scratch.mid_g.as_ref().expect("mid_g"), grp * m_pad * mid_dim as usize, "mid_g");

    // Stage 3: quantise the grouped mid -> down A(E4M3) + SF.
    let m_sf_k = mid_dim.div_ceil(128);
    let m_packed = m_sf_k.div_ceil(4);
    fp8_buf(&mut scratch.mid_q, grp * m_pad * mid_dim)?;
    fp8_buf(&mut scratch.mid_sf, grp * tma_m * m_packed * 4)?;
    {
        let mid_g = scratch.mid_g.as_ref().expect("mid_g");
        let mid_q = scratch.mid_q.as_mut().expect("mid_q");
        let mid_sf = scratch.mid_sf.as_mut().expect("mid_sf");
        dg::quant_masked(
            mid_g, dg::ACT_DTYPE_F32, mid_dim as u32, None, &bounds_view,
            grp as u32, m_pad as u32, mid_q, mid_sf, per_row,
        )?;
    }

    // Down masked GEMM: A[G,m,mid] E4M3 x W[G,in,mid] MXFP4 -> D[G,m,in].
    let d_sf_k = mid_dim / 32;
    let d_packed = d_sf_k.div_ceil(4);
    let d_tma = in_dim.div_ceil(4) * 4;
    fp8_buf(&mut scratch.down_d, grp * m_pad * in_dim * 4)?;
    ig_kernels::zero(scratch.down_d.as_mut().expect("down_d"), grp * m_pad * in_dim * 4)?;
    let mq_t = fp8_dt(
        scratch.mid_q.as_ref().expect("mid_q").ptr(),
        [grp as i64, m_pad as i64, mid_dim as i64],
        [(m_pad * mid_dim) as i64, mid_dim as i64, 1],
        3, dg::DG_DTYPE_F8_E4M3,
    );
    let msf_t = fp8_dt(
        scratch.mid_sf.as_ref().expect("mid_sf").ptr(),
        [grp as i64, m_pad as i64, m_packed as i64],
        [(tma_m * m_packed) as i64, 1, tma_m as i64],
        3, dg::DG_DTYPE_INT32,
    );
    // S1 M8: the n<=2048 column split is reverted. The contiguous
    // launcher now carries the n=4096 / k=2048 down shape (ABI gate
    // DG_PROBE_CONTIGUOUS 9/9, n=4096 k=2048 linf_rel 0.0023); the masked arm
    // stays as the A/B and fallback path with its m-pad = mk_alignment.
    let d_b_t = fp8_dt(
        down.weight.ptr(),
        [grp as i64, in_dim as i64, mid_dim as i64],
        [(in_dim * (mid_dim / 2)) as i64, (mid_dim / 2) as i64, 1],
        3, dg::DG_DTYPE_FP4,
    );
    let d_sf_t = fp8_dt(
        down.sf.ptr(),
        [grp as i64, in_dim as i64, d_packed as i64],
        [(d_tma * d_packed) as i64, 1, d_tma as i64],
        3, dg::DG_DTYPE_INT32,
    );
    let d_d_t = fp8_dt(
        scratch.down_d.as_ref().expect("down_d").ptr(),
        [grp as i64, m_pad as i64, in_dim as i64],
        [(m_pad * in_dim) as i64, in_dim as i64, 1],
        3, dg::DG_DTYPE_F32,
    );
    dg::gemm_1d1d(
        &mq_t, &msf_t, &d_b_t, &d_sf_t, &d_d_t, Some(&masked_t),
        grp as i32, m_pad as i32, in_dim as i32, mid_dim as i32, m_pad as i32,
        128, 32, std::ptr::null_mut(),
    )?;
    fp8_dbg_f32(scratch.down_d.as_ref().expect("down_d"), grp * m_pad * in_dim as usize, "down_d");
    fp8_dbg_valid(
        scratch.down_d.as_ref().expect("down_d"),
        &masked_view,
        grp,
        m_pad,
        in_dim as usize,
        "down_d_valid",
    );
    fp8_dbg_u8(scratch.mid_q.as_ref().expect("mid_q"), grp * m_pad * mid_dim as usize, "mid_q");
    fp8_dbg_i32(scratch.mid_sf.as_ref().expect("mid_sf"), grp * tma_m * m_packed, "mid_sf");
    fp8_dbg_u8(&down.weight, 65536, "down.weight_head");
    fp8_dbg_i32(&down.sf, 256, "down.sf_head");

    // Scatter the weighted rows back to the original recv order.
    dg::scatter_rows(
        out,
        scratch.down_d.as_ref().expect("down_d"),
        &ids_view,
        &bounds_view,
        Some(weights),
        grp as u32,
        m_pad as u32,
        in_dim as u32,
    )?;
    fp8_dbg_f32(out, recv_rows as usize * in_dim as usize, "out(oh_c)");
    Ok(true)
}


/// Weight bytes ONE expert of the native FP4 arena streams through the DG masked
/// chain: the interleaved gate|up B slab (MXFP4, 4-bit, so `n*k/2` per role times
/// two roles), its packed UE8M0 scale words, the down B slab and its scale words.
///
/// Pure host arithmetic on the arena's own strides, so the geometry probe's byte
/// model can never drift from the descriptors the two GEMMs are launched with.
/// At the production shape (n_embd 4096, n_ff_exp 2048) it equals the documented
/// 13,369,344 B per expert -- the same constant the legacy Q8/dp4a chain streams,
/// which is why the two chains are comparable byte for byte.
#[cfg(ig_fp8_gemm)]
fn dg_native_expert_bytes(arena: &super::DeviceNativeExpertArena, ne: usize, nff: usize) -> u64 {
    let g_sf_words = arena.gate_tma_mn * arena.gate_packed_sf_k;
    let gate_up_b = arena.gate_up_b_expert_stride(nff, ne).max(0) as u64;
    let gate_up_sf = 4 * arena.gate_up_sf_expert_stride(g_sf_words).max(0) as u64;
    let down_b = (ne * (nff / 2)) as u64;
    let down_sf = 4 * (arena.down_tma_mn * arena.down_packed_sf_k) as u64;
    gate_up_b + gate_up_sf + down_b + down_sf
}

/// Steps 1-4 of the masked expert chain (DS_EXPERT_DG=1):
///   1. gather+quantise recv -> A[G, T, K] E4M3 + packed UE8M0 (only valid
///      rows; padding rows are zeroed by the quantiser);
///   2. ONE merged gate|up masked GEMM (N = 2H, A E4M3 x B MXFP4) -> D1 bf16;
///   3. the fused silu-mul-fp8-quant kernel -> mid_q[G,T,H] + packed SF (the
///      item-5 merge: no separate swiglu + quantise passes);
///   4. one down masked GEMM -> D2 (f32 or bf16, see `down_bf16`).
///
/// Shared by the per-slot arm ([`ep8_card_mmq_ffn_fp8_dg_masked`]) and the
/// Stage-2 S1 merged arm ([`ep8_card_mmq_ffn_fp8_dg_merged`]) so the two can
/// never drift in the quantiser, the GEMM descriptors or the activation; the
/// emit step (weighted scatter vs slot-ordered accumulate) lives in the
/// callers. `down_bf16` is the S1.4 knob: the per-slot arm keeps f32 (the
/// historical bytes), the merged arm asks for bf16 because its only consumer is
/// the f32 accumulate, which converts bf16 back exactly.
///
/// `masked_m` is a device buffer (per-expert counts), so neither arm reads token
/// data on the host: the launch shapes are the host constants (G, T, K, H) and
/// masked_m only stamps how many of each expert's T capacity rows are real.
/// Empty experts (count 0) are included in the launch and contribute nothing.
///
/// `a_slice` is the Stage-2 W2 (`IG_EXPERT_FUSE_PASS=1`) hoist: `Some(s)` means
/// the caller already quantised this chain's activation into slice `s` of the
/// shared A/A-SF buffers with the hoisted real-row launch, so the chain skips
/// its own quantiser and points its gate|up A descriptors at that slice. The
/// bytes are the ones this chain would have produced itself (same gather table,
/// same 128x128 tile scale, same E4M3 rule), so the GEMM input is unchanged.
///
/// Returns Ok(false) when the layout/shape is outside the contract, so the
/// caller keeps its current chain; every refusal is structural (host data), so
/// the decision is identical on every graph replay.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
fn dg_masked_chain_abcd(
    arena: &super::DeviceNativeExpertArena,
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    bounds: &DeviceBuf,
    ids: &DeviceBuf,
    masked_m: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
    down_bf16: bool,
    a_slice: Option<usize>,
    stream: *mut std::ffi::c_void,
) -> Result<bool> {
    use ig_kernels::deepgemm_abi as dg;
    let Some(merged) = arena.merged_gate_up() else {
        return Ok(false);
    };
    let grp = n_local;
    let rows = recv_rows as usize;
    let in_dim = in_dim as usize;
    let mid_dim = mid_dim as usize;
    let align = dg_masked_align();
    let Some(t) = dg_masked_capacity(rows, align) else {
        return Ok(false);
    };
    // Stage-2 round-6 (`IG_EXPERT_EXPECTED_M`, default off): the heuristic's
    // per-group row estimate handed to the two masked GEMMs below. Unset means
    // the historical `expected_m = T`; the launch still passes `m = T` and
    // `masked_m` stays device data, so only the number DeepGEMM ranks layouts
    // with can move. The override is bounded by the capacity (a group holds at
    // most T real rows), and it is latched before any capture by
    // `expert_dg_startup`, so the per-call read is a cached `Option`.
    let expected_m_override = expert_expected_m_check(expert_expected_m(), t);
    let expected_m = expected_m_override.unwrap_or(t as i32);
    if grp == 0 || in_dim % 128 != 0 || mid_dim % 128 != 0 {
        return Ok(false);
    }
    // The fused kernel implements exactly two gated activations; anything else
    // (a new model activation) must keep the current chain.
    if act_op != 0 && act_op != 3 {
        return Ok(false);
    }
    if arena.gate_rows != mid_dim
        || arena.gate_cols_packed != in_dim / 2
        || arena.down_rows != in_dim
        || arena.down_cols_packed != mid_dim / 2
    {
        return Ok(false);
    }
    if let Err(e) = dg_init_cached() {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| eprintln!("ds: DS_EXPERT_DG dg_init failed, masked chain refuses: {e}"));
        return Ok(false);
    }
    // Stage-2 W2a: one G2 diagnostic per rank. Skipped while the capture guard
    // is armed (host-only, but it does env reads and the planner probe) and
    // retried on the next eager chain call; the eager R=1 lane is never
    // captured, and the batch lane already reports from adopt/prewarm.
    expert_t_report_once(grp, in_dim, mid_dim);
    // Stage-2 round-6: one line per process for the expected_m arm (silent when
    // unset). Placed here, after the shape checks, so it only names a chain the
    // lane actually runs.
    expert_expected_m_report_once(grp, rows, t, expected_m_override);
    // Stage-2 T3 A-double-prime: only the recv quantiser's granularity is
    // selectable. The fused mid quantiser is tile-scale by contract (gran_k_a
    // 128, tile exponent replicated into every row), which is what the down
    // GEMM's A-SF descriptor reads.
    let per_row = fp8_act_per_row_enabled();
    // Stage-2 P1 diagnostic (default off, latched at startup): the same-lease
    // A/B arms price the two per-chain elementwise passes by not launching
    // them. Everything else in the chain (launch order, shapes, GEMMs, the
    // weighted emit) stays exactly as the unablated path.
    let ablate = expert_ablate_mode();
    // Stage-2 W2 (default off, latched at startup): the hoisted real-row
    // elementwise pass. `a_slice.is_some()` implies it is armed (the caller is
    // the hoisting arm), but the per-slot and eager arms read it here too, so
    // their silu-mul-quant is the single-pass real-row kernel as well.
    let fuse = expert_fuse_pass_armed();

    // ---- buffers first (no reallocation between a pointer capture and use)
    let sf_k_a = in_dim / 128;
    let packed_a = sf_k_a.div_ceil(4);
    let slice_a_bytes = grp * t * in_dim;
    let slice_sf_bytes = grp * t * packed_a * 4;
    let slice = a_slice.unwrap_or(0);
    if a_slice.is_some()
        && (scratch
            .a
            .as_ref()
            .is_some_and(|b| b.bytes() < (slice + 1) * slice_a_bytes)
            || scratch
                .a_sf
                .as_ref()
                .is_some_and(|b| b.bytes() < (slice + 1) * slice_sf_bytes))
    {
        // The caller's hoisted buffers are smaller than the slice it asked for:
        // a host-static sizing bug, reported as a structural refusal.
        return Ok(false);
    }
    fp8_buf(&mut scratch.a, grp * t * in_dim)?;
    fp8_buf(&mut scratch.a_sf, grp * t * packed_a * 4)?;
    fp8_buf(&mut scratch.gate_d, grp * t * 2 * mid_dim * 2)?;
    let sf_k_m = mid_dim / 128;
    let packed_m = sf_k_m.div_ceil(4);
    fp8_buf(&mut scratch.mid_q, grp * t * mid_dim)?;
    fp8_buf(&mut scratch.mid_sf, grp * t * packed_m * 4)?;
    // The down buffer keeps the f32 size in both arms: the bf16 emit uses the
    // lower half, and keeping one size means the S1 arm cannot grow a buffer
    // (a capture rejects cudaMalloc).
    fp8_buf(&mut scratch.down_d, grp * t * in_dim * 4)?;
    // Stage-2 round-6 (`IG_DG_SPLIT=1`, default off, DIAGNOSTIC ONLY): the chain
    // prologue (size checks + `dg_init` latch above) is its own slot; it lands
    // in the report's `other`, never in a window it does not belong to. Off: one
    // cached atomic load on the R=1 DG lane only (the marks are no-ops when no
    // chain context was published, so every other caller pays nothing).
    super::moe_dg_split::prep_end();

    // ---- 1. recv -> masked A (gather through the dispatch ids)
    //
    // IG_EXPERT_FUSE_PASS=1 (`a_slice = Some`): the caller's ONE hoisted launch
    // already wrote this chain's slice, so the chain launches nothing here.
    //
    // IG_EXPERT_ABLATE=quant|both (diagnostic only): the quantiser is not
    // launched. A and A-SF are primed once with a fixed (zero) pre-quantised
    // activation -- the first armed call is adopt's prewarm, outside every
    // capture -- and the gate|up GEMM reads those bytes on every later step.
    if a_slice.is_some() {
        // Quantised by the hoisted launch; nothing to do.
    } else if ablate.skips_quant() {
        if !scratch.ablate_quant_primed {
            let a = scratch.a.as_mut().expect("a");
            ig_kernels::zero_async(a, grp * t * in_dim)?;
            let a_sf = scratch.a_sf.as_mut().expect("a_sf");
            ig_kernels::zero_async(a_sf, grp * t * packed_a * 4)?;
            scratch.ablate_quant_primed = true;
            eprintln!(
                "ds: EXPERT_ABLATE_PRIMED pass=quant a_bytes={} a_sf_bytes={} G={grp} T={t} K={in_dim} (fixed pre-quantised activation; the ig_fp8_quant_masked launch is skipped from here on)",
                grp * t * in_dim,
                grp * t * packed_a * 4
            );
        }
    } else if fuse {
        // Stage-2 W2 single-chain form (the per-slot and eager arms): the same
        // real-row kernel the hoisted launch uses, with one chain.
        let a = scratch.a.as_mut().expect("a");
        let a_sf = scratch.a_sf.as_mut().expect("a_sf");
        dg::quant_masked_chains_on(
            recv,
            dg::ACT_DTYPE_F32,
            in_dim as u32,
            bounds,
            (grp + 1) as u32,
            ids,
            1,
            grp as u32,
            t as u32,
            1,
            a,
            slice_a_bytes,
            a_sf,
            slice_sf_bytes,
            per_row,
            stream,
        )?;
    } else {
        let a = scratch.a.as_mut().expect("a");
        let a_sf = scratch.a_sf.as_mut().expect("a_sf");
        dg::quant_masked_on(
            recv,
            dg::ACT_DTYPE_F32,
            in_dim as u32,
            Some(ids),
            bounds,
            grp as u32,
            t as u32,
            a,
            a_sf,
            per_row,
            stream,
        )?;
    }
    // Stage-2 round-6 (`IG_DG_SPLIT=1`): end of the recv gather+quant, the
    // first of the two activation passes that make up `actquant_us`.
    super::moe_dg_split::quant_end();

    // ---- 2. merged gate|up masked GEMM: A[G,T,K] x B[G,2H,K] -> D1 bf16
    let b_stride = arena.gate_up_b_expert_stride(mid_dim, in_dim);
    let g_sf_words = arena.gate_tma_mn * arena.gate_packed_sf_k;
    let b_sf_stride = arena.gate_up_sf_expert_stride(g_sf_words);
    let tma_merged = (2 * mid_dim).div_ceil(4) * 4;
    let packed_b = arena.gate_packed_sf_k;
    {
        // Stage-2 W2: the gate|up A operand is slice `slice` of the shared
        // hoisted buffers (slice 0 when the pass is off, i.e. the historical
        // single tile).
        let a = DeviceBuf::from_dev_ptr(
            scratch
                .a
                .as_ref()
                .expect("a")
                .ptr_at(slice * slice_a_bytes) as *mut std::ffi::c_void,
            slice_a_bytes,
        );
        let a_sf = DeviceBuf::from_dev_ptr(
            scratch
                .a_sf
                .as_ref()
                .expect("a_sf")
                .ptr_at(slice * slice_sf_bytes) as *mut std::ffi::c_void,
            slice_sf_bytes,
        );
        let d1 = scratch.gate_d.as_ref().expect("d1");
        let a_t = fp8_dt(
            a.ptr(),
            [grp as i64, t as i64, in_dim as i64],
            [(t * in_dim) as i64, in_dim as i64, 1],
            3,
            dg::DG_DTYPE_F8_E4M3,
        );
        let a_sf_t = fp8_dt(
            a_sf.ptr(),
            [grp as i64, t as i64, packed_a as i64],
            [(t * packed_a) as i64, 1, t as i64],
            3,
            dg::DG_DTYPE_INT32,
        );
        let b_t = fp8_dt(
            merged.weight.ptr(),
            [grp as i64, (2 * mid_dim) as i64, in_dim as i64],
            [b_stride, (in_dim / 2) as i64, 1],
            3,
            dg::DG_DTYPE_FP4,
        );
        let b_sf_t = fp8_dt(
            merged.sf.ptr(),
            [grp as i64, (2 * mid_dim) as i64, packed_b as i64],
            [b_sf_stride, 1, tma_merged as i64],
            3,
            dg::DG_DTYPE_INT32,
        );
        let d1_t = fp8_dt(
            d1.ptr(),
            [grp as i64, t as i64, (2 * mid_dim) as i64],
            [(t * 2 * mid_dim) as i64, (2 * mid_dim) as i64, 1],
            3,
            dg::DG_DTYPE_BF16,
        );
        let masked_t = fp8_dt(
            masked_m.ptr(),
            [grp as i64, 1, 1],
            [1, 1, 1],
            1,
            dg::DG_DTYPE_INT32,
        );
        dg::gemm_1d1d(
            &a_t,
            &a_sf_t,
            &b_t,
            &b_sf_t,
            &d1_t,
            Some(&masked_t),
            grp as i32,
            t as i32,
            (2 * mid_dim) as i32,
            in_dim as i32,
            expected_m,
            128,
            32,
            stream,
        )?;
    }
    // Stage-2 round-6 (`IG_DG_SPLIT=1`): end of the masked gate|up GEMM.
    super::moe_dg_split::gateup_end();

    // ---- 3. fused silu-mul-fp8-quant (tile-scale packed UE8M0)
    //
    // IG_EXPERT_ABLATE=silu|both (diagnostic only): the fused kernel is not
    // launched. Its launch site stays occupied by one D2D copy, so the raw
    // gate|up bytes go through to the down GEMM's A buffer (a fresh, non-stale
    // activation) and the kernel count moves by exactly one. The raw copy
    // carries no exponents: mid-SF is primed once with E8M0 byte 127 (scale
    // 1.0) so the down GEMM reads a finite, plausible-range A instead of
    // propagating a degenerate exponent through the rest of the step.
    if ablate.skips_silu() {
        if !scratch.ablate_silu_primed {
            let mid_q = scratch.mid_q.as_mut().expect("mid_q");
            ig_kernels::zero_async(mid_q, grp * t * mid_dim)?;
            let mid_sf = scratch.mid_sf.as_mut().expect("mid_sf");
            ig_kernels::fill_bytes(mid_sf, 127, grp * t * packed_m * 4)?;
            scratch.ablate_silu_primed = true;
            eprintln!(
                "ds: EXPERT_ABLATE_PRIMED pass=silu mid_q_bytes={} mid_sf_bytes={} G={grp} T={t} H={mid_dim} (one D2D copy of the raw gate|up bytes replaces the dg_expert_fused_silu_mul_quant launch; mid-SF primed to scale 1.0)",
                grp * t * mid_dim,
                grp * t * packed_m * 4
            );
        }
        let d1 = scratch.gate_d.as_ref().expect("d1");
        let mid_q = scratch.mid_q.as_mut().expect("mid_q");
        ig_kernels::copy_d2d_async(mid_q, 0, d1, 0, grp * t * mid_dim)?;
    } else if fuse {
        // Stage-2 W2: single-pass real-row form. Same operands, same formula,
        // same rounding and the same packed word layout, so every byte the down
        // GEMM reads is unchanged; the activation is evaluated once instead of
        // twice and no padded row is touched.
        let d1 = scratch.gate_d.as_ref().expect("d1");
        let mid_q = scratch.mid_q.as_mut().expect("mid_q");
        let mid_sf = scratch.mid_sf.as_mut().expect("mid_sf");
        dg::expert_fused_silu_mul_quant_real(
            d1,
            masked_m,
            mid_q,
            mid_sf,
            grp as i32,
            t as i32,
            mid_dim as i32,
            act_op,
            stream,
        )?;
    } else {
        let d1 = scratch.gate_d.as_ref().expect("d1");
        let mid_q = scratch.mid_q.as_mut().expect("mid_q");
        let mid_sf = scratch.mid_sf.as_mut().expect("mid_sf");
        dg::expert_fused_silu_mul_quant(
            d1,
            masked_m,
            mid_q,
            mid_sf,
            grp as i32,
            t as i32,
            mid_dim as i32,
            act_op,
            stream,
        )?;
    }
    // Stage-2 round-6 (`IG_DG_SPLIT=1`): end of the fused silu-mul-fp8-quant,
    // the second of the two activation passes in `actquant_us`.
    super::moe_dg_split::silu_end();

    // ---- 4. down masked GEMM: A[G,T,H] x B[G,K,H] -> D2 [G,T,K]
    let d_packed = arena.down_packed_sf_k;
    let d_tma = arena.down_tma_mn;
    let d2_dtype = if down_bf16 {
        dg::DG_DTYPE_BF16
    } else {
        dg::DG_DTYPE_F32
    };
    {
        let mid_q = scratch.mid_q.as_ref().expect("mid_q");
        let mid_sf = scratch.mid_sf.as_ref().expect("mid_sf");
        let d2 = scratch.down_d.as_ref().expect("down_d");
        let mq_t = fp8_dt(
            mid_q.ptr(),
            [grp as i64, t as i64, mid_dim as i64],
            [(t * mid_dim) as i64, mid_dim as i64, 1],
            3,
            dg::DG_DTYPE_F8_E4M3,
        );
        let msf_t = fp8_dt(
            mid_sf.ptr(),
            [grp as i64, t as i64, packed_m as i64],
            [(t * packed_m) as i64, 1, t as i64],
            3,
            dg::DG_DTYPE_INT32,
        );
        let d_b_t = fp8_dt(
            arena.down.weight.ptr(),
            [grp as i64, in_dim as i64, mid_dim as i64],
            [(in_dim * (mid_dim / 2)) as i64, (mid_dim / 2) as i64, 1],
            3,
            dg::DG_DTYPE_FP4,
        );
        let d_sf_t = fp8_dt(
            arena.down.sf.ptr(),
            [grp as i64, in_dim as i64, d_packed as i64],
            [(d_tma * d_packed) as i64, 1, d_tma as i64],
            3,
            dg::DG_DTYPE_INT32,
        );
        let d2_t = fp8_dt(
            d2.ptr(),
            [grp as i64, t as i64, in_dim as i64],
            [(t * in_dim) as i64, in_dim as i64, 1],
            3,
            d2_dtype,
        );
        let masked_t = fp8_dt(
            masked_m.ptr(),
            [grp as i64, 1, 1],
            [1, 1, 1],
            1,
            dg::DG_DTYPE_INT32,
        );
        dg::gemm_1d1d(
            &mq_t,
            &msf_t,
            &d_b_t,
            &d_sf_t,
            &d2_t,
            Some(&masked_t),
            grp as i32,
            t as i32,
            in_dim as i32,
            mid_dim as i32,
            expected_m,
            128,
            32,
            stream,
        )?;
    }
    // Stage-2 round-6 (`IG_DG_SPLIT=1`): end of the masked down GEMM. The emit
    // (weighted scatter / slot-ordered accumulate) is the caller's `finalize`
    // window, so it is not marked here.
    super::moe_dg_split::down_end();
    Ok(true)
}

/// Stage-2 P2w: the per-slot masked expert chain (DS_EXPERT_DG=1), i.e. steps
/// 1-4 of [`dg_masked_chain_abcd`] followed by the weighted scatter back to the
/// recv rows. The caller runs it once per routed slot; `masked_m` is that slot's
/// per-expert counts, so `masked_m[g] <= recv_rows` always holds.
///
/// `masked_abounds` is the masked layout's group base (`abounds[g] = g*T`), the
/// table `scatter_rows_contig` needs to turn a masked row back into a recv row.
/// Returns Ok(false) when the layout/shape is outside the contract.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ep8_card_mmq_ffn_fp8_dg_masked(
    arena: &super::DeviceNativeExpertArena,
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    bounds: &DeviceBuf,
    ids: &DeviceBuf,
    masked_abounds: &DeviceBuf,
    masked_m: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    out: &mut DeviceBuf,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
    a_slice: Option<usize>,
    stream: *mut std::ffi::c_void,
) -> Result<bool> {
    use ig_kernels::deepgemm_abi as dg;
    let grp = n_local;
    if masked_abounds.bytes() < grp * 4 {
        return Ok(false);
    }
    if !dg_masked_chain_abcd(
        arena, n_local, recv, recv_rows, bounds, ids, masked_m, scratch, in_dim, mid_dim, act_op,
        false, a_slice, stream,
    )? {
        return Ok(false);
    }
    // ---- 5. weighted scatter: masked row (g, i) lives at g*T + i
    dg::scatter_rows_contig(
        out,
        scratch.down_d.as_ref().expect("down_d"),
        ids,
        bounds,
        masked_abounds,
        Some(weights),
        grp as u32,
        recv_rows,
        in_dim as u32,
        stream,
    )?;
    Ok(true)
}

/// Stage-2 S1 (`IG_EXPERT_CHAIN_MERGE=1`): the merged masked expert chain of one
/// layer, i.e. the same steps 1-4 over the merged k-slot table, then the
/// slot-ordered weighted accumulate into the layer accumulator.
///
/// One launch of each stage replaces k serial per-slot launches. The down GEMM
/// emits bf16 (S1.4) because the accumulate is its only consumer; the
/// accumulate reads those rows back exactly and keeps the per-slot chain's f32
/// add order (see `ig_fp8_accum_rows_slots`), so the ORDER is bitwise. The
/// merged arm as a whole is still a drift arm, for two named reasons:
///   - bf16 down (S1.4): every masked row is rounded to bf16 before the
///     weighted multiply (relative change <= 2^-8), which the f32-down per-slot
///     arm does not have. This one is unconditional.
///   - the two tile-scale activation exponents (recv quantiser + fused
///     mid quantiser): both reduce amax over an expert group's valid rows, so a
///     group that carries rows from more than one slot gets the union's amax
///     (same or one binade coarser, never finer). This one is routing
///     dependent: with no shared group the exponents are unchanged.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ep8_card_mmq_ffn_fp8_dg_merged(
    arena: &super::DeviceNativeExpertArena,
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    bounds: &DeviceBuf,
    ids: &DeviceBuf,
    masked_m: &DeviceBuf,
    src_row: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    out: &mut DeviceBuf,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
    k: u32,
    a_slice: Option<usize>,
    stream: *mut std::ffi::c_void,
) -> Result<bool> {
    use ig_kernels::deepgemm_abi as dg;
    if !ep8_card_mmq_ffn_fp8_dg_merged_body(
        arena, n_local, recv, recv_rows, bounds, ids, masked_m, scratch, in_dim, mid_dim, act_op,
        a_slice, stream,
    )? {
        return Ok(false);
    }
    // ---- 5'. slot-ordered weighted accumulate (variant A): every destination
    // row takes the slots' weighted down rows in slot order 0..k-1, which is
    // the per-slot scatter + add_assign sequence in one launch.
    dg::accum_rows_slots(
        out,
        scratch.down_d.as_ref().expect("down_d"),
        true,
        src_row,
        weights,
        recv_rows,
        k,
        in_dim,
        stream,
    )?;
    Ok(true)
}

/// Stage-2 round-6 (`IG_EXPERT_CHAIN_STREAMS=n>=2`, default off): the BODY of
/// the merged masked expert chain, i.e. steps 1-4 only, with `stream` naming the
/// stream the launches are recorded on.
///
/// The weighted accumulate (step 5') is deliberately NOT part of this body: the
/// overlapped arm runs one body per side stream and replays every chain's step
/// 5' in ascending chain order after the join, which is exactly the serial
/// arm's f32 add sequence (see [`ep8_card_mmq_ffn_fp8_dg_merged`], whose two
/// calls this function and its caller now are -- so the serial path is a body
/// followed by an accumulate, launch for launch and byte for byte).
///
/// `a_slice = Some(ci)` reads chain `ci` of the caller's hoisted activation
/// (the `IG_EXPERT_FUSE_PASS=1` arm). `None` means this chain quantises its own
/// `[G, T, K]` A tile into its own scratch, which is what the overlapped arm
/// asks for: each chain owns its scratch, so two concurrent chains never write
/// the same activation bytes.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ep8_card_mmq_ffn_fp8_dg_merged_body(
    arena: &super::DeviceNativeExpertArena,
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    bounds: &DeviceBuf,
    ids: &DeviceBuf,
    masked_m: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
    a_slice: Option<usize>,
    stream: *mut std::ffi::c_void,
) -> Result<bool> {
    dg_masked_chain_abcd(
        arena, n_local, recv, recv_rows, bounds, ids, masked_m, scratch, in_dim, mid_dim, act_op,
        true, a_slice, stream,
    )
}

/// S1 M8: contiguous m-grouped FP8/FP4 FFN (the vLLM/SGLang MoE main path).
///
/// Rows are laid out group by group with each group starting on an
/// `mk_alignment` boundary, so a BLOCK_M never straddles two experts.
/// `m_indices[r]` holds the row's group and padding rows hold -1. The fused
/// gather+quant kernel emits A[m_total,K] + packed UE8M0 SF + m_indices in one
/// pass; gate/up/down use the contiguous launcher and the weighted result
/// scatters back through the W-C ids_dst CSR. Ok(false) on unsupported shapes.
#[cfg(ig_fp8_gemm)]
#[allow(clippy::too_many_arguments)]
fn ep8_card_mmq_ffn_fp8_contiguous(
    gate: &super::DeviceNativeWeight,
    up: &super::DeviceNativeWeight,
    down: &super::DeviceNativeWeight,
    expert_of_row: &[i32],
    n_local: usize,
    recv: &DeviceBuf,
    recv_rows: u32,
    weights: &DeviceBuf,
    scratch: &mut Fp8FfnScratch,
    out: &mut DeviceBuf,
    in_dim: u32,
    mid_dim: u32,
    act_op: u32,
    plan: Option<&Fp8ContigPlan>,
    // EP overlap lane (IG_EP_SLOT_STREAMS): the side stream this chain runs
    // on, or None for the historical per-thread default stream.
    stream: Option<*mut std::ffi::c_void>,
) -> Result<bool> {
    use ig_kernels::deepgemm_abi as dg;
    let _p0c_total = super::p0c::scope(super::p0c::B_FP8_TOTAL);
    // Only the prebuilt (device-CSR) plan carries ids_pad, and only that
    // branch can be ordered on a caller-supplied stream: the legacy masked
    // mid quantiser has no stream argument. Anything else keeps the default
    // stream path, which is what the eager lane asks for (stream = None).
    if stream.is_some() && plan.and_then(|p| p.ids_pad.as_ref()).is_none() {
        return Ok(false);
    }
    let side = stream.unwrap_or(std::ptr::null_mut());
    if n_local == 0 || recv_rows == 0 {
        return Ok(false);
    }
    let in_dim = in_dim as usize;
    let mid_dim = mid_dim as usize;
    if in_dim == 0 || mid_dim == 0 || in_dim % 128 != 0 || mid_dim % 128 != 0 {
        return Ok(false);
    }
    // Stage-2 T3 A-double-prime: latched at lane build (see the masked lane).
    let per_row = fp8_act_per_row_enabled();
    // Cached process-wide init (see dg_init_cached): never call dg_init from
    // inside a capture, and never re-install the JIT runtime.
    if let Err(e) = dg_init_cached() {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| eprintln!("ds: IG_FP8_GEMM dg_init failed, FP8 FFN falls back: {e}"));
        return Ok(false);
    }

    let grp = n_local;
    // Alignment-A: a prebuilt plan skips both the host CSR build and the
    // pageable idx upload, because the caller already staged this slot's
    // table into device memory with the layer's other slots.
    let prebuilt = plan;
    // P0-c probe (default off): reuse step 1's contiguous CSR table and the
    // aligned batch maxima. The device upload below still runs, so every launch
    // in this step reads one consistent table.
    let (idx_host, n_valid, m_total, max_tiles, max_count) = if let Some(p) = prebuilt {
        (Vec::new(), p.n_valid, p.m_total, p.max_tiles, p.max_count)
    } else {
        let (lyr, sl) = super::p0c::cur();
        let cached = if super::p0c::probe_level() >= 1 {
            super::p0c::probe_csr_get(lyr, sl, recv_rows, n_local)
        } else {
            None
        };
        match cached {
            Some(c) => (
                c.idx_host.clone(),
                c.n_valid,
                c.m_total,
                c.max_tiles,
                c.max_count,
            ),
            None => {
                let _csr = super::p0c::scope(super::p0c::B_CSR_CPU);
                let (bounds, ids_dst, _ids_inv, _ncols_max) =
                    moe_mmq_group_masked(expert_of_row, n_local);
                if ids_dst.is_empty() {
                    return Ok(false);
                }
                let n_valid = ids_dst.len();
                let align = dg_masked_align();

                // Aligned per-group row bases; the kernels need the batch
                // maxima because the group table lives on device and cannot
                // be read back on the host.
                let mut abounds: Vec<i32> = Vec::with_capacity(grp + 1);
                abounds.push(0);
                let mut acc = 0usize;
                let mut max_tiles = 0usize;
                let mut max_count = 0usize;
                for g in 0..grp {
                    let cnt = (bounds[g + 1] - bounds[g]).max(0) as usize;
                    max_count = max_count.max(cnt);
                    let aligned = cnt.div_ceil(align) * align;
                    max_tiles = max_tiles.max(aligned / align);
                    acc += aligned;
                    abounds.push(acc as i32);
                }
                let m_total = acc;
                if m_total == 0 || max_tiles == 0 {
                    return Ok(false);
                }

                // One i32 table: bounds ++ ids_dst ++ abounds ++ dense [0, m_total].
                let mut idx_host: Vec<i32> =
                    Vec::with_capacity(grp + 1 + n_valid + grp + 1 + 2);
                idx_host.extend_from_slice(&bounds);
                idx_host.extend_from_slice(&ids_dst);
                idx_host.extend_from_slice(&abounds);
                idx_host.push(0);
                idx_host.push(m_total as i32);
                if super::p0c::probe_level() >= 1 {
                    super::p0c::probe_csr_put(
                        lyr,
                        sl,
                        recv_rows,
                        n_local,
                        n_valid,
                        m_total,
                        max_tiles,
                        max_count,
                        idx_host.clone(),
                    );
                }
                (idx_host, n_valid, m_total, max_tiles, max_count)
            }
        }
    };
    if prebuilt.is_none() {
        let _g = super::p0c::scope(super::p0c::B_IDX_H2D);
        fp8_buf(&mut scratch.idx, idx_host.len() * 4)?
            .write(0, ig_kernels::as_bytes(&idx_host))?;
        super::p0c::copy_bytes(
            super::p0c::B_IDX_H2D,
            (idx_host.len() * 4) as u64,
            super::p0c::KIND_H2D,
        );
    }
    let idx_ref = match prebuilt {
        Some(p) => &p.idx,
        None => scratch.idx.as_ref().expect("idx ensured"),
    };
    let bounds_view = DeviceBuf::from_dev_ptr(idx_ref.ptr_at(0) as *mut std::ffi::c_void, (grp + 1) * 4);
    let ids_view = DeviceBuf::from_dev_ptr(
        idx_ref.ptr_at((grp + 1) * 4) as *mut std::ffi::c_void,
        n_valid * 4,
    );
    let abounds_view = DeviceBuf::from_dev_ptr(
        idx_ref.ptr_at((grp + 1 + n_valid) * 4) as *mut std::ffi::c_void,
        (grp + 1) * 4,
    );
    let dense_bounds_view = DeviceBuf::from_dev_ptr(
        idx_ref.ptr_at((grp + 1 + n_valid + grp + 1) * 4) as *mut std::ffi::c_void,
        2 * 4,
    );

    let _g_quant_contig = super::p0c::scope(super::p0c::B_QUANT_CONTIG);
    // Stage 1: fused gather + quantise recv -> A[m_total,K] + SF + m_indices.
    let sf_k_a = in_dim.div_ceil(128);
    let packed_a = sf_k_a.div_ceil(4);
    fp8_buf(&mut scratch.a, m_total * in_dim)?;
    fp8_buf(&mut scratch.a_sf, m_total * packed_a * 4)?;
    fp8_buf(&mut scratch.m_idx, m_total * 4)?;
    {
        let a = scratch.a.as_mut().expect("a");
        let a_sf = scratch.a_sf.as_mut().expect("a_sf");
        let m_idx = scratch.m_idx.as_mut().expect("m_idx");
        dg::quant_contiguous(
            recv,
            dg::ACT_DTYPE_F32,
            in_dim as u32,
            &ids_view,
            &bounds_view,
            &abounds_view,
            grp as u32,
            m_total as u32,
            max_tiles as u32,
            a,
            a_sf,
            m_idx,
            per_row,
            side,
        )?;
    }
    _g_quant_contig.stop();
    if std::env::var_os("IG_FP8_DEBUG_NAN").is_some() {
        eprintln!(
            "[fp8-nan] contiguous grp={grp} m_total={m_total} max_count={max_count} n_valid={n_valid} in_dim={in_dim} mid_dim={mid_dim}"
        );
        fp8_dbg_i32(idx_ref, grp + 1 + n_valid + grp + 3, "idx(bounds|ids|abounds|dense)");
        fp8_dbg_i32(scratch.m_idx.as_ref().expect("m_idx"), m_total, "m_indices");
    }

    let m_idx_t = fp8_dt(
        scratch.m_idx.as_ref().expect("m_idx").ptr(),
        [m_total as i64, 1, 1],
        [1, 1, 1],
        1,
        dg::DG_DTYPE_INT32,
    );
    let a_t = fp8_dt(
        scratch.a.as_ref().expect("a").ptr(),
        [m_total as i64, in_dim as i64, 1],
        [in_dim as i64, 1, 1],
        2,
        dg::DG_DTYPE_F8_E4M3,
    );
    let a_sf_t = fp8_dt(
        scratch.a_sf.as_ref().expect("a_sf").ptr(),
        [m_total as i64, packed_a as i64, 1],
        [1, m_total as i64, 1],
        2,
        dg::DG_DTYPE_INT32,
    );

    // Gate/up contiguous GEMMs: A[m_total,in] E4M3 x W[grp,mid,in] MXFP4.
    let g_sf_k = in_dim / 32;
    let g_packed = g_sf_k.div_ceil(4);
    let g_tma = mid_dim.div_ceil(4) * 4;
    fp8_buf(&mut scratch.gate_d, m_total * mid_dim * 4)?;
    fp8_buf(&mut scratch.up_d, m_total * mid_dim * 4)?;
    let g_b_t = fp8_dt(
        gate.weight.ptr(),
        [grp as i64, mid_dim as i64, in_dim as i64],
        [(mid_dim * (in_dim / 2)) as i64, (in_dim / 2) as i64, 1],
        3,
        dg::DG_DTYPE_FP4,
    );
    let u_b_t = fp8_dt(
        up.weight.ptr(),
        [grp as i64, mid_dim as i64, in_dim as i64],
        [(mid_dim * (in_dim / 2)) as i64, (in_dim / 2) as i64, 1],
        3,
        dg::DG_DTYPE_FP4,
    );
    let g_sf_t = fp8_dt(
        gate.sf.ptr(),
        [grp as i64, mid_dim as i64, g_packed as i64],
        [(g_tma * g_packed) as i64, 1, g_tma as i64],
        3,
        dg::DG_DTYPE_INT32,
    );
    let u_sf_t = fp8_dt(
        up.sf.ptr(),
        [grp as i64, mid_dim as i64, g_packed as i64],
        [(g_tma * g_packed) as i64, 1, g_tma as i64],
        3,
        dg::DG_DTYPE_INT32,
    );
    let g_d_t = fp8_dt(
        scratch.gate_d.as_ref().expect("gate_d").ptr(),
        [m_total as i64, mid_dim as i64, 1],
        [mid_dim as i64, 1, 1],
        2,
        dg::DG_DTYPE_F32,
    );
    let u_d_t = fp8_dt(
        scratch.up_d.as_ref().expect("up_d").ptr(),
        [m_total as i64, mid_dim as i64, 1],
        [mid_dim as i64, 1, 1],
        2,
        dg::DG_DTYPE_F32,
    );
    let _g_gemm_gate = super::p0c::scope(super::p0c::B_GEMM_GATE);
    dg::gemm_contiguous_1d1d(
        &a_t,
        &a_sf_t,
        &g_b_t,
        &g_sf_t,
        &g_d_t,
        &m_idx_t,
        grp as i32,
        m_total as i32,
        mid_dim as i32,
        in_dim as i32,
        128,
        32,
        side,
    )?;
    _g_gemm_gate.stop();
    let _g_gemm_up = super::p0c::scope(super::p0c::B_GEMM_UP);
    dg::gemm_contiguous_1d1d(
        &a_t,
        &a_sf_t,
        &u_b_t,
        &u_sf_t,
        &u_d_t,
        &m_idx_t,
        grp as i32,
        m_total as i32,
        mid_dim as i32,
        in_dim as i32,
        128,
        32,
        side,
    )?;
    _g_gemm_up.stop();
    fp8_dbg_f32(scratch.gate_d.as_ref().expect("gate_d"), m_total * mid_dim, "gate_d");

    // Alignment-B: a plan that carries the padded-source gather was built
    // from device tables, so the mid stage stays grouped: only the valid rows
    // are transformed and only they feed the mid quantisation.
    let grouped_mid = prebuilt.and_then(|p| p.ids_pad.as_ref());
    let _g_swiglu = super::p0c::scope(super::p0c::B_SWIGLU);
    // SwiGLU over the contiguous layout (router weight is applied at scatter).
    fp8_buf(&mut scratch.mid_g, m_total * mid_dim * 4)?;
    if grouped_mid.is_some() {
        ig_kernels::swiglu_masked_on(
            scratch.mid_g.as_mut().expect("mid_g"),
            scratch.gate_d.as_ref().expect("gate_d"),
            scratch.up_d.as_ref().expect("up_d"),
            &bounds_view,
            &abounds_view,
            mid_dim as u32,
            grp as u32,
            max_count as u32,
            0.0,
            1.0,
            act_op,
            side,
        )?;
    } else {
        ig_kernels::swiglu(
            scratch.mid_g.as_mut().expect("mid_g"),
            scratch.gate_d.as_ref().expect("gate_d"),
            scratch.up_d.as_ref().expect("up_d"),
            (m_total * mid_dim) as u32,
            0.0,
            1.0,
            act_op,
        )?;
    }
    _g_swiglu.stop();

    let _g_quant_mid = super::p0c::scope(super::p0c::B_QUANT_MID);
    // Stage 3: quantise the contiguous mid -> down A(E4M3) + SF. The mid is
    // already in the contiguous row order, so this is the single-group,
    // no-gather form of the same packed layout.
    let m_sf_k = mid_dim.div_ceil(128);
    let m_packed = m_sf_k.div_ceil(4);
    fp8_buf(&mut scratch.mid_q, m_total * mid_dim)?;
    fp8_buf(&mut scratch.mid_sf, m_total * m_packed * 4)?;
    {
        let mid_g = scratch.mid_g.as_ref().expect("mid_g");
        let mid_q = scratch.mid_q.as_mut().expect("mid_q");
        let mid_sf = scratch.mid_sf.as_mut().expect("mid_sf");
        if let Some(ids_pad) = grouped_mid {
            // The mid rows are already contiguous; ids_pad reads row
            // abounds[g]+i, so the quantiser touches only valid rows and
            // keeps the down GEMM's A layout identical.
            let ids_pad_view =
                DeviceBuf::from_dev_ptr(ids_pad.ptr() as *mut std::ffi::c_void, ids_pad.bytes());
            let m_idx = scratch.m_idx.as_mut().expect("m_idx ensured");
            dg::quant_contiguous(
                mid_g,
                dg::ACT_DTYPE_F32,
                mid_dim as u32,
                &ids_pad_view,
                &bounds_view,
                &abounds_view,
                grp as u32,
                m_total as u32,
                max_tiles as u32,
                mid_q,
                mid_sf,
                m_idx,
                per_row,
                side,
            )?;
        } else {
            dg::quant_masked_on(
                mid_g,
                dg::ACT_DTYPE_F32,
                mid_dim as u32,
                None,
                &dense_bounds_view,
                1,
                m_total as u32,
                mid_q,
                mid_sf,
                per_row,
                side,
            )?;
        }
    }
    _g_quant_mid.stop();

    let _g_gemm_down = super::p0c::scope(super::p0c::B_GEMM_DOWN);
    // Down contiguous GEMM: A[m_total,mid] E4M3 x W[grp,in,mid] MXFP4.
    let d_sf_k = mid_dim / 32;
    let d_packed = d_sf_k.div_ceil(4);
    let d_tma = in_dim.div_ceil(4) * 4;
    fp8_buf(&mut scratch.down_d, m_total * in_dim * 4)?;
    let mq_t = fp8_dt(
        scratch.mid_q.as_ref().expect("mid_q").ptr(),
        [m_total as i64, mid_dim as i64, 1],
        [mid_dim as i64, 1, 1],
        2,
        dg::DG_DTYPE_F8_E4M3,
    );
    let msf_t = fp8_dt(
        scratch.mid_sf.as_ref().expect("mid_sf").ptr(),
        [m_total as i64, m_packed as i64, 1],
        [1, m_total as i64, 1],
        2,
        dg::DG_DTYPE_INT32,
    );
    let d_b_t = fp8_dt(
        down.weight.ptr(),
        [grp as i64, in_dim as i64, mid_dim as i64],
        [(in_dim * (mid_dim / 2)) as i64, (mid_dim / 2) as i64, 1],
        3,
        dg::DG_DTYPE_FP4,
    );
    let d_sf_t = fp8_dt(
        down.sf.ptr(),
        [grp as i64, in_dim as i64, d_packed as i64],
        [(d_tma * d_packed) as i64, 1, d_tma as i64],
        3,
        dg::DG_DTYPE_INT32,
    );
    let down_d_t = fp8_dt(
        scratch.down_d.as_ref().expect("down_d").ptr(),
        [m_total as i64, in_dim as i64, 1],
        [in_dim as i64, 1, 1],
        2,
        dg::DG_DTYPE_F32,
    );
    dg::gemm_contiguous_1d1d(
        &mq_t,
        &msf_t,
        &d_b_t,
        &d_sf_t,
        &down_d_t,
        &m_idx_t,
        grp as i32,
        m_total as i32,
        in_dim as i32,
        mid_dim as i32,
        128,
        32,
        side,
    )?;
    _g_gemm_down.stop();
    fp8_dbg_f32(scratch.down_d.as_ref().expect("down_d"), m_total * in_dim, "down_d");

    let _g_scatter = super::p0c::scope(super::p0c::B_SCATTER);
    // Scatter the weighted rows back to the original recv order.
    dg::scatter_rows_contig(
        out,
        scratch.down_d.as_ref().expect("down_d"),
        &ids_view,
        &bounds_view,
        &abounds_view,
        Some(weights),
        grp as u32,
        max_count as u32,
        in_dim as u32,
        side,
    )?;
    _g_scatter.stop();
    fp8_dbg_f32(out, recv_rows as usize * in_dim, "out(oh_c)");
    Ok(true)
}

/* ---- host math tests (no GPU needed) ------------------------------------ */



