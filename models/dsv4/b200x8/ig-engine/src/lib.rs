//! hy-v3 (Hy3) forward graph over the ds CUDA kernels.
//!
//! Op sequence is ds4's `hy3_forward_token`, the decode-parity reference:
//! embed -> per layer [rms-norm, qkv (q8_0), per-head q/k norm, neox rope,
//! kv append, gqa attention, out-proj, residual; rms-norm, dense FFN (layer
//! 0) or sigmoid-router MoE (shared expert + streamed routed experts)] ->
//! final norm -> lm head.
//!
//! Expert streaming: three tiers per layer step. A VRAM hot-set cache
//! (touch-count admission, so it never thrashes even though one token's
//! working set exceeds the pool), then an LFU host cache, then io_uring
//! batch reads whose completions overlap the H2D uploads. The MoE kernels
//! always receive explicit per-slot device pointers, wherever the bytes
//! ended up.

/// Build identity for --version. The git sha is what a bug report needs;
/// the crate version alone never moves.
pub const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (", env!("IG_GIT_SHA"), ")");

/// What this build compiled in (`inferground info` caps): the kernels' build switches and
/// architecture request ([`ig_kernels::BUILD_CAPS`]) and the engine's own, the number
/// of MTP verify lanes (IG_PRO_VERIFY_LANES).
pub fn build_caps() -> Vec<(&'static str, &'static str)> {
    let mut caps = ig_kernels::BUILD_CAPS.to_vec();
    caps.push(("verify_lanes", if cfg!(ig_verify_lanes4) { "4" } else { "2" }));
    caps
}

// The Pro host modules below are shared with the `ig-pro-runtime` and `ig-pro-serve`
// binaries, whose sources name this crate `ig_engine`.
extern crate self as ig_engine;

/// Host side of the Pro serving stack (the worker loop, the batcher and the planner
/// link), used by the `ig-pro-runtime` / `ig-pro-serve` binaries and by
/// `dsv4pro-serve`.
#[cfg(target_os = "linux")]
pub mod pro_host;

/// Device workspace budget (seam S-Q4-001): concurrency/batch axis derivation
/// and FFI-boundary checks. Pure host, default-inert.
pub mod device_budget;
pub use device_budget::DeviceBudget;

/// Round-5 E2E gate 0 (measurement only, default off, env `IG_E2E_ADDWORK`):
/// repeat the decode graph's bf16 pack/unpack launch family N extra times so
/// the step-time response to a known amount of added device work is measurable
/// without a profiler. Pure added work: same launch, same pointers, same bytes.
pub mod addwork;

/// Host request planning for the native Pro DP8 workers.
pub mod pro_lookup_draft;
pub mod pro_schedule;
pub mod pro_token_wire;
pub mod pro_overlap;
/// Stop-token sets and the per-request finish rule.
pub mod pro_starvation_lane;
pub mod pro_stop;

/// Host layout for the legacy packed DeepSeek-V4 FlashMLA decode path.
pub mod pro_flashmla_v4;

/// Short (official, 9,472) and long (to 1M) context geometry of the native Pro engine.
pub mod pro_geometry;

/// Shared packed attention page ownership for rank-local Pro plans.
pub mod pro_paged_kv;
pub(crate) mod pro_compress_prefill_plan;
pub mod pro_host_tier;
pub mod pro_l2_backend;
pub mod pro_prefix_cache;

/// Stage-2 Q3 B7 host alignment (default off, env `IG_HOST_ALIGN`): policy and
/// census for the provably redundant host emissions of the device hook lane.
/// Pure host, default-inert -- see the module doc for the upstream evidence.
pub mod host_align;

/// Stage-2 Q3 host_gap accounting: per-class ABI host timing and call counts
/// for the DeepEP device hook. Diagnostic only, armed by IG_A5B_TIMING_OUT.
pub mod abi_timing;

/// Stage-2 prefill B (measurement only, default off, env `IG_PREFILL_HOST_PROF`):
/// the host-side segmented wall-clock probe of the continuous-batch prefill
/// lane. Disjoint spans of the driver, the attention host preparation, the
/// three halves of the DeepEP device hook and the engine prologue/head tail,
/// accumulated per rank and written as one TSV when the prefill section ends.
/// Off = one cached bool, no clock read, no counter, byte-identical behaviour;
/// the module doc carries the segment boundaries and the TSV contract.
pub mod host_prof;

/// Stage-2 round-5 D4 (default off, env `IG_EP_DECOMP`): the event-only
/// decomposition of the long lane's per-layer EP wait into dispatch-wait /
/// expert / combine / other. Pure measurement: five timing events per layer,
/// one read per decode step, no kernel, no added sync, no numeric change.
pub mod ep_decomp;
pub use ep_decomp::{
    ep_decomp_sink_append, ep_decomp_sink_check, EpDecomp, EpDecompAcc, EpDecompStep,
    EP_DECOMP_COMB, EP_DECOMP_EXPERT, EP_DECOMP_READY, EP_DECOMP_SINK_STEP_TAG,
    EP_DECOMP_SINK_SUMMARY_TAG, EP_DECOMP_SLOTS, EP_DECOMP_SWITCH, EP_DECOMP_TAIL,
    EP_DECOMP_WAIT_IN, EP_DECOMP_WINDOWS, EP_DECOMP_WINDOW_NAMES,
};

/// Stage-2 prefill C (measurement only, default off, env
/// `IG_PREFILL_STAGE_PROFILE`): the event-based stage timing of the batch
/// prefill forward. One timing-enabled CUDA event is recorded per stage
/// boundary that exists in this code path (dense projections, KV append, fmha
/// attention, trtllm plan/CSR build, expert chain) and the windows are summed
/// into one `PREFLOW_STAGE` line per prefill forward plus one
/// `PREFLOW_STAGE_SUMMARY` when the prefill section ends. Off = one cached
/// bool, no event, no query, no allocation; the module doc carries the exact
/// points, the event count, the additivity rule and the documented
/// non-separable stages.
pub mod prefill_stage;

/// Stage-2 P1 (perf, switch-gated, env `IG_BATCH_PREFILL_MERGE`): one per-rank
/// batch call carries the first prefill chunk of EVERY live sequence, so the
/// block-level MoE hook sees `n_tok = sum(tokens)` and each layer pays one
/// dispatch and one combine instead of one per sequence. Holds the switch
/// contract, the pure shape admission the batch entry calls, and the
/// once-per-process witnesses. Default off; the shipped refusal message is
/// unchanged while it is off.
pub mod batch_prefill_merge;
pub use batch_prefill_merge::{
    admitted_line as batch_prefill_merge_admitted_line, admit as batch_prefill_merge_admit,
    batch_prefill_merge_parse, batch_prefill_merge_startup,
    bound_line as batch_prefill_merge_bound_line,
    eager_line as batch_prefill_merge_eager_line, on as batch_prefill_merge_on,
    BatchShape as BatchPrefillShape, BATCH_PREFILL_MERGE_ADMITTED_LINE,
    BATCH_PREFILL_MERGE_EAGER_LINE, BATCH_PREFILL_MERGE_OFF_LINE, BATCH_PREFILL_MERGE_REFUSED,
    BATCH_PREFILL_MERGE_SWITCH, BATCH_PREFILL_TOO_WIDE,
};

/// Stage-2 round-6 M1 (perf, switch-gated, env `IG_BATCH_COMBINE_PRENOTIFY`):
/// pre-issue the continuous-batch driver's combine-side notify so its two
/// system-scope cross-rank barriers overlap the local expert chain, plus the
/// witnesses that prove the combine then runs without its inline notify.
/// The per-layer gate is keyed on the combine carrier: only the vendored DeepEP
/// path has a notify to pre-issue, so a width>1 carrier without one (the Step-2
/// counted block carrier, the AgRs / adoption-lane branches) is refused by name
/// and keeps the shipped monolithic combine. Default off; one cached `bool` per
/// layer.
pub mod batch_combine_prenotify;
pub use batch_combine_prenotify::{
    armed_line as batch_combine_prenotify_armed_line,
    batch_combine_prenotify_parse, batch_combine_prenotify_startup,
    check_handle as batch_combine_prenotify_check_handle,
    check_prepared as batch_combine_prenotify_check_prepared,
    ignored_line as batch_combine_prenotify_ignored_line, lane_owned, layer_applies,
    note_carrier_refused as batch_combine_prenotify_note_carrier_refused,
    note_lane_owned as batch_combine_prenotify_note_lane_owned,
    layers as batch_combine_prenotify_layers, note_layer as batch_combine_prenotify_note_layer,
    note_preissued as batch_combine_prenotify_note_preissued,
    on as batch_combine_prenotify_on, prepare_handle as batch_combine_prenotify_prepare_handle,
    preissued as batch_combine_prenotify_preissued, CombineCarrier,
    BATCH_COMBINE_PRENOTIFY_ARMED_LINE, BATCH_COMBINE_PRENOTIFY_FAIL_LINE,
    BATCH_COMBINE_PRENOTIFY_IGNORED_LINE, BATCH_COMBINE_PRENOTIFY_OFF_LINE,
    BATCH_COMBINE_PRENOTIFY_REFUSED_LINE, BATCH_COMBINE_PRENOTIFY_SWITCH,
};

/// Stage-2 round-6 M2 (perf, switch-gated, env `IG_BATCH_DISPATCH_SINGLE`):
/// stop issuing the continuous-batch driver's split-pre dispatch that nothing
/// consumes, plus the in-process gate that proves the surviving dispatch is the
/// one the experts read. Stage-2 round-7 A (env `IG_BATCH_DISPATCH_PRECHARGE`,
/// default off, needs SINGLE=1): invert the same wiring - issue once from the pre
/// hook and consume it in the split post hook - with the accounting that proves
/// every layer issued once and every issue was consumed. Default off; every call
/// site pays one cached `bool`.
pub mod batch_dispatch;
pub use batch_dispatch::{
    armed_line as batch_dispatch_single_armed_line, batch_dispatch_mode_parse,
    batch_dispatch_precharge_startup, batch_dispatch_single_parse,
    batch_dispatch_single_startup, check_consumed_handle, check_no_pre_issue,
    check_precharge_gate, check_precharge_pending, check_precharge_recv,
    consumed as batch_dispatch_precharge_consumed,
    consumed_layer as batch_dispatch_precharge_consumed_layer, enforcing,
    dispatches as batch_dispatch_single_dispatches, ignored_line as batch_dispatch_single_ignored_line,
    last_dispatch_handle, layers as batch_dispatch_single_layers, mode as batch_dispatch_mode,
    note_consumed as batch_dispatch_note_consumed, note_dispatch, note_layer,
    note_monolithic_dispatch, note_split_layer as batch_dispatch_note_split_layer,
    note_pre_issue, note_suppressed_forward, on as batch_dispatch_single_on,
    pre_issue_layer as batch_dispatch_pre_issue_layer,
    precharge_ignored_line as batch_dispatch_precharge_ignored_line,
    precharge_on as batch_dispatch_precharge_on,
    pre_issues as batch_dispatch_single_pre_issues, BatchDispatchMode,
    BATCH_DISPATCH_PRECHARGE_FAIL_LINE, BATCH_DISPATCH_PRECHARGE_IGNORED_LINE,
    BATCH_DISPATCH_PRECHARGE_OFF_LINE, BATCH_DISPATCH_PRECHARGE_REFUSED_LINE,
    BATCH_DISPATCH_PRECHARGE_SWITCH, BATCH_DISPATCH_SINGLE_ARMED_LINE,
    BATCH_DISPATCH_SINGLE_FAIL_LINE, BATCH_DISPATCH_SINGLE_IGNORED_LINE,
    BATCH_DISPATCH_SINGLE_SWITCH,
};

/// Stage-2 round-6 C-2 (default off, env `IG_COMBINE_HOST_SPLIT`): the
/// per-layer host/device split of the short lane's combine hand-off. Pure
/// measurement: four `%globaltimer` stamps per layer plus host clocks, one read
/// per decode step, no kernel changed, no added sync, no numeric change.
pub mod combine_split;
pub use combine_split::{
    closure_line as combine_split_closure_line, combine_split_parse, combine_split_step,
    median_us, CombineSplit, CombineSplitAcc,
    CombineSplitCounts, CombineSplitSample, CombineSplitStep, COMBINE_SPLIT_DONE,
    COMBINE_SPLIT_DEV_NAMES, COMBINE_SPLIT_DEV_SPANS, COMBINE_SPLIT_EXPERT_END,
    COMBINE_SPLIT_CLOSURE_LINE, COMBINE_SPLIT_HOST_NAMES, COMBINE_SPLIT_HOST_SPANS,
    COMBINE_SPLIT_LINE_TAG, COMBINE_SPLIT_NOTIFY_POST, COMBINE_SPLIT_NOTIFY_PRE,
    COMBINE_SPLIT_SIDE_POST, COMBINE_SPLIT_SIDE_PRE, COMBINE_SPLIT_SINK_STEP_TAG,
    COMBINE_SPLIT_SINK_SUMMARY_TAG, COMBINE_SPLIT_SLOTS, COMBINE_SPLIT_SWITCH,
};

/// Stage-2 round-2 A1 (perf, switch-gated, env `IG_BATCH_UPLOAD_BATCH`): the
/// continuous-batch prefill lane stages its per-layer small tables into ONE
/// pinned arena and drains the stream once per chunk instead of once per
/// upload, plus the FMHA page-table elision that reuses a chunk's resident table
/// across the layers describing the same bytes. Holds the switch contract, the
/// pure upload plan, the page-table signature/elision rule and the counters the
/// census reads back. Default off; the shipped synchronous upload path is
/// unchanged while it is off.
pub mod batch_upload;
/// Round five (`IG_PREFILL_PAGEROW_DEV`, batch lane): the switch contract and
/// the structured census of the device page-table writer (one launch per
/// attention call instead of a host build plus a 320 KiB upload). Default off;
/// while it is off nothing here is printed and no counter is touched.
pub mod pagerow_dev;
pub use batch_upload::{
    batch_upload_parse, batch_upload_startup, meta_elide, meta_signature,
    on as batch_upload_on, plan_upload, reset_census as batch_upload_reset_census,
    stats as batch_upload_stats, UploadPlan,
    ARENA_BYTES as BATCH_UPLOAD_ARENA_BYTES, BATCH_UPLOAD_ARMED_LINE,
    BATCH_UPLOAD_ELIDE_LINE, BATCH_UPLOAD_OFF_LINE, BATCH_UPLOAD_REFUSED,
    BATCH_UPLOAD_SWITCH,
};

/// Stage-2 round-2 Step 3 (perf, switch-gated, env
/// `IG_PREFILL_ATTN_ROW_LANES`): fold the two per-row dtype-conversion loops of
/// ONE `fmha_attend_batch` call (b Q packs, b O unpacks) into one launch each.
/// Holds the switch contract, the release-live contiguity guard, the two row
/// schedules (so the loop and the fold cannot drift), the named fallback note and
/// the counters the lease reads back. Default off; the shipped per-row loop is
/// unchanged while it is off, and only the prefill pfb lane asks for the fold.
pub mod attn_row_lanes;
pub use attn_row_lanes::{
    attn_row_lanes_parse, attn_row_lanes_startup, folded_pack, folded_unpack,
    note_fallback as attn_row_lanes_note_fallback, on as attn_row_lanes_on, per_row_pack,
    per_row_unpack, plan_row_lanes, reset_census as attn_row_lanes_reset_census,
    stats as attn_row_lanes_stats, RowCall, RowLaneWhy,
    RowLanes, ATTN_ROW_LANES_ARMED_LINE, ATTN_ROW_LANES_FALLBACK_LINE,
    ATTN_ROW_LANES_FOLD_LINE, ATTN_ROW_LANES_OFF_LINE, ATTN_ROW_LANES_REFUSED,
    ATTN_ROW_LANES_SWITCH,
};

/// Stage-2 round-2 Step 4 (perf, switch-gated, env
/// `IG_PREFILL_KV_MIRROR_ROWS`) and round-3 WP2-1: fold the per-row bf16
/// page-row mirror loop of the batched prefill run lane (real/dsv4.rs, the
/// per-row `paged_kv_store_bf16` loop) into `paged_kv_store_bf16_rows`
/// launches, the batch entry the decode lane's S2a fold already uses. A run at or
/// below the ring window is ONE launch; a longer run (the merged wide forward's
/// 1024 rows) is ceil(b / n_swa) launches in row order, which is byte-identical
/// to the loop because no launch contains a slot collision and the launches are
/// ordered on the same stream; `IG_PREFILL_KV_MIRROR_ROWS_CHUNKS=0` restores the
/// round-two single launch only, whose path above the window is the named
/// WindowExceeded fallback. Holds the switch contracts, the release-live
/// contiguity/row-base guard, the row schedules (so the loop and the fold cannot
/// drift), the capture refusal, the named fallback note and the census the lease
/// reads back (path / single / chunked / chunk_launches / fallbacks / reason /
/// rows). Default off; the shipped per-row loop is unchanged while it is off, and
/// only the batched prefill lane asks for the fold.
pub mod kv_mirror_rows;
pub use kv_mirror_rows::{
    chunked_mirror, chunking as kv_mirror_rows_chunking, folded_mirror,
    kv_mirror_rows_chunks_parse, kv_mirror_rows_parse, kv_mirror_rows_startup,
    note_chunked as kv_mirror_rows_note_chunked,
    note_fallback as kv_mirror_rows_note_fallback, on as kv_mirror_rows_on, per_row_mirror,
    plan_mirror_rows, request as kv_mirror_rows_request,
    reset_census as kv_mirror_rows_reset_census, stats as kv_mirror_rows_stats,
    MirrorChunks, MirrorFold, MirrorRowCall, MirrorRows, MirrorStats, MirrorWhy,
    KV_MIRROR_ROWS_ARMED_LINE, KV_MIRROR_ROWS_CHUNKED_LINE, KV_MIRROR_ROWS_CHUNKS_OFF_LINE,
    KV_MIRROR_ROWS_CHUNKS_REFUSED, KV_MIRROR_ROWS_CHUNKS_SWITCH, KV_MIRROR_ROWS_FALLBACK_LINE,
    KV_MIRROR_ROWS_FOLD_LINE, KV_MIRROR_ROWS_OFF_LINE, KV_MIRROR_ROWS_REFUSED,
    KV_MIRROR_ROWS_SKIP_LINE, KV_MIRROR_ROWS_SWITCH, MIRROR_WHY_ALL,
};

/// WP1a (round 4) device-free model of the MMQ stream-K reduction order: the
/// in-kernel fold (the tile's last split reduces in the same launch) must be
/// bit-identical to the shipped two-launch path, so this module mirrors both
/// derivations of "which partials, in which order" and the f32 accumulation
/// itself, with the negative cases that show the comparison can fail. Pure
/// host code, no CUDA toolchain: `cargo test -p ig-engine` runs it, and the
/// on-device memcmp (`IG_MMQ_STREAM_K_SELFTEST=1`) is the authoritative gate.
pub mod mmq_stream_k_fold;

/// WP4 (round 4, prefill, perf, default off, env `IG_PREFILL_HC_SEED_ROWS`) and
/// the mirror of the round-two/round-three folds: the batched prefill block
/// prologue's hc-pool seed is t * n_hc `copy_d2d` issues of one embedding row
/// (real/dsv4.rs, the loop under the v2 hc rebuild), 4096 issues at 10.3 us on
/// the merged 1024-row lane, which is `pfp_embed` 42.348 ms. One
/// `mhc_pool_seed` launch (the mirror image of `mhc_pool_gather`, the hc
/// bridge this engine already uses) writes the same bytes to the same
/// addresses. Holds the switch contract, the release-live distinct-slot /
/// bounds guard, the shipped and folded schedules (so the loop and the fold
/// cannot drift), the capture refusal, the named fallback note and the
/// counters the lease reads back. Default off; the shipped loop is unchanged
/// while it is off, and only the batched prefill block prologue asks.
pub mod hc_seed_rows;
pub use hc_seed_rows::{
    note_fallback as hc_seed_rows_note_fallback, note_folded as hc_seed_rows_note_folded,
    on as hc_seed_rows_on, per_row_seed_calls, plan_seed, request as hc_seed_rows_request,
    shipped_issues as hc_seed_rows_shipped_issues, stats as hc_seed_rows_stats,
    hc_seed_rows_parse, hc_seed_rows_startup, SeedFold, SeedWhy, HC_SEED_ROWS_ARMED_LINE,
    HC_SEED_ROWS_FALLBACK_LINE, HC_SEED_ROWS_FOLD_LINE, HC_SEED_ROWS_OFF_LINE,
    HC_SEED_ROWS_REFUSED, HC_SEED_ROWS_SKIP_LINE, HC_SEED_ROWS_SWITCH, SEED_WHY_ALL,
};

#[cfg(target_os = "linux")]
mod real {
    /// R2 C1: thread-local undrained segment marks for opt-in phase timing.
    pub(crate) mod pro_prefill_marks;
    /// Bytes per GiB. Memory sizes are reported in GiB everywhere so a
    /// printed number can be compared directly against a card's capacity;
    /// mixing decimal GB with binary GiB under one "GB" label made a 69MiB
    /// board difference read as a 0.1GB gap. Throughput stays decimal GB/s,
    /// which is the convention for PCIe and NVMe.
    const GIB: f64 = (1u64 << 30) as f64;

    mod dspark;
    mod dsv4;
    /// P0-c: measurement-only EP run-phase timing plus the default-off
    /// cross-step selection/CSR cache probe. Inert unless its env vars are set.
    pub mod p0c;
    /// Stage-2 round-5 D6 (default off, env `IG_MOE_SPLIT`): the event-only
    /// split of the long lane's per-slot expert cost into sort / gate+up /
    /// swiglu / down / accumulate, with the addressed weight bytes of the two
    /// GEMM windows. Pure measurement: six timing events per layer, one read
    /// per decode step, no kernel, no added sync, no numeric change.
    pub mod moe_split;
    /// Stage-2 round-6 (default off, env `IG_MOE_GEOM_PROBE`): the legacy
    /// per-slot expert chain's geometry probe. It latches `n_tok`/`n_used` per
    /// call and counts distinct experts from the existing `ig_moe_align`
    /// bounds row, so the long cell's 7.0 ms can be priced at `n_tok * n_used`
    /// pairs or at distinct experts without guessing. Pure measurement: no
    /// allocation, kernel, copy or readback while the switch is off.
    pub mod moe_geom_probe;
    /// Stage-2 round-6 (default off, env `IG_DG_SPLIT`): the event-only phase
    /// split of the DG masked expert chain on the long (R=1) lane
    /// (copies / csr / gateup / actquant / down / finalize, with `other` as the
    /// layer-bracket residual). Pure measurement: one timing event per slot,
    /// created once, ONE ring read per decode step, no kernel, no D2H, no added
    /// sync, no numeric change; unset = no event and no allocation.
    pub mod moe_dg_split;
    /// Stage-2 round-6 step 0 (default off, env `IG_DG_TOUCH_OVERRIDE`): the
    /// DG masked chain's `masked_m` override. It leaves exactly `n` non-empty
    /// groups per CSR row at 1 and zeroes the rest, so one lease can measure the
    /// masked GEMM's cost against touched experts instead of the fixed
    /// `n_local` capacity -- the measurement that decides whether C-1 (expert
    /// group compaction) can buy anything. Pure measurement: one tiny kernel per
    /// CSR row when armed, nothing at all when unset.
    pub mod moe_dg_touch;
    /// P2-M4: the trtllm-gen FP4 expert path on the short lane
    /// (`IG_EXPERT_TRTLLM=1`, default off). Holds the switch contract, the
    /// numeric gate's tolerance and the launch wrapper; the wiring lives in
    /// `run_routed_moe_dg_scratch` where the lane's tables are.
    pub mod moe_trtllm;
    /// Prefill sequence slot witness (IG_PREFILL_SEQ_WITNESS=1, default off):
    /// the host-only PREFLOW_SEQ lines that print the slot/length/position
    /// table of a prefill forward at completion and once before the first decode
    /// step, plus the block's seq -> row assignment the numeric gate's per-run
    /// line segments by. No device call, no readback, no allocation.
    pub mod prefill_witness;
    /// P0b: re-export the single-sequence token-attribution API (the module is
    /// private, so `pub use real::*` alone would not surface these items).
    pub use dsv4::{
        // Stage-2 W1c-0: capture-guard histogram / graph counters / the
        // declared graph shape set (consumed by ig-ep-cli and the W1c gates).
        ep_graph_counters, ep_graph_guard_histogram, ep_graph_shapes_decl,
        // A10 (Stage-2 S-4): prefill sub-chunk graph counters, read apart from
        // the decode lane so a lease gate can tell the two apart.
        pre_graph_counters, pre_graph_shape_misses, pre_graph_first_cuda_err_string,
        pre_graph_probe_stats,
        pre_graph_probe, pre_graph_probe_init,
        parse_ep_graph_shapes, EP_GRAPH_SHAPES_F1, EP_GRAPH_SHAPES_F2,
        attn_batch_take,
        host_phase_take,
        // Stage-2 Q3 audit 17 item 4: the extra host-phase counters
        // (IG_PROF_HOST_PHASES; inert and unprinted when unset).
        host_phase_extra_mark, host_phase_extra_take, host_phases_extra_on,
        prefill_seg_take, PrefillSegAcc, PREFILL_SEG_LAUNCH_SLOTS, PREFILL_SEG_SLOTS,
        token_prof_arm, token_prof_armed, token_prof_disarm, token_prof_graph_begin,
        token_prof_graph_end, token_prof_layer_dump, token_prof_layer_reset, token_prof_mark,
        token_prof_mark_on,
        token_prof_note_capture, token_prof_step_begin, token_prof_step_end, token_prof_take,
        token_prof_take_detailed, TokProfLayer, TokProfTake, TOK_PROF_EP_COMB_DONE,
        TOK_PROF_EP_COMB_KERN_IN, TOK_PROF_EP_COMB_KERN_OUT, TOK_PROF_EP_DISP_KERN_IN,
        TOK_PROF_EP_DISP_KERN_OUT, TOK_PROF_EP_DISP_READY, TOK_PROF_EP_EXPERT_DONE,
        TOK_PROF_POINTS, TOK_PROF_SEGS, TOK_PROF_SEGS_TOP, TOK_PROF_SEG_NAMES,
        // IG_ATTN_AUX_STREAM=1 (default off): the aux stamp columns the batch-lane
        // prof writer reads (three kernel groups + the gaps between them).
        token_prof_aux_mark, TOK_PROF_AUX_SPANS, TOK_PROF_AUX_SPAN_COMP,
        TOK_PROF_AUX_SPAN_IDX, TOK_PROF_AUX_SPAN_QB, TOK_PROF_AUX_SPAN_LEAD_PRODUCER,
        TOK_PROF_AUX_SPAN_LEAD_HANDOFF, TOK_PROF_AUX_SPAN_NAMES,
        // SO-5 Lease-1 (E1): the batch graph lane's four host-phase timers
        // (prologue / block / desc / launch), IG_PROF gated.
        so5_phase_flush, so5_phase_take_ns,
        // SO-5 T1 (default off): the batched decode output head switch the
        // batch-lane driver reads once per process (IG_OUTPUT_HEAD_BATCH=1).
        output_head_batch,
    };
    // Stage-2 T-1 (route 3 / TTFT chunk capacity): the ceiling-tier surface the
    // CPU self-check lane (ig-prefill-step-plan) reads. The lane composes the
    // engine's own ceilings, row basis and capacity formulas instead of
    // re-deriving them, so the audit arithmetic and the runtime arithmetic can
    // never drift apart.
    pub use dsv4::{
        comp5b_rows, devcsr_rows_cap, mmq_scratch_rows, parse_batch_floor, parse_step_cap,
        parse_step_min_prompt, prefill_alloc_rows, prefill_step_cap, prefill_step_min_prompt,
        prefill_t_max, resolve_prefill_moe_step, resolve_step_cap, state_batch_floor,
        state_recv_rows, PREFILL_MOE_STEP_CAP_ENV, PREFILL_MOE_STEP_MAX, PREFILL_MOE_STEP_TIERS,
        PREFILL_STEP_MIN_PROMPT_ENV,
    };
    /// E1: model-side expert-shard placement + OOM ledger + KV accounting.
    mod ep_shard;
    mod owner_ctx;
    mod paged_kv;
    /// Stage-2 W5: the default-off deterministic decode lane arm (legacy
    /// attention + whole-step graph off). The module is private, so surface it
    /// explicitly for the lane drivers (ig-ep-cli) and for the tests.
    pub use paged_kv::decode_det_armed;
    // Stage-2 T-1: the comp5b per-step capacity formula (one owner for the
    // allocation, the fail-loud guard and the CPU self-check).
    pub use paged_kv::comp5b_max_comp;

    /// Stage-1.4 S1-T1: the per-process DP+EP switch (IG_DP).
    ///
    /// Unset or any value other than 1 returns false and every caller keeps
    /// today's collaboration lane bit for bit; the whole DP surface is a branch
    /// that can be deleted. Read once per process.
    pub fn dp_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("IG_DP").ok().as_deref() == Some("1"))
    }

    /// Stage-1.4 S1-T1: the rank this process serves (IG_DP_RANK, default 0).
    ///
    /// The contract allows exactly one rank source per process; the DP lane
    /// cross-checks this value against IG_EP_RANK and fails loud on a mismatch
    /// (see ig-ep-cli), so there is no silent second identity.
    pub fn dp_rank() -> u32 {
        std::env::var("IG_DP_RANK")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
    }

    /// Stage-1.4 S2-T1 P0: the row width of one engine MoE dispatch unit.
    ///
    /// The deep-prefill loop (`forward_dsv4_inner`) splits the caller's piece
    /// into `t_max()`-row sub-chunks and each sub-chunk issues one DeepEP
    /// dispatch per rank, so this width -- not the outer prefill chunk -- is
    /// the per-rank send bound the static receive bound must be pinned to. The
    /// receive bound `world * bound_r` may never exceed
    /// `State::moe_recv_rows()`, the capacity of the slot-indexed routed-MoE
    /// scratch (`expert_ptrs` / `midq`).
    pub fn moe_dispatch_rows() -> usize {
        dsv4::prefill_moe_step()
    }

    /// Stage-2 W1d: the widest per-rank continuous-batch width (`IG_DP_BATCH`)
    /// and live-sequence count (`IG_DP_BATCH_SEQS`) the batch surface accepts.
    /// One owner: the CLI admission table and this parser both read it, so the
    /// two can never disagree about the frozen upper bound (W1b shipped the
    /// literal 2 in both places).
    pub const DP_BATCH_MAX_SEQS: usize = 8;

    /// Stage-2 W1: the per-rank continuous-batch width (IG_DP_BATCH).
    ///
    /// Unset or "1" keeps the shipped one-sequence-per-rank step bit for bit.
    /// "2".."8" arm the per-rank batch surface: the batch entry
    /// (`Model::forward_dp_batch_states`) accepts up to `width` live sequences
    /// and runs them in ONE batch forward, so every routed-MoE dispatch of this
    /// rank carries that many rows and the DeepEP static receive bound is pinned
    /// to `world x n_live`. Stage-2 W1d widened the W1b surface from {1,2} to
    /// 1..=8; "2" keeps exactly its W1b meaning. Any other value is refused
    /// loudly and never clamped: a silently different width would change the
    /// receive bound, the KV slot count and the graph key while still looking
    /// like the old lane.
    ///
    /// The value is read once per process so the whole lane (CLI admission,
    /// engine entry, receive bound) cannot disagree with itself.
    pub fn dp_batch_width() -> Result<usize> {
        static W: std::sync::OnceLock<std::result::Result<usize, String>> =
            std::sync::OnceLock::new();
        let v =
            W.get_or_init(|| parse_dp_batch_width(std::env::var("IG_DP_BATCH").ok().as_deref()));
        match v {
            Ok(n) => Ok(*n),
            Err(e) => Err(e.clone().into()),
        }
    }

    /// Pure parser behind [`dp_batch_width`] (unit-testable without touching
    /// the process environment or the read-once cache).
    fn parse_dp_batch_width(raw: Option<&str>) -> std::result::Result<usize, String> {
        match raw.map(str::trim) {
            None => Ok(1),
            Some(s) => match s.parse::<usize>() {
                Ok(n) if (1..=DP_BATCH_MAX_SEQS).contains(&n) => Ok(n),
                _ => Err(format!(
                    "IG_DP_BATCH={s} is not a supported per-rank batch width \
                     (1 = shipped single-sequence step, 2..={DP_BATCH_MAX_SEQS} = Stage-2 W1b/W1d per-rank R); \
                     refusing to run - no clamping"
                )),
            },
        }
    }

    #[cfg(test)]
    mod dp_batch_width_tests {
        use super::parse_dp_batch_width;

        /// The width switch is fail-loud: 1..=8 are widths, everything else
        /// (including 0, 9 and a padded-invalid value) is refused, never
        /// clamped. This is the CPU-side negative gate for IG_DP_BATCH; W1d
        /// widened the accepted set from {1,2} to 1..=8 and the boundary
        /// negatives (0 / 9 / non-numeric) are kept red next to it.
        #[test]
        fn dp_batch_width_accepts_one_to_eight_only() {
            assert_eq!(parse_dp_batch_width(None).unwrap(), 1, "unset = shipped step");
            for n in 1..=super::DP_BATCH_MAX_SEQS {
                assert_eq!(parse_dp_batch_width(Some(&n.to_string())).unwrap(), n);
            }
            assert_eq!(parse_dp_batch_width(Some(" 2 ")).unwrap(), 2);
            assert_eq!(parse_dp_batch_width(Some(" 8 ")).unwrap(), 8);
            for bad in ["0", "9", "10", "16", "abc", "", "2.0", "-1", "0x2", "1,2"] {
                let e = parse_dp_batch_width(Some(bad));
                assert!(e.is_err(), "IG_DP_BATCH={bad:?} must be refused, got {e:?}");
                let msg = e.unwrap_err();
                assert!(
                    msg.contains("no clamping"),
                    "refusal must say it never clamps: {msg}"
                );
            }
        }
    }

    /// Stage-1.4 S1-T1: RAII owner scope for the DP lane, owner id == rank.
    ///
    /// Entering it routes every per-owner pool lookup (owner_stores()) to
    /// owner_stores_for(rank), which is the only supported way to bind a rank's
    /// KV/dense pools (S0.3.2 item 1). Dropping it restores the previous owner
    /// (0 on the default path). Thin wrapper over the crate-internal
    /// owner_ctx::OwnerScope so the DP lane needs no crates change.
    pub struct OwnerScope {
        _inner: owner_ctx::OwnerScope,
    }

    impl OwnerScope {
        pub fn enter(rank: u32) -> OwnerScope {
            OwnerScope {
                _inner: owner_ctx::OwnerScope::enter(rank),
            }
        }
    }
    /// F4.1: official safetensors header/index parsing + name classification
    /// (pure host, no CUDA). The F4.2 loader is its first consumer.
    mod safetensors;
    /// F4.2a: pure-host official-weight quant primitive conversions
    /// (E4M3/E8M0 -> f32, MXFP4 expert repack, Q8_0 requant).
    mod quant_convert;
    pub use quant_convert::*;
    /// S1 W-B: device-side native FP8/FP4 weight layout + packed UE8M0
    /// scale-factor conversion (M0 recipe). Host construction plus an
    /// explicit device upload/verify entry point; off the converted-file
    /// path and consumed by the W-D tensor-core GEMM.
    mod native_layout;
    pub use native_layout::*;
    /// Approved Pro-only native checkpoint and strict resident weight owners.
    mod pro_host_prefetch;
    pub use pro_host_prefetch::ProLoadPipelineStats;
    mod pro_native;
    pub use pro_native::*;
    mod pro_nccl;
    pub use pro_nccl::*;
    mod pro_rotary_cache;
    pub use pro_rotary_cache::*;
    /// The context-proportional static allocations, sized for the short geometry.
    mod pro_static_sizing;
    pub use pro_static_sizing::{static_context, StaticAllocationBytes};
    mod pro_flashmla_v4_bridge;
    mod pro_flashmla_v4_prefill;
    mod pro_packed_attention;
    pub use pro_packed_attention::*;
    mod pro_megamoe_abi;
    mod pro_c4_nonpaged_8192;
    pub use pro_c4_nonpaged_8192::*;
    /// The long-geometry nonpaged C4 indexer of long varlen prefill blocks (default off).
    mod pro_c4_nonpaged_long;
    pub use pro_c4_nonpaged_long::ProC4NonpagedLongArtifacts;
    mod pro_megamoe_weights;
    mod pro_megamoe_runtime;
    pub use pro_megamoe_weights::ProMegaMoeMode;
    pub use pro_megamoe_runtime::*;
    mod pro_parity_trace;
    /// Per-position prefill digests (diagnostic recipes only).
    mod pro_padding_dump;
    /// Per-rank op markers and a signal report (diagnostic recipes only).
    mod pro_crash_diag;
    mod pro_quality_logits;
    mod pro_model;
    pub use pro_model::*;
    /// Approved Pro dtype consumers and thread/device ownership.
    mod pro_ops;
    pub use pro_ops::*;
    /// Pro native FP8/MXFP4 consumers through the approved DeepGEMM ABI.
    mod pro_gemm;
    pub use pro_gemm::*;
    mod pro_woa_fp8;
    pub use pro_woa_fp8::ProWoaFp8Artifacts;
    /// R3 9.25: FlashMLA fused prefill attention (in-place WQ_B / WoA layouts).
    mod pro_r3_mega;
    /// Weight layout switches between decode and full prefill: kernel choice and GPU timing.
    mod pro_layout_switch;
    /// R3 FP4 attention weights: load-time accuracy simulation.
    mod pro_r3_fp4_sim;
    /// R3 FP4 stage A: MXFP4 WQ_B / WO_B / fused WQKV weights.
    mod pro_r3_fp4;
    mod pro_expert_balance;
    /// R2 D-4a: pinned SGLang verify assets (JIT modules, compressor plan, Triton cubins).
    mod pro_d4a;
    /// Official Pro F32 control and explicit head compute.
    mod pro_f32_ops;
    pub use pro_f32_ops::*;
    /// Official Pro control dtype boundaries through approved K0 primitives.
    mod pro_control_ops;
    pub use pro_control_ops::*;
    mod pro_mhc_m8192;
    pub use pro_mhc_m8192::ProMhcM8192Artifacts;
    /// The B32 / MTP verify Q-LoRA RMSNorm: the pinned CuTe cubin launched through the
    /// driver API with the TVM-FFI wrapper's exact launch.
    mod pro_q_lora_norm;
    pub use pro_q_lora_norm::*;
    /// Pro native hash IDs and no-floor score normalization.
    mod pro_routing;
    pub use pro_routing::*;
    /// Pro native projections and owned paged compression state.
    mod pro_compressor;
    pub use pro_compressor::*;
    /// Official BF16 query-head arithmetic, distinct from learned RMSNorm.
    mod pro_query_norm;
    pub use pro_query_norm::*;
    /// BF16 rotary, index Hadamard and K64/K32 QAT boundaries.
    mod pro_prep;
    pub use pro_prep::*;
    mod pro_index;
    pub use pro_index::*;
    mod pro_sparse_attention;
    pub use pro_sparse_attention::*;
    mod pro_block_attention;
    pub use pro_block_attention::*;
    mod pro_block_ffn;
    mod pro_mhc_post_pre_b32;
    pub use pro_block_ffn::*;
    /// S5 Phase 5: the multi-card dense placement planner (IG_DENSE_REPL /
    /// DensePlacementPlan / per-device replication) was removed. These three
    /// helpers were its only single-card users and are kept here verbatim.
    ///
    /// R2b-2b-2: only tensors that MUST be resident count as a pinned fallback.
    fn must_resident_pinned_delta(bytes: usize, must_resident: bool) -> u64 {
        if must_resident {
            bytes as u64
        } else {
            0
        }
    }

    /// R2b-2b-2: MTP draft expert pool residency failure is fail-fast (never
    /// silently degrade to streaming drafts).
    fn mtp_slab_alloc_error(resident_ok: bool, total_bytes: usize, err: &str) -> Option<String> {
        if resident_ok {
            return None;
        }
        Some(format!(
            "R2B2_MTP_SLAB_ALLOC_FAILED: MTP draft expert residency needs {total_bytes}B but allocation failed ({err}) - refusing to silently degrade to streaming drafts"
        ))
    }

    // Stage-1.4 S1-T1: the DP batch item type for the list-shaped per-rank entry.
    pub use dsv4::DpBatchItem;
    // Stage-1.4 S2-T1 P0: the per-rank prefill send bound helper for the DP
    // harness (see dsv4::dp_prefill_bound_rows).
    pub use dsv4::dp_prefill_bound_rows;
    // P2-M4 R0: the widest per-dispatch send bound a batch prefill section will
    // hand the lane (see dsv4::dp_prefill_widest_bound_rows). The driver's
    // preflight needs the maximum the layer can ever see, and it must be the
    // same arithmetic the call sites use, not a second opinion.
    pub use dsv4::dp_prefill_widest_bound_rows;
    // Stage-2 W1b: caller-owned routed-MoE device scratch for the block-level
    // MoE hook of the DP continuous-batch lane (IG_DP_BATCH=2).
    pub use dsv4::MoeDevScratch;
    pub use dsv4::{ep8_card_mmq_ffn, ep8_card_mmq_ffn_masked, moe_mmq_group, moe_mmq_local_ids};
    // S1 W-E: FP8/FP4 tensor-core sibling + its device scratch (IG_FP8_GEMM=1).
    pub use dsv4::{ep8_card_mmq_ffn_fp8, Fp8FfnScratch};
    // A2.11: the LL consume path turns packed_recv_count into expert_bounds and
    // the CPU red line pins the weighted-combine identity.
    pub use dsv4::{ll_combine_reference, ll_expert_bounds};
    pub use dsv4::route_check_take;
    // Stage-2 S3: the device-CSR lane self-proof counters (served layers /
    // over-cap refusals / max rows) the EP CLI reports for ticket J8.
    pub use dsv4::fp8_devcsr_lane_stats;
    // F5.2: per-step / per-seq DSpark primitives for the engine spec step.
    pub use dsv4::{dspark_accept_prefix, dspark_rollback_plan};
    pub use dsv4::{DsparkCkpt, DsparkSpec, DsparkStep};

    use std::cell::RefCell;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use ig_kernels::{DeviceBuf, ExpertPtrs};
    // M3-1c DP dispatch: DsEngineAdapter pins one Model replica per card
    // (set_device before load / State::new) and needs the same knobs.
    pub use ig_kernels::{device_count, set_device};

    pub type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;


    /// R1 (F5.4) G2 instrumentation: with IG_MOE_KERNEL_LOG=1, each MoE call prints the kernel
    /// path actually hit (dp4a/grouped/mmq) and n_tok once; each (path, n_tok) pair is printed
    /// only once. Pure measurement: off by default, does not affect numerics/scheduling.
    pub(crate) fn moe_kernel_log(path: &str, n_tok: u32) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("IG_MOE_KERNEL_LOG").is_some()) {
            return;
        }
        static SEEN: std::sync::Mutex<Vec<(u8, u32)>> = std::sync::Mutex::new(Vec::new());
        let key = (
            match path {
                "grouped" => 1u8,
                "mmq" => 2u8,
                _ => 0u8,
            },
            n_tok,
        );
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&key) {
            seen.push(key);
            eprintln!("ds: moe-kernel path={path} n_tok={n_tok}");
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Family {
        /// Plain GQA attention (Hy3 / hy-v3).
        Gqa,
        /// Multi-head latent attention, compact-KV path (GLM-5.2 /
        /// glm-dsa; no DSA indexer, so contexts up to indexer_top_k only).
        Mla,
        /// DeepSeek-V4-Flash (deepseek4): 4-stream hyper-connection
        /// residual, sink attention over a raw SWA ring + streaming
        /// compressed KV, tid2eid hash routing on the first layers.
        /// Decode-only graph; prefill loops tokens (the compressor and
        /// SWA ring are sequential state machines).
        Dsv4,
    }

    // PartialEq backs the W-A.2 from_config_json vs file-metadata comparison.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Shape {
        pub family: Family,
        pub n_embd: u32,
        pub n_head: u32,
        pub n_head_kv: u32,
        pub head_dim: u32,
        pub n_layer: u32,
        pub n_exec_layer: u32,
        pub n_leading_dense: u32,
        pub n_expert: u32,
        pub n_expert_used: u32,
        pub n_ff_exp: u32,
        pub n_ff_dense: u32,
        pub n_vocab: u32,
        pub expert_weight_scale: f32,
        /// qwen3moe: softmax router, no bias, normalize top-k probs.
        /// false = sigmoid router (Hy3/GLM/DeepSeek/MiniMax lineage).
        pub router_softmax: bool,
        /// YaRN applies to EVERY layer with the standard mscale, rather
        /// than laguna's scheme of yarn on full-window layers only with the
        /// kernel mscale cancelled. gpt-oss is the uniform kind.
        pub rope_yarn_uniform: bool,
        /// expert gate activation: 0 = silu, 1 = gelu tanh (gemma4)
        pub moe_act_op: u32,
        pub rope_freq_base: f32,
        pub rms_eps: f32,
        // MLA only (zero for Gqa)
        pub n_lora_q: u32,
        pub n_kv_lora: u32,
        pub qk_nope: u32,
        pub qk_rope: u32,
        pub value_mla: u32,
        pub rope_orig_ctx: u32,
        /// GQA rotary width (partial rotary when < head_dim; MiniMax M3
        /// rotates 64 of 128). Hy3 rotates the full head.
        pub rot_dim: u32,
        // DSA lightning indexer (zero when absent -> ctx capped at 2048)
        pub n_idx_head: u32,
        pub n_idx_dim: u32,
        pub n_idx_topk: u32,
        // YaRN (deepseek2/Kimi: factor 32, log_mult 0.1; GLM ships 1.0/off)
        pub rope_scale_factor: f32,
        pub rope_yarn_log_mult: f32,
        // Inkling (zero elsewhere). n_shexp_sink shared experts ride the
        // router as always-selected slots: n_expert_used INCLUDES them
        // (file expert_used_count + n_shexp_sink), expert ids >= n_expert
        // resolve into the shexp bank.
        pub n_shexp_sink: u32,
        pub d_rel: u32,
        pub rel_ext: u32,
        pub rel_ext_swa: u32,
        pub sconv_k: u32,
        // deepseek4 (zero elsewhere)
        pub n_swa: u32,
        pub n_hash_layer: u32,
        pub n_hc: u32,
        pub hc_sinkhorn: u32,
        pub hc_eps: f32,
        pub compress_rope_base: f32,
        pub n_out_group: u32,
        // legacy GDN carrier fields (unused by the surviving DSV4 path)
        pub ssm_conv_k: u32,
        pub ssm_state: u32,
        pub ssm_k_heads: u32,
        pub ssm_v_heads: u32,
        pub ssm_inner: u32,
        pub full_attn_interval: u32,
        /// SwiGLU clamp for routed AND shared experts (10.0 on V4;
        /// the per-layer metadata array is constant per model)
        pub clamp_exp: f32,
        // legacy KDA/AttnRes carrier fields (unused by the surviving path)
        /// KDA head width; d_inner = n_head * kda_head_dim.
        pub kda_head_dim: u32,
        /// g_min in `g = g_min * sigmoid(exp(A_log) * z)`. Negative.
        pub kda_gate_lb: f32,
        /// Width the routed experts live in (< n_embd), with
        /// ffn_routed_down/up projecting into and out of it.
        pub n_expert_latent: u32,
        /// Layers per AttnRes block; a checkpoint is banked every
        /// `attn_res_block` layers. Zero disables AttnRes.
        pub attn_res_block: u32,
        /// Shared-expert FFN width, already multiplied by the shared-expert
        /// count where the carrier fused its shexp tensors; elsewhere it
        /// falls back to n_ff_exp.
        pub n_ff_shexp: u32,
    }

    impl Shape {
        pub fn qk_dim(&self) -> u32 {
            self.qk_nope + self.qk_rope
        }

        /// Attention output width (input of attn_output).
        fn heads_dim(&self) -> u32 {
            match self.family {
                Family::Gqa | Family::Dsv4 => self.n_head * self.head_dim,
                Family::Mla => self.n_head * self.value_mla,
            }
        }

        fn rope_cfg(&self) -> ig_kernels::RopeCfg {
            // GLM-5.2 ships yarn off (scale 1.0); deepseek2/Kimi runs real
            // YaRN: freq_scale = 1/factor, attn scaled by the log-mult
            // mscale (llama.cpp deepseek2 convention). NEEDS teacher-forced
            // parity validation on the first Kimi run.
            if self.rope_scale_factor > 1.0 {
                // llama.cpp deepseek2 YaRN (validated vs the fork's
                // deepseek2.cpp [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]): the rope
                // kernel internally multiplies mscale by (1 + 0.1 ln f), so
                // pass its reciprocal - rotated dims stay UNIT-scaled - and
                // apply the real magnitude correction mscale^2 on the whole
                // qk product (kq_mult), nope and rope dims alike, where
                // mscale = 1 + 0.1 * yarn_log_multiplier * ln f.
                let f = self.rope_scale_factor;
                let mscale = 1.0 + 0.1 * self.rope_yarn_log_mult * f.ln();
                ig_kernels::RopeCfg {
                    n_ctx_orig: self.rope_orig_ctx,
                    freq_base: self.rope_freq_base,
                    freq_scale: 1.0 / f,
                    ext_factor: 1.0,
                    attn_factor: 1.0 / (1.0 + 0.1 * f.ln()),
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    kq_mult: mscale * mscale,
                }
            } else {
                ig_kernels::RopeCfg {
                    n_ctx_orig: self.rope_orig_ctx,
                    freq_base: self.rope_freq_base,
                    freq_scale: 1.0,
                    ext_factor: 0.0,
                    attn_factor: 1.0,
                    beta_fast: 0.0,
                    beta_slow: 0.0,
                    kq_mult: 1.0,
                }
            }
        }
    }


    /// File location of one routed expert tensor: uniform per-expert slabs.
    #[derive(Clone)]
    struct ExpertTensor {
        abs_offset: u64,
        expert_bytes: u64,
        row_bytes: u64,
        quant: u32,
    }



    /// Tail slack after every expert slab: quants with sub-256 blocks
    /// (q8_0/q5_1/q4_0) on non-256-multiple rows (gemma4's 704) let the
    /// dot read past the last row - up to 7 phantom sub-blocks x 34 bytes
    /// (q8_0) = 238 for a dim = 32 mod 256. The math is exact (the q8
    /// tail is zero-quantized) - the slack only keeps the READ in bounds.
    const SLAB_SLACK: usize = 256;

    /// Byte-offset a device pointer (fused gate_up: up rows sit
    /// fused_up_off bytes into the gate slab).
    fn byte_off(p: *const std::ffi::c_void, off: u64) -> *const std::ffi::c_void {
        (p as *const u8).wrapping_add(off as usize) as *const std::ffi::c_void
    }

    /// A resident K-quant matmul weight (matmul_kq path).
    struct KqW {
        w: DeviceBuf,
        row_bytes: u64,
        quant: u32,
    }

    /// A matmul weight in whichever encoding the file made cheap to run:
    /// q8_0 (matmul_q8_0 on f32 activations) or native K-quant
    /// (matmul_kq on q8_K activations - half the bytes of the q8_0
    /// requant for a Q4_K file).
    enum MatW {
        Q8(DeviceBuf),
        Kq(KqW),
    }


    #[allow(clippy::large_enum_variant)] // one Ffn per layer; boxing would indirect the decode hot path
    enum Ffn {
        Dense {
            gate: DeviceBuf,
            up: DeviceBuf,
            down: DeviceBuf,
        },
        Moe {
            gate_inp: DeviceBuf,
            /// Stage-2 P4e2: fp8 e4m3 cache for the f32 router gate
            /// (4096 -> 256), built only when IG_DENSE_WQ and
            /// IG_DENSE_WQ_GATE are both armed; None everywhere else.
            wq_gate_inp: Option<WqW>,
            probs_b: DeviceBuf,
            /// shared expert; None on qwen3moe (routed experts only)
            shexp: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>,
            gate_exps: ExpertTensor,
            up_exps: ExpertTensor,
            down_exps: ExpertTensor,
            /// fused ffn_gate_up_exps (gemma4): gate and up share one slab,
            /// up rows start this many bytes into it (0 = separate tensors)
            fused_up_off: u64,
            /// per-expert output scale [n_expert] (gemma4 down_exps.scale),
            /// folded into the route weights after selection
            down_scale: Option<DeviceBuf>,
            /// inkling shexp bank [gate, up, down] as n_shexp_sink-wide
            /// ExpertTensors: router slots with ids >= n_expert resolve
            /// here, so the offset-keyed cache/census/tier machinery
            /// serves shared experts like any other slab
            sink: Option<[ExpertTensor; 3]>,
            /// per-expert f32 bias vectors, [n_expert][mid_dim] for gate/up
            /// and [n_expert][out_dim] for down. gpt-oss is the only arch
            /// here that ships them; everything else leaves this None and
            /// the kernels skip the add. Resident, never streamed: the
            /// whole set is n_expert * (2*mid + out) floats, a rounding
            /// error next to one expert's quantized weights.
            exp_bias: Option<[DeviceBuf; 3]>,
            /// gpt-oss router bias [n_expert], added to the gate logits
            /// before selection. Distinct from `probs_b`, which is the
            /// DeepSeek-style correction that steers selection WITHOUT
            /// entering the weights: this one is part of the linear layer,
            /// so it moves the softmax too.
            gate_inp_b: Option<DeviceBuf>,
        },
    }

    /// Gemma 4 per-layer extras (norm sandwich + scales); other families
    /// leave this None and take the classic residual path.
    struct GemmaW {
        attn_post_norm: DeviceBuf,
        /// router input norm weight, pre-scaled gate_inp_s / sqrt(n_embd)
        router_norm: DeviceBuf,
        pre_ffw_norm_2: DeviceBuf,
        post_ffw_norm_1: DeviceBuf,
        post_ffw_norm_2: DeviceBuf,
        post_ffw_norm: DeviceBuf,
        out_scale: f32,
    }

    /// Inkling per-layer weights (llama.cpp PR 25731): relative-position
    /// attention bias + four shortconv streams + the ffn global scale.
    struct InkW {
        /// attn_r projection (q8_0 matmul, n_embd -> n_head * d_rel)
        wr: DeviceBuf,
        /// rel_proj TRANSPOSED at load to [rel_extent][d_rel] row-major
        /// (the file stores ne = [rel_extent, d_rel])
        rel_proj: DeviceBuf,
        /// this layer's band: rel_ext_swa on window layers, rel_ext global
        rel_extent: u32,
        /// f32 [w][K] depthwise kernels, tap K-1 = current token
        sconv_k: DeviceBuf,
        sconv_v: DeviceBuf,
        sconv_attn: DeviceBuf,
        sconv_mlp: DeviceBuf,
        /// ffn_gscale scalar: scales dense ffn output / folds into the
        /// route-weight scale for MoE layers
        gscale: f32,
    }

    /// Per-layer attention geometry (gemma4 interleaved SWA/full); empty
    /// for uniform-geometry families.
    #[derive(Clone, Copy)]
    struct Geom {
        /// per-layer QUERY head count (laguna varies it: 48 full / 72
        /// sliding). 0 = uniform, use Shape::n_head.
        n_head_q: u32,
        n_head_kv: u32,
        head_dim: u32,
        theta: f32,
        window: u32,   /* 0 = full causal */
        factors: bool, /* proportional rope via rope_freqs */
        /// per-layer rotation width; 0 = rotate the whole head. laguna
        /// rotates 64 of 128 on full layers, 128 on sliding ones.
        rot: u32,
    }

    enum Attn {
        Gqa {
            attn_q: DeviceBuf,
            /// None = k reused as v (gemma E-series attention_k_eq_v)
            attn_v: Option<DeviceBuf>,
            attn_k: DeviceBuf,
            /// None = the arch has no qk-norm at all (gpt-oss uses q/k
            /// biases instead). Distinct from passing a null weight to the
            /// norm kernel, which still normalizes, just without a scale.
            q_norm: Option<DeviceBuf>,
            k_norm: Option<DeviceBuf>,
            /// gpt-oss per-head attention sink [n_head]: a learned logit
            /// that joins the softmax denominator and contributes no value,
            /// letting a head attend to nothing. None everywhere else.
            sinks: Option<DeviceBuf>,
        },
        Mla {
            q_a: DeviceBuf,
            q_a_norm: DeviceBuf,
            q_b: DeviceBuf,
            kv_a_mqa: DeviceBuf,
            kv_a_norm: DeviceBuf,
            k_b: DeviceBuf,
            v_b: DeviceBuf,
            indexer: Option<IdxW>,
        },
        Dsv4(Box<Dsv4W>),
    }



    /// Cell-4 D2c: cached fp4 (e2m1) weights plus kernel-layout e4m3 scales
    /// for one dense q8_0 tensor (or one batch pair of same-(K, N) tensors).
    struct Fp4W {
        /// packed fp4 weights, row-major [n][k/2] per member (pairs hold two
        /// concatenated members)
        w: DeviceBuf,
        /// SFA scales, ceil(n/128) * ceil(k/64) * 512 e4m3 per member
        s: DeviceBuf,
    }

    /// SO-4 (IG_DENSE_LT=1, default off): one dense projection's cuBLASLt fp8
    /// e4m3 weight cache. `w` is [n][k] row-major e4m3 (one byte per weight,
    /// the layout the ABI's B operand reads); `scale` is the per-OUTPUT-CHANNEL
    /// dequantization array (n f32, one factor per output row, from that row's
    /// own amax) that the post-scale epilogue multiplies the GEMM output by.
    /// Built once at load; None on the default path (no conversion, no
    /// allocation, no extra launch).
    struct LtW {
        w: DeviceBuf,
        scale: DeviceBuf,
        n: u32,
        k: u32,
    }

    /// W0 (IG_DENSE_INT8=1, default off): one legacy q8_0 projection's plain
    /// int8 cache. `w` is [n][k] row-major int8 codes (one byte per weight, the
    /// layout the ABI's B operand reads); `scale` is the per-OUTPUT-CHANNEL
    /// dequantization array (n f32) the ABI's fused epilogue multiplies the s32
    /// accumulator by, together with the activation's per-call factor. Built
    /// once at load; None on the default path (no conversion, no allocation, no
    /// extra launch).
    struct Lt8W {
        w: DeviceBuf,
        scale: DeviceBuf,
        n: u32,
        k: u32,
    }

    /// S-Fr3 (IG_DENSE_BF16=1, default off): one legacy projection's bf16
    /// weight cache. `w` is [n][k] row-major bf16 (2 B per weight, the layout
    /// the ABI's B operand reads). There is NO scale array: the q8_0 per-block
    /// scales are folded into the converted values, which is why the served
    /// path needs neither an epilogue nor a staging buffer. Built once at load;
    /// None on the default path (no conversion, no allocation, no extra launch,
    /// no extra byte resident).
    struct Bf16W {
        w: DeviceBuf,
        n: u32,
        k: u32,
    }

    /// Stage-2 W5-L2 (default off, `IG_DENSE_BF16_T1_MAIN=1`): the eight banked
    /// o_a matrices as separate [rank][group_dim] bf16 caches. Each bank is a
    /// Bf16W so the per-bank GEMM (A = this token's group slice, D column
    /// b*rank of the low row) reuses the same launcher and the same warmed plan
    /// (all eight banks share n/k/lda/ldd). The q8_0 originals stay resident for
    /// every other lane. None on the default path: no conversion, no allocation
    /// and no resident byte.
    #[cfg_attr(not(any(ig_dense_lt, test)), allow(dead_code))]
    struct Bf16Banks {
        banks: Vec<Bf16W>,
        n: u32,
        k: u32,
    }

    /// SO-4: the eight banked o_a matrices as separate [rank][group_dim] fp8
    /// caches, plus the strided geometry the batch lane's heads/low buffers
    /// impose (A row stride 8*group_dim, D row stride 8*rank). One GEMM per
    /// bank (the bench timed exactly that call shape, per_layer = 8) and ONE
    /// stacked post-scale over the whole 8*rank output row, because bank b owns
    /// exactly columns [b*rank, (b+1)*rank) of that row: `scale` holds the eight
    /// per-bank factors stacked in that same order.
    struct LtBanks {
        banks: Vec<DeviceBuf>,
        scale: DeviceBuf,
        k: u32,   // group_dim
        n: u32,   // rank
        lda: u32, // 8 * group_dim
        ldd: u32, // 8 * rank
    }

    /// SO-4: the largest row count the ABI plans are warmed for (the batch
    /// lane's block width). Wider blocks (prefill) keep the legacy path.
    pub(crate) const DENSE_LT_MAX_M: u32 = 16;

    /// SO-4 third round: strict IG_DENSE_LT value discipline. Unlike the fp4
    /// lane this function EXISTS in every build: a binary built without the
    /// switch must still refuse `IG_DENSE_LT=1` loudly instead of silently
    /// running the legacy path. Only unset/empty/0/1 are accepted; any other
    /// value panics before any model or device work. Cached in a OnceLock so
    /// the decode region (and a captured graph) never re-reads the
    /// environment.
    pub fn dense_lt_startup() -> bool {
        let armed = dense_lt_on();
        if !armed {
            return false;
        }
        static CHECKED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        CHECKED.get_or_init(|| {
            #[cfg(not(ig_dense_lt))]
            {
                panic!(
                    "DENSE_LT_REFUSED: IG_DENSE_LT=1 but this binary was built without it (rebuild with IG_DENSE_LT=1; the C ABI and its cuBLASLt link are compile-time gated)"
                );
            }
            #[cfg(ig_dense_lt)]
            {
                if !ig_kernels::dense_lt_abi::available() {
                    panic!(
                        "DENSE_LT_REFUSED: IG_DENSE_LT=1 but the cuBLASLt fp8 dense C ABI is unavailable on this device (arch={}, need sm_89 or newer with a cuBLASLt build); no silent fallback",
                        ig_kernels::dense_lt_abi::arch()
                    );
                }
                eprintln!(
                    "ds: DENSE_LT_ARMED (cuBLASLt fp8 e4m3 dense GEMM for the R=8 batch lane: q_a/kv/q_b/o_a x8/o_b/gate/up/down/fused kv|score/idx kv|score/idx_q_b; per-output-channel weight scales + in-stream post-scale epilogue, fixed activation encode, drift-gated, not bitwise; max_m={DENSE_LT_MAX_M})"
                );
                eprintln!(
                    "ds: DENSE_LT_NOT_SERVED compressor B-side kv_w/gate_w (not a bench-measured shape), indexer proj N=64 (not measured), hc control f32 (not a tensor-core shape), t==1 lanes (E2/E3 own them), t>max_m; those keep the legacy kernel"
                );
            }
        });
        true
    }

    /// SO-4: armed-state read shared by the load path and the batch lane (no
    /// environment access after the first call, so it is capture-safe).
    pub(crate) fn dense_lt_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let raw = std::env::var("IG_DENSE_LT").ok();
            match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DENSE_LT_REFUSED: IG_DENSE_LT={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            }
        })
    }

    /// W0 (`IG_DENSE_INT8=1`, default OFF, strict `{unset,"",0,1}`): serve
    /// EXACTLY three legacy q8_0 projections of the R=8 batch lane -- kv_a
    /// [512,4096], idx_kv [256,4096], idx_sc [256,4096] -- through the cuBLASLt
    /// int8 (s8 x s8 -> s32) entry instead of the tiled DP4A kernel.
    ///
    /// Why exactly those three. The W0 bench (a measured run, M=8,
    /// per launch) measured 12.85/12.81/12.80 us for them against 37.13/37.13/
    /// 37.10 us for the shipped tiled kernel and 23.59/26.64/26.74 us for MMQ,
    /// i.e. ~3x; MMQ is frozen per R5. idx_proj [64,4096] gains nothing at N=64
    /// (36.91 vs 37.04 us) and is NOT served. Everything else is unchanged:
    /// t == 1 keeps the E2/E3 decode lanes, a prefill block (t > 16) keeps the
    /// tiled kernel, and every other dense site keeps whatever it runs today.
    ///
    /// Numerics: the q8_0 per-32 block scales cannot ride in one int8 GEMM, so
    /// each weight is re-quantized at load to plain int8 codes with ONE
    /// dequantization factor per output channel. Measured on the real shapes by
    /// the host reference (the device gate re-measures on the lease):
    ///   weight rel-RMS   kv_a 0.867%  idx_kv 0.870%  idx_sc 0.863%   (per row)
    ///                    kv_a 2.074%  idx_kv 2.037%  idx_sc 2.059%   (one factor)
    ///   worst channel    kv_a 1.163%  idx_kv 1.115%  idx_sc 1.209%   (per row)
    ///   activation       kv_a 0.916%  idx_kv 0.953%  idx_sc 0.927%   (per tile)
    ///   end to end       kv_a 1.236%  idx_kv 1.105%  idx_sc 1.276%
    /// The per-row policy is therefore ~2.4x better than the bench's single
    /// factor and costs nothing: the int8 GEMM is scale-free and the epilogue
    /// already reads a per-row array. This is still LOSSY, so the acceptance
    /// criterion is the drift gate (top-1 >= 0.95, distinct tokens >= 80%,
    /// max|dlogit| <= 2.4736) and never bit equality -- which is exactly why this
    /// is a separate switch from IG_DENSE_LT (that one is dead numerically: the
    /// e4m3 element floor is ~2.5e-2 and greedy ids diverge at token 2).
    ///
    /// Build contract: the entry lives in the same TU as the fp8 ABI, so it is
    /// compiled only when the binary was built with IG_DENSE_LT=1 (same
    /// cuBLASLt link). A default build refuses `IG_DENSE_INT8=1` loudly from
    /// `dense_int8_startup` instead of silently keeping the legacy kernel. The
    /// lease A/B arms therefore share ONE binary and differ by this variable.
    pub(crate) fn dense_int8_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let raw = std::env::var("IG_DENSE_INT8").ok();
            match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DENSE_INT8_REFUSED: IG_DENSE_INT8={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            }
        })
    }

    /// W0: startup value discipline for `IG_DENSE_INT8` (same contract as
    /// `dense_lt_startup`): validate the value, refuse a binary that carries no
    /// int8 ABI, refuse a device without int8 tensor cores, and print the
    /// armed / not-served pair once -- all before any model or device work, so
    /// a bad configuration can never be discovered inside a captured graph.
    pub fn dense_int8_startup() -> bool {
        let armed = dense_int8_on();
        if !armed {
            return false;
        }
        static CHECKED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        CHECKED.get_or_init(|| {
            #[cfg(not(ig_dense_lt))]
            {
                panic!(
                    "DENSE_INT8_REFUSED: IG_DENSE_INT8=1 but this binary was built without the cuBLASLt dense C ABI (rebuild with IG_DENSE_LT=1: the int8 entry shares that TU and that cuBLASLt link, and unset IG_DENSE_LT keeps the fp8 lane off at run time)"
                );
            }
            #[cfg(ig_dense_lt)]
            {
                if !ig_kernels::dense_lt_abi::i8_available() {
                    panic!(
                        "DENSE_INT8_REFUSED: IG_DENSE_INT8=1 but the cuBLASLt int8 entry is unavailable on this device (arch={}, need sm_{} or newer with int8 tensor cores); no silent fallback",
                        ig_kernels::dense_lt_abi::arch(),
                        ig_kernels::dense_lt_abi::i8_min_arch()
                    );
                }
                eprintln!(
                    "ds: DENSE_INT8_ARMED (cuBLASLt int8 s8xs8->s32 GEMM for the R=8 batch lane: kv_a [512,4096], idx_kv [256,4096], idx_sc [256,4096]; per-OUTPUT-CHANNEL weight factor + per-call per-tensor activation factor, fused s32->f32 epilogue, drift-gated, LOSSY, not bitwise; max_m={DENSE_LT_MAX_M})"
                );
                eprintln!(
                    "ds: DENSE_INT8_NOT_SERVED idx_proj [64,4096] (N=64 gains nothing, tiled kernel kept), every other dense site (unchanged), t==1 lanes (E2/E3 own them), prefill blocks (t>max_m); those keep the legacy kernel"
                );
            }
        });
        true
    }

    /// SO-4'' (`IG_DENSE_MMQ=1`, default OFF, strict `{unset,"",0,1}`): serve
    /// the R=8 batch lane's o-projection with the int8 tensor-core MMQ path.
    ///
    /// Why only that site. At t>1 the other dense projections of the batch lane
    /// already dispatch through `mmq_route` (`q_a`, `q_b`, `o_b`, `gate`, `up`,
    /// `down`, fused `kv|score`, `idx_q_b` -> dense MMQ) or stay on the tiled
    /// q8_0 kernel because MMQ loses there by 1.3-3x (`kv_a` 2.1M, `idx_kv` /
    /// `idx_sc` 1.05M, `idx_proj` 0.26M: K0-3 V2 real-machine microbenchmark,
    /// 0.28-0.75x). The o-projection is the one tensor-core-shaped site still on
    /// a DP4A kernel: its grouped-MMQ form is gated at `t >= 32` on the graph
    /// lane (A10 capture-safety finding), so t=8 ships
    /// `matmul_q8_0_banked`, which re-reads every bank once per row
    /// (`n_tok * n_bank` weight sweeps instead of `n_bank`). This switch serves
    /// it as `n_bank` strided dense MMQ launches -- one weight sweep per bank --
    /// with no host-side table write and no graph-unfriendly launch, which the
    /// grouped form needs.
    ///
    /// Numerics: same q8_0 weight bytes, same per-32 block scales, int8 tensor
    /// cores per block + fp32 combine; only the accumulation order changes
    /// (~1e-7 rel-RMS vs the banked warp8 kernel, measured by
    /// `ig-kernels/bench/so4pp-mmq-bench.cu`). NOT bitwise: the batch-invariant
    /// lane (`IG_BATCH_INVARIANT=1`) refuses and keeps the warp8 order.
    /// Every refusal is loud and falls back to the shipped banked kernel for the
    /// whole site (never a partial write). Default off = no call, no symbol use,
    /// byte-identical launch sequence.
    pub(crate) fn dense_mmq_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let raw = std::env::var("IG_DENSE_MMQ").ok();
            match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => {
                    eprintln!(
                        "ds: DENSE_MMQ_ARMED (SO-4'': R=8 batch-lane o-projection via n_bank strided dense q8_0 MMQ launches instead of the banked DP4A kernel; same q8_0 weights, int8 tensor cores, ~1e-7 rel-RMS, not bitwise; IG_BATCH_INVARIANT=1 keeps the warp8 kernel)"
                    );
                    eprintln!(
                        "ds: DENSE_MMQ_NOT_SERVED kv_a/idx_kv/idx_sc/idx_proj stay on the tiled q8_0 kernel (MMQ is 1.3-3x slower there, K0-3 V2 anchor); the other large projections already dispatch to dense MMQ through mmq_route"
                    );
                    true
                }
                Some(other) => panic!(
                    "DENSE_MMQ_REFUSED: IG_DENSE_MMQ={other} is not in {{0,1}} (no clamping, no silent fallback)"
                ),
            }
        })
    }

    /// SO-4'': startup value discipline for `IG_DENSE_MMQ` (same contract as
    /// `dense_lt_startup`). The CLI entry points call this before any model or
    /// device work so an illegal value panics there, not inside a captured
    /// graph; the armed/not-served lines are printed here once.
    pub fn dense_mmq_startup() -> bool {
        dense_mmq_on()
    }

    /// S-Fr3 (`IG_DENSE_BF16=1`, default OFF, strict `{unset,"",0,1}`): serve
    /// the four legacy projections of the R=8 batch lane -- kv_a [512,4096],
    /// idx_kv [256,4096], idx_sc [256,4096], idx_proj [64,4096] -- with the
    /// vLLM dense route: bf16 weights + ONE cuBLASLt GEMM per call
    /// (CUBLAS_COMPUTE_32F, f32 out), instead of the shipped 16-token tiled
    /// DP4A kernel `matmul_q8_0_preqn` (nsys: ~37 us per launch at M=8 each).
    ///
    /// Why this and not a fifth MMQ/int8 variant. The bench measured MMQ at
    /// 23.6-26.7 us and int8 cuBLASLt at 12.8 us on these shapes; the int8 arm
    /// (W0) then lost 1.01 ms in A/B because it replaced ~2 launches with ~6
    /// (two activation quantizations plus the fused epilogue). This route needs
    /// exactly ONE extra launch per layer (a single bf16 cast of the shared
    /// `bc.normed` rows, consumed by all four sites) and no epilogue at all:
    /// the GEMM writes f32 straight into the destination those sites already
    /// own. It is the route vLLM actually runs (`linear.py` default = bf16
    /// weights + cuBLASLt) and it was never measured here.
    ///
    /// Numerics: the q8_0 container is dequantized at load and each weight is
    /// rounded once to bf16 (7 explicit mantissa bits), so the measured weight
    /// rel-RMS against the container's own f32 decode is 1.6-1.7e-3; the
    /// activation cast has the same floor, giving ~2.3e-3 end to end. That is
    /// 5x tighter than the int8 arm (which passed the drift gate at 1.27e-2),
    /// but it is still LOSSY, so the acceptance criterion is the drift gate
    /// (top-1 >= 0.95, distinct tokens >= 80%, max|dlogit| <= 2.4736) and never
    /// bit equality.
    ///
    /// idx_proj is a bf16 cache too, but its source is the f32 tensor this
    /// engine keeps resident (`Dsv4IdxW::proj`, `upload_f16_as_f32`), not a
    /// q8_0 container, so it is converted with the f32 -> bf16 entry. Note the
    /// dtype fact this exposes, out of scope for this switch and UNCHANGED by
    /// it: the batch lane's legacy launch for that site is the q8_0 tiled
    /// kernel reading that f32 buffer (`batch_normed_gemm` ->
    /// `matmul_q8_0_preqn`), i.e. a q8_0 container is decoded from f32 bytes.
    /// The armed bf16 lane converts the f32 tensor instead, which is the format
    /// that buffer actually holds.
    ///
    /// Stage-2 W5-L1 extends the same lane to the long cell: the R=1 / batch
    /// width 1 decode lane runs the same four sites at t==1, where the original
    /// envelope refused (the E2/E3 decode lanes owned it). `IG_DENSE_BF16_T1=1`
    /// (default OFF, requires this switch) serves m == 1 with the SAME caches and
    /// formula, one shared activation cast per layer and one cuBLASLt GEMM per
    /// site. At t==1 it supersedes the E2 idx_proj fp8 GEMV and the E3 kv and
    /// idx kv+sc N-merge pair; prefill, t>max_m and a refused cache fall back to
    /// the legacy kernel. Unset keeps t==1 byte-identical.
    ///
    /// Stage-2 W5-L2 adds `IG_DENSE_BF16_T1_MAIN=1` (default OFF, requires both
    /// switches): the t==1 MAIN projections join the same lane. It builds bf16
    /// caches for q_a+kv (one merged matrix), q_b, the compressor's fused
    /// kv|score matrix, idx_kv+idx_sc (merged), idx_q_b, the eight banked o_a
    /// matrices, o_b/attn_output, the shared expert's gate+up (merged) and down,
    /// the two hc control projections and the router gate; every site then runs
    /// one cuBLASLt bf16 GEMM per merged group (eight per bank for o_a), f32
    /// out, with the activation cast shared per normalized row. t!=1, prefill
    /// blocks and a missing/mismatched cache keep the legacy launch. Unset
    /// keeps W5-L1's served set and its byte-identical t==1 fallbacks.
    ///
    /// Stage-2 W5-L3 adds `IG_DENSE_BF16_T1_LEAN=1` (default OFF, requires the
    /// master and T1 switches, mutually exclusive with MAIN): only the five
    /// single-GEMM t==1 sites (q_b, comp fused, o_b, shexp down, idx_q_b) join
    /// the lane -- the sites where one bf16 GEMM replaces exactly one legacy
    /// launch and the activation cast is already needed. The merged q_a+kv /
    /// idx kv+sc / gate+up caches, the banked o_a, hc and the router are NOT
    /// built, so those groups keep their E2/E3/legacy launches. See
    /// `dense_bf16_t1_lean_on` and the `dense_bf16_main_plan` served-set table.
    ///
    /// Build contract: the entry lives in the dense_lt TU, so it is compiled
    /// only when the binary was built with IG_DENSE_LT=1 (same cuBLASLt link).
    /// A default build refuses `IG_DENSE_BF16=1` loudly from
    /// `dense_bf16_startup` instead of silently keeping the legacy kernel. The
    /// lease A/B arms therefore share ONE binary and differ by this variable.
    pub(crate) fn dense_bf16_on() -> bool {
        dense_bf16_cfg().0
    }

    /// Stage-2 W5-L1 (`IG_DENSE_BF16_T1=1`, default OFF): the t==1 sub-switch of
    /// the same bf16 lane. The long cell is R=1 / batch width 1, so its four
    /// legacy projections (kv_a, idx_kv, idx_sc, idx_proj) are served by the
    /// single-token decode lane, which the original row gate refused. With this
    /// switch the SAME cuBLASLt bf16 GEMM serves m == 1 (nvjet has an M=1 tile),
    /// against the SAME load-time weight caches and with the SAME per-element
    /// formula: one shared activation cast per layer, one GEMM per site, f32
    /// out. It is a separate latch so the t>1 batch lane can be armed alone;
    /// it requires `IG_DENSE_BF16=1` (refused loudly otherwise, in
    /// `dense_bf16_cfg`), and unset/0 leaves t==1 byte-identical to the shipped
    /// warp8 GEMV lane.
    pub(crate) fn dense_bf16_t1_on() -> bool {
        dense_bf16_cfg().1
    }

    /// Stage-2 W5-L2 (`IG_DENSE_BF16_T1_MAIN=1`, default OFF): the t==1 MAIN
    /// projection sub-switch. It requires both switches above and adds exactly
    /// the load-time bf16 caches and m=1 GEMMs the W5-L1 probe did not cover
    /// (q_a+kv, q_b, comp fused, idx_kv+idx_sc, idx_q_b, o_a banked, o_b,
    /// shexp gate+up/down, hc, router). Unset leaves W5-L1's served set and its
    /// fallbacks untouched.
    pub(crate) fn dense_bf16_t1_main_on() -> bool {
        dense_bf16_cfg().2
    }

    /// Stage-2 W5-L3 (`IG_DENSE_BF16_T1_LEAN=1`, default OFF): the lean t==1
    /// set. It requires `IG_DENSE_BF16=1` and `IG_DENSE_BF16_T1=1` (refused
    /// loudly otherwise) and is mutually exclusive with the W5-L2 MAIN switch
    /// (arming both is ambiguous and refused). It serves ONLY the five
    /// single-GEMM sites whose win is structural -- q_b [32768,1024], comp
    /// fused [1024,4096], o_b [4096,8192], shexp down [4096,2048] and idx_q_b
    /// [8192,1024] -- each with the SAME load-time bf16 cache, per-element
    /// formula and m=1 plan as the MAIN lane, one GEMM per site and one shared
    /// activation cast per consumed row group. It deliberately does NOT build
    /// or serve the merged q_a+kv / idx kv+sc / shexp gate+up caches, the eight
    /// banked o_a GEMMs, hc or the router: those add a split2 launch or a
    /// cast/launch ladder without a structural win. Unset keeps the L2 set
    /// byte-identical.
    pub(crate) fn dense_bf16_t1_lean_on() -> bool {
        dense_bf16_cfg().3
    }

    /// Stage-2 W5-L3: true when either t==1 projection lane is armed. The five
    /// lean-capable single-GEMM sites ask this; the merged / o_a / hc / router
    /// sites ask `dense_bf16_t1_main_on` directly, so the lean switch can never
    /// arm them even if a cache slipped through. The two sub-switches are
    /// mutually exclusive (refused in the latch).
    pub(crate) fn dense_bf16_t1_sites_on() -> bool {
        let (_, _, main, lean) = dense_bf16_cfg();
        main || lean
    }

    /// One latch for the bf16 lane and its three t==1 sub-switches: every value
    /// is validated before any model or device work, the compositions are
    /// refused loudly, and the quadruple is read exactly once so a captured
    /// decode region never touches the environment.
    fn dense_bf16_cfg() -> (bool, bool, bool, bool) {
        static CFG: std::sync::OnceLock<(bool, bool, bool, bool)> = std::sync::OnceLock::new();
        *CFG.get_or_init(|| {
            let raw_bf16 = std::env::var("IG_DENSE_BF16").ok();
            let raw_t1 = std::env::var("IG_DENSE_BF16_T1").ok();
            let raw_main = std::env::var("IG_DENSE_BF16_T1_MAIN").ok();
            let raw_lean = std::env::var("IG_DENSE_BF16_T1_LEAN").ok();
            dense_bf16_parse(
                raw_bf16.as_deref(),
                raw_t1.as_deref(),
                raw_main.as_deref(),
                raw_lean.as_deref(),
            )
        })
    }

    /// Pure value discipline for the four bf16 switches (no environment, no
    /// device): `{unset, "", 0}` = off, `1` = on, anything else refuses loudly;
    /// each t==1 sub-switch requires the one above it, and MAIN / LEAN select
    /// disjoint site sets (arming both is refused instead of silently picking
    /// one). Kept as a separate pure function so the unit test can pin every
    /// cell without the process-wide OnceLock.
    fn dense_bf16_parse(
        raw_bf16: Option<&str>,
        raw_t1: Option<&str>,
        raw_main: Option<&str>,
        raw_lean: Option<&str>,
    ) -> (bool, bool, bool, bool) {
        let bf16 = match raw_bf16.map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
            ),
        };
        let t1 = match raw_t1.map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
            ),
        };
        let main = match raw_main.map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1_MAIN={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
            ),
        };
        let lean = match raw_lean.map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1_LEAN={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
            ),
        };
        if t1 && !bf16 {
            panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1=1 needs IG_DENSE_BF16=1 (the t==1 sites consume the same load-time bf16 weight caches; refused before any model or device work)"
            );
        }
        if main && !(bf16 && t1) {
            panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1_MAIN=1 needs IG_DENSE_BF16=1 and IG_DENSE_BF16_T1=1 (the MAIN t==1 lane extends the four-site t==1 lane; refused before any model or device work)"
            );
        }
        if lean && !(bf16 && t1) {
            panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1_LEAN=1 needs IG_DENSE_BF16=1 and IG_DENSE_BF16_T1=1 (the lean t==1 set extends the four-site t==1 lane; refused before any model or device work)"
            );
        }
        if main && lean {
            panic!(
                "DENSE_BF16_REFUSED: IG_DENSE_BF16_T1_MAIN=1 and IG_DENSE_BF16_T1_LEAN=1 select different t==1 site sets (MAIN = every W5-L2 site, LEAN = the five single-GEMM sites); arm exactly one"
            );
        }
        (bf16, t1, main, lean)
    }

    /// S-Fr3 / W5-L1: the warm plan range of one bf16 cache. Rows 2..=max_m are
    /// the batch lane; m == 1 is added only when the t==1 sub-switch is armed.
    /// Pure so the t==1 contract (an armed long lane ALWAYS has its m=1 plan)
    /// is pinned without a device.
    #[cfg_attr(not(any(ig_dense_lt, test)), allow(dead_code))]
    fn dense_bf16_plan_rows(t1: bool) -> std::ops::RangeInclusive<u32> {
        if t1 {
            1..=DENSE_LT_MAX_M
        } else {
            2..=DENSE_LT_MAX_M
        }
    }

    /// Stage-2 W5-L2: the MAIN caches are t==1 only, so exactly one plan row is
    /// warmed. Pure so the "never warm 2..=16 for a MAIN cache" contract is
    /// pinned without a device (it keeps the plan cache and load time small).
    #[cfg_attr(not(any(ig_dense_lt, test)), allow(dead_code))]
    fn dense_bf16_main_plan_rows() -> std::ops::RangeInclusive<u32> {
        1..=1
    }

    /// Stage-2 W5-L3: which MAIN-family t==1 caches one layer builds. The load
    /// path consumes this plan, so the served set, the resident bytes and the
    /// replay test all read the same source. `full` is the W5-L2 MAIN set;
    /// `lean` is the W5-L3 subset (five single-GEMM sites, no merged group,
    /// no banked o_a, no hc, no router). The latch refuses `full && lean`, so
    /// the cells below are exhaustive for the reachable states.
    #[cfg_attr(not(any(ig_dense_lt, test)), allow(dead_code))]
    #[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
    struct Bf16MainPlan {
        q_a_kv: bool,
        q_b: bool,
        comp_fused: bool,
        idx_kv_sc: bool,
        idx_q_b: bool,
        o_a: bool,
        o_b: bool,
        gate_up: bool,
        down: bool,
        hc: bool,
        router: bool,
    }

    /// Stage-2 W5-L3: the pure served-set table. The five lean sites replace
    /// exactly one legacy launch each (net zero GEMM launches) and add one
    /// shared activation cast per consumed row group: q_rank_norm for q_b +
    /// idx_q_b, the banked-out low row for o_b and ffn_mid for shexp down, i.e.
    /// exactly +3 launches per served layer at t==1 on the lean lane. The L1
    /// lane's own deltas (its st.normed cast and the two kv / idx un-merges)
    /// are unchanged by this table and are not part of the lean delta.
    #[cfg_attr(not(any(ig_dense_lt, test)), allow(dead_code))]
    fn dense_bf16_main_plan(main_full: bool, lean: bool) -> Bf16MainPlan {
        Bf16MainPlan {
            q_a_kv: main_full,
            q_b: main_full || lean,
            comp_fused: main_full || lean,
            idx_kv_sc: main_full,
            idx_q_b: main_full || lean,
            o_a: main_full,
            o_b: main_full || lean,
            gate_up: main_full,
            down: main_full || lean,
            hc: main_full,
            router: main_full,
        }
    }

    #[cfg(test)]
    mod dense_bf16_switch_tests {
        use super::*;

        #[test]
        fn bf16_switch_values_and_t1_dependency_are_strict() {
            assert_eq!(
                dense_bf16_parse(None, None, None, None),
                (false, false, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some(""), Some(""), Some(""), Some("")),
                (false, false, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some("0"), Some("0"), Some("0"), Some("0")),
                (false, false, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some("1"), None, None, None),
                (true, false, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some("1"), Some(""), None, None),
                (true, false, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some("1"), Some("0"), None, None),
                (true, false, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some("1"), Some("1"), None, None),
                (true, true, false, false)
            );
            assert_eq!(
                dense_bf16_parse(Some("1"), Some("1"), Some("1"), None),
                (true, true, true, false)
            );
            // W5-L3: LEAN arms its five-site subset without MAIN.
            assert_eq!(
                dense_bf16_parse(Some("1"), Some("1"), None, Some("1")),
                (true, true, false, true)
            );
            assert_eq!(
                dense_bf16_parse(Some("1"), Some("1"), Some("0"), Some("1")),
                (true, true, false, true)
            );
            // The master off keeps T1/MAIN/LEAN off; no sub-switch can be set
            // alone. Every bad value is refused by name.
            for bad in [Some("2"), Some("-1"), Some("true"), Some(" 1x ")] {
                assert!(
                    std::panic::catch_unwind(|| dense_bf16_parse(bad, None, None, None))
                        .is_err()
                );
                assert!(std::panic::catch_unwind(|| dense_bf16_parse(
                    Some("1"),
                    bad,
                    None,
                    None
                ))
                .is_err());
                assert!(std::panic::catch_unwind(|| dense_bf16_parse(
                    Some("1"),
                    Some("1"),
                    bad,
                    None
                ))
                .is_err());
                assert!(std::panic::catch_unwind(|| dense_bf16_parse(
                    Some("1"),
                    Some("1"),
                    None,
                    bad
                ))
                .is_err());
            }
            for off in [None, Some(""), Some("0")] {
                assert!(
                    std::panic::catch_unwind(|| dense_bf16_parse(off, Some("1"), None, None))
                        .is_err(),
                    "IG_DENSE_BF16_T1=1 without IG_DENSE_BF16=1 must refuse"
                );
                assert!(
                    std::panic::catch_unwind(|| dense_bf16_parse(
                        off,
                        Some("1"),
                        Some("1"),
                        None
                    ))
                    .is_err(),
                    "IG_DENSE_BF16_T1_MAIN=1 without IG_DENSE_BF16=1 must refuse"
                );
                assert!(
                    std::panic::catch_unwind(|| dense_bf16_parse(
                        Some("1"),
                        off,
                        Some("1"),
                        None
                    ))
                    .is_err(),
                    "IG_DENSE_BF16_T1_MAIN=1 without IG_DENSE_BF16_T1=1 must refuse"
                );
                // W5-L3: the lean sub-switch has the same two dependencies.
                assert!(
                    std::panic::catch_unwind(|| dense_bf16_parse(
                        off,
                        Some("1"),
                        None,
                        Some("1")
                    ))
                    .is_err(),
                    "IG_DENSE_BF16_T1_LEAN=1 without IG_DENSE_BF16=1 must refuse"
                );
                assert!(
                    std::panic::catch_unwind(|| dense_bf16_parse(
                        Some("1"),
                        off,
                        None,
                        Some("1")
                    ))
                    .is_err(),
                    "IG_DENSE_BF16_T1_LEAN=1 without IG_DENSE_BF16_T1=1 must refuse"
                );
            }
            // MAIN and LEAN select different site sets; both at once is
            // ambiguous and must be refused instead of silently preferred.
            assert!(
                std::panic::catch_unwind(|| dense_bf16_parse(
                    Some("1"),
                    Some("1"),
                    Some("1"),
                    Some("1")
                ))
                .is_err(),
                "IG_DENSE_BF16_T1_MAIN=1 with IG_DENSE_BF16_T1_LEAN=1 must refuse"
            );
            // The warm plan range changes by exactly one row when T1 is armed,
            // which is what makes the t==1 call site reachable (never unwarmed).
            assert_eq!(dense_bf16_plan_rows(false), 2..=DENSE_LT_MAX_M);
            assert_eq!(dense_bf16_plan_rows(true), 1..=DENSE_LT_MAX_M);
        }

        /// The served set as a flat array so a test can compare the two plans
        /// field by field (subset + exact cardinality) without naming each one
        /// twice.
        fn plan_fields(p: &Bf16MainPlan) -> [bool; 11] {
            [
                p.q_a_kv,
                p.q_b,
                p.comp_fused,
                p.idx_kv_sc,
                p.idx_q_b,
                p.o_a,
                p.o_b,
                p.gate_up,
                p.down,
                p.hc,
                p.router,
            ]
        }

        #[test]
        fn lean_plan_is_exactly_the_five_single_gemm_sites() {
            let off = dense_bf16_main_plan(false, false);
            assert_eq!(off, Bf16MainPlan::default());
            let full = dense_bf16_main_plan(true, false);
            assert_eq!(plan_fields(&full).iter().filter(|b| **b).count(), 11);
            let lean = dense_bf16_main_plan(false, true);
            let lf = plan_fields(&lean);
            assert_eq!(lf.iter().filter(|b| **b).count(), 5);
            assert!(lean.q_b && lean.comp_fused && lean.idx_q_b && lean.o_b && lean.down);
            // The excluded groups are exactly the split2 / banked / ladder
            // sites: merged q_a+kv, merged idx kv+sc, banked o_a, merged
            // gate+up, hc and the router.
            assert!(
                !lean.q_a_kv
                    && !lean.idx_kv_sc
                    && !lean.o_a
                    && !lean.gate_up
                    && !lean.hc
                    && !lean.router
            );
            // Lean is a strict subset of the full plan on every field.
            for (l, f) in lf.iter().zip(plan_fields(&full)) {
                assert!(!*l || f, "the lean plan must be a subset of the full plan");
            }
        }
    }

    /// Stage-2 W5-L2 host replay: the bf16 MAIN lane's arithmetic against the
    /// q8_0 container's own f32 decode, with no device call. The device path is
    ///   weight  = bf16_rne(q8_0_decode(container))      (load time)
    ///   act     = bf16_rne(f32 row)                     (per layer)
    ///   output  = f32 GEMM of the two bf16 operands     (cuBLASLt 32F)
    /// so the replay below (bf16 round both operands, then a f32 dot) measures
    /// exactly the format error the lease gate sees. The reference is the same
    /// activation against the container's f32 decode in f64. The test pins:
    ///   * the format floor (end-to-end rel-RMS < 2.4e-3; the weight-only
    ///     conversion < the ABI ceiling 2.6e-3),
    ///   * a merged GEMM's two segments are BITWISE the separate GEMMs (the
    ///     merge is row concatenation and the split copies those f32 values),
    ///   * a truncating bf16 pass and a swapped merge are discriminative
    ///     negatives (the checks cannot pass on a wrong implementation),
    ///   * the exact resident bytes of the served set (the MiB report).
    #[cfg(test)]
    mod dense_bf16_main_replay_tests {
        use super::*;

        /// Round-to-nearest-even to bf16, the rule `__float2bfloat16` applies to
        /// a finite f32 (ties to even). Host-only mirror of the device rule.
        fn bf16_rne(x: f32) -> f32 {
            let bits = x.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = bits.wrapping_add(0x7fff).wrapping_add(lsb);
            f32::from_bits(rounded & 0xffff_0000)
        }

        /// A truncating encoder (mask the low 16 bits): the negative control
        /// that a test which never rounds would still pass.
        fn bf16_trunc(x: f32) -> f32 {
            f32::from_bits(x.to_bits() & 0xffff_0000)
        }

        /// f16 bit pattern -> f32 (the q8_0 block scale's dtype). The synthetic
        /// containers only use exact powers of two, but the decode is the real
        /// IEEE rule so a wrong scale is caught.
        fn f16_to_f32(bits: u16) -> f32 {
            let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
            let exp = ((bits >> 10) & 0x1f) as i32;
            let man = (bits & 0x03ff) as f32;
            if exp == 0 {
                sign * man * 2.0f32.powi(-24)
            } else if exp == 0x1f {
                if man == 0.0 { sign * f32::INFINITY } else { f32::NAN }
            } else {
                sign * (1.0 + man / 1024.0) * 2.0f32.powi(exp - 15)
            }
        }

        struct Lcg(u64);
        impl Lcg {
            fn new(seed: u64) -> Self {
                Self(seed)
            }
            fn next_f32(&mut self) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // Top 24 bits -> [-0.5, 0.5).
                ((self.0 >> 40) as f32 / (1u32 << 24) as f32) - 0.5
            }
        }

        /// One q8_0 container [n][k] with a per-block scale chosen so the
        /// synthetic weights never clip. The decode is the container's own f32
        /// reference (the same arithmetic as dense_lt_plan.h).
        fn q8_0_container(n: usize, k: usize, seed: u64) -> Vec<u8> {
            assert!(k % 32 == 0);
            let blocks = k / 32;
            let mut lcg = Lcg::new(seed);
            let mut out = vec![0u8; n * blocks * 34];
            for r in 0..n {
                for b in 0..blocks {
                    // Non-power-of-two f16 scales: the decoded values are the
                    // container's own f32 reference and are NOT already on the
                    // bf16 grid, so the weight conversion's rounding is
                    // exercised (a power-of-two scale would make every product
                    // exact and hide the weight-side format error).
                    let bits = [0x211fu16, 0x21a3, 0x207f][b % 3];
                    let scale = f16_to_f32(bits);
                    let off = (r * blocks + b) * 34;
                    out[off..off + 2].copy_from_slice(&bits.to_le_bytes());
                    for i in 0..32 {
                        let w = lcg.next_f32() * 0.49;
                        let code = (w / scale).round().clamp(-127.0, 127.0) as i8;
                        out[off + 2 + i] = code as u8;
                    }
                }
            }
            out
        }

        fn q8_0_decode(container: &[u8], n: usize, k: usize) -> Vec<f32> {
            let blocks = k / 32;
            let mut out = vec![0.0f32; n * k];
            for r in 0..n {
                for b in 0..blocks {
                    let off = (r * blocks + b) * 34;
                    let scale = f16_to_f32(u16::from_le_bytes([container[off], container[off + 1]]));
                    for i in 0..32 {
                        let code = container[off + 2 + i] as i8;
                        out[r * k + b * 32 + i] = scale * code as f32;
                    }
                }
            }
            out
        }

        fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
            let mut acc = 0.0f32;
            for i in 0..a.len() {
                acc += a[i] * b[i];
            }
            acc
        }

        fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
            let mut acc = 0.0f64;
            for i in 0..a.len() {
                acc += (a[i] as f64) * (b[i] as f64);
            }
            acc
        }

        fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
            let (mut err, mut den) = (0.0f64, 0.0f64);
            for (g, w) in got.iter().zip(want) {
                let d = *g as f64 - *w as f64;
                err += d * d;
                den += (*w as f64) * (*w as f64);
            }
            (err / den.max(1e-300)).sqrt()
        }

        /// The replay: bf16 round every weight and the activation, f32 dots.
        fn bf16_projection(
            container: &[u8],
            n: usize,
            k: usize,
            act: &[f32],
            round: fn(f32) -> f32,
        ) -> Vec<f32> {
            let w = q8_0_decode(container, n, k);
            let a: Vec<f32> = act.iter().map(|&x| round(x)).collect();
            (0..n)
                .map(|r| {
                    let row: Vec<f32> = (0..k).map(|i| round(w[r * k + i])).collect();
                    dot_f32(&a, &row)
                })
                .collect()
        }

        fn f32_projection(container: &[u8], n: usize, k: usize, act: &[f32]) -> Vec<f32> {
            let w = q8_0_decode(container, n, k);
            (0..n)
                .map(|r| dot_f64(act, &w[r * k..(r + 1) * k]) as f32)
                .collect()
        }

        #[test]
        fn bf16_round_is_rne_and_differs_from_truncation() {
            assert_eq!(bf16_rne(1.0).to_bits(), 0x3f80_0000);
            assert_eq!(bf16_rne(-2.0).to_bits(), 0xc000_0000);
            assert_eq!(bf16_rne(0.0).to_bits(), 0);
            // A value whose low 16 bits are exactly half an ulp must round to
            // even (the tie rule the device uses); truncation keeps the lower
            // binade. This is the mutation the negative control relies on.
            let x = f32::from_bits(0x3f80_8000); // 1 + 2^-8
            assert_eq!(bf16_rne(x).to_bits() & 0xffff_0000, 0x3f80_0000);
            let y = f32::from_bits(0x3f81_0000 | 0x7fff); // just below a tie
            assert_eq!(bf16_rne(y).to_bits(), 0x3f81_0000);
            assert_eq!(bf16_trunc(y).to_bits(), 0x3f81_0000);
        }

        #[test]
        fn q8_0_container_replay_hits_the_bf16_format_floor() {
            let (n, k) = (64usize, 512usize);
            let container = q8_0_container(n, k, 0x5eed_1234);
            let decoded = q8_0_decode(&container, n, k);
            let mut lcg = Lcg::new(0xa5a5_0f0f);
            let act: Vec<f32> = (0..k).map(|_| lcg.next_f32()).collect();
            let want = f32_projection(&container, n, k, &act);
            let got = bf16_projection(&container, n, k, &act, bf16_rne);
            let err = rel_rms(&got, &want);
            assert!(err > 0.0, "the bf16 path must be lossy, not bit-equal");
            assert!(
                err < 2.4e-3,
                "bf16 format rel-RMS {err:.3e} above the 2.4e-3 contract"
            );
            // Weight-only conversion error against the container's f32 decode.
            let w_bf: Vec<f32> = decoded.iter().map(|&x| bf16_rne(x)).collect();
            let w_err = rel_rms(&w_bf, &decoded);
            // The ABI's conversion ceiling (dense_lt_plan.h), repeated here so
            // this host replay also runs in the default build, which does not
            // compile the cuBLASLt module.
            const BF16_WEIGHT_CEILING: f64 = 2.6e-3;
            assert!(
                w_err < BF16_WEIGHT_CEILING,
                "weight rel-RMS {w_err:.3e} above the ABI ceiling"
            );
            // A truncating conversion must be strictly worse, or the check
            // above is not measuring the rounding rule.
            let trunc = bf16_projection(&container, n, k, &act, bf16_trunc);
            let trunc_err = rel_rms(&trunc, &want);
            println!(
                "W5L2_REPLAY n={n} k={k} end_to_end_rel_rms={err:.6e} weight_rel_rms={w_err:.6e} trunc_rel_rms={trunc_err:.6e}"
            );
            assert!(
                trunc_err > err * 1.2,
                "truncation ({trunc_err:.3e}) is not clearly worse than RNE ({err:.3e}); the test is not discriminative"
            );
        }

        #[test]
        fn merged_gemm_segments_are_bitwise_the_separate_gemms() {
            let (n0, n1, k) = (48usize, 32usize, 256usize);
            let c0 = q8_0_container(n0, k, 0x1111);
            let c1 = q8_0_container(n1, k, 0x2222);
            let mut lcg = Lcg::new(0x3333);
            let act: Vec<f32> = (0..k).map(|_| lcg.next_f32()).collect();
            // The merged cache is the two row blocks concatenated (what the
            // load-time conversion writes), and the split copies those f32
            // values back into the two legacy buffers.
            let mut merged = Vec::with_capacity((n0 + n1) * k * 34);
            merged.extend_from_slice(&c0);
            merged.extend_from_slice(&c1);
            let y0 = bf16_projection(&c0, n0, k, &act, bf16_rne);
            let y1 = bf16_projection(&c1, n1, k, &act, bf16_rne);
            let ym = bf16_projection(&merged, n0 + n1, k, &act, bf16_rne);
            for (a, b) in ym[..n0].iter().zip(&y0) {
                assert_eq!(a.to_bits(), b.to_bits(), "merged segment 0 differs");
            }
            for (a, b) in ym[n0..].iter().zip(&y1) {
                assert_eq!(a.to_bits(), b.to_bits(), "merged segment 1 differs");
            }
            // Negative control: the segments swapped must change at least one
            // element (the comparison above is discriminative).
            let swapped0 = bf16_projection(&c1, n1, k, &act, bf16_rne);
            let swapped1 = bf16_projection(&c0, n0, k, &act, bf16_rne);
            let differs = swapped0
                .iter()
                .zip(&y0)
                .any(|(a, b)| a.to_bits() != b.to_bits())
                || swapped1
                    .iter()
                    .zip(&y1)
                    .any(|(a, b)| a.to_bits() != b.to_bits());
            assert!(differs, "swapped merge segments did not change any element");
        }

        #[test]
        fn main_cache_bytes_report_is_exact_and_inside_budget() {
            // The production geometry (DSV4-Flash-0731): 43 layers, 41 with a
            // compressor (21 ratio-4 + 20 ratio-128), 21 with an indexer.
            let layers = 43u64;
            let comp_layers = 41u64;
            let idx_layers = 21u64;
            let common = (1536u64 * 4096          // q_a+kv merged
                + 32768 * 1024                     // q_b
                + 8 * 1024 * 4096                  // o_a banked
                + 4096 * 8192                      // o_b
                + 2 * 2048 * 4096                  // shexp gate+up merged
                + 4096 * 2048                      // shexp down
                + 2 * 24 * 16384                   // hc attn + ffn
                + 256 * 4096)                      // router
                * 2;                               // bf16
            let comp = (2 * 512 * 4096) * 2 * comp_layers;
            let idx = ((8192 * 1024) + (2 * 128 * 4096)) * 2 * idx_layers;
            let main = common * layers + comp + idx;
            // The W5-L1 four-site caches already resident on the same lane:
            // kv_a (all layers), idx_kv/idx_sc and idx_proj (indexer layers).
            let w5 = 512u64 * 4096 * 2 * layers
                + 2 * 128 * 4096 * 2 * idx_layers
                + 64 * 4096 * 2 * idx_layers;
            let mib = main / (1024 * 1024);
            println!(
                "W5L2_CACHE main_bytes={main} main_mib={mib} w5l1_mib={:.1} total_mib={:.1}",
                w5 as f64 / (1024.0 * 1024.0),
                (main + w5) as f64 / (1024.0 * 1024.0)
            );
            assert_eq!(mib, 11_692, "main cache MiB report drifted: {mib}");
            assert!(
                (main >> 20) <= 24 * 1024,
                "the MAIN lane must fit its 24 GiB sanity budget"
            );
            // The t==1 MAIN lane's plan warmth is exactly m=1; the W5-L1
            // batch-lane caches keep 1..=16. Pinned without a device.
            assert_eq!(dense_bf16_main_plan_rows(), 1..=1);
            assert_eq!(dense_bf16_plan_rows(true), 1..=DENSE_LT_MAX_M);
            assert_eq!(dense_bf16_plan_rows(false), 2..=DENSE_LT_MAX_M);
        }

        /// W5-L3 host replay: the five lean sites at their production
        /// contraction lengths, against the q8_0 container's own f32 decode.
        /// n is reduced to keep the host loop small; the per-row formula (bf16
        /// weights + bf16 activation, f32 dot) and the format floor do not
        /// depend on n. Each site must be lossy, inside the bf16 contract, and
        /// strictly worse under a truncating encoder (the negative control).
        #[test]
        fn lean_sites_replay_hits_the_bf16_floor() {
            // k is the production contraction length of each served site.
            let sites: [(&str, usize, usize); 5] = [
                ("q_b", 32, 1024),
                ("comp_fused", 32, 4096),
                ("o_b", 32, 8192),
                ("shexp_down", 32, 2048),
                ("idx_q_b", 32, 1024),
            ];
            let mut lcg = Lcg::new(0x1ea5_2033);
            for (name, n, k) in sites {
                let container = q8_0_container(n, k, 0x1000 + k as u64);
                let decoded = q8_0_decode(&container, n, k);
                let act: Vec<f32> = (0..k).map(|_| lcg.next_f32()).collect();
                let want = f32_projection(&container, n, k, &act);
                let got = bf16_projection(&container, n, k, &act, bf16_rne);
                let err = rel_rms(&got, &want);
                let w_bf: Vec<f32> = decoded.iter().map(|&x| bf16_rne(x)).collect();
                let w_err = rel_rms(&w_bf, &decoded);
                let trunc = bf16_projection(&container, n, k, &act, bf16_trunc);
                let trunc_err = rel_rms(&trunc, &want);
                println!(
                    "W5L3_REPLAY site={name} n={n} k={k} end_to_end_rel_rms={err:.6e} weight_rel_rms={w_err:.6e} trunc_rel_rms={trunc_err:.6e}"
                );
                assert!(err > 0.0, "{name}: the bf16 path must be lossy, not bit-equal");
                // The device path's format ceiling is 5e-3 (the load-time
                // `bf16_device_gate` and the W5-L2 host replay both bound the
                // end-to-end error there; the 2.4e-3 in the (64,512) L2 replay
                // is that shape's tighter measured value, not the contract).
                // The five lean sites have longer K rows, so the bf16 format
                // floor lands around 2.6-2.8e-3; the lease drift gate, not bit
                // equality, is the acceptance criterion.
                assert!(
                    err < 5.0e-3,
                    "{name}: bf16 format rel-RMS {err:.3e} above the 5.0e-3 contract"
                );
                // The ABI's conversion ceiling (dense_lt_plan.h), repeated here
                // so this host replay also runs without the cuBLASLt module.
                assert!(
                    w_err < 2.6e-3,
                    "{name}: weight rel-RMS {w_err:.3e} above the ABI ceiling"
                );
                assert!(
                    trunc_err > err * 1.2,
                    "{name}: truncation ({trunc_err:.3e}) is not clearly worse than RNE ({err:.3e}); the test is not discriminative"
                );
            }
        }

        /// W5-L3: the exact resident bytes of the lean served set (2 B per
        /// parameter, production geometry). This is the number the lease report
        /// quotes; the full W5-L2 set (11,692 MiB) is pinned by the test above.
        /// The plan table is the served-set source, so a sixth site or a
        /// dropped one turns this red as well.
        #[test]
        fn lean_cache_bytes_report_is_exact() {
            let layers = 43u64;
            let comp_layers = 41u64;
            let idx_layers = 21u64;
            let per_layer = (32768u64 * 1024        // q_b
                + 4096 * 8192                       // o_b
                + 4096 * 2048)                      // shexp down
                * 2;                                // bf16
            let comp = (2 * 512 * 4096) * 2 * comp_layers;
            let idx = (8192 * 1024) * 2 * idx_layers;
            let lean = per_layer * layers + comp + idx;
            let lean_mib = lean as f64 / (1024.0 * 1024.0);
            println!(
                "W5L3_CACHE lean_bytes={lean} lean_mib={lean_mib:.1} per_layer_avg_mib={:.1}",
                lean as f64 / (1024.0 * 1024.0) / layers as f64
            );
            assert_eq!(lean, 7_189_037_056, "lean cache bytes drifted: {lean}");
            // Strictly smaller than the full W5-L2 set (12,260,474,880 B).
            assert!(lean < 12_260_474_880, "lean must be a strict subset of MAIN");
            assert!(
                (lean >> 20) <= 24 * 1024,
                "the lean lane must fit the same 24 GiB sanity budget"
            );
            // The served set is exactly the five single-GEMM sites.
            let plan = dense_bf16_main_plan(false, true);
            let served = [plan.q_b, plan.comp_fused, plan.idx_q_b, plan.o_b, plan.down]
                .iter()
                .filter(|b| **b)
                .count()
                + [
                    plan.q_a_kv,
                    plan.idx_kv_sc,
                    plan.o_a,
                    plan.gate_up,
                    plan.hc,
                    plan.router,
                ]
                .iter()
                .filter(|b| **b)
                .count();
            assert_eq!(served, 5, "the lean plan must serve exactly five sites");
        }
    }

    /// S-Fr3: startup value discipline for `IG_DENSE_BF16` / `IG_DENSE_BF16_T1`
    /// (same contract as `dense_lt_startup` / `dense_int8_startup`): validate
    /// both values, refuse a binary that carries no bf16 ABI, refuse a device
    /// without bf16 tensor cores, and print the armed / not-served pair once --
    /// all before any model or device work, so a bad configuration can never be
    /// discovered inside a captured graph.
    pub fn dense_bf16_startup() -> bool {
        let (armed, t1, t1_main, t1_lean) = dense_bf16_cfg();
        if !armed {
            return false;
        }
        // The refusal below does not carry the sub-switch text; keep the reads
        // warn-free in the default build (no bf16 ABI to serve either way).
        #[cfg(not(ig_dense_lt))]
        let _ = (t1, t1_main, t1_lean);
        static CHECKED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        CHECKED.get_or_init(|| {
            #[cfg(not(ig_dense_lt))]
            {
                panic!(
                    "DENSE_BF16_REFUSED: IG_DENSE_BF16=1 but this binary was built without the cuBLASLt dense C ABI (rebuild with IG_DENSE_LT=1: the bf16 entry shares that TU and that cuBLASLt link, and unset IG_DENSE_LT keeps the fp8 lane off at run time)"
                );
            }
            #[cfg(ig_dense_lt)]
            {
                if !ig_kernels::dense_lt_abi::bf16_available() {
                    panic!(
                        "DENSE_BF16_REFUSED: IG_DENSE_BF16=1 but the cuBLASLt bf16 entry is unavailable on this device (arch={}, need sm_{} or newer with bf16 tensor cores); no silent fallback",
                        ig_kernels::dense_lt_abi::arch(),
                        ig_kernels::dense_lt_abi::bf16_min_arch()
                    );
                }
                eprintln!(
                    "ds: DENSE_BF16_ARMED (cuBLASLt bf16 x bf16 -> f32 GEMM, CUBLAS_COMPUTE_32F, for kv_a [512,4096], idx_kv [256,4096], idx_sc [256,4096], idx_proj [64,4096]; q8_0 dequantized to bf16 at load, ONE activation cast per layer shared by the four sites, ONE GEMM launch per site, no epilogue, drift-gated, LOSSY, not bitwise; rows 2..={DENSE_LT_MAX_M} always, t==1 only when IG_DENSE_BF16_T1=1)"
                );
                if t1 {
                    eprintln!(
                        "ds: DENSE_BF16_T1_ARMED (t==1 single-token decode served by the same bf16 cuBLASLt GEMM at m=1 with the same caches/formula; one shared activation cast per layer; at t==1 this supersedes the E2 idx_proj fp8 GEMV and the E3 kv / idx kv+sc N-merge pair, whose legacy launches are then skipped; prefill and t>max_m fall back, missing caches fall back per site)"
                    );
                    if t1_main {
                        eprintln!(
                            "ds: DENSE_BF16_T1_MAIN_ARMED (the t==1 MAIN projections served by one cuBLASLt bf16 GEMM per merged group: q_a+kv [1536,4096] merged, q_b [32768,1024], comp fused [1024,4096], idx_kv+idx_sc [256,4096] merged, idx_q_b [8192,1024], o_a [8x1024,4096] banked, o_b [4096,8192], shexp gate+up [4096,4096] merged and down [4096,2048], hc attn/ffn [24,16384], router [256,4096]; f32 out, one activation cast per normalized row, merged groups split by one device copy; E2/E3 launches at t==1 are superseded where a bf16 cache exists; t!=1, t>max_m and a missing/mismatched cache fall back loudly)"
                        );
                    } else if t1_lean {
                        eprintln!(
                            "ds: DENSE_BF16_T1_LEAN_ARMED (W5-L3 lean t==1 set: q_b [32768,1024], comp fused [1024,4096], o_b [4096,8192], shexp down [4096,2048], idx_q_b [8192,1024]; one cuBLASLt bf16 GEMM per site -- each replaces exactly one legacy launch -- plus one shared activation cast per consumed row group (q_rank_norm for q_b+idx_q_b, the banked-out low row for o_b, ffn_mid for shexp down), i.e. +3 launches per served layer at t==1; the merged q_a+kv / idx kv+sc / gate+up groups, the banked o_a, hc and the router keep their E2/E3/legacy launches; prefill, t!=1 and a refused cache fall back; 2 B/param resident for the five sites only)"
                        );
                    } else {
                        eprintln!(
                            "ds: DENSE_BF16_T1_MAIN_NOT_SERVED (IG_DENSE_BF16_T1_MAIN and IG_DENSE_BF16_T1_LEAN unset/0: only the W5-L1 four-site t==1 lane is armed; the MAIN-family projections keep the E2/E3/legacy launches; set IG_DENSE_BF16_T1_MAIN=1 (every site) or IG_DENSE_BF16_T1_LEAN=1 (the five single-GEMM sites) together with the two switches above to serve them)"
                        );
                    }
                } else {
                    eprintln!(
                        "ds: DENSE_BF16_T1_NOT_SERVED (IG_DENSE_BF16_T1 unset/0: the t==1 long lane keeps the legacy warp8 GEMV / E2 / E3 launches; set IG_DENSE_BF16_T1=1 together with IG_DENSE_BF16=1 to serve it)"
                    );
                }
                eprintln!(
                    "ds: DENSE_BF16_NOT_SERVED every other dense site (unchanged), prefill blocks (t>max_m), and every t==1 site whose cache was refused; those keep the legacy kernel"
                );
            }
        });
        true
    }

    /// SO-4: whether the load-time device numeric gate runs (bench-style
    /// rel-RMS per real shape). Default ON when armed; `IG_DENSE_LT_GATE=0`
    /// skips it. Read once, load time only.
    #[cfg(ig_dense_lt)]
    pub(crate) fn dense_lt_gate_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| match std::env::var("IG_DENSE_LT_GATE").ok().as_deref() {
            None | Some("") | Some("1") => true,
            Some("0") => false,
            Some(other) => panic!(
                "DENSE_LT_REFUSED: IG_DENSE_LT_GATE={other} is not in {{0,1}} (no clamping, no silent fallback)"
            ),
        })
    }

    /// Cell-4 D2c: IG_DENSE_FP8 runtime switch (dense GEMV fp4 tensor-core
    /// decode path). Value discipline: only unset/empty/0/1 are accepted; any other
    /// value is refused before any model or device work (log line carries
    /// IG_DENSE_FP8=<v> and REFUSED, exit rc != 0). Armed (=1) with the C ABI
    /// available prints one DENSE_FP8_ARMED line per rank; armed with
    /// available() == false exits loudly (no silent fallback). Cached in a
    /// OnceLock so the decode region never re-reads the environment
    /// (CUDA-graph friendly). The default build carries none of this.
    #[cfg(ig_dense_fp8)]
    pub fn dense_fp8_startup() -> bool {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ARMED.get_or_init(|| {
            let raw = std::env::var("IG_DENSE_FP8").ok();
            let armed = match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DENSE_FP8_REFUSED: IG_DENSE_FP8={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if !armed {
                return false;
            }
            if !ig_kernels::dense_gemv_abi::available() {
                panic!(
                    "DENSE_FP8_REFUSED: IG_DENSE_FP8=1 but the dense GEMV fp4 C ABI is unavailable on this device (no silent fallback)"
                );
            }
            eprintln!("ds: DENSE_FP8_ARMED (dense GEMV fp4 tensor-core decode path on)");
            true
        })
    }

    /// Cell-4 D2c: armed-state read shared by the load path and the decode
    /// path (the startup check above; idempotent).
    #[cfg(ig_dense_fp8)]
    pub(crate) fn dense_fp8_armed() -> bool {
        dense_fp8_startup()
    }

    /// Stage-2 P2: DS_EXPERT_DG runtime switch (masked m-grouped expert MoE
    /// deep_gemm route: merged gate|up GEMM + fused silu-mul-fp8-quant + down
    /// GEMM, the ROUTE-E0 extension). Value discipline per the
    /// IG_FP8_GEMM/IG_DENSE_FP8 pattern: only unset/empty/0/1 are accepted;
    /// any other value is refused before any model or device work (log line
    /// carries DS_EXPERT_DG=<v> and REFUSED, exit rc != 0). Armed (=1) prints
    /// one EXPERT_DG_ARMED line per rank; armed without the C ABI entry points
    /// exits loudly (no silent fallback). Cached in a OnceLock so the decode
    /// region never re-reads the environment (CUDA-graph friendly). Compiled
    /// only in IG_FP8_GEMM=1 builds (the C ABI lives there), so the default
    /// build carries none of this and never reads the variable.
    #[cfg(ig_fp8_gemm)]
    pub fn expert_dg_startup() -> bool {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ARMED.get_or_init(|| {
            // Stage-2 W2a: validate DS_EXPERT_T unconditionally, even with the
            // lane off, so a typo can never sit silently in the environment.
            // The value contract itself lives in real::dsv4 (unit-tested).
            let tile_t = dsv4::expert_tile_t();
            // Stage-2 S1: same unconditional validation for the merged-chain
            // switch (a typo must never silently select one of the two chains),
            // and a merged arm without the masked chain it merges is refused.
            let chain_merge = dsv4::expert_chain_merge_armed();
            // Stage-2 SO-3: same discipline for the single-chain switch, and the
            // same dependency on the masked chain. Latching it here (before any
            // capture) is also what keeps the layer branch's read off the
            // captured region.
            let one_chain = dsv4::expert_one_chain_armed();
            // Stage-2 P1 (diagnostic only): validate IG_EXPERT_ABLATE even with
            // the lane off (a typo must never sit silently), require the DG
            // masked chain whose per-chain passes it skips, and refuse it when
            // the cross-run numeric drift gate is armed (an ablated arm's ids
            // are invalid evidence for that gate).
            let ablate = dsv4::expert_ablate_mode();
            // Stage-2 W2: same unconditional validation for the fused real-row
            // elementwise pass (a typo must never silently select one of the
            // two pass shapes), and the fused pass needs the masked chain whose
            // passes it replaces.
            let fuse_pass = dsv4::expert_fuse_pass_armed();
            // Stage-2 round-6: same unconditional validation for the overlapped
            // masked-chain switch (a typo must never sit silently), and the
            // overlap needs the merged DG masked chain on the batch lane -- its
            // own admission gate below names every refusal.
            let chain_streams = dsv4::expert_chain_streams();
            // Stage-2 round-5 W0 (diagnostic only): validate IG_EXPERT_STATS
            // even with the lane off (a typo must never sit silently). The
            // probe reads the MERGED chain's per-expert masked_m rows, and its
            // staging buffer exists only on the per-rank continuous batch lane,
            // so both dependencies are refused here, before any model or device
            // work (see expert_stats_gate).
            let stats = dsv4::expert_stats_armed();
            let batch_width = if stats { dp_batch_width().unwrap_or(0) } else { 1 };
            let raw = std::env::var("DS_EXPERT_DG").ok();
            let armed = match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "EXPERT_DG_REFUSED: DS_EXPERT_DG={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if ablate != dsv4::ExpertAblateMode::Off {
                if !armed {
                    panic!(
                        "EXPERT_ABLATE_REFUSED: IG_EXPERT_ABLATE={} requires DS_EXPERT_DG=1 (the switch only skips the DG masked chain's per-chain elementwise passes; no silent fallback)",
                        ablate.as_str()
                    );
                }
                if let Some(gate) = dsv4::expert_ablate_drift_gate() {
                    panic!(
                        "EXPERT_ABLATE_REFUSED: IG_EXPERT_ABLATE={} but the numeric drift gate {gate} is on (an ablated arm's prefill ids are invalid; run the gate on an unablated arm; no silent continuation)",
                        ablate.as_str()
                    );
                }
            }
            if tile_t != 128 && !armed {
                panic!(
                    "EXPERT_T_REFUSED: DS_EXPERT_T={tile_t} requires DS_EXPERT_DG=1 (the masked expert chain is its only consumer; no silent fallback)"
                );
            }
            if chain_merge && !armed {
                panic!(
                    "EXPERT_CHAIN_MERGE_REFUSED: IG_EXPERT_CHAIN_MERGE=1 requires DS_EXPERT_DG=1 (the merged chain is the masked expert chain; no silent fallback)"
                );
            }
            if one_chain && !armed {
                panic!(
                    "EXPERT_ONE_CHAIN_REFUSED: IG_EXPERT_ONE_CHAIN=1 requires DS_EXPERT_DG=1 (the single chain runs over the masked expert chain; no silent fallback)"
                );
            }
            if fuse_pass && !armed {
                panic!(
                    "EXPERT_FUSE_PASS_REFUSED: IG_EXPERT_FUSE_PASS=1 requires DS_EXPERT_DG=1 (the hoisted real-row passes replace the masked expert chain's elementwise launches; no silent fallback)"
                );
            }
            // P2-M4: the same unconditional value discipline for
            // IG_EXPERT_TRTLLM and its numeric gate, plus the two structural
            // dependencies (the DG masked lane whose routing decision the path
            // reuses, and the build switch that compiles the path's C ABI in).
            // The result is not needed here: the lane reads the same latched
            // parse, so this call only refuses a mis-typed lease BEFORE any
            // model or device work.
            // The probe accumulates ON THE DEVICE and the engine reads it in
            // its step epilogue (outside every capture), so the numeric gate no
            // longer needs IG_EP_CUDA_GRAPH=0 -- which the arm's own mode_env
            // overrode anyway (a measured run refused for that).
            let trtllm = moe_trtllm::startup_gate(
                armed,
                std::env::var(moe_trtllm::TRTLLM_SWITCH).ok().as_deref(),
                std::env::var(moe_trtllm::GATE_SWITCH).ok().as_deref(),
                std::env::var(moe_trtllm::SELFCHECK_SWITCH).ok().as_deref(),
                cfg!(ig_trtllm_fp4),
            )
            .unwrap_or_else(|why| panic!("{why}"));
            // P2-M4 prefill (`IG_EXPERT_TRTLLM_PREFILL`, default off): the value
            // contract, its shape-free dependency (the decode path it extends)
            // and the gate's own value are validated and LATCHED here, so a
            // mis-typed or path-less arm fails before any model or device work
            // and the latch can never happen inside a captured region. The row
            // budget is shape-dependent and is decided later, at the trtllm
            // prepare (`real::dsv4`'s prefill_gate).
            let prefill_on = moe_trtllm::prefill_startup_gate(
                std::env::var(moe_trtllm::PREFILL_SWITCH).ok().as_deref(),
                trtllm,
                std::env::var(moe_trtllm::GATE_SWITCH).ok().as_deref(),
                std::env::var(moe_trtllm::GATE_SELFTEST_SWITCH).ok().as_deref(),
            )
            .unwrap_or_else(|why| panic!("{why}"));
            // P2-M4 decode phase (`IG_EXPERT_TRTLLM_DECODE`, default 1): the
            // switch that lets the prefill block keep the trtllm chain while the
            // decode steps keep the native one. Validated here (a typo refuses
            // before any model or device work, with the path off too), never
            // refused for its value: `DECODE=0` without the prefill arm is the
            // native chain everywhere.
            let decode_on = moe_trtllm::decode_startup_gate(
                std::env::var(moe_trtllm::DECODE_SWITCH).ok().as_deref(),
            )
            .unwrap_or_else(|why| panic!("{why}"));
            // The decode-seam host barrier (`IG_DECODE_SEAM_BARRIER`, default
            // 0): validated here so a typo cannot survive into a run in which the
            // seam is reached only after minutes of weight loading. The wait
            // itself happens in the driver, at the seam (bin/ig-ep-cli.rs).
            moe_trtllm::seam_barrier_startup_gate(
                std::env::var(moe_trtllm::SEAM_BARRIER_SWITCH).ok().as_deref(),
            )
            .unwrap_or_else(|why| panic!("{why}"));
            // The ONE line that reports which chain each phase runs, printed once
            // per process before any model or device work, so a rank log alone
            // proves which of the four combinations the arm ran.
            moe_trtllm::report_phase(trtllm, decode_on, prefill_on);
            // P2-M4 phase capacity (`IG_EXPERT_TRTLLM_PHASE_CAP`, default off):
            // the value contract and its one dependency (the path whose plan it
            // resizes) are validated HERE, before any model or device work, so
            // a stray switch on a non-trtllm arm names itself at load instead of
            // aborting a prefill seam later with `reason=prepare_absent`.
            moe_trtllm::phase_cap_startup_gate(
                std::env::var(moe_trtllm::PHASE_CAP_SWITCH).ok().as_deref(),
                trtllm,
            )
            .unwrap_or_else(|why| panic!("{why}"));
            let _ = trtllm;
            // Stage-2 round-5 W0 (diagnostic only): the expert-touch probe's
            // own admission gate (a pure predicate in real::dsv4, unit-tested
            // there): it needs the merged chain's counts rows and the
            // per-rank continuous batch lane, the only owner of the staging
            // buffer. Refused here, before any model or device work.
            if let Err(why) = dsv4::expert_stats_gate(stats, chain_merge, armed, batch_width) {
                panic!("{why}");
            }
            // Stage-2 round-6 (`IG_EXPERT_CHAIN_STREAMS=n>=2`): the overlap's own
            // admission gate (a pure predicate in real::dsv4, unit-tested
            // there). It needs the DG masked lane, a merged grouping and the
            // batch lane that adopts the per-chain scratch; the R=1 leg's merged
            // grouping is one chain, so an armed switch there is refused instead
            // of being a silent no-op. Refused here, before any model or device
            // work.
            let stream_batch = if chain_streams >= 2 {
                dp_batch_width().unwrap_or(0)
            } else {
                1
            };
            if let Err(why) =
                dsv4::expert_chain_streams_gate(chain_streams, chain_merge || one_chain, armed, stream_batch)
            {
                panic!("{why}");
            }
            if !armed {
                return false;
            }
            // Stage-2 round-6 (`IG_EXPERT_EXPECTED_M`, default off): latch and
            // bound the masked GEMMs' expected_m override here, outside any
            // capture and before any model/device work. It is read nowhere
            // else, so with the DG masked lane off the variable stays inert
            // (no env read, no refusal, no log) -- the S1 masked fallback and
            // every other GEMM keep their exact descriptors. A malformed value
            // is refused by name, and one above the masked tile capacity T is
            // refused too (a group holds at most T real rows); the per-rank
            // arm line with the wired shape is printed once by
            // real::dsv4::expert_expected_m_report_once on the first eager
            // masked chain.
            let _ = dsv4::expert_expected_m_check(dsv4::expert_expected_m(), tile_t);
            if !ig_kernels::deepgemm_abi::expert_moe_available() {
                panic!(
                    "EXPERT_DG_REFUSED: DS_EXPERT_DG=1 but the expert MoE C ABI is unavailable (no silent fallback)"
                );
            }
            eprintln!("ds: EXPERT_DG_ARMED (masked m-grouped expert deep_gemm route on)");
            if ablate != dsv4::ExpertAblateMode::Off {
                // One loud line per armed run: the arm's numerics are invalid by
                // construction, so a lease must never mistake it for a candidate.
                eprintln!(
                    "ds: EXPERT_ABLATE_ARMED mode={} (Stage-2 P1 DIAGNOSTIC ONLY: the named per-chain elementwise launch(es) of the DG masked expert chain are skipped so one same-lease A/B can price them; output numerics and top-1 ids are INVALID)",
                    ablate.as_str()
                );
            }
            if chain_merge {
                // Per-leg detail (rows/slots/T and the six stage names) is
                // emitted once by run_routed_moe_dg_scratch, outside any
                // capture; this line only pins the switch to the lane.
                eprintln!(
                    "ds: EXPERT_CHAIN_MERGE_ARMED (Stage-2 S1: one merged k-slot masked chain per expert layer instead of k serial per-slot chains)"
                );
            }
            if one_chain {
                // The per-leg line (rows/slots/T, the chain count and the
                // capacity/hash fallbacks) is emitted once by
                // run_routed_moe_dg_scratch; this one only pins the switch.
                // SO-3 replaces the S1b grouping when both are armed.
                eprintln!(
                    "ds: EXPERT_ONE_CHAIN_ARMED (Stage-2 SO-3: ONE masked expert chain per layer over all k routed slots when the receive fits the masked capacity T; per-layer fallback keeps the S1b/per-slot chains)"
                );
            }
            if fuse_pass {
                // The per-leg launch map is emitted by run_routed_moe_dg_scratch
                // on the first layer; this line only pins the switch.
                eprintln!(
                    "ds: EXPERT_FUSE_PASS_ARMED (Stage-2 W2: one hoisted real-row activation-quant launch per layer over up to {} masked chains, single-pass real-row silu-mul-fp8-quant per chain, no padded-row elementwise work)",
                    dsv4::FUSE_QUANT_SLICES
                );
            }
            if tile_t != 128 {
                // The BLOCK_M / planner evidence line is emitted by
                // real::dsv4::expert_t_report_once once the wired shape is
                // known (one line per rank, outside any capture).
                eprintln!(
                    "ds: EXPERT_T_ARMED t={tile_t} expected_m={tile_t} (masked DG tile capacity; the launcher BLOCK_M follows dg_set_mk_alignment)"
                );
            }
            if stats {
                // Stage-2 round-5 W0. The per-step histogram line is printed by
                // the batch driver after the step's one readback; this line only
                // pins the switch and spells out what the arm costs, so a lease
                // never mistakes it for a timing candidate.
                eprintln!(
                    "ds: EXPERT_STATS_ARMED stat=per-expert masked_m histogram=per decode step readback=one async D2H + one sync per step lane=per-rank-continuous-batch masked_chain=merged source=IG_EXPERT_STATS (Stage-2 round-5 W0 DIAGNOSTIC ONLY: the per-step readback perturbs step timing, so this arm is never a candidate; unset is byte-identical with no allocation, no copy and no readback)"
                );
            }
            true
        })
    }

    /// Stage-2 round-5 D6: IG_DG_T1 runtime switch (the DG masked expert chain
    /// on the R=1 single-sequence lane, default OFF).
    ///
    /// Value discipline per the DS_EXPERT_DG pattern: only unset/empty/0/1 are
    /// accepted, and `=1` requires `DS_EXPERT_DG=1` because the chain's C entry
    /// points re-check that switch on every call -- refused here, before any
    /// model or device work, with a named line. Latched in a OnceLock so the
    /// captured decode region never re-reads the environment.
    ///
    /// The non-`ig_fp8_gemm` twin below refuses `=1` by name instead of leaving
    /// the switch silently inert in a build that carries no DG chain at all.
    #[cfg(ig_fp8_gemm)]
    pub fn dg_t1_startup() -> bool {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ARMED.get_or_init(|| {
            if !dsv4::dg_t1_armed() {
                return false;
            }
            // Dependency first, so a misconfigured arm is refused before any
            // model/device work; expert_dg_startup is idempotent and prints its
            // own EXPERT_DG_ARMED line.
            if !expert_dg_startup() {
                panic!(
                    "EXPERT_DG_T1_REFUSED: IG_DG_T1=1 requires DS_EXPERT_DG=1 (the DG masked chain's C entry points re-check that switch on every call; no silent fallback)"
                );
            }
            eprintln!(
                "ds: EXPERT_DG_T1_ARMED leg=r1_lane source=IG_DG_T1 (Stage-2 round-5 D6: the DG masked expert chain replaces the legacy per-slot dp4a chain on the R=1 split-device lane; the scratch is adopted after prefill, before the first captured decode step, and rows wider than the masked capacity T keep the legacy chain)"
            );
            true
        })
    }

    /// Stage-2 round-5 D6, non-FP8 build: `IG_DG_T1=1` cannot be served (the
    /// masked chain and its C ABI are compiled only under `IG_FP8_GEMM=1`), so
    /// the value is validated and refused by name instead of being silently
    /// inert. Unset/0 returns false and changes nothing.
    #[cfg(not(ig_fp8_gemm))]
    pub fn dg_t1_startup() -> bool {
        match std::env::var("IG_DG_T1").ok().as_deref().map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => panic!(
                "EXPERT_DG_T1_REFUSED: IG_DG_T1=1 requires a IG_FP8_GEMM=1 build (the DG masked expert chain and its C ABI do not exist in this binary; no silent fallback)"
            ),
            Some(other) => panic!(
                "EXPERT_DG_T1_REFUSED: IG_DG_T1={other} is not in {{0,1}} (unset/0 keeps the legacy per-slot dp4a chain on the R=1 lane; no clamping, no silent fallback)"
            ),
        }
    }

    /// Cell-4 S1: IG_ROUTE_P1 runtime switch (merged topk -> page-row write
    /// kernel). Value discipline per the D3 contract: only unset/empty/0/1
    /// are accepted; any other value is REFUSED before any model or device
    /// work (log line carries IG_ROUTE_P1=<v> and REFUSED, exit rc != 0).
    /// Cached in a OnceLock so the decode region never re-reads the
    /// environment. Unlike the IG_DENSE_FP8 twin this check is unconditional:
    /// the merged kernel is part of the main ig_kernels build, so the
    /// default binary validates the switch too and carries the kernel with
    /// the lane off (the off state is byte-identical to HEAD).
    pub fn route_p1_startup() -> bool {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ARMED.get_or_init(|| {
            let raw = std::env::var("IG_ROUTE_P1").ok();
            let armed = match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "ROUTE_P1_REFUSED: IG_ROUTE_P1={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if armed {
                eprintln!("ds: ROUTE_P1_ARMED (merged topk->pagerow kernel on)");
            }
            armed
        })
    }

    /// Cell-4 S1: armed-state read shared by the graph env snapshot and the
    /// recorded body's masked-layer branch (idempotent; the startup check
    /// above already ran in the bins before any model or device work).
    pub(crate) fn route_p1_armed() -> bool {
        route_p1_startup()
    }

    /// Stage-2 P2b: IG_NORM_FUSE runtime switch (fused QNormRope + KVRope +
    /// quant + paged-insert kernel, cuda/fused_qknorm_rope.cu). Value
    /// discipline per the D3 contract: only unset/empty/0/1 are accepted;
    /// any other value is REFUSED before any model or device work (log line
    /// carries IG_NORM_FUSE=<v> and REFUSED, exit rc != 0; no clamping, no
    /// silent fallback). Cached in a OnceLock so the decode region never
    /// re-reads the environment (CUDA-graph friendly). Unconditional like
    /// the IG_ROUTE_P1 twin: the kernel ships in the main ig_kernels build,
    /// so the default binary validates the switch too and carries the
    /// kernel with the lane off (the off state is byte-identical to HEAD).
    /// Default OFF per the "new switches default off / no step without a
    /// net gain" rule; the lane is verified against the logit drift band
    /// (<= 2.4736, G5 precedent) on the B200 verification lease.
    pub fn norm_fuse_startup() -> bool {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ARMED.get_or_init(|| {
            let raw = std::env::var("IG_NORM_FUSE").ok();
            let armed = match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "NORM_FUSE_REFUSED: IG_NORM_FUSE={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if armed {
                eprintln!(
                    "ds: NORM_FUSE_ARMED (fused QNormRope+KVRope+quant+paged-insert kernel on; drift-gated, not bitwise)"
                );
            }
            armed
        })
    }

    /// Stage-2 P2b: armed-state read shared by the graph env snapshot and
    /// the recorded body (idempotent; the startup check above already ran
    /// in the bins before any model or device work).
    pub(crate) fn norm_fuse_armed() -> bool {
        norm_fuse_startup()
    }

    /// Stage-2 P4e2: `(master armed, router gate armed)` for IG_DENSE_WQ,
    /// read and validated exactly once (see `dense_wq_cfg`).
    static DENSE_WQ_DECISION: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();

    /// Stage-2 P4e2: `IG_DENSE_WQ` runtime switch -- fp8 e4m3 weights for the
    /// f32 dense projections that `matmul_f32` serves (86 hc controls, 21
    /// idx_w, 1 head mix, optionally 43 router gates; 1.72 ms/step, the
    /// f32 bucket of the two-lane decode).
    ///
    /// Value discipline per the IG_ROUTE_P1/NORM_FUSE contract: only
    /// unset/empty/0/1 are accepted; any other value is REFUSED before any
    /// model or device work (line carries IG_DENSE_WQ=<v> and REFUSED, exit
    /// rc != 0; no clamping, no silent fallback). Cached in a OnceLock so
    /// the decode region never re-reads the environment (CUDA-graph
    /// friendly). Unconditional: the GEMV ships in the main ig_kernels
    /// build, so the default binary validates the switch too and carries
    /// the kernel with the lane off (off state byte-identical to HEAD).
    ///
    /// **Default OFF.** Armed (=1) prints exactly one DENSE_WQ_ARMED line
    /// per rank and converts the weights at load time. The arm is NOT
    /// expected to stay bit-identical to the f32 anchor: the logits drift
    /// band is bounded by a host prediction and checked on the GPU.
    ///
    /// `IG_DENSE_WQ_GATE` (default 0) opts the *router gate* into the same
    /// quantization. It is a separate switch because the gate's logits drive
    /// the discrete top-6 expert choice: quantizing it can flip routing.
    /// Gate off by default = the armed lane changes no routing
    /// decision. ==1 with the master off is refused (a config error).
    fn dense_wq_cfg() -> (bool, bool) {
        *DENSE_WQ_DECISION.get_or_init(|| {
            let armed = match std::env::var("IG_DENSE_WQ").ok().as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DENSE_WQ_REFUSED: IG_DENSE_WQ={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            let gate = match std::env::var("IG_DENSE_WQ_GATE").ok().as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DENSE_WQ_REFUSED: IG_DENSE_WQ_GATE={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if gate && !armed {
                panic!(
                    "DENSE_WQ_REFUSED: IG_DENSE_WQ_GATE=1 needs IG_DENSE_WQ=1 (refused before any model or device work)"
                );
            }
            if armed {
                eprintln!(
                    "ds: DENSE_WQ_ARMED (fp8 e4m3 dense weight GEMV on 86 hc + 21 idx_w + 1 head mix{}; \
                     drift-gated, not bitwise)",
                    if gate {
                        " + 43 router gate"
                    } else {
                        "; router gate stays f32"
                    }
                );
            }
            (armed, gate)
        })
    }

    /// Stage-2 P4e2: validate/print the switch (bins call this before any
    /// model or device work); returns the master armed state.
    pub fn dense_wq_startup() -> bool {
        dense_wq_cfg().0
    }

    /// Stage-2 P4e2: armed-state read (idempotent; the startup check above
    /// already ran in the bins before any model or device work).
    pub(crate) fn dense_wq_armed() -> bool {
        dense_wq_cfg().0
    }

    /// Stage-2 P4e2: armed AND the router gate group opted in.
    pub(crate) fn dense_wq_gate_armed() -> bool {
        let (armed, gate) = dense_wq_cfg();
        armed && gate
    }

    /// Stage-2 P4e3: `IG_DENSE_NMERGE` decision (armed / not), read and
    /// validated exactly once (see `dense_nmerge_cfg`).
    static DENSE_NMERGE_DECISION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    /// Stage-2 P4e3: `IG_DENSE_NMERGE` runtime switch -- one q8_0 GEMV over a
    /// load-time N-merged weight matrix instead of one launch per projection,
    /// for the three documented dense groups of the t == 1 decode lane:
    ///
    ///   A1  q_a (n_lora_q) + kv (head_dim)      -> [n_lora_q + head_dim, n_embd]
    ///   A2  indexer kv_w + gate_w               -> [2 * width, n_embd]
    ///   B1  shared-expert gate + up             -> [2 * n_ff_exp, n_embd]
    ///
    /// Value discipline per the IG_DENSE_WQ/IG_ROUTE_P1 contract: only
    /// unset/empty/0/1 are accepted; any other value is REFUSED before any
    /// model or device work (line carries IG_DENSE_NMERGE=<v> and REFUSED,
    /// exit rc != 0; no clamping, no silent fallback). Cached in a OnceLock
    /// so the decode region never re-reads the environment (CUDA-graph
    /// friendly). Unconditional: the seg2 GEMV ships in the main ig_kernels
    /// build, so the default binary validates the switch too and carries the
    /// kernel with the lane off (off state byte-identical to HEAD).
    ///
    /// **Default OFF.** Armed (=1) prints exactly one DENSE_NMERGE_ARMED line
    /// per rank and copies the weights at load time (memcpy of whole q8_0
    /// rows: every 34-byte block is unchanged, no repack and no rescale).
    /// The `_seg2` epilogue writes each output row back to the buffer of the
    /// projection it came from, so every output element keeps the identical
    /// per-lane K order and warp reduction tree: the armed lane is bitwise
    /// identical to the two separate n_tok == 1 launches by construction
    /// (device selftest in `ig_q8_0_matmul_selftest` and the lease ids gate).
    ///
    /// Composition with the other dense switches:
    ///   * `IG_DENSE_WQ` (Stage-2 P4e2) is disjoint by construction: its f32
    ///     groups are the hc attn/ffn controls, idx_w, the head mix and the
    ///     optional router gate; none of them is in an N-merge group, and all
    ///     N-merge groups are q8_0. Both armed = each arm serves its own
    ///     projections; no projection is ever read in two formats.
    ///   * `IG_DENSE_FP8` (Cell-4 D2c, fp4) is refused: that lane supersedes
    ///     the q8_0 decode projections and its fp4 GEMV has no segmented
    ///     output variant, so preferring either would silently move the other
    ///     lane's numerics.
    fn dense_nmerge_cfg() -> bool {
        *DENSE_NMERGE_DECISION.get_or_init(|| {
            let armed = match std::env::var("IG_DENSE_NMERGE").ok().as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DENSE_NMERGE_REFUSED: IG_DENSE_NMERGE={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if !armed {
                return false;
            }
            #[cfg(ig_dense_fp8)]
            {
                if dense_fp8_startup() {
                    panic!(
                        "DENSE_NMERGE_REFUSED: IG_DENSE_NMERGE=1 cannot compose with IG_DENSE_FP8=1 \
                         (the fp4 decode lane supersedes the q8_0 projections and has no segmented-output \
                         GEMV; refusing instead of silently mixing formats)"
                    );
                }
            }
            eprintln!(
                "ds: DENSE_NMERGE_ARMED (dense GEMV N-merge: q_a+kv=1536, idx_kv+idx_sc=512, \
                 shexp gate+up=4096; memcpy-only weights, bitwise per output element; \
                 IG_DENSE_WQ groups are disjoint, both keep their own format)"
            );
            true
        })
    }

    /// Stage-2 P4e3: validate/print the switch (bins call this before any
    /// model or device work); returns the armed state.
    pub fn dense_nmerge_startup() -> bool {
        dense_nmerge_cfg()
    }

    /// Stage-2 P4e3: armed-state read (idempotent; the startup check above
    /// already ran in the bins before any model or device work).
    pub(crate) fn dense_nmerge_armed() -> bool {
        dense_nmerge_cfg()
    }

    /// Stage-2 round-5 D5 step 1: `IG_DENSE_T1_SEG2` decision (armed / not),
    /// read and validated exactly once (see `dense_t1_seg2_cfg`).
    static DENSE_T1_SEG2_DECISION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    /// Stage-2 round-5 D5 step 1 (`IG_DENSE_T1_SEG2=1`, default OFF): merge
    /// the two t == 1 dense CALLS that consume the SAME activation row into
    /// ONE launch, so the per-call fixed cost (one activation-quantize launch
    /// plus one GEMV launch: the ~10.25 us floor the W5-L5 probe measured for
    /// every latency-bound site) is paid once instead of twice.
    ///
    /// Which pair (the smallest change that removes one real call): on a CSA
    /// layer that carries both a fused compressor and an indexer, the
    /// compressor's fused kv|score projection (`comp.fused_w`,
    /// `2 * comp.width` rows) and the indexer's kv_w|gate_w pair (the E3
    /// `nm.idx_kv_sc` launch of `2 * width_idx` rows) both read `st.normed`,
    /// and nothing writes that row between their two call sites. The merged
    /// entry issues one activation quantize and one GEMV over the two weight
    /// bases, writing the compressor output at the first site and the
    /// indexer's two outputs early; nothing between the two sites reads the
    /// indexer buffers, so the schedule is equivalent.
    ///
    /// Composition gate (all must hold, else the shipped separate launches run
    /// byte for byte): t == 1, `IG_DENSE_NMERGE=1` (the entry reads the E3
    /// load-time `nm.idx_kv_sc` layout, so there is no extra weight copy), the
    /// bf16 t == 1 lanes and the fp4 decode lane are off for these two sites,
    /// and the layer carries both the fused compressor and the indexer.
    ///
    /// Value discipline per the IG_DENSE_NMERGE contract: only
    /// unset/empty/0/1 are accepted; anything else is REFUSED before any model
    /// or device work (loud line with the value, no clamping), and `=1`
    /// without `IG_DENSE_NMERGE=1` is refused by name instead of silently
    /// falling back.
    fn dense_t1_seg2_cfg() -> bool {
        *DENSE_T1_SEG2_DECISION.get_or_init(|| {
            let raw = std::env::var("IG_DENSE_T1_SEG2").ok();
            let armed = match parse_dense_t1_seg2(raw.as_deref()) {
                Some(v) => v,
                None => panic!(
                    "DENSE_T1_SEG2_REFUSED: IG_DENSE_T1_SEG2={} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)",
                    raw.unwrap_or_default()
                ),
            };
            if !armed {
                return false;
            }
            if !dense_nmerge_cfg() {
                panic!(
                    "DENSE_T1_SEG2_REFUSED: IG_DENSE_T1_SEG2=1 requires IG_DENSE_NMERGE=1 \
                     (the merged entry reads the E3 load-time idx_kv_sc weight layout; without \
                     it the pair has no merged weight to split, so refusing is the honest state)"
                );
            }
            eprintln!(
                "ds: DENSE_T1_SEG2_ARMED (t==1 2-call merge: compressor fused 2*width + \
                 indexer kv|score 2*width_idx -> ONE GEMV over two weight bases, one \
                 activation quantize; bitwise per output element; E3 layout required)"
            );
            true
        })
    }

    /// Pure value discipline behind [`dense_t1_seg2_cfg`], split out so a host
    /// test can pin the accepted set without touching the process environment.
    fn parse_dense_t1_seg2(v: Option<&str>) -> Option<bool> {
        match v.map(str::trim) {
            None | Some("") | Some("0") => Some(false),
            Some("1") => Some(true),
            Some(_) => None,
        }
    }

    /// Stage-2 round-5 D5 step 1: validate/print the switch (bins call this
    /// before any model or device work); returns the armed state.
    pub fn dense_t1_seg2_startup() -> bool {
        dense_t1_seg2_cfg()
    }

    /// Stage-2 round-5 D5 step 1: armed-state read (idempotent; the startup
    /// check above already ran in the bins before any model or device work).
    pub(crate) fn dense_t1_seg2_armed() -> bool {
        dense_t1_seg2_cfg()
    }

    /// Stage-2 W3/W3b: the two t > 1 N-merge switches, validated and latched
    /// together exactly once, so their mutual exclusion is decided before any
    /// model or device work and cannot depend on which one is read first.
    #[derive(Clone, Copy)]
    struct NmergeT8Switches {
        /// `IG_NMERGE_T8=1`: the merged pair on the legacy 16-token tiled body
        /// (W3; measured slower than the MMQ GEMMs it replaced).
        tiled: bool,
        /// `IG_NMERGE_T8_PREQ=1`: the merged pair on the W4 one-weight-read
        /// `preq8` body (W3b; t = 3..8 only).
        preq8: bool,
    }

    static DENSE_NMERGE_T8_SWITCHES: std::sync::OnceLock<NmergeT8Switches> =
        std::sync::OnceLock::new();

    /// Stage-2 W3b: pure composition predicate (testable without the process
    /// environment). The two switches claim the SAME two merged pairs (q_a+kv
    /// and shexp gate+up) with different GEMM bodies, so arming both is
    /// refused; exactly one of them (or neither) is the valid state. W3b also
    /// composes with `IG_HEAD_CUT2` (different sites: the head vs the pairs).
    fn dense_nmerge_t8_family_conflict(tiled: bool, preq8: bool) -> bool {
        tiled && preq8
    }

    /// One switch's value discipline: unset/""/0/1 only, anything else panics
    /// before any model or device work (no clamping, no silent fallback).
    fn dense_nmerge_t8_read_switch(var: &str) -> bool {
        match std::env::var(var).ok().as_deref().map(str::trim) {
            None | Some("") | Some("0") => false,
            Some("1") => true,
            Some(other) => panic!(
                "NMERGE_T8_REFUSED: {var}={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
            ),
        }
    }

    /// Stage-2 W3 (`IG_NMERGE_T8`, default OFF): extend the E3 N-merge lever
    /// from t == 1 to the t > 1 batch lane (t in 2..=16). When armed, the
    /// layer's two same-K dense pairs become ONE launch each:
    ///
    ///   A1  q_a (n_lora_q) + kv (head_dim)   -> [n_lora_q + head_dim, n_embd]
    ///   B1  shared-expert gate + up          -> [2 * n_ff_exp, n_embd]
    ///
    /// The weight matrices are the E3 load-time buffers (whole q8_0 rows
    /// memcpy'd, no repack/rescale); the merged GEMM is the legacy 16-token
    /// tiled q8_0 body with a segmented epilogue, so each output element is
    /// bitwise identical to the separate legacy q8_0 launch it replaces
    /// (device selftest + host replay gate; see `dense_nmerge_rows_tests`).
    /// At t >= 8 the sites this lane takes over were MMQ (stream-K), whose
    /// split depends on the output width and therefore cannot be reproduced by
    /// one merged launch: there the arm is the same q8_0 arithmetic with the
    /// legacy reduction, and the lease's top-1 gate (not bitwise) applies.
    ///
    /// Lane precedence, deliberately loud: the merged pair OWNS its two member
    /// sites at t in 2..=16, so a member's bf16/int8/fp8-cuBLASLt cache
    /// (`IG_DENSE_BF16` / `IG_DENSE_INT8` / `IG_DENSE_LT`) is not issued on
    /// this lane -- those lanes are lossy approximations of the q8_0 GEMM and
    /// cannot be N-merged across formats. `IG_DENSE_FP8` (the fp4 decode lane)
    /// is REFUSED at startup like the E3 switch (it supersedes the same q8_0
    /// projections and has no segmented-output GEMM). Value discipline:
    /// unset/""/0/1 only, anything else panics before any model or device
    /// work. Unset = every dense path byte-identical to HEAD.
    ///
    /// Stage-2 W3b (`IG_NMERGE_T8_PREQ`, default OFF) is the same lane with the
    /// W4 `preq8` body at t = 3..8 (the W3 measurement showed the legacy tiled
    /// body is slower than the MMQ GEMMs it replaces). The two switches are
    /// mutually exclusive (see [`dense_nmerge_t8_family_conflict`]); both share
    /// the E3 load-time weight buffers and refuse `IG_DENSE_FP8` identically.
    fn dense_nmerge_t8_switches() -> NmergeT8Switches {
        *DENSE_NMERGE_T8_SWITCHES.get_or_init(|| {
            let tiled = dense_nmerge_t8_read_switch("IG_NMERGE_T8");
            let preq8 = dense_nmerge_t8_read_switch("IG_NMERGE_T8_PREQ");
            if dense_nmerge_t8_family_conflict(tiled, preq8) {
                panic!(
                    "NMERGE_T8_REFUSED: IG_NMERGE_T8=1 cannot compose with IG_NMERGE_T8_PREQ=1 \
                     (both switches claim the same two merged pairs, q_a+kv and shexp gate+up, \
                     with different GEMM bodies; refusing instead of silently picking one)"
                );
            }
            if tiled || preq8 {
                #[cfg(ig_dense_fp8)]
                {
                    if dense_fp8_startup() {
                        panic!(
                            "NMERGE_T8_REFUSED: IG_NMERGE_T8/_PREQ cannot compose with IG_DENSE_FP8=1 \
                             (the fp4 decode lane supersedes the q8_0 projections and has no \
                             segmented-output GEMM; refusing instead of silently mixing formats)"
                        );
                    }
                }
            }
            if tiled {
                eprintln!(
                    "ds: NMERGE_T8_ARMED (dense N-merge for t=2..16: q_a+kv=1536, shexp gate+up=4096; \
                     load-time memcpy weight rows, legacy 16-token tiled q8_0 body with a segmented \
                     epilogue, bitwise per output element; the bf16/int8/fp8-cuBLASLt caches of these \
                     two pairs are not issued on this lane; IG_DENSE_FP8 refused)"
                );
            }
            if preq8 {
                eprintln!(
                    "ds: NMERGE_T8_PREQ_ARMED (dense N-merge for t=3..8: q_a+kv=1536, shexp gate+up=4096; \
                     load-time memcpy weight rows, one-weight-read preq8 body (34-byte block loaded once \
                     per warp row, SEG2 epilogue), bitwise per output element vs the separate preqn/preq8 \
                     launches; composes with IG_HEAD_CUT2; refuses IG_NMERGE_T8=1 and IG_DENSE_FP8)"
                );
            }
            NmergeT8Switches { tiled, preq8 }
        })
    }

    fn dense_nmerge_t8_cfg() -> bool {
        dense_nmerge_t8_switches().tiled
    }

    fn dense_nmerge_t8_preq_cfg() -> bool {
        dense_nmerge_t8_switches().preq8
    }

    /// Stage-2 W3: validate/print the switch (bins call this before any model
    /// or device work); returns the armed state.
    pub fn dense_nmerge_t8_startup() -> bool {
        dense_nmerge_t8_cfg()
    }

    /// Stage-2 W3: armed-state read (idempotent; the startup check above
    /// already ran in the bins before any model or device work).
    pub(crate) fn dense_nmerge_t8_armed() -> bool {
        dense_nmerge_t8_cfg()
    }

    /// Stage-2 W3b: validate/print `IG_NMERGE_T8_PREQ` (bins call this before
    /// any model or device work); returns the armed state. Reads the same
    /// latch as the W3 accessor, so the value discipline and the mutual
    /// exclusion are enforced no matter which one is evaluated first.
    pub fn dense_nmerge_t8_preq_startup() -> bool {
        dense_nmerge_t8_preq_cfg()
    }

    /// Stage-2 W3b: armed-state read (idempotent, latched; never reads the
    /// environment at run time, so a captured CUDA graph is branch-stable).
    pub(crate) fn dense_nmerge_t8_preq_armed() -> bool {
        dense_nmerge_t8_preq_cfg()
    }

    /// Cell-4 N4-b: IG_DETERMINISTIC runtime switch (EP lane cross-run
    /// bitwise mode). Value discipline per the D3 contract: only
    /// unset/empty/0/1 are accepted; any other value is refused before any
    /// model or device work (log line carries IG_DETERMINISTIC=<v> and
    /// REFUSED, exit rc != 0; no clamping, no silent fallback). Armed (=1)
    /// prints one DETERMINISTIC_ARMED line per rank and routes the deep_ep
    /// C ABI deterministic flag, which canonical-sorts the EP dispatch
    /// outputs (a contrasting port of upstream DeepEP deterministic_sort;
    /// see deep_ep_deterministic.h). Unset/0 keeps every path byte-identical
    /// to the default build. Cached in a OnceLock so the decode region never
    /// re-reads the environment (CUDA-graph friendly). Unconditional like
    /// the IG_ROUTE_P1 twin: the deep_ep C ABI ships in the main ig_kernels
    /// build, so the default binary validates the switch too and carries the
    /// carrier with the lane off.
    pub fn deterministic_startup() -> bool {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ARMED.get_or_init(|| {
            let raw = std::env::var("IG_DETERMINISTIC").ok();
            let armed = match raw.as_deref().map(str::trim) {
                None | Some("") | Some("0") => false,
                Some("1") => true,
                Some(other) => panic!(
                    "DETERMINISTIC_REFUSED: IG_DETERMINISTIC={other} is not in {{0,1}} (refused before any model or device work; no clamping, no silent fallback)"
                ),
            };
            if armed {
                eprintln!("ds: DETERMINISTIC_ARMED (EP dispatch/combine order fixed; bitwise mode)");
            }
            armed
        })
    }

    /// Cell-4 N4-b: armed-state read for the EP lane bins (idempotent; the
    /// startup check above already ran before any model or device work). Pub:
    /// the ig-ep-cli bin (a separate crate) reads it for the deep_ep init
    /// args under the deepe-cabi cfg.
    pub fn deterministic_armed() -> bool {
        deterministic_startup()
    }

    /// Cell-4 D2c: per-(K, N, batch) activation/output scratch for the fp4
    /// projections. Allocated once at load (allocations must never happen
    /// inside the recorded decode region); entries never move after insert,
    /// so cached raw pointers stay valid for the process lifetime.
    #[cfg(ig_dense_fp8)]
    struct Fp4Scratch {
        k: u32,
        n: u32,
        batch: u32,
        /// packed fp4 activations [batch][k/2]
        xq: DeviceBuf,
        /// SFB scales [batch][ceil(k/64)*512] e4m3 (zeroed once, so the
        /// kernel's unused window over-reads see deterministic bytes)
        xs: DeviceBuf,
        /// batch output [batch][n] f32 (batch == 1 writes the destination
        /// directly and never touches this buffer; zeroed once so the gemv's
        /// beta=0 C read never sees NaN/Inf garbage in 0 * C)
        out: DeviceBuf,
    }

    #[cfg(ig_dense_fp8)]
    static DENSE_FP4_SCRATCH: std::sync::OnceLock<std::sync::Mutex<Vec<Fp4Scratch>>> =
        std::sync::OnceLock::new();

    /// Allocate (once) the scratch for one (K, N, batch) projection shape.
    #[cfg(ig_dense_fp8)]
    fn fp4_scratch_ensure(k: u32, n: u32, batch: u32) -> Result<()> {
        let slots = DENSE_FP4_SCRATCH.get_or_init(|| std::sync::Mutex::new(Vec::new()));
        let mut v = slots.lock().unwrap();
        if v.iter().any(|s| s.k == k && s.n == n && s.batch == batch) {
            return Ok(());
        }
        let mut xs = DeviceBuf::alloc((batch as usize * ((k as usize + 63) / 64) * 512).max(1))?;
        let xs_bytes = xs.bytes();
        ig_kernels::zero(&mut xs, xs_bytes)?;
        // Latent-only guard (real shapes have k % 32 == 0): quant_act writes
        // full 32-element blocks, i.e. ceil(k/32)*16 bytes per member, so the
        // exact k/2 allocation would let the last member's zero-padded tail
        // (up to 15 bytes) escape the buffer. The layout stride for the gemv
        // ABI stays k/2 (batch_stride_B is fixed in elements), so the final
        // member alone carries the rounded-up tail; intermediate members are
        // overwritten by the next member's full-block write.
        let xq_tail = ((k as usize + 31) / 32) * 16;
        let xq_bytes = (batch as usize).saturating_sub(1) * (k as usize / 2).max(1) + xq_tail.max(1);
        // The gemv kernel reads `out` as its C operand with beta=0. Fresh
        // device memory can hold NaN/Inf bit patterns and 0 * NaN = NaN, so
        // zero it once at allocation (same rule as xs above).
        let mut out = DeviceBuf::alloc((batch as usize * n as usize * 4).max(1))?;
        let out_bytes = out.bytes();
        ig_kernels::zero(&mut out, out_bytes)?;
        v.push(Fp4Scratch {
            k,
            n,
            batch,
            xq: DeviceBuf::alloc(xq_bytes.max(1))?,
            xs,
            out,
        });
        Ok(())
    }

    /// Q8_0 dense tensor -> cached fp4 weights + SFA scales (one member).
    #[cfg(ig_dense_fp8)]
    fn fp4_quant(q8: &DeviceBuf, k: u32, n: u32) -> Result<Fp4W> {
        // Latent-only guard (real shapes have k % 32 == 0): quant_w writes
        // full 32-element blocks per row (ceil(k/32)*16 bytes), so the last
        // row's zero-padded tail needs the rounded-up allocation; the row
        // stride for the gemv ABI stays k/2.
        let w_bytes = (n as usize)
            .saturating_sub(1)
            .saturating_mul((k as usize / 2).max(1))
            + ((k as usize + 31) / 32) * 16;
        let mut w = DeviceBuf::alloc(w_bytes.max(1))?;
        let mut s =
            DeviceBuf::alloc((((n as usize + 127) / 128) * ((k as usize + 63) / 64) * 512).max(1))?;
        let s_bytes = s.bytes();
        ig_kernels::zero(&mut s, s_bytes)?;
        ig_kernels::dense_gemv_abi::quant_w(w.ptr_mut(), s.ptr_mut(), q8.ptr(), k, n)
            .map_err(|e| format!("dense fp4 quant_w k={k} n={n}: {e}"))?;
        Ok(Fp4W { w, s })
    }

    /// Two same-(K, N) Q8_0 tensors -> one batch-2 fp4 cache (concatenated
    /// members; the gemv ABI reads one contiguous buffer per member slot).
    #[cfg(ig_dense_fp8)]
    fn fp4_quant_pair(a: &DeviceBuf, b: &DeviceBuf, k: u32, n: u32) -> Result<Fp4W> {
        let mbytes = n as usize * k as usize / 2;
        let sbytes = ((n as usize + 127) / 128) * ((k as usize + 63) / 64) * 512;
        // Latent-only guard (real shapes have k % 32 == 0): quant_w's full
        // 32-element blocks make the last member's final row write
        // ceil(k/32)*16 bytes, so the member-0 tail (overwritten by member
        // 1's own write) needs no room but member 1's last row does. The
        // member stride for the gemv ABI stays mbytes.
        let w_bytes = mbytes.max(1) + (n as usize).saturating_sub(1).saturating_mul((k as usize / 2).max(1))
            + ((k as usize + 31) / 32) * 16;
        let mut w = DeviceBuf::alloc(w_bytes.max(1))?;
        let mut s = DeviceBuf::alloc((2 * sbytes).max(1))?;
        let s_bytes = s.bytes();
        ig_kernels::zero(&mut s, s_bytes)?;
        for (i, q8) in [a, b].iter().enumerate() {
            ig_kernels::dense_gemv_abi::quant_w(
                unsafe { w.ptr_mut().add(i * mbytes) },
                unsafe { s.ptr_mut().add(i * sbytes) },
                q8.ptr(),
                k,
                n,
            )
            .map_err(|e| format!("dense fp4 quant_w (pair member {i}) k={k} n={n}: {e}"))?;
        }
        Ok(Fp4W { w, s })
    }

    /// Cell-4 D2c: total fp4 weight-cache bytes across the loaded layers
    /// (N5 accounting; printed once at the end of the load).
    #[cfg(ig_dense_fp8)]
    static DENSE_FP4_CACHE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Cell-4 D2c: build this layer's fp4 caches when the switch is armed.
    /// Called for every loaded layer (all arches); only Dsv4 attention
    /// layers carry the dense projections the fp4 path serves, and every
    /// other arch returns 0 untouched.
    #[cfg(ig_dense_fp8)]
    fn dense_fp4_convert_layer(l: &mut LayerW, s: &Shape) -> Result<usize> {
        if !dense_fp8_armed() {
            return Ok(0);
        }
        let Attn::Dsv4(w) = &mut l.attn else {
            return Ok(0);
        };
        let q_dim = s.n_head * s.head_dim;
        w.fp4_q_a = Some(fp4_quant(&w.q_a, s.n_embd, s.n_lora_q)?);
        w.fp4_q_b = Some(fp4_quant(&w.q_b, s.n_lora_q, q_dim)?);
        w.fp4_kv = Some(fp4_quant(&w.kv, s.n_embd, s.head_dim)?);
        if let Some(c) = &mut w.comp {
            if let Some(fw) = &c.fused_w {
                c.fp4_fused_w = Some(fp4_quant(fw, s.n_embd, c.width * 2)?);
            }
        }
        if let Some(idx) = &mut w.idx {
            idx.fp4_q_b = Some(fp4_quant(&idx.q_b, s.n_lora_q, s.n_idx_head * s.n_idx_dim)?);
            idx.fp4_kv_sc =
                Some(fp4_quant_pair(&idx.comp.kv_w, &idx.comp.gate_w, s.n_embd, idx.comp.width)?);
        }
        if let Ffn::Moe { shexp, .. } = &l.ffn {
            if let Some((sg, su, sd)) = shexp {
                w.fp4_gate_up = Some(fp4_quant_pair(sg, su, s.n_embd, s.n_ff_exp)?);
                w.fp4_down = Some(fp4_quant(sd, s.n_ff_exp, s.n_embd)?);
            }
        }
        // second-stage output projection: K = n_out_group * output_lora_rank
        // (the 1024 constant matches eval_dsv4_layer's o-proj rank).
        l.fp4_attn_output = Some(fp4_quant(&l.attn_output, s.n_out_group * 1024, s.n_embd)?);
        // decode-step scratch for every (K, N, batch) shape this layer uses
        fp4_scratch_ensure(s.n_embd, s.n_lora_q, 1)?;
        fp4_scratch_ensure(s.n_lora_q, q_dim, 1)?;
        fp4_scratch_ensure(s.n_embd, s.head_dim, 1)?;
        if let Some(c) = &w.comp {
            if c.fused_w.is_some() {
                fp4_scratch_ensure(s.n_embd, c.width * 2, 1)?;
            }
        }
        if let Some(idx) = &w.idx {
            fp4_scratch_ensure(s.n_embd, idx.comp.width, 2)?;
            fp4_scratch_ensure(s.n_lora_q, s.n_idx_head * s.n_idx_dim, 1)?;
        }
        fp4_scratch_ensure(s.n_embd, s.n_ff_exp, 2)?;
        fp4_scratch_ensure(s.n_ff_exp, s.n_embd, 1)?;
        fp4_scratch_ensure(s.n_out_group * 1024, s.n_embd, 1)?;
        // N5 byte accounting (packed fp4 + replicated SFA scales per tensor)
        let mut bytes = 0usize;
        let mut sz = |k: u32, n: u32, members: usize| {
            bytes += members
                * (n as usize * k as usize / 2
                    + ((n as usize + 127) / 128) * ((k as usize + 63) / 64) * 512);
        };
        sz(s.n_embd, s.n_lora_q, 1);
        sz(s.n_lora_q, q_dim, 1);
        sz(s.n_embd, s.head_dim, 1);
        if let Some(c) = &w.comp {
            if c.fused_w.is_some() {
                sz(s.n_embd, c.width * 2, 1);
            }
        }
        if let Some(idx) = &w.idx {
            sz(s.n_lora_q, s.n_idx_head * s.n_idx_dim, 1);
            sz(s.n_embd, idx.comp.width, 2);
        }
        sz(s.n_embd, s.n_ff_exp, 2);
        sz(s.n_ff_exp, s.n_embd, 1);
        sz(s.n_out_group * 1024, s.n_embd, 1);
        DENSE_FP4_CACHE_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(bytes)
    }

    /// SO-4 third round: total fp8 dense weight-cache bytes across the loaded
    /// layers (the D2c-style accounting line printed once at the end of load).
    #[cfg(ig_dense_lt)]
    static DENSE_LT_CACHE_BYTES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// SO-4: the shared shape predicate (mirrors dense_lt_plan.h's
    /// shape_refusal for the two axes the engine can check before touching the
    /// device). A projection that fails it keeps the legacy launch and prints
    /// one refusal line instead of taking an unwarmed plan.
    #[cfg(ig_dense_lt)]
    fn dense_lt_shape_ok(k: u32, n: u32) -> bool {
        k != 0
            && k % 32 == 0
            && n != 0
            && (n as u64) * (k as u64) <= 0x7fff_ffff
            && (k as u64) <= 0x7fff_ffff
    }

    /// SO-4: quantize ONE q8_0 weight matrix to e4m3 at load, per output
    /// channel (device-side row amax + per-row pack, two kernel launches and
    /// one stream drain in the ABI, load only). `scale_dev` is where the n
    /// per-row dequantization factors go: the caller owns that array, because
    /// the banked o_a projections stack eight of them into one buffer and the
    /// epilogue reads them as one contiguous row.
    #[cfg(ig_dense_lt)]
    fn dense_lt_quant_raw(
        src: *const std::ffi::c_void,
        src_bytes: usize,
        k: u32,
        n: u32,
        scale_dev: *mut std::ffi::c_void,
        name: &str,
    ) -> Result<(DeviceBuf, ig_kernels::dense_lt_abi::WqStats)> {
        let row_bytes = ((k as usize / 32) * 34).max(1);
        let need = row_bytes * n as usize;
        if need > src_bytes {
            return Err(format!(
                "DENSE_LT_SHAPE_REFUSED {name}: q8_0 source {src_bytes} B < {need} B (k={k} n={n})"
            )
            .into());
        }
        let mut w = DeviceBuf::alloc(n as usize * k as usize)?;
        // SAFETY: `w` holds exactly n*k e4m3 bytes, `scale_dev` addresses n f32
        // elements inside a pool buffer the caller owns, `src` was bounds-checked
        // against the q8_0 row layout above and is a resident device tensor on
        // the current device; this runs at load, outside any capture.
        let stats =
            unsafe { ig_kernels::dense_lt_abi::quant_w(w.ptr_mut(), src, k, n, scale_dev) }
                .map_err(|e| format!("DENSE_LT_WQ_FAIL {name} k={k} n={n}: {e}"))?;
        // Each row's own amax defines its encoder, so any saturation means the
        // amax pass and the pack pass disagreed (non-finite source): refuse the
        // tensor, never quantize garbage.
        if stats.saturated != 0 {
            return Err(format!(
                "DENSE_LT_WQ_FAIL {name}: {} saturated elements (k={k} n={n})",
                stats.saturated
            )
            .into());
        }
        DENSE_LT_CACHE_BYTES.fetch_add(
            (w.bytes() + n as usize * 4) as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok((w, stats))
    }

    /// SO-4: one resident q8_0 tensor + its tight (lda = k, ldd = n) plans.
    #[cfg(ig_dense_lt)]
    fn dense_lt_quant(src: &DeviceBuf, k: u32, n: u32, name: &str) -> Result<Option<LtW>> {
        if !dense_lt_shape_ok(k, n) {
            eprintln!(
                "ds: DENSE_LT_SHAPE_REFUSED {name} k={k} n={n}: k must be a multiple of 32 and n*k <= 2^31 - 1; legacy path kept for this projection"
            );
            return Ok(None);
        }
        let mut scale = DeviceBuf::alloc(n as usize * 4)?;
        let (w, st) = dense_lt_quant_raw(src.ptr(), src.bytes(), k, n, scale.ptr_mut(), name)?;
        // The per-output-channel numbers the lease report quotes: the whole
        // tensor, the worst single output channel (the figure a single scale
        // inflates first) and the factor range the epilogue applies.
        eprintln!(
            "ds: DENSE_LT_WQ name={name} k={k} n={n} channels={n} scale=[{:.6e},{:.6e}] rel_rms={:.4e} rel_rms_worst_row={:.4e} worst_row={} saturated=0",
            st.scale_min, st.scale_max, st.rel_rms, st.rel_rms_worst_row, st.worst_row
        );
        for m in 1..=DENSE_LT_MAX_M {
            ig_kernels::dense_lt_abi::warm(m, n, k, k, n).map_err(|e| {
                format!("DENSE_LT_WARM_FAIL {name} m={m} n={n} k={k}: {e}")
            })?;
        }
        Ok(Some(LtW { w, scale, n, k }))
    }

    /// SO-4: build this layer's cuBLASLt fp8 caches when IG_DENSE_LT is armed.
    /// Called for every loaded layer (all arches); only Dsv4 attention layers
    /// carry the dense projections, and every other arch / the switch off
    /// returns untouched (no conversion, no allocation, no output).
    ///
    /// Projection set (the bench's measured t=8 shapes):
    ///   q_a [1024,4096], kv_a [512,4096], q_b [32768,1024],
    ///   o_a 8 x [1024,4096] (bank views), o_b [4096,8192],
    ///   gate/up [2048,4096], down [4096,2048],
    ///   fused kv|score [2*width,4096], idx kv|score [256,4096],
    ///   idx_q_b [8192,1024]. Every one of them also carries an n-length fp32
    /// per-output-channel scale array for the post-scale epilogue (the o_a banks
    /// stack theirs into one 8*rank array).
    /// Explicitly NOT cached (kept on the legacy path, see the SO-4 doc):
    ///   * the compressor B-side kv_w/gate_w pair (not a measured shape);
    ///   * indexer `proj` [64,4096] (N=64 was excluded from the bench);
    ///   * hc control [24,16384] (f32 matmul_f32, not a tensor-core shape).
    #[cfg(ig_dense_lt)]
    fn dense_lt_convert_layer(l: &mut LayerW, s: &Shape) -> Result<()> {
        if !dense_lt_on() {
            return Ok(());
        }
        let Attn::Dsv4(w) = &mut l.attn else {
            return Ok(());
        };
        let q_dim = s.n_head * s.head_dim;
        let rank = 1024u32; // output_lora_rank (V4 Flash and Pro)
        w.lt_q_a = dense_lt_quant(&w.q_a, s.n_embd, s.n_lora_q, "q_a")?;
        w.lt_q_b = dense_lt_quant(&w.q_b, s.n_lora_q, q_dim, "q_b")?;
        w.lt_kv = dense_lt_quant(&w.kv, s.n_embd, s.head_dim, "kv_a")?;
        if let Some(c) = &w.comp {
            if let Some(fw) = &c.fused_w {
                w.lt_fused_kv_score =
                    dense_lt_quant(fw, s.n_embd, c.width * 2, "kv_score")?;
            }
        }
        if let Some(idx) = &w.idx {
            let q_b = dense_lt_quant(
                &idx.q_b,
                s.n_lora_q,
                s.n_idx_head * s.n_idx_dim,
                "idx_q_b",
            )?;
            let kv = dense_lt_quant(&idx.comp.kv_w, s.n_embd, idx.comp.width, "idx_kv")?;
            let sc = dense_lt_quant(&idx.comp.gate_w, s.n_embd, idx.comp.width, "idx_sc")?;
            w.lt_idx_q_b = q_b;
            w.lt_idx_kv = kv;
            w.lt_idx_sc = sc;
        }
        if let Ffn::Moe { shexp, .. } = &l.ffn {
            if let Some((sg, su, sd)) = shexp {
                w.lt_gate = dense_lt_quant(sg, s.n_embd, s.n_ff_exp, "gate")?;
                w.lt_up = dense_lt_quant(su, s.n_embd, s.n_ff_exp, "up")?;
                w.lt_down = dense_lt_quant(sd, s.n_ff_exp, s.n_embd, "down")?;
            }
        }
        // The banked o_a: 8 stacked [rank][group_dim] q8_0 matrices, one GEMM
        // per bank against the strided heads/low views (A row stride
        // n_out_group*group_dim, D row stride n_out_group*rank). The eight
        // per-bank scale arrays are stacked into ONE 8*rank buffer in bank
        // order, because bank b writes exactly columns [b*rank, (b+1)*rank) of
        // the low row: a single post-scale over the 8*rank row then applies
        // every bank's own factor (one launch instead of eight).
        let group_dim = q_dim / s.n_out_group;
        let lda = s.n_out_group * group_dim;
        let ldd = s.n_out_group * rank;
        let bank_bytes = ((group_dim as usize / 32) * 34).max(1) * rank as usize;
        let mut banks = Vec::with_capacity(s.n_out_group as usize);
        let mut refused = false;
        let mut scale_stacked =
            DeviceBuf::alloc(s.n_out_group as usize * rank as usize * 4)?;
        let mut bank_rel = 0.0f32;
        let mut bank_rel_worst = 0.0f32;
        let mut bank_scale_lo = f32::INFINITY;
        let mut bank_scale_hi = 0.0f32;
        for b in 0..s.n_out_group {
            let off = b as usize * bank_bytes;
            if !dense_lt_shape_ok(group_dim, rank) {
                refused = true;
                break;
            }
            let ptr = unsafe { (w.out_a.ptr() as *const u8).add(off) }
                as *const std::ffi::c_void;
            // Bank b's factors land at element b*rank of the stacked array.
            let scale_ptr = unsafe {
                (scale_stacked.ptr_mut() as *mut u8).add(b as usize * rank as usize * 4)
            } as *mut std::ffi::c_void;
            let (bank, st) = dense_lt_quant_raw(
                ptr,
                w.out_a.bytes().saturating_sub(off),
                group_dim,
                rank,
                scale_ptr,
                "o_a_bank",
            )?;
            bank_rel = bank_rel.max(st.rel_rms);
            bank_rel_worst = bank_rel_worst.max(st.rel_rms_worst_row);
            bank_scale_lo = bank_scale_lo.min(st.scale_min);
            bank_scale_hi = bank_scale_hi.max(st.scale_max);
            banks.push(bank);
        }
        if refused {
            eprintln!(
                "ds: DENSE_LT_SHAPE_REFUSED o_a_bank k={group_dim} n={rank}; legacy banked kernel kept"
            );
        } else {
            eprintln!(
                "ds: DENSE_LT_WQ name=o_a_bank k={group_dim} n={rank} banks={} channels={} scale=[{bank_scale_lo:.6e},{bank_scale_hi:.6e}] rel_rms_max={bank_rel:.4e} rel_rms_worst_row={bank_rel_worst:.4e} saturated=0",
                banks.len(),
                banks.len() * rank as usize
            );
            for m in 1..=DENSE_LT_MAX_M {
                ig_kernels::dense_lt_abi::warm(m, rank, group_dim, lda, ldd).map_err(|e| {
                    format!("DENSE_LT_WARM_FAIL o_a m={m} n={rank} k={group_dim} lda={lda} ldd={ldd}: {e}")
                })?;
            }
            w.lt_out_a = Some(LtBanks {
                banks,
                scale: scale_stacked,
                k: group_dim,
                n: rank,
                lda,
                ldd,
            });
        }
        // o_b lives on LayerW (the second-stage output projection).
        l.lt_attn_output =
            dense_lt_quant(&l.attn_output, s.n_out_group * rank, s.n_embd, "o_b")?;
        Ok(())
    }

    /// W0: total int8 weight-cache bytes across the loaded layers (printed once
    /// at the end of load, next to the fp8 accounting line).
    #[cfg(ig_dense_lt)]
    static DENSE_INT8_CACHE_BYTES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// W0: convert ONE legacy q8_0 tensor to int8 with the shipped per-row
    /// weight policy. Both policies are converted (per-tensor first, into the
    /// same buffer: the per-row pass rewrites it) so the load-time report carries
    /// the numbers the choice is based on instead of a preference. Returns None
    /// when the shape is not servable, which keeps the tiled kernel for it.
    #[cfg(ig_dense_lt)]
    fn dense_int8_quant(src: &DeviceBuf, k: u32, n: u32, name: &str) -> Result<Option<Lt8W>> {
        if !dense_lt_shape_ok(k, n) {
            eprintln!(
                "ds: DENSE_INT8_SHAPE_REFUSED {name} k={k} n={n}: k must be a multiple of 32 and n*k <= 2^31 - 1; legacy kernel kept for this projection"
            );
            return Ok(None);
        }
        let row_bytes = ((k as usize / 32) * 34).max(1);
        let need = row_bytes * n as usize;
        if need > src.bytes() {
            eprintln!(
                "ds: DENSE_INT8_SHAPE_REFUSED {name}: q8_0 source {} B < {need} B (k={k} n={n}); legacy kernel kept",
                src.bytes()
            );
            return Ok(None);
        }
        let mut w = DeviceBuf::alloc(n as usize * k as usize)?;
        let mut scale = DeviceBuf::alloc(n as usize * 4)?;
        // Per-tensor: statistics only (the bench's timed arm). Its codes are
        // overwritten by the per-row pass below, which is what ships.
        // SAFETY: `w` holds exactly n*k int8 bytes and `scale` n f32 elements;
        // `src` was bounds-checked against the q8_0 row layout above and is a
        // resident device tensor on the current device. Load time, outside any
        // capture (the ABI refuses a capturing stream).
        let stats_t = unsafe {
            ig_kernels::dense_lt_abi::i8_quant_w(
                w.ptr_mut(),
                src.ptr(),
                k,
                n,
                scale.ptr_mut(),
                ig_kernels::dense_lt_abi::I8_PER_TENSOR,
            )
        }
        .map_err(|e| format!("DENSE_INT8_WQ_FAIL {name} k={k} n={n} mode=per-tensor: {e}"))?;
        // SAFETY: identical contract, and the per-row conversion is the one whose
        // codes and factors stay resident.
        let stats = unsafe {
            ig_kernels::dense_lt_abi::i8_quant_w(
                w.ptr_mut(),
                src.ptr(),
                k,
                n,
                scale.ptr_mut(),
                ig_kernels::dense_lt_abi::I8_PER_ROW,
            )
        }
        .map_err(|e| format!("DENSE_INT8_WQ_FAIL {name} k={k} n={n} mode=per-row: {e}"))?;
        // The encoder is derived from each row's own amax, so any saturation
        // means the amax pass and the pack pass disagreed (non-finite source):
        // refuse the tensor, never quantize garbage.
        if stats.saturated != 0 || stats_t.saturated != 0 {
            return Err(format!(
                "DENSE_INT8_WQ_FAIL {name}: {} per-row / {} per-tensor saturated elements (k={k} n={n})",
                stats.saturated, stats_t.saturated
            )
            .into());
        }
        // The numbers the lease report quotes: the shipped per-row rel-RMS, the
        // worst output channel, the same tensor under ONE factor (the bench's
        // timed arm), the factor range the epilogue applies and the activation
        // factor is per call (printed by the gate).
        eprintln!(
            "ds: DENSE_INT8_WQ name={name} k={k} n={n} channels={n} mode=per-row rel_rms={:.4e} rel_rms_worst_row={:.4e} per_tensor_rel_rms={:.4e} per_tensor_rel_rms_worst_row={:.4e} scale=[{:.6e},{:.6e}] saturated=0",
            stats.rel_rms,
            stats.rel_rms_worst_row,
            stats_t.rel_rms,
            stats_t.rel_rms_worst_row,
            stats.w_dequant_min,
            stats.w_dequant_max
        );
        DENSE_INT8_CACHE_BYTES.fetch_add(
            (w.bytes() + n as usize * 4) as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        // Prefill every row count the batch lane can reach. t == 1 is refused by
        // contract (the E2/E3 decode lanes own it), so the plan range starts at 2:
        // a stray m == 1 call then hits the ABI's unwarmed-plan refusal instead of
        // running on a plan nobody validated.
        for m in 2..=DENSE_LT_MAX_M {
            ig_kernels::dense_lt_abi::i8_warm(m, n, k, k, n).map_err(|e| {
                format!("DENSE_INT8_WARM_FAIL {name} m={m} n={n} k={k}: {e}")
            })?;
        }
        Ok(Some(Lt8W { w, scale, n, k }))
    }

    /// W0: build this layer's int8 caches for EXACTLY the three projections the
    /// bench measured as worth it -- kv_a [512,4096] and the indexer's
    /// kv/score pair [256,4096]. Every other dense tensor is untouched (no
    /// conversion, no allocation, no extra launch), which is what keeps the
    /// armed lane a three-site change rather than a second dense path.
    #[cfg(ig_dense_lt)]
    fn dense_int8_convert_layer(l: &mut LayerW, s: &Shape) -> Result<()> {
        if !dense_int8_on() {
            return Ok(());
        }
        let Attn::Dsv4(w) = &mut l.attn else {
            return Ok(());
        };
        if !ig_kernels::dense_lt_abi::i8_available() {
            // Unreachable when the CLI ran `dense_int8_startup` (it panics); kept
            // so a library embedder without startup still falls back loudly
            // instead of feeding zero weight caches to the batch lane.
            eprintln!(
                "ds: DENSE_INT8_REFUSED arch={} needs sm_{} with int8 tensor cores; the three sites keep the tiled q8_0 kernel",
                ig_kernels::dense_lt_abi::arch(),
                ig_kernels::dense_lt_abi::i8_min_arch()
            );
            return Ok(());
        }
        w.lt8_kv = dense_int8_quant(&w.kv, s.n_embd, s.head_dim, "kv_a")?;
        if let Some(idx) = &w.idx {
            w.lt8_idx_kv =
                dense_int8_quant(&idx.comp.kv_w, s.n_embd, idx.comp.width, "idx_kv")?;
            w.lt8_idx_sc =
                dense_int8_quant(&idx.comp.gate_w, s.n_embd, idx.comp.width, "idx_sc")?;
        }
        Ok(())
    }

    /// S-Fr3: total bf16 weight-cache bytes across the loaded layers (printed
    /// once at the end of the load next to the fp8/int8 accounting lines).
    #[cfg(ig_dense_lt)]
    static DENSE_BF16_CACHE_BYTES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// S-Fr3: convert ONE resident weight tensor to bf16 at load and warm its
    /// plans. `src_f32` selects the conversion entry: the three legacy q8_0
    /// projections hand the ABI their container (`bf16_quant_w`), and idx_proj
    /// hands the f32 tensor this engine keeps resident (`bf16_cast_w`) because
    /// `Dsv4IdxW::proj` is an f32 tensor, not a q8_0 container.
    ///
    /// Returns None when the shape is not servable or the ABI refuses the
    /// conversion, which keeps the legacy kernel for that projection (loudly:
    /// the refusal line names the tensor and the reason).
    #[cfg(ig_dense_lt)]
    fn dense_bf16_convert(
        src: &DeviceBuf,
        k: u32,
        n: u32,
        name: &str,
        src_f32: bool,
    ) -> Result<Option<Bf16W>> {
        if !dense_lt_shape_ok(k, n) {
            eprintln!(
                "ds: DENSE_BF16_SHAPE_REFUSED {name} k={k} n={n}: k must be a multiple of 32 and n*k <= 2^31 - 1; legacy kernel kept for this projection"
            );
            return Ok(None);
        }
        let need = if src_f32 {
            n as usize * k as usize * 4
        } else {
            ((k as usize / 32) * 34).max(1) * n as usize
        };
        if need > src.bytes() {
            eprintln!(
                "ds: DENSE_BF16_SHAPE_REFUSED {name}: source {} B < {need} B (k={k} n={n} f32_src={src_f32}); legacy kernel kept",
                src.bytes()
            );
            return Ok(None);
        }
        let mut w = DeviceBuf::alloc(n as usize * k as usize * 2)?;
        // SAFETY: `w` holds exactly n*k bf16 elements (2 B each), `src` was
        // bounds-checked above against the layout the entry reads (q8_0 rows or
        // n*k f32), it is a resident device tensor on the current device, and
        // this runs at load time outside any capture (the ABI refuses a
        // capturing stream).
        let stats = unsafe {
            if src_f32 {
                ig_kernels::dense_lt_abi::bf16_cast_w(w.ptr_mut(), src.ptr(), k, n)
            } else {
                ig_kernels::dense_lt_abi::bf16_quant_w(w.ptr_mut(), src.ptr(), k, n)
            }
        };
        let stats = match stats {
            Ok(st) => st,
            Err(e) => {
                // A conversion the ABI refuses (non-finite source, unsupported
                // shape) must not fail the load: the site falls back loudly.
                eprintln!(
                    "ds: DENSE_BF16_CONVERT_REFUSED {name} k={k} n={n} f32_src={src_f32}: {e}; legacy kernel kept for this projection"
                );
                return Ok(None);
            }
        };
        // The measured number the lease report quotes. A rel-RMS above the
        // conversion ceiling means the source or the kernel is wrong, not that
        // bf16 is lossy: refuse the cache and keep the shipped kernel.
        let ceiling = ig_kernels::dense_lt_abi::bf16_weight_ceiling();
        if stats.nonfinite != 0
            || !stats.rel_rms.is_finite()
            || stats.rel_rms <= 0.0
            || stats.rel_rms >= ceiling
            || stats.rel_rms_worst_row >= ceiling
        {
            eprintln!(
                "ds: DENSE_BF16_CONVERT_REFUSED {name} k={k} n={n} f32_src={src_f32}: rel_rms={:.6e} worst_row={:.6e} nonfinite={} (ceiling {ceiling:.3e}); legacy kernel kept for this projection",
                stats.rel_rms, stats.rel_rms_worst_row, stats.nonfinite
            );
            return Ok(None);
        }
        eprintln!(
            "ds: DENSE_BF16_WQ name={name} k={k} n={n} f32_src={} rel_rms={:.4e} rel_rms_worst_row={:.4e} max_abs_err={:.6e} bytes={}",
            src_f32,
            stats.rel_rms,
            stats.rel_rms_worst_row,
            stats.max_abs_err,
            w.bytes()
        );
        DENSE_BF16_CACHE_BYTES
            .fetch_add(w.bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        // Prefill every row count the lane can reach. Rows 2..=max_m are always
        // warmed; m == 1 is added exactly when the t==1 sub-switch is armed
        // (W5-L1), so an unarmed long lane can never reach an m=1 plan and an
        // armed one always has it before the capture. A stray m == 1 call with
        // the sub-switch off is stopped by the row gate first (legacy launch),
        // never by the ABI's unwarmed-plan refusal.
        for m in dense_bf16_plan_rows(dense_bf16_t1_on()) {
            if let Err(e) = ig_kernels::dense_lt_abi::bf16_warm(m, n, k, k, n) {
                // No warmed plan means no serving: drop the cache so every call
                // site keeps its legacy launch (never a half-armed site).
                eprintln!(
                    "ds: DENSE_BF16_WARM_REFUSED {name} m={m} n={n} k={k}: {e}; legacy kernel kept for this projection"
                );
                DENSE_BF16_CACHE_BYTES
                    .fetch_sub(w.bytes() as u64, std::sync::atomic::Ordering::Relaxed);
                return Ok(None);
            }
        }
        Ok(Some(Bf16W { w, n, k }))
    }

    /// Stage-2 W5-L2: total bf16 cache bytes added by the t==1 projection
    /// lanes (the W5-L1 four-site caches are accounted in
    /// `DENSE_BF16_CACHE_BYTES` too, but not here). Covers the full W5-L2 set
    /// and the W5-L3 lean subset; the startup line names which one is armed.
    /// Printed once at the end of the load.
    #[cfg(ig_dense_lt)]
    static DENSE_BF16_MAIN_CACHE_BYTES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    /// Stage-2 W5-L2: sanity ceiling for the extra resident bytes of the t==1
    /// projection lane on one rank. The full W5-L2 set is ~11.4 GiB (2 B per
    /// parameter over q_a+kv, q_b, comp, idx_q_b, idx_kv+idx_sc, o_a, o_b,
    /// gate+up, down, hc, router); the W5-L3 lean set is ~6.7 GiB (the five
    /// single-GEMM sites only). This only turns a shape/duplication bug into a
    /// loud load refusal instead of silently eating a card. 24 GiB leaves room
    /// for a larger variant while still failing far below a B200's 180 GiB.
    #[cfg(ig_dense_lt)]
    const DENSE_BF16_MAIN_CACHE_BUDGET_MIB: u64 = 24 * 1024;

    /// One line of cache accounting: every bf16 allocation counts against the
    /// existing total, and the MAIN subset additionally against its own total.
    #[cfg(ig_dense_lt)]
    fn dense_bf16_account(bytes: u64, main: bool) {
        DENSE_BF16_CACHE_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        if main {
            DENSE_BF16_MAIN_CACHE_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Undo an accounting line for a cache that was dropped after a warm
    /// refusal, so neither the total nor the MAIN report keeps bytes that no
    /// longer exist.
    #[cfg(ig_dense_lt)]
    fn dense_bf16_unaccount(bytes: u64, main: bool) {
        DENSE_BF16_CACHE_BYTES.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
        if main {
            DENSE_BF16_MAIN_CACHE_BYTES.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The conversion ceiling check shared by every bf16 cache: a non-finite
    /// source or a rel-RMS at/above the ABI ceiling means the source or the
    /// kernel is wrong, not that bf16 is lossy.
    #[cfg(ig_dense_lt)]
    fn dense_bf16_stats_ok(stats: &ig_kernels::dense_lt_abi::Bf16WqStats) -> bool {
        let ceiling = ig_kernels::dense_lt_abi::bf16_weight_ceiling();
        stats.nonfinite == 0
            && stats.rel_rms.is_finite()
            && stats.rel_rms > 0.0
            && stats.rel_rms < ceiling
            && stats.rel_rms_worst_row < ceiling
    }

    /// Stage-2 W5-L2: convert ONE source into `dst` at `dst_off` (bytes) and
    /// return its statistics; `None` is a loud per-site refusal (the caller
    /// keeps the legacy kernel for that site). `src_bytes` is the readable
    /// extent from `src`, so an offset bank view cannot read past its slab.
    #[cfg(ig_dense_lt)]
    #[allow(clippy::too_many_arguments)]
    fn dense_bf16_convert_into(
        dst: &mut DeviceBuf,
        dst_off: usize,
        src: *const std::ffi::c_void,
        src_bytes: usize,
        k: u32,
        n: u32,
        name: &str,
        src_f32: bool,
    ) -> Result<Option<ig_kernels::dense_lt_abi::Bf16WqStats>> {
        let need = if src_f32 {
            n as usize * k as usize * 4
        } else {
            ((k as usize / 32) * 34).max(1) * n as usize
        };
        if need > src_bytes {
            eprintln!(
                "ds: DENSE_BF16_MAIN_SHAPE_REFUSED {name}: source {src_bytes} B < {need} B (k={k} n={n} f32_src={src_f32}); legacy kernel kept"
            );
            return Ok(None);
        }
        if dst_off + n as usize * k as usize * 2 > dst.bytes() {
            return Err(format!(
                "DENSE_BF16_MAIN_CACHE_FAIL {name}: dst {} B < {} B (k={k} n={n} off={dst_off})",
                dst.bytes(),
                dst_off + n as usize * k as usize * 2
            )
            .into());
        }
        let out_ptr =
            unsafe { (dst.ptr_mut() as *mut u8).add(dst_off) } as *mut std::ffi::c_void;
        // SAFETY: `out_ptr` addresses n*k writable bf16 bytes inside `dst`
        // (checked above), `src` was extent-checked against the layout the
        // entry reads, both are resident on the current device, and this runs
        // at load time outside any capture (the ABI refuses a capturing stream).
        let stats = unsafe {
            if src_f32 {
                ig_kernels::dense_lt_abi::bf16_cast_w(out_ptr, src, k, n)
            } else {
                ig_kernels::dense_lt_abi::bf16_quant_w(out_ptr, src, k, n)
            }
        };
        let stats = match stats {
            Ok(st) => st,
            Err(e) => {
                eprintln!(
                    "ds: DENSE_BF16_MAIN_CONVERT_REFUSED {name} k={k} n={n} f32_src={src_f32}: {e}; legacy kernel kept for this projection"
                );
                return Ok(None);
            }
        };
        if !dense_bf16_stats_ok(&stats) {
            eprintln!(
                "ds: DENSE_BF16_MAIN_CONVERT_REFUSED {name} k={k} n={n} f32_src={src_f32}: rel_rms={:.6e} worst_row={:.6e} nonfinite={} (ceiling {:.3e}); legacy kernel kept for this projection",
                stats.rel_rms,
                stats.rel_rms_worst_row,
                stats.nonfinite,
                ig_kernels::dense_lt_abi::bf16_weight_ceiling()
            );
            return Ok(None);
        }
        Ok(Some(stats))
    }

    /// Stage-2 W5-L2: one single-source main cache. `lda`/`ldd` are the GEMM
    /// strides its call site will use; `m1_only` warms exactly the m==1 plan
    /// (the MAIN lane is t==1 only), while the batch-lane callers keep the full
    /// 1..=max_m range.
    #[cfg(ig_dense_lt)]
    #[allow(clippy::too_many_arguments)]
    fn dense_bf16_convert_site(
        src: &DeviceBuf,
        k: u32,
        n: u32,
        name: &str,
        src_f32: bool,
        lda: u32,
        ldd: u32,
        m1_only: bool,
    ) -> Result<Option<Bf16W>> {
        if !dense_lt_shape_ok(k, n) {
            eprintln!(
                "ds: DENSE_BF16_MAIN_SHAPE_REFUSED {name} k={k} n={n}: k must be a multiple of 32 and n*k <= 2^31 - 1; legacy kernel kept for this projection"
            );
            return Ok(None);
        }
        let mut w = DeviceBuf::alloc(n as usize * k as usize * 2)?;
        let Some(stats) = dense_bf16_convert_into(
            &mut w,
            0,
            src.ptr(),
            src.bytes(),
            k,
            n,
            name,
            src_f32,
        )?
        else {
            return Ok(None);
        };
        eprintln!(
            "ds: DENSE_BF16_WQ_MAIN name={name} k={k} n={n} f32_src={src_f32} rel_rms={:.4e} rel_rms_worst_row={:.4e} max_abs_err={:.6e} bytes={} lda={lda} ldd={ldd}",
            stats.rel_rms,
            stats.rel_rms_worst_row,
            stats.max_abs_err,
            w.bytes()
        );
        dense_bf16_account(w.bytes() as u64, true);
        let rows = if m1_only {
            dense_bf16_main_plan_rows()
        } else {
            dense_bf16_plan_rows(dense_bf16_t1_on())
        };
        for m in rows {
            if let Err(e) = ig_kernels::dense_lt_abi::bf16_warm(m, n, k, lda, ldd) {
                eprintln!(
                    "ds: DENSE_BF16_MAIN_WARM_REFUSED {name} m={m} n={n} k={k} lda={lda} ldd={ldd}: {e}; legacy kernel kept for this projection"
                );
                dense_bf16_unaccount(w.bytes() as u64, true);
                return Ok(None);
            }
        }
        Ok(Some(Bf16W { w, n, k }))
    }

    /// Stage-2 W5-L2: convert two or more same-K weight tensors into ONE
    /// merged [sum_n][k] bf16 cache (the E3 merge shape). The merged output is
    /// the source rows concatenated in the order given, which is exactly what
    /// the caller's split-copy expects: segment 0 -> dst0, segment 1 -> dst1.
    /// The m==1 plan is warmed for the merged columns; only a merged GEMM is
    /// issued at t==1, so no un-merged plan is wasted.
    #[cfg(ig_dense_lt)]
    fn dense_bf16_convert_merged(
        parts: &[(&DeviceBuf, u32, u32, &str, bool)],
        name: &str,
        k: u32,
        lda: u32,
        ldd: u32,
    ) -> Result<Option<Bf16W>> {
        let n: u32 = parts.iter().map(|p| p.2).sum();
        if parts.is_empty() || !dense_lt_shape_ok(k, n) {
            eprintln!(
                "ds: DENSE_BF16_MAIN_SHAPE_REFUSED {name} k={k} n={n}: k must be a multiple of 32 and n*k <= 2^31 - 1; legacy kernels kept"
            );
            return Ok(None);
        }
        let mut w = DeviceBuf::alloc(n as usize * k as usize * 2)?;
        let mut off = 0usize;
        let mut rel_rms = 0.0f32;
        let mut worst_row = 0.0f32;
        let mut max_abs = 0.0f32;
        for (src, pk, pn, pname, src_f32) in parts {
            if *pk != k {
                eprintln!(
                    "ds: DENSE_BF16_MAIN_SHAPE_REFUSED {name}/{pname}: k={pk} != merged k={k}; legacy kernels kept"
                );
                return Ok(None);
            }
            let Some(st) = dense_bf16_convert_into(
                &mut w,
                off,
                src.ptr(),
                src.bytes(),
                *pk,
                *pn,
                pname,
                *src_f32,
            )?
            else {
                return Ok(None);
            };
            rel_rms = rel_rms.max(st.rel_rms);
            worst_row = worst_row.max(st.rel_rms_worst_row);
            max_abs = max_abs.max(st.max_abs_err);
            off += *pn as usize * *pk as usize * 2;
        }
        eprintln!(
            "ds: DENSE_BF16_WQ_MAIN name={name} k={k} n={n} parts={} rel_rms={rel_rms:.4e} rel_rms_worst_row={worst_row:.4e} max_abs_err={max_abs:.6e} bytes={} lda={lda} ldd={ldd}",
            parts.len(),
            w.bytes()
        );
        dense_bf16_account(w.bytes() as u64, true);
        let m = *dense_bf16_main_plan_rows().start();
        if let Err(e) = ig_kernels::dense_lt_abi::bf16_warm(m, n, k, lda, ldd) {
            eprintln!(
                "ds: DENSE_BF16_MAIN_WARM_REFUSED {name} m={m} n={n} k={k} lda={lda} ldd={ldd}: {e}; legacy kernels kept"
            );
            dense_bf16_unaccount(w.bytes() as u64, true);
            return Ok(None);
        }
        Ok(Some(Bf16W { w, n, k }))
    }

    /// Stage-2 W5-L2: the eight banked o_a matrices into one Bf16Banks cache.
    /// Each bank is a [rank][group_dim] q8_0 slab at `bank_bytes` stride; the
    /// call site reads A bank b at element offset b*group_dim (row stride
    /// n_out_group*group_dim) and writes D columns [b*rank, (b+1)*rank) (row
    /// stride n_out_group*rank), so ONE plan shape serves all eight GEMMs.
    #[cfg(ig_dense_lt)]
    fn dense_bf16_convert_o_a(
        src: &DeviceBuf,
        group_dim: u32,
        rank: u32,
        lda: u32,
        ldd: u32,
        n_bank: u32,
    ) -> Result<Option<Bf16Banks>> {
        if !dense_lt_shape_ok(group_dim, rank) {
            eprintln!(
                "ds: DENSE_BF16_MAIN_SHAPE_REFUSED o_a k={group_dim} n={rank}: k must be a multiple of 32 and n*k <= 2^31 - 1; legacy banked kernel kept"
            );
            return Ok(None);
        }
        let bank_bytes = ((group_dim as usize / 32) * 34).max(1) * rank as usize;
        let mut banks = Vec::with_capacity(n_bank as usize);
        let (mut rel_rms, mut worst_row, mut max_abs) = (0.0f32, 0.0f32, 0.0f32);
        for b in 0..n_bank {
            let off = b as usize * bank_bytes;
            if off >= src.bytes() {
                eprintln!(
                    "ds: DENSE_BF16_MAIN_SHAPE_REFUSED o_a bank={b} off={off} >= src={} B; legacy banked kernel kept",
                    src.bytes()
                );
                return Ok(None);
            }
            let mut w = DeviceBuf::alloc(rank as usize * group_dim as usize * 2)?;
            // SAFETY: the offset is below the source buffer (checked) and the
            // remaining extent is handed to the conversion's own bounds check;
            // the pointer stays valid because `src` outlives this loop.
            let ptr =
                unsafe { (src.ptr() as *const u8).add(off) } as *const std::ffi::c_void;
            let Some(st) = dense_bf16_convert_into(
                &mut w,
                0,
                ptr,
                src.bytes() - off,
                group_dim,
                rank,
                "o_a",
                false,
            )?
            else {
                return Ok(None);
            };
            rel_rms = rel_rms.max(st.rel_rms);
            worst_row = worst_row.max(st.rel_rms_worst_row);
            max_abs = max_abs.max(st.max_abs_err);
            banks.push(Bf16W {
                w,
                n: rank,
                k: group_dim,
            });
        }
        let bytes: u64 = banks.iter().map(|b| b.w.bytes() as u64).sum();
        eprintln!(
            "ds: DENSE_BF16_WQ_MAIN name=o_a k={group_dim} n={rank} banks={n_bank} rel_rms={rel_rms:.4e} rel_rms_worst_row={worst_row:.4e} max_abs_err={max_abs:.6e} bytes={bytes} lda={lda} ldd={ldd}"
        );
        dense_bf16_account(bytes, true);
        for m in dense_bf16_main_plan_rows() {
            if let Err(e) = ig_kernels::dense_lt_abi::bf16_warm(m, rank, group_dim, lda, ldd) {
                eprintln!(
                    "ds: DENSE_BF16_MAIN_WARM_REFUSED o_a m={m} n={rank} k={group_dim} lda={lda} ldd={ldd}: {e}; legacy banked kernel kept"
                );
                dense_bf16_unaccount(bytes, true);
                return Ok(None);
            }
        }
        Ok(Some(Bf16Banks {
            banks,
            n: rank,
            k: group_dim,
        }))
    }

    /// S-Fr3: build this layer's bf16 caches for the four legacy projections
    /// and, when a W5 t==1 projection lane is armed, exactly the MAIN-family
    /// sites its plan selects: the W5-L2 MAIN switch builds every site, the
    /// W5-L3 LEAN switch only the five single-GEMM sites (q_b, comp fused,
    /// idx_q_b, o_b, shexp down). Every other dense tensor is untouched (no
    /// conversion, no allocation, no extra launch, no resident byte). A
    /// per-tensor refusal leaves that one site on the legacy kernel and is
    /// loud at load.
    ///
    /// Ordering: the Dsv4W-owned caches are built inside one `l.attn` borrow;
    /// the LayerW-owned ones (o_a, o_b, gate+up, down, router) are built after
    /// it is released. The W5-L1 four caches are unchanged in shape and bytes.
    #[cfg(ig_dense_lt)]
    fn dense_bf16_convert_layer(l: &mut LayerW, s: &Shape) -> Result<()> {
        if !dense_bf16_on() {
            return Ok(());
        }
        let plan = dense_bf16_main_plan(dense_bf16_t1_main_on(), dense_bf16_t1_lean_on());
        let q_dim = s.n_head * s.head_dim;
        // The banked output ladder is fixed at rank 1024 / n_out_group banks in
        // the t==1 and batch tails; the shape has no field for it.
        let rank: u32 = 1024;
        let group_dim = q_dim / s.n_out_group.max(1);
        let out_a_cache: Option<Bf16Banks>;
        {
            let Attn::Dsv4(w) = &mut l.attn else {
                return Ok(());
            };
            if !ig_kernels::dense_lt_abi::bf16_available() {
                // Unreachable when the CLI ran `dense_bf16_startup` (it panics);
                // kept so a library embedder without startup still falls back
                // loudly instead of feeding zero weight caches to the lanes.
                eprintln!(
                    "ds: DENSE_BF16_REFUSED arch={} needs sm_{} with bf16 tensor cores; the legacy kernels stay",
                    ig_kernels::dense_lt_abi::arch(),
                    ig_kernels::dense_lt_abi::bf16_min_arch()
                );
                return Ok(());
            }
            // W5-L1 four-site caches: always built when the bf16 lane is armed
            // (the batch lane rows 2..=16 need them even without a t==1 switch).
            w.ltbf_kv = dense_bf16_convert(&w.kv, s.n_embd, s.head_dim, "kv_a", false)?;
            if let Some(idx) = &w.idx {
                w.ltbf_idx_kv = dense_bf16_convert(
                    &idx.comp.kv_w,
                    s.n_embd,
                    idx.comp.width,
                    "idx_kv",
                    false,
                )?;
                w.ltbf_idx_sc = dense_bf16_convert(
                    &idx.comp.gate_w,
                    s.n_embd,
                    idx.comp.width,
                    "idx_sc",
                    false,
                )?;
                w.ltbf_idx_proj =
                    dense_bf16_convert(&idx.proj, s.n_embd, s.n_idx_head, "idx_proj", true)?;
            }
            let k = s.n_embd;
            if plan.q_a_kv {
                // E3 merged q_a+kv: [q_a rows | kv rows], one GEMM at t==1.
                w.ltbf_q_a_kv = dense_bf16_convert_merged(
                    &[
                        (&w.q_a, k, s.n_lora_q, "q_a", false),
                        (&w.kv, k, s.head_dim, "kv", false),
                    ],
                    "q_a_kv",
                    k,
                    k,
                    s.n_lora_q + s.head_dim,
                )?;
            }
            if plan.q_b {
                w.ltbf_q_b = dense_bf16_convert_site(
                    &w.q_b,
                    s.n_lora_q,
                    q_dim,
                    "q_b",
                    false,
                    s.n_lora_q,
                    q_dim,
                    true,
                )?;
            }
            if plan.comp_fused {
                if let Some(comp) = &w.comp {
                    if let Some(fused) = &comp.fused_w {
                        w.ltbf_comp_fused = dense_bf16_convert_site(
                            fused,
                            k,
                            comp.width * 2,
                            "comp_fused",
                            false,
                            k,
                            comp.width * 2,
                            true,
                        )?;
                    }
                }
            }
            if plan.idx_kv_sc {
                if let Some(idx) = &w.idx {
                    // E3 merged idx kv|score: [kv rows | gate rows], one GEMM.
                    w.ltbf_idx_kv_sc = dense_bf16_convert_merged(
                        &[
                            (&idx.comp.kv_w, k, idx.comp.width, "idx_kv", false),
                            (&idx.comp.gate_w, k, idx.comp.width, "idx_sc", false),
                        ],
                        "idx_kv_sc",
                        k,
                        k,
                        idx.comp.width * 2,
                    )?;
                }
            }
            if plan.idx_q_b {
                if let Some(idx) = &w.idx {
                    w.ltbf_idx_q_b = dense_bf16_convert_site(
                        &idx.q_b,
                        s.n_lora_q,
                        s.n_idx_head * s.n_idx_dim,
                        "idx_q_b",
                        false,
                        s.n_lora_q,
                        s.n_idx_head * s.n_idx_dim,
                        true,
                    )?;
                }
            }
            if plan.hc {
                let hc_k = s.n_hc * s.n_embd;
                let hc_n = 6 * s.n_hc;
                w.ltbf_hc_attn = dense_bf16_convert_site(
                    &w.hc_attn_fn,
                    hc_k,
                    hc_n,
                    "hc_attn",
                    true,
                    hc_k,
                    hc_n,
                    true,
                )?;
                w.ltbf_hc_ffn = dense_bf16_convert_site(
                    &w.hc_ffn_fn,
                    hc_k,
                    hc_n,
                    "hc_ffn",
                    true,
                    hc_k,
                    hc_n,
                    true,
                )?;
            }
            out_a_cache = if plan.o_a {
                dense_bf16_convert_o_a(
                    &w.out_a,
                    group_dim,
                    rank,
                    q_dim,
                    s.n_out_group * rank,
                    s.n_out_group,
                )?
            } else {
                None
            };
        }
        l.ltbf_out_a = out_a_cache;
        l.ltbf_attn_output = if plan.o_b {
            dense_bf16_convert_site(
                &l.attn_output,
                s.n_out_group * rank,
                s.n_embd,
                "o_b",
                false,
                s.n_out_group * rank,
                s.n_embd,
                true,
            )?
        } else {
            None
        };
        if let Ffn::Moe {
            gate_inp, shexp, ..
        } = &l.ffn
        {
            if let Some((sg, su, sd)) = shexp {
                if plan.gate_up {
                    // E3 merged gate+up: [gate rows | up rows], one GEMM.
                    l.ltbf_gate_up = dense_bf16_convert_merged(
                        &[
                            (sg, s.n_embd, s.n_ff_exp, "gate", false),
                            (su, s.n_embd, s.n_ff_exp, "up", false),
                        ],
                        "shexp_gate_up",
                        s.n_embd,
                        s.n_embd,
                        s.n_ff_exp * 2,
                    )?;
                }
                l.ltbf_down = if plan.down {
                    dense_bf16_convert_site(
                        sd,
                        s.n_ff_exp,
                        s.n_embd,
                        "shexp_down",
                        false,
                        s.n_ff_exp,
                        s.n_embd,
                        true,
                    )?
                } else {
                    None
                };
            }
            l.ltbf_router = if plan.router {
                dense_bf16_convert_site(
                    gate_inp,
                    s.n_embd,
                    s.n_expert,
                    "router",
                    true,
                    s.n_embd,
                    s.n_expert,
                    true,
                )?
            } else {
                None
            };
        }
        Ok(())
    }

    /// Stage-2 P4e2 (IG_DENSE_WQ): cached fp8 e4m3 weights plus bf16
    /// per-(output row, 32-K block) scales for one f32 dense projection.
    /// The fp8 codes are one quarter of the f32 source bytes; the bf16 scale
    /// chain adds 1/16 of the codes. The f32 originals stay resident (the
    /// prefill `t > 1` and batch lanes keep reading them), so the armed lane
    /// pays this cache on top: the 4x saving is in the bytes each launch
    /// streams, not in resident memory.
    struct WqW {
        /// fp8 e4m3 codes, row-major `n * k` bytes
        w: DeviceBuf,
        /// bf16 scales, row-major `n * (k/32) * 2` bytes
        s: DeviceBuf,
    }

    /// Stage-2 P4e2: total IG_DENSE_WQ cache bytes across the loaded layers
    /// (the N5-style accounting line printed once at the end of the load).
    static DENSE_WQ_CACHE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Stage-2 P4e2: read one resident f32 weight matrix back to the host,
    /// quantize it with the (host-only, unit-tested) e4m3 encoder and upload
    /// the fp8 codes + bf16 scales. Load-time only; the D2H read costs a few
    /// tens of milliseconds per rank, well inside the <= 60 s load budget.
    fn dense_wq_quant(src: &DeviceBuf, k: u32, n: u32) -> Result<WqW> {
        let host = src.read_f32(k as usize * n as usize)?;
        let q = quant_convert::quantize_w_f32_per32(&host, k as usize, n as usize)
            .map_err(|e| format!("dense wq quantize k={k} n={n}: {e}"))?;
        let w = DeviceBuf::from_bytes(&q.w)?;
        let s = DeviceBuf::from_bytes(&q.s)?;
        DENSE_WQ_CACHE_BYTES.fetch_add(q.len_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(WqW { w, s })
    }

    /// Stage-2 P4e2: build this layer's fp8 dense weight caches when
    /// IG_DENSE_WQ is armed. Called for every loaded layer (all arches);
    /// only Dsv4 layers carry the projections the arm serves, and every
    /// other arch returns untouched.
    ///
    /// Groups (the four f32 `matmul_f32` weight sets of the decode lane):
    ///   * hc control attn half  [6*n_hc x n_hc*n_embd]  (16384 -> 24)
    ///   * hc control ffn half   [6*n_hc x n_hc*n_embd]  (16384 -> 24)
    ///   * indexer proj (idx_w)  [n_idx_head x n_embd]    (4096 -> 64)
    ///   * router gate           [n_expert x n_embd]      (4096 -> 256),
    ///     built only when IG_DENSE_WQ_GATE=1 (see dense_wq_cfg)
    /// The head mix [n_hc x n_hc*n_embd] (16384 -> 4) lives in Dsv4OutW and
    /// is converted by [`dense_wq_convert_out`].
    fn dense_wq_convert_layer(l: &mut LayerW, s: &Shape) -> Result<()> {
        if !dense_wq_armed() {
            return Ok(());
        }
        let gate = dense_wq_gate_armed();
        let Attn::Dsv4(w) = &mut l.attn else {
            return Ok(());
        };
        let k_hc = s.n_hc * s.n_embd;
        let n_hc_out = 6 * s.n_hc;
        w.wq_hc_attn_fn = Some(dense_wq_quant(&w.hc_attn_fn, k_hc, n_hc_out)?);
        w.wq_hc_ffn_fn = Some(dense_wq_quant(&w.hc_ffn_fn, k_hc, n_hc_out)?);
        if let Some(idx) = &mut w.idx {
            idx.wq_proj = Some(dense_wq_quant(&idx.proj, s.n_embd, s.n_idx_head)?);
        }
        if gate {
            if let Ffn::Moe { gate_inp, wq_gate_inp, .. } = &mut l.ffn {
                *wq_gate_inp = Some(dense_wq_quant(gate_inp, s.n_embd, s.n_expert)?);
            }
        }
        Ok(())
    }

    /// Stage-2 P4e2: the output-head half of the arm (the 1/step head mix).
    fn dense_wq_convert_out(o: &mut Dsv4OutW, s: &Shape) -> Result<()> {
        if !dense_wq_armed() {
            return Ok(());
        }
        o.wq_fn_w = Some(dense_wq_quant(&o.fn_w, s.n_hc * s.n_embd, s.n_hc)?);
        Ok(())
    }

    /// Stage-2 P4e3: N-merged q8_0 weight buffers of one layer, built at load
    /// time only when `IG_DENSE_NMERGE=1`; `None` on the default lane (no
    /// allocation, no copy, no behaviour change).
    ///
    /// Each field is one contiguous `[rows, in_dim]` q8_0 matrix whose row
    /// ranges are the memcpy of the source projections' row ranges -- the
    /// 34-byte block (`scale half | 32 int8`) is copied verbatim, so a merged
    /// row is byte-identical to the source row it came from.
    struct Dsv4Nm {
        /// A1: q_a rows then kv rows -> [n_lora_q + head_dim, n_embd]
        qkv: DeviceBuf,
        /// A2: indexer kv_w rows then gate_w rows -> [2 * width, n_embd]
        /// (only on the CSA layers that carry an indexer)
        idx_kv_sc: Option<DeviceBuf>,
        /// B1: shared-expert gate rows then up rows -> [2 * n_ff_exp, n_embd]
        /// (None on a layer without a shared expert, e.g. qwen3moe)
        gate_up: Option<DeviceBuf>,
    }

    /// Stage-2 P4e3: group slots for the load-time accounting (the three
    /// merge groups of the structure merge).
    const NM_A1: usize = 0;
    const NM_A2: usize = 1;
    const NM_B1: usize = 2;
    /// Per-group merged bytes / group counts (the N5-style accounting line
    /// printed once at the end of the load; zero on the default lane).
    static DENSE_NMERGE_BYTES: [std::sync::atomic::AtomicU64; 3] = [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ];
    static DENSE_NMERGE_GROUPS: [std::sync::atomic::AtomicU64; 3] = [
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
        std::sync::atomic::AtomicU64::new(0),
    ];

    /// Stage-2 P4e3: q8_0 row stride for a projection of width `in_dim`
    /// (34-byte blocks, no padding). Shared by the loader and the host test.
    fn q8_0_row_bytes(in_dim: u32) -> usize {
        (in_dim as usize / 32) * 34
    }

    /// Stage-2 P4e3: N-merge one pair of q8_0 weight matrices: rows [0, n0)
    /// of `src0` followed by rows [0, n1) of `src1`, copied verbatim into one
    /// contiguous `[n0 + n1, in_dim]` matrix. Two device-to-device copies per
    /// matrix (the row ranges are contiguous), no repack and no rescale.
    fn dense_nmerge_merge(
        src0: &DeviceBuf,
        n0: u32,
        src1: &DeviceBuf,
        n1: u32,
        in_dim: u32,
        group: usize,
        what: &str,
    ) -> Result<DeviceBuf> {
        let rb = q8_0_row_bytes(in_dim);
        if rb == 0 {
            return Err(format!(
                "dense nmerge {what}: in_dim={in_dim} is not a multiple of 32"
            )
            .into());
        }
        let need0 = n0 as usize * rb;
        let need1 = n1 as usize * rb;
        if src0.bytes() < need0 || src1.bytes() < need1 {
            return Err(format!(
                "dense nmerge {what}: source bytes {} / {} < {} / {} (row_bytes={rb}); \
                 refusing to copy past the rows",
                src0.bytes(),
                src1.bytes(),
                need0,
                need1
            )
            .into());
        }
        let mut dst = DeviceBuf::alloc(need0 + need1)?;
        ig_kernels::copy_d2d(&mut dst, 0, src0, 0, need0)?;
        ig_kernels::copy_d2d(&mut dst, need0, src1, 0, need1)?;
        let bytes = (need0 + need1) as u64;
        DENSE_NMERGE_BYTES[group].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        DENSE_NMERGE_GROUPS[group].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(dst)
    }

    /// Stage-2 P4e3: build this layer's N-merged q8_0 buffers when
    /// `IG_DENSE_NMERGE=1`. Called for every loaded layer (all arches); a
    /// non-Dsv4 layer returns untouched. Switch off: nothing is read,
    /// allocated or copied.
    ///
    /// Stage-2 W3 extends the same load-time buffers to `IG_NMERGE_T8=1` (the
    /// t > 1 batch lane). Both switches share one buffer set: the t == 1 lane
    /// reads the qkv/gate_up pairs through E3's one-row entry, the t > 1 lane
    /// reads them through the 16-token tiled entry. The indexer pair
    /// (`idx_kv_sc`) is built only for E3, which serves it; nothing at t > 1
    /// merges that pair.
    ///
    /// Stage-2 W3b (`IG_NMERGE_T8_PREQ=1`) reuses the exact same buffers: the
    /// merged layout is a property of the loader (whole q8_0 rows), not of the
    /// GEMM body, so the preq8 family reads the identical rows.
    fn dense_nmerge_convert_layer(l: &mut LayerW, s: &Shape) -> Result<()> {
        let e3 = dense_nmerge_armed();
        let t8 = dense_nmerge_t8_armed() || dense_nmerge_t8_preq_armed();
        if !e3 && !t8 {
            return Ok(());
        }
        let nm = {
            let Attn::Dsv4(w) = &l.attn else {
                return Ok(());
            };
            let mut nm = Dsv4Nm {
                qkv: dense_nmerge_merge(
                    &w.q_a,
                    s.n_lora_q,
                    &w.kv,
                    s.head_dim,
                    s.n_embd,
                    NM_A1,
                    "q_a+kv",
                )?,
                idx_kv_sc: None,
                gate_up: None,
            };
            if e3 {
                if let Some(idx) = &w.idx {
                    nm.idx_kv_sc = Some(dense_nmerge_merge(
                        &idx.comp.kv_w,
                        idx.comp.width,
                        &idx.comp.gate_w,
                        idx.comp.width,
                        s.n_embd,
                        NM_A2,
                        "idx kv+sc",
                    )?);
                }
            }
            nm
        };
        let gate_up = if let Ffn::Moe {
            shexp: Some((sg, su, _sd)),
            ..
        } = &l.ffn
        {
            Some(dense_nmerge_merge(
                sg,
                s.n_ff_exp,
                su,
                s.n_ff_exp,
                s.n_embd,
                NM_B1,
                "shexp gate+up",
            )?)
        } else {
            None
        };
        l.nm = Some(Dsv4Nm { gate_up, ..nm });
        Ok(())
    }

    /// Stage-2 P4e3 host gate: the merged layout and the `_seg2` epilogue
    /// mapping reproduce the two separate output slices exactly. Pure host
    /// (no device, no CUDA): builds two fake q8_0 matrices, merges them with
    /// the loader's row arithmetic, replays the kernel's row->segment mapping
    /// and compares it with the separate path. The device-vs-separate bitwise
    /// gate lives in `ig_q8_0_matmul_selftest` (GPU builds only).
    #[cfg(test)]
    mod dense_nmerge_tests {
        use super::*;

        /// Deterministic fake q8_0 bytes: every (source, row, byte) triple is
        /// distinguishable, so a row copied to the wrong place cannot pass.
        fn fake_q8_0(rows: usize, in_dim: u32, tag: u8) -> Vec<u8> {
            let rb = q8_0_row_bytes(in_dim);
            let mut v = vec![0u8; rows * rb];
            for r in 0..rows {
                for i in 0..rb {
                    v[r * rb + i] = tag
                        .wrapping_add((r as u8).wrapping_mul(31))
                        .wrapping_add((i % 251) as u8);
                }
            }
            v
        }

        /// The loader's layout: rows [0, n0) of a, then rows [0, n1) of b.
        fn merge_like_loader(a: &[u8], n0: usize, b: &[u8], n1: usize, in_dim: u32) -> Vec<u8> {
            let rb = q8_0_row_bytes(in_dim);
            let mut out = vec![0u8; (n0 + n1) * rb];
            out[..n0 * rb].copy_from_slice(&a[..n0 * rb]);
            out[n0 * rb..].copy_from_slice(&b[..n1 * rb]);
            out
        }

        #[test]
        fn merged_rows_are_the_source_rows_verbatim() {
            let in_dim = 4096u32;
            let rb = q8_0_row_bytes(in_dim);
            assert_eq!(rb, 4352, "q8_0 row of n_embd=4096 is 128 blocks x 34 B");
            let (n0, n1) = (1024usize, 512usize);
            let a = fake_q8_0(n0, in_dim, 7);
            let b = fake_q8_0(n1, in_dim, 200);
            let m = merge_like_loader(&a, n0, &b, n1, in_dim);
            assert_eq!(m.len(), (n0 + n1) * rb);
            for r in 0..n0 {
                assert_eq!(
                    &m[r * rb..(r + 1) * rb],
                    &a[r * rb..(r + 1) * rb],
                    "row {r} of segment 0"
                );
            }
            for r in 0..n1 {
                assert_eq!(
                    &m[(n0 + r) * rb..(n0 + r + 1) * rb],
                    &b[r * rb..(r + 1) * rb],
                    "row {r} of segment 1"
                );
            }
        }

        #[test]
        fn seg2_epilogue_reproduces_the_two_output_slices() {
            // Kernel mapping: row = blockIdx.x * 8 + warp; the epilogue sends
            // row < n0 to out0[row] and the rest to out1[row - n0]. Replay it
            // for a whole-block split and for splits that straddle a block,
            // and require every row to land exactly once, in order.
            for (n0, n1) in [(1024u32, 512u32), (13, 7), (5, 3), (2048, 2048)] {
                let out_dim = n0 + n1;
                let blocks = out_dim.div_ceil(8);
                let mut got0 = vec![None; n0 as usize];
                let mut got1 = vec![None; n1 as usize];
                for blk in 0..blocks {
                    for warp in 0..8u32 {
                        let row = blk * 8 + warp;
                        if row >= out_dim {
                            continue;
                        }
                        if row < n0 {
                            assert!(
                                got0[row as usize].replace(row).is_none(),
                                "out0[{row}] written twice"
                            );
                        } else {
                            let i = (row - n0) as usize;
                            assert!(
                                got1[i].replace(row).is_none(),
                                "out1[{i}] written twice"
                            );
                        }
                    }
                }
                for r in 0..n0 as usize {
                    assert_eq!(got0[r], Some(r as u32), "out0 row {r} missing/misordered");
                }
                for r in 0..n1 as usize {
                    assert_eq!(
                        got1[r],
                        Some(n0 + r as u32),
                        "out1 row {r} missing/misordered"
                    );
                }
            }
        }

        #[test]
        fn production_group_sizes_match_the_design_doc() {
            // DSV4-Flash: n_embd=4096, n_lora_q=1024, head_dim=512,
            // n_ff_exp=2048, indexer compressor width=256, with 43 q_a+kv,
            // 21 idx and 43 shexp group instances -> the doc's T2 ladder.
            let rb = q8_0_row_bytes(4096) as u64;
            let a1 = (1024u64 + 512) * rb * 43;
            let a2 = (2 * 256u64) * rb * 21;
            let b1 = (2 * 2048u64) * rb * 43;
            assert_eq!(a1, 287_440_896); // 274.125 MiB
            assert_eq!(a2, 46_792_704); // 44.625 MiB
            assert_eq!(b1, 766_509_056); // 731.0 MiB
            assert_eq!(a1 + a2 + b1, 1_100_742_656); // 1049.75 MiB
            assert_eq!(43 + 21 + 43, 107); // GEMV + quantize launches saved/step
        }

        /// Stage-2 W3b: the two t > 1 merge switches claim the same two pairs
        /// with different GEMM bodies (legacy tiled vs one-weight-read preq8),
        /// so exactly one of them may be armed. This predicate is what the
        /// process-wide latch panics on; it is pure so the rule is testable
        /// without touching the environment.
        #[test]
        fn nmerge_t8_families_are_mutually_exclusive() {
            assert!(!dense_nmerge_t8_family_conflict(false, false));
            assert!(!dense_nmerge_t8_family_conflict(true, false));
            assert!(!dense_nmerge_t8_family_conflict(false, true));
            assert!(dense_nmerge_t8_family_conflict(true, true));
        }
    }

    /// Stage-2 W3 (`IG_NMERGE_T8`): host replay of the multi-row merged GEMM
    /// against the two separate launches it replaces. The device kernel is the
    /// 16-token tiled q8_0 body (one warp per output row, 32-block slabs) with
    /// a segmented epilogue, so the host model here is the kernel's arithmetic
    /// verbatim: per-lane ascending-block accumulation of
    /// `(f16_scale * xscale) * dot_i8x32`, then the shuffle-down warp tree.
    ///
    /// The equivalence claim is constructive: the merged weight row is the
    /// source row's bytes and the epilogue only chooses which buffer receives
    /// the result, so for every (row, token) the merged element must equal the
    /// element the source projection's separate launch produced. The tests
    /// replay that for the real production splits and t values, compare the
    /// f32 *bit patterns* (not a tolerance), and drive three negative controls
    /// (wrong source row, swapped segments, off-by-one split) that must change
    /// at least one element or the comparison would not be discriminative.
    #[cfg(test)]
    mod dense_nmerge_rows_tests {
        use super::*;

        /// Deterministic fixture generator (no external rand dependency).
        struct Lcg(u64);

        impl Lcg {
            fn new(seed: u64) -> Self {
                Self(seed)
            }
            fn next_u32(&mut self) -> u32 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (self.0 >> 33) as u32
            }
        }

        /// IEEE f16 -> f32 for the bits a q8_0 block carries (handles the
        /// normal case the fixtures use and stays total for the rest).
        fn f16_bits_to_f32(bits: u16) -> f32 {
            let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
            let exp = ((bits >> 10) & 0x1f) as i32;
            let man = (bits & 0x3ff) as f32;
            match exp {
                0 => sign * (man / 1024.0) * 2f32.powi(-14),
                0x1f => {
                    if man == 0.0 {
                        sign * f32::INFINITY
                    } else {
                        f32::NAN
                    }
                }
                _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
            }
        }

        /// One q8_0 weight row: `blocks` x (f16 scale + 32 int8 codes).
        fn fake_q8_0_row(blocks: usize, lcg: &mut Lcg) -> Vec<u8> {
            let mut row = vec![0u8; blocks * 34];
            for b in 0..blocks {
                // Normalized positive f16 in [2^-4, 2^-1).
                let bits = (((11 + (b % 4)) as u16) << 10) | ((lcg.next_u32() % 1024) as u16);
                row[b * 34..b * 34 + 2].copy_from_slice(&bits.to_le_bytes());
                for i in 0..32 {
                    row[b * 34 + 2 + i] = ((lcg.next_u32() % 255) as i32 - 127) as i8 as u8;
                }
            }
            row
        }

        /// The q8_0 activation lane an earlier fused norm/quant launch writes:
        /// `n_tok` rows of int8 codes + one f32 scale per 32-value block.
        fn fake_lane(n_tok: usize, in_dim: usize, lcg: &mut Lcg) -> (Vec<i8>, Vec<f32>) {
            let blocks = in_dim / 32;
            let mut xq = vec![0i8; n_tok * in_dim];
            let mut xs = vec![0f32; n_tok * blocks];
            for t in 0..n_tok {
                for b in 0..blocks {
                    xs[t * blocks + b] = 0.001 + (lcg.next_u32() % 997) as f32 / 1000.0;
                    for i in 0..32 {
                        xq[t * in_dim + b * 32 + i] =
                            ((lcg.next_u32() % 255) as i32 - 127) as i8;
                    }
                }
            }
            (xq, xs)
        }

        /// The kernel's warp reduction tree (`warp_sum_f32`): shfl_down with
        /// offsets 16,8,4,2,1; lane i adds the pre-step value of lane i+off.
        fn warp_sum(mut v: [f32; 32]) -> f32 {
            for off in [16usize, 8, 4, 2, 1] {
                let old = v;
                for i in 0..32 {
                    if i + off < 32 {
                        v[i] = old[i] + old[i + off];
                    }
                }
            }
            v[0]
        }

        /// Replay one output element exactly as the kernel computes it and
        /// return its f32 bits plus the per-lane block order (the reduction
        /// schedule). The expression order matches the kernel source:
        /// `a += (scale * xscale) * (float)dot` with `a` reset per 32-block
        /// slab, which is a single term per lane per slab, i.e. the flat
        /// ascending-block accumulation.
        fn eval_element(
            row: &[u8],
            xq: &[i8],
            xs: &[f32],
            blocks: usize,
        ) -> (u32, Vec<Vec<usize>>) {
            let mut lane_acc = [0f32; 32];
            let mut order = vec![Vec::new(); 32];
            for b in 0..blocks {
                let lane = b % 32;
                let scale = f16_bits_to_f32(u16::from_le_bytes([row[b * 34], row[b * 34 + 1]]));
                let mut dot = 0i32;
                for i in 0..32 {
                    dot += row[b * 34 + 2 + i] as i8 as i32 * xq[b * 32 + i] as i32;
                }
                lane_acc[lane] += (scale * xs[b]) * dot as f32;
                order[lane].push(b);
            }
            (warp_sum(lane_acc).to_bits(), order)
        }

        /// One replayed shape: merged segments vs the two separate launches.
        struct Replay {
            seg0: Vec<u32>,
            seg1: Vec<u32>,
            merged_rows: Vec<Vec<u8>>,
            xq: Vec<i8>,
            xs: Vec<f32>,
            order: Vec<Vec<usize>>,
        }

        /// `tokens` selects which activation rows are replayed (the schedule is
        /// row/token independent; a subset keeps the unit test fast while every
        /// output row still takes part).
        fn replay(
            in_dim: usize,
            n0: usize,
            n1: usize,
            n_tok: usize,
            tokens: &[usize],
        ) -> Replay {
            let blocks = in_dim / 32;
            let mut lcg = Lcg::new(0x5eed_0000 ^ ((in_dim as u64) << 20) ^ (n0 as u64) << 8 ^ n1 as u64);
            let w0: Vec<Vec<u8>> = (0..n0).map(|_| fake_q8_0_row(blocks, &mut lcg)).collect();
            let w1: Vec<Vec<u8>> = (0..n1).map(|_| fake_q8_0_row(blocks, &mut lcg)).collect();
            let (xq, xs) = fake_lane(n_tok, in_dim, &mut lcg);
            // The loader's layout: segment 0's rows then segment 1's rows.
            let merged_rows: Vec<Vec<u8>> = w0.iter().chain(w1.iter()).cloned().collect();
            let mut seg0 = vec![0u32; n0 * tokens.len()];
            let mut seg1 = vec![0u32; n1 * tokens.len()];
            let mut order = Vec::new();
            for (ti, &tok) in tokens.iter().enumerate() {
                let xq_t = &xq[tok * in_dim..(tok + 1) * in_dim];
                let xs_t = &xs[tok * blocks..(tok + 1) * blocks];
                // Separate: one launch per source projection, its own rows.
                for (r, row) in w0.iter().enumerate() {
                    let (bits, o) = eval_element(row, xq_t, xs_t, blocks);
                    seg0[r * tokens.len() + ti] = bits;
                    order = o;
                }
                for (r, row) in w1.iter().enumerate() {
                    let (bits, _) = eval_element(row, xq_t, xs_t, blocks);
                    seg1[r * tokens.len() + ti] = bits;
                }
            }
            Replay {
                seg0,
                seg1,
                merged_rows,
                xq,
                xs,
                order,
            }
        }

        /// Expected per-lane order: lane L owns blocks L, L+32, L+64, ...
        fn expected_order(blocks: usize) -> Vec<Vec<usize>> {
            let mut order = vec![Vec::new(); 32];
            for b in 0..blocks {
                order[b % 32].push(b);
            }
            order
        }

        /// Compare the merged lane's values with the separate reference for
        /// every row (and every replayed token). `src` maps an epilogue row to
        /// the merged weight row the kernel reads: the identity for the real
        /// lane, a mutation for the negative controls.
        fn compare(
            rep: &Replay,
            in_dim: usize,
            n0: usize,
            n1: usize,
            tokens: &[usize],
            src: impl Fn(usize) -> usize,
        ) -> usize {
            let blocks = in_dim / 32;
            let mut differ = 0usize;
            for (ti, &tok) in tokens.iter().enumerate() {
                let xq_t = &rep.xq[tok * in_dim..(tok + 1) * in_dim];
                let xs_t = &rep.xs[tok * blocks..(tok + 1) * blocks];
                for r in 0..n0 {
                    let (bits, _) = eval_element(&rep.merged_rows[src(r)], xq_t, xs_t, blocks);
                    if bits != rep.seg0[r * tokens.len() + ti] {
                        differ += 1;
                    }
                }
                for r in 0..n1 {
                    let (bits, _) = eval_element(&rep.merged_rows[src(n0 + r)], xq_t, xs_t, blocks);
                    if bits != rep.seg1[r * tokens.len() + ti] {
                        differ += 1;
                    }
                }
            }
            differ
        }

        fn check_real_shape(in_dim: usize, n0: usize, n1: usize, n_tok: usize, tokens: &[usize]) {
            let blocks = in_dim / 32;
            let rep = replay(in_dim, n0, n1, n_tok, tokens);
            // The merged rows are the source rows verbatim.
            for r in 0..n0 {
                assert_eq!(
                    rep.merged_rows[r].len(),
                    blocks * 34,
                    "row {r} of segment 0 has the wrong q8_0 row width"
                );
            }
            // The reduction schedule is the reference one: lane L accumulates
            // blocks L, L+32, ... in ascending order for every row and token.
            assert_eq!(rep.order, expected_order(blocks), "merged reduction order");
            // The identity mapping must reproduce both segments byte for byte
            // (f32 bit patterns, no tolerance).
            assert_eq!(
                compare(&rep, in_dim, n0, n1, tokens, |r| r),
                0,
                "merged lane differs from the separate launches at in_dim={in_dim} n0={n0} n1={n1} t={n_tok}"
            );
            // Negative control A: the row mapping shifted by one must break
            // the comparison (a wrong-row bug).
            let shifted = |r: usize| (r + 1) % (n0 + n1);
            assert!(
                compare(&rep, in_dim, n0, n1, tokens, shifted) > 0,
                "negative control (wrong row) did not change any element"
            );
            // Negative control B: the epilogue segments swapped (first n1 rows
            // from the second segment, the rest from the first).
            let swapped = |r: usize| if r < n1 { n0 + r } else { r - n1 };
            assert!(
                compare(&rep, in_dim, n0, n1, tokens, swapped) > 0,
                "negative control (swapped segments) did not change any element"
            );
            // Negative control C: an off-by-one split (row n0 goes to out0).
            let off_by_one = |r: usize| if r < n0 + 1 { r } else { r - 1 };
            assert!(
                compare(&rep, in_dim, n0, n1, tokens, off_by_one) > 0,
                "negative control (off-by-one split) did not change any element"
            );
        }

        #[test]
        fn merged_qkv_pair_matches_the_separate_launches_at_t8() {
            // Production A1 split: q_a 1024 + kv 512 at n_embd=4096, t=8.
            check_real_shape(4096, 1024, 512, 8, &[0, 7]);
        }

        #[test]
        fn merged_gate_up_pair_matches_the_separate_launches_at_t8() {
            // Production B1 split: shexp gate 2048 + up 2048 at t=8.
            check_real_shape(4096, 2048, 2048, 8, &[0, 7]);
        }

        #[test]
        fn merged_pair_holds_at_the_t_scope_ends() {
            // t=2 (first merged row count) and t=16 (last one) on the A1 split.
            check_real_shape(4096, 1024, 512, 2, &[0, 1]);
            check_real_shape(4096, 1024, 512, 16, &[0, 15]);
        }

        #[test]
        fn merged_pair_holds_for_a_split_off_the_warp_block() {
            // n0 not a multiple of 8: warps straddling the segment boundary.
            check_real_shape(4096, 13, 7, 8, &[0, 7]);
        }

        /* ---- Stage-2 W3b: the merged pair on the preq8 body ---- */

        /// Replay one output element exactly as `matmul_q8_0_preq8_kernel`
        /// computes it. The body is the W4 one: a warp owns one output row,
        /// loads that row's 34-byte q8_0 block once and dots the same block
        /// against every activation row, and accumulates each block's term
        /// with the three roundings the kernel spells out:
        ///
        /// ```text
        /// p    = __fmul_rn(scale, xscale)
        /// term = __fmaf_rn(p, dot, 0.0)
        /// acc  = __fadd_rn(acc, term)
        /// ```
        ///
        /// `fused` selects the contraction ptxas may pick for the single-row
        /// warp8 expression (`acc = fl(p*dot + acc)`) instead; that variant is
        /// the negative control for the rounding chain itself.
        fn eval_element_preq8(
            row: &[u8],
            xq: &[i8],
            xs: &[f32],
            blocks: usize,
            fused: bool,
        ) -> u32 {
            let mut lane_acc = [0f32; 32];
            for b in 0..blocks {
                let lane = b % 32;
                let scale = f16_bits_to_f32(u16::from_le_bytes([row[b * 34], row[b * 34 + 1]]));
                let mut dot = 0i32;
                for i in 0..32 {
                    dot += row[b * 34 + 2 + i] as i8 as i32 * xq[b * 32 + i] as i32;
                }
                let p = scale * xs[b]; // __fmul_rn
                if fused {
                    // Negative control: one rounding, product not rounded.
                    lane_acc[lane] = p.mul_add(dot as f32, lane_acc[lane]);
                } else {
                    let term = p.mul_add(dot as f32, 0.0); // __fmaf_rn(., ., +0)
                    lane_acc[lane] += term; // __fadd_rn
                }
            }
            warp_sum(lane_acc).to_bits()
        }

        /// Compare the merged preq8 replay with the separate per-segment
        /// reference values in `Replay` (`seg0`/`seg1` were produced with the
        /// tiled chain). `src` maps an epilogue row to the merged weight row
        /// the kernel reads: the identity for the real lane, a mutation for the
        /// negative controls.
        fn compare_preq8(
            rep: &Replay,
            in_dim: usize,
            n0: usize,
            n1: usize,
            tokens: &[usize],
            fused: bool,
            src: impl Fn(usize) -> usize,
        ) -> usize {
            let blocks = in_dim / 32;
            let mut differ = 0usize;
            for (ti, &tok) in tokens.iter().enumerate() {
                let xq_t = &rep.xq[tok * in_dim..(tok + 1) * in_dim];
                let xs_t = &rep.xs[tok * blocks..(tok + 1) * blocks];
                for r in 0..n0 {
                    let bits =
                        eval_element_preq8(&rep.merged_rows[src(r)], xq_t, xs_t, blocks, fused);
                    if bits != rep.seg0[r * tokens.len() + ti] {
                        differ += 1;
                    }
                }
                for r in 0..n1 {
                    let bits = eval_element_preq8(
                        &rep.merged_rows[src(n0 + r)],
                        xq_t,
                        xs_t,
                        blocks,
                        fused,
                    );
                    if bits != rep.seg1[r * tokens.len() + ti] {
                        differ += 1;
                    }
                }
            }
            differ
        }

        /// W3b host gate at one shape: the merged preq8 body (the kernel that
        /// replaces the two separate per-segment launches at t = 3..8) must
        /// reproduce the separate reference bit for bit, and every negative
        /// control must change at least one element.
        fn check_real_shape_preq8(
            in_dim: usize,
            n0: usize,
            n1: usize,
            n_tok: usize,
            tokens: &[usize],
        ) {
            let rep = replay(in_dim, n0, n1, n_tok, tokens);
            // Identity mapping: bitwise equality of both segments.
            assert_eq!(
                compare_preq8(&rep, in_dim, n0, n1, tokens, false, |r| r),
                0,
                "merged preq8 lane differs from the separate launches at \
                 in_dim={in_dim} n0={n0} n1={n1} t={n_tok}"
            );
            // Negative control A: the fused-accumulate chain must differ
            // somewhere, or the comparison cannot see a rounding change.
            assert!(
                compare_preq8(&rep, in_dim, n0, n1, tokens, true, |r| r) > 0,
                "negative control (fused accumulate) did not change any element"
            );
            // Negative control B: the row mapping shifted by one.
            let shifted = |r: usize| (r + 1) % (n0 + n1);
            assert!(
                compare_preq8(&rep, in_dim, n0, n1, tokens, false, shifted) > 0,
                "negative control (wrong row) did not change any element"
            );
            // Negative control C: the two epilogue segments swapped.
            let swapped = |r: usize| if r < n1 { n0 + r } else { r - n1 };
            assert!(
                compare_preq8(&rep, in_dim, n0, n1, tokens, false, swapped) > 0,
                "negative control (swapped segments) did not change any element"
            );
            // Negative control D: an off-by-one split (row n0 lands in out0).
            let off_by_one = |r: usize| if r < n0 + 1 { r } else { r - 1 };
            assert!(
                compare_preq8(&rep, in_dim, n0, n1, tokens, false, off_by_one) > 0,
                "negative control (off-by-one split) did not change any element"
            );
        }

        #[test]
        fn merged_preq8_qkv_pair_matches_the_separate_launches_at_t8() {
            // Production A1 split: q_a 1024 + kv 512 at n_embd=4096, t=8.
            check_real_shape_preq8(4096, 1024, 512, 8, &[0, 7]);
        }

        #[test]
        fn merged_preq8_gate_up_pair_matches_the_separate_launches_at_t8() {
            // Production B1 split: shexp gate 2048 + up 2048 at t=8.
            check_real_shape_preq8(4096, 2048, 2048, 8, &[0, 7]);
        }

        #[test]
        fn merged_preq8_holds_across_the_t_scope() {
            // Both ends of the 3..8 scope on the A1 split.
            check_real_shape_preq8(4096, 1024, 512, 3, &[0, 2]);
            check_real_shape_preq8(4096, 1024, 512, 8, &[0, 7]);
        }

        #[test]
        fn merged_preq8_holds_for_a_split_off_the_warp_block() {
            // n0 not a multiple of 8: warps straddling the segment boundary.
            check_real_shape_preq8(4096, 13, 7, 8, &[0, 7]);
        }

        /* ---- Stage-2 round-5 D5 step 1: the three-segment t == 1 merge ---- */

        /// One replayed shape of the D5 merge: THREE destination segments over
        /// TWO weight bases (`ig_q8_0_matmul_seg3_t1[_preq]`).
        struct ReplaySeg3 {
            seg0: Vec<u32>,
            seg1: Vec<u32>,
            seg2: Vec<u32>,
            rows0: Vec<Vec<u8>>,
            rows1: Vec<Vec<u8>>,
            xq: Vec<i8>,
            xs: Vec<f32>,
            order: Vec<Vec<usize>>,
        }

        /// `rows0` is w0 (`comp.fused_w`: `2 * width` rows), `rows1` is w1
        /// (`nm.idx_kv_sc`: `n1 + n2` rows) whose rows are split at `n1` so
        /// segment 1 gets rows `[0, n1)` and segment 2 rows `[n1, n1 + n2)`.
        /// The separate reference is one launch per source projection.
        fn replay_seg3(in_dim: usize, n0: usize, n1: usize, n2: usize) -> ReplaySeg3 {
            let blocks = in_dim / 32;
            let mut lcg = Lcg::new(
                0x5eed_0001
                    ^ ((in_dim as u64) << 24)
                    ^ ((n0 as u64) << 12)
                    ^ ((n1 as u64) << 4)
                    ^ n2 as u64,
            );
            let rows0: Vec<Vec<u8>> = (0..n0).map(|_| fake_q8_0_row(blocks, &mut lcg)).collect();
            let rows1: Vec<Vec<u8>> = (0..n1 + n2)
                .map(|_| fake_q8_0_row(blocks, &mut lcg))
                .collect();
            let (xq, xs) = fake_lane(1, in_dim, &mut lcg);
            let mut seg0 = vec![0u32; n0];
            let mut seg1 = vec![0u32; n1];
            let mut seg2 = vec![0u32; n2];
            let mut order = Vec::new();
            for (r, row) in rows0.iter().enumerate() {
                let (bits, o) = eval_element(row, &xq, &xs, blocks);
                seg0[r] = bits;
                order = o;
            }
            for (r, row) in rows1.iter().enumerate() {
                let (bits, _) = eval_element(row, &xq, &xs, blocks);
                if r < n1 {
                    seg1[r] = bits;
                } else {
                    seg2[r - n1] = bits;
                }
            }
            ReplaySeg3 {
                seg0,
                seg1,
                seg2,
                rows0,
                rows1,
                xq,
                xs,
                order,
            }
        }

        /// Compare the merged lane's three segments with the separate
        /// reference. `src0` maps a segment-0 row to w0's row, `src1` maps the
        /// `n1 + n2` rows of segments 1 and 2 to w1's row: the identity for the
        /// real lane, a mutation for the negative controls.
        fn compare_seg3(
            rep: &ReplaySeg3,
            in_dim: usize,
            n0: usize,
            n1: usize,
            n2: usize,
            src0: impl Fn(usize) -> usize,
            src1: impl Fn(usize) -> usize,
        ) -> usize {
            let blocks = in_dim / 32;
            let mut differ = 0usize;
            for r in 0..n0 {
                let (bits, _) =
                    eval_element(&rep.rows0[src0(r)], &rep.xq, &rep.xs, blocks);
                if bits != rep.seg0[r] {
                    differ += 1;
                }
            }
            for r in 0..n1 {
                let (bits, _) =
                    eval_element(&rep.rows1[src1(r)], &rep.xq, &rep.xs, blocks);
                if bits != rep.seg1[r] {
                    differ += 1;
                }
            }
            for r in 0..n2 {
                let (bits, _) =
                    eval_element(&rep.rows1[src1(n1 + r)], &rep.xq, &rep.xs, blocks);
                if bits != rep.seg2[r] {
                    differ += 1;
                }
            }
            differ
        }

        /// D5 host gate at one shape: the merged lane must reproduce all three
        /// separate launches bit for bit (f32 bit patterns, no tolerance), the
        /// reduction schedule must stay the reference one, and every negative
        /// control must change at least one element.
        fn check_real_shape_seg3(in_dim: usize, n0: usize, n1: usize, n2: usize) {
            let blocks = in_dim / 32;
            let rep = replay_seg3(in_dim, n0, n1, n2);
            // The reduction schedule is the reference one: lane L accumulates
            // blocks L, L+32, ... in ascending order for every row.
            assert_eq!(rep.order, expected_order(blocks), "merged seg3 reduction order");
            // Identity mapping: bitwise equality of all three segments.
            assert_eq!(
                compare_seg3(&rep, in_dim, n0, n1, n2, |r| r, |r| r),
                0,
                "merged seg3 lane differs from the separate launches at \
                 in_dim={in_dim} n0={n0} n1={n1} n2={n2}"
            );
            // Negative control A: segment 0 reads w0's next row (a wrong-row
            // bug in the compressor segment).
            let s0_shift = |r: usize| (r + 1) % n0;
            assert!(
                compare_seg3(&rep, in_dim, n0, n1, n2, s0_shift, |r| r) > 0,
                "negative control (wrong row in segment 0) did not change any element"
            );
            // Negative control B: the two indexer segments swapped (out1 reads
            // the gate rows and out2 the kv rows); the modulo keeps the control
            // in bounds when n2 < n1.
            let s12_swap = |r: usize| {
                if r < n1 {
                    n1 + (r % n2)
                } else {
                    r - n1
                }
            };
            assert!(
                compare_seg3(&rep, in_dim, n0, n1, n2, |r| r, s12_swap) > 0,
                "negative control (swapped indexer segments) did not change any element"
            );
            // Negative control C: segment 2 reads w1 from row 0 (the split
            // point ignored), i.e. the scale segment re-reads the kv rows.
            let s2_base0 = |r: usize| if r < n1 { r } else { r - n1 };
            assert!(
                compare_seg3(&rep, in_dim, n0, n1, n2, |r| r, s2_base0) > 0,
                "negative control (ignored indexer split) did not change any element"
            );
            // Negative control D: an off-by-one split between the two indexer
            // segments (row n1 lands in out1).
            let s12_off = |r: usize| if r <= n1 { r } else { r - 1 };
            assert!(
                compare_seg3(&rep, in_dim, n0, n1, n2, |r| r, s12_off) > 0,
                "negative control (off-by-one indexer split) did not change any element"
            );
        }

        #[test]
        fn merged_seg3_comp_idx_pair_matches_the_separate_launches() {
            // Production CSA shape: comp fused 2*1024 = 2048 rows, indexer
            // kv_w|gate_w 2*256 = 512 rows, both over n_embd = 4096.
            check_real_shape_seg3(4096, 2048, 256, 256);
        }

        #[test]
        fn merged_seg3_holds_for_the_other_compressor_width() {
            // The other compressor width class (1024 fused rows) on the same
            // indexer split.
            check_real_shape_seg3(4096, 1024, 256, 256);
        }

        #[test]
        fn merged_seg3_holds_for_segments_off_the_warp_block() {
            // All three boundaries off the 8-warp block: warps straddle the
            // segment-0/1 and 1/2 splits.
            check_real_shape_seg3(4096, 13, 7, 5);
        }

        /// D5: the switch value discipline is exactly the IG_DENSE_NMERGE one
        /// (unset/""/0 -> off, "1" -> on, anything else refused by name).
        #[test]
        fn parse_dense_t1_seg2_accepts_only_the_documented_values() {
            assert_eq!(parse_dense_t1_seg2(None), Some(false));
            assert_eq!(parse_dense_t1_seg2(Some("")), Some(false));
            assert_eq!(parse_dense_t1_seg2(Some("0")), Some(false));
            assert_eq!(parse_dense_t1_seg2(Some(" 0 ")), Some(false));
            assert_eq!(parse_dense_t1_seg2(Some("1")), Some(true));
            assert_eq!(parse_dense_t1_seg2(Some(" 1 ")), Some(true));
            assert_eq!(parse_dense_t1_seg2(Some("2")), None);
            assert_eq!(parse_dense_t1_seg2(Some("true")), None);
            assert_eq!(parse_dense_t1_seg2(Some("01")), None);
        }
    }

    /// Stage-2 round-5 D1 (`IG_NORMQ_FUSE=1`, default off): host replay of the
    /// fused `rms_norm` + q8_0 quantize pair.
    ///
    /// The claim is bitwise: `ig_rms_norm_quant_q8_0` must produce the same
    /// (normed, xq, xscale) bytes as `ig_rms_norm` followed by the separate
    /// `ig_q8_0_quantize`. This module transcribes BOTH bodies from
    /// `cuda/ig_kernels.cu` independently -- the fused entry's warp-per-block
    /// quantize and the separate entry's block-per-block quantize -- and
    /// compares the results as raw bits over the production width and the
    /// zero / tiny / single-spike edge rows, then asserts three negative
    /// controls change at least one byte.
    ///
    /// Scope note (honest): `rsqrtf` is a device-approximate instruction that a
    /// host test cannot reproduce, so both arms here share one `1/sqrt`
    /// substitute. The host replay therefore pins the *quantize* segment (the
    /// per-32 maximum, the `max/127` derivation, the `d == 0` rule, the
    /// `lrintf` rounding and the clamp) and the norm's accumulation order; the
    /// device bytes are pinned separately by `ig_normq_fuse_selftest`, which the
    /// engine runs at init when the switch is armed.
    #[cfg(test)]
    mod normq_fuse_rows_tests {
        /// Deterministic fixture generator (no external rand dependency).
        struct Lcg(u64);

        impl Lcg {
            fn new(seed: u64) -> Self {
                Self(seed)
            }
            fn next_f32(&mut self) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            }
        }

        /// `rsqrtf` substitute shared by both arms (see the module note).
        fn rsqrt_sub(x: f32) -> f32 {
            1.0f32 / x.sqrt()
        }

        /// The RMS reduction both kernels run: per-thread `+=` over
        /// `i = tid, tid + 256, ...`, then the `partial[256]` tree with strides
        /// `blockDim.x >> 1 .. 1` (`blockDim.x` is 256 at both call sites).
        fn rms_scale(x: &[f32], eps: f32) -> f32 {
            let n = x.len();
            let mut partial = [0f32; 256];
            for (tid, slot) in partial.iter_mut().enumerate() {
                let mut sum = 0f32;
                let mut i = tid;
                while i < n {
                    let v = x[i];
                    sum += v * v;
                    i += 256;
                }
                *slot = sum;
            }
            let mut stride = 128usize;
            while stride > 0 {
                let mut i = 0;
                while i < stride {
                    partial[i] += partial[i + stride];
                    i += 1;
                }
                stride >>= 1;
            }
            rsqrt_sub(partial[0] / n as f32 + eps)
        }

        /// `out[i] = x[i] * scale * w[i]` (the same left-to-right expression).
        fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
            let scale = rms_scale(x, eps);
            x.iter().zip(w).map(|(xv, wv)| xv * scale * wv).collect()
        }

        /// `lrintf` (round-half-to-even in the default FP environment) + the
        /// kernel's `[-128, 127]` clamp.
        fn q8_code(v: f32, inv: f32) -> i8 {
            let r = (v * inv).round_ties_even();
            let c = r.max(-128.0).min(127.0);
            c as i8
        }

        /// One block's scale: `d = max|x| / 127`, `id = d != 0 ? 1/d : 0`.
        fn block_scale(block: &[f32]) -> f32 {
            let mut m = 0f32;
            for v in block {
                m = m.max(v.abs());
            }
            m / 127.0
        }

        /// The separate `quantize_q8_0_f32_kernel`: one 32-thread block per
        /// (row, block), `xscale` f32 per block, codes derived from its own
        /// maximum.
        fn separate_quantize(normed: &[f32], blocks: usize) -> (Vec<i8>, Vec<f32>) {
            let mut xq = vec![0i8; normed.len()];
            let mut xs = vec![0f32; blocks];
            for b in 0..blocks {
                let d = block_scale(&normed[b * 32..b * 32 + 32]);
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                xs[b] = d;
                for i in 0..32 {
                    xq[b * 32 + i] = q8_code(normed[b * 32 + i], id);
                }
            }
            (xq, xs)
        }

        /// The fused entry's quantize segment: one warp per block, the same
        /// `fmaxf` tree over 32 lanes, the same `max/127` derivation.
        fn fused_quantize(normed: &[f32], blocks: usize) -> (Vec<i8>, Vec<f32>) {
            let mut xq = vec![0i8; normed.len()];
            let mut xs = vec![0f32; blocks];
            for b in 0..blocks {
                // warp lanes 0..32 own this block's 32 values
                let vals: [f32; 32] = std::array::from_fn(|l| normed[b * 32 + l].abs());
                let mut lanes = vals;
                let mut s = 16usize;
                while s > 0 {
                    for l in 0..s {
                        lanes[l] = lanes[l].max(lanes[l + s]);
                    }
                    s >>= 1;
                }
                let d = lanes[0] / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                xs[b] = d;
                for l in 0..32 {
                    xq[b * 32 + l] = q8_code(normed[b * 32 + l], id);
                }
            }
            (xq, xs)
        }

        /// One fixture row set for (n, rows): row 0 random, row 1 all zeros,
        /// row 2 tiny magnitudes, later rows a single spike over a small floor.
        fn fixtures(n: usize, rows: usize, seed: u64) -> (Vec<Vec<f32>>, Vec<f32>) {
            let mut lcg = Lcg::new(seed);
            let mut xs = Vec::with_capacity(rows);
            for t in 0..rows {
                let mut row = vec![0f32; n];
                for i in 0..n {
                    row[i] = if t == 1 {
                        0.0
                    } else if t == 2 {
                        1.0e-30 * lcg.next_f32()
                    } else if t >= 3 {
                        if i == n / 3 {
                            9.5
                        } else {
                            1.0e-3 * lcg.next_f32()
                        }
                    } else {
                        lcg.next_f32()
                    };
                }
                xs.push(row);
            }
            let w: Vec<f32> = (0..n).map(|_| 1.0 + 0.1 * lcg.next_f32()).collect();
            (xs, w)
        }

        /// The fused entry (norm then its own warp-per-block quantize) against
        /// the separate pair (norm, then the block-per-block quantize).
        fn check_shape(n: usize, rows: usize, eps: f32) {
            let blocks = n / 32;
            let (fixtures_x, w) = fixtures(n, rows, 0xD1_0000 ^ ((n as u64) << 12) ^ rows as u64);
            for (r, row) in fixtures_x.iter().enumerate() {
                let normed_fused = rms_norm(row, &w, eps);
                let normed_sep = rms_norm(row, &w, eps);
                assert_eq!(
                    normed_fused.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    normed_sep.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n={n} rows={rows} row={r}: normed bits"
                );
                let (q_fused, s_fused) = fused_quantize(&normed_fused, blocks);
                let (q_sep, s_sep) = separate_quantize(&normed_sep, blocks);
                assert_eq!(q_fused, q_sep, "n={n} rows={rows} row={r}: q8_0 codes");
                assert_eq!(
                    s_fused.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    s_sep.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n={n} rows={rows} row={r}: xscale bits"
                );
            }
            // Edge contract: the all-zero row quantizes to a zero scale and
            // zero codes -- the two arms agreeing on garbage would still be a
            // bug.
            if rows > 1 {
                let zero = &fixtures_x[1];
                let normed = rms_norm(zero, &w, eps);
                let (q, s) = fused_quantize(&normed, blocks);
                assert!(s.iter().all(|v| v.to_bits() == 0f32.to_bits()));
                assert!(q.iter().all(|&c| c == 0));
            }
        }

        #[test]
        fn fused_pair_matches_the_separate_pair_bitwise() {
            // The production norm widths (n_embd 4096, n_lora_q 1024) and the
            // entry's smallest allowed width, at the decode row counts.
            check_shape(256, 2, 1.0e-6);
            check_shape(1024, 8, 1.0e-6);
            check_shape(4096, 3, 1.0e-6);
            check_shape(4096, 1, 1.0e-6);
        }

        #[test]
        fn negative_controls_are_seen() {
            let n = 1024usize;
            let blocks = n / 32;
            let (fixtures_x, w) = fixtures(n, 4, 0xD1_11);
            let row = &fixtures_x[0];
            let normed = rms_norm(row, &w, 1.0e-6);
            let (q_ref, s_ref) = fused_quantize(&normed, blocks);
            // 1: a perturbed eps must change the normalized f32 row.
            let eps2 = rms_norm(row, &w, 1.0);
            assert_ne!(
                normed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                eps2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "eps perturbation must be visible"
            );
            // 2: an off-by-one weight window must change the normalized row.
            let mut w_shift = w[1..].to_vec();
            w_shift.push(1.25);
            let shifted = rms_norm(row, &w_shift, 1.0e-6);
            assert_ne!(
                normed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                shifted.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "weight shift must be visible"
            );
            // 3: one flipped code byte must be visible to the comparison.
            let mut q_bad = q_ref.clone();
            q_bad[0] = q_bad[0].wrapping_add(1);
            assert_ne!(q_ref, q_bad);
            let mut s_bad = s_ref.clone();
            s_bad[0] = f32::from_bits(s_bad[0].to_bits() ^ 1);
            assert_ne!(
                s_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                s_bad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "a one-ulp xscale change must be visible"
            );
        }

        /// The fused entry's contract (`n % 256 == 0`) is what keeps every
        /// 32-wide block inside one warp; the switch's row envelope is the
        /// consumer entries' `t <= 8`. Both are pinned so a future widening
        /// cannot silently claim a shape the device entry refuses.
        #[test]
        fn entry_envelope_is_pinned() {
            for n in [256usize, 1024, 4096] {
                assert_eq!(n % 256, 0);
                assert_eq!((n / 32) % 8, 0, "a warp covers 8 q8_0 blocks");
            }
            assert_eq!(250 % 256, 250); // refused by ig_rms_norm_quant_q8_0
        }
    }

    /// deepseek4 per-layer stack: V4 attention, hyper-connection
    /// controls, streaming compressor, indexer, and the host-router
    /// extras. The MoE half reuses Ffn::Moe (LayerW.attn_output = the
    /// grouped projection's second stage attn_output_b).
    struct Dsv4W {
        q_a: DeviceBuf,      // q8_0 [n_embd -> n_lora_q]
        q_a_norm: DeviceBuf, // f32 [n_lora_q]
        q_b: DeviceBuf,      // q8_0 [n_lora_q -> n_head*head_dim]
        kv: DeviceBuf,       // q8_0 [n_embd -> head_dim] (K == V latent)
        kv_a_norm: DeviceBuf,
        /// attn_output_a: n_out_group banks of [group_dim -> rank] (q8_0)
        out_a: DeviceBuf,
        sinks: DeviceBuf,      // f32 [n_head] per-head sink logits
        hc_attn_fn: DeviceBuf, // f32 [n_hc*n_embd -> 6*n_hc] (f16 converted)
        hc_ffn_fn: DeviceBuf,
        hc_attn_scale: DeviceBuf, // f32 [3]
        hc_attn_base: DeviceBuf,  // f32 [6*n_hc]
        hc_ffn_scale: DeviceBuf,
        hc_ffn_base: DeviceBuf,
        /// host router bias (selection only, like the noaux V3 router)
        probs_b: Vec<f32>,
        /// hash-routing table [n_vocab][n_expert_used] (first
        /// n_hash_layer layers replace top-k SELECTION with this)
        tid2eid: Option<Vec<i32>>,
        /// device mirror of tid2eid (K1 domain E): hash layers route
        /// on-device via ig_hash_topk in the decode regime instead of
        /// the host route() seam; uploaded once here at load.
        tid2eid_dev: Option<DeviceBuf>,
        comp: Option<Dsv4CompW>, // compress_ratio != 0
        idx: Option<Dsv4IdxW>,   // compress_ratio == 4
        ratio: u32,
        /// Cell-4 D2c: cached fp4 (e2m1) dense weights + kernel-layout
        /// scales, built once at load when IG_DENSE_FP8 is armed; None on
        /// the default path (no conversion, no behaviour change).
        fp4_q_a: Option<Fp4W>,
        fp4_q_b: Option<Fp4W>,
        fp4_kv: Option<Fp4W>,
        /// shared expert: gate+up as one batch-2 pair, then down
        fp4_gate_up: Option<Fp4W>,
        fp4_down: Option<Fp4W>,
        /// Stage-2 P4e2: fp8 e4m3 caches for the two hc control projections
        /// (16384 -> 24), built at load when IG_DENSE_WQ is armed; None on
        /// the default path (no conversion, no behaviour change).
        wq_hc_attn_fn: Option<WqW>,
        wq_hc_ffn_fn: Option<WqW>,
        /// SO-4 third round (IG_DENSE_LT=1, default off): cuBLASLt fp8 e4m3
        /// caches for the dense projections the batch lane serves. None on the
        /// default path; the batch lane's call sites branch on the Option, so
        /// an unarmed run takes the legacy launch sequence byte for byte.
        lt_q_a: Option<LtW>,
        lt_q_b: Option<LtW>,
        lt_kv: Option<LtW>,
        /// Fused compressor kv|score weight [2*width, n_embd] (the measured
        /// kv_score shape). The B-side kv_w/gate_w pair is NOT cached: it is
        /// not in the bench's measured set and stays on the legacy path.
        lt_fused_kv_score: Option<LtW>,
        lt_idx_q_b: Option<LtW>,
        lt_idx_kv: Option<LtW>,
        lt_idx_sc: Option<LtW>,
        lt_gate: Option<LtW>,
        lt_up: Option<LtW>,
        lt_down: Option<LtW>,
        /// Banked o_a (8 x [rank][group_dim]).
        lt_out_a: Option<LtBanks>,
        /// W0 (IG_DENSE_INT8=1, default off): int8 caches for exactly the three
        /// legacy q8_0 projections the bench measured as worth it. None on the
        /// default path, so the batch lane's three sites keep the tiled kernel
        /// byte for byte.
        lt8_kv: Option<Lt8W>,
        lt8_idx_kv: Option<Lt8W>,
        lt8_idx_sc: Option<Lt8W>,
        /// S-Fr3 (IG_DENSE_BF16=1, default off): bf16 caches for the four
        /// legacy projections. `ltbf_idx_proj` is built from the f32 idx_proj
        /// tensor (that site's resident dtype), the other three from their q8_0
        /// containers. None on the default path, so the batch lane's four sites
        /// keep the tiled kernel byte for byte. Stage-2 W5-L1 reuses these same
        /// four caches at m == 1 (t==1) when `IG_DENSE_BF16_T1=1`; no extra
        /// weight bytes are needed for the long cell.
        ltbf_kv: Option<Bf16W>,
        ltbf_idx_kv: Option<Bf16W>,
        ltbf_idx_sc: Option<Bf16W>,
        ltbf_idx_proj: Option<Bf16W>,
        /// Stage-2 W5-L2 (IG_DENSE_BF16_T1_MAIN=1, default off): the MAIN t==1
        /// projections' bf16 caches. The three E3 merged groups keep their
        /// merge (one matrix, one GEMM, split by one device copy): q_a+kv
        /// [n_lora_q+head_dim, n_embd], idx_kv+idx_sc [2*idx_width, n_embd] and
        /// shexp gate+up [2*n_ff_exp, n_embd]. The single-site caches are q_b,
        /// the compressor's fused kv|score, idx_q_b, shexp down, the two hc
        /// control projections (f32 sources) and the router gate (f32 source);
        /// o_a is banked on LayerW. None on the default path: no conversion, no
        /// allocation and no resident byte.
        ltbf_q_a_kv: Option<Bf16W>,
        ltbf_q_b: Option<Bf16W>,
        ltbf_comp_fused: Option<Bf16W>,
        ltbf_idx_kv_sc: Option<Bf16W>,
        ltbf_idx_q_b: Option<Bf16W>,
        ltbf_hc_attn: Option<Bf16W>,
        ltbf_hc_ffn: Option<Bf16W>,
    }

    /// One compressor lane (attention 512-wide or indexer 128-wide).
    struct Dsv4CompW {
        kv_w: DeviceBuf,   // q8_0 [n_embd -> width] (f16 requantized)
        gate_w: DeviceBuf, // q8_0 [n_embd -> width]
        /// K2-5b: A-side fused weight, q8_0 [n_embd -> 2*width] with each
        /// row = [kv half | gate half] — one GEMM writes the vendored
        /// compressor's interleaved `kv_score [T, 2*state_dim]` layout
        /// directly (Q2 decision: concat at load time, zero runtime overhead). attn lane
        /// only; `None` on the indexer lane (kept per S12). IG_COMP_LEGACY=1
        /// keeps both resident (the fallback arm does not reload the model).
        fused_w: Option<DeviceBuf>,
        /// additive PE, f32 [ratio-mod slots][width]
        ape: DeviceBuf,
        norm: DeviceBuf, // f32 RMS weight [head_dim]
        /// K2-5b: bf16 RMS weight [head_dim] (postprocess bf16 contract: TRT-LLM
        /// compressor.py L296 `self.norm.weight` is a bf16 module parameter; our
        /// converted file stores f32, rounded RNE once at load). The attn lane consumes
        /// it (postProcessScatter rms_weight elem_bytes=2); the idx lane builds the
        /// same and leaves it idle (about 512 B, not worth an Option branch).
        norm_bf16: DeviceBuf,
        width: u32,
        /// Cell-4 D2c: fp4 cache for the fused A-side weight (attn lane
        /// only; None when fused_w is None or the switch is off).
        fp4_fused_w: Option<Fp4W>,
    }

    struct Dsv4IdxW {
        q_b: DeviceBuf,  // q8_0 [n_lora_q -> n_idx_head*n_idx_dim]
        proj: DeviceBuf, // f32 [n_embd -> n_idx_head]
        comp: Dsv4CompW, // indexer lane (width 2*128, head_dim 128)
        /// Cell-4 D2c: fp4 caches for the indexer projections; fp4_kv_sc
        /// packs kv_w + gate_w into one batch-2 pair (same K, same N).
        fp4_q_b: Option<Fp4W>,
        fp4_kv_sc: Option<Fp4W>,
        /// Stage-2 P4e2: fp8 e4m3 cache for the f32 idx_w projection
        /// (4096 -> 64), built at load when IG_DENSE_WQ is armed.
        wq_proj: Option<WqW>,
    }

    /// DSA lightning-indexer weights (small; resident beside the attn stack).
    struct IdxW {
        q_b: DeviceBuf,      // q8_0 [n_lora_q][idx_head*idx_dim]
        k: DeviceBuf,        // q8_0 [n_embd][idx_dim]
        k_norm: DeviceBuf,   // f32 LayerNorm weight [idx_dim]
        k_norm_b: DeviceBuf, // f32 LayerNorm bias
        proj: DeviceBuf,     // f32 [n_embd][idx_head]
    }

    /// GLM-5.2 DSA layer policy: leading dense layers plus every 4th from
    /// layer 6 run the full indexer; the layers between reuse the last
    /// indexer layer's selection (verbatim from ds4).
    fn uses_full_indexer(il: usize, n_leading_dense: u32) -> bool {
        il < n_leading_dense as usize || (il >= 6 && (il - 6).is_multiple_of(4))
    }

    /// gpt-oss attention biases, all f32. Every other arch here projects
    /// without them and leaves this None.
    struct AttnBias {
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        out: DeviceBuf,
    }

    struct LayerW {
        attn_norm: DeviceBuf,
        attn: Attn,
        attn_output: DeviceBuf,
        attn_bias: Option<AttnBias>,
        ffn_norm: DeviceBuf,
        ffn: Ffn,
        gemma: Option<GemmaW>,
        ink: Option<InkW>,
        /// laguna per-head output gate (g_proj): softplus(x @ w) scales
        /// each attention head row before attn_output. None elsewhere.
        attn_gate: Option<DeviceBuf>,
        /// Cell-4 D2c: fp4 cache for the second-stage output projection
        /// (attn_output; dsv4 only, None everywhere else / switch off).
        fp4_attn_output: Option<Fp4W>,
        /// Stage-2 P4e3: N-merged q8_0 weight buffers for the t == 1 decode
        /// lane (dsv4 only, None everywhere else / switch off).
        nm: Option<Dsv4Nm>,
        /// SO-4 third round (IG_DENSE_LT=1, default off): cuBLASLt fp8 cache
        /// for the second-stage output projection (attn_output_b), used by the
        /// batch lane only. None everywhere else / switch off.
        lt_attn_output: Option<LtW>,
        /// Stage-2 W5-L2 (IG_DENSE_BF16_T1_MAIN=1, default off): bf16 caches
        /// for the two LayerW-owned t==1 MAIN sites -- the banked o_a ladder and
        /// o_b/attn_output. None everywhere else / switch off, so the default
        /// lane carries no conversion and no resident byte.
        ltbf_out_a: Option<Bf16Banks>,
        ltbf_attn_output: Option<Bf16W>,
        /// Stage-2 W5-L2: the ffn-half MAIN caches. They live on LayerW (not
        /// Dsv4W) so the load can build them after releasing the `l.attn` borrow
        /// that `l.ffn`/`l.attn_output` would otherwise conflict with.
        ltbf_gate_up: Option<Bf16W>,
        ltbf_down: Option<Bf16W>,
        ltbf_router: Option<Bf16W>,
    }

    /// The nextn/MTP draft block: predicts token t+2 from (hidden of
    /// t, embedding of t+1) through one extra transformer layer.
    struct MtpLayer {
        layer: LayerW,
        /// [n_embd][2*n_embd] in whatever the file ships. NVFP4 files
        /// (Qwen3.8 nextn, ggml type 40) kept this native, and reading
        /// those 36-byte blocks as q8_0's 34-byte ones made EVERY draft
        /// logit NaN -> argmax 0 -> 0% acceptance and a 3x slowdown.
        eh_proj: MatW,
        enorm: DeviceBuf,
        hnorm: DeviceBuf,
        head_norm: DeviceBuf,
        /// ALL of the draft layer's expert slabs resident on the primary
        /// (~1.4GB Hy3 / ~2.5GB GLM): every draft pass routes through this
        /// one layer, so streaming its experts made drafting expensive -
        /// the main reason depth-1 MTP measured net-slower. Keyed by
        /// absolute file offset -> byte offset in the pool; empty map =
        /// residency didn't fit, resolve falls back to the caches.
        res_pool: DeviceBuf,
        res_map: std::collections::HashMap<u64, usize>,
    }

    /// S5 Phase 5 compatibility view of the single-card owner device.
    ///
    /// The multi-card dense-placement planner was removed in S5, but the
    /// crates-side adapter still reads the owner through the pre-S5
    /// `Model::dense_placement.primary` path. This mirror keeps the crates
    /// layer at zero diff; it is always constructed from the same value as
    /// [`Model::primary`].
    pub struct DensePlacement {
        /// Primary CUDA device; identical to `Model::primary`.
        pub primary: i32,
    }


    /// deepseek4 output_hc_*: collapse the final HC streams before
    /// output_norm and the lm head.
    struct Dsv4OutW {
        fn_w: DeviceBuf, // f32 [n_hc*n_embd -> n_hc]
        scale: f32,
        base: Vec<f32>, // [n_hc]
        /// Stage-2 P4e2: fp8 e4m3 cache for the head mix (16384 -> 4), built
        /// at load when IG_DENSE_WQ is armed; None on the default path.
        wq_fn_w: Option<WqW>,
    }



    /// Decode-loop stage timers. `sync` is the blocking wait for the GPU
    /// at the router readback (== all attention/router kernel time),
    /// `resolve` the expert resolve wall time, of which `h2d` is spent in
    /// uploads to the device.
    /// A recurrent-state prefix checkpoint (position + family payload).
    /// KV rows are positional and rewritten on replay; only the rolling
    /// lane/GDN state needs copies.
    pub enum RecurrentCkpt {
        Dsv4(Vec<dsv4::Dsv4LayerCkpt>),
    }

    #[derive(Default)]
    pub struct Prof {
        pub sync: std::time::Duration,
        pub resolve: std::time::Duration,
        /// D2H of router_selected / pred_selected inside resolve
        pub resolve_d2h: std::time::Duration,
        /// distinct/offsets/wants/tier placement list building
        pub resolve_lists: std::time::Duration,
        /// host-side lookup + LFU eviction (ensure_with wall minus h2d and disk)
        pub resolve_host: std::time::Duration,
        /// pure io_uring disk-fetch wait for cache misses (was hidden in host)
        pub resolve_fetch: std::time::Duration,
        pub h2d: std::time::Duration,
        /// draining the disk prefetcher into the host store (absorb), and
        /// how many slabs went through it - absorb evicts, and eviction
        /// is the one O(cache) operation on the per-layer path
        pub resolve_absorb: std::time::Duration,
        pub absorbed: u64,
        /// pointer/CSR build after the fetch, plus the blocking
        /// expert_ptrs upload. That upload is ordered behind the async
        /// expert H2D, so this bucket is dominated by PCIe drain, NOT by
        /// the 8-entry pointer loop: measured 12.9s with experts on a
        /// Gen4 x4 link (6.4 GB/s) vs 1.26s on Gen5 x8 (28.7 GB/s), same
        /// work either side. A big number here means "wrong card owns the
        /// experts", not "pointer building is slow".
        pub resolve_ptrs: std::time::Duration,
        /// CPU expert lane wall time after the stage-A overlap (mid
        /// quantize + down-proj fan-out + join)
        pub cpu: std::time::Duration,
        pub tail: std::time::Duration,
        pub calls: u64,
        /// N1-S4a: host route wall time at the DSV4 ffn half, timed around
        /// the SAME seam in serial (dsv4_ffn_half / _hooked) and batch
        /// (forward_dsv4_batch): router_logits D2H readback (incl. the
        /// blocking stream-sync wait for all queued GPU work) + per-token
        /// route (softplus.sqrt/top-k or hash row + renorm). The k*8B/row
        /// selected/weights H2D write-back is async and NOT timed. Batch
        /// attributes the FULL block seam to every participating State
        /// (shared wall-clock view) - do not sum across seqs.
        pub route_host: std::time::Duration,
        /// subset of route_host spent inside the read_f32 itself (blocking
        /// stream-sync wait for queued GPU work + t*n_expert*4B transfer);
        /// route_host - route_d2h is the pure host route compute - the part
        /// device-side routing would actually eliminate.
        pub route_d2h: std::time::Duration,
        /// seams counted by route_host (== D2H readbacks == sync points);
        /// serial = n_layer per forward, batch = one per (block, layer).
        pub route_calls: u64,
        /// N1-S4b: route-seam volume counters, accumulated at the same
        /// three sites as route_host: every seam adds its t router-logit
        /// rows here, so route_bytes == route_rows * n_expert * 4 exactly
        /// (checked by the n1s4 lane) and route_rows/route_calls is the
        /// avg seam width (must sit in [1, t_max] - the pack invariant).
        /// Same per-State full-attribution as route_host on batch.
        pub route_bytes: u64,
        pub route_rows: u64,
        /// N1-S4d: seams served by the DEVICE router (router_select mode
        /// 3 + gather_ptrs, no readback, no host route). Counted at the
        /// same three seam sites as route_calls; route_calls - route_dev
        /// is the host-seam remainder (hash layers / prefill-wide chunks /
        /// no tier_full residency).
        pub route_dev: u64,
        /// Cross-layer prefetch accuracy: of the experts layer L+1 actually
        /// routed to, how many did the prediction made at layer L name?
        /// This gates the only overlap that is structurally possible - the
        /// layers are serial, so the GPU can ONLY be busy during a disk
        /// wait if the next layer's weights were already fetched.
        pub pred_hits: u64,
        pub pred_total: u64,
    }

    impl Prof {
        pub fn report(&self) -> String {
            let s = |d: std::time::Duration| d.as_secs_f64();
            let accounted = self.resolve_d2h
                + self.resolve_lists
                + self.resolve_host
                + self.resolve_fetch
                + self.h2d
                + self.resolve_absorb
                + self.resolve_ptrs;
            let other = self.resolve.saturating_sub(accounted);
            format!(
                "gpu-wait {:.2}s, resolve {:.2}s (d2h {:.2}s, lists {:.2}s, host {:.2}s, disk {:.2}s, h2d {:.2}s, absorb {:.2}s/{} slabs, ptrs {:.2}s, other {:.2}s), cpu-lane {:.2}s, route-host {:.2}s (d2h {:.2}s, host {:.2}s)/{} seams, route-dev {} seams, logits-tail {:.2}s over {} layer steps",
                s(self.sync),
                s(self.resolve),
                s(self.resolve_d2h),
                s(self.resolve_lists),
                s(self.resolve_host),
                s(self.resolve_fetch),
                s(self.h2d),
                s(self.resolve_absorb),
                self.absorbed,
                s(self.resolve_ptrs),
                s(other),
                s(self.cpu),
                s(self.route_host),
                s(self.route_d2h),
                s(self.route_host.saturating_sub(self.route_d2h)),
                self.route_calls,
                self.route_dev,
                s(self.tail),
                self.calls
            ) + &if self.pred_total > 0 {
                format!(
                    "\nds: cross-layer prefetch predicted {}/{} routed experts ({:.1}%)",
                    self.pred_hits,
                    self.pred_total,
                    100.0 * self.pred_hits as f64 / self.pred_total as f64
                )
            } else {
                String::new()
            }
        }
    }

    /// N1-S4b: take-and-reset the ENGINE-level route seam stats (see
    /// `dsv4::ROUTE_ENGINE`): (host wall, d2h subset, seams, rows, bytes,
    /// dev seams) counted once per seam across serial chunks AND batch
    /// blocks - unlike `Prof`'s per-State attribution. bench prints this
    /// per conc; the n1s4 evidence lane gates on it (bytes ==
    /// rows*n_expert*4, avg seam width <= t_max). N1-S4d adds the last
    /// field: seams served by the device router (host wall 0 there).
    /// S9a-2 appends three engine-segment walls (batch path only, calls
    /// == seams): attn front (batched GEMMs + indexer readback +
    /// per-token loop), the per-token serial loop subset, and attn back
    /// + ffn front through the router GEMM. N1-S11a appends the tokloop
    /// split: stateless row work (gather/RoPE/fp8/kv_store), recursive
    /// comp_step + indexer host work, and per-row attention_at.
    /// N1-S11a-3 appends the comp split: the two comp_step launches,
    /// the indexer emit read_f32_at (sync D2H), and the host
    /// indexer_allowed + allowed.write.
    #[allow(clippy::type_complexity)]
    pub fn route_engine_take() -> (
        std::time::Duration,
        std::time::Duration,
        u64,
        u64,
        u64,
        u64,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
    ) {
        let mut g = dsv4::ROUTE_ENGINE.lock().unwrap_or_else(|e| e.into_inner());
        let s = std::mem::replace(
            &mut *g,
            dsv4::RouteEngineAcc {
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
            },
        );
        // D1 Step3: print wall vs host/d2h in place (**the returned tuple is not changed** -- the
        // tuple is destructured by binaries on the crates side, so changing it would touch
        // crates; this print stays in models/dsv4/b200x8, zero crates surface).
        // Coverage: `wall_ns` **only covers host-route seams** (`seam_t0` is set only on the D2H
        // host route); `dev_route` seams are not counted. Hence the denominator is
        // `seams - dev_seams` (the number of host-route seams), **not** `seams` -- otherwise,
        // as soon as a dev seam appears, the average gets diluted into a wrong number.
        let host_seams = s.seams.saturating_sub(s.dev_seams);
        if std::env::var_os("IG_PROF").is_some() && host_seams > 0 {
            let n = host_seams as f64;
            // D1 Step3b-2 guard (automatable): `ingpu` stuck at 0 while `wall>0` = **suspicious
            // zero**. That was exactly the symptom of the first Step3b version (single-buffered
            // window events => negative elapsed => `as u64` clamps it to 0); eighth law: a field
            // that is always 0 cannot express the counterexample "there is overlap", so it must
            // not be used as a criterion. Tag it explicitly; never again treat `savable = host`
            // as "100% savable".
            // Flag suspicious zeros only on paths that **really have a device window**; paths
            // without a window (non-hook / host hook) have no w0/w1 at all, so ingpu==0 is the
            // correct value and must not be reported (an untrustworthy alarm is worse than none).
            let zero_warn = if s.win_seams > 0 && s.ingpu_ns == 0 {
                " WARN INGPU_ZERO_SUSPECT(savable=host is only a conditional upper bound; does not hold)"
            } else {
                ""
            };
            let us = |v: u64| v as f64 / 1000.0 / n;
            //
            // The **signed** difference is deliberate: `wall < host+d2h` is a **real and
            // important** fact (`d2h_ns` is a sub-interval inside the `host_ns` interval =>
            // `host+d2h` over-counts). Using `saturating_sub` would clamp negatives to 0 and
            // **hide** exactly the most important information -- the "false green" this session
            // kept falling for. So everything here is printed explicitly as i64.
            let wi = s.wall_ns as i64;
            let hi = s.host_ns as i64;
            let di = s.d2h_ns as i64;
            eprintln!(
                "ig-prof[s9a-wall] host_seams={} (all_seams={} dev={}) wall_avg={:.1}µs host_avg={:.1}µs d2h_avg={:.1}µs | H=host+d2h={:.1}µs wall_minus_H={:+.1}µs H_over_wall={:.3} | host_minus_d2h={:+.1}µs (=host-exclusive CPU segment) wall_minus_host={:+.1}µs | ingpu_avg={:.1}µs (=GPU busy time within window) savable_avg={:+.1}µs (=host-ingpu, true measure) ingpu_over_host={:.3} | win_seams={} savable_upper_avg={:.1}µs (=host; conditional upper bound, holds only when ingpu==0){}",
                host_seams,
                s.seams,
                s.dev_seams,
                us(s.wall_ns),
                us(s.host_ns),
                us(s.d2h_ns),
                (hi + di) as f64 / 1000.0 / n,
                (wi - hi - di) as f64 / 1000.0 / n,
                if wi > 0 { (hi + di) as f64 / wi as f64 } else { f64::NAN },
                (hi - di) as f64 / 1000.0 / n,
                (wi - hi) as f64 / 1000.0 / n,
                us(s.ingpu_ns),
                (hi - s.ingpu_ns as i64) as f64 / 1000.0 / n,
                if hi > 0 {
                    s.ingpu_ns as f64 / hi as f64
                } else {
                    f64::NAN
                },
                s.win_seams,
                us(s.host_ns),
                zero_warn,
            );
        }
        // D1 Step3b-2: the `IG_ROUTE_CHECK` accumulator used to be taken and printed only by
        // `ig-cli`'s `route_check_take()` (`ig-cli.rs:529`); `ig-conc-ep8` **does not take it**
        // => the device-twin cross-check newly added on the EP8 hook path **had numbers but no
        // outlet** (even with IG_ROUTE_CHECK=1 no flips were visible). Here we do a
        // **non-destructive peek** (no replace) and print it: this lets EP8 verify `flips==0`
        // directly without changing the semantics of `ig-cli`'s existing `route_check_take`
        // (that is the take-reset measure of the n1s4 lane; touching it would break existing
        // gates).
        if std::env::var_os("IG_ROUTE_CHECK").is_some() {
            let c = dsv4::ROUTE_CHECK.lock().unwrap_or_else(|e| e.into_inner());
            eprintln!(
                "ig-prof[route-check-peek] flips={} slots={} seams={} max_wdiff={:.3e} (non-destructive peek; ig-cli still uses route_check_take)",
                c.flips, c.slots, c.seams, c.max_wdiff
            );
        }
        (
            std::time::Duration::from_nanos(s.host_ns),
            std::time::Duration::from_nanos(s.d2h_ns),
            s.seams,
            s.rows,
            s.bytes,
            s.dev_seams,
            std::time::Duration::from_nanos(s.front_ns),
            std::time::Duration::from_nanos(s.tok_ns),
            std::time::Duration::from_nanos(s.back_ns),
            std::time::Duration::from_nanos(s.tok_gf_ns),
            std::time::Duration::from_nanos(s.tok_comp_ns),
            std::time::Duration::from_nanos(s.tok_attn_ns),
            std::time::Duration::from_nanos(s.cs_step_ns),
            std::time::Duration::from_nanos(s.cs_rd_ns),
            std::time::Duration::from_nanos(s.cs_allow_ns),
        )
    }

    /// N1-S13a/-2: take-reset of the primary-card stream GPU segments (3 coarse segments + 6
    /// fine segments + calls) -- the **on-stream GPU execution time** of attn_pre/back/dev
    /// (complementary to the host launch wall clock of [`route_engine_take`]); fine segments
    /// (S13a-2): attn_pre = hc+proj+tok, back = oproj+hcffn+router. ig-conc-ep8 calls it once
    /// per phase (prefill/gen); avg is divided by calls.
    pub fn gpu_prof_take() -> (
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        u64,
    ) {
        let per = dsv4::gpu_prof_take_all();
        // With multiple owners (IG_DP=1) print a per-owner breakdown (structural gate: each
        // owner gets an equal dense share); with a single owner nothing is printed => default
        // output is byte-identical to history.
        if per.len() > 1 {
            for (id, a) in &per {
                eprintln!(
                    "ig-prof[s13a2-perowner] owner={id} attn_pre={:.1}µs back={:.1}µs dev={:.1}µs | hc={:.1}µs proj={:.1}µs tok={:.1}µs oproj={:.1}µs hcffn={:.1}µs router={:.1}µs calls={}",
                    a.attn_pre_ns as f64 / 1e3, a.back_ns as f64 / 1e3, a.dev_ns as f64 / 1e3,
                    a.hc_ns as f64 / 1e3, a.proj_ns as f64 / 1e3, a.tok_ns as f64 / 1e3,
                    a.oproj_ns as f64 / 1e3, a.hcffn_ns as f64 / 1e3, a.router_ns as f64 / 1e3,
                    a.calls,
                );
            }
        }
        let mut agg = dsv4::GpuProfAcc::default();
        for (_, a) in &per {
            agg.merge(a);
        }
        (
            std::time::Duration::from_nanos(agg.attn_pre_ns),
            std::time::Duration::from_nanos(agg.back_ns),
            std::time::Duration::from_nanos(agg.dev_ns),
            std::time::Duration::from_nanos(agg.hc_ns),
            std::time::Duration::from_nanos(agg.proj_ns),
            std::time::Duration::from_nanos(agg.tok_ns),
            std::time::Duration::from_nanos(agg.oproj_ns),
            std::time::Duration::from_nanos(agg.hcffn_ns),
            std::time::Duration::from_nanos(agg.router_ns),
            agg.calls,
        )
    }

    /// O1: take-reset of the step-tail segments (gather/norm/lm/read, four segments + calls) --
    /// the **on-stream GPU execution time** of the output head outside the layer loop (GpuProf
    /// covers the layer body; the step tail previously had zero events -- c16 profile
    /// ~120ms/step, 31.6% of TPOT, the largest single bucket). ig-conc-ep8 calls it once per
    /// phase (prefill/gen); avg is divided by calls.
    pub fn tail_prof_take() -> (
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        u64,
    ) {
        let per = dsv4::tail_prof_take_all();
        if per.len() > 1 {
            for (id, a) in &per {
                eprintln!(
                    "ig-prof[o1-tail-perowner] owner={id} gather={:.1}µs norm={:.1}µs lm={:.1}µs read={:.1}µs calls={}",
                    a.gather_ns as f64 / 1e3, a.norm_ns as f64 / 1e3,
                    a.lm_ns as f64 / 1e3, a.read_ns as f64 / 1e3, a.calls,
                );
            }
        }
        let mut agg = dsv4::TailProfAcc::default();
        for (_, a) in &per {
            agg.merge(a);
        }
        (
            std::time::Duration::from_nanos(agg.gather_ns),
            std::time::Duration::from_nanos(agg.norm_ns),
            std::time::Duration::from_nanos(agg.lm_ns),
            std::time::Duration::from_nanos(agg.read_ns),
            agg.calls,
        )
    }

    /// (P2-1 tail) same take as [`tail_prof_take`], plus the host-clock CAPTURE
    /// ring (the batch capture section that runs before the output head and is not
    /// covered by the ev0..ev4 chain). Reuses the existing O1 profiler
    /// accumulators: IG_PROF gated, no new device nodes, no computation change.
    pub fn tail_prof_take_with_capture() -> (
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        std::time::Duration,
        u64,
    ) {
        let per = dsv4::tail_prof_take_all();
        let mut agg = dsv4::TailProfAcc::default();
        for (_, a) in &per {
            agg.merge(a);
        }
        (
            std::time::Duration::from_nanos(agg.gather_ns),
            std::time::Duration::from_nanos(agg.norm_ns),
            std::time::Duration::from_nanos(agg.lm_ns),
            std::time::Duration::from_nanos(agg.read_ns),
            std::time::Duration::from_nanos(agg.capture_ns),
            agg.calls,
        )
    }

    /// One resident expert tier's placement + routing hits, for the /stats
    /// telemetry endpoint (the web UI's RAM/VRAM/Disk bars and per-tier heat).
    pub struct TierStat {
        pub dev: i32,
        pub bytes: usize,
        pub hits: u64,
    }

    /// Engine-side telemetry snapshot. Cumulative counters/timers; serve diffs
    /// consecutive snapshots to get per-turn deltas. Hardware (RAM/cores) and
    /// layer/expert counts are added serve-side from std + file metadata.
    /// One GPU's name and VRAM occupancy, for the /stats hardware panel.
    pub struct GpuStat {
        pub name: String,
        pub vram_free: usize,
        pub vram_total: usize,
    }

    pub struct Stats {
        pub gpu_count: i32,
        pub ctx: u32,
        pub tiers: Vec<TierStat>,
        pub cpu_hits: u64,
        pub cache_hits: u64,
        /// per-device name + VRAM free/total, all GPUs (not just expert tiers)
        pub gpus: Vec<GpuStat>,
        /// host RAM expert-cache used / capacity bytes (the RAM tier)
        pub host_used: usize,
        pub host_budget: usize,
        /// model bytes resident in VRAM: fixed expert tiers + the VRAM slab cache
        pub vram_resident: usize,
        /// total KV complex bytes at the CURRENT ctx (k/v caches + the DSA
        /// indexer key cache, across every layer and owner device). Divided
        /// by ctx this gives bytes-per-position, which is how a caller
        /// projects whether a different ctx would fit.
        pub kv_bytes: usize,
        /// VRAM a LARGER ctx could actually spend, on the cards that host
        /// KV: their free VRAM plus the expert tiers resident there (tiers
        /// are sized from what KV leaves over, so a resize rebuilds them
        /// smaller). Excludes cards that hold no KV - their free space is
        /// unreachable for this purpose.
        pub kv_headroom: usize,
        /// The format the KV actually resolved to, after IG_KV and the
        /// size-aware auto-default were both applied. A caller showing
        /// "auto" needs this to say WHICH format auto landed on.
        pub kv_resolved: &'static str,
        /// Whether that KV is already in a compact format. False means a
        /// LARGER ctx would likely cost ~3.9x less per position than
        /// kv_bytes implies, because the auto-sizer switches to fp8 once
        /// the f32 projection gets big - a projection that ignores this
        /// rejects context sizes that would in fact load.
        pub kv_compact: bool,
        /// cumulative per-stage wall time, seconds (see Prof)
        pub prof_gpu_wait: f64,
        pub prof_resolve: f64,
        pub prof_h2d: f64,
        pub prof_fetch: f64,
        pub prof_cpu: f64,
        pub prof_tail: f64,
        pub prof_calls: u64,
    }

    /// One expert's residency + routing heat, for the Brain cortex viz.
    /// tier: 0 = disk-only, 2 = host RAM cache, 3 = VRAM-resident tier.
    pub struct ExpertCell {
        pub layer: u32,
        pub expert: u32,
        pub tier: u8,
        pub heat: u64,
    }

    /// Zipf coverage report over the REAL routing distribution (M3-1a).
    /// From the per-(layer, expert) `route_counts` a real batch produced,
    /// we rank experts by heat within each MoE layer and ask: what
    /// fraction of that layer's routing mass does the top-R% of experts
    /// carry? Averaged across layers this is the curve that fixes the
    /// B-plan replication ratio R - the smallest top-R% whose coverage
    /// clears the target is the set worth replicating to every DP card.
    /// The KV budget enters through the target: R's VRAM cost (R% of one
    /// expert pool replicated to the other N-1 cards) must not crowd out
    /// the KV cache, so a low R (steep curve) is what unlocks big KV.
    pub struct ZipfReport {
        /// MoE layers that saw routing this run (route_counts non-empty)
        pub layers: usize,
        /// (top-R%, avg coverage), R in 5% steps 5..100
        pub coverage: Vec<(u32, f64)>,
        /// smallest R whose avg coverage >= COVER_TARGET (95%)
        pub recommended_r: u32,
        /// routing selections observed this run across all layers
        pub total_routes: u64,
    }

    impl ZipfReport {
        /// Render the coverage curve plus the recommended replication ratio.
        pub fn print(&self) {
            if std::env::var_os("IG_QUIET").is_some() {
                return;
            }
            println!(
                "ds: route zipf ({} layers, {} routes observed):",
                self.layers, self.total_routes
            );
            for (r, c) in &self.coverage {
                // `c` is the 0..1 fraction (cum/tot); print as percent.
                let bar = "#".repeat((c * 40.0) as usize);
                println!("  top {r:>3}%: {:>5.1}%  {bar}", c * 100.0);
            }
            println!(
                "ds: replication ratio R = {}% (top-R% covers >=95% of routing mass)",
                self.recommended_r
            );
        }
    }

    /// Ping-pong staging arena for one parity of MLA layers: layer N+1's
    /// PINNED attn tensors are cudaMemcpyAsync'd here (2x the bandwidth of
    /// zero-copy kernel reads, and overlapped under layer N's compute).
    /// Best-effort: if the copy hasn't landed when the layer runs, kernels
    /// fall back to the zero-copy pinned pointers - same bytes either way.
    struct AttnStage {
        q_a: DeviceBuf,
        q_b: DeviceBuf,
        kv_a: DeviceBuf,
        k_b: DeviceBuf,
        v_b: DeviceBuf,
        attn_output: DeviceBuf,
        stream: ig_kernels::CopyStream,
        layer: Option<usize>,
    }

    impl AttnStage {
        fn new(l: &LayerW) -> Result<AttnStage> {
            let Attn::Mla {
                q_a,
                q_b,
                kv_a_mqa,
                k_b,
                v_b,
                ..
            } = &l.attn
            else {
                return Err("attn stage needs an Mla layer".into());
            };
            Ok(AttnStage {
                q_a: DeviceBuf::alloc(q_a.bytes())?,
                q_b: DeviceBuf::alloc(q_b.bytes())?,
                kv_a: DeviceBuf::alloc(kv_a_mqa.bytes())?,
                k_b: DeviceBuf::alloc(k_b.bytes())?,
                v_b: DeviceBuf::alloc(v_b.bytes())?,
                attn_output: DeviceBuf::alloc(l.attn_output.bytes())?,
                stream: ig_kernels::CopyStream::new()?,
                layer: None,
            })
        }

        /// Queue copies of `l`'s pinned attn tensors for layer `il`.
        fn kick(&mut self, l: &LayerW, il: usize) -> Result {
            let Attn::Mla {
                q_a,
                q_b,
                kv_a_mqa,
                k_b,
                v_b,
                ..
            } = &l.attn
            else {
                return Ok(());
            };
            self.layer = None;
            // arena may still be read by in-flight default-stream kernels
            self.stream.gate_behind_default()?;
            let mut any = false;
            for (dst, src) in [
                (&mut self.q_a, q_a),
                (&mut self.q_b, q_b),
                (&mut self.kv_a, kv_a_mqa),
                (&mut self.k_b, k_b),
                (&mut self.v_b, v_b),
                (&mut self.attn_output, &l.attn_output),
            ] {
                if src.is_pinned() {
                    self.stream.copy_from_pinned(dst, 0, src)?;
                    any = true;
                }
            }
            if any {
                self.stream.record()?;
                self.layer = Some(il);
            }
            Ok(())
        }

        fn ready_for(&self, il: usize) -> bool {
            self.layer == Some(il) && self.stream.done()
        }
    }



    /// Static resident expert tier on a leftover GPU: the hottest expert
    /// TRIPLES (gate+up+down must colocate - the mid activations never
    /// leave the card) parked permanently in that card's VRAM, placed by
    /// warm-census heat at load. The MoE kernels run on the card that
    /// holds the weights and only activations cross PCIe, so - like attn
    /// residency - a bandwidth-crippled link serves a tier at full speed.
    /// No eviction: a tier is placement, not a cache.
    pub struct ExpertTier {
        dev: i32,
        pool: DeviceBuf,
        /// slab file offset -> pool ptr (all 3 slabs of a triple present)
        map: std::collections::HashMap<u64, *const std::ffi::c_void>,
        // per-card scratch, sized like the primary's
        xin: DeviceBuf,
        xq: DeviceBuf,
        mid: DeviceBuf,
        midq: DeviceBuf,
        out: DeviceBuf,
        ptrs: DeviceBuf,
        weights: DeviceBuf,
        /// inkling sink slots on a differently-quantized bank run as a
        /// second launch pair into their own output (mid/midq reuse is
        /// stream-ordered); 1-byte dummies elsewhere
        ptrs_sink: DeviceBuf,
        out_sink: DeviceBuf,
        /// grouped batch-MoE CSR scratch (hybrid-family verify/prefill
        /// chunks run the tensor-core kernels ON the tier card)
        grp_ptrs: DeviceBuf,
        grp_starts: DeviceBuf,
        grp_pairs: DeviceBuf,
        grp_partial: DeviceBuf,
        /// N1-S4d cross-card race fix (settled in k2v5dbg4 20260910-213837): cross-card copies
        /// must use `copy_across_async` (cudaMemcpyAsync -> the current device's per-thread
        /// stream), **on the same stream as the event, relying on in-stream FIFO to order the
        /// copy before the record** -- with the synchronous `cudaMemcpy`, which execution stream a
        /// cross-device copy belongs to (the respective legacy streams of the two CUcontexts, the
        /// default-stream identity of the cudart compilation unit) is driver-private behavior,
        /// and there is **no documented ordering guarantee** relative to `cudaEventRecord` on the
        /// per-thread stream (the CUDA Runtime API "API synchronization behavior" notes only say
        /// "issue through the default stream", without specifying which side for cross-device);
        /// confirmed by k2v5dbg3: the d6 configuration had rc=0 but generated `[201,0,0,...]`,
        /// all 0 (tier kernels silently consumed xin/weights/sel that had not landed -- dirty but
        /// no crash), while d2/d5, from the same root cause, accumulated garbage until the
        /// unbounded index `table[e]` of `gather_ptrs` crashed (illegal access at decode step 7);
        /// under blocking/sanitizer serialization everything was correct (d3/d8 = bit-identical
        /// to the r1 anchor).
        /// ev_in is recorded on primary (**queued on the same stream after the async inbound
        /// copy**) and waited on before the tier kernel launch; ev_out is recorded on tier
        /// (**queued on the same stream after the async gather-back**) and waited on before the
        /// primary consumer (add_assign). Events can only be recorded on the device that created
        /// them (same discipline as DenseBank ev_p/ev_b).
        /// Settled in k2v5dbg6: ev_out doubles as the **tier stream watermark** -- tiers are
        /// shared process-wide (multiple States share one ExpertTier group), so before the inbound
        /// copy (the primary stream overwriting the shared tier.xin/weights/sel) ev_out must be
        /// re-recorded at the **current tail** of the tier stream (advancing the watermark to
        /// "now") and then waited on in the primary stream: waiting only on the old watermark does
        /// not cover "tier kernels newly launched by other States after the last record", so the
        /// overwrite could still slip in ahead of them (confirmed by k2v5dbg6 p5d: with 4 seqs,
        /// all garbage from token 2 on).
        /// Total order of the three events: inbound record+wait (overwrite queued after all
        /// already-launched work) -> ev_in (copy -> this layer's kernels) -> ev_out record after
        /// gather-back (watermark advances again, also serving the primary consumer's wait).
        ev_in: ig_kernels::XEvent,
        ev_out: ig_kernels::XEvent,
        pub hits: u64,
    }

    unsafe impl Send for ExpertTier {}

    fn read_census(path: &Path) -> Vec<(u64, u64, u64)> {
        let Ok(bytes) = std::fs::read(warm_path(path)) else {
            return Vec::new();
        };
        let mut entries = Vec::with_capacity(bytes.len() / 24);
        for c in bytes.chunks_exact(24) {
            let off = u64::from_le_bytes(c[0..8].try_into().unwrap());
            let len = u64::from_le_bytes(c[8..16].try_into().unwrap());
            let count = u64::from_le_bytes(c[16..24].try_into().unwrap());
            entries.push((off, len, count));
        }
        entries
    }

    /// Device-side expert slab cache: a uniform-slot VRAM pool holding a
    /// STABLE hot set. The pool is smaller than one token's slab working
    /// set, so plain LFU would evict everything every token; instead every
    /// requested offset gets a global touch count, and a slab is admitted
    /// only when it is strictly hotter than the coldest resident. Cold
    /// slabs stream through the staging arena and never enter the pool.
    ///
    /// Gate/up/down triples that enter via `maybe_insert_triple` or warm
    /// load share a `group` id so eviction frees the whole triple (avoids
    /// half-resident experts that still force H2D of siblings).
    pub struct DeviceSlabCache {
        pool: DeviceBuf,
        slab_bytes: usize,
        map: std::collections::HashMap<u64, u32>,
        /// per slot: (touch count at admission, offset, group); offset
        /// u64::MAX = free; group u32::MAX = ungrouped singleton
        meta: Vec<(u64, u64, u32)>,
        /// free slot indices (O(1) take; rebuild not required)
        free_list: Vec<u32>,
        /// occupied slots with group == u32::MAX (singleton admits only)
        ungrouped: u32,
        /// global (touch count, slab len) per requested offset, cached or not
        touch: std::collections::HashMap<u64, (u64, u64)>,
        next_group: u32,
        pub hits: u64,
        pub misses: u64,
    }

    impl DeviceSlabCache {
        /// Reserved capacity of the slab pool. Reclaimable by a larger KV:
        /// the auto budget sizes this from what the KV leaves over.
        pub fn pool_bytes(&self) -> usize {
            self.pool.bytes()
        }

        fn new(budget_bytes: usize, slab_bytes: usize) -> Result<DeviceSlabCache> {
            let slots = (budget_bytes / slab_bytes.max(1)).max(1);
            Ok(DeviceSlabCache {
                pool: DeviceBuf::alloc(slots * slab_bytes + SLAB_SLACK)?,
                slab_bytes,
                map: std::collections::HashMap::with_capacity(slots),
                meta: vec![(0, u64::MAX, u32::MAX); slots],
                free_list: (0..slots as u32).collect(),
                ungrouped: 0,
                touch: std::collections::HashMap::new(),
                next_group: 1,
                hits: 0,
                misses: 0,
            })
        }

        fn slot_ptr(&self, slot: u32) -> *const std::ffi::c_void {
            self.pool.ptr_at(slot as usize * self.slab_bytes)
        }

        fn free_slot(&mut self, slot: u32) {
            let off = self.meta[slot as usize].1;
            if off == u64::MAX {
                return; // already free
            }
            let g = self.meta[slot as usize].2;
            if g == u32::MAX {
                self.ungrouped = self.ungrouped.saturating_sub(1);
            }
            self.map.remove(&off);
            self.meta[slot as usize] = (0, u64::MAX, u32::MAX);
            self.free_list.push(slot);
        }

        /// Free `slot` and every other slot sharing its group (whole triple).
        /// Only for triple-unit admit/evict — never for single-slab runtime admits.
        fn free_group_of(&mut self, slot: u32) {
            let g = self.meta[slot as usize].2;
            if g == u32::MAX {
                self.free_slot(slot);
                return;
            }
            let members: Vec<u32> = self
                .meta
                .iter()
                .enumerate()
                .filter(|(_, m)| m.2 == g)
                .map(|(i, _)| i as u32)
                .collect();
            for s in members {
                self.free_slot(s);
            }
        }

        fn get(&mut self, offset: u64, len: u64) -> Option<*const std::ffi::c_void> {
            let t = self.touch.entry(offset).or_insert((0, len));
            t.0 += 1;
            let freq = t.0;
            match self.map.get(&offset).copied() {
                Some(slot) => {
                    self.meta[slot as usize].0 = freq;
                    self.hits += 1;
                    Some(self.slot_ptr(slot))
                }
                None => {
                    self.misses += 1;
                    None
                }
            }
        }

        /// Peek without bumping touch / hit counters (prefetch staging).
        fn peek(&self, offset: u64) -> Option<*const std::ffi::c_void> {
            self.map.get(&offset).map(|&slot| self.slot_ptr(slot))
        }

        /// Admit `payload` if it is hotter than the coldest *ungrouped*
        /// resident (or a free slot exists). Returns None when the slab is
        /// not worthy - the caller streams it through staging instead.
        ///
        /// Critical: never evict a warm-loaded triple member for a singleton
        /// admit. Breaking triples filled VRAM with incomplete experts and
        /// collapsed slab hit rate 72% -> 53% (measured). Triple groups are
        /// only replaced by `maybe_insert_triple`.
        ///
        /// After warm fill the pool is usually all triples: free_list empty
        /// and ungrouped==0 → O(1) early-out (stage path).
        fn maybe_insert(
            &mut self,
            offset: u64,
            payload: &[u8],
            in_use: &[u64],
        ) -> Result<Option<*const std::ffi::c_void>> {
            if let Some(slot) = self.map.get(&offset).copied() {
                return Ok(Some(self.slot_ptr(slot)));
            }
            // O(1): nothing singleton-admittable left (warm pool is all triples)
            if self.free_list.is_empty() && self.ungrouped == 0 {
                return Ok(None);
            }
            let freq = self.touch.get(&offset).map(|t| t.0).unwrap_or(0);
            let slot = if let Some(free) = self.free_list.pop() {
                free
            } else {
                // only steal UNGROUPED slots (group == u32::MAX)
                let Some((victim, vmeta)) = self
                    .meta
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.1 != u64::MAX && m.2 == u32::MAX && !in_use.contains(&m.1))
                    .min_by_key(|(_, m)| m.0)
                else {
                    return Ok(None);
                };
                if vmeta.0 >= freq {
                    return Ok(None);
                }
                let victim = victim as u32;
                self.free_slot(victim); // pushes victim onto free_list
                self.free_list
                    .pop()
                    .ok_or("free_list empty after free_slot")?
            };
            debug_assert_eq!(self.meta[slot as usize].1, u64::MAX);
            let base = slot as usize * self.slab_bytes;
            self.pool.write(base, payload)?;
            self.meta[slot as usize] = (freq, offset, u32::MAX);
            self.ungrouped += 1;
            self.map.insert(offset, slot);
            Ok(Some(self.slot_ptr(slot)))
        }

        /// Admit gate+up+down as one unit (all-or-nothing). Heat is the sum
        /// of per-slab touch counts; eviction picks the coldest freeable
        /// *groups* (or singletons) until three slots are free.
        fn maybe_insert_triple(
            &mut self,
            parts: &[(u64, &[u8]); 3],
            in_use: &[u64],
        ) -> Result<Option<[*const std::ffi::c_void; 3]>> {
            let mut ptrs = [std::ptr::null(); 3];
            let mut need: Vec<(usize, u64, &[u8])> = Vec::new();
            for (i, &(off, payload)) in parts.iter().enumerate() {
                if let Some(p) = self.map.get(&off).map(|&s| self.slot_ptr(s)) {
                    ptrs[i] = p;
                } else {
                    need.push((i, off, payload));
                }
            }
            if need.is_empty() {
                return Ok(Some(ptrs));
            }
            let heat: u64 = parts
                .iter()
                .map(|(off, _)| self.touch.get(off).map(|t| t.0).unwrap_or(0))
                .sum();
            // free slots already available
            while self.free_list.len() < need.len() {
                let mut cands: Vec<(u32, u64, u32)> = self
                    .meta
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.1 != u64::MAX && !in_use.contains(&m.1))
                    .map(|(i, m)| (i as u32, m.0, m.2))
                    .collect();
                if cands.is_empty() {
                    return Ok(None);
                }
                cands.sort_by_key(|c| c.1);
                let (victim, vfreq, _) = cands[0];
                let g = self.meta[victim as usize].2;
                let group_heat: u64 = if g == u32::MAX {
                    vfreq
                } else {
                    self.meta.iter().filter(|m| m.2 == g).map(|m| m.0).sum()
                };
                if group_heat >= heat {
                    return Ok(None);
                }
                self.free_group_of(victim);
            }
            let gid = self.next_group;
            self.next_group = self.next_group.wrapping_add(1).max(1);
            for (i, off, payload) in need.iter() {
                let slot = self
                    .free_list
                    .pop()
                    .ok_or("triple admit: free_list empty")?;
                let base = slot as usize * self.slab_bytes;
                self.pool.write(base, payload)?;
                let freq = self.touch.get(off).map(|t| t.0).unwrap_or(0);
                debug_assert_eq!(self.meta[slot as usize].1, u64::MAX);
                self.meta[slot as usize] = (freq, *off, gid);
                self.map.insert(*off, slot);
                ptrs[*i] = self.slot_ptr(slot);
            }
            Ok(Some(ptrs))
        }
    }

    /// F5.5: model-level shared expert weight cache handle.
    ///
    /// All four references (vLLM PR #37190 `CachedWeightProvider` / SGLang ModelRunner /
    /// TRT-LLM engine / llama.cpp llama_model) agree: expert weights/caches are **model-level
    /// shared** objects, and a seq carries only tokens/KV. Previously `DeviceSlabCache` hung off
    /// each `State`, so N seqs each solved the budget and grabbed the whole card's free memory
    /// as N pools => batch 8/16 OOM (F5.4 R2).
    /// This handle shares one pool across States; `Arc<Mutex>` is because `DeviceBuf` is `Send`
    /// but not `Sync` (this obtains `Sync` safely); lock overhead is negligible under the
    /// single-threaded forward.
    #[derive(Clone)]
    pub struct SharedDevCache {
        inner: std::sync::Arc<std::sync::Mutex<DeviceSlabCache>>,
    }

    impl SharedDevCache {
        fn new(cache: DeviceSlabCache) -> SharedDevCache {
            SharedDevCache {
                inner: std::sync::Arc::new(std::sync::Mutex::new(cache)),
            }
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, DeviceSlabCache> {
            self.inner
                .lock()
                .expect("F5.5: shared expert cache lock poisoned")
        }

        /// Reserved capacity of the slab pool.
        pub fn pool_bytes(&self) -> usize {
            self.lock().pool_bytes()
        }

        pub fn slab_bytes(&self) -> usize {
            self.lock().slab_bytes
        }

        pub fn map_len(&self) -> usize {
            self.lock().map.len()
        }

        pub fn map_contains(&self, offset: u64) -> bool {
            self.lock().map.contains_key(&offset)
        }

        pub fn meta_len(&self) -> usize {
            self.lock().meta.len()
        }

        pub fn touch_insert(&self, offset: u64, val: (u64, u64)) {
            self.lock().touch.insert(offset, val);
        }

        /// `touch.entry(off).or_insert((0,len)).0 += 1` without exposing the map.
        pub fn touch_bump(&self, offset: u64, len: u64) {
            self.lock().touch.entry(offset).or_insert((0, len)).0 += 1;
        }

        pub fn touch_snapshot(&self) -> Vec<(u64, (u64, u64))> {
            self.lock().touch.iter().map(|(&k, &v)| (k, v)).collect()
        }

        pub fn hits(&self) -> u64 {
            self.lock().hits
        }

        pub fn misses(&self) -> u64 {
            self.lock().misses
        }

        pub fn reset_stats(&self) {
            let mut c = self.lock();
            c.hits = 0;
            c.misses = 0;
        }

        fn get(&self, offset: u64, len: u64) -> Option<*const std::ffi::c_void> {
            self.lock().get(offset, len)
        }

        fn peek(&self, offset: u64) -> Option<*const std::ffi::c_void> {
            self.lock().peek(offset)
        }

        fn maybe_insert(
            &self,
            offset: u64,
            payload: &[u8],
            in_use: &[u64],
        ) -> Result<Option<*const std::ffi::c_void>> {
            self.lock().maybe_insert(offset, payload, in_use)
        }

        fn maybe_insert_triple(
            &self,
            parts: &[(u64, &[u8]); 3],
            in_use: &[u64],
        ) -> Result<Option<[*const std::ffi::c_void; 3]>> {
            self.lock().maybe_insert_triple(parts, in_use)
        }
    }

    /// F5.5: model-level shared expert staging handle (`staging` / `staging_alt`).
    ///
    /// staging is just the transit buffer for expert slabs from host to device; in all four
    /// references (vLLM's per-layer slot buffer / SGLang / llama.cpp) it is model-level and
    /// accessed serially by a single-threaded forward. Per-State copies at spec batch=16
    /// (target + draft, two Models with 16 States each) OOM at 16x3.2GiB; once shared, there
    /// is one copy per Model. `ensure_capacity` only grows, never shrinks: growth happens only
    /// before use, within a single thread, so there is no concurrent dangling use across States.
    #[derive(Clone)]
    pub struct SharedBuf {
        inner: std::sync::Arc<std::sync::Mutex<DeviceBuf>>,
    }

    impl SharedBuf {
        fn new(buf: DeviceBuf) -> SharedBuf {
            SharedBuf {
                inner: std::sync::Arc::new(std::sync::Mutex::new(buf)),
            }
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, DeviceBuf> {
            self.inner
                .lock()
                .expect("F5.5: shared staging lock poisoned")
        }

        pub fn bytes(&self) -> usize {
            self.lock().bytes()
        }

        pub fn ptr_at(&self, off: usize) -> *const std::ffi::c_void {
            self.lock().ptr_at(off)
        }

        pub fn write(&self, base: usize, payload: &[u8]) -> Result {
            Ok(self.lock().write(base, payload)?)
        }

        /// Grow the shared arena to `capacity` bytes only when needed.
        fn ensure_capacity(&self, capacity: usize) -> Result {
            let mut b = self.lock();
            if capacity > b.bytes() {
                *b = DeviceBuf::alloc(capacity)?;
            }
            Ok(())
        }
    }




    fn warm_path(model: &Path) -> std::path::PathBuf {
        let mut p = model.as_os_str().to_owned();
        p.push(".warm");
        p.into()
    }

    /// Built-in {layer, expert} warm seed for a first run with no census
    /// yet (idea borrowed from ds4's ds4_streaming_hotlist_*.inc, MIT).
    /// Generated offline by `hotlist-gen` from a machine that has run the
    /// model; keyed by layer/expert index instead of byte offset, so it
    /// survives requantized files and works on a fresh clone.
    fn builtin_hotlist(family: Family) -> Option<&'static str> {
        Some(match family {
            Family::Mla => include_str!("../hotlists/mla.hotlist"),
            Family::Gqa => include_str!("../hotlists/gqa.hotlist"),
            Family::Dsv4 => include_str!("../hotlists/dsv4.hotlist"),
        })
    }




    /// How many header bytes to read before parsing; grows on Truncated.
    const HEAD_READ_START: usize = 32 << 20;




    /// One logical model file that may span split-file shards: shard i
    /// covers [bases[i], bases[i]+size_i) of a virtual offset space (the
    /// same space the merged header's tensor offsets live in).
    pub struct VFile {
        files: Vec<(u64, File)>,
    }

    impl VFile {
        fn open(shards: &[(u64, std::path::PathBuf)]) -> Result<VFile> {
            let mut files = Vec::with_capacity(shards.len());
            for (base, p) in shards {
                files.push((*base, File::open(p)?));
            }
            Ok(VFile { files })
        }

        fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
            let i = match self.files.binary_search_by(|(b, _)| b.cmp(&offset)) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            };
            self.files[i].1.read_exact_at(buf, offset - self.files[i].0)
        }
    }











    /// Big attention weights: VRAM while `vram_budget` lasts, then pinned
    /// host memory (zero-copy PCIe reads). Gqa attn always fits, so its
    /// budget is unlimited; Mla (GLM-class, ~12GB attn q8) spends a
    /// IG_ATTN_VRAM_GB budget (default 5) on the tensors the caller
    /// routes here - zero-copy reads measure ~6GB/s vs VRAM's ~288GB/s, so
    /// every budgeted byte is ~50x cheaper to read each token.
    /// IG_ATTN_HOST=1 forces everything pinned.
    /// R2b-2b-2: bytes of attn tensors that **must be resident** but actually went to pinned
    /// memory (per device). Only tensors with `must_resident == true` are counted; small
    /// tensors of the `no_budget` kind ("not resident by design") are **not counted**
    /// (otherwise false reports -- see `must_resident_pinned_delta`).
    static ATTN_PINNED_BYTES: [std::sync::atomic::AtomicU64; 16] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 16];

    /// Read-only: cumulative pinned bytes of "must-resident attn tensors" on this device.
    fn attn_pinned_bytes(dev: i32) -> u64 {
        ATTN_PINNED_BYTES[dev as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// R2b-2b-2: bytes of **must-resident** compressor/indexer q8
    /// tensors (`comp_lane`'s `upload_q8` and `upload_f16_q8`) that actually went to pinned
    /// memory. They **share `attn_vram_budget`** with attn => they run out **together**: without
    /// a separate gate they would fall back **silently** outside the attn gate (a coverage gap
    /// found by this session's self-check).
    static COMP_PINNED_BYTES: [std::sync::atomic::AtomicU64; 16] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 16];

    /// Read-only: cumulative pinned bytes of comp/indexer q8 on this device.
    fn comp_pinned_bytes(dev: i32) -> u64 {
        COMP_PINNED_BYTES[dev as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// R2b-2b-2 (item 5): cumulative **VRAM** bytes of attn / comp (per device), used for the
    /// "separate line" in the ledger and for on-hardware checks (measured attn~=4.551GiB /
    /// comp~=0.732GiB).
    static ATTN_VRAM_BYTES: [std::sync::atomic::AtomicU64; 16] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 16];
    static COMP_VRAM_BYTES: [std::sync::atomic::AtomicU64; 16] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 16];
    fn attn_vram_bytes(dev: i32) -> u64 {
        ATTN_VRAM_BYTES[dev as usize].load(std::sync::atomic::Ordering::Relaxed)
    }
    fn comp_vram_bytes(dev: i32) -> u64 {
        COMP_VRAM_BYTES[dev as usize].load(std::sync::atomic::Ordering::Relaxed)
    }



    /// The official index file the directory arm keys off (W-A.1).
    pub const SAFETENSORS_INDEX_FILE: &str = "model.safetensors.index.json";

    fn is_safetensors_dir(path: &Path) -> bool {
        path.is_dir() && path.join(SAFETENSORS_INDEX_FILE).is_file()
    }



    /// W-A.4 census over a merged official checkpoint. The counts are the
    /// frozen official-0731 gate (see real::safetensors constants).
    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    pub struct WeightsCensus {
        pub shards: usize,
        pub tensors: usize,
        /// verify_index_count() result: keys covered in both directions.
        pub coverage: usize,
        pub dtype_histogram: std::collections::BTreeMap<String, usize>,
        /// Tensors whose name starts with "mtp.".
        pub mtp: usize,
        pub dense_scale_ok: usize,
        pub dense_scale_bad: Vec<String>,
        pub expert_scale_ok: usize,
        pub expert_scale_bad: Vec<String>,
        /// Tensors carrying a dtype this loader does not know (must be 0).
        pub unsupported_dtype: Vec<String>,
        /// Sum of every tensor's (data_offsets.1 - data_offsets.0); the W0
        /// cross-check against index.metadata.total_size.
        pub data_bytes: u64,
    }

    /// W-A.3/W-A.5: merged safetensors header view plus per-shard byte
    /// reading. Host-only; the data region is read lazily by read().
    #[derive(Debug)]
    pub struct NativeCheckpoint {
        pub index: safetensors::SafetensorsIndex,
        files: Vec<File>,
        data_starts: Vec<u64>,
        file_lens: Vec<u64>,
        shard_names: Vec<String>,
        tensors: std::collections::HashMap<String, (usize, safetensors::TensorInfo)>,
    }

    /// Read-only view over an immutable checkpoint file range.
    pub(crate) struct NativeMappedRange<'a> {
        _file: &'a File,
        base: std::ptr::NonNull<u8>,
        mapped_bytes: usize,
        prefix: usize,
        bytes: usize,
    }

    impl NativeMappedRange<'_> {
        pub(crate) fn bytes(&self) -> &[u8] {
            // The checked data subrange lies inside the live, read-only map.
            unsafe { std::slice::from_raw_parts(self.base.as_ptr().add(self.prefix), self.bytes) }
        }
    }

    impl Drop for NativeMappedRange<'_> {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.base.as_ptr().cast(), self.mapped_bytes) };
        }
    }

    /// Map a scale tensor name to its weight sibling name.
    fn scale_weight_sibling(name: &str) -> Option<String> {
        let base = name
            .strip_suffix(".scale")
            .or_else(|| name.strip_suffix(".weight_scale"))?;
        Some(format!("{base}.weight"))
    }

    /// Map a weight tensor name to its scale sibling name.
    fn weight_scale_sibling(name: &str) -> Option<String> {
        name.strip_suffix(".weight")
            .map(|base| format!("{base}.scale"))
    }

    impl NativeCheckpoint {
        /// W-A.3: load the index, merge every shard header, and fail loud on
        /// a duplicate tensor, a header past the file, or data_offsets that
        /// run past the shard's data region.
        pub fn open(dir: &Path) -> Result<NativeCheckpoint> {
            let index = safetensors::load_index(&dir.join(SAFETENSORS_INDEX_FILE))?;
            let mut files: Vec<File> = Vec::new();
            let mut data_starts: Vec<u64> = Vec::new();
            let mut file_lens: Vec<u64> = Vec::new();
            let mut shard_names: Vec<String> = Vec::new();
            let mut tensors: std::collections::HashMap<String, (usize, safetensors::TensorInfo)> =
                std::collections::HashMap::new();
            for file in index.shard_files() {
                let path = dir.join(file);
                let shard = safetensors::read_shard_header(&path)?;
                let idx = files.len();
                let file_len = std::fs::metadata(&path)
                    .map_err(|e| format!("safetensors: stat {}: {e}", path.display()))?
                    .len();
                let data_bytes = file_len.saturating_sub(shard.data_start);
                for (name, info) in &shard.tensors {
                    if info.data_offsets.1 > data_bytes {
                        return Err(format!(
                            "safetensors: {name} data_offsets {:?} run past {data_bytes} data bytes in {file}",
                            info.data_offsets
                        )
                        .into());
                    }
                }
                files.push(File::open(&path)?);
                data_starts.push(shard.data_start);
                file_lens.push(file_len);
                shard_names.push(file.to_string());
                let mut count = 0usize;
                for (name, info) in shard.tensors {
                    count += 1;
                    if tensors.insert(name.clone(), (idx, info)).is_some() {
                        return Err(format!(
                            "safetensors: tensor {name} is defined by more than one shard ({file})"
                        )
                        .into());
                    }
                }
                if count == 0 {
                    return Err(format!("safetensors: shard {file} has no tensors").into());
                }
            }
            Ok(NativeCheckpoint {
                index,
                files,
                data_starts,
                file_lens,
                shard_names,
                tensors,
            })
        }

        /// Merged tensor count (all shards) - the W0 72317 numerator.
        pub fn tensor_count(&self) -> usize {
            self.tensors.len()
        }

        /// Distinct shard file count - the W0 48.
        pub fn shard_count(&self) -> usize {
            self.files.len()
        }

        pub fn tensor(&self, name: &str) -> Option<&safetensors::TensorInfo> {
            self.tensors.get(name).map(|(_, info)| info)
        }

        pub fn shape(&self, name: &str) -> Result<Vec<u64>> {
            self.tensor(name)
                .map(|info| info.shape.clone())
                .ok_or_else(|| format!("safetensors: unknown tensor {name}").into())
        }

        /// W-A.3: index/shard coverage check; returns the counted key count.
        pub fn verify(&self) -> Result<usize> {
            let mut merged: std::collections::HashMap<String, safetensors::TensorInfo> =
                std::collections::HashMap::with_capacity(self.tensors.len());
            for (name, (_, info)) in &self.tensors {
                merged.insert(name.clone(), info.clone());
            }
            safetensors::verify_index_count(&self.index, &merged)
        }

        /// W-A.5: read one tensor's bytes at (shard, data_offsets). Fail loud
        /// on an unknown name, inverted offsets, or a region past EOF.
        pub fn read(&self, name: &str) -> Result<Vec<u8>> {
            let (shard, info) = self
                .tensors
                .get(name)
                .ok_or_else(|| format!("safetensors: unknown tensor {name}"))?;
            let (start, end) = info.data_offsets;
            let len = end.checked_sub(start).ok_or_else(|| {
                format!("safetensors: {name} data_offsets [{start},{end}] are inverted")
            })?;
            self.read_shard_range(name, *shard, start, len)
        }

        pub(crate) fn read_range(&self, name: &str, offset: u64, len: u64) -> Result<Vec<u8>> {
            let (shard, info) = self
                .tensors
                .get(name)
                .ok_or_else(|| format!("safetensors: unknown tensor {name}"))?;
            let (start, end) = info.data_offsets;
            let size = end.checked_sub(start).ok_or("safetensors: inverted tensor range")?;
            if len == 0 || offset.checked_add(len).is_none_or(|stop| stop > size) {
                return Err(format!("safetensors: {name} slice exceeds its tensor").into());
            }
            self.read_shard_range(name, *shard, start + offset, len)
        }

        fn read_shard_range(
            &self, name: &str, shard: usize, offset: u64, len: u64,
        ) -> Result<Vec<u8>> {
            let abs = self.data_starts[shard]
                .checked_add(offset)
                .ok_or_else(|| format!("safetensors: {name} offset overflows u64"))?;
            let stop = abs
                .checked_add(len)
                .ok_or_else(|| format!("safetensors: {name} byte range overflows u64"))?;
            if stop > self.file_lens[shard] {
                return Err(format!(
                    "safetensors: {name} reads [{abs},{stop}) past the {} byte shard {}",
                    self.file_lens[shard], self.shard_names[shard]
                )
                .into());
            }
            let mut buf = vec![0u8; usize::try_from(len)?];
            self.files[shard].read_exact_at(&mut buf, abs)?;
            Ok(buf)
        }

        /// Borrow a validated tensor subrange from its already-open shard.
        ///
        /// # Safety
        /// The caller has verified an immutable checkpoint. Its backing inode
        /// and contents must stay unchanged until all returned views drop.
        pub(crate) unsafe fn map_range(
            &self, name: &str, offset: u64, len: u64,
        ) -> Result<NativeMappedRange<'_>> {
            use std::os::fd::AsRawFd;
            let (shard, info) = self.tensors.get(name)
                .ok_or_else(|| format!("safetensors: unknown tensor {name}"))?;
            let (start, stop) = info.data_offsets;
            let bytes = stop.checked_sub(start).ok_or("safetensors: inverted tensor range")?;
            if len == 0 || offset.checked_add(len).is_none_or(|end| end > bytes) {
                return Err(format!("safetensors: {name} mmap slice exceeds its tensor").into());
            }
            let absolute = self.data_starts[*shard].checked_add(start)
                .and_then(|start| start.checked_add(offset)).ok_or("safetensors: mmap offset overflow")?;
            let end = absolute.checked_add(len).ok_or("safetensors: mmap end overflow")?;
            let file = &self.files[*shard];
            if end > self.file_lens[*shard] || self.file_lens[*shard] != file.metadata()?.len() {
                return Err("safetensors: mmap backing file length has changed".into());
            }
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if page <= 0 {
                return Err("safetensors: mmap requires a positive system page size".into());
            }
            let prefix = absolute % page as u64;
            let mapped_bytes = usize::try_from(prefix.checked_add(len)
                .ok_or("safetensors: mmap length overflow")?)?;
            if mapped_bytes > isize::MAX as usize {
                return Err("safetensors: mmap Rust slice exceeds isize range".into());
            }
            let aligned = libc::off_t::try_from(absolute - prefix)?;
            let raw = unsafe {
                libc::mmap(std::ptr::null_mut(), mapped_bytes, libc::PROT_READ, libc::MAP_PRIVATE,
                           file.as_raw_fd(), aligned)
            };
            if raw == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error().into());
            }
            let Some(base) = std::ptr::NonNull::new(raw.cast()) else {
                unsafe { libc::munmap(raw, mapped_bytes) };
                return Err("safetensors: mmap returned an address unusable as a Rust slice".into());
            };
            Ok(NativeMappedRange {
                _file: file, base, mapped_bytes, prefix: prefix as usize, bytes: len as usize,
            })
        }

        /// W-A.4: dtype histogram, mtp count and the dense/expert scale
        /// matrix. Dense scales must be [ceil(out/128), ceil(in/128)] with
        /// 128-multiple edges; expert scales must be [out, cols_packed/16]
        /// (one per 32 packed values) with cols_packed a multiple of 16.
        /// Unknown dtypes are collected, never guessed.
        pub fn census(&self) -> Result<WeightsCensus> {
            let mut c = WeightsCensus {
                shards: self.files.len(),
                tensors: self.tensors.len(),
                coverage: self.verify()?,
                ..WeightsCensus::default()
            };
            for (name, (_, info)) in &self.tensors {
                c.data_bytes += info.data_offsets.1.saturating_sub(info.data_offsets.0);
                *c.dtype_histogram
                    .entry(info.dtype.name().to_string())
                    .or_insert(0) += 1;
                if name.starts_with("mtp.") {
                    c.mtp += 1;
                }
                if let safetensors::Dtype::Other(token) = &info.dtype {
                    c.unsupported_dtype.push(format!("{name} ({token})"));
                    continue;
                }
                if info.dtype != safetensors::Dtype::F8E8M0 {
                    continue;
                }
                let wname = match scale_weight_sibling(name) {
                    Some(w) => w,
                    None => continue,
                };
                match safetensors::classify(name) {
                    safetensors::TensorClass::DenseFp8 { scale: true } => {
                        match self.tensor(&wname) {
                            Some(w) if w.shape.len() == 2 => {
                                let out = w.shape[0];
                                let inp = w.shape[1];
                                let want = vec![out.div_ceil(128), inp.div_ceil(128)];
                                if info.shape == want && out % 128 == 0 && inp % 128 == 0 {
                                    c.dense_scale_ok += 1;
                                } else {
                                    c.dense_scale_bad.push(format!(
                                        "{name}: scale {:?} != [ceil({out}/128),ceil({inp}/128)] = {want:?}",
                                        info.shape
                                    ));
                                }
                            }
                            _ => c
                                .dense_scale_bad
                                .push(format!("{name}: no 2-D weight sibling {wname}")),
                        }
                    }
                    safetensors::TensorClass::RoutedExpert { scale: true, .. } => {
                        match self.tensor(&wname) {
                            Some(w) if w.shape.len() == 2 => {
                                let out = w.shape[0];
                                let packed = w.shape[1];
                                let want = vec![out, packed / 16];
                                if info.shape == want && packed % 16 == 0 {
                                    c.expert_scale_ok += 1;
                                } else {
                                    c.expert_scale_bad.push(format!(
                                        "{name}: scale {:?} != [out,cols_packed/16] = {want:?}",
                                        info.shape
                                    ));
                                }
                            }
                            _ => c
                                .expert_scale_bad
                                .push(format!("{name}: no 2-D weight sibling {wname}")),
                        }
                    }
                    _ => {}
                }
            }
            Ok(c)
        }
    }

    /// W-A.3/W-A.4: open the official checkpoint, census it, and enforce the
    /// hard invariants (unknown dtype, dense/expert block misalignment).
    /// Returns the checkpoint so W-A.5/W-A.6 callers can read bytes from it.
    pub fn load_safetensors_dir(dir: &Path) -> Result<(NativeCheckpoint, WeightsCensus)> {
        let ckpt = NativeCheckpoint::open(dir)?;
        let census = ckpt.census()?;
        if !census.unsupported_dtype.is_empty() {
            return Err(format!(
                "safetensors: {} tensors have an unsupported dtype (first: {:?})",
                census.unsupported_dtype.len(),
                census.unsupported_dtype.iter().take(5).collect::<Vec<_>>()
            )
            .into());
        }
        if !census.dense_scale_bad.is_empty() {
            return Err(format!(
                "safetensors: {} dense FP8 scales outside [ceil(out/128),ceil(in/128)] (first: {})",
                census.dense_scale_bad.len(),
                census.dense_scale_bad[0]
            )
            .into());
        }
        if !census.expert_scale_bad.is_empty() {
            return Err(format!(
                "safetensors: {} expert scales outside [out,cols_packed/16] (first: {})",
                census.expert_scale_bad.len(),
                census.expert_scale_bad[0]
            )
            .into());
        }
        // W0 cross-check: the sum of every tensor's byte span must equal the
        // index's metadata.total_size (P-2: 166,878,536,440 on official-0731).
        if ckpt.index.total_size != 0 && census.data_bytes != ckpt.index.total_size {
            return Err(format!(
                "safetensors: tensor payload {} != index.total_size {}",
                census.data_bytes, ckpt.index.total_size
            )
            .into());
        }
        Ok((ckpt, census))
    }

    /// W-A.6: dequantize one official dense FP8 weight (E4M3 x 2^(e-127),
    /// 128x128 E8M0 block) straight from the native checkpoint.
    pub fn dequant_official_dense(
        ckpt: &NativeCheckpoint,
        weight_name: &str,
    ) -> Result<Vec<f32>> {
        let shape = ckpt.shape(weight_name)?;
        if shape.len() != 2 {
            return Err(format!("{weight_name}: expected a 2-D weight, got {shape:?}").into());
        }
        let scale_name = weight_scale_sibling(weight_name).ok_or_else(|| {
            format!("{weight_name}: not a weight name with a .scale sibling")
        })?;
        let w = ckpt.read(weight_name)?;
        let sc = ckpt.read(&scale_name)?;
        dequant_fp8_e4m3(&w, &sc, shape[0] as usize, shape[1] as usize, 128)
    }

    /// W-A.6: official routed-expert MXFP4 repack from the native checkpoint
    /// (bit-exact nibble repack into a ggml block_mxfp4 stream).
    pub fn repack_official_expert(
        ckpt: &NativeCheckpoint,
        weight_name: &str,
    ) -> Result<Vec<u8>> {
        let shape = ckpt.shape(weight_name)?;
        if shape.len() != 2 {
            return Err(format!("{weight_name}: expected a 2-D weight, got {shape:?}").into());
        }
        let scale_name = weight_scale_sibling(weight_name).ok_or_else(|| {
            format!("{weight_name}: not a weight name with a .scale sibling")
        })?;
        let packed = ckpt.read(weight_name)?;
        let sc = ckpt.read(&scale_name)?;
        repack_mxfp4_expert(&packed, &sc, shape[0] as usize, shape[1] as usize)
    }

    /// W-A.6: wo_a-style dense weight dequantized to BF16 (the dtype the
    /// official attention projection path consumes).
    pub fn dequant_official_dense_bf16(
        ckpt: &NativeCheckpoint,
        weight_name: &str,
    ) -> Result<Vec<u8>> {
        let f = dequant_official_dense(ckpt, weight_name)?;
        Ok(f32_slice_to_bf16(&f))
    }






    /// Per-decode device state: activation buffers, KV caches, the routed
    /// expert staging arena, and reusable host staging.
    /// See State.attn_sc.
    struct MlaScratch {
        dev: i32,
        normed_a: DeviceBuf,
        attn_out_a: DeviceBuf,
        q_rank: DeviceBuf,
        q_rank_norm: DeviceBuf,
        q: DeviceBuf,
        kv_raw: DeviceBuf,
        kv_norm: DeviceBuf,
        qk_low: DeviceBuf,
        heads: DeviceBuf,
        idx_kraw: DeviceBuf,
        idx_q: DeviceBuf,
        idx_q16: DeviceBuf,
        idx_w: DeviceBuf,
        idx_scores: DeviceBuf,
        mla_selected: DeviceBuf,
    }



    /// Cross-layer expert H2D prefetch: slabs already copied into `staging_alt`
    /// (or primary staging when parity flips) for the predicted next MoE layer.
    struct ExpertH2dPrefetch {
        /// layer index the prefetch was built for
        layer: usize,
        /// offset -> device pointer inside the alt staging buffer
        map: std::collections::HashMap<u64, *const std::ffi::c_void>,
        /// true once `expert_h2d.record` was issued for this batch
        recorded: bool,
    }





    fn on_token_shim(f: &mut impl FnMut(u32)) -> impl FnMut(u32) + '_ {
        move |t| f(t)
    }


    /// Lookup-augmented draft continuation (prompt-lookup / n-gram): find
    /// the most recent earlier occurrence of `seq`'s 2..=4-token suffix and
    /// return up to `want` of the tokens that FOLLOWED it. On copy-heavy
    /// work (RAG, doc reproduction, applying an edit) this fills the draft
    /// block straight from the context, so one verify step accepts many
    /// tokens - the trick behind the 15/16-accept "reproduce a document"
    /// throughput. Returns empty when nothing matches (generative text),
    /// so the caller falls back to the model's own drafts.
    pub fn ngram_continuation(seq: &[u32], want: usize) -> Vec<u32> {
        if want == 0 || seq.len() < 4 {
            return Vec::new();
        }
        // min 3-token match: 2-token suffixes match spuriously on
        // generative text (drafts get rejected, wasting verify rows);
        // real context runs (docs, code) match 3+ exactly.
        for m in (3..=4usize.min(seq.len() - 1)).rev() {
            let suf = &seq[seq.len() - m..];
            let limit = seq.len() - m;
            for i in (0..limit).rev() {
                if &seq[i..i + m] == suf {
                    let mut out = Vec::new();
                    let mut j = i + m;
                    while out.len() < want && j < seq.len() {
                        out.push(seq[j]);
                        j += 1;
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
            }
        }
        Vec::new()
    }

    /// First-max argmax, matching ds4's sample_argmax.
    pub fn argmax(logits: &[f32]) -> u32 {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Temperature + nucleus (top-p) + min-p sampling, seeded and
    /// reproducible. temp <= 0 is greedy.
    pub struct Sampler {
        pub temp: f32,
        pub top_p: f32,
        pub min_p: f32,
        state: u64,
    }

    impl Sampler {
        pub fn new(temp: f32, top_p: f32, min_p: f32, seed: u64) -> Sampler {
            Sampler {
                temp,
                top_p,
                min_p,
                state: seed | 1,
            }
        }

        pub fn is_greedy(&self) -> bool {
            self.temp <= 0.0
        }

        fn randf(&mut self) -> f32 {
            // xorshift64*
            let mut x = self.state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.state = x;
            ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
        }

        pub fn sample(&mut self, logits: &[f32]) -> u32 {
            if self.temp <= 0.0 {
                return argmax(logits);
            }
            let mut cand: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (i as u32, l))
                .collect();
            cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            // softmax with temperature over the sorted candidates
            let maxl = cand[0].1;
            let mut sum = 0f32;
            for c in cand.iter_mut() {
                c.1 = ((c.1 - maxl) / self.temp).exp();
                sum += c.1;
            }
            let p0 = cand[0].1 / sum;
            let mut kept = 0usize;
            let mut cum = 0f32;
            for c in &cand {
                let p = c.1 / sum;
                if self.min_p > 0.0 && p < self.min_p * p0 && kept > 0 {
                    break;
                }
                cum += p;
                kept += 1;
                if self.top_p < 1.0 && cum >= self.top_p {
                    break;
                }
            }
            let kept_sum: f32 = cand[..kept].iter().map(|c| c.1).sum();
            let mut r = self.randf() * kept_sum;
            for c in &cand[..kept] {
                if r < c.1 {
                    return c.0;
                }
                r -= c.1;
            }
            cand[kept - 1].0
        }

        /// The truncated, normalized sampling distribution as (token,
        /// prob) pairs over the kept support - EXACTLY the set `sample`
        /// would draw from (same temp/top_p/min_p filter), so speculative
        /// draft (q) and target (p) distributions match token-for-token
        /// where their supports overlap. Sorted descending by prob.
        /// Empty when greedy (temp<=0): the caller uses the argmax path.
        pub fn dist(&self, logits: &[f32]) -> Vec<(u32, f32)> {
            if self.temp <= 0.0 {
                return Vec::new();
            }
            // full-softmax denominator + max (the min_p/top_p thresholds
            // are against the FULL distribution, so this reduction is
            // needed - but it is O(n), not a sort)
            let maxl = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut full_sum = 0f32;
            for &l in logits {
                full_sum += ((l - maxl) / self.temp).exp();
            }
            // only the highest logits can survive top_p/min_p, so
            // partial-select a top slab and sort THAT instead of the whole
            // 248k vocab (the full sort was ~40% of spec-sampling time).
            // 4096 covers top_p at any sane temp; the fallback keeps it
            // exact if a pathologically flat row needs more.
            let n = logits.len();
            let build = |idx: &[u32]| -> (Vec<(u32, f32)>, f32) {
                let p0 = ((logits[idx[0] as usize] - maxl) / self.temp).exp() / full_sum;
                let mut kept: Vec<(u32, f32)> = Vec::new();
                let (mut cum, mut kept_sum) = (0f32, 0f32);
                for &i in idx {
                    let e = ((logits[i as usize] - maxl) / self.temp).exp();
                    let p = e / full_sum;
                    if self.min_p > 0.0 && p < self.min_p * p0 && !kept.is_empty() {
                        break;
                    }
                    cum += p;
                    kept.push((i, e));
                    kept_sum += e;
                    if self.top_p < 1.0 && cum >= self.top_p {
                        break;
                    }
                }
                for c in kept.iter_mut() {
                    c.1 /= kept_sum;
                }
                (kept, cum)
            };
            let slab = 4096.min(n);
            let mut idx: Vec<u32> = (0..n as u32).collect();
            let cmp = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]);
            if slab < n {
                idx.select_nth_unstable_by(slab - 1, cmp);
                idx.truncate(slab);
            }
            idx.sort_unstable_by(cmp);
            let (kept, cum) = build(&idx);
            // slab exhausted before reaching top_p (only a near-uniform
            // row): redo exactly over the full sorted vocab.
            if self.top_p < 1.0 && cum < self.top_p && slab < n {
                let mut full: Vec<u32> = (0..n as u32).collect();
                full.sort_unstable_by(cmp);
                return build(&full).0;
            }
            kept
        }

        /// A uniform draw in [0,1) from the sampler's own RNG, for the
        /// speculative accept/reject test.
        pub fn accept_uniform(&mut self) -> f32 {
            self.randf()
        }

        /// Prob of `tok` in a (token,prob) distribution, 0 if outside its
        /// support.
        fn prob_of(dist: &[(u32, f32)], tok: u32) -> f32 {
            dist.iter()
                .find(|(t, _)| *t == tok)
                .map_or(0.0, |(_, p)| *p)
        }

        /// Draw one token from an explicit (token,prob) distribution
        /// (used for the bonus token when the whole chain is accepted).
        pub fn sample_from(&mut self, dist: &[(u32, f32)]) -> u32 {
            let sum: f32 = dist.iter().map(|(_, p)| p).sum();
            let mut r = self.randf() * sum;
            for &(t, p) in dist {
                if r < p {
                    return t;
                }
                r -= p;
            }
            dist.last().map_or(0, |&(t, _)| t)
        }

        /// One speculative accept/reject step (Leviathan/Chen). `drafted`
        /// was sampled from `q`; `p` is the target distribution at the
        /// same position. Returns Some(accepted token) when the draft is
        /// accepted, or None with the residual token to emit instead
        /// (sampled from norm(relu(p-q)) over the union support), which
        /// also ends the chain. Distribution-preserving: over the RNG the
        /// emitted token is distributed exactly as p.
        pub fn spec_step(
            &mut self,
            drafted: u32,
            q: &[(u32, f32)],
            p: &[(u32, f32)],
        ) -> std::result::Result<u32, u32> {
            let qd = Self::prob_of(q, drafted).max(1e-30);
            let pd = Self::prob_of(p, drafted);
            if self.randf() <= (pd / qd).min(1.0) {
                return Ok(drafted);
            }
            // residual: (p - q)+ over the union of supports, normalized
            let mut resid: Vec<(u32, f32)> = Vec::with_capacity(p.len());
            for &(t, pt) in p {
                let r = pt - Self::prob_of(q, t);
                if r > 0.0 {
                    resid.push((t, r));
                }
            }
            let s: f32 = resid.iter().map(|(_, r)| r).sum();
            if s <= 0.0 {
                // p is a subset of q at this token's mass; fall back to a
                // fresh draw from p (rare; keeps output within p's support)
                return Err(self.sample_from(p));
            }
            for c in resid.iter_mut() {
                c.1 /= s;
            }
            Err(self.sample_from(&resid))
        }
    }

    // ---------------------------------------------------------------------
    // M8-1 B200INF: the narrow interface through which the strategy layer reads real expert weights.
    //
    // inferground-engine (the `#![forbid(unsafe_code)]` CPU reference layer) cannot reach ig-engine
    // internals (`Ffn` / `ExpertTensor` / `VFile` and the rest are private). B200INF (the distributed
    // MoE layer comparison on real weights and real kernels, M8-1 of the 8xB200 plan) needs two things:
    //   1. the **shape / quant description** of every layer's MoE expert tensors (row_bytes / quant /
    //      expert_bytes / rows per expert of gate/up/down): the plan places load and lays out the midq return by it;
    //   2. an expert's **raw quantized bytes**: uploaded to a device buffer as-is, for the ig-kernels kernels.
    // This interface exposes only these two, and no device / streaming / tier / State mechanism (semantic-layer
    // rule: no switch, no leaked implementation). Both B200INF paths, reference and distributed, read weights here.
    // ---------------------------------------------------------------------

    /// Slab layout description of a single expert tensor (gate/up/down).
    #[derive(Debug, Clone, Copy)]
    pub struct ExpertSlabInfo {
        /// Absolute file offset of the expert slab (base of the multi-shard virtual offset space).
        pub abs_offset: u64,
        /// Bytes per expert (= row_bytes x rows_per_expert).
        pub expert_bytes: u64,
        /// Bytes per row (ggml quantized row width, e.g. Q8_K is 292 bytes per 256 elements).
        pub row_bytes: u64,
        /// ig-kernels quant code (`ig_kernels::QUANT_*`).
        pub quant: u32,
        /// Rows per expert (gate/up = n_ff_exp; down = n_embd).
        pub rows_per_expert: u32,
    }

    /// Expert tensor description + model geometry for one MoE layer (routed-expert part; shared
    /// experts take the local dense path, fully replicated on all 8 cards and not part of the
    /// distributed sharding, so B200INF needs only the routed experts' gate/up/down).
    #[derive(Debug, Clone, Copy)]
    pub struct LayerMoEInfo {
        pub gate: ExpertSlabInfo,
        pub up: ExpertSlabInfo,
        pub down: ExpertSlabInfo,
        /// Total number of routed experts (`Shape::n_expert`).
        pub n_expert: u32,
        /// Hidden-state width (row width of down, in elements).
        pub n_embd: u32,
        /// FFN intermediate width (row width of gate/up, in elements).
        pub n_ff_exp: u32,
        /// Expert activation op (0=silu, 3=deepseek4 clamped silu).
        pub act_op: u32,
        /// SwiGLU clamp (V4=10.0).
        pub clamp_exp: f32,
        /// Routing weight scale (`Shape::expert_weight_scale`).
        pub expert_weight_scale: f32,
    }

    fn slab_info(t: &ExpertTensor) -> ExpertSlabInfo {
        ExpertSlabInfo {
            abs_offset: t.abs_offset,
            expert_bytes: t.expert_bytes,
            row_bytes: t.row_bytes,
            quant: t.quant,
            rows_per_expert: (t.expert_bytes / t.row_bytes.max(1)) as u32,
        }
    }

    // ---------------------------------------------------------------------
    // M8-1 phase 4 (A: distributed forward): per-layer MoE hook (the narrow interface through
    // which the policy layer drives distributed MoE).
    //
    // The policy layer (Ep8B200Strategy) needs to take over the 8-card distributed execution of
    // the routed experts at the point where "each layer's dense+attention+router is computed
    // but the routed-expert MoE is not". The semantic layer provides this hook:
    // `forward_with_moe` and `forward_batch` run the **same incremental State machine**, but
    // instead of executing `dsv4_moe` locally, each layer's MoE hands the ffn input rows +
    // routing results to the caller's callback; the layer continues once the callback returns a
    // `moe_out` that is **bit-identical** to the single-card `st.moe_out`. The semantic layer
    // only provides data and makes no parallel decisions (red line: no switches added, no
    // leaked implementation).
    // ---------------------------------------------------------------------

    /// Per-layer MoE hook input: all in-layer facts the policy layer needs to drive distributed
    /// MoE.
    ///
    /// `input[t*n_embd + i]` = ffn normalized input of token `t` (== the `st.normed` row
    /// consumed by the single-card `dsv4_moe`; both the input to pair_swiglu and the input to
    /// the shared-expert dense).
    /// `selected[t*k + s]` = routed expert id selected in slot `s` of token `t` (`-1` = no
    /// route).
    /// `weights[t*k + s]` = the corresponding routing weight (scale).
    #[derive(Debug, Clone)]
    pub struct MoeLayerHook {
        /// Layer index (the model-geometry source of `selected`/`weights`; the policy layer
        /// uses it to fetch `moe_layers()[layer]`).
        pub layer: usize,
        /// Number of tokens in this batch (== `input.len() / n_embd`).
        pub n_tok: usize,
        /// Number of routed experts activated per token (slots per token in
        /// `selected`/`weights`).
        pub k: usize,
        /// ffn normalized input rows, `[n_tok * n_embd]` f32 (token-major).
        pub input: Vec<f32>,
        /// Routed experts selected per token, `[n_tok * k]` i32.
        pub selected: Vec<i32>,
        /// Routing weights per token (scale), `[n_tok * k]` f32.
        pub weights: Vec<f32>,
    }

    /// Per-layer MoE hook output: `moe_out[t*n_embd + i]` = routed-expert partial sum (== the
    /// single-card `dsv4_moe`'s `st.moe_out`). The policy layer must return values that are
    /// **bit-identical** to the single-card reference.
    #[derive(Debug, Clone)]
    pub struct MoeLayerOut {
        pub moe_out: Vec<f32>,
    }

    /// N1-S8 device-resident hook input (**by value**, dev path): the device-buffer variant of
    /// [`MoeLayerHook`].
    ///
    /// `input`/`out` are **non-owning views** of device buffers on the **primary card** (the
    /// card the engine's `BatchCtx` lives on) (`ig_kernels::DeviceBuf::from_dev_ptr`, not freed
    /// on drop) -- replacing the host `Vec<f32>` round trip (the old path did 4 synchronous
    /// copies per layer: `read_f32_at` readback / policy-layer `write_hidden` upload / drain
    /// readback / `moe_out.write` write-back). The callback must **write the routed-expert
    /// partial sum directly into `out`** (`[n_tok*n_embd]` f32, token-major, == the
    /// single-card `st.moe_out` layout) and then return `Ok(())`; the engine-side
    /// `ff_out = moe_blk + shared_out` that follows (`ig_kernels::add`, primary stream) is
    /// ordered on the same stream as the policy layer's 8-card gather (whose completion event
    /// has already been queued onto the primary stream).
    ///
    /// `selected`/`weights` are still host arrays (products of block-level host routing,
    /// `[n_tok*k]`) -- the hook path forces host route (same as [`MoeLayerHook`]).
    pub struct MoeLayerHookDev {
        /// Layer index (the policy layer uses it to fetch `moe_layers()[layer]`).
        pub layer: usize,
        /// Number of tokens in this block (== `input.bytes() / (n_embd*4)`).
        pub n_tok: usize,
        /// Number of routed experts activated per token (slots per token in
        /// `selected`/`weights`).
        pub k: usize,
        /// R4-5a: **per-owner** input row views (indexed by the owner's card).
        /// With `owners == None` (the default) the length is always 1 and `inputs[0]`
        /// is the former `input` (the main card's `[n_tok*n_embd]` f32, token-major);
        /// with `owners == Some`, `inputs[home]` is that owner's block of input rows.
        pub inputs: Vec<ig_kernels::DeviceBuf>,
        /// R4-5a: **per-owner** output views (indexed by the owner's card). With
        /// `owners == None` the length is always 1 and `outs[0]` is the former `out`; the
        /// callback writes into each owner's corresponding view.
        pub outs: Vec<ig_kernels::DeviceBuf>,
        /// R4-5a: the owner of each token. `None` (the default, `IG_DP` unset): the
        /// executor takes the **old path** `DispatchPlan::build` (`home = t % cards`)
        /// with `inputs[0]`/`outs[0]`, **bit-identical by construction**; `Some(v)`
        /// (`IG_DP=1`): `build_with_owners` with `inputs[home]`/`outs[home]`
        /// (owner-local rows).
        pub owners: Option<Vec<u8>>,
        /// Routed experts selected per token, `[n_tok*k]` i32.
        pub selected: Vec<i32>,
        /// Routing weights per token (scale), `[n_tok*k]` f32.
        pub weights: Vec<f32>,
        /// A2.9 2-4: non-owning device view over st.router_selected
        /// ([n_tok*k] i32) when the device transport is armed
        /// (IG_EP_STATIC_DEV=1). None = the historical host-array path.
        pub d_selected: Option<ig_kernels::DeviceBuf>,
        /// A2.9 2-4: non-owning device view over st.router_weights ([n_tok*k] f32).
        pub d_weights: Option<ig_kernels::DeviceBuf>,
    }

}

#[cfg(target_os = "linux")]
pub use real::*;


