//! The batch-invariant choices of the serving engine, pinned in the sources.
//!
//! Batch-invariant logits (on by default) rest on four choices that a
//! later edit could undo without any numeric test noticing on the CPU. Each is pinned here, with
//! the reason in its message:
//!
//!  1. the packed sparse MLA decode passes `launch_sm_count(self.sm, count, ...)` per launch (no KV split);
//!  2. the decoder opens with the switch off and the serving runtime sets it before any launch
//!     or graph capture (off is the derivation baseline);
//!  3. decode steps score the indexer from the paged cache: the GPU check of the two indexer
//!     kernels kept it (the second invariance job's rerun: KEEP_PAGED);
//!  4. the top-k selection is libdsa_exact, FlashInfer's deterministic top-k with ties broken
//!     toward the lower position.
//!
//! The rule itself (`launch_sm_count`) is unit-tested next to it in `r5_native_mla/packed.rs`.
//!
//! Head and router: their
//! derived paths are not invariant in the row count (cuBLAS changes kernels with the rows; the
//! router has a TinyN and a cuBLAS tier). With the switch on, both take DeepGEMM's deterministic BF16
//! GEMM for every row count; with it off, both keep the derived paths. Pinned below:
//!  5. head and router open on their derived paths and the serving runtime sets the switch on the
//!     layers before any launch;
//!  6. off is the derivation baseline: the head's 8-row cuBLAS loop and the router's TinyN /
//!     cuBLAS tiers are the code that runs when the BF16 GEMM is absent;
//!  7. the BF16 GEMM switches DeepGEMM to deterministic algorithms (read back) and every call checks
//!     DeepGEMM's SM count.
//!
//! MoE (its top-k sum rounded once whoever shares the step): with the switch on every step runs in
//! the extend collective mode, so a decode row's MoE runs the prefill row's kernels whoever shares
//! the step. Pinned below:
//!  8. the service takes each step's mode from `step_mode(phase, wide, options.batch_invariant)`,
//!     whose switch-on arm needs neither `mixed_steps` nor the debug measurement
//!     `HY4_DEBUG_VERIFY_EXTEND` (`verify_extend()`); off is the derivation's choice (the unit test
//!     `batch_invariant_makes_every_step_extend_and_off_is_the_derivation` next to it);
//!  9. both graphs need the decode mode, so no graph runs with the switch on.
//!
//! The indexer projection and the absorbed bmm (measured on one GPU, which
//! found the first not invariant in the rows and picked DeepGEMM's einsum for the second over a cuBLAS scan):
//! 10. with the switch on the indexer projection runs DeepGEMM's deterministic BF16 GEMM with a BF16
//!     D (n 160, the head group's libhy4_bf16.so), set with head and router; off, the derived
//!     cuBLAS call;
//! 11. with the switch on both absorbed bmm paths run DeepGEMM's einsum on the same memory, set
//!     right after the layers' switch and before any launch; off, `at::bmm_out`.
//!
//! The default (the served default is the service's, so it must arrive
//! on): `capacity_worker`'s `the_served_batch_invariant_default_reaches_the_runtime_options`
//! drives the launch defaults through the rank configuration and the worker's parser to
//! `Options`. hy4-serve launches the engine since the backend copy (2026-11-26): its
//! `[scheduler]` default is these launch defaults' value and the key sets them, then
//! `serve_launch::prepare_launch` writes the rank configurations (pinned below); hy4-serve's
//! `a_stage_manifest_launch_is_what_ds_hy4_serve_builds` drives a table without the key through
//! its launch plan to the same rank configurations the worker test above parses.

const PACKED: &str = include_str!("../src/r5_native_mla/packed.rs");
const RUNTIME: &str = include_str!("../src/capacity_forward.rs");
const SERVING_DSA: &str = include_str!("../src/serving_dsa.rs");
const DSA_EXACT: &str = include_str!("../../native/capacity/dsa_exact.cu");
const LAUNCH: &str = include_str!("../src/serve_launch.rs");
const SERVE: &str = include_str!("../../hy4-serve/src/lib.rs");
const HEAD: &str = include_str!("../src/r5_native_head.rs");
const ROUTER: &str = include_str!("../src/r5_native_router.rs");
const BF16: &str = include_str!("../src/r5_native_bf16.rs");
const LAYERS: &str = include_str!("../src/capacity_nn.rs");
const SERVICE: &str = include_str!("../src/capacity_service.rs");
const PROJECTION: &str = include_str!("../src/r5_native_mla/projection.rs");
const DENSE: &str = include_str!("../src/r5_native_dense.rs");

/// The body of the first function whose signature contains `signature`, up to the next
/// top-level item at the same indentation.
fn body<'a>(source: &'a str, signature: &str) -> &'a str {
    let start = source.find(signature).unwrap_or_else(|| panic!("{signature} not found"));
    let rest = &source[start..];
    let end = rest[1..]
        .find("\n    pub(crate) fn ")
        .into_iter()
        .chain(rest[1..].find("\n    fn "))
        .chain(rest[1..].find("\n    pub fn "))
        .chain(rest[1..].find("\n    unsafe fn "))
        .chain(rest[1..].find("\n    pub(crate) unsafe fn "))
        .chain(rest[1..].find("\n    pub unsafe fn "))
        .min()
        .map_or(rest.len(), |i| i + 1);
    &rest[..end]
}

#[test]
fn every_packed_decode_launch_takes_the_per_launch_rule() {
    let launches: Vec<_> = PACKED.match_indices("sm_count:").collect();
    assert_eq!(launches.len(), 1, "one packed decode launch site, the one pinned below");
    assert!(
        PACKED.contains("sm_count: launch_sm_count(self.sm, count, self.batch_invariant),"),
        "the packed decode must pass the rule with this launch's own row count (no KV split); a bare \
         self.sm would let FlashInfer split KV by the batch size"
    );
    assert!(
        PACKED.contains("for (first, count) in launch_parts(rows, limit) {"),
        "`count` must be the rows of the launch, from the per-launch split"
    );
}

#[test]
fn the_decoder_opens_off_and_the_serving_runtime_sets_it_before_any_launch() {
    assert!(
        body(PACKED, "unsafe fn open_profile(").contains("batch_invariant: false,"),
        "a decoder opened by anything but the serving runtime keeps the baseline arguments"
    );
    let open = body(RUNTIME, "pub unsafe fn open(");
    let opened = open.find("Decoder::open_fp8(").expect("the runtime opens the packed decoder");
    let set = open
        .find("decoder.set_batch_invariant(options.batch_invariant);")
        .expect("the runtime must hand the decoder the rank's switch");
    let built = open.find("Ok(Self {").expect("the runtime returns itself");
    assert!(opened < set && set < built, "the switch is set right after open, before the runtime exists");
    // The single launch the same way: off at open, the rank's switch right after.
    assert!(body(PACKED, "unsafe fn open_profile(").contains("static_sparse: false,"));
    let single = open
        .find("decoder.set_static_sparse(options.static_sparse_decode)?;")
        .expect("the runtime must hand the decoder the single-launch switch");
    assert!(set < single && single < built, "before any launch or graph capture");
}

#[test]
fn decode_scores_the_indexer_from_the_paged_cache_as_the_gpu_check_kept_it() {
    assert!(
        RUNTIME.contains("const PAGED_DECODE: bool = true;"),
        "decode keeps the paged scorer: the second invariance job's rerun \
         found libmqa_paged equal to libmqa_score bit for bit, and prefill rows scored together \
         equal to the same rows alone (I1 KEEP_PAGED); turning decode to the gather path needs a \
         new GPU measurement first"
    );
}

#[test]
fn the_top_k_is_the_deterministic_exact_selector_with_ties_to_the_lower_position() {
    assert!(
        SERVING_DSA.contains("module(&assets.exact, \"libdsa_exact.so\")?")
            && SERVING_DSA.contains("b\"hy4_capacity_dsa_select_exact\\0\""),
        "serving selects the top-k through libdsa_exact"
    );
    assert!(!SERVING_DSA.contains("libdsa_select"), "not through the SGLang selector");
    assert!(
        DSA_EXACT.contains("FilteredTopKUnifiedKernel<float,int32_t,1,true,FilteredTopKMode::Ragged,TopKTieBreak::Small>"),
        "the exact selector breaks ties toward the lower position (FlashInfer TopKTieBreak::Small)"
    );
}

#[test]
fn the_service_runs_every_attention_through_the_packed_decoder_never_the_ragged_prefill() {
    // The second invariance job does not measure the causal ragged prefill because the served
    // engine never launches it (the job's criterion I4). If a change routes service prefill
    // through it, this turns red and the ragged prefill's KV split must be measured first.
    const NN: &str = include_str!("../src/capacity_nn.rs");
    for (name, source) in [("capacity_forward.rs", RUNTIME), ("capacity_nn.rs", NN)] {
        for call in ["prepare_r5_native_prefill", "prefill_attention", "r4_prefill_trunk", "ragged"] {
            assert!(!source.contains(call), "the service runtime {name} reaches the ragged prefill ({call})");
        }
    }
    assert!(RUNTIME.contains("decoder.attend("), "the service attends through the packed decoder");
}

#[test]
fn the_service_default_is_on_at_both_ends_and_every_rank_configuration_writes_it() {
    assert!(
        SERVE.contains("sched.insert(BATCH_INVARIANT_KEY.into(), d.batch_invariant.into());")
            && SERVE.contains("BATCH_INVARIANT_KEY => d.batch_invariant = bool_of(k, v)?,"),
        "hy4-serve's [scheduler] default is the launch defaults' (on) and the key sets them"
    );
    let start = LAUNCH.find("pub const B200X8: Defaults = Defaults {").expect("the launch defaults");
    let defaults = &LAUNCH[start..start + LAUNCH[start..].find("\n};").expect("their end")];
    assert!(defaults.contains("\n    batch_invariant: true,\n"), "the engine's launch defaults are on");
    assert_eq!(
        LAUNCH.matches("service.insert(\"batch_invariant\".into(), json!(defaults.batch_invariant));").count(),
        1,
        "the only rank configuration writer writes the key explicitly, on or off"
    );
    assert!(
        SERVE.contains("serve_launch::prepare_launch(") && !SERVE.contains("NOT_BUILT"),
        "hy4-serve launches the engine: its rank configurations come from serve_launch::prepare_launch with those defaults"
    );
}

#[test]
fn head_and_router_open_on_their_derived_paths_and_the_runtime_sets_the_switch_before_any_launch() {
    assert!(HEAD.contains("bf16: None,") && ROUTER.contains("bf16: None,"),
            "head and router open without the BF16 GEMM: anything but the serving runtime keeps the derived paths");
    assert!(body(HEAD, "pub(super) fn set_batch_invariant(").contains(
                "self.bf16 = if on { Some(Bf16Gemm::open(&self.directory, &self.modules, MAX_ROWS)?) } else { None };"),
            "on loads the head group's libhy4_bf16.so for the head's whole row budget; off drops it");
    assert!(body(ROUTER, "pub(super) fn set_batch_invariant(").contains(
                "self.bf16 = if on { Some(Bf16Gemm::open(&self.directory, &self.modules, self.max_rows)?) } else { None };"),
            "on loads the router group's libhy4_bf16.so for the router's row budget; off drops it");
    let layers = body(LAYERS, "pub(super) fn set_batch_invariant(");
    assert!(layers.contains("self.head.set_batch_invariant(on)?;") && layers.contains("self.router.set_batch_invariant(on)"),
            "the layers hand the switch to both");
    let open = body(RUNTIME, "pub unsafe fn open(");
    let layers_open = open.find("capacity_nn::Layers::open(").expect("the runtime opens the layers");
    let set = open.find("nn.set_batch_invariant(options.batch_invariant)?;")
        .expect("the runtime must hand the layers the rank's switch");
    let built = open.find("Ok(Self {").expect("the runtime returns itself");
    assert!(layers_open < set && set < built, "the switch is set right after the layers open, before any launch");
}

#[test]
fn off_keeps_the_derivation_baseline_head_and_router() {
    let rows = body(HEAD, "pub(super) fn run_rows(");
    let bf16 = rows.find("if let Some(bf16) = &self.bf16 {").expect("the head's batch-invariant branch");
    let derived = rows.find("for first in (0..rows).step_by(ROWS_PER_CALL) {").expect("the derived 8-row loop");
    assert!(bf16 < derived && rows[bf16..derived].contains("return bf16.gemm("),
            "the BF16 branch returns before the derived loop, which stays the head's path when it is off");
    assert!(rows.contains("(self.matmul)(") && HEAD.contains("const ROWS_PER_CALL: usize = 8;"),
            "off: one cuBLAS r5_cublas_head_mm call per 8 rows, as derived");
    let route = body(ROUTER, "pub(super) fn route(");
    let bf16 = route.find("let launch = if let Some(bf16) = &self.bf16 {").expect("the router's batch-invariant branch");
    let tiny = route.find("} else if rows <= TINY_LIMIT {").expect("the derived TinyN tier");
    assert!(bf16 < tiny && route.contains("(self.tiny)(") && route.contains("(self.wide)("),
            "off: TinyN at <= 16 rows and cuBLAS above, as derived");
    assert!(ROUTER.contains("const TINY_LIMIT: usize = 16;"), "the derived tier boundary");
}

#[test]
fn the_bf16_gemm_is_deterministic_and_every_call_checks_the_sm_count() {
    let open = body(BF16, "pub(crate) fn open(");
    assert!(open.contains("b\"__tvm_ffi_use_deterministic_algorithms\\0\"")
            && open.contains("b\"__tvm_ffi_get_deterministic_algorithms\\0\"")
            && open.contains("match unsafe { deterministic(set, get) } {"),
            "DeepGEMM's deterministic algorithms are switched on and read back before the first GEMM");
    assert!(open.contains("module.symbol(b\"hy4_bf16_gemm_nt_on_stream\\0\")"),
            "every call goes through the shim that checks the SM count and sets the rank stream");
    assert!(open.contains("module.symbol(b\"hy4_bf16_gemm_nt_bf16_on_stream\\0\")")
            && open.contains("module.symbol(b\"hy4_bf16_absorb_einsum_on_stream\\0\")"),
            "the indexer's and the absorbed bmm's calls go through the same kind of shim");
    let outcome = BF16.find("fn outcome(status: i32, what: &str) -> Result<()> {").expect("the shared status mapping");
    assert!(BF16[outcome..].contains("-1005 => Err(error(\n            \"DeepGEMM's SM count is not the device's"),
            "a lowered DeepGEMM SM count is reported as such");
    for (entry, what) in [("pub(super) fn gemm(", "bf16_gemm_nt"), ("pub(crate) fn gemm_bf16(", "bf16_gemm_nt (BF16 out)"),
                          ("pub(crate) fn absorb_einsum(", "einsum bhr,hdr->bhd")] {
        let call = body(BF16, entry);
        assert!(call.contains("self.own_rank()?;") && call.contains(&format!("outcome(status, \"{what}\")")),
                "{entry} runs on its own rank and maps the status through outcome");
    }
}

#[test]
fn with_the_switch_on_every_step_extends_by_the_switch_itself_not_the_debug_measurement() {
    assert!(SERVICE.contains("let mode = step_mode(phase, wide, options.batch_invariant);"),
            "the service must take every step's collective mode from step_mode with the switch (the switch decides, not the debug measurement)");
    let mode = SERVICE.find("pub(crate) fn step_mode(").expect("step_mode");
    let mode = &SERVICE[mode..mode + SERVICE[mode..].find("\n}\n").expect("step_mode's end")];
    assert!(mode.contains("Phase::Decode if batch_invariant || wide => CollectiveMode::Extend,"),
            "with batch_invariant on a pure decode step extends (MoE's top-k sum rounded once, whoever shares the step)");
    assert!(mode.contains("Phase::Extend => CollectiveMode::Extend,") && mode.contains("Phase::Decode => CollectiveMode::Decode,"),
            "off, the derivation's choice stays");
    assert!(!mode.contains("verify_extend") && !mode.contains("mixed_steps") && !mode.contains("HY4_DEBUG"),
            "the switch's behaviour must not go through the debug measurement or mixed_steps");
    assert_eq!(SERVICE.matches("step_mode(").count(), 4, "one definition, one call, two in its unit test");
}

#[test]
fn no_graph_runs_with_the_switch_on_because_both_graphs_need_the_decode_mode() {
    assert!(RUNTIME.contains("&& plan.mode() == crate::serving_batch::CollectiveMode::Decode"),
            "the verify graph needs the decode mode");
    assert!(RUNTIME.contains("let extend = plan.mode() == crate::serving_batch::CollectiveMode::Extend;")
            && RUNTIME.contains("&& !extend"), "the draft graph needs the decode mode");
}

#[test]
fn with_the_switch_on_the_indexer_projection_takes_deepgemm_and_off_the_derived_cublas() {
    let switch = body(LAYERS, "pub(super) fn set_batch_invariant(");
    assert!(switch.contains("self.index.bf16 = if on { Some(self.head.open_bf16(self.index.max_rows)?) } else { None };"),
            "the indexer's switch is set with head and router, from the head group's library");
    let run = LAYERS.find("    ) -> Result<Option<(&DeviceBuf, &DeviceBuf)>> {").expect("IndexLinear::run");
    let run = &LAYERS[run..run + LAYERS[run..].find("\n    }\n").expect("run's end")];
    let bf16 = run.find("bf16.gemm_bf16(stream, raw(input), raw(&weight.merged), raw(output), rows, 160, HIDDEN)?;")
        .expect("on: DeepGEMM's BF16-out GEMM, A the input, B the merged weight");
    let cublas = run.find("(self.project)(").expect("off: the derived cuBLAS call");
    assert!(bf16 < cublas && run[bf16..cublas].contains("return Ok(Some((&weight.gamma, &weight.beta)));"),
            "on returns before the cuBLAS call; off reaches it unchanged");
    assert!(BF16.contains("module.symbol(b\"hy4_bf16_gemm_nt_bf16_on_stream\\0\")"), "the BF16-out entry");
}

#[test]
fn with_the_switch_on_the_absorbed_bmm_takes_deepgemms_einsum_and_off_at_bmm_out() {
    let open = RUNTIME.find("nn.set_batch_invariant(options.batch_invariant)?;").expect("the layers' switch");
    let bank = RUNTIME.find("bank.set_batch_invariant(if options.batch_invariant { Some(nn.open_bf16(options.chunk_rows)?) } else { None });")
        .expect("the bank's switch");
    assert!(open < bank && bank - open < 300, "the bank's switch follows the layers' at once, before any launch");
    let project = PROJECTION.find("pub(crate) unsafe fn project(").expect("Bank::project");
    let project = &PROJECTION[project..];
    let einsum = project.find("einsum.absorb_einsum(stream, value_path, raw(input), raw(weight), raw(output), rows)")
        .expect("on: the einsum on the same input, bank and output as the bmm");
    let bmm = project.find("(self.ops.bmm)(&args)").expect("off: at::bmm_out");
    assert!(einsum < bmm && project[einsum..bmm].contains("} else {"), "one or the other, never both");
    assert!(BF16.contains("Module::process_symbol(b\"__tvm_ffi_einsum\\0\")")
            && BF16.contains("module.symbol(b\"hy4_bf16_absorb_einsum_on_stream\\0\")"), "DeepGEMM's einsum entry and the wrapper");
}


/// The projections the revert table serves at the checkpoint's BF16 (`weights::BF16_REVERT`; as
/// shipped, layer 0's ten BF16 linears): served without a cast; the capacity path holds every one of
/// their roles as a BF16 bank of the checkpoint's bytes (no FP8 pack, no scale) and runs every launch
/// of such a bank through DeepGEMM's deterministic BF16-out GEMM on the BF16 activation as it is (no
/// FP8 activation quantizer), in both switch positions; a reverted indexer's wk rows are the
/// checkpoint's BF16; a reverted shared expert neither feeds the MoE frame nor runs beside the
/// combine. A later edit that brings an FP8 pack or a quantizer back on a reverted role fails here.
#[test]
fn the_revert_tables_projections_run_at_checkpoint_bf16_through_deepgemms_bf16_gemm() {
    use hy4_engine::weights::{classify, reverted, Bf16Family, EXPECTED_BF16_REVERT_WEIGHTS};
    let names = [
        ("self_attn.q_a_proj.weight", Bf16Family::QkvA),
        ("self_attn.kv_a_proj_with_mqa.weight", Bf16Family::QkvA),
        ("self_attn.q_b_proj.weight", Bf16Family::QueryB),
        ("self_attn.o_proj.weight", Bf16Family::OutGate),
        ("self_attn.linear_gate.weight", Bf16Family::OutGate),
        ("self_attn.indexer.wq_b.weight", Bf16Family::Indexer),
        ("self_attn.indexer.wk.weight", Bf16Family::Indexer),
        ("mlp.gate_proj.weight", Bf16Family::DenseMlp),
        ("mlp.up_proj.weight", Bf16Family::DenseMlp),
        ("mlp.down_proj.weight", Bf16Family::DenseMlp),
    ];
    // As shipped: the shared experts' 231 (layers 1 to 77).
    assert_eq!(EXPECTED_BF16_REVERT_WEIGHTS, 231);
    for layer in [1u16, 40, 77] {
        assert!(reverted(layer, Bf16Family::SharedExperts), "layer {layer}");
        for part in ["gate_proj", "up_proj", "down_proj"] {
            let role = classify(&format!("model.layers.{layer}.mlp.shared_experts.{part}.weight"));
            assert!(!role.is_fp8() && role.label() == "bf16.shared_expert", "layer {layer} {part}");
        }
        assert!(classify(&format!("model.layers.{layer}.mlp.experts.0.gate_proj.weight")).is_fp8(), "routed stays FP8");
    }
    // Each of layer 0's checkpoint BF16 linears is served in BF16 exactly where the table names it,
    // cast at load otherwise; the same name on layer 1 is FP8 (cast, or the checkpoint's FP8) unless
    // the table names it there.
    for (name, family) in names {
        let role = classify(&format!("model.layers.0.{name}"));
        if reverted(0, family) {
            assert!(!role.is_fp8() && !role.cast_at_load() && !role.carries_block_scale(), "{name} is served in BF16");
            assert!(["bf16.linear", "bf16.indexer"].contains(&role.label()), "{name}");
        } else {
            assert!(role.is_fp8() && role.cast_at_load(), "layer 0 {name} is cast at load");
        }
        assert_eq!(classify(&format!("model.layers.1.{name}")).is_fp8(), !reverted(1, family), "layer 1 {name}");
    }

    // Layers::open: the BF16 GEMM is configured before the packing loop whenever a BF16 bank exists
    // (not by the switch), and every role the table names takes the BF16 pack from the BF16
    // resident slots, never the FP8 pack.
    let open = body(LAYERS, "pub(super) fn open(\n        mut f: EagerForwardDevice,");
    let configure = open
        .find("dense.configure_bf16_gemm(super::r5_native_bf16::Bf16Gemm::open(")
        .expect("the dense owner's BF16 GEMM");
    assert!(open[..configure].trim_end().ends_with("if !bf16_banks.is_empty() {"), "opened for the BF16 banks only");
    let branch = open.find("if crate::r5_native_dense::role_is_bf16(layer, role) {").expect("the BF16 branch");
    let fp8_pack = open.find("dense.pack(&stream, layer, role, &inputs)?;").expect("the FP8 pack");
    assert!(configure < branch && branch < fp8_pack, "configured first; the BF16 roles branch off before the FP8 pack");
    let bf16 = &open[branch..branch + open[branch..].find("continue;").expect("the BF16 branch ends before the FP8 pack")];
    assert!(branch + bf16.len() < fp8_pack);
    assert!(bf16.contains("bf16_slot(&f, layer, name)?") && bf16.contains("dense.pack_bf16(&stream, layer, role, &inputs)?;"),
            "the checkpoint's BF16 slots into BF16 banks");
    assert!(!bf16.contains("SCALE_SUFFIX") && !bf16.contains("scales"), "no scale on the BF16 path");
    assert!(open.contains("bf16_banks.iter().all(|&(layer, role)| dense.is_bf16(layer, role))")
            && open.contains("dense.bf16_bytes() != crate::r5_native_dense::bf16_bank_total_bytes()"),
            "the start is refused unless every role the table names is a BF16 bank of exactly the expected bytes");
    let switch = LAYERS.find("pub(super) fn set_batch_invariant(").expect("the switch");
    let switch = &LAYERS[switch..switch + LAYERS[switch..].find("pub(super) fn open_bf16(").expect("the switch's end")];
    assert!(!switch.contains("configure_bf16_gemm") && !switch.contains("dense"), "the switch does not touch the BF16 banks' GEMM");

    // IndexLinear::open: a reverted indexer's wk rows are copied as the checkpoint's BF16.
    let index_open = body(LAYERS, "    fn open(\n        bundle: &Bundle,");
    let wk = index_open
        .find("let wk = if crate::weights::reverted(layer, crate::weights::Bf16Family::Indexer) {")
        .expect("wk's BF16 branch");
    assert!(index_open[wk..].contains("bf16_slot(f, layer, \"self_attn.indexer.wk.weight\")?")
            && index_open.contains("IndexKey::Bf16(rows) => unsafe { d2d_async(stream, raw(&first), raw(rows), rows.bytes()) }"),
            "byte copies of the BF16 wk rows");

    // A reverted shared expert: its own projection never writes the MoE frame (the serial path's MoE
    // quantizes its own rows); beside the combine the frame is quantized for the MoE alone and the
    // shared MLP runs on the BF16 rows, unless the debug switch keeps it serial.
    let mlp_bf16 = body(LAYERS, "    fn mlp_bf16(");
    assert!(mlp_bf16.contains("let shared_bf16 = self.dense.is_bf16(layer, Role::GateUp);")
            && mlp_bf16.contains("!shared_bf16 || (self.shared_bf16_overlap && self.dense.is_bf16(layer, Role::Down));")
            && mlp_bf16.contains("self.dense.overlaps_combine() && beside_combine")
            && mlp_bf16.contains("let quantized = self.moe.accepts_quantized() && !shared_bf16;"),
            "a BF16 shared bank runs beside the combine only with both banks BF16 and the switch on; serial, the MoE \
             quantizes its own rows");
    let beside = mlp_bf16.find("self.dense.overlaps_combine() && beside_combine").expect("the overlap branch");
    let overlap = &mlp_bf16[beside..beside + mlp_bf16[beside..].find("return Ok(());").expect("the branch's end")];
    let frame = overlap.find("self.dense.quantize_into_frame(stream, n as u32, mlp, self.moe.input_frame())?;").expect("frame");
    let submit = overlap.find("self.moe.submit_overlapped(stream, layer, mlp, &ids, &weights)?;").expect("submit");
    let bf16 = overlap.find("self.dense.project_bf16_mlp_to_bf16_beside_combine(").expect("the BF16 shared MLP");
    let finish = overlap.find("self.moe.finish_overlapped(").expect("finish");
    assert!(frame < submit && submit < bf16 && bf16 < finish,
            "the frame is written before the MoE reads it; the BF16 shared MLP runs between submit and finish");
    let beside_fn = body(DENSE, "    pub(super) fn project_bf16_mlp_to_bf16_beside_combine(");
    assert!(beside_fn.contains("self.project_mlp_on(stream, &self.scratch, layer, rows, input, output, true, true, None)")
            && beside_fn.contains("self.beside_combine(overlap, spare_sms, ||"),
            "the BF16 shared MLP beside the combine is the serial path's projection (no frame) under the SM limit");
    let limit = body(DENSE, "    fn beside_combine(");
    assert!(limit.contains("limit(-spare_sms)?;") && limit.contains("let restored = limit(0);")
            && limit.contains("result.and(restored)"),
            "the SM limit is set before and every SM restored after, whether the projection succeeded or not");
    assert!(LAYERS.contains("let wrapper_admits = dense.bf16_admits_shared_overlap(B200_SMS);")
            && LAYERS.contains("if !serial_requested && wrapper_admits && moe.combine_overlap_requested() { bf16_shared_layers } else { 0 };")
            && LAYERS.contains("let shared_bf16_overlap = bf16_shared_beside > 0;"),
            "the switch, or a wrapper that refuses the lowered SM count, keeps a BF16 shared expert serial");
    assert!(BF16.contains(".symbol(b\"hy4_bf16_out_sms_rule\\0\")")
            && body(BF16, "pub(crate) fn admits_shared_overlap(").contains("BF16_OUT_SHAPES[8..]"),
            "the wrapper's own rule decides, for both of a shared expert's shapes");

    // The dense owner: no FP8 pack of a reverted role, and every launch of a BF16 bank is the BF16 GEMM.
    let pack = DENSE.find("pub(super) fn pack(\n").expect("the FP8 pack");
    let pack = &DENSE[pack..pack + DENSE[pack..].find("pub(super) fn pack_bf16(").expect("the FP8 pack's end")];
    assert!(pack.contains("if role_is_bf16(layer, role) {"), "the FP8 pack refuses a reverted role");
    let pack_bf16 = body(DENSE, "pub(super) fn pack_bf16(");
    assert!(pack_bf16.contains("if !role_is_bf16(layer, role)")
            && pack_bf16.contains("Weight { weight, scales: None, left, right, k }")
            && !pack_bf16.contains("(self.pack)("), "a BF16 bank is the checkpoint's bytes, never requantized");
    let top_fn = |signature: &str| {
        let start = DENSE.find(signature).unwrap_or_else(|| panic!("{signature} not found"));
        &DENSE[start..start + DENSE[start..].find("\n}\n").expect("the function's end")]
    };
    assert!(top_fn("pub(crate) fn role_is_bf16(layer: u16, role: Role) -> bool {")
                .contains("role_is_bf16_in(crate::weights::active_revert_set(), layer, role)")
            && top_fn("pub(crate) const fn role_is_bf16_in(set: RevertSet, layer: u16, role: Role) -> bool {")
                .contains("role_is_bf16_in_table(set.table(), layer, role)")
            && top_fn("pub(crate) const fn role_is_bf16_in_table(")
                .contains("(Some(_), Some(family)) => crate::weights::reverted_in(table, layer, family),"),
            "a role is a BF16 bank exactly where the process's revert table reverts its family");
    let launch = body(DENSE, "    fn launch_bank(");
    let fp8 = launch.find("if bank.scales.is_some() {").expect("the FP8 pack's branch");
    let gemm = launch.find("gemm.gemm_bf16(stream, raw(bf16), raw(&bank.weight), raw(output), m, n, bank.k)").expect("the BF16 GEMM");
    assert!(fp8 < gemm && launch[fp8..gemm].contains("return self.launch_bf16_quantizing("),
            "only an FP8 pack quantizes its activation; a BF16 bank runs the BF16 GEMM on it as it is");
    assert!(body(DENSE, "    fn launch_bf16_to(").contains("self.launch_bank("), "every BF16-in projection dispatches on the bank");
    let split = body(DENSE, "    fn project_dense_split_on(");
    assert!(split.contains("self.launch_bank(") && !split.contains("launch_bf16_quantizing"), "the dense gate and up dispatch too");
    let mlp = body(DENSE, "    fn project_mlp_on(");
    assert!(mlp.contains("if gate_up_quant.is_some() && up.scales.is_none() {")
            && mlp.contains("self.launch_bank(stream, quant, up, m, &bf16, &scratch.output)?;"),
            "the fused gate/up dispatches, and a BF16 one refuses the MoE frame");
    // The quantizing launch has two callers: the dispatch, and the shared q_a / gate quantization
    // (off by default), which takes it only when both banks are FP8 packs of the same K.
    assert_eq!(DENSE.matches("self.launch_bf16_quantizing(").count(), 2);
    let pair = body(DENSE, "    pub(super) fn project_capacity_pair_bf16_to(");
    let guard = pair.find("share && a.scales.is_some() && b.scales.is_some() && a.k == b.k").expect("the pair's FP8 guard");
    let unshared = pair.find("self.launch_bf16_to(stream, &self.scratch, a, rows, input, first.1)?;").expect("the pair's dispatch");
    let quantizing = pair.find("self.launch_bf16_quantizing(").expect("the pair's shared quantization");
    assert!(guard < unshared && unshared < quantizing,
            "a BF16 bank, another K or the switch off takes the dispatch before any shared quantization");
    assert!(BF16.contains("pub(crate) const BF16_OUT_SHAPES: [(usize, usize); 10]")
            && BF16.contains("if !bf16_out_shape_known(n, k) {"), "the BF16-out GEMM refuses a shape its cache has no kernel for");
}
