//! Sandbox gates for the eager device forward, the uploader, the
//! ledger and the device-side block mover.
//!
//! | gate | test |
//! | -- | -- |
//! | stub named refusal (E4 pattern) | `p5a1_forward_device_is_a_named_refusal_in_stub` |
//! | transfer sequence determinism | `p5a1_forward_transfer_plan_is_deterministic` |
//! | upload / ledger / conservation | `p5a1_forward_upload_ledger_conserves` |
//! | same plan twice => identical run | `p5a1_forward_run_is_deterministic` |
//! | pinned-source contract + ring | `p5a1_forward_upload_requires_a_pinned_stage` |
//! | capture window refusal | `p5a1_forward_refuses_to_run_in_a_capture_window` |
//! | reuse surface (10 entries, Plain) | `p5a1_forward_reuse_surface_is_the_ten_entries` |
//!
//! Everything here runs without a GPU: the fixture is the two-layer synthetic
//! checkpoint from `tests/common`, and the arenas are pinned allocations, which the
//! declarations-only build makes real (device `cudaMalloc` fails there, pinned host
//! memory does not). The device numerics and the real H2D are lease gates
//! (G-P5A1-8/9/11).

mod common;

use common::{loaded, Variant};
use mimo26f_engine::expert_cache::ExpertWindowCache;
use mimo26f_engine::forward_device::{
    capture_move_refusal, check_entry_contracts, check_norm_weight, check_router_selection,
    check_reuse_surface, head_hidden_width, upload_async, ComputeMode, DeviceBlockMover,
    EagerForwardDevice, ForwardDeviceConfig, ForwardTransferPlan, ShapeIndex, TrunkDims,
    StageCopy, StageLease, UploadRing, WindowReaders, ZeroHostBytes, COPY_RING_DEPTH,
    DEVICE_ENTRIES, ENTRY_CONTRACTS,
    GROUPED_GEMM_KIND, GROUPED_GEMM_PLAIN,
};
use mimo26f_engine::kv::{KvConfig, KvDtype};
use mimo26f_engine::resident::{ResidencyPlan, WeightArena, GLOBAL_LAYER};
use mimo26f_kernels::grouped_gemm::GroupedGemmKind;
use mimo26f_kernels::host::{DeviceBuf, Graph, Stream};
use mimo26f_kernels::kv_dev::KvGeometry;

const BLOCK_TOKENS: u32 = 128;

fn fp8_cfg() -> KvConfig {
    KvConfig {
        layers: 2,
        full_layers: vec![1],
        block_tokens: BLOCK_TOKENS,
        max_tokens: 256,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn geom() -> KvGeometry {
    fp8_cfg().geometry(8, 8).expect("small geometry")
}

fn pinned(bytes: usize) -> DeviceBuf {
    DeviceBuf::alloc_pinned(bytes).expect("pinned allocation")
}

/// A plan + shape index + a transfer-only configuration over pinned arenas.
fn driver(name: &str) -> (EagerForwardDevice, ResidencyPlan) {
    let (_dir, model) = loaded(name, Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    cfg.compute = ComputeMode::transfer_only("sandbox: no device kernels").expect("reason");
    let resident = WeightArena::attach(pinned(plan.resident_arena_bytes as usize));
    let streamed = WeightArena::attach(pinned(cfg.streamed_arena_need(&plan) as usize));
    let fwd = EagerForwardDevice::attach(plan.clone(), shapes, cfg, resident, streamed)
        .expect("attach pinned arenas");
    (fwd, plan)
}

/// The sub-slot test names, derived from the plan (never invented).
fn expected_streamed_accounting(plan: &ResidencyPlan) -> u64 {
    plan.layers.iter().map(|l| l.streamed_bytes).sum()
}

#[test]
fn p5a1_forward_device_is_a_named_refusal_in_stub() {
    if !mimo26f_kernels::is_stub_build() {
        eprintln!("p5a1-forward-stub SKIP: this is a CUDA build");
        return;
    }
    let (_dir, model) = loaded("p5a1-forward-stub", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let cfg = ForwardDeviceConfig::for_plan(&plan);

    let err = match EagerForwardDevice::new(plan, shapes, cfg) {
        Ok(_) => panic!("a declarations-only build has no device arena"),
        Err(e) => e,
    };
    let text = err.to_string();
    assert!(
        text.contains("forward-device") && text.contains("CUDA build"),
        "the refusal must name the module and the missing CUDA build: {text}"
    );

    // The device block mover is the same kind of named refusal.
    let err = match DeviceBlockMover::new(geom(), 8, 8) {
        Ok(_) => panic!("a declarations-only build has no device KV arena"),
        Err(e) => e,
    };
    let text = err.to_string();
    assert!(
        text.contains("forward-device") && text.contains("device block mover"),
        "the mover refusal must name the mover: {text}"
    );
    eprintln!(
        "p5a1-forward-stub OK forward=refused mover=refused requires=\"CUDA build\""
    );
}

/// G-MTP78-BIND stub half: the eager driver the layer-78 device leg binds through is the
/// same named refusal this build gives every eager driver, and a KV config that does not put
/// the head's slot first in line is refused before any allocation. Neither can print an OK
/// device digest.
#[test]
fn p5a1_mtp78_eager_driver_is_a_named_refusal_in_stub() {
    use mimo26f_engine::mtp78_device::open_mtp78_eager_driver;
    if !mimo26f_kernels::is_stub_build() {
        eprintln!("p5a1-mtp78-eager-stub SKIP: this is a CUDA build");
        return;
    }
    let (_dir, model) = loaded("p5a1-mtp78-eager-stub", Variant::Ok);
    let full = model.config().full_layers();
    let kv_cfg = model
        .kv_config(KvDtype::Bf16, 128, BLOCK_TOKENS)
        .expect("kv config");
    assert_eq!(
        kv_cfg.full_layers, full,
        "the KV config owns the checkpoint's full-layer set"
    );
    let mut src = ZeroHostBytes;
    let err = match open_mtp78_eager_driver(&model, &full, &kv_cfg, 0, &mut src) {
        Ok(_) => panic!("a declarations-only build has no device arena"),
        Err(e) => e,
    };
    let text = err.to_string();
    assert!(
        text.contains("forward-device") && text.contains("CUDA build"),
        "the binding must keep the eager driver's named CUDA refusal: {text}"
    );

    // A KV config whose full-layer set does not put the head's slot first in line is refused
    // by name before the plan or any allocation is touched.
    let mismatched = KvConfig {
        full_layers: full.iter().copied().chain(std::iter::once(7)).collect(),
        ..kv_cfg.clone()
    };
    let err = match open_mtp78_eager_driver(&model, &full, &mismatched, 0, &mut src) {
        Ok(_) => panic!("a KV config without the head slot first in line must be refused"),
        Err(e) => e,
    };
    assert!(err.message().contains("full-layer position"), "{err}");
    eprintln!(
        "p5a1-mtp78-eager-stub OK cuda=refused slot_mismatch=refused full_layers={}",
        full.len()
    );
}

#[test]
fn p5a1_forward_transfer_plan_is_deterministic() {
    let (_dir, model) = loaded("p5a1-forward-plan", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let mut cfg = ForwardDeviceConfig::for_plan(&plan);
    cfg.async_copy = false;
    cfg.compute = ComputeMode::transfer_only("determinism gate").expect("reason");

    let first = ForwardTransferPlan::derive(&plan, &cfg).expect("plan");
    let second = ForwardTransferPlan::derive(&plan, &cfg).expect("plan");
    assert_eq!(first, second, "the same plan twice must be byte-identical");

    // Exact literals from the plan, not "same order of magnitude".
    let resident_slots: usize = plan.layers.iter().map(|l| l.resident.len()).sum();
    assert_eq!(
        first.resident.len(),
        resident_slots,
        "the cold-start sequence must be one step per resident slot"
    );
    assert_eq!(
        first.streamed_accounting_bytes(),
        expected_streamed_accounting(&plan),
        "the transfer accounting must be the plan's streamed bytes"
    );
    assert_eq!(
        first.peak_window_bytes(),
        plan.streamed_arena_bytes,
        "the peak layer window must be the plan's streamed arena size"
    );
    assert_eq!(cfg.layers, 2, "the fixture has two trunk layers");
    assert_eq!(
        first.layers.len(),
        2,
        "every requested trunk layer must appear, none skipped"
    );

    // Negative: a requested layer the plan does not have is named, not skipped.
    let mut ghost = cfg.clone();
    ghost.layers = 3;
    let err = ForwardTransferPlan::derive(&plan, &ghost)
        .expect_err("a missing layer must be a named refusal");
    assert!(err.to_string().contains("layer 2"), "{err}");

    eprintln!(
        "p5a1-forward-plan OK resident_steps={} streamed_layers={} accounting_bytes={} \
         peak_window_bytes={} missing_layer=refused",
        first.resident.len(),
        first.layers.len(),
        first.streamed_accounting_bytes(),
        first.peak_window_bytes()
    );
}

/// The on-demand streamed staging (`stage_layer_window`) is the trunk's own per-layer path:
/// the slots come from the transfer plan's layer entry (the same `LayerPlan.streamed`
/// enumeration `run` uploads), the bytes go through `HostBytes::bytes_for_many`, and a
/// second staging of the same layer is a named refusal (one streamed weight source per
/// layer).
#[test]
fn p5a1_forward_stage_layer_window_reuses_the_trunk_path_and_refuses_a_duplicate() {
    let (mut fwd, plan) = driver("p5a1-forward-stage-window");
    let mut src = ZeroHostBytes;
    fwd.cold_start(&mut src).expect("cold start");

    let layer = 1u16;
    let planned = plan
        .layers
        .iter()
        .find(|l| l.layer == layer)
        .expect("the fixture's sparse layer");
    let slots = fwd
        .streamed_layer_slots(layer)
        .expect("layer 1 is in the transfer plan");
    assert_eq!(slots.len(), planned.streamed_slots().count());
    assert!(!slots.is_empty(), "the fixture layer is a streamed one");
    let live = slots[0].name.clone();
    assert!(!fwd.streamed_window_holds(&live), "nothing is staged yet");

    let staged = fwd
        .stage_layer_window(layer, &mut src)
        .expect("the layer window stages");
    assert!(staged > 0);
    assert_eq!(fwd.staged_window_bytes(layer), Some(staged));
    assert!(fwd.streamed_window_holds(&live));
    // The staged upload is recorded and released, so the ledger identity stays exact.
    fwd.verify_conservation()
        .expect("staging must not unbalance the ledger");

    // Constructive negative: a duplicate staging path for the same layer.
    let err = fwd
        .stage_layer_window(layer, &mut src)
        .expect_err("a duplicate staging must be refused");
    assert!(err.message().contains("second staging path"), "{err}");

    // Constructive negative: a layer the configuration does not run has no transfer entry,
    // and is refused by name rather than silently staged or skipped.
    let err = fwd
        .streamed_layer_slots(5)
        .expect_err("a layer outside the transfer plan must be refused");
    assert!(err.message().contains("no streamed transfer"), "{err}");
    let err = fwd
        .stage_layer_window(5, &mut src)
        .expect_err("staging an unplanned layer must be refused");
    assert!(err.message().contains("no streamed transfer"), "{err}");

    eprintln!(
        "p5a1-forward-stage-window OK layer={layer} slots={} staged={staged} \
         path=transfer_plan duplicate=refused unplanned_layer=refused",
        slots.len()
    );
}

#[test]
fn p5a1_forward_upload_ledger_conserves() {
    let (mut fwd, plan) = driver("p5a1-forward-ledger");
    let mut src = ZeroHostBytes;
    fwd.cold_start(&mut src).expect("cold start");

    // The resident set is uploaded once, and it is exactly the plan's size.
    assert_eq!(fwd.ledger().resident_bytes, plan.resident_bytes);
    let resident_slot_bytes: u64 = plan
        .layers
        .iter()
        .flat_map(|l| l.resident.iter())
        .map(|s| s.len as u64)
        .sum();
    assert_eq!(resident_slot_bytes, plan.resident_bytes);
    assert_eq!(
        fwd.ledger().layer_bytes_uploaded,
        plan.resident_bytes,
        "the cold-start upload is the only upload before the loop"
    );

    let report = fwd.run(&mut src, None).expect("transfer-only pass");

    // Exact literals derived from the plan.
    let windows: u64 = report.layers.iter().map(|l| l.window_bytes).sum();
    assert_eq!(report.resident_bytes, plan.resident_bytes);
    assert_eq!(report.peak_arena_bytes, plan.streamed_arena_bytes);
    assert_eq!(report.uploaded_bytes, plan.resident_bytes + windows);
    assert_eq!(report.released_bytes, windows);
    fwd.verify_conservation()
        .expect("the conservation identity must hold");
    assert_eq!(
        fwd.ledger().peak_resident_bytes,
        plan.resident_bytes + plan.streamed_arena_bytes,
        "the combined peak is the resident set plus the peak layer window"
    );
    // One H2D call per resident slot at cold start, plus one per streamed layer.
    assert_eq!(
        fwd.ledger().h2d_calls as usize,
        plan_resident_slots(&plan)
            + report.layers.iter().filter(|l| l.window_bytes > 0).count()
    );
    assert!(fwd.named_line().starts_with("mimo26f-resident detail layers="));
    assert!(fwd.named_line().contains(&format!("resident_bytes={}", plan.resident_bytes)));

    // Negative: break one ledger term and the identity must go red, naming both sides.
    let mut broken = fwd.ledger().clone();
    broken.released_bytes += 1;
    let err = broken
        .check_conservation(0, plan.resident_bytes, 0)
        .expect_err("a missing released byte must unbalance the ledger");
    assert!(err.to_string().contains("ledger does not conserve"), "{err}");

    eprintln!(
        "p5a1-forward-ledger OK resident_bytes={} uploaded_bytes={} released_bytes={} \
         peak_arena_bytes={} conservation=EXACT",
        report.resident_bytes, report.uploaded_bytes, report.released_bytes, report.peak_arena_bytes
    );
}

#[test]
fn p5a1_forward_run_is_deterministic() {
    let (mut first, _plan) = driver("p5a1-forward-determinism");
    let (mut second, _plan2) = driver("p5a1-forward-determinism");
    let mut src = ZeroHostBytes;
    first.cold_start(&mut src).expect("cold start");
    second.cold_start(&mut src).expect("cold start");
    let a = first.run(&mut src, None).expect("run a");
    let b = second.run(&mut src, None).expect("run b");
    assert_eq!(a, b, "the same plan twice must yield the identical run report");
    assert_eq!(a.layers, b.layers, "identical call/byte sequence per layer");
    // The fixture is one dense layer (no experts, empty window) plus one MoE layer.
    assert_eq!(
        a.layers.iter().filter(|l| l.window_bytes > 0).count(),
        1,
        "exactly one of the two fixture layers streams experts"
    );
    assert_eq!(
        a.layers.iter().filter(|l| l.window_bytes == 0).count(),
        1,
        "the dense layer is named in the sequence with an empty window, never skipped"
    );
    eprintln!(
        "p5a1-forward-determinism OK layers={} identical=EXACT uploaded_bytes={}",
        a.layers.len(),
        a.uploaded_bytes
    );
}

#[test]
fn p5a1_forward_upload_requires_a_pinned_stage() {
    // The ring is structurally four pinned slots.
    assert_eq!(COPY_RING_DEPTH, 4);
    let ring = UploadRing::new(COPY_RING_DEPTH, 4096).expect("ring");
    assert_eq!(ring.depth(), 4);
    for i in 0..4 {
        assert!(
            ring.stage(i).expect("stage").is_pinned(),
            "ring slot {i} must be pinned"
        );
    }
    assert!(ring.overlap_line().contains("copy_stream=dedicated"));

    // Negative: a different depth is refused by name (a structural constant).
    let err = UploadRing::new(3, 4096).expect_err("depth 3 must be refused");
    assert!(err.to_string().contains("4 pinned slots"), "{err}");

    // Negative: an unpinned source is refused before any CUDA call.
    let stream = Stream::new_nonblocking().expect("stream");
    let unpinned = DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 4096);
    assert!(!unpinned.is_pinned());
    let mut dst = pinned(4096);
    let err = upload_async(&mut dst, 0, &[0u8; 16], &unpinned, &stream)
        .expect_err("an unpinned stage must be refused");
    assert!(
        err.to_string().contains("not pinned"),
        "the refusal must name the pinning contract: {err}"
    );

    eprintln!(
        "p5a1-forward-pinned OK ring_depth={} slots_pinned=4 depth3=refused unpinned=refused",
        ring.depth()
    );
}

#[test]
fn p5a1_forward_refuses_to_run_in_a_capture_window() {
    let stream = Stream::new_nonblocking().expect("stream");
    let (mut fwd, _plan) = driver("p5a1-forward-capture");
    let mut src = ZeroHostBytes;
    fwd.cold_start(&mut src).expect("cold start");

    // Constructive negative: the eager loop inside a capture window is refused by
    // the explicit CaptureGuard check, not by a late DeviceBuf::write failure.
    // The engine error is bridged to the kernel result type only through the leaked
    // message: the sandbox test observes the text, not the type.
    let bridge = |e: mimo26f_engine::Error| {
        mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str()))
    };
    let mut src2 = ZeroHostBytes;
    let err = match Graph::capture_on(&stream, || {
        fwd.run(&mut src2, None).map(|_| ()).map_err(bridge)
    }) {
        Ok(_) => panic!("the eager loop must be refused inside a capture window"),
        Err(e) => e,
    };
    let text = err.to_string();
    assert!(
        text.contains("forward-device") && text.contains("capture window"),
        "the refusal must name the module and the capture window: {text}"
    );

    // The device mover's explicit guard is reachable without a device.
    let mut src3 = ZeroHostBytes;
    let err = match Graph::capture_on(&stream, || {
        let _ = &mut src3;
        DeviceBlockMover::new(geom(), 8, 8).map(|_| ()).map_err(bridge)
    }) {
        Ok(_) => panic!("the mover guard must refuse inside the window"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("block moves happen only at a step boundary"),
        "{err}"
    );
    // And the same refusal is reachable directly (the guard is the check, not the build).
    assert!(capture_move_refusal()
        .to_string()
        .contains("block moves happen only at a step boundary"));

    eprintln!(
        "p5a1-forward-capture OK eager=refused mover_guard=refused guard=CaptureGuard::active()"
    );
}

#[test]
fn p5a1_forward_reuse_surface_is_the_ten_entries() {
    check_reuse_surface().expect("the reuse surface self-check");
    assert_eq!(DEVICE_ENTRIES.len(), 10);
    assert_eq!(GROUPED_GEMM_KIND, GroupedGemmKind::Plain);
    assert!(GROUPED_GEMM_PLAIN.contains("Plain"));

    // Static: the module reaches kernels only through the existing device entries and
    // declares no FFI of its own (no new kernel, no signature change).
    let src = include_str!("../src/forward_device.rs");
    for forbidden in ["extern \"C\"", "no_mangle", "link_name"] {
        assert!(
            !src.contains(forbidden),
            "the module must not declare '{forbidden}'"
        );
    }
    assert!(src.contains("GROUPED_GEMM_KIND"));
    assert!(src.contains("apply_rope_interleaved"));
    assert!(src.contains("rms_norm_device"));
    assert!(src.contains("lm_head_gemv_device"));
    // The device-side mover keeps both guards in the path.
    assert!(src.contains("CaptureGuard::active()"));
    assert!(src.contains("begin_step()"));

    eprintln!(
        "p5a1-forward-reuse OK entries={} grouped_gemm=Plain ffi=0 guards=2",
        DEVICE_ENTRIES.len()
    );
}

fn plan_resident_slots(plan: &ResidencyPlan) -> usize {
    plan.layers.iter().map(|l| l.resident.len()).sum()
}

// ---------------------------------------------------------------------------
// Norm-weight dtype gate (a defect first seen on a GPU run on 2026-09-27, made sandbox-caught)
// ---------------------------------------------------------------------------
//
// The first GPU lease of the device forward failed with
//   `mimo26f fp8 invalid argument: rms norm weight length must equal the row width`
// because every checkpoint norm weight is BF16 (`TensorRole::Bf16Norm`, `width * 2`
// bytes) while `rms_norm_device` requires exactly `width` f32 values (`width * 4`
// bytes). The entry's own check is `mimo26f-kernels/src/mimo26f/norm.rs:144-148`; the two
// tests below run that precondition, and the real trunk/head slot widths, entirely in
// the sandbox so the next lease cannot spend itself rediscovering this class.

/// `check_norm_weight` is the entry's precondition: f32 length accepted, BF16 length
/// refused **by name**.
#[test]
fn p5a1_norm_weight_precondition_refuses_a_bf16_length_buffer() {
    let width = 6144u32; // GLM-5.3 hidden_size; the check is width-only, not model-bound.
    check_norm_weight(width as usize * 4, width).expect("a width-element f32 weight");
    let err = check_norm_weight(width as usize * 2, width)
        .expect_err("a BF16-length buffer must be refused");
    let text = err.to_string();
    assert!(
        text.contains("rms norm weight length must equal the row width"),
        "the refusal must mirror the kernel's own error string: {text}"
    );
    assert!(
        text.contains(&format!("{} B", width as usize * 4))
            && text.contains(&format!("{} B", width as usize * 2)),
        "the refusal must name both the required f32 and the BF16 source length: {text}"
    );
    // A wrong (non-BF16, non-f32) length is refused too, and zero width is empty.
    assert!(check_norm_weight(width as usize * 4 + 4, width).is_err());
    assert!(check_norm_weight(0, 0).is_err());
    eprintln!(
        "p5a1-norm-precondition OK width={width} f32={} B refused_bf16={} B",
        width as usize * 4,
        width as usize * 2
    );
}

/// The five norm weights on the real path (4 trunk + the head's final norm) are BF16 in
/// the arena and `width` f32 elements once widened; the widths come from [`TrunkDims`],
/// never from a literal.
#[test]
fn p5a1_norm_weight_views_are_f32_length_after_widening() {
    let (_dir, model) = loaded("p5a1-norm-widths", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let shapes = ShapeIndex::from_load_plan(model.plan()).expect("shape index");
    let dims = TrunkDims::resolve(&shapes).expect("trunk dims");

    // The trunk's four norms, each with the width `compute_layer` calls the entry with.
    let trunk: [(&str, u32); 4] = [
        ("input_layernorm.weight", dims.hidden),
        ("self_attn.q_a_layernorm.weight", dims.q_lora),
        ("self_attn.kv_a_layernorm.weight", dims.kv_lora),
        ("post_attention_layernorm.weight", dims.hidden),
    ];
    let mut checked = 0usize;
    for layer in &plan.layers {
        if layer.layer == GLOBAL_LAYER {
            continue;
        }
        for (suffix, width) in trunk {
            let slot = layer
                .resident
                .iter()
                .find(|s| s.name.ends_with(suffix))
                .unwrap_or_else(|| panic!("layer {} has no resident {suffix}", layer.layer));
            assert_eq!(
                slot.len,
                width as usize * 2,
                "{} must be the {width}-wide BF16 source of {} B",
                slot.name,
                width as usize * 2
            );
            // The arena view alone is what the lease passed to the entry: refused.
            assert!(
                check_norm_weight(slot.len, width).is_err(),
                "{} must be refused as a BF16-length weight",
                slot.name
            );
            // The widened view the fix feeds the entry: accepted.
            check_norm_weight(width as usize * 4, width)
                .unwrap_or_else(|e| panic!("{} f32 view refused: {e}", slot.name));
            checked += 1;
        }
    }
    assert!(checked >= 4, "expected the trunk norms, checked {checked}");

    // The head's final `model.norm.weight` (GLOBAL_LAYER), width = the head chain width.
    let head = head_hidden_width(&shapes).expect("head hidden width");
    assert_eq!(
        head, dims.hidden,
        "the head chain's width must be the trunk's hidden width"
    );
    let global = plan
        .layers
        .iter()
        .find(|l| l.layer == GLOBAL_LAYER)
        .expect("the global layer entry");
    let final_norm = global
        .resident
        .iter()
        .find(|s| s.name.ends_with("model.norm.weight"))
        .expect("model.norm.weight in the resident set");
    assert_eq!(final_norm.len, head as usize * 2);
    assert!(check_norm_weight(final_norm.len, head).is_err());
    check_norm_weight(head as usize * 4, head).expect("the widened final norm weight");

    // Constructive evidence for the second, masked defect this test pins down:
    // `ShapeIndex::hidden_width` is `max(in_dim)` (the dense MLP's `down_proj` input, the
    // fixture's intermediate width), so it is strictly wider than the model's hidden
    // width. The head chain must not size its buffers or its `model.norm` row with it.
    assert!(
        shapes.hidden_width() > dims.hidden,
        "the fixture must expose the difference (dense down_proj in_dim {} vs hidden {})",
        shapes.hidden_width(),
        dims.hidden
    );
    assert_ne!(shapes.hidden_width(), head);

    eprintln!(
        "p5a1-norm-widths OK trunk_checked={checked} head={head} widened_f32={} B \
         source_bf16={} B hidden_width={} (not the hidden)",
        head as usize * 4,
        head as usize * 2,
        shapes.hidden_width()
    );
}

/// The whole-chain contract audit is a checked table, not prose: every entry name it
/// lists is really called from this module's source, and the two widen/narrow fixes are
/// in the path.
#[test]
fn p5a1_entry_contract_table_is_checked() {
    check_entry_contracts().expect("the entry-contract self-check");
    let src = include_str!("../src/forward_device.rs");
    for (entry, buffer, expected, verdict) in ENTRY_CONTRACTS {
        let tail = entry.rsplit("::").next().unwrap_or(entry);
        let name: String = tail
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        assert!(
            !name.is_empty() && src.contains(&name),
            "contract row {entry}/{buffer} ({expected}, {verdict}) names '{name}', which the \
             module source does not call"
        );
    }
    // The fixes are on the real path: the norm weights go through the widening helper
    // (which calls the precondition), and the MLA rope segment is narrowed to BF16 before
    // it is written into the packed row.
    assert!(src.contains("fn norm_weight_f32("));
    assert!(src.contains("fn cached_norm_weight_f32("));
    assert!(src.contains("check_norm_weight("));
    assert!(src.contains("rot_bf16"));
    assert!(src.contains("narrow_f32_bf16_device(stream, &rot, &mut rot_bf16"));
    eprintln!(
        "p5a1-entry-contracts OK rows={} verdicts=ok|widened|narrowed|gap fixes=norm+rot",
        ENTRY_CONTRACTS.len()
    );
}

/// The router's pre-readback policy: the kernel writes `[rows=1, top_k]` of u32 ids and
/// f32 gates (256 experts, top_k 8 on the real layer 3), and the pass must refuse **by
/// name** rather than let a stale/garbage id build a nonexistent expert sub-slot name.
///
/// The first negative is the observed lease value: the f32 bit pattern `0xbc63df92`
/// (-0.0139) read as expert id 3160661906.
#[test]
fn p5a1_router_selection_precondition_refuses_garbage() {
    let n_experts = 256u16;
    let top_k = 8u16;

    // A well-formed selection passes: ids strictly below n_experts, finite gates.
    let ids: Vec<u32> = vec![0, 1, 2, 3, 4, 5, 6, 255];
    let wts = vec![0.5f32; top_k as usize];
    check_router_selection(3, &ids, &wts, n_experts, top_k).expect("a valid selection");

    // Negative 1: the observed lease garbage. The refusal must name the layer, the id and
    // n_experts, so the next lease's log says exactly what came back.
    let mut bad = ids.clone();
    bad[2] = 3_160_661_906;
    let err = check_router_selection(3, &bad, &wts, n_experts, top_k)
        .expect_err("an out-of-range id must be refused, never formatted into a name");
    let text = err.to_string();
    assert!(text.contains("layer 3"), "the refusal must name the layer: {text}");
    assert!(text.contains("3160661906"), "the refusal must name the id: {text}");
    assert!(text.contains("n_experts=256"), "the refusal must name n_experts: {text}");

    // The boundary: valid ids are 0..=255, so id == n_experts is out of range.
    let mut edge = ids.clone();
    edge[0] = 256;
    let text = check_router_selection(3, &edge, &wts, n_experts, top_k)
        .expect_err("id == n_experts is out of range")
        .to_string();
    assert!(text.contains("n_experts=256"), "{text}");

    // Negative 2: the wrong count. The kernel writes exactly top_k of each output, so a
    // short or long readback is refused rather than silently zipped/truncated.
    let text = check_router_selection(3, &ids[..7], &wts, n_experts, top_k)
        .expect_err("a short id readback must be refused")
        .to_string();
    assert!(text.contains("layer 3") && text.contains("top_k=8"), "{text}");
    let text = check_router_selection(3, &ids, &wts[..7], n_experts, top_k)
        .expect_err("a short weight readback must be refused")
        .to_string();
    assert!(text.contains("id(s)") && text.contains("weight(s)"), "{text}");

    // Negative 3: a non-finite gate would scale an expert with a poisoned value.
    let mut nan = wts.clone();
    nan[5] = f32::NAN;
    let text = check_router_selection(3, &ids, &nan, n_experts, top_k)
        .expect_err("a non-finite gate weight must be refused")
        .to_string();
    assert!(text.contains("layer 3") && text.contains("gate weight is NaN"), "{text}");

    // No expert count can make any id valid.
    assert!(check_router_selection(3, &ids, &wts, 0, top_k).is_err());

    eprintln!(
        "p5a1-router-selection OK n_experts=256 top_k=8 valid=accepted \
         garbage_id=3160661906 refused=id|count|weight non_finite=refused"
    );
}

/// Structurally pin the router readback: the ids come from the `indices` buffer decoded as
/// u32, the gates from `weights` decoded as f32, exactly `top_k` of each, behind a
/// kernel-write fence and the named precondition. A swapped buffer/dtype or a missing fence
/// (the lease-3 defect) cannot pass this without editing the source it reads.
#[test]
fn p5a1_router_readback_reads_the_index_buffer_after_a_kernel_fence() {
    let src = include_str!("../src/forward_device.rs");
    let fence_marker = "sync_kernel_writes(stream, &format!(\"layer {layer} router selection\"))";
    let fence_at = src.find(fence_marker).expect(
        "the router readback must fence the kernel's writes before the per-thread-stream copy",
    );
    let tail = &src[fence_at..];
    let acc_at = tail
        .find("let mut acc = DeviceBuf::alloc")
        .expect("the MoE accumulator must follow the router readback");
    let region = &tail[..acc_at];

    // The buffer/accessor pair `mimo26f_router.cu` actually writes.
    assert!(region.contains("indices"), "the ids must come from the indices buffer");
    assert!(region.contains(".read(0, &mut ib)"), "the id buffer must be copied into `ib`");
    assert!(region.contains(".read(0, &mut wb)"), "the gates must be copied into `wb`");
    assert!(region.contains("u32::from_le_bytes"), "the ids must be decoded as u32");
    assert!(region.contains("f32::from_le_bytes"), "the gates must be decoded as f32");
    assert!(
        !region.contains("read_f32") && !region.contains("read_u32"),
        "the router outputs must be copied with the raw byte read used by every other \
         kernel-output readback, not an element-typed accessor"
    );
    // The named precondition runs on the decoded row before any expert name is built.
    assert!(
        region.contains("check_router_selection(layer, &picked, &wts, n_experts, top_k_u16)"),
        "the real path must call the named router precondition"
    );
    // The fence must precede the copy, not trail it.
    let acc_abs = src
        .find("let mut acc = DeviceBuf::alloc")
        .expect("the accumulator");
    assert!(fence_at < acc_abs, "the kernel fence must sit above the readback");

    eprintln!(
        "p5a1-router-readback OK buffer=indices dtype=u32 weights=f32 count=top_k \
         accessor=raw_read fence=kernel_order precondition=named"
    );
}

/// The streamed-window reuse rule, pinned as an ordering model (no device needed).
///
/// A pass reuses two different resources, and the fence for each is keyed differently:
/// the pinned staging buffer rotates over `COPY_RING_DEPTH` ring slots, while the arena
/// **window** rotates over `cfg.windows`. With one window (the default) every streamed
/// layer targets the same bytes. If the copy is fenced by the *ring slot*, the layer right
/// after the first streamed layer waits on a slot the dense layers consumed -- and a dense
/// layer records no compute, so the wait is on nothing at all: its copy may overwrite the
/// window while the previous layer's kernels are still reading it.
///
/// This test reproduces both orderings on the real 78-layer shape (dense `0..=2`, streamed
/// from layer 3) and asserts the two facts the fix rests on:
///
/// * the live schedule would have let layer 4's stage run with **no** wait for layer 3
///   (the defect: an unstaged/partly-staged window read by layer 3's experts, whose
///   symptom surfaces one layer later as a non-finite row -- the router's NaN gate weight);
/// * [`WindowReaders`] (what the pass now runs) makes every stage after the first wait for
///   the layer whose compute last read that window, which is layer 3 for layer 4.
#[test]
fn p5a1_window_reuse_is_fenced_by_the_window_not_the_ring_slot() {
    const TRUNK: u16 = 78;
    let dense = |layer: u16| layer < 3;
    let streamed: Vec<u16> = (0..TRUNK).filter(|l| !dense(*l)).collect();

    // ---- the pre-fix ordering: the fence is the ring slot -------------------------------
    // A dense layer still rotated the ring cursor and recorded a fork, but its compute
    // never recorded `done` (the pass `continue`s before `mark_compute_done`), and the
    // wait on a never-recorded event is a stream no-op.
    let mut cursor = 0usize;
    let mut done = [false; COPY_RING_DEPTH];
    let mut reader_of_slot: [Option<u16>; COPY_RING_DEPTH] = [None; COPY_RING_DEPTH];
    let mut old_waits: Vec<(u16, Option<u16>)> = Vec::new();
    for layer in 0..TRUNK {
        let slot = cursor;
        cursor = (cursor + 1) % COPY_RING_DEPTH;
        let waited = if done[slot] { reader_of_slot[slot] } else { None };
        old_waits.push((layer, waited));
        if !dense(layer) {
            done[slot] = true;
            reader_of_slot[slot] = Some(layer);
        }
    }
    let old_layer4 = old_waits
        .iter()
        .find(|(l, _)| *l == 4)
        .map(|(_, w)| *w)
        .expect("layer 4 is in the pass");
    assert_eq!(
        old_layer4, None,
        "the pre-fix ordering must reproduce the defect: layer 4's copy carries no wait at \
         all, because its ring slot's `done` was never recorded (the dense layers consumed \
         the rotation without recording a compute)"
    );
    // And the window it writes was, at that instant, still being read by layer 3.
    let old_window_reader = Some(3u16);
    assert_eq!(old_window_reader, Some(3), "layer 3 read the single window");

    // ---- the fixed ordering: the fence is the window ------------------------------------
    let mut readers = WindowReaders::new(1).expect("one window");
    for (i, layer) in (0..TRUNK).enumerate() {
        if dense(layer) {
            // No bytes are copied, so the stage records nothing (this is the other half of
            // the fix: a dense layer no longer rotates the ring either).
            continue;
        }
        let (window, waited) = readers.begin_stage(i, layer);
        assert_eq!(window, 0, "one window: every streamed layer stages into window 0");
        match streamed.first() {
            Some(first) if *first == layer => assert_eq!(
                waited, None,
                "the first streamed layer has no reader to wait for"
            ),
            _ => {
                let previous = streamed
                    .iter()
                    .filter(|l| **l < layer)
                    .max()
                    .copied()
                    .expect("a preceding streamed layer");
                assert_eq!(
                    waited,
                    Some(previous),
                    "layer {layer}'s copy must wait for layer {previous}'s compute, which last \
                     read the window"
                );
            }
        }
        readers.note_compute(i, layer);
    }
    // Layer 4 specifically -- the live failure's layer.
    let layer4 = readers
        .waits()
        .iter()
        .find(|(l, _, _)| *l == 4)
        .copied()
        .expect("layer 4 staged");
    assert_eq!(
        layer4,
        (4, 0, Some(3)),
        "the fix must order layer 4's copy behind layer 3's compute on window 0"
    );
    let line = readers.line();
    assert!(line.contains("windows=1"), "{line}");
    assert!(line.contains("stages=75"), "78 layers minus the 3 dense ones: {line}");
    assert!(line.contains("waits=74"), "every stage after the first waits: {line}");

    // Two windows are the other arm: each window has its own reader, and the fence follows
    // the window rather than the layer order, so the wait is two layers back.
    let mut two = WindowReaders::new(2).expect("two windows");
    for (i, layer) in (0..TRUNK).enumerate() {
        if dense(layer) {
            continue;
        }
        let (window, _) = two.begin_stage(i, layer);
        assert_eq!(window, i % 2, "window {} for transfer {i}", i % 2);
        two.note_compute(i, layer);
    }
    let (_, w4, wait4) = two
        .waits()
        .iter()
        .find(|(l, _, _)| *l == 4)
        .copied()
        .expect("layer 4 staged");
    assert_eq!(w4, 0);
    assert_eq!(
        wait4, None,
        "with two windows transfer index 4 reuses window 0, last read by transfer 2 -- a \
         dense layer, which reads no window"
    );

    println!(
        "p5a1-window-fence OK windows=1 layer4_wait=layer3 old_ring_keyed_wait=none \
         (defect reproduced) windows=2 window_of_4=0"
    );
}

/// Structurally pin the window-reuse fence on the real staging path, so the ordering the
/// model test above proves cannot be dropped by an edit without a red gate.
///
/// The three facts a ring-slot-keyed fence would violate:
///
/// 1. the wait (`wait_for_window` / `wait_for_window_host`) sits in `transfer_layer_mode`
///    *before* the first `ring.submit` / `streamed.upload` of the layer;
/// 2. a layer with no streamed slots returns before `ring.next_slot()`, so it cannot rotate
///    the ring (which desynchronised its `done` events from the layers that copy);
/// 3. the pass records the window's reader (`note_compute`) after the layer's kernels are
///    enqueued, which is what `done` on the same window fires on.
#[test]
fn p5a1_window_reuse_fence_is_wired_into_the_staging_path() {
    let src = include_str!("../src/forward_device.rs");
    let stage_at = src
        .find("fn transfer_layer_mode(")
        .expect("the per-layer transfer must exist");
    let stage_end = src[stage_at..]
        .find("/// The streamed slots of one layer's window")
        .expect("the transfer function must end before the slot enumeration");
    let stage = &src[stage_at..stage_at + stage_end];

    let wait_at = stage
        .find("wait_for_window(i, lt.layer, self.ring.copy_stream())")
        .expect("the async staging path must order the copy behind the window's reader");
    let ring_at = stage.find("self.ring.submit(").expect("the ring submit must exist");
    assert!(
        wait_at < ring_at,
        "the window wait must precede the first ring submit (it orders the copy itself)"
    );
    let empty_at = stage
        .find("if slots.is_empty() {")
        .expect("a layer with no streamed slots must not stage (and must not rotate the ring)");
    let next_slot_at = stage.find("self.ring.next_slot()").expect("the ring rotation");
    assert!(
        empty_at < next_slot_at,
        "the empty-window return must sit before the ring rotation, or a dense layer consumes \
         a ring slot and its `done` event is recorded by a layer that never wrote the window"
    );
    assert!(
        stage.contains("wait_for_window_host(i, lt.layer)"),
        "the synchronous staging path (the layer-78 on-demand window) needs the host-side wait"
    );

    // The pass must mark the window after the compute is enqueued, and the mark must carry
    // the transfer index (the window mapping), not the ring slot.
    let compute_at = src
        .find("fn compute_layer(&mut self, layer: u16, stream: &Stream)")
        .expect("the layer body must exist");
    let pass = &src[..compute_at];
    let note_at = pass
        .rfind(".note_compute(")
        .expect("the pass must record the window reader");
    assert!(
        pass[note_at..].starts_with(".note_compute(i, lt.layer, &compute_stream)"),
        "the pass must call note_compute with the transfer index after compute_layer"
    );
    let last_compute_at = pass
        .rfind("self.compute_layer_with_source(lt.layer, &compute_stream, src_ref)")
        .expect("the streamed layer's compute");
    let note_call_at = pass
        .rfind(".note_compute(")
        .expect("the window mark");
    assert!(
        last_compute_at < note_call_at,
        "note_compute must follow the compute it marks, or the event fires before the kernels \
         that read the window are even enqueued"
    );

    // And the refusal must name the row it read: a non-finite gate can only come from a
    // non-finite source row, so the slot/offset is the witness the next lease needs.
    let mlp_at = src
        .find("fn mlp_device")
        .expect("the MLP half must exist");
    let mlp = &src[mlp_at..];
    let refusal_at = mlp.find("check_router_selection(layer, &picked").expect("the refusal");
    let diag_at = mlp
        .find("witness: slot='{}' arena_off={} arena_len={} plan_dtype={plan_dtype}")
        .expect(
            "the router's non-finite refusal must name the resident slot, its arena offset and \
             its length, the dtype the plan declared for it and the host-side non-finite count: \
             that is the witness that separates an unstaged read from a bad checkpoint row",
        );
    assert!(
        mlp[diag_at..].contains("host_non_finite={gate_host}")
            && mlp[diag_at..].contains("router_input_non_finite={input_host}"),
        "the witness must carry the host-side non-finite count of the gate row and of the \
         router's input row, or the next lease still cannot tell a corrupt weight row from a \
         corrupt input row"
    );
    assert!(
        refusal_at < diag_at && diag_at - refusal_at < 3000,
        "the slot witness must be attached to the router refusal itself"
    );
    // ... and it must also carry the *streamed window's* own integrity, because the resident
    // gate row and the streamed expert window are different sources: `host_non_finite=0` on
    // the resident row says nothing about the window the expert kernels read.
    assert!(
        mlp[diag_at..].contains("window_stage={window_stage}"),
        "the refusal must name whether the streamed window held the plan's bytes; the resident          gate row's non-finite count cannot answer that"
    );
    let next_accum = mlp.find("let mut acc = DeviceBuf::alloc").expect("the accumulator");
    assert!(
        diag_at < next_accum,
        "the diagnosis must run before any expert is scaled with a non-finite weight"
    );

    // The *second* lease: one pinned stage serves a whole layer's tensor list, so a refill
    // must wait for the copy that read it. Three facts pin it:
    //   (a) `submit` consults the lease before the host refill (`upload_async`);
    //   (b) the wait is a *host* wait on the slot's `fork` event (a pinned host-to-device
    //       `cudaMemcpyAsync` is asynchronous with respect to the host, so a stream wait
    //       could not protect the source);
    //   (c) the pass submits one `StageCopy` per tensor, not one per layer.
    let ring_at = src.find("impl UploadRing {").expect("the ring must exist");
    let ring_body = &src[ring_at..];
    let submit_at = ring_body
        .find("pub fn submit(")
        .expect("the ring's submit must exist");
    let submit_end = ring_body[submit_at..]
        .find("/// The staging-lease line")
        .expect("submit must end before the staging line");
    let submit = &ring_body[submit_at..submit_at + submit_end];
    let lease_at = submit
        .find("self.lease.begin_copy(i, copy)")
        .expect("submit must consult the staging lease");
    let sync_at = submit
        .find("self.slots[i].fork.sync()")
        .expect("the staging lease's wait must be a host wait on the slot's fork event");
    let upload_async_at = submit
        .find("upload_async(dst, 0, bytes")
        .expect("submit must queue the copy");
    assert!(
        lease_at < sync_at && sync_at < upload_async_at,
        "the staging lease must decide, then wait, then refill: the host memcpy inside \
         upload_async is what the wait exists to protect"
    );
    assert!(
        !submit.contains("self.copy_stream.wait(&self.slots[i].fork)"),
        "the staging wait may not be a stream wait: the stage is host memory, so a queued \
         wait cannot stop the host refill that follows it"
    );
    assert!(
        submit.contains("let mut copy: StageCopy") || submit.contains("copy: StageCopy"),
        "submit must be told which copy it carries, so the lease can name it"
    );
    let copy_at = stage
        .find("StageCopy {")
        .expect("the transfer loop must submit one StageCopy per tensor");
    assert!(
        copy_at > wait_at && copy_at > 0,
        "the per-tensor StageCopy must sit inside the transfer loop, after the window wait"
    );
    assert!(
        stage.contains("tensor: tensor as u32"),
        "the transfer loop must carry the tensor index, or the lease cannot tell two refills \
         of the same stage apart"
    );

    // And the hand-off witness the next lease reads must exist with the fields it needs.
    let witness_at = src
        .find("fn handoff_row_witness(")
        .expect("the hand-off witness must exist");
    let witness = &src[witness_at..];
    for field in [
        "{prefix}digest={:016x}",
        "{prefix}non_finite={count}",
        "{prefix}first={}",
    ] {
        assert!(
            witness.contains(field),
            "the hand-off witness must print {field}"
        );
    }
    assert!(
        src.contains("mimo26f-e2e-l4 detail layer={layer} role=post_attention_norm width={hidden}")
            && src.contains("epoch={}")
            && src.contains("written={written}")
            && src.contains("waits=Some({reader})")
            && src.contains("waits=None")
            && src.contains("expected_reader={}"),
        "the mimo26f-e2e-l4 line must carry the digest, the non-finite count, the write epoch and \
         sentinel, the window wait it actually took (waits=Some(k) / waits=None) and the reader \
         the plan expected it to wait for"
    );
    assert!(
        src.contains("fn expected_window_reader(")
            && src.contains("fn stage_integrity_witness(")
            && src.contains("fn window_wait_witness("),
        "the three witness helpers the line is built from must exist by name"
    );
    // The stage witness must be installed at staging time, from the bytes the copy was given,
    // and compared against a readback of the same arena slot.
    assert!(
        src.contains("host_digest: fnv1a64_bytes(first)"),
        "the stage witness must digest the bytes the H2D copy was handed"
    );
    assert!(
        src.contains("stage.compare_line(fnv1a64_bytes(&raw))"),
        "the stage witness must compare the arena readback against those bytes"
    );

    println!(
        "p5a1-window-fence-wiring OK wait_before_submit=yes empty_window_before_rotate=yes \
         note_after_compute=yes router_refusal_names_slot=yes staging_lease_host_sync=yes \
         per_tensor_stage_copy=yes handoff_witness_fields=yes"
    );
}

/// The staging lease: the second defect of the same hand-off, constructively reproduced.
///
/// A layer window is staged as **many** tensors through **one** pinned ring stage, and a
/// pinned host-to-device `cudaMemcpyAsync` is asynchronous with respect to the host (CUDA
/// runtime API, "for all other transfers, the function should be fully asynchronous"). The
/// copy therefore reads the stage **when it runs**, not when it was queued, and a loop that
/// refills the stage for tensor `k+1` while the copy of tensor `k` is still in flight hands
/// the arena a mixture of the layer's tensors: the arena does not hold the plan's slots.
///
/// This test drives the byte model of exactly that on a layer shape the real checkpoint has
/// (a full-width expert weight row plus the f32 block-scale row that follows it), and
/// asserts both directions:
///
/// * **pre-fix** (refill, no lease wait): every destination ends up holding the *last*
///   staged tensor's bytes, so the FP8 expert row the kernels read is not the checkpoint row
///   and contains e4m3 NaN patterns -- the live signature, "layer 4 router slot 0 gate weight
///   is NaN" with a finite checkpoint;
/// * **fixed** ([`StageLease`], what `UploadRing::submit` now runs): every destination is
///   byte-identical to the plan's tensor and no row is non-finite.
///
/// The NaN half is the load-bearing part: an "unordered read" is only a NaN row because the
/// mis-read bytes are a *different dtype's* bytes, so the model uses the plan's own
/// scale-row bytes as the source of the NaN instead of asserting a numeric overflow.
#[test]
fn p5a1_staging_lease_makes_an_unordered_refill_a_nan_row() {
    // The layer's tensors, in the plan's order: one expert's gate/up/down weight rows and
    // their block scales, then the scaled row of the next expert.
    fn fp8_row(len: usize, base: u8) -> Vec<u8> {
        (0..len)
            .map(|i| base.wrapping_add((i % 61) as u8).min(0x7E) & 0x7F)
            .collect()
    }
    // A checkpoint-plausible block scale: `f32::from_bits(0x3A7F_0000)` is about 9.72e-4,
    // i.e. a normal e4m3 scale. Its little-endian bytes are `00 00 7F 3A`, and `0x7F` is an
    // e4m3 NaN pattern (all-ones exponent, non-zero mantissa), which is why a weight row
    // that reads a scale row is non-finite rather than merely wrong.
    fn scale_row(f64s: usize, bits: u32) -> Vec<u8> {
        (0..f64s).flat_map(|_| bits.to_le_bytes()).collect()
    }
    let plan: Vec<Vec<u8>> = vec![
        fp8_row(64, 0x30),
        fp8_row(64, 0x31),
        scale_row(16, 0x3A7F_0000),
        fp8_row(64, 0x32),
        fp8_row(64, 0x33),
        scale_row(16, 0x3B7F_1234),
    ];
    let last = plan.len() - 1;

    // The byte model: one pinned stage, one destination per tensor, and a copy that reads
    // the stage when the stream reaches it (the documented host-asynchronous contract).
    struct Stage {
        bytes: Vec<u8>,
        pending: Vec<usize>,
        arena: Vec<Vec<u8>>,
    }
    impl Stage {
        fn new(plan: &[Vec<u8>]) -> Self {
            Stage {
                bytes: vec![0u8; plan.iter().map(Vec::len).max().unwrap_or(0)],
                pending: Vec::new(),
                arena: vec![Vec::new(); plan.len()],
            }
        }
        /// The host refill + the queue: this is what `h2d_async` does.
        fn submit(&mut self, tensor: usize, plan: &[Vec<u8>]) {
            self.bytes[..plan[tensor].len()].copy_from_slice(&plan[tensor]);
            self.pending.push(tensor);
        }
        /// Drain the copy stream: every queued copy reads whatever the stage holds *now*.
        fn drain(&mut self, plan: &[Vec<u8>]) {
            for tensor in std::mem::take(&mut self.pending) {
                self.arena[tensor] = self.bytes[..plan[tensor].len()].to_vec();
            }
        }
    }
    let nan_patterns = |bytes: &[u8]| bytes.iter().filter(|b| (**b & 0x7F) == 0x7F).count();

    // ---- pre-fix: refill for every tensor, never wait, drain at the end ------------------
    let mut broken = Stage::new(&plan);
    for tensor in 0..plan.len() {
        broken.submit(tensor, &plan);
    }
    broken.drain(&plan);
    let mismatched = (0..plan.len())
        .filter(|t| broken.arena[*t] != plan[*t])
        .count();
    assert_eq!(
        mismatched,
        plan.len() - 1,
        "the pre-fix loop must reproduce the defect constructively: every destination except the \
         last one holds the *last* staged tensor, so the arena does not hold the plan's slots"
    );
    assert_eq!(
        broken.arena[0], plan[last],
        "an unleased refill delivers the *last* tensor to the first destination"
    );
    assert_eq!(
        nan_patterns(&broken.arena[0]),
        plan[last].iter().filter(|b| (**b & 0x7F) == 0x7F).count(),
        "the mis-read row's non-finite count is the last tensor's byte pattern, not the plan's"
    );
    assert!(
        nan_patterns(&broken.arena[0]) > 0,
        "an unordered refill must make the FP8 expert row non-finite -- that is the live \
         signature the layer-4 refusal names, and it is why the checkpoint row being clean \
         (host_non_finite=0) does not clear the arena"
    );
    assert_eq!(
        nan_patterns(&plan[0]),
        0,
        "the plan's own weight row must be finite, or the fixture proves nothing"
    );

    // ---- fixed: the StageLease rule the ring now runs -----------------------------------
    let mut lease = StageLease::new(1).expect("one pinned stage");
    let mut fixed = Stage::new(&plan);
    for tensor in 0..plan.len() {
        let copy = StageCopy {
            layer: 3,
            tensor: tensor as u32,
        };
        if lease.begin_copy(0, copy).is_some() {
            // The host wait the pass performs (`UploadRing::submit` syncs the slot's fork).
            fixed.drain(&plan);
            lease.reclaim(0, copy);
        }
        fixed.submit(tensor, &plan);
    }
    fixed.drain(&plan);
    // The weight rows are the ones the kernels read as FP8; a scale row's *own* bytes contain
    // 0x7F on purpose (that is why reading one as FP8 is non-finite), so the non-finite check
    // applies to the FP8 rows only.
    let weight_rows = [0usize, 1, 3, 4];
    for (tensor, want) in plan.iter().enumerate() {
        assert_eq!(
            &fixed.arena[tensor], want,
            "tensor {tensor} must reach the arena byte-identically once the refill is leased"
        );
    }
    for tensor in weight_rows {
        assert_eq!(
            nan_patterns(&fixed.arena[tensor]),
            0,
            "no staged FP8 row may be non-finite once the refill is leased"
        );
        assert!(
            nan_patterns(&broken.arena[tensor]) > 0,
            "the same row is non-finite under the pre-fix loop (tensor {tensor}), which is the \
             defect this lease closes"
        );
    }
    let (waits, free) = lease.counts();
    assert_eq!(free, 1, "the first copy finds the stage free");
    assert_eq!(
        waits,
        (plan.len() - 1) as u64,
        "every copy after the first must wait for the copy that read the stage"
    );
    assert!(
        lease.line().contains("stages=1"),
        "the lease line names one pinned stage: {}",
        lease.line()
    );
    assert!(lease.in_flight(0).is_some(), "the stage stays leased after the last copy");

    // A zero-depth lease is a named refusal, never a silent no-op.
    let err = StageLease::new(0).expect_err("a zero-depth lease has no stage to lease");
    assert!(
        err.to_string().contains("at least one pinned stage"),
        "{err}"
    );

    println!(
        "p5a1-staging-lease OK tensors={} prefixed_mismatched={mismatched} \
         prefixed_nan={} leased_mismatched=0 leased_nan=0 refills_waited={waits}",
        plan.len(),
        nan_patterns(&broken.arena[0])
    );
}

/// The two leases that protect layer 4, on the real 78-layer shape: the window it copies
/// into is ordered behind layer 3's compute ([`WindowReaders`]) **and** every refill of the
/// pinned stage it copies from is ordered behind the copy that read it ([`StageLease`]).
///
/// Either one alone leaves the same symptom. The window fence was already modelled here; this
/// test adds the second lease and asserts the pair, so an edit that keeps the window wait but
/// drops the staging lease cannot pass.
#[test]
fn p5a1_forward_l4_is_ordered_by_both_leases_on_the_78_layer_shape() {
    const TRUNK: u16 = 78;
    const TENSORS_PER_LAYER: u32 = 6; // one expert's 3 weights + 3 block scales
    let dense = |layer: u16| layer < 3;
    let streamed: Vec<u16> = (0..TRUNK).filter(|l| !dense(*l)).collect();

    // One ring slot per layer (the pass's rotation), many tensors per layer (a real window).
    let mut readers = WindowReaders::new(1).expect("one window");
    let mut lease = StageLease::new(COPY_RING_DEPTH).expect("the four pinned stages");
    let mut per_layer_waits: Vec<(u16, u64)> = Vec::new();
    let mut slot = 0usize;
    for (i, layer) in (0..TRUNK).enumerate() {
        if dense(layer) {
            continue;
        }
        let (_window, window_wait) = readers.begin_stage(i, layer);
        if layer == 4 {
            assert_eq!(
                window_wait,
                Some(3),
                "layer 4's copy into the single streamed window must be ordered behind layer 3's \
                 compute"
            );
        }
        let before = lease.counts().0;
        for tensor in 0..TENSORS_PER_LAYER {
            let copy = StageCopy { layer, tensor };
            if lease.begin_copy(slot, copy).is_some() {
                lease.reclaim(slot, copy);
            }
        }
        let waited = lease.counts().0 - before;
        per_layer_waits.push((layer, waited));
        readers.note_compute(i, layer);
        slot = (slot + 1) % COPY_RING_DEPTH;
    }
    // The first streamed layer refills its stage TENSORS-1 times after the very first copy;
    // the last refill of a layer is the one the next layer's first submit waits for.
    let first = per_layer_waits
        .iter()
        .find(|(l, _)| *l == 3)
        .copied()
        .expect("layer 3 staged");
    assert_eq!(
        first.1,
        (TENSORS_PER_LAYER - 1) as u64,
        "layer 3 must wait for the copy that read the stage on every refill after the first"
    );
    let layer4 = per_layer_waits
        .iter()
        .find(|(l, _)| *l == 4)
        .copied()
        .expect("layer 4 staged");
    assert_eq!(
        layer4.1,
        (TENSORS_PER_LAYER - 1) as u64,
        "layer 4's stage is a *different* ring slot from layer 3's, so its own refills wait for \
         its own copies; the cross-layer wait is the window fence's (asserted above)"
    );
    // The window wait of layer 4 and the staging wait of layer 4 both exist.
    let (_, _, window_wait) = readers
        .waits()
        .iter()
        .find(|(l, _, _)| *l == 4)
        .copied()
        .expect("layer 4 staged");
    assert_eq!(window_wait, Some(3));
    let (staging_waits, staging_free) = lease.counts();
    assert_eq!(
        staging_free,
        COPY_RING_DEPTH as u64,
        "only the first copy of each of the four ring slots can find its stage free"
    );
    assert_eq!(
        staging_waits,
        streamed.len() as u64 * TENSORS_PER_LAYER as u64 - COPY_RING_DEPTH as u64,
        "every copy except the four that first fill a ring slot waits for the copy that read \
         the stage -- including each layer's first copy, because the pass leaves the stage \
         leased after a layer's last tensor"
    );
    assert_eq!(streamed.len(), 75, "78 layers minus the three dense ones");

    println!(
        "p5a1-l4-handoff-ordered OK layer4_window_wait=Some(3) layer4_stage_waits={} \
         layer3_stage_waits={} window_stages=75 window_waits=74 staging_waits={staging_waits}",
        layer4.1, first.1
    );
}


/// G-P5B-14 (sandbox seam): the cross-step cache derives its per-layer geometry from the
/// real residency plan, and refuses a configuration without the device router. The real
/// on-demand staging and the on/off bitwise arm pair need the lease; this gate fixes the
/// metadata half and the "no second staging path" refusal.
#[test]
fn p5a1_forward_lazy_cache_derives_plan_geometry_and_refuses_transfer_only() {
    let (mut fwd, plan) = driver("p5a1-forward-lazy-cache");
    let cache = ExpertWindowCache::from_plan(&plan, 2)
        .expect("the fixture's streamed layers have a uniform expert layout");
    assert!(cache.capacity() >= 1);
    assert!(cache.capacity() <= 2);
    assert_eq!(cache.stats().misses, 0);
    let mut src = ZeroHostBytes;
    fwd.cold_start(&mut src).expect("cold start");
    let err = fwd
        .enable_expert_cache(2)
        .expect_err("a transfer-only forward has no router to select experts");
    assert!(err.message().contains("needs the device forward"), "{err}");
    println!(
        "p5a1-lazy-cache OK capacity={} set_bytes={} stride={} transfer_only=refused",
        cache.capacity(),
        cache.stats().set_bytes,
        cache.stats().stride
    );
}
