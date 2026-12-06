//! Sandbox gates for device weight residency.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5A1-0 no silent zero streaming | `p5a1_zero_streaming_must_be_explicit` |
//! | G-P5A1-1 deterministic, offset-based plan | `p5a1_plan_is_deterministic_and_offset_based` |
//! | G-P5A1-2 ledger vs budget | `p5a1_budget_reconciles_with_memory_budget` |
//! | G-P5A1-3 arena layout | `p5a1_arena_views_do_not_overlap_or_escape` |
//! | G-P5A1-12 plan vs loader counters | `p5a1_plan_reconciles_with_loader_counters` |
//! | G-P5A1-14 alignment and scale grid | `p5a1_slot_alignment_and_scale_grid` |
//!
//! Every gate carries an **executable** negative case: the test builds the
//! broken input (a shuffled expert list, a double-counted tensor, an overlapping
//! slot, a floor-divided scale length, an undeclared zero-streaming policy) and
//! asserts the checker returns `Err`. Nothing here needs a GPU: the fixture is
//! the two-layer synthetic checkpoint from `tests/common`.
//!
//! The real-weight leg of G-P5A1-12 is gated on `IG_HY4_WEIGHTS_DIR`; with
//! `IG_HY4_REQUIRE_REAL=1` a missing checkpoint is a hard failure, not a SKIP.

mod common;

use std::collections::BTreeMap;

use common::{loaded, Variant};
use hy4_engine::resident::{
    check_by_label, check_label_table, check_layer_grid, expected_by_label_selfcheck,
    validate_arena_slots, LayerPlan, ResidencyPlan, StreamingPolicy, TensorSlot, WeightArena,
    EXPECTED_BY_LABEL, EXPERT_SUBSLOT_SUFFIXES, SLOT_ALIGN,
};
use hy4_engine::weights::{PlanCounters, PlanEntry};
use hy4_engine::Model;
use hy4_kernels::fp8_layout::scale_shape;
use hy4_kernels::DeviceBuf;

/// G-P5A1-0: a policy that streams nothing must say so; the switch alone is not
/// allowed to become a silent no-op.
#[test]
fn p5a1_zero_streaming_must_be_explicit() {
    let streamed = StreamingPolicy::streamed();
    assert!(
        streamed.is_streamed(),
        "the default must stream the experts"
    );
    assert!(streamed.named_line().contains("streaming=streamed"));

    let disabled =
        StreamingPolicy::from_switch(false, Some("weights are fully resident on this SKU".into()))
            .expect("a declared reason is the explicit disabled form");
    assert!(!disabled.is_streamed());
    assert_eq!(
        disabled.reason(),
        Some("weights are fully resident on this SKU")
    );
    assert!(
        disabled.named_line().contains("streaming=disabled reason="),
        "the named line must carry the declaration: {}",
        disabled.named_line()
    );

    // Constructive negative: the silent boolean switch is refused, by name.
    for declaration in [None, Some(String::new()), Some("   ".to_string())] {
        let err = StreamingPolicy::from_switch(false, declaration).expect_err(
            "zero streaming without a non-empty reason must be a named error, not a no-op",
        );
        assert!(err.to_string().contains("zero streaming"), "{err}");
    }
    let err = StreamingPolicy::disabled("").expect_err("an empty reason must be refused");
    assert!(err.to_string().contains("non-empty reason"), "{err}");

    eprintln!(
        "p5a1-zero-streaming OK streamed={} disabled_reason={} silent_switch=refused",
        streamed.is_streamed(),
        disabled.reason().unwrap_or("<none>")
    );
}

/// G-P5A1-1: the same load plan yields a byte-identical `LayerPlan` vector, the
/// resident offsets form one global monotonic space, the streamed offsets form a
/// layer-local monotonic space in the fixed six-slot order, and the per-layer
/// `streamed_bytes` never exceeds the announced peak. Shuffling either order must
/// go red.
#[test]
fn p5a1_plan_is_deterministic_and_offset_based() {
    let (_dir, model) = loaded("p5a1-plan", Variant::Ok);
    let first = ResidencyPlan::build(model.plan()).expect("plan");
    let second = ResidencyPlan::build(model.plan()).expect("plan");

    // (c) Two builds are byte-identical, offsets and names and streamed_bytes.
    assert_eq!(
        first.layers, second.layers,
        "the plan must be deterministic"
    );
    assert_eq!(
        format!("{:?}", first.layers),
        format!("{:?}", second.layers),
        "the LayerPlan vector must be byte-identical"
    );
    assert_eq!(first.layers.len(), second.layers.len());
    for (a, b) in first.layers.iter().zip(&second.layers) {
        assert_eq!(a.layer, b.layer);
        assert_eq!(a.streamed_bytes, b.streamed_bytes, "layer {}", a.layer);
        assert_eq!(a.resident.len(), b.resident.len());
        for (x, y) in a.resident.iter().zip(&b.resident) {
            assert_eq!((&x.name, x.off, x.len), (&y.name, y.off, y.len));
        }
        assert_eq!(a.streamed.len(), b.streamed.len());
        for (x, y) in a.streamed.iter().zip(&b.streamed) {
            assert_eq!(x.expert, y.expert);
            for (p, q) in x.proj.iter().zip(&y.proj) {
                assert_eq!((&p.name, p.off, p.len), (&q.name, q.off, q.len));
            }
        }
    }

    first
        .check_order()
        .expect("experts ascending, six sub-slots in the fixed order");
    first
        .check_streamed_peak()
        .expect("every layer's streamed_bytes fits the peak window");
    let max_layer = first
        .layers
        .iter()
        .map(|l| l.streamed_bytes)
        .max()
        .unwrap_or(0);
    assert_eq!(
        first.streamed_peak_bytes, max_layer,
        "the peak must be the max over layers"
    );

    let mut slot_count = 0usize;
    let mut prev_off: Option<usize> = None;
    let mut prev_end = 0usize;
    for layer in &first.layers {
        // (a) the resident offsets are one global monotonic space.
        for slot in &layer.resident {
            assert!(
                slot.off.is_multiple_of(SLOT_ALIGN),
                "resident {} is unaligned",
                slot.name
            );
            if let Some(previous) = prev_off {
                assert!(
                    slot.off > previous,
                    "resident {} is not strictly increasing",
                    slot.name
                );
            }
            assert!(
                slot.off >= prev_end,
                "resident {} overlaps the previous slot",
                slot.name
            );
            prev_off = Some(slot.off);
            prev_end = slot.off + slot.len;
            slot_count += 1;
        }

        // (b) the streamed offsets are a layer-local monotonic space, in the
        // mandated six-slot order for every expert.
        let mut s_prev_off: Option<usize> = None;
        let mut s_prev_end = 0usize;
        for expert in &layer.streamed {
            for (i, slot) in expert.proj.iter().enumerate() {
                assert!(
                    slot.off.is_multiple_of(SLOT_ALIGN),
                    "streamed {} is unaligned",
                    slot.name
                );
                assert!(
                    slot.name.ends_with(EXPERT_SUBSLOT_SUFFIXES[i]),
                    "layer {} expert {} sub-slot {i} is '{}', expected '{}'",
                    layer.layer,
                    expert.expert,
                    slot.name,
                    EXPERT_SUBSLOT_SUFFIXES[i]
                );
                if let Some(previous) = s_prev_off {
                    assert!(
                        slot.off > previous,
                        "streamed {} is not strictly increasing",
                        slot.name
                    );
                }
                assert!(
                    slot.off >= s_prev_end,
                    "streamed {} overlaps the previous slot",
                    slot.name
                );
                s_prev_off = Some(slot.off);
                s_prev_end = slot.off + slot.len;
                slot_count += 1;
            }
        }
        assert!(
            layer.streamed_bytes <= first.streamed_peak_bytes,
            "layer {} exceeds the streamed peak",
            layer.layer
        );
        assert!(
            layer.streamed_bytes == layer.streamed_slots().map(|s| s.len as u64).sum::<u64>(),
            "layer {} streamed_bytes is out of step with its slots",
            layer.layer
        );
    }

    // Negative: shuffled experts must be refused.
    let mut shuffled = first.clone();
    let layer = shuffled
        .layers
        .iter_mut()
        .find(|l| l.streamed.len() >= 2)
        .expect("the fixture has an expert layer");
    layer.streamed.swap(0, 1);
    let err = shuffled
        .check_order()
        .expect_err("shuffled experts must go red");
    assert!(err.to_string().contains("ascending"), "{err}");

    // Negative: shuffled sub-slots must be refused.
    let mut swapped = first.clone();
    let layer = swapped
        .layers
        .iter_mut()
        .find(|l| !l.streamed.is_empty())
        .expect("the fixture has an expert layer");
    layer.streamed[0].proj.swap(0, 2);
    let err = swapped
        .check_order()
        .expect_err("shuffled sub-slots must go red");
    assert!(err.to_string().contains("sub-slot"), "{err}");

    // Negative: a layer whose streamed_bytes field is out of step with its slots.
    let mut desynced = first.clone();
    let layer = desynced
        .layers
        .iter_mut()
        .find(|l| l.streamed_bytes > 0)
        .expect("the fixture has an expert layer");
    layer.streamed_bytes += 1;
    let err = desynced
        .check_streamed_peak()
        .expect_err("a desynchronised streamed_bytes must go red");
    assert!(err.to_string().contains("disagrees"), "{err}");

    // Negative: a layer that runs past an understated peak must be refused.
    let mut understated = first.clone();
    understated.streamed_peak_bytes = 0;
    let err = understated
        .check_streamed_peak()
        .expect_err("a layer past the streamed peak must go red");
    assert!(err.to_string().contains("exceeds"), "{err}");

    eprintln!(
        "p5a1-plan OK layers={} slots={slot_count} resident_bytes={} streamed_peak_bytes={} \
         resident_monotonic=true streamed_layer_local=true shuffled=refused desynced=refused \
         over_peak=refused",
        first.layers.len(),
        first.resident_bytes,
        first.streamed_peak_bytes
    );
}

/// G-P5A1-2: the plan's resident bytes equal the loader's `MemoryBudget`, one
/// streamed layer equals `expert_bytes_per_layer`, and no tensor can be counted
/// on both sides.
#[test]
fn p5a1_budget_reconciles_with_memory_budget() {
    let (_dir, model) = loaded("p5a1-budget", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let budget = model.budget();
    plan.reconcile_with_budget(&budget)
        .expect("the plan and the loader budget must agree");
    assert_eq!(plan.resident_bytes, budget.resident_bytes);
    assert_eq!(plan.streamed_peak_bytes, budget.expert_bytes_per_layer);

    // Constructive negative: count one streamed expert tensor as resident too.
    let victim = plan
        .layers
        .iter()
        .flat_map(|l| l.streamed_slots())
        .next()
        .expect("the fixture has streamed experts")
        .clone();
    let mut double_counted = plan.clone();
    double_counted.resident_bytes += victim.len as u64;
    double_counted.layers[0].resident.push(victim);
    let err = double_counted
        .reconcile_with_budget(&budget)
        .expect_err("a tensor counted in both resident and streamed must go red");
    assert!(err.to_string().contains("resident_bytes"), "{err}");

    eprintln!(
        "p5a1-budget OK resident_bytes={} streamed_peak_bytes={} model_bytes_total={} \
         double_count=refused",
        plan.resident_bytes, plan.streamed_peak_bytes, budget.model_bytes_total
    );
}

/// G-P5A1-3: arena slots neither overlap nor escape, a view carries exactly the
/// slot length and does not own the arena, and the declarations-only build
/// refuses the arena entrances by name instead of panicking.
#[test]
fn p5a1_arena_views_do_not_overlap_or_escape() {
    let (_dir, model) = loaded("p5a1-arena", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");

    let all_resident: Vec<&TensorSlot> =
        plan.layers.iter().flat_map(|l| l.resident.iter()).collect();
    validate_arena_slots(plan.resident_arena_bytes as usize, &all_resident)
        .expect("resident slots must not overlap or escape");
    for layer in &plan.layers {
        let slots: Vec<&TensorSlot> = layer.streamed_slots().collect();
        validate_arena_slots(plan.streamed_arena_bytes as usize, &slots)
            .expect("streamed slots must not overlap or escape");
        assert!(
            layer.streamed_bytes <= plan.streamed_peak_bytes,
            "layer {} exceeds the streamed peak",
            layer.layer
        );
    }

    let streamed_layer = plan
        .layers
        .iter()
        .find(|l| !l.streamed.is_empty())
        .expect("the fixture has an expert layer");
    let refs: Vec<TensorSlot> = streamed_layer.streamed_slots().cloned().collect();
    let mut arena = WeightArena::attach(DeviceBuf::from_dev_ptr(
        std::ptr::null_mut(),
        plan.streamed_arena_bytes as usize,
    ));
    arena
        .register(refs.clone())
        .expect("the plan slots must register");
    assert_eq!(arena.slots().len(), refs.len());
    for slot in &refs {
        let view = arena.view(slot);
        assert_eq!(
            view.bytes(),
            slot.len,
            "the view must carry the slot length"
        );
    }

    // A non-owning view must not free the arena when it drops. The CUDA free
    // counters only move in the declarations-only build, so the check is gated.
    if hy4_kernels::is_stub_build() {
        let (_, frees_before) = hy4_kernels::test_hooks::free_calls();
        drop(arena.view(&refs[0]));
        let (_, frees_after) = hy4_kernels::test_hooks::free_calls();
        assert_eq!(
            frees_after, frees_before,
            "a from_dev_ptr view must not free the owner's memory"
        );
    }

    // Negative: overlapping slots.
    let a = TensorSlot {
        name: "a".into(),
        off: 0,
        len: 2 * SLOT_ALIGN,
    };
    let b = TensorSlot {
        name: "b".into(),
        off: SLOT_ALIGN,
        len: SLOT_ALIGN,
    };
    let err = validate_arena_slots(1 << 20, &[&a, &b]).expect_err("overlap must be refused");
    assert!(err.to_string().contains("overlaps"), "{err}");

    // Negative: a slot that escapes the arena.
    let escape = TensorSlot {
        name: "escape".into(),
        off: SLOT_ALIGN,
        len: 1 << 20,
    };
    let err = validate_arena_slots(1 << 20, &[&escape]).expect_err("escape must be refused");
    assert!(err.to_string().contains("out of arena"), "{err}");

    if hy4_kernels::is_stub_build() {
        // Deviceless entrances return named errors, never a panic or a silent
        // success.
        let err = match WeightArena::alloc(SLOT_ALIGN) {
            Ok(_) => panic!("the stub build has no device to allocate an arena on"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("arena alloc"), "{err}");
        let err = arena
            .upload(&refs[0], &[0u8; 1])
            .expect_err("a short host source must be refused");
        assert!(err.to_string().contains("host source"), "{err}");
    }

    eprintln!(
        "p5a1-arena OK resident_slots={} streamed_slots={} streamed_arena_bytes={} \
         overlap=refused escape=refused views=non-owning",
        all_resident.len(),
        refs.len(),
        plan.streamed_arena_bytes
    );
}

/// G-P5A1-12: the plan reconciles with the real loader counters. The structural
/// relations always run on the fixture; with `IG_HY4_WEIGHTS_DIR` the real
/// plan is also compared label by label against `EXPECTED_BY_LABEL`.
#[test]
fn p5a1_plan_reconciles_with_loader_counters() {
    let (_dir, model) = loaded("p5a1-reconcile", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    plan.reconcile(model.plan())
        .expect("the plan must reconcile with the loader counters");

    // Negative: drop one registered scale.
    let mut missing_scale = plan.clone();
    let host = missing_scale
        .layers
        .iter_mut()
        .find(|l| l.resident.iter().any(|s| s.name.ends_with(".weight_scale")))
        .expect("the fixture has resident scales");
    let pos = host
        .resident
        .iter()
        .position(|s| s.name.ends_with(".weight_scale"))
        .expect("a scale slot");
    host.resident.remove(pos);
    let err = missing_scale
        .reconcile(model.plan())
        .expect_err("a missing scale must go red");
    assert!(
        err.to_string().contains("resident + streamed slots"),
        "{err}"
    );

    // Negative: an expert with a short sub-slot set.
    let mut short_expert = plan.clone();
    let layer = short_expert
        .layers
        .iter_mut()
        .find(|l| !l.streamed.is_empty())
        .expect("the fixture has an expert layer");
    layer.streamed[0].proj[1].len = 0;
    let err = short_expert
        .reconcile(model.plan())
        .expect_err("a short expert sub-slot set must go red");
    assert!(err.to_string().contains("sub-slots"), "{err}");

    // Negative: a changed EXPECTED_BY_LABEL number fails the registry
    // cross-check.
    let mut mutated: Vec<(&str, usize)> = EXPECTED_BY_LABEL.to_vec();
    let norm = mutated
        .iter_mut()
        .find(|entry| entry.0 == "bf16.norm")
        .expect("the table has bf16.norm");
    norm.1 = 360;
    let err =
        check_label_table(&mutated).expect_err("a changed EXPECTED_BY_LABEL number must go red");
    assert!(
        err.to_string().contains("60961") || err.to_string().contains("EXPECTED_WEIGHTS"),
        "{err}"
    );
    expected_by_label_selfcheck().expect("the shipped table must self-check");

    // Negative: the label-by-label comparison is load-bearing.
    let mut counters = PlanCounters::default();
    for (label, n) in EXPECTED_BY_LABEL {
        counters.by_label.insert(*label, *n);
    }
    check_by_label(&counters).expect("the exact table must pass");
    counters.by_label.insert("bf16.norm", 360);
    let err = check_by_label(&counters).expect_err("one off label must go red");
    assert!(err.to_string().contains("bf16.norm"), "{err}");

    eprintln!(
        "p5a1-plan-reconciles OK fixture_labels={} resident_bytes={} streamed_bytes={} \
         missing_scale=refused short_expert=refused table=refused",
        model.plan().counters.by_label.len(),
        plan.resident_bytes,
        plan.streamed_bytes
    );

    // Real-weight leg.
    let real_dir = match std::env::var("IG_HY4_WEIGHTS_DIR") {
        Ok(dir) => dir,
        Err(_) => {
            if std::env::var("IG_HY4_REQUIRE_REAL").as_deref() == Ok("1") {
                panic!(
                    "p5a1-plan-reconciles SKIP reason=IG_HY4_WEIGHTS_DIR unset \
                     (IG_HY4_REQUIRE_REAL=1 demands the real checkpoint)"
                );
            }
            eprintln!(
                "p5a1-plan-reconciles SKIP reason=IG_HY4_WEIGHTS_DIR unset \
                 (no real checkpoint on this host)"
            );
            return;
        }
    };
    if !std::path::Path::new(&real_dir)
        .join("model.safetensors.index.json")
        .is_file()
    {
        if std::env::var("IG_HY4_REQUIRE_REAL").as_deref() == Ok("1") {
            panic!(
                "p5a1-plan-reconciles SKIP reason=no index under IG_HY4_WEIGHTS_DIR={real_dir} \
                 (IG_HY4_REQUIRE_REAL=1 demands the real checkpoint)"
            );
        }
        eprintln!("p5a1-plan-reconciles SKIP reason=no index under IG_HY4_WEIGHTS_DIR");
        return;
    }
    let real_model = Model::try_load(&real_dir).expect("the real checkpoint must load");
    let real_plan = ResidencyPlan::build(real_model.plan()).expect("the real plan must build");
    real_plan
        .reconcile(real_model.plan())
        .expect("the real plan must reconcile with the real counters");
    check_by_label(&real_model.plan().counters)
        .expect("the real counters must equal EXPECTED_BY_LABEL");
    // The residency groups are the 78 trunk layers and the global group, nothing else: no
    // layer 78.
    let ids: Vec<u16> = real_plan.layers.iter().map(|l| l.layer).collect();
    let mut want: Vec<u16> = (0..78).collect();
    want.push(hy4_engine::resident::GLOBAL_LAYER);
    assert_eq!(ids, want, "residency groups: layers 0..=77 and the global group");
    assert_eq!(real_model.last_layer(), 77);
    let real_again = ResidencyPlan::build(real_model.plan()).expect("the real plan must rebuild");
    assert_eq!(
        real_plan.layers, real_again.layers,
        "the real plan must be deterministic"
    );
    eprintln!(
        "p5a1-plan-reconciles-real OK layers={} experts={} resident_bytes={} streamed_bytes={} \
         streamed_peak_bytes={}",
        real_plan.layers.len(),
        real_model.plan().counters.experts,
        real_plan.resident_bytes,
        real_plan.streamed_bytes,
        real_plan.streamed_peak_bytes
    );
}

/// G-P5A1-14: every slot offset is 4096-aligned and every scale slot length is
/// the block grid from `hy4_kernels::fp8_layout::scale_shape`. An unaligned
/// slot and a floor-divided scale length must both go red.
#[test]
fn p5a1_slot_alignment_and_scale_grid() {
    let (_dir, model) = loaded("p5a1-grid", Variant::Ok);
    let plan = ResidencyPlan::build(model.plan()).expect("plan");
    let entries: BTreeMap<&str, &PlanEntry> = model
        .plan()
        .entries
        .iter()
        .map(|e| (e.name.as_str(), e))
        .collect();

    let mut slots = 0usize;
    let mut scale_slots = 0usize;
    for layer in &plan.layers {
        check_layer_grid(layer, model.plan()).expect("alignment and scale grid");
        for slot in &layer.resident {
            assert_eq!(slot.off % SLOT_ALIGN, 0, "{} is unaligned", slot.name);
            assert!(slot.len > 0, "{} is empty", slot.name);
            slots += 1;
            if slot.name.ends_with(".weight_scale") {
                scale_slots += 1;
            }
        }
        for slot in layer.streamed_slots() {
            assert_eq!(slot.off % SLOT_ALIGN, 0, "{} is unaligned", slot.name);
            assert!(slot.len > 0, "{} is empty", slot.name);
            slots += 1;
            if slot.name.ends_with(".weight_scale") {
                scale_slots += 1;
            }
        }
    }
    assert!(scale_slots > 0, "the gate must see scale slots");

    // The fixture has a partial block (576 -> ceil 5, floor 4), which is what
    // makes the floor-divided negative meaningful.
    let kv_a = model
        .plan()
        .entries
        .iter()
        .find(|e| e.name.ends_with("kv_a_proj_with_mqa.weight") && e.cast_from.is_some())
        .expect("the fixture has a cast kv_a_proj_with_mqa (layer 0's is served at BF16)");
    let (rows, cols) = kv_a.shape_2d().expect("kv_a is 2-D");
    let (grid_rows, grid_cols) = scale_shape(rows, cols);
    assert_ne!(
        grid_rows,
        rows / 128,
        "the fixture must carry a partial 128-block for this negative to be real"
    );
    let expected = (grid_rows * grid_cols) as usize * 4;
    let scale_name = format!("{}_scale", kv_a.name);
    let found = plan
        .layers
        .iter()
        .flat_map(|l| l.resident.iter())
        .find(|s| s.name == scale_name)
        .expect("the plan carries the kv_a scale slot");
    assert_eq!(
        found.len, expected,
        "the scale slot must be on the ceil grid"
    );
    assert_eq!(
        entries.get(kv_a.name.as_str()).map(|e| e.scale.is_some()),
        Some(true)
    );

    // Negative: a hand-built unaligned slot.
    let unaligned = LayerPlan {
        layer: 0,
        resident: vec![TensorSlot {
            name: kv_a.name.clone(),
            off: 1,
            len: kv_a.bytes as usize,
        }],
        streamed: Vec::new(),
        streamed_bytes: 0,
    };
    let err =
        check_layer_grid(&unaligned, model.plan()).expect_err("an unaligned slot must go red");
    assert!(err.to_string().contains("4096"), "{err}");

    // Negative: a floor-divided scale length.
    let floor = (rows / 128 * (cols / 128)) as usize * 4;
    assert_ne!(
        floor, expected,
        "the floor form must differ from the ceil form"
    );
    let floored = LayerPlan {
        layer: 0,
        resident: vec![TensorSlot {
            name: scale_name.clone(),
            off: 0,
            len: floor,
        }],
        streamed: Vec::new(),
        streamed_bytes: 0,
    };
    let err = check_layer_grid(&floored, model.plan())
        .expect_err("a floor-divided scale length must go red");
    assert!(err.to_string().contains("128-block grid"), "{err}");

    eprintln!(
        "p5a1-slot-grid OK slots={slots} scale_slots={scale_slots} \
         partial_block={rows}x{cols} ceil={expected} floor={floor} unaligned=refused \
         floored=refused"
    );
}
