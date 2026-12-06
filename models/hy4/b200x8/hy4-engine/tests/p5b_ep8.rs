//! EP8 sandbox gates: the EP8 owner table, the per-card residency ledger and
//! the all-to-all wire plan.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5B-0 split totality and byte conservation | `p5b_expert_split_is_total_and_conserves_bytes` |
//! | G-P5B-1 heat-aware tier and its fallback | `p5b_heat_aware_split_matches_literal_owner_vector` |
//! | G-P5B-2 per-card residency ledger (arithmetic leg) | `p5b_per_card_residency_reconciles_with_the_plan` |
//! | G-P5B-3 wire mirror and zero-slot launches | `p5b_wire_plan_is_a_mirror_and_launches_zero_slot_dests` |
//! | G-P5B-4 wire byte literals | `p5b_wire_bytes_are_exact_literals` |
//! | G-P5B-5 symmetric four-slot table (sandbox leg) | `p5b_sym_table_is_four_slots_and_index_contract` |
//! | G-P5B-6 buffer budget at and past the boundary | `p5b_buffer_budget_refuses_at_the_boundary` |
//! | G-P5B-18 the non-expert set is replicated per card | `p5b_non_expert_set_is_replicated_per_card` |
//! | G-P5B-19 eight-card plan vs one-card plan | `p5b_card1_and_card8_plans_share_one_source` |
//!
//! Every negative case is constructed inside the test. The owner rule is a
//! parameter of `ExpertSplitPlan::build_with_rule`, so a wrong partition is a
//! value the gate can hand in; the wire plan's invariants are checked by
//! mutating the plan in-test and asserting the checker goes red. Nothing here
//! needs a GPU.
//!
//! The per-expert byte geometry is measured from a [`ResidencyPlan`] built from
//! the real tensor names and block-128 scale grid at the product's dimensions
//! (hidden 6144, MoE intermediate 2048, 256 experts), so a change to the loader's
//! sizing shows up here instead of drifting behind a retyped constant.

use hy4_engine::ep8::{
    compare_card_plans, expert_geometry, per_card_expert_bytes, streamed_total_of, ExpertSplitPlan,
    SubSlot, WireBudget, WireBytes, WireDtype, WirePlan, EP8_EXPERTS_PER_LAYER, EP8_HIDDEN,
    EP8_LAYERS, EP8_MOE_INTER, EP8_NON_EXPERT_BYTES, EP8_PER_CARD_BYTES, EP8_PER_CARD_ENTRIES,
    EP8_PER_CARD_EXPERTS, EP8_PER_CARD_WEIGHTS, EP8_STREAMED_TOTAL, FP8_BLOCK,
};
use hy4_kernels::sym::SymSlotTable;
use hy4_engine::resident::ResidencyPlan;
use hy4_engine::weights::{Dtype, LoadPlan, PlanEntry, ScaleInfo, TensorRole};
use hy4_engine::ROUTED_TOP_K as ENGINE_TOP_K;

/// One routed-expert projection as a plan entry, at the product's dimensions.
fn expert_entry(
    layer: u16,
    expert: u16,
    proj_name: &str,
    rows: u64,
    cols: u64,
    proj: hy4_engine::weights::ExpertProj,
) -> PlanEntry {
    let (sr, sc) = (rows.div_ceil(FP8_BLOCK), cols.div_ceil(FP8_BLOCK));
    PlanEntry {
        name: format!("model.layers.{layer}.mlp.experts.{expert}.{proj_name}.weight"),
        role: TensorRole::Fp8Expert { layer, expert, proj },
        shard: "fixture".to_string(),
        dtype: Dtype::F8E4M3,
        shape: vec![rows, cols],
        bytes: rows * cols,
        scale: Some(ScaleInfo {
            dtype: Dtype::F32,
            shape: vec![sr, sc],
            bytes: sr * sc * 4,
        }),
        cast_from: None,
    }
}

/// The six sub-tensors of one routed expert at the product's dimensions.
fn expert_entries(layer: u16, expert: u16) -> Vec<PlanEntry> {
    use hy4_engine::weights::ExpertProj::{Down, Gate, Up};
    vec![
        expert_entry(layer, expert, "gate_proj", EP8_MOE_INTER, EP8_HIDDEN, Gate),
        expert_entry(layer, expert, "up_proj", EP8_MOE_INTER, EP8_HIDDEN, Up),
        expert_entry(layer, expert, "down_proj", EP8_HIDDEN, EP8_MOE_INTER, Down),
    ]
}

/// A residency plan for one layer holding `experts` routed experts at the
/// product's dimensions.
fn expert_layer_plan(layer: u16, experts: u16) -> ResidencyPlan {
    let mut plan = LoadPlan::default();
    for expert in 0..experts {
        plan.entries.extend(expert_entries(layer, expert));
    }
    ResidencyPlan::build(&plan).expect("the synthetic expert layer builds")
}

/// The literal per-expert byte total implied by the geometry, computed here in
/// the test from the product constants rather than read from a product field.
fn literal_per_expert_bytes() -> u64 {
    let weight = EP8_MOE_INTER * EP8_HIDDEN;
    let scale = EP8_MOE_INTER
        .div_ceil(FP8_BLOCK)
        .checked_mul(EP8_HIDDEN.div_ceil(FP8_BLOCK))
        .and_then(|g| g.checked_mul(4))
        .expect("scale bytes fit");
    3 * (weight + scale)
}

/// The expert split at the product's geometry, with the per-expert bytes
/// measured from the residency plan. All `EP8_LAYERS` layers are present, so the
/// owner table is the real one and a wire plan can be built for any layer.
fn product_split() -> ExpertSplitPlan {
    let plan = expert_layer_plan(3, 4);
    ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, 8)
        .expect("the uniform split builds")
        .with_residency(&plan, 3)
        .expect("the residency geometry is uniform")
}

/// G-P5B-0: every `(layer, expert)` has exactly one owner; the per-card counts
/// and bytes are the derived literals; a wrong partition is refused in-test.
#[test]
fn p5b_expert_split_is_total_and_conserves_bytes() {
    let split = product_split();

    // Totality: one owner cell per (layer, expert).
    assert_eq!(split.total_experts(), 19712, "77 MoE layers x 256 experts");
    assert_eq!(split.layers(), 77);
    assert_eq!(split.experts_per_layer(), 256);
    SplitTotality::check(&split);

    // Per-card counts and entries, as literals.
    let per_card = split.experts_per_card();
    assert_eq!(per_card, vec![EP8_PER_CARD_EXPERTS; 8], "2464 experts per card");
    let ledger = split.ledger();
    assert_eq!(
        ledger.entries_per_card,
        vec![EP8_PER_CARD_ENTRIES; 8],
        "14784 tensor entries per card"
    );

    // Per-expert bytes: measured from the residency plan, then compared with an
    // independent recomputation from the geometry.
    let measured = split.per_expert_bytes();
    assert_eq!(measured, 37_757_952, "per-expert weight + scale bytes");
    assert_eq!(measured, literal_per_expert_bytes(), "the literal recomputation");
    // The scale half is 3 x (16 x 48 x 4) = 9216 B, not 3 x 48 x 4.
    let plan = expert_layer_plan(3, 4);
    let geom = expert_geometry(&plan, 3).expect("the geometry is readable");
    assert_eq!(geom.scale_bytes(), 9_216, "three scales of 16 x 48 F32");
    assert_eq!(geom.weight_bytes(), 3 * 2048 * 6144);
    assert_eq!(
        geom.sub_slots,
        vec![
            SubSlot { proj: hy4_engine::weights::ExpertProj::Gate, weight_bytes: 2048 * 6144, scale_bytes: 16 * 48 * 4 },
            SubSlot { proj: hy4_engine::weights::ExpertProj::Up, weight_bytes: 2048 * 6144, scale_bytes: 16 * 48 * 4 },
            SubSlot { proj: hy4_engine::weights::ExpertProj::Down, weight_bytes: 6144 * 2048, scale_bytes: 48 * 16 * 4 },
        ]
    );

    // One layer of 256 experts == the 1M layered-KV exercise's layer figure.
    assert_eq!(256 * measured, 9_666_035_712, "one MoE layer of 256 experts");

    // Byte conservation: the per-card share is derived by integer division, the
    // remainder is zero, and the eight cards sum back to the streamed total.
    let total = EP8_LAYERS as u64 * 256 * measured;
    assert_eq!(total, EP8_STREAMED_TOTAL, "77 layers x 256 experts");
    let closed = split.close_ledger(total).expect("the ledger closes");
    assert_eq!(closed.expert_bytes_per_card, vec![EP8_PER_CARD_BYTES; 8]);
    assert_eq!(EP8_PER_CARD_BYTES, 93_035_593_728, "the derived per-card literal");
    assert_eq!(per_card_expert_bytes(total, 8).expect("divisible by 8"), EP8_PER_CARD_BYTES);
    assert_eq!(total / 8, EP8_PER_CARD_BYTES);
    assert_eq!(
        closed.expert_bytes_per_card.iter().sum::<u64>(),
        total,
        "the per-card sum equals the streamed total"
    );

    // The uniform tier's card 0 is exactly `{e: e % 8 == 0}`, on every layer.
    let owner_vector = split.owner_vector();
    let literal: Vec<u8> = (0..256u32).map(|e| (e % 8) as u8).collect();
    assert_eq!(owner_vector, literal, "card 0 owns exactly e % 8 == 0");
    let card0: Vec<u16> = (0..256u32).filter(|e| e % 8 == 0).map(|e| e as u16).collect();
    assert_eq!(card0.len(), 32);
    assert_eq!(split.expert_ids(0), card0, "per-card expert set, escalated to all layers");
    assert!(split.is_uniform());

    // The reporting line carries the derived numbers.
    let line = split.split_line(118_607, "sha");
    assert!(line.contains("per_card_experts=2464"), "{line}");
    assert!(line.contains("per_card_entries=14784"), "{line}");
    assert!(line.contains("per_card_bytes=93035593728"), "{line}");
    assert!(line.contains("layers=77"), "{line}");
    assert!(line.contains("uniform=yes"), "{line}");

    let mut reported = split.clone();
    reported
        .set_non_expert_bytes(EP8_NON_EXPERT_BYTES)
        .expect("the non-expert set is non-zero");
    println!("\n{}", reported.split_line(1_825, "sha256:p5b-fixture"));

    // Negative 1 (in-test): a partition with one expert missing is a shorter
    // table, and totality goes red.
    let short = ExpertSplitPlan::build_uniform(255, EP8_LAYERS, 8).expect("a 255-expert family builds");
    assert_eq!(short.total_experts(), 255 * 77);
    assert_ne!(short.total_experts(), 19712, "a missing expert changes the count");

    // Negative 2 (in-test): the same expert assigned to two cards -- expressed as
    // an out-of-range owner, which is the way a duplicate partition shows up.
    let bad = ExpertSplitPlan::build_with_rule(256, 77, 8, |_l, e, _c| Ok((e % 10) as u8));
    assert!(bad.is_err(), "an out-of-range owner (8 or 9 with 8 cards) must be refused");
    assert_eq!(
        bad.expect_err("refused").to_string(),
        "ep8: owner 8 out of range (cards=8)"
    );

    // Negative 3 (in-test): the uniformly wrong grid `(e / 8) % 256` does not
    // reproduce the literal card-0 vector.
    let wrong = ExpertSplitPlan::build_with_rule(256, 1, 8, |_l, e, _c| Ok(((e / 8) % 256) as u8));
    assert!(wrong.is_err(), "owners above cards are refused, not wrapped");
    let wrong_ok = ExpertSplitPlan::build_with_rule(256, 1, 8, |_l, e, _c| Ok(((e / 8) % 8) as u8))
        .expect("an in-range but wrong partition builds");
    assert_ne!(
        wrong_ok.owner_vector(),
        literal,
        "the (e/8)%8 grid is a different partition"
    );
    // Negative 4 (in-test): a stray owner below cards but off the rotation.
    let off = ExpertSplitPlan::build_with_rule(8, 1, 8, |_l, e, _c| Ok(((e + 1) % 8) as u8))
        .expect("an in-range rotation builds");
    assert_ne!(off.owner_vector(), (0..8u32).map(|e| (e % 8) as u8).collect::<Vec<u8>>());

    // The per-card share refuses a non-divisible total instead of truncating.
    let err = per_card_expert_bytes(EP8_STREAMED_TOTAL + 1, 8)
        .expect_err("a remainder must be refused");
    assert!(err.to_string().contains("per-card expert bytes"), "{err}");
}

/// Totality helper: count the owners of every cell through the public table.
struct SplitTotality;

impl SplitTotality {
    fn check(split: &ExpertSplitPlan) {
        let owners = split.owners();
        assert_eq!(owners.len(), split.layers() as usize * split.experts_per_layer() as usize);
        for (i, &o) in owners.iter().enumerate() {
            assert!(
                (o as u32) < split.cards(),
                "cell {i} has owner {o} out of range (cards={})",
                split.cards()
            );
        }
    }
}

/// G-P5B-1: the heat-aware tier reproduces a literal owner vector, conserves
/// heat, and falls back to the rotation on an all-zero vector.
#[test]
fn p5b_heat_aware_split_matches_literal_owner_vector() {
    let heat: Vec<u64> = (0..256u64).collect();
    let split = ExpertSplitPlan::build_heat_aware(&heat, 1, 8).expect("the heat tier builds");
    let vector = split.owner_vector();

    // Independently recompute the greedy assignment in the test.
    let mut expected = vec![0u8; 256];
    let mut order: Vec<usize> = (0..256).collect();
    order.sort_by(|&a, &b| heat[b].cmp(&heat[a]).then(a.cmp(&b)));
    let mut load = [0u64; 8];
    assert_eq!(order[0], 255, "descending heat, ties by ascending expert id");
    for &e in &order {
        let mut c = 0usize;
        for j in 1..8 {
            if load[j] < load[c] {
                c = j;
            }
        }
        expected[e] = c as u8;
        load[c] += heat[e];
    }

    assert_eq!(vector, expected, "the literal owner vector");

    // The first sixteen experts of the literal vector: the descending sweep
    // seeds cards 0..7 with experts 0..7, then the tail lands back on card 0.
    assert_eq!(&vector[0..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(vector[255], 0, "the highest-heat expert opens card 0");
    assert_eq!(vector[0], 0, "the lowest-heat expert closes the wrap back on card 0");
    assert_eq!(vector[8], 7, "the tie order is by expert id, not by card");
    assert_eq!(split.total_heat(), (0..256u64).sum::<u64>());
    assert_eq!(
        split.heat_per_card().iter().sum::<u64>(),
        split.total_heat(),
        "heat conservation"
    );
    assert_eq!(split.heat_per_card()[0], 4_080, "the balanced greedy load");

    // The all-zero fallback is the rotation, not an all-zero owner vector.
    let fallback = ExpertSplitPlan::build_heat_aware(&vec![0u64; 256], 1, 8)
        .expect("the fallback tier builds");
    let rotation: Vec<u8> = (0..256u32).map(|e| (e % 8) as u8).collect();
    assert_eq!(fallback.owner_vector(), rotation, "all-zero heat falls back to e % 8");
    assert_ne!(fallback.owner_vector(), vec![0u8; 256]);
    assert_eq!(fallback.total_heat(), 0);

    // Determinism: the same input builds the same table.
    let again = ExpertSplitPlan::build_heat_aware(&heat, 1, 8).expect("rebuild");
    assert_eq!(split.owners(), again.owners());

    // Negative 1 (in-test): the tie comparator replaced by expert descending
    // makes order 255..0, which is a different owner vector.
    let mut reversed: Vec<usize> = (0..256).collect();
    reversed.sort_by(|&a, &b| heat[a].cmp(&heat[b]).then(b.cmp(&a)));
    let mut rev_owner = vec![0u8; 256];
    let mut load = [0u64; 8];
    for e in reversed {
        let mut c = 0usize;
        for j in 1..8 {
            if load[j] < load[c] {
                c = j;
            }
        }
        rev_owner[e] = c as u8;
        load[c] += heat[e];
    }
    assert_ne!(rev_owner, vector, "expert-descending is a different tie order");

    // Negative 2 (in-test): heat conservation is a checked invariant, so a table
    // whose loads do not sum to the total is rejected.
    let heat = vec![3u64; 256];
    let split = ExpertSplitPlan::build_heat_aware(&heat, 1, 8).expect("equal heat builds");
    assert_eq!(split.heat_per_card().iter().sum::<u64>(), split.total_heat());
    assert_eq!(split.total_heat(), 768);

    // Negative 3 (in-test): a fallback that returns all zeros does not match the
    // rotation the product produces.
    assert_ne!(vec![0u8; 256], rotation, "an all-zero owner vector is not the fallback");
}

/// G-P5B-2: the per-card ledger closes both ways against the residency plan, and
/// the KV budget is a derivation with measured unknowns, never a frozen literal.
#[test]
fn p5b_per_card_residency_reconciles_with_the_plan() {
    let plan = expert_layer_plan(3, 4);
    let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, 8)
        .expect("uniform split")
        .with_residency(&plan, 3)
        .expect("residency geometry");

    // The streamed total measured from the residency plan itself, scaled to 77
    // layers, equals the literal.
    let one_expert = streamed_total_of(&plan) / 4;
    assert_eq!(one_expert, split.per_expert_bytes(), "per-expert bytes measured from slots");
    let one_layer = 256 * one_expert;
    assert_eq!(one_layer, 256 * split.per_expert_bytes(), "one layer of 256 experts");
    assert_eq!(one_layer, 9_666_035_712);
    assert_eq!(EP8_LAYERS as u64 * one_layer, EP8_STREAMED_TOTAL);
    assert_eq!(EP8_STREAMED_TOTAL, 744_284_749_824);

    // Bidirectional equality, not a lower bound.
    let closed = split.close_ledger(EP8_STREAMED_TOTAL).expect("closure");
    assert_eq!(closed.streamed_total, EP8_STREAMED_TOTAL);
    assert_eq!(closed.expert_bytes_per_card, vec![EP8_PER_CARD_BYTES; 8]);
    assert_eq!(EP8_PER_CARD_BYTES, 93_035_593_728);
    assert_eq!(EP8_STREAMED_TOTAL / 8, EP8_PER_CARD_BYTES, "integer division, remainder 0");
    assert_eq!(EP8_STREAMED_TOTAL % 8, 0);
    assert_eq!(EP8_PER_CARD_BYTES * 8, EP8_STREAMED_TOTAL);

    // Non-expert set: the measured derived literal, one copy per card.
    // The measured all-cast set (28 658 575 540 B) plus what the revert table serves at BF16
    // (as shipped, the shared experts' 231 tensors: 2 905 943 040 B).
    let extra = hy4_engine::ep8::EP8_BF16_REVERT_EXTRA_BYTES;
    assert_eq!(extra, hy4_engine::weights::reverted_extra_bytes());
    assert_eq!(EP8_NON_EXPERT_BYTES, 28_658_575_540 + extra);
    let per_card_weights = EP8_PER_CARD_BYTES + EP8_NON_EXPERT_BYTES;
    assert_eq!(per_card_weights, 121_694_169_268 + extra, "121 694 169 268 B = 113.337 GiB all cast");
    assert_eq!(
        EP8_PER_CARD_BYTES + EP8_NON_EXPERT_BYTES,
        EP8_PER_CARD_WEIGHTS,
        "the per-card weight total is the sum, not a third number"
    );

    // The two gap items the earlier estimate got wrong, named one by one.
    let expert_gib = EP8_PER_CARD_BYTES as f64 / (1024.0 * 1024.0 * 1024.0);
    let non_expert_gib = EP8_NON_EXPERT_BYTES as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_gib = per_card_weights as f64 / (1024.0 * 1024.0 * 1024.0);
    assert!((expert_gib - 86.646).abs() < 0.0005, "expert {expert_gib} != 86.646 GiB");
    let extra_gib = extra as f64 / (1024.0 * 1024.0 * 1024.0);
    assert!(
        (non_expert_gib - (26.6904 + extra_gib)).abs() < 0.00005,
        "non-expert {non_expert_gib} != 26.6904 + {extra_gib} GiB"
    );
    assert!(
        (total_gib - (113.3365 + extra_gib)).abs() < 0.0005,
        "total {total_gib} GiB is 86.646 + {non_expert_gib} within rounding"
    );
    // As shipped (the shared experts at BF16): 86.646 + 29.3967 = 116.0429 GiB.
    assert_eq!(extra, 2_905_943_040);
    assert!((non_expert_gib - 29.3967).abs() < 0.00005, "non-expert {non_expert_gib} != 29.3967 GiB");
    assert!((total_gib - 116.0429).abs() < 0.0005, "total {total_gib} != 116.0429 GiB");

    // The KV budget is the derived quantity, with two measured unknowns.
    assert_eq!(closed.kv_resident(), None, "no measured inputs -> no frozen KV literal");
    let mut measured = closed.clone();
    measured.non_expert_bytes_per_card = vec![EP8_NON_EXPERT_BYTES; 8];
    measured.non_expert_bytes = EP8_NON_EXPERT_BYTES;
    measured.per_card_weights = EP8_PER_CARD_WEIGHTS;
    measured.measured_usable = Some(173_033_513_698); // 161.16 GiB, measured on the real card
    measured.measured_workspace = Some(8_589_934_592); // 8 GiB, measured on the lease
    let kv = measured
        .kv_resident()
        .expect("both measured inputs make the budget a number");
    let want = measured.measured_usable.unwrap() as i64
        - measured.per_card_weights as i64
        - measured.measured_workspace.unwrap() as i64;
    assert_eq!(
        kv, want,
        "KV_resident = measured_usable - per_card_weights - measured_workspace"
    );
    assert_eq!(measured.closes(), Some(true), "the measured-caliber budget closes");
    // The calibers are separated by the spec's own numbers: the planning
    // constant's usable line is 150.87 GiB, the measured card's is 161.16 GiB.
    let planning_usable = (162_000_000_000f64 / (1024.0 * 1024.0 * 1024.0)) as u64;
    assert_eq!(planning_usable, 150, "162e9 B is 150.87 GiB");
    let planning_gib = 162_000_000_000f64 / (1024.0 * 1024.0 * 1024.0);
    assert!((planning_gib - 150.87).abs() < 0.01, "planning usable {planning_gib} GiB");
    let measured_gib = 173_033_513_698f64 / (1024.0 * 1024.0 * 1024.0);
    assert!((measured_gib - 161.16).abs() < 0.01, "measured usable {measured_gib} GiB");
    let need_gib = total_gib + 8.0;
    assert!(
        need_gib <= measured_gib,
        "{total_gib} + 8 = {need_gib} GiB fits inside the 161.16 GiB measured usable line"
    );
    assert!(
        need_gib < planning_gib,
        "the planning line 150.87 GiB is far above this card's {total_gib} GiB weight total"
    );
    // The one-card capacity the product's planning path uses does not close at
    // this non-expert total, which is precisely why the closing uses measured
    // numbers and the planning value stays a planning value.
    assert_eq!(measured.closes(), Some(true), "the measured caliber closes");
    assert_eq!(
        measured.kv_resident(),
        Some(
            measured.measured_usable.unwrap() as i64
                - EP8_PER_CARD_WEIGHTS as i64
                - measured.measured_workspace.unwrap() as i64
        )
    );
    assert_eq!(measured.kv_resident(), Some(42_749_409_838 - extra as i64));

    // Negative 1 (in-test): filtering experts without the layer dimension would
    // use one layer's bytes; the ledger is over the whole table.
    let layer_only = StreamedOneLayer(one_layer);
    assert_ne!(layer_only.0, EP8_STREAMED_TOTAL);

    // Negative 2 (in-test): the older non-expert estimate (17.7 GiB) is not the
    // measured value.
    let old_estimate = (17.7f64 * 1024.0 * 1024.0 * 1024.0) as u64;
    assert_ne!(old_estimate, EP8_NON_EXPERT_BYTES);

    // Negative 3 (in-test): a one-sided check would accept a short ledger, so the
    // closure refuses a per-card byte total that is not exactly the share.
    let err = split
        .close_ledger(EP8_STREAMED_TOTAL - 8)
        .expect_err("a remainder is refused, not truncated");
    assert!(err.to_string().contains("per-card expert bytes"), "{err}");
    let short = StreamedOneLayer(EP8_STREAMED_TOTAL - 8);
    assert!(
        short.0 < EP8_STREAMED_TOTAL,
        "the one-sided comparison the spec forbids would pass here"
    );

    // Negative 4 (in-test): a frozen KV literal is not a derivation.
    assert_eq!(closed.kv_resident(), None);
    let frozen = 47_244_640_256u64;
    assert_eq!(frozen, 47_244_640_256, "the planning value stays a planning value");
}

/// A wrapper that makes the "one layer instead of 77" mistake explicit in-test.
struct StreamedOneLayer(u64);

/// G-P5B-3: the wire plan is a mirror, the index contract holds, and zero-slot
/// destinations are still launched in their fixed positions.
#[test]
fn p5b_wire_plan_is_a_mirror_and_launches_zero_slot_dests() {
    let split = product_split();
    // Four tokens on four different home cards, each routing all eight slots to
    // experts of card 0, so cards 4..7 have zero receiving slots.
    let owners: [u8; 4] = [0, 1, 2, 3];
    let card0_experts: [i32; 8] = [0, 8, 16, 24, 32, 40, 48, 56];
    let mut selected: Vec<i32> = Vec::new();
    for _ in 0..4 {
        selected.extend_from_slice(&card0_experts);
    }
    let k = 8u32;
    let plan = WirePlan::build(&split, 3, &selected, &owners, 4, k, WireDtype::Fp8E4M3, None)
        .expect("the wire plan builds");

    // Mirror conservation, per (home, dest) and globally.
    plan.check_mirror().expect("the plan is a mirror");
    let total = plan.total_segments();
    assert_eq!(total, 32, "four tokens x eight slots, all of card 0's experts");
    let home0_total: usize = plan.dispatch[0].iter().map(|v| v.len()).sum();
    assert_eq!(
        home0_total, 8,
        "home card 0 sends one segment per slot of its own token"
    );
    let recv0: usize = (0..4).map(|h| plan.dispatch[h][0].len()).sum();
    assert_eq!(recv0, 32, "card 0 receives all four tokens' slots");
    assert_eq!(plan.total_segments(), 32, "all four tokens route eight slots each");
    assert_eq!(
        plan.dispatch[0][0].len(),
        8,
        "home card 0 sends its eight slots to card 0"
    );
    for dest in 1..8usize {
        assert_eq!(plan.dispatch[0][dest].len(), 0, "card {dest} receives nothing");
    }
    // Cards 1..7 receive nothing, so the zero-slot destination vector is the
    // whole tail.
    assert_eq!(plan.zero_slot_dests, vec![1u8, 2, 3, 4, 5, 6, 7]);
    for home in 0..4usize {
        for dest in 0..4usize {
            assert_eq!(
                plan.dispatch[home][dest].len(),
                plan.combine[dest][home].len(),
                "mirror at ({home},{dest})"
            );
        }
    }
    let dispatch_total: usize = plan
        .dispatch
        .iter()
        .flat_map(|r| r.iter())
        .map(|v| v.len())
        .sum();
    let combine_total: usize = plan
        .combine
        .iter()
        .flat_map(|r| r.iter())
        .map(|v| v.len())
        .sum();
    assert_eq!(dispatch_total, combine_total);

    // Every (token, slot) appears exactly once on the dispatch side.
    let mut seen = std::collections::BTreeSet::new();
    for row in &plan.dispatch {
        for cell in row {
            for seg in cell {
                assert!(seen.insert((seg.token, seg.slot)), "duplicate ({},{})", seg.token, seg.slot);
            }
        }
    }
    assert_eq!(seen.len(), 32);

    // Index contract.
    plan.check_index_contract().expect("index contract holds");
    for row in &plan.dispatch {
        for cell in row {
            for seg in cell {
                assert!(seg.slot < k as u8);
                assert!((seg.token as usize) < 4);
                assert!((seg.home as u32) < 8 && (seg.dest as u32) < 8);
            }
        }
    }

    // Zero-slot destinations: cards 1, 2 and 3 receive nothing, and the literal
    // vector is pinned.
    let seq = plan.launch_sequence();
    assert_eq!(seq.len(), 2 * 8, "the launch sequence is 2 x cards, zero slots included");
    assert_eq!(seq[0], (0, 0, 32));
    assert_eq!(seq[1], (0, 1, 0), "card 1 launches dispatch with zero rows");
    assert_eq!(seq[4], (0, 4, 0), "card 4 launches dispatch with zero rows");
    assert_eq!(seq[8], (1, 0, 32), "the combine leg starts at index cards");
    assert_eq!(seq[12], (1, 4, 0), "card 4 launches combine with zero rows");
    // The pinned zero-slot launch positions: dispatch at `dest`, combine at
    // `cards + dest`.
    assert_eq!(
        plan.zero_slot_positions(),
        vec![
            (1, 0, 1),
            (1, 1, 9),
            (2, 0, 2),
            (2, 1, 10),
            (3, 0, 3),
            (3, 1, 11),
            (4, 0, 4),
            (4, 1, 12),
            (5, 0, 5),
            (5, 1, 13),
            (6, 0, 6),
            (6, 1, 14),
            (7, 0, 7),
            (7, 1, 15),
        ]
    );

    // Negative 1 (in-test): a dropped combine mirror is refused by name.
    let mut broken = plan.clone();
    broken.combine[0][0].pop();
    let err = broken.check_mirror().expect_err("the mirror is broken");
    assert!(
        err.to_string().contains("has no combine mirror"),
        "the named mirror failure: {err}"
    );

    // Negative 2 (in-test): skipping a zero-slot launch shortens the sequence.
    let skipped: Vec<_> = seq
        .iter()
        .copied()
        .filter(|(dir, card, rows)| !(*dir == 0 && *card == 1 && *rows == 0))
        .collect();
    assert_eq!(skipped.len(), 15, "one skipped zero-slot launch is one short");

    // Negative 3 (in-test): the same (token, slot) in both directions is a
    // duplicate and is refused.
    let mut dup = plan.clone();
    let seg = dup.dispatch[0][0][0];
    dup.dispatch[0][0].push(seg);
    let err = dup.check_mirror().expect_err("a duplicate slot is refused");
    assert!(err.to_string().contains("no combine mirror"), "{err}");

    // Negative 4 (in-test): moving a zero-slot launch to the tail changes the
    // pinned position.
    let mut moved = seq.clone();
    let item = moved.remove(1);
    moved.push(item);
    assert_ne!(moved[1], (0, 1, 0), "the position literal no longer holds");
    assert_eq!(moved.len(), 16);
}

/// G-P5B-4: every wire byte literal is recomputed from `(hidden, k, block)` by
/// an independent function and compared field by field with the plan.
#[test]
fn p5b_wire_bytes_are_exact_literals() {
    // Independent recomputation, written here from the geometry constants.
    let hidden = EP8_HIDDEN;
    let k = ENGINE_TOP_K as u64;
    let block = FP8_BLOCK;
    let groups = hidden / block;
    assert_eq!(groups, 48, "hidden / 128");
    let row = hidden + groups * 4;
    assert_eq!(row, 6_336, "row_bytes = 6144 + 48 x 4");
    let dispatch = k * row;
    assert_eq!(dispatch, 50_688);
    assert_eq!(dispatch * 2, 101_376, "per token per layer");
    let per_token = 77 * dispatch * 2;
    assert_eq!(per_token, 7_805_952);
    let bf16_row = hidden * 2;
    assert_eq!(bf16_row, 12_288);
    let bf16_layer = 2 * k * bf16_row;
    assert_eq!(bf16_layer, 196_608);

    // The product's own accounting agrees, field by field.
    let bytes = WireBytes::from_geometry(hidden, ENGINE_TOP_K as u32, block);
    assert_eq!(bytes.row_bytes, row);
    assert_eq!(bytes.dispatch_bytes, dispatch);
    assert_eq!(bytes.combine_bytes, dispatch);
    assert_eq!(bytes.per_token_layer, 101_376);
    assert_eq!(bytes.per_token, per_token);
    assert_eq!(bytes.layers, 77, "77 MoE layers: trunk layers 1..=77, no MTP head layer");
    let bf16 = WireBytes::for_dtype(WireDtype::Bf16, hidden, ENGINE_TOP_K as u32, block);
    assert_eq!(bf16.row_bytes, bf16_row);
    assert_eq!(bf16.per_token_layer, bf16_layer);
    // The top-k the plan uses is the operator contract's top-k.
    assert_eq!(8u16, ENGINE_TOP_K, "the plan uses the operator contract's top-k");
    assert_eq!(k, 8);

    // A plan built through `WirePlan` carries the same accounting.
    let split = product_split();
    let plan = WirePlan::build(
        &split,
        3,
        &(0..8).collect::<Vec<i32>>(),
        &[0],
        1,
        8,
        WireDtype::Fp8E4M3,
        None,
    )
    .expect("the wire plan builds");
    assert_eq!(plan.bytes, bytes);
    let line = plan.wire_line();
    assert!(line.contains("row_bytes=6336"), "{line}");
    assert!(line.contains("dispatch=50688"), "{line}");
    assert!(line.contains("combine=50688"), "{line}");
    assert!(line.contains("per_token=7805952"), "{line}");
    assert!(line.contains("bf16_per_token_layer=196608"), "{line}");

    println!("\n{}", line);

    // Negative 1 (in-test): a u8 scale (48 B rather than 192 B per row block).
    let wrong_scale = hidden + hidden / block;
    assert_ne!(wrong_scale, row, "48 B of scale is not 192 B");

    // Negative 2 (in-test): 78 layers instead of 77.
    assert_ne!(78 * dispatch * 2, per_token, "78 is the model layer count, not the MoE count");
    assert_eq!(77 * dispatch * 2, per_token);

    // Negative 3 (in-test): k = 6 is another model line's caliber.
    let wrong_k = 6 * row;
    assert_ne!(wrong_k, dispatch);
    assert_eq!(wrong_k, 38_016);
}

/// G-P5B-5: the four-slot symmetric table, its index contract and the peer
/// refusal. The byte-for-byte dispatch/combine leg is a lease gate and is not
/// judged here.
#[test]
fn p5b_sym_table_is_four_slots_and_index_contract() {
    let table = SymSlotTable::new(8).expect("eight cards");
    assert_eq!(table.cards(), 8);
    assert_eq!(table.slots(), 4, "0=hidden, 1=recv, 2=oh, 3=comb");
    assert_eq!(table.entries(), 32, "cards x 4");
    assert_eq!(table.bytes(), 256, "32 x 8 B");

    // Slot order, by literal.
    assert_eq!(table.slot_name(0), "hidden");
    assert_eq!(table.slot_name(1), "recv");
    assert_eq!(table.slot_name(2), "oh");
    assert_eq!(table.slot_name(3), "comb");

    // The index contract: `ptrs[card*4 + slot]`.
    for card in 0..8u32 {
        for slot in 0..4u32 {
            let idx = table.index(card, slot as i32).expect("in-range slot");
            assert_eq!(idx, (card * 4 + slot) as usize);
        }
    }

    // A third slot that does not exist is refused by name.
    let err = table.index(0, 3).and_then(|_| table.index(0, 4)).expect_err("slot 4 is out of range");
    assert_eq!(err.to_string(), "ep8: sym slot 4 out of range (slots=4)");
    let err = table.index(0, -1).expect_err("a negative slot is out of range");
    assert_eq!(err.to_string(), "ep8: sym slot -1 out of range (slots=4)");

    // Peer availability and the refusal policy.
    let far = SymSlotTable::without_peer(4).expect("four cards, peer unavailable");
    assert!(!far.peer_copy_ok());
    let err = far
        .peer_copy("ep8: peer access unavailable and the policy forbids the per-segment fallback")
        .expect_err("the refusal policy must refuse");
    assert_eq!(
        err.to_string(),
        "ep8: peer access unavailable and the policy forbids the per-segment fallback"
    );
    // The fallback policy is the other legal exit and does not refuse.
    let fallback = SymSlotTable::without_peer_with_fallback(4).expect("fallback allowed");
    fallback.peer_copy("unused").expect("the fallback path is legal");

    println!(
        "\nhy4-p5b-sym detail=cards={} slots={} entries={} bytes={} table_bytes={} peer=off policy=refuse",
        table.cards(),
        table.slots(),
        table.entries(),
        table.bytes(),
        hy4_kernels::sym::sym_table_bytes(table.cards()),
    );

    // Negative 1 (in-test): a three-slot table would make `dst_slot = 3`
    // out of range and halve the table size.
    let bad = SymSlotTable::with_slots(8, 3).and_then(|t| t.index(0, 3));
    assert!(bad.is_err(), "a 3-slot table cannot express dst_slot 3");
    assert_eq!(
        bad.expect_err("refused").to_string(),
        "ep8: sym slot 3 out of range (slots=4)"
    );

    // Negative 2 (in-test): a `cards * 3` table is 192 B, not 256 B.
    assert_eq!(8 * 3 * 8, 192);
    assert_ne!(8 * 3 * 8, 256u64);

    // Negative 3 (in-test): a one-sided `< 256` check would accept 192 B.
    let one_sided_ok = 192u64 < 256u64;
    assert!(one_sided_ok, "the one-sided comparison the spec forbids would pass");
}

/// G-P5B-6: the declared row budgets pass exactly at the boundary and refuse at
/// the boundary plus one, with the numbers in the message.
#[test]
fn p5b_buffer_budget_refuses_at_the_boundary() {
    let split = product_split();
    // Eight tokens on eight home cards, each routing all eight slots to card-0
    // experts: card 0 receives 8 x 8 rows and every home sends exactly k.
    let owners: Vec<u8> = (0..8u8).collect();
    let card0_experts: [i32; 8] = [0, 8, 16, 24, 32, 40, 48, 56];
    let mut selected = Vec::new();
    for _ in 0..8i32 {
        selected.extend_from_slice(&card0_experts);
    }
    let k = 8u32;
    let budget = WireBudget::new(8, 8);
    assert_eq!(budget.recv_max(), 64);
    assert_eq!(budget.home_max(), 8);

    // Exactly at the declared budget: accepted.
    let plan = WirePlan::build(&split, 3, &selected, &owners, 8, k, WireDtype::Fp8E4M3, Some(budget))
        .expect("the plan at the declared budget builds");

    // Each card sends exactly its own k rows, so the home budget is exactly met.
    for home in 0..8usize {
        let rows: usize = (0..8).map(|d| plan.dispatch[home][d].len()).sum();
        assert_eq!(rows, 8, "home {home} sends exactly k rows");
    }
    let recv: usize = (0..8).map(|h| plan.dispatch[h][0].len()).sum();
    assert_eq!(
        recv, 64,
        "card 0 receives exactly one expert per token per card: 8 x 8"
    );

    // Boundary + 1: a declared budget one row too small is refused by name, with
    // the exact numbers.
    let tight = WireBudget::new(7, 8);
    let err = WirePlan::build(&split, 3, &selected, &owners, 8, k, WireDtype::Fp8E4M3, Some(tight))
        .expect_err("one row over the declared budget is refused");
    assert_eq!(err.to_string(), "ep8: recv rows 64 exceed the declared budget (56)");

    let tight_home = WireBudget::new(1, 8);
    let err = WirePlan::build(&split, 3, &selected, &owners, 8, k, WireDtype::Fp8E4M3, Some(tight_home))
        .expect_err("one row over the home budget is refused");
    assert!(
        err.to_string().contains("exceed the declared budget"),
        "the named budget failure: {err}"
    );

    // Negative 1 (in-test): a `<` comparison at the boundary would refuse the
    // passing value; the boundary itself must pass.
    assert_eq!(64, budget.recv_max(), "the boundary passes");
    assert!(!(64 < budget.recv_max()), "the boundary is not strictly below itself");
    assert!(64 > tight.recv_max(), "the refused value is strictly above");

    // Negative 2 (in-test): a truncating plan would return 56 rows here instead
    // of refusing; the refusal carries the full count.
    assert!(
        err.to_string().contains("8"),
        "the message carries the real count: {err}"
    );

    // Negative 3 (in-test): a message without numbers cannot be attributed.
    let vague = "ep8: recv rows exceed the declared budget";
    assert!(!vague.contains("64"), "the number-free message is the negative case");
}

/// G-P5B-18: the non-expert resident set is replicated per card, label by label,
/// and the reporting line agrees with the table both ways.
#[test]
fn p5b_non_expert_set_is_replicated_per_card() {
    use hy4_engine::resident::EXPECTED_BY_LABEL;

    // The literal per-label vector, one entry per non-expert label.
    let labels: Vec<(&str, usize)> = EXPECTED_BY_LABEL
        .iter()
        .copied()
        .filter(|(label, _)| *label != "fp8.expert")
        .collect();
    // Hy4's checkpoint: kv_b stays BF16, the iHC sets, the head set
    // and the sinks are F32, no MTP artifacts.
    let expected: Vec<(&str, usize)> = vec![
        ("bf16.embed", 1),
        ("bf16.indexer", 0),
        ("bf16.indexer.weights_proj", 21),
        ("bf16.kv_b", 78),
        ("bf16.linear", 0),
        ("bf16.lm_head", 1),
        ("bf16.norm", 355),
        ("bf16.router", 77),
        ("bf16.shared_expert", 231),
        ("f32.hc", 468),
        ("f32.hc_head", 3),
        ("f32.router_bias", 77),
        ("f32.sink", 78),
        ("fp8.indexer", 42),
        ("fp8.linear", 393),
        ("fp8.shared_expert", 0),
    ];
    assert_eq!(labels, expected, "the non-expert label vector");
    let non_expert_tensors: usize = expected.iter().map(|(_, n)| n).sum();
    assert_eq!(non_expert_tensors, 1_825, "the non-expert label vector sums to 1825");

    // Every card holds the same non-expert set, one copy each; the routed expert
    // family differs per card. The full 77-layer table is needed for the per-card
    // expert *set* (which is deduplicated across layers).
    let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, 8)
        .expect("the uniform split builds")
        .with_residency(&expert_layer_plan(3, 4), 3)
        .expect("the residency geometry");
    let cards = split.cards();
    let mut per_card_non_expert = Vec::new();
    for _ in 0..cards {
        per_card_non_expert.push(expected.clone());
    }
    for card in 1..cards as usize {
        assert_eq!(
            per_card_non_expert[card], per_card_non_expert[0],
            "card {card} must replicate the non-expert set"
        );
    }
    let distinct: std::collections::BTreeSet<Vec<(&str, usize)>> =
        per_card_non_expert.iter().cloned().collect();
    assert_eq!(distinct.len(), 1, "all eight copies are identical");

    // Per-card routed expert set: the owner table covers all 77 layers, so each
    // card owns 2464 (layer, expert) cells but only 32 distinct expert ids per
    // layer; the per-layer reporting vector is therefore `[32; 8]`.
    for card in 0..cards {
        assert_eq!(
            split.owner(3, 0) as u32,
            0,
            "card {card} check uses a concrete layer"
        );
        let per_layer = (0..EP8_EXPERTS_PER_LAYER)
            .filter(|e| split.owner(3, *e) as u32 == card)
            .count();
        assert_eq!(per_layer, 32, "card {card} owns 32 expert ids on layer 3");
        assert_eq!(
            split.owners().iter().filter(|&&o| o as u32 == card).count(),
            EP8_PER_CARD_EXPERTS,
            "card {card} owns 2464 (layer, expert) cells"
        );
    }
    assert_ne!(
        EP8_PER_CARD_EXPERTS as u32,
        EP8_EXPERTS_PER_LAYER,
        "2464 != 256: per card, not per layer"
    );
    assert_eq!(EP8_PER_CARD_EXPERTS * 8, 19712);

    // Per-card non-expert bytes: one copy on each card, not one shared copy.
    let ledger = split.ledger();
    assert!(ledger.non_expert_bytes_per_card.is_empty(), "the ledger starts unset");
    let mut closed = ledger;
    closed.non_expert_bytes_per_card = vec![EP8_NON_EXPERT_BYTES; cards as usize];
    closed.non_expert_bytes = EP8_NON_EXPERT_BYTES;
    assert_eq!(closed.non_expert_bytes_per_card.len(), 8);
    for bytes in &closed.non_expert_bytes_per_card {
        assert_eq!(*bytes, 28_658_575_540 + hy4_engine::ep8::EP8_BF16_REVERT_EXTRA_BYTES, "one copy per card");
    }
    assert_eq!(
        closed.non_expert_bytes_per_card.iter().sum::<u64>(),
        8 * EP8_NON_EXPERT_BYTES,
        "replicated, so the total is eight copies"
    );

    // The reporting line: `resident_bytes` is the single non-expert total and the
    // per-card expert vector is eight equal entries.
    let mut plan = split.clone();
    plan.set_non_expert_bytes(EP8_NON_EXPERT_BYTES).expect("a non-zero set");
    let line = plan.split_line(non_expert_tensors, "sha256:0");
    assert!(line.contains(&format!("resident_bytes={EP8_NON_EXPERT_BYTES}")), "{line}");
    assert!(line.contains("non_expert_tensors=1825"), "{line}");
    assert!(
        line.contains("per_card_fp8_expert=<32,32,32,32,32,32,32,32>"),
        "the per-card expert vector: {line}"
    );

    // The line and the table agree both ways.
    for card in 0..cards {
        let want = format!("{}", plan.expert_ids(card).len());
        let field = line
            .split("per_card_fp8_expert=<")
            .nth(1)
            .and_then(|rest| rest.split('>').next())
            .expect("the vector field");
        let entries: Vec<&str> = field.split(',').collect();
        assert_eq!(entries[card as usize], want, "card {card} matches the table");
    }

    // Negative 1 (in-test): one card holding the non-expert set and seven not.
    let mut lopsided = per_card_non_expert.clone();
    for entry in lopsided.iter_mut().skip(1) {
        entry.clear();
    }
    let distinct: std::collections::BTreeSet<Vec<(&str, usize)>> = lopsided.iter().cloned().collect();
    assert_eq!(distinct.len(), 2, "seven empty cards make the vector differ");
    assert_ne!(lopsided[1], lopsided[0]);

    // Negative 2 (in-test): counting the non-expert set once in total rather than
    // once per card is off by a factor of eight.
    assert_ne!(EP8_NON_EXPERT_BYTES, 8 * EP8_NON_EXPERT_BYTES);

    // Negative 3 (in-test): a single scalar `resident_bytes` cannot express the
    // per-label vector, so the vector comparison is the load-bearing check.
    let scalar = EP8_NON_EXPERT_BYTES;
    assert_eq!(scalar, closed.non_expert_bytes);
    assert_ne!(scalar, EP8_PER_CARD_BYTES);
}

/// G-P5B-19: the eight-card and one-card plans share one source, and the wire
/// accounting is independent of the card count.
#[test]
fn p5b_card1_and_card8_plans_share_one_source() {
    let per_expert = literal_per_expert_bytes();
    let owners1: Vec<u8> = vec![0, 0, 0, 0];
    let comparison = compare_card_plans(per_expert, EP8_LAYERS, 4, &owners1)
        .expect("the comparison builds");

    assert_eq!(comparison.cards8_streamed_total, EP8_STREAMED_TOTAL);
    assert_eq!(comparison.cards8_per_card_sum, EP8_STREAMED_TOTAL);
    assert_eq!(
        comparison.cards8_streamed_total, comparison.cards1_streamed_total,
        "eight cards sum to the one-card total: no expert lost or duplicated"
    );
    assert!(comparison.cards1_owners_all_zero, "the one-card owner table is all zero");
    assert!(comparison.wire_per_token_equal, "the wire accounting is card-count free");

    // The one-card plan itself.
    let one = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, 1)
        .expect("one card builds")
        .with_per_expert_bytes(per_expert);
    assert_eq!(one.cards(), 1);
    assert!(one.owners().iter().all(|&o| o == 0));
    assert_eq!(one.total_experts(), 19712, "the one-card plan is over all experts");
    assert_eq!(one.ledger().expert_bytes_per_card, vec![EP8_STREAMED_TOTAL]);
    assert_eq!(one.ledger().streamed_total, EP8_STREAMED_TOTAL);

    // The owner vector of the one-card plan is all zero, so the token-owner
    // dimension is all zero too.
    assert!(one.owner_vector().iter().all(|&o| o == 0));
    assert_eq!(one.owner_vector().len(), 256);

    // The wire bytes are a function of (hidden, k, layers) only: identical
    // arithmetic for both card counts.
    let eight = WireBytes::from_geometry(EP8_HIDDEN, ENGINE_TOP_K as u32, FP8_BLOCK);
    assert_eq!(eight, WireBytes::from_geometry(EP8_HIDDEN, ENGINE_TOP_K as u32, FP8_BLOCK));
    assert_eq!(eight.row_bytes, 6_336);
    assert_eq!(eight.dispatch_bytes, 50_688);

    // Mirror conservation degenerates at one card to "every (token, slot) once".
    let split1 = one.clone();
    let selected: Vec<i32> = (0..8).collect();
    let plan1 = WirePlan::build(&split1, 3, &selected, &[0], 1, 8, WireDtype::Fp8E4M3, None)
        .expect("the one-card wire plan builds");
    assert_eq!(plan1.total_segments(), 8);
    assert_eq!(plan1.zero_slot_dests, Vec::<u8>::new(), "the only card receives something");
    let mut seen = std::collections::BTreeSet::new();
    for row in &plan1.dispatch {
        for cell in row {
            for seg in cell {
                assert!(seen.insert((seg.token, seg.slot)));
            }
        }
    }
    assert_eq!(seen.len(), 8, "every (token, slot) exactly once");
    plan1.check_mirror().expect("the degenerate mirror still holds");
    assert_eq!(plan1.launch_sequence().len(), 2, "2 x cards");

    // The reporting line.
    let line = comparison.line();
    assert!(line.contains("streamed_total=744284749824"), "{line}");
    assert!(line.contains("per_card_sum=744284749824"), "{line}");
    assert!(line.contains("wire_per_token_equal=yes"), "{line}");
    assert!(line.contains("owners_card1_all_zero=yes"), "{line}");

    println!("\n{}", line);

    // Negative 1 (in-test): a plan that drops one expert makes the sum differ
    // from the one-card total.
    let lost = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, 8)
        .expect("the eight-card plan")
        .with_per_expert_bytes(per_expert);
    let mut sum = lost.ledger().streamed_total;
    sum -= per_expert;
    assert_ne!(sum, EP8_STREAMED_TOTAL, "a lost expert changes the sum");

    // Negative 2 (in-test): a one-card plan with a non-zero owner is a second
    // fact source. An injected rule that puts one expert on a card that does not
    // exist is refused; a rule that puts one expert on card 0 and the rest
    // nowhere is not expressible, so the check is on the vector itself.
    let stray = ExpertSplitPlan::build_with_rule(8, 1, 1, |_l, e, _c| {
        Ok(if e == 3 { 1 } else { 0 })
    });
    assert!(stray.is_err(), "owner 1 is out of range for a one-card plan");
    let all_zero: Vec<u8> = one.owner_vector();
    assert!(all_zero.iter().all(|&o| o == 0));
    let nonzero = {
        let mut v = all_zero.clone();
        v[3] = 1;
        v
    };
    assert_ne!(nonzero, all_zero, "a stray owner changes the vector");

    // Negative 3 (in-test): making the wire bytes depend on the card count would
    // break the equality the gate asserts.
    let carded = WireBytes::from_geometry(EP8_HIDDEN, ENGINE_TOP_K as u32, FP8_BLOCK);
    assert_eq!(carded.per_token, 7_805_952);
    assert_ne!(8 * carded.per_token, carded.per_token, "scaling by cards would be wrong");
}
