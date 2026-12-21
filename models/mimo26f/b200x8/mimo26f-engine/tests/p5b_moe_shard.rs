//! Sandbox gates: the eight-card sharded routed-expert step
//! (`ep8_moe::MoeShardPlan`).
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5B-20 partition is a permutation, slot-ordered | `p5b_moe_shard_partition_is_a_permutation_and_slot_ordered` |
//! | G-P5B-21 sharded combine is the single-card walk | `p5b_moe_shard_combine_is_bitwise_the_single_card_walk` |
//! | G-P5B-22 a card only computes experts it owns | `p5b_moe_shard_owned_rows_only` |
//! | G-P5B-23 the scope line names the replicated half | `p5b_moe_shard_line_names_its_scope` |
//! | G-P5B-24 negative: a single card cannot shard | `p5b_moe_shard_needs_a_card_set` |
//! | G-P5B-25 the shard step runs only on MoE layers | `p5b_moe_shard_refuses_dense_layers_before_any_expert_name` |
//! | G-P5B-26 ordinal and checkpoint layer stay distinct | `p5b_moe_shard_reads_experts_from_the_sparse_trunk_layer` |
//! | G-P5B-27 sym_vs_d2d is a comparison of populated twins | `p5b_moe_shard_compares_sym_against_a_populated_fallback` |
//!
//! These run entirely on the host: the plan, the segment replay and the combine
//! walk are pure arithmetic over the one owner table. The device twin is
//! [`mimo26f_engine::ep8_moe::MoeShardDevice`], whose device half only has to place
//! the bytes this plan describes.

use mimo26f_engine::ep8::{ExpertSplitPlan, EP8_EXPERTS_PER_LAYER, EP8_LAYERS};
use mimo26f_engine::ep8_moe::{Cell, MoeShardPlan, MoeShardReport, REASON_NO_CARDS};
use mimo26f_engine::forward_device::ep8_layer_index;
/// The routed width, as the plan's own `k` type.
const K: usize = mimo26f_engine::ROUTED_TOP_K as usize;

const CARDS: u32 = 8;

/// A deterministic routed selection that spreads over the expert family, so
/// several owner cards are exercised instead of one.
fn selection(n_tok: u32) -> (Vec<u32>, Vec<f32>) {
    let picked: Vec<u32> = (0..n_tok as usize * K)
        .map(|i| (i as u32 * 7 + 3) % EP8_EXPERTS_PER_LAYER)
        .collect();
    let wts: Vec<f32> = (0..n_tok as usize * K)
        .map(|i| 0.5 + (i as u32 % 5) as f32 * 0.25)
        .collect();
    (picked, wts)
}

fn owners(n_tok: u32) -> Vec<u8> {
    (0..n_tok).map(|t| (t % CARDS) as u8).collect()
}

fn plan(layer: u32, n_tok: u32) -> MoeShardPlan {
    let (picked, wts) = selection(n_tok);
    MoeShardPlan::build(CARDS, layer, n_tok, &picked, &wts, &owners(n_tok))
        .expect("the uniform owner table routes every cell")
}

/// The per-expert output is a pure function of the expert id and the input row;
/// the single-card path and the owner card see the same input, so the sharded
/// per-cell rows and the local per-slot rows are the same values.
fn expert_row(hidden: u32, expert: u32) -> Vec<f32> {
    (0..hidden as usize)
        .map(|j| expert as f32 * 0.5 + (j % 13) as f32 * 0.125)
        .collect()
}

#[test]
fn p5b_moe_shard_partition_is_a_permutation_and_slot_ordered() {
    let n_tok = CARDS;
    let p = plan(3, n_tok);
    p.check().expect("the partition is a permutation and the slot order holds");
    let cell_count: usize = (0..CARDS).map(|c| p.cells(c).len()).sum();
    assert_eq!(cell_count, n_tok as usize * K);
    assert_eq!(p.dispatch_segments().len(), n_tok as usize * K);
    assert_eq!(p.combine_segments().len(), n_tok as usize * K);
    // Every receive row lands on the owner of its expert.
    let split = ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, CARDS as u8)
        .expect("the split builds");
    for card in 0..CARDS {
        for c in p.cells(card) {
            assert_eq!(split.owner(3, c.expert as u32), card as u8);
        }
    }
    // The home walk of every token visits slots 0..K in order.
    for t in 0..n_tok {
        let walk = p.token_walk(t);
        assert_eq!(walk.len(), K);
        for (i, (slot, _, _)) in walk.iter().enumerate() {
            assert_eq!(*slot as usize, i);
        }
    }
}

#[test]
fn p5b_moe_shard_combine_is_bitwise_the_single_card_walk() {
    let n_tok = 1;
    let p = plan(9, n_tok);
    let (picked, wts) = selection(n_tok);
    let mut per_cell: Vec<Vec<Vec<f32>>> = vec![Vec::new(); CARDS as usize];
    for card in 0..CARDS {
        for c in p.cells(card) {
            per_cell[card as usize].push(expert_row(p.hidden(), c.expert as u32));
        }
    }
    let sharded = p.replay_combine(&per_cell).expect("the replay runs");
    let hidden = p.hidden() as usize;
    let mut acc = vec![0f64; hidden];
    for s in 0..K {
        let y = expert_row(p.hidden(), picked[s]);
        for (o, v) in acc.iter_mut().zip(y.iter()) {
            *o += wts[s] as f64 * (*v as f64);
        }
    }
    for (a, b) in sharded[0].iter().zip(acc.iter()) {
        assert_eq!(
            a.to_bits(),
            (*b as f32).to_bits(),
            "the sharded combine must be bitwise the single-card accumulator"
        );
    }
}

#[test]
fn p5b_moe_shard_owned_rows_only() {
    let p = plan(5, CARDS);
    // The host compute is handed exactly the rows whose expert the card owns.
    let per_card = p.selected_experts_per_card();
    assert_eq!(per_card.iter().sum::<u32>(), K as u32 * CARDS);
    for card in 0..CARDS {
        let cells: &[Cell] = p.cells(card);
        for c in cells {
            assert_eq!(c.card, card as u8);
            assert_eq!(
                ExpertSplitPlan::build_uniform(EP8_EXPERTS_PER_LAYER, EP8_LAYERS, CARDS as u8)
                    .expect("split")
                    .owner(5, c.expert as u32),
                card as u8
            );
        }
    }
}

#[test]
fn p5b_moe_shard_line_names_its_scope() {
    let p = plan(3, 1);
    let report = MoeShardReport {
        cards: CARDS,
        layer: 3,
        trunk_layer: 3,
        n_tok: 1,
        cells: p.dispatch_segments().len(),
        recv_rows: p.recv_rows(0),
        sym_vs_d2d_bitwise: Some(true),
        sym_first_diff: None,
        comb_rows: (0..CARDS).map(|c| p.comb_rows(c)).collect(),
        peer: "sym",
        sym_note: None,
        attention_gate_owned: false,
    };
    let line = report.line();
    assert!(line.starts_with("mimo26f-p5b-moe-shard detail="));
    assert!(line.contains("owned_only=yes"), "{line}");
    assert!(line.contains("attention=replicated"), "{line}");
    assert!(line.contains("shared_expert=replicated"), "{line}");
    assert!(!line.contains("<=") && !line.contains(">="), "no threshold: {line}");
    println!("{line}");
}

#[test]
fn p5b_moe_shard_needs_a_card_set() {
    let (picked, wts) = selection(1);
    let err = MoeShardPlan::build(1, 0, 1, &picked, &wts, &[0])
        .expect_err("a single card has nothing to shard");
    assert!(err.to_string().contains("at least two cards"), "{err}");
    // The named card-set refusal the producer uses.
    assert_eq!(REASON_NO_CARDS, "cards-unavailable");
}

/// The GLM-5.3 trunk shape: layers 0..=2 are dense, 3..=77 are routed, which is
/// the schedule `first_k_dense_replace = 3` gives. The MTP head layer is the last
/// routed entry of the plan, so it is the 76th routed layer (ordinal 75).
fn mimo26f_schedule() -> Vec<(u16, bool)> {
    (0..78u16).map(|l| (l, l >= 3)).collect()
}

/// G-P5B-25: the shard branch's entry gate refuses every dense layer by name,
/// before any `model.layers.<l>.mlp.experts.*` name could be built.
///
/// This is the constructive negative for the first eight-card lease: running the
/// sharded step at a dense layer must be a named refusal, never a plan lookup for
/// `experts.*`. `ep8_layer_index` is called by `forward_device.rs`'s
/// `moe_shard_routed_device` before `MoeShardPlan::build` and before the
/// owned-only compute, so a refusal here is a refusal of the whole branch.
#[test]
fn p5b_moe_shard_refuses_dense_layers_before_any_expert_name() {
    let schedule = mimo26f_schedule();
    for dense in [0u16, 1, 2] {
        let err = ep8_layer_index(&schedule, dense)
            .expect_err("a dense layer has no routed-expert plan layer");
        let text = err.to_string();
        assert!(text.contains("dense"), "{text}");
        assert!(text.contains("no EP8 plan layer"), "{text}");
        assert!(
            text.contains(&format!("layer {dense}")),
            "the refusal must name the layer: {text}"
        );
    }
    // A layer that is not in the schedule at all is refused too, never skipped.
    let absent = ep8_layer_index(&schedule, 999).expect_err("absent layers are refused");
    assert!(absent.to_string().contains("not in the trunk schedule"), "{absent}");
}

/// G-P5B-26: the owner/wire plane index is the sparse-layer ordinal, while the
/// expert tensors are read from the checkpoint's own trunk layer.
///
/// Conflating the two is exactly the lease defect: the ordinal of trunk layer 3
/// is 0, and a round that used 0 as the tensor layer asked the load plan for
/// `model.layers.0.mlp.experts.*` on a dense layer.
#[test]
fn p5b_moe_shard_reads_experts_from_the_sparse_trunk_layer() {
    let schedule = mimo26f_schedule();
    assert_eq!(ep8_layer_index(&schedule, 3).expect("first routed layer"), 0);
    assert_eq!(ep8_layer_index(&schedule, 4).expect("second routed layer"), 1);
    assert_eq!(ep8_layer_index(&schedule, 77).expect("last routed layer"), 74);
    let dense: Vec<u16> = schedule
        .iter()
        .filter(|(_, routed)| !*routed)
        .map(|(l, _)| *l)
        .collect();
    assert_eq!(dense, vec![0, 1, 2]);

    let (picked, wts) = selection(1);
    let plan = MoeShardPlan::build(CARDS, 0, 1, &picked, &wts, &[0])
        .expect("the first routed layer routes")
        .with_tensor_layer(3);
    // The owner/wire plane keeps the ordinal; the expert source gets the trunk id.
    assert_eq!(plan.layer(), 0);
    assert_eq!(plan.tensor_layer(), 3);
    assert!(
        !dense.contains(&(plan.tensor_layer() as u16)),
        "the expert lookup must never land on a dense layer"
    );
    let line = MoeShardReport {
        cards: CARDS,
        layer: plan.layer(),
        trunk_layer: plan.tensor_layer(),
        n_tok: 1,
        cells: plan.dispatch_segments().len(),
        recv_rows: plan.recv_rows(0),
        sym_vs_d2d_bitwise: None,
        sym_first_diff: None,
        comb_rows: (0..CARDS).map(|c| plan.comb_rows(c)).collect(),
        peer: "d2d",
        sym_note: None,
        attention_gate_owned: false,
    }
    .line();
    assert!(line.contains("layer=0"), "{line}");
    assert!(line.contains("trunk_layer=3"), "{line}");
}

/// G-P5B-27: `sym_vs_d2d` is a byte comparison, never an assumption.
///
/// The device path only runs on a lease, so this is a source-region gate over the
/// wiring that a lease would otherwise have to catch: the symmetric round must run
/// the per-segment fallback into its own `_d2d` twins (otherwise the comparison
/// reads uninitialised memory and every round reports `differ`), it must name the
/// first differing byte, and it must read the expert tensors from the checkpoint
/// trunk layer rather than the EP8 ordinal.
#[test]
fn p5b_moe_shard_compares_sym_against_a_populated_fallback() {
    let src = include_str!("../src/ep8_moe.rs");
    let start = src
        .find("pub fn run(&mut self, compute: &mut dyn CardExpertCompute)")
        .expect("MoeShardDevice::run must exist");
    let rest = &src[start..];
    let end = rest
        .find("pub fn read_comb_rows(")
        .unwrap_or(rest.len());
    let body = &rest[..end];
    assert!(
        body.contains("self.copy_per_segment(false)?"),
        "the fallback dispatch must populate its own twin on the symmetric path"
    );
    assert!(
        body.contains("self.copy_per_segment(true)?"),
        "the fallback combine must populate its own twin on the symmetric path"
    );
    assert!(
        body.contains("first_byte_diff("),
        "a disagreement must be located by a byte comparison"
    );
    assert!(
        body.contains("plan.tensor_layer(),"),
        "the owned-only compute must read the checkpoint trunk layer, not the EP8 ordinal"
    );
    assert!(
        body.contains("fence_sym_launch()"),
        "the per-thread sym launches must be fenced before the per-card streams read them"
    );
}
