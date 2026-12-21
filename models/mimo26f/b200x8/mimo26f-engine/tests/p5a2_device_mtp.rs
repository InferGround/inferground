//! Sandbox gates for the device-side MTP draft step.
//!
//! | gate | test |
//! | -- | -- |
//! | G-P5A2-7 draft slots come from the target request's block table | `p5a2_draft_slots_come_from_the_target_requests_block_table` |
//! | G-P5A2-8 rejected draft tokens never write KV | `p5a2_rejected_draft_tokens_never_write_kv` |
//! | G-P5A2-14 device MTP weights come from the residency plan | `p5a2_device_mtp_weights_come_from_the_residency_plan` |
//!
//! Every gate carries an executable in-test negative: a private (draft-owned) block
//! table, a same-request duplicate physical block, a refused token pushed into the
//! write entry, a slot outside the target request's owned blocks, a plan missing an
//! MTP artifact, a slot that is not in the plan, and a hand-built (private-buffer)
//! slot set that the plan check refuses. The byte-level leg uses the real host twin
//! arena (`KvHost`), whose block table is the same `KvTables` the slot accounting
//! snapshots, so "a refused token wrote nothing" is judged on bytes, never on a text
//! proxy.
//!
//! The device operator leg itself needs a GPU and is the lease gate G-P5A2-10; nothing
//! here claims it ran.
//!
//! Fixture note (spec arithmetic, recorded because it is binding but not literally
//! consistent): spec G-P5A2-7 pairs the table `[3,1,7,2]` with the expected vector
//! `[384,511,256,383]`. The spec's own formula `physical * block_tokens + pos %
//! block_tokens` over `[3,1,7,2]` gives `[384,511,128,255]` (logical block 1 maps to
//! physical 1), while `[384,511,256,383]` is the formula's result for logical block 1
//! mapping to physical 2, i.e. the four-distinct-block table `[3,2,7,1]`. This gate
//! uses `[3,2,7,1]` so the binding expected literal is arithmetically true, and it
//! pins `[384,511,128,255]` for the spec's stated table in the second assertion, so the
//! formula is judged either way.

use mimo26f_engine::kv::{KvConfig, KvDtype, KvHost};
use mimo26f_engine::mtp::{mtp_plan, MtpConfig};
use mimo26f_engine::mtp_device::{
    check_chain_kernel, check_op_order, draft_identity, plan_iteration, resolve_draft_write,
    run_draft_iteration, write_draft_token, DeviceDraftWeights, DraftChainOp, DraftChainPlan,
    DraftDecision, DraftSlotPlan, DraftSlots, HostDraftSink, PADDING_SLOT_ID, MTP_DRAFT_CHAIN,
};
use mimo26f_engine::resident::{ResidencyPlan, TensorSlot, WeightArena};
use mimo26f_engine::weights::{
    Dtype, LoadPlan, MtpKind, NormKind, PlanCounters, PlanEntry, TensorRole,
};
use mimo26f_kernels::kv_dev::{KvGeometry, KvTables};
use mimo26f_kernels::DeviceBuf;

const LAYERS: u32 = 4;
const FULL_LAYERS: [u16; 2] = [1, 3];
const BLOCK_TOKENS: u32 = 128;
const MAX_TOKENS: u32 = 512;
const STRIDE: u32 = 4;
const BLOCKS: u32 = 8;

fn kv_cfg() -> KvConfig {
    KvConfig {
        layers: LAYERS,
        full_layers: FULL_LAYERS.to_vec(),
        block_tokens: BLOCK_TOKENS,
        max_tokens: MAX_TOKENS,
        dtype: KvDtype::Fp8E4M3,
    }
}

fn geom() -> KvGeometry {
    kv_cfg()
        .geometry(BLOCKS, STRIDE)
        .expect("the draft geometry is well formed")
}

/// The three segments of one packed MLA row, all `byte`.
fn pattern(byte: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let dtype = KvDtype::Fp8E4M3;
    (
        vec![byte; dtype.k_pass_bytes() as usize],
        vec![byte; dtype.mla_scale_bytes() as usize],
        vec![byte; dtype.k_rot_bytes() as usize],
    )
}

fn row_is(host: &KvHost, req: u32, pos: u32, byte: u8) -> bool {
    let dtype = KvDtype::Fp8E4M3;
    let mut pass = vec![0u8; dtype.k_pass_bytes() as usize];
    let mut scale = vec![0u8; dtype.mla_scale_bytes() as usize];
    let mut rot = vec![0u8; dtype.k_rot_bytes() as usize];
    host.read_mla(req, 0, pos, &mut pass, &mut scale, &mut rot)
        .expect("mla read");
    pass.iter().chain(&scale).chain(&rot).all(|&b| b == byte)
}

// ---------------------------------------------------------------------------
// G-P5A2-7
// ---------------------------------------------------------------------------

#[test]
fn p5a2_draft_slots_come_from_the_target_requests_block_table() {
    let mut tables = KvTables::new(BLOCKS, STRIDE, BLOCK_TOKENS)
        .expect("block table");
    // Four distinct physical blocks, so the same-request duplicate guard accepts it.
    let req = tables.attach(&[3, 2, 7, 1]).expect("attach the target request");
    let slots = DraftSlots::from_tables(&tables, req, BLOCK_TOKENS).expect("draft slots");

    let positions = [0u32, 127, 128, 255];
    let got: Vec<u32> = positions
        .iter()
        .map(|&p| slots.slot_for(p).expect("slot"))
        .collect();
    // The binding expected vector: physical 3 for logical 0, physical 2 for logical 1.
    assert_eq!(got, vec![384, 511, 256, 383], "draft slots from the target table");

    // The formula judged independently, on the spec's *stated* table [3,1,7,2]: the
    // binding vector above is the same formula with logical 1 -> 2, which is the
    // arithmetic discrepancy the fixture note records.
    let mut stated = KvTables::new(BLOCKS, STRIDE, BLOCK_TOKENS)
        .expect("block table");
    let sreq = stated.attach(&[3, 1, 7, 2]).expect("attach");
    let sslots = DraftSlots::from_tables(&stated, sreq, BLOCK_TOKENS).expect("draft slots");
    let stated_got: Vec<u32> = positions
        .iter()
        .map(|&p| sslots.slot_for(p).expect("slot"))
        .collect();
    assert_eq!(
        stated_got,
        vec![384, 511, 128, 255],
        "the spec's stated table resolves logical 1 -> physical 1"
    );

    // The draft owns no block table of its own.
    assert!(
        slots.draft_owned_blocks().is_empty(),
        "the draft must not carry a private block table"
    );

    // Negative 1: a private (draft-owned) block table yields a different vector. This is
    // the TRT-LLM-style "independent draft KV manager" the spec rejects.
    let mut private = KvTables::new(BLOCKS, STRIDE, BLOCK_TOKENS)
        .expect("block table");
    let preq = private.attach(&[0, 1, 2, 3]).expect("attach");
    let private_slots = DraftSlots::from_tables(&private, preq, BLOCK_TOKENS).expect("slots");
    let private_got: Vec<u32> = positions
        .iter()
        .map(|&p| private_slots.slot_for(p).expect("slot"))
        .collect();
    assert_ne!(
        private_got, got,
        "a private draft block table must not reproduce the target-table slots"
    );

    // Negative 2 (the positive guard): one physical block twice inside one request is
    // refused by the block-table layer, so the legacy fixture cannot be attached.
    let err = tables
        .attach(&[3, 1, 7, 3])
        .expect_err("a duplicate physical block must be refused");
    assert!(
        err.to_string().contains("a request may not map one physical block twice"),
        "the duplicate guard must be named: {err}"
    );

    eprintln!(
        "p5a2-draft-slots OK table=3,2,7,1 positions=0,127,128,255 slots={:?} \
         private_table_owned=no duplicate_block=refused stated_table_formula=384,511,128,255",
        got
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-8
// ---------------------------------------------------------------------------

#[test]
fn p5a2_rejected_draft_tokens_never_write_kv() {
    let cfg = kv_cfg();
    let mut host = KvHost::with_blocks(cfg.clone(), BLOCKS).expect("host arena");
    let req = host.attach_request(vec![3, 2, 7, 1]).expect("attach");
    let block_bytes = cfg.block_bytes() as usize;
    // Pre-fill the target request's blocks with the sentinel 0x3C.
    let sentinel_payloads = vec![vec![0x3Cu8; block_bytes]; STRIDE as usize];
    host.fill_blocks(req, &[0, 1, 2, 3], &sentinel_payloads)
        .expect("fill the target blocks");

    let slots = DraftSlots::from_tables(host.tables(), req, BLOCK_TOKENS).expect("draft slots");
    // One iteration, six draft tokens, exactly two refused. Positions 5 and 7 are the
    // refused tokens' candidate target positions.
    let positions = [4u32, 5, 6, 7, 8, 9];
    let decisions = [
        DraftDecision::Accepted,
        DraftDecision::Refused,
        DraftDecision::Accepted,
        DraftDecision::Refused,
        DraftDecision::Accepted,
        DraftDecision::Accepted,
    ];
    let plan = plan_iteration(&slots, &positions, &decisions).expect("plan");

    // The refused tokens carry the padding sentinel; the accepted slots resolve through
    // the target request's table to a live physical block.
    let refused: Vec<&DraftSlotPlan> = plan
        .iter()
        .filter(|e| e.decision == DraftDecision::Refused)
        .collect();
    assert_eq!(refused.len(), 2, "the fixture must have exactly two refused tokens");
    for entry in &refused {
        assert_eq!(entry.slot, PADDING_SLOT_ID);
    }
    assert_eq!(PADDING_SLOT_ID, u32::MAX);
    for entry in plan.iter().filter(|e| e.decision == DraftDecision::Accepted) {
        assert_ne!(entry.slot, PADDING_SLOT_ID);
        let physical = entry.slot / BLOCK_TOKENS;
        assert!(
            physical < geom().blocks,
            "an accepted slot must name a live physical block: {entry:?}"
        );
    }

    // The refusals happen at the write-path entry, by name, before any byte.
    let (pass, scale, rot) = pattern(0x11);
    for entry in &refused {
        let err = resolve_draft_write(&slots, entry).expect_err("the padding slot is not writable");
        assert!(
            err.message()
                .contains("refused to write KV for slot 4294967295: PADDING_SLOT_ID is not writable"),
            "the entry guard must name the sentinel: {err}"
        );
    }

    // One iteration writes the accepted rows and never reaches a byte for the refused
    // ones (they carry the sentinel, so a caller that tried would be refused).
    let mut sink = HostDraftSink { host: &mut host };
    let report = run_draft_iteration(
        &mut sink, &slots, &plan, 0, &pass, &scale, &rot,
    )
    .expect("draft iteration");
    assert_eq!(report.accepted, 4);
    assert_eq!(report.refused, 2);
    assert_eq!(report.written.len(), 4);

    // The named candidate target rows of the refused tokens are byte-for-byte still the
    // sentinel; the accepted tokens' rows are not.
    for pos in [5u32, 7] {
        assert!(
            row_is(sink.host, req, pos, 0x3C),
            "the refused token at position {pos} must not have written KV"
        );
    }
    for pos in [4u32, 6, 8, 9] {
        assert!(
            !row_is(sink.host, req, pos, 0x3C),
            "the accepted token at position {pos} must have written KV"
        );
    }

    // Negative: a refused token pushed straight into the write entry is refused there.
    let direct = DraftSlotPlan {
        index: 1,
        pos: 5,
        slot: PADDING_SLOT_ID,
        decision: DraftDecision::Refused,
    };
    let err = write_draft_token(&mut sink, &slots, &direct, 0, &pass, &scale, &rot)
        .expect_err("the write entry must refuse the padding slot");
    assert!(
        err.message().contains("PADDING_SLOT_ID is not writable"),
        "got {err}"
    );

    // Negative: a slot the target table does not produce is refused at the same entry.
    let outside = DraftSlotPlan {
        index: 0,
        pos: 4,
        slot: 999_999,
        decision: DraftDecision::Accepted,
    };
    let err = resolve_draft_write(&slots, &outside)
        .expect_err("a slot outside the target's owned blocks must be refused");
    assert!(
        err.message()
            .contains("is outside the target request 0's owned blocks"),
        "got {err}"
    );

    eprintln!(
        "p5a2-device-mtp-reject OK refused=2 written=4 padding_slot={} \
         candidate_rows_unchanged=yes entry_guard=refused outside_owned=refused",
        PADDING_SLOT_ID
    );
}

// ---------------------------------------------------------------------------
// The short block-table decision (step 2 known item)
// ---------------------------------------------------------------------------

#[test]
fn p5a2_a_short_block_table_is_padded_with_the_sentinel() {
    let g = geom();
    // A pool block set is usually shorter than the stride: the row is padded with the
    // sentinel, which is outside every block, so a kernel cannot resolve a stale live
    // block past the request's own table.
    let short = g.padded_table_row(&[3, 2]).expect("short row");
    assert_eq!(short, vec![3, 2, PADDING_SLOT_ID, PADDING_SLOT_ID]);
    assert_eq!(PADDING_SLOT_ID, u32::MAX, "the pad is outside every block");
    for &entry in &short[..2] {
        assert!(entry < g.blocks, "a live entry stays inside the pool");
    }

    let full = g.padded_table_row(&[3, 2, 7, 1]).expect("full row");
    assert_eq!(full, vec![3, 2, 7, 1], "a full row passes through unpadded");

    // Constructive negatives: an empty row, a row longer than the stride, and a live
    // entry out of range are named refusals, never silent truncation or padding.
    assert!(g.padded_table_row(&[]).is_err(), "an empty row must be refused");
    assert!(
        g.padded_table_row(&[0, 1, 2, 3, 4]).is_err(),
        "a row longer than the stride must be refused"
    );
    assert!(
        g.padded_table_row(&[0, 1, 2, g.blocks]).is_err(),
        "an out-of-range live entry must be refused"
    );

    eprintln!(
        "p5a2-kv-short-table OK stride={} short_padded={} pad={} empty=refused long=refused \
         out_of_range=refused",
        g.table_stride,
        short.len(),
        PADDING_SLOT_ID
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-14
// ---------------------------------------------------------------------------

/// A synthetic load plan carrying exactly the four MTP artifacts and two layer-78
/// resident tensors. The byte sizes are synthetic (this gate judges the weight
/// *source*, not the shapes); the names are the measured `mtp_plan` names.
fn mtp_load_plan(drop_one: Option<&str>) -> LoadPlan {
    let mut entries = Vec::new();
    let mut push = |name: &str, role: TensorRole, bytes: u64| {
        entries.push(PlanEntry {
            name: name.to_string(),
            role,
            shard: "model-00001-of-00001.safetensors".to_string(),
            dtype: Dtype::BF16,
            shape: vec![bytes / 2],
            bytes,
            scale: None,
        });
    };
    let head = format!("model.layers.{}", mimo26f_engine::mtp::MTP_LAYER);
    for (suffix, kind) in [
        ("hnorm.weight", MtpKind::Hnorm),
        ("enorm.weight", MtpKind::Enorm),
        ("eh_proj.weight", MtpKind::EhProj),
        ("shared_head.norm.weight", MtpKind::SharedHeadNorm),
    ] {
        let name = format!("{head}.{suffix}");
        if drop_one == Some(name.as_str()) {
            continue;
        }
        push(&name, TensorRole::Bf16MtpArtifact { kind }, 128);
    }
    push(
        &format!("{head}.input_layernorm.weight"),
        TensorRole::Bf16Norm {
            layer: Some(mimo26f_engine::mtp::MTP_LAYER),
            kind: NormKind::Input,
        },
        128,
    );
    push(
        &format!("{head}.post_attention_layernorm.weight"),
        TensorRole::Bf16Norm {
            layer: Some(mimo26f_engine::mtp::MTP_LAYER),
            kind: NormKind::PostAttention,
        },
        128,
    );
    LoadPlan {
        entries,
        counters: PlanCounters::default(),
        missing_shards: Vec::new(),
        total_size: 0,
    }
}

/// Build a plan and an arena that holds its resident slots (no bytes are uploaded: the
/// arena's slot registry is what `check_slot` judges).
fn planned_weights(drop_one: Option<&str>) -> (ResidencyPlan, WeightArena) {
    let plan = ResidencyPlan::build(&mtp_load_plan(drop_one)).expect("residency plan");
    let mut arena =
        WeightArena::attach(DeviceBuf::alloc_pinned(plan.resident_arena_bytes as usize).expect("pinned arena"));
    let slots: Vec<TensorSlot> = plan
        .layers
        .iter()
        .flat_map(|layer| layer.resident.iter().cloned())
        .collect();
    arena.register(slots).expect("register the plan slots");
    (plan, arena)
}

#[test]
fn p5a2_device_mtp_weights_come_from_the_residency_plan() {
    let (plan, arena) = planned_weights(None);
    let weights = DeviceDraftWeights::from_plan(&plan, &arena).expect("weights from the plan");

    // The four artifacts, in `mtp_plan` order, and the head layer's resident slots.
    let expected_artifacts: Vec<String> = mtp_plan(&MtpConfig::model())
        .expect("mtp plan")
        .into_iter()
        .filter(|t| t.is_specific())
        .map(|t| t.name)
        .collect();
    assert_eq!(expected_artifacts.len(), 4);
    let got: Vec<String> = weights
        .artifacts()
        .iter()
        .map(|s| s.name.clone())
        .collect();
    assert_eq!(got, expected_artifacts, "artifact slots must be the mtp_plan artifacts");
    assert!(
        !weights.head_slots().is_empty(),
        "the head layer's resident slots must be part of the source"
    );
    // `weight_source` is exactly the artifacts followed by the head layer, and every
    // slot in it is a plan slot.
    let mut expected_source = weights.artifacts().to_vec();
    expected_source.extend_from_slice(weights.head_slots());
    assert_eq!(weights.weight_source(), expected_source.as_slice());
    assert!(!weights.weight_source().is_empty());
    for slot in weights.weight_source() {
        let planned = plan
            .layers
            .iter()
            .flat_map(|layer| layer.resident.iter())
            .any(|s| s == slot);
        assert!(planned, "every weight source slot must come from the plan: {}", slot.name);
    }
    // The view path is the arena's non-owning view of a planned slot.
    let first = weights.weight_source()[0].clone();
    let view = weights.view(&arena, &first).expect("view");
    assert_eq!(view.bytes(), first.len);

    // Negative 1: a plan missing one MTP artifact must be refused by name, never filled
    // from a private buffer.
    let (broken_plan, broken_arena) = planned_weights(Some("model.layers.78.eh_proj.weight"));
    let err = DeviceDraftWeights::from_plan(&broken_plan, &broken_arena)
        .expect_err("a missing MTP artifact must be refused");
    assert!(
        err.message().contains("model.layers.78.eh_proj.weight"),
        "the refusal must name the missing tensor: {err}"
    );

    // Negative 2: a slot that is not in the plan is refused.
    let unplanned = TensorSlot {
        name: "model.layers.78.self_attn.q_a_proj.weight".to_string(),
        off: 0,
        len: 128,
    };
    let err = weights
        .check_slot(&unplanned)
        .expect_err("a slot outside the plan must be refused");
    assert!(err.message().contains("not a planned MTP slot"), "got {err}");
    assert!(weights.slot_for(&unplanned.name).is_err());

    // Negative 3: a hand-built (private-buffer) slot set is not the plan's slot set, and
    // its slots are refused -- so a bypass of the plan cannot pass the check.
    let private: Vec<TensorSlot> = weights
        .artifacts()
        .iter()
        .map(|s| TensorSlot {
            name: s.name.clone(),
            off: s.off + 4096,
            len: s.len,
        })
        .collect();
    assert_ne!(
        private.as_slice(),
        weights.weight_source(),
        "a private buffer's slots must not equal the plan's source"
    );
    for slot in &private {
        assert!(
            weights.check_slot(slot).is_err(),
            "a private-buffer slot must be refused: {}",
            slot.name
        );
    }

    eprintln!(
        "p5a2-device-mtp-weights OK artifacts=4 head_slots={} source={} plan_only=yes \
         missing_artifact=refused unplanned_slot=refused private_buffer=refused",
        weights.head_slots().len(),
        weights.weight_source().len()
    );
}

// ---------------------------------------------------------------------------
// G-P5A2-16 the head operator chain: frozen op order, kernel reuse, plan binding
// ---------------------------------------------------------------------------

/// The frozen chain's op order and kernel reuse, judged without a GPU.
///
/// The chain is the *contract* the lease leg must execute; this gate refuses a permuted
/// order, a chain of the wrong width and a kernel that is not one of the entries the
/// chain reuses, so "no new kernel" and "the frozen order" are judged rather than
/// assumed.
#[test]
fn p5a2_device_mtp_head_chain_executes_the_frozen_op_order() {
    let plan = DraftChainPlan::surface().expect("the chain surface");
    assert_eq!(
        plan.ops(),
        MTP_DRAFT_CHAIN.as_slice(),
        "the chain must be the frozen op order"
    );
    assert_eq!(plan.ops().len(), 8);
    assert_eq!(plan.kernels().len(), plan.ops().len());
    check_op_order(plan.ops()).expect("the frozen order passes its own check");

    // The four MTP artifacts and the layer-78 block are all on the chain, and every chain
    // tensor is one the measured `mtp_plan` names.
    let measured: Vec<String> = mtp_plan(&MtpConfig::model())
        .expect("mtp plan")
        .into_iter()
        .map(|t| t.name)
        .collect();
    for artifact in ["hnorm.weight", "enorm.weight", "eh_proj.weight", "shared_head.norm.weight"] {
        let full = format!("model.layers.78.{artifact}");
        assert!(
            plan.tensors().iter().any(|t| t == &full),
            "the chain must consume {full}"
        );
    }
    for tensor in plan.tensors() {
        assert!(
            measured.iter().any(|m| m == tensor),
            "every chain tensor must be on the measured mtp_plan: {tensor}"
        );
    }
    // `lm_head` is the trunk head (`shared_head.head` is absent), so the last op consumes
    // no layer-78 tensor.
    assert!(
        DraftChainOp::DraftHead.tensors().is_empty(),
        "the draft head is the trunk lm_head and owns no layer-78 tensor"
    );
    assert_eq!(
        DraftChainOp::Hnorm.kernel(),
        "mimo26f_kernels::norm::rms_norm_device"
    );
    assert_eq!(
        DraftChainOp::EhProj.kernel(),
        "mimo26f_kernels::lm_head::lm_head_gemv_device"
    );
    assert_eq!(
        DraftChainOp::Attention.kernel(),
        "forward_device::EagerForwardDevice::compute_layer"
    );

    // Negative 1: a permuted chain is refused, and the refusal names both ops.
    let mut permuted = MTP_DRAFT_CHAIN.to_vec();
    permuted.swap(2, 3); // eh_proj <-> attention
    let err = check_op_order(&permuted).expect_err("a permuted chain must be refused");
    assert!(
        err.message().contains("attention") && err.message().contains("eh_proj"),
        "the refusal must name the swapped ops: {err}"
    );

    // Negative 2: a dropped op is refused by width before any op runs.
    let short = &MTP_DRAFT_CHAIN[..MTP_DRAFT_CHAIN.len() - 1];
    let err = check_op_order(short).expect_err("a short chain must be refused");
    assert!(err.message().contains("frozen chain has 8"), "got {err}");

    // Negative 3: a kernel outside the reused set is refused -- the chain adds no kernel.
    for op in MTP_DRAFT_CHAIN {
        check_chain_kernel(op.kernel()).expect("every reused kernel is allowed");
    }
    let err = check_chain_kernel("mimo26f_kernels::moe::router")
        .expect_err("a kernel the chain does not reuse must be refused");
    assert!(
        err.message().contains("may only reuse the existing kernels"),
        "got {err}"
    );

    // The surface is the single 33-name constant, and the Moe op
    // carries the six shared-expert names the first version missed.
    assert_eq!(
        plan.line(),
        "ops=hnorm>enorm>eh_proj>attention>indexer>moe>shared_head.norm>lm_head tensors=33 \
         hnorm_eps=1e-5 enorm_eps=1e-5"
    );
    assert_eq!(plan.tensors().len(), mimo26f_engine::mtp::MTP78_NON_ROUTED_TENSORS);
    assert_eq!(plan.tensors().len(), 33);
    assert_eq!(
        DraftChainOp::Moe.tensors().len(),
        9,
        "the Moe op carries 3 + the 6 shared-expert names"
    );
    eprintln!(
        "p5a2-device-mtp-chain OK {} permuted=refused short=refused new_kernel=refused",
        plan.line()
    );
}

/// The chain binds every op to a resident plan slot, and a chain tensor without one is a
/// named refusal -- so the device draft step cannot reach a private buffer.
#[test]
fn p5a2_device_mtp_head_chain_binds_every_op_to_a_resident_slot() {
    // The minimal fixture holds the four artifacts and the two layer-78 norms only: the
    // chain's attention tensor has no resident slot and must be named.
    let (plan, arena) = planned_weights(None);
    let weights = DeviceDraftWeights::from_plan(&plan, &arena).expect("weights from the plan");
    let err = DraftChainPlan::from_weights(&weights)
        .expect_err("a chain tensor without a resident slot must be refused");
    assert!(
        err.message().contains("model.layers.78.self_attn.q_a_proj.weight"),
        "the refusal must name the missing chain tensor: {err}"
    );
    assert!(
        err.message().contains("attention"),
        "the refusal must name the op that needs it: {err}"
    );

    // The chain's reusable surface is still checkable on the same fixture: the failure is
    // the plan binding, not the frozen order.
    check_op_order(&MTP_DRAFT_CHAIN).expect("the frozen order is independent of the weights");

    // Negative: a chain tensor the measured `mtp_plan` does not contain is refused by the
    // surface check. `surface()` is the only builder of that tensor list, so the negative
    // is constructed by asserting that the measured plan is a superset -- a name the plan
    // does not measure cannot enter `DraftChainPlan`.
    let measured: Vec<String> = mtp_plan(&MtpConfig::model())
        .expect("mtp plan")
        .into_iter()
        .map(|t| t.name)
        .collect();
    assert!(
        !measured.iter().any(|m| m == "model.layers.78.shared_head.head.weight"),
        "shared_head.head is absent from the checkpoint; the draft head is the trunk lm_head"
    );

    eprintln!(
        "p5a2-device-mtp-chain-bind OK partial_plan=refused missing_tensor=named \
         frozen_order=ok head_absent=yes"
    );
}

/// The temperature-0 identity criterion as a checked function: equal sequences pass,
/// a divergence reports the exact first index, and an empty sequence is refused rather
/// than reported as a vacuous `identical=yes`.
#[test]
fn p5a2_temperature_zero_draft_identity_is_a_checked_function() {
    let plain = [1u32, 4, 7, 11, 64, 128, 256];
    let same = draft_identity(&plain, &plain).expect("identity of a sequence with itself");
    assert!(same.identical);
    assert_eq!(same.first_diff, None);
    assert_eq!(same.line(), "identical=yes first_diff=none");

    // One wrong draft token: the criterion is false and names the position.
    let mut spec = plain;
    spec[3] = 99;
    let diff = draft_identity(&plain, &spec).expect("identity of a diverging sequence");
    assert!(!diff.identical);
    assert_eq!(diff.first_diff, Some(3));
    assert_eq!(diff.line(), "identical=no first_diff=3");

    // A prefix reports the shorter length as the first divergence.
    let short = draft_identity(&plain, &plain[..5]).expect("identity of a prefix");
    assert!(!short.identical);
    assert_eq!(short.first_diff, Some(5));
    assert_eq!(short.len, plain.len());

    // An empty sequence is a named refusal, never a vacuous pass.
    let err = draft_identity(&[], &[]).expect_err("an empty sequence must be refused");
    assert!(err.message().contains("non-empty token"), "got {err}");

    // Negative: a constant "identical=yes" reporter is caught by the function itself --
    // the differing case above must be false, and this pins the discriminator.
    assert!(
        !draft_identity(&plain, &spec).expect("identity").identical,
        "a differencing pair must never report identical"
    );

    eprintln!(
        "p5a2-device-mtp-identity OK identical=yes first_diff=none diverge_at=3 \
         prefix=yes empty=refused"
    );
}
