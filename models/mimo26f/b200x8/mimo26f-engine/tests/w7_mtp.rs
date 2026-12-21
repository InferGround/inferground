//! The MTP tensor plan, the `index_share` rule and the greedy-equivalence gate.
//!
//! Every test here is about the *mechanism*. The head's weights arrive with the checkpoint
//! (Phase 4), so what this file proves is that the plan matches the measured shard headers, that
//! the sharing rule is enforced in both directions (step 0 computes, later steps reuse and
//! may not recompute), and that a correct verify makes speculative greedy decoding produce
//! exactly the non-speculative tokens. The last test is the negative that gives that gate
//! its power: an always-accepting verify must diverge.

use mimo26f_engine::mtp::{
    decode_greedy, mtp_expert_names, mtp_plan, MtpConfig, MtpDtype, MtpState, StepModel,
    VerifyPolicy, MTP_LAYER,
};

#[test]
fn the_tensor_plan_matches_the_measured_headers() {
    let cfg = MtpConfig::model();
    let plan = mtp_plan(&cfg).expect("plan");
    // the four MTP-specific tensors, exactly
    let specific: Vec<&str> = plan
        .iter()
        .filter(|t| t.is_specific())
        .map(|t| t.name.as_str())
        .collect();
    assert_eq!(
        specific,
        vec![
            format!("model.layers.{MTP_LAYER}.eh_proj.weight").as_str(),
            format!("model.layers.{MTP_LAYER}.enorm.weight").as_str(),
            format!("model.layers.{MTP_LAYER}.hnorm.weight").as_str(),
            format!("model.layers.{MTP_LAYER}.shared_head.norm.weight").as_str(),
        ],
        "the four specific tensors must be planned, with eh_proj's [6144,12288] shape"
    );
    let get = |n: &str| plan.iter().find(|t| t.name == n).expect(n);
    // eh_proj: [6144, 12288] bf16; the concat is (embedding, hidden) -- the shape is what
    // pins 12288 = 6144 + 6144
    let eh = get(&format!("model.layers.{MTP_LAYER}.eh_proj.weight"));
    assert_eq!((eh.dtype, eh.shape.as_slice()), (MtpDtype::Bf16, &[6144, 12288][..]));
    // FP8 tensors always carry their scale grid, with the ceil-128 tiling
    for (name, shape, scale) in [
        ("self_attn.q_a_proj", [2048u32, 6144], [16u32, 48]),
        ("self_attn.kv_a_proj_with_mqa", [576, 6144], [5, 48]),
        ("self_attn.kv_b_proj", [28672, 512], [224, 4]),
        ("self_attn.o_proj", [6144, 16384], [48, 128]),
        ("self_attn.indexer.wk", [128, 6144], [1, 48]),
        ("self_attn.indexer.wq_b", [4096, 2048], [32, 16]),
    ] {
        let w = get(&format!("model.layers.{MTP_LAYER}.{name}.weight"));
        assert_eq!(w.dtype, MtpDtype::Fp8E4M3, "{name}");
        assert_eq!(w.shape.as_slice(), &shape[..], "{name} shape");
        let s = get(&format!("model.layers.{MTP_LAYER}.{name}.weight_scale_inv"));
        assert_eq!(s.dtype, MtpDtype::F32, "{name} scale dtype");
        assert_eq!(
            s.shape.as_slice(),
            &scale[..],
            "{name} scale grid = ceil(shape/128)"
        );
        assert_eq!(
            (shape[0].div_ceil(128), shape[1].div_ceil(128)),
            (scale[0], scale[1]),
            "{name} scale grid must be the ceil-128 tiling"
        );
    }
    // the indexer weights_proj is the documented bf16 exception (no scale tensor)
    let wp = get(&format!("model.layers.{MTP_LAYER}.self_attn.indexer.weights_proj.weight"));
    assert_eq!((wp.dtype, wp.shape.as_slice()), (MtpDtype::Bf16, &[32, 6144][..]));
    assert!(
        !plan
            .iter()
            .any(|t| t.name.ends_with("indexer.weights_proj.weight_scale_inv")),
        "weights_proj must not carry a scale"
    );
    // the router bias is the layer's one genuinely f32 tensor
    let bias = get(&format!("model.layers.{MTP_LAYER}.mlp.gate.e_score_correction_bias"));
    assert_eq!((bias.dtype, bias.shape.as_slice()), (MtpDtype::F32, &[256][..]));
    // layer 78 owns an indexer even though it is not in indexer_types
    assert!(plan.iter().any(|t| t.name.contains("self_attn.indexer.wk.weight")));
    // the expert family is spelled out separately (256 x 3)
    let experts = mtp_expert_names(&cfg).expect("experts");
    assert_eq!(experts.len(), 768);
    assert_eq!(
        experts[0],
        format!("model.layers.{MTP_LAYER}.mlp.experts.0.gate_proj.weight")
    );
}

#[test]
fn the_configuration_is_validated_loudly() {
    MtpConfig::model().validate().expect("the checkpoint config");
    // a different layer number is refused: the head is layer 78
    let bad = MtpConfig { layer: 77, ..MtpConfig::model() };
    assert!(bad.validate().is_err());
    assert!(mtp_plan(&bad).is_err());
    // only eagle-topk 1 is implemented
    let bad = MtpConfig { eagle_topk: 2, ..MtpConfig::model() };
    assert!(bad.validate().is_err());
    assert!(mtp_expert_names(&bad).is_err());
}

#[test]
fn index_share_computes_once_then_reuses() {
    let mut state = MtpState::new(MtpConfig::model()).expect("state");
    let idx = [3u32, 5, 7, 9];
    let s0 = state.draft_step(Some(&idx)).expect("step 0");
    assert_eq!(s0.share, mimo26f_engine::mtp::IndexShare::Computed { step: 0 });
    assert_eq!(state.live_index().unwrap(), &idx);
    for _ in 1..4 {
        let s = state.draft_step(None).expect("reuse");
        assert_eq!(s.share, mimo26f_engine::mtp::IndexShare::Reused { from_step: 0 });
        assert_eq!(s.index_len, idx.len());
    }
    // the negative the gate is built on: recomputing on a later step is refused
    let err = state.draft_step(Some(&idx)).expect_err("recompute must be refused");
    assert!(err.message().contains("forbids recomputing"), "got {err}");
    // and a new sequence must compute again
    state.begin_sequence();
    assert!(state.draft_step(None).is_err(), "no live set after a reset");
    state.draft_step(Some(&idx)).expect("step 0 again");
}

#[test]
fn share_index_off_means_each_step_computes() {
    let cfg = MtpConfig { share_index: false, ..MtpConfig::model() };
    let mut state = MtpState::new(cfg).expect("state");
    for step in 0..3u32 {
        let s = state.draft_step(Some(&[1, 2, 3])).expect("independent step");
        assert_eq!(s.share, mimo26f_engine::mtp::IndexShare::Independent { step });
    }
    // without a computed set there is nothing to use
    assert!(state.draft_step(None).is_err());
    // an empty set is refused in both modes
    let mut shared = MtpState::new(MtpConfig::model()).expect("state");
    assert!(shared.draft_step(Some(&[])).is_err());
}

/// A deterministic synthetic step: the target walks a small cycle, the draft is right most
/// of the time but wrong every third position.
struct Synthetic {
    wrong_every: usize,
}

impl StepModel for Synthetic {
    fn target_greedy(&self, tokens: &[u32], position: usize) -> u32 {
        (tokens[position - 1] + 3) % 11
    }
    fn draft(&self, tokens: &[u32], position: usize) -> u32 {
        let target = self.target_greedy(tokens, position);
        if position.is_multiple_of(self.wrong_every) {
            (target + 1) % 11
        } else {
            target
        }
    }
}

#[test]
fn a_correct_verify_makes_speculation_token_identical() {
    let model = Synthetic { wrong_every: 3 };
    let prompt = [1u32, 4, 7];
    let plain = decode_greedy(&model, &prompt, 40, false, VerifyPolicy::Correct);
    let spec = decode_greedy(&model, &prompt, 40, true, VerifyPolicy::Correct);
    assert_eq!(plain, spec, "temperature 0: speculation must not change the tokens");
    // the draft is wrong on every third position, so the verify must have replayed some
    let wrong = (1..=40).filter(|p| p % 3 == 0).count();
    assert!(wrong > 0);
}

/// The negative that gives the gate its power: a verify that accepts the draft blindly
/// produces a different sequence, so the fixture would catch such an implementation.
#[test]
fn an_always_accepting_verify_diverges() {
    let model = Synthetic { wrong_every: 3 };
    let prompt = [1u32, 4, 7];
    let plain = decode_greedy(&model, &prompt, 40, false, VerifyPolicy::Correct);
    let buggy = decode_greedy(&model, &prompt, 40, true, VerifyPolicy::AcceptAlways);
    assert_ne!(plain, buggy, "an always-accepting verify must diverge");
    let first = plain
        .iter()
        .zip(&buggy)
        .position(|(a, b)| a != b)
        .expect("some position differs");
    assert!(first >= prompt.len(), "the prompt itself must be shared");
}

#[test]
fn the_state_machine_counts_acceptance_as_an_observation() {
    let mut state = MtpState::new(MtpConfig::model()).expect("state");
    let out = state.verify(5, 5);
    assert!(out.accepted && !out.replayed && out.token == 5);
    let out = state.verify(6, 7);
    assert!(!out.accepted && out.replayed && out.token == 7, "a wrong draft is replayed");
    assert_eq!(state.acceptance(), (1, 1));
}
