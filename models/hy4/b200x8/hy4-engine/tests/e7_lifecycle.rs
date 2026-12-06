//! Lifecycle tests: the lifecycle state machine, the fail-fast refusal matrix and the one narrow
//! dual-track switch (`LoadMode`), plus the evidence-only legacy indexer track.
//!
//! # What each negative proves
//!
//! | row | trigger | test |
//! | -- | -- | -- |
//! | L1 | `forward_decode` before `init_decode` | `forward_before_init_names_the_missing_step` |
//! | L2 | `attach_request` before `init_decode` | `attach_before_init_names_the_missing_step` |
//! | L3 | a second `init_decode` | `second_init_decode_is_refused_by_state` |
//! | L4 | an unattached request (a host decode refusal, re-checked through the lifecycle) | `unattached_request_is_named_with_the_missing_step` |
//! | L5 | detach then forward | `detach_returns_to_decode_ready_and_refuses` |
//! | L6 | MTP tensors absent, speculation asked for | `mtp_tensors_absent_is_named` |
//! | L7 | MTP present, a valid draft depth (now a real path) | `speculation_with_mtp_tensors_present_is_now_a_real_path` |
//! | L8 | `draft_steps == 0` | `zero_draft_steps_is_named` |
//! | L9 | context past the official 1M | `context_beyond_one_million_is_refused` |
//! | L10 | context past the config cap | `context_beyond_the_config_cap_is_refused` |
//! | L11 | the batch/prefill entrance (real path + remaining refusals) | `prefill_batch_runs_and_names_each_request` |
//! | L12 | the device backend | `device_backend_refusal_names_the_remaining_weight_gap` |
//! | L13 | FP8 KV on the device backend (the device pair landed: accepted) | `device_fp8_kv_is_accepted_and_bf16_names_the_widening_gap` |
//! | L14 | the unsupported chat constructs, one lifecycle answer | `chat_constructs_surface_as_one_lifecycle_answer` |
//! | L15 | strict load of a checkpoint with an absent shard | `strict_failure_does_not_fall_through_to_partial` |
//! | L16 | decode on a partial model | `partial_model_refuses_decode_by_name` |
//! | L17 | the legacy indexer track on the normal path | `normal_decode_refuses_the_legacy_indexer_track` |
//! | L18 | a forced new-path failure with the legacy track available | `new_path_failure_does_not_fall_through_to_the_legacy_track` |
//!
//! Host decode tests that already cover a case are cited, not duplicated: the position
//! past the arena is the "beyond the allocated arena" half of L9 and stays in
//! `tests/e2_decode.rs`; the unattached request is mirrored as L4 because the lifecycle
//! now answers it with the state name as well.

mod common;

use common::{
    boot, loaded, well_formed_layer0_inputs, write_checkpoint_with_a_missing_shard, Variant, VOCAB,
};
use hy4_engine::kv::{KvDtype, KvHost};
use hy4_engine::forward;
use hy4_engine::{
    DecodeBackend, IndexerTrack, LifecycleState, LoadMode, Model, MAX_CONTEXT_TOKENS,
};
use serde_json::json;

/// The failure text of a call that must be an error.
fn err_text<T: std::fmt::Debug>(result: hy4_engine::Result<T>) -> String {
    match result {
        Ok(v) => panic!("expected an error, got Ok({v:?})"),
        Err(e) => format!("{e}"),
    }
}

// ---------------------------------------------------------------------------
// L1-L5: the state machine
// ---------------------------------------------------------------------------

#[test]
fn lifecycle_states_advance_only_in_order() {
    let (_dir, mut model) = loaded("states", Variant::Ok);
    assert_eq!(model.lifecycle_state(), LifecycleState::WeightsLoaded);

    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg, 2).unwrap();
    model.init_decode(kv).unwrap();
    assert_eq!(model.lifecycle_state(), LifecycleState::DecodeReady);

    let req = model.attach_request(vec![0, 1]).unwrap();
    assert_eq!(model.lifecycle_state(), LifecycleState::RequestAttached);

    let table = model.detach_request(req).unwrap();
    assert_eq!(table, vec![0, 1]);
    assert_eq!(model.lifecycle_state(), LifecycleState::DecodeReady);

    eprintln!(
        "hy4-e7-lifecycle OK detail=WeightsLoaded->DecodeReady->RequestAttached->DecodeReady"
    );
}

#[test]
fn forward_before_init_names_the_missing_step() {
    let (_dir, mut model) = loaded("forward-before-init", Variant::Ok);
    let text = err_text(model.forward_decode(0, 1, 0));
    assert!(
        text.contains("WeightsLoaded") && text.contains("Model::init_decode"),
        "L1 must name the state and the missing step: {text}"
    );
}

#[test]
fn attach_before_init_names_the_missing_step() {
    let (_dir, mut model) = loaded("attach-before-init", Variant::Ok);
    let text = err_text(model.attach_request(vec![0, 1]));
    assert!(
        text.contains("WeightsLoaded") && text.contains("Model::init_decode"),
        "L2 must name the state and the missing step: {text}"
    );
}

#[test]
fn second_init_decode_is_refused_by_state() {
    let (_dir, mut model) = loaded("second-init", Variant::Ok);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg.clone(), 2).unwrap();
    model.init_decode(kv).unwrap();
    let kv2 = KvHost::with_blocks(cfg, 2).unwrap();
    let text = err_text(model.init_decode(kv2));
    assert!(
        text.contains("DecodeReady") && text.contains("init_decode"),
        "L3 must name the state and the refused step: {text}"
    );
    assert_eq!(
        model.lifecycle_state(),
        LifecycleState::DecodeReady,
        "a refused second init_decode must not move the state"
    );
}

#[test]
fn unattached_request_is_named_with_the_missing_step() {
    // The host decode unattached-request case, re-checked here because the lifecycle now
    // answers it with the state name as well as the request id and the remedy.
    let (_dir, mut model) = loaded("unattached", Variant::Ok);
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg, 2).unwrap();
    model.init_decode(kv).unwrap();
    let text = err_text(model.forward_decode(9, 1, 0));
    assert!(
        text.contains("request 9") && text.contains("DecodeReady") && text.contains("attach_request"),
        "L4 must name the request, the state and the missing step: {text}"
    );
}

#[test]
fn detach_returns_to_decode_ready_and_refuses() {
    let (_dir, mut model) = loaded("detach", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    model.detach_request(req).unwrap();
    assert_eq!(model.lifecycle_state(), LifecycleState::DecodeReady);
    let text = err_text(model.forward_decode(req, 1, 0));
    assert!(
        text.contains("request 0") && text.contains("attach_request"),
        "L5 must name the detached request and the missing step: {text}"
    );
}

// ---------------------------------------------------------------------------
// L6-L8: MTP / speculative decoding
// ---------------------------------------------------------------------------

#[test]
fn mtp_tensors_absent_is_named() {
    let (_dir, mut model) = loaded("mtp-absent", Variant::Ok);
    assert!(!model.has_mtp_tensors(), "the fixture carries no head layer");
    let text = err_text(model.request_speculative(1));
    assert!(
        text.contains("MTP") && text.contains("absent") && text.contains("model.layers.2"),
        "L6 must name MTP, the absence and the head layer: {text}"
    );
}

#[test]
fn speculation_with_mtp_tensors_present_is_now_a_real_path() {
    let (_dir, mut model) = loaded("mtp-present", Variant::MtpArtifacts);
    assert!(
        model.has_mtp_tensors(),
        "the fixture must make the MTP-present branch reachable"
    );
    // L7 retired (E5): a valid draft depth on a checkpoint that carries MTP tensors is
    // accepted and recorded, not refused with "E5 not implemented".
    let cfg = model
        .request_speculative(4)
        .expect("L7 retired: MTP present must accept the request");
    assert_eq!((cfg.draft_steps, cfg.draft_tokens), (4, 5));
    assert_eq!(model.speculative_config(), Some(cfg));
}

#[test]
fn zero_draft_steps_is_named() {
    let (_dir, mut model) = loaded("mtp-zero", Variant::Ok);
    let text = err_text(model.request_speculative(0));
    assert!(
        text.contains("draft_steps") && text.contains(">= 1"),
        "L8 must refuse 0 rather than treating it as the plain path: {text}"
    );
}

// ---------------------------------------------------------------------------
// L9-L10: context length
// ---------------------------------------------------------------------------

#[test]
fn context_beyond_one_million_is_refused() {
    let (_dir, model) = loaded("ctx-1m", Variant::Ok);
    let text = err_text(model.kv_config(
        KvDtype::Bf16,
        MAX_CONTEXT_TOKENS + 1,
        forward::E2_BLOCK_TOKENS,
    ));
    assert!(
        text.contains("1048576") && text.contains("1M"),
        "L9 must name the 1M contract ceiling: {text}"
    );
    assert_eq!(MAX_CONTEXT_TOKENS, 1_048_576);
}

#[test]
fn context_beyond_the_config_cap_is_refused() {
    let (_dir, model) = loaded("ctx-cap", Variant::Ok);
    let text = err_text(model.kv_config(KvDtype::Bf16, 4097, forward::E2_BLOCK_TOKENS));
    assert!(
        text.contains("max_position_embeddings 4096"),
        "L10 must name the config cap: {text}"
    );
}

// ---------------------------------------------------------------------------
// L11: batch / prefill (the entrance is a real path, and the refusals that
// remain are the ones that genuinely cannot run)
// ---------------------------------------------------------------------------

/// The batch path retired the `S > 1` refusal. L11 now pins what the batch entrance does: it runs a real
/// ragged batch, `S == 1` is still exactly the decode step, and every request of the batch
/// walks the same lifecycle check (an unattached one is named, never silently skipped).
#[test]
fn prefill_batch_runs_and_names_each_request() {
    let (_dir, mut model) = loaded("prefill", Variant::Ok);
    // Two requests, two blocks each, so a real B=2 batch has both attached.
    let cfg = model
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg, 4).unwrap();
    model.init_decode(kv).unwrap();
    let req = model.attach_request(vec![0, 1]).expect("attach 0");
    let req2 = model.attach_request(vec![2, 3]).expect("attach 1");

    // The empty shapes keep their named refusals.
    let empty = err_text(model.forward_prefill(&[]));
    assert!(empty.contains("S=0"), "an empty batch must name S=0: {empty}");
    let empty_tokens = err_text(model.forward_prefill(&[forward::PrefillSeq {
        request: req,
        tokens: &[],
        pos: 0,
    }]));
    assert!(
        empty_tokens.contains("S=0"),
        "an empty sequence must name S=0: {empty_tokens}"
    );

    // One token is exactly the decode step, which is not a degradation.
    let one = model
        .forward_prefill(&[forward::PrefillSeq {
            request: req,
            tokens: &[3],
            pos: 0,
        }])
        .expect("S=1 decode");
    assert_eq!(one.len(), 1);
    assert_eq!(one[0].len(), VOCAB as usize);

    // A ragged B=2 batch over two requests really runs and returns one logits vector per
    // sequence.
    let batch = model
        .forward_prefill(&[
            forward::PrefillSeq {
                request: req,
                tokens: &[4, 5],
                pos: 1,
            },
            forward::PrefillSeq {
                request: req2,
                tokens: &[6],
                pos: 0,
            },
        ])
        .expect("the B=2 batch must run");
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|l| l.len() == VOCAB as usize));

    eprintln!(
        "hy4-e7-prefill OK detail=B=2 S=3 lens=[2,1] reqs=[{req},{req2}]"
    );

    // An unattached request anywhere in the batch is named (per-request check).
    let err = err_text(model.forward_prefill(&[
        forward::PrefillSeq {
            request: req,
            tokens: &[4, 5],
            pos: 0,
        },
        forward::PrefillSeq {
            request: 9,
            tokens: &[6],
            pos: 0,
        },
    ]));
    assert!(
        err.contains("request 9") && err.contains("attach_request"),
        "L11 must name the unattached request of the batch: {err}"
    );
}

// ---------------------------------------------------------------------------
// L12-L13: the device backend and FP8 KV on it
// ---------------------------------------------------------------------------

#[test]
fn device_backend_refusal_names_the_remaining_weight_gap() {
    let (_dir, mut model) = loaded("backend", Variant::Ok);
    assert_eq!(model.decode_backend(), DecodeBackend::Host);
    let text = err_text(model.select_decode_backend(DecodeBackend::Device));
    assert!(
        text.contains("device") && text.contains("weight") && text.contains("E4"),
        "L12 must name the device backend, the remaining weight-residency gap and E4: {text}"
    );
    assert!(
        !text.contains("do not exist"),
        "L12 must not claim the device decode kernels are missing: they have landed: {text}"
    );
    assert_eq!(
        model.decode_backend(),
        DecodeBackend::Host,
        "a refused backend selection must leave the host backend selected"
    );
    model.select_decode_backend(DecodeBackend::Host).unwrap();
}

#[test]
fn device_fp8_kv_is_accepted_and_bf16_names_the_widening_gap() {
    let (_dir, model) = loaded("fp8-device", Variant::Ok);
    assert!(
        model
            .check_kv_dtype_on_backend(KvDtype::Fp8E4M3, DecodeBackend::Host)
            .is_ok(),
        "the host FP8 path must stay usable"
    );
    assert!(
        model
            .check_kv_dtype_on_backend(KvDtype::Fp8E4M3, DecodeBackend::Device)
            .is_ok(),
        "E4 landed the device NoPE producer/consumer pair, so FP8 KV on the device is accepted"
    );
    let text = err_text(model.check_kv_dtype_on_backend(KvDtype::Bf16, DecodeBackend::Device));
    assert!(
        text.contains("bf16") && text.contains("widening"),
        "L13 must name bf16 and the missing widening entry as the genuine remaining gap: {text}"
    );
}

// ---------------------------------------------------------------------------
// L14: the chat refusals, one lifecycle answer
// ---------------------------------------------------------------------------

#[test]
fn chat_constructs_surface_as_one_lifecycle_answer() {
    let (_dir, model) = loaded("chat", Variant::Ok);
    let cases: [(&str, serde_json::Value, &str); 4] = [
        (
            "tools",
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f"}}]
            }),
            "'tools' list",
        ),
        (
            "tool_role",
            json!({"messages": [{"role": "tool", "content": "result"}]}),
            "role 'tool'",
        ),
        (
            "tool_calls",
            json!({
                "messages": [{
                    "role": "assistant",
                    "content": "x",
                    "tool_calls": [{"id": "1", "type": "function"}]
                }]
            }),
            "tool_calls",
        ),
        (
            "multipart",
            json!({
                "messages": [{
                    "role": "user",
                    "content": [{"type": "text", "text": "hi"}]
                }]
            }),
            "list of 1 part(s)",
        ),
    ];
    for (name, request, needle) in cases {
        let text = err_text(model.render_chat(&request));
        assert!(
            text.contains(needle),
            "L14 ({name}) must name {needle:?}: {text}"
        );
        eprintln!("hy4-e7-chat-refusal OK detail={name} names={needle:?}");
    }
    // The supported subset still renders.
    let rendered = model
        .render_chat(&json!({"messages": [{"role": "user", "content": "hi"}]}))
        .expect("the text subset must render");
    assert!(rendered.starts_with("[gMASK]<sop>"), "{rendered}");
}

// ---------------------------------------------------------------------------
// L15-L16: the dual-track load switch
// ---------------------------------------------------------------------------

#[test]
fn load_switch_defaults_to_strict() {
    assert_eq!(LoadMode::default(), LoadMode::Strict);
    let (_dir, model) = loaded("load-default", Variant::Ok);
    assert_eq!(model.load_mode(), LoadMode::Strict);
    assert!(model.is_complete());
    assert!(model.missing_shards().is_empty());
}

#[test]
fn strict_failure_does_not_fall_through_to_partial() {
    // The new path (strict) is asked to load a checkpoint whose index references a shard
    // that is not on disk. It must error; a fallback that quietly loaded the partial plan
    // would be the E-R7 defect.
    let dir = write_checkpoint_with_a_missing_shard("strict-fail");
    let text = err_text(Model::try_load(dir.to_str().unwrap()));
    assert!(
        text.contains(common::SHARD_2) && text.contains("absent"),
        "L15 must name the absent shard: {text}"
    );
    eprintln!("hy4-e7-load-switch OK detail=strict refused the absent shard");

    // The legacy path is an explicit opt-in, and it records the incompleteness instead of
    // hiding it.
    let partial = Model::try_load_with_mode(dir.to_str().unwrap(), LoadMode::AllowPartial)
        .expect("the explicit partial mode must load what is on disk");
    assert_eq!(partial.load_mode(), LoadMode::AllowPartial);
    assert!(!partial.is_complete());
    assert_eq!(
        partial.missing_shards().to_vec(),
        vec![common::SHARD_2.to_string()]
    );
    assert_eq!(LoadMode::default(), LoadMode::Strict, "default must stay strict");
}

#[test]
fn partial_model_refuses_decode_by_name() {
    let dir = write_checkpoint_with_a_missing_shard("partial-decode");
    let mut partial = Model::try_load_with_mode(dir.to_str().unwrap(), LoadMode::AllowPartial)
        .expect("partial mode must load");
    let cfg = partial
        .kv_config(KvDtype::Bf16, 256, forward::E2_BLOCK_TOKENS)
        .unwrap();
    let kv = KvHost::with_blocks(cfg, 2).unwrap();
    let text = err_text(partial.init_decode(kv));
    assert!(
        text.contains("AllowPartial") && text.contains(common::SHARD_2),
        "L16 must name the partial mode and the absent shard: {text}"
    );
    assert_eq!(
        partial.lifecycle_state(),
        LifecycleState::WeightsLoaded,
        "a refused partial decode must not move the state"
    );
}

// ---------------------------------------------------------------------------
// L17-L18: the legacy indexer track
// ---------------------------------------------------------------------------

#[test]
fn indexer_track_defaults_to_the_new_path() {
    assert_eq!(IndexerTrack::default(), IndexerTrack::RopeApplied);
    let (_dir, model) = loaded("track-default", Variant::Ok);
    assert_eq!(model.indexer_track(), IndexerTrack::RopeApplied);
}

#[test]
fn normal_decode_refuses_the_legacy_indexer_track() {
    let (_dir, mut model) = loaded("track-refuse", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    model.select_indexer_track(IndexerTrack::LegacyFusedNoRope);
    assert_eq!(model.indexer_track(), IndexerTrack::LegacyFusedNoRope);
    let text = err_text(model.forward_decode(req, 1, 0));
    assert!(
        text.contains("LegacyFusedNoRope") && text.contains("evidence"),
        "L17 must refuse the legacy track on the normal path and name the evidence entrance: {text}"
    );
    // The switch is usable and the default is the new path, but the normal path never
    // silently takes the legacy entry.
    model.select_indexer_track(IndexerTrack::RopeApplied);
    model
        .forward_decode(req, 1, 0)
        .expect("the new path must run again once the new track is selected");
}

/// The positions 1..=31 are scanned for the first one where the two tracks select differently,
/// rather than one fixed position: which position does depends on the fixture's values in the
/// rotated half. Position 7 did while the rotated half was the stored dims 0..64 of each head;
/// the loader now serves each head with the checkpoint's RoPE half (stored dims 64..128) first,
/// and with those values both tracks select the same set at position 7.
#[test]
fn legacy_indexer_evidence_is_annotated_not_equivalent() {
    const SCAN: u32 = 31;
    let arm = |tag: &str, track: IndexerTrack| -> Vec<hy4_engine::IndexerEvidence> {
        let (dir, mut m) = loaded(tag, Variant::Ok);
        let _ = dir;
        let req = boot(&mut m, 256, 2);
        m.select_indexer_track(track);
        let (h1, q_resid) = well_formed_layer0_inputs(&m);
        (0..=SCAN)
            .map(|p| {
                m.indexer_topk_for_evidence(0, req, p, &h1, &q_resid)
                    .unwrap_or_else(|e| panic!("arm {tag} at pos {p}: {e}"))
            })
            .collect()
    };
    let with_all = arm("evidence-with", IndexerTrack::RopeApplied);
    let without_all = arm("evidence-without", IndexerTrack::LegacyFusedNoRope);
    for (with, without) in with_all.iter().zip(&without_all) {
        assert!(with.equivalent_to_engine);
        assert!(!without.equivalent_to_engine);
        assert_eq!(with.track, IndexerTrack::RopeApplied);
        assert_eq!(without.track, IndexerTrack::LegacyFusedNoRope);
    }
    let pos = (1..=SCAN as usize)
        .find(|&p| with_all[p].indices != without_all[p].indices)
        .unwrap_or_else(|| {
            panic!(
                "the legacy track must be observably the no-rope set at some position in \
                 1..={SCAN}; otherwise the annotation is meaningless"
            )
        });
    let (with, without) = (&with_all[pos], &without_all[pos]);
    eprintln!(
        "hy4-e7-indexer-track OK detail=pos={pos} with={:?} without={:?}",
        with.indices, without.indices
    );
}

#[test]
fn new_path_failure_does_not_fall_through_to_the_legacy_track() {
    // Force the new path to fail (the fixture is missing `indexer.wk.weight`) and assert
    // the call errors. There is no branch in `indexer_topk_for_evidence` that retries the
    // legacy entry, so a failure can never quietly turn into a legacy success.
    let (_dir, mut model) = loaded("no-fallback", Variant::NoIndexerWk);
    let req = boot(&mut model, 256, 2);
    let (h1, q_resid) = well_formed_layer0_inputs(&model);

    let new_text = err_text(model.indexer_topk_for_evidence(0, req, 0, &h1, &q_resid));
    assert!(
        new_text.contains("indexer.wk.weight"),
        "L18 must name the missing tensor the new path failed on: {new_text}"
    );

    model.select_indexer_track(IndexerTrack::LegacyFusedNoRope);
    let legacy_text = err_text(model.indexer_topk_for_evidence(0, req, 0, &h1, &q_resid));
    assert!(
        legacy_text.contains("indexer.wk.weight"),
        "L18: even the explicit legacy arm must not paper over the failure: {legacy_text}"
    );

    // And the normal decode entrance does not quietly succeed via the legacy track either.
    let normal_text = err_text(model.forward_decode(req, 1, 0));
    assert!(
        normal_text.contains("LegacyFusedNoRope") || normal_text.contains("indexer.wk.weight"),
        "L18: the normal path must error, never fall through: {normal_text}"
    );

    // A second fixture without the injection proves the new path is the one that works.
    let (_dir2, mut ok) = loaded("no-fallback-ok", Variant::Ok);
    let ok_req = boot(&mut ok, 256, 2);
    let (ok_h1, ok_q_resid) = well_formed_layer0_inputs(&ok);
    let evidence = ok
        .indexer_topk_for_evidence(0, ok_req, 0, &ok_h1, &ok_q_resid)
        .expect("the new path must succeed on a well-formed checkpoint");
    assert!(evidence.equivalent_to_engine);
}
