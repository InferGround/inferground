//! The multi-step MTP draft loop wired into the engine.
//!
//! The judgement the MTP gate asks for is proved here on the **host** path: at temperature 0
//! the speculative loop emits token for token the non-speculative greedy sequence, because
//! every emitted token is the target's own argmax and a draft is only *chosen* when it equals
//! that argmax. The negatives give the gate its teeth: an always-accepting verify must break
//! token identity; `index_share` off must leave the tokens unchanged while every step reports
//! `Independent`; a draft depth outside the contract and a stale index reused across an
//! iteration boundary must be refused by name; and a checkpoint without MTP tensors must still
//! be refused (the lifecycle refusal matrix).
//!
//! The real MTP head's layer-78 projections need device-resident weights (the E4 `STEP_GAPS`
//! gap), so the head draft is the device leg's job; it is produced by the CLI's
//! `mimo26f-e5-device-mtp` line (device MTP draft step), never by a declared gap here. Accept length is
//! an observation (`gated=no`), never a gate.
//!
//! Host-path named lines (run with `--nocapture`):
//! `mimo26f-e5-identity`, `mimo26f-e5-always-accept`, `mimo26f-e5-index-share`,
//! `mimo26f-e5-ranges`, `mimo26f-e5-mtp-absent`, `mimo26f-e5-l7-real`,
//! `mimo26f-e5-accept-observation`, `mimo26f-e5-mtp-order`, `mimo26f-e5-mtp78-kv-geometry`.

mod common;


use common::{boot, loaded, Variant, VOCAB};
use mimo26f_engine::mtp::{
    DraftSource, IndexShare, MtpConfig, SpecLoop, SpeculativeConfig, VerifyPolicy,
    MAX_DRAFT_STEPS, UPSTREAM_DRAFT_STEPS,
};
use mimo26f_engine::sampling::argmax;
use mimo26f_engine::{Model, Result};

const PROMPT: [u32; 4] = [1, 4, 7, 11];
const NEW_TOKENS: u32 = 24;

/// A draft source that knows the target's own plain sequence: it is exactly right except on
/// positions that are a multiple of `wrong_every`, where it proposes the next token id. This
/// is this loop's twin of the MTP tests' `Synthetic`, so the verify has both accepts and replays to exercise.
struct OracleDraft {
    /// Absolute-position sequence: a prefix for the prompt positions, then the plain tokens.
    sequence: Vec<u32>,
    wrong_every: usize,
    vocab: u32,
    index_calls: u32,
}

impl DraftSource for OracleDraft {
    fn index_set(&mut self) -> Result<Vec<u32>> {
        self.index_calls += 1;
        // Non-empty by contract; the content is the head indexer's observation, not a token
        // decision, so it cannot change the emitted sequence.
        Ok(vec![self.index_calls, 2, 3])
    }

    fn propose(&mut self, _step: u32, pos: u32) -> Result<u32> {
        let target = self.sequence.get(pos as usize).copied().unwrap_or(0);
        if self.wrong_every != 0 && (pos as usize).is_multiple_of(self.wrong_every) {
            Ok((target + 1) % self.vocab)
        } else {
            Ok(target)
        }
    }
}

fn oracle(plain: &[u32], wrong_every: usize) -> OracleDraft {
    let mut sequence = vec![0u32; PROMPT.len()];
    sequence.extend_from_slice(plain);
    OracleDraft {
        sequence,
        wrong_every,
        vocab: VOCAB,
        index_calls: 0,
    }
}

/// The non-speculative greedy sequence over `PROMPT`: the reference the speculative loop must
/// reproduce token for token.
fn plain_tokens(model: &mut Model, req: u32, new_tokens: u32) -> Vec<u32> {
    let mut last = Vec::new();
    for (i, token) in PROMPT.iter().enumerate() {
        last = model
            .forward_decode(req, *token, i as u32)
            .expect("prompt forward");
    }
    let mut cur = argmax(&last).expect("argmax of the prompt logits");
    let mut out = Vec::new();
    let mut pos = PROMPT.len() as u32;
    while out.len() < new_tokens as usize {
        let logits = model.forward_decode(req, cur, pos).expect("plain forward");
        out.push(cur);
        cur = argmax(&logits).expect("argmax");
        pos += 1;
    }
    out
}

/// A loaded fixture with one attached request, and the request id. `boot` allocates a
/// two-block arena (256 positions), which is the fixture's `blocks_per_request` for a
/// 256-token arena.
fn booted(tag: &str) -> (common::TempTree, Model, u32) {
    let (dir, mut model) = loaded(tag, Variant::Ok);
    let req = boot(&mut model, 256, 2);
    (dir, model, req)
}

/// The reference sequence on its own model (a separate arena, so the speculative run starts
/// from a clean one).
fn reference(tag: &str) -> Vec<u32> {
    let (_dir, mut model, req) = booted(tag);
    plain_tokens(&mut model, req, NEW_TOKENS)
}

// ---------------------------------------------------------------------------
// The token-identity proof and the accept-length observation
// ---------------------------------------------------------------------------

#[test]
fn speculative_tokens_match_the_plain_path_at_temperature_zero() {
    let plain = reference("e5-plain");
    let (_dir, mut model, req) = booted("e5-spec");
    let mut source = oracle(&plain, 3);
    let outcome = model
        .forward_speculative(
            req,
            &PROMPT,
            NEW_TOKENS,
            SpeculativeConfig::upstream_default(),
            &mut source,
            VerifyPolicy::Correct,
        )
        .expect("speculative run");

    let first = plain.iter().zip(&outcome.tokens).position(|(a, b)| a != b);
    assert_eq!(
        first, None,
        "temperature 0: speculation must not change the tokens (first diff {first:?})"
    );
    assert_eq!(outcome.tokens, plain, "token-for-token identity");
    assert!(outcome.accepted > 0, "the fixture must exercise accepted drafts");
    assert!(outcome.replayed > 0, "the fixture must exercise replayed drafts");
    eprintln!(
        "mimo26f-e5-identity detail plain_len={} spec_len={} identical=yes first_diff=none \
         tokens={NEW_TOKENS} accepted={} replayed={} iterations={}",
        plain.len(),
        outcome.tokens.len(),
        outcome.accepted,
        outcome.replayed,
        outcome.iterations
    );
}

#[test]
fn an_always_accepting_verify_breaks_token_identity() {
    // The negative that gives the identity gate its teeth: a verify that takes the draft
    // unconditionally replays the draft source's mistakes and diverges. The engine path never
    // passes this policy; it exists so the gate is shown to be able to go red.
    let plain = reference("e5-always-plain");
    let (_dir, mut model, req) = booted("e5-always-spec");
    let mut source = oracle(&plain, 3);
    let outcome = model
        .forward_speculative(
            req,
            &PROMPT,
            NEW_TOKENS,
            SpeculativeConfig::upstream_default(),
            &mut source,
            VerifyPolicy::AcceptAlways,
        )
        .expect("injected run");
    assert_ne!(
        outcome.tokens, plain,
        "an always-accepting verify must diverge from the plain path"
    );
    let first = plain
        .iter()
        .zip(&outcome.tokens)
        .position(|(a, b)| a != b)
        .expect("the sequences differ somewhere");
    eprintln!("mimo26f-e5-always-accept OK first_diff={first} policy=AcceptAlways");
}

#[test]
fn accept_length_is_observed_never_gated() {
    let plain = reference("e5-obs-plain");
    let (_dir, mut model, req) = booted("e5-obs-spec");
    let mut source = oracle(&plain, 3);
    let outcome = model
        .forward_speculative(
            req,
            &PROMPT,
            NEW_TOKENS,
            SpeculativeConfig::upstream_default(),
            &mut source,
            VerifyPolicy::Correct,
        )
        .expect("speculative run");
    assert_eq!(outcome.tokens, plain);
    let mean = outcome.accept_length();
    assert!(
        (0.0..=outcome.config.draft_steps as f64).contains(&mean),
        "the accept length is an observation inside 0..=draft_steps, got {mean}"
    );
    eprintln!(
        "mimo26f-e5-accept-observation detail spec_steps={} spec_tokens={} accept_len={mean:.3} \
         accepted={} replayed={} iterations={} gated=no",
        outcome.config.draft_steps,
        outcome.config.draft_tokens,
        outcome.accepted,
        outcome.replayed,
        outcome.iterations
    );
}

// ---------------------------------------------------------------------------
// index_share: step 0 computes, later steps reuse, a stale boundary is refused
// ---------------------------------------------------------------------------

#[test]
fn index_share_reuses_within_an_iteration_and_refuses_a_stale_boundary() {
    let cfg = SpeculativeConfig::upstream_default();
    let idx = [3u32, 5, 7, 9];
    let sets: Vec<Option<&[u32]>> = std::iter::once(Some(&idx[..]))
        .chain(std::iter::repeat_n(None, (cfg.draft_steps - 1) as usize))
        .collect();

    let mut lp = SpecLoop::new(cfg).expect("loop");
    lp.begin_iteration().expect("begin");
    let steps = lp.draft_iteration(&sets).expect("draft iteration");
    assert_eq!(steps.len(), cfg.draft_steps as usize);
    assert_eq!(steps[0].share, IndexShare::Computed { step: 0 });
    for (i, step) in steps.iter().enumerate().skip(1) {
        assert_eq!(step.share, IndexShare::Reused { from_step: 0 }, "step {i}");
        assert_eq!(step.index_len, idx.len());
    }
    assert_eq!(lp.live_index(), Some(&idx[..]));

    // recomputing the set on a later step is refused (the `index_share` rule)
    let mut fresh = SpecLoop::new(cfg).expect("loop");
    fresh.begin_iteration().expect("begin");
    let recompute: Vec<Option<&[u32]>> = vec![Some(&idx[..]); cfg.draft_steps as usize];
    let err = fresh
        .draft_iteration(&recompute)
        .expect_err("recompute must be refused");
    assert!(err.message().contains("forbids recomputing"), "got {err}");

    lp.close_iteration().expect("close");
    // a step that would reuse the previous iteration's set is refused
    let err = lp
        .draft_iteration(&sets)
        .expect_err("a stale boundary must be refused");
    assert!(err.message().contains("stale"), "got {err}");
    // a fresh iteration computes again, and only one draft_iteration is allowed inside it
    lp.begin_iteration().expect("begin again");
    let steps = lp.draft_iteration(&sets).expect("second iteration");
    assert_eq!(steps[0].share, IndexShare::Computed { step: 0 });
    assert!(
        lp.draft_iteration(&sets).is_err(),
        "a second draft_iteration inside one iteration must be refused"
    );
    lp.close_iteration().expect("close");

    // engine level: sharing off must leave the tokens unchanged while every step reports
    // `Independent` (the accounting difference the DoD asks to be visible)
    let plain = reference("e5-share-plain");
    let (_dir, mut model, req) = booted("e5-share-off");
    let off_cfg = SpeculativeConfig {
        head: MtpConfig {
            share_index: false,
            ..MtpConfig::model()
        },
        ..SpeculativeConfig::upstream_default()
    };
    let mut source = oracle(&plain, 3);
    let off = model
        .forward_speculative(req, &PROMPT, NEW_TOKENS, off_cfg, &mut source, VerifyPolicy::Correct)
        .expect("share-off run");
    assert_eq!(off.tokens, plain, "index_share off must not change the tokens");
    assert!(!off.shares.is_empty());
    assert!(
        off.shares
            .iter()
            .all(|s| matches!(s, IndexShare::Independent { .. })),
        "share off must show every draft step Independent"
    );

    eprintln!(
        "mimo26f-e5-index-share detail step0=Computed reused={} recompute=refused \
         stale_boundary=refused independent_steps={} tokens_identical=yes",
        cfg.draft_steps - 1,
        off.shares.len()
    );
}

// ---------------------------------------------------------------------------
// the configuration contract
// ---------------------------------------------------------------------------

#[test]
fn draft_step_ranges_and_eagle_topk_are_refused_by_name() {
    for steps in [0u32, MAX_DRAFT_STEPS + 1] {
        let err = SpeculativeConfig::chain(steps)
            .validate()
            .expect_err("an out-of-range depth must be refused");
        assert!(err.message().contains("draft_steps"), "depth {steps}: {err}");
    }
    // a verify width that is not steps + 1
    let err = SpeculativeConfig {
        draft_tokens: 99,
        ..SpeculativeConfig::upstream_default()
    }
    .validate()
    .expect_err("a wrong verify width must be refused");
    assert!(err.message().contains("draft_steps + 1"), "got {err}");
    // index_share is effective only at eagle-topk 1
    let err = SpeculativeConfig {
        head: MtpConfig {
            eagle_topk: 2,
            ..MtpConfig::model()
        },
        ..SpeculativeConfig::upstream_default()
    }
    .validate()
    .expect_err("eagle-topk > 1 must be refused");
    assert!(err.message().contains("eagle-topk"), "got {err}");

    // and the lifecycle entrance names the same bounds on a loaded checkpoint
    let (_dir, mut model) = loaded("e5-ranges", Variant::Ok);
    let err = model
        .request_speculative(0)
        .expect_err("zero must be refused");
    assert!(
        err.message().contains("draft_steps") && err.message().contains(">= 1"),
        "got {err}"
    );
    let err = model
        .request_speculative(MAX_DRAFT_STEPS + 1)
        .expect_err("the ceiling must be refused");
    assert!(err.message().contains("exceeds"), "got {err}");
    eprintln!(
        "mimo26f-e5-ranges OK zero=refused ceiling={MAX_DRAFT_STEPS}+1=refused width=refused \
         eagle_topk=refused"
    );
}

#[test]
fn mtp_absent_is_refused_by_name() {
    // The no-MTP refusal, re-asserted for the draft loop: a checkpoint with no MTP tensor must never be drafted
    // through the trunk.
    let (_dir, mut model) = loaded("e5-absent", Variant::Ok);
    assert!(!model.has_mtp_tensors());
    let err = model
        .request_speculative(UPSTREAM_DRAFT_STEPS)
        .expect_err("L6 must refuse");
    let text = err.message();
    assert!(
        text.contains("MTP") && text.contains("absent") && text.contains("model.layers.2"),
        "L6 must name MTP, the absence and the head layer: {text}"
    );
    eprintln!("mimo26f-e5-mtp-absent OK names=MTP,absent,model.layers.2");
}

#[test]
fn mtp_present_makes_a_valid_request_a_real_path() {
    // The MTP-present refusal is retired: with MTP tensors present, a valid depth is accepted and recorded, and
    // the balanced `1-1-2` profile is a second accepted workpoint.
    let (_dir, mut model) = loaded("e5-present", Variant::MtpArtifacts);
    assert!(model.has_mtp_tensors());
    let cfg = model
        .request_speculative(UPSTREAM_DRAFT_STEPS)
        .expect("L7 retired: a valid request must be accepted");
    assert_eq!(cfg, SpeculativeConfig::upstream_default());
    assert_eq!(model.speculative_config(), Some(cfg));
    model
        .request_speculative_with(SpeculativeConfig::balanced_profile())
        .expect("the balanced profile must be accepted");
    assert_eq!(
        model.speculative_config(),
        Some(SpeculativeConfig::balanced_profile())
    );
    eprintln!(
        "mimo26f-e5-l7-real OK draft_steps={} draft_tokens={} balanced=accepted",
        cfg.draft_steps, cfg.draft_tokens
    );
}

// ---------------------------------------------------------------------------
// Seam: the decode step must come before the MTP input staging
// ---------------------------------------------------------------------------

/// The ordering the live e5 lease broke: `stage_mtp78_step_inputs_from_model` reads the
/// trunk's post-final-norm hidden, so it must be called **after** the target request's
/// accepted-token decode step. This is the constructive negative: staging first is a named
/// staging-order refusal on both decode-state levels, and a staged state whose hidden length is wrong
/// is refused rather than padded. The positive leg proves the decode step really makes both
/// faces exist and that they are `hidden_size` wide.
#[test]
fn mtp_staging_needs_the_decode_step_first() {
    use mimo26f_engine::mtp78_device::{stage_mtp78_step_inputs_from_model, Mtp78StepInputs};

    // (1) No decode state at all: the trunk-hidden outlet refuses and names the missing fact
    // instead of returning an empty vector.
    let (_dir, model) = loaded("e5-mtp-order-initial", Variant::Ok);
    let err = stage_mtp78_step_inputs_from_model(&model, 0, 7, 0)
        .expect_err("staging before init_decode must be refused by name");
    assert!(err.message().contains("no decode state"), "{err}");

    // (2) Decode ready and a request attached, but the accepted-token decode step has not run:
    // still the staging-order refusal (the "call order" half), never an empty hidden.
    let (_dir2, mut model) = loaded("e5-mtp-order-ready", Variant::Ok);
    let req = boot(&mut model, 256, 2);
    let err = stage_mtp78_step_inputs_from_model(&model, req, 7, 0)
        .expect_err("staging before the decode step must be refused by name");
    assert!(err.message().contains("no completed decode step"), "{err}");

    // (3) After the accepted-token decode step both faces exist and staging succeeds.
    let logits = model
        .forward_decode(req, 7, 0)
        .expect("the accepted-token decode step");
    assert_eq!(
        logits.len(),
        VOCAB as usize,
        "the decode step must return vocab-wide logits"
    );
    let inputs = stage_mtp78_step_inputs_from_model(&model, req, 7, 0)
        .expect("staging after the decode step");
    assert_eq!(inputs.accepted_token, 7);
    assert_eq!(inputs.hidden.len(), inputs.hidden_size());
    assert_eq!(inputs.token_row.len(), inputs.hidden_size());

    // (4) A staged state whose hidden length is not hidden_size is refused, never padded.
    let wrong = vec![0.0f32; inputs.hidden_size() + 1];
    let err = Mtp78StepInputs::stage(7, 0, inputs.token_row.clone(), wrong, inputs.hidden_size())
        .expect_err("a wrong-length hidden must be refused");
    assert!(err.message().contains("hidden_size is"), "{err}");

    eprintln!(
        "mimo26f-e5-mtp-order OK before_init=refused before_decode=refused after_decode=staged \
         hidden_len={} wrong_len=refused order=decode>stage",
        inputs.hidden_size()
    );
}

// ---------------------------------------------------------------------------
// The decode-state KV geometry must cover at least one block
// ---------------------------------------------------------------------------

/// The live e5 lease's named refusal, closed constructively: the decode-state arena's
/// `max_tokens` must cover at least one whole block (`block_tokens = 128` in the BF16
/// geometry), and a smaller value must be refused **by the producer's own check, before the
/// arena is constructed** -- not by the KV constructor from the inside.
///
/// The negative is the exact geometry the lease refused: `position=0, draft_steps=5` yields
/// `max_tokens=7`, below one block. The positive proves the derived geometry passes the same
/// check the producer runs, is never below one block, and that the e2e lane's known-good
/// `(128, 128)` passes verbatim.
#[test]
fn mtp78_decode_kv_geometry_refuses_below_one_block() {
    use mimo26f_engine::mtp78_device::{
        check_mtp78_decode_kv_geometry, mtp78_decode_max_tokens,
    };

    // The producer's block size; the e2e lane's known-good geometry is (128, 128).
    const BLOCK: u32 = 128;

    // Positive: the lease's broken value (0 + 5 + 2 = 7) is floored at one block, and the
    // fixed geometry passes the check the producer runs before construction.
    let fixed = mtp78_decode_max_tokens(0, 5, BLOCK);
    assert_eq!(fixed, BLOCK, "the broken 7 must be floored at one block");
    check_mtp78_decode_kv_geometry(fixed, BLOCK).expect("the fixed geometry must pass");
    check_mtp78_decode_kv_geometry(128, 128).expect("the e2e (128, 128) geometry must pass");

    // Negative (1): the exact lease geometry (7 tokens, 128-token blocks) is refused by name.
    // The message must be the producer's check, not the arena constructor's
    // "kv: max_tokens must cover at least one block".
    let err = check_mtp78_decode_kv_geometry(7, BLOCK)
        .expect_err("max_tokens below one block must be refused before construction");
    let msg = err.message();
    assert!(msg.contains("max_tokens=7"), "{err}");
    assert!(msg.contains("block_tokens=128"), "{err}");
    assert!(
        !msg.contains("kv: max_tokens"),
        "the refusal must name the producer's geometry, not surface from the KV constructor: \
         {err}"
    );

    // Negative (2): a zero block size is refused too, so the floor cannot be silently vacuous.
    let err = check_mtp78_decode_kv_geometry(128, 0)
        .expect_err("block_tokens=0 must be refused before construction");
    assert!(err.message().contains("block_tokens=0"), "{err}");

    // The derivation is monotone in the accepted token's position and never returns a value
    // below one block, so a derived geometry can never trip the arena's own refusal.
    for position in [0u32, 1, 127, 128, 4096] {
        for draft_steps in [0u32, 1, 5, 16] {
            let max_tokens = mtp78_decode_max_tokens(position, draft_steps, BLOCK);
            assert!(
                max_tokens >= BLOCK,
                "position {position}, draft_steps {draft_steps}"
            );
            check_mtp78_decode_kv_geometry(max_tokens, BLOCK)
                .expect("a derived geometry must pass the producer's check");
        }
    }

    eprintln!(
        "mimo26f-e5-mtp78-kv-geometry OK floor={BLOCK} lease_max_tokens=7 fixed_max_tokens={fixed} \
         below_one_block=refused zero_block=refused e2e_geometry=passed"
    );
}
