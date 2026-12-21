//! The ladder's rung-context forward is **one trunk pass** with hidden-state
//! reuse, not one 78-layer walk per prompt token.
//!
//! # What this proves without a checkpoint
//!
//! The real lane prompt's **device** anchor (`top1=64`, `logits_sha=46f1ad7d95361ef6`) belongs
//! to the 59,585-tensor checkpoint and cannot be reproduced here. The sandbox seam is the
//! invariant that makes that anchor portable: on the official-shaped synthetic checkpoint
//! (`tests/common`), the one-pass [`forward_evidence`] and the retired token-by-token
//! `forward_decode` walk must produce **the same top-1 and the same FNV-1a logits
//! fingerprint** for the same prompt. If the one-pass path changes the scored row's logits
//! by even one bit, this gate turns red locally instead of the anchor moving silently on a
//! lease.
//!
//! # The anchor is basis-aware
//!
//! [`check_lane_anchor`] used to compare the host row's digest to the recorded **device**
//! digest, which host and device logits can never match by design (the MATH-EQ
//! band). It is now basis-aware: a host row is anchored by the same host path reproducing it
//! bitwise in-process, and only a device row is anchored to `46f1ad7d95361ef6`. On the
//! synthetic checkpoint that means [`forward_evidence`] must attach a **reference row equal to
//! its own** (`anchor=host-in-process`) -- the production check, proven locally.
//!
//! The forward's heartbeat/begin/end lines are emitted by the same production function the
//! producer calls; the test only judges the evidence fields, not the node's clock.

mod common;

use common::{loaded, Variant};
use mimo26f_engine::p5d2_ladder::{
    check_lane_anchor, fnv1a64, forward_evidence, ForwardEvidence, ANCHOR_DEVICE,
    ANCHOR_HOST_IN_PROCESS, FORWARD_PASSES_ONE, LANE_ANCHOR_LOGITS_SHA, LANE_ANCHOR_TOP1,
    LANE_PROMPT,
};

/// The lane prompt (3, 5, 7) is small enough for the synthetic vocabulary and exercises the
/// three-row packed pass, which is exactly the shape the lane forward uses.
const PROMPT: [u32; 3] = [3, 5, 7];

fn fingerprint(logits: &[f32]) -> u64 {
    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for value in logits {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    fnv1a64(&bytes)
}

#[test]
fn the_one_pass_forward_matches_the_retired_token_by_token_walk_bit_for_bit() {
    let (_dir_one, mut one_pass_model) = loaded("p5d2-one-pass", Variant::Ok);
    let (_dir_walk, mut walk_model) = loaded("p5d2-token-walk", Variant::Ok);

    // The retired path: one `forward_decode` per prompt token (3 x trunk passes here).
    let req = common::boot(&mut walk_model, 128, 1);
    let mut walked = Vec::new();
    for (pos, token) in PROMPT.iter().enumerate() {
        walked = walk_model
            .forward_decode(req, *token, pos as u32)
            .expect("the token-by-token walk runs");
    }
    let walk_top1 = walked
        .iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, x)| {
            if *x > bv {
                (i, *x)
            } else {
                (bi, bv)
            }
        })
        .0 as u32;

    // The efficient path: one packed trunk pass; the scored row reuses its hidden state.
    let evidence = forward_evidence(&mut one_pass_model, &PROMPT).expect("the one-pass forward");

    assert_eq!(evidence.forward_passes, FORWARD_PASSES_ONE, "one trunk pass, not 3");
    assert_eq!(evidence.forward_tokens, PROMPT.len() as u32);
    assert_eq!(evidence.prompt, PROMPT.to_vec());
    assert_eq!(evidence.top1, walk_top1, "the scored row's top-1 must not move");
    assert_eq!(
        evidence.logits_sha,
        fingerprint(&walked),
        "the one-pass logits fingerprint must equal the token-by-token walk's"
    );
    assert_ne!(evidence.logits_sha, 0, "a zero sha is a placeholder");
    // The production host anchor: the same host path reproduced its own row bitwise, so the
    // line says `anchor=host-in-process` and names the reference digest it matched (ledger
    // #182). This is the check the lease relies on, proven on the synthetic checkpoint.
    assert_eq!(
        evidence.reference_sha,
        Some(evidence.logits_sha),
        "the in-process reference row must equal the witness row bitwise"
    );
    assert_eq!(evidence.anchor_name(), ANCHOR_HOST_IN_PROCESS);
    let fields = evidence.anchor_fields();
    assert!(fields.contains("logits_basis=host-prefill"), "{fields}");
    assert!(fields.contains(&format!("reference_sha={:016x}", evidence.logits_sha)), "{fields}");
    assert!(!fields.contains(ANCHOR_DEVICE), "a host row may not claim the device anchor");
}

#[test]
fn the_lane_anchor_is_basis_aware_and_either_reproduced_or_refused_by_name() {
    // Gate (a): a host basis row is anchored by its own in-process reference row, never by the
    // recorded device digest. The digest here is the live lane's host digest, which the
    // retired digest gate refused.
    let host = ForwardEvidence::one_pass(&LANE_PROMPT, LANE_ANCHOR_TOP1, 0x787e_2a09_6e1d_68ee, 0)
        .expect("valid record")
        .with_reference(0x787e_2a09_6e1d_68ee, 0);
    check_lane_anchor(&host).expect("a host row reproduced bitwise is accepted");

    // Gate (d): the same host path must reproduce itself bitwise; one bit of drift is a defect.
    let divergent =
        ForwardEvidence::one_pass(&LANE_PROMPT, LANE_ANCHOR_TOP1, 0x787e_2a09_6e1d_68ee, 0)
            .expect("valid record")
            .with_reference(0x787e_2a09_6e1d_68ef, 0);
    let err = check_lane_anchor(&divergent).expect_err("a divergent reference row is refused");
    assert!(err.to_string().contains("bitwise"), "{err}");

    // A host row with no reference row has no anchor: it is refused rather than measured
    // against the device digest (that comparison is the #182 defect).
    let unanchored =
        ForwardEvidence::one_pass(&LANE_PROMPT, LANE_ANCHOR_TOP1, 0x787e_2a09_6e1d_68ee, 0)
            .expect("valid record");
    assert!(check_lane_anchor(&unanchored).is_err(), "no reference row is not an anchor");

    // The device basis keeps the recorded anchor exactly.
    let device = ForwardEvidence::device_forward(&LANE_PROMPT, LANE_ANCHOR_TOP1, LANE_ANCHOR_LOGITS_SHA)
        .expect("valid record");
    check_lane_anchor(&device).expect("the recorded device anchor is accepted");
    assert_eq!(device.anchor_name(), ANCHOR_DEVICE);

    // A device row whose digest moved is a defect, not a new baseline.
    let moved =
        ForwardEvidence::device_forward(&LANE_PROMPT, LANE_ANCHOR_TOP1, LANE_ANCHOR_LOGITS_SHA ^ 1)
            .expect("valid record");
    let err = check_lane_anchor(&moved).expect_err("a moved device sha is refused");
    assert!(
        err.to_string().contains("46f1ad7d95361ef6"),
        "the refusal names the recorded anchor: {err}"
    );

    // The token anchor is basis-independent.
    let moved_top1 =
        ForwardEvidence::one_pass(&LANE_PROMPT, LANE_ANCHOR_TOP1 + 1, 0x787e_2a09_6e1d_68ee, 0)
            .expect("valid record")
            .with_reference(0x787e_2a09_6e1d_68ee, 0);
    assert!(check_lane_anchor(&moved_top1).is_err(), "a moved lane top-1 is refused");

    // Another prompt has no recorded anchor, so the function does not invent one.
    let other = ForwardEvidence::new(&[1, 2, 3], 7, 0x0123_4567_89ab_cdef).expect("valid");
    check_lane_anchor(&other).expect("a non-lane prompt is not anchored");
}

#[test]
fn a_skipped_forward_carries_no_pass_or_clock_claim() {
    // The skip shape stays the recorded #176 shape: no top1/logits_sha/passes/clock.
    let skipped = mimo26f_engine::p5d2_ladder::logits_fields(1_048_576, true, None);
    assert!(skipped.contains("logits_basis=skipped reason=no-forward"), "{skipped}");
    assert!(skipped.contains("logits_deferred=P6-W5"), "{skipped}");
    for key in ["forward_passes=", "forward_ms=", "top1=", "logits_sha="] {
        assert!(!skipped.contains(key), "a skip must not claim {key}: {skipped}");
    }
}
