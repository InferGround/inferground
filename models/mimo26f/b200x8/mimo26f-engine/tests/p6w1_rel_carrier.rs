//! w8a8 `MATH-EQ` / `B-ANCHOR`: the `rel` producer's carrier and its arithmetic.
//!
//! The two 2026-10-22 lanes printed only a 16-hex digest, so `MATH-EQ` (`rel <= 2e-5`) and
//! the `rel` half of `B-ANCHOR` had no computable value. The producer now
//! exchanges a compact carrier - the control's top-k logit **values and indices** plus the
//! full-row digest - and the arm lane reports
//! `rel = max|arm - control| / max|control|` over those carried indices.
//!
//! These tests are the offline proof of that contract. No CUDA, no weights, no lease: the
//! fixtures are small f32 rows and the same public constructors the lane calls. The two legs
//! are (1) the carrier round-trips byte-for-byte and `rel` is reproducible for a fixed
//! fixture, and (2) the emitted row carries every judged field while every pairing defect is
//! a named refusal (never a silent `rel=0`).

use std::collections::HashMap;

use mimo26f_engine::w8a8::{
    bstep_line_from_lookup, carrier_from_logits, carrier_text, parse_carrier, rel_over_carried,
    rel_step_line_from_lookup, RelCarrier, BSTEP_S2_ROW_ENV, CONTROL_CARRIER_ENV, CONTROL_JOB_ENV,
    CONTROL_SHA_ENV, JOB_ENV,
};

const CONTROL_SHA: u64 = 0x775d_acea_9fee_4cd4;
// Any two distinct lease ids; the carrier does not parse them.
const JOB: &str = "lease-a";
const OTHER_JOB: &str = "lease-b";
const PROMPT: &str = "3,5,7";

/// A fixed, exactly-representable f32 fixture: `-8.0, -7.5, ... 23.5` (64 logits).
///
/// Exact halves on purpose: the carrier prints 10 significant digits (enough for any f32 to
/// round-trip), and with exact values the round-trip equality below is a statement about the
/// format rather than about parsing luck.
fn fixed_logits() -> Vec<f32> {
    (0..64).map(|i| i as f32 * 0.5 - 8.0).collect()
}

fn carrier() -> RelCarrier {
    carrier_from_logits(&fixed_logits(), CONTROL_SHA, 63, PROMPT, JOB)
}

/// One negative producer case: what it is, the env, the carrier text, the required needle.
type RelCase<'a> = (&'a str, &'a HashMap<String, String>, Option<&'a str>, &'a str);

fn env_map(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

/// Run the producer exactly as the arm lane does, with a map as its environment.
fn produce(
    env: &HashMap<String, String>,
    carrier_text: Option<&str>,
    logits: &[f32],
    arm: &str,
    top1: u32,
) -> Result<String, String> {
    rel_step_line_from_lookup(
        |name| env.get(name).cloned(),
        |_path| carrier_text.map(str::to_string),
        logits,
        PROMPT,
        arm,
        top1,
    )
    .map_err(|e| e.message().to_string())
}

#[test]
fn the_carrier_round_trips_and_rel_is_reproducible_for_a_fixed_fixture() {
    let logits = fixed_logits();
    let built = carrier();

    // Leg 1: the control's top-k is index-deterministic and sorted ascending, so a carrier
    // diff between two runs is a real difference and not a tie-order artefact.
    assert_eq!(
        built.indices,
        (32..64).collect::<Vec<u32>>(),
        "the top 32 of the fixture are the thirty-two largest values, printed ascending"
    );
    assert_eq!(built.len(), 32);
    assert_eq!(built.vocab, 64);
    assert_eq!(built.basis, "topk");
    assert_eq!(built.arm, "off");
    assert_eq!(built.job, JOB);
    assert_eq!(built.sha, CONTROL_SHA);
    assert_eq!(built.top1, 63);

    // Leg 2: the text is a faithful carrier. Parsing it back must reproduce every field,
    // including the f32 values (10 significant digits round-trip an f32 exactly).
    let text = carrier_text(&built);
    let head = text.lines().next().unwrap_or_default();
    assert!(
        head.starts_with("mimo26f-p6w1-carrier v=1 arm=off job=lease-a "),
        "the carrier header names its kind, version, arm and lease: {head}"
    );
    assert!(text.contains("\nidx=32,33,34,"), "idx= is the ascending list");
    let parsed = parse_carrier(&text).expect("the producer's own carrier must parse");
    assert_eq!(parsed, built, "carrier -> text -> carrier is the identity");

    // Leg 3: rel is the documented ratio over the carried indices, and it is reproducible:
    // the same fixture measured twice yields the same bits.
    let mut arm_logits = logits.clone();
    arm_logits[40] -= 0.25; // a single carried logit moves by 0.25
    let first = rel_over_carried(&arm_logits, &parsed).expect("a finite fixture yields a rel");
    let second = rel_over_carried(&arm_logits, &parsed).expect("the same fixture yields rel");
    assert_eq!(first, second, "rel must be reproducible for a fixed fixture");
    assert_eq!(first.n, 32);
    assert_eq!(first.max_abs, 0.25);
    assert_eq!(first.control_max_abs, 23.5);
    assert_eq!(first.rel, 0.25 / 23.5);
    assert!(
        (first.rel - 1.0638297872340425e-2).abs() < 1e-15,
        "the fixed fixture's rel is a pinned number, got {}",
        first.rel
    );

    // Leg 4: an identical arm is rel = 0 (not a refusal), and an undefined ratio is refused
    // by name rather than reported as a perfect match.
    let zero = rel_over_carried(&logits, &parsed).expect("an identical row is rel=0");
    assert_eq!(zero.rel, 0.0);
    let all_zero = vec![0.0f32; 64];
    let zero_carrier = carrier_from_logits(&all_zero, CONTROL_SHA, 0, PROMPT, JOB);
    let refusal = rel_over_carried(&all_zero, &zero_carrier)
        .expect_err("max|control| = 0 makes rel undefined")
        .message()
        .to_string();
    assert!(
        refusal.contains("undefined there, not zero"),
        "a zero control maximum must be named: {refusal}"
    );
}

#[test]
fn the_rel_row_carries_every_judged_field_and_every_pairing_defect_is_named() {
    let logits = fixed_logits();
    let carrier = carrier_text(&carrier());
    let good = env_map(&[
        (CONTROL_SHA_ENV, "775dacea9fee4cd4"),
        (CONTROL_JOB_ENV, JOB),
        (JOB_ENV, JOB),
        (CONTROL_CARRIER_ENV, "/lanes/control/w8a8-control.topk"),
    ]);

    // Leg 1: the judged row. Every field the judge reads is present and the arm lane's top1
    // is printed next to the control's, so `B-ANCHOR`'s top1 half is checkable in one line.
    let line = produce(&good, Some(&carrier), &logits, "s4", 63).expect("the good pair yields rel");
    assert!(
        line.starts_with("mimo26f-p6w1-step detail=prompt=3,5,7 arm=s4 rel="),
        "the row names its arm and its rel: {line}"
    );
    for needle in [
        " rel_basis=topk",
        " n=32",
        " control_sha=775dacea9fee4cd4",
        " control_job=lease-a",
        " same_lease=yes",
        " top1=63",
        " control_top1=63",
        " top1_match=yes",
    ] {
        assert!(line.contains(needle), "the judged row is missing '{needle}': {line}");
    }
    assert!(
        line.contains(" rel=0.000000e0 "),
        "an identical arm row is rel=0 in the pinned format: {line}"
    );

    // Leg 2: the top1 equality is a checked fact, not an echo: a different arm top1 says so.
    let mismatched = produce(&good, Some(&carrier), &logits, "s4", 64).expect("rel is still computed");
    assert!(
        mismatched.contains(" top1=64") && mismatched.contains(" top1_match=no"),
        "a different arm top1 must be visible on the same line: {mismatched}"
    );

    // Leg 3: every pairing defect is a named refusal and yields no rel row at all. Each
    // case changes exactly one thing about the good pair.
    let no_control = env_map(&[
        (JOB_ENV, JOB),
        (CONTROL_CARRIER_ENV, "/lanes/control/w8a8-control.topk"),
    ]);
    let direct = env_map(&[
        (CONTROL_SHA_ENV, "775dacea9fee4cd4"),
        (CONTROL_JOB_ENV, "direct"),
        (JOB_ENV, "direct"),
        (CONTROL_CARRIER_ENV, "/lanes/control/w8a8-control.topk"),
    ]);
    let cross_job = env_map(&[
        (CONTROL_SHA_ENV, "775dacea9fee4cd4"),
        (CONTROL_JOB_ENV, OTHER_JOB),
        (JOB_ENV, JOB),
        (CONTROL_CARRIER_ENV, "/lanes/control/w8a8-control.topk"),
    ]);
    let malformed_sha = env_map(&[
        (CONTROL_SHA_ENV, "not-a-digest"),
        (CONTROL_JOB_ENV, JOB),
        (JOB_ENV, JOB),
        (CONTROL_CARRIER_ENV, "/lanes/control/w8a8-control.topk"),
    ]);
    let no_carrier_env = env_map(&[
        (CONTROL_SHA_ENV, "775dacea9fee4cd4"),
        (CONTROL_JOB_ENV, JOB),
        (JOB_ENV, JOB),
    ]);
    let text = carrier.as_str();
    let cases: [RelCase; 5] = [
        ("no control digest", &no_control, Some(text), "no-control-digest"),
        ("direct pairing", &direct, Some(text), "reason=direct"),
        ("cross-job pairing", &cross_job, Some(text), "cross-job"),
        ("malformed control digest", &malformed_sha, Some(text), "control-sha"),
        ("no carrier named", &no_carrier_env, None, "no-carrier"),
    ];
    for (what, env, text, needle) in cases {
        let refusal = produce(env, text, &logits, "s4", 63)
            .expect_err(&format!("{what} must be refused, not turned into a rel"));
        assert!(
            refusal.contains(needle),
            "{what} was refused without naming '{needle}': {refusal}"
        );
    }

    // Leg 4: a carrier that belongs to another lease, another arm, another vocabulary or
    // another digest is refused even when the env pair itself is well formed.
    let other_sha = carrier_text(&carrier_from_logits(
        &fixed_logits(),
        0x254e_4405_b643_43f0,
        63,
        PROMPT,
        JOB,
    ));
    let other_arm = carrier_text(&carrier_from_logits(
        &fixed_logits(),
        CONTROL_SHA,
        63,
        PROMPT,
        OTHER_JOB,
    ));
    let other_vocab = carrier_text(&carrier_from_logits(
        &fixed_logits()[..32],
        CONTROL_SHA,
        31,
        PROMPT,
        JOB,
    ));
    let cases: [(&str, Option<&str>, &str); 4] = [
        ("a carrier with another digest", Some(other_sha.as_str()), "control-sha-mismatch"),
        ("a carrier from another lease", Some(other_arm.as_str()), "carrier-job"),
        ("a carrier of another vocabulary", Some(other_vocab.as_str()), "vocab-mismatch"),
        ("an unreadable carrier", None, "carrier-unreadable"),
    ];
    for (what, text, needle) in cases {
        let refusal = produce(&good, text, &logits, "s4", 63)
            .expect_err(&format!("{what} must be refused, not diffed"));
        assert!(
            refusal.contains(needle),
            "{what} was refused without naming '{needle}': {refusal}"
        );
    }
    // The control lane itself is never an arm: a `rel` row is arm-lane-only.
    let refusal = produce(&good, Some(text), &logits, "off", 63)
        .expect_err("arm=off must not claim a rel row");
    assert!(refusal.contains("arm-unrecorded"), "{refusal}");
}

/// Build one quant-dequant arm's emitted row with every field the `mma` lane re-checks.
fn s2_row(rel: &str, arm: &str, basis: &str, sha: &str, job: &str, lease: &str) -> String {
    format!(
        "mimo26f-p6w1-step detail=prompt={PROMPT} arm={arm} rel={rel} rel_basis={basis} n=32 \
         max_abs=1.0e-3 control_sha={sha} control_job={job} same_lease={lease} top1=63 \
         control_top1=63 top1_match=yes"
    )
}

#[test]
fn the_bstep_row_pairs_s2_and_s4_and_refuses_a_bad_s2_row() {
    let logits = fixed_logits();
    let carrier = carrier_text(&carrier());
    let good = env_map(&[
        (CONTROL_SHA_ENV, "775dacea9fee4cd4"),
        (CONTROL_JOB_ENV, JOB),
        (JOB_ENV, JOB),
        (CONTROL_CARRIER_ENV, "/lanes/control/w8a8-control.topk"),
    ]);
    let with_s2 = |row: String| {
        let mut env = good.clone();
        env.insert(BSTEP_S2_ROW_ENV.to_string(), row);
        env
    };
    let produce_bstep = |env: &HashMap<String, String>, carrier_text: Option<&str>, arm: &str| {
        bstep_line_from_lookup(
            |name| env.get(name).cloned(),
            |_path| carrier_text.map(str::to_string),
            &logits,
            PROMPT,
            arm,
            63,
        )
        .map_err(|e| e.message().to_string())
    };

    // Leg 1: the ordered row names both arms' rel, the anchor drift, the control and the lease.
    let ordered = produce_bstep(&with_s2(s2_row("8.0e-4", "s2", "topk", "775dacea9fee4cd4", JOB, "yes")), Some(&carrier), "s4")
        .expect("a well-formed quant-dequant row yields the B-STEP row");
    assert!(
        ordered.starts_with("mimo26f-p6w1-step detail=prompt=3,5,7 rel_s2=8.000000e-4 "),
        "the row starts with the quant-dequant rel: {ordered}"
    );
    for needle in [
        " rel_s4=0.000000e0 ",
        " rel_anchor=0.000000e0 ",
        " rel_basis=topk ",
        " control_sha=775dacea9fee4cd4 ",
        " control_job=lease-a ",
        " same_lease=yes ",
        " source=mimo26f-p6w1-bstep",
    ] {
        assert!(ordered.contains(needle), "the B-STEP row is missing '{needle}': {ordered}");
    }
    assert!(
        !ordered.contains(" attribution=inverted"),
        "rel_s4 < rel_s2 must not claim inversion: {ordered}"
    );
    assert!(
        !ordered.contains(" rel="),
        "the B-STEP row must not look like the rel producer row (the judge counts those): {ordered}"
    );

    // Leg 2: rel_s4 >= rel_s2 is an observation that must carry the named attribution.
    let inverted = produce_bstep(&with_s2(s2_row("0.0", "s2", "topk", "775dacea9fee4cd4", JOB, "yes")), Some(&carrier), "s4")
        .expect("rel_s4 >= rel_s2 is an observation, not a refusal");
    assert!(inverted.contains(" attribution=inverted"), "{inverted}");

    // Leg 3: every defect in the handed quant-dequant row is a named refusal and yields no B-STEP row.
    let cases: [(&str, String, &str); 7] = [
        ("quant-dequant row names the wrong arm", s2_row("8.0e-4", "s4", "topk", "775dacea9fee4cd4", JOB, "yes"), "bstep-s2-arm"),
        ("quant-dequant basis is not topk", s2_row("8.0e-4", "s2", "full", "775dacea9fee4cd4", JOB, "yes"), "bstep-s2-basis"),
        ("quant-dequant rel is not numeric", s2_row("abc", "s2", "topk", "775dacea9fee4cd4", JOB, "yes"), "bstep-s2-rel"),
        ("quant-dequant rel is negative", s2_row("-1.0e-4", "s2", "topk", "775dacea9fee4cd4", JOB, "yes"), "bstep-s2-rel"),
        ("quant-dequant row is not same-lease", s2_row("8.0e-4", "s2", "topk", "775dacea9fee4cd4", JOB, "no"), "bstep-s2-lease"),
        ("quant-dequant control digest is another", s2_row("8.0e-4", "s2", "topk", "254e4405b64343f0", JOB, "yes"), "bstep-s2-control-sha"),
        ("quant-dequant control job is another", s2_row("8.0e-4", "s2", "topk", "775dacea9fee4cd4", OTHER_JOB, "yes"), "bstep-s2-control-job"),
    ];
    for (what, row, needle) in cases {
        let refusal = produce_bstep(&with_s2(row), Some(&carrier), "s4")
            .expect_err(&format!("{what} must be refused, not combined"));
        assert!(
            refusal.contains(needle),
            "{what} was refused without naming '{needle}': {refusal}"
        );
    }

    // Leg 4: a missing quant-dequant row, a non-`mma` current lane and a missing `mma`
    // carrier are refusals too.
    let refusal = produce_bstep(&good, Some(&carrier), "s4")
        .expect_err("no quant-dequant row must not become a B-STEP row");
    assert!(refusal.contains("bstep-no-s2-row"), "{refusal}");
    let refusal = produce_bstep(
        &with_s2(s2_row("8.0e-4", "s2", "topk", "775dacea9fee4cd4", JOB, "yes")),
        Some(&carrier),
        "s2",
    )
    .expect_err("the B-STEP row is emitted by the mma lane only");
    assert!(refusal.contains("bstep-arm"), "{refusal}");
    let refusal = produce_bstep(
        &with_s2(s2_row("8.0e-4", "s2", "topk", "775dacea9fee4cd4", JOB, "yes")),
        None,
        "s4",
    )
    .expect_err("the mma lane's carrier is still required");
    assert!(refusal.contains("carrier-unreadable"), "{refusal}");
}
