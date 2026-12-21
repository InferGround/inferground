//! U-W4-2: the boundary between the EXACT top-k index-set gate (D6) and the indexer score
//! drift gate (D5, fp32 `rtol=atol=5e-4`).
//!
//! The question this file settles: when two scores differ by less than the allowed score
//! error, a rounding difference alone can flip which index a path selects, so an
//! unqualified "index sets must be equal" gate would fail for reasons that carry no
//! information about the implementation. The rule is therefore made executable in
//! `topk_set_verdict`: anything more than `eps` away from the boundary must agree (a
//! violation otherwise), anything inside the `eps` bucket is accepted **and counted**.
//!
//! The fixtures below pin the four cases that matter: a gap well above the tolerance (a
//! flip is a real violation), a gap of exactly one f32 ulp, a gap inside the tolerance,
//! and exact ties (where the deterministic lowest-index rule keeps the strict comparison
//! meaningful even at `eps = 0`).

#![cfg(target_os = "linux")]

use mimo26f_kernels::indexer::topk_set_verdict;

/// D5: fp32 score tolerance.
const EPS: f32 = 5e-4;

#[test]
fn a_flip_across_a_gap_above_the_tolerance_is_a_violation() {
    // scores: 4.0, 3.0, 2.0, 1.0 | 0.5  -> the boundary gap is 0.5, far above EPS
    let reference = [4.0f32, 3.0, 2.0, 1.0, 0.5];
    let good = [0u32, 1, 2, 3];
    let bad = [0u32, 1, 2, 4]; // took the clearly-worse index
    let ok = topk_set_verdict(&reference, &good, 4, EPS).expect("verdict");
    assert!(ok.pinned_ok, "an exact set must pass: {:?}", ok.violations);
    // The boundary index itself is always in the bucket (its gap is zero by definition);
    // with a 0.5 gap to the next score nothing else is.
    assert_eq!(ok.ambiguous, vec![3], "only the boundary index is ambiguous here");
    let fail = topk_set_verdict(&reference, &bad, 4, EPS).expect("verdict");
    assert!(!fail.pinned_ok, "a flip across 0.5 must fail");
    assert_eq!(fail.violations, vec![3, 4], "both sides of the flip are reported");
}

#[test]
fn a_one_f32_ulp_gap_is_ambiguous_not_a_violation() {
    // 1.0 and the next representable f32 above it: the smallest possible non-zero gap
    let a = 1.0f32;
    let b = f32::from_bits(a.to_bits() + 1);
    let reference = [4.0f32, 3.0, 2.0, a, b];
    assert!(b > a);
    for candidate in [[0u32, 1, 2, 3], [0, 1, 2, 4]] {
        let v = topk_set_verdict(&reference, &candidate, 4, EPS).expect("verdict");
        assert!(v.pinned_ok, "a 1 ulp gap must never be a violation: {:?}", v.violations);
        assert!(
            v.ambiguous.contains(&3) && v.ambiguous.contains(&4),
            "both sides of the sub-tolerance gap are ambiguous: {:?}",
            v.ambiguous
        );
    }
}

#[test]
fn a_gap_inside_the_tolerance_is_accepted_and_counted() {
    // boundary gap 2e-4 < EPS
    let reference = [4.0f32, 3.0, 2.0, 1.0, 1.0 - 2e-4];
    let v = topk_set_verdict(&reference, &[0, 1, 2, 4], 4, EPS).expect("verdict");
    assert!(v.pinned_ok, "inside the tolerance is not a violation: {:?}", v.violations);
    assert_eq!(v.ambiguous, vec![3, 4], "the caller must be able to record the ambiguity");
    // and a gap just above the tolerance is a violation again
    let strict = [4.0f32, 3.0, 2.0, 1.0, 1.0 - 2.0 * EPS];
    let v2 = topk_set_verdict(&strict, &[0, 1, 2, 4], 4, EPS).expect("verdict");
    assert!(!v2.pinned_ok, "a gap above the tolerance must still be gated");
}

#[test]
fn exact_ties_stay_decidable_at_eps_zero() {
    // every score equal: the deterministic rule picks the four lowest indices, and at
    // eps = 0 the tie bucket is exactly the selected-and-tied set, so a matching
    // candidate is still accepted while a different choice is reported as ambiguous
    let reference = [1.0f32; 6];
    let v = topk_set_verdict(&reference, &[0, 1, 2, 3], 4, 0.0).expect("verdict");
    assert!(v.pinned_ok);
    assert_eq!(v.ambiguous, vec![0, 1, 2, 3, 4, 5], "all six are exact ties");
    let other = topk_set_verdict(&reference, &[2, 3, 4, 5], 4, 0.0).expect("verdict");
    assert!(other.pinned_ok, "a tie may be resolved either way across paths");
}

#[test]
fn the_rule_never_hides_a_missing_selection() {
    // the candidate returns only part of the top-k: the omitted pinned index is reported
    let reference = [4.0f32, 3.0, 2.0, 1.0, 0.5];
    let v = topk_set_verdict(&reference, &[0, 1, 2], 4, EPS).expect("verdict");
    assert!(!v.pinned_ok);
    assert_eq!(v.violations, vec![3], "the skipped pinned index is the violation");
}
