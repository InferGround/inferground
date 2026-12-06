//! Draft skip: skip the draft step when no rank's requests use their drafts (host only).
//!
//! After every verify step the group runs one DSpark draft step: the draft MoE is three EP
//! collectives, so every rank runs it, a rank without rows over padding. A draft is only a
//! guess for the next verify step; when a request has gone without one accepted draft for a
//! while, the step buys nothing, and when that holds for every request the group is serving it
//! is a millisecond per step for nothing (the official corpus ends with 352 steps that serve one
//! request whose output repeats a single token and whose drafts are never accepted).
//!
//! Each rank adds one bit to its decode vote: whether any of its rows wants the draft step that
//! follows this verify step. The group runs the draft step when any rank does. A request
//! without drafts verifies the placeholder (`vocab - 1`, as on its first step) and emits one
//! token, so the output is the same tokens either way.
//!
//! Nothing a later draft reads comes from an earlier draft step: the draft layers' main-token
//! keys are written by the main model's verify forward (`dspark_feature.rs`), a draft step only
//! stores its own five block keys, which the next verify step overwrites, and the draft
//! sampler's randomness is a function of seed and position. A skipped step therefore leaves no
//! hole for the drafts after it.

/// `DS41F_R12_DRAFT_SKIP=1` (default off). Read once per process.
pub(in crate::decode40) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS41F_R12_DRAFT_SKIP").as_deref() == Ok("1"))
}

/// When a request stops asking for drafts and how often it asks again.
#[derive(Clone, Copy, Debug)]
pub(in crate::decode40) struct Policy {
    /// Consecutive verify steps that had model drafts and accepted none before a request no
    /// longer wants a draft.
    pub misses: u32,
    /// Steps without a draft after which such a request wants one again (the probe).
    pub probe: u32,
}

/// Offline replay of the official and the GSM8K run (`scripts/r12opt_draft_skip_sim.py`): with
/// 8..=32 misses and a probe every 16..=64 steps no accepted draft is lost on either corpus; 4
/// misses lose one token on the official one.
pub(in crate::decode40) const POLICY: Policy = Policy { misses: 16, probe: 32 };

/// One request's draft history.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::decode40) struct Need {
    misses: u32,
    without: u32,
}

impl Need {
    /// Whether the request wants the draft step after its next verify step. A new request does.
    pub(in crate::decode40) fn wants(self, policy: Policy) -> bool {
        self.misses < policy.misses || self.without >= policy.probe
    }

    /// The request's verify step: `drafted` when it verified model drafts (not placeholders),
    /// and how many of them it accepted.
    pub(in crate::decode40) fn verified(&mut self, drafted: bool, accepted: usize) {
        if drafted {
            self.misses = if accepted == 0 { self.misses.saturating_add(1) } else { 0 };
        }
    }

    /// The group's decision for the draft step after that verify step.
    pub(in crate::decode40) fn stepped(&mut self, drafted: bool) {
        self.without = if drafted { 0 } else { self.without.saturating_add(1) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const P: Policy = Policy { misses: 3, probe: 4 };

    /// One request alone in the group: the group's decision is its own vote. `accept(step)` is
    /// what a model draft would get at that verify step. Returns the steps that ran a draft.
    fn alone(steps: usize, accept: impl Fn(usize) -> usize) -> Vec<bool> {
        let mut need = Need::default();
        let mut have_draft = false;
        (0..steps).map(|step| {
            let wants = need.wants(P);
            need.verified(have_draft, if have_draft { accept(step) } else { 0 });
            need.stepped(wants);
            have_draft = wants;
            wants
        }).collect()
    }

    #[test]
    fn a_request_whose_drafts_are_accepted_always_wants_one() {
        assert!(alone(40, |step| step % 3).iter().all(|&ran| ran));
        // Two misses in a row stay under the limit.
        assert!(alone(40, |step| usize::from(step % 3 == 0)).iter().all(|&ran| ran));
    }

    #[test]
    fn a_dead_request_stops_after_the_limit_and_probes_at_the_interval() {
        let ran = alone(20, |_| 0);
        // Step 0 verifies placeholders; steps 1..=3 are the three misses, counted at the vote
        // of step 4; after that one draft step every `probe` skipped steps.
        let expect: Vec<bool> = (0..20).map(|step| step < 4 || (step >= 8 && (step - 8) % 5 == 0)).collect();
        assert_eq!(ran, expect);
    }

    #[test]
    fn a_probe_that_is_accepted_brings_the_drafts_back_one_step_later() {
        // Dead until step 8, accepted from the probe's verify step (9) on.
        let ran = alone(16, |step| usize::from(step >= 9));
        assert_eq!(&ran[..8], &[true, true, true, true, false, false, false, false]);
        // The probe runs after step 8; step 9's vote precedes its verify, so step 9 runs no
        // draft and step 10 verifies placeholders; from step 10 on every step drafts.
        assert_eq!(&ran[8..], &[true, false, true, true, true, true, true, true]);
    }

    #[test]
    fn steps_without_a_draft_do_not_count_as_misses() {
        let mut need = Need { misses: 2, without: 0 };
        for _ in 0..10 {
            need.verified(false, 0);
        }
        assert!(need.wants(P), "placeholders are not evidence against the draft model");
        need.verified(true, 0);
        assert!(!need.wants(P));
        need.verified(true, 2);
        assert!(need.wants(P));
    }

    #[test]
    fn a_group_drafts_when_any_request_wants_one() {
        // Another rank's live request keeps the draft step running; the dead request keeps
        // getting drafts, never has to probe, and stays dead.
        let mut dead = Need::default();
        let mut live = Need::default();
        for step in 0..50 {
            let group = dead.wants(P) || live.wants(P);
            assert!(group);
            dead.verified(step > 0, 0);
            live.verified(step > 0, 1);
            dead.stepped(group);
            live.stepped(group);
        }
        assert!(!dead.wants(P) && live.wants(P));
    }
}
