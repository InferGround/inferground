//! Prefill admission for the pinned no-prefix-sharing Pro DP8 recipe.

use super::{
    needs_prefill, Phase, ProScheduler, RankLocalStepPlan, RequestId, Result, ScheduleError, StepId,
    DP_OWNERS, MAX_PLANNER_SLOTS_PER_OWNER,
};
use std::{collections::VecDeque, sync::Arc};

const MAX_DELAY_PASSES: usize = 30;
const RECENT_ATTEMPTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionReason {
    NoPrefill,
    Ready,
    FirstSlotPressure,
    MixedRanks,
    SlotPressure,
    WaitLimit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmissionDecision {
    pub allow_new_prefill: [bool; DP_OWNERS],
    pub reason: AdmissionReason,
}

#[derive(Clone, Copy, Default)]
struct RankObservation {
    running: usize,
    waiting: usize,
    continued: bool,
    can_admit: bool,
    /// Waiting prompts this pass could start on the rank: the free slots and
    /// the prefill row budget (`prefill_admission_limit`).
    admissible: usize,
    /// `IG_PRO_DELAYER_LEGACY_ESTIMATE=1`: the estimate below as SGLang makes it.
    legacy_estimate: bool,
}

impl RankObservation {
    fn prefillable(self) -> bool {
        self.continued || self.can_admit
    }

    /// The batch size a rejected attempt records in `recent`. SGLang
    /// negotiates before its batch is built, so it bounds the size by the
    /// queue and the free slots. This planner knows the batch the pass would
    /// admit: with 8192-token prompts that is one prompt a rank, however long
    /// the queue. The queue bound fills the window with the queue length
    /// whenever prompts wait through delayed passes (a wave's requests
    /// arriving while some ranks still decode the previous one). Ready then
    /// needs all but `recent` slots free, and each rejection
    /// records the queue again, so the next wave is admitted only on WaitLimit.
    fn attempted(self) -> usize {
        if !self.prefillable() {
            0
        } else if self.legacy_estimate {
            self.waiting
                .max(1)
                .min((MAX_PLANNER_SLOTS_PER_OWNER - self.running).max(1))
        } else {
            self.admissible.max(1)
        }
    }
}

struct Pending {
    step: StepId,
    attempted: [usize; DP_OWNERS],
}

/// One coordinator owns the fixed DP8 admission decision. Queue-ratio and KV
/// watermark overrides are absent from the pinned formal reference recipe.
#[derive(Default)]
pub struct ProPrefillDelayer {
    recent: [VecDeque<usize>; DP_OWNERS],
    delayed: usize,
    bypassed_first_slot_pressure: bool,
    pending: Option<Pending>,
    /// The decision of a pass stopped for prefix-cache matches
    /// ([`Self::prepare_step_or_match`]), until [`Self::resume_after_match`].
    held_for_match: Option<AdmissionDecision>,
}

/// What [`ProPrefillDelayer::prepare_step_or_match`] did with a pass.
#[derive(Debug)]
pub enum PassOutcome {
    /// Planned as [`ProPrefillDelayer::prepare_step`] plans it.
    Planned(AdmissionDecision, Option<Arc<RankLocalStepPlan>>),
    /// The pass would admit these requests (owner, id), still waiting for their prefix-cache
    /// match ([`ProScheduler::pending_admissions`]). Nothing is planned yet: the serving layer
    /// matches them, sets their cached prefixes and calls
    /// [`ProPrefillDelayer::resume_after_match`], which plans the pass with this decision.
    MatchFirst(Vec<(usize, RequestId)>),
}

/// `IG_PRO_DELAYER_LEGACY_ESTIMATE=1` (A/B and fallback): rejected attempts
/// record SGLang's queue-bounded estimate (see [`RankObservation::attempted`]).
fn legacy_estimate() -> bool {
    #[cfg(test)]
    if let Some(legacy) = tests::LEGACY_ESTIMATE.with(|cell| cell.get()) {
        return legacy;
    }
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| crate::pro_host::settings::on("IG_PRO_DELAYER_LEGACY_ESTIMATE"))
}

/// `IG_PRO_HELD_LAST_DELAY=1` (off by default): [`ProPrefillDelayer::holds_next_admission`]
/// offers a held continuation pass up to the last delayed pass before WaitLimit (a margin of
/// one pass) instead of keeping one more ordinary delayed pass after it (two). The held pass
/// then runs at a count of at most `MAX_DELAY_PASSES - 2` and raises it to at most
/// `MAX_DELAY_PASSES - 1`, so it never takes the place of the WaitLimit release, and the
/// release pass number is the same.
pub(crate) fn held_last_delay() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::HELD_LAST_DELAY.with(|cell| cell.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::pro_host::settings::on("IG_PRO_HELD_LAST_DELAY"))
}

/// `MAX_DELAY_PASSES`; the exhaustive pass-sequence tests also use smaller bounds.
fn max_delay_passes() -> usize {
    #[cfg(test)]
    if let Some(bound) = tests::MAX_DELAY.with(|cell| cell.get()) {
        return bound;
    }
    MAX_DELAY_PASSES
}

impl ProPrefillDelayer {
    /// Take the planner's local snapshots before queue admission. The caller
    /// supplies per-rank readiness for new requests from its KV/memory budget.
    /// Continued chunks remain eligible independently of this gate.
    pub fn begin_pass(
        &mut self,
        scheduler: &ProScheduler,
        new_prefill_has_resources: [bool; DP_OWNERS],
    ) -> Result<AdmissionDecision> {
        if scheduler.config.slots_per_owner != MAX_PLANNER_SLOTS_PER_OWNER {
            return Err(ScheduleError::InvalidConfig);
        }
        let step = scheduler.next_step_id()?;
        let ranks = Self::observe(scheduler, new_prefill_has_resources);
        self.negotiate(step, ranks)
    }

    fn observe(
        scheduler: &ProScheduler,
        new_prefill_has_resources: [bool; DP_OWNERS],
    ) -> [RankObservation; DP_OWNERS] {
        std::array::from_fn(|owner| {
            let rank = &scheduler.ranks[owner];
            let mut resident = rank.slots.iter().filter_map(|slot| slot.request.as_ref());
            RankObservation {
                running: resident
                    .clone()
                    .filter(|request| !needs_prefill(request))
                    .count(),
                waiting: rank.waiting.len(),
                continued: resident.any(needs_prefill),
                can_admit: new_prefill_has_resources[owner]
                    && scheduler.prefill_admission_limit(owner) > 0,
                admissible: scheduler.prefill_admission_limit(owner),
                legacy_estimate: legacy_estimate(),
            }
        })
    }

    /// `negotiate`'s `Ready` branch, decided without its bookkeeping.
    fn ready(&self, ranks: &[RankObservation; DP_OWNERS]) -> bool {
        let running = ranks.iter().map(|rank| rank.running).max().unwrap_or(0);
        let recent = self.recent.iter().flatten().copied().max().unwrap_or(0);
        self.pending.is_none()
            && ranks.iter().all(|rank| rank.prefillable())
            && MAX_PLANNER_SLOTS_PER_OWNER - running >= recent
    }

    /// R2 E-19: plan the pass after the dispatched full-prefill `producer`
    /// now, as `prepare_step` would plan it once `producer` completes, when
    /// that pass admits a whole new prompt on every rank (`Ready`). The plan
    /// is the scheduler's dispatched future of `producer`; `None` changes
    /// nothing. The fixed native arena offers prefill resources on every rank.
    pub fn prefill_future(
        &mut self,
        scheduler: &mut ProScheduler,
        producer: StepId,
    ) -> Result<Option<Arc<RankLocalStepPlan>>> {
        let resources = [true; DP_OWNERS];
        scheduler.plan_prefill_future(producer, |scheduler| {
            if !self.ready(&Self::observe(scheduler, resources)) {
                return Ok(None);
            }
            // Prefix cache: a pass that admits requests still waiting for their match is
            // left to an ordinary pass, which matches them first.
            if !scheduler.pending_admissions(resources).is_empty() {
                return Ok(None);
            }
            let (decision, plan) = self.prepare_step(scheduler, resources)?;
            if decision.reason != AdmissionReason::Ready {
                return Err(ScheduleError::WrongStep);
            }
            Ok(plan)
        })
    }

    fn negotiate(
        &mut self,
        step: StepId,
        ranks: [RankObservation; DP_OWNERS],
    ) -> Result<AdmissionDecision> {
        if self.pending.is_some() {
            return Err(ScheduleError::InFlight);
        }
        let candidates = ranks.iter().filter(|rank| rank.prefillable()).count();
        let running = ranks.iter().map(|rank| rank.running).max().unwrap_or(0);
        let free_slots = MAX_PLANNER_SLOTS_PER_OWNER - running;
        let recent = self.recent.iter().flatten().copied().max().unwrap_or(0);
        let reason = if candidates == 0 {
            AdmissionReason::NoPrefill
        } else if candidates < DP_OWNERS {
            self.delay(AdmissionReason::MixedRanks)
        } else if free_slots >= recent {
            AdmissionReason::Ready
        } else if !self.bypassed_first_slot_pressure {
            self.bypassed_first_slot_pressure = true;
            AdmissionReason::FirstSlotPressure
        } else {
            self.delay(AdmissionReason::SlotPressure)
        };
        let allow = !matches!(
            reason,
            AdmissionReason::MixedRanks | AdmissionReason::SlotPressure
        );
        if allow {
            self.delayed = 0;
        }
        self.pending = Some(Pending {
            step,
            attempted: ranks.map(RankObservation::attempted),
        });
        Ok(AdmissionDecision {
            allow_new_prefill: ranks.map(|rank| allow && rank.can_admit),
            reason,
        })
    }

    fn delay(&mut self, reason: AdmissionReason) -> AdmissionReason {
        if self.delayed < max_delay_passes() - 1 {
            self.delayed += 1;
            reason
        } else {
            AdmissionReason::WaitLimit
        }
    }

    /// Observe the actual nonempty prefill batch when one was planned.
    /// Rejected attempts contribute the same bounded estimate as SGLang.
    /// Idle and decode-only passes without a prefill attempt leave history intact.
    pub fn finish_pass(&mut self, plan: Option<&RankLocalStepPlan>) -> Result<()> {
        let pending = self.pending.as_ref().ok_or(ScheduleError::WrongStep)?;
        if plan.is_some_and(|plan| plan.id != pending.step) {
            return Err(ScheduleError::WrongStep);
        }
        let pending = self.pending.take().expect("pass was checked");
        for (owner, attempted) in pending.attempted.into_iter().enumerate() {
            let actual = plan
                .filter(|plan| plan.rank_modes[owner] == Some(Phase::Prefill))
                .map_or(0, |plan| plan.ranks[owner].sequences.len());
            let observed = if actual > 0 { actual } else { attempted };
            if observed > 0 {
                self.record(owner, observed);
            }
        }
        Ok(())
    }

    fn record(&mut self, owner: usize, count: usize) {
        let recent = &mut self.recent[owner];
        if recent.len() == RECENT_ATTEMPTS {
            recent.pop_front();
        }
        recent.push_back(count);
    }

    /// The reason `negotiate` would give for `ranks`, without its bookkeeping
    /// (`None`: no candidate).
    fn would_delay(&self, ranks: &[RankObservation; DP_OWNERS]) -> Option<bool> {
        let candidates = ranks.iter().filter(|rank| rank.prefillable()).count();
        let running = ranks.iter().map(|rank| rank.running).max().unwrap_or(0);
        let recent = self.recent.iter().flatten().copied().max().unwrap_or(0);
        if candidates == 0 {
            None
        } else if candidates < DP_OWNERS {
            Some(true)
        } else if MAX_PLANNER_SLOTS_PER_OWNER - running >= recent {
            Some(false)
        } else {
            Some(self.bypassed_first_slot_pressure)
        }
    }

    /// Whether the next ordinary pass would hold new
    /// prefill back (MixedRanks or SlotPressure) with room for one more delayed pass
    /// before WaitLimit releases it. A verify continuation in that pass's place then
    /// delays no prefill the policy would admit: the continuation pass counts as one of
    /// the delayed passes ([`Self::prepare_held_step`]), so the bound of
    /// MAX_DELAY_PASSES holds as before.
    /// By default the held pass also leaves room for one more ordinary delayed pass after
    /// it; [`held_last_delay`] drops that pass.
    pub fn holds_next_admission(&self, scheduler: &ProScheduler) -> bool {
        self.holds_next(&Self::observe(scheduler, [true; DP_OWNERS]))
    }

    /// [`Self::holds_next_admission`] for observed `ranks`.
    fn holds_next(&self, ranks: &[RankObservation; DP_OWNERS]) -> bool {
        let margin = if held_last_delay() { 1 } else { 2 };
        self.pending.is_none()
            && self.would_delay(ranks) == Some(true)
            && self.delayed + margin < max_delay_passes()
    }

    /// The pass of a verify continuation granted under
    /// [`Self::holds_next_admission`]. It admits no new prefill (the workers already run
    /// the step). A pass that would delay counts as delayed, as `negotiate` counts it; one
    /// that would admit (the state changed since the grant) leaves the count, the
    /// first-slot-pressure bypass and the release to the next ordinary pass; one without
    /// candidates resets the count as `negotiate` does.
    pub fn prepare_held_step(
        &mut self,
        scheduler: &mut ProScheduler,
    ) -> Result<(AdmissionDecision, Option<Arc<RankLocalStepPlan>>)> {
        if scheduler.config.slots_per_owner != MAX_PLANNER_SLOTS_PER_OWNER {
            return Err(ScheduleError::InvalidConfig);
        }
        if self.pending.is_some() {
            return Err(ScheduleError::InFlight);
        }
        let step = scheduler.next_step_id()?;
        let decision = self.begin_held_pass(step, Self::observe(scheduler, [true; DP_OWNERS]));
        let plan = scheduler.prepare_rank_local_step(decision.allow_new_prefill);
        self.finish_pass(plan.as_ref().ok().and_then(Option::as_deref))?;
        Ok((decision, plan?))
    }

    /// [`Self::prepare_held_step`]'s decision and bookkeeping for observed `ranks`.
    fn begin_held_pass(&mut self, step: StepId, ranks: [RankObservation; DP_OWNERS]) -> AdmissionDecision {
        let reason = match self.would_delay(&ranks) {
            None => {
                self.delayed = 0;
                AdmissionReason::NoPrefill
            }
            Some(true) => self.delay(AdmissionReason::MixedRanks),
            Some(false) => AdmissionReason::Ready,
        };
        self.pending = Some(Pending { step, attempted: ranks.map(RankObservation::attempted) });
        AdmissionDecision { allow_new_prefill: [false; DP_OWNERS], reason }
    }

    /// Prefix cache: [`Self::prepare_step`], except that a pass whose admissions include
    /// requests still waiting for their prefix-cache match stops before planning and returns
    /// them ([`PassOutcome::MatchFirst`]); the pass's decision and bookkeeping wait for
    /// [`Self::resume_after_match`]. The serving layer matches only at such a pass, where the
    /// running graph episode ends for the prefill anyway, instead of on arrival.
    pub fn prepare_step_or_match(
        &mut self,
        scheduler: &mut ProScheduler,
        new_prefill_has_resources: [bool; DP_OWNERS],
    ) -> Result<PassOutcome> {
        if self.held_for_match.is_some() {
            return Err(ScheduleError::InFlight);
        }
        let decision = self.begin_pass(scheduler, new_prefill_has_resources)?;
        let pending = scheduler.pending_admissions(decision.allow_new_prefill);
        if !pending.is_empty() {
            self.held_for_match = Some(decision);
            return Ok(PassOutcome::MatchFirst(pending));
        }
        let unused_release = scheduler.admissions_wait_for_prefill_turn(decision.allow_new_prefill);
        let plan = scheduler.prepare_rank_local_step(decision.allow_new_prefill);
        self.finish_pass(plan.as_ref().ok().and_then(Option::as_deref))?;
        if unused_release {
            self.keep_release();
        }
        Ok(PassOutcome::Planned(decision, plan?))
    }

    /// A pass released new prefill, but the requests it would admit wait for their match until
    /// their prefill turn (a long prompt held by the long prefill limit, or a decode pass after
    /// a prefill pass; [`ProScheduler::pending_admissions`]). The release is kept for the next
    /// pass instead of spent: the next pass that would delay releases again, until one matches
    /// and admits them. Only with [`ProScheduler::enable_prefill_chunk_sharing`].
    ///
    /// SGLang (297e54fd105e) counts the delay only at passes that build a prefill batch: a pass
    /// its prefill-decode interval defers skips `get_new_batch_prefill` and so the delayer
    /// (scheduler.py:3972); a mid-chunk rank reports itself prefillable and runs its chunk
    /// whatever the verdict (schedule_policy.py:1160); new requests take the pass's verdict
    /// (schedule_policy.py:1306, 1446). A release therefore always falls on a prefill pass
    /// there. This delayer counts every pass, so a release may fall on a pass that is not the
    /// waiting requests' prefill turn; keeping it until that turn bounds their wait by one
    /// release and one interval, where SGLang's is `max_delay_passes` prefill passes.
    fn keep_release(&mut self) {
        self.delayed = max_delay_passes().saturating_sub(1);
    }

    /// Shortest prefill first: the requests the pass [`Self::prepare_step_or_match`] stopped
    /// would admit now that the owners' lookups ordered their queues
    /// ([`ProScheduler::set_waiting_prefixes`]). Match these, then resume.
    pub fn admissions_after_lookup(&self, scheduler: &ProScheduler) -> Result<Vec<(usize, RequestId)>> {
        let decision = self.held_for_match.ok_or(ScheduleError::WrongStep)?;
        Ok(scheduler.pending_admissions(decision.allow_new_prefill))
    }

    /// Plan the pass [`Self::prepare_step_or_match`] stopped, with its decision, once every
    /// request it returned has its match ([`ProScheduler::set_cached_prefix`]).
    pub fn resume_after_match(
        &mut self,
        scheduler: &mut ProScheduler,
    ) -> Result<(AdmissionDecision, Option<Arc<RankLocalStepPlan>>)> {
        let decision = self.held_for_match.ok_or(ScheduleError::WrongStep)?;
        if !scheduler.pending_admissions(decision.allow_new_prefill).is_empty() {
            return Err(ScheduleError::WrongStep);
        }
        self.held_for_match = None;
        let plan = scheduler.prepare_rank_local_step(decision.allow_new_prefill);
        self.finish_pass(plan.as_ref().ok().and_then(Option::as_deref))?;
        Ok((decision, plan?))
    }

    /// Run one policy pass through the unchanged rank-local planner.
    pub fn prepare_step(
        &mut self,
        scheduler: &mut ProScheduler,
        new_prefill_has_resources: [bool; DP_OWNERS],
    ) -> Result<(AdmissionDecision, Option<Arc<RankLocalStepPlan>>)> {
        let decision = self.begin_pass(scheduler, new_prefill_has_resources)?;
        let plan = scheduler.prepare_rank_local_step(decision.allow_new_prefill);
        self.finish_pass(plan.as_ref().ok().and_then(Option::as_deref))?;
        Ok((decision, plan?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// Overrides `IG_PRO_DELAYER_LEGACY_ESTIMATE` on this test thread.
        pub(super) static LEGACY_ESTIMATE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        /// Overrides `IG_PRO_HELD_LAST_DELAY` on this test thread.
        pub(super) static HELD_LAST_DELAY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        /// Overrides `MAX_DELAY_PASSES` on this test thread.
        pub(super) static MAX_DELAY: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    }
    use crate::pro_schedule::{Config, Finish, RankCompletion, RankLocalMode, SequenceCompletion};

    fn observe(
        policy: &mut ProPrefillDelayer,
        ranks: [RankObservation; DP_OWNERS],
    ) -> AdmissionDecision {
        let decision = policy
            .negotiate(
                StepId {
                    epoch: 1,
                    ordinal: 1,
                },
                ranks,
            )
            .unwrap();
        policy.finish_pass(None).unwrap();
        decision
    }

    /// Continuation passes in place of delayed ones keep the policy's bound:
    /// a prompt waiting on one rank alone (MixedRanks) is still admitted on the
    /// thirtieth pass, counting the continuation passes; the delayer offers a held pass
    /// only with room for one more delay after it.
    #[test]
    fn held_continuation_passes_count_as_delays_and_keep_the_release_bound() {
        HELD_LAST_DELAY.with(|cell| cell.set(Some(false)));
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.submit(0, vec![5; 40], 8).unwrap();
        let mut policy = ProPrefillDelayer::default();
        let mut passes = 0;
        while policy.holds_next_admission(&scheduler) {
            let (decision, plan) = policy.prepare_held_step(&mut scheduler).unwrap();
            assert_eq!(decision.allow_new_prefill, [false; DP_OWNERS]);
            assert_eq!(decision.reason, AdmissionReason::MixedRanks);
            assert!(plan.is_none());
            passes += 1;
        }
        assert_eq!(passes, MAX_DELAY_PASSES - 2);
        let admitted = loop {
            let (decision, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
            passes += 1;
            if let Some(plan) = plan {
                assert_eq!(decision.reason, AdmissionReason::WaitLimit);
                break plan;
            }
            assert_eq!(decision.reason, AdmissionReason::MixedRanks);
        };
        assert_eq!(passes, MAX_DELAY_PASSES);
        assert_eq!(admitted.rank_modes[0], Some(Phase::Prefill));
    }

    /// `IG_PRO_HELD_LAST_DELAY=1`: held passes run up to the last delayed pass, and the
    /// prompt is still admitted on the thirtieth pass, now the first ordinary one.
    #[test]
    fn with_the_last_delay_held_continuations_run_up_to_the_release_pass() {
        HELD_LAST_DELAY.with(|cell| cell.set(Some(true)));
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.submit(0, vec![5; 40], 8).unwrap();
        let mut policy = ProPrefillDelayer::default();
        let mut passes = 0;
        while policy.holds_next_admission(&scheduler) {
            let (decision, plan) = policy.prepare_held_step(&mut scheduler).unwrap();
            assert_eq!(decision.allow_new_prefill, [false; DP_OWNERS]);
            assert_eq!(decision.reason, AdmissionReason::MixedRanks);
            assert!(plan.is_none());
            passes += 1;
        }
        assert_eq!((passes, policy.delayed), (MAX_DELAY_PASSES - 1, MAX_DELAY_PASSES - 1));
        let (decision, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
        assert_eq!(decision.reason, AdmissionReason::WaitLimit);
        assert_eq!(plan.unwrap().rank_modes[0], Some(Phase::Prefill));
        assert_eq!(passes + 1, MAX_DELAY_PASSES);
        HELD_LAST_DELAY.with(|cell| cell.set(None));
    }

    /// What a query or a pass of [`Walk`] sees, by the class `negotiate` gives it. Rank 0
    /// always has a prompt waiting that it can admit.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Seen {
        /// Rank 1 decodes with no prompt waiting: MixedRanks.
        Mixed,
        /// Every rank waits, with fewer free slots than the recent attempts: SlotPressure
        /// (FirstSlotPressure while the bypass is unused).
        Pressure,
        /// Every rank waits with the slots free: Ready.
        Ready,
    }

    impl Seen {
        const ALL: [Seen; 3] = [Seen::Mixed, Seen::Pressure, Seen::Ready];

        fn ranks(self) -> [RankObservation; DP_OWNERS] {
            let waiting = |running| RankObservation {
                running, waiting: 4, can_admit: true, admissible: WINDOW, ..RankObservation::default()
            };
            let mut ranks = [RankObservation::default(); DP_OWNERS];
            match self {
                Seen::Mixed => ranks[1].running = MAX_PLANNER_SLOTS_PER_OWNER - 1,
                Seen::Pressure => ranks = [waiting(MAX_PLANNER_SLOTS_PER_OWNER - 1); DP_OWNERS],
                Seen::Ready => ranks = [waiting(0); DP_OWNERS],
            }
            ranks[0] = waiting(0);
            ranks
        }

        /// Whether a continuation chain that saw `self` can see `next` at its next query or
        /// pass. Only decode steps run in a chain: waiting prompts and free slots only grow,
        /// so a candidate rank stays one. The recent attempts can grow (the held pass records
        /// its attempts), so a chain can go from Ready back to SlotPressure.
        fn in_chain_to(self, next: Seen) -> bool {
            match self {
                Seen::Mixed => true,
                Seen::Pressure | Seen::Ready => matches!(next, Seen::Pressure | Seen::Ready),
            }
        }
    }

    /// The recent-attempt window [`Walk`] pins: each [`Seen`] then has the class it names.
    const WINDOW: usize = 4;
    /// The held passes a [`Walk`] path may have that find a state the policy would admit.
    /// Each one leaves the count alone, so nothing in the delayer bounds them; in the
    /// serving loop each needs more free slots than the recent attempts after the
    /// previous one, and free slots only grow inside a chain.
    const MAX_UNCOUNTED: usize = 2;

    #[derive(Debug, Default, PartialEq, Eq)]
    struct Worst {
        /// The latest admission on a path without held passes that found an admitting state.
        strict: usize,
        /// The latest admission on any path.
        any: usize,
        /// The highest count a held pass ran at.
        held_at: Option<usize>,
    }

    /// Every pass sequence a prompt waiting on rank 0 can meet, from every count and bypass
    /// state, through the delayer's own decisions (`negotiate`, `holds_next`,
    /// `begin_held_pass`, `finish_pass`) under the current switches and bound. At each pass
    /// the serving loop runs an ordinary pass (no continuation asked, or one refused), or
    /// asks for a continuation and, when granted, runs the held pass. With `memo`, a state
    /// already walked (count, bypass, chain, passes, uncounted held passes: everything the
    /// asserted properties depend on) is not walked again; without it every path is walked.
    struct Walk {
        bound: usize,
        memo: Option<std::collections::HashSet<(usize, bool, Option<Seen>, usize, usize)>>,
        worst: Worst,
        paths: u64,
    }

    impl Walk {
        fn run(bound: usize, memo: bool) -> (Worst, u64) {
            let mut walk = Walk { bound, memo: memo.then(Default::default), worst: Worst::default(), paths: 0 };
            for delayed in 0..bound {
                for bypassed in [false, true] {
                    walk.walk(delayed, bypassed, None, 0, 0);
                }
            }
            (walk.worst, walk.paths)
        }

        fn policy(delayed: usize, bypassed: bool) -> ProPrefillDelayer {
            let mut policy =
                ProPrefillDelayer { delayed, bypassed_first_slot_pressure: bypassed, ..ProPrefillDelayer::default() };
            policy.recent[0].push_back(WINDOW);
            policy
        }

        /// `passes` passes have not admitted the prompt, `uncounted` of them held passes that
        /// found an admitting state; `chain`: what the running continuation chain saw last.
        fn walk(&mut self, delayed: usize, bypassed: bool, chain: Option<Seen>, passes: usize, uncounted: usize) {
            if let Some(memo) = &mut self.memo {
                if !memo.insert((delayed, bypassed, chain, passes, uncounted)) {
                    return;
                }
            }
            // Every pass but the uncounted held ones raises the count, which stops below the bound.
            assert!(passes < self.bound + uncounted, "not admitted after {passes} passes ({uncounted} uncounted)");
            const STEP: StepId = StepId { epoch: 1, ordinal: 1 };
            for seen in Seen::ALL.into_iter().filter(|&seen| chain.is_none_or(|at| at.in_chain_to(seen))) {
                let mut policy = Self::policy(delayed, bypassed);
                let decision = policy.negotiate(STEP, seen.ranks()).unwrap();
                policy.finish_pass(None).unwrap();
                if decision.allow_new_prefill[0] {
                    self.admitted(passes + 1, uncounted);
                } else {
                    assert!(matches!(decision.reason, AdmissionReason::MixedRanks | AdmissionReason::SlotPressure));
                    assert_eq!(policy.delayed, delayed + 1);
                    self.walk(policy.delayed, policy.bypassed_first_slot_pressure, None, passes + 1, uncounted);
                }

                if !Self::policy(delayed, bypassed).holds_next(&seen.ranks()) {
                    continue;
                }
                for held in Seen::ALL.into_iter().filter(|&held| seen.in_chain_to(held)) {
                    // Never in place of the pass where `delay` gives WaitLimit.
                    assert!(delayed + 1 < self.bound, "a held pass at count {delayed}");
                    let mut policy = Self::policy(delayed, bypassed);
                    let decision = policy.begin_held_pass(STEP, held.ranks());
                    policy.finish_pass(None).unwrap();
                    assert_eq!(decision.allow_new_prefill, [false; DP_OWNERS]);
                    assert_ne!(decision.reason, AdmissionReason::WaitLimit);
                    self.worst.held_at = self.worst.held_at.max(Some(delayed));
                    // It counts exactly when an ordinary pass would delay; one that would
                    // admit leaves the count and the bypass alone.
                    let holds = match held {
                        Seen::Mixed => true,
                        Seen::Pressure => bypassed,
                        Seen::Ready => false,
                    };
                    assert_eq!(policy.delayed, delayed + usize::from(holds), "held pass at {held:?}");
                    assert_eq!(policy.bypassed_first_slot_pressure, bypassed);
                    let uncounted = uncounted + usize::from(!holds);
                    if uncounted <= MAX_UNCOUNTED {
                        self.walk(policy.delayed, policy.bypassed_first_slot_pressure, Some(held), passes + 1, uncounted);
                    }
                }
            }
        }

        fn admitted(&mut self, pass: usize, uncounted: usize) {
            assert!(pass <= self.bound + uncounted, "admitted on pass {pass} ({uncounted} uncounted)");
            if uncounted == 0 {
                self.worst.strict = self.worst.strict.max(pass);
            }
            self.worst.any = self.worst.any.max(pass);
            self.paths += 1;
        }
    }

    /// Every pass sequence, with each switch setting and bound: the prompt is admitted by pass
    /// `bound` unless held passes found an admitting state (then one pass later for each), a
    /// held pass never runs where `delay` gives WaitLimit, and no path goes on without the
    /// admission. The margin switch moves the last held pass from count bound - 3 to bound - 2
    /// and leaves the latest admission as it was. Bounds 2..=6 and MAX_DELAY_PASSES with the
    /// memo; bounds 2..=4 also path by path, which must find the same worst cases.
    #[test]
    fn every_pass_sequence_admits_by_the_bound_and_never_holds_the_release_pass() {
        for last_delay in [false, true] {
            HELD_LAST_DELAY.with(|cell| cell.set(Some(last_delay)));
            let margin = if last_delay { 1 } else { 2 };
            for bound in (2..=6).chain([MAX_DELAY_PASSES]) {
                MAX_DELAY.with(|cell| cell.set(Some(bound)));
                let (worst, _) = Walk::run(bound, true);
                let context = format!("last delay {last_delay}, bound {bound}");
                let grants = bound > margin;
                assert_eq!(worst.strict, bound, "{context}");
                assert_eq!(worst.any, if grants { bound + MAX_UNCOUNTED } else { bound }, "{context}");
                assert_eq!(worst.held_at, grants.then(|| bound - margin - 1), "{context}");
                if bound <= 4 {
                    let (every, paths) = Walk::run(bound, false);
                    assert_eq!(every, worst, "{context}");
                    assert!(paths > 0, "{context}");
                }
            }
        }
        MAX_DELAY.with(|cell| cell.set(None));
        HELD_LAST_DELAY.with(|cell| cell.set(None));
    }

    #[test]
    fn a_held_pass_that_would_admit_leaves_the_count_and_the_bypass_alone() {
        // Every rank waits with the slots free: an ordinary pass would admit (Ready).
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        for owner in 0..DP_OWNERS {
            scheduler.submit(owner, vec![5; 40], 8).unwrap();
        }
        let mut policy = ProPrefillDelayer::default();
        policy.delayed = 3;
        assert!(!policy.holds_next_admission(&scheduler));
        let (decision, plan) = policy.prepare_held_step(&mut scheduler).unwrap();
        assert_eq!((decision.reason, decision.allow_new_prefill), (AdmissionReason::Ready, [false; DP_OWNERS]));
        assert!(plan.is_none());
        assert_eq!((policy.delayed, policy.bypassed_first_slot_pressure), (3, false));
        let (decision, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
        assert_eq!(decision.reason, AdmissionReason::Ready);
        assert!(plan.is_some_and(|plan| plan.rank_modes == [Some(Phase::Prefill); DP_OWNERS]));
    }

    #[test]
    fn mixed_wait_releases_on_thirtieth_pass_and_resets_without_candidates() {
        let mut policy = ProPrefillDelayer::default();
        let mut ranks = [RankObservation::default(); DP_OWNERS];
        ranks[0] = RankObservation {
            running: 31,
            waiting: 4,
            can_admit: true,
            continued: false,
            admissible: 1,
            ..RankObservation::default()
        };
        for _ in 0..29 {
            let decision = observe(&mut policy, ranks);
            assert_eq!(decision.reason, AdmissionReason::MixedRanks);
            assert_eq!(decision.allow_new_prefill, [false; DP_OWNERS]);
        }
        let released = observe(&mut policy, ranks);
        assert_eq!(released.reason, AdmissionReason::WaitLimit);
        assert_eq!(
            released.allow_new_prefill,
            [true, false, false, false, false, false, false, false]
        );
        assert_eq!(
            observe(&mut policy, ranks).reason,
            AdmissionReason::MixedRanks
        );
        assert_eq!(
            observe(&mut policy, [RankObservation::default(); DP_OWNERS]).reason,
            AdmissionReason::NoPrefill
        );
        assert_eq!(policy.delayed, 0);
        assert!(policy.recent[0].iter().all(|&count| count == 1));
    }

    #[test]
    fn all_ranks_use_recent_global_max_and_first_pressure_bypass_once() {
        let mut policy = ProPrefillDelayer::default();
        policy.record(6, 7);
        for _ in 0..32 {
            observe(&mut policy, [RankObservation::default(); DP_OWNERS]);
        }
        assert_eq!(policy.recent[6].len(), 1);
        let all = [RankObservation {
            running: 31,
            waiting: 1,
            can_admit: true,
            continued: false,
            admissible: 1,
            ..RankObservation::default()
        }; DP_OWNERS];
        assert_eq!(
            observe(&mut policy, all).reason,
            AdmissionReason::FirstSlotPressure
        );
        for _ in 0..15 {
            assert_eq!(
                observe(&mut policy, all).reason,
                AdmissionReason::SlotPressure
            );
        }
        assert_eq!(observe(&mut policy, all).reason, AdmissionReason::Ready);
    }

    fn full_completions(plan: &RankLocalStepPlan) -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter()
                .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: span.sample.then_some(11 + owner as i32) })
                .collect(),
        })
    }

    fn full_planner(per_rank: usize, max_output: usize) -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        for request in 0..per_rank {
            for owner in 0..DP_OWNERS {
                scheduler.submit(owner, vec![(request * DP_OWNERS + owner) as i32; 8192], max_output).unwrap();
            }
        }
        scheduler
    }

    /// Prefix cache: a pass that admits requests still waiting for their match stops before
    /// planning; once they have it, the pass plans exactly what the same pass without the
    /// deferral plans, and the delayer's history stays the same.
    #[test]
    fn a_pass_stopped_for_matches_plans_as_the_pass_without_them() {
        let mut plain = full_planner(2, 4);
        let mut plain_policy = ProPrefillDelayer::default();
        let mut deferred = full_planner(0, 4);
        for request in 0..2 {
            for owner in 0..DP_OWNERS {
                let id = deferred.submit(owner, vec![(request * DP_OWNERS + owner) as i32; 8192], 4).unwrap();
                deferred.defer_to_match(owner, id).unwrap();
            }
        }
        let mut policy = ProPrefillDelayer::default();
        let mut stops = 0;
        for _ in 0..8 {
            let (expected_decision, expected) = plain_policy.prepare_step(&mut plain, [true; DP_OWNERS]).unwrap();
            let (decision, plan) = match policy.prepare_step_or_match(&mut deferred, [true; DP_OWNERS]).unwrap() {
                PassOutcome::Planned(decision, plan) => (decision, plan),
                PassOutcome::MatchFirst(pending) => {
                    stops += 1;
                    assert!(!pending.is_empty());
                    assert!(matches!(policy.prepare_step_or_match(&mut deferred, [true; DP_OWNERS]),
                                     Err(ScheduleError::InFlight)));
                    assert!(matches!(policy.resume_after_match(&mut deferred), Err(ScheduleError::WrongStep)),
                            "not before every match is in");
                    for (owner, request) in pending {
                        deferred.set_cached_prefix(owner, request, 0).unwrap();
                    }
                    policy.resume_after_match(&mut deferred).unwrap()
                }
            };
            assert_eq!(decision, expected_decision);
            match (expected, plan) {
                (None, None) => break,
                (Some(expected), Some(plan)) => {
                    assert_eq!(plan, expected);
                    plain.mark_dispatched(expected.id).unwrap();
                    plain.complete_step(expected.id, &full_completions(&expected)).unwrap();
                    deferred.mark_dispatched(plan.id).unwrap();
                    deferred.complete_step(plan.id, &full_completions(&plan)).unwrap();
                }
                (expected, plan) => panic!("planned {plan:?}, expected {expected:?}"),
            }
        }
        assert_eq!(stops, 2, "one stop per wave");
        assert_eq!((&policy.recent, policy.delayed), (&plain_policy.recent, plain_policy.delayed));
    }

    /// Prefix cache: no prefill future admits requests still waiting for their match; the next
    /// ordinary pass matches them first.
    #[test]
    fn no_prefill_future_admits_requests_waiting_for_their_match() {
        for defer in [false, true] {
            let mut scheduler = full_planner(1, 4);
            let mut policy = ProPrefillDelayer::default();
            let (_, first) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
            let plan = first.unwrap();
            scheduler.mark_dispatched(plan.id).unwrap();
            for owner in 0..DP_OWNERS {
                let id = scheduler.submit(owner, vec![50 + owner as i32; 8192], 4).unwrap();
                if defer {
                    scheduler.defer_to_match(owner, id).unwrap();
                }
            }
            let future = policy.prefill_future(&mut scheduler, plan.id).unwrap();
            assert_eq!(future.is_some(), !defer, "defer {defer}");
        }
    }

    /// The prefix-cache release planner with long requests and the long prefill limit: 1024
    /// variable rows with the unpadded tails, no mixed steps, chunks of long requests every
    /// `interval` decode passes.
    fn long_match_planner(interval: usize) -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(5, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        scheduler.enable_variable_unpadded_tails().unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler.enable_long_requests(9068).unwrap();
        scheduler.enable_long_prefill_interval(interval).unwrap();
        scheduler.enable_prefill_chunk_sharing().unwrap();
        scheduler
    }

    /// One pass as the serving planner runs it with the prefix cache: a pass stopped for
    /// matches gets them (all misses) and resumes; the plan is dispatched and completed.
    fn match_pass(policy: &mut ProPrefillDelayer, scheduler: &mut ProScheduler) -> AdmissionDecision {
        let (decision, plan) = match policy.prepare_step_or_match(scheduler, [true; DP_OWNERS]).unwrap() {
            PassOutcome::Planned(decision, plan) => (decision, plan),
            PassOutcome::MatchFirst(pending) => {
                for (owner, request) in pending {
                    scheduler.set_cached_prefix(owner, request, 0).unwrap();
                }
                policy.resume_after_match(scheduler).unwrap()
            }
        };
        let plan = plan.expect("decode work on every owner");
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap();
        decision
    }

    /// Passes until owner 0's queue is empty (at most `limit`).
    fn passes_to_admission(policy: &mut ProPrefillDelayer, scheduler: &mut ProScheduler, limit: usize) -> usize {
        for pass in 1..=limit {
            match_pass(policy, scheduler);
            if scheduler.waiting_counts()[0] == 0 {
                return pass;
            }
        }
        limit + 1
    }

    /// Prefix cache with the long prefill limit: owner 0 prefills a cold long prompt alone
    /// (MixedRanks), every owner decodes, and a long prompt arrives on owner 0. The delayer
    /// releases new prefill once in `MAX_DELAY_PASSES` passes, and a long prompt is matched
    /// only at a pass where its first chunk could run (the interval open, after a decode pass).
    /// The release is kept for that pass, so the prompt is admitted within one release and one
    /// interval whatever pass it arrives at. (SGLang counts the delay only at passes that build
    /// a prefill batch, so a release always falls on such a pass there.)
    #[test]
    fn a_long_prompt_behind_a_lone_long_prefill_is_admitted_within_a_release_and_an_interval() {
        let interval = 16;
        let bound = MAX_DELAY_PASSES + interval + 2;
        let mut waits = Vec::new();
        for arrival in 0..2 * (interval + 1) {
            let mut scheduler = long_match_planner(interval);
            let mut policy = ProPrefillDelayer::default();
            for owner in 0..DP_OWNERS {
                for request in 0..2 {
                    scheduler.submit(owner, vec![(1 + 2 * owner + request) as i32; 64], 4000).unwrap();
                }
            }
            for _ in 0..4 {
                match_pass(&mut policy, &mut scheduler);
            }
            assert_eq!(scheduler.waiting_counts(), [0; DP_OWNERS], "every owner decodes");
            let cold = scheduler.submit(0, vec![90; 100_000], 8).unwrap();
            scheduler.defer_to_match(0, cold).unwrap();
            assert!(passes_to_admission(&mut policy, &mut scheduler, 2000) <= 2000, "the cold prompt starts");
            for _ in 0..arrival {
                match_pass(&mut policy, &mut scheduler);
            }
            let follow = scheduler.submit(0, vec![91; 12_000], 8).unwrap();
            scheduler.defer_to_match(0, follow).unwrap();
            waits.push(passes_to_admission(&mut policy, &mut scheduler, 2000));
        }
        assert!(waits.iter().all(|&wait| wait <= bound), "passes to admission by arrival {waits:?}, bound {bound}");
    }

    /// Every step planned for a fixed arrival sequence, as the serving planner plans it with the
    /// prefix cache (look the waiting requests up, match, resume): the steps and an FNV-1a hash of
    /// each pass's reason, waiting counts and spans. Multi-turn arrivals: mostly short uncached
    /// work behind long hits, some long prompts without one; a virtual clock.
    fn replayed_plans(scheduler: &mut ProScheduler) -> (usize, u64) {
        let mut policy = ProPrefillDelayer::default();
        let (mut hash, mut seed) = (0xcbf2_9ce4_8422_2325u64, 1u64);
        let mut mix = |text: String| for byte in text.bytes() { hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3) };
        let mut draw = |below: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as usize % below
        };
        // (arrival ms, prompt rows, cached rows, output)
        let mut at = 0;
        let requests: Vec<(usize, usize, usize, usize)> = (0..500).map(|_| {
            at += draw(260);
            let uncached = match draw(20) { 0 => 9_300 + draw(60_000), 1..=5 => 2_000 + draw(9_000), _ => 1 + draw(1_500) };
            let cached = if uncached < 9_300 { draw(300) * 256 } else { 0 };
            (at, cached + uncached, cached, 8 + draw(120))
        }).collect();
        let mut cached = std::collections::HashMap::new();
        let (mut now, mut next, mut steps, mut live) = (0usize, 0usize, 0usize, [0usize; DP_OWNERS]);
        while next < requests.len() || live.iter().any(|&count| count > 0) {
            while next < requests.len() && requests[next].0 <= now {
                let (_, rows, hit, output) = requests[next];
                let owner = (0..DP_OWNERS).min_by_key(|&owner| (live[owner], (owner + next) % DP_OWNERS)).unwrap();
                let id = scheduler.submit(owner, vec![7; if rows == 8192 { 8191 } else { rows }], output).unwrap();
                scheduler.defer_to_match(owner, id).unwrap();
                cached.insert(id.ordinal, hit);
                live[owner] += 1;
                next += 1;
            }
            let (reason, plan) = match policy.prepare_step_or_match(scheduler, [true; DP_OWNERS]).unwrap() {
                PassOutcome::Planned(decision, plan) => (decision.reason, plan),
                PassOutcome::MatchFirst(mut pending) => {
                    let look_up = scheduler.waiting_to_look_up(&pending);
                    if !look_up.is_empty() {
                        let hits: Vec<_> = look_up.into_iter().map(|(owner, id)| (owner, id, cached[&id.ordinal])).collect();
                        scheduler.set_waiting_prefixes(&hits).unwrap();
                        pending = policy.admissions_after_lookup(scheduler).unwrap();
                    }
                    for (owner, id) in pending {
                        scheduler.set_cached_prefix(owner, id, cached[&id.ordinal]).unwrap();
                    }
                    let (decision, plan) = policy.resume_after_match(scheduler).unwrap();
                    (decision.reason, plan)
                }
            };
            mix(format!("{reason:?}{:?}", scheduler.waiting_counts()));
            let Some(plan) = plan else {
                now += 2;
                continue;
            };
            steps += 1;
            for (owner, rank) in plan.ranks.iter().enumerate() {
                for span in &rank.sequences {
                    mix(format!("{owner} {} {} {:?} {};", span.request.ordinal, span.slot.index, span.positions, span.sample));
                }
            }
            scheduler.mark_dispatched(plan.id).unwrap();
            now += if plan.mode == RankLocalMode::Prefill { 150 } else { 31 };
            for event in scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap() {
                if event.finish.is_some() {
                    live[scheduler_owner(&plan, event.request)] -= 1;
                }
            }
        }
        (steps, hash)
    }

    /// The owner whose batch of `plan` ran `request`.
    fn scheduler_owner(plan: &RankLocalStepPlan, request: RequestId) -> usize {
        plan.ranks.iter().position(|rank| rank.sequences.iter().any(|span| span.request == request)).expect("it ran")
    }

    fn replay_planner() -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 512).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        scheduler.enable_variable_whole_spans().unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler.enable_long_requests(9068).unwrap();
        scheduler.enable_long_prefill_interval(16).unwrap();
        scheduler.enable_shortest_prefill_first().unwrap();
        scheduler
    }

    /// `[scheduler] prefill_chunk_sharing`: off plans every step as the scheduler did before the
    /// switch and chunk sharing existed, on as when chunk sharing had no switch. The numbers are
    /// this replay's on those two builds. A change meant to alter the plans replaces them.
    #[test]
    fn chunk_sharing_off_plans_as_before_it_and_on_as_without_a_switch() {
        let off = replayed_plans(&mut replay_planner());
        let mut scheduler = replay_planner();
        scheduler.enable_prefill_chunk_sharing().unwrap();
        let on = replayed_plans(&mut scheduler);
        assert_eq!((off, on), ((4067, 4_969_328_089_134_260_212), (4094, 14_682_610_742_830_868_769)));
    }

    /// R2 E-19: chaining prefill futures yields the same plans and the same
    /// delayer history as planning each pass after its predecessor completed.
    #[test]
    fn prefill_futures_match_the_plans_after_completion() {
        let mut plain = full_planner(3, 4);
        let mut plain_policy = ProPrefillDelayer::default();
        let mut expected = Vec::new();
        loop {
            let (_, plan) = plain_policy.prepare_step(&mut plain, [true; DP_OWNERS]).unwrap();
            let Some(plan) = plan else { break };
            plain.mark_dispatched(plan.id).unwrap();
            plain.complete_step(plan.id, &full_completions(&plan)).unwrap();
            let decode = plan.mode == RankLocalMode::Decode;
            expected.push(plan);
            if decode {
                break;
            }
        }

        let mut chained = full_planner(3, 4);
        let mut policy = ProPrefillDelayer::default();
        let mut planned = Vec::new();
        let mut futures = 0;
        let (_, first) = policy.prepare_step(&mut chained, [true; DP_OWNERS]).unwrap();
        let mut plan = first.unwrap();
        chained.mark_dispatched(plan.id).unwrap();
        loop {
            let done = full_completions(&plan);
            let future = policy.prefill_future(&mut chained, plan.id).unwrap();
            let next = match future {
                Some(future) => {
                    // The future's admissions are already issued to the workers.
                    assert_eq!(chained.cancel(future.ranks[0].sequences[0].request), Err(ScheduleError::InFlight));
                    assert_eq!(chained.complete_step(plan.id, &done), Err(ScheduleError::WrongStep));
                    let (events, next) = chained.complete_with_prefill_future(plan.id, &done).unwrap();
                    assert_eq!(events.len(), DP_OWNERS);
                    assert!(Arc::ptr_eq(&future, &next));
                    futures += 1;
                    Some(next)
                }
                None => {
                    chained.complete_step(plan.id, &done).unwrap();
                    let (_, next) = policy.prepare_step(&mut chained, [true; DP_OWNERS]).unwrap();
                    if let Some(next) = &next {
                        chained.mark_dispatched(next.id).unwrap();
                    }
                    next
                }
            };
            let decode = plan.mode == RankLocalMode::Decode;
            planned.push(plan);
            match next {
                Some(next) if !decode => plan = next,
                _ => break,
            }
        }
        assert_eq!(futures, 2);
        assert_eq!(planned, expected);
        assert_eq!(policy.recent, plain_policy.recent);
        assert_eq!(policy.delayed, plain_policy.delayed);
        assert_eq!(chained.resident_counts(), plain.resident_counts());
    }

    /// Full-prompt waves with chained prefill futures plan as they do
    /// step by step, never mixed, with no mixed steps alone and with 1024 variable
    /// rows and tail padding on top (a measured run died here: a future
    /// pass saw the producer's requests at their prompt ends without a token).
    #[test]
    fn prefill_futures_hold_under_no_mixed_steps_and_1024_variable_rows() {
        let configs: [fn(&mut ProScheduler); 2] = [
            |s| s.enable_no_mixed_steps().unwrap(),
            |s| {
                s.enable_variable_full_prefill().unwrap();
                s.enable_variable_tail_padding().unwrap();
                s.enable_variable_prefill_rows(1024).unwrap();
                s.enable_no_mixed_steps().unwrap();
            },
        ];
        for configure in configs {
            let build = || {
                let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
                configure(&mut scheduler);
                for request in 0..3 {
                    for owner in 0..DP_OWNERS {
                        scheduler.submit(owner, vec![(request * DP_OWNERS + owner) as i32; 8192], 4).unwrap();
                    }
                }
                scheduler
            };
            let mut plain = build();
            let mut plain_policy = ProPrefillDelayer::default();
            let mut expected = Vec::new();
            loop {
                let (_, plan) = plain_policy.prepare_step(&mut plain, [true; DP_OWNERS]).unwrap();
                let Some(plan) = plan else { break };
                plain.mark_dispatched(plan.id).unwrap();
                plain.complete_step(plan.id, &full_completions(&plan)).unwrap();
                let decode = plan.mode == RankLocalMode::Decode;
                expected.push(plan);
                if decode {
                    break;
                }
            }
            let mut chained = build();
            let mut policy = ProPrefillDelayer::default();
            let mut planned = Vec::new();
            let mut futures = 0;
            let (_, first) = policy.prepare_step(&mut chained, [true; DP_OWNERS]).unwrap();
            let mut plan = first.unwrap();
            chained.mark_dispatched(plan.id).unwrap();
            loop {
                let done = full_completions(&plan);
                let next = match policy.prefill_future(&mut chained, plan.id).unwrap() {
                    Some(_) => {
                        futures += 1;
                        Some(chained.complete_with_prefill_future(plan.id, &done).unwrap().1)
                    }
                    None => {
                        chained.complete_step(plan.id, &done).unwrap();
                        let (_, next) = policy.prepare_step(&mut chained, [true; DP_OWNERS]).unwrap();
                        if let Some(next) = &next {
                            chained.mark_dispatched(next.id).unwrap();
                        }
                        next
                    }
                };
                let decode = plan.mode == RankLocalMode::Decode;
                planned.push(plan);
                match next {
                    Some(next) if !decode => plan = next,
                    _ => break,
                }
            }
            assert_eq!(futures, 2);
            assert_eq!(planned, expected);
            assert!(planned.iter().all(|plan| plan.mode != RankLocalMode::Mixed));
        }
    }

    /// Variable prompts arriving while full-prompt requests decode:
    /// prefill steps carry several prompts per owner (aggregates above 128 rows)
    /// and whole 1024-row chunks, never mix with decode, and alternate with decode
    /// steps while owners with decode work only would sit idle.
    #[test]
    fn variable_arrivals_under_no_mixed_steps_and_1024_rows_alternate_and_aggregate() {
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding().unwrap();
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        for owner in 0..DP_OWNERS {
            scheduler.submit(owner, vec![owner as i32 + 1; 8192], 200).unwrap();
        }
        let mut policy = ProPrefillDelayer::default();
        let mut step = |scheduler: &mut ProScheduler, policy: &mut ProPrefillDelayer| {
            let (_, plan) = policy.prepare_step(scheduler, [true; DP_OWNERS]).unwrap();
            let plan = plan.unwrap();
            scheduler.mark_dispatched(plan.id).unwrap();
            scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap();
            plan
        };
        // The full wave, then decode.
        assert_eq!(step(&mut scheduler, &mut policy).mode, RankLocalMode::Prefill);
        assert_eq!(step(&mut scheduler, &mut policy).mode, RankLocalMode::Decode);
        for index in 0..20 {
            scheduler.submit(0, vec![100 + index; 34], 3).unwrap();
        }
        scheduler.submit(1, (0..2500).map(|t| 100 + t % 50).collect(), 3).unwrap();
        let plans: Vec<_> = (0..60).map(|_| step(&mut scheduler, &mut policy)).collect();
        assert!(plans.iter().all(|plan| plan.mode != RankLocalMode::Mixed));
        let prefill: Vec<_> = plans.iter().filter(|plan| plan.mode == RankLocalMode::Prefill).collect();
        assert!(prefill.iter().any(|plan| plan.ranks[0].tokens.len() > 128 && plan.ranks[0].sequences.len() > 2));
        assert!(prefill.iter().any(|plan| plan.ranks[1].sequences.iter().any(|span| span.tokens.len() == 1024)));
        // Owners 2..8 decode only, so no two prefill steps run back to back.
        assert!(plans.windows(2).all(|pair| !(pair[0].mode == RankLocalMode::Prefill && pair[1].mode == RankLocalMode::Prefill)));
        // Prefill steps idle the owners without prefill work.
        assert!(prefill.iter().all(|plan| plan.rank_modes[2..].iter().all(Option::is_none)));
    }

    fn plan_letters(plans: &[std::sync::Arc<RankLocalStepPlan>]) -> String {
        plans.iter().map(|plan| match plan.mode {
            RankLocalMode::Prefill => 'P',
            RankLocalMode::Decode => 'D',
            RankLocalMode::Mixed => 'M',
        }).collect()
    }

    /// Five whole prompts on every owner under no mixed steps, with `full_wave_decode_every`
    /// set to `every` and `full_wave_decode_passes` to `passes` (None: unset).
    fn full_wave_planner(every: Option<usize>, passes: Option<usize>) -> ProScheduler {
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        if let Some(every) = every {
            scheduler.enable_full_wave_decode_every(every).unwrap();
        }
        if let Some(passes) = passes {
            scheduler.enable_full_wave_decode_passes(passes).unwrap();
        }
        for request in 0..5 {
            for owner in 0..DP_OWNERS {
                scheduler.submit(owner, vec![(request * DP_OWNERS + owner) as i32; 8192], 64).unwrap();
            }
        }
        scheduler
    }

    /// The first `count` passes of [`full_wave_planner`], planned step by step.
    fn full_wave_steps(every: Option<usize>, passes: Option<usize>, count: usize) -> Vec<std::sync::Arc<RankLocalStepPlan>> {
        let mut scheduler = full_wave_planner(every, passes);
        let mut policy = ProPrefillDelayer::default();
        (0..count).map(|_| {
            let (_, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
            let plan = plan.unwrap();
            scheduler.mark_dispatched(plan.id).unwrap();
            scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap();
            plan
        }).collect()
    }

    /// The passes of [`full_wave_planner`] with chained prefill futures wherever the planner
    /// grants one, as many as `expected`: asserts they equal `expected` and returns the number
    /// of futures granted.
    fn full_wave_chained(every: Option<usize>, passes: Option<usize>, expected: &[std::sync::Arc<RankLocalStepPlan>]) -> usize {
        let mut chained = full_wave_planner(every, passes);
        let mut policy = ProPrefillDelayer::default();
        let (_, first) = policy.prepare_step(&mut chained, [true; DP_OWNERS]).unwrap();
        let mut plan = first.unwrap();
        chained.mark_dispatched(plan.id).unwrap();
        let mut planned = Vec::new();
        let mut futures = 0;
        while planned.len() < expected.len() {
            let done = full_completions(&plan);
            let next = match policy.prefill_future(&mut chained, plan.id).unwrap() {
                Some(_) => {
                    futures += 1;
                    chained.complete_with_prefill_future(plan.id, &done).unwrap().1
                }
                None => {
                    chained.complete_step(plan.id, &done).unwrap();
                    let (_, next) = policy.prepare_step(&mut chained, [true; DP_OWNERS]).unwrap();
                    let next = next.unwrap();
                    chained.mark_dispatched(next.id).unwrap();
                    next
                }
            };
            planned.push(plan);
            plan = next;
        }
        assert_eq!(planned, expected);
        futures
    }

    /// `full_wave_decode_every`: unset, a wave of whole prompts prefills back to back; at 2 it
    /// decodes once after every two prefill passes while decode work exists. Chained prefill
    /// futures plan exactly the passes planned step by step and stop before each such decode
    /// pass (a future there would poison the planner).
    #[test]
    fn full_wave_decode_every_decodes_between_wave_passes_and_futures_stop_before_it() {
        assert_eq!(plan_letters(&full_wave_steps(None, None, 9)), "PPPPPDDDD");
        let expected = full_wave_steps(Some(2), None, 9);
        assert_eq!(plan_letters(&expected), "PPDPPDPDD");
        // The second pass of each run of two: the first and the fourth pass's futures.
        assert_eq!(full_wave_chained(Some(2), None, &expected), 2);
    }

    /// `full_wave_decode_passes`: 1 plans as unset; at 3 each yield of the wave decodes three
    /// passes before the wave prefills again, and the futures still stop before every yield.
    #[test]
    fn full_wave_decode_passes_decodes_that_many_passes_per_yield() {
        let single = full_wave_steps(Some(2), None, 12);
        assert_eq!(full_wave_steps(Some(2), Some(1), 12), single);
        let expected = full_wave_steps(Some(2), Some(3), 12);
        assert_eq!(plan_letters(&expected), "PPDDDPPDDDPD");
        assert_eq!(full_wave_chained(Some(2), Some(3), &expected), 2);
        // K = 1, four passes per yield: one prefill pass, then four decode passes.
        assert_eq!(plan_letters(&full_wave_steps(Some(1), Some(4), 9)), "PDDDDPDDD");
    }

    /// `full_wave_decode_every` needs no mixed steps and a pass count of at least 1, before any
    /// request.
    #[test]
    fn full_wave_decode_every_needs_no_mixed_steps_and_a_pass_count() {
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        assert_eq!(scheduler.enable_full_wave_decode_every(2), Err(ScheduleError::InvalidConfig));
        scheduler.enable_no_mixed_steps().unwrap();
        assert_eq!(scheduler.enable_full_wave_decode_every(0), Err(ScheduleError::InvalidConfig));
        scheduler.enable_full_wave_decode_every(2).unwrap();
        scheduler.submit(0, vec![1; 8192], 4).unwrap();
        assert_eq!(scheduler.enable_full_wave_decode_every(3), Err(ScheduleError::InvalidConfig));
    }

    /// `full_wave_decode_passes` needs `full_wave_decode_every` and a pass count of at least 1,
    /// before any request.
    #[test]
    fn full_wave_decode_passes_needs_full_wave_decode_every_and_a_pass_count() {
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
        scheduler.enable_no_mixed_steps().unwrap();
        assert_eq!(scheduler.enable_full_wave_decode_passes(4), Err(ScheduleError::InvalidConfig));
        scheduler.enable_full_wave_decode_every(8).unwrap();
        assert_eq!(scheduler.enable_full_wave_decode_passes(0), Err(ScheduleError::InvalidConfig));
        scheduler.enable_full_wave_decode_passes(4).unwrap();
        scheduler.submit(0, vec![1; 8192], 4).unwrap();
        assert_eq!(scheduler.enable_full_wave_decode_passes(6), Err(ScheduleError::InvalidConfig));
    }

    /// `full_wave_decode_every` acts on whole-prompt waves only: with variable prompts arriving
    /// while full-prompt requests decode (the mixed-load shape), every pass is planned as without
    /// it, even at 1, and with any `full_wave_decode_passes`.
    #[test]
    fn full_wave_decode_every_leaves_variable_arrivals_unchanged() {
        let run = |every: Option<usize>, passes: Option<usize>| {
            let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
            scheduler.enable_variable_full_prefill().unwrap();
            scheduler.enable_variable_tail_padding().unwrap();
            scheduler.enable_variable_prefill_rows(1024).unwrap();
            scheduler.enable_no_mixed_steps().unwrap();
            if let Some(every) = every {
                scheduler.enable_full_wave_decode_every(every).unwrap();
            }
            if let Some(passes) = passes {
                scheduler.enable_full_wave_decode_passes(passes).unwrap();
            }
            for owner in 0..DP_OWNERS {
                scheduler.submit(owner, vec![owner as i32 + 1; 8192], 200).unwrap();
            }
            let mut policy = ProPrefillDelayer::default();
            let mut step = |scheduler: &mut ProScheduler| {
                let (_, plan) = policy.prepare_step(scheduler, [true; DP_OWNERS]).unwrap();
                let plan = plan.unwrap();
                scheduler.mark_dispatched(plan.id).unwrap();
                scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap();
                plan
            };
            let mut plans = vec![step(&mut scheduler), step(&mut scheduler)];
            for index in 0..20 {
                scheduler.submit(index % DP_OWNERS, vec![100 + index as i32; 34 + 97 * index], 3).unwrap();
            }
            scheduler.submit(1, (0..2500).map(|t| 100 + t % 50).collect(), 3).unwrap();
            plans.extend((0..60).map(|_| step(&mut scheduler)));
            plans
        };
        let plain = run(None, None);
        assert!(plain.iter().filter(|plan| plan.mode == RankLocalMode::Prefill).count() > 3);
        assert_eq!(run(Some(1), None), plain);
        assert_eq!(run(Some(8), None), plain);
        assert_eq!(run(Some(1), Some(6)), plain);
        assert_eq!(run(Some(8), Some(4)), plain);
    }

    /// R2 E-19: no future without a queued prompt on every rank; a refusal
    /// changes nothing.
    #[test]
    fn prefill_future_needs_a_queued_prompt_on_every_rank() {
        let mut scheduler = full_planner(1, 4);
        scheduler.submit(3, vec![5; 8192], 4).unwrap();
        let mut policy = ProPrefillDelayer::default();
        let (_, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
        let plan = plan.unwrap();
        assert_eq!(policy.prefill_future(&mut scheduler, plan.id), Err(ScheduleError::NotDispatched));
        scheduler.mark_dispatched(plan.id).unwrap();
        assert_eq!(policy.prefill_future(&mut scheduler, plan.id).unwrap(), None);
        assert_eq!(scheduler.waiting_counts()[3], 1);
        scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap();
        let (decision, next) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
        assert_eq!(decision.reason, AdmissionReason::MixedRanks);
        assert_eq!(next.unwrap().mode, RankLocalMode::Decode);
    }

    /// R2 E-19: a producer request finishing on its first token keeps its
    /// slot until the future was planned, so the future admits elsewhere.
    #[test]
    fn prefill_future_survives_a_finish_in_its_producer() {
        let mut scheduler = full_planner(2, 1);
        let mut policy = ProPrefillDelayer::default();
        let (_, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
        let plan = plan.unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        let future = policy.prefill_future(&mut scheduler, plan.id).unwrap().unwrap();
        assert!(future.ranks.iter().all(|batch| batch.sequences[0].slot.index == 1));
        let (events, next) = scheduler.complete_with_prefill_future(plan.id, &full_completions(&plan)).unwrap();
        assert!(events.iter().all(|event| event.finish == Some(Finish::Length) && event.slot.unwrap().index == 0));
        assert_eq!(next.id, future.id);
        assert_eq!(scheduler.resident_counts(), [1; DP_OWNERS]);
        scheduler.complete_step(next.id, &full_completions(&next)).unwrap();
        assert_eq!(scheduler.resident_counts(), [0; DP_OWNERS]);
    }

    #[test]
    fn real_planner_continues_a_chunk_and_decode_during_mixed_delay() {
        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: MAX_PLANNER_SLOTS_PER_OWNER,
                max_waiting_per_owner: 32,
                max_context: 32,
                prefill_tokens_per_owner: 4,
            },
            1,
        )
        .unwrap();
        let chunk = scheduler.submit(0, vec![7; 8], 3).unwrap();
        let decode = scheduler.submit(1, vec![6; 4], 3).unwrap();
        let first = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        let acks = std::array::from_fn(|owner| RankCompletion {
            step: first.id,
            owner,
            sequences: first.ranks[owner]
                .sequences
                .iter()
                .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request,
                    slot: span.slot,
                    positions: span.positions.clone(),
                    sampled_token: span.sample.then_some(11),
                })
                .collect(),
        });
        scheduler.mark_dispatched(first.id).unwrap();
        scheduler.complete_step(first.id, &acks).unwrap();
        scheduler.submit(1, vec![8; 4], 2).unwrap();
        let mut policy = ProPrefillDelayer::default();
        let (decision, planned) = policy
            .prepare_step(&mut scheduler, [true; DP_OWNERS])
            .unwrap();
        assert_eq!(decision.reason, AdmissionReason::MixedRanks);
        assert_eq!(decision.allow_new_prefill, [false; DP_OWNERS]);
        let planned = planned.unwrap();
        assert_eq!(planned.mode, RankLocalMode::Mixed);
        assert_eq!(planned.ranks[0].sequences[0].request, chunk);
        assert_eq!(planned.ranks[0].sequences[0].positions, 4..8);
        assert_eq!(planned.ranks[1].sequences[0].request, decode);
        assert_eq!(planned.ranks[1].tokens, [11]);
        assert_eq!(scheduler.waiting_counts()[1], 1);
        assert_eq!(policy.recent[0].iter().copied().collect::<Vec<_>>(), [1]);
        assert_eq!(policy.recent[1].iter().copied().collect::<Vec<_>>(), [1]);
    }

    /// When the closed-loop client's next requests reach the planner.
    #[derive(Clone, Copy, PartialEq)]
    enum Arrivals {
        /// After every rank finished the wave (a measured trace).
        Drained,
        /// Held while the wave runs and delivered together by the first pass
        /// of its tail (ranks 0 and 1 still decoding, the rest idle), then by
        /// each pass (a measured trace:
        /// one pass submits 245 requests during the tail).
        TailBatch,
    }

    struct Replay {
        /// Plan modes, one letter per rank (`p` prefill, `d` decode, `-` idle).
        modes: Vec<String>,
        /// Requests the tail's first pass submitted (`TailBatch`).
        tail_submitted: usize,
        /// Distinct plans (rank-local sequences), for comparing two replays.
        plans: Vec<Vec<Vec<(usize, std::ops::Range<usize>)>>>,
    }

    impl Replay {
        /// Lengths of the runs of consecutive prefill steps after the first
        /// wave's decode (the second wave's admission).
        fn second_wave_prefill_runs(&self) -> Vec<usize> {
            let prefill: Vec<bool> = self.modes.iter().map(|mode| mode.contains('p')).collect();
            let start = prefill.iter().position(|&p| !p).expect("a decode step");
            let mut runs = Vec::new();
            let mut run = 0;
            for &p in &prefill[start..] {
                if p {
                    run += 1;
                } else if run > 0 {
                    runs.push(run);
                    run = 0;
                }
            }
            if run > 0 {
                runs.push(run);
            }
            runs
        }

        fn decode_steps(&self) -> usize {
            self.modes.iter().filter(|mode| !mode.contains('p')).count()
        }
    }

    /// The official load as the planner sees it: 512 requests, 256 in flight
    /// (each finish sends the next), `prompt`-token prompts on the 8192
    /// full-prefill planner with variable lengths, least-loaded placement.
    /// Ranks 0 and 1 run `tail` more output tokens, so the first wave ends
    /// with `tail` steps where only they decode.
    fn replay(arrivals: Arrivals, legacy: bool, prompt: usize, output: usize, tail: usize) -> Replay {
        const TOTAL: usize = 512;
        const IN_FLIGHT: usize = 256;
        LEGACY_ESTIMATE.with(|cell| cell.set(Some(legacy)));
        let mut scheduler = ProScheduler::new_full_prefill_8192(1, MAX_PLANNER_SLOTS_PER_OWNER * 2).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        let mut policy = ProPrefillDelayer::default();
        let mut live = [0usize; DP_OWNERS];
        let mut sent = 0usize;
        let submit = |scheduler: &mut ProScheduler, live: &mut [usize; DP_OWNERS], sent: &mut usize| {
            let owner = (0..DP_OWNERS).min_by_key(|&owner| (live[owner], owner)).unwrap();
            let length = if owner < 2 { output + tail } else { output };
            scheduler.submit(owner, vec![(*sent % 997) as i32 + 1; prompt], length).unwrap();
            live[owner] += 1;
            *sent += 1;
        };
        for _ in 0..IN_FLIGHT {
            submit(&mut scheduler, &mut live, &mut sent);
        }
        let (mut queued, mut tail_submitted, mut tail_seen) = (0usize, 0usize, false);
        let (mut modes, mut plans) = (Vec::new(), Vec::new());
        for _ in 0..20_000 {
            let resident = scheduler.resident_counts();
            let in_tail = resident[..2].iter().any(|&n| n > 0) && resident[2..].iter().all(|&n| n == 0);
            let deliver = match arrivals {
                Arrivals::Drained => resident == [0; DP_OWNERS],
                Arrivals::TailBatch => tail_seen || in_tail || resident == [0; DP_OWNERS],
            };
            if deliver && queued > 0 {
                if arrivals == Arrivals::TailBatch && !tail_seen && in_tail {
                    tail_submitted = queued;
                }
                tail_seen |= in_tail;
                for _ in 0..queued {
                    submit(&mut scheduler, &mut live, &mut sent);
                }
                queued = 0;
            }
            let (_, plan) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
            let Some(plan) = plan else {
                if sent == TOTAL && live == [0; DP_OWNERS] {
                    break;
                }
                continue;
            };
            scheduler.mark_dispatched(plan.id).unwrap();
            modes.push(plan.rank_modes.iter().map(|mode| match mode {
                Some(Phase::Prefill) => 'p',
                Some(Phase::Decode) => 'd',
                None => '-',
            }).collect());
            plans.push(plan.ranks.iter().map(|batch| batch.sequences.iter()
                .map(|span| (span.slot.index, span.positions.clone())).collect()).collect());
            for event in scheduler.complete_step(plan.id, &full_completions(&plan)).unwrap() {
                if event.finish.is_some() {
                    live[event.slot.expect("a finish names its slot").owner] -= 1;
                    if sent + queued < TOTAL {
                        queued += 1;
                    }
                }
            }
        }
        LEGACY_ESTIMATE.with(|cell| cell.set(None));
        assert_eq!((sent, live), (TOTAL, [0; DP_OWNERS]), "the replay finished every request");
        Replay { modes, tail_submitted, plans }
    }

    /// The 1d gate's regression on CPU: the second wave's requests reaching
    /// the planner during the first wave's tail. SGLang's queue-bounded
    /// estimate for the delayed tail passes fills `recent` with the queue
    /// length, and the second wave is admitted one prompt a rank per WaitLimit
    /// (prefill runs [2, 1, 1, ...] as in the trace, 1,063 -> 1,490 decode
    /// steps there). With the admissible batch as the estimate the second
    /// wave runs 32 prefill steps in a row, as when it arrives after the tail.
    #[test]
    fn a_wave_arriving_in_the_tail_is_admitted_in_one_run() {
        let drained = replay(Arrivals::Drained, false, 8192, 40, 14);
        assert_eq!(drained.second_wave_prefill_runs(), [32]);

        let legacy = replay(Arrivals::TailBatch, true, 8192, 40, 14);
        assert!(legacy.tail_submitted >= 180, "the tail's pass submits most of the wave: {}", legacy.tail_submitted);
        let runs = legacy.second_wave_prefill_runs();
        assert_eq!(runs[0], 2, "{runs:?}");
        assert!(runs.len() >= 16 && runs[1..].iter().filter(|&&run| run == 1).count() >= runs.len() / 2, "{runs:?}");
        assert!(legacy.decode_steps() > drained.decode_steps() * 3 / 2, "{} vs {}", legacy.decode_steps(), drained.decode_steps());

        let fixed = replay(Arrivals::TailBatch, false, 8192, 40, 14);
        assert_eq!(fixed.tail_submitted, legacy.tail_submitted);
        assert_eq!(fixed.second_wave_prefill_runs(), [32]);
        assert_eq!(fixed.decode_steps(), drained.decode_steps());

        // Without a tail the two estimates plan the same steps.
        let even = replay(Arrivals::TailBatch, false, 8192, 40, 0);
        assert_eq!(even.plans, replay(Arrivals::TailBatch, true, 8192, 40, 0).plans);
        assert_eq!(even.second_wave_prefill_runs(), [32]);
    }

    /// Variable-length prefill (several short prompts a rank in one step):
    /// the estimate changes nothing where no pass is rejected, and a rejected
    /// pass records the batch the planner then admits.
    #[test]
    fn short_prompts_plan_as_before_and_rejections_record_the_admitted_batch() {
        for prompt in [40, 1000, 3000] {
            let fixed = replay(Arrivals::Drained, false, prompt, 40, 0);
            let legacy = replay(Arrivals::Drained, true, prompt, 40, 0);
            assert_eq!(fixed.plans, legacy.plans, "prompt {prompt}");
            assert!(fixed.plans.iter().any(|plan| plan.iter().any(|seqs| seqs.len() > 1)),
                    "prompt {prompt}: several spans a rank in one step");
        }

        // Seven ranks wait with 20 short prompts each, rank 7 with none: the
        // pass is delayed (MixedRanks) and records an attempt per rank. Five
        // 30-token prompts fit the 128 variable rows.
        for legacy in [false, true] {
            LEGACY_ESTIMATE.with(|cell| cell.set(Some(legacy)));
            let mut scheduler = ProScheduler::new_full_prefill_8192(1, 64).unwrap();
            scheduler.enable_variable_full_prefill().unwrap();
            for owner in 0..DP_OWNERS - 1 {
                for _ in 0..20 {
                    scheduler.submit(owner, vec![3; 30], 4).unwrap();
                }
            }
            let admissible = scheduler.prefill_admission_limit(0);
            assert_eq!(admissible, 5);
            let mut policy = ProPrefillDelayer::default();
            let (decision, _) = policy.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
            assert_eq!(decision.reason, AdmissionReason::MixedRanks);
            let recorded = *policy.recent[0].back().unwrap();
            assert_eq!(recorded, if legacy { 20 } else { admissible });
            // The rank's next admission is exactly the recorded batch.
            scheduler.submit(DP_OWNERS - 1, vec![3; 30], 4).unwrap();
            let mut fresh = ProPrefillDelayer::default();
            let (decision, plan) = fresh.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
            assert_eq!(decision.reason, AdmissionReason::Ready);
            assert_eq!(plan.unwrap().ranks[0].sequences.len(), admissible);
            LEGACY_ESTIMATE.with(|cell| cell.set(None));
        }
    }
}
