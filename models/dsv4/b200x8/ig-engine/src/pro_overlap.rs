//! A decode successor whose token values remain on the producing device.
use crate::pro_schedule::{
    DP_OWNERS, Phase, RankBatch, RankCompletion, RankLocalMode, RankLocalStepPlan, ScheduleError,
    SequenceSpan, StepId, valid_token,
};
use serde::{Deserialize, Serialize};

type Result<T> = std::result::Result<T, ScheduleError>;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeFuture {
    pub producer: StepId,
    pub step: StepId,
    pub ranks: [Vec<SequenceSpan>; DP_OWNERS],
    pub global_token_offsets: [usize; DP_OWNERS + 1],
}

impl DecodeFuture {
    pub(crate) fn reserve(plan: &RankLocalStepPlan, context: usize) -> Result<Self> {
        if !plan.padded_decode_b32(context)
            || plan
                .ranks
                .iter()
                .flat_map(|batch| &batch.sequences)
                .any(|row| row.positions.end >= context)
        {
            return Err(ScheduleError::WrongStep);
        }
        let ordinal = plan
            .id
            .ordinal
            .checked_add(1)
            .ok_or(ScheduleError::CounterExhausted)?;
        let ranks = std::array::from_fn(|owner| {
            plan.ranks[owner]
                .sequences
                .iter()
                .map(|row| SequenceSpan {
                    positions: row.positions.end..row.positions.end + 1,
                    ..row.clone()
                })
                .collect()
        });
        Ok(Self {
            producer: plan.id,
            step: StepId {
                epoch: plan.id.epoch,
                ordinal,
            },
            ranks,
            global_token_offsets: plan.global_token_offsets,
        })
    }

    pub(crate) fn resolve(
        &self,
        producer: &RankLocalStepPlan,
        complete: &[RankCompletion; DP_OWNERS],
        context: usize,
    ) -> Result<RankLocalStepPlan> {
        if *self != Self::reserve(producer, context)? {
            return Err(ScheduleError::WrongStep);
        }
        let mut ranks = std::array::from_fn(|_| RankBatch::default());
        for (owner, ((prior, output), next)) in producer
            .ranks
            .iter()
            .zip(complete)
            .zip(&self.ranks)
            .enumerate()
        {
            if output.owner != owner
                || output.step != self.producer
                || output.sequences.len() != prior.sequences.len()
            {
                return Err(ScheduleError::InvalidCompletion);
            }
            let batch = &mut ranks[owner];
            batch.sequences.clone_from(next);
            for (span, done) in prior.sequences.iter().zip(&output.sequences) {
                let token = done
                    .sampled_token
                    .filter(|&token| valid_token(token))
                    .ok_or(ScheduleError::InvalidCompletion)?;
                if (span.request, span.slot, &span.positions)
                    != (done.request, done.slot, &done.positions)
                {
                    return Err(ScheduleError::InvalidCompletion);
                }
                batch.tokens.push(token);
            }
        }
        Ok(RankLocalStepPlan {
            id: self.step,
            mode: RankLocalMode::Decode,
            rank_modes: std::array::from_fn(|owner| {
                (!self.ranks[owner].is_empty()).then_some(Phase::Decode)
            }),
            ranks,
            global_token_offsets: self.global_token_offsets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro_schedule::{Config, ProScheduler, SequenceCompletion};
    use std::sync::Arc;

    fn scheduler(eos: Option<i32>, cap: usize) -> ProScheduler {
        let mut scheduler = ProScheduler::new(
            Config {
                slots_per_owner: 32,
                max_waiting_per_owner: 32,
                max_context: 9472,
                prefill_tokens_per_owner: 128,
            },
            3,
        )
        .unwrap();
        for owner in 0..DP_OWNERS {
            for row in 0..if owner == 0 { 25 } else { 1 } {
                scheduler
                    .submit_with_eos(owner, vec![row], cap, eos)
                    .unwrap();
            }
        }
        let prefill = dispatch(&mut scheduler);
        scheduler
            .complete_step(prefill.id, &completed(&prefill, 100))
            .unwrap();
        scheduler
    }

    fn dispatch(scheduler: &mut ProScheduler) -> Arc<RankLocalStepPlan> {
        let plan = scheduler
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    }

    fn completed(plan: &RankLocalStepPlan, seed: i32) -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            owner,
            step: plan.id,
            sequences: plan.ranks[owner]
                .sequences
                .iter()
                .enumerate()
                .map(|(index, span)| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                    request: span.request,
                    slot: span.slot,
                    positions: span.positions.clone(),
                    sampled_token: span.sample.then_some(seed + (owner * 32 + index) as i32),
                })
                .collect(),
        })
    }

    #[test]
    fn overlap_cpu_schedules_one_future_and_publishes_in_order() {
        let mut scheduler = scheduler(None, 4);
        let first = dispatch(&mut scheduler);
        let future = scheduler.decode_future(first.id).unwrap().unwrap();
        assert_eq!(future.producer, first.id);
        assert_eq!(future.step.ordinal, first.id.ordinal + 1);
        assert_eq!(
            scheduler.prepare_rank_local_step([true; DP_OWNERS]),
            Err(ScheduleError::InFlight)
        );
        let mut done = completed(&first, 1000);
        done[7].sequences[0].slot.generation += 1;
        assert!(matches!(
            scheduler.complete_with_decode_future(&future, &done),
            Err(ScheduleError::InvalidCompletion)
        ));
        assert_eq!(
            scheduler.decode_future(first.id).unwrap(),
            Some(future.clone())
        );
        done[7].sequences[0].slot.generation -= 1;
        let (published, next) = scheduler
            .complete_with_decode_future(&future, &done)
            .unwrap();
        assert_eq!(published.len(), 32);
        assert_eq!(next.id, future.step);
        assert_eq!(next.ranks[0].tokens, (1000..1025).collect::<Vec<_>>());
        assert_eq!(next.ranks[7].tokens, [1224]);
        assert!(matches!(
            scheduler.complete_with_decode_future(&future, &done),
            Err(ScheduleError::WrongStep)
        ));
        let follow = scheduler.decode_future(next.id).unwrap().unwrap();
        let next_done = completed(&next, 2000);
        let (_, final_plan) = scheduler
            .complete_with_decode_future(&follow, &next_done)
            .unwrap();
        assert!(scheduler.decode_future(final_plan.id).unwrap().is_none());
    }

    #[test]
    fn overlap_cpu_rejects_eos_finish_cancellation_and_queued_admission() {
        let mut eos = scheduler(Some(2), 4);
        let plan = dispatch(&mut eos);
        assert!(eos.decode_future(plan.id).unwrap().is_none());
        let mut limit = scheduler(None, 2);
        let plan = dispatch(&mut limit);
        assert!(limit.decode_future(plan.id).unwrap().is_none());
        let mut waiting = scheduler(None, 5);
        let plan = dispatch(&mut waiting);
        waiting.submit_with_eos(0, vec![1], 2, None).unwrap();
        assert!(waiting.decode_future(plan.id).unwrap().is_none());
        let mut cancelled = scheduler(None, 5);
        let plan = dispatch(&mut cancelled);
        cancelled
            .cancel(plan.ranks[0].sequences[0].request)
            .unwrap();
        assert!(cancelled.decode_future(plan.id).unwrap().is_none());
    }

    #[test]
    fn overlap_cpu_keeps_paged_slots_until_the_predecessor_is_verified() {
        use crate::pro_flashmla_v4::{FULL_PAGE_TOKENS, SWA_WINDOW};
        use crate::pro_paged_kv::{Config as PageConfig, PagedKv, PagedKvError};
        use crate::pro_schedule::{RequestId, SlotId};

        let make = |ordinal, phase, start, end| {
            let rows = 25;
            let tokens = rows * (end - start);
            let mut ranks = std::array::from_fn(|_| RankBatch::default());
            ranks[0] = RankBatch {
                tokens: vec![1; tokens],
                sampling: Vec::new(),
                sequences: (0..rows)
                    .map(|index| SequenceSpan {
                        request: RequestId {
                            epoch: 3,
                            ordinal: (index + 1) as u64,
                        },
                        slot: SlotId {
                            owner: 0,
                            index,
                            generation: 1,
                        },
                        tokens: index * (end - start)..(index + 1) * (end - start),
                        positions: start..end,
                        sample: true,
                    })
                    .collect(),
            };
            RankLocalStepPlan {
                id: StepId { epoch: 3, ordinal },
                mode: match phase {
                    Phase::Prefill => RankLocalMode::Prefill,
                    Phase::Decode => RankLocalMode::Decode,
                },
                rank_modes: [Some(phase), None, None, None, None, None, None, None],
                ranks,
                global_token_offsets: [
                    0, tokens, tokens, tokens, tokens, tokens, tokens, tokens, tokens,
                ],
            }
        };
        let boundary = SWA_WINDOW + FULL_PAGE_TOKENS;
        let mut paged = PagedKv::new(PageConfig {
            epoch: 3,
            owner: 0,
            slots: 32,
            max_context: 9472,
            prefill_tokens_per_owner: 8192,
        })
        .unwrap()
        .with_b32_padding()
        .unwrap();
        let mid = boundary / 2;
        for seed in [
            make(1, Phase::Prefill, 0, mid),
            make(2, Phase::Prefill, mid, boundary - 1),
        ] {
            paged.prepare(&seed).unwrap();
            paged.mark_dispatched(seed.id).unwrap();
            paged.commit_drained(&completed(&seed, 1)[0]).unwrap();
        }
        let producer = make(3, Phase::Decode, boundary - 1, boundary);
        paged.prepare(&producer).unwrap();
        paged.mark_dispatched(producer.id).unwrap();
        let future = DecodeFuture::reserve(&producer, 9472).unwrap();
        let mut forged = future.clone();
        forged.ranks[0][0].slot.generation += 1;
        assert_eq!(
            paged.dispatch_decode_future(&producer, &forged),
            Err(PagedKvError::InvalidSpan)
        );
        paged.dispatch_decode_future(&producer, &future).unwrap();
        assert_eq!(paged.dispatched_rows(future.step).unwrap().len(), 25);
        let old = completed(&producer, 11);
        let next = future.resolve(&producer, &old, 9472).unwrap();
        let produced = completed(&next, 21);
        assert_eq!(
            paged.commit_drained(&produced[0]),
            Err(PagedKvError::InFlight)
        );
        assert_eq!(
            paged.retire(
                next.ranks[0].sequences[0].request,
                next.ranks[0].sequences[0].slot
            ),
            Err(PagedKvError::InFlight)
        );
        let before = paged.available().swa;
        let mut wrong = completed(&producer, 11);
        wrong[0].sequences[0].positions.end += 1;
        assert_eq!(
            paged.commit_prior_decode(&wrong[0]),
            Err(PagedKvError::InvalidCompletion)
        );
        assert_eq!(paged.available().swa, before);
        paged.commit_prior_decode(&old[0]).unwrap();
        assert_eq!(paged.available().swa, before + 25);
        paged.commit_drained(&produced[0]).unwrap();
        paged
            .retire(
                next.ranks[0].sequences[0].request,
                next.ranks[0].sequences[0].slot,
            )
            .unwrap();

        let config = PageConfig {
            epoch: 3,
            owner: 0,
            slots: 32,
            max_context: 9472,
            prefill_tokens_per_owner: 8192,
        };
        let mut capacity = config.page_budget().unwrap();
        capacity.swa = 26; // 25 real first pages and the persistent padding page.
        let mut narrow = PagedKv::with_capacity(config, capacity)
            .unwrap()
            .with_b32_padding()
            .unwrap();
        let seed = make(1, Phase::Prefill, 0, FULL_PAGE_TOKENS - 1);
        narrow.prepare(&seed).unwrap();
        narrow.mark_dispatched(seed.id).unwrap();
        narrow.commit_drained(&completed(&seed, 1)[0]).unwrap();
        let producer = make(2, Phase::Decode, FULL_PAGE_TOKENS - 1, FULL_PAGE_TOKENS);
        narrow.prepare(&producer).unwrap();
        let never_dispatched = DecodeFuture::reserve(&producer, 9472).unwrap();
        let before = narrow.available();
        assert!(
            !narrow
                .decode_future_fits(&producer, &never_dispatched)
                .unwrap()
        );
        assert_eq!(narrow.available(), before);
        narrow.mark_dispatched(producer.id).unwrap();
        narrow.commit_drained(&completed(&producer, 2)[0]).unwrap();
    }
}
