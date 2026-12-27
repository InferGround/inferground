use super::*;

fn planner(slots: usize, prefill: usize) -> ProScheduler {
    ProScheduler::new(
        Config {
            slots_per_owner: slots,
            max_waiting_per_owner: 3,
            max_context: 16,
            prefill_tokens_per_owner: prefill,
        },
        71,
    )
    .unwrap()
}

fn completions(plan: &StepPlan, base: i32) -> [RankCompletion; DP_OWNERS] {
    completion_batches(plan.id, &plan.ranks, base)
}

fn completion_batches(
    step: StepId,
    batches: &[RankBatch; DP_OWNERS],
    base: i32,
) -> [RankCompletion; DP_OWNERS] {
    std::array::from_fn(|owner| RankCompletion {
        step,
        owner,
        sequences: batches[owner]
            .sequences
            .iter()
            .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                request: span.request,
                slot: span.slot,
                positions: span.positions.clone(),
                sampled_token: span
                    .sample
                    .then_some(base + owner as i32 * 8 + span.slot.index as i32),
            })
            .collect(),
    })
}

fn finish_step(scheduler: &mut ProScheduler, plan: &StepPlan, base: i32) -> Vec<RequestEvent> {
    scheduler.mark_dispatched(plan.id).unwrap();
    scheduler
        .complete_step(plan.id, &completions(plan, base))
        .unwrap()
}

#[test]
fn balanced_c16_has_sixteen_resident_sequences_in_one_decode_step() {
    let mut scheduler = planner(2, 3);
    let mut requests = Vec::new();
    for owner in 0..DP_OWNERS {
        requests.push(scheduler.submit(owner, vec![11, 12, 13], 2).unwrap());
        requests.push(scheduler.submit(owner, vec![21, 22], 3).unwrap());
    }
    let prefill_a = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(prefill_a.phase, Phase::Prefill);
    assert_eq!(scheduler.resident_counts(), [2; DP_OWNERS]);
    assert_eq!(scheduler.waiting_counts(), [0; DP_OWNERS]);
    assert_eq!(
        finish_step(&mut scheduler, &prefill_a, 100).len(),
        DP_OWNERS
    );

    let prefill_b = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(prefill_b.phase, Phase::Prefill);
    assert_eq!(
        finish_step(&mut scheduler, &prefill_b, 200).len(),
        DP_OWNERS
    );

    let decode = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(decode.phase, Phase::Decode);
    assert_eq!(decode.global_token_offsets, [0, 2, 4, 6, 8, 10, 12, 14, 16]);
    for (owner, batch) in decode.ranks.iter().enumerate() {
        assert_eq!(
            batch.tokens,
            [100 + 8 * owner as i32, 201 + 8 * owner as i32]
        );
        assert_eq!(batch.sequences.len(), 2);
        for (index, span) in batch.sequences.iter().enumerate() {
            assert_eq!(span.request, requests[owner * 2 + index]);
            assert_eq!(
                span.slot,
                SlotId {
                    owner,
                    index,
                    generation: 1
                }
            );
            assert_eq!(span.tokens, index..index + 1);
            assert!(span.sample);
        }
        assert_eq!(batch.sequences[0].positions, 3..4);
        assert_eq!(batch.sequences[1].positions, 2..3);
    }
    let events = finish_step(&mut scheduler, &decode, 300);
    assert_eq!(events.len(), 16);
    for (index, event) in events.iter().enumerate() {
        assert_eq!(event.request, requests[index]);
        assert_eq!(event.finish, (index % 2 == 0).then_some(Finish::Length));
    }
    assert_eq!(scheduler.resident_counts(), [1; DP_OWNERS]);
    let tail = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(tail.ranks[4].sequences[0].positions, 3..4);
    assert_eq!(finish_step(&mut scheduler, &tail, 400).len(), 8);
    assert_eq!(scheduler.resident_counts(), [0; DP_OWNERS]);
    assert!(scheduler.prepare_step().unwrap().is_none());
}

#[test]
fn chunked_prefill_keeps_slot_and_idle_rank_participation() {
    let mut scheduler = planner(1, 2);
    let id = scheduler.submit(3, vec![8, 9, 10, 11, 12], 2).unwrap();
    for (positions, tokens, samples) in [
        (0..2, vec![8, 9], false),
        (2..4, vec![10, 11], false),
        (4..5, vec![12], true),
    ] {
        let plan = scheduler.prepare_step().unwrap().unwrap();
        assert_eq!(plan.phase, Phase::Prefill);
        for (owner, batch) in plan.ranks.iter().enumerate() {
            if owner != 3 {
                assert!(batch.tokens.is_empty() && batch.sequences.is_empty());
            }
        }
        let span = &plan.ranks[3].sequences[0];
        assert_eq!(span.request, id);
        assert_eq!(
            span.slot,
            SlotId {
                owner: 3,
                index: 0,
                generation: 1
            }
        );
        assert_eq!(span.positions, positions);
        assert_eq!(plan.ranks[3].tokens, tokens);
        assert_eq!(span.sample, samples);
        assert_eq!(
            finish_step(&mut scheduler, &plan, 900).len(),
            usize::from(samples)
        );
    }
    let decode = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(decode.phase, Phase::Decode);
    assert_eq!(decode.ranks[3].tokens, [924]);
    assert_eq!(decode.ranks[3].sequences[0].positions, 5..6);
    assert_eq!(
        finish_step(&mut scheduler, &decode, 1000)[0].finish,
        Some(Finish::Length)
    );
}

#[test]
fn bad_completion_is_atomic_even_when_the_last_rank_is_idle() {
    let mut scheduler = planner(2, 2);
    let id = scheduler.submit(0, vec![7, 8], 2).unwrap();
    let plan = scheduler.prepare_step().unwrap().unwrap();
    let mut acks = completions(&plan, 300);
    assert_eq!(
        scheduler.complete_step(plan.id, &acks),
        Err(ScheduleError::NotDispatched)
    );
    scheduler.mark_dispatched(plan.id).unwrap();
    acks[7].step.epoch += 1;
    assert_eq!(
        scheduler.complete_step(plan.id, &acks),
        Err(ScheduleError::InvalidCompletion)
    );
    assert_eq!(scheduler.prepare_step(), Err(ScheduleError::InFlight));
    acks[7].step = plan.id;
    acks[0].sequences[0].sampled_token = Some(VOCAB_SIZE);
    assert_eq!(
        scheduler.complete_step(plan.id, &acks),
        Err(ScheduleError::InvalidCompletion)
    );
    acks[0].sequences[0].sampled_token = Some(300);
    let events = scheduler.complete_step(plan.id, &acks).unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].request, id);
    assert_eq!(events[0].finish, None);
    let next = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(next.ranks[0].sequences[0].positions, 2..3);
    assert_eq!(next.ranks[0].tokens, [300]);
    assert_eq!(
        scheduler.complete_step(plan.id, &acks),
        Err(ScheduleError::WrongStep)
    );
}

#[test]
fn cancellation_defers_reuse_and_refill_rejects_stale_slot_generation() {
    let mut scheduler = planner(1, 4);
    let a = scheduler.submit(4, vec![1, 2], 2).unwrap();
    let waiting = scheduler.submit(4, vec![5], 1).unwrap();
    let prefill = scheduler.prepare_step().unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    let old_key = prefill.ranks[4].sequences[0].slot;
    assert_eq!(scheduler.cancel(a), Ok(Cancellation::AfterStep));
    assert_eq!(scheduler.resident_counts()[4], 1);
    assert_eq!(scheduler.prepare_step(), Err(ScheduleError::InFlight));
    assert_eq!(
        scheduler.cancel(waiting),
        Ok(Cancellation::Retired(RequestEvent {
            request: waiting,
            slot: None,
            token: None,
            finish: Some(Finish::Cancelled),
            release: false,
        }))
    );
    let replacement = scheduler.submit(4, vec![11], 1).unwrap();
    let events = scheduler
        .complete_step(prefill.id, &completions(&prefill, 400))
        .unwrap();
    assert_eq!(
        events,
        [RequestEvent {
            request: a,
            slot: Some(old_key),
            token: None,
            finish: Some(Finish::Cancelled),
            release: false,
        }]
    );
    let plan = scheduler.prepare_step().unwrap().unwrap();
    let row = &plan.ranks[4].sequences[0];
    assert_eq!(row.request, replacement);
    assert_eq!(row.slot.index, old_key.index);
    assert_eq!(row.slot.generation, old_key.generation + 1);
    assert_eq!(row.positions, 0..1);
    scheduler.mark_dispatched(plan.id).unwrap();
    let mut acks = completions(&plan, 500);
    acks[4].sequences[0].slot = old_key;
    assert_eq!(
        scheduler.complete_step(plan.id, &acks),
        Err(ScheduleError::InvalidCompletion)
    );
    let events = scheduler
        .complete_step(plan.id, &completions(&plan, 500))
        .unwrap();
    assert_eq!(events[0].request, replacement);
    assert_eq!(events[0].finish, Some(Finish::Length));
}

#[test]
fn abandoning_unlaunched_work_preserves_cursors_and_retires_cancellations() {
    let mut scheduler = planner(2, 3);
    let a = scheduler.submit(7, vec![1, 2], 2).unwrap();
    let b = scheduler.submit(7, vec![3], 1).unwrap();
    let plan = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(scheduler.cancel(b), Ok(Cancellation::AfterStep));
    let events = scheduler.abandon_prepared(plan.id).unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].request, b);
    assert_eq!(events[0].slot, None, "no step of it ran: nothing to retire");
    let retry = scheduler.prepare_step().unwrap().unwrap();
    assert_ne!(retry.id, plan.id);
    assert_eq!(retry.ranks[7].sequences.len(), 1);
    assert_eq!(retry.ranks[7].sequences[0].request, a);
    assert_eq!(retry.ranks[7].sequences[0].positions, 0..2);
    assert_eq!(retry.ranks[7].tokens, [1, 2]);
}

#[test]
fn uncertain_dispatched_step_poison_blocks_reuse() {
    let mut scheduler = planner(1, 3);
    let a = scheduler.submit(0, vec![1], 1).unwrap();
    let plan = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(
        scheduler.poison_dispatched(plan.id),
        Err(ScheduleError::NotDispatched)
    );
    scheduler.mark_dispatched(plan.id).unwrap();
    assert_eq!(
        scheduler.abandon_prepared(plan.id),
        Err(ScheduleError::AlreadyDispatched)
    );
    scheduler.poison_dispatched(plan.id).unwrap();
    assert_eq!(scheduler.cancel(a), Err(ScheduleError::Poisoned));
    assert_eq!(
        scheduler.submit(0, vec![2], 1),
        Err(ScheduleError::Poisoned)
    );
    assert_eq!(scheduler.prepare_step(), Err(ScheduleError::Poisoned));
    assert_eq!(scheduler.resident_counts()[0], 1);
}

#[test]
fn stop_sets_apply_after_the_minimum_and_before_the_length_limit() {
    let mut scheduler = planner(1, 4);
    assert_eq!(scheduler.submit_with_stops(0, vec![5, 6], 2, &[40], 3), Err(ScheduleError::InvalidRequest));
    assert_eq!(scheduler.submit_with_stops(0, vec![5, 6], 2, &[-1], 0), Err(ScheduleError::InvalidRequest));
    // Below the minimum a stop id is an ordinary token; then any stop id ends it.
    let a = scheduler.submit_with_stops(0, vec![5, 6], 6, &[41, 40], 1).unwrap();
    let prefill = scheduler.prepare_step().unwrap().unwrap();
    let events = finish_step(&mut scheduler, &prefill, 40);
    assert_eq!(events.iter().map(|e| (e.request, e.token, e.finish)).collect::<Vec<_>>(), [(a, Some(40), None)]);
    let decode = scheduler.prepare_step().unwrap().unwrap();
    let events = finish_step(&mut scheduler, &decode, 41);
    assert_eq!(events.iter().map(|e| (e.request, e.token, e.finish)).collect::<Vec<_>>(),
               [(a, Some(41), Some(Finish::Stop))]);
    // A stop id on the last allowed token reports a stop: a stop outranks the length limit.
    let b = scheduler.submit_with_stops(0, vec![7], 1, &[40], 0).unwrap();
    let prefill = scheduler.prepare_step().unwrap().unwrap();
    let events = finish_step(&mut scheduler, &prefill, 40);
    assert_eq!(events.iter().map(|e| (e.request, e.finish)).collect::<Vec<_>>(), [(b, Some(Finish::Stop))]);
    // One EOS id through the old entry point is the same rule.
    let c = scheduler.submit_with_eos(0, vec![7], 3, Some(40)).unwrap();
    let prefill = scheduler.prepare_step().unwrap().unwrap();
    let events = finish_step(&mut scheduler, &prefill, 40);
    assert_eq!(events.iter().map(|e| (e.request, e.finish)).collect::<Vec<_>>(), [(c, Some(Finish::Stop))]);
}

#[test]
fn admission_enforces_owner_context_vocabulary_and_queue_capacity() {
    let mut scheduler = planner(2, 4);
    for (owner, prompt, limit) in [
        (8, vec![1], 1),
        (0, Vec::new(), 1),
        (0, vec![1], 0),
        (0, vec![-1], 1),
        (0, vec![VOCAB_SIZE], 1),
        (0, vec![1; 16], 1),
        (0, vec![1], usize::MAX),
    ] {
        assert_eq!(
            scheduler.submit(owner, prompt, limit),
            Err(ScheduleError::InvalidRequest)
        );
    }
    for token in 0..3 {
        scheduler.submit(2, vec![token], 1).unwrap();
    }
    assert_eq!(
        scheduler.submit(2, vec![4], 1),
        Err(ScheduleError::QueueFull)
    );
    assert_eq!(scheduler.waiting_counts(), [0, 0, 3, 0, 0, 0, 0, 0]);
    let plan = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(scheduler.resident_counts()[2], 2);
    assert_eq!(scheduler.waiting_counts()[2], 1);
    assert_eq!(plan.ranks[2].tokens, [0, 1]);
    assert_eq!(finish_step(&mut scheduler, &plan, 700).len(), 2);
    let refill = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(refill.ranks[2].tokens, [2]);
    assert_eq!(refill.ranks[2].sequences[0].slot.generation, 2);
}

#[test]
fn rank_local_c256_batches_prefill_decode_and_delayed_refill() {
    const SLOTS: usize = 32;
    const PROMPT: usize = 8192;
    let allow = [true; DP_OWNERS];
    let mut scheduler = ProScheduler::new(
        Config {
            slots_per_owner: SLOTS,
            max_waiting_per_owner: SLOTS,
            max_context: 9216,
            prefill_tokens_per_owner: PROMPT,
        },
        91,
    )
    .unwrap();
    let requests: [[RequestId; DP_OWNERS]; SLOTS] = std::array::from_fn(|slot| {
        std::array::from_fn(|owner| {
            let output = if (owner, slot) == (0, 0) { 2 } else { 5 };
            scheduler
                .submit(owner, vec![(owner * SLOTS + slot) as i32; PROMPT], output)
                .unwrap()
        })
    });
    let commit = |scheduler: &mut ProScheduler, plan: &RankLocalStepPlan, base| {
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler
            .complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, base))
            .unwrap()
    };
    assert_eq!(scheduler.prepare_step(), Err(ScheduleError::InvalidConfig));
    assert!(scheduler
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .is_none());
    assert_eq!(scheduler.waiting_counts(), [SLOTS; DP_OWNERS]);
    assert_eq!(scheduler.resident_counts(), [0; DP_OWNERS]);

    for (slot, request_ids) in requests.iter().enumerate() {
        let plan = scheduler.prepare_rank_local_step(allow).unwrap().unwrap();
        assert_eq!(plan.id.ordinal, (slot + 1) as u64);
        assert_eq!(plan.mode, RankLocalMode::Prefill);
        assert_eq!(plan.rank_modes, [Some(Phase::Prefill); DP_OWNERS]);
        assert_eq!(
            plan.global_token_offsets,
            std::array::from_fn(|rank| rank * PROMPT)
        );
        assert_eq!(scheduler.resident_counts(), [slot + 1; DP_OWNERS]);
        for (owner, batch) in plan.ranks.iter().enumerate() {
            let [span] = batch.sequences.as_slice() else {
                panic!("expected one 8K prefill span")
            };
            assert_eq!(span.request, request_ids[owner]);
            assert_eq!(
                span.slot,
                SlotId {
                    owner,
                    index: slot,
                    generation: 1
                }
            );
            assert_eq!(span.positions, 0..PROMPT);
            assert!(span.sample);
        }
        assert_eq!(
            commit(&mut scheduler, &plan, 1000 + slot as i32 * 256).len(),
            DP_OWNERS
        );
    }

    let refill = scheduler.submit(0, vec![777; PROMPT], 3).unwrap();
    let decode = scheduler.prepare_rank_local_step(allow).unwrap().unwrap();
    assert_eq!(decode.mode, RankLocalMode::Decode);
    assert_eq!(decode.rank_modes, [Some(Phase::Decode); DP_OWNERS]);
    assert_eq!(
        decode.global_token_offsets,
        std::array::from_fn(|rank| rank * SLOTS)
    );
    for (owner, batch) in decode.ranks.iter().enumerate() {
        assert_eq!(batch.sequences.len(), SLOTS);
        for (slot, span) in batch.sequences.iter().enumerate() {
            assert_eq!(span.request, requests[slot][owner]);
            assert_eq!(span.positions, PROMPT..PROMPT + 1);
            assert_eq!(span.tokens, slot..slot + 1);
            assert_eq!(
                batch.tokens[slot],
                1000 + slot as i32 * 257 + owner as i32 * 8
            );
        }
    }
    let finished = commit(&mut scheduler, &decode, 9000);
    assert_eq!(finished.len(), 256);
    assert_eq!(finished[0].request, requests[0][0]);
    assert_eq!(finished[0].finish, Some(Finish::Length));
    assert_eq!(
        finished
            .iter()
            .filter(|event| event.finish.is_some())
            .count(),
        1
    );

    let mut defer_owner_zero = allow;
    defer_owner_zero[0] = false;
    let delayed = scheduler
        .prepare_rank_local_step(defer_owner_zero)
        .unwrap()
        .unwrap();
    assert_eq!(delayed.mode, RankLocalMode::Decode);
    assert_eq!(delayed.global_token_offsets[DP_OWNERS], 255);
    assert_eq!(delayed.ranks[0].sequences.len(), 31);
    assert_eq!(scheduler.waiting_counts()[0], 1);
    commit(&mut scheduler, &delayed, 10000);

    let mixed = scheduler.prepare_rank_local_step(allow).unwrap().unwrap();
    assert_eq!(mixed.mode, RankLocalMode::Mixed);
    assert_eq!(mixed.rank_modes[0], Some(Phase::Prefill));
    assert_eq!(mixed.rank_modes[1..], [Some(Phase::Decode); DP_OWNERS - 1]);
    assert_eq!(mixed.global_token_offsets[1], PROMPT);
    assert_eq!(mixed.global_token_offsets[DP_OWNERS], PROMPT + 7 * SLOTS);
    assert_eq!(scheduler.waiting_counts(), [0; DP_OWNERS]);
    assert_eq!(scheduler.resident_counts(), [SLOTS; DP_OWNERS]);
    let span = &mixed.ranks[0].sequences[0];
    assert_eq!(span.request, refill);
    assert_eq!(
        span.slot,
        SlotId {
            owner: 0,
            index: 0,
            generation: 2
        }
    );
    assert_eq!(span.positions, 0..PROMPT);
    assert_eq!(
        mixed.ranks[1].sequences[0].positions,
        PROMPT + 2..PROMPT + 3
    );

    let mut acks = completion_batches(mixed.id, &mixed.ranks, 11000);
    acks[0].sequences[0].slot.generation = 1;
    scheduler.mark_dispatched(mixed.id).unwrap();
    assert_eq!(
        scheduler.complete_step(mixed.id, &acks),
        Err(ScheduleError::InvalidCompletion)
    );
    acks[0].sequences[0].slot.generation = 2;
    let committed = scheduler.complete_step(mixed.id, &acks).unwrap();
    assert_eq!(committed.len(), 1 + 7 * SLOTS);
    assert_eq!(committed[0].request, refill);
    assert_eq!(committed[0].token, Some(11000));

    let resumed = scheduler
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(resumed.mode, RankLocalMode::Decode);
    assert_eq!(resumed.global_token_offsets[DP_OWNERS], 256);
    assert_eq!(resumed.ranks[0].tokens[0], 11000);
    assert_eq!(
        resumed.ranks[0].sequences[1].positions,
        PROMPT + 2..PROMPT + 3
    );
    assert_eq!(
        resumed.ranks[1].sequences[0].positions,
        PROMPT + 3..PROMPT + 4
    );
}

#[test]
fn wide_packed_prefill_bounds_aggregate_tails_and_preserves_peer_work() {
    let mut scheduler = ProScheduler::new(
        Config {
            slots_per_owner: 32,
            max_waiting_per_owner: 4,
            max_context: 9472,
            prefill_tokens_per_owner: WIDE_PACKED_BF16_PREFILL_ROWS,
        },
        72,
    )
    .unwrap();
    scheduler.enable_packed_prefill_chunks().unwrap();
    let decode = scheduler.submit(2, vec![1], 8).unwrap();
    let initial = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(initial.id).unwrap();
    scheduler.complete_step(initial.id, &completion_batches(initial.id, &initial.ranks, 100)).unwrap();

    let tails = [64, 64, 128].map(|len| scheduler.submit(0, vec![2; len], 4).unwrap());
    let wide = scheduler.submit(1, vec![3; 2048], 4).unwrap();
    for (step, expected_tails) in [(0, &tails[..2]), (1, &tails[2..])] {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        assert_eq!(plan.mode, RankLocalMode::Mixed);
        assert_eq!(plan.rank_modes[..3], [Some(Phase::Prefill), Some(Phase::Prefill), Some(Phase::Decode)]);
        assert_eq!(plan.ranks[0].tokens.len(), 128);
        assert!(plan.ranks[0].sequences.iter().map(|span| span.request).eq(expected_tails.iter().copied()));
        assert!(plan.ranks[0].sequences.iter().all(|span| span.sample));
        assert_eq!(plan.ranks[1].tokens.len(), 1024);
        assert_eq!(plan.ranks[1].sequences[0].request, wide);
        assert_eq!(plan.ranks[1].sequences[0].positions, step * 1024..(step + 1) * 1024);
        assert_eq!(plan.ranks[2].sequences[0].request, decode);
        assert_eq!(plan.global_token_offsets, [0, 128, 1152, 1153, 1153, 1153, 1153, 1153, 1153]);
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 100)).unwrap();
    }
}

#[test]
fn wide_packed_prefill_uses_eight_1024_spans_then_a_128_tail() {
    let mut scheduler = ProScheduler::new(
        Config {
            slots_per_owner: 32,
            max_waiting_per_owner: 4,
            max_context: 9472,
            prefill_tokens_per_owner: WIDE_PACKED_BF16_PREFILL_ROWS,
        },
        72,
    )
    .unwrap();
    scheduler.enable_packed_prefill_chunks().unwrap();
    let request = scheduler.submit(0, vec![1; 8320], 4).unwrap();
    let peer = scheduler.submit(1, vec![2; 128], 20).unwrap();
    let commit = |scheduler: &mut ProScheduler, plan: &RankLocalStepPlan| {
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 100)).unwrap()
    };
    for step in 0..9 {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        let start = 1024 * step;
        let end = (start + 1024).min(8320);
        let [span] = plan.ranks[0].sequences.as_slice() else { panic!("one active prefill span") };
        assert_eq!((span.request, span.positions.clone(), span.sample), (request, start..end, step == 8));
        assert_eq!(plan.ranks[0].tokens.len(), end - start);
        assert_eq!(plan.rank_modes[0], Some(Phase::Prefill));
        assert_eq!(plan.ranks[1].sequences[0].request, peer);
        assert_eq!(plan.rank_modes[1], Some(if step == 0 { Phase::Prefill } else { Phase::Decode }));
        assert_eq!(plan.rank_modes[2..], [None; 6]);
        commit(&mut scheduler, &plan);
    }
    let next = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(next.rank_modes[0], Some(Phase::Decode));
    assert_eq!(next.ranks[0].sequences[0].positions, 8320..8321);
}

#[test]
fn full_prefill_8192_reserves_exact_pages_until_c256_decode() {
    use crate::pro_paged_kv::{CachePool, Config as KvConfig, PageCounts, PagedKv};

    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 32).unwrap();
    let mut pages: [_; DP_OWNERS] = std::array::from_fn(|owner| {
        PagedKv::new(KvConfig {
            owner,
            epoch: 71,
            slots: MAX_PLANNER_SLOTS_PER_OWNER,
            max_context: FULL_PREFILL_CONTEXT,
            prefill_tokens_per_owner: FULL_PREFILL_PROMPT,
        })
        .unwrap()
    });
    let full = 0..FULL_PREFILL_PROMPT;
    let all = [true; DP_OWNERS];
    assert_eq!(
        scheduler.submit(0, vec![11; 8191], 1024),
        Err(ScheduleError::InvalidRequest)
    );
    assert_eq!(
        scheduler.submit(0, vec![11; 8193], 1024),
        Err(ScheduleError::InvalidRequest)
    );
    assert_eq!(
        scheduler.enable_packed_prefill_chunks(),
        Err(ScheduleError::InvalidConfig)
    );
    assert!(matches!(
        scheduler.prepare_step(),
        Err(ScheduleError::InvalidConfig)
    ));

    for _ in 0..MAX_PLANNER_SLOTS_PER_OWNER {
        for owner in 0..DP_OWNERS {
            scheduler
                .submit(owner, vec![11; FULL_PREFILL_PROMPT], 1024)
                .unwrap();
        }
    }
    assert_eq!(
        scheduler.waiting_counts(),
        [MAX_PLANNER_SLOTS_PER_OWNER; DP_OWNERS]
    );
    for wave in 0..MAX_PLANNER_SLOTS_PER_OWNER {
        let plan = scheduler.prepare_rank_local_step(all).unwrap().unwrap();
        assert_eq!(plan.mode, RankLocalMode::Prefill);
        assert_eq!(
            plan.global_token_offsets,
            std::array::from_fn(|owner| owner * FULL_PREFILL_PROMPT)
        );
        let completions = completion_batches(plan.id, &plan.ranks, 20);
        scheduler.mark_dispatched(plan.id).unwrap();
        for (owner, book) in pages.iter_mut().enumerate() {
            let [span] = plan.ranks[owner].sequences.as_slice() else {
                panic!("expected one full prefill per owner");
            };
            assert_eq!(span.tokens, full);
            assert_eq!(span.positions, full);
            assert_eq!(span.slot.index, wave);
            assert!(span.sample);
            assert_eq!(plan.rank_modes[owner], Some(Phase::Prefill));
            let before = book.available();
            book.prepare(&plan).unwrap();
            assert_eq!(
                book.available(),
                PageCounts {
                    swa: before.swa - 32,
                    c4: before.c4 - 32,
                    c128: before.c128 - 32
                }
            );
            let row = book.span_pages(plan.id, span.request, span.slot).unwrap();
            for (pool, count) in [
                (CachePool::Swa, 8192),
                (CachePool::C4, 2048),
                (CachePool::C128, 64),
            ] {
                assert_eq!(row.writes(pool), 0..count);
                assert!(row.row_id(pool, count - 1).is_ok());
                assert!(row.row_id(pool, count).is_err());
            }
            book.mark_dispatched(plan.id).unwrap();
            book.validate_drained(&completions[owner]).unwrap();
        }
        assert_eq!(
            scheduler
                .complete_step(plan.id, &completions)
                .unwrap()
                .len(),
            DP_OWNERS
        );
        for (book, completion) in pages.iter_mut().zip(&completions) {
            book.commit_drained(completion).unwrap();
        }
    }
    let decode = scheduler.prepare_rank_local_step(all).unwrap().unwrap();
    assert_eq!(decode.mode, RankLocalMode::Decode);
    assert_eq!(
        decode.global_token_offsets,
        std::array::from_fn(|owner| owner * MAX_PLANNER_SLOTS_PER_OWNER)
    );
    for (owner, book) in pages.iter_mut().enumerate() {
        let batch = &decode.ranks[owner];
        assert_eq!(batch.sequences.len(), MAX_PLANNER_SLOTS_PER_OWNER);
        assert!(batch
            .sequences
            .iter()
            .all(|span| span.positions == (8192..8193) && span.sample));
        book.prepare(&decode).unwrap();
    }
}

#[test]
fn full_prefill_8192_respects_blocked_fifo_and_preserves_decode_and_idle() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    let active = scheduler
        .submit(0, vec![51; FULL_PREFILL_PROMPT], 3)
        .unwrap();
    let pending = scheduler
        .submit(1, vec![52; FULL_PREFILL_PROMPT], 3)
        .unwrap();
    let later = scheduler
        .submit(1, vec![53; FULL_PREFILL_PROMPT], 3)
        .unwrap();
    let mut only_first = [false; DP_OWNERS];
    only_first[0] = true;
    let initial = scheduler
        .prepare_rank_local_step(only_first)
        .unwrap()
        .unwrap();
    assert_eq!(initial.ranks[0].sequences[0].request, active);
    assert_eq!(scheduler.waiting_counts()[1], 2);
    scheduler.mark_dispatched(initial.id).unwrap();
    scheduler
        .complete_step(
            initial.id,
            &completion_batches(initial.id, &initial.ranks, 90),
        )
        .unwrap();

    let decode = scheduler
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(decode.rank_modes[0], Some(Phase::Decode));
    assert_eq!(decode.rank_modes[1..], [None; DP_OWNERS - 1]);
    assert_eq!(scheduler.waiting_counts()[1], 2);
    scheduler.abandon_prepared(decode.id).unwrap();

    let mixed = scheduler
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(mixed.mode, RankLocalMode::Mixed);
    assert_eq!(
        mixed.rank_modes[..2],
        [Some(Phase::Decode), Some(Phase::Prefill)]
    );
    assert_eq!(mixed.rank_modes[2..], [None; DP_OWNERS - 2]);
    assert_eq!(
        mixed.global_token_offsets,
        [0, 1, 8193, 8193, 8193, 8193, 8193, 8193, 8193]
    );
    assert_eq!(mixed.ranks[1].sequences.len(), 1);
    assert_eq!(mixed.ranks[1].sequences[0].request, pending);
    assert_eq!(mixed.ranks[1].sequences[0].positions, 0..8192);
    assert_eq!(scheduler.waiting_counts()[1], 1);
    scheduler.abandon_prepared(mixed.id).unwrap();

    let retried = scheduler
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(retried.ranks[1].sequences[0].request, pending);
    assert_eq!(retried.ranks[1].sequences[0].positions, 0..8192);
    scheduler.mark_dispatched(retried.id).unwrap();
    scheduler
        .complete_step(
            retried.id,
            &completion_batches(retried.id, &retried.ranks, 100),
        )
        .unwrap();

    let refill = scheduler
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(refill.ranks[1].sequences.len(), 1);
    let span = &refill.ranks[1].sequences[0];
    assert_eq!(span.request, later);
    assert_eq!(span.positions, 0..8192);
    assert_eq!(span.slot.index, 1);
    scheduler.mark_dispatched(refill.id).unwrap();
    scheduler
        .complete_step(
            refill.id,
            &completion_batches(refill.id, &refill.ranks, 110),
        )
        .unwrap();
    let resumed = scheduler
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(resumed.rank_modes[1], Some(Phase::Decode));
    assert_eq!(resumed.ranks[1].sequences.len(), 2);
    assert!(resumed.ranks[1]
        .sequences
        .iter()
        .all(|span| span.positions == (8192..8193)));
}

#[test]
fn full_decode_b32_fixes_global_batch_and_slot_order_but_allows_dynamic_rows() {
    let width = MAX_PLANNER_SLOTS_PER_OWNER;
    let context = 9472;
    let mut plan = RankLocalStepPlan {
        id: StepId { epoch: 7, ordinal: 19 },
        mode: RankLocalMode::Decode,
        rank_modes: [Some(Phase::Decode); DP_OWNERS],
        ranks: std::array::from_fn(|owner| RankBatch {
            tokens: vec![7; width],
            sampling: Vec::new(),
            sequences: (0..width).map(|row| SequenceSpan {
                request: RequestId { epoch: 7, ordinal: (owner * width + row + 1) as u64 },
                slot: SlotId { owner, index: row, generation: 1 },
                tokens: row..row + 1,
                positions: (8191 + row)..(8192 + row),
                sample: true,
            }).collect(),
        }),
        global_token_offsets: std::array::from_fn(|owner| owner * width),
    };
    assert!(plan.full_decode_b32(context));
    plan.ranks[5].sequences[9].slot.generation += 1;
    plan.ranks[5].sequences[9].request.ordinal += 400;
    plan.ranks[5].sequences[9].positions = 9471..9472;
    plan.ranks[5].tokens[9] = 35;
    assert!(plan.full_decode_b32(context));
    assert!(!plan.full_decode_b32(9471));

    plan.ranks[5].sequences.swap(9, 10);
    assert!(!plan.full_decode_b32(context));
    plan.ranks[5].sequences.swap(9, 10);
    plan.ranks[5].sequences[9].sample = false;
    assert!(!plan.full_decode_b32(context));
    plan.ranks[5].sequences[9].sample = true;
    plan.rank_modes[2] = None;
    assert!(!plan.full_decode_b32(context));
    plan.rank_modes[2] = Some(Phase::Prefill);
    assert!(!plan.full_decode_b32(context));
    plan.rank_modes[2] = Some(Phase::Decode);
    plan.global_token_offsets[7] -= 1;
    assert!(!plan.full_decode_b32(context));
    plan.global_token_offsets[7] += 1;
    plan.ranks[7].tokens.pop();
    plan.ranks[7].sequences.pop();
    assert!(!plan.full_decode_b32(context));
}

#[test]
fn physical_decode_bucket_uses_largest_true_dp_count_and_exact_pinned_keys() {
    fn plan(rows: [usize; DP_OWNERS]) -> RankLocalStepPlan {
        let mut offsets = [0; DP_OWNERS + 1];
        let ranks = std::array::from_fn(|owner| {
            offsets[owner + 1] = offsets[owner] + rows[owner];
            RankBatch {
                tokens: vec![17; rows[owner]],
                sampling: Vec::new(),
                sequences: (0..rows[owner]).map(|row| SequenceSpan {
                    request: RequestId { epoch: 1, ordinal: (owner * 32 + row) as u64 },
                    slot: SlotId { owner, index: row, generation: 3 },
                    tokens: row..row + 1,
                    positions: (8192 + row % 4)..(8193 + row % 4),
                    sample: true,
                }).collect(),
            }
        });
        RankLocalStepPlan {
            id: StepId { epoch: 1, ordinal: 5 },
            mode: RankLocalMode::Decode,
            rank_modes: rows.map(|count| (count != 0).then_some(Phase::Decode)),
            ranks,
            global_token_offsets: offsets,
        }
    }

    for (maximum, bucket) in [
        (1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8), (9, 12), (12, 12),
        (13, 16), (16, 16), (17, 24), (24, 24), (25, 32), (31, 32), (32, 32),
    ] {
        for owner in 0..DP_OWNERS {
            let mut rows = [0; DP_OWNERS];
            rows[owner] = maximum;
            rows[(owner + 1) % DP_OWNERS] = 1;
            let plan = plan(rows);
            assert_eq!(plan.decode_graph_bucket(9472), Some(bucket));
            assert_eq!(plan.padded_decode_b32(9472), bucket == 32);
            assert_eq!(plan.global_token_offsets[DP_OWNERS], maximum + 1);
        }
    }
    assert_eq!(plan([0; DP_OWNERS]).decode_graph_bucket(9472), None);
    let mut bad = plan([1; DP_OWNERS]);
    bad.rank_modes[1] = Some(Phase::Prefill);
    assert_eq!(bad.decode_graph_bucket(9472), None);
    bad.rank_modes[1] = Some(Phase::Decode);
    bad.global_token_offsets[5] -= 1;
    assert_eq!(bad.decode_graph_bucket(9472), None);
    let mut bad = plan([1; DP_OWNERS]);
    bad.ranks[2].sequences[0].slot.index = MAX_PLANNER_SLOTS_PER_OWNER;
    assert_eq!(bad.decode_graph_bucket(9472), None);
    assert_eq!(plan([1; DP_OWNERS]).decode_graph_bucket(8192), None);
}

#[test]
fn mtp_verify_spans_commit_accepted_rows_and_stop_at_finish() {
    let mut scheduler = ProScheduler::new(
        Config {
            slots_per_owner: 2,
            max_waiting_per_owner: 2,
            max_context: 32,
            prefill_tokens_per_owner: 8,
        },
        5,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    let a = scheduler.submit_with_eos(0, vec![1, 2, 3, 4], 6, Some(99)).unwrap();
    let b = scheduler.submit(0, vec![5, 6, 7, 8], 3).unwrap();
    assert_eq!(scheduler.enable_mtp(), Err(ScheduleError::InvalidConfig));
    let step = |scheduler: &mut ProScheduler| {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let done = |plan: &RankLocalStepPlan, rows: &[(Vec<i32>, i32, Option<i32>)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (accepted, token, draft))| {
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: Some(*token), accepted: accepted.clone(), draft: *draft,
                }
            }).collect(),
        })
    };
    // Prefill: both requests sample their first token and a NextN draft.
    let prefill = step(&mut scheduler);
    assert_eq!(prefill.rank_modes[0], Some(Phase::Prefill));
    let events = scheduler.complete_step(prefill.id, &done(&prefill, &[(vec![], 10, Some(11)), (vec![], 20, Some(21))])).unwrap();
    assert_eq!(events.iter().map(|e| e.token).collect::<Vec<_>>(), [Some(10), Some(20)]);
    // Decode: each span verifies [bonus, draft] at positions 4..6.
    let verify = step(&mut scheduler);
    assert_eq!(verify.ranks[0].tokens, [10, 11, 20, 21]);
    assert!(verify.ranks[0].sequences.iter().all(|span| span.positions == (4..6) && span.verify(Some(Phase::Decode))));
    assert_eq!(scheduler.decode_future(verify.id), Ok(None));
    // A draft that differs from the verified row is rejected atomically.
    assert_eq!(
        scheduler.complete_step(verify.id, &done(&verify, &[(vec![12], 13, Some(14)), (vec![], 22, Some(23))])),
        Err(ScheduleError::InvalidCompletion)
    );
    // a accepts its draft (two tokens, position 6); b rejects (one token, position 5).
    let events = scheduler.complete_step(verify.id, &done(&verify, &[(vec![11], 12, Some(13)), (vec![], 22, Some(23))])).unwrap();
    assert_eq!(events.iter().map(|e| (e.request, e.token)).collect::<Vec<_>>(),
        [(a, Some(11)), (a, Some(12)), (b, Some(22))]);
    let next = step(&mut scheduler);
    let spans = &next.ranks[0].sequences;
    // b has one output left (2 of 3), so it decodes one row without its draft.
    assert_eq!((spans[0].positions.clone(), spans[1].positions.clone()), (6..8, 5..6));
    assert_eq!(next.ranks[0].tokens, [12, 13, 22]);
    assert!(!spans[1].verify(next.rank_modes[0]));
    assert_eq!(
        scheduler.complete_step(next.id, &done(&next, &[(vec![13], 99, None), (vec![23], 24, None)])),
        Err(ScheduleError::InvalidCompletion)
    );
    // a: generated 3 of 6, accepts the draft and stops at EOS; b reaches its
    // length limit.
    let events = scheduler.complete_step(next.id, &done(&next, &[(vec![13], 99, None), (vec![], 24, None)])).unwrap();
    assert_eq!(events.iter().map(|e| (e.request, e.token, e.finish)).collect::<Vec<_>>(), [
        (a, Some(13), None), (a, Some(99), Some(Finish::Stop)), (b, Some(24), Some(Finish::Length)),
    ]);
    assert_eq!(scheduler.resident_counts()[0], 0);
}

#[test]
fn mtp_verifies_only_when_two_tokens_fit() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 1, max_waiting_per_owner: 1, max_context: 16, prefill_tokens_per_owner: 4 },
        6,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    scheduler.submit(0, vec![1, 2], 2).unwrap();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(plan.id).unwrap();
    let completion = |plan: &RankLocalStepPlan, token, draft| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id, owner,
            sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion { logprobs: Vec::new(),
                request: span.request, slot: span.slot, positions: span.positions.clone(),
                sampled_token: Some(token), accepted: Vec::new(), draft,
            }).collect(),
        })
    };
    scheduler.complete_step(plan.id, &completion(&plan, 3, Some(4))).unwrap();
    // One token remains: plain decode, the draft is not verified.
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(plan.ranks[0].tokens, [3]);
    assert!(!plan.ranks[0].sequences[0].verify(plan.rank_modes[0]));
}

#[test]
fn mtp_mixed_steps_decode_without_drafts() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 1, max_waiting_per_owner: 1, max_context: 32, prefill_tokens_per_owner: 4 },
        6,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    let completion = |plan: &RankLocalStepPlan, token, draft| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id, owner,
            sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion { logprobs: Vec::new(),
                request: span.request, slot: span.slot, positions: span.positions.clone(),
                sampled_token: span.sample.then_some(token), accepted: Vec::new(),
                draft: span.sample.then_some(draft),
            }).collect(),
        })
    };
    scheduler.submit(0, vec![1, 2], 8).unwrap();
    let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    scheduler.complete_step(prefill.id, &completion(&prefill, 3, 4)).unwrap();
    // Owner 1 admits a prompt while owner 0 decodes with a draft: mixed, one row.
    scheduler.submit(1, vec![5, 6], 8).unwrap();
    let mixed = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(mixed.mode, RankLocalMode::Mixed);
    assert_eq!(mixed.ranks[0].tokens, [3]);
    assert!(!mixed.ranks[0].sequences[0].verify(mixed.rank_modes[0]));
    scheduler.mark_dispatched(mixed.id).unwrap();
    scheduler.complete_step(mixed.id, &completion(&mixed, 7, 9)).unwrap();
    // Both owners decode: the drafts are verified again.
    let decode = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(decode.mode, RankLocalMode::Decode);
    assert_eq!(decode.ranks[0].tokens, [7, 9]);
    assert!(decode.ranks[0].sequences[0].verify(decode.rank_modes[0]));
}

/// R2 D-3e: host cost of the C256 MTP planner per step, split into scheduler
/// work and the JSON the serve <-> planner <-> worker pipes pay. Prints a
/// summary; run with `--ignored --nocapture`.
#[test]
#[ignore]
fn bench_c256_mtp_planner_host_cost() {
    use serde_json::{Value, json};
    use std::time::Instant;
    let mut scheduler = ProScheduler::new_full_prefill_8192(1, MAX_PLANNER_SLOTS_PER_OWNER * 2).unwrap();
    scheduler.enable_mtp().unwrap();
    let mut delayer = prefill_delayer::ProPrefillDelayer::default();
    for _ in 0..MAX_PLANNER_SLOTS_PER_OWNER {
        for owner in 0..DP_OWNERS {
            scheduler.submit_with_eos(owner, vec![11; FULL_PREFILL_PROMPT], 1024, None).unwrap();
        }
    }
    let ms = |start: Instant| start.elapsed().as_secs_f64() * 1e3;
    // [prepare, plan emit+parse, plan digest+broadcast+worker parse, completion
    //  lines+parse, commit broadcast+worker parse, planner parse, complete, events json]
    let names = ["prepare", "plan_json", "plan_fanout", "done_json", "commit_json", "planner_parse", "complete", "events_json"];
    let mut decode = [0f64; 8];
    let mut other = [0f64; 8];
    let (mut decode_steps, mut other_steps, mut sizes) = (0usize, 0usize, [0usize; 3]);
    let mut seed = 7u32;
    loop {
        let mut t = [0f64; 8];
        let start = Instant::now();
        let (_, plan) = delayer.prepare_step(&mut scheduler, [true; DP_OWNERS]).unwrap();
        let Some(plan) = plan else { break };
        scheduler.mark_dispatched(plan.id).unwrap();
        t[0] = ms(start);
        let start = Instant::now();
        let line = serde_json::to_string(&json!({"type": "plan", "plan": &*plan, "waiting": scheduler.waiting_counts()})).unwrap();
        let reply: Value = serde_json::from_str(&line).unwrap();
        t[1] = ms(start);
        let start = Instant::now();
        let digest = serde_json::to_vec(&reply["plan"]).unwrap();
        let prepare = serde_json::to_vec(&json!({"op": "prepare_rank_local_slots", "plan": reply["plan"].clone(), "plan_sha256": digest.len()})).unwrap();
        let worker: Value = serde_json::from_slice(&prepare).unwrap();
        let _ = serde_json::to_vec(&worker["plan"]).unwrap();
        t[2] = ms(start);
        let is_decode = plan.rank_modes.iter().all(|mode| mode.is_none_or(|mode| mode == Phase::Decode));
        let completions: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().map(|span| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let verify = span.verify(plan.rank_modes[owner]);
                let accept = verify && seed % 20 != 0;
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: span.sample.then_some((seed >> 8) as i32 % 100_000 + 1000),
                    accepted: if accept { vec![plan.ranks[owner].tokens[span.tokens.start + 1]] } else { Vec::new() },
                    draft: span.sample.then_some((seed >> 4) as i32 % 100_000 + 1000),
                }
            }).collect(),
        });
        let start = Instant::now();
        let done: Vec<Value> = completions.iter().map(|rank| {
            let line = serde_json::to_string(&json!({"type": "slots_done", "owner": rank.owner, "completion": rank})).unwrap();
            serde_json::from_str::<Value>(&line).unwrap()
        }).collect();
        let gathered: Vec<Value> = done.iter().map(|reply| reply["completion"].clone()).collect();
        t[3] = ms(start);
        let start = Instant::now();
        let commit = serde_json::to_vec(&json!({"op": "commit_slots", "completions": gathered})).unwrap();
        let _: Value = serde_json::from_slice(&commit).unwrap();
        t[4] = ms(start);
        let start = Instant::now();
        let planner_line = serde_json::to_vec(&json!({"op": "complete", "step": plan.id, "completions": gathered})).unwrap();
        let parsed: Value = serde_json::from_slice(&planner_line).unwrap();
        let typed: [RankCompletion; DP_OWNERS] = serde_json::from_value(parsed["completions"].clone()).unwrap();
        t[5] = ms(start);
        let start = Instant::now();
        let events = scheduler.complete_step(plan.id, &typed).unwrap();
        t[6] = ms(start);
        let start = Instant::now();
        let rows: Vec<Value> = events.iter().map(|event| json!({"request": event.request, "slot": event.slot,
            "token": event.token, "finish": event.finish.map(|_| "length")})).collect();
        let line = serde_json::to_string(&json!({"type": "complete", "step": plan.id, "events": rows})).unwrap();
        let _: Value = serde_json::from_str(&line).unwrap();
        t[7] = ms(start);
        let target = if is_decode { decode_steps += 1; &mut decode } else { other_steps += 1; &mut other };
        for (sum, value) in target.iter_mut().zip(t) {
            *sum += value;
        }
        if is_decode && decode_steps == 100 {
            sizes = [prepare.len(), commit.len(), planner_line.len()];
        }
    }
    for (label, sums, steps) in [("decode", decode, decode_steps), ("prefill/mixed", other, other_steps)] {
        let per: Vec<String> = names.iter().zip(sums).map(|(name, sum)| format!("{name}={:.3}", sum / steps.max(1) as f64)).collect();
        println!("BENCH {label} steps={steps} ms/step {} total={:.3}", per.join(" "), sums.iter().sum::<f64>() / steps.max(1) as f64);
    }
    println!("BENCH decode bytes prepare={} commit={} planner_complete={}", sizes[0], sizes[1], sizes[2]);
}

/// R2 D-3e: does a control thread that sleeps between steps (waiting on the
/// GPU) run its per-step JSON slower than one that never idles? Prints the
/// mean of the same work with 0 / 50 ms sleeps and with a 50 ms spin.
#[test]
#[ignore]
fn bench_idle_wake_cost() {
    use serde_json::{Value, json};
    use std::time::{Duration, Instant};
    let rows: Vec<Value> = (0..256).map(|i| json!({"request": {"epoch": 1, "ordinal": i}, "slot": {"owner": i % 8, "index": i / 8},
        "positions": {"start": 8200 + i, "end": 8202 + i}, "sampled_token": 1000 + i, "accepted": [7], "draft": 9})).collect();
    let packet = json!({"op": "commit_prepare_replay", "completions": rows, "plan": rows});
    let work = || {
        let text = serde_json::to_vec(&packet).unwrap();
        let back: Value = serde_json::from_slice(&text).unwrap();
        std::hint::black_box(back);
    };
    for (label, pause, spin) in [("busy", 0u64, false), ("sleep50", 50, false), ("spin50", 50, true)] {
        let mut total = Duration::ZERO;
        for round in 0..60 {
            if pause > 0 {
                let until = Instant::now() + Duration::from_millis(pause);
                if spin { while Instant::now() < until { std::hint::spin_loop(); } } else { std::thread::sleep(until - Instant::now()); }
            }
            let start = Instant::now();
            for _ in 0..4 { work(); }
            if round >= 10 { total += start.elapsed(); }
        }
        println!("BENCH idle-wake {label}: {:.3} ms per 4 packets", total.as_secs_f64() * 1e3 / 50.0);
    }
}

#[test]
fn mtp_verify_continuation_needs_two_more_tokens_and_no_admission() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        7,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    scheduler.submit(0, vec![1, 2, 3, 4], 8).unwrap();
    scheduler.submit(0, vec![5, 6, 7, 8], 8).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(Vec<i32>, i32, Option<i32>)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (accepted, token, draft))| {
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: Some(*token), accepted: accepted.clone(), draft: *draft,
                }
            }).collect(),
        })
    };
    let step = |scheduler: &mut ProScheduler, admit: bool| {
        let plan = scheduler.prepare_rank_local_step([admit; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let prefill = step(&mut scheduler, true);
    assert!(!scheduler.verify_continuation(prefill.id).unwrap());
    scheduler.complete_step(prefill.id, &done(&prefill, &[(vec![], 10, Some(11)), (vec![], 20, Some(21))])).unwrap();
    // Generated 1 of 8 each: two rows now and two more after any accept.
    let verify = step(&mut scheduler, true);
    assert!(scheduler.verify_continuation(verify.id).unwrap());
    scheduler.complete_step(verify.id, &done(&verify, &[(vec![11], 12, Some(13)), (vec![], 22, Some(23))])).unwrap();
    // The planner's successor is the continuation the workers build.
    let next = step(&mut scheduler, false);
    let spans = &next.ranks[0].sequences;
    assert_eq!((spans[0].positions.clone(), spans[1].positions.clone()), (6..8, 5..7));
    assert_eq!(next.ranks[0].tokens, [12, 13, 22, 23]);
    assert_eq!(next.global_token_offsets, verify.global_token_offsets);
    // Generated 3 and 2: still room for two more after two.
    assert!(scheduler.verify_continuation(next.id).unwrap());
    // A request waiting for a vacant slot ends the continuation.
    scheduler.submit(1, vec![9, 9, 9, 9], 8).unwrap();
    assert!(!scheduler.verify_continuation(next.id).unwrap());
    scheduler.complete_step(next.id, &done(&next, &[(vec![13], 14, Some(15)), (vec![23], 24, Some(25))])).unwrap();
    // Generated 5 of 8: the successor could leave a one-row span.
    let third = step(&mut scheduler, false);
    assert!(!scheduler.verify_continuation(third.id).unwrap());
}

/// The first verify step of two requests with stop ids, and its continuation answer.
fn stop_id_continuation(configure: impl FnOnce(&mut ProScheduler)) -> bool {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        7,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    configure(&mut scheduler);
    scheduler.submit_with_stops(0, vec![1, 2, 3, 4], 16, &[99], 0).unwrap();
    scheduler.submit_with_stops(0, vec![5, 6, 7, 8], 16, &[99], 0).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(i32, i32)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, &(token, draft))| {
                SequenceCompletion { logprobs: Vec::new(), request: span.request, slot: span.slot,
                    positions: span.positions.clone(), sampled_token: Some(token), accepted: Vec::new(), draft: Some(draft) }
            }).collect(),
        })
    };
    let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    scheduler.complete_step(prefill.id, &done(&prefill, &[(10, 11), (20, 21)])).unwrap();
    let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(verify.id).unwrap();
    scheduler.verify_continuation(verify.id).unwrap()
}

/// The verify step of two resident requests (`max_output` each, `stops`,
/// `sampling` on the first), its `continuation_blockers` and `verify_continuation`.
fn continuation_reasons(
    configure: impl FnOnce(&mut ProScheduler), stops: &[i32], sampling: Option<SpanSampling>, max_output: usize,
) -> (bool, Vec<&'static str>) {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        7,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    configure(&mut scheduler);
    scheduler.submit_sampled(0, vec![1, 2, 3, 4], max_output, stops, 0, sampling).unwrap();
    scheduler.submit_sampled(0, vec![5, 6, 7, 8], max_output, stops, 0, None).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(i32, i32)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, &(token, draft))| {
                SequenceCompletion { logprobs: Vec::new(), request: span.request, slot: span.slot,
                    positions: span.positions.clone(), sampled_token: Some(token), accepted: Vec::new(), draft: Some(draft) }
            }).collect(),
        })
    };
    let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    assert_eq!(scheduler.continuation_blockers(prefill.id).unwrap(), ["not_decode"]);
    scheduler.complete_step(prefill.id, &done(&prefill, &[(10, 11), (20, 21)])).unwrap();
    let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(verify.id).unwrap();
    // As the batcher asks: the decision (which reads any diagnostic toggle), then its reasons.
    let granted = scheduler.verify_continuation(verify.id).unwrap();
    let reasons = scheduler.continuation_blockers(verify.id).unwrap();
    assert_eq!(granted, reasons.is_empty(), "granted {granted} with blockers {reasons:?}");
    (granted, reasons)
}

#[test]
fn continuation_blockers_list_every_reason_and_are_empty_exactly_when_granted() {
    let hot = SpanSampling { temperature: 0.7, top_k: 40, top_p: 0.9, min_p: 0.0, seed: 17, top_logprobs: None,
                             ..SpanSampling::default() };
    let e2 = |s: &mut ProScheduler| s.enable_verify_continue_stop_ids_with_diag(None).unwrap();
    assert_eq!(continuation_reasons(|_| {}, &[], None, 16), (true, vec![]));
    assert_eq!(continuation_reasons(|_| {}, &[99], None, 16), (false, vec!["stop_ids"]));
    assert_eq!(continuation_reasons(e2, &[99], None, 16), (true, vec![]));
    // A sampled request's span is one row here (no sampled drafts): two reasons.
    assert_eq!(continuation_reasons(|_| {}, &[], Some(hot.clone()), 16), (false, vec!["sampling", "span_shape"]));
    assert_eq!(continuation_reasons(|_| {}, &[99], Some(hot.clone()), 16),
               (false, vec!["sampling", "span_shape", "stop_ids"]));
    assert_eq!(continuation_reasons(e2, &[99], Some(hot), 16), (false, vec!["sampling", "span_shape"]));
    assert_eq!(continuation_reasons(|_| {}, &[], None, 4), (false, vec!["near_max_output"]));
}

#[test]
fn verify_continue_sampled_lets_plain_draws_continue_and_nothing_else() {
    // With sampled drafts (two-row sampled spans) a plain draw continues only
    // with `verify_continue_sampled`; logprobs, penalties, logit bias and a grammar
    // keep ending the continuation.
    let hot = SpanSampling { temperature: 0.7, top_k: 40, top_p: 0.9, min_p: 0.0, seed: 17, top_logprobs: None,
                             ..SpanSampling::default() };
    let drafts = |s: &mut ProScheduler| s.enable_sampled_drafts().unwrap();
    let both = |s: &mut ProScheduler| {
        s.enable_sampled_drafts().unwrap();
        s.enable_verify_continue_sampled_with_diag(None).unwrap();
    };
    assert_eq!(continuation_reasons(drafts, &[], Some(hot.clone()), 16), (false, vec!["sampling"]));
    assert_eq!(continuation_reasons(both, &[], Some(hot.clone()), 16), (true, vec![]));
    // (A request asking for logprobs needs them in its completions, which this helper
    // does not build; the worker's continuation test covers that refusal.)
    // Penalties without `penalty_drafts` also verify no draft (a one-row span).
    assert_eq!(continuation_reasons(both, &[], Some(SpanSampling { frequency_penalty: 0.5, ..hot.clone() }), 16),
               (false, vec!["sampling", "span_shape"]));
    assert_eq!(continuation_reasons(both, &[], Some(SpanSampling { logit_bias: vec![(7, 1.0)], ..hot.clone() }), 16),
               (false, vec!["sampling"]));
    // With stop ids, E2 is needed too.
    let all = |s: &mut ProScheduler| { both(s); s.enable_verify_continue_stop_ids_with_diag(None).unwrap(); };
    assert_eq!(continuation_reasons(both, &[99], Some(hot.clone()), 16), (false, vec!["stop_ids"]));
    assert_eq!(continuation_reasons(all, &[99], Some(hot.clone()), 16), (true, vec![]));
    // The switch needs MTP and sampled drafts.
    let config = Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 };
    let mut scheduler = ProScheduler::new(config, 7).unwrap();
    assert_eq!(scheduler.enable_verify_continue_sampled(), Err(ScheduleError::InvalidConfig));
    scheduler.enable_mtp().unwrap();
    assert_eq!(scheduler.enable_verify_continue_sampled(), Err(ScheduleError::InvalidConfig));
    scheduler.enable_sampled_drafts().unwrap();
    assert_eq!(scheduler.enable_verify_continue_sampled_with_diag(None), Ok(()));
    // The diagnostic toggle file turns it off per decision; absent, the switch holds.
    let dir = std::env::temp_dir().join(format!("ig-sampled-cont-diag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toggle = dir.join("toggle");
    let with_toggle = |content: Option<&str>| {
        match content {
            Some(text) => std::fs::write(&toggle, text).unwrap(),
            None => { let _ = std::fs::remove_file(&toggle); }
        }
        let path = toggle.clone();
        continuation_reasons(move |s: &mut ProScheduler| {
            s.enable_sampled_drafts().unwrap();
            s.enable_verify_continue_sampled_with_diag(Some(path)).unwrap();
        }, &[], Some(hot.clone()), 16).0
    };
    assert!(with_toggle(None));
    assert!(!with_toggle(Some("off\n")));
    assert!(with_toggle(Some("on")));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A verify step on a rank with a vacant slot and a request that arrived
/// after it was planned; (granted, blockers) with `prefill_held` as given.
fn held_continuation(configure: impl FnOnce(&mut ProScheduler), prefill_held: bool) -> (bool, Vec<&'static str>) {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 3, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        7,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    configure(&mut scheduler);
    scheduler.submit(0, vec![1, 2, 3, 4], 16).unwrap();
    scheduler.submit(0, vec![5, 6, 7, 8], 16).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(i32, i32)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, &(token, draft))| {
                SequenceCompletion { logprobs: Vec::new(), request: span.request, slot: span.slot,
                    positions: span.positions.clone(), sampled_token: Some(token), accepted: Vec::new(), draft: Some(draft) }
            }).collect(),
        })
    };
    let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    scheduler.complete_step(prefill.id, &done(&prefill, &[(10, 11), (20, 21)])).unwrap();
    let verify = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(verify.id).unwrap();
    scheduler.submit(0, vec![9, 9, 9], 16).unwrap();
    let granted = scheduler.verify_continuation_held(verify.id, prefill_held).unwrap();
    let reasons = scheduler.continuation_blockers_held(verify.id, prefill_held).unwrap();
    assert_eq!(granted, reasons.is_empty(), "granted {granted} with blockers {reasons:?}");
    (granted, reasons)
}

#[test]
fn verify_continue_held_continues_past_a_vacant_slot_only_while_prefill_is_held() {
    let held = |s: &mut ProScheduler| s.enable_verify_continue_held().unwrap();
    assert_eq!(held_continuation(|_| {}, false), (false, vec!["vacant_slot_with_waiting"]));
    assert_eq!(held_continuation(|_| {}, true), (false, vec!["vacant_slot_with_waiting"]));
    assert_eq!(held_continuation(held, false), (false, vec!["vacant_slot_with_waiting"]));
    assert_eq!(held_continuation(held, true), (true, vec![]));
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 3, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 }, 7,
    ).unwrap();
    assert_eq!(scheduler.enable_verify_continue_held(), Err(ScheduleError::InvalidConfig));
}

#[test]
fn stop_ids_end_the_continuation_unless_verify_continue_stop_ids() {
    // P2.3 (E2): off by default, a request with stop ids ends the continuation as
    // before E2; `verify_continue_stop_ids` lets it take part.
    assert!(!stop_id_continuation(|_| {}));
    if std::env::var_os(STOP_IDS_DIAG_ENV).is_none() {
        assert!(stop_id_continuation(|s| s.enable_verify_continue_stop_ids().unwrap()));
    }
    // The diagnostic toggle file turns it off per decision; absent, the switch holds.
    let dir = std::env::temp_dir().join(format!("ig-stop-ids-diag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toggle = dir.join("toggle");
    let with_toggle = |content: Option<&str>| {
        match content {
            Some(text) => std::fs::write(&toggle, text).unwrap(),
            None => { let _ = std::fs::remove_file(&toggle); }
        }
        let path = toggle.clone();
        stop_id_continuation(move |s| s.enable_verify_continue_stop_ids_with_diag(Some(path)).unwrap())
    };
    assert!(with_toggle(None));
    assert!(!with_toggle(Some("off\n")));
    assert!(with_toggle(Some("on")));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_request_with_stops_continues_and_a_stop_keeps_its_slot_through_the_continuation() {
    // P2.3 (E2): stop ids no longer forbid a verify continuation. A request that
    // stops in the producer finishes there (its events end it), stays in the
    // continuation the workers already run, and leaves after it.
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        7,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    scheduler.enable_verify_continue_stop_ids_with_diag(None).unwrap();
    let stopping = scheduler.submit_with_stops(0, vec![1, 2, 3, 4], 16, &[99], 0).unwrap();
    let running = scheduler.submit_with_stops(0, vec![5, 6, 7, 8], 16, &[99], 0).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(Vec<i32>, i32, Option<i32>)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (accepted, token, draft))| {
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: Some(*token), accepted: accepted.clone(), draft: *draft,
                }
            }).collect(),
        })
    };
    let step = |scheduler: &mut ProScheduler, admit: bool| {
        let plan = scheduler.prepare_rank_local_step([admit; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let prefill = step(&mut scheduler, true);
    scheduler.complete_step(prefill.id, &done(&prefill, &[(vec![], 10, Some(11)), (vec![], 20, Some(21))])).unwrap();
    let verify = step(&mut scheduler, true);
    // Stop ids no longer forbid the continuation.
    assert!(scheduler.verify_continuation(verify.id).unwrap());
    // The first request accepts its draft 11, then stops on 99 (the device's bonus).
    let events = scheduler.complete_step(verify.id, &done(&verify, &[(vec![11], 99, Some(13)), (vec![], 22, Some(23))]))
        .unwrap();
    let finish: Vec<_> = events.iter().filter(|event| event.finish.is_some())
        .map(|event| (event.request, event.token, event.slot, event.release)).collect();
    // The finish is published now, but its slot stays (no slot: nothing to retire yet).
    assert_eq!(finish, [(stopping, Some(99), None, false)]);
    // The planner's successor is still the continuation the workers build: the
    // finishing request feeds the device's bonus and draft at its committed end.
    let next = step(&mut scheduler, false);
    let spans = &next.ranks[0].sequences;
    assert_eq!((spans.len(), spans[0].request, spans[1].request), (2, stopping, running));
    assert_eq!((spans[0].positions.clone(), spans[1].positions.clone()), (6..8, 5..7));
    assert_eq!(next.ranks[0].tokens, [99, 13, 22, 23]);
    // No continuation past a step with a finishing request.
    assert!(!scheduler.verify_continuation(next.id).unwrap());
    // Its results in the continuation are dropped; the slot is released by a
    // release-only event (retire, publish nothing).
    let events = scheduler.complete_step(next.id, &done(&next, &[(vec![13], 14, Some(15)), (vec![23], 24, Some(25))]))
        .unwrap();
    let released: Vec<_> = events.iter().filter(|event| event.request == stopping).copied().collect();
    assert_eq!(released, [RequestEvent {
        request: stopping, slot: Some(spans[0].slot), token: None, finish: Some(Finish::Stop), release: true,
    }]);
    assert_eq!(events.iter().filter(|event| event.request == running).count(), 2);
    let after = step(&mut scheduler, true);
    assert!(after.ranks[0].sequences.iter().all(|span| span.request != stopping));
    // Without a granted continuation a stop releases the slot at once.
    let events = scheduler.complete_step(after.id, &done(&after, &[(vec![], 99, Some(1))])).unwrap();
    assert!(events.iter().any(|event| event.request == running && event.finish.is_some()));
    assert!(scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().is_none());
}

#[test]
fn episode_free_decode_continues_past_a_finishing_request_and_vacates_its_slot() {
    // As E2 above, but the step carrying the finishing request (its extra
    // step) continues too. The grant vacates that request's slot; the planner's own
    // successor after the release is the workers' continuation without that span.
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        7,
    )
    .unwrap();
    assert_eq!(scheduler.enable_verify_continue_finishing(), Err(ScheduleError::InvalidConfig));
    scheduler.enable_mtp().unwrap();
    scheduler.enable_verify_continue_stop_ids_with_diag(None).unwrap();
    scheduler.enable_verify_continue_finishing().unwrap();
    let stopping = scheduler.submit_with_stops(0, vec![1, 2, 3, 4], 16, &[99], 0).unwrap();
    let running = scheduler.submit_with_stops(0, vec![5, 6, 7, 8], 16, &[99], 0).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(Vec<i32>, i32, Option<i32>)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (accepted, token, draft))| {
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: Some(*token), accepted: accepted.clone(), draft: *draft,
                }
            }).collect(),
        })
    };
    let step = |scheduler: &mut ProScheduler, admit: bool| {
        let plan = scheduler.prepare_rank_local_step([admit; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let prefill = step(&mut scheduler, true);
    scheduler.complete_step(prefill.id, &done(&prefill, &[(vec![], 10, Some(11)), (vec![], 20, Some(21))])).unwrap();
    let verify = step(&mut scheduler, true);
    assert!(scheduler.verify_continuation(verify.id).unwrap());
    // Nothing finishes in `verify` yet: nothing to vacate.
    assert_eq!(scheduler.continuation_vacate(verify.id), []);
    scheduler.complete_step(verify.id, &done(&verify, &[(vec![11], 99, Some(13)), (vec![], 22, Some(23))])).unwrap();
    // `next` is the continuation the workers already run, the finishing request in it.
    let next = step(&mut scheduler, false);
    let spans = next.ranks[0].sequences.clone();
    assert_eq!((spans[0].request, spans[1].request), (stopping, running));
    // E2 refused here; 2b continues and vacates the finishing request's slot.
    assert!(scheduler.verify_continuation(next.id).unwrap());
    assert_eq!(scheduler.continuation_blockers(next.id).unwrap(), Vec::<&str>::new());
    assert_eq!(scheduler.continuation_vacate(next.id), [(0, spans[0].slot)]);
    let completions = done(&next, &[(vec![13], 14, Some(15)), (vec![23], 24, Some(25))]);
    let events = scheduler.complete_step(next.id, &completions).unwrap();
    assert!(events.iter().any(|event| event.request == stopping && event.release && event.token.is_none()));
    // The workers' continuation of `next` without the vacated span: `running` at its
    // committed end feeding its bonus and draft.
    let third = step(&mut scheduler, false);
    let own = &third.ranks[0];
    assert_eq!(own.sequences.len(), 1);
    assert_eq!((own.sequences[0].request, own.sequences[0].slot), (running, spans[1].slot));
    let start = completions[0].sequences[1].committed_end(&spans[1], Some(Phase::Decode));
    assert_eq!(own.sequences[0].positions, start..start + 2);
    assert_eq!(own.tokens, [24, 25]);
    // The vacated slot is free again; the continuation of `third` vacates nothing.
    assert!(scheduler.verify_continuation(third.id).unwrap());
    assert_eq!(scheduler.continuation_vacate(third.id), []);
}

#[test]
fn lookup_drafts_widen_verify_spans_and_commit_the_accepted_prefix() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 32 },
        7,
    )
    .unwrap();
    // Lookup drafts need MTP and are set before any request.
    assert_eq!(scheduler.enable_lookup_drafts(4), Err(ScheduleError::InvalidConfig));
    scheduler.enable_mtp().unwrap();
    assert_eq!(scheduler.enable_lookup_drafts(1), Err(ScheduleError::InvalidConfig));
    scheduler.enable_lookup_drafts(4).unwrap();
    assert_eq!(scheduler.verify_rows(), 4);
    // a's prompt repeats "1 2 3 4"; b's prompt has no repetition.
    let a = scheduler.submit(0, vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], 16).unwrap();
    let b = scheduler.submit(0, vec![5, 6, 7, 8, 9, 10], 16).unwrap();
    assert_eq!(scheduler.enable_lookup_drafts(4), Err(ScheduleError::InvalidConfig));
    let step = |scheduler: &mut ProScheduler| {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let done = |plan: &RankLocalStepPlan, rows: &[(Vec<i32>, i32, Option<i32>)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (accepted, token, draft))| {
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: Some(*token), accepted: accepted.clone(), draft: *draft,
                }
            }).collect(),
        })
    };
    let prefill = step(&mut scheduler);
    scheduler.complete_step(prefill.id, &done(&prefill, &[(vec![], 1, Some(2)), (vec![], 50, Some(51))])).unwrap();
    // a: [bonus 1, NextN draft 2, lookup 3, 4]; b: no earlier "50 51", so two rows.
    let verify = step(&mut scheduler);
    assert_eq!(verify.ranks[0].tokens, [1, 2, 3, 4, 50, 51]);
    let spans = &verify.ranks[0].sequences;
    assert_eq!((spans[0].positions.clone(), spans[1].positions.clone()), (12..16, 6..8));
    assert!(spans.iter().all(|span| span.verify(Some(Phase::Decode))));
    // The verify continuation is off for wide spans.
    assert_eq!(scheduler.verify_continuation(verify.id), Ok(false));
    // More accepted drafts than the span has, or an accepted token that is not the draft: rejected.
    for bad in [vec![2, 3, 4, 1], vec![2, 9]] {
        assert_eq!(
            scheduler.complete_step(verify.id, &done(&verify, &[(bad, 1, Some(2)), (vec![], 52, Some(53))])),
            Err(ScheduleError::InvalidCompletion)
        );
    }
    // a accepts all three drafts and samples the bonus 1 (four tokens); b rejects its draft.
    let events = scheduler.complete_step(verify.id, &done(&verify, &[(vec![2, 3, 4], 1, Some(2)), (vec![], 52, Some(53))])).unwrap();
    assert_eq!(events.iter().map(|e| (e.request, e.token)).collect::<Vec<_>>(),
        [(a, Some(2)), (a, Some(3)), (a, Some(4)), (a, Some(1)), (b, Some(52))]);
    let next = step(&mut scheduler);
    let spans = &next.ranks[0].sequences;
    assert_eq!((spans[0].positions.clone(), spans[1].positions.clone()), (16..20, 7..9));
    assert_eq!(next.ranks[0].tokens, [1, 2, 3, 4, 52, 53]);
    // a accepts only the NextN draft and the first lookup draft, then diverges to 9.
    let events = scheduler.complete_step(next.id, &done(&next, &[(vec![2, 3], 9, Some(1)), (vec![53], 54, Some(55))])).unwrap();
    assert_eq!(events.iter().map(|e| (e.request, e.token)).collect::<Vec<_>>(),
        [(a, Some(2)), (a, Some(3)), (a, Some(9)), (b, Some(53)), (b, Some(54))]);
    // a: text now ends "... 2 3 9" with the draft 1: no earlier "9 1", so two rows at 19.
    let third = step(&mut scheduler);
    assert_eq!(third.ranks[0].sequences[0].positions, 19..21);
    assert_eq!(third.ranks[0].tokens[..2], [9, 1]);
}

#[test]
fn lookup_drafts_stop_at_the_output_limit() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 1, max_waiting_per_owner: 1, max_context: 16, prefill_tokens_per_owner: 12 },
        8,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    scheduler.enable_lookup_drafts(4).unwrap();
    // Four output tokens, one sampled by the prefill: three rows fit although four are allowed.
    scheduler.submit(0, vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4], 4).unwrap();
    let step = |scheduler: &mut ProScheduler| {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let done = |plan: &RankLocalStepPlan, accepted: Vec<i32>, token, draft| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion { logprobs: Vec::new(),
                request: span.request, slot: span.slot, positions: span.positions.clone(),
                sampled_token: Some(token), accepted: accepted.clone(), draft,
            }).collect(),
        })
    };
    let prefill = step(&mut scheduler);
    scheduler.complete_step(prefill.id, &done(&prefill, vec![], 1, Some(2))).unwrap();
    let verify = step(&mut scheduler);
    assert_eq!(verify.ranks[0].tokens, [1, 2, 3]);
    assert_eq!(verify.ranks[0].sequences[0].positions, 12..15);
}

#[test]
fn a_request_builds_its_lookup_index_at_its_first_committed_token() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 1, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 32 },
        9,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    scheduler.enable_lookup_drafts(4).unwrap();
    let prompt = vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
    let a = scheduler.submit(0, prompt.clone(), 16).unwrap();
    scheduler.submit(0, vec![5, 6, 7, 8], 16).unwrap();
    // Waiting requests hold no index.
    assert!(scheduler.ranks[0].waiting.iter().all(|req| req.lookup.is_none()));
    let running = |scheduler: &ProScheduler| -> Option<crate::pro_lookup_draft::LookupHistory> {
        scheduler.ranks[0].slots.iter().find_map(|slot| slot.request.as_ref().filter(|req| req.id == a))
            .expect("a holds the slot").lookup.clone()
    };
    let step = |scheduler: &mut ProScheduler| {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let done = |plan: &RankLocalStepPlan, accepted: Vec<i32>, token, draft| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion { logprobs: Vec::new(),
                request: span.request, slot: span.slot, positions: span.positions.clone(),
                sampled_token: Some(token), accepted: accepted.clone(), draft,
            }).collect(),
        })
    };
    // Nor does a's prefill.
    let prefill = step(&mut scheduler);
    assert!(running(&scheduler).is_none());
    scheduler.complete_step(prefill.id, &done(&prefill, vec![], 1, Some(2))).unwrap();
    // Its first committed token builds it: the submitted prompt, then that token.
    let built = running(&scheduler).expect("the first commit builds the index");
    let mut eager = crate::pro_lookup_draft::LookupHistory::new(&prompt);
    eager.push(1);
    assert_eq!(built.len(), eager.len());
    for extra in [vec![2], vec![4], vec![3, 4], vec![9]] {
        assert_eq!(built.drafts(&extra, 3), eager.drafts(&extra, 3));
    }
    // The request behind it still waits without one.
    assert!(scheduler.ranks[0].waiting.iter().all(|req| req.lookup.is_none()));
    // The verify span is the one an index built on submission gives: [bonus 1, NextN draft 2, lookup 3, 4].
    let verify = step(&mut scheduler);
    assert_eq!(verify.ranks[0].tokens, [1, 2, 3, 4]);
}

#[test]
fn sampled_requests_carry_their_sampling_and_verify_no_drafts() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 2, max_context: 64, prefill_tokens_per_owner: 8 },
        8,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    let hot = SpanSampling { temperature: 0.7, top_k: 40, top_p: 0.9, min_p: 0.0, seed: 17, top_logprobs: None, ..SpanSampling::default() };
    // Out-of-range values are refused at submission.
    for bad in [
        SpanSampling { temperature: 0.0, ..hot.clone() }, SpanSampling { temperature: f32::NAN, ..hot.clone() },
        SpanSampling { top_p: 0.0, ..hot.clone() }, SpanSampling { top_p: 1.5, ..hot.clone() }, SpanSampling { min_p: 1.0, ..hot.clone() },
    ] {
        assert_eq!(scheduler.submit_sampled(0, vec![1, 2], 4, &[], 0, Some(bad)), Err(ScheduleError::InvalidRequest));
    }
    let greedy = scheduler.submit(0, vec![1, 2, 3, 4], 8).unwrap();
    let sampled = scheduler.submit_sampled(0, vec![5, 6, 7, 8], 8, &[], 0, Some(hot.clone())).unwrap();
    let done = |plan: &RankLocalStepPlan, rows: &[(Vec<i32>, i32, Option<i32>)]| -> [RankCompletion; DP_OWNERS] {
        std::array::from_fn(|owner| RankCompletion {
            step: plan.id,
            owner,
            sequences: plan.ranks[owner].sequences.iter().zip(rows).map(|(span, (accepted, token, draft))| {
                SequenceCompletion { logprobs: Vec::new(),
                    request: span.request, slot: span.slot, positions: span.positions.clone(),
                    sampled_token: Some(*token), accepted: accepted.clone(), draft: *draft,
                }
            }).collect(),
        })
    };
    let step = |scheduler: &mut ProScheduler| {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        scheduler.mark_dispatched(plan.id).unwrap();
        plan
    };
    let prefill = step(&mut scheduler);
    assert_eq!(prefill.ranks[0].sequences.iter().map(|span| span.request).collect::<Vec<_>>(), [greedy, sampled]);
    assert_eq!(prefill.ranks[0].sampling, [None, Some(hot.clone())]);
    assert_eq!(prefill.ranks[0].span_sampling(1), Some(&hot));
    // Idle ranks keep the greedy wire form.
    assert!(prefill.ranks[1].sampling.is_empty() && !prefill.ranks[1].has_sampling());
    // Both report NextN drafts; only the greedy request verifies its draft.
    scheduler.complete_step(prefill.id, &done(&prefill, &[(vec![], 10, Some(11)), (vec![], 20, Some(21))])).unwrap();
    let decode = step(&mut scheduler);
    assert_eq!(decode.ranks[0].tokens, [10, 11, 20]);
    assert!(decode.ranks[0].sequences[0].verify(decode.rank_modes[0]));
    assert!(!decode.ranks[0].sequences[1].verify(decode.rank_modes[0]));
    assert_eq!(decode.ranks[0].sampling, [None, Some(hot.clone())]);
    // No device-resolved successor while a sampled request decodes.
    assert!(!scheduler.verify_continuation(decode.id).unwrap());
    scheduler.complete_step(decode.id, &done(&decode, &[(vec![11], 12, Some(13)), (vec![], 22, Some(23))])).unwrap();
    // A prefill chunk that does not sample carries no sampling entry.
    let mut chunked = planner(1, 2);
    chunked.submit_sampled(0, vec![1, 2, 3], 2, &[], 0, Some(hot.clone())).unwrap();
    let first = chunked.prepare_step().unwrap().unwrap();
    assert!(!first.ranks[0].sequences[0].sample && first.ranks[0].sampling.is_empty());
}

#[test]
fn rank_batch_sampling_keeps_the_greedy_wire_form() {
    let greedy = RankBatch { tokens: vec![3], sequences: Vec::new(), sampling: Vec::new() };
    let text = serde_json::to_string(&greedy).unwrap();
    assert!(!text.contains("sampling"));
    assert_eq!(serde_json::from_str::<RankBatch>(&text).unwrap(), greedy);
    let hot = SpanSampling { temperature: 1.0, top_k: -1, top_p: 1.0, min_p: 0.05, seed: u64::MAX, top_logprobs: Some(3), ..SpanSampling::default() };
    let sampled = RankBatch { tokens: vec![3, 4], sequences: Vec::new(), sampling: vec![None, Some(hot.clone())] };
    let text = serde_json::to_string(&sampled).unwrap();
    assert_eq!(serde_json::from_str::<RankBatch>(&text).unwrap(), sampled);
    assert!(serde_json::from_str::<SpanSampling>(r#"{"temperature":1,"top_k":0,"top_p":1,"min_p":0,"seed":1,"x":2}"#).is_err());
}

#[test]
fn completions_carry_one_logprob_per_committed_token_when_asked() {
    let mut scheduler = planner(1, 4);
    let wants = SpanSampling { temperature: 0.0, top_k: -1, top_p: 1.0, min_p: 0.0, seed: 5, top_logprobs: Some(2), ..SpanSampling::default() };
    // Greedy with logprobs is a valid sampling; greedy without is not one.
    assert_eq!(scheduler.submit_sampled(0, vec![1, 2], 2, &[], 0,
        Some(SpanSampling { top_logprobs: None, ..wants.clone() })), Err(ScheduleError::InvalidRequest));
    assert_eq!(scheduler.submit_sampled(0, vec![1, 2], 2, &[], 0,
        Some(SpanSampling { top_logprobs: Some(MAX_TOP_LOGPROBS + 1), ..wants.clone() })), Err(ScheduleError::InvalidRequest));
    scheduler.submit_sampled(0, vec![1, 2], 2, &[], 0, Some(wants.clone())).unwrap();
    scheduler.submit(1, vec![3, 4], 2).unwrap();
    let plan = scheduler.prepare_step().unwrap().unwrap();
    scheduler.mark_dispatched(plan.id).unwrap();
    let logprob = |token, top: usize| TokenLogprob { token, logprob: -0.25, top: vec![(token, -0.25); top] };
    let with = |owner0: Vec<TokenLogprob>, owner1: Vec<TokenLogprob>| {
        let mut done = completions(&plan, 40);
        done[0].sequences[0].logprobs = owner0;
        done[1].sequences[0].logprobs = owner1;
        done
    };
    let token0 = 40;
    let token1 = 40 + 8;
    for bad in [
        with(Vec::new(), Vec::new()),                                 // asked, none reported
        with(vec![logprob(token0, 1)], Vec::new()),                   // wrong top count
        with(vec![logprob(token0 + 1, 2)], Vec::new()),               // another token
        with(vec![logprob(token0, 2), logprob(token0, 2)], Vec::new()), // one too many
        with(vec![logprob(token0, 2)], vec![logprob(token1, 0)]),     // not asked
    ] {
        assert_eq!(scheduler.complete_step(plan.id, &bad), Err(ScheduleError::InvalidCompletion));
    }
    let events = scheduler.complete_step(plan.id, &with(vec![logprob(token0, 2)], Vec::new())).unwrap();
    assert_eq!(events.iter().map(|event| event.token).collect::<Vec<_>>(), [Some(token0), Some(token1)]);
}

#[test]
fn sampled_drafts_let_sampled_and_min_p_requests_verify() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 3, max_waiting_per_owner: 3, max_context: 64, prefill_tokens_per_owner: 12 },
        9,
    )
    .unwrap();
    assert_eq!(scheduler.enable_sampled_drafts(), Err(ScheduleError::InvalidConfig));
    scheduler.enable_mtp().unwrap();
    scheduler.enable_sampled_drafts().unwrap();
    let hot = SpanSampling { temperature: 0.8, top_k: -1, top_p: 0.95, min_p: 0.0, seed: 3, top_logprobs: None, ..SpanSampling::default() };
    let min_p = SpanSampling { min_p: 0.1, ..hot.clone() };
    scheduler.submit(0, vec![1, 2, 3, 4], 8).unwrap();
    scheduler.submit_sampled(0, vec![5, 6, 7, 8], 8, &[], 0, Some(hot.clone())).unwrap();
    scheduler.submit_sampled(0, vec![9, 9, 9, 9], 8, &[], 0, Some(min_p.clone())).unwrap();
    let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    let done: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
        step: prefill.id, owner,
        sequences: prefill.ranks[owner].sequences.iter().enumerate().map(|(index, span)| SequenceCompletion {
            logprobs: Vec::new(), request: span.request, slot: span.slot, positions: span.positions.clone(),
            sampled_token: Some(10 + index as i32), accepted: Vec::new(), draft: Some(20 + index as i32),
        }).collect(),
    });
    scheduler.complete_step(prefill.id, &done).unwrap();
    let decode = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let widths: Vec<usize> = decode.ranks[0].sequences.iter().map(|span| span.tokens.len()).collect();
    // Greedy, plain sampled and min-p requests all verify their drafts (the graph's
    // sampling stage draws min-p rows too); edited logits keep width 1 (below).
    assert_eq!(widths, [2, 2, 2]);
    assert_eq!(decode.ranks[0].sampling, [None, Some(hot.clone()), Some(min_p.clone())]);
    scheduler.mark_dispatched(decode.id).unwrap();
    // Still no verify continuation with a sampled request.
    assert!(!scheduler.verify_continuation(decode.id).unwrap());
}

#[test]
fn penalized_and_biased_requests_verify_drafts_only_with_sampled_drafts() {
    // P2.1d: without the graph's sampling stage a request whose logits change
    // before the draw commits one token per step. P2.1c: with it, penalties and
    // the bias apply per verify row (the draft row counts the draft; SGLang's
    // relaxed verify-time penalties are not followed); a grammar request still
    // commits one token per step (its mask follows commits only).
    // Penalties verify drafts only with the separate `penalty_drafts` switch.
    for (sampled_drafts, penalty_drafts) in [(false, false), (true, false), (true, true)] {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 4, max_waiting_per_owner: 4, max_context: 64, prefill_tokens_per_owner: 16 },
        10,
    )
    .unwrap();
    scheduler.enable_mtp().unwrap();
    assert_eq!(scheduler.enable_penalty_drafts(), Err(ScheduleError::InvalidConfig));
    if sampled_drafts {
        scheduler.enable_sampled_drafts().unwrap();
    }
    if penalty_drafts {
        scheduler.enable_penalty_drafts().unwrap();
    }
    let penalized = SpanSampling { temperature: 0.0, frequency_penalty: 0.5, ..SpanSampling::default() };
    let biased = SpanSampling { temperature: 0.7, logit_bias: vec![(5, 2.0)], ..SpanSampling::default() };
    assert!(penalized.valid() && biased.valid() && penalized.edits_logits() && biased.edits_logits());
    // Client defaults (0, 0, 1, no bias) are no edit: such a sampled request keeps its drafts.
    let defaults = SpanSampling {
        temperature: 0.7, presence_penalty: 0.0, frequency_penalty: 0.0, repetition_penalty: 1.0,
        ..SpanSampling::default()
    };
    assert!(!defaults.penalizes() && !defaults.edits_logits());
    // Out of SGLang's or OpenAI's ranges, repeated or outside the vocabulary: refused.
    for bad in [
        SpanSampling { presence_penalty: 2.5, ..penalized.clone() },
        SpanSampling { repetition_penalty: 0.0, ..penalized.clone() },
        SpanSampling { logit_bias: vec![(5, 1.0), (5, 2.0)], ..biased.clone() },
        SpanSampling { logit_bias: vec![(-1, 1.0)], ..biased.clone() },
        SpanSampling { logit_bias: vec![(5, f32::INFINITY)], ..biased.clone() },
    ] {
        assert_eq!(scheduler.submit_sampled(0, vec![1, 2], 4, &[], 0, Some(bad)), Err(ScheduleError::InvalidRequest));
    }
    let grammar = SpanSampling { grammar: true, ..SpanSampling::default() };
    scheduler.submit(0, vec![1, 2, 3, 4], 8).unwrap();
    scheduler.submit_sampled(0, vec![5, 6, 7, 8], 8, &[], 0, Some(penalized.clone())).unwrap();
    scheduler.submit_sampled(0, vec![9, 9, 9, 9], 8, &[], 0, Some(biased.clone())).unwrap();
    scheduler.submit_sampled(0, vec![3, 3, 3, 3], 8, &[], 0, Some(grammar.clone())).unwrap();
    let prefill = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(prefill.id).unwrap();
    let done: [RankCompletion; DP_OWNERS] = std::array::from_fn(|owner| RankCompletion {
        step: prefill.id, owner,
        sequences: prefill.ranks[owner].sequences.iter().enumerate().map(|(index, span)| SequenceCompletion {
            logprobs: Vec::new(), request: span.request, slot: span.slot, positions: span.positions.clone(),
            sampled_token: Some(10 + index as i32), accepted: Vec::new(), draft: Some(20 + index as i32),
        }).collect(),
    });
    scheduler.complete_step(prefill.id, &done).unwrap();
    let decode = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let widths: Vec<usize> = decode.ranks[0].sequences.iter().map(|span| span.tokens.len()).collect();
    // Spans: greedy, penalized, biased, grammar.
    let expected = match (sampled_drafts, penalty_drafts) {
        (true, true) => [2, 2, 2, 1],
        (true, false) => [2, 1, 2, 1],
        _ => [2, 1, 1, 1],
    };
    assert_eq!(widths, expected);
    assert_eq!(decode.ranks[0].sampling, [None, Some(penalized), Some(biased), Some(grammar)]);
    // The wire carries the penalties and the bias only when set.
    let text = serde_json::to_string(&decode.ranks[0]).unwrap();
    assert!(text.contains("\"frequency_penalty\":0.5") && text.contains("\"logit_bias\":[[5,2.0]]"));
    assert!(!text.contains("presence_penalty") && !text.contains("repetition_penalty"));
    }
}

#[test]
fn token_masks_round_trip_and_grammar_requests_edit_logits() {
    let mut words = vec![0u32; MASK_WORDS];
    words[0] = 0b1011;
    words[MASK_WORDS - 1] = u32::MAX;
    words[1234] = 0x8000_0001;
    let text = encode_mask(&words);
    assert_eq!(decode_mask(&text).unwrap(), words);
    assert!(decode_mask("AAA").is_err() && decode_mask(&encode_mask(&words[..10])).is_err());
    assert!(decode_mask(&text.replace('A', "*")).is_err());
    // A grammar request edits its logits (argmax of the masked logits, no drafts);
    // the flag and the mask travel only when set.
    let grammar = SpanSampling { grammar: true, ..SpanSampling::default() };
    assert!(grammar.valid() && grammar.edits_logits());
    let text = serde_json::to_string(&SpanSampling { temperature: 0.5, ..SpanSampling::default() }).unwrap();
    assert!(!text.contains("grammar") && !text.contains("mask"));
}

/// Form B: a waiting request's prefill starts at its cached prefix.
#[test]
fn a_cached_prefix_moves_the_first_prefill_span_to_the_hit() {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 2, max_waiting_per_owner: 3, max_context: 4096, prefill_tokens_per_owner: 2048 },
        71,
    )
    .unwrap();
    let prompt: Vec<i32> = (0..1000).collect();
    let hit = scheduler.submit(3, prompt.clone(), 4).unwrap();
    let cold = scheduler.submit(3, prompt.clone(), 4).unwrap();
    // Negative cases: misaligned, not shorter than the prompt, wrong owner, unknown.
    assert_eq!(scheduler.set_cached_prefix(3, hit, 700), Err(ScheduleError::InvalidRequest));
    assert_eq!(scheduler.set_cached_prefix(3, hit, 1024), Err(ScheduleError::InvalidRequest));
    assert_eq!(scheduler.set_cached_prefix(2, hit, 768), Err(ScheduleError::UnknownRequest));
    assert_eq!(scheduler.set_cached_prefix(3, cold, 0), Ok(false));
    assert_eq!(scheduler.set_cached_prefix(3, hit, 768), Ok(true));
    assert_eq!(scheduler.set_cached_prefix(3, hit, 768), Err(ScheduleError::InvalidRequest), "only once, before it runs");
    let plan = scheduler.prepare_step().unwrap().unwrap();
    assert_eq!(plan.phase, Phase::Prefill);
    let spans = &plan.ranks[3].sequences;
    let of = |request| spans.iter().find(|span| span.request == request).unwrap();
    assert_eq!(of(hit).positions, 768..1000);
    assert_eq!(of(hit).tokens.len(), 232);
    assert_eq!(of(cold).positions, 0..1000);
    let flat = &plan.ranks[3].tokens;
    assert_eq!(&flat[of(hit).tokens.clone()], &prompt[768..]);
}

#[test]
fn a_full_8192_prefill_ignores_a_cached_prefix() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 32).unwrap();
    let request = scheduler.submit(0, vec![5; FULL_PREFILL_PROMPT], 4).unwrap();
    assert_eq!(scheduler.set_cached_prefix(0, request, 4096), Ok(false));
    assert_eq!(scheduler.ranks[0].waiting.front().map(|req| req.position), Some(0), "recomputed from 0");
}

/// The prefill chunks one variable prompt takes on owner 0, as
/// (token rows, real rows, sample) per step, run to the first decode.
fn variable_chunks(padding: bool, prompt: usize, max_output: usize) -> Vec<(usize, usize, bool)> {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    if padding {
        scheduler.enable_variable_tail_padding().unwrap();
    }
    scheduler.submit(0, (0..prompt as i32).map(|t| 100 + t % 50).collect(), max_output).unwrap();
    let mut chunks = Vec::new();
    loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            return chunks;
        }
        let rank = &plan.ranks[0];
        assert_eq!(rank.sequences.len(), 1);
        let span = &rank.sequences[0];
        assert_eq!(span.tokens, 0..rank.tokens.len());
        // Padding rows hold token 0 past the real ones.
        assert!(rank.tokens[span.positions.len()..].iter().all(|&token| token == 0));
        chunks.push((span.tokens.len(), span.positions.len(), span.sample));
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
}

fn wide_variable_chunks(prompt: usize) -> Vec<(usize, std::ops::Range<usize>, bool)> {
    let mut scheduler = ProScheduler::new_full_prefill_8192(75, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.submit(0, (0..prompt as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    let mut chunks = Vec::new();
    loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            return chunks;
        }
        let span = &plan.ranks[0].sequences[0];
        chunks.push((span.tokens.len(), span.positions.clone(), span.sample));
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
}

#[test]
fn padded_wide_chunks_complete_at_most_128_c4_windows() {
    // End / 4 - start / 4 <= 128 at the bound, 129 one row past it.
    for position in 0..4096 {
        let real = padded_wide_real_rows(position);
        assert!((position + real) / 4 - position / 4 == PADDED_WIDE_C4_WINDOWS, "{position}");
        assert!((position + real + 1) / 4 - position / 4 == PADDED_WIDE_C4_WINDOWS + 1, "{position}");
    }
    assert_eq!(padded_wide_real_rows(0), 515);
    // A 900-token prompt alone: two padded 1024-row chunks (515 + 385 real rows),
    // 128 and 97 C4 windows, instead of one with 225.
    assert_eq!(wide_variable_chunks(900), [(1024, 0..515, false), (1024, 515..900, true)]);
    // Up to 515 real rows still fit one padded chunk; an exact 1024 needs none.
    assert_eq!(wide_variable_chunks(515), [(1024, 0..515, true)]);
    assert_eq!(wide_variable_chunks(1024), [(1024, 0..1024, true)]);
    // Every chunk a lone prompt of 129..2100 tokens takes completes an admitted
    // number of C4 windows: up to 128, or exactly 256 for an unpadded wide chunk.
    for prompt in (129..2100).step_by(7) {
        for (rows, positions, _) in wide_variable_chunks(prompt) {
            let windows = positions.end / 4 - positions.start / 4;
            assert!(windows <= 128 || (rows == 1024 && positions.len() == 1024 && windows == 256),
                    "{prompt}: chunk {positions:?} of {rows} rows completes {windows} C4 windows");
        }
    }
}

#[test]
fn variable_tail_padding_takes_the_smallest_covering_bucket() {
    // Splitting down: 34 = 8 + 8 + 8 + 8 + 1 + 1, one chunk per step.
    assert_eq!(variable_chunks(false, 34, 3),
               [(8, 8, false), (8, 8, false), (8, 8, false), (8, 8, false), (1, 1, false), (1, 1, true)]);
    // Padding: one 64-row chunk with 34 real rows.
    assert_eq!(variable_chunks(true, 34, 3), [(64, 34, true)]);
    // Exact buckets and one row need no padding.
    assert_eq!(variable_chunks(true, 64, 3), [(64, 64, true)]);
    assert_eq!(variable_chunks(true, 1, 3), [(1, 1, true)]);
    assert_eq!(variable_chunks(true, 7, 3), [(8, 7, true)]);
    // 852 = 6 x 128 + 84 (padded to 128): 7 steps instead of 13
    // (84 = 64 + 8 + 8 + 1 + 1 + 1 + 1 split down).
    let mut expected = vec![(128, 128, false); 6];
    expected.push((128, 84, true));
    assert_eq!(variable_chunks(true, 852, 3), expected);
    assert_eq!(variable_chunks(false, 852, 3).len(), 13);
}

#[test]
fn padding_diag_toggle_is_inert_unless_set_and_switches_padding_per_plan() {
    // Without IG_PRO_PADDING_DIAG_TOGGLE the plain switch keeps
    // no toggle and pads with token 0 (the golden plan digests cover its plans).
    if std::env::var_os(PADDING_DIAG_ENV).is_none() {
        let mut scheduler = ProScheduler::new_full_prefill_8192(73, 4).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding().unwrap();
        assert!(scheduler.padding_diag.is_none());
        assert_eq!(scheduler.padding_token, 0);
    }
    let dir = std::env::temp_dir().join(format!("ig-padding-diag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toggle = dir.join("toggle");
    let first_span = |content: Option<&str>| {
        match content {
            Some(text) => std::fs::write(&toggle, text).unwrap(),
            None => { let _ = std::fs::remove_file(&toggle); }
        }
        let mut scheduler = ProScheduler::new_full_prefill_8192(74, 4).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        scheduler.enable_variable_tail_padding_with_diag(Some(toggle.clone())).unwrap();
        scheduler.submit(0, vec![101; 34], 3).unwrap();
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        let rank = &plan.ranks[0];
        let span = &rank.sequences[0];
        (span.tokens.len(), span.positions.clone(), rank.tokens[span.tokens.clone()][34.min(span.tokens.len())..].to_vec())
    };
    // No file: padded as configured, with token 0.
    assert_eq!(first_span(None), (64, 0..34, vec![0; 30]));
    // "off": split down as without padding (34 = 8 + 8 + 8 + 8 + 1 + 1).
    assert_eq!(first_span(Some("off\n")), (8, 0..8, vec![]));
    // "token=1": padded with token 1 instead.
    assert_eq!(first_span(Some("token=1")), (64, 0..34, vec![1; 30]));
    // An unusable value falls back to the plain padding.
    assert_eq!(first_span(Some("token=-5")), (64, 0..34, vec![0; 30]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn variable_tail_padding_ends_within_the_context() {
    // 9470 = 73 x 128 + 126: the 126-row tail pads to 128 and ends at 9472 exactly
    // (chunks from position 0 start on multiples of 128, and 9472 is one).
    let chunks = variable_chunks(true, 9470, 2);
    assert_eq!(chunks.len(), 74);
    assert_eq!(*chunks.last().unwrap(), (128, 126, true));
    assert_eq!(chunks.iter().map(|chunk| chunk.1).sum::<usize>(), 9470);
}

#[test]
fn variable_tail_padding_shares_the_owner_budget_between_short_prompts() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding().unwrap();
    let first = scheduler.submit(0, vec![101; 34], 3).unwrap();
    let second = scheduler.submit(0, vec![102; 40], 3).unwrap();
    let third = scheduler.submit(0, vec![103; 5], 3).unwrap();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let rank = &plan.ranks[0];
    // 64 + 64 rows fill the 128-row budget; the third waits.
    assert_eq!(rank.sequences.iter().map(|span| span.request).collect::<Vec<_>>(), [first, second]);
    assert_eq!(rank.sequences.iter().map(|span| (span.tokens.len(), span.positions.clone()))
                   .collect::<Vec<_>>(), [(64, 0..34), (64, 0..40)]);
    assert_eq!(rank.tokens.len(), 128);
    assert_eq!(scheduler.waiting_counts()[0], 1);
    scheduler.mark_dispatched(plan.id).unwrap();
    scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    let next = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let span = next.ranks[0].sequences.iter().find(|span| span.request == third).unwrap();
    assert_eq!((span.tokens.len(), span.positions.clone(), span.sample), (8, 0..5, true));
}

#[test]
fn variable_tail_padding_needs_the_variable_full_prefill() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    assert!(scheduler.enable_variable_tail_padding().is_err());
}

/// The kinds of the next `steps` rank-local steps, completing each.
fn no_mix_kinds(scheduler: &mut ProScheduler, steps: usize) -> Vec<Arc<RankLocalStepPlan>> {
    let mut plans = Vec::new();
    for _ in 0..steps {
        let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { break };
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
        plans.push(plan);
    }
    plans
}

/// A request admitted at a decode pass (no span in it) and cancelled while that step runs
/// leaves after the step without a slot to retire, as no worker ran it; one cancelled after its
/// chunk ran retires its slot.
#[test]
fn a_cancellation_after_a_step_retires_only_a_slot_that_ran() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    let decoding = scheduler.submit(0, vec![101; 8], 50).unwrap();
    no_mix_kinds(&mut scheduler, 1);
    let late = scheduler.submit(0, vec![102; 8], 50).unwrap();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(plan.mode, RankLocalMode::Decode);
    assert_eq!(scheduler.resident_counts()[0], 2, "admitted at the decode pass");
    scheduler.mark_dispatched(plan.id).unwrap();
    assert_eq!(scheduler.cancel(late), Ok(Cancellation::AfterStep));
    assert_eq!(scheduler.cancel(decoding), Ok(Cancellation::AfterStep));
    let events = scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    let cancelled: Vec<_> = events.iter().filter(|event| event.finish == Some(Finish::Cancelled))
        .map(|event| (event.request, event.slot)).collect();
    assert_eq!(cancelled, [(decoding, Some(plan.ranks[0].sequences[0].slot)), (late, None)]);
    assert_eq!(scheduler.resident_counts()[0], 0);
    assert_eq!(scheduler.unstarted_cancellations(), 1, "only the request that never ran");
}

#[test]
fn no_mixed_steps_alternate_prefill_and_decode_and_idle_the_other_owners() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    let decoding = scheduler.submit(0, vec![101; 8], 50).unwrap();
    // Owner 0 prefills its 8 tokens in one step, then decodes.
    let plans = no_mix_kinds(&mut scheduler, 2);
    assert_eq!(plans[0].mode, RankLocalMode::Prefill);
    assert_eq!(plans[1].mode, RankLocalMode::Decode);
    // A 34-token prompt on owner 1 (8 + 8 + 8 + 8 + 1 + 1, six chunks) while owner 0
    // decodes: prefill steps idle owner 0 and alternate with decode steps.
    let late = scheduler.submit(1, vec![102; 34], 3).unwrap();
    let plans = no_mix_kinds(&mut scheduler, 12);
    for plan in &plans {
        assert_ne!(plan.mode, RankLocalMode::Mixed);
        match plan.mode {
            RankLocalMode::Prefill => {
                assert_eq!(plan.rank_modes[0], None);
                assert_eq!(plan.ranks[1].sequences[0].request, late);
            }
            RankLocalMode::Decode => assert_eq!(plan.ranks[0].sequences[0].request, decoding),
            RankLocalMode::Mixed => unreachable!(),
        }
    }
    let kinds: Vec<_> = plans.iter().map(|plan| plan.mode).collect();
    assert_eq!(kinds[..4], [RankLocalMode::Prefill, RankLocalMode::Decode, RankLocalMode::Prefill, RankLocalMode::Decode]);
    assert_eq!(kinds.iter().filter(|&&mode| mode == RankLocalMode::Prefill).count(), 6);
}

#[test]
fn no_mixed_steps_decode_the_resident_requests_of_a_prefilling_owner() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    let first = scheduler.submit(0, vec![101; 8], 50).unwrap();
    no_mix_kinds(&mut scheduler, 2);
    let second = scheduler.submit(0, vec![102; 20], 3).unwrap();
    let plans = no_mix_kinds(&mut scheduler, 2);
    // The prefill step carries the new prompt only; the decode step decodes the
    // resident request on the same owner while the new one waits in prefill.
    assert_eq!(plans[0].mode, RankLocalMode::Prefill);
    assert_eq!(plans[0].ranks[0].sequences.iter().map(|span| span.request).collect::<Vec<_>>(), [second]);
    assert_eq!(plans[1].mode, RankLocalMode::Decode);
    assert_eq!(plans[1].ranks[0].sequences.iter().map(|span| span.request).collect::<Vec<_>>(), [first]);
}

#[test]
fn without_decode_work_no_mixed_steps_prefill_back_to_back() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    scheduler.submit(2, vec![103; 20], 3).unwrap();
    let kinds: Vec<_> = no_mix_kinds(&mut scheduler, 4).iter().map(|plan| plan.mode).collect();
    // 20 = 8 + 8 + 1 + 1 + 1 + 1: prefill until the first token, then decode.
    assert!(kinds.starts_with(&[RankLocalMode::Prefill; 4]));
}

/// Every plan and event of a mixed variable-length workload,
/// hashed. With 128 variable rows (the default) it must equal the digest the
/// planner produced before V5.
fn variable_workload_digest(configure: impl FnOnce(&mut ProScheduler)) -> String {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 64).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    configure(&mut scheduler);
    let lengths = [8192, 1, 7, 34, 63, 64, 65, 129, 852, 1500, 8191, 300, 9000, 2, 17, 128, 1024, 1025, 4000, 40];
    for (index, &length) in lengths.iter().enumerate() {
        let prompt: Vec<i32> = (0..length as i32).map(|t| 100 + (t * 7 + index as i32) % 5000).collect();
        scheduler.submit(index % DP_OWNERS, prompt, 3 + index % 5).unwrap();
    }
    let mut bytes = Vec::new();
    for step in 0..2000 {
        let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { break };
        bytes.extend(serde_json::to_vec(&*plan).unwrap());
        scheduler.mark_dispatched(plan.id).unwrap();
        let events = scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90 + step)).unwrap();
        // E2 added RequestEvent::release; it is false throughout this
        // workload, and without it the digests are those of the planner before V5.
        bytes.extend(format!("{events:?}").replace(", release: false", "").into_bytes());
    }
    ring::digest::digest(&ring::digest::SHA256, &bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn variable_prefill_rows_128_plans_exactly_as_before_v5() {
    // Digests of the planner before V5 on the same workload.
    const DEFAULT: &str = "75c6848ba999ba346f286d35e098a78f38e813cf965f3a751e1f5a9544067373";
    const PADDING: &str = "09997f905597fab8f83ce86ece5472302f93485e10eae3b0c6065efc9b77c05b";
    const PADDING_NO_MIX: &str = "1af202aa9d32773c54cb2bfa3e913a15d7bac367e018926cd47439f34d4987ee";
    let rows128 = |s: &mut ProScheduler| s.enable_variable_prefill_rows(128).unwrap();
    assert_eq!(variable_workload_digest(|_| {}), DEFAULT);
    assert_eq!(variable_workload_digest(rows128), DEFAULT);
    assert_eq!(variable_workload_digest(|s| { s.enable_variable_tail_padding().unwrap(); rows128(s) }), PADDING);
    // No mixed steps changed after that planner (the prefill-future fix): 128 set
    // explicitly plans as the default does.
    let _ = PADDING_NO_MIX;
    let no_mix = |s: &mut ProScheduler| { s.enable_variable_tail_padding().unwrap(); s.enable_no_mixed_steps().unwrap(); };
    assert_eq!(variable_workload_digest(|s| { no_mix(s); rows128(s) }), variable_workload_digest(no_mix));
    // 1024 rows plan differently.
    assert_ne!(variable_workload_digest(|s| s.enable_variable_prefill_rows(1024).unwrap()), DEFAULT);
}

#[test]
fn variable_prefill_rows_1024_share_an_owner_step_between_prompts() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 64).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding().unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    for index in 0..20 {
        scheduler.submit(0, vec![100 + index; 34], 3).unwrap();
    }
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let rank = &plan.ranks[0];
    // Sixteen 34-token prompts padded to 64 rows fill the 1024 rows of one step
    // (128 rows took two); each is a chunk of its own.
    assert_eq!(rank.sequences.len(), 16);
    assert!(rank.sequences.iter().all(|span| span.tokens.len() == 64 && span.positions.len() == 34 && span.sample));
    assert_eq!(rank.tokens.len(), 1024);
    assert!(rank.sequences.iter().all(|span| packed_prefill_span_supported(span.tokens.len(), 1024)));
}

#[test]
fn variable_prefill_rows_1024_take_whole_chunks_for_long_prompts() {
    let chunks = |padding: bool, length: usize| {
        let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
        scheduler.enable_variable_full_prefill().unwrap();
        if padding {
            scheduler.enable_variable_tail_padding().unwrap();
        }
        scheduler.enable_variable_prefill_rows(1024).unwrap();
        scheduler.submit(0, (0..length as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
        let mut out = Vec::new();
        loop {
            let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
            if plan.rank_modes[0] == Some(Phase::Decode) {
                return out;
            }
            let span = &plan.ranks[0].sequences[0];
            out.push((span.tokens.len(), span.positions.len()));
            scheduler.mark_dispatched(plan.id).unwrap();
            scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
        }
    };
    // 2500 = 1024 + 1024 + 452: two whole chunks, then the tail (padded to 1024
    // with tail padding; split down to 128-row chunks without).
    assert_eq!(chunks(true, 2500), [(1024, 1024), (1024, 1024), (1024, 452)]);
    assert_eq!(chunks(false, 2500)[..3], [(1024, 1024), (1024, 1024), (128, 128)]);
    // A short tail still takes its small bucket.
    assert_eq!(chunks(true, 34), [(64, 34)]);
    assert!(scheduler_rejects_odd_rows());
}

fn scheduler_rejects_odd_rows() -> bool {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_prefill_rows(512).is_err()
        && ProScheduler::new_full_prefill_8192(71, 4).unwrap().enable_variable_prefill_rows(1024).is_err()
}

#[test]
fn a_mid_tail_does_not_monopolize_the_1024_rows_when_other_prompts_wait() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 64).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding().unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    // Chat-length prompts on one owner: each takes a 128-row chunk and they share
    // the step, instead of the first padding to 1024 rows alone (P1).
    for index in 0..5 {
        scheduler.submit(0, vec![100 + index; 134], 3).unwrap();
    }
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let rank = &plan.ranks[0];
    assert_eq!(rank.sequences.len(), 5);
    assert!(rank.sequences.iter().all(|span| span.tokens.len() == 128 && !span.sample));
    // Alone, a mid tail still pads to one 1024-row chunk.
    let mut alone = ProScheduler::new_full_prefill_8192(71, 64).unwrap();
    alone.enable_variable_full_prefill().unwrap();
    alone.enable_variable_tail_padding().unwrap();
    alone.enable_variable_prefill_rows(1024).unwrap();
    alone.submit(0, vec![7; 134], 3).unwrap();
    let plan = alone.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!((plan.ranks[0].sequences[0].tokens.len(), plan.ranks[0].sequences[0].positions.len()), (1024, 134));
}

/// One prompt's chunks (rows, positions, samples) with the 256 / 512 span
/// buckets, optionally behind a toggle file.
fn bucketed_variable_chunks(prompt: usize, toggle: Option<std::path::PathBuf>) -> Vec<(usize, std::ops::Range<usize>, bool)> {
    let mut scheduler = ProScheduler::new_full_prefill_8192(76, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_span_buckets_with_diag(toggle).unwrap();
    scheduler.submit(0, (0..prompt as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    let mut chunks = Vec::new();
    loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            return chunks;
        }
        let span = &plan.ranks[0].sequences[0];
        assert!(packed_prefill_span_supported(span.tokens.len(), 1024));
        chunks.push((span.tokens.len(), span.positions.clone(), span.sample));
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
}

#[test]
fn span_buckets_pad_a_short_tail_to_256_or_512_and_split_a_longer_one() {
    // A lone 214-token prompt pads to 256 rows instead of 1024; 300 to 512.
    assert_eq!(bucketed_variable_chunks(214, None), vec![(256, 0..214, true)]);
    assert_eq!(bucketed_variable_chunks(300, None), vec![(512, 0..300, true)]);
    // 600 tokens: an unpadded 512-row chunk, then the 88-token tail padded to 128
    // (without the buckets: a 1024-row chunk carrying the 128 C4 windows' rows, then the tail).
    assert_eq!(bucketed_variable_chunks(600, None), vec![(512, 0..512, false), (128, 512..600, true)]);
    assert_eq!(wide_variable_chunks(600)[0].0, 1024);
    // Short tails keep the narrow buckets; a 1500-token prompt takes 1024 then 476 -> 512.
    assert_eq!(bucketed_variable_chunks(100, None), vec![(128, 0..100, true)]);
    assert_eq!(bucketed_variable_chunks(1500, None), vec![(1024, 0..1024, false), (512, 1024..1500, true)]);
}

/// The default variable settings (tail padding, 1024 rows, 256 / 512 buckets) plus whole spans.
fn whole_span_scheduler(epoch: u64) -> ProScheduler {
    let mut scheduler = ProScheduler::new_full_prefill_8192(epoch, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_span_buckets_with_diag(None).unwrap();
    scheduler.enable_variable_whole_spans().unwrap();
    scheduler
}

/// One prompt's chunks (rows, positions, samples) under whole spans.
fn whole_variable_chunks(prompt: usize) -> Vec<(usize, std::ops::Range<usize>, bool)> {
    let mut scheduler = whole_span_scheduler(79);
    scheduler.submit(0, (0..prompt as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    let mut chunks = Vec::new();
    loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            return chunks;
        }
        let span = &plan.ranks[0].sequences[0];
        chunks.push((span.tokens.len(), span.positions.clone(), span.sample));
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
}

#[test]
fn whole_spans_take_the_remaining_rows_unpadded() {
    // A tail goes in one unpadded chunk of its own width (the buckets pad 77 to 128,
    // 214 to 256, 300 to 512; without padding they split down into many steps).
    assert_eq!(whole_variable_chunks(77), vec![(77, 0..77, true)]);
    assert_eq!(whole_variable_chunks(214), vec![(214, 0..214, true)]);
    assert_eq!(whole_variable_chunks(300), vec![(300, 0..300, true)]);
    assert_eq!(bucketed_variable_chunks(300, None), vec![(512, 0..300, true)]);
    // A long prompt takes the owner's 1024 rows a step, then its tail unpadded.
    assert_eq!(whole_variable_chunks(1500), vec![(1024, 0..1024, false), (476, 1024..1500, true)]);
    assert_eq!(whole_variable_chunks(2048), vec![(1024, 0..1024, false), (1024, 1024..2048, true)]);
    // The full 8192-token prompt keeps its own path.
    let mut scheduler = whole_span_scheduler(80);
    scheduler.submit(0, vec![5; FULL_PREFILL_PROMPT], 3).unwrap();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(plan.ranks[0].tokens.len(), FULL_PREFILL_PROMPT);
}

#[test]
fn whole_spans_share_an_owners_rows_at_their_real_widths() {
    // Three prompts on one owner: each takes its real rows, the last what the budget leaves.
    let mut scheduler = whole_span_scheduler(81);
    for len in [77, 300, 1500] {
        scheduler.submit(0, (0..len as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    }
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let spans: Vec<_> = plan.ranks[0].sequences.iter()
        .map(|span| (span.tokens.len(), span.positions.clone(), span.sample)).collect();
    assert_eq!(spans, vec![(77, 0..77, true), (300, 0..300, true), (647, 0..647, false)]);
    assert_eq!(plan.ranks[0].tokens.len(), 1024);
    // The padded settings leave rows of the same budget to padding.
    let mut padded = ProScheduler::new_full_prefill_8192(82, 8).unwrap();
    padded.enable_variable_full_prefill().unwrap();
    padded.enable_variable_tail_padding_with_diag(None).unwrap();
    padded.enable_variable_prefill_rows(1024).unwrap();
    padded.enable_variable_span_buckets_with_diag(None).unwrap();
    for len in [77, 300, 1500] {
        padded.submit(0, (0..len as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    }
    let plan = padded.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let real: usize = plan.ranks[0].sequences.iter().map(|span| span.positions.len()).sum();
    assert!(real < 77 + 300 + 647, "padded real rows {real}");
}

/// Varlen 2048: the release variable settings' tail padding (harmless under whole spans),
/// 2048 variable rows and whole spans (no 256 / 512 buckets, no unpadded tails).
fn big_whole_span_scheduler(epoch: u64) -> ProScheduler {
    let mut scheduler = ProScheduler::new_full_prefill_8192(epoch, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
    scheduler.enable_variable_whole_spans().unwrap();
    scheduler
}

/// One prompt's chunks (rows, positions, samples) under 2048-row whole spans.
fn big_whole_variable_chunks(prompt: usize) -> Vec<(usize, std::ops::Range<usize>, bool)> {
    let mut scheduler = big_whole_span_scheduler(88);
    scheduler.submit(0, (0..prompt as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    let mut chunks = Vec::new();
    loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            return chunks;
        }
        let span = &plan.ranks[0].sequences[0];
        assert_eq!(span.tokens.len(), span.positions.len(), "a 2048-row whole span is padded");
        chunks.push((span.tokens.len(), span.positions.clone(), span.sample));
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
}

#[test]
fn big_variable_rows_take_2048_rows_a_step_for_a_long_prompt() {
    // An 8191-token prompt prefills in four steps instead of eight (1024 rows: 8 steps).
    assert_eq!(big_whole_variable_chunks(8191), vec![
        (2048, 0..2048, false), (2048, 2048..4096, false), (2048, 4096..6144, false), (2047, 6144..8191, true),
    ]);
    assert_eq!(whole_variable_chunks(8191).len(), 8);
    // Tails and short prompts take their real rows in one chunk; 2048 exactly in one step.
    assert_eq!(big_whole_variable_chunks(77), vec![(77, 0..77, true)]);
    assert_eq!(big_whole_variable_chunks(1500), vec![(1500, 0..1500, true)]);
    assert_eq!(big_whole_variable_chunks(2048), vec![(2048, 0..2048, true)]);
    assert_eq!(big_whole_variable_chunks(2049), vec![(2048, 0..2048, false), (1, 2048..2049, true)]);
    assert_eq!(big_whole_variable_chunks(5000), vec![(2048, 0..2048, false), (2048, 2048..4096, false), (904, 4096..5000, true)]);
}

#[test]
fn big_variable_rows_share_an_owners_2048_rows_and_keep_the_official_prompt() {
    // Four prompts on one owner: each takes its real rows, the last what the 2048 rows leave.
    let mut scheduler = big_whole_span_scheduler(89);
    for len in [77, 300, 1500, 3000] {
        scheduler.submit(0, (0..len as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    }
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let spans: Vec<_> = plan.ranks[0].sequences.iter()
        .map(|span| (span.tokens.len(), span.positions.clone(), span.sample)).collect();
    assert_eq!(spans, vec![(77, 0..77, true), (300, 0..300, true), (1500, 0..1500, true), (171, 0..171, false)]);
    assert_eq!(plan.ranks[0].tokens.len(), BIG_VARLEN_PREFILL_ROWS);
    // The full 8192-token prompt keeps its own M8192 step.
    let mut official = big_whole_span_scheduler(90);
    official.submit(0, vec![5; FULL_PREFILL_PROMPT], 3).unwrap();
    let plan = official.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(plan.ranks[0].tokens.len(), FULL_PREFILL_PROMPT);
    assert_eq!(plan.ranks[0].sequences.len(), 1);
    assert_eq!(plan.ranks[0].sequences[0].positions, 0..FULL_PREFILL_PROMPT);
}

#[test]
fn big_variable_rows_refuse_requests_without_whole_spans() {
    // 2048 rows alone: the planner takes no request until whole spans are on.
    let mut scheduler = ProScheduler::new_full_prefill_8192(91, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
    assert_eq!(scheduler.submit(0, vec![7; 300], 3), Err(ScheduleError::InvalidConfig));
    scheduler.enable_variable_whole_spans().unwrap();
    scheduler.submit(0, vec![7; 300], 3).unwrap();
    // Neither the span buckets nor the unpadded tails go with 2048 rows, in either order.
    let mut buckets = ProScheduler::new_full_prefill_8192(92, 8).unwrap();
    buckets.enable_variable_full_prefill().unwrap();
    buckets.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
    assert_eq!(buckets.enable_variable_span_buckets_with_diag(None), Err(ScheduleError::InvalidConfig));
    buckets.enable_variable_prefill_rows(1024).unwrap();
    buckets.enable_variable_span_buckets_with_diag(None).unwrap();
    assert_eq!(buckets.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS), Err(ScheduleError::InvalidConfig));
    let mut tails = ProScheduler::new_full_prefill_8192(93, 8).unwrap();
    tails.enable_variable_full_prefill().unwrap();
    tails.enable_variable_tail_padding_with_diag(None).unwrap();
    tails.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS).unwrap();
    assert_eq!(tails.enable_variable_unpadded_tails(), Err(ScheduleError::InvalidConfig));
    tails.enable_variable_prefill_rows(1024).unwrap();
    tails.enable_variable_unpadded_tails().unwrap();
    assert_eq!(tails.enable_variable_prefill_rows(BIG_VARLEN_PREFILL_ROWS), Err(ScheduleError::InvalidConfig));
    // Nor other row counts.
    let mut odd = ProScheduler::new_full_prefill_8192(94, 8).unwrap();
    odd.enable_variable_full_prefill().unwrap();
    for rows in [256, 512, 1536, 4096] {
        assert_eq!(odd.enable_variable_prefill_rows(rows), Err(ScheduleError::InvalidConfig), "{rows}");
    }
}

#[test]
fn whole_spans_need_the_1024_variable_rows() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(83, 4).unwrap();
    assert_eq!(scheduler.enable_variable_whole_spans(), Err(ScheduleError::InvalidConfig));
    scheduler.enable_variable_full_prefill().unwrap();
    assert_eq!(scheduler.enable_variable_whole_spans(), Err(ScheduleError::InvalidConfig));
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_whole_spans().unwrap();
}

/// One prompt's prefill chunks from `cached` on (positions, padding rows), under the
/// release variable settings (tail padding, 1024 rows, span buckets) plus `extra`.
fn variable_chunks_from(prompt: usize, cached: usize, extra: fn(&mut ProScheduler))
    -> Vec<(std::ops::Range<usize>, usize)>
{
    let mut scheduler = ProScheduler::new_full_prefill_8192(84, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_span_buckets_with_diag(None).unwrap();
    extra(&mut scheduler);
    let id = scheduler.submit(0, (0..prompt as i32).map(|t| 100 + t % 50).collect(), 3).unwrap();
    if cached > 0 {
        assert!(scheduler.set_cached_prefix(0, id, cached).unwrap());
    }
    let mut chunks = Vec::new();
    loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            return chunks;
        }
        let span = &plan.ranks[0].sequences[0];
        chunks.push((span.positions.clone(), span.tokens.len() - span.positions.len()));
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
}

fn padded_tails(_: &mut ProScheduler) {}

fn unpadded_tails(scheduler: &mut ProScheduler) {
    scheduler.enable_variable_unpadded_tails().unwrap();
}

fn whole_spans(scheduler: &mut ProScheduler) {
    scheduler.enable_variable_whole_spans().unwrap();
}

#[test]
fn unpadded_tails_cut_where_the_padded_tails_cut() {
    // Every tail length (1..=1100 rows) and longer prompts, from 0 and from every page hit:
    // the same cut positions as with the padding, and no padding rows.
    let mut padded_chunks = 0;
    for prompt in (1..=1100).chain((1101..=4200).step_by(37)) {
        for cached in (0..prompt).step_by(256) {
            let padded = variable_chunks_from(prompt, cached, padded_tails);
            let unpadded = variable_chunks_from(prompt, cached, unpadded_tails);
            let cuts = |chunks: &[(std::ops::Range<usize>, usize)]| chunks.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>();
            assert_eq!(cuts(&unpadded), cuts(&padded), "prompt {prompt} from {cached}");
            assert!(unpadded.iter().all(|&(_, pad)| pad == 0), "prompt {prompt} from {cached}: {unpadded:?}");
            padded_chunks += padded.iter().filter(|&&(_, pad)| pad > 0).count();
        }
    }
    assert!(padded_chunks > 1000, "the padded settings padded {padded_chunks} chunks");
    // Whole spans cut elsewhere: a 575-row prompt in one chunk, not 512 + 63.
    assert_eq!(variable_chunks_from(575, 0, padded_tails), vec![(0..512, 0), (512..575, 1)]);
    assert_eq!(variable_chunks_from(575, 0, unpadded_tails), vec![(0..512, 0), (512..575, 0)]);
    assert_eq!(variable_chunks_from(575, 0, whole_spans), vec![(0..575, 0)]);
}

#[test]
fn unpadded_tails_keep_a_page_hit_on_the_cold_prompts_cuts() {
    // The prefix-cache checks' hits that the padded tails computed exactly as the cold
    // prompt (H1's second turn, L + 64 tokens, hitting 512 at L = 513 and 640 and 2048 at
    // L = 2049; testkit cache_equiv's corpus prompts hitting 1536): the cold prompt is cut
    // at the hit, and from there both run the same chunks, so the hit's rows see the same
    // launches (with the read-back exact, the same logits). Whole spans keep only 2048.
    for (prompt, hit) in [(577, 512), (704, 512), (1542, 1536), (1647, 1536), (1761, 1536), (2113, 2048)] {
        for (name, extra) in [("unpadded", unpadded_tails as fn(&mut ProScheduler)), ("padded", padded_tails)] {
            let cold = variable_chunks_from(prompt, 0, extra);
            let warm = variable_chunks_from(prompt, hit, extra);
            let cut = |chunks: &[(std::ops::Range<usize>, usize)]| chunks.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>();
            assert!(cold.iter().any(|(p, _)| p.start == hit), "{name} {prompt}: cold {cold:?} not cut at {hit}");
            let from_hit: Vec<_> = cold.iter().filter(|(p, _)| p.start >= hit).cloned().collect();
            assert_eq!(cut(&from_hit), cut(&warm), "{name} {prompt} from {hit}");
            assert_eq!(from_hit, warm, "{name} {prompt} from {hit}: the same padding too");
        }
        let whole = variable_chunks_from(prompt, 0, whole_spans);
        assert_eq!(whole.iter().any(|(p, _)| p.start == hit), hit == 2048, "whole {prompt}: {whole:?}");
    }
    // H1's 511 / 512 (hit 256, 319 / 320 rows): the cold prompt is cut at 512, not 256,
    // with the padding as without it, so those hits round differently either way.
    for prompt in [575, 576] {
        assert!(!variable_chunks_from(prompt, 0, unpadded_tails).iter().any(|(p, _)| p.start == 256));
    }
}

#[test]
fn unpadded_tails_need_the_tail_padding_the_1024_rows_and_not_whole_spans() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(85, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    assert_eq!(scheduler.enable_variable_unpadded_tails(), Err(ScheduleError::InvalidConfig), "no tail padding");
    let mut rows = ProScheduler::new_full_prefill_8192(86, 4).unwrap();
    rows.enable_variable_full_prefill().unwrap();
    rows.enable_variable_tail_padding_with_diag(None).unwrap();
    assert_eq!(rows.enable_variable_unpadded_tails(), Err(ScheduleError::InvalidConfig), "128 rows");
    rows.enable_variable_prefill_rows(1024).unwrap();
    rows.enable_variable_unpadded_tails().unwrap();
    assert_eq!(rows.enable_variable_whole_spans(), Err(ScheduleError::InvalidConfig), "both");
    let mut whole = whole_span_scheduler(87);
    assert_eq!(whole.enable_variable_unpadded_tails(), Err(ScheduleError::InvalidConfig), "both");
}

#[test]
fn span_buckets_need_1024_variable_rows_and_follow_their_toggle() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(77, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    assert!(scheduler.enable_variable_span_buckets_with_diag(None).is_err());
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_span_buckets_with_diag(None).unwrap();
    // Without SPAN_BUCKETS_DIAG_ENV the plain switch keeps no toggle.
    if std::env::var_os(SPAN_BUCKETS_DIAG_ENV).is_none() {
        let mut plain = ProScheduler::new_full_prefill_8192(78, 4).unwrap();
        plain.enable_variable_full_prefill().unwrap();
        plain.enable_variable_prefill_rows(1024).unwrap();
        plain.enable_variable_span_buckets().unwrap();
        assert!(plain.span_buckets_diag.is_none());
    }
    let dir = std::env::temp_dir().join(format!("ig-span-buckets-diag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toggle = dir.join("toggle");
    // "off": planned exactly as without the buckets (a lone 214-token tail pads to 1024).
    std::fs::write(&toggle, "off\n").unwrap();
    let off = bucketed_variable_chunks(214, Some(toggle.clone()));
    assert_eq!(off, wide_variable_chunks(214));
    assert_eq!(off, vec![(1024, 0..214, true)]);
    std::fs::remove_file(&toggle).unwrap();
    assert_eq!(bucketed_variable_chunks(214, Some(toggle.clone())), vec![(256, 0..214, true)]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// H7: the serving shape (M8192 scheduler with 1024-row variable prefill) with late binding.
fn late_binding_scheduler(on: bool) -> ProScheduler {
    let mut scheduler = ProScheduler::new_full_prefill_8192(77, 64).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    if on {
        scheduler.enable_late_binding();
    }
    scheduler
}

fn waiting_ids(scheduler: &ProScheduler, owner: usize) -> Vec<RequestId> {
    scheduler.ranks[owner].waiting.iter().map(|request| request.id).collect()
}

#[test]
fn late_binding_spreads_an_admissions_long_prompts_over_the_admitting_owners() {
    for on in [false, true] {
        let mut scheduler = late_binding_scheduler(on);
        // Every long prompt arrived at owner 0, one short prompt at each of owners 1-3.
        let long: Vec<_> = (0..4).map(|i| scheduler.submit(0, vec![100 + i; 3000], 4).unwrap()).collect();
        let short: Vec<_> = (1..4).map(|owner| scheduler.submit(owner, vec![7; 40], 4).unwrap()).collect();
        let allow = [true, true, true, true, false, false, false, false];
        let plan = scheduler.prepare_rank_local_step(allow).unwrap().unwrap();
        // Every admitted request sits in a slot of its owner; the step prefills on each.
        let on_owner = |owner: usize| scheduler.ranks[owner].slots.iter()
            .filter_map(|slot| slot.request.as_ref().map(|request| request.id)).collect::<Vec<_>>();
        for owner in 0..4 {
            assert_eq!(plan.rank_modes[owner], Some(Phase::Prefill), "owner {owner}");
            assert!(plan.ranks[owner].sequences.iter().all(|span| on_owner(owner).contains(&span.request)));
        }
        if on {
            // Longest first to the owner with the fewest rows (its own on a tie): one long
            // prompt per admitting owner; each short one stays where it arrived.
            assert_eq!(on_owner(0), [long[0]]);
            for owner in 1..4 {
                assert_eq!(on_owner(owner), [long[owner], short[owner - 1]], "owner {owner}");
            }
            assert_eq!(scheduler.late_bound(), 3);
        } else {
            assert_eq!(on_owner(0), long);
            for owner in 1..4 {
                assert_eq!(on_owner(owner), [short[owner - 1]]);
            }
            assert_eq!(scheduler.late_bound(), 0);
        }
        assert!((4..DP_OWNERS).all(|owner| on_owner(owner).is_empty()));
    }
}

#[test]
fn late_binding_admits_the_global_fifo_head_and_leaves_whole_prompts_in_place() {
    let mut scheduler = late_binding_scheduler(true);
    // Owner 0 keeps one vacant slot.
    for i in 0..31 {
        scheduler.submit(0, vec![9; 16 + i], 4).unwrap();
    }
    scheduler.admit([31, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    let older = scheduler.submit(3, vec![5; 600], 4).unwrap();
    let newer = scheduler.submit(0, vec![6; 20], 4).unwrap();
    scheduler.rebind([true, false, false, false, false, false, false, false]);
    // The one vacant slot takes the oldest waiting request over every owner.
    assert_eq!(waiting_ids(&scheduler, 0), [older, newer]);
    assert!(waiting_ids(&scheduler, 3).is_empty());
    assert_eq!(scheduler.late_bound(), 1);

    // A whole 8192-token prompt never moves, and an owner it fronts takes no other request.
    let mut scheduler = late_binding_scheduler(true);
    let whole = scheduler.submit(0, vec![3; 8192], 4).unwrap();
    let behind = scheduler.submit(0, vec![4; 50], 4).unwrap();
    let other = scheduler.submit(2, vec![8; 70], 4).unwrap();
    scheduler.rebind([true, true, false, false, false, false, false, false]);
    assert_eq!(waiting_ids(&scheduler, 0), [whole]);
    assert_eq!(waiting_ids(&scheduler, 1), [behind, other]);
    assert!(waiting_ids(&scheduler, 2).is_empty());
    // Off, nothing moves.
    let mut scheduler = late_binding_scheduler(false);
    let a = scheduler.submit(5, vec![1; 900], 4).unwrap();
    scheduler.rebind([true; DP_OWNERS]);
    assert_eq!(waiting_ids(&scheduler, 5), [a]);
}

/// Deferred continued chunks: the release planner's shape (2048-row whole spans, no mixed
/// steps, MTP), continued chunks deferred at `cap` (`None`: off).
fn deferring_scheduler(cap: Option<usize>) -> ProScheduler {
    let mut scheduler = big_whole_span_scheduler(93);
    scheduler.enable_no_mixed_steps().unwrap();
    scheduler.enable_mtp().unwrap();
    if let Some(cap) = cap {
        scheduler.enable_defer_continued_chunks(cap).unwrap();
    }
    scheduler
}

/// Every draft rejected: one bonus token and a new draft per sampled span.
fn mtp_completions(plan: &RankLocalStepPlan) -> [RankCompletion; DP_OWNERS] {
    std::array::from_fn(|owner| RankCompletion {
        step: plan.id,
        owner,
        sequences: plan.ranks[owner].sequences.iter().map(|span| SequenceCompletion {
            logprobs: Vec::new(), accepted: Vec::new(),
            request: span.request, slot: span.slot, positions: span.positions.clone(),
            sampled_token: span.sample.then_some(300 + owner as i32),
            draft: span.sample.then_some(400 + owner as i32),
        }).collect(),
    })
}

/// One pass admitting on every owner (`admit`) or none: planned, dispatched and completed.
fn defer_pass(scheduler: &mut ProScheduler, admit: bool) -> Arc<RankLocalStepPlan> {
    let plan = scheduler.prepare_rank_local_step([admit; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(plan.id).unwrap();
    scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap();
    plan
}

/// A request decoding on owner 0 and a 5000-token prompt on owner 1 whose first 2048-row chunk
/// is done (the long prompt's id).
fn decode_and_one_started_prompt(scheduler: &mut ProScheduler) -> RequestId {
    scheduler.submit(0, vec![120; 10], 500).unwrap();
    assert_eq!(defer_pass(scheduler, true).mode, RankLocalMode::Prefill);
    let long = scheduler.submit(1, (0..5000).map(|t| 100 + t % 50).collect(), 8).unwrap();
    // The new prompt waits one decode step (the steps alternate), then its first chunk.
    assert_eq!(defer_pass(scheduler, true).mode, RankLocalMode::Decode);
    let first = defer_pass(scheduler, true);
    assert_eq!((first.mode, first.ranks[1].sequences[0].positions.clone()), (RankLocalMode::Prefill, 0..2048));
    long
}

/// Without a new prompt a continued chunk waits `cap` decode steps instead of one; then it prefills.
#[test]
fn continued_chunks_wait_for_the_cap_without_a_new_prompt() {
    for (cap, decodes) in [(None, 1), (Some(15), 15), (Some(3), 3)] {
        let mut scheduler = deferring_scheduler(cap);
        let long = decode_and_one_started_prompt(&mut scheduler);
        let mut between = 0;
        let next = loop {
            let plan = defer_pass(&mut scheduler, true);
            if plan.mode == RankLocalMode::Prefill {
                break plan;
            }
            assert_eq!((plan.mode, plan.ranks[0].sequences.len(), plan.rank_modes[1]), (RankLocalMode::Decode, 1, None));
            between += 1;
        };
        assert_eq!(between, decodes, "{cap:?}");
        assert_eq!((next.ranks[1].sequences[0].request, next.ranks[1].sequences[0].positions.clone()), (long, 2048..4096));
        assert_eq!(next.rank_modes[0], None, "the prefill step idles the decoding owner");
    }
}

/// A new prompt (here one starting at a cached prefix) makes the next prefill step a wave that
/// takes the waiting continued chunk along.
#[test]
fn a_new_prompt_takes_the_continued_chunks_along() {
    let mut scheduler = deferring_scheduler(Some(15));
    let long = decode_and_one_started_prompt(&mut scheduler);
    for _ in 0..3 {
        assert_eq!(defer_pass(&mut scheduler, false).mode, RankLocalMode::Decode);
    }
    let new = scheduler.submit(2, (0..900).map(|t| 100 + t % 40).collect(), 8).unwrap();
    assert!(scheduler.set_cached_prefix(2, new, 512).unwrap());
    let wave = defer_pass(&mut scheduler, true);
    assert_eq!(wave.mode, RankLocalMode::Prefill);
    assert_eq!((wave.ranks[1].sequences[0].request, wave.ranks[1].sequences[0].positions.clone()), (long, 2048..4096));
    assert_eq!((wave.ranks[2].sequences[0].request, wave.ranks[2].sequences[0].positions.clone()), (new, 512..900));
    // The steps alternate again after the wave: the long prompt's last chunk waits once more.
    assert_eq!(defer_pass(&mut scheduler, false).mode, RankLocalMode::Decode);
    assert_eq!(defer_pass(&mut scheduler, false).mode, RankLocalMode::Decode);
}

/// A resident continued chunk ends the verify continuation without deferral; with it the
/// continuation runs past the chunk while the next pass still defers it (fewer than `cap` decode
/// passes so far), and the planner's next step is the continuation the workers build.
#[test]
fn the_verify_continuation_runs_past_deferred_chunks_until_the_cap() {
    let mut off = deferring_scheduler(None);
    decode_and_one_started_prompt(&mut off);
    let plan = off.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    off.mark_dispatched(plan.id).unwrap();
    assert_eq!(plan.mode, RankLocalMode::Decode);
    assert!(!off.verify_continuation(plan.id).unwrap());
    assert_eq!(off.continuation_blockers(plan.id).unwrap(), ["resident_prefilling"]);

    let mut scheduler = deferring_scheduler(Some(4));
    let long = decode_and_one_started_prompt(&mut scheduler);
    let mut producer = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let mut grants = Vec::new();
    loop {
        scheduler.mark_dispatched(producer.id).unwrap();
        let granted = scheduler.verify_continuation(producer.id).unwrap();
        let blockers = scheduler.continuation_blockers(producer.id).unwrap();
        assert_eq!(blockers.is_empty(), granted, "{blockers:?}");
        grants.push(granted);
        scheduler.complete_step(producer.id, &mtp_completions(&producer)).unwrap();
        // A continuation pass admits nothing (the serving planner offers no prefill resources).
        let next = scheduler.prepare_rank_local_step([!granted; DP_OWNERS]).unwrap().unwrap();
        if granted {
            let (was, now) = (&producer.ranks[0].sequences[0], &next.ranks[0].sequences[0]);
            assert_eq!(next.mode, RankLocalMode::Decode);
            assert_eq!((now.request, now.positions.start, now.tokens.len()), (was.request, was.positions.start + 1, 2));
            assert_eq!(next.global_token_offsets, producer.global_token_offsets);
        } else {
            assert_eq!(blockers, ["resident_prefilling"]);
        }
        if next.mode == RankLocalMode::Prefill {
            assert_eq!((next.ranks[1].sequences[0].request, next.ranks[1].sequences[0].positions.clone()), (long, 2048..4096));
            break;
        }
        producer = next;
    }
    assert_eq!(grants, [true, true, true, false]);

    // A resident prompt that has not started (admitted, its first chunk to come) ends it too.
    let mut scheduler = deferring_scheduler(Some(15));
    decode_and_one_started_prompt(&mut scheduler);
    scheduler.submit(3, vec![130; 700], 8).unwrap();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    scheduler.mark_dispatched(plan.id).unwrap();
    assert_eq!(plan.mode, RankLocalMode::Decode, "the steps alternate after the first chunk");
    assert!(!scheduler.verify_continuation(plan.id).unwrap());
}

/// Without continued chunks (prompts of one chunk, whole 8192-token waves) deferral changes no plan.
#[test]
fn single_chunk_prompts_and_full_waves_plan_as_without_deferral() {
    let digest = |cap: Option<usize>| {
        let mut scheduler = deferring_scheduler(cap);
        let lengths = [8192, 1, 7, 300, 2048, 1500, 8192, 64, 900, 2000, 17, 8192, 129, 1024, 1025, 40];
        let mut bytes = Vec::new();
        for (index, &length) in lengths.iter().enumerate() {
            let prompt: Vec<i32> = (0..length).map(|t| 100 + (t * 7 + index as i32) % 5000).collect();
            scheduler.submit(index % DP_OWNERS, prompt, 3 + index % 5).unwrap();
            // Arrivals between steps, so prefill and decode work meet.
            for _ in 0..index % 3 {
                if let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() {
                    bytes.extend(serde_json::to_vec(&*plan).unwrap());
                    scheduler.mark_dispatched(plan.id).unwrap();
                    scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap();
                }
            }
        }
        while let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() {
            bytes.extend(serde_json::to_vec(&*plan).unwrap());
            scheduler.mark_dispatched(plan.id).unwrap();
            scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap();
        }
        ring::digest::digest(&ring::digest::SHA256, &bytes).as_ref().to_vec()
    };
    assert_eq!(digest(Some(15)), digest(None));
}

#[test]
fn deferral_needs_no_mixed_steps_a_cap_and_no_request() {
    let mut scheduler = big_whole_span_scheduler(94);
    assert!(scheduler.enable_defer_continued_chunks(15).is_err(), "no_mixed_steps first");
    scheduler.enable_no_mixed_steps().unwrap();
    assert!(scheduler.enable_defer_continued_chunks(0).is_err());
    scheduler.submit(0, vec![5; 10], 2).unwrap();
    assert!(scheduler.enable_defer_continued_chunks(15).is_err(), "before any request");
}

// Long geometry: requests past the short context and the owners' long regions.

fn short_config() -> Config {
    Config {
        slots_per_owner: crate::pro_geometry::SHORT_SLOTS,
        max_waiting_per_owner: 8,
        max_context: crate::pro_geometry::SHORT_MAX_CONTEXT,
        prefill_tokens_per_owner: 8192,
    }
}

fn long_planner(pages: usize) -> ProScheduler {
    let mut scheduler = ProScheduler::new(short_config(), 71).unwrap();
    scheduler.enable_long_requests(pages).unwrap();
    scheduler
}

#[test]
fn long_requests_need_the_short_geometry_and_a_region_they_can_run_alone_in() {
    assert_eq!(planner(2, 3).enable_long_requests(100), Err(ScheduleError::InvalidConfig));
    let mut plain = ProScheduler::new(short_config(), 71).unwrap();
    assert_eq!(plain.submit(0, vec![1; 10], 20_000), Err(ScheduleError::InvalidRequest));
    assert!(plain.submit(0, vec![1; 10], 9462).is_ok(), "the short context as before");
    let mut scheduler = long_planner(100);
    // 10 + 20,000 + the verify rows reach book page 79: 42 past the short region's 37.
    assert_eq!(crate::pro_geometry::long_pages_at(10 + 20_000 + MTP_VERIFY_LANES), 42);
    assert!(scheduler.submit(0, vec![1; 10], 20_000).is_ok());
    // 10 + 40,000 would need 120 long pages to finish: more than the region could ever give.
    assert_eq!(scheduler.submit(0, vec![1; 10], 40_000), Err(ScheduleError::InvalidRequest));
    assert_eq!(scheduler.submit(0, vec![1; 10], crate::pro_geometry::LONG_MAX_CONTEXT), Err(ScheduleError::InvalidRequest));
}

#[test]
fn a_long_prompt_waits_while_its_owners_long_region_is_held() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    // 42 pages for the prompt and 6 for the next 1,400 output positions each.
    let a = scheduler.submit(0, vec![1; 20_000], 2000).unwrap();
    let b = scheduler.submit(0, vec![2; 20_000], 2000).unwrap();
    scheduler.submit(0, vec![3; 30_000], 16).unwrap(); // 81
    scheduler.submit(0, vec![4; 10], 16).unwrap(); // short, behind it
    scheduler.submit(1, vec![5; 30_000], 16).unwrap(); // owner 1 has its own region
    assert_eq!(scheduler.long_used_pages()[..2], [0, 0], "nothing admitted yet");
    // `b` is admitted once `a`'s 128-row chunks have prefilled its prompt.
    run_until(&mut scheduler, 400, |scheduler| scheduler.resident_counts()[0] == 2);
    assert_eq!(scheduler.resident_counts()[..2], [2, 1]);
    assert!((84..=98).contains(&scheduler.long_used_pages()[0]), "{:?}", scheduler.long_used_pages());
    assert_eq!(scheduler.waiting_counts()[0], 2, "the 81-page request waits at the front, the short one behind it");
    assert!(matches!(scheduler.cancel(a), Ok(Cancellation::Retired(_))));
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!(scheduler.waiting_counts()[0], 2, "48 + 81 still pass 100");
    assert!(matches!(scheduler.cancel(b), Ok(Cancellation::Retired(_))));
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!(scheduler.waiting_counts()[0], 1, "the long request is admitted");
    run_until(&mut scheduler, 400, |scheduler| scheduler.waiting_counts()[0] == 0);
}

#[test]
fn owner_loads_count_residents_prefills_and_long_pages() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    // 42 pages for each 20,000-row prompt and 6 for its output estimate; 81 for the 30,000-row one.
    scheduler.submit(0, vec![1; 20_000], 2000).unwrap();
    scheduler.submit(0, vec![2; 20_000], 2000).unwrap();
    scheduler.submit(0, vec![3; 30_000], 16).unwrap();
    assert_eq!(scheduler.owner_loads()[0], OwnerLoad(0, 0, 0, 48), "the queue's front, nothing admitted");
    assert_eq!(scheduler.owner_loads()[1], OwnerLoad::default());
    run_until(&mut scheduler, 400, |scheduler| scheduler.resident_counts()[0] == 2);
    let loads = scheduler.owner_loads()[0];
    // Admission weighs pages, not prefill progress: both residents still prefill.
    assert_eq!((loads.0, loads.1, loads.3), (2, 2, 81), "{loads:?}: the 81-page request waits at the front");
    assert!(loads.2 >= scheduler.long_used_pages()[0] && loads.2 <= 2 * 48, "{loads:?}");
}

/// Complete passes until `done` holds, at most `passes`.
fn run_until(scheduler: &mut ProScheduler, passes: usize, done: impl Fn(&ProScheduler) -> bool) {
    for _ in 0..passes {
        if done(scheduler) {
            return;
        }
        assert_eq!(no_mix_kinds(scheduler, 1).len(), 1, "a pass to plan");
    }
    assert!(done(scheduler), "not within {passes} passes");
}

#[test]
fn long_prefill_chunks_wait_the_interval_while_decode_work_waits() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    scheduler.enable_long_prefill_interval(3).unwrap();
    let decoding = scheduler.submit(0, vec![101; 8], 500).unwrap();
    no_mix_kinds(&mut scheduler, 2);
    // A prompt past the short context: a long request, 75 chunks of 128 rows.
    let long = scheduler.submit(1, vec![102; 9600], 16).unwrap();
    let plans = no_mix_kinds(&mut scheduler, 320);
    let prefill_at: Vec<usize> = plans.iter().enumerate()
        .filter(|(_, plan)| plan.mode == RankLocalMode::Prefill)
        .map(|(index, _)| index)
        .collect();
    // One decode pass went by before it arrived: two more, then a chunk after every three.
    assert_eq!(prefill_at.len(), 75);
    assert_eq!(prefill_at[0], 2);
    assert!(prefill_at.windows(2).all(|pair| pair[1] - pair[0] == 4), "{prefill_at:?}");
    for (index, plan) in plans.iter().enumerate() {
        match plan.mode {
            RankLocalMode::Prefill => assert_eq!(plan.ranks[1].sequences[0].request, long),
            _ if index < prefill_at[74] => assert_eq!(plan.ranks[0].sequences[0].request, decoding),
            _ => {}
        }
    }
}

#[test]
fn long_prefill_chunks_go_back_to_back_without_decode_work() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 4).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    scheduler.enable_long_prefill_interval(8).unwrap();
    scheduler.submit(1, vec![102; 9600], 16).unwrap();
    let kinds: Vec<_> = no_mix_kinds(&mut scheduler, 76).iter().map(|plan| plan.mode).collect();
    assert_eq!(kinds[..75], [RankLocalMode::Prefill; 75]);
    assert_eq!(kinds[75], RankLocalMode::Decode);
}

#[test]
fn the_long_prefill_interval_needs_no_mixed_steps() {
    let mut scheduler = ProScheduler::new(short_config(), 71).unwrap();
    assert_eq!(scheduler.enable_long_prefill_interval(4), Err(ScheduleError::InvalidConfig));
}

/// The release planner with long requests (`pages` per owner's long region), MTP and the long
/// prefill limit at `interval`.
fn long_interval_scheduler(pages: usize, interval: usize) -> ProScheduler {
    let mut scheduler = deferring_scheduler(None);
    scheduler.enable_long_requests(pages).unwrap();
    if interval > 0 {
        scheduler.enable_long_prefill_interval(interval).unwrap();
    }
    scheduler
}

/// While the long prefill limit holds a long request's chunks back, the decode passes in
/// between run as verify continuations; the pass whose chunk is due is planned, and that
/// chunk goes in.
#[test]
fn the_verify_continuation_runs_between_held_long_chunks() {
    let mut scheduler = long_interval_scheduler(100, 3);
    let decoding = scheduler.submit(0, vec![120; 10], 500).unwrap();
    assert_eq!(defer_pass(&mut scheduler, true).mode, RankLocalMode::Prefill);
    // A 9,600-token prompt: a long request, five 2048-row chunks.
    let long = scheduler.submit(1, (0..9600).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let mut producer = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let mut kinds = Vec::new();
    let mut chunks = Vec::new();
    for _ in 0..40 {
        scheduler.mark_dispatched(producer.id).unwrap();
        let granted = scheduler.verify_continuation(producer.id).unwrap();
        let blockers = scheduler.continuation_blockers(producer.id).unwrap();
        assert_eq!(blockers.is_empty(), granted, "{blockers:?}");
        kinds.push(match (producer.mode, granted) {
            (RankLocalMode::Prefill, _) => 'P',
            (_, true) => 'c',
            (_, false) => 'd',
        });
        scheduler.complete_step(producer.id, &mtp_completions(&producer)).unwrap();
        // A continuation pass admits nothing (the serving planner offers no prefill resources).
        let next = scheduler.prepare_rank_local_step([!granted; DP_OWNERS]).unwrap().unwrap();
        if granted {
            let (was, now) = (&producer.ranks[0].sequences[0], &next.ranks[0].sequences[0]);
            assert_eq!(next.mode, RankLocalMode::Decode);
            assert_eq!((now.request, now.positions.start, now.tokens.len()), (decoding, was.positions.start + 1, 2));
            assert_eq!(next.global_token_offsets, producer.global_token_offsets);
        }
        if next.mode == RankLocalMode::Prefill {
            assert!(!granted, "a continuation never runs into a long chunk");
            assert_eq!(next.ranks[1].sequences[0].request, long);
            chunks.push(next.ranks[1].sequences[0].positions.clone());
        }
        producer = next;
        if chunks.len() == 5 && producer.mode == RankLocalMode::Decode && producer.ranks[1].sequences.len() == 1 {
            break;
        }
    }
    assert_eq!(chunks, [0..2048, 2048..4096, 4096..6144, 6144..8192, 8192..9600]);
    let kinds: String = kinds.into_iter().collect();
    // Three decode passes per chunk: the first two continue, the third is refused (its
    // successor is the due chunk, planned).
    assert!(kinds.starts_with("ccdPccdPccdPccdPccdP"), "{kinds}");
    assert_eq!(kinds.matches('P').count(), 5, "{kinds}");
    for window in kinds.as_bytes().windows(2) {
        if window[1] == b'P' {
            assert_eq!(window[0], b'd', "the pass before a chunk is planned: {kinds}");
        }
    }
    assert!(!kinds.contains("ccc"), "at most interval - 1 continuations in a row: {kinds}");

    // Without the limit a resident long request in prefill ends the continuation as before.
    let mut off = long_interval_scheduler(100, 0);
    off.submit(0, vec![120; 10], 500).unwrap();
    assert_eq!(defer_pass(&mut off, true).mode, RankLocalMode::Prefill);
    off.submit(1, (0..5000).map(|t| 100 + t % 50).collect(), 20_000).unwrap();
    assert_eq!(defer_pass(&mut off, true).mode, RankLocalMode::Decode);
    let first = defer_pass(&mut off, true);
    assert_eq!((first.mode, first.ranks[1].sequences[0].positions.clone()), (RankLocalMode::Prefill, 0..2048));
    let plan = off.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    off.mark_dispatched(plan.id).unwrap();
    assert_eq!(plan.mode, RankLocalMode::Decode);
    assert!(!off.verify_continuation(plan.id).unwrap());
    assert_eq!(off.continuation_blockers(plan.id).unwrap(), ["resident_prefilling"]);
}

/// A long request decoding past the short context continues like a short one: its context
/// limit is the long one.
#[test]
fn a_long_request_decoding_past_the_short_context_continues() {
    let mut scheduler = long_interval_scheduler(100, 0);
    // 10,000 prompt tokens (five chunks), 64 out: past 9,472 from its first decode step.
    let long = scheduler.submit(0, (0..10_000).map(|t| 100 + t % 50).collect(), 64).unwrap();
    let mut prefills = 0;
    let plan = loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.mode == RankLocalMode::Decode && plan.ranks[0].sequences[0].tokens.len() == 2 {
            break plan;
        }
        prefills += usize::from(plan.mode == RankLocalMode::Prefill);
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap();
        assert!(prefills <= 6);
    };
    scheduler.mark_dispatched(plan.id).unwrap();
    let span = &plan.ranks[0].sequences[0];
    assert_eq!(span.request, long);
    assert!(span.positions.start + 4 > crate::pro_geometry::SHORT_MAX_CONTEXT);
    assert_eq!(scheduler.continuation_blockers(plan.id).unwrap(), Vec::<&str>::new());
    assert!(scheduler.verify_continuation(plan.id).unwrap());
    scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap();
    let next = scheduler.prepare_rank_local_step([false; DP_OWNERS]).unwrap().unwrap();
    assert_eq!(next.mode, RankLocalMode::Decode);
    let now = &next.ranks[0].sequences[0];
    assert_eq!((now.request, now.positions.start, now.tokens.len()), (long, span.positions.start + 1, 2));
}

/// Prefix cache: a request submitted for a later match waits out of admission, while the
/// others are admitted as before, until its match is in; a miss (0) clears it too.
#[test]
fn a_request_waiting_for_its_match_is_admitted_only_once_the_match_is_in() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    let pending = scheduler.submit(0, vec![1; 600], 16).unwrap();
    scheduler.defer_to_match(0, pending).unwrap();
    let plain = scheduler.submit(1, vec![2; 600], 16).unwrap();
    assert_eq!(scheduler.pending_admissions([true; DP_OWNERS]), vec![(0, pending)]);
    let mut owner_one = [false; DP_OWNERS];
    owner_one[1] = true;
    assert!(scheduler.pending_admissions(owner_one).is_empty(), "owner 0 admits nothing this pass");
    assert_eq!(scheduler.defer_to_match(1, pending), Err(ScheduleError::UnknownRequest));
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!(scheduler.resident_counts()[..2], [0, 1]);
    assert_eq!(scheduler.waiting_counts()[..2], [1, 0]);
    assert_eq!(scheduler.set_cached_prefix(0, pending, 0), Ok(false), "a miss");
    assert!(scheduler.pending_admissions([true; DP_OWNERS]).is_empty());
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!(scheduler.resident_counts()[0], 1);
    assert_eq!(scheduler.defer_to_match(1, plain), Err(ScheduleError::UnknownRequest), "admitted already");
}

/// Prefix cache with long requests: the match follows the admission's own selection, so a
/// long request waiting at the front for its owner's long region, and the requests behind it,
/// are not matched (which would end the graph episode for a pass that admits none of them).
#[test]
fn a_long_request_waiting_for_its_region_is_not_matched_and_neither_is_the_queue_behind_it() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    // 42 pages for the prompt and 6 for the next 1,400 output positions each.
    let a = scheduler.submit(0, vec![1; 20_000], 2000).unwrap();
    let b = scheduler.submit(0, vec![2; 20_000], 2000).unwrap();
    run_until(&mut scheduler, 400, |scheduler| scheduler.resident_counts()[0] == 2);
    let long = scheduler.submit(0, vec![3; 30_000], 16).unwrap(); // 81
    let short = scheduler.submit(0, vec![4; 10], 16).unwrap(); // short, behind it
    scheduler.defer_to_match(0, long).unwrap();
    scheduler.defer_to_match(0, short).unwrap();
    assert!(scheduler.pending_admissions([true; DP_OWNERS]).is_empty(), "48 + 48 + 81 pass 100");
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!(scheduler.waiting_counts()[0], 2);
    assert!(matches!(scheduler.cancel(a), Ok(Cancellation::Retired(_))));
    assert!(scheduler.pending_admissions([true; DP_OWNERS]).is_empty(), "48 + 81 still pass 100");
    assert!(matches!(scheduler.cancel(b), Ok(Cancellation::Retired(_))));
    // The long prompt takes this pass's prefill rows; the short one waits for the next turn.
    assert_eq!(scheduler.pending_admissions([true; DP_OWNERS]), vec![(0, long)]);
    // Not admitted before the match, whatever the region holds.
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!(scheduler.waiting_counts()[0], 2);
    scheduler.set_cached_prefix(0, long, 0).unwrap();
    no_mix_kinds(&mut scheduler, 1);
    assert_eq!((scheduler.resident_counts()[0], scheduler.waiting_counts()[0]), (1, 1));
}

/// Prefix cache, a planner-level simulation of a chat-like arrival stream (short prompts
/// arriving most passes, every one a miss) on the release planner (no mixed steps, MTP):
/// matching each request in the pass that admits it and prefills it stops only passes that
/// prefill, which end the graph episode anyway, so the episodes end about as often as with the
/// cache off. Matching on arrival ended one at every pass with an arrival, far more often.
/// Every request is served.
#[test]
fn matching_at_the_admitting_pass_ends_episodes_about_as_often_as_the_cache_off_planner() {
    use prefill_delayer::{PassOutcome, ProPrefillDelayer};
    let mut off = deferring_scheduler(None);
    let mut on = deferring_scheduler(None);
    let (mut off_policy, mut on_policy) = (ProPrefillDelayer::default(), ProPrefillDelayer::default());
    let mut seed: u64 = 0x5eed;
    let mut next = |bound: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % bound
    };
    let (mut off_prefills, mut on_prefills, mut arrival_passes, mut stops) = (0, 0, 0, 0);
    let mut step = |scheduler: &mut ProScheduler, plan: &Arc<RankLocalStepPlan>| {
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &mtp_completions(plan)).unwrap();
    };
    for pass in 0..2000 {
        let arrivals = if pass >= 400 || next(4) == 0 { 0 } else { 1 + next(3) as usize };
        if arrivals > 0 {
            arrival_passes += 1;
        }
        for _ in 0..arrivals {
            let owner = next(DP_OWNERS as u64) as usize;
            let len = 200 + next(2800) as usize;
            let prompt: Vec<i32> = (0..len).map(|t| 100 + (t % 50) as i32).collect();
            let max_output = 2 + next(60) as usize;
            // A full queue refuses either side alone (the deferred requests wait in it longer).
            let _ = off.submit(owner, prompt.clone(), max_output);
            if let Ok(id) = on.submit(owner, prompt, max_output) {
                on.defer_to_match(owner, id).unwrap();
            }
        }
        let (_, off_plan) = off_policy.prepare_step(&mut off, [true; DP_OWNERS]).unwrap();
        let (_, on_plan) = match on_policy.prepare_step_or_match(&mut on, [true; DP_OWNERS]).unwrap() {
            PassOutcome::Planned(decision, plan) => (decision, plan),
            PassOutcome::MatchFirst(pending) => {
                stops += 1;
                for (owner, request) in pending {
                    on.set_cached_prefix(owner, request, 0).unwrap();
                }
                let resumed = on_policy.resume_after_match(&mut on).unwrap();
                let mode = resumed.1.as_ref().map(|plan| plan.mode);
                assert!(matches!(mode, Some(RankLocalMode::Prefill | RankLocalMode::Mixed)),
                        "pass {pass}: a stop for matches only where the pass prefills ({mode:?})");
                resumed
            }
        };
        if let Some(plan) = &off_plan {
            off_prefills += usize::from(plan.mode != RankLocalMode::Decode);
            step(&mut off, plan);
        }
        if let Some(plan) = &on_plan {
            on_prefills += usize::from(plan.mode != RankLocalMode::Decode);
            step(&mut on, plan);
        }
        if pass >= 400 && off_plan.is_none() && on_plan.is_none() {
            break;
        }
    }
    eprintln!("arrival passes {arrival_passes}, prefill passes off {off_prefills} on {on_prefills}, stops {stops}");
    for scheduler in [&on, &off] {
        assert_eq!((scheduler.resident_counts(), scheduler.waiting_counts()), ([0; DP_OWNERS], [0; DP_OWNERS]),
                   "every request served");
    }
    assert!(stops > 0 && stops <= on_prefills, "stops {stops}, prefill passes {on_prefills}");
    assert!(on_prefills * 10 <= off_prefills * 11, "episode ends: on {on_prefills}, off {off_prefills}");
    assert!(arrival_passes > on_prefills, "arrival passes {arrival_passes} against prefill passes {on_prefills}");
}

/// Matching at the admitting pass needs late binding off: with it on, the admission could move
/// a matched request away from the owner that locked its prefix, so the deferral is refused.
#[test]
fn a_deferred_match_is_refused_with_late_binding_on() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_late_binding();
    let request = scheduler.submit(0, vec![1; 600], 16).unwrap();
    assert_eq!(scheduler.defer_to_match(0, request), Err(ScheduleError::InvalidConfig));
}

// Long prefill blocks: an owner step that prefills a long request past the short context takes
// up to 8192 rows.

/// The release variable settings (2048-row whole spans), a long region of `pages` per owner and
/// the long prefill blocks.
fn long_block_scheduler(pages: usize) -> ProScheduler {
    let mut scheduler = big_whole_span_scheduler(72);
    scheduler.enable_long_requests(pages).unwrap();
    scheduler.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS).unwrap();
    scheduler
}

/// Plan and complete passes until owner 0 decodes; each prefill pass's owner-0 spans as
/// (request, rows, positions).
fn owner0_chunks(scheduler: &mut ProScheduler, passes: usize) -> Vec<Vec<(RequestId, usize, std::ops::Range<usize>)>> {
    let mut out = Vec::new();
    for _ in 0..passes {
        let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { break };
        if plan.rank_modes[0] == Some(Phase::Prefill) {
            out.push(plan.ranks[0].sequences.iter().map(|span| (span.request, span.tokens.len(), span.positions.clone())).collect());
            for span in &plan.ranks[0].sequences {
                assert_eq!(span.tokens.len(), span.positions.len(), "a long-block step's span is padded");
            }
        }
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
        if plan.rank_modes[0] == Some(Phase::Decode) {
            break;
        }
    }
    out
}

#[test]
fn long_prefill_rows_need_2048_whole_spans_and_a_long_region() {
    // No long region, other variable rows, no whole spans, another row count: refused.
    assert_eq!(big_whole_span_scheduler(72).enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS), Err(ScheduleError::InvalidConfig));
    let mut wide = whole_span_scheduler(72);
    wide.enable_long_requests(100).unwrap();
    assert_eq!(wide.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS), Err(ScheduleError::InvalidConfig));
    let mut big = big_whole_span_scheduler(72);
    big.enable_long_requests(100).unwrap();
    assert_eq!(big.enable_long_prefill_rows(4096), Err(ScheduleError::InvalidConfig));
    assert_eq!(big.long_prefill_rows(), 0);
    big.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS).unwrap();
    assert_eq!(big.long_prefill_rows(), 8192);
    // Set before any request.
    let mut late = big_whole_span_scheduler(72);
    late.enable_long_requests(100).unwrap();
    late.submit(0, vec![1; 10], 3).unwrap();
    assert_eq!(late.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS), Err(ScheduleError::InvalidConfig));
}

#[test]
fn a_long_request_takes_8192_rows_once_its_chunks_cross_the_short_context() {
    // 30,000 tokens and 16 more: 2048 rows while a chunk would end within 9472, then the
    // first long block across it and 8192 rows a step, the tail at its real rows.
    let mut scheduler = long_block_scheduler(100);
    let long = scheduler.submit(0, (0..30_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let chunks = owner0_chunks(&mut scheduler, 20);
    let spans: Vec<_> = chunks.iter().map(|step| step.as_slice()).collect();
    assert_eq!(spans, [
        &[(long, 2048, 0..2048)][..], &[(long, 8192, 2048..10_240)][..], &[(long, 8192, 10_240..18_432)][..],
        &[(long, 8192, 18_432..26_624)][..], &[(long, 3376, 26_624..30_000)][..],
    ]);
    // Without the long blocks the same request takes fifteen 2048-row chunks.
    let mut plain = big_whole_span_scheduler(72);
    plain.enable_long_requests(100).unwrap();
    plain.submit(0, (0..30_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let plain_chunks = owner0_chunks(&mut plain, 40);
    assert_eq!(plain_chunks.len(), 15);
    assert!(plain_chunks.iter().all(|step| step[0].1 <= BIG_VARLEN_PREFILL_ROWS));
}

#[test]
fn a_long_request_within_the_short_prompt_keeps_2048_row_chunks() {
    // A long request whose prompt ends within the short context (its output reaches past it):
    // no chunk ends past 9472, so every step keeps 2048 rows, exactly as without the blocks.
    let digest = |blocks: bool| {
        let mut scheduler = big_whole_span_scheduler(72);
        scheduler.enable_long_requests(100).unwrap();
        if blocks {
            scheduler.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS).unwrap();
        }
        scheduler.submit(0, (0..9000).map(|t| 100 + t % 50).collect(), 20_000).unwrap();
        scheduler.submit(0, (0..3000).map(|t| 100 + t % 50).collect(), 4).unwrap();
        owner0_chunks(&mut scheduler, 30)
    };
    assert_eq!(digest(true), digest(false));
    assert!(digest(true).iter().all(|step| step.iter().map(|span| span.1).sum::<usize>() <= BIG_VARLEN_PREFILL_ROWS));
}

#[test]
fn short_prompts_beside_a_long_block_share_what_it_leaves_up_to_2048_rows() {
    let mut scheduler = long_block_scheduler(100);
    // The long request first (oldest), then three short prompts on the same owner.
    let long = scheduler.submit(0, (0..20_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let shorts: Vec<_> = [300, 1500, 3000].iter()
        .map(|&len| scheduler.submit(0, (0..len).map(|t| 100 + t % 50).collect(), 4).unwrap()).collect();
    let chunks = owner0_chunks(&mut scheduler, 30);
    // Pass 1: the long chunk ends within 9472 (0..2048): it shares the 2048 rows with nothing
    // left over for the short prompts. Pass 2: the 8192-row long block takes the whole step.
    assert_eq!(chunks[0], [(long, 2048, 0..2048)]);
    assert_eq!(chunks[1], [(long, 8192, 2048..10_240)]);
    assert_eq!(chunks[2], [(long, 8192, 10_240..18_432)]);
    // The 1568-row tail leaves 2048 rows (at most) for the short prompts, in arrival order.
    assert_eq!(chunks[3], [(long, 1568, 18_432..20_000), (shorts[0], 300, 0..300), (shorts[1], 1500, 0..1500),
                           (shorts[2], 248, 0..248)]);
    for step in &chunks {
        let long_rows: usize = step.iter().filter(|span| span.0 == long).map(|span| span.1).sum();
        let others: usize = step.iter().filter(|span| span.0 != long).map(|span| span.1).sum();
        assert!(others <= BIG_VARLEN_PREFILL_ROWS && long_rows + others <= LONG_VARLEN_PREFILL_ROWS);
        assert!(long_rows + others <= BIG_VARLEN_PREFILL_ROWS || step.iter().any(|span| span.0 == long && span.2.end > 9472));
    }
    // The short prompts' later chunks take 2048-row steps again.
    assert!(chunks[4..].iter().all(|step| step.iter().map(|span| span.1).sum::<usize>() <= BIG_VARLEN_PREFILL_ROWS));
}

#[test]
fn spans_keep_their_arrival_order_around_the_long_block() {
    // A short prompt older than the long request goes first and takes its rows of the 2048;
    // the long request's chunks keep 2048 rows while they would end within 9472 (1048..3096:
    // 1048 + 8192 ends at 9240), then the long block follows.
    let mut scheduler = long_block_scheduler(100);
    let short = scheduler.submit(0, (0..1000).map(|t| 100 + t % 50).collect(), 4).unwrap();
    let long = scheduler.submit(0, (0..12_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let chunks = owner0_chunks(&mut scheduler, 30);
    assert_eq!(chunks, [
        vec![(short, 1000, 0..1000), (long, 1048, 0..1048)], vec![(long, 2048, 1048..3096)],
        vec![(long, 8192, 3096..11_288)], vec![(long, 712, 11_288..12_000)],
    ]);
    // A short prompt arriving while the long request prefills waits for the block's tail, which
    // leaves it its 2048 rows; then it takes 2048-row steps.
    let mut scheduler = long_block_scheduler(100);
    let long = scheduler.submit(0, (0..12_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    owner0_chunks(&mut scheduler, 1);
    let short = scheduler.submit(0, (0..5000).map(|t| 100 + t % 50).collect(), 4).unwrap();
    let chunks = owner0_chunks(&mut scheduler, 30);
    assert_eq!(chunks[0], [(long, 8192, 2048..10_240)]);
    assert_eq!(chunks[1], [(long, 1760, 10_240..12_000), (short, 2048, 0..2048)]);
    assert_eq!(chunks[2], [(short, 2048, 2048..4096)]);
    assert_eq!(chunks[3], [(short, 904, 4096..5000)]);
}

#[test]
fn long_blocks_wait_the_long_block_wait_after_every_long_chunk() {
    // While decode work waits the long chunks wait LONG_BLOCK_WAIT (4) decode passes after any
    // long chunk, the 2048-row chunk and the 8192-row blocks alike, whatever the interval's count.
    let mut scheduler = big_whole_span_scheduler(72);
    scheduler.enable_no_mixed_steps().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    scheduler.enable_long_prefill_interval(3).unwrap();
    scheduler.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS).unwrap();
    let decoding = scheduler.submit(1, vec![101; 8], 500).unwrap();
    no_mix_kinds(&mut scheduler, 2);
    let long = scheduler.submit(0, (0..20_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let plans = no_mix_kinds(&mut scheduler, 60);
    let mut waits = Vec::new();
    let mut decodes = 0;
    for plan in &plans {
        match plan.mode {
            RankLocalMode::Prefill => {
                assert_eq!(plan.ranks[0].sequences[0].request, long);
                waits.push((decodes, plan.ranks[0].tokens.len()));
                decodes = 0;
            }
            _ => {
                assert_eq!(plan.ranks[1].sequences[0].request, decoding);
                decodes += 1;
            }
        }
    }
    // One decode pass went by before the request arrived: three more, then 4 after every chunk.
    assert_eq!(LONG_BLOCK_WAIT, 4);
    assert_eq!(waits, [(3, 2048), (4, 8192), (4, 8192), (4, 1568)]);
    // Without the long blocks: 3 after every 2048-row chunk, as before.
    let mut plain = big_whole_span_scheduler(72);
    plain.enable_no_mixed_steps().unwrap();
    plain.enable_long_requests(100).unwrap();
    plain.enable_long_prefill_interval(3).unwrap();
    plain.submit(1, vec![101; 8], 500).unwrap();
    no_mix_kinds(&mut plain, 2);
    plain.submit(0, (0..20_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
    let kinds: Vec<_> = no_mix_kinds(&mut plain, 40).iter().map(|plan| plan.mode).collect();
    let prefill_at: Vec<usize> = kinds.iter().enumerate().filter(|(_, mode)| **mode == RankLocalMode::Prefill)
        .map(|(index, _)| index).collect();
    assert_eq!(prefill_at, [2, 6, 10, 14, 18, 22, 26, 30, 34, 38], "{kinds:?}");
}

#[test]
fn a_set_long_block_wait_holds_each_long_chunk_that_many_decode_passes() {
    // With a set wait the next long chunk waits exactly that many decode passes after any long
    // chunk, whatever its rows; the wait needs the long blocks, at least one pass and no request.
    // The first chunk (2048 rows, ending inside the short context) waits for the decode passes
    // since the start; after it every chunk waits the set count.
    for (passes, first, expected) in [(1, 0, [(1, 8192), (1, 8192), (1, 1568)]), (4, 3, [(4, 8192), (4, 8192), (4, 1568)])] {
        let mut scheduler = big_whole_span_scheduler(72);
        scheduler.enable_no_mixed_steps().unwrap();
        scheduler.enable_long_requests(100).unwrap();
        scheduler.enable_long_prefill_interval(3).unwrap();
        assert_eq!(scheduler.enable_long_block_wait(passes), Err(ScheduleError::InvalidConfig));
        scheduler.enable_long_prefill_rows(LONG_VARLEN_PREFILL_ROWS).unwrap();
        assert_eq!(scheduler.enable_long_block_wait(0), Err(ScheduleError::InvalidConfig));
        scheduler.enable_long_block_wait(passes).unwrap();
        let decoding = scheduler.submit(1, vec![101; 8], 500).unwrap();
        assert_eq!(scheduler.enable_long_block_wait(passes), Err(ScheduleError::InvalidConfig));
        no_mix_kinds(&mut scheduler, 2);
        let long = scheduler.submit(0, (0..20_000).map(|t| 100 + t % 50).collect(), 16).unwrap();
        let mut waits = Vec::new();
        let mut decodes = 0;
        for plan in &no_mix_kinds(&mut scheduler, 40) {
            match plan.mode {
                RankLocalMode::Prefill => {
                    assert_eq!(plan.ranks[0].sequences[0].request, long);
                    waits.push((decodes, plan.ranks[0].tokens.len()));
                    decodes = 0;
                }
                _ => {
                    assert_eq!(plan.ranks[1].sequences[0].request, decoding);
                    decodes += 1;
                }
            }
        }
        assert_eq!(waits[0], (first, 2048), "wait {passes}");
        assert_eq!(waits[1..], expected, "wait {passes}");
    }
}

/// A request within the short context needs no long page however long its limit: short prompts
/// asking for 32,768 tokens fill an owner's slots as short requests do (a reservation of their
/// limit would have admitted one of them into a 100-page region).
#[test]
fn short_prompts_with_long_limits_are_admitted_without_long_pages() {
    let mut scheduler = long_planner(100);
    while scheduler.resident_counts()[0] + scheduler.waiting_counts()[0] < crate::pro_geometry::SHORT_SLOTS {
        while scheduler.waiting_counts()[0] < 8 {
            scheduler.submit(0, vec![7; 100], 32_768).unwrap();
        }
        no_mix_kinds(&mut scheduler, 1);
    }
    no_mix_kinds(&mut scheduler, 2);
    assert_eq!(scheduler.resident_counts()[0], crate::pro_geometry::SHORT_SLOTS);
    assert_eq!(scheduler.long_used_pages()[0], 0);
}

/// Drive `scheduler` until it plans nothing, every owner's steps also run through a `PagedKv`
/// with the same long region; after every step the planner's count of an owner's long pages is
/// at least what that owner's page book holds. With `mtp` every draft is rejected and every
/// verify continuation the planner grants is taken (the next step's pages are prepared before
/// the producer's completion commits, as on the device); without it a decode span samples one
/// token. Returns the events of every step and the plans.
fn run_with_page_books(scheduler: &mut ProScheduler, region: usize, steps: usize)
    -> (Vec<RequestEvent>, Vec<Arc<RankLocalStepPlan>>)
{
    run_with_page_books_as(scheduler, region, steps, false)
}

fn run_with_page_books_as(scheduler: &mut ProScheduler, region: usize, steps: usize, mtp: bool)
    -> (Vec<RequestEvent>, Vec<Arc<RankLocalStepPlan>>)
{
    use crate::pro_paged_kv::{Config as KvConfig, PagedKv};
    let mut books: Vec<PagedKv> = Vec::new();
    let (mut events, mut plans) = (Vec::new(), Vec::new());
    let mut granted = false;
    for _ in 0..steps {
        let Some(plan) = scheduler.prepare_rank_local_step([!granted; DP_OWNERS]).unwrap() else { break };
        if books.is_empty() {
            books = (0..DP_OWNERS).map(|owner| PagedKv::new(KvConfig {
                owner, epoch: plan.id.epoch, slots: crate::pro_geometry::SHORT_SLOTS,
                max_context: crate::pro_geometry::SHORT_MAX_CONTEXT, prefill_tokens_per_owner: 8192,
            }).unwrap().with_long_region(region).unwrap()).collect();
        }
        let done = if mtp { mtp_completions(&plan) } else { completion_batches(plan.id, &plan.ranks, 50) };
        for (owner, book) in books.iter_mut().enumerate() {
            book.prepare(&plan).unwrap_or_else(|error| panic!("owner {owner} step {:?}: {error}; the planner counts {} long pages, spans {:?}",
                plan.id, scheduler.long_used_pages()[owner],
                plan.ranks[owner].sequences.iter().map(|span| (span.request.ordinal, span.positions.clone())).collect::<Vec<_>>()));
            book.mark_dispatched(plan.id).unwrap();
            let held = region - book.long_available();
            assert!(held <= region, "owner {owner}: {held} long pages");
        }
        scheduler.mark_dispatched(plan.id).unwrap();
        granted = mtp && scheduler.verify_continuation(plan.id).unwrap();
        for (owner, book) in books.iter_mut().enumerate() {
            book.commit_drained(&done[owner]).unwrap();
        }
        let step_events = scheduler.complete_step(plan.id, &done).unwrap();
        for event in &step_events {
            if let (Some(slot), Some(_)) = (event.slot, event.finish) {
                books[slot.owner].retire(event.request, slot).unwrap();
            }
        }
        for (owner, book) in books.iter().enumerate() {
            let held = region - book.long_available();
            assert!(held <= scheduler.long_used_pages()[owner],
                    "owner {owner}: the planner counts {} long pages, the page book holds {held}",
                    scheduler.long_used_pages()[owner]);
        }
        events.extend(step_events);
        plans.push(plan);
    }
    (events, plans)
}

/// Two requests whose outputs carry them past the short context share a 10-page region: once
/// both could outgrow it the planner retracts the newer (the cheaper to prefill again on a
/// tie), which waits at its queue's front, prefills its prompt and committed output again in
/// its own slot when the older one has finished, and decodes the rest of its output. Every
/// token arrives once, in order; the page books never run out.
#[test]
fn a_request_outgrowing_the_long_region_retracts_the_cheapest_which_resumes_after_it() {
    let mut scheduler = long_planner(10);
    let a = scheduler.submit(0, vec![5; 9000], 2000).unwrap();
    let b = scheduler.submit(0, vec![6; 9000], 2000).unwrap();
    let (events, plans) = run_with_page_books(&mut scheduler, 10, 10_000);
    assert_eq!(scheduler.retractions(), 1);
    let releases: Vec<_> = events.iter().filter(|event| event.release).collect();
    assert_eq!(releases.len(), 1);
    assert_eq!((releases[0].request, releases[0].token, releases[0].finish), (b, None, Some(Finish::Cancelled)));
    let retracted_at = events.iter().position(|event| event.release).unwrap();
    for request in [a, b] {
        let tokens: Vec<_> = events.iter().filter(|event| event.request == request && event.token.is_some()).collect();
        assert_eq!(tokens.len(), 2000, "every output token once");
        assert_eq!(tokens.last().unwrap().finish, Some(Finish::Length));
        assert!(tokens[..1999].iter().all(|event| event.finish.is_none()));
    }
    let before = events[..retracted_at].iter().filter(|event| event.request == b && event.token.is_some()).count();
    assert!(before > 1000 && before < 2000, "retracted while decoding past the short context: {before}");
    // Its next prefill carries the prompt and the committed output, in the slot it left.
    let spans: Vec<(&SequenceSpan, &[i32])> = plans.iter()
        .flat_map(|plan| plan.ranks[0].sequences.iter().map(move |span| (span, &plan.ranks[0].tokens[span.tokens.clone()])))
        .filter(|(span, _)| span.request == b)
        .collect();
    let starts: Vec<usize> = (0..spans.len()).filter(|&i| spans[i].0.positions.start == 0).collect();
    assert_eq!(starts.len(), 2, "b prefilled twice");
    let resumed: Vec<_> = spans[starts[1]..].iter().take_while(|(span, _)| span.positions.end <= 9000 + before).collect();
    let prompt_again: Vec<i32> = resumed.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect();
    let b_slot = spans[0].0.slot.index;
    let mut expected = vec![6; 9000];
    expected.extend(std::iter::repeat_n(50 + b_slot as i32, before));
    assert_eq!(prompt_again.len(), 9000 + before);
    assert!(prompt_again == expected, "prompt and committed output, once each");
    assert!(spans.iter().all(|(span, _)| span.slot.index == b_slot), "its own slot again");
    assert_eq!(scheduler.long_used_pages(), [0; DP_OWNERS]);
}

/// The long prefix cache: a request the planner retracts for the long region, which waited for
/// its prefix match on submit, waits for one again at its queue's front; the serving layer
/// matches it when the pass that admits it comes (`pending_admissions`), and its new prefill
/// starts at the hit (its owner's tree kept the long pages) although it has output: the rest of
/// its prompt, then its committed output. Every token arrives once. Without the switch it is
/// never matched again, a hit for it is refused, and it prefills from 0.
#[test]
fn a_retracted_request_is_matched_again_with_the_long_prefix_cache() {
    for rematch in [false, true] {
        let mut scheduler = long_planner(10);
        if rematch {
            scheduler.enable_rematch_after_retract();
        }
        let a = scheduler.submit(0, vec![5; 9000], 2000).unwrap();
        let b = scheduler.submit(0, vec![6; 9000], 2000).unwrap();
        for request in [a, b] {
            scheduler.defer_to_match(0, request).unwrap();
            assert_eq!(scheduler.set_cached_prefix(0, request, 0), Ok(false), "a miss on submit");
        }
        let (mut events, mut plans, mut matches, mut checked) = (Vec::new(), Vec::new(), 0, false);
        for _ in 0..20_000 {
            if scheduler.pending_admissions([true; DP_OWNERS]).contains(&(0, b)) {
                assert!(rematch, "matched again only with the switch");
                // The tree's hit: the 35 whole pages of its prompt.
                assert_eq!(scheduler.set_cached_prefix(0, b, 8960), Ok(true));
                matches += 1;
            }
            let Some(plan) = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap() else { break };
            scheduler.mark_dispatched(plan.id).unwrap();
            events.extend(scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 50)).unwrap());
            plans.push(plan);
            if scheduler.retractions() > 0 && !checked {
                checked = true;
                // Right after the retraction `b` waits at its queue's front.
                if !rematch {
                    assert_eq!(scheduler.set_cached_prefix(0, b, 8960), Err(ScheduleError::InvalidRequest), "it has output");
                }
            }
        }
        assert!(checked, "rematch {rematch}: a retraction");
        assert_eq!(scheduler.waiting_counts(), [0; DP_OWNERS], "rematch {rematch}");
        for request in [a, b] {
            let tokens: Vec<_> = events.iter().filter(|event| event.request == request && event.token.is_some()).collect();
            assert_eq!(tokens.len(), 2000, "rematch {rematch}: every output token once");
            assert_eq!(tokens.last().unwrap().finish, Some(Finish::Length));
            assert!(tokens[..1999].iter().all(|event| event.finish.is_none()));
        }
        let retracted_at = events.iter().position(|event| event.release).unwrap();
        let before = events[..retracted_at].iter().filter(|event| event.request == b && event.token.is_some()).count();
        let spans: Vec<(&SequenceSpan, &[i32])> = plans.iter()
            .flat_map(|plan| plan.ranks[0].sequences.iter().map(move |span| (span, &plan.ranks[0].tokens[span.tokens.clone()])))
            .filter(|(span, _)| span.request == b)
            .collect();
        let from_zero = spans.iter().filter(|(span, _)| span.positions.start == 0).count();
        let from_hit: Vec<usize> = (0..spans.len()).filter(|&i| spans[i].0.positions.start == 8960).collect();
        let mut expected = vec![6; 9000];
        expected.extend(std::iter::repeat_n(50 + spans[0].0.slot.index as i32, before));
        if rematch {
            assert!(matches >= 1);
            assert_eq!((from_zero, from_hit.len()), (1, matches), "prefilled from 0 once, then from the hit");
            let resumed: Vec<i32> = spans[from_hit[0]..].iter()
                .take_while(|(span, _)| span.positions.end <= 9000 + before)
                .flat_map(|(_, tokens)| tokens.iter().copied())
                .collect();
            assert!(resumed == expected[8960..], "the rest of its prompt and its committed output, once each");
        } else {
            assert_eq!((from_zero, from_hit.len(), matches), (2, 0, 0), "prefilled from 0 twice");
        }
        assert_eq!(scheduler.long_used_pages(), [0; DP_OWNERS]);
    }
}

/// A request runs alone in the region whatever its length: the last long-page holder of an owner
/// is never retracted, and a request that could not finish alone is refused at submit.
#[test]
fn the_last_long_page_holder_is_never_retracted() {
    let region = crate::pro_geometry::long_pages_at(9000 + 2000 + MTP_VERIFY_LANES);
    let mut scheduler = long_planner(region);
    let a = scheduler.submit(0, vec![5; 9000], 2000).unwrap();
    assert_eq!(scheduler.submit(0, vec![5; 9000], 2300), Err(ScheduleError::InvalidRequest));
    let (events, _) = run_with_page_books(&mut scheduler, region, 10_000);
    assert_eq!(scheduler.retractions(), 0);
    assert_eq!(events.iter().filter(|event| event.request == a && event.token.is_some()).count(), 2000);
}

/// The release planner's shape (MTP, verify continuations, no mixed steps, 2048-row whole
/// spans): the steps a continuation puts in flight stay inside the planner's count, and the
/// retraction waits for a completion with nothing in flight.
#[test]
fn verify_continuations_stay_inside_the_long_page_count_and_retraction_follows_them() {
    let region = 10;
    let mut scheduler = long_interval_scheduler(region, 0);
    let a = scheduler.submit(0, vec![5; 9000], 2000).unwrap();
    let b = scheduler.submit(0, vec![6; 9000], 2000).unwrap();
    let (events, _) = run_with_page_books_as(&mut scheduler, region, 20_000, true);
    assert_eq!(scheduler.retractions(), 1);
    for request in [a, b] {
        let tokens = events.iter().filter(|event| event.request == request && event.token.is_some()).count();
        assert_eq!(tokens, 2000, "every output token once");
    }
    assert_eq!(scheduler.long_used_pages(), [0; DP_OWNERS]);
}

/// A mixed stream on every owner (prompts from 7,000 to 11,500 tokens, outputs from 500 to
/// 3,000, fixed pseudo-random sizes) on a 12-page region, with and without MTP: the page books
/// never run out, every request gets its whole output once, and the region is empty at the end.
#[test]
fn a_mixed_stream_on_a_small_region_finishes_every_request_inside_the_page_books() {
    let region = 12;
    for mtp in [false, true] {
        let mut scheduler = if mtp { long_interval_scheduler(region, 0) } else { long_planner(region) };
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        let mut expected = Vec::new();
        for owner in 0..DP_OWNERS {
            while expected.iter().filter(|(o, _, _)| *o == owner).count() < 8 {
                let (prompt, output) = (7000 + next(4500), 500 + next(2500));
                if let Ok(request) = scheduler.submit(owner, vec![(owner + 1) as i32; prompt], output) {
                    expected.push((owner, request, output));
                }
            }
        }
        let (events, _) = run_with_page_books_as(&mut scheduler, region, 400_000, mtp);
        for (owner, request, output) in expected {
            let tokens = events.iter().filter(|event| event.request == request && event.token.is_some()).count();
            assert_eq!(tokens, output, "mtp {mtp} owner {owner} {request:?}");
        }
        assert_eq!(scheduler.long_used_pages(), [0; DP_OWNERS]);
        eprintln!("mtp {mtp}: {} retractions", scheduler.retractions());
        assert!(scheduler.retractions() >= 8, "the region was contended");
    }
}

/// Long geometry under the release planner's shape (no mixed steps, MTP, verify continuations):
/// every slot retirement the planner emits (a finish, a cancellation, a retraction) names a slot
/// generation at which a span of that request ran, as the owner workers check against their slot
/// cursors; a request admitted to a slot whose first prefill chunk has not run leaves it naming
/// none. A mixed stream on every owner contends for a 12-page region, so requests are retracted,
/// some of them admitted and not started yet.
#[test]
fn every_slot_retirement_names_a_generation_a_span_of_it_ran_at() {
    let region = 12;
    for mtp in [false, true] {
        let mut scheduler = if mtp { long_interval_scheduler(region, 0) } else { long_planner(region) };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        let mut expected = Vec::new();
        for owner in 0..DP_OWNERS {
            while expected.iter().filter(|(o, _, _)| *o == owner).count() < 8 {
                let (prompt, output) = (7000 + next(4500), 500 + next(2500));
                if let Ok(request) = scheduler.submit(owner, vec![(owner + 1) as i32; prompt], output) {
                    expected.push((owner, request, output));
                }
            }
        }
        let (events, plans) = run_with_page_books_as(&mut scheduler, region, 400_000, mtp);
        let key = |request: RequestId, slot: SlotId| (request.ordinal, slot.owner, slot.index, slot.generation);
        let ran: std::collections::HashSet<_> = plans.iter()
            .flat_map(|plan| plan.ranks.iter().flat_map(|rank| rank.sequences.iter().map(|span| key(span.request, span.slot))))
            .collect();
        let mut retracted_unstarted = 0;
        for event in &events {
            if let (Some(slot), Some(_)) = (event.slot, event.finish) {
                if !ran.contains(&key(event.request, slot)) {
                    retracted_unstarted += 1;
                    eprintln!("mtp {mtp}: {:?} retires {slot:?} (release {}) where no span of it ran", event.request, event.release);
                }
            }
        }
        for (owner, request, output) in expected {
            let tokens = events.iter().filter(|event| event.request == request && event.token.is_some()).count();
            assert_eq!(tokens, output, "mtp {mtp} owner {owner} {request:?}");
        }
        eprintln!("mtp {mtp}: {} retractions", scheduler.retractions());
        assert_eq!(retracted_unstarted, 0, "mtp {mtp}");
    }
}

/// Long geometry under the release planner's shape: an owner's long region runs short while a
/// long prompt it admitted at a decode pass has not had its first prefill chunk yet, and that
/// request is the cheapest victim. Its workers never ran a step of it at that slot generation
/// (a retirement naming it would fail their identity check), so it leaves its slot with an event
/// that names no slot (it releases the request's prefix match) and waits at its queue's front;
/// the decoding request goes on, and the
/// requeued one is admitted again later at a higher generation and gets its whole output. Every
/// slot retirement names a generation a span of its request ran at.
#[test]
fn an_unstarted_resident_is_requeued_not_retired_when_the_long_region_runs_short() {
    let (mut requeued, mut retracted) = (0, 0);
    // Passes at which the two long prompts arrive while the first request decodes past the short
    // context; at some of them the region runs short before their first chunk runs.
    for arrival in 1040..1080 {
        let mut scheduler = long_interval_scheduler(5, 16);
        let first = scheduler.submit(0, vec![5; 9000], 1500).unwrap();
        let mut late = Vec::new();
        let (mut events, mut ran, mut granted) = (Vec::new(), std::collections::HashSet::new(), false);
        for pass in 0..8000 {
            if pass == arrival {
                late.push(scheduler.submit(0, vec![6; 9700], 16).unwrap());
                late.push(scheduler.submit(0, vec![7; 9600], 16).unwrap());
            }
            let Some(plan) = scheduler.prepare_rank_local_step([!granted; DP_OWNERS]).unwrap() else { break };
            for span in plan.ranks.iter().flat_map(|rank| &rank.sequences) {
                ran.insert((span.request.ordinal, span.slot.owner, span.slot.index, span.slot.generation));
            }
            scheduler.mark_dispatched(plan.id).unwrap();
            granted = scheduler.verify_continuation(plan.id).unwrap();
            events.extend(scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap());
        }
        for event in &events {
            if let (Some(slot), Some(_)) = (event.slot, event.finish) {
                assert!(ran.contains(&(event.request.ordinal, slot.owner, slot.index, slot.generation)),
                        "arrival {arrival}: {:?} retires {slot:?} where no span of it ran", event.request);
            }
        }
        for (request, output) in [(first, 1500), (late[0], 16), (late[1], 16)] {
            let tokens: Vec<_> = events.iter().filter(|event| event.request == request && event.token.is_some()).collect();
            assert_eq!(tokens.len(), output, "arrival {arrival}: {request:?} every output token once");
            assert_eq!(tokens.last().unwrap().finish, Some(Finish::Length));
        }
        assert_eq!(scheduler.long_used_pages(), [0; DP_OWNERS]);
        assert_eq!(scheduler.waiting_counts(), [0; DP_OWNERS]);
        // Each requeue released its request's match: an event naming no slot.
        let releases = events.iter()
            .filter(|event| event.slot.is_none() && event.release && event.finish == Some(Finish::Cancelled)).count();
        assert_eq!(releases as u64, scheduler.requeued_unstarted(), "arrival {arrival}");
        requeued += scheduler.requeued_unstarted();
        retracted += scheduler.retractions();
    }
    assert!(requeued > 0, "some arrival is caught before its first chunk ({retracted} retractions)");
}

/// `retirements_outside_step` reads the wire forms the batcher holds: a retirement counts when no
/// span of the committed plan on the slot's owner names the same request at the same slot and
/// generation; tokens without a finish and finishes without a slot retire nothing.
#[test]
fn retirements_outside_step_counts_slots_no_span_of_the_step_names() {
    use serde_json::json;
    let request = |ordinal: u64| json!({"epoch": 1, "ordinal": ordinal});
    let slot = |owner: usize, index: usize, generation: u64| json!({"owner": owner, "index": index, "generation": generation});
    let mut ranks = vec![json!({"tokens": [], "sequences": []}); DP_OWNERS];
    ranks[2] = json!({"tokens": [1, 2], "sequences": [{"request": request(7), "slot": slot(2, 3, 4), "tokens": {"start": 0, "end": 2},
                      "positions": {"start": 10, "end": 12}, "sample": true}]});
    let plan = json!({"ranks": ranks});
    let row = |ordinal: u64, slot: serde_json::Value, finish: Option<&str>| json!({"request": request(ordinal), "slot": slot, "finish": finish});
    assert_eq!(retirements_outside_step(&plan, &[row(7, slot(2, 3, 4), Some("length"))]), 0);
    assert_eq!(retirements_outside_step(&plan, &[row(7, slot(2, 3, 4), None), row(8, json!(null), Some("cancelled"))]), 0);
    // Another generation of the slot, another slot, another owner, another request.
    for outside in [row(7, slot(2, 3, 5), Some("cancelled")), row(7, slot(2, 1, 4), Some("stop")),
                    row(7, slot(3, 3, 4), Some("length")), row(9, slot(2, 3, 4), Some("cancelled"))] {
        assert_eq!(retirements_outside_step(&plan, &[row(7, slot(2, 3, 4), Some("length")), outside]), 1);
    }
}

/// The release planner's shape (MTP, no mixed steps, verify continuations, a long prefill
/// interval) on a 5-page region: while a request decodes past the short context, two long prompts
/// arrive and prefill a chunk at a time, decode passes in between. A long-region retraction at
/// the completion of a decode step can take one of them between its prefill chunks: it holds a
/// slot and pages on its owner and ran prefill spans at that slot generation (so its retirement
/// passes the workers' slot check outside an episode), but it ran no span of the decode step just
/// committed, so a live verify episode's workers do not hold it in their cohort. The batcher ends
/// the episode before such a retirement: `retirements_outside_step`, on the wire forms of the plan
/// and events the batcher reads, counts exactly the retirements of residents that ran no span of
/// the step. No retirement names a generation no span of its request ran at, and every request
/// gets its whole output.
#[test]
fn a_retraction_at_a_decode_step_can_take_a_resident_between_its_prefill_chunks() {
    use serde_json::json;
    use std::collections::{HashMap, HashSet};
    let (mut between_chunks, mut decoding_elsewhere, mut in_step, mut at_prefill_steps) = (0, 0, 0, 0);
    let key = |request: RequestId, slot: SlotId| (request.ordinal, slot.owner, slot.index, slot.generation);
    for arrival in 1000..1160 {
        let mut scheduler = long_interval_scheduler(5, 16);
        let first = scheduler.submit(0, vec![5; 9000], 1500).unwrap();
        let mut late = Vec::new();
        let mut events = Vec::new();
        // Every (request, slot) a span ran at, and the phase of each request's last span.
        let (mut ran, mut last) = (HashSet::new(), HashMap::new());
        let mut granted = false;
        for pass in 0..8000 {
            if pass == arrival {
                late.push(scheduler.submit(0, vec![6; 9700], 16).unwrap());
                late.push(scheduler.submit(0, vec![7; 9600], 16).unwrap());
            }
            let Some(plan) = scheduler.prepare_rank_local_step([!granted; DP_OWNERS]).unwrap() else { break };
            for (owner, rank) in plan.ranks.iter().enumerate() {
                for span in &rank.sequences {
                    ran.insert(key(span.request, span.slot));
                    last.insert(span.request.ordinal, plan.rank_modes[owner]);
                }
            }
            scheduler.mark_dispatched(plan.id).unwrap();
            granted = scheduler.verify_continuation(plan.id).unwrap();
            let step_events = scheduler.complete_step(plan.id, &mtp_completions(&plan)).unwrap();
            let mut outside = 0;
            for event in &step_events {
                let (Some(slot), Some(_)) = (event.slot, event.finish) else { continue };
                assert!(ran.contains(&key(event.request, slot)), "arrival {arrival}: {:?} retires {slot:?} where no span of it ran",
                        event.request);
                if plan.ranks[slot.owner].sequences.iter().any(|span| span.request == event.request && span.slot == slot) {
                    in_step += 1;
                    continue;
                }
                outside += 1;
                if plan.mode != RankLocalMode::Decode {
                    at_prefill_steps += 1;
                } else if last[&event.request.ordinal] == Some(Phase::Prefill) {
                    between_chunks += 1;
                } else {
                    decoding_elsewhere += 1;
                }
            }
            let rows: Vec<serde_json::Value> = step_events.iter()
                .map(|event| json!({"request": event.request, "slot": event.slot, "finish": event.finish.map(|_| "finished")}))
                .collect();
            assert_eq!(retirements_outside_step(&serde_json::to_value(&*plan).unwrap(), &rows), outside, "arrival {arrival}");
            events.extend(step_events);
        }
        for (request, output) in [(first, 1500), (late[0], 16), (late[1], 16)] {
            let tokens: Vec<_> = events.iter().filter(|event| event.request == request && event.token.is_some()).collect();
            assert_eq!(tokens.len(), output, "arrival {arrival}: {request:?} every output token once");
            assert_eq!(tokens.last().unwrap().finish, Some(Finish::Length));
        }
        assert_eq!(scheduler.long_used_pages(), [0; DP_OWNERS]);
        assert_eq!(scheduler.waiting_counts(), [0; DP_OWNERS]);
    }
    eprintln!("retirements in the step {in_step}; outside it: between prefill chunks {between_chunks}, \
               decoding elsewhere {decoding_elsewhere}, at prefill steps {at_prefill_steps}");
    assert!(between_chunks > 0, "a decode step's retraction takes a resident between its prefill chunks");
}

/// Two long prompts on owner 0 (the newer matched, from a cached prefix) and a region the
/// planner counts both in.
fn long_room_pair() -> (ProScheduler, RequestId, RequestId) {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_long_requests(100).unwrap();
    scheduler.enable_rematch_after_retract();
    let a = scheduler.submit(0, vec![1; 20_000], 2000).unwrap();
    let b = scheduler.submit(0, vec![2; 20_000], 2000).unwrap();
    scheduler.defer_to_match(0, b).unwrap();
    assert!(scheduler.set_cached_prefix(0, b, 4096).unwrap());
    (scheduler, a, b)
}

/// The long prefix cache's last line of defence (SGLang's `retract_decode`): an owner refused
/// the dispatched step that admitted the newer prompt and planned its first chunk. The step is
/// dropped as if never planned; the newer prompt, the cheapest to prefill again, is the victim,
/// and as its first chunk never ran it holds no slot on the workers, only its match: its event
/// names no slot and releases the match, and it waits at its queue's front to be matched again
/// from 0. Then the owner runs short with one long-page holder left: that one is named to end.
#[test]
fn the_long_room_drops_a_refused_step_and_retracts_or_ends_a_long_holder() {
    let (mut scheduler, a, b) = long_room_pair();
    let refused = loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().expect("a pass");
        scheduler.mark_dispatched(plan.id).unwrap();
        if plan.ranks[0].sequences.iter().any(|span| span.request == b) {
            break plan;
        }
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    };
    let wrong = StepId { ordinal: refused.id.ordinal + 1, ..refused.id };
    assert_eq!(scheduler.retract_for_long_room(Some(wrong), &[0]), Err(ScheduleError::WrongStep));
    let outcome = scheduler.retract_for_long_room(Some(refused.id), &[0, 0, 3]).unwrap();
    assert_eq!(outcome, LongRoomRetraction { retracted: vec![b], aborts: Vec::new() });
    assert_eq!(scheduler.take_long_room_events(), vec![RequestEvent {
        request: b, slot: None, token: None, finish: Some(Finish::Cancelled), release: true,
    }]);
    assert!(scheduler.take_long_room_events().is_empty(), "reported once");
    assert_eq!((scheduler.retractions(), scheduler.requeued_unstarted()), (0, 1));
    let waiting = &scheduler.ranks[0].waiting;
    let requeued = waiting.front().expect("at the queue's front");
    assert_eq!((requeued.id, requeued.position, requeued.prefill_start, requeued.match_pending), (b, 0, 0, true));
    assert_eq!(scheduler.pending_admissions([true; DP_OWNERS]), vec![(0, b)], "matched again first");
    // The step is gone: the next pass plans afresh.
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().expect("a pass");
    assert!(plan.id.ordinal > refused.id.ordinal);
    assert!(plan.ranks[0].sequences.iter().all(|span| span.request == a));
    scheduler.mark_dispatched(plan.id).unwrap();
    assert_eq!(scheduler.retract_for_long_room(None, &[0]).unwrap(), LongRoomRetraction::default(), "a step in flight");
    scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    let outcome = scheduler.retract_for_long_room(None, &[0]).unwrap();
    assert_eq!(outcome, LongRoomRetraction { retracted: Vec::new(), aborts: vec![a] }, "the last holder ends");
    assert!(scheduler.take_long_room_events().is_empty());
    assert_eq!(scheduler.resident_counts()[0], 1, "until its cancellation");
}

/// A long holder that ran a step retires its slot when the long room retracts it, and comes
/// back from 0 with its output so far in its prompt.
#[test]
fn the_long_room_retracts_a_started_holder_with_its_slot() {
    let (mut scheduler, a, b) = long_room_pair();
    run_until(&mut scheduler, 400, |scheduler| {
        scheduler.ranks[0].slots.iter().filter_map(|slot| slot.request.as_ref())
            .any(|request| request.id == b && request.generated > 0)
    });
    let outcome = scheduler.retract_for_long_room(None, &[0]).unwrap();
    let victim = outcome.retracted[0];
    assert_eq!((outcome.retracted.len(), outcome.aborts.len()), (1, 0));
    assert!(victim == a || victim == b);
    let events = scheduler.take_long_room_events();
    assert_eq!(events.len(), 1);
    assert!(events[0].slot.is_some_and(|slot| slot.owner == 0) && events[0].release, "{events:?}");
    assert_eq!((scheduler.retractions(), scheduler.requeued_unstarted()), (1, 0));
    let requeued = scheduler.ranks[0].waiting.front().unwrap();
    assert_eq!((requeued.id, requeued.position), (victim, 0));
    assert!(requeued.prompt.len() > 20_000, "its output so far appended");
}

/// The prefix cache's last line of defence for the short region (no long region): an owner
/// refused the dispatched step, its free lists short of the step's pages while host
/// write-throughs kept tree pages locked. The step is dropped; one resident, the cheapest to
/// prefill again, is retracted and waits at its queue's front. A lone resident is retracted
/// too, never ended: once the tree gives its pages back a request alone always fits.
#[test]
fn the_short_room_drops_a_refused_step_and_retracts_without_ending_a_request() {
    let mut scheduler = ProScheduler::new_full_prefill_8192(71, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    let a = scheduler.submit(0, vec![1; 3000], 200).unwrap();
    let b = scheduler.submit(0, vec![2; 1000], 200).unwrap();
    let refused = loop {
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().expect("a pass");
        scheduler.mark_dispatched(plan.id).unwrap();
        if plan.ranks[0].sequences.iter().any(|span| span.request == b) {
            break plan;
        }
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    };
    assert_eq!(scheduler.retract_for_room(Some(refused.id), &[0], &[]).unwrap(), LongRoomRetraction::default(),
               "no long region: a long refusal does nothing");
    let wrong = StepId { ordinal: refused.id.ordinal + 1, ..refused.id };
    assert_eq!(scheduler.retract_for_room(Some(wrong), &[], &[0]), Err(ScheduleError::WrongStep));
    let outcome = scheduler.retract_for_room(Some(refused.id), &[], &[0, 0, 3]).unwrap();
    assert_eq!(outcome.aborts, Vec::new());
    assert_eq!(outcome.retracted.len(), 1);
    let victim = outcome.retracted[0];
    assert!(victim == a || victim == b);
    let events = scheduler.take_long_room_events();
    assert!(events.len() == 1 && events[0].request == victim && events[0].release
            && events[0].finish == Some(Finish::Cancelled), "{events:?}");
    assert_eq!(scheduler.ranks[0].waiting.front().map(|request| request.id), Some(victim), "at the queue's front");
    // The step is gone: the next pass plans afresh, and a lone resident is retracted too.
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().expect("a pass");
    assert!(plan.id.ordinal > refused.id.ordinal);
    scheduler.mark_dispatched(plan.id).unwrap();
    assert_eq!(scheduler.retract_for_room(None, &[], &[0]).unwrap(), LongRoomRetraction::default(), "a step in flight");
    scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    while scheduler.resident_counts()[0] > 1 {
        let outcome = scheduler.retract_for_room(None, &[], &[0]).unwrap();
        assert_eq!((outcome.retracted.len(), outcome.aborts.len()), (1, 0));
        scheduler.take_long_room_events();
    }
    assert_eq!(scheduler.resident_counts()[0], 1);
    let outcome = scheduler.retract_for_room(None, &[], &[0]).unwrap();
    assert_eq!((outcome.retracted.len(), outcome.aborts.len()), (1, 0), "the lone resident is retracted, not ended");
    assert_eq!(scheduler.resident_counts()[0], 0);
}

#[test]
fn shortest_prefill_first_is_set_before_requests_and_without_late_binding() {
    let mut late = planner(2, 4);
    late.enable_late_binding();
    assert_eq!(late.enable_shortest_prefill_first(), Err(ScheduleError::InvalidConfig));
    let mut started = planner(2, 4);
    started.submit(0, vec![101; 4], 2).unwrap();
    assert_eq!(started.enable_shortest_prefill_first(), Err(ScheduleError::InvalidConfig));
    planner(2, 4).enable_shortest_prefill_first().unwrap();
}

/// One slot per owner: the request the first pass admits on owner 0, of prompts submitted in
/// this order (with a prefix hit of `cached[i]` rows), with and without shortest prefill first.
fn first_admitted(prompts: &[usize], cached: &[usize], spf: bool) -> RequestId {
    let mut scheduler = ProScheduler::new(
        Config { slots_per_owner: 1, max_waiting_per_owner: 8, max_context: 9216, prefill_tokens_per_owner: 8192 },
        91,
    )
    .unwrap();
    if spf {
        scheduler.enable_shortest_prefill_first().unwrap();
    }
    let ids: Vec<RequestId> = prompts.iter().enumerate()
        .map(|(i, &len)| scheduler.submit(0, (0..len as i32).map(|t| 100 + (t + i as i32) % 50).collect(), 2).unwrap())
        .collect();
    for (&id, &hit) in ids.iter().zip(cached) {
        if hit > 0 {
            assert!(scheduler.set_cached_prefix(0, id, hit).unwrap());
        }
    }
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    plan.ranks[0].sequences[0].request
}

#[test]
fn shortest_prefill_first_admits_the_least_uncached_work_first() {
    let ids = |n: u64| RequestId { epoch: 91, ordinal: n };
    // Arrival order without it; the shortest prompt with it.
    assert_eq!(first_admitted(&[3000, 500, 1500], &[0, 0, 0], false), ids(1));
    assert_eq!(first_admitted(&[3000, 500, 1500], &[0, 0, 0], true), ids(2));
    // Uncached work, not prompt length: 3000 rows with 2816 matched leave 184 to prefill.
    assert_eq!(first_admitted(&[3000, 500, 1500], &[2816, 0, 0], true), ids(1));
    // Equal work: arrival order.
    assert_eq!(first_admitted(&[700, 700, 700], &[0, 0, 0], true), ids(1));
}

/// With the matches at the pass that admits (the serving layer's way), the waiting requests'
/// hits come from a lookup: until it, a request counts its whole prompt; after it, the queue is
/// in order of uncached work, and a match that turns out shorter keeps its place.
#[test]
fn shortest_prefill_first_orders_requests_waiting_for_their_match_by_the_lookup() {
    let config = Config { slots_per_owner: 1, max_waiting_per_owner: 8, max_context: 9216, prefill_tokens_per_owner: 8192 };
    for spf in [true, false] {
        let mut scheduler = ProScheduler::new(config, 91).unwrap();
        if spf {
            scheduler.enable_shortest_prefill_first().unwrap();
        }
        let ids: Vec<RequestId> = [3000, 500, 1500].iter().map(|&len| {
            let id = scheduler.submit(0, (0..len).map(|t| 100 + t % 50).collect(), 2).unwrap();
            scheduler.defer_to_match(0, id).unwrap();
            id
        }).collect();
        let (first, short) = (ids[0], ids[1]);
        let pending = scheduler.pending_admissions([true; DP_OWNERS]);
        if !spf {
            assert_eq!(pending, [(0, first)], "arrival order");
            assert!(scheduler.waiting_to_look_up(&pending).is_empty());
            assert!(scheduler.set_waiting_prefixes(&[(0, first, 256)]).is_err());
            continue;
        }
        assert_eq!(pending, [(0, short)], "no lookup yet: the shortest prompt");
        // The whole queue, its last first.
        let waiting = scheduler.waiting_to_look_up(&pending);
        assert_eq!(waiting, [(0, first), (0, ids[2]), (0, short)]);
        assert!(scheduler.waiting_to_look_up(&[(1, short)]).is_empty(), "another owner's queue");
        scheduler.set_waiting_prefixes(&[(0, first, 2816), (0, ids[2], 0), (0, short, 0)]).unwrap();
        // 3000 rows with 2816 in the tree leave 184 to prefill.
        assert_eq!(scheduler.pending_admissions([true; DP_OWNERS]), [(0, first)]);
        // The match finds less (its host part had no room): the pass keeps its admission.
        assert!(scheduler.set_cached_prefix(0, first, 256).unwrap());
        assert!(scheduler.pending_admissions([true; DP_OWNERS]).is_empty(), "nothing unmatched goes first");
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        assert_eq!((plan.ranks[0].sequences[0].request, plan.ranks[0].sequences[0].positions.start), (first, 256));
        // A matched request is no longer looked up, nor one the owner does not know.
        assert!(scheduler.set_waiting_prefixes(&[(0, first, 0)]).is_err());
    }
}

/// One owner's spans of a pass: (request, positions).
type OwnerSpans = Vec<(RequestId, std::ops::Range<usize>)>;

/// The release variable settings (8192 full prefill, 1024 variable rows, tail padding without
/// its rows, span buckets): a 4000-row prompt that ran one chunk, then prompts of `shorter`
/// rows; the next pass's spans on owner 0 (request, positions), the started prompt's id and
/// the others'. `sharing`: chunk sharing.
fn spans_after_a_started_prompt(spf: bool, sharing: bool, shorter: &[usize]) -> (OwnerSpans, RequestId, Vec<RequestId>) {
    let mut scheduler = ProScheduler::new_full_prefill_8192(84, 8).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_span_buckets_with_diag(None).unwrap();
    scheduler.enable_variable_unpadded_tails().unwrap();
    if spf {
        scheduler.enable_shortest_prefill_first().unwrap();
    }
    if sharing {
        scheduler.enable_prefill_chunk_sharing().unwrap();
    }
    let prompt = |len: usize, seed: i32| (0..len as i32).map(|t| 100 + (t + seed) % 50).collect::<Vec<_>>();
    let long = scheduler.submit(0, prompt(4000, 0), 3).unwrap();
    let first = no_mix_kinds(&mut scheduler, 1);
    assert_eq!(first[0].ranks[0].sequences[0].positions, 0..1024);
    let short = shorter.iter().map(|&len| scheduler.submit(0, prompt(len, len as i32), 3).unwrap()).collect();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
    let spans = plan.ranks[0].sequences.iter().map(|span| (span.request, span.positions.clone())).collect();
    (spans, long, short)
}

#[test]
fn shortest_prefill_first_plans_short_prompts_first_and_the_started_one_keeps_a_chunk() {
    // Off: the started prompt, the oldest, takes the pass's 1024 rows, with chunk sharing too.
    for sharing in [false, true] {
        let (spans, long, _) = spans_after_a_started_prompt(false, sharing, &[300, 400, 500]);
        assert_eq!(spans, vec![(long, 1024..2048)]);
    }
    // On, without chunk sharing: 300 and 400 rows whole, then the started prompt (the 500-row
    // prompt would leave it fewer than 128 rows), then what is left for the 500-row prompt.
    let (spans, long, short) = spans_after_a_started_prompt(true, false, &[300, 400, 500]);
    assert_eq!(spans[..2], [(short[0], 0..300), (short[1], 0..400)]);
    assert!(spans[2].0 == long && spans[2].1.start == 1024 && spans[2].1.len() >= 128, "{spans:?}");
    assert!(spans[3..].iter().all(|(id, positions)| *id == short[2] && positions.start == 0), "{spans:?}");
    // With it: 300 and 400 rows whole, then a chunk of the 500-row prompt within what the started
    // prompt keeps (128 rows), then the started prompt with what is left.
    let (spans, long, short) = spans_after_a_started_prompt(true, true, &[300, 400, 500]);
    assert_eq!(spans[..2], [(short[0], 0..300), (short[1], 0..400)]);
    assert!(spans[2].0 == short[2] && spans[2].1.start == 0 && !spans[2].1.is_empty(), "{spans:?}");
    assert!(spans[3].0 == long && spans[3].1.start == 1024 && spans[3].1.len() >= 128, "{spans:?}");
    assert_eq!(spans.len(), 4, "{spans:?}");
    assert!(spans.iter().map(|(_, positions)| positions.len()).sum::<usize>() <= 1024, "{spans:?}");
}

/// Shortest prefill first's aging, one slot: a 190-row prompt, then a 66-row prompt more each
/// pass (each done at its prefill); the pass that admits the 190-row prompt.
fn pass_admitting_the_longer_prompt(aging: Option<f64>, grace: u64) -> Option<usize> {
    let config = Config { slots_per_owner: 1, max_waiting_per_owner: 64, max_context: 9216, prefill_tokens_per_owner: 8192 };
    let mut scheduler = ProScheduler::new(config, 91).unwrap();
    scheduler.enable_shortest_prefill_first().unwrap();
    if let Some(factor) = aging {
        scheduler.enable_shortest_prefill_aging(factor).unwrap();
        scheduler.set_shortest_prefill_aging_grace(grace).unwrap();
    }
    let prompt = |len: usize, seed: usize| (0..len).map(|t| 100 + ((t + seed) % 50) as i32).collect::<Vec<_>>();
    let longer = scheduler.submit(0, prompt(190, 0), 1).unwrap();
    scheduler.submit(0, prompt(66, 1), 1).unwrap();
    for pass in 0..200 {
        scheduler.submit(0, prompt(66, pass + 2), 1).unwrap();
        let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap().unwrap();
        if plan.ranks[0].sequences.iter().any(|span| span.request == longer) {
            return Some(pass);
        }
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
    None
}

#[test]
fn aging_bounds_how_long_shorter_prompts_pass_a_request_over() {
    // Without aging the 66-row prompts pass the 190-row one over for good.
    assert_eq!(pass_admitting_the_longer_prompt(None, 0), None);
    // With it, each prefilled row lowers its place by the factor: 190 - 0.1 * 66 * n falls below
    // the older waiting 66-row prompt's 66 - 0.1 * 66 at pass 20, and below 0 at pass 3 with 1.
    assert_eq!(pass_admitting_the_longer_prompt(Some(0.1), 0), Some(20));
    assert_eq!(pass_admitting_the_longer_prompt(Some(1.0), 0), Some(3));
    // A grace of 660 rows (ten 66-row prompts) holds the aging back: the waiting 66-row prompt,
    // within its grace, keeps 66, and 190 - (66 * n - 660) falls below it at pass 12.
    assert_eq!(pass_admitting_the_longer_prompt(Some(1.0), 660), Some(12));
}

#[test]
fn shortest_prefill_aging_needs_the_policy_a_factor_above_0_and_no_requests_yet() {
    let config = Config { slots_per_owner: 1, max_waiting_per_owner: 8, max_context: 9216, prefill_tokens_per_owner: 8192 };
    let mut scheduler = ProScheduler::new(config, 91).unwrap();
    assert_eq!(scheduler.enable_shortest_prefill_aging(0.1), Err(ScheduleError::InvalidConfig), "no policy");
    scheduler.enable_shortest_prefill_first().unwrap();
    for factor in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(scheduler.enable_shortest_prefill_aging(factor), Err(ScheduleError::InvalidConfig), "{factor}");
    }
    scheduler.submit(0, vec![101; 8], 2).unwrap();
    assert_eq!(scheduler.enable_shortest_prefill_aging(0.1), Err(ScheduleError::InvalidConfig), "after a request");
    let mut fresh = ProScheduler::new(config, 91).unwrap();
    fresh.enable_shortest_prefill_first().unwrap();
    // A grace needs aging first.
    assert_eq!(fresh.set_shortest_prefill_aging_grace(660), Err(ScheduleError::InvalidConfig), "grace without aging");
    fresh.enable_shortest_prefill_aging(0.1).unwrap();
    fresh.set_shortest_prefill_aging_grace(660).unwrap();
    fresh.submit(0, vec![101; 8], 2).unwrap();
    assert_eq!(fresh.set_shortest_prefill_aging_grace(0), Err(ScheduleError::InvalidConfig), "grace after a request");
}

#[test]
fn chunk_sharing_chunks_shorter_prompts_that_do_not_fit_whole_beside_the_started_one() {
    // Without shortest prefill first, or without chunk sharing, the started prompt takes the
    // pass's 1024 rows.
    for (spf, sharing) in [(false, false), (false, true), (true, false)] {
        let (spans, long, _) = spans_after_a_started_prompt(spf, sharing, &[1500, 2500]);
        assert_eq!(spans, vec![(long, 1024..2048)], "{spf} {sharing}");
    }
    // With both: the shorter prompts (each longer than the 896 rows the started prompt leaves)
    // take a chunk from their start in order, and the started prompt still takes at least 128 rows.
    let (spans, long, short) = spans_after_a_started_prompt(true, true, &[1500, 2500]);
    assert_eq!(spans.iter().map(|(id, _)| *id).collect::<Vec<_>>(), vec![short[0], short[1], long], "{spans:?}");
    assert!(spans[..2].iter().all(|(_, positions)| positions.start == 0 && !positions.is_empty()), "{spans:?}");
    assert!(spans[2].1.start == 1024 && spans[2].1.len() >= 128, "{spans:?}");
    assert!(spans.iter().map(|(_, positions)| positions.len()).sum::<usize>() <= 1024, "{spans:?}");
}

fn lane_settings(wait_s: f64) -> ProScheduler {
    let mut scheduler = ProScheduler::new_full_prefill_8192(84, 64).unwrap();
    scheduler.enable_variable_full_prefill().unwrap();
    scheduler.enable_variable_tail_padding_with_diag(None).unwrap();
    scheduler.enable_variable_prefill_rows(1024).unwrap();
    scheduler.enable_variable_whole_spans().unwrap();
    scheduler.enable_no_mixed_steps().unwrap();
    scheduler.enable_shortest_prefill_first().unwrap();
    scheduler.enable_prefill_chunk_sharing().unwrap();
    if let Some(lane) = StarvationLane::new(wait_s, 0.125).unwrap() {
        scheduler.enable_starvation_lane(lane).unwrap();
    }
    scheduler
}

/// A pass's plan (completed), what it admitted and its prompt rows.
type LanePass = (Option<Arc<RankLocalStepPlan>>, Vec<Admission>, Option<PrefillRows>);

/// One pass as the planner runs it, a second after the last.
fn lane_pass(scheduler: &mut ProScheduler, second: u64) -> LanePass {
    scheduler.set_clock(second * 1_000_000_000);
    scheduler.promote_waiting();
    let plan = scheduler.prepare_rank_local_step([true; DP_OWNERS]).unwrap();
    if let Some(plan) = &plan {
        scheduler.mark_dispatched(plan.id).unwrap();
        scheduler.complete_step(plan.id, &completion_batches(plan.id, &plan.ranks, 90)).unwrap();
    }
    (plan, scheduler.take_admissions(), scheduler.take_prefill_rows())
}

/// Shorter prompts keep the queue full while `long` prompts of 5000 rows wait on owner 0: the
/// long prompts, and every pass.
fn overload(wait_s: f64, long: usize, seconds: u64) -> (Vec<RequestId>, Vec<LanePass>) {
    let mut scheduler = lane_settings(wait_s);
    let ids: Vec<RequestId> = (0..long).map(|_| scheduler.submit(0, vec![7; 5000], 2).unwrap()).collect();
    let passes = (0..seconds).map(|second| {
        while scheduler.waiting_counts()[0] < 24 + long {
            let len = 300 + (second as usize * 37) % 900;
            scheduler.submit(0, vec![101; len], 2).unwrap();
        }
        lane_pass(&mut scheduler, second)
    }).collect();
    (ids, passes)
}

#[test]
fn a_request_past_the_lane_wait_goes_into_the_next_prefill_step() {
    let (long, off) = overload(0.0, 1, 400);
    assert!(off.iter().all(|(_, admitted, _)| admitted.iter().all(|row| row.request != long[0] && !row.lane)),
            "without the lane shorter prompts pass it over for good");
    let (long, on) = overload(40.0, 1, 400);
    let at = on.iter().position(|(_, admitted, _)| admitted.iter().any(|row| row.request == long[0])).expect("it is admitted");
    let row = on[at].1.iter().find(|row| row.request == long[0]).unwrap();
    assert!(row.lane && (40_000..=42_000).contains(&row.wait_ms) && row.uncached_rows == 5000, "{row:?}");
    let next = on[at..].iter().filter_map(|(plan, ..)| plan.as_ref()).find(|plan| plan.mode == RankLocalMode::Prefill).unwrap();
    assert!(next.ranks[0].sequences.iter().any(|span| span.request == long[0] && !span.positions.is_empty()));
    let end = on.iter().position(|(plan, ..)| plan.as_ref().is_some_and(|plan| plan.ranks[0].sequences.iter()
        .any(|span| span.request == long[0] && span.positions.end == 5000)));
    assert!(end.is_some(), "its prompt ends");
}

#[test]
fn the_lane_holds_one_request_a_rank_within_its_share_of_the_rows() {
    let (long, passes) = overload(40.0, 4, 900);
    let mut running: Option<RequestId> = None;
    let mut promoted = 0;
    let mut rows = Vec::new();
    for (plan, admitted, prefill) in &passes {
        for row in admitted.iter().filter(|row| row.lane) {
            assert_eq!(running, None, "one at a time");
            running = Some(row.request);
            promoted += 1;
        }
        let Some(plan) = plan.as_ref().filter(|plan| plan.mode == RankLocalMode::Prefill) else {
            assert!(prefill.is_none());
            continue;
        };
        let spans = &plan.ranks[0].sequences;
        let of = |id: Option<RequestId>| spans.iter().filter(|span| Some(span.request) == id).map(|span| span.positions.len()).sum::<usize>();
        let total: usize = spans.iter().map(|span| span.positions.len()).sum();
        let prefill = prefill.expect("a prefill step reports its rows");
        assert!(total <= 1024);
        assert_eq!(prefill.prefill_rows[0], total);
        assert!(prefill.lane_rows[0] <= of(running), "{prefill:?}");
        // Past its share it takes only what the others left: here they always fill the step.
        assert_eq!(of(running), prefill.lane_rows[0], "{prefill:?}");
        rows.push((total, prefill.lane_rows[0]));
        if spans.iter().any(|span| Some(span.request) == running && span.sample) {
            running = None;
        }
    }
    assert!(promoted >= 2 && long.iter().any(|id| passes.iter().any(|(_, admitted, _)| admitted.iter().any(|row| row.request == *id && row.lane))));
    for from in 0..rows.len() {
        let (mut total, mut lane) = (0, 0);
        for &(step, ahead) in &rows[from..] {
            (total, lane) = (total + step, lane + ahead);
            assert!(lane as f64 <= 0.125 * total as f64 + 1024.0, "from {from}: {lane} of {total}");
        }
    }
}

/// `requests` on owner 0 at their second, pass by pass: the plans.
fn lane_plans(mut scheduler: ProScheduler, requests: &[(u64, usize, usize)], seconds: u64) -> Vec<Option<Arc<RankLocalStepPlan>>> {
    (0..seconds).map(|second| {
        for &(_, len, output) in requests.iter().filter(|(at, ..)| *at == second) {
            scheduler.submit(0, vec![101; len], output).unwrap();
        }
        let (plan, admitted, _) = lane_pass(&mut scheduler, second);
        assert!(admitted.iter().all(|row| !row.lane));
        plan
    }).collect()
}

#[test]
fn the_lane_changes_nothing_until_a_request_that_fits_has_waited() {
    // Nobody waits 40 s.
    let requests: Vec<(u64, usize, usize)> = (0..60).map(|at| (at, 100 + (at as usize * 137) % 400, 5)).collect();
    assert_eq!(lane_plans(lane_settings(40.0), &requests, 200), lane_plans(lane_settings(0.0), &requests, 200));
    // One does, but the long region has no pages for it beside the resident long request: it
    // holds nothing up.
    let mut requests: Vec<(u64, usize, usize)> = (1..90).map(|at| (at, 200, 3)).collect();
    requests.extend([(0, 12_000, 400), (30, 12_000, 400)]);
    let long = |wait_s: f64| {
        let mut scheduler = lane_settings(wait_s);
        scheduler.enable_long_requests(crate::pro_geometry::long_pages_at(12_000 + 402) + 4).unwrap();
        scheduler
    };
    let plans = lane_plans(long(40.0), &requests, 200);
    assert_eq!(plans, lane_plans(long(0.0), &requests, 200));
    assert!(plans.iter().flatten().all(|plan| plan.ranks[0].sequences.iter().all(|span| span.request.ordinal != 32)),
            "the second long request waits");
}

#[test]
fn the_lane_needs_shortest_prefill_first_and_chunk_sharing() {
    let lane = StarvationLane::new(40.0, 0.125).unwrap().unwrap();
    assert_eq!(planner(2, 4).enable_starvation_lane(lane), Err(ScheduleError::InvalidConfig));
    let mut scheduler = planner(2, 4);
    scheduler.enable_shortest_prefill_first().unwrap();
    assert_eq!(scheduler.enable_starvation_lane(lane), Err(ScheduleError::InvalidConfig), "no chunk sharing");
    scheduler.enable_prefill_chunk_sharing().unwrap();
    assert_eq!(scheduler.enable_starvation_lane(lane), Ok(()));
    scheduler.submit(0, vec![101; 8], 2).unwrap();
    assert_eq!(scheduler.enable_prefill_chunk_sharing(), Err(ScheduleError::InvalidConfig), "after a request");
    assert_eq!(StarvationLane::new(0.0, 0.125), Ok(None));
    for (wait, share) in [(-1.0, 0.125), (f64::NAN, 0.125), (40.0, 0.0), (40.0, 1.5), (40.0, f64::NAN)] {
        assert!(StarvationLane::new(wait, share).is_err(), "{wait} {share}");
    }
}
