use super::*;
use crate::pro_schedule::{Config as SchedulerConfig, ProScheduler, SequenceCompletion};
use std::collections::HashSet;

const EPOCH: u64 = 91;
const CONTEXT: usize = 9216;
const CHUNK: usize = 8192;
const SLOTS: usize = 32;

fn geometry(owner: usize, slots: usize, max_context: usize, budget: usize) -> Config {
    Config {
        owner,
        epoch: EPOCH,
        slots,
        max_context,
        prefill_tokens_per_owner: budget,
    }
}

fn scheduler(config: Config) -> ProScheduler {
    ProScheduler::new(
        SchedulerConfig {
            slots_per_owner: config.slots,
            max_waiting_per_owner: config.slots,
            max_context: config.max_context,
            prefill_tokens_per_owner: config.prefill_tokens_per_owner,
        },
        EPOCH,
    )
    .unwrap()
}

fn completion(plan: &RankLocalStepPlan, owner: usize) -> RankCompletion {
    RankCompletion {
        step: plan.id,
        owner,
        sequences: plan.ranks[owner]
            .sequences
            .iter()
            .map(|span| SequenceCompletion { logprobs: Vec::new(), accepted: Vec::new(), draft: None,
                request: span.request,
                slot: span.slot,
                positions: span.positions.clone(),
                sampled_token: span.sample.then_some(7),
            })
            .collect(),
    }
}

fn finish(pool: &mut PagedKv, planner: &mut ProScheduler, plan: &RankLocalStepPlan) {
    pool.mark_dispatched(plan.id).unwrap();
    planner.mark_dispatched(plan.id).unwrap();
    let acks = std::array::from_fn(|owner| completion(plan, owner));
    let owner = pool.config.owner;
    pool.validate_drained(&acks[owner]).unwrap();
    let events = planner.complete_step(plan.id, &acks).unwrap();
    pool.commit_drained(&acks[owner]).unwrap();
    for event in events {
        if let Some(slot) = event
            .slot
            .filter(|slot| slot.owner == owner && event.finish.is_some())
        {
            pool.retire(event.request, slot).unwrap();
        }
    }
}

#[test]
fn c256_prefill_and_decode_keep_distinct_bounded_pages() {
    let config = geometry(0, SLOTS, CONTEXT, CHUNK);
    let budget = PageCounts {
        swa: 128,
        c4: 1152,
        c128: 1152,
    };
    assert_eq!(config.page_budget(), Ok(budget));
    let mut pool = PagedKv::new(config).unwrap();
    let mut planner = scheduler(config);
    for (kind, page_tokens, stride) in [
        (CachePool::Swa, 256, 149_760),
        (CachePool::C4, 64, 37_440),
        (CachePool::C128, 2, 1_728),
    ] {
        let layout = pool.layout(kind);
        assert_eq!(
            (layout.page_tokens, layout.page_stride_bytes),
            (page_tokens, stride)
        );
    }
    for owner in 0..DP_OWNERS {
        for slot in 0..SLOTS {
            let output = if (owner, slot) == (0, 0) { 129 } else { 1024 };
            planner.submit(owner, vec![9; CHUNK], output).unwrap();
        }
    }
    let mut retained_swa = HashSet::new();
    let mut retained_c4 = HashSet::new();
    let mut retained_c128 = HashSet::new();
    for slot in 0..SLOTS {
        let plan = planner
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        assert_eq!(plan.global_token_offsets[DP_OWNERS], DP_OWNERS * CHUNK);
        let span = &plan.ranks[0].sequences[0];
        assert_eq!(span.slot.index, slot);
        pool.prepare(&plan).unwrap();
        let pages = pool.span_pages(plan.id, span.request, span.slot).unwrap();
        let swa_rows: HashSet<_> = pages
            .writes(CachePool::Swa)
            .map(|row| pages.row_id(CachePool::Swa, row).unwrap())
            .collect();
        assert_eq!(swa_rows.len(), CHUNK);
        assert!(swa_rows.is_disjoint(&retained_swa));
        retained_swa.extend(pages.swa_window(CHUNK - 1).unwrap());
        for (kind, expected_rows, retained) in [
            (CachePool::C4, CHUNK / 4, &mut retained_c4),
            (CachePool::C128, CHUNK / 128, &mut retained_c128),
        ] {
            let writes = pages.writes(kind);
            assert_eq!(writes, 0..expected_rows);
            for row in writes {
                assert!(retained.insert(pages.row_id(kind, row).unwrap()));
            }
        }
        finish(&mut pool, &mut planner, &plan);
        assert_eq!(pool.available().swa, budget.swa - slot - 1);
    }
    assert_eq!(
        pool.available(),
        PageCounts {
            swa: 96,
            c4: 128,
            c128: 128
        }
    );

    let mut old = None;
    for position in CHUNK..CHUNK + 128 {
        let plan = planner
            .prepare_rank_local_step([false; DP_OWNERS])
            .unwrap()
            .unwrap();
        assert_eq!(plan.global_token_offsets[DP_OWNERS], 256);
        pool.prepare(&plan).unwrap();
        let span = &plan.ranks[0].sequences[0];
        old = Some((span.request, span.slot));
        let pages = pool.span_pages(plan.id, span.request, span.slot).unwrap();
        assert_eq!(pages.swa_window(position).unwrap().len(), SWA_WINDOW);
        assert_eq!(pages.writes(CachePool::Swa), position..position + 1);
        assert_eq!(
            pages.writes(CachePool::C4),
            position / 4..(position + 1) / 4
        );
        assert_eq!(
            pages.writes(CachePool::C128),
            position / 128..(position + 1) / 128
        );
        if position == CHUNK {
            let mut windows = HashSet::new();
            for span in &plan.ranks[0].sequences {
                let pages = pool.span_pages(plan.id, span.request, span.slot).unwrap();
                for row in pages.swa_window(position).unwrap() {
                    assert!(windows.insert(row));
                }
            }
            assert_eq!(pool.available().swa, 64);
            assert_eq!(
                pages.row_id(CachePool::C4, CHUNK / 4),
                Err(PagedKvError::UnmappedRow)
            );
        }
        finish(&mut pool, &mut planner, &plan);
    }
    // The old SWA page per request was reclaimed at the aligned frontier;
    // slot 0's finish additionally returned its latest SWA and compressed pages.
    assert_eq!(
        pool.available(),
        PageCounts {
            swa: 97,
            c4: 129,
            c128: 129
        }
    );
    let (old_request, old_slot) = old.unwrap();
    assert_eq!(
        pool.retire(old_request, old_slot),
        Err(PagedKvError::SlotIdentity)
    );
    let replacement = planner.submit(0, vec![13; CHUNK], 2).unwrap();
    let refill = planner
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    pool.prepare(&refill).unwrap();
    let span = &refill.ranks[0].sequences[0];
    assert_eq!(span.request, replacement);
    assert_eq!(span.slot.index, old_slot.index);
    assert_eq!(span.slot.generation, old_slot.generation + 1);
    assert!(matches!(
        pool.span_pages(refill.id, old_request, old_slot),
        Err(PagedKvError::SlotIdentity)
    ));
    let pages = pool.span_pages(refill.id, span.request, span.slot).unwrap();
    assert_eq!(pages.writes(CachePool::C4), 0..CHUNK / 4);
    finish(&mut pool, &mut planner, &refill);
    assert_eq!(
        pool.retire(old_request, old_slot),
        Err(PagedKvError::SlotIdentity)
    );
}

#[test]
fn b32_resume_reuses_committed_pages_after_a_mixed_slot_generation() {
    use crate::pro_schedule::RankLocalMode;

    const OWNER: usize = 0;
    let config = geometry(OWNER, SLOTS, 9472, CHUNK);
    let mut pool = PagedKv::new(config).unwrap();
    let mut planner = scheduler(config);
    for owner in 0..DP_OWNERS {
        for slot in 0..SLOTS {
            let limit = if (owner, slot) == (OWNER, 0) { 2 } else { 1024 };
            planner.submit(owner, vec![9; CHUNK], limit).unwrap();
        }
    }
    for _ in 0..SLOTS {
        let prefill = planner
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        pool.prepare(&prefill).unwrap();
        assert!(matches!(
            pool.b32_decode_rows(prefill.id),
            Err(PagedKvError::InvalidSpan)
        ));
        finish(&mut pool, &mut planner, &prefill);
    }
    let first = planner
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert!(first.full_decode_b32(config.max_context));
    pool.prepare(&first).unwrap();
    let (old_request, old_slot, first_tail) = {
        let (old, map) = pool.b32_decode_rows(first.id).unwrap().next().unwrap();
        let tail = map
            .b32_compression_resume_rows(CachePool::C4)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            tail.iter().map(|r| r.position).collect::<Vec<_>>(),
            (8188..8192).collect::<Vec<_>>()
        );
        assert_eq!(
            map.b32_compression_resume_rows(CachePool::C128)
                .unwrap()
                .len(),
            0
        );
        let completed_c4 = map.b32_compression_commit_rows(CachePool::C4).unwrap()
            .collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(&completed_c4[..4], &tail);
        let c4_row = completed_c4[4];
        assert_eq!(c4_row.position, 8192);
        assert_eq!(c4_row.ring_row, map.row_id(CachePool::Swa, 8192).unwrap() as usize / 256 * B32_C4_RING
            + 8192 % B32_C4_RING);
        assert_eq!(
            map.b32_compression_commit_rows(CachePool::C128).unwrap()
                .collect::<Result<Vec<_>>>().unwrap(),
            [CompressionResumeRow { position: 8192, ring_row: 0 }],
        );
        assert!(map.b32_compression_commit_rows(CachePool::Swa).is_err());
        (old.request, old.slot, tail)
    };
    finish(&mut pool, &mut planner, &first);

    // Reuse the retired slot during another owner's live decode, then resume
    // exactly B32 at different positions on the old and replacement rows.
    let replacement = planner.submit(OWNER, vec![13; CHUNK], 1024).unwrap();
    let mut prefill = [false; DP_OWNERS];
    prefill[OWNER] = true;
    let mixed = planner.prepare_rank_local_step(prefill).unwrap().unwrap();
    assert_eq!(mixed.mode, RankLocalMode::Mixed);
    pool.prepare(&mixed).unwrap();
    let new = &mixed.ranks[OWNER].sequences[0];
    assert_eq!(new.request, replacement);
    assert_eq!(new.slot.index, old_slot.index);
    assert_eq!(new.slot.generation, old_slot.generation + 1);
    assert!(matches!(
        pool.b32_decode_rows(mixed.id),
        Err(PagedKvError::InvalidSpan)
    ));
    assert!(matches!(
        pool.span_pages(mixed.id, old_request, old_slot),
        Err(PagedKvError::SlotIdentity)
    ));
    finish(&mut pool, &mut planner, &mixed);

    let resumed = planner
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert!(resumed.full_decode_b32(config.max_context));
    pool.prepare(&resumed).unwrap();
    let snapshot = |pool: &PagedKv| {
        pool.b32_decode_rows(resumed.id)
            .unwrap()
            .map(|(span, map)| {
                let c4 = map
                    .b32_compression_resume_rows(CachePool::C4)
                    .unwrap()
                    .collect::<Result<Vec<_>>>()
                    .unwrap();
                let c128 = map
                    .b32_compression_resume_rows(CachePool::C128)
                    .unwrap()
                    .collect::<Result<Vec<_>>>()
                    .unwrap();
                let mut c4_pages = [-1; 37];
                assert_eq!(
                    map.copy_c4_index_table(&mut c4_pages).unwrap() as usize,
                    span.positions.end / 4
                );
                (
                    span.request,
                    span.slot,
                    span.positions.clone(),
                    c4,
                    c128,
                    c4_pages,
                )
            })
            .collect::<Vec<_>>()
    };
    let vote = snapshot(&pool);
    pool.mark_dispatched(resumed.id).unwrap();
    assert_eq!(snapshot(&pool), vote);
    assert_eq!(vote[0].0, replacement);
    assert_eq!(vote[0].1, new.slot);
    assert_eq!(vote[0].2, 8192..8193);
    assert_eq!(vote[0].3.len(), first_tail.len());
    assert!(vote[0].4.is_empty());
    assert_eq!(vote[1].2, 8193..8194);
    assert_eq!(
        vote[1].3.iter().map(|r| r.position).collect::<Vec<_>>(),
        (8188..8193).collect::<Vec<_>>()
    );
    assert_eq!(
        vote[1].4,
        [CompressionResumeRow {
            position: 8192,
            ring_row: B32_C128_RING + 8192 % B32_C128_RING
        }]
    );
    let mut c4_targets = HashSet::new();
    assert!(vote
        .iter()
        .flat_map(|row| &row.3)
        .all(|row| c4_targets.insert(row.ring_row)));
    assert!(matches!(
        pool.b32_decode_rows(first.id),
        Err(PagedKvError::WrongStep)
    ));
}

#[test]
fn exhausted_reservation_is_atomic_and_dispatched_pages_cannot_be_discarded() {
    let config = geometry(0, 2, 512, 512);
    let capacity = PageCounts {
        swa: 2,
        c4: 1,
        c128: 2,
    };
    let mut pool = PagedKv::with_capacity(config, capacity).unwrap();
    let mut planner = scheduler(config);
    let first = planner.submit(0, vec![2; 256], 1).unwrap();
    let second = planner.submit(0, vec![3; 256], 1).unwrap();
    let attempt = planner
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    assert_eq!(
        pool.prepare(&attempt),
        Err(PagedKvError::Exhausted(CachePool::C4))
    );
    assert_eq!(pool.available(), capacity);
    planner.abandon_prepared(attempt.id).unwrap();
    planner.cancel(second).unwrap();

    let attempt = planner
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    let slot = attempt.ranks[0].sequences[0].slot;
    pool.prepare(&attempt).unwrap();
    let row = pool
        .span_pages(attempt.id, first, slot)
        .unwrap()
        .row_id(CachePool::Swa, 0)
        .unwrap();
    pool.discard_prepared(attempt.id).unwrap();
    assert_eq!(pool.available(), capacity);
    planner.abandon_prepared(attempt.id).unwrap();
    assert_eq!(pool.prepare(&attempt), Err(PagedKvError::WrongStep));

    let retry = planner
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    pool.prepare(&retry).unwrap();
    assert_eq!(
        pool.span_pages(retry.id, first, slot)
            .unwrap()
            .row_id(CachePool::Swa, 0),
        Ok(row)
    );
    let mut done = completion(&retry, 0);
    assert_eq!(pool.commit_drained(&done), Err(PagedKvError::NotDispatched));
    pool.mark_dispatched(retry.id).unwrap();
    assert_eq!(
        pool.discard_prepared(retry.id),
        Err(PagedKvError::AlreadyDispatched)
    );
    assert_eq!(pool.retire(first, slot), Err(PagedKvError::InFlight));
    done.sequences[0].slot.generation += 1;
    let held = pool.available();
    assert_eq!(
        pool.commit_drained(&done),
        Err(PagedKvError::InvalidCompletion)
    );
    assert_eq!(pool.available(), held);
    done.sequences[0].slot = slot;
    planner.mark_dispatched(retry.id).unwrap();
    let acks = std::array::from_fn(|owner| completion(&retry, owner));
    planner.complete_step(retry.id, &acks).unwrap();
    pool.commit_drained(&done).unwrap();
    pool.retire(first, slot).unwrap();
    assert_eq!(pool.available(), capacity);
}

#[test]
fn partial_prefill_preserves_the_live_window_and_idle_owner_pages() {
    let config = geometry(1, 1, 640, 300);
    let mut active = PagedKv::new(config).unwrap();
    let mut idle = PagedKv::new(geometry(0, 1, 640, 300)).unwrap();
    let idle_pages = idle.available();
    let mut planner = scheduler(config);
    planner.submit(1, vec![2; 512], 2).unwrap();
    let prefill = planner
        .prepare_rank_local_step([true; DP_OWNERS])
        .unwrap()
        .unwrap();
    active.prepare(&prefill).unwrap();
    idle.prepare(&prefill).unwrap();
    let span = &prefill.ranks[1].sequences[0];
    let pages = active
        .span_pages(prefill.id, span.request, span.slot)
        .unwrap();
    let tail = pages.row_id(CachePool::Swa, 299).unwrap();
    assert_eq!(pages.writes(CachePool::Swa), 0..300);
    assert_eq!(pages.writes(CachePool::C4), 0..75);
    let mut c4_index_table = [-2; 4];
    assert_eq!(pages.copy_c4_index_table(&mut c4_index_table).unwrap(), 75);
    for logical in [0, 63, 64, 74] {
        assert_eq!(c4_index_table[logical / 64] * 64 + (logical % 64) as i32,
                   pages.row_id(CachePool::C4, logical).unwrap());
    }
    assert_eq!(&c4_index_table[2..], &[-1, -1]);
    let mut short = [77; 1];
    assert_eq!(pages.copy_c4_index_table(&mut short), Err(PagedKvError::Geometry));
    assert_eq!(short, [77]);
    assert_eq!(pages.writes(CachePool::C128), 0..2);
    idle.mark_dispatched(prefill.id).unwrap();
    assert_eq!(
        idle.validate_drained(&completion(&prefill, 1)),
        Err(PagedKvError::InvalidCompletion)
    );
    idle.commit_drained(&completion(&prefill, 0)).unwrap();
    assert_eq!(idle.available(), idle_pages);
    finish(&mut active, &mut planner, &prefill);

    let continuation = planner
        .prepare_rank_local_step([false; DP_OWNERS])
        .unwrap()
        .unwrap();
    active.prepare(&continuation).unwrap();
    let pages = active
        .span_pages(continuation.id, span.request, span.slot)
        .unwrap();
    assert_eq!(pages.writes(CachePool::Swa), 300..512);
    assert_eq!(pages.row_id(CachePool::Swa, 299), Ok(tail));
    assert_eq!(
        pages.row_id(CachePool::Swa, 172),
        Err(PagedKvError::UnmappedRow)
    );
    assert_eq!(pages.writes(CachePool::C4), 75..128);
    let previous = c4_index_table;
    assert_eq!(pages.copy_c4_index_table(&mut c4_index_table).unwrap(), 128);
    assert_eq!(c4_index_table, previous);
    assert_eq!(pages.writes(CachePool::C128), 2..4);
    finish(&mut active, &mut planner, &continuation);
    assert_eq!(
        active.available().swa,
        config.page_budget().unwrap().swa - 1
    );
}

#[test]
fn resident_decode_graph_tables_match_eager_rows_across_page_reuse() {
    let config = geometry(0, 2, 1024, 256);
    let mut pool = PagedKv::new(config).unwrap();
    let mut planner = scheduler(config);
    for _ in 0..2 {
        planner.submit(0, vec![9; 256], 140).unwrap();
    }
    for _ in 0..2 {
        let plan = planner
            .prepare_rank_local_step([true; DP_OWNERS])
            .unwrap()
            .unwrap();
        pool.prepare(&plan).unwrap();
        let span = &plan.ranks[0].sequences[0];
        let pages = pool.span_pages(plan.id, span.request, span.slot).unwrap();
        assert_eq!(
            pages.copy_decode_graph_metadata(&mut [99; 4], &mut [99; 4]),
            Err(PagedKvError::InvalidSpan)
        );
        finish(&mut pool, &mut planner, &plan);
    }
    for position in 256..388 {
        let plan = planner
            .prepare_rank_local_step([false; DP_OWNERS])
            .unwrap()
            .unwrap();
        pool.prepare(&plan).unwrap();
        assert_eq!(plan.ranks[0].sequences.len(), 2);
        for span in &plan.ranks[0].sequences {
            assert_eq!(span.positions, position..position + 1);
            let pages = pool.span_pages(plan.id, span.request, span.slot).unwrap();
            let mut swa = [99; 4];
            let mut c128 = [99; 4];
            pages.copy_decode_graph_metadata(&mut swa, &mut c128).unwrap();
            let first = position + 1 - SWA_WINDOW;
            assert_eq!(swa[0..2], [position as i32, (first / FULL_PAGE_TOKENS) as i32]);
            let expected = pages.swa_window(position).unwrap();
            for (logical, physical) in (first..=position).rev().zip(expected) {
                let page = swa[2 + logical / FULL_PAGE_TOKENS - swa[1] as usize];
                assert_eq!(physical, page * 256 + (logical % 256) as i32);
            }
            if first / 256 == position / 256 {
                assert_eq!(swa[3], -1);
            }
            let live = (position + 1) / 128;
            for logical in 0..live {
                let expected = c128[logical / 2] * 2 + (logical % 2) as i32;
                assert_eq!(pages.row_id(CachePool::C128, logical), Ok(expected));
            }
            assert!(c128[live.div_ceil(2)..].iter().all(|&page| page == -1));
            if position == 383 {
                let mut short = [99; 1];
                assert_eq!(
                    pages.copy_decode_graph_metadata(&mut swa, &mut short),
                    Err(PagedKvError::Geometry)
                );
                assert_eq!(short, [99; 1]);
            }
        }
        finish(&mut pool, &mut planner, &plan);
    }
}

// ---------------------------------------------------------------------------
// Form B: pages borrowed from and handed to a prefix-cache tree.

fn rid(ordinal: u64) -> RequestId {
    RequestId { epoch: EPOCH, ordinal }
}

fn sid(index: usize, generation: u64) -> SlotId {
    SlotId { owner: 0, index, generation }
}

fn run(pool: &mut PagedKv, ordinal: u64, phase: Phase, spans: &[(RequestId, SlotId, Range<usize>)]) {
    let mut next = 0;
    let spans: Vec<SequenceSpan> = spans
        .iter()
        .map(|(request, slot, positions)| {
            let rows = if phase == Phase::Decode { 1 } else { positions.len() };
            let span = SequenceSpan {
                request: *request,
                slot: *slot,
                tokens: next..next + rows,
                positions: positions.clone(),
                sample: true,
            };
            next += rows;
            span
        })
        .collect();
    let id = StepId { epoch: EPOCH, ordinal };
    pool.prepare_owner(id, Some(phase), &spans, next).unwrap();
    pool.mark_dispatched(id).unwrap();
    let done = RankCompletion {
        step: id,
        owner: pool.config.owner,
        sequences: spans
            .iter()
            .map(|span| SequenceCompletion {
                logprobs: Vec::new(),
                accepted: Vec::new(),
                draft: None,
                request: span.request,
                slot: span.slot,
                positions: span.positions.clone(),
                sampled_token: Some(7),
            })
            .collect(),
    };
    pool.commit_drained(&done).unwrap();
}

/// Serve `request` in `slot` from `start` (0, or an adopted prefix) to
/// `end`: one prefill to `prompt`, then one-row decode steps.
fn serve(pool: &mut PagedKv, ordinal: &mut u64, request: RequestId, slot: SlotId, start: usize, prompt: usize, end: usize) {
    *ordinal += 1;
    run(pool, *ordinal, Phase::Prefill, &[(request, slot, start..prompt)]);
    for position in prompt..end {
        *ordinal += 1;
        run(pool, *ordinal, Phase::Decode, &[(request, slot, position..position + 1)]);
    }
}

fn cached_geometry() -> Config {
    geometry(0, 4, 4096, 2048)
}

#[test]
fn prefix_cache_off_keeps_the_window_rule_and_on_keeps_one_more_swa_page() {
    let mut plain = PagedKv::new(cached_geometry()).unwrap();
    let mut cached = PagedKv::new(cached_geometry()).unwrap().with_prefix_cache().unwrap();
    assert_eq!(cached.layout(CachePool::Swa).pages, plain.layout(CachePool::Swa).pages, "the pool keeps its size");
    let (mut a, mut b) = (0, 0);
    serve(&mut plain, &mut a, rid(1), sid(0, 1), 0, 1024, 1100);
    serve(&mut cached, &mut b, rid(1), sid(0, 1), 0, 1024, 1100);
    let book = |pool: &PagedKv, kind: CachePool| pool.slots[0].live.as_ref().unwrap().books[kind as usize].clone();
    for kind in [CachePool::C4, CachePool::C128] {
        assert_eq!((book(&plain, kind).first, book(&plain, kind).pages), (book(&cached, kind).first, book(&cached, kind).pages));
    }
    // cursor 1100: the window rule keeps logical page (1100 - 128) / 256 = 3
    // onward; SGLang's keeps floor256(1100 - 1 - 256) / 256 = 3 as well.
    assert_eq!(book(&plain, CachePool::Swa).first, 3);
    assert_eq!(book(&cached, CachePool::Swa).first, 3);
    // The rules part on [256k + 128, 256k + 257): at cursor 1200 the window
    // rule keeps (1200 - 128) / 256 = 4 onward, SGLang's (1200 - 257) / 256 = 3.
    serve(&mut plain, &mut a, rid(2), sid(1, 1), 0, 1200, 1200);
    serve(&mut cached, &mut b, rid(2), sid(1, 1), 0, 1200, 1200);
    let swa = |pool: &PagedKv| pool.slots[1].live.as_ref().unwrap().books[CachePool::Swa as usize].first;
    assert_eq!((swa(&plain), swa(&cached)), (4, 3));
}

#[test]
fn an_adopted_prefix_is_read_only_and_stays_with_the_tree() {
    let mut pool = PagedKv::new(cached_geometry()).unwrap().with_prefix_cache().unwrap();
    let mut ordinal = 0;
    serve(&mut pool, &mut ordinal, rid(1), sid(0, 1), 0, 1024, 1100);
    let first = pool.retire_to_tree(rid(1), sid(0, 1)).unwrap();
    assert_eq!((first.cursor, first.full.len(), first.tree_full), (1100, 5, 0));
    assert_eq!((first.swa_first, first.swa.len(), first.tree_swa), (3, 2, 0));
    // The tree keeps the 256-aligned prefix (four Full pages and the SWA page
    // holding positions 768..1023) and gives back the unaligned tail.
    pool.absorb_tree_frees([TreePage::Full(first.full[4]), TreePage::Swa(first.swa[1])]).unwrap();
    assert_eq!(
        pool.absorb_tree_frees([TreePage::Full(first.full[4])]),
        Err(PagedKvError::Geometry),
        "a page the pool already holds is a double free"
    );
    let prefix = AdoptedPrefix { length: 1024, full: first.full[..4].to_vec(), swa_first: 3, swa: vec![first.swa[0]] };

    // Negative cases: a misaligned or short prefix, a live request, an old generation.
    for bad in [
        AdoptedPrefix { length: 1000, ..prefix.clone() },
        AdoptedPrefix { full: first.full[..3].to_vec(), ..prefix.clone() },
        AdoptedPrefix { swa_first: 2, ..prefix.clone() },
    ] {
        assert_eq!(pool.adopt(rid(2), sid(1, 1), &bad), Err(PagedKvError::InvalidSpan));
    }
    assert_eq!(pool.adopt(rid(2), sid(0, 1), &prefix), Err(PagedKvError::SlotIdentity));
    pool.adopt(rid(2), sid(1, 1), &prefix).unwrap();
    assert_eq!(pool.adopt(rid(2), sid(2, 1), &prefix), Err(PagedKvError::SlotIdentity));

    // Only a prefill from the adopted cursor is accepted.
    let wrong = SequenceSpan { request: rid(2), slot: sid(1, 1), tokens: 0..10, positions: 0..10, sample: true };
    let step = StepId { epoch: EPOCH, ordinal: ordinal + 1 };
    assert_eq!(pool.prepare_owner(step, Some(Phase::Prefill), &[wrong], 10), Err(PagedKvError::SlotIdentity));
    let from_hit = SequenceSpan { request: rid(2), slot: sid(1, 1), tokens: 0..476, positions: 1024..1500, sample: true };
    pool.prepare_owner(step, Some(Phase::Prefill), &[from_hit], 476).unwrap();
    let added = &pool.pending.as_ref().unwrap().spans[0].added;
    for (kind, first_logical) in [(CachePool::Swa, 4), (CachePool::C4, 4), (CachePool::C128, 4)] {
        let book = &added[kind as usize];
        assert_eq!(book.first, first_logical, "{kind:?}: writes start after the adopted pages");
        assert!(book.pages.iter().all(|page| !prefix.full.contains(page) || kind == CachePool::Swa));
        assert!(kind != CachePool::Swa || !book.pages.contains(&prefix.swa[0]));
    }
    pool.discard_prepared(step).unwrap();
    ordinal += 1;
    serve(&mut pool, &mut ordinal, rid(2), sid(1, 1), 1024, 1500, 1520);

    // The window release and a plain retire skip the tree's pages.
    assert!(!pool.pools[CachePool::Swa as usize].free.contains(&prefix.swa[0]));
    pool.retire(rid(2), sid(1, 1)).unwrap();
    for page in &prefix.full {
        assert!(!pool.pools[CachePool::C4 as usize].free.contains(page));
        assert!(!pool.pools[CachePool::C128 as usize].free.contains(page));
    }
    assert!(!pool.pools[CachePool::Swa as usize].free.contains(&prefix.swa[0]));
}

#[test]
fn adopt_and_tree_pages_need_the_prefix_cache() {
    let mut pool = PagedKv::new(cached_geometry()).unwrap();
    let prefix = AdoptedPrefix { length: 256, full: vec![0], swa_first: 0, swa: vec![0] };
    assert_eq!(pool.adopt(rid(1), sid(0, 1), &prefix), Err(PagedKvError::Geometry));
    assert_eq!(pool.absorb_tree_frees([TreePage::Swa(0)]), Err(PagedKvError::Geometry));
    let padded = PagedKv::new(geometry(0, MAX_PLANNER_SLOTS_PER_OWNER, 9472, 8192)).unwrap().with_b32_padding().unwrap();
    assert!(padded.with_prefix_cache().is_ok(), "the cache leaves the pool and its sentinel as they are");
}

/// Every page is in exactly one place: the free list, a request's private
/// pages, or the tree. Random admissions (with and without a hit), serving,
/// finishes into the tree and tree evictions.
#[test]
fn every_page_has_exactly_one_owner_through_hits_finishes_and_evictions() {
    let config = cached_geometry();
    let mut pool = PagedKv::new(config).unwrap().with_prefix_cache().unwrap();
    // The simulated tree: whole-page prefixes it holds (Full pages, and the
    // live SWA page of each boundary), keyed by the Full page list.
    let mut tree: Vec<(Vec<u32>, u32)> = Vec::new();
    let mut seed = 0x9e37_79b9_u64;
    let mut rnd = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let mut ordinal = 0;
    let mut generation = [0u64; 4];
    let mut next_request = 1;
    let (mut hits, mut finishes_into_tree) = (0, 0);
    let check = |pool: &PagedKv, tree: &[(Vec<u32>, u32)]| {
        for kind in POOLS {
            let mut seen = HashSet::new();
            let index = kind as usize;
            for &page in &pool.pools[index].free {
                assert!(seen.insert(page), "{kind:?} {page} twice");
            }
            for slot in &pool.slots {
                if let Some(live) = &slot.live {
                    let book = &live.books[index];
                    for (offset, &page) in book.pages.iter().enumerate() {
                        if book.first + offset >= live.tree[index] {
                            assert!(seen.insert(page), "{kind:?} {page} twice");
                        }
                    }
                    if let (CachePool::Swa, Some((_, page))) = (kind, live.pinned) {
                        assert!(seen.insert(page), "{kind:?} pinned {page} twice");
                    }
                }
            }
            // Entries made from a hit share their parent's Full pages.
            let tree_full: HashSet<u32> = tree.iter().flat_map(|(full, _)| full.iter().copied()).collect();
            if kind == CachePool::Swa {
                for (_, swa) in tree {
                    assert!(seen.insert(*swa), "{kind:?} {swa} twice");
                }
            } else {
                for page in tree_full {
                    assert!(seen.insert(page), "{kind:?} {page} twice");
                }
            }
            assert_eq!(seen.len(), pool.pools[index].layout.pages as usize, "{kind:?}: a page has no owner");
        }
    };
    for _round in 0..60 {
        let slot = rnd(4) as usize;
        if pool.slots[slot].live.is_some() {
            continue;
        }
        // evict_for_alloc: make room for the largest request before admission.
        while !tree.is_empty()
            && (pool.pools[CachePool::C4 as usize].free.len() < 17 || pool.pools[CachePool::Swa as usize].free.len() < 12)
        {
            let (full, swa) = tree.remove(0);
            let shared: HashSet<u32> = tree.iter().flat_map(|(f, _)| f.clone()).collect();
            let mut back: Vec<TreePage> = full.into_iter().filter(|p| !shared.contains(p)).map(TreePage::Full).collect();
            back.push(TreePage::Swa(swa));
            pool.absorb_tree_frees(back).unwrap();
        }
        let request = rid(next_request);
        next_request += 1;
        generation[slot] += 1;
        let slot_id = sid(slot, generation[slot]);
        // Admission: hit a tree entry that no live request borrows, or start cold.
        let locked: HashSet<u32> = pool.slots.iter().filter_map(|s| s.live.as_ref())
            .flat_map(|live| live.books[CachePool::C4 as usize].pages[..live.tree[CachePool::C4 as usize]].to_vec())
            .collect();
        let start = if !tree.is_empty() && rnd(3) != 0 {
            let (full, swa) = tree[rnd(tree.len() as u64) as usize].clone();
            let length = full.len() * FULL_PAGE_TOKENS;
            pool.adopt(request, slot_id, &AdoptedPrefix { length, full, swa_first: length / FULL_PAGE_TOKENS - 1, swa: vec![swa] }).unwrap();
            hits += 1;
            length
        } else {
            0
        };
        let prompt = start + 1 + rnd(1500) as usize;
        let end = prompt + rnd(300) as usize;
        if end >= config.max_context || prompt - start > config.prefill_tokens_per_owner {
            if start > 0 {
                pool.retire(request, slot_id).unwrap();
            }
            continue;
        }
        serve(&mut pool, &mut ordinal, request, slot_id, start, prompt, end);
        check(&pool, &tree);
        // Finish into the tree: keep the aligned prefix with its boundary SWA
        // page when that page is still live; give everything else back.
        let retired = pool.retire_to_tree(request, slot_id).unwrap();
        let aligned = retired.cursor / FULL_PAGE_TOKENS;
        let boundary = aligned.checked_sub(1).filter(|&page| page >= retired.swa_first && page >= retired.tree_swa);
        let mut frees = Vec::new();
        for (index, &page) in retired.swa.iter().enumerate() {
            let logical = retired.swa_first + index;
            if logical >= retired.tree_swa && Some(logical) != boundary {
                frees.push(TreePage::Swa(page));
            }
        }
        match boundary {
            Some(page) if aligned > retired.tree_full => {
                for &full in &retired.full[aligned..] {
                    frees.push(TreePage::Full(full));
                }
                tree.push((retired.full[..aligned].to_vec(), retired.swa[page - retired.swa_first]));
                finishes_into_tree += 1;
            }
            _ => {
                for &full in &retired.full[retired.tree_full..] {
                    frees.push(TreePage::Full(full));
                }
                if let Some(page) = boundary {
                    frees.push(TreePage::Swa(retired.swa[page - retired.swa_first]));
                }
            }
        }
        pool.absorb_tree_frees(frees).unwrap();
        // Evict one unlocked entry now and then: its pages that no other
        // entry shares go back (entries made from a hit share a prefix).
        if !tree.is_empty() && rnd(2) == 0 {
            let victim = rnd(tree.len() as u64) as usize;
            if !tree[victim].0.iter().any(|page| locked.contains(page)) {
                let (full, swa) = tree.remove(victim);
                let shared: HashSet<u32> = tree.iter().flat_map(|(f, _)| f.clone()).collect();
                let mut back: Vec<TreePage> = full.into_iter().filter(|p| !shared.contains(p)).map(TreePage::Full).collect();
                back.push(TreePage::Swa(swa));
                pool.absorb_tree_frees(back).unwrap();
            }
        }
        check(&pool, &tree);
    }
    assert!(hits >= 10 && finishes_into_tree >= 10, "hits {hits}, finishes into the tree {finishes_into_tree}");
}

#[test]
fn page_scoped_steps_mark_the_boundaries_they_commit_past() {
    // A full 8192-row prefill hands only its last four rows to the ring.
    assert_eq!(PagedKv::page_scoped_pages(0, 8192), vec![31]);
    assert_eq!(PagedKv::page_scoped_pages(0, 1000), vec![0, 1, 2]);
    assert_eq!(PagedKv::page_scoped_pages(768, 1100), vec![3]);
    assert_eq!(PagedKv::page_scoped_pages(1023, 1024), vec![3]);
    assert!(PagedKv::page_scoped_pages(1024, 1100).is_empty());

    let mut pool = PagedKv::new(cached_geometry()).unwrap().with_prefix_cache().unwrap();
    // An unmarked step (an eager append nobody armed) leaves nothing.
    let span = |positions: Range<usize>| SequenceSpan {
        request: rid(1), slot: sid(0, 1), tokens: 0..positions.len(), positions, sample: true,
    };
    let commit = |pool: &mut PagedKv, ordinal: u64, positions: Range<usize>, scoped: bool| {
        let id = StepId { epoch: EPOCH, ordinal };
        let spans = [span(positions.clone())];
        pool.prepare_owner(id, Some(Phase::Prefill), &spans, positions.len()).unwrap();
        if scoped {
            pool.set_page_scoped(id).unwrap();
        }
        pool.mark_dispatched(id).unwrap();
        pool.commit_drained(&RankCompletion {
            step: id, owner: 0,
            sequences: vec![SequenceCompletion {
                logprobs: Vec::new(), accepted: Vec::new(), draft: None, request: rid(1), slot: sid(0, 1),
                positions, sampled_token: Some(7),
            }],
        }).unwrap();
    };
    commit(&mut pool, 1, 0..600, false);
    assert!(pool.slots[0].live.as_ref().unwrap().state_rows.is_empty());
    commit(&mut pool, 2, 600..1100, true);
    assert_eq!(pool.slots[0].live.as_ref().unwrap().state_rows, vec![2, 3]);
    assert_eq!(PagedKv::new(cached_geometry()).unwrap().set_page_scoped(StepId { epoch: EPOCH, ordinal: 1 }),
               Err(PagedKvError::Geometry), "only with the prefix cache");
}

#[test]
fn a_step_short_of_swa_pages_takes_back_the_extra_window_page() {
    let mut pool = PagedKv::new(cached_geometry()).unwrap().with_prefix_cache().unwrap();
    let mut ordinal = 0;
    // Cursor 1200: SGLang's rule keeps logical pages 3 and 4, the window only 4.
    serve(&mut pool, &mut ordinal, rid(1), sid(0, 1), 0, 1200, 1200);
    assert_eq!(pool.slots[0].live.as_ref().unwrap().books[CachePool::Swa as usize].first, 3);
    // A 512-token prefill needs two SWA pages; leave one free.
    let swa = &mut pool.pools[CachePool::Swa as usize].free;
    let stash: Vec<u32> = swa.drain(1..).collect();
    assert_eq!(pool.available().swa, 1);
    ordinal += 1;
    run(&mut pool, ordinal, Phase::Prefill, &[(rid(2), sid(1, 1), 0..512)]);
    assert_eq!(pool.extra_reclaims(), 1, "the extra page of request 1 went back");
    assert_eq!(pool.slots[0].live.as_ref().unwrap().books[CachePool::Swa as usize].first, 4);
    pool.pools[CachePool::Swa as usize].free.extend(stash);
    // Without the cache the same shortage stays an error.
    let mut plain = PagedKv::new(cached_geometry()).unwrap();
    let mut ordinal = 0;
    serve(&mut plain, &mut ordinal, rid(1), sid(0, 1), 0, 1200, 1200);
    let swa = &mut plain.pools[CachePool::Swa as usize].free;
    swa.truncate(1);
    let span = SequenceSpan { request: rid(2), slot: sid(1, 1), tokens: 0..512, positions: 0..512, sample: true };
    assert_eq!(plain.prepare_owner(StepId { epoch: EPOCH, ordinal: ordinal + 1 }, Some(Phase::Prefill), &[span], 512),
               Err(PagedKvError::Exhausted(CachePool::Swa)));
}

/// A refused lend (a C4 page with no C128 twin in the free list) hands back
/// the pages it had already taken: both free lists and SWA are as before,
/// C4 in its order.
#[test]
fn a_refused_lend_to_the_tree_returns_every_page_it_took() {
    let mut pool = PagedKv::new(geometry(0, 4, 4096, 2048)).unwrap().with_prefix_cache().unwrap();
    // The third page from the C4 top loses its C128 twin: two pages are lent
    // before the refusal.
    let c4 = &pool.pools[CachePool::C4 as usize].free;
    let missing = c4[c4.len() - 3];
    let c128 = &mut pool.pools[CachePool::C128 as usize].free;
    let at = c128.iter().position(|&page| page == missing).unwrap();
    c128.remove(at);
    let c4_before = pool.pools[CachePool::C4 as usize].free.clone();
    let c128_before = pool.pools[CachePool::C128 as usize].free.len();
    let swa_before = pool.pools[CachePool::Swa as usize].free.len();
    assert_eq!(pool.lend_to_tree(5, 2), Err(PagedKvError::Geometry));
    assert_eq!(pool.pools[CachePool::C4 as usize].free, c4_before);
    assert_eq!(pool.pools[CachePool::C128 as usize].free.len(), c128_before);
    assert_eq!(pool.pools[CachePool::Swa as usize].free.len(), swa_before);
    let mut c128_now = pool.pools[CachePool::C128 as usize].free.clone();
    c128_now.sort_unstable();
    c128_now.dedup();
    assert_eq!(c128_now.len(), c128_before, "no page twice in the C128 free list");
}

// Long geometry: the C4 / C128 long region after the short one.

fn short_geometry() -> Config {
    geometry(0, crate::pro_geometry::SHORT_SLOTS, crate::pro_geometry::SHORT_MAX_CONTEXT, CHUNK)
}

/// Prefill `request` in `slot` to `end` in chunks of `chunk` rows.
fn prefill_to(pool: &mut PagedKv, ordinal: &mut u64, request: RequestId, slot: SlotId, end: usize, chunk: usize) {
    let mut start = 0;
    while start < end {
        let stop = (start + chunk).min(end);
        *ordinal += 1;
        run(pool, *ordinal, Phase::Prefill, &[(request, slot, start..stop)]);
        start = stop;
    }
}

fn book(pool: &PagedKv, slot: usize, kind: CachePool) -> Vec<u32> {
    pool.slots[slot].live.as_ref().unwrap().books[kind as usize].pages.clone()
}

#[test]
fn a_long_region_needs_the_short_geometry_and_leaves_its_layouts() {
    assert_eq!(PagedKv::new(cached_geometry()).unwrap().with_long_region(8).err(), Some(PagedKvError::Geometry));
    let plain = PagedKv::new(short_geometry()).unwrap();
    let pool = PagedKv::new(short_geometry()).unwrap().with_long_region(300).unwrap();
    for kind in POOLS {
        assert_eq!(pool.layout(kind), plain.layout(kind), "the short region is today's");
        assert_eq!(pool.short_region_pages(kind), plain.layout(kind).pages as usize);
        assert_eq!(pool.available(), plain.available());
    }
    assert_eq!(pool.arena_layout(CachePool::C4).pages, 1184 + 300);
    assert_eq!(pool.arena_layout(CachePool::C128).pages, 1184 + 300);
    assert_eq!(pool.arena_layout(CachePool::Swa), plain.layout(CachePool::Swa), "SWA does not grow");
    assert_eq!((pool.long_pages(), pool.long_available()), (300, 300));
    assert_eq!(PagedKv::new(short_geometry()).unwrap().with_long_region(0).unwrap().long_pages(), 0);
}

#[test]
fn a_long_request_takes_its_first_37_book_pages_from_the_short_region() {
    let mut pool = PagedKv::new(short_geometry()).unwrap().with_long_region(200).unwrap();
    let mut ordinal = 0;
    let (request, slot) = (rid(1), sid(0, 1));
    prefill_to(&mut pool, &mut ordinal, request, slot, 20_480, 2048);
    ordinal += 1;
    run(&mut pool, ordinal, Phase::Decode, &[(request, slot, 20_480..20_481)]);
    let c4 = book(&pool, 0, CachePool::C4);
    assert_eq!(c4, book(&pool, 0, CachePool::C128), "C4 and C128 share page ids");
    assert_eq!(c4.len(), 81);
    assert!(c4[..37].iter().all(|&page| page < 1184), "short region first");
    assert!(c4[37..].iter().all(|&page| page >= 1184), "then the long region");
    assert_eq!(c4.iter().collect::<HashSet<_>>().len(), 81, "no page twice");
    assert_eq!(pool.long_available(), 200 - 44);
    assert_eq!(pool.available().c4, 1184 - 37);
    // A short request next to it never sees a long page.
    serve(&mut pool, &mut ordinal, rid(2), sid(1, 1), 0, 9000, 9472);
    assert!(book(&pool, 1, CachePool::C4).iter().all(|&page| page < 1184));
    pool.retire(request, slot).unwrap();
    pool.retire(rid(2), sid(1, 1)).unwrap();
    assert_eq!((pool.long_available(), pool.available().c4, pool.available().c128), (200, 1184, 1184));
}

#[test]
fn positions_past_the_short_context_need_a_long_region() {
    let span = |positions: Range<usize>| SequenceSpan {
        request: rid(1), slot: sid(0, 1), tokens: 0..positions.len(), positions, sample: true,
    };
    let mut plain = PagedKv::new(short_geometry()).unwrap();
    let step = StepId { epoch: EPOCH, ordinal: 1 };
    assert_eq!(plain.prepare_owner(step, Some(Phase::Prefill), &[span(8192..9473)], 1281), Err(PagedKvError::InvalidSpan));
    let mut long = PagedKv::new(short_geometry()).unwrap().with_long_region(4096).unwrap();
    let past = crate::pro_geometry::LONG_MAX_CONTEXT;
    assert_eq!(long.prepare_owner(step, Some(Phase::Decode), &[span(past..past + 1)], 1), Err(PagedKvError::InvalidSpan));
}

#[test]
fn an_exhausted_long_region_refuses_the_whole_step_and_discard_returns_its_pages() {
    let mut pool = PagedKv::new(short_geometry()).unwrap().with_long_region(10).unwrap();
    let mut ordinal = 0;
    prefill_to(&mut pool, &mut ordinal, rid(1), sid(0, 1), 8192, 8192);
    let free = (pool.available(), pool.long_available());
    // 8192..12288 needs pages 32..48: 5 short and 11 long, one more than the region has.
    let span = SequenceSpan { request: rid(1), slot: sid(0, 1), tokens: 0..4096, positions: 8192..12_288, sample: true };
    let step = StepId { epoch: EPOCH, ordinal: ordinal + 1 };
    assert_eq!(pool.prepare_owner(step, Some(Phase::Prefill), std::slice::from_ref(&span), 4096),
               Err(PagedKvError::Exhausted(CachePool::C4)));
    assert_eq!((pool.available(), pool.long_available()), free, "nothing taken");
    // Up to 12,032 (47 pages) fits: prepare, then discard, and every page is back.
    let fits = SequenceSpan { tokens: 0..3840, positions: 8192..12_032, ..span };
    pool.prepare_owner(step, Some(Phase::Prefill), std::slice::from_ref(&fits), 3840).unwrap();
    assert_eq!(pool.long_available(), 0);
    pool.discard_prepared(step).unwrap();
    assert_eq!((pool.available(), pool.long_available()), free);
}

/// Without the long prefix cache the tree gets a long request's short-region pages only (its
/// checkpoint view stops at the short context, its long pages go straight back at retirement);
/// with it, the tree gets the whole book and keeps the long pages until it frees them.
#[test]
fn the_tree_gets_a_long_requests_short_region_pages_unless_the_long_prefix_cache_is_on() {
    for long_tree in [false, true] {
        let pool = PagedKv::new(short_geometry()).unwrap().with_long_region(64).unwrap().with_prefix_cache().unwrap();
        let mut pool = if long_tree { pool.with_long_prefix_cache().unwrap() } else { pool };
        assert_eq!(pool.long_prefix_cache(), long_tree);
        let mut ordinal = 0;
        let (request, slot) = (rid(1), sid(0, 1));
        prefill_to(&mut pool, &mut ordinal, request, slot, 16_384, 8192);
        let (_, view, _) = pool.checkpoint_pages(request).unwrap().unwrap();
        assert_eq!(pool.long_available(), 64 - 27);
        let retired = pool.retire_to_tree(request, slot).unwrap();
        if long_tree {
            assert_eq!(view.full.len(), 64, "the checkpoint view is the whole book");
            assert!(view.full[..37].iter().all(|&page| page < 1184) && view.full[37..].iter().all(|&page| page >= 1184));
            assert_eq!(retired.full, view.full);
            assert_eq!(pool.long_available(), 64 - 27, "the tree holds the long pages");
            assert_eq!(pool.long_tree_pages(), 27);
        } else {
            assert_eq!(view.full.len(), 37, "the checkpoint view stops at the short context");
            assert!(view.full.iter().all(|&page| page < 1184));
            assert_eq!(retired.full.len(), 37);
            assert_eq!(pool.long_available(), 64, "long pages go straight back");
            assert_eq!(pool.long_tree_pages(), 0);
        }
        // The tree hands the pages back as it would for any request it does not insert.
        pool.absorb_tree_frees(retired.full.iter().map(|&page| TreePage::Full(page))).unwrap();
        assert_eq!((pool.available().c4, pool.available().c128, pool.long_available()), (1184, 1184, 64), "long_tree {long_tree}");
    }
}

#[test]
fn the_long_prefix_cache_needs_the_prefix_cache_and_a_long_region() {
    let long = || PagedKv::new(short_geometry()).unwrap().with_long_region(64).unwrap();
    assert_eq!(long().with_long_prefix_cache().err(), Some(PagedKvError::Geometry));
    let short = PagedKv::new(short_geometry()).unwrap().with_prefix_cache().unwrap();
    assert_eq!(short.with_long_prefix_cache().err(), Some(PagedKvError::Geometry));
    let cached = long().with_prefix_cache().unwrap();
    assert_eq!(cached.adopt_limit(), crate::pro_geometry::SHORT_MAX_CONTEXT);
    assert_eq!(cached.long_shortfall(&[]), 0);
    let tree = cached.with_long_prefix_cache().unwrap();
    assert_eq!(tree.adopt_limit(), crate::pro_geometry::LONG_MAX_CONTEXT);
    assert_eq!(tree.with_long_prefix_cache().err(), Some(PagedKvError::Geometry), "once");
}

/// The long prefix cache: a new slot adopts a long prefix (short-region pages for its first 37
/// book pages, long-region ones after, as written; any other order is refused) and grows into
/// the long region from its end. The long shortfall asks the tree for the room a resident's
/// next span and one live episode after it may take, never more than the tree's long pages.
#[test]
fn a_new_slot_adopts_a_long_prefix_and_the_long_shortfall_asks_the_tree_for_room() {
    let mut pool = PagedKv::new(short_geometry()).unwrap().with_long_region(64).unwrap()
        .with_prefix_cache().unwrap().with_long_prefix_cache().unwrap();
    let mut ordinal = 0;
    prefill_to(&mut pool, &mut ordinal, rid(1), sid(0, 1), 16_384, 8192);
    let first = pool.retire_to_tree(rid(1), sid(0, 1)).unwrap();
    assert_eq!((first.full.len(), first.swa_first, first.swa.len()), (64, 62, 2));
    assert_eq!((pool.long_available(), pool.long_tree_pages()), (37, 27));

    // A second long request in slot 2: 27 more long pages, 10 left.
    prefill_to(&mut pool, &mut ordinal, rid(3), sid(2, 1), 16_384, 8192);
    assert_eq!((pool.long_available(), pool.long_tree_pages()), (10, 27));
    let span = |request: RequestId, slot: SlotId, positions: Range<usize>| SequenceSpan {
        request, slot, tokens: 0..positions.len(), positions, sample: true,
    };
    // Its next 2,048 rows plus the margin and an episode reach 19,840 positions: 41 long pages,
    // 14 more than its 27; 4 short of the free 10, which the tree's 27 cover.
    assert_eq!(pool.long_shortfall(&[span(rid(3), sid(2, 1), 16_384..18_432)]), 4);
    // A cold span next to it asks for its own reach too (2,048 rows: none past the short region).
    assert_eq!(pool.long_shortfall(&[span(rid(3), sid(2, 1), 16_384..18_432), span(rid(4), sid(3, 1), 0..2048)]), 4);
    // The tree frees the end of its path: four long pages, and the shortfall is gone.
    pool.absorb_tree_frees(first.full[60..].iter().rev().map(|&page| TreePage::Full(page))).unwrap();
    assert_eq!((pool.long_available(), pool.long_tree_pages()), (14, 23));
    assert_eq!(pool.long_shortfall(&[span(rid(3), sid(2, 1), 16_384..18_432)]), 0);
    // More than the tree holds is never asked: the planner keeps the residents' own pages.
    assert_eq!(pool.long_shortfall(&[span(rid(3), sid(2, 1), 16_384..30_000)]), 23);

    // The tree's first 60 pages (15,360 positions) as an adopted prefix in slot 1 (its window
    // page: any SWA page the tree holds; the book only records it).
    let prefix = AdoptedPrefix { length: 15_360, full: first.full[..60].to_vec(), swa_first: 59, swa: vec![first.swa[0]] };
    let mut swapped = prefix.clone();
    swapped.full.swap(36, 37);
    assert_eq!(pool.adopt(rid(2), sid(1, 1), &swapped), Err(PagedKvError::InvalidSpan), "a long page in the short share");
    pool.adopt(rid(2), sid(1, 1), &prefix).unwrap();
    assert_eq!(pool.long_tree_pages(), 0, "every tree page is in a book now");
    let free = pool.long_available();
    ordinal += 1;
    run(&mut pool, ordinal, Phase::Prefill, &[(rid(2), sid(1, 1), 15_360..16_000)]);
    let book = book(&pool, 1, CachePool::C4);
    assert_eq!(book.len(), 63);
    assert_eq!(book[..60], prefix.full[..]);
    assert!(book[60..].iter().all(|&page| page >= 1184), "it grows into the long region");
    assert_eq!(pool.long_available(), free - 3);
}

#[test]
fn a_full_length_long_request_prefills_decodes_and_gives_its_pages_back() {
    let long_pages = crate::pro_geometry::long_pool_min_pages(crate::pro_geometry::LONG_MAX_CONTEXT);
    assert_eq!(long_pages, 4059);
    let mut pool = PagedKv::new(short_geometry()).unwrap().with_long_region(long_pages).unwrap();
    let mut planner = ProScheduler::new_full_prefill_8192(EPOCH, 4).unwrap();
    planner.enable_variable_full_prefill().unwrap();
    planner.enable_long_requests(long_pages).unwrap();
    let prompt = crate::pro_geometry::LONG_MAX_CONTEXT - 17;
    planner.submit(0, vec![5; prompt], 16).unwrap();
    // A short request decoding next to it on the same owner.
    planner.submit(0, vec![6; 100], 4000).unwrap();
    let (mut steps, mut lowest) = (0, long_pages);
    while let Some(plan) = planner.prepare_rank_local_step([true; DP_OWNERS]).unwrap() {
        pool.prepare(&plan).unwrap();
        finish(&mut pool, &mut planner, &plan);
        lowest = lowest.min(pool.long_available());
        steps += 1;
        assert!(steps < 30_000, "the request finishes");
    }
    assert_eq!(lowest, 0, "the full context takes the whole long region");
    assert_eq!((pool.long_available(), pool.available().c4, pool.available().c128), (long_pages, 1184, 1184));
}
