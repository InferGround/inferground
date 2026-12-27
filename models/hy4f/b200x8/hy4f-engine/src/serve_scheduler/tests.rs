use super::golden::SCENARIOS;
use super::*;
use std::collections::HashMap;

const VOCAB: u64 = 154_880;

fn token_of(key: u64, produced: u32) -> u32 {
    ((key * 1_000_003 + u64::from(produced) * 7_919 + 13) % VOCAB) as u32
}

fn prompt_of(key: u64, length: usize) -> Vec<u32> {
    (0..length as u64).map(|i| ((key * 31 + i) % VOCAB) as u32).collect()
}

fn joined(keys: &[u64]) -> String {
    keys.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
}

fn phase_char(phase: Phase) -> char {
    match phase {
        Phase::Decode => 'd',
        Phase::Extend => 'e',
    }
}

/// Eight per-rank schedulers driven by the same script as the Python golden generator;
/// every iteration line must hash to the Python scheduler's digest.
#[test]
fn per_rank_schedulers_reproduce_the_python_scheduler() {
    for s in SCENARIOS {
        let limits = Limits {
            active_per_rank: s.active_per_rank,
            chunk_rows: s.chunk_rows,
            resident_tokens: s.resident_tokens,
        };
        let mut ranks: Vec<RankScheduler> = (0..8).map(|_| RankScheduler::new(limits).unwrap()).collect();
        let mut rank_of: HashMap<u64, usize> = HashMap::new();
        let mut produced: HashMap<u64, u32> = HashMap::new();
        for (t, want) in s.digests.iter().enumerate() {
            let t = t as u32;
            for &(at, key, length, count, rank) in s.submits.iter().filter(|x| x.0 == t) {
                let _ = at;
                ranks[usize::from(rank)].submit(key, prompt_of(key, length), count);
                rank_of.insert(key, usize::from(rank));
            }
            for &(_, key) in s.cancels.iter().filter(|x| x.0 == t) {
                if let Some(&rank) = rank_of.get(&key) {
                    ranks[rank].cancel(key);
                }
            }
            let mut parts = vec![format!("I{t}")];
            let retired: Vec<Vec<u64>> = ranks.iter_mut().map(RankScheduler::retire_finished).collect();
            for (rank, keys) in retired.iter().enumerate().filter(|(_, k)| !k.is_empty()) {
                parts.push(format!("R{rank}:{}", joined(keys)));
            }
            let admitted: Vec<Vec<u64>> = ranks.iter_mut().map(RankScheduler::admit).collect();
            for (rank, keys) in admitted.iter().enumerate().filter(|(_, k)| !k.is_empty()) {
                parts.push(format!("A{rank}:{}", joined(keys)));
            }
            let all = ranks.iter().fold(Readiness::default(), |a, r| a.union(r.readiness()));
            let phases: Vec<Option<Phase>> = ranks.iter_mut().map(|r| r.decide(all)).collect();
            assert!(phases.windows(2).all(|w| w[0] == w[1]), "{}: ranks disagree on the phase", s.name);
            if let Some(phase) = phases[0] {
                let plans: Vec<Plan> = ranks.iter_mut().map(|r| r.plan(phase).unwrap()).collect();
                let extend = plans.iter().any(|p| p.chunks.iter().any(|c| c.phase == Phase::Extend));
                parts.push(format!("S{}{}", plans[0].epoch, if extend { 'e' } else { 'd' }));
                for (rank, plan) in plans.iter().enumerate() {
                    if !plan.chunks.is_empty() {
                        let chunks: Vec<String> = plan
                            .chunks
                            .iter()
                            .map(|c| format!("{}{}{}", c.key, phase_char(c.phase), c.tokens.len()))
                            .collect();
                        parts.push(format!("C{rank}:{}", chunks.join(",")));
                    }
                    if !plan.outputs.is_empty() {
                        parts.push(format!("O{rank}:{}", joined(&plan.outputs)));
                    }
                }
                let tokens: Vec<Vec<u32>> = plans
                    .iter()
                    .map(|p| p.outputs.iter().map(|&k| token_of(k, *produced.get(&k).unwrap_or(&0))).collect())
                    .collect();
                let mut deliveries = Vec::new();
                for (rank, plan) in plans.iter().enumerate() {
                    for &k in &plan.outputs {
                        *produced.entry(k).or_insert(0) += 1;
                    }
                    for d in ranks[rank].complete(plan, &tokens[rank]).unwrap() {
                        deliveries.push(format!("{}:{}:{}", d.key, d.token, u8::from(d.done)));
                    }
                }
                if !deliveries.is_empty() {
                    parts.push(format!("D:{}", deliveries.join(",")));
                }
            }
            let line = parts.join("|");
            let digest = crate::mtp_head::sha256_hex(line.as_bytes());
            assert_eq!(&digest[..16], *want, "{} iteration {t}: {line}", s.name);
        }
    }
}

#[test]
fn the_policy_gate_detects_a_changed_alternation_start() {
    // Known-error state for G-policy: starting contended alternation with extend must
    // change the decided phase sequence.
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut a = RankScheduler::new(limits).unwrap();
    let mut b = RankScheduler::new(limits).unwrap();
    b.contended = Phase::Extend;
    let both = Readiness { decode: true, extend: true };
    assert_ne!(a.decide(both), b.decide(both));
}

#[test]
fn limits_refuse_what_the_python_scheduler_refuses() {
    let ok = Limits { active_per_rank: 32, chunk_rows: 1024, resident_tokens: 1_048_576 };
    assert!(ok.validate().is_ok());
    for bad in [
        Limits { active_per_rank: 0, ..ok },
        Limits { active_per_rank: 33, ..ok },
        Limits { chunk_rows: 16, ..ok },
        Limits { chunk_rows: crate::serving_batch::MAX_STEP_ROWS + 1, ..ok },
        Limits { resident_tokens: 129, ..ok },
        Limits { resident_tokens: u64::from(crate::serving_mla::MAX_POOL_TOKENS) + 128, ..ok },
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
    assert_eq!(reservation(8192, 1024), 9216);
    assert_eq!(reservation(1, 1), 128);
}

#[test]
fn mtp_plans_verify_chunks_and_advances_by_the_emitted_tokens() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    let prompt = prompt_of(5, 100);
    s.submit(5, prompt.clone(), 4);
    assert_eq!(s.admit(), vec![5]);
    // Prefill in two chunks: the non-final one carries the next prompt token.
    let first = s.plan(Phase::Extend).unwrap();
    assert_eq!(first.chunks[0].tokens.len(), 64);
    assert_eq!(first.chunks[0].next, Some(prompt[64]));
    assert!(first.outputs.is_empty());
    assert!(s.complete_emitted(&first, &[], Some(&[])).unwrap().is_empty());
    let last = s.plan(Phase::Extend).unwrap();
    assert_eq!((last.chunks[0].tokens.len(), last.chunks[0].next), (36, None));
    let d = s.complete_emitted(&last, &[vec![70]], Some(&[vec![71]])).unwrap();
    assert_eq!(d, vec![Delivery { key: 5, token: 70, done: false, stop: false }]);
    // Verify [bonus, draft]; the draft is accepted: two tokens, next draft 73.
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!(v.chunks[0].tokens, vec![70, 71]);
    let d = s.complete_emitted(&v, &[vec![71, 72]], Some(&[vec![73]])).unwrap();
    assert_eq!(d.iter().map(|d| d.token).collect::<Vec<_>>(), vec![71, 72]);
    assert_eq!(s.active[0].prefix, 102);
    // Rejected: one token; then an accepted pair is cut at count = 4.
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!(v.chunks[0].tokens, vec![72, 73]);
    assert!(s.complete_emitted(&v, &[vec![9, 9, 9]], Some(&[vec![1]])).is_err());
}

#[test]
fn mtp_completion_truncates_at_the_requested_count() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    s.submit(9, prompt_of(9, 10), 2);
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    s.complete_emitted(&p, &[vec![1]], Some(&[vec![2]])).unwrap();
    let v = s.plan(Phase::Decode).unwrap();
    let d = s.complete_emitted(&v, &[vec![2, 3]], Some(&[vec![4]])).unwrap();
    assert_eq!(d, vec![Delivery { key: 9, token: 2, done: true, stop: false }]);
    assert_eq!(s.retire_finished(), vec![9]);
    // Without MTP, drafts are refused.
    let mut plain = RankScheduler::new(limits).unwrap();
    plain.submit(1, prompt_of(1, 10), 2);
    plain.admit();
    let p = plain.plan(Phase::Extend).unwrap();
    assert!(plain.complete_emitted(&p, &[vec![1]], Some(&[vec![2]])).is_err());
}

#[test]
fn prefill_first_prefers_extend_and_chunks_first_come_first_served() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 1024, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    let both = Readiness { decode: true, extend: true };
    // Contention never alternates: prefill first, decode only when no rank prefills.
    for _ in 0..3 {
        assert_eq!(s.decide(both), Some(Phase::Extend));
    }
    assert_eq!(s.decide(Readiness { decode: true, extend: false }), Some(Phase::Decode));
    assert_eq!(s.decide(Readiness::default()), None);
    // Two 1,500-token prompts: the first is finished before the second starts, and the
    // step that finishes the first packs the second into the rest of the budget.
    s.submit(1, prompt_of(1, 1500), 4);
    s.submit(2, prompt_of(2, 1500), 4);
    assert_eq!(s.admit(), vec![1, 2]);
    let shapes = |p: &Plan| p.chunks.iter().map(|c| (c.key, c.tokens.len())).collect::<Vec<_>>();
    let p1 = s.plan(Phase::Extend).unwrap();
    assert_eq!(shapes(&p1), vec![(1, 1024)]);
    assert!(s.complete(&p1, &[]).unwrap().is_empty());
    let p2 = s.plan(Phase::Extend).unwrap();
    assert_eq!(shapes(&p2), vec![(1, 476), (2, 548)]);
    assert_eq!(p2.outputs, vec![1]);
    s.complete(&p2, &[5]).unwrap();
    let p3 = s.plan(Phase::Extend).unwrap();
    assert_eq!(shapes(&p3), vec![(2, 952)]);
    // Known error state: the compatible policy rotates prompts, so its second step
    // starts the second prompt instead of finishing the first.
    let mut c = RankScheduler::new(limits).unwrap();
    c.submit(1, prompt_of(1, 1500), 4);
    c.submit(2, prompt_of(2, 1500), 4);
    c.admit();
    let q1 = c.plan(Phase::Extend).unwrap();
    c.complete(&q1, &[]).unwrap();
    let q2 = c.plan(Phase::Extend).unwrap();
    assert_ne!(shapes(&q2), shapes(&p2));
}

/// A request writes positions below `prompt + count + 2k - 2`: its last verify commits `k`
/// rows past `prompt + count - 1` and the further drafts write `k - 1` rows after them.
#[test]
fn the_reservation_covers_the_further_drafts_after_the_last_verify() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1 << 20 };
    for k in 1..=crate::serving_batch::MAX_MTP_DRAFTS {
        let s = RankScheduler::new_with(limits, k, Policy::PrefillFirst).unwrap();
        for prompt in 8100..8300usize {
            let count = 1024u32;
            let end = prompt as u64 + u64::from(count) + 2 * k as u64 - 2;
            assert!(s.reservation_for(prompt, count) >= end, "k={k} prompt={prompt}");
        }
    }
    // The crash's arithmetic: 8,190 + 1,024 + 2 is a page multiple, so reserving `k - 1`
    // left no room for the third draft's row.
    let s = RankScheduler::new_with(limits, 3, Policy::PrefillFirst).unwrap();
    assert_eq!(reservation(8190, 1024 + 2), 9216);
    assert_eq!(s.reservation_for(8190, 1024), 9344);
}

/// DFly2: after the last verify (committed prefix at `prompt + count - 1 + k`) the draft block
/// writes its K + 1 rows from the next position, up to `prompt + count + 2k - 1`: a reservation of
/// `2k` past the base, two more than MTP's; set only with one to five drafts (K), before the first
/// request.
#[test]
fn the_dfly_reservation_covers_the_draft_block_after_the_last_verify() {
    let k = crate::forward_device::capacity_dfly_weights::DFLY_DRAFTS;
    assert_eq!((reservation_extra_dfly(k, 0), reservation_extra(k, 0)), (10, 8));
    assert_eq!(reservation_extra_dfly(k, 3), 13);
    let limits = Limits { active_per_rank: 4, chunk_rows: 128, resident_tokens: 1 << 20 };
    // Every K: 2K past the base.
    for k in 1..=k {
        assert_eq!(reservation_extra_dfly(k, 0), 2 * k as u32);
        let mut s = RankScheduler::new_with(limits, k, Policy::PrefillFirst).unwrap();
        s.set_dfly(true).unwrap();
        for prompt in 8100..8300usize {
            let end = prompt as u64 + 1024 + 2 * k as u64;
            assert!(s.reservation_for(prompt, 1024) >= end, "k={k} prompt={prompt}");
            assert_eq!(s.reservation_for(prompt, 1024), reservation(prompt, 1024 + 2 * k as u32));
        }
    }
    let mut s = RankScheduler::new_with(limits, k, Policy::PrefillFirst).unwrap();
    s.set_dfly(true).unwrap();
    for prompt in 8100..8300usize {
        let count = 1024u32;
        // The last position the draft block writes, plus one.
        let end = prompt as u64 + u64::from(count) + 2 * k as u64;
        assert!(s.reservation_for(prompt, count) >= end, "prompt={prompt}");
        assert_eq!(s.reservation_for(prompt, count), reservation(prompt, count + 10));
    }
    // 118 + 10 fills one page exactly; MTP's 8 would have reserved the same page for 120.
    assert_eq!(s.reservation_for(118, 0), 128);
    assert_eq!(s.reservation_for(119, 0), 256);
    s.set_dfly(false).unwrap();
    assert_eq!(s.reservation_for(119, 0), 128);
    // Only one to five drafts, and only before the first request.
    assert!(RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap().set_dfly(true).is_err());
    assert!(RankScheduler::new_with(limits, 6, Policy::PrefillFirst).unwrap().set_dfly(true).is_err());
    assert!(RankScheduler::new_with(limits, 3, Policy::PrefillFirst).unwrap().set_dfly(true).is_ok());
    let mut busy = RankScheduler::new_with(limits, k, Policy::PrefillFirst).unwrap();
    busy.submit(1, prompt_of(1, 10), 4);
    assert!(busy.set_dfly(true).is_err());
}

/// DFly2's two-phase completion: a step's tokens first (delivered at once), its drafts later, once
/// its draft pass has run. Only the output requests that continue wait for drafts; a request that
/// finished, stopped or was cancelled by the step takes none; no step is planned in between; the
/// next verify plans [last token, drafts..] as with drafts given at once.
#[test]
fn drafts_after_the_tokens_reach_only_the_requests_that_continue() {
    let k = 3;
    let limits = Limits { active_per_rank: 8, chunk_rows: 256, resident_tokens: 1 << 20 };
    let mut s = RankScheduler::new_with(limits, k, Policy::PrefillFirst).unwrap();
    s.set_mixed(true).unwrap();
    s.set_dfly(true).unwrap();
    // 1 continues, 2 ends at its length (2 tokens), 3 stops at token 99, 4 is cancelled after its step ran.
    s.submit(1, prompt_of(1, 10), 20);
    s.submit(2, prompt_of(2, 10), 2);
    s.submit_with(3, prompt_of(3, 10), 20, Stops::new(vec![99], 0));
    s.submit(4, prompt_of(4, 10), 20);
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    assert_eq!(p.outputs, vec![1, 2, 3, 4]);
    // The prefill step: tokens now, every request waits for its drafts.
    let d = s.complete_emitted_first(&p, &[vec![11], vec![21], vec![31], vec![41]]).unwrap();
    assert_eq!(d.iter().map(|d| (d.key, d.token)).collect::<Vec<_>>(), vec![(1, 11), (2, 21), (3, 31), (4, 41)]);
    assert_eq!(s.awaiting_drafts(), vec![1, 2, 3, 4]);
    // No plan, no second completion, until the drafts are set.
    assert!(s.plan(Phase::Decode).is_err());
    assert!(s.complete_emitted_first(&p, &[vec![11], vec![21], vec![31], vec![41]]).is_err());
    // Drafts of another shape, or for another step, are refused.
    assert!(s.set_drafts(&p, &vec![vec![1, 2, 3]; 3]).is_err());
    assert!(s.set_drafts(&p, &vec![vec![1, 2]; 4]).is_err());
    let drafts: Vec<Vec<u32>> = (1..=4).map(|key| vec![key * 100 + 1, key * 100 + 2, key * 100 + 3]).collect();
    s.set_drafts(&p, &drafts).unwrap();
    assert!(s.awaiting_drafts().is_empty());
    assert!(s.set_drafts(&p, &drafts).is_err(), "set once");
    for key in 1..=4u64 {
        assert_eq!(s.next_drafts(key).unwrap(), drafts[key as usize - 1].as_slice());
    }
    // The verify step plans [last token, drafts..], exactly as with the drafts given at once.
    let v = s.plan(Phase::Decode).unwrap();
    let tokens: Vec<Vec<u32>> = v.chunks.iter().map(|c| c.tokens.clone()).collect();
    assert_eq!(tokens, vec![vec![11, 101, 102, 103], vec![21, 201, 202, 203], vec![31, 301, 302, 303], vec![41, 401, 402, 403]]);
    // 1 accepts two drafts, 2 reaches its count, 3 emits its stop token, 4 was cancelled meanwhile.
    assert_eq!(s.cancel(4), Cancelled::Deferred);
    let d = s.complete_emitted_first(&v, &[vec![101, 102, 7], vec![201, 202], vec![99], vec![401]]).unwrap();
    assert_eq!(
        d.iter().map(|d| (d.key, d.token, d.done, d.stop)).collect::<Vec<_>>(),
        vec![(1, 101, false, false), (1, 102, false, false), (1, 7, false, false), (2, 201, true, false), (3, 99, true, true)]
    );
    assert_eq!(s.awaiting_drafts(), vec![1], "only the request that continues waits");
    let later: Vec<Vec<u32>> = vec![vec![8, 9, 10], vec![0, 0, 0], vec![0, 0, 0], vec![0, 0, 0]];
    s.set_drafts(&v, &later).unwrap();
    assert_eq!(s.next_drafts(1).unwrap(), &[8, 9, 10]);
    assert_eq!((s.next_drafts(2), s.next_drafts(3), s.next_drafts(4)), (None, None, None));
    assert!(s.active.iter().filter(|a| a.key != 1).all(|a| a.drafts.is_empty()), "retired requests take no drafts");
    assert_eq!(s.retire_finished(), vec![2, 3, 4]);
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!(v.chunks.iter().map(|c| c.tokens.clone()).collect::<Vec<_>>(), vec![vec![7, 8, 9, 10]]);
    // The one-phase completion refuses to run while drafts are awaited, and the two-phase one needs drafts.
    s.complete_emitted_first(&v, &[vec![8]]).unwrap();
    assert!(s.complete_emitted(&v, &[vec![8]], Some(&[vec![1, 2, 3]])).is_err());
    let mut plain = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    plain.submit(5, prompt_of(5, 10), 4);
    plain.admit();
    let p = plain.plan(Phase::Extend).unwrap();
    assert!(plain.complete_emitted_first(&p, &[vec![1]]).is_err());
}

/// A DFly2 rank with `keys` decoding: each prefilled, its first token emitted and K drafts set;
/// `gate` is its backlog-gated depth (drafts, backlog tokens), unset without.
fn decoding_dfly_rank(k: usize, gate: Option<(usize, u64)>, keys: &[u64]) -> RankScheduler {
    let limits = Limits { active_per_rank: 8, chunk_rows: 256, resident_tokens: 1 << 20 };
    let mut s = RankScheduler::new_with(limits, k, Policy::PrefillFirst).unwrap();
    s.set_mixed(true).unwrap();
    s.set_dfly(true).unwrap();
    if let Some((drafts, backlog)) = gate {
        s.set_backlog_drafts(drafts, backlog).unwrap();
    }
    for &key in keys {
        s.submit(key, prompt_of(key, 10), 50);
    }
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    let emitted: Vec<Vec<u32>> = keys.iter().map(|&key| vec![key as u32 * 10]).collect();
    s.complete_emitted_first(&p, &emitted).unwrap();
    let drafts: Vec<Vec<u32>> = keys.iter().map(|&key| (1..=k as u32).map(|j| key as u32 * 100 + j).collect()).collect();
    s.set_drafts(&p, &drafts).unwrap();
    assert_eq!(s.queued_prompt_tokens(), 0);
    s
}

fn chunk_rows_of(p: &Plan) -> Vec<(u64, Vec<u32>)> {
    p.chunks.iter().map(|c| (c.key, c.tokens.clone())).collect()
}

/// DFly2's backlog-gated depth, per rank: on a rank whose queued prompt tokens exceed the backlog
/// (0 here: any queued prompt), the decoding requests verify at most the backlog drafts (0: their
/// last token alone, one row); a rank without queued prompts in the same extend step verifies all
/// K; the draft pass still hands K drafts to every request that continues; once the prompt is
/// prefilled the next step verifies all K again. A one-row verify accepts and commits one token,
/// as a verify that rejected every draft, and leaves the acceptance estimate alone.
#[test]
fn a_rank_whose_backlog_exceeds_the_threshold_verifies_the_prefill_drafts() {
    let k = 3;
    // Rank A gets a new prompt beside its decoding requests 1 and 2; rank B has none.
    let mut a = decoding_dfly_rank(k, Some((0, 0)), &[1, 2]);
    let mut b = decoding_dfly_rank(k, Some((0, 0)), &[4, 5]);
    a.submit(3, prompt_of(3, 40), 8);
    assert_eq!(a.queued_prompt_tokens(), 0, "a pending prompt counts once admitted");
    assert_eq!(a.admit(), vec![3]);
    assert_eq!(a.queued_prompt_tokens(), 40);
    let estimate = |s: &RankScheduler| s.active.iter().map(|x| (x.key, x.hit, x.miss)).collect::<Vec<_>>();
    let before = estimate(&a);
    let pa = a.plan(Phase::Extend).unwrap();
    let pb = b.plan(Phase::Extend).unwrap();
    // A: each decoding request its last token alone, then the whole prompt; B: [last token, K drafts].
    assert_eq!(chunk_rows_of(&pa), vec![(1, vec![10]), (2, vec![20]), (3, prompt_of(3, 40))]);
    assert_eq!(chunk_rows_of(&pb), vec![(4, vec![40, 401, 402, 403]), (5, vec![50, 501, 502, 503])]);
    assert_eq!((pa.drafts, pb.drafts), (k, k), "every step still produces K drafts");
    // A's completion: one token per one-row verify (more is refused), the prompt's first token.
    assert!(a.complete_emitted_first(&pa, &[vec![11, 12], vec![21], vec![31]]).is_err());
    let d = a.complete_emitted_first(&pa, &[vec![11], vec![21], vec![31]]).unwrap();
    assert_eq!(d.iter().map(|d| (d.key, d.token)).collect::<Vec<_>>(), vec![(1, 11), (2, 21), (3, 31)]);
    assert_eq!(a.awaiting_drafts(), vec![1, 2, 3]);
    assert_eq!(&estimate(&a)[..2], &before[..2], "a verify of no drafts leaves the acceptance estimate");
    // The draft pass hands K drafts to each; the prompt is in, so the next step verifies all K.
    a.set_drafts(&pa, &[vec![111, 112, 113], vec![211, 212, 213], vec![311, 312, 313]]).unwrap();
    assert_eq!(a.queued_prompt_tokens(), 0);
    let v = a.plan(Phase::Decode).unwrap();
    assert_eq!(
        chunk_rows_of(&v),
        vec![(1, vec![11, 111, 112, 113]), (2, vec![21, 211, 212, 213]), (3, vec![31, 311, 312, 313])]
    );
    // The prefix advanced by one for each one-row verify (as an all-rejected verify) and by the prompt.
    let prefix = |s: &RankScheduler, key: u64| s.active.iter().find(|x| x.key == key).unwrap().prefix;
    assert_eq!((prefix(&a, 1), prefix(&a, 2), prefix(&a, 3)), (11, 11, 40));
    // B's completion: K + 1 rows each; request 4 accepts two drafts, 5 none.
    let d = b.complete_emitted_first(&pb, &[vec![401, 402, 7], vec![8]]).unwrap();
    assert_eq!(d.iter().map(|d| (d.key, d.token)).collect::<Vec<_>>(), vec![(4, 401), (4, 402), (4, 7), (5, 8)]);
    assert_eq!((prefix(&b, 4), prefix(&b, 5)), (13, 11));
}

/// The threshold: with the queued prompt tokens exactly at the backlog every step verifies all K;
/// one token more and it verifies the backlog drafts, in decode steps as in extend steps; a
/// partly prefilled prompt counts what it has left; unset, no cap (the MTP behaviour); backlog
/// drafts above K are refused.
#[test]
fn the_backlog_threshold_is_exclusive_and_counts_every_queued_prompt_token() {
    let k = 3;
    let mut a = decoding_dfly_rank(k, Some((1, 40)), &[1]);
    // 40 queued tokens (an admitted prompt): at the backlog, all K.
    a.submit(3, prompt_of(3, 40), 8);
    assert_eq!(a.admit(), vec![3]);
    assert_eq!(a.queued_prompt_tokens(), 40);
    let v = a.plan(Phase::Decode).unwrap();
    assert_eq!(chunk_rows_of(&v), vec![(1, vec![10, 101, 102, 103])]);
    a.complete_emitted_first(&v, &[vec![5]]).unwrap();
    a.set_drafts(&v, &[vec![51, 52, 53]]).unwrap();
    // 41: one past it, the backlog drafts (1) in a decode step.
    a.submit(4, prompt_of(4, 1), 8);
    assert_eq!(a.admit(), vec![4]);
    assert_eq!(a.queued_prompt_tokens(), 41);
    assert!(!a.wide_decode());
    let v = a.plan(Phase::Decode).unwrap();
    assert_eq!(chunk_rows_of(&v), vec![(1, vec![5, 51])]);
    // Both rows accepted: two tokens; the drafts are K again.
    a.complete_emitted_first(&v, &[vec![51, 6]]).unwrap();
    a.set_drafts(&v, &[vec![61, 62, 63]]).unwrap();
    // A partly prefilled prompt counts what it has left: a 300-token prompt in a first chunk of
    // 128 leaves 172, still above a backlog of 100; once it is in, all K again.
    let mut c = decoding_dfly_rank(k, Some((0, 100)), &[1]);
    c.set_first_chunk(Some(128)).unwrap();
    c.submit(7, prompt_of(7, 300), 8);
    assert_eq!(c.admit(), vec![7]);
    let p = c.plan(Phase::Extend).unwrap();
    assert_eq!(p.chunks.iter().map(|x| x.tokens.len()).collect::<Vec<_>>(), vec![1, 128]);
    c.complete_emitted_first(&p, &[vec![2]]).unwrap();
    c.set_drafts(&p, &[vec![21, 22, 23]]).unwrap();
    assert_eq!(c.queued_prompt_tokens(), 172);
    let p = c.plan(Phase::Extend).unwrap();
    assert_eq!(p.chunks.iter().map(|x| x.tokens.len()).collect::<Vec<_>>(), vec![1, 172]);
    c.complete_emitted_first(&p, &[vec![3], vec![70]]).unwrap();
    c.set_drafts(&p, &[vec![31, 32, 33], vec![71, 72, 73]]).unwrap();
    assert_eq!(c.queued_prompt_tokens(), 0);
    let p = c.plan(Phase::Decode).unwrap();
    assert_eq!(p.chunks.iter().map(|x| x.tokens.len()).collect::<Vec<_>>(), vec![4, 4]);
    let mut gate = RankScheduler::new_with(Limits { active_per_rank: 8, chunk_rows: 256, resident_tokens: 1 << 20 }, k, Policy::PrefillFirst).unwrap();
    assert!(gate.set_backlog_drafts(k + 1, 0).is_err());
    assert!(gate.set_backlog_drafts(k, 0).is_ok() && gate.set_backlog_drafts(0, 8192).is_ok());
    // Unset: all K whatever waits.
    let mut full = decoding_dfly_rank(k, None, &[1]);
    full.submit(3, prompt_of(3, 4000), 8);
    full.admit();
    let v = full.plan(Phase::Decode).unwrap();
    assert_eq!(chunk_rows_of(&v), vec![(1, vec![10, 101, 102, 103])]);
}

/// Backlog drafts between 0 and K: a capped step verifies that many; its completion holds
/// requests that accepted all of them and none.
#[test]
fn backlog_drafts_between_zero_and_k_cap_the_verified_rows() {
    let k = 3;
    let mut a = decoding_dfly_rank(k, Some((2, 0)), &[1, 2]);
    a.submit(3, prompt_of(3, 40), 8);
    a.admit();
    let p = a.plan(Phase::Extend).unwrap();
    let tokens: Vec<Vec<u32>> = p.chunks.iter().map(|c| c.tokens.clone()).collect();
    assert_eq!(&tokens[..2], &[vec![10, 101, 102], vec![20, 201, 202]]);
    // More tokens than verified is refused; request 1 accepts both verified drafts (three
    // tokens), request 2 none.
    assert!(a.complete_emitted_first(&p, &[vec![1, 2, 3, 4], vec![6], vec![31]]).is_err());
    let d = a.complete_emitted_first(&p, &[vec![101, 102, 9], vec![6], vec![31]]).unwrap();
    assert_eq!(d.len(), 5);
}

#[test]
fn two_drafts_verify_three_tokens_and_reserve_one_more_position() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with(limits, 2, Policy::PrefillFirst).unwrap();
    // 126 + 2 = 128 fits one page with one draft; the second draft needs one more.
    assert_eq!(s.reservation_for(126, 2), 256);
    assert_eq!(RankScheduler::new_with(limits, 1, Policy::PrefillFirst).unwrap().reservation_for(126, 2), 128);
    s.submit(4, prompt_of(4, 10), 6);
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    s.complete_emitted(&p, &[vec![1]], Some(&[vec![2, 3]])).unwrap();
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!(v.chunks[0].tokens, vec![1, 2, 3]);
    // Both drafts accepted: three tokens, prefix +3, the next drafts replace the old.
    let d = s.complete_emitted(&v, &[vec![2, 3, 5]], Some(&[vec![6, 7]])).unwrap();
    assert_eq!(d.iter().map(|d| d.token).collect::<Vec<_>>(), vec![2, 3, 5]);
    assert_eq!(s.active[0].prefix, 13);
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!(v.chunks[0].tokens, vec![5, 6, 7]);
    // A single draft per request is refused when two are configured.
    assert!(s.complete_emitted(&v, &[vec![6]], Some(&[vec![8]])).is_err());
}

#[test]
fn seven_drafts_make_a_verify_step_wide_above_sixteen_requests() {
    let limits = Limits { active_per_rank: 32, chunk_rows: 4096, resident_tokens: 1 << 20 };
    assert!(RankScheduler::new_with(limits, 8, Policy::PrefillFirst).is_err());
    // (requests, drafts): rows of a pure verify step against the 128 a decode-mode step takes.
    for (requests, drafts, wide) in [(16u64, 7usize, false), (17, 7, true), (32, 3, false), (26, 4, true)] {
        let mut s = RankScheduler::new_with(limits, drafts, Policy::PrefillFirst).unwrap();
        for key in 0..requests {
            s.submit(key, prompt_of(key, 4), 64);
        }
        s.admit();
        // Nothing decodes before the prompts are in.
        assert!(!s.wide_decode());
        let p = s.plan(Phase::Extend).unwrap();
        let emitted: Vec<Vec<u32>> = (0..requests).map(|_| vec![1]).collect();
        let next: Vec<Vec<u32>> = (0..requests).map(|_| vec![2; drafts]).collect();
        s.complete_emitted(&p, &emitted, Some(&next)).unwrap();
        assert_eq!(s.wide_decode(), wide);
        let v = s.plan(Phase::Decode).unwrap();
        let rows: usize = v.chunks.iter().map(|c| c.tokens.len()).sum();
        assert_eq!(rows > crate::serving_batch::MAX_DECODE_ROWS, wide);
    }
}

#[test]
fn adaptive_depth_goes_deep_only_while_drafts_are_accepted() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 4096 };
    assert!(RankScheduler::new_with(limits, 3, Policy::PrefillFirst).unwrap().set_adaptive_drafts(true).is_err());
    let mut s = RankScheduler::new_with(limits, 7, Policy::PrefillFirst).unwrap();
    // Without the switch every step produces the configured seven drafts.
    assert_eq!(s.decide_drafts(0, 0, 0), 7);
    s.set_adaptive_drafts(true).unwrap();
    s.submit(1, prompt_of(1, 4), 600);
    s.admit();
    // No request decodes yet: nothing to sum, and the step is shallow.
    assert_eq!(s.depth_sums(), [0, 0, 0]);
    assert_eq!(s.decide_drafts(0, 0, 0), BASE_DRAFTS);
    let p = s.plan(Phase::Extend).unwrap();
    assert_eq!(p.drafts, BASE_DRAFTS);
    s.complete_emitted(&p, &[vec![9]], Some(&[vec![9; 3]])).unwrap();
    // A request starts at an acceptance of 0.75: a deep step would not pay.
    let [shallow, deep, requests] = s.depth_sums();
    assert_eq!(requests, 1);
    assert!(deep < shallow * 19 / 10);
    // The machine of this test is 40 ranks like this one (the sums of one rank, 40 times).
    let machine = |s: &RankScheduler| {
        let [shallow, deep, requests] = s.depth_sums();
        (40 * u64::from(shallow), 40 * u64::from(deep), 40 * u64::from(requests))
    };
    // Every draft accepted: after about twenty shallow steps the machine turns deep.
    let mut steps = 0;
    loop {
        let (shallow, deep, requests) = machine(&s);
        // A machine of fewer than 33 decoding requests stays shallow whatever they accept.
        assert_eq!(s.decide_drafts(shallow / 2, deep / 2, requests / 2), BASE_DRAFTS);
        if s.decide_drafts(shallow, deep, requests) == 7 {
            break;
        }
        let v = s.plan(Phase::Decode).unwrap();
        assert_eq!((v.chunks[0].tokens.len(), v.drafts), (4, 3));
        s.complete_emitted(&v, &[vec![9; 4]], Some(&[vec![9; 3]])).unwrap();
        steps += 1;
        assert!(steps < 40);
    }
    assert!((15..=30).contains(&steps));
    // The step that turns deep verifies the three drafts it has and produces seven.
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!((v.chunks[0].tokens.len(), v.drafts), (4, 7));
    assert!(s.complete_emitted(&v, &[vec![9; 4]], Some(&[vec![9; 3]])).is_err());
    s.complete_emitted(&v, &[vec![9; 4]], Some(&[vec![9; 7]])).unwrap();
    // Rejected drafts bring it back within a few steps; a step keeps verifying the drafts
    // the step before produced.
    let mut rows = Vec::new();
    for _ in 0..20 {
        let (shallow, deep, requests) = machine(&s);
        let drafts = s.decide_drafts(shallow, deep, requests);
        let v = s.plan(Phase::Decode).unwrap();
        rows.push(v.chunks[0].tokens.len());
        s.complete_emitted(&v, &[vec![9]], Some(&[vec![9; drafts]])).unwrap();
        if drafts == BASE_DRAFTS {
            break;
        }
    }
    assert_eq!(rows[0], 8);
    assert!(rows.len() < 20);
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!((v.chunks[0].tokens.len(), v.drafts), (4, 3));
}

#[test]
fn a_starvation_bound_inserts_one_decode_step_after_n_extend_steps() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    assert!(s.set_decode_after(Some(0)).is_err());
    s.set_decode_after(Some(3)).unwrap();
    let both = Readiness { decode: true, extend: true };
    let phases: Vec<_> = (0..8).map(|_| s.decide(both).unwrap()).collect();
    use Phase::{Decode as D, Extend as E};
    assert_eq!(phases, vec![E, E, E, D, E, E, E, D]);
    // Extend alone does not accumulate starvation.
    for _ in 0..5 {
        s.decide(Readiness { decode: false, extend: true });
    }
    assert_eq!(s.decide(both), Some(E));
    // Without a bound prefill always wins.
    let mut strict = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    assert!((0..10).all(|_| strict.decide(both) == Some(E)));
}

#[test]
fn prefill_delay_decodes_while_only_some_ranks_have_new_prompts() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 1024, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    s.set_prefill_delay(Some(3)).unwrap();
    let both = Readiness { decode: true, extend: true };
    let mixed = Census { ranks: 8, extend_ranks: 1, partial: false };
    // Mixed: decode for passes - 1 steps in a row, then the prefill is released.
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Extend));
    // A release clears the count: the next mixed boundary delays again.
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    // Every rank with a new prompt, or a rank mid-prompt, prefills at once.
    assert_eq!(s.decide_with(both, Census { ranks: 8, extend_ranks: 8, partial: false }), Some(Phase::Extend));
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, Census { partial: true, ..mixed }), Some(Phase::Extend));
    // Nothing to decode: no reason to wait.
    assert_eq!(s.decide_with(Readiness { decode: false, extend: true }, mixed), Some(Phase::Extend));
    assert_eq!(s.decide_with(Readiness { decode: true, extend: false }, Census::default()), Some(Phase::Decode));
    // Without a delay the census changes nothing (strict prefill priority).
    let mut p = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    for _ in 0..4 {
        assert_eq!(p.decide_with(both, mixed), Some(Phase::Extend));
    }
    // Known error states: a delay needs the prefill-first policy and at least one pass.
    assert!(RankScheduler::new(limits).unwrap().set_prefill_delay(Some(3)).is_err());
    assert!(s.set_prefill_delay(Some(0)).is_err());
}

#[test]
fn partial_reports_a_partly_prefilled_prompt_only() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 1024, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    s.submit(1, prompt_of(1, 1500), 4);
    s.admit();
    assert!(!s.partial());
    let p = s.plan(Phase::Extend).unwrap();
    s.complete(&p, &[]).unwrap();
    assert!(s.partial());
    let p = s.plan(Phase::Extend).unwrap();
    s.complete(&p, &[5]).unwrap();
    assert!(!s.partial());
}

#[test]
fn mixed_steps_put_the_verify_rows_of_decoding_requests_into_extend_steps() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 16, resident_tokens: 4096 };
    let mut s = RankScheduler::new_with(limits, 2, Policy::PrefillFirst).unwrap();
    assert!(RankScheduler::new(limits).unwrap().set_mixed(true).is_err());
    s.set_mixed(true).unwrap();
    s.submit(1, prompt_of(1, 10), 8);
    s.submit(2, prompt_of(2, 40), 8);
    s.admit();
    // The first extend step completes prompt 1 and starts prompt 2 with the rows left.
    let p = s.plan(Phase::Extend).unwrap();
    assert_eq!(p.chunks.iter().map(|c| (c.key, c.tokens.len())).collect::<Vec<_>>(), vec![(1, 10), (2, 6)]);
    s.complete_emitted(&p, &[vec![1]], Some(&[vec![2, 3]])).unwrap();
    // Request 1 now decodes: its three verify rows ride the next extend step, listed first,
    // and prompt 2 takes the remaining thirteen rows.
    let p = s.plan(Phase::Extend).unwrap();
    assert_eq!(p.phase, Phase::Extend);
    assert_eq!(
        p.chunks.iter().map(|c| (c.key, c.phase, c.tokens.len())).collect::<Vec<_>>(),
        vec![(1, Phase::Decode, 3), (2, Phase::Extend, 13)]
    );
    assert_eq!(p.chunks[0].tokens, vec![1, 2, 3]);
    assert_eq!(p.outputs, vec![1]);
    let d = s.complete_emitted(&p, &[vec![2, 3, 5]], Some(&[vec![6, 7]])).unwrap();
    assert_eq!(d.iter().map(|d| (d.key, d.token)).collect::<Vec<_>>(), vec![(1, 2), (1, 3), (1, 5)]);
    assert_eq!(s.active.iter().find(|a| a.key == 2).unwrap().prefix, 19);
    // Without the switch an extend step carries prompt rows only.
    s.set_mixed(false).unwrap();
    let p = s.plan(Phase::Extend).unwrap();
    assert_eq!(p.chunks.iter().map(|c| (c.key, c.tokens.len())).collect::<Vec<_>>(), vec![(2, 16)]);
}

#[test]
fn lookup_drafts_continue_the_last_occurrence_of_the_recent_tokens() {
    // No earlier occurrence of any suffix: no drafts.
    assert_eq!(Sources::propose(&[1, 2, 3], 3), None);
    assert_eq!(Sources::propose(&[7], 3), None);
    // One token repeated: the copy runs on into its own drafts.
    assert_eq!(Sources::propose(&[7, 7], 3), Some(vec![7, 7, 7]));
    // A cycle of two, shorter than the three drafts.
    assert_eq!(Sources::propose(&[4, 5, 4, 5], 3), Some(vec![4, 5, 4]));
    // The longest suffix wins: after [1, 2] comes 9 at its last occurrence, although the
    // last earlier 2 alone is followed by 8.
    assert_eq!(Sources::propose(&[1, 2, 9, 3, 2, 8, 1, 2], 2), Some(vec![9, 3]));
}

#[test]
fn a_looping_request_moves_to_lookup_drafts_and_back() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 16, resident_tokens: 4096 };
    let mut s = RankScheduler::new_with(limits, 3, Policy::PrefillFirst).unwrap();
    assert!(RankScheduler::new(limits).unwrap().set_lookup_drafts(true).is_err());
    s.set_lookup_drafts(true).unwrap();
    s.submit(1, prompt_of(1, 4), 64);
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    // The MTP layer's drafts are wrong throughout: the request emits 7 forever.
    s.complete_emitted(&p, &[vec![7]], Some(&[vec![9, 9, 9]])).unwrap();
    let mut lookups = Vec::new();
    let mut emitted = Vec::new();
    for _ in 0..10 {
        let p = s.plan(Phase::Decode).unwrap();
        lookups.push(p.lookups);
        // The worker accepts every leading draft that equals 7.
        let accepted = p.chunks[0].tokens[1..].iter().take_while(|&&t| t == 7).count();
        emitted.push(1 + accepted);
        s.complete_emitted(&p, &[vec![7; 1 + accepted]], Some(&[vec![9, 9, 9]])).unwrap();
    }
    // The first steps verify the MTP drafts and emit one token each; once the lookup has
    // scored higher, the steps verify [7, 7, 7] and emit four.
    assert_eq!(lookups[0], 0);
    assert_eq!(emitted[0], 1);
    assert_eq!(*lookups.last().unwrap(), 1);
    assert_eq!(*emitted.last().unwrap(), 4);
    // Without the switch the next drafts are the MTP layer's again; the step already planned
    // keeps the drafts chosen for it.
    s.set_lookup_drafts(false).unwrap();
    let p = s.plan(Phase::Decode).unwrap();
    assert_eq!((p.lookups, p.chunks[0].tokens.clone()), (0, vec![7, 7, 7, 7]));
    s.complete_emitted(&p, &[vec![7, 7, 7, 7]], Some(&[vec![9, 9, 9]])).unwrap();
    let p = s.plan(Phase::Decode).unwrap();
    assert_eq!(p.chunks[0].tokens, vec![7, 9, 9, 9]);
}

#[test]
fn a_stop_token_ends_the_request_in_its_step_and_is_not_output() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    s.submit_with(3, prompt_of(3, 10), 100, Stops::new(vec![9, 7, 9], 0));
    assert_eq!(s.admit(), vec![3]);
    let p = s.plan(Phase::Extend).unwrap();
    s.complete_emitted(&p, &[vec![1]], Some(&[vec![2]])).unwrap();
    // The verify emits [2, 7, 5]: 7 stops the request, 5 is dropped.
    let v = s.plan(Phase::Decode).unwrap();
    let d = s.complete_emitted(&v, &[vec![2, 7]], Some(&[vec![5]])).unwrap();
    assert_eq!(
        d,
        vec![
            Delivery { key: 3, token: 2, done: false, stop: false },
            Delivery { key: 3, token: 7, done: true, stop: true },
        ]
    );
    // A stopped request plans nothing, cannot be cancelled and retires at the boundary.
    assert!(!s.readiness().any());
    assert_eq!(s.cancel(3), Cancelled::Unknown);
    assert_eq!(s.retire_finished(), vec![3]);
    assert_eq!(s.reserved(), 0);
}

#[test]
fn a_stop_token_of_the_prefill_output_ends_the_request_without_output() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new(limits).unwrap();
    s.submit_with(4, prompt_of(4, 10), 8, Stops::new(vec![1], 0));
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    let d = s.complete(&p, &[1]).unwrap();
    assert_eq!(d, vec![Delivery { key: 4, token: 1, done: true, stop: true }]);
    assert_eq!(s.retire_finished(), vec![4]);
}

#[test]
fn stop_tokens_end_a_request_only_after_min_new_tokens() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    s.submit_with(6, prompt_of(6, 10), 100, Stops::new(vec![7], 2));
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    // The first token is a stop token but min_new_tokens = 2: it is output.
    let d = s.complete_emitted(&p, &[vec![7]], Some(&[vec![7]])).unwrap();
    assert_eq!(d, vec![Delivery { key: 6, token: 7, done: false, stop: false }]);
    let v = s.plan(Phase::Decode).unwrap();
    // Second token output as well; the third (7) may stop the request.
    let d = s.complete_emitted(&v, &[vec![7, 7]], Some(&[vec![3]])).unwrap();
    assert_eq!(
        d,
        vec![
            Delivery { key: 6, token: 7, done: false, stop: false },
            Delivery { key: 6, token: 7, done: true, stop: true },
        ]
    );
}

#[test]
fn the_length_limit_wins_over_a_stop_token_after_it() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    s.submit_with(8, prompt_of(8, 10), 2, Stops::new(vec![5], 0));
    s.admit();
    let p = s.plan(Phase::Extend).unwrap();
    s.complete_emitted(&p, &[vec![1]], Some(&[vec![2]])).unwrap();
    let v = s.plan(Phase::Decode).unwrap();
    let d = s.complete_emitted(&v, &[vec![2, 5]], Some(&[vec![4]])).unwrap();
    assert_eq!(d, vec![Delivery { key: 8, token: 2, done: true, stop: false }]);
}

#[test]
fn a_first_chunk_splits_every_longer_prompt_at_a_page_boundary() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 4096, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    assert!(s.set_first_chunk(Some(100)).is_err());
    assert!(s.set_first_chunk(Some(0)).is_err());
    s.set_first_chunk(Some(256)).unwrap();
    s.submit(1, prompt_of(1, 1000), 4);
    s.submit(2, prompt_of(2, 200), 4);
    s.admit();
    let first = s.plan(Phase::Extend).unwrap();
    let lengths: Vec<usize> = first.chunks.iter().map(|c| c.tokens.len()).collect();
    // Request 1 stops at 256; request 2 is not longer than the first chunk.
    assert_eq!(lengths, vec![256, 200]);
    assert_eq!(first.outputs, vec![2]);
    s.complete(&first, &[11]).unwrap();
    let rest = s.plan(Phase::Extend).unwrap();
    assert_eq!(rest.chunks.len(), 1);
    assert_eq!((rest.chunks[0].key, rest.chunks[0].tokens.len()), (1, 744));
    assert_eq!(rest.chunks[0].tokens, prompt_of(1, 1000)[256..].to_vec());
}

#[test]
fn a_cached_prefix_resumes_prefill_and_retirement_names_the_written_tokens() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 4096, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    let prompt = prompt_of(1, 300);
    s.submit(1, prompt.clone(), 3);
    assert_eq!(s.prompt(1), Some(prompt.as_slice()));
    s.admit();
    assert!(s.set_cached_prefix(1, 100).is_err());
    assert!(s.set_cached_prefix(1, 384).is_err());
    s.set_cached_prefix(1, 256).unwrap();
    assert!(s.set_cached_prefix(1, 128).is_err(), "only a new request");
    let p = s.plan(Phase::Extend).unwrap();
    assert_eq!(p.chunks[0].tokens, prompt[256..].to_vec());
    s.complete_emitted(&p, &[vec![7]], Some(&[vec![8]])).unwrap();
    let v = s.plan(Phase::Decode).unwrap();
    s.complete_emitted(&v, &[vec![8, 9]], Some(&[vec![4]])).unwrap();
    // Three tokens produced: the request ends; its KV covers the prompt and 7, 8.
    let retired = s.retire_finished_with_tokens();
    assert_eq!(retired.len(), 1);
    let (key, tokens, prompt_len) = &retired[0];
    assert_eq!((*key, *prompt_len), (1, 300));
    let mut want = prompt.clone();
    want.extend([7, 8]);
    assert_eq!(tokens, &want);
    assert_eq!(s.reserved(), 0);
}

/// A request that fails alone (the service's `Output::failed`) is cancelled between its
/// step and the step's completion: the completion takes its placeholder token, delivers
/// nothing for it, keeps the other request's tokens, and the request retires at the next
/// boundary while the other one goes on.
#[test]
fn a_request_cancelled_after_its_step_ran_gets_nothing_of_it_and_retires() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 64, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    s.submit_with(3, prompt_of(3, 10), 100, Stops::new(vec![], 0));
    s.submit_with(4, prompt_of(4, 10), 100, Stops::new(vec![], 0));
    assert_eq!(s.admit(), vec![3, 4]);
    // Prefill both (one output each, however the extend steps group them).
    let mut prefilled = 0;
    while prefilled < 2 {
        let p = s.plan(Phase::Extend).unwrap();
        let n = p.outputs.len();
        s.complete_emitted(&p, &vec![vec![1]; n], Some(&vec![vec![2]; n])).unwrap();
        prefilled += n;
    }
    let v = s.plan(Phase::Decode).unwrap();
    assert_eq!(v.outputs, vec![3, 4]);
    assert_eq!(s.cancel(3), Cancelled::Deferred);
    let d = s.complete_emitted(&v, &[vec![0], vec![2, 6]], Some(&[vec![5], vec![7]])).unwrap();
    assert_eq!(
        d,
        vec![
            Delivery { key: 4, token: 2, done: false, stop: false },
            Delivery { key: 4, token: 6, done: false, stop: false },
        ]
    );
    assert_eq!(s.retire_finished(), vec![3]);
    let next = s.plan(Phase::Decode).unwrap();
    assert_eq!(next.outputs, vec![4]);
}

/// Expert-aligned rows DeepEP gives one rank for these per-expert entry counts: each count
/// padded up to the alignment (`native/r5_deepep/transport.cc`, the notify warps).
fn aligned_rows(counts: &[usize]) -> usize {
    counts.iter().map(|&n| n.div_ceil(EP_ALIGNMENT) * EP_ALIGNMENT).sum()
}

/// Every row of `rows` sends all of its top-k to this rank's local experts, with the per-expert
/// counts `counts` (each at most `rows`, summing to `rows * top-k`): entry `j` of the experts in
/// order goes to row `j % rows`, so a row's entries are `rows` apart and name distinct experts.
fn route_all_here(rows: usize, counts: &[usize]) -> Vec<Vec<usize>> {
    assert_eq!(counts.iter().sum::<usize>(), rows * EP_TOP_K);
    let mut routes = vec![Vec::new(); rows];
    let entries = counts.iter().enumerate().flat_map(|(e, &n)| std::iter::repeat_n(e, n));
    for (j, expert) in entries.enumerate() {
        routes[j % rows].push(expert);
    }
    routes
}

#[test]
fn the_worst_routing_of_a_step_is_the_transport_bound_and_fits_the_workspace_at_8192_rows() {
    // The bound of transport.cc's `aligned_expert_rows` and prefill_repack.c's `worst_grouped`:
    // 4,096 rows on each of 8 ranks (today's chunk_rows on every rank) can put 266,240 rows on one
    // rank, almost four workspaces; 1,024 on each, 69,632, the workspace.
    assert_eq!(worst_grouped_rows(EP_RANKS * 4096), EP_RANKS * 4096 * EP_TOP_K + EP_LOCAL_EXPERTS * EP_ALIGNMENT);
    assert_eq!(worst_grouped_rows(EP_RANKS * 1024), PREFILL_WORKSPACE_ROWS);
    assert_eq!(worst_grouped_rows(MACHINE_STEP_ROWS), PREFILL_WORKSPACE_ROWS);
    assert!(worst_grouped_rows(8196) <= PREFILL_WORKSPACE_ROWS && worst_grouped_rows(8197) > PREFILL_WORKSPACE_ROWS);
    // A routing that reaches the padding's maximum across all 64 local experts.
    let mut counts = vec![2049; EP_LOCAL_EXPERTS];
    counts[EP_LOCAL_EXPERTS - 1] = MACHINE_STEP_ROWS * EP_TOP_K - (EP_LOCAL_EXPERTS - 1) * 2049;
    let routes = route_all_here(MACHINE_STEP_ROWS, &counts);
    assert!(routes.iter().all(|r| {
        let mut r = r.clone();
        r.sort_unstable();
        r.dedup();
        r.len() == EP_TOP_K
    }), "every row names distinct local experts");
    let mut seen = vec![0usize; EP_LOCAL_EXPERTS];
    routes.iter().flatten().for_each(|&e| seen[e] += 1);
    assert_eq!(seen, counts);
    assert!(aligned_rows(&seen) <= worst_grouped_rows(MACHINE_STEP_ROWS));
    for observed in [140_000, 160_000] {
        assert!(observed > PREFILL_WORKSPACE_ROWS && observed <= worst_grouped_rows(EP_RANKS * 4096));
    }
}

#[test]
fn the_extend_budget_keeps_every_census_within_the_machine_rows() {
    // The served defaults (serve_launch.rs B200X8): 4,096 rows per rank, 32 decodes per rank.
    for prompts in 1..=EP_RANKS {
        let census = Census { ranks: EP_RANKS, extend_ranks: prompts, partial: false };
        let each = extend_rows(4096, 32, census);
        assert!(prompts * each + (EP_RANKS - prompts) * 32 <= MACHINE_STEP_ROWS, "{prompts} ranks: {each}");
        assert!((1024..=4096).contains(&each));
    }
    let census = |prompts| Census { ranks: EP_RANKS, extend_ranks: prompts, partial: false };
    assert_eq!(extend_rows(4096, 32, census(8)), 1024, "every rank prefills: 1,024 each");
    assert_eq!(extend_rows(4096, 32, census(1)), 4096, "one long prompt keeps its 4,096 rows");
    assert_eq!(extend_rows(4096, 32, census(2)), 4000);
    assert_eq!(extend_rows(4096, 32, census(4)), 2016);
    // A smaller configured chunk is never raised.
    assert_eq!(extend_rows(512, 32, census(8)), 512);
}

#[test]
fn the_default_bound_fits_the_workspace_and_a_configuration_beyond_it_is_refused_with_its_key() {
    // The served defaults (serve_launch.rs B200X8).
    let served = RowConfig { chunk_rows: 4096, active_per_rank: 32, mtp_drafts: 0 };
    assert_eq!(served.decode_rows(), 32);
    let bound = prefill_bound(served, EP_RANKS).unwrap();
    assert_eq!(bound, PrefillBound { least_extend_rows: 1024, step_rows: 8192, grouped_rows: PREFILL_WORKSPACE_ROWS });
    let e = prefill_bound_within(served, EP_RANKS, None).unwrap_err();
    assert!(e.contains("[scheduler] chunk_rows = 4096:") && e.contains("set chunk_rows to at most 1024"), "{e}");
    assert!(prefill_bound_within(RowConfig { chunk_rows: 1024, ..served }, EP_RANKS, None).is_ok());
    assert!(prefill_bound_within(RowConfig { chunk_rows: 1025, ..served }, EP_RANKS, None).is_err());
    // Decode rows that leave a prefilling GPU too little for its own decodes: the request count is
    // lowered first ...
    let e = prefill_bound(RowConfig { mtp_drafts: 63, ..served }, EP_RANKS).unwrap_err();
    assert_eq!(
        e,
        "[scheduler] active_per_rank = 32: each GPU can put 2048 decode rows into one step, too many to leave a \
         prefilling GPU its own decodes within the 8192-row step budget across 8 GPUs; set active_per_rank to at most 16"
    );
    assert!(prefill_bound(RowConfig { active_per_rank: 16, mtp_drafts: 63, ..served }, EP_RANKS).is_ok());
    // ... then the drafts, when one request per GPU is already too many rows.
    let e = prefill_bound(RowConfig { active_per_rank: 1, mtp_drafts: 2000, ..served }, EP_RANKS).unwrap_err();
    assert!(e.starts_with("[scheduler] mtp_drafts = 2000: each GPU can put 2001 decode rows") && e.ends_with("set mtp_drafts to at most 1023"), "{e}");
    let e = prefill_bound(RowConfig { chunk_rows: 0, ..served }, EP_RANKS).unwrap_err();
    assert!(e.starts_with("[scheduler] chunk_rows = 0 and active_per_rank = 32"), "{e}");
    assert!(prefill_bound(served, EP_RANKS + 1).is_err());
    // The most decode rows the hy4f scheduler can have (32 requests, the most MTP drafts) fit.
    let widest = RowConfig { mtp_drafts: crate::serving_batch::MAX_MTP_DRAFTS, ..served };
    assert!(prefill_bound(widest, EP_RANKS).unwrap().grouped_rows <= PREFILL_WORKSPACE_ROWS);
    // Every chunk_rows the scheduler accepts fits within the step budget.
    for chunk_rows in [32, 64, 1024, 1025, 2048, 4095, crate::serving_batch::MAX_STEP_ROWS] {
        assert!(prefill_bound(RowConfig { chunk_rows, ..served }, EP_RANKS).is_ok(), "{chunk_rows}");
    }
}

/// The service's step loop over eight ranks (capacity_service.rs: retire, admit, readiness, the
/// exchanged census, `decide_with`, `plan_in`), with the served policy, and the rows every step
/// puts on all ranks (a rank without rows sends one dummy row).
fn served_steps(ranks: &mut [RankScheduler], mut submit: impl FnMut(u64, &mut [RankScheduler]), steps: usize) -> Vec<Vec<usize>> {
    let mut seen = Vec::new();
    let mut produced: HashMap<u64, u32> = HashMap::new();
    for step in 0..steps as u64 {
        submit(step, ranks);
        for r in ranks.iter_mut() {
            r.retire_finished();
            r.admit();
        }
        let ready: Vec<Readiness> = ranks.iter().map(RankScheduler::readiness).collect();
        let all = ready.iter().fold(Readiness::default(), |a, &r| a.union(r));
        let census = Census { ranks: ranks.len(), extend_ranks: ready.iter().filter(|r| r.extend).count(), partial: ranks.iter().any(RankScheduler::partial) };
        let phases: Vec<Option<Phase>> = ranks.iter_mut().map(|r| r.decide_with(all, census)).collect();
        let Some(phase) = phases[0] else { continue };
        let plans: Vec<Plan> = ranks.iter_mut().map(|r| r.plan_in(phase, census).unwrap()).collect();
        seen.push(plans.iter().map(|p| p.chunks.iter().map(|c| c.tokens.len()).sum()).collect());
        for (r, plan) in ranks.iter_mut().zip(&plans) {
            let tokens: Vec<u32> = plan.outputs.iter().map(|&k| {
                let n = produced.entry(k).or_insert(0);
                *n += 1;
                token_of(k, *n)
            }).collect();
            r.complete(plan, &tokens).unwrap();
        }
    }
    seen
}

fn served_ranks() -> Vec<RankScheduler> {
    let limits = Limits { active_per_rank: 32, chunk_rows: 4096, resident_tokens: 1_048_576 };
    (0..EP_RANKS)
        .map(|_| {
            let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
            s.set_mixed(true).unwrap();
            s
        })
        .collect()
}

#[test]
fn served_steps_never_put_more_than_the_machine_rows_on_all_ranks() {
    // C256 of perf.official (8,192-token prompts, 32 per rank, decodes riding the extend steps),
    // then one rank alone with a long prompt while the others decode.
    let mut ranks = served_ranks();
    let steps = served_steps(&mut ranks, |step, ranks| {
        if step == 0 {
            for (rank, s) in ranks.iter_mut().enumerate() {
                for i in 0..32u64 {
                    let key = rank as u64 * 100 + i;
                    s.submit(key, prompt_of(key, 8192), 64);
                }
            }
        }
        if step == 300 {
            ranks[3].submit(9_000, prompt_of(9_000, 20_000), 4);
        }
    }, 340);
    let mut full = 0;
    let mut alone = 0;
    for rows in &steps {
        let machine: usize = rows.iter().map(|&r| r.max(1)).sum();
        assert!(machine <= MACHINE_STEP_ROWS, "{rows:?}");
        assert!(worst_grouped_rows(machine) <= PREFILL_WORKSPACE_ROWS);
        full += usize::from(rows.iter().all(|&r| r == 1024));
        alone += usize::from(rows[3] == 4096);
    }
    assert!(full >= 200, "while every rank prefills each plans 1,024 rows ({full} steps)");
    assert!(alone >= 4, "a rank prefilling alone keeps 4,096 rows ({alone} steps)");
}

#[test]
fn a_rank_with_prompts_outside_the_census_is_refused() {
    let mut ranks = served_ranks();
    ranks[0].submit(1, prompt_of(1, 100), 4);
    ranks[0].admit();
    let census = Census { ranks: EP_RANKS, extend_ranks: 0, partial: false };
    assert!(ranks[0].plan_in(Phase::Extend, census).is_err());
    let census = Census { extend_ranks: 1, ..census };
    assert_eq!(ranks[0].plan_in(Phase::Extend, census).unwrap().chunks[0].tokens.len(), 100);
}

/// More machine step rows than the workspace's 8,192 (DFly2's 16,384): the worst routing of a step
/// outgrows the 69,632-row workspace (135,168 expert-aligned rows), which the bound refuses without
/// the overflow block and accepts with it in the startup bound; the block is 28,740 B a row; the
/// scheduler's extend budget follows the rows; the range is one row per rank to 8 x 4,096.
#[test]
fn more_step_rows_than_the_workspace_takes_need_the_overflow_reserve() {
    let dfly = RowConfig { chunk_rows: 2240, active_per_rank: 32, mtp_drafts: 5 };
    let worst = worst_grouped_rows(DFLY_MACHINE_STEP_ROWS);
    assert_eq!(overflow_rows(DFLY_MACHINE_STEP_ROWS), worst);
    assert_eq!((overflow_rows(MACHINE_STEP_ROWS), overflow_reserve_bytes(MACHINE_STEP_ROWS)), (0, 0));
    assert_eq!(overflow_reserve_bytes(DFLY_MACHINE_STEP_ROWS), worst as u64 * OVERFLOW_ROW_BYTES);
    let e = prefill_bound_reserved(dfly, EP_RANKS, Some(DFLY_MACHINE_STEP_ROWS), 0).unwrap_err();
    assert!(e.contains(&format!("more than its {PREFILL_WORKSPACE_ROWS}-row MoE workspace;")), "{e}");
    let bound = prefill_bound_reserved(dfly, EP_RANKS, Some(DFLY_MACHINE_STEP_ROWS), worst).unwrap();
    assert_eq!((bound.step_rows, bound.grouped_rows, bound.least_extend_rows), (17_920, worst, 2240));
    let e = prefill_bound_reserved(dfly, EP_RANKS, Some(DFLY_MACHINE_STEP_ROWS), worst - 128).unwrap_err();
    assert!(e.contains(&format!("more than its {}-row MoE workspace and overflow reserve", worst - 128)), "{e}");
    // 8,192 rows need none, as before.
    assert_eq!(prefill_bound_reserved(dfly, EP_RANKS, Some(MACHINE_STEP_ROWS), 0), prefill_bound(dfly, EP_RANKS));
    // The scheduler's extend budget: 8 ranks with prompts get 2,048 rows each of 16,384, 1,024 of 8,192.
    let limits = Limits { active_per_rank: 32, chunk_rows: 2048, resident_tokens: 1 << 20 };
    let mut s = RankScheduler::new_with(limits, 5, Policy::PrefillFirst).unwrap();
    assert_eq!(s.step_rows(), MACHINE_STEP_ROWS);
    for bad in [0, EP_RANKS - 1, MAX_MACHINE_STEP_ROWS + 1] {
        assert!(s.set_step_rows(bad).is_err(), "{bad}");
    }
    let all = Census { ranks: EP_RANKS, extend_ranks: EP_RANKS, partial: false };
    for (rows, each) in [(MACHINE_STEP_ROWS, 1024), (DFLY_MACHINE_STEP_ROWS, 2048)] {
        s.set_step_rows(rows).unwrap();
        s.submit(rows as u64, prompt_of(rows as u64, 3000), 4);
        s.admit();
        let p = s.plan_in(Phase::Extend, all).unwrap();
        assert_eq!(p.chunks.iter().map(|c| c.tokens.len()).sum::<usize>(), each, "{rows}");
        assert!(each * EP_RANKS <= rows);
        s.cancel(rows as u64);
        s.retire_finished();
    }
}

/// A request still pending when a step is planned (no slot left on its rank) does not count toward
/// the backlog: the decoding requests keep verifying all K, which frees the slot sooner.
#[test]
fn a_prompt_waiting_for_a_slot_does_not_cap_the_drafts() {
    let k = 3;
    let mut a = decoding_dfly_rank(k, Some((0, 0)), &[1, 2, 3, 4, 5, 6, 7, 8]);
    a.submit(9, prompt_of(9, 400), 8);
    assert!(a.admit().is_empty(), "every slot is taken");
    assert_eq!(a.queued_prompt_tokens(), 0);
    let v = a.plan(Phase::Decode).unwrap();
    assert!(v.chunks.iter().all(|c| c.tokens.len() == 1 + k), "all K while the prompt waits for a slot");
}

/// The pooled plan's view of a rank (context-parallel prefill) counts the decode rows and requests a mixed
/// extend step takes, under the backlog cap and without it, lists the ready prompts with rows left in
/// admission order, and changes nothing: the plan made after it is the plan made without it.
#[test]
fn the_pool_view_counts_what_a_mixed_extend_step_takes() {
    let k = 3;
    for gate in [Some((0, 0)), None] {
        let mut a = decoding_dfly_rank(k, gate, &[1, 2]);
        a.submit(3, prompt_of(3, 40), 8);
        a.submit(6, prompt_of(6, 25), 8);
        a.admit();
        let view = a.pool_view();
        let mut twin = decoding_dfly_rank(k, gate, &[1, 2]);
        twin.submit(3, prompt_of(3, 40), 8);
        twin.submit(6, prompt_of(6, 25), 8);
        twin.admit();
        let p = a.plan(Phase::Extend).unwrap();
        assert_eq!(chunk_rows_of(&p), chunk_rows_of(&twin.plan(Phase::Extend).unwrap()));
        let decode_rows: usize = p.chunks.iter().filter(|c| c.phase == Phase::Decode).map(|c| c.tokens.len()).sum();
        let decodes = p.chunks.iter().filter(|c| c.phase == Phase::Decode).count();
        assert_eq!((view.0, view.1), (decode_rows, decodes), "gate {gate:?}");
        assert_eq!(view.2, vec![(3, 0, 40), (6, 0, 25)]);
    }
}

/// With pooled prefill on, a prompt chunk that does not finish its prompt ends on the set multiple,
/// whatever rows the step has for it: the rows past it stay out of the step, also for the next prompt.
/// A step's first prompt chunk advances even where it cannot reach a multiple.
#[test]
fn unfinished_prompt_chunks_end_on_the_set_multiple() {
    let steps = |chunk_rows: usize, multiple: usize, lengths: &[usize]| {
        let limits = Limits { active_per_rank: 3, chunk_rows, resident_tokens: 65536 };
        let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
        s.set_prompt_multiple(multiple).unwrap();
        for (k, &n) in lengths.iter().enumerate() {
            s.submit(k as u64 + 1, prompt_of(k as u64 + 1, n), 4);
        }
        assert_eq!(s.admit().len(), lengths.len());
        let mut steps: Vec<Vec<(u64, usize)>> = Vec::new();
        while s.readiness().extend {
            let p = s.plan(Phase::Extend).unwrap();
            steps.push(p.chunks.iter().map(|c| (c.key, c.tokens.len())).collect());
            let tokens = vec![5; p.outputs.len()];
            s.complete(&p, &tokens).unwrap();
        }
        steps
    };
    assert_eq!(steps(1023, 1, &[1501, 1500]), vec![vec![(1, 1023)], vec![(1, 478), (2, 545)], vec![(2, 955)]]);
    assert_eq!(steps(1023, 4, &[1501, 1500]), vec![vec![(1, 1020)], vec![(1, 481), (2, 540)], vec![(2, 960)]]);
    // Two rows left after the first prompt: the second waits instead of starting inside a group.
    assert_eq!(steps(1023, 1, &[1021, 1000]), vec![vec![(1, 1021), (2, 2)], vec![(2, 998)]]);
    assert_eq!(steps(1023, 4, &[1021, 1000]), vec![vec![(1, 1021)], vec![(2, 1000)]]);
    // Fewer rows a step than the multiple: the prompt still gets through.
    assert_eq!(steps(3, 4, &[9]).iter().flatten().map(|c| c.1).sum::<usize>(), 9);
    let limits = Limits { active_per_rank: 1, chunk_rows: 64, resident_tokens: 65536 };
    assert!(RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap().set_prompt_multiple(0).is_err());
}

/// A pooled extend step (context-parallel prefill): the rank's decodes ride it as the pool view
/// published them, each named prompt computes only its own rows after the rows other ranks send,
/// advances by both, and emits only when its last row is its own; unnamed prompts wait.
#[test]
fn a_pooled_step_takes_the_named_rows_and_advances_by_the_received_ones_too() {
    let k = 3;
    let mut a = decoding_dfly_rank(k, None, &[1, 2]);
    a.submit(3, prompt_of(3, 40), 8);
    a.submit(6, prompt_of(6, 25), 8);
    a.submit(7, prompt_of(7, 30), 8);
    a.admit();
    let view = a.pool_view();
    // Refusals change nothing: a decoding request, a repeated prompt, rows past the end, and a
    // last row that falls to another rank.
    assert!(a.plan_pooled(&[(1, 0, 4)]).is_err());
    assert!(a.plan_pooled(&[(3, 0, 4), (3, 4, 4)]).is_err());
    assert!(a.plan_pooled(&[(6, 5, 21)]).is_err());
    assert!(a.plan_pooled(&[(6, 25, 0)]).is_err());
    let p = a.plan_pooled(&[(3, 16, 8), (6, 5, 20)]).unwrap();
    let decodes: Vec<&Chunk> = p.chunks.iter().filter(|c| c.phase == Phase::Decode).collect();
    assert_eq!((decodes.iter().map(|c| c.tokens.len()).sum::<usize>(), decodes.len()), (view.0, view.1));
    let prompts: Vec<(u64, Vec<u32>, Option<u32>)> =
        p.chunks.iter().filter(|c| c.phase == Phase::Extend).map(|c| (c.key, c.tokens.clone(), c.next)).collect();
    let three = prompt_of(3, 40);
    let six = prompt_of(6, 25);
    assert_eq!(prompts, vec![(3, three[16..24].to_vec(), Some(three[24])), (6, six[5..25].to_vec(), None)]);
    assert_eq!(p.outputs, vec![1, 2, 6]);
    let emitted: Vec<Vec<u32>> = p.outputs.iter().map(|&key| vec![key as u32]).collect();
    a.complete_emitted_first(&p, &emitted).unwrap();
    let drafts: Vec<Vec<u32>> = p.outputs.iter().map(|&key| (1..=k as u32).map(|j| key as u32 * 100 + j).collect()).collect();
    a.set_drafts(&p, &drafts).unwrap();
    assert_eq!(a.pool_view().2, vec![(3, 24, 40), (7, 0, 30)]);
    // A prompt whose rows all come from other ranks advances without a chunk of its own.
    let q = a.plan_pooled(&[(7, 20, 0)]).unwrap();
    assert!(q.chunks.iter().all(|c| c.phase == Phase::Decode));
    let emitted: Vec<Vec<u32>> = q.outputs.iter().map(|&key| vec![key as u32]).collect();
    a.complete_emitted_first(&q, &emitted).unwrap();
    let drafts: Vec<Vec<u32>> = q.outputs.iter().map(|&key| (1..=k as u32).map(|j| key as u32 * 100 + j).collect()).collect();
    a.set_drafts(&q, &drafts).unwrap();
    assert_eq!(a.pool_view().2, vec![(3, 24, 40), (7, 20, 30)]);
    // The compatible policy has no pooled steps.
    let limits = Limits { active_per_rank: 4, chunk_rows: 256, resident_tokens: 1 << 20 };
    assert!(RankScheduler::new(limits).unwrap().plan_pooled(&[]).is_err());
}

/// A request the worker cannot place (its pages are not free yet) goes back to the queue with
/// every request admitted after it, at the positions they had; the next admission takes them
/// in the same order.
#[test]
fn requests_that_go_back_to_the_queue_keep_their_places() {
    let limits = Limits { active_per_rank: 8, chunk_rows: 1024, resident_tokens: 8192 };
    let mut s = RankScheduler::new(limits).unwrap();
    s.submit(1, prompt_of(1, 1000), 1);
    s.submit(2, prompt_of(2, 9000), 1); // larger than the pool: skipped, stays first in line
    s.submit(3, prompt_of(3, 1000), 1);
    s.submit(4, prompt_of(4, 1000), 1);
    let one = s.reservation_for(1000, 1);
    assert_eq!(s.admit(), vec![1, 3, 4]);
    // The worker places 1, not 3: 3 and 4 go back.
    assert!(s.unadmit(&[3]).is_err(), "only a tail of the admission goes back");
    s.unadmit(&[3, 4]).unwrap();
    assert_eq!((s.active_len(), s.pending_len(), s.reserved()), (1, 3, one));
    let queued: Vec<u64> = s.pending.iter().map(|p| p.key).collect();
    assert_eq!(queued, vec![2, 3, 4]);
    // Nothing of the last admission is left to undo.
    assert!(s.unadmit(&[1]).is_ok() && s.unadmit(&[]).is_ok());
    assert_eq!(s.pending.iter().map(|p| p.key).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    assert!(s.unadmit(&[1]).is_err());
    // The next boundary admits them again in the original order, with the original orders.
    assert_eq!(s.admit(), vec![1, 3, 4]);
    let orders: Vec<(u64, u64)> = s.active.iter().map(|a| (a.key, a.order)).collect();
    assert_eq!(orders, vec![(1, 0), (3, 1), (4, 2)]);
    assert_eq!(s.reserved(), 3 * one);
    // A request that has started is never put back.
    s.set_cached_prefix(4, 128).unwrap();
    assert!(s.unadmit(&[4]).is_err());
}

#[test]
fn prefix_cache_admission_deducts_borrowed_pages_and_admits_beyond_raw_prompt_sum() {
    let limits = Limits { active_per_rank: 4, chunk_rows: 1024, resident_tokens: 1024 };
    let mut s = RankScheduler::new_with_mtp(limits, true).unwrap();
    s.set_prefix_cache(true);
    // Four 600-token prompts exceed resident_tokens (1024) in raw sum (2400), but with 512-token
    // cached prefixes each owns only ~100 unborrowed tokens; prefix-cache admission delegates
    // physical page gating to cache.make_room + unadmit.
    for key in 1..=4 {
        s.submit(key, prompt_of(key, 600), 10);
    }
    let admitted = s.admit();
    assert_eq!(admitted, vec![1, 2, 3, 4]);
    let full = s.reserved();
    for key in 1..=4 {
        s.set_cached_prefix(key, 512).unwrap();
    }
    assert_eq!(s.reserved(), full - 4 * 512);
    for key in 1..=4 {
        s.cancel(key);
    }
    let retired = s.retire_finished_with_tokens();
    assert_eq!(retired.len(), 4);
    assert_eq!(s.reserved(), 0);
}
