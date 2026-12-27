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
        Limits { resident_tokens: u64::from(crate::serve_launch::MAX_RESIDENT_TOKENS) + 128, ..ok },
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

/// Two ranks whose prompts (two chunks each) arrive three steps apart, as in the official burst
/// where one rank's first requests came early. In admission order the late rank runs out of phase
/// for the whole burst: its cheap first chunks meet the other rank's dear second chunks and the
/// other way round. Aligned, both start their prompts in the same steps from the next even step on,
/// and every step keeps the rows it had.
#[test]
fn aligned_prefill_puts_the_ranks_prompt_starts_in_the_same_steps() {
    let limits = Limits { active_per_rank: 8, chunk_rows: 1024, resident_tokens: 1 << 20 };
    assert!(RankScheduler::new(limits).unwrap().set_aligned_prefill(true).is_err());
    // Per step and rank: (prompt rows, rows at the first 1,024 positions of their prompt).
    let run = |aligned: bool| -> Vec<[(usize, usize); 2]> {
        let mut ranks: Vec<RankScheduler> = (0..2)
            .map(|_| {
                let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
                s.set_aligned_prefill(aligned).unwrap();
                s
            })
            .collect();
        let mut steps = Vec::new();
        for step in 0..16 {
            if step == 0 {
                (0..6).for_each(|k| ranks[0].submit(k, prompt_of(k, 2048), 4));
            }
            if step == 3 {
                (10..16).for_each(|k| ranks[1].submit(k, prompt_of(k, 2048), 4));
            }
            let mut row = [(0, 0); 2];
            for (r, s) in ranks.iter_mut().enumerate() {
                s.admit();
                let before: HashMap<u64, usize> = s.active.iter().map(|a| (a.key, a.prefix)).collect();
                let p = s.plan(Phase::Extend).unwrap();
                for c in p.chunks.iter().filter(|c| c.phase == Phase::Extend) {
                    let start = before[&c.key];
                    row[r].0 += c.tokens.len();
                    row[r].1 += (start..start + c.tokens.len()).filter(|&q| q < 1024).count();
                }
                s.complete(&p, &vec![1; p.outputs.len()]).unwrap();
            }
            steps.push(row);
        }
        steps
    };
    let fifo = run(false);
    let aligned = run(true);
    // The same rows in every step on both ranks.
    let rows = |v: &[[(usize, usize); 2]]| v.iter().map(|r| [r[0].0, r[1].0]).collect::<Vec<_>>();
    assert_eq!(rows(&fifo), rows(&aligned));
    let both = |r: &[(usize, usize); 2]| r[0].0 == 1024 && r[1].0 == 1024;
    // In admission order the ranks are out of phase in every shared step (3 to 11).
    let shared: Vec<_> = fifo.iter().filter(|r| both(r)).collect();
    assert_eq!(shared.len(), 9);
    assert!(shared.iter().all(|r| r[0].1 != r[1].1));
    // Aligned, the cheap rows meet from step 4 on.
    assert!(aligned[3][0].1 != aligned[3][1].1);
    assert!(aligned[4..].iter().filter(|r| both(r)).all(|r| r[0].1 == r[1].1));
    assert_eq!(aligned[4..].iter().filter(|r| both(r)).count(), 8);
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
    let mixed = Census { ranks: 8, extend_ranks: 1, partial: false, total_decoding: 0, prompt_rows: 0 };
    // Mixed: decode for passes - 1 steps in a row, then the prefill is released.
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Extend));
    // A release clears the count: the next mixed boundary delays again.
    assert_eq!(s.decide_with(both, mixed), Some(Phase::Decode));
    // Every rank with a new prompt, or a rank mid-prompt, prefills at once.
    assert_eq!(s.decide_with(both, Census { ranks: 8, extend_ranks: 8, partial: false, total_decoding: 0, prompt_rows: 0 }), Some(Phase::Extend));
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
fn adaptive_prefill_coalescing_triggers_only_at_high_concurrency() {
    let limits = Limits { active_per_rank: 32, chunk_rows: 4096, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with(limits, 3, Policy::PrefillFirst).unwrap();
    s.set_adaptive_prefill_delay(Some(4));
    let both = Readiness { decode: true, extend: true };
    // Low/medium concurrency (C16/C64): zero delay.
    let c64 = Census { ranks: 8, extend_ranks: 1, partial: false, total_decoding: 64, prompt_rows: 0 };
    assert_eq!(s.decide_with(both, c64), Some(Phase::Extend));
    // High concurrency (C256) with sparse extend (< half ranks): coalesces for 4 decode passes.
    let sparse = Census { ranks: 8, extend_ranks: 2, partial: false, total_decoding: 200, prompt_rows: 0 };
    for _ in 0..4 {
        assert_eq!(s.decide_with(both, sparse), Some(Phase::Decode));
    }
    assert_eq!(s.decide_with(both, sparse), Some(Phase::Extend));
    // Once >= half ranks (4/8) have prefill work, extend runs immediately.
    let half = Census { ranks: 8, extend_ranks: 4, partial: false, total_decoding: 200, prompt_rows: 0 };
    assert_eq!(s.decide_with(both, half), Some(Phase::Extend));
    // Mid-prompt chunking runs immediately.
    assert_eq!(s.decide_with(both, Census { partial: true, ..sparse }), Some(Phase::Extend));
}

#[test]
fn gathered_prefill_waits_for_a_filled_step_up_to_the_bound() {
    let limits = Limits { active_per_rank: 32, chunk_rows: 4096, resident_tokens: 65536 };
    let gather = PrefillGather { fill_percent: 50, max_steps: 3 };
    let mut s = RankScheduler::new_with(limits, 3, Policy::PrefillFirst).unwrap();
    s.set_prefill_gather(Some(gather)).unwrap();
    let both = Readiness { decode: true, extend: true };
    // Half a step of the eight ranks is 16,384 prompt rows. A partly prefilled prompt waits too.
    let sparse = Census { ranks: 8, extend_ranks: 2, partial: true, total_decoding: 150, prompt_rows: 8000 };
    for _ in 0..2 {
        for _ in 0..3 {
            assert_eq!(s.decide_with(both, sparse), Some(Phase::Decode));
        }
        // The bound: these rows go now, and the next ones may wait as long.
        assert_eq!(s.decide_with(both, sparse), Some(Phase::Extend));
    }
    // Enough rows go at once and end the wait.
    assert_eq!(s.decide_with(both, sparse), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, Census { prompt_rows: 16_383, ..sparse }), Some(Phase::Decode));
    assert_eq!(s.decide_with(both, Census { prompt_rows: 16_384, ..sparse }), Some(Phase::Extend));
    assert_eq!(s.decide_with(both, sparse), Some(Phase::Decode));
    // Few decoding requests, or none ready: nothing waits.
    let few = Census { total_decoding: GATHER_MIN_DECODING - 1, ..sparse };
    assert_eq!(s.decide_with(both, few), Some(Phase::Extend));
    assert_eq!(s.decide_with(Readiness { decode: false, extend: true }, sparse), Some(Phase::Extend));
    assert_eq!(s.decide_with(Readiness { decode: true, extend: false }, Census::default()), Some(Phase::Decode));
    // Error states: the policy, the other delay, the ranges.
    assert!(RankScheduler::new(limits).unwrap().set_prefill_gather(Some(gather)).is_err());
    for bad in [PrefillGather { fill_percent: 0, ..gather }, PrefillGather { fill_percent: 101, ..gather }, PrefillGather { max_steps: 0, ..gather }] {
        assert!(s.set_prefill_gather(Some(bad)).is_err());
    }
    s.set_prefill_gather(None).unwrap();
    s.set_prefill_delay(Some(3)).unwrap();
    assert!(s.set_prefill_gather(Some(gather)).is_err());
}

#[test]
fn a_rank_reports_the_prompt_rows_it_could_take_and_its_backlog() {
    let limits = Limits { active_per_rank: 2, chunk_rows: 1024, resident_tokens: 65536 };
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    s.set_mixed(true).unwrap();
    s.submit(1, prompt_of(1, 100), 4);
    s.submit(2, prompt_of(2, 3000), 4);
    s.submit(3, prompt_of(3, 500), 4);
    // All three are queued; none can be planned yet.
    assert_eq!((s.prompt_rows(), s.prefill_backlog()), (0, 3600));
    s.admit();
    // Off: the ranks exchange 0, as before.
    assert_eq!(s.prompt_rows(), 0);
    s.set_prefill_gather(Some(PrefillGather { fill_percent: 50, max_steps: 3 })).unwrap();
    assert_eq!((s.prompt_rows(), s.prefill_backlog()), (1024, 3600));
    // Request 1 prefills whole and starts decoding; request 2 gets the step's other 924 rows.
    let p = s.plan(Phase::Extend).unwrap();
    s.complete(&p, &[5]).unwrap();
    assert_eq!(s.prefill_backlog(), 3000 - 924 + 500);
    // Its decode row comes out of the step's budget, and the report equals what a plan takes.
    let rows = s.prompt_rows();
    assert_eq!(rows, 1023);
    let p = s.plan(Phase::Extend).unwrap();
    let planned: usize = p.chunks.iter().filter(|c| c.phase == Phase::Extend).map(|c| c.tokens.len()).sum();
    assert_eq!(planned, rows);
}

#[test]
fn shortest_prefill_first_passes_a_long_prompt_for_a_bounded_time() {
    let limits = Limits { active_per_rank: 8, chunk_rows: 1024, resident_tokens: 1 << 20 };
    assert!(RankScheduler::new(limits).unwrap().set_shortest_prefill_first(true).is_err());
    // The prompt keys a step takes, in order.
    let step = |s: &mut RankScheduler| {
        let p = s.plan(Phase::Extend).unwrap();
        let keys: Vec<u64> = p.chunks.iter().filter(|c| c.phase == Phase::Extend).map(|c| c.key).collect();
        let tokens = vec![5; p.outputs.len()];
        s.complete(&p, &tokens).unwrap();
        keys
    };
    for on in [false, true] {
        let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
        s.set_shortest_prefill_first(on).unwrap();
        s.submit(1, prompt_of(1, 5000), 4);
        s.submit(2, prompt_of(2, 300), 4);
        s.submit(3, prompt_of(3, 200), 4);
        s.submit(4, prompt_of(4, 200), 4);
        s.admit();
        // The short ones first, equal ones by admission, and the long one takes the other rows.
        assert_eq!(step(&mut s), if on { vec![3, 4, 2, 1] } else { vec![1] });
    }
    // A stream of prompts of a whole step each: the long prompt, 4,096 tokens longer, is passed for
    // 11 steps (4,096 / 384, rounded up) and then goes on.
    let mut s = RankScheduler::new_with(limits, 0, Policy::PrefillFirst).unwrap();
    s.set_shortest_prefill_first(true).unwrap();
    s.submit(1, prompt_of(1, 5120), 1);
    let mut passed = 0;
    for key in 2..100 {
        s.submit(key, prompt_of(key, 1024), 1);
        s.retire_finished();
        s.admit();
        if step(&mut s) == [1] {
            break;
        }
        passed += 1;
    }
    assert_eq!(passed, 11);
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

/// A placement refusal (no room on the worker yet, e.g. cached pages a host write-through
/// still locks) admits nothing from there on: the refused request and every later one stay
/// pending in order, their reservations untaken, and a later boundary admits them in the
/// same order. A request skipped for its reservation stays skippable before the refusal.
#[test]
fn a_placement_refusal_keeps_the_rest_of_the_queue_in_order() {
    let limits = Limits { active_per_rank: 8, chunk_rows: 1024, resident_tokens: 8192 };
    let mut s = RankScheduler::new(limits).unwrap();
    s.submit(1, prompt_of(1, 1000), 4);
    s.submit(2, prompt_of(2, 9000), 4);
    s.submit(3, prompt_of(3, 1000), 4);
    s.submit(4, prompt_of(4, 1000), 4);
    let mut seen = Vec::new();
    let admitted = s
        .admit_placed(|key, prompt| {
            assert_eq!(prompt, prompt_of(key, prompt.len()).as_slice());
            seen.push(key);
            Ok::<bool, ()>(key != 3)
        })
        .unwrap();
    // 2 never fits the budget and is skipped; 3 is refused, so 4 is not even tried.
    assert_eq!((admitted, seen), (vec![1], vec![1, 3]));
    assert_eq!((s.active_len(), s.pending_len()), (1, 3));
    assert_eq!(s.reserved(), reservation(1000, 4));
    let mut again = Vec::new();
    let admitted = s
        .admit_placed(|key, _| {
            again.push(key);
            Ok::<bool, ()>(true)
        })
        .unwrap();
    assert_eq!((admitted, again), (vec![3, 4], vec![3, 4]));
    assert_eq!(s.reserved(), 3 * reservation(1000, 4));
    // An error stops admission and admits nothing more.
    s.submit(5, prompt_of(5, 1000), 4);
    assert_eq!(s.admit_placed(|_, _| Err::<bool, &str>("boom")), Err("boom"));
    assert_eq!(s.pending_len(), 2);
}
