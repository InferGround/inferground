//! SGLang's `shortest-prefill-first` order of the waiting requests on the serving scheduler, with its prefix cache.

use super::*;

const STOP: i64 = 7;

/// `n` prompt tokens no other `seed` shares.
fn ids(seed: i64, n: usize) -> Vec<i64> {
    (0..n as i64).map(|i| 100 + (seed * 1009 + i * 31) % 90_000).collect()
}

fn new_req(key: u64, ids: Vec<i64>, max_out: usize) -> NewReq {
    NewReq { key, ids, max_out, stop: vec![STOP], logprobs: false, sampled: None, salt: None }
}

fn rank(max_running: usize, policy: QueuePolicy) -> ServeSched {
    ServeSched::new(2000, 2000, max_running).with_prefix_cache().unwrap().with_queue_policy(policy)
}

fn shortest(max_running: usize) -> ServeSched {
    rank(max_running, QueuePolicy::ShortestPrefill)
}

/// One step; what it ran: `E key:start+len,..`, `D rows` or `-`.
fn step(s: &mut ServeSched, at: usize) -> String {
    let plan = s.next(at).unwrap();
    let (text, rows) = match &plan {
        Plan::Extend(x) => {
            let pieces: Vec<String> = x.iter().map(|p| format!("{}:{}+{}", s.req(p.req).unwrap().new.key, p.start, p.len)).collect();
            (format!("E {}", pieces.join(",")), x.len())
        }
        Plan::Decode(d) => (format!("D {}", d.len()), d.len()),
        Plan::Idle => ("-".into(), 0),
    };
    s.apply(at, &plan, &vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows]).unwrap();
    text
}

/// Runs until the rank holds nothing; the last step's number.
fn drain(s: &mut ServeSched, mut at: usize) -> usize {
    while s.held() > 0 {
        step(s, at);
        at += 1;
        assert!(at < 10_000);
    }
    at
}

#[test]
fn the_shortest_prefill_goes_first() {
    let mut s = shortest(1);
    // Request 1's prompt is cached: 512 of the 600 tokens of request 4, which shares it, need no prefill.
    s.submit(new_req(1, ids(1, 513), 1)).unwrap();
    let at = drain(&mut s, 0);
    let shared = [ids(1, 513), ids(9, 87)].concat();
    for (key, prompt) in [(2, ids(2, 1500)), (3, ids(3, 300)), (4, shared), (5, ids(5, 300))] {
        s.submit(new_req(key, prompt, 1)).unwrap();
    }
    let mut ran = Vec::new();
    let mut at = at;
    while s.held() > 0 {
        ran.push(step(&mut s, at));
        at += 1;
    }
    ran.retain(|x| x != "-");
    assert_eq!(ran, ["E 4:512+88", "E 3:0+300", "E 5:0+300", "E 2:0+1500"]);
}

/// First come, first served by default, and with the policy but no prefix cache, as in SGLang.
#[test]
fn the_order_of_arrival_stays_without_the_policy_or_the_cache() {
    let plain = ServeSched::new(2000, 2000, 1).with_queue_policy(QueuePolicy::ShortestPrefill);
    for mut s in [rank(1, QueuePolicy::Fcfs), plain] {
        for (key, n) in [(1, 900), (2, 100), (3, 500)] {
            s.submit(new_req(key, ids(key as i64, n), 1)).unwrap();
        }
        let mut ran: Vec<String> = (0..12).map(|at| step(&mut s, at)).collect();
        ran.retain(|x| x.starts_with('E'));
        assert_eq!(ran, ["E 1:0+900", "E 2:0+100", "E 3:0+500"]);
    }
}

/// Short requests prefill whole beside a chunked prompt, whose piece leaves them room; a second prompt that would
/// be chunked waits for the first; the chunked prompt keeps a page a step at least.
#[test]
fn short_requests_join_a_chunked_prompt() {
    let mut s = shortest(8);
    s.submit(new_req(1, ids(1, 10_000), 4)).unwrap();
    assert_eq!(step(&mut s, 0), "E 1:0+2048");
    s.submit(new_req(2, ids(2, 9000), 4)).unwrap();
    s.submit(new_req(3, ids(3, 300), 4)).unwrap();
    // 300 tokens charge three pages.
    assert_eq!(step(&mut s, 1), "E 1:2048+1664,3:0+300");
    // Request 2 has more left than request 1: no room is kept for it.
    assert_eq!(step(&mut s, 2), "E 1:3712+2048");
    for key in 4..12 {
        s.submit(new_req(key, ids(key as i64, 640), 4)).unwrap();
    }
    // Three of 640 tokens leave one page of the 16 to the chunked prompt.
    assert_eq!(step(&mut s, 3), "E 1:5760+128,4:0+640,5:0+640,6:0+640");
    assert_eq!(s.order_stats, OrderStats { cut_pieces: 2, beside: 4, put_back: 0 });
    // Requests 3 to 6 run and request 1 is chunked: three slots are left of the eight.
    assert_eq!(step(&mut s, 4), "E 1:5888+128,7:0+640,8:0+640,9:0+640");
    assert_eq!((s.running.len(), s.chunked.is_some()), (7, true));
    assert!(step(&mut s, 5).starts_with("E 1:6016+"));
    assert_eq!(s.running.len() + 1, 8);
    drain(&mut s, 6);
}

/// Waiting requests that share an uncached beginning go one at a time: the first caches it for the others, which
/// wait behind longer prompts.
#[test]
fn requests_sharing_an_uncached_prefix_wait_for_the_first() {
    let mut s = shortest(1);
    let twin = |tail: i64| [ids(1, 256), ids(tail, 44)].concat();
    s.submit(new_req(1, twin(2), 1)).unwrap();
    s.submit(new_req(2, twin(3), 1)).unwrap();
    s.submit(new_req(3, ids(4, 1000), 1)).unwrap();
    s.order_queue().unwrap();
    let keys: Vec<u64> = s.queue.iter().map(|&q| s.req(q).unwrap().new.key).collect();
    assert_eq!(keys, [1, 3, 2]);
    // In another namespace the beginning is not shared.
    s.submit(NewReq { salt: Some("b".into()), ..new_req(4, twin(3), 1) }).unwrap();
    s.order_queue().unwrap();
    let keys: Vec<u64> = s.queue.iter().map(|&q| s.req(q).unwrap().new.key).collect();
    assert_eq!(keys, [1, 4, 3, 2]);
    // Once request 1 ran, request 2 hits what it cached and goes first of the rest.
    assert_eq!(step(&mut s, 0), "E 1:0+300");
    let ran: Vec<String> = (1..12).map(|at| step(&mut s, at)).filter(|x| x.starts_with('E')).collect();
    assert_eq!(ran, ["E 2:256+44", "E 4:0+300", "E 3:0+1000"]);
}

/// A request placed beside a chunked prompt that does not fit after all goes back to the queue with nothing held.
#[test]
fn a_request_that_does_not_fit_beside_is_put_back() {
    let mut s = shortest(4).with_test_hooks();
    s.submit(new_req(9, ids(8, 129), 1)).unwrap();
    let at = drain(&mut s, 0);
    s.submit(new_req(1, ids(1, 5000), 2)).unwrap();
    step(&mut s, at);
    // The hook ends its first piece at token 256; its first page is a hit in no namespace but its own.
    s.submit(NewReq { salt: Some("mimo26f-test/split=256/a".into()), ..new_req(2, ids(8, 300), 2) }).unwrap();
    let (before, hits, lookups) = (s.free_pages(), (s.hit_count, s.hit_tokens), s.lookups);
    let plan = s.next(at + 1).unwrap();
    assert!(matches!(&plan, Plan::Extend(x) if x.len() == 1));
    assert_eq!((s.order_stats.put_back, s.queue.len()), (1, 1));
    assert_eq!((s.free_pages().0, s.hit_count, s.hit_tokens), (before.0, hits.0, hits.1));
    // Its lookup counts when it runs.
    assert_eq!(s.lookups, lookups);
    s.apply(at + 1, &plan, &[Sampled { id: 3, chosen_bits: 0, top: Vec::new() }]).unwrap();
    // It runs once no prompt is chunked, and the pool is whole again at the end.
    drain(&mut s, at + 2);
    s.flush().unwrap();
    assert_eq!(s.free_pages(), (1999, 1999));
}

/// A waiting request's match follows the cache: a prompt cached meanwhile, one evicted.
#[test]
fn the_match_follows_the_cache() {
    let mut s = shortest(1);
    s.submit(new_req(1, ids(1, 400), 1)).unwrap();
    let slot = s.queue[0];
    assert_eq!(s.prefill_work(slot).unwrap(), 400);
    step(&mut s, 0);
    s.submit(new_req(2, ids(1, 400), 1)).unwrap();
    let slot = s.queue[0];
    // Whole pages short of the last token.
    assert_eq!(s.prefill_work(slot).unwrap(), 400 - 384);
    step(&mut s, 1);
    s.submit(new_req(3, ids(1, 400), 1)).unwrap();
    drain(&mut s, 2);
    s.flush().unwrap();
    s.submit(new_req(4, ids(1, 400), 1)).unwrap();
    let slot = s.queue[0];
    assert_eq!(s.prefill_work(slot).unwrap(), 400);
}

/// A prompt cut to the step's budget spends all of it. The request behind it is shorter and would fit whole: it opens
/// with the same tokens, so the order puts it last.
#[test]
fn a_new_chunked_prompt_spends_the_budget() {
    let mut s = shortest(8);
    s.submit(new_req(1, ids(1, 5000), 1)).unwrap();
    s.submit(new_req(2, [ids(1, 64), ids(2, 236)].concat(), 1)).unwrap();
    assert_eq!(step(&mut s, 0), "E 1:0+2048");
    // Beside the next piece it has its place.
    assert_eq!(step(&mut s, 1), "E 1:2048+1664,2:0+300");
    drain(&mut s, 2);
}

/// Random arrivals with shared prefixes, few pages, with and without MTP and the delayer: every request gets its
/// tokens, at most `max_running` run, one prompt is chunked at a time, a step stays within its budget, and the
/// pools are whole at the end.
#[test]
fn every_request_is_served_in_any_order() {
    let mut beside = 0;
    for (seed, pages, delay, mtp) in [(1u64, 130, 0, false), (2, 260, 30, false), (3, 260, 0, true), (4, 130, 30, true), (5, 400, 0, false)] {
        let mut x = seed;
        let mut draw = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        let s = ServeSched::new(pages, pages, 5);
        let s = if mtp { s.with_mtp().unwrap() } else { s };
        let mut s = s.with_prefix_cache().unwrap().with_queue_policy(QueuePolicy::ShortestPrefill).with_prefill_delayer(delay, None);
        let (mut got, mut want, mut queued) = (HashMap::new(), HashMap::new(), 0u64);
        for at in 0..20_000 {
            if queued < 150 && draw(3) == 0 {
                let long = draw(5) == 0;
                let n = 1 + draw(if long { 9000 } else { 900 }) as usize;
                let shared = (draw(5) * 128) as usize;
                let cap = 1 + draw(20) as usize;
                let prompt = [ids(draw(4) as i64, shared), ids(1000 + queued as i64, n)].concat();
                s.submit(new_req(queued, prompt, cap)).unwrap();
                want.insert(queued, cap);
                queued += 1;
            }
            if let Some(a) = s.prefill_ask(at).unwrap() {
                s.prefill_verdict(&[a, Ask { prefillable: draw(2) == 0, ..Ask::default() }], 0);
            }
            let plan = s.next(at).unwrap();
            assert!(s.running.len() + usize::from(s.chunked.is_some()) <= 5 + 1);
            let rows = match &plan {
                Plan::Extend(p) => {
                    assert!(p.iter().map(|q| q.len).sum::<usize>() <= CHUNK);
                    let open = p.iter().filter(|q| q.start + q.len < s.req(q.req).unwrap().n()).count();
                    assert!(open <= 1);
                    p.len()
                }
                Plan::Decode(d) => d.len(),
                Plan::Idle => 0,
            };
            let items = if mtp && matches!(plan, Plan::Decode(_)) {
                s.apply_verify(at, &plan, &vec![vec![3, 4]; rows]).unwrap()
            } else {
                s.apply(at, &plan, &vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows]).unwrap()
            };
            for it in items {
                *got.entry(it.key).or_insert(0usize) += 1;
            }
            if queued == 150 && s.held() == 0 {
                break;
            }
        }
        assert_eq!(got, want, "seed {seed}");
        beside += s.order_stats.beside;
        s.next(20_001).unwrap();
        s.flush().unwrap();
        assert_eq!(s.free_pages(), (pages - 1, pages - 1), "seed {seed}");
    }
    assert!(beside > 5, "{beside}");
}

/// The cost of ordering a deep queue anew: 40 waiting requests of 150,000 tokens, half of them cached.
#[test]
#[ignore = "a timing, printed"]
fn ordering_a_deep_queue_takes() {
    let mut s = ServeSched::new(9000, 3000, 32).with_mtp().unwrap().with_prefix_cache().unwrap().with_queue_policy(QueuePolicy::ShortestPrefill);
    let at = {
        for k in 0..4 {
            s.submit(new_req(k, ids(k as i64, 150_000), 1)).unwrap();
        }
        let mut at = 0;
        while s.held() > 0 {
            let plan = s.next(at).unwrap();
            let rows = match &plan {
                Plan::Extend(x) => x.len(),
                _ => 0,
            };
            s.apply(at, &plan, &vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows]).unwrap();
            at += 1;
        }
        at
    };
    for k in 0..40 {
        let own = ids(100 + k as i64, if k % 2 == 0 { 2000 } else { 150_000 });
        let prompt = if k % 2 == 0 { [ids(k as i64 / 2 % 4, 149_000), own].concat() } else { own };
        s.submit(new_req(100 + k, prompt, 1)).unwrap();
    }
    let time = |s: &mut ServeSched| {
        let t = std::time::Instant::now();
        s.order_queue().unwrap();
        t.elapsed()
    };
    let (anew, again) = (time(&mut s), time(&mut s));
    // As after an eviction: every match is checked.
    s.make_room(s.free_pages().0 + 1, 0).unwrap();
    let evicted = time(&mut s);
    eprintln!("step {at}: ordered anew in {anew:?}, unchanged in {again:?}, after an eviction in {evicted:?}");
}
