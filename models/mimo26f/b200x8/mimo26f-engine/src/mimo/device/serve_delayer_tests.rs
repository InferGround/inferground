//! SGLang's prefill delayer on the serving scheduler: eight ranks in lockstep as the serving loop drives them,
//! asks exchanged before every plan that may prefill (here: every rank sees every ask).

use super::super::s2::WORLD;
use super::*;

const STOP: i64 = 7;
const MAX_RUNNING: usize = 4;

fn new_req(key: u64, n: usize, max_out: usize) -> NewReq {
    NewReq { key, ids: vec![5; n], max_out, stop: vec![STOP], logprobs: false, sampled: None, salt: None }
}

/// What a lockstep run did: per step that is not idle everywhere, the ranks extending and those decoding or idle
/// meanwhile; tokens by request; the steps a prompt that some rank held back waited in a row at most.
#[derive(Default)]
struct Run {
    steps: usize,
    extend_steps: usize,
    extending: usize,
    tokens: Vec<usize>,
    longest_hold: usize,
    stats: Vec<DelayStats>,
}

/// 120 requests of a fixed pseudo-random sequence: prompts of 1 to 6,000 tokens, caps of 2 to 40, an uneven owner.
fn run(passes: usize, interval: usize) -> Run {
    let mut seed = 12345u64;
    let mut draw = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let reqs: Vec<(usize, usize, usize, usize)> = (0..120)
        .map(|_| {
            let long = draw(4) == 0;
            let n = 1 + draw(if long { 6000 } else { 600 }) as usize;
            (draw(400) as usize, (draw(11) as usize).min(WORLD - 1), n, 2 + draw(39) as usize)
        })
        .collect();
    let mut ranks: Vec<ServeSched> =
        (0..WORLD).map(|_| ServeSched::new(4000, 4000, MAX_RUNNING).with_prefill_interval(interval).with_prefill_delayer(passes, None)).collect();
    let mut out = Run { tokens: vec![0; reqs.len()], ..Run::default() };
    let mut hold = 0;
    for step in 0..100_000 {
        for (i, r) in reqs.iter().enumerate().filter(|(_, r)| r.0 == step) {
            ranks[r.1].submit(new_req(i as u64, r.2, r.3)).unwrap();
        }
        let asks: Vec<Option<Ask>> = ranks.iter_mut().map(|s| s.prefill_ask(step).unwrap()).collect();
        // Every rank asks, or none does.
        assert!(asks.iter().all(|a| a.is_some() == asks[0].is_some()));
        assert_eq!(asks[0].is_some(), passes > 0 && ranks[0].deferring() == 0);
        let chunked: Vec<bool> = ranks.iter().map(|s| s.chunked.is_some()).collect();
        if let Some(asks) = asks.into_iter().collect::<Option<Vec<Ask>>>() {
            ranks.iter_mut().enumerate().for_each(|(r, s)| s.prefill_verdict(&asks, r));
            let held = ranks[0].hold_new;
            assert!(ranks.iter().all(|s| s.hold_new == held));
            hold = if held { hold + 1 } else { 0 };
            out.longest_hold = out.longest_hold.max(hold);
        }
        let held: Vec<bool> = ranks.iter().map(|s| s.hold_new).collect();
        let plans: Vec<Plan> = ranks.iter_mut().map(|s| s.next(step).unwrap()).collect();
        for r in 0..WORLD {
            if let Plan::Extend(x) = &plans[r] {
                // Held back, a rank only goes on with its chunked prompt.
                assert!(!held[r] || (chunked[r] && x.len() == 1), "step {step} rank {r}");
            }
        }
        let extending = plans.iter().filter(|p| matches!(p, Plan::Extend(_))).count();
        ranks.iter_mut().for_each(|s| s.arm_prefill_interval(extending > 0));
        if plans.iter().all(|p| *p == Plan::Idle) {
            if step > 400 && ranks.iter().all(|s| s.held() == 0) {
                break;
            }
            continue;
        }
        out.steps += 1;
        out.extend_steps += usize::from(extending > 0);
        out.extending += extending;
        for (s, plan) in ranks.iter_mut().zip(&plans) {
            let rows = match plan {
                Plan::Extend(x) => x.len(),
                Plan::Decode(d) => d.len(),
                Plan::Idle => 0,
            };
            for it in s.apply(step, plan, &vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows]).unwrap() {
                out.tokens[it.key as usize] += 1;
            }
        }
    }
    let caps: Vec<usize> = reqs.iter().map(|r| r.3).collect();
    assert_eq!(out.tokens, caps, "every request gets its tokens");
    out.stats = ranks.iter().filter_map(|s| s.delay_stats().cloned()).collect();
    out
}

/// Off, it asks nothing and the plans are those without it; on, prompts are taken by more ranks at once, no wait
/// passes the bound, and every rank counts the same decisions.
#[test]
fn the_ranks_take_prompts_together() {
    let (off, on) = (run(0, 0), run(30, 0));
    assert!(off.stats.is_empty());
    let share = |r: &Run| r.extending as f64 / (r.extend_steps * WORLD) as f64;
    assert!(share(&on) > share(&off), "{} {}", share(&on), share(&off));
    assert!(on.extend_steps < off.extend_steps, "{} {}", on.extend_steps, off.extend_steps);
    assert!((1..30).contains(&on.longest_hold), "{}", on.longest_hold);
    assert_eq!(on.stats.len(), WORLD);
    for s in &on.stats {
        assert_eq!(DelayStats { held: 0, ..s.clone() }, DelayStats { held: 0, ..on.stats[0].clone() });
        assert!(s.delay > 0 && s.held <= s.delay);
    }
    assert!(run(3, 0).longest_hold <= 2);
}

/// With the prefill-decode interval the ranks ask only in the passes the interval leaves.
#[test]
fn the_delayer_runs_between_intervals() {
    let r = run(30, 5);
    assert!(r.stats[0].no_wait + r.stats[0].wait_success + r.stats[0].wait_timeout > 0);
}

/// A rank could take a prompt while it has a chunked one, or a free slot and room for the first of its queue.
#[test]
fn a_rank_asks_with_room_for_its_next_prompt() {
    let mut s = ServeSched::new(40, 100, 1).with_prefill_delayer(30, None);
    let ask = |s: &mut ServeSched, step: usize| s.prefill_ask(step).unwrap().unwrap();
    assert_eq!(ask(&mut s, 0), Ask::default());
    // 2,500 prompt tokens: two pieces; 20 pages of the 39.
    s.submit(new_req(1, 2500, 60)).unwrap();
    s.submit(new_req(2, 2500, 60)).unwrap();
    assert!(ask(&mut s, 0).prefillable);
    let go = |s: &mut ServeSched, step: usize| {
        let plan = s.next(step).unwrap();
        let rows = match &plan {
            Plan::Extend(x) => x.len(),
            Plan::Decode(d) => d.len(),
            Plan::Idle => 0,
        };
        s.apply(step, &plan, &vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows]).unwrap();
        plan
    };
    // Held back, nothing is placed; the pass counts as an attempt of one request (one free slot).
    s.prefill_verdict(&[Ask { prefillable: true, ..Ask::default() }, Ask::default()], 0);
    assert_eq!((go(&mut s, 0), s.free_pages().0), (Plan::Idle, 39));
    assert_eq!(ask(&mut s, 1), Ask { prefillable: true, max_prefill: 1, ..Ask::default() });
    assert!(matches!(go(&mut s, 1), Plan::Extend(_)));
    // The chunked prompt goes on, held back or not.
    assert!(ask(&mut s, 2).prefillable);
    s.prefill_verdict(&[Ask { prefillable: true, ..Ask::default() }, Ask::default()], 0);
    assert!(matches!(go(&mut s, 2), Plan::Extend(_)));
    // The one slot is taken; with two slots, the pages are not there.
    let a = ask(&mut s, 3);
    assert_eq!((a.prefillable, a.running), (false, 1));
    s.max_running = 2;
    assert!(!ask(&mut s, 3).prefillable);
    s.cancel(1);
    go(&mut s, 3);
    assert!(ask(&mut s, 4).prefillable);
}
