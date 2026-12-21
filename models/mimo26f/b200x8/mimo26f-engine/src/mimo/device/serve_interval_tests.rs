//! SGLang's prefill-decode interval on the serving scheduler.
//!
//! Eight ranks run in lockstep as the serving loop drives them: every rank plans, the step headers are exchanged
//! (here: every rank sees every plan), every rank arms the interval with whether any rank extended, and every
//! rank applies its step. A fixed arrival sequence gives a trace: per step that is not idle on every rank, each
//! rank's plan and the tokens its requests kept. Without the interval the trace is the one recorded on the
//! scheduler before the interval existed (`tests/fixtures/serve_plans_k0.txt`), with and without MTP; with it,
//! every rank defers the same steps, a chunked prompt's next piece waits as a new prompt does, and the running
//! requests decode meanwhile.

use super::*;
use std::fmt::Write as _;

const STOP: i64 = 7;
const MAX_RUNNING: usize = 4;
const GOLDEN: &str = include_str!("../../../tests/fixtures/serve_plans_k0.txt");

/// 40 requests, five a rank: short, page-edge and chunked prompts (up to six pieces), output caps of 5 to 40,
/// stops at the first token, later or none, arrivals spread out and bunched.
struct Arrivals {
    lens: [usize; 40],
    caps: [usize; 40],
    stops: [usize; 40],
    arrive: [usize; 40],
}

const FIXED: Arrivals = Arrivals {
    lens: [
        100, 3000, 5000, 200, 2048, 129, 4100, 700, 1, 2049, 127, 6000, 300, 300, 2200, 50, 8000, 900, 128, 1500, 2047, 64, 3333, 10, 4500, 30,
        2100, 900, 12000, 256, 1, 3000, 640, 2050, 75, 7000, 333, 1024, 4097, 90,
    ],
    caps: [
        20, 30, 8, 40, 16, 33, 25, 5, 12, 18, 9, 22, 30, 30, 14, 7, 11, 19, 28, 13, 21, 6, 17, 24, 35, 10, 26, 15, 9, 31, 12, 40, 8, 23, 19, 27,
        5, 36, 14, 29,
    ],
    stops: [0, 1, 3, 0, 16, 2, 0, 5, 1, 0, 4, 9, 0, 30, 2, 7, 0, 3, 1, 0, 6, 0, 8, 0, 0, 2, 11, 0, 4, 0, 1, 0, 0, 13, 0, 6, 0, 20, 3, 0],
    arrive: [
        0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 5, 9, 9, 12, 12, 20, 20, 20, 40, 41, 42, 60, 70, 71, 71, 72, 90, 95, 95, 96, 120, 121, 150, 151, 152,
        200, 201, 260, 300,
    ],
};

fn owner(i: usize) -> usize {
    (i * 3) % super::super::s2::WORLD
}

/// The `n`-th output token of request `i`: the stop id where it stops, else 3 to 6.
fn token(i: usize, n: usize) -> i64 {
    if FIXED.stops[i] != 0 && n + 1 == FIXED.stops[i] {
        STOP
    } else {
        3 + ((i + n) % 4) as i64
    }
}

fn rank(mtp: bool, interval: usize) -> ServeSched {
    let s = ServeSched::new(4000, 4000, MAX_RUNNING);
    let s = if mtp { s.with_mtp().unwrap() } else { s };
    s.with_prefill_interval(interval)
}

fn arm(s: &mut ServeSched, any_extend: bool) {
    s.arm_prefill_interval(any_extend);
}

/// The lockstep run of [`FIXED`]; `check` sees every step's ranks (after planning) and plans.
fn plan_trace(mtp: bool, interval: usize, check: &mut dyn FnMut(usize, &[ServeSched], &[Plan])) -> String {
    use super::super::s2::WORLD;
    let n = FIXED.lens.len();
    let mut ranks: Vec<ServeSched> = (0..WORLD).map(|_| rank(mtp, interval)).collect();
    let mut produced = vec![0usize; n];
    let mut trace = String::new();
    let mut step = 0usize;
    loop {
        for i in (0..n).filter(|&i| FIXED.arrive[i] == step) {
            let new = NewReq { key: i as u64, ids: vec![5; FIXED.lens[i]], max_out: FIXED.caps[i], stop: vec![STOP], logprobs: false, sampled: None, salt: None };
            ranks[owner(i)].submit(new).unwrap();
        }
        let plans: Vec<Plan> = ranks.iter_mut().map(|s| s.next(step).unwrap()).collect();
        check(step, &ranks, &plans);
        let any_extend = plans.iter().any(|p| matches!(p, Plan::Extend(_)));
        for s in &mut ranks {
            arm(s, any_extend);
        }
        if plans.iter().all(|p| *p == Plan::Idle) {
            if ranks.iter().all(|s| s.held() == 0) && FIXED.arrive.iter().all(|&a| a <= step) {
                break;
            }
            step += 1;
            assert!(step < 100_000);
            continue;
        }
        let mut line = format!("{step}");
        let mut kept = String::new();
        for (s, plan) in ranks.iter_mut().zip(&plans) {
            let key = |slot: usize| s.reqs[slot].as_ref().unwrap().new.key as usize;
            match plan {
                Plan::Idle => line.push_str(" -"),
                Plan::Extend(x) => {
                    let pieces: Vec<String> = x.iter().map(|p| format!("{}:{}+{}", key(p.req), p.start, p.len)).collect();
                    write!(line, " E{}", pieces.join(",")).unwrap();
                }
                Plan::Decode(d) => {
                    let keys: Vec<String> = d.iter().map(|&r| key(r).to_string()).collect();
                    write!(line, " D{}", keys.join(",")).unwrap();
                }
            }
            let items = match plan {
                Plan::Idle => Vec::new(),
                Plan::Extend(x) => {
                    let sampled: Vec<Sampled> = x.iter().map(|p| Sampled { id: token(key(p.req), produced[key(p.req)]), chosen_bits: 0, top: Vec::new() }).collect();
                    s.apply(step, plan, &sampled).unwrap()
                }
                Plan::Decode(d) if mtp => {
                    let runs: Vec<Vec<i64>> = d
                        .iter()
                        .map(|&r| {
                            let (i, m) = (key(r), (key(r) + step) % 4);
                            (0..=m).map(|j| token(i, produced[i] + j)).collect()
                        })
                        .collect();
                    s.apply_verify(step, plan, &runs).unwrap()
                }
                Plan::Decode(d) => {
                    let sampled: Vec<Sampled> = d.iter().map(|&r| Sampled { id: token(key(r), produced[key(r)]), chosen_bits: 0, top: Vec::new() }).collect();
                    s.apply(step, plan, &sampled).unwrap()
                }
            };
            for it in &items {
                produced[it.key as usize] += 1;
                write!(kept, " {}={}{}", it.key, it.token, if it.done { "." } else { "" }).unwrap();
            }
            if mtp {
                let slots: Vec<usize> = match plan {
                    Plan::Extend(x) => x.iter().map(|p| p.req).collect(),
                    Plan::Decode(d) => d.clone(),
                    Plan::Idle => Vec::new(),
                };
                for slot in slots {
                    if let Some(q) = s.reqs[slot].as_ref() {
                        let i = q.new.key as usize;
                        let p = produced[i];
                        s.set_drafts(slot, [token(i, p + 1), token(i, p + 2), token(i, p + 3)]).unwrap();
                    }
                }
            }
        }
        writeln!(trace, "{line} ;{kept}").unwrap();
        step += 1;
        assert!(step < 100_000);
    }
    for (i, &p) in produced.iter().enumerate() {
        let want = if FIXED.stops[i] != 0 { FIXED.stops[i].min(FIXED.caps[i]) } else { FIXED.caps[i] };
        assert_eq!(p, want, "request {i}");
    }
    for s in &mut ranks {
        let _ = s.next(step + 2).unwrap();
        assert_eq!((s.held(), s.free_pages()), (0, (3999, 3999)), "every page came back");
    }
    trace
}

/// The recorded trace `name` (`plain` or `mtp`) of the fixture.
fn recorded(name: &str) -> Vec<&'static str> {
    let head = format!("[{name}]");
    let mut lines = GOLDEN.lines().filter(|l| !l.starts_with('#')).skip_while(|l| *l != head);
    assert_eq!(lines.next(), Some(head.as_str()), "the fixture has no {head}");
    lines.take_while(|l| !l.starts_with('[')).filter(|l| !l.is_empty()).collect()
}

#[test]
fn without_the_interval_plans_and_tokens_are_the_recorded_ones() {
    for (mtp, name) in [(false, "plain"), (true, "mtp")] {
        let want = recorded(name);
        let got = plan_trace(mtp, 0, &mut |_, ranks, _| assert!(ranks.iter().all(|s| s.deferring() == 0 && s.defer_stats == DeferStats::default())));
        let got: Vec<&str> = got.lines().collect();
        assert!(want.len() > 100, "{name}: {} recorded steps", want.len());
        if let Some(k) = (0..want.len().max(got.len())).find(|&k| want.get(k) != got.get(k)) {
            panic!("{name}: line {k} differs:\n recorded {:?}\n now      {:?}", want.get(k), got.get(k));
        }
    }
}

/// Prints the traces in the fixture's form (the fixture was recorded with it on the scheduler before the
/// interval existed, the interval's two calls left out).
#[test]
#[ignore]
fn print_plan_traces() {
    for (mtp, name) in [(false, "plain"), (true, "mtp")] {
        println!("[{name}]");
        print!("{}", plan_trace(mtp, 0, &mut |_, _, _| {}));
    }
}

/// With an interval of 32: after a step in which any rank extended, no rank extends for 32 steps, and every rank
/// counts the same steps down; a rank holding a prompt then decodes its running requests, or idles. Every request
/// still ends as it does without the interval.
#[test]
fn every_rank_defers_the_same_steps() {
    for mtp in [false, true] {
        let mut since_extend: Option<usize> = None;
        let (mut deferred, mut decoded_holding) = (0usize, 0usize);
        let trace = plan_trace(mtp, 32, &mut |step, ranks, plans| {
            let left: Vec<usize> = ranks.iter().map(ServeSched::deferring).collect();
            assert!(left.iter().all(|&l| l == left[0]), "step {step}: {left:?}");
            let extends = plans.iter().any(|p| matches!(p, Plan::Extend(_)));
            if let Some(k) = since_extend.filter(|&k| k < 32) {
                assert!(!extends, "step {step}: an extend {} steps after the last", k + 1);
                deferred += 1;
                let holding = |s: &ServeSched| s.chunked.is_some() || !s.queue.is_empty();
                decoded_holding += ranks.iter().zip(plans).filter(|(s, p)| holding(s) && matches!(p, Plan::Decode(_))).count();
            }
            since_extend = if extends { Some(0) } else { since_extend.map(|k| k + 1) };
        });
        assert!(deferred > 200 && decoded_holding > 50, "{deferred} deferred steps, {decoded_holding} decodes of a rank holding a prompt");
        // Without the interval the same requests end alike (each run checks the tokens each request kept).
        assert_ne!(trace, plan_trace(mtp, 0, &mut |_, _, _| {}));
    }
}

/// A chunked prompt's next piece waits out the interval as a new prompt does; the running request decodes
/// meanwhile, its tokens as without the interval.
#[test]
fn a_chunk_waits_out_the_interval_while_the_running_requests_decode() {
    let mut s = rank(false, 3);
    s.submit(NewReq { ids: vec![5; 10], ..req1(1, 40) }).unwrap();
    s.submit(NewReq { ids: vec![5; 5000], ..req1(2, 4) }).unwrap();
    let mut plans = Vec::new();
    for step in 0..12 {
        let plan = s.next(step).unwrap();
        let rows = match &plan {
            Plan::Extend(x) => x.len(),
            Plan::Decode(d) => d.len(),
            Plan::Idle => 0,
        };
        let sampled = vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows];
        s.apply(step, &plan, &sampled).unwrap();
        s.arm_prefill_interval(matches!(plan, Plan::Extend(_)));
        plans.push(match &plan {
            Plan::Extend(x) => format!("E{}", x.iter().map(|p| format!("{}+{}", p.start, p.len)).collect::<Vec<_>>().join(",")),
            Plan::Decode(d) => format!("D{}", d.len()),
            Plan::Idle => "-".into(),
        });
    }
    // Step 0 prefills request 1 whole and the first piece of request 2; three decodes of request 1; the next
    // piece; three decodes; the last piece (request 2 running now); then both decode.
    assert_eq!(plans, ["E0+10,0+1920", "D1", "D1", "D1", "E1920+2048", "D1", "D1", "D1", "E3968+1032", "D2", "D2", "D2"]);
    assert_eq!(s.defer_stats, DeferStats { plans: 6, empty_slots: 6, idle: 0 });
    // Alone, the chunked prompt idles out the interval.
    let mut s = rank(false, 2);
    s.submit(NewReq { ids: vec![5; 5000], ..req1(2, 4) }).unwrap();
    let mut kinds = Vec::new();
    for step in 0..4 {
        let plan = s.next(step).unwrap();
        let rows = if let Plan::Extend(x) = &plan { x.len() } else { 0 };
        s.apply(step, &plan, &vec![Sampled { id: 3, chosen_bits: 0, top: Vec::new() }; rows]).unwrap();
        s.arm_prefill_interval(matches!(plan, Plan::Extend(_)));
        kinds.push(matches!(plan, Plan::Extend(_)));
    }
    assert_eq!(kinds, [true, false, false, true]);
    assert_eq!(s.defer_stats, DeferStats { plans: 2, empty_slots: 2, idle: 2 });
}

/// The interval counts plans, idle ones included, from the last step in which any rank extended (another rank's
/// extend arms it too); 0 never arms it.
#[test]
fn the_interval_counts_every_plan_from_the_last_extend_anywhere() {
    let mut s = rank(false, 2);
    s.arm_prefill_interval(true);
    assert_eq!(s.deferring(), 2);
    s.submit(NewReq { ids: vec![5; 10], ..req1(1, 4) }).unwrap();
    assert_eq!((s.next(0).unwrap(), s.deferring()), (Plan::Idle, 1));
    s.arm_prefill_interval(false);
    assert_eq!((s.next(1).unwrap(), s.deferring()), (Plan::Idle, 0));
    assert!(matches!(s.next(2).unwrap(), Plan::Extend(_)));
    let mut off = rank(false, 0);
    off.arm_prefill_interval(true);
    assert_eq!(off.deferring(), 0);
}

fn req1(key: u64, max_out: usize) -> NewReq {
    NewReq { key, ids: vec![5; 1], max_out, stop: vec![STOP], logprobs: false, sampled: None, salt: None }
}
