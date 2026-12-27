//! MTP is lossless: the same requests served with and without MTP on the fake device commit the same tokens
//! and end alike, for each logit edit (penalties, logit bias, a grammar, `min_new_tokens`) and with logprobs.
//!
//! A synthetic model gives each position's logits from its context, in bf16-exact values, so that the verify's
//! fp32 rows and the row sampler's widened bf16 rows hold the same numbers. A request with edits takes the front
//! end's greedy form (temperature 1, top-k 1); one without takes the argmax. Without MTP each step samples a row
//! per request. With MTP each verify edits and accepts four rows per request (its context, then each draft); the
//! drafts are the answer without MTP, wrong by a fixed pattern, so that verifies accept whole chains and reject
//! drafts. A constrained request's masks come from a grammar of its output so far, settled as the front end
//! settles them; the request ends with the front end's error where its next position admits no token. The
//! edits' values are not multiples of 1/8 (the model's step), so that no two edited logits tie.
//!
//! A request with a distribution draws other tokens with MTP than without (other random numbers); there each
//! committed token is checked against the support of its own row.

use super::*;
use crate::mimo::device::accept::{accept_checked, EditCheck};
use crate::mimo::device::fake::FakeDevice;
use crate::mimo::device::Device;
use crate::mimo::sampler::{host_filter, host_log_softmax, host_softmax, VOCAB};
use crate::serve_front::{settle_mask_rows, StopMask, NO_NEXT_TOKEN};
use std::collections::BTreeMap;

const V: usize = VOCAB as usize;
const STOP: i64 = 7;
/// The model's candidates: `FIRST .. FIRST + CANDIDATES`.
const FIRST: i64 = 100;
const CANDIDATES: i64 = 12;
const MAX_RUNNING: usize = 4;

/// The model's logits after `ctx`: -8 but for the candidates, a permutation of `k / 8` that moves with the
/// position and the last token, the last token 1.5 higher (a model that repeats itself), and the stop id high
/// at every 23rd position.
fn model(ctx: &[i64]) -> Vec<f32> {
    let mut l = vec![-8.0f32; V];
    let last = *ctx.last().expect("a context");
    let h = (ctx.len() as i64 * 7 + last * 13).rem_euclid(CANDIDATES);
    for k in 0..CANDIDATES {
        l[(FIRST + k) as usize] = ((k * 5 + h) % CANDIDATES) as f32 / 8.0;
    }
    if (FIRST..FIRST + CANDIDATES).contains(&last) {
        l[last as usize] += 1.5;
    }
    if ctx.len() % 23 == 0 {
        l[STOP as usize] = 4.625;
    }
    l
}

fn argmax(row: &[f32]) -> i64 {
    row.iter().enumerate().fold((0, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best }).0 as i64
}

fn bf16(v: f32) -> u16 {
    assert_eq!(v.to_bits() & 0xffff, 0, "{v} is not bf16-exact");
    (v.to_bits() >> 16) as u16
}

/// A grammar: the tokens it allows after an output.
type Grammar = fn(&[i64]) -> Vec<i64>;

/// Candidates alternate in parity; the stop id is allowed from the fifth output token on.
fn alternate(out: &[i64]) -> Vec<i64> {
    let mut a: Vec<i64> = (FIRST..FIRST + CANDIDATES).filter(|t| (t - FIRST) % 2 == (out.len() % 2) as i64).collect();
    if out.len() >= 4 {
        a.push(STOP);
    }
    a
}

/// Like [`alternate`] without the stop id, but the sixth output token can only be the stop id.
fn stop_sixth(out: &[i64]) -> Vec<i64> {
    match out.len() {
        5 => vec![STOP],
        _ => alternate(out).into_iter().filter(|&t| t != STOP).collect(),
    }
}

fn bits(allowed: &[i64]) -> Vec<u32> {
    let mut w = vec![0u32; MASK_WORDS];
    for &t in allowed {
        w[t as usize / 32] |= 1 << (t % 32);
    }
    w
}

#[derive(Clone)]
struct Case {
    key: u64,
    prompt: Vec<i64>,
    max_out: usize,
    extras: RowExtras,
    min_new: usize,
    grammar: Option<Grammar>,
    /// Its distribution; `None`: greedy.
    params: Option<RowSampling>,
}

impl Case {
    fn new(key: u64, prompt: usize) -> Case {
        let prompt = (0..prompt as i64).map(|i| 20 + (i * 3 + key as i64) % 50).collect();
        Case { key, prompt, max_out: 24, extras: RowExtras::default(), min_new: 0, grammar: None, params: None }
    }

    /// The same request without its edits and logprobs.
    fn plain(&self) -> Case {
        Case { extras: RowExtras::default(), min_new: 0, grammar: None, ..self.clone() }
    }

    fn new_req(&self) -> NewReq {
        let edits = self.extras != RowExtras::default() || self.min_new > 0 || self.grammar.is_some();
        let sampled = (edits || self.params.is_some()).then(|| Sampling {
            params: self.params.unwrap_or(RowSampling { temperature: 1.0, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 0 }),
            extras: Arc::new(self.extras.clone()),
            min_new: self.min_new,
            grammar: self.grammar.map(|g| Arc::from(bits(&g(&[])))),
        });
        NewReq { key: self.key, ids: self.prompt.clone(), max_out: self.max_out, stop: vec![STOP], logprobs: self.extras.logprobs, sampled, salt: None }
    }

    /// The front end's stop mask of the request.
    fn stop_mask(&self) -> StopMask {
        match self.min_new {
            0 => StopMask::default(),
            n => StopMask { min_new: n as u32, stops: vec![STOP as u32] },
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum End {
    Stop,
    Length,
    Error(&'static str),
}

/// What a request was sent: its tokens, their logprobs and how it ended.
#[derive(Clone, Debug, Default)]
struct Outcome {
    tokens: Vec<i64>,
    logprobs: Vec<(u32, Vec<(i64, u32)>)>,
    end: Option<End>,
}

/// The verifies of an MTP run: by run length; the mask lines cut after drafts, and the verifies a cut shortened.
#[derive(Debug, Default)]
struct Verifies {
    runs: [u64; DRAFT_TOKENS],
    cuts: usize,
    cut_runs: usize,
    /// The verify edit check's counts, when it ran.
    check: Option<EditCheck>,
}

/// The drafts after `n` output tokens: the answer's next three tokens, those at positions 3 and 8 (mod 10)
/// wrong (the next candidate, or the stop id), the candidates in turn past the answer's end.
fn drafts(answer: &[i64], n: usize) -> [i64; MTP_HEADS] {
    std::array::from_fn(|k| {
        let p = n + k;
        match answer.get(p) {
            Some(&t) if p % 5 == 3 && p % 2 == 0 && t != STOP => STOP,
            Some(&t) if p % 5 == 3 && t == STOP => FIRST,
            Some(&t) if p % 5 == 3 => FIRST + (t - FIRST + 1).rem_euclid(CANDIDATES),
            Some(&t) => t,
            None => FIRST + p as i64 % CANDIDATES,
        }
    })
}

/// A step without MTP, or an MTP extend step: the row sampler's rows on the bf16 logits, the argmax elsewhere.
fn sample(s: &mut ServeSched, dev: &mut FakeDevice, plan: &Plan) -> Vec<Sampled> {
    let ctxs: Vec<Vec<i64>> = match plan {
        Plan::Idle => Vec::new(),
        Plan::Extend(p) => p.iter().map(|x| s.req(x.req).unwrap().new.ids[..x.start + x.len].to_vec()).collect(),
        Plan::Decode(r) => r
            .iter()
            .map(|&x| {
                let q = s.req(x).unwrap();
                q.new.ids.iter().chain(&q.out).copied().collect()
            })
            .collect(),
    };
    let logits: Vec<Vec<f32>> = ctxs.iter().map(|c| model(c)).collect();
    let mut sampled: Vec<Sampled> = logits.iter().map(|l| Sampled { id: argmax(l), chosen_bits: 0, top: Vec::new() }).collect();
    let rows = s.row_requests(plan).unwrap();
    if !rows.is_empty() {
        let bytes: Vec<u8> = logits.iter().flatten().flat_map(|&v| bf16(v).to_le_bytes()).collect();
        let at = dev.alloc(bytes.len()).unwrap();
        dev.upload(at, &bytes).unwrap();
        let reqs: Vec<RowRequest> = rows.into_iter().map(|(_, r)| r).collect();
        for (r, d) in reqs.iter().zip(dev.sample_rows(at, logits.len(), &reqs).unwrap()) {
            assert_eq!(d.failed, None);
            sampled[r.row as usize] = sampled_of(&d);
        }
    }
    sampled
}

/// An MTP verify step: the four rows of each request, edited and accepted on the device; the next drafts past
/// the run the device accepted.
fn verify(s: &mut ServeSched, dev: &mut FakeDevice, step: usize, plan: &Plan, answers: &BTreeMap<u64, Outcome>, seen: &mut Verifies) -> Vec<Item> {
    let verify = s.verify_reqs(plan).unwrap();
    let reqs = s.accept_reqs(&verify).unwrap();
    let mut f = Vec::with_capacity(verify.len() * DRAFT_TOKENS * V);
    for v in &verify {
        let q = s.req(v.req).unwrap();
        let mut ctx: Vec<i64> = q.new.ids.iter().chain(&q.out).copied().collect();
        for j in 0..DRAFT_TOKENS {
            if j > 0 {
                ctx.push(v.tokens[j]);
            }
            f.extend(model(&ctx));
        }
    }
    let bytes: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
    let at = dev.alloc(bytes.len()).unwrap();
    dev.upload(at, &bytes).unwrap();
    let accepted = accept_checked(dev, at, V, &reqs, None, seen.check.as_mut()).unwrap();
    for (v, a) in verify.iter().zip(&accepted) {
        let q = s.req(v.req).unwrap();
        if q.finish.is_some() {
            continue;
        }
        seen.runs[a.tokens.len() - 1] += 1;
        seen.cut_runs += usize::from(q.cut.is_some_and(|c| a.tokens.len() > c));
        let next = drafts(&answers[&q.new.key].tokens, q.out.len() + a.tokens.len());
        s.set_drafts(v.req, next).unwrap();
    }
    let (runs, logprobs): (Vec<Vec<i64>>, Vec<_>) = accepted.into_iter().map(|a| (a.tokens, a.logprobs)).unzip();
    s.apply_verify_logprobs(step, plan, &runs, &logprobs).unwrap()
}

/// Serves `cases` to their ends: without MTP when `answers` is `None`, else with MTP, drafting from `answers`.
fn serve(cases: &[Case], answers: Option<&BTreeMap<u64, Outcome>>) -> (BTreeMap<u64, Outcome>, Verifies) {
    serve_with(cases, answers, None)
}

/// [`serve`], with the verify edit check when `check` names the device's faults (the edits', the logprobs').
fn serve_with(cases: &[Case], answers: Option<&BTreeMap<u64, Outcome>>, check: Option<(bool, bool)>) -> (BTreeMap<u64, Outcome>, Verifies) {
    let on = answers.is_some();
    let mut dev = FakeDevice::new();
    dev.symmetric = true;
    if let Some((edits, logprobs)) = check {
        (dev.edit_fault, dev.logprob_fault) = (edits, logprobs);
    }
    dev.bind_row_sampler(ServeSched::penalty_slots(MAX_RUNNING), ServeSched::sampler_slots(MAX_RUNNING, on) as u32).unwrap();
    let mut s = ServeSched::new(128, 128, MAX_RUNNING);
    if on {
        s = s.with_mtp().unwrap();
    }
    for c in cases {
        s.submit(c.new_req()).unwrap();
    }
    let case: BTreeMap<u64, &Case> = cases.iter().map(|c| (c.key, c)).collect();
    let mut out: BTreeMap<u64, Outcome> = cases.iter().map(|c| (c.key, Outcome::default())).collect();
    let mut seen = Verifies { check: check.map(|_| EditCheck::default()), ..Verifies::default() };
    for step in 0..500 {
        if out.values().all(|o| o.end.is_some()) {
            return (out, seen);
        }
        let plan = s.next(step).unwrap();
        let mark = dev.alloc_mark();
        let items = match (&plan, answers) {
            (Plan::Decode(_), Some(answers)) => verify(&mut s, &mut dev, step, &plan, answers, &mut seen),
            _ => {
                let sampled = sample(&mut s, &mut dev, &plan);
                if let (Plan::Extend(pieces), Some(answers)) = (&plan, answers) {
                    for x in pieces {
                        let key = s.req(x.req).unwrap().new.key;
                        s.set_drafts(x.req, drafts(&answers[&key].tokens, 1)).unwrap();
                    }
                }
                s.apply(step, &plan, &sampled).unwrap()
            }
        };
        dev.release_to(mark).unwrap();
        for i in items {
            let o = out.get_mut(&i.key).unwrap();
            o.tokens.push(i.token);
            o.logprobs.extend(i.logprob);
            if i.done {
                o.end = Some(if i.stop { End::Stop } else { End::Length });
            }
        }
        s.take_retired();
        // The front end: each waiting request's mask rows, after its output and after each of its drafts.
        for key in s.take_awaiting() {
            let c = case[&key];
            let grammar = c.grammar.expect("a constrained request");
            let o = out.get_mut(&key).unwrap();
            let listed = s.drafts_of(key);
            let mut ctx = o.tokens.clone();
            let mut rows = bits(&grammar(&ctx));
            for &d in &listed {
                ctx.push(d);
                rows.extend(bits(&grammar(&ctx)));
            }
            let listed: Vec<u32> = listed.iter().map(|&d| d as u32).collect();
            match settle_mask_rows(&mut rows, &listed, o.tokens.len() as u32, &c.stop_mask(), true) {
                Ok(cut) => {
                    seen.cuts += usize::from(cut.is_some());
                    let rows: Vec<Arc<[u32]>> = rows.chunks_exact(MASK_WORDS).map(Arc::from).collect();
                    assert!(s.mask(key, step, rows, cut).unwrap());
                }
                Err(why) => {
                    o.end = Some(End::Error(why));
                    s.cancel(key);
                }
            }
        }
    }
    panic!("the requests did not end");
}

/// A logprob as sent: the -inf of a masked token is the lowest finite f32 (as the step event writes it).
fn sent(bits: u32) -> f32 {
    match f32::from_bits(bits) {
        f32::NEG_INFINITY => f32::MIN,
        v => v,
    }
}

fn close(a: u32, b: u32) -> bool {
    let (a, b) = (sent(a), sent(b));
    a == b || (a - b).abs() <= 1e-5 * b.abs().max(1.0)
}

/// Serves `cases` without and with MTP: the same tokens, logprobs (to rounding: the row sampler takes the log
/// of its fp32 softmax) and ends, the verifies accepting whole chains and rejecting drafts. The answers without
/// MTP and the MTP run's verifies.
fn lossless(cases: &[Case]) -> (BTreeMap<u64, Outcome>, Verifies) {
    let (off, _) = serve(cases, None);
    let (on, seen) = serve(cases, Some(&off));
    for (key, want) in &off {
        let got = &on[key];
        assert_eq!((&got.tokens, &got.end), (&want.tokens, &want.end), "request {key}");
        assert_eq!(got.logprobs.len(), want.logprobs.len(), "request {key}");
        for (k, (g, w)) in got.logprobs.iter().zip(&want.logprobs).enumerate() {
            assert!(close(g.0, w.0), "request {key} token {k}: {} against {}", sent(g.0), sent(w.0));
            assert_eq!(g.1.iter().map(|x| x.0).collect::<Vec<_>>(), w.1.iter().map(|x| x.0).collect::<Vec<_>>(), "request {key} token {k}");
            assert!(g.1.iter().zip(&w.1).all(|(a, b)| close(a.1, b.1)), "request {key} token {k}");
        }
    }
    assert!(seen.runs[DRAFT_TOKENS - 1] > 0 && seen.runs[..DRAFT_TOKENS - 1].iter().sum::<u64>() > 0, "{seen:?}");
    (off, seen)
}

/// The edits of `cases` change what they answer.
fn edits_matter(answers: &BTreeMap<u64, Outcome>, cases: &[Case]) {
    let plain: Vec<Case> = cases.iter().map(Case::plain).collect();
    let (base, _) = serve(&plain, None);
    for c in cases {
        assert_ne!(answers[&c.key].tokens, base[&c.key].tokens, "request {}: its edits change nothing", c.key);
    }
}

#[test]
fn mtp_commits_what_penalties_commit_without_it() {
    let both = Case { extras: RowExtras { frequency_penalty: 0.21, presence_penalty: 0.4, repetition_penalty: 1.3, ..RowExtras::default() }, ..Case::new(1, 7) };
    let repetition = Case { extras: RowExtras { repetition_penalty: 1.65, ..RowExtras::default() }, ..Case::new(2, 11) };
    let cases = [both, repetition, Case::new(3, 9)];
    let (off, _) = lossless(&cases);
    edits_matter(&off, &cases[..2]);
}

#[test]
fn mtp_commits_what_a_logit_bias_commits_without_it() {
    let bias = Case { extras: RowExtras { logit_bias: vec![(103, 1.3), (106, -0.55), (STOP as u32, -2.45)], ..RowExtras::default() }, ..Case::new(1, 8) };
    let cases = [bias, Case::new(2, 10)];
    let (off, _) = lossless(&cases);
    edits_matter(&off, &cases[..1]);
}

#[test]
fn mtp_commits_what_a_grammar_commits_without_it() {
    let constrained = Case { grammar: Some(alternate), ..Case::new(1, 7) };
    let other = Case { grammar: Some(alternate), max_out: 12, ..Case::new(2, 12) };
    let cases = [constrained, other, Case::new(3, 9)];
    let (off, _) = lossless(&cases);
    edits_matter(&off, &cases[..2]);
}

#[test]
fn mtp_commits_what_min_new_tokens_commits_without_it() {
    // The stop id comes at the 15th output token; min_new_tokens holds it off past the 18th.
    let held = Case { min_new: 18, ..Case::new(1, 9) };
    // The stop id at output position 11 (16) is allowed from position 10 (16) on: the verify from position 9 (14)
    // reaches it with fewer tokens out than min_new_tokens, so its rows must count the drafts before them.
    let edge = Case { min_new: 10, ..Case::new(2, 12) };
    let later = Case { min_new: 16, ..Case::new(3, 7) };
    let cases = [held, edge, later, Case::new(4, 9)];
    let (off, _) = lossless(&cases);
    assert_eq!((off[&4].tokens.len(), off[&4].end.clone()), (15, Some(End::Stop)));
    assert_eq!((off[&2].tokens.len(), off[&2].end.clone()), (12, Some(End::Stop)));
    assert_eq!((off[&3].tokens.len(), off[&3].end.clone()), (17, Some(End::Stop)));
    assert!(off[&1].tokens[..18].iter().all(|&t| t != STOP));
    edits_matter(&off, &cases[..1]);
}

#[test]
fn mtp_logprobs_are_those_without_it() {
    let asks = Case { extras: RowExtras { logprobs: true, ..RowExtras::default() }, ..Case::new(1, 7) };
    let cases = [asks.clone(), Case::new(2, 10)];
    let (off, _) = lossless(&cases);
    let (on, _) = serve(&cases, Some(&off));
    // Each token's logprob is its row's log-softmax: the row of the context it was sampled after.
    let o = &on[&1];
    assert_eq!(o.logprobs.len(), o.tokens.len());
    for (k, &t) in o.tokens.iter().enumerate() {
        let ctx: Vec<i64> = asks.prompt.iter().chain(&o.tokens[..k]).copied().collect();
        assert_eq!(o.logprobs[k].0, host_log_softmax(&model(&ctx), 1.0)[t as usize].to_bits(), "token {k}");
    }
    // Logprobs change no token.
    assert_eq!(off[&1].tokens, serve(&[asks.plain()], None).0[&1].tokens);
}

/// The temperature of a request with top-k 1 changes its logprobs, not its tokens: the same with MTP, in a batch
/// where every request is greedy and in one that samples.
#[test]
fn mtp_logprobs_of_a_top_1_request_keep_its_temperature() {
    let top_1 = RowSampling { temperature: 0.5, top_p: 1.0, top_k: 1, min_p: 0.0, seed: 3 };
    let asks = Case { extras: RowExtras { logprobs: true, ..RowExtras::default() }, params: Some(top_1), ..Case::new(1, 7) };
    let (off, _) = lossless(&[asks.clone(), Case::new(2, 10)]);
    let samples = Case { params: Some(RowSampling { top_k: -1, ..top_1 }), ..Case::new(2, 10) };
    let cases = [asks.clone(), samples];
    let (on, _) = serve(&cases, Some(&serve(&cases, None).0));
    for o in [&off[&1], &on[&1]] {
        assert_eq!(o.tokens, off[&1].tokens);
        for (k, &t) in o.tokens.iter().enumerate() {
            let ctx: Vec<i64> = asks.prompt.iter().chain(&o.tokens[..k]).copied().collect();
            assert!(close(o.logprobs[k].0, host_log_softmax(&model(&ctx), 0.5)[t as usize].to_bits()), "token {k}");
        }
    }
}

/// `min_p` binds every token, with and without MTP: each committed token is in the support of the row it was
/// sampled from, from the first (the row sampler's) through the accepted drafts and the verify's own tokens.
#[test]
fn min_p_binds_every_token_with_and_without_mtp() {
    let case = |key: u64, min_p: f32| Case { params: Some(RowSampling { temperature: 1.0, top_p: 1.0, top_k: -1, min_p, seed: 40 + key }), ..Case::new(key, 6 + key as usize) };
    // The tokens of `out` outside the support `min_p` gives their rows, the first token apart.
    let outside = |c: &Case, out: &Outcome, min_p: f32| -> (usize, usize) {
        let s = RowSampling { min_p, ..c.params.unwrap() };
        let bad: Vec<bool> = (0..out.tokens.len())
            .map(|k| {
                let ctx: Vec<i64> = c.prompt.iter().chain(&out.tokens[..k]).copied().collect();
                host_filter(&host_softmax(&model(&ctx), s.temperature), &s)[out.tokens[k] as usize] == 0.0
            })
            .collect();
        (usize::from(bad[0]), bad[1..].iter().filter(|&&b| b).count())
    };
    let serve_both = |min_p: f32| {
        let cases = [case(1, min_p), case(2, min_p), case(3, min_p)];
        let (off, _) = serve(&cases, None);
        let (on, seen) = serve(&cases, Some(&off));
        (cases, off, on, seen)
    };
    // Without min_p both leave the supports checked below, or the checks would show nothing.
    let (cases, off, on, _) = serve_both(0.0);
    for min_p in [0.05, 0.5, 1.0] {
        for run in [&off, &on] {
            assert!(cases.iter().map(|c| outside(c, &run[&c.key], min_p).1).sum::<usize>() > 10, "min_p {min_p}");
        }
    }
    let mut runs = [0u64; DRAFT_TOKENS];
    for min_p in [0.05, 0.5, 1.0] {
        let (cases, off, on, seen) = serve_both(min_p);
        for c in &cases {
            assert_eq!(outside(c, &off[&c.key], min_p), (0, 0), "min_p {min_p} without MTP, request {}", c.key);
            assert_eq!(outside(c, &on[&c.key], min_p), (0, 0), "min_p {min_p} with MTP, request {}", c.key);
            if min_p == 1.0 {
                // Only the most likely token is left.
                assert_eq!(on[&c.key].tokens, off[&c.key].tokens);
            }
        }
        runs.iter_mut().zip(seen.runs).for_each(|(r, n)| *r += n);
    }
    assert!(runs.iter().all(|&n| n > 0), "verifies by run length: {runs:?}");
}

/// Every edit at once, in a batch with a request whose prompt takes two extend steps (its unfinished piece is
/// sampled with MTP, with the edits of an empty output) and one without edits.
#[test]
fn mtp_commits_what_every_edit_commits_without_it() {
    let cases = every_edit();
    let (off, _) = lossless(&cases);
    edits_matter(&off, &cases[..2]);
}

fn every_edit() -> [Case; 3] {
    let all = Case {
        extras: RowExtras {
            frequency_penalty: 0.21,
            presence_penalty: 0.4,
            repetition_penalty: 1.3,
            logit_bias: vec![(104, 0.7), (STOP as u32, -1.05)],
            logprobs: true,
        },
        min_new: 6,
        grammar: Some(alternate),
        ..Case::new(1, 7)
    };
    let long = Case { extras: RowExtras { logit_bias: vec![(109, 0.66)], ..RowExtras::default() }, min_new: 10, ..Case::new(2, CHUNK + 300) };
    [all, long, Case::new(3, 9)]
}

/// The verify edit check: on the fake device every kind of edit and the logprobs are compared and nothing
/// differs; a bit off in the edits, or a logprob off, is found and named.
#[test]
fn the_verify_edit_check_compares_every_edit_and_finds_a_fault() {
    let cases = every_edit();
    let (off, _) = serve(&cases, None);
    let (on, seen) = serve_with(&cases, Some(&off), Some((false, false)));
    assert_eq!(on.values().map(|o| &o.tokens).collect::<Vec<_>>(), off.values().map(|o| &o.tokens).collect::<Vec<_>>());
    let c = seen.check.expect("the check ran");
    let covered = [c.steps, c.rows, c.penalty_rows, c.draft_rows, c.masked_rows, c.bitmask_rows, c.bias_rows, c.slots, c.logprob_rows];
    assert!(covered.iter().all(|&n| n > 0), "{c:?}");
    assert_eq!((c.rows_differ, c.slots_differ, c.logprob_bad, c.first.clone()), (0, 0, 0, None), "{c:?}");
    for faults in [(true, false), (false, true)] {
        let (_, seen) = serve_with(&cases, Some(&off), Some(faults));
        let c = seen.check.expect("the check ran");
        assert!(if faults.0 { c.rows_differ > 0 } else { c.logprob_bad > 0 && c.logprob_max_err > 0.005 }, "{faults:?}: {c:?}");
        assert!(c.first.is_some(), "{faults:?}");
    }
}

/// A grammar that allows only the stop id where `min_new_tokens` masks it: without MTP the request ends with
/// the front end's error at that position. With MTP the mask line that reaches the position after drafts is cut
/// there, the verify keeps only the tokens before it, and the request ends at the same position with the same
/// error.
#[test]
fn a_dead_position_after_drafts_ends_the_request_where_it_ends_without_mtp() {
    let dead = Case { grammar: Some(stop_sixth), min_new: 8, ..Case::new(1, 8) };
    let penalized = Case { extras: RowExtras { presence_penalty: 0.4, ..RowExtras::default() }, ..Case::new(2, 9) };
    let (off, seen) = lossless(&[dead, penalized]);
    assert_eq!((off[&1].tokens.len(), off[&1].end.clone()), (5, Some(End::Error(NO_NEXT_TOKEN))));
    assert!(seen.cuts > 0 && seen.cut_runs > 0, "{seen:?}");
}
