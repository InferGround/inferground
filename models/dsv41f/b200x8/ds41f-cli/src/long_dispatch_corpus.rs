//! `long-dispatch-corpus`: the corpus of the long-dispatch equivalence check and its CPU proof.
//!
//! The check compares, on the deterministic backend, each request's greedy tokens and logprobs
//! between the default long dispatches (one long prompt per dispatch, the 1M tier's 2048 rows)
//! and long dispatches of 16384 rows that take several long prompts (`DS41F_LONG_PACK`). The
//! backend gives the same bits whatever the batch, except where a row's DeepSelect top-k call
//! changes its launch configuration: DeepSelect runs a call of at most 148 rows (the SM count) in
//! one wave and a larger one in several, and the two may break ties differently. So the check
//! holds for a corpus in which every row of every request lands, under both schedules, in calls on
//! the same side of that bound. This module generates such a corpus and proves it on the real
//! scheduler: every rank's requests, in randomized arrival orders and group decisions, under both
//! schedules (and with the long tails packed, reported only), with each dispatch's index selection
//! chunked as the engine chunks it, at the default plane bound and at a forced 512 MiB one.
//!
//! Sufficient properties, also checked directly: long prompts have `(L - 144) % 2048 == 0`, so the
//! default schedule cuts them into full 2048-row producer chunks and both schedules into multiples
//! of 1024 rows (`DS41F_OSS_CHUNK_ALIGN=1024`), and their 144-row tails run alone; short prompts
//! (149..=2048 tokens) run whole as tails, alone or together, always above the bound; at most 24
//! requests per rank keep every verify step at most 144 rows (6 per request).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::{json, Value};

use super::decode_scheduler::{yoco_tail_rows, DecodeScheduler, LongDispatch, Phase, Work, LONG_PREFILL_MAX_SUM_K};
use crate::model40::{index_chunk_rows_in, index_plane_row_bytes, INDEX_PLANE_BYTES, INDEX_SELECT_ONE_WAVE_ROWS};

const FORMAT: &str = "v41f-long-dispatch-corpus/1";
pub(crate) const RANKS: usize = 8;
const YOCO_KEEP: usize = 140;
const PACKED_BUDGET: usize = 65536;
const SHORT_PROMPT_MAX: usize = 2048;
const CONTEXT: usize = 1 << 20;
/// The 1M tier's and the 32K tier's context limits (`layer0::CONTEXT_TIERS`).
const LONG_LIMIT: usize = CONTEXT + 16;
const SHORT_LIMIT: usize = 32768 + 16;
const CHUNK_ALIGN: usize = 1024;
/// Long dispatch rows of the default schedule (the 1M tier's packed budget) and of the packed one.
const DEFAULT_LONG_ROWS: usize = 2048;
const PACKED_LONG_ROWS: usize = 16384;
/// Verify rows per decoding request (nextn 5 plus the bonus row) and the most requests per rank.
const VERIFY_ROWS: usize = 6;
const MAX_REQUESTS_PER_RANK: usize = INDEX_SELECT_ONE_WAVE_ROWS / VERIFY_ROWS;
/// The forced plane bound of the chunking arm (`DS41F_INDEX_PLANE_MB=512`).
const FORCED_PLANE_BYTES: usize = 512 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    pub id: usize,
    pub rank: usize,
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    pub token_seed: u64,
}

/// The schedules compared: the default, the packed long dispatches, and the packed long tails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Default,
    LongPack,
    TailsPacked,
}

impl Arm {
    fn long_rows(self) -> usize {
        if self == Self::Default { DEFAULT_LONG_ROWS } else { PACKED_LONG_ROWS }
    }

    fn long_dispatch(self) -> LongDispatch {
        LongDispatch {
            long_pack: self != Self::Default,
            long_tails_packed: self == Self::TailsPacked,
            max_sum_k: LONG_PREFILL_MAX_SUM_K,
            upgrade_headroom: false,
            short_first: false,
        }
    }
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `low..=high`.
    fn between(&mut self, low: usize, high: usize) -> usize {
        low + (self.next() % (high - low + 1) as u64) as usize
    }
}

/// Corpus shape: per rank `longs` long prompts of 40,960..=`max_long` tokens and `shorts` short ones.
pub(crate) struct Shape {
    pub longs: usize,
    pub shorts: usize,
    pub max_long: usize,
    pub max_tokens: usize,
}

pub(crate) fn generate(seed: u64, shape: &Shape) -> Vec<Request> {
    let mut rng = Rng::new(seed);
    let tail = yoco_tail_rows(YOCO_KEEP);
    let (low, high) = (40_960usize.div_ceil(DEFAULT_LONG_ROWS), (shape.max_long - tail) / DEFAULT_LONG_ROWS);
    let mut requests = Vec::new();
    for rank in 0..RANKS {
        for k in 0..shape.longs + shape.shorts {
            let prompt_tokens = if k < shape.longs {
                rng.between(low, high.max(low)) * DEFAULT_LONG_ROWS + tail
            } else {
                rng.between(INDEX_SELECT_ONE_WAVE_ROWS + 4, SHORT_PROMPT_MAX)
            };
            requests.push(Request { id: requests.len(), rank, prompt_tokens, max_tokens: shape.max_tokens, token_seed: rng.next() >> 1 });
        }
    }
    requests
}

pub(crate) fn to_json(seed: u64, requests: &[Request]) -> Value {
    json!({
        "format": FORMAT, "seed": seed, "ranks": RANKS,
        "requests": requests.iter().map(|r| json!({
            "id": r.id, "rank": r.rank, "kind": if is_long(r.prompt_tokens) { "long" } else { "short" },
            "prompt_tokens": r.prompt_tokens, "max_tokens": r.max_tokens, "token_seed": r.token_seed,
        })).collect::<Vec<_>>(),
    })
}

fn from_json(value: &Value) -> Result<Vec<Request>, String> {
    if value["format"] != FORMAT || value["ranks"] != RANKS {
        return Err(format!("not a {FORMAT} corpus of {RANKS} ranks"));
    }
    let field = |r: &Value, name: &str| r[name].as_u64().ok_or_else(|| format!("request field {name}: {r}"));
    value["requests"].as_array().ok_or("no requests")?.iter().map(|r| Ok(Request {
        id: field(r, "id")? as usize,
        rank: field(r, "rank")? as usize,
        prompt_tokens: field(r, "prompt_tokens")? as usize,
        max_tokens: field(r, "max_tokens")? as usize,
        token_seed: field(r, "token_seed")?,
    })).collect()
}

fn is_long(prompt_tokens: usize) -> bool {
    prompt_tokens > SHORT_LIMIT
}

/// The corpus properties the proof rests on; the first violation.
fn check_properties(requests: &[Request]) -> Result<(), String> {
    let tail = yoco_tail_rows(YOCO_KEEP);
    let mut ids = std::collections::BTreeSet::new();
    let mut per_rank = [0usize; RANKS];
    for r in requests {
        if !ids.insert(r.id) || r.rank >= RANKS || r.max_tokens == 0 {
            return Err(format!("request {}: duplicate id, rank out of range or no output", r.id));
        }
        per_rank[r.rank] += 1;
        let len = r.prompt_tokens;
        let ok = if is_long(len) {
            (len - tail).is_multiple_of(DEFAULT_LONG_ROWS) && len + r.max_tokens <= CONTEXT
        } else {
            len > INDEX_SELECT_ONE_WAVE_ROWS && len > tail && len <= SHORT_PROMPT_MAX
        };
        if !ok {
            return Err(format!("request {} of {len} tokens: a long prompt needs (L - {tail}) % {DEFAULT_LONG_ROWS} == 0 \
                                and L + max_tokens <= {CONTEXT}, a short one {}..={SHORT_PROMPT_MAX} tokens",
                               r.id, INDEX_SELECT_ONE_WAVE_ROWS + 1));
        }
    }
    if let Some(rank) = per_rank.iter().position(|&n| n > MAX_REQUESTS_PER_RANK) {
        return Err(format!("rank {rank} has {} requests, more than {MAX_REQUESTS_PER_RANK}", per_rank[rank]));
    }
    Ok(())
}

/// Per request, the DeepSelect side of each of its rows: ranges `[start, end)` with whether their
/// dispatch's calls run above the one-wave bound, merged.
type Classes = BTreeMap<usize, Vec<(usize, usize, bool)>>;

#[derive(Default)]
struct Stats {
    dispatches: usize,
    long_dispatches: usize,
    max_long_rows: usize,
    max_long_requests: usize,
    chunked: usize,
}

fn scheduler(arm: Arm) -> Result<DecodeScheduler, String> {
    let mut s = DecodeScheduler::new_g1024()?;
    s.set_yoco_keep(YOCO_KEEP)?;
    s.set_packed_budget(PACKED_BUDGET);
    s.set_variable_length(Some(CONTEXT), true, CHUNK_ALIGN);
    s.set_short_prompt_max(SHORT_PROMPT_MAX);
    let rows = arm.long_rows();
    s.set_long_prefill(SHORT_LIMIT, rows, rows.div_ceil(2048) as u64);
    s.set_long_dispatch(arm.long_dispatch());
    Ok(s)
}

/// The index selection of a dispatch of `n` rows keeps every chunk on `n`'s side of the bound, at
/// both plane bounds, at ratio 2 and (tails: the candidate source and its consumers) ratio 1.
fn check_chunks(n: usize, long: bool, tail: bool, stats: &mut Stats) -> Result<(), String> {
    let limit = if long { LONG_LIMIT } else { SHORT_LIMIT };
    let above = n > INDEX_SELECT_ONE_WAVE_ROWS;
    for ratio in if tail { &[2, 1][..] } else { &[2][..] } {
        let row_bytes = index_plane_row_bytes(limit, *ratio);
        for (plane, whole) in [(INDEX_PLANE_BYTES, crate::layer0::index_plane_rows(limit)), (FORCED_PLANE_BYTES, 0)] {
            let chunk = index_chunk_rows_in(n, row_bytes, plane, whole);
            if chunk == 0 {
                continue;
            }
            stats.chunked += 1;
            let last = n - (n.div_ceil(chunk) - 1) * chunk;
            if (chunk > INDEX_SELECT_ONE_WAVE_ROWS) != above || (last > INDEX_SELECT_ONE_WAVE_ROWS) != above {
                return Err(format!("{n} rows at ratio {ratio} chunk into {chunk} and {last}"));
            }
        }
    }
    Ok(())
}

/// One rank's requests under `arm`, arriving in a random order at random steps, with random group
/// decisions (prefill or decode, a tail dispatch elected by another rank, the group idle or not,
/// verify steps of 1..=6 tokens a row).
fn simulate(arm: Arm, requests: &[&Request], rng: &mut Rng, stats: &mut Stats) -> Result<Classes, String> {
    let mut s = scheduler(arm)?;
    let mut arrivals: Vec<(usize, u64, &Request)> =
        requests.iter().map(|r| (rng.between(0, 60), rng.next(), *r)).collect();
    arrivals.sort_by_key(|&(at, order, _)| (at, order));
    let long_of: BTreeMap<usize, bool> = requests.iter().map(|r| (r.id, is_long(r.prompt_tokens))).collect();
    let mut classes = Classes::new();
    let mut next = 0;
    for step in 0..2_000_000usize {
        while next < arrivals.len() && arrivals[next].0 <= step {
            let r = arrivals[next].2;
            s.submit_with_output(r.id, r.prompt_tokens, r.max_tokens)?;
            next += 1;
        }
        if next == arrivals.len() && !s.has_unfinished() {
            return Ok(classes);
        }
        s.set_group_decode_idle(rng.between(0, 1) == 0);
        if s.wants_prefill(true) && rng.between(0, 3) != 0 {
            s.elect_prefill_kind(s.has_ready_tail() || rng.between(0, 7) == 0);
            let dispatch = s.plan(Phase::Prefill, true);
            if let Work::Prefill(rows) = &dispatch.work {
                if !rows.is_empty() {
                    let n: usize = rows.iter().map(|row| row.tokens.len()).sum();
                    let long = rows.iter().any(|row| long_of[&row.request]);
                    let tail = rows[0].finishes_prompt;
                    if rows.iter().any(|row| row.finishes_prompt != tail) {
                        return Err("a dispatch mixes producer and tail rows".into());
                    }
                    check_chunks(n, long, tail, stats)?;
                    stats.dispatches += 1;
                    if long {
                        stats.long_dispatches += 1;
                        stats.max_long_rows = stats.max_long_rows.max(n);
                        stats.max_long_requests = stats.max_long_requests.max(rows.len());
                    }
                    for row in rows {
                        classes.entry(row.request).or_default()
                            .push((row.tokens.start, row.tokens.end, n > INDEX_SELECT_ONE_WAVE_ROWS));
                    }
                    s.commit(dispatch)?;
                    continue;
                }
            }
        }
        let dispatch = s.plan(Phase::Decode, true);
        let counts = match &dispatch.work {
            Work::Decode { rows, .. } if !rows.is_empty() => {
                if rows.len() * VERIFY_ROWS > INDEX_SELECT_ONE_WAVE_ROWS {
                    return Err(format!("a verify step of {} rows", rows.len() * VERIFY_ROWS));
                }
                Some(rows.iter().map(|_| rng.between(1, VERIFY_ROWS)).collect::<Vec<_>>())
            }
            _ => None,
        };
        match counts {
            Some(counts) => s.commit_with_counts(dispatch, Some(counts.as_slice()))?,
            None => s.commit(dispatch)?,
        };
    }
    Err("the rank did not drain".into())
}

/// Sorts and merges each request's ranges and checks they cover its prompt once.
fn canonical(mut classes: Classes, requests: &[&Request]) -> Result<Classes, String> {
    for r in requests {
        let ranges = classes.get_mut(&r.id).ok_or_else(|| format!("request {} never prefilled", r.id))?;
        ranges.sort();
        let mut merged: Vec<(usize, usize, bool)> = Vec::new();
        let mut at = 0;
        for &(start, end, above) in ranges.iter() {
            if start != at {
                return Err(format!("request {} rows {at}..{start} not covered once", r.id));
            }
            at = end;
            match merged.last_mut() {
                Some(last) if last.2 == above => last.1 = end,
                _ => merged.push((start, end, above)),
            }
        }
        if at != r.prompt_tokens {
            return Err(format!("request {} prefilled {at} of {} rows", r.id, r.prompt_tokens));
        }
        *ranges = merged;
    }
    Ok(classes)
}

pub(crate) struct Report {
    pub pass: bool,
    pub summary: Value,
}

/// The proof over `trials` randomized runs per rank and schedule.
pub(crate) fn check(requests: &[Request], trials: usize, seed: u64) -> Report {
    let fail = |reason: String| Report { pass: false, summary: json!({"reason": reason}) };
    if let Err(reason) = check_properties(requests) {
        return fail(reason);
    }
    let mut rng = Rng::new(seed ^ 0x5eed);
    let mut stats: BTreeMap<&str, Stats> = BTreeMap::new();
    let mut tails_packed_changed = 0usize;
    for rank in 0..RANKS {
        let mine: Vec<&Request> = requests.iter().filter(|r| r.rank == rank).collect();
        if mine.is_empty() {
            continue;
        }
        let mut reference: Option<Classes> = None;
        for trial in 0..trials {
            for (name, arm) in [("default", Arm::Default), ("long_pack", Arm::LongPack), ("tails_packed", Arm::TailsPacked)] {
                let stat = stats.entry(name).or_default();
                let got = match simulate(arm, &mine, &mut rng, stat).and_then(|c| canonical(c, &mine)) {
                    Ok(got) => got,
                    Err(reason) => return fail(format!("rank {rank} trial {trial} {name}: {reason}")),
                };
                let Some(reference) = reference.as_ref() else {
                    reference = Some(got);
                    continue;
                };
                for r in &mine {
                    if got[&r.id] != reference[&r.id] {
                        if arm == Arm::TailsPacked {
                            tails_packed_changed += 1;
                            continue;
                        }
                        return fail(format!("rank {rank} trial {trial} {name}: request {} rows change their \
                                             DeepSelect side: {:?} against {:?}", r.id, got[&r.id], reference[&r.id]));
                    }
                }
            }
        }
    }
    let arm_stats = |s: &Stats| json!({"dispatches": s.dispatches, "long_dispatches": s.long_dispatches,
        "max_long_rows": s.max_long_rows, "max_long_requests": s.max_long_requests, "chunked_selections": s.chunked});
    Report {
        pass: true,
        summary: json!({
            "requests": requests.len(), "trials": trials,
            "long": requests.iter().filter(|r| is_long(r.prompt_tokens)).count(),
            "prompt_tokens": requests.iter().map(|r| r.prompt_tokens).sum::<usize>(),
            "arms": stats.iter().map(|(name, s)| (name.to_string(), arm_stats(s))).collect::<serde_json::Map<_, _>>(),
            "tails_packed_requests_changed": tails_packed_changed,
        }),
    }
}

pub(crate) fn run(args: &[String]) -> ExitCode {
    const USAGE: &str = "usage: long-dispatch-corpus --seed S [--longs N] [--shorts N] [--max-long TOKENS] \
                         [--max-tokens N] [--trials T] --out FILE | --check FILE [--trials T]";
    let result = (|| -> Result<bool, String> {
        let (mut seed, mut out, mut check_file, mut trials) = (None, None, None, 12usize);
        let mut shape = Shape { longs: 4, shorts: 2, max_long: 204_944, max_tokens: 64 };
        let mut it = args.iter();
        while let Some(flag) = it.next() {
            let value = it.next().ok_or(USAGE)?;
            let number = || value.parse::<usize>().map_err(|_| format!("{flag}: not a number: {value}"));
            match flag.as_str() {
                "--seed" => seed = Some(number()? as u64),
                "--longs" => shape.longs = number()?,
                "--shorts" => shape.shorts = number()?,
                "--max-long" => shape.max_long = number()?,
                "--max-tokens" => shape.max_tokens = number()?,
                "--trials" => trials = number()?.max(1),
                "--out" => out = Some(PathBuf::from(value)),
                "--check" => check_file = Some(PathBuf::from(value)),
                _ => return Err(USAGE.into()),
            }
        }
        let (bytes, path, seed) = match (out, check_file, seed) {
            (Some(out), None, Some(seed)) => {
                let corpus = to_json(seed, &generate(seed, &shape));
                let mut bytes = serde_json::to_vec_pretty(&corpus).map_err(|e| e.to_string())?;
                bytes.push(b'\n');
                std::fs::OpenOptions::new().write(true).create_new(true).open(&out)
                    .and_then(|mut f| std::io::Write::write_all(&mut f, &bytes))
                    .map_err(|e| format!("{}: {e}", out.display()))?;
                (bytes, out, seed)
            }
            (None, Some(file), _) => {
                let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
                let seed = serde_json::from_slice::<Value>(&bytes).ok().and_then(|v| v["seed"].as_u64()).unwrap_or(0);
                (bytes, file, seed)
            }
            _ => return Err(USAGE.into()),
        };
        let corpus: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let report = check(&from_json(&corpus)?, trials, seed);
        let verdict = if report.pass { "PASS" } else { "FAIL" };
        println!("LONG-DISPATCH-CORPUS verdict={verdict} sha256={} file={} {}",
                 crate::tapio::sha256_hex(&bytes), path.display(), report.summary);
        Ok(report.pass)
    })();
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("long-dispatch-corpus: {error}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> Shape {
        Shape { longs: 4, shorts: 2, max_long: 204_944, max_tokens: 64 }
    }

    #[test]
    fn a_generated_corpus_keeps_every_row_on_its_deepselect_side() {
        let requests = generate(7, &shape());
        assert_eq!(requests.len(), RANKS * 6);
        let report = check(&requests, 3, 7);
        assert!(report.pass, "{}", report.summary);
        let arms = &report.summary["arms"];
        assert!(arms["long_pack"]["max_long_requests"].as_u64() > Some(1), "{}", report.summary);
        assert!(arms["long_pack"]["max_long_rows"].as_u64() > Some(DEFAULT_LONG_ROWS as u64), "{}", report.summary);
        assert_eq!(arms["default"]["max_long_rows"], DEFAULT_LONG_ROWS);
        assert!(arms["long_pack"]["chunked_selections"].as_u64() > Some(0));
        let round = from_json(&to_json(7, &requests)).unwrap();
        assert_eq!(round, requests);
    }

    /// A long prompt whose last default chunk is short and a short prompt at the bound are
    /// refused by the properties.
    #[test]
    fn corpus_properties_refuse_the_variant_changing_shapes() {
        let mut requests = generate(3, &shape());
        requests[0].prompt_tokens += 100;
        assert!(check(&requests, 1, 3).summary["reason"].as_str().unwrap().contains("request 0"));
        let mut requests = generate(3, &shape());
        let short = requests.iter_mut().find(|r| !is_long(r.prompt_tokens)).unwrap();
        short.prompt_tokens = 148;
        assert!(!check(&requests, 1, 3).pass);
        let mut requests = generate(3, &Shape { longs: 20, shorts: 5, ..shape() });
        requests.truncate(25);
        assert!(check(&requests, 1, 3).summary["reason"].as_str().unwrap().contains("more than 24"));
    }

    /// The tails-packed schedule is simulated and reported, not judged: long tails that are ready
    /// together (cache hits, which this corpus has none of) would change sides.
    #[test]
    fn the_tails_packed_schedule_is_reported() {
        let requests = generate(11, &Shape { longs: 6, shorts: 0, max_long: 61_584, max_tokens: 64 });
        let report = check(&requests, 2, 11);
        assert!(report.pass, "{}", report.summary);
        assert!(report.summary["tails_packed_requests_changed"].is_u64());
        assert!(report.summary["arms"]["tails_packed"]["dispatches"].as_u64() > Some(0));
    }
}
