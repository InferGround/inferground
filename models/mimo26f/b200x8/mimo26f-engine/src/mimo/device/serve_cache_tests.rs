//! The scheduler with the prefix cache, on a shadow of the two KV pools: each slot holds a number for the
//! namespace and the tokens up to its position, written when a step writes the slot. Every step checks that
//! the slots its queries read hold the request's own tokens, that no step writes a cached page, and that
//! every page is the free list's, one request's or the cache's.
//!
//! With MTP a decode step is a verify: each request writes four positions from its last token (its token and
//! its three drafts, which are right or wrong by a fixed pattern) and keeps the run the greedy accept step
//! gives, so its output is the same answer. The draft heads' pools are indexed by the sliding-window pages and
//! written at the same positions, so the sliding-window shadow stands for them too.
//!
//! With a host tier the shadow pools are copied to and from host pages by a copier of their own
//! ([`ShadowCopier`]), so a step that reads a page loaded back checks that it holds the request's tokens.

use std::sync::Mutex;

use inferground_cache::spec::PoolName;

use super::*;
use crate::mimo::device::host_tier::{AnyCopier, HostTier, PageCopier};

const GA: usize = 160;
const SWA: usize = 48;

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The number of every position of `tokens` in the namespace of `salt`.
fn tags(tokens: &[i64], salt: Option<&str>) -> Vec<u64> {
    let mut h = salt.unwrap_or("").bytes().fold(1, |h, b| mix(h ^ u64::from(b)));
    tokens.iter().map(|&t| { h = mix(h ^ t as u64); h }).collect()
}

/// The token the shadow model samples after a position: 7 (the stop id) now and then.
fn next_token(tag: u64) -> i64 {
    match tag % 41 {
        0 => 7,
        r => 100 + r as i64 % 9,
    }
}

/// What the shadow model answers: the tokens until the stop id or the cap.
fn answer(ids: &[i64], salt: Option<&str>, cap: usize) -> Vec<i64> {
    let mut all = ids.to_vec();
    loop {
        let t = next_token(*tags(&all, salt).last().unwrap());
        all.push(t);
        if t == 7 || all.len() - ids.len() == cap {
            return all.split_off(ids.len());
        }
    }
}

struct Rank {
    s: ServeSched,
    ga: Vec<u64>,
    swa: Vec<u64>,
    step: usize,
    /// The tokens sent per key, and the hits.
    out: HashMap<u64, Vec<i64>>,
    hits: HashMap<u64, usize>,
    /// The last step's plan: (key, start, rows).
    plan: Vec<(u64, usize, usize)>,
    mtp: bool,
    /// Keys a sliding-window query reads, itself included.
    keys: usize,
    /// With a host tier: the pools its copier reads and writes, kept equal to `ga` and `swa` around every call
    /// that may copy ([`Rank::sched`]).
    shadow: Option<ShadowPools>,
}

/// The (full-attention, sliding-window) shadow pools a host tier's copier reads and writes.
type ShadowPools = Arc<Mutex<(Vec<u64>, Vec<u64>)>>;

/// The host tier's copier on the shadow pools: a host page holds a copy of a shadow page, copied at once.
struct ShadowCopier {
    pools: ShadowPools,
    host: Mutex<HashMap<(PoolName, u32), Vec<u64>>>,
}

impl PageCopier for ShadowCopier {
    type Stream = ();
    type Event = ();
    fn new_stream(&self) {}
    fn new_event(&self, _enable_timing: bool) {}
    fn record(&self, _event: &(), _stream: Option<&()>) {}
    fn wait_event(&self, _stream: Option<&()>, _event: &()) {}
    fn query(&self, _event: &()) -> bool {
        true
    }
    fn synchronize(&self, _stream: &()) {}
    fn synchronize_event(&self, _event: &()) {}
    fn copy(&self, _stream: &(), to_host: bool, pool: PoolName, pairs: &[(u32, u32)]) -> std::result::Result<(), String> {
        let mut pools = self.pools.lock().unwrap();
        let mut host = self.host.lock().unwrap();
        let device = if pool == PoolName::Kv { &mut pools.0 } else { &mut pools.1 };
        for &(d, h) in pairs {
            let page = d as usize * PAGE..(d as usize + 1) * PAGE;
            if to_host {
                host.insert((pool, h), device[page].to_vec());
            } else {
                let from = host.get(&(pool, h)).ok_or(format!("load of unbacked {pool:?} host {h}"))?;
                device[page].copy_from_slice(from);
            }
        }
        Ok(())
    }
}

/// Both sliding windows a server accepts: the default and the checkpoint's own.
const WINDOWS: [usize; 2] = [SWA_KEYS, SWA_KEYS - 1];

/// The drafts after `seq`: the answer's next three tokens, each wrong (moved by 1000) now and then.
fn drafts(seq: &[i64], salt: Option<&str>) -> [i64; 3] {
    let mut all = seq.to_vec();
    std::array::from_fn(|k| {
        let tag = *tags(&all, salt).last().unwrap();
        let t = next_token(tag);
        all.push(t);
        if mix(tag ^ k as u64) % 4 == 0 {
            t + 1000
        } else {
            t
        }
    })
}

/// The greedy accept step of a verify after `seq` with `drafts`: the drafts the answer agrees with, then the
/// answer's next token.
fn verify_run(seq: &[i64], drafts: [i64; 3], salt: Option<&str>) -> Vec<i64> {
    let mut all = seq.to_vec();
    let mut run = Vec::new();
    for j in 0..=3 {
        let t = next_token(*tags(&all, salt).last().unwrap());
        run.push(t);
        if j == 3 || drafts[j] != t {
            break;
        }
        all.push(t);
    }
    run
}

impl Rank {
    fn new(ga: usize, swa: usize, max_running: usize) -> Rank {
        Rank::with_keys(ga, swa, max_running, SWA_KEYS)
    }

    fn with_keys(ga: usize, swa: usize, max_running: usize, keys: usize) -> Rank {
        let s = ServeSched::new(ga, swa, max_running).with_swa_keys(keys).unwrap().with_prefix_cache().unwrap();
        let (out, hits) = (HashMap::new(), HashMap::new());
        Rank { s, ga: vec![0; ga * PAGE], swa: vec![0; swa * PAGE], step: 0, out, hits, plan: Vec::new(), mtp: false, keys, shadow: None }
    }

    /// A rank whose prefix cache has a host tier of `host` (full-attention pages, sliding-window units), copied
    /// by the shadow copier.
    fn with_host(ga: usize, swa: usize, max_running: usize, mtp: bool, keys: usize, host: (u32, u32)) -> Rank {
        let mut r = if mtp { Rank::mtp_with_keys(ga, swa, max_running, keys) } else { Rank::with_keys(ga, swa, max_running, keys) };
        let pools = Arc::new(Mutex::new((r.ga.clone(), r.swa.clone())));
        let copier = ShadowCopier { pools: Arc::clone(&pools), host: Mutex::default() };
        let tier = HostTier { ga_pages: host.0, swa_units: host.1, mtp, copier: AnyCopier::new(copier) };
        r.s = std::mem::replace(&mut r.s, ServeSched::new(1, 1, 1)).with_host_tier(tier).unwrap();
        r.shadow = Some(pools);
        r
    }

    /// `f` on the scheduler, the host tier's copies on the shadow pools in between.
    fn sched<T>(&mut self, f: impl FnOnce(&mut ServeSched) -> T) -> T {
        let Some(pools) = self.shadow.clone() else { return f(&mut self.s) };
        {
            let mut p = pools.lock().unwrap();
            p.0.copy_from_slice(&self.ga);
            p.1.copy_from_slice(&self.swa);
        }
        let out = f(&mut self.s);
        let p = pools.lock().unwrap();
        self.ga.copy_from_slice(&p.0);
        self.swa.copy_from_slice(&p.1);
        out
    }

    fn new_mtp(ga: usize, swa: usize, max_running: usize) -> Rank {
        Rank::mtp_with_keys(ga, swa, max_running, SWA_KEYS)
    }

    fn mtp_with_keys(ga: usize, swa: usize, max_running: usize, keys: usize) -> Rank {
        let mut r = Rank::with_keys(ga, swa, max_running, keys);
        r.s = std::mem::replace(&mut r.s, ServeSched::new(1, 1, 1)).with_mtp().unwrap();
        r.mtp = true;
        r
    }

    fn submit(&mut self, key: u64, ids: &[i64], max_out: usize, salt: Option<&str>) {
        let salt = salt.map(str::to_owned);
        self.s.submit(NewReq { key, ids: ids.to_vec(), max_out, stop: vec![7], logprobs: false, sampled: None, salt }).unwrap();
    }

    /// One step; false when the rank is idle.
    fn step(&mut self) -> std::result::Result<bool, String> {
        let step = self.step;
        // With the prefill delayer: another rank that has a prompt to take in two steps of three.
        let other = Ask { prefillable: !mix(step as u64).is_multiple_of(3), ..Ask::default() };
        let plan = self
            .sched(|s| {
                if let Some(ask) = s.prefill_ask(step)? {
                    s.prefill_verdict(&[ask, other], 0);
                }
                s.next(step)
            })
            .map_err(|e| e.to_string())?;
        self.step += 1;
        for (key, n) in self.s.take_hits() {
            self.hits.insert(key, n);
        }
        let verify = matches!(plan, Plan::Decode(_)) && self.mtp;
        let pieces: Vec<(usize, usize, usize)> = match &plan {
            Plan::Idle => Vec::new(),
            Plan::Extend(s) => s.iter().map(|x| (x.req, x.start, x.len)).collect(),
            Plan::Decode(_) if verify => self.s.verify_reqs(&plan).unwrap().into_iter().map(|v| (v.req, v.position, DRAFT_TOKENS)).collect(),
            Plan::Decode(_) => self.s.decode_rows(&plan).unwrap().into_iter().map(|(slot, _, pos)| (slot, pos, 1)).collect(),
        };
        self.plan = pieces.iter().map(|&(slot, a, n)| (self.s.req(slot).unwrap().new.key, a, n)).collect();
        // What each request feeds up to: its tokens, and in a verify its drafts.
        let fed: Vec<Vec<i64>> = pieces
            .iter()
            .map(|&(slot, ..)| {
                let q = self.s.req(slot).unwrap();
                let d: &[i64] = if verify { &q.drafts } else { &[] };
                [&q.new.ids[..], &q.out[..], d].concat()
            })
            .collect();
        let tagged: Vec<Vec<u64>> = pieces.iter().zip(&fed).map(|(&(slot, ..), f)| tags(f, self.s.req(slot).unwrap().new.salt.as_deref())).collect();
        for (&(slot, start, n), tag) in pieces.iter().zip(&tagged) {
            let (ga, swa) = self.s.pages(slot);
            for p in start..start + n {
                let (i, key) = (p / PAGE, self.s.req(slot).unwrap().new.key);
                let (g, w) = (ga.get(i).copied().unwrap_or(0), swa.get(i).copied().unwrap_or(0));
                if i < self.s.req(slot).unwrap().cached_pages || g == 0 || w == 0 {
                    return Err(format!("request {key} writes position {p} on pages {g} and {w} ({} cached)", self.s.req(slot).unwrap().cached_pages));
                }
                self.ga[ga[i] * PAGE + p % PAGE] = tag[p];
                self.swa[swa[i] * PAGE + p % PAGE] = tag[p];
            }
        }
        for (&(slot, start, n), tag) in pieces.iter().zip(&tagged) {
            let (ga, swa) = self.s.pages(slot);
            let wrong = |pool: &[u64], pages: &[usize], from: usize| (from..start + n).find(|&p| pages[p / PAGE] == 0 || pool[pages[p / PAGE] * PAGE + p % PAGE] != tag[p]);
            let key = self.s.req(slot).unwrap().new.key;
            if let Some(p) = wrong(&self.ga, ga, 0) {
                return Err(format!("request {key} at {start} reads another full-attention key at {p}"));
            }
            if let Some(p) = wrong(&self.swa, swa, start.saturating_sub(self.keys - 1)) {
                return Err(format!("request {key} at {start} reads another sliding-window key at {p}"));
            }
        }
        let items = if verify {
            let runs: Vec<Vec<i64>> = pieces
                .iter()
                .map(|&(slot, ..)| {
                    let q = self.s.req(slot).unwrap();
                    verify_run(&[&q.new.ids[..], &q.out[..]].concat(), q.drafts, q.new.salt.as_deref())
                })
                .collect();
            self.s.apply_verify(self.step - 1, &plan, &runs)
        } else {
            let sampled: Vec<Sampled> = pieces
                .iter()
                .zip(&tagged)
                .map(|(&(_, start, n), tag)| Sampled { id: next_token(tag[start + n - 1]), chosen_bits: 0, top: Vec::new() })
                .collect();
            self.s.apply(self.step - 1, &plan, &sampled)
        };
        for i in items.map_err(|e| e.to_string())? {
            self.out.entry(i.key).or_default().push(i.token);
        }
        if self.mtp {
            for &(slot, ..) in &pieces {
                let q = self.s.req(slot).unwrap();
                let d = drafts(&[&q.new.ids[..], &q.out[..]].concat(), q.new.salt.as_deref());
                self.s.set_drafts(slot, d).unwrap();
            }
        }
        self.accounts()?;
        Ok(plan != Plan::Idle)
    }

    /// Every page is the free list's, one request's or the cache's.
    fn accounts(&self) -> std::result::Result<(), String> {
        let cache = self.s.cache.as_ref().unwrap();
        cache.check()?;
        let held: Vec<&ServeReq> = self.s.reqs.iter().flatten().collect();
        let own_ga: usize = held.iter().map(|r| r.ga.len() - r.cached_pages.min(r.ga.len())).sum();
        let own_swa: usize = held.iter().map(|r| r.swa.iter().skip(r.cached_pages).filter(|&&p| p != 0).count()).sum();
        let (free, tree) = (self.s.free_pages(), cache.tokens());
        let total = (free.0 + own_ga + tree.0 / PAGE, free.1 + own_swa + tree.1 / PAGE);
        if total != (self.s.ga.capacity(), self.s.swa.capacity()) {
            return Err(format!("pages {total:?} of {:?}", (self.s.ga.capacity(), self.s.swa.capacity())));
        }
        let placed = held.iter().filter(|r| r.lease.is_some()).count();
        match cache.leases() == placed {
            true => Ok(()),
            false => Err(format!("{} leases for {placed} placed requests", cache.leases())),
        }
    }

    fn run(&mut self) {
        while self.step().unwrap() {}
    }

    /// Serves one request alone; the tokens it hit.
    fn serve(&mut self, key: u64, ids: &[i64], max_out: usize, salt: Option<&str>) -> usize {
        self.submit(key, ids, max_out, salt);
        self.run();
        assert_eq!(self.out[&key], answer(ids, salt, max_out), "request {key}");
        self.hits.get(&key).copied().unwrap_or(0)
    }
}

fn doc(seed: u64, n: usize) -> Vec<i64> {
    (0..n as u64).map(|i| 1000 + (mix(seed << 32 | i) % 5000) as i64).collect()
}

#[test]
fn a_repeated_prompt_reuses_every_whole_page_before_its_last_token() {
    for (keys, n) in WINDOWS.into_iter().flat_map(|k| [1usize, 2, 127, 128, 129, 255, 256, 257, 300, 2047, 2048, 2049, 2176, 4096, 4097, 5000].map(|n| (k, n))) {
        let mut r = Rank::with_keys(200, 200, 4, keys);
        let ids = doc(1, n);
        assert_eq!(r.serve(1, &ids, 1, None), 0);
        let want = (n - 1) / PAGE * PAGE;
        assert_eq!(r.serve(2, &ids, 5, None), want, "{n} tokens, {keys} keys");
        assert_eq!(r.serve(3, &ids, 5, None), want, "{n} tokens again, {keys} keys");
        assert_eq!(r.serve(4, &ids, 5, Some("other")), 0, "another namespace");
        let fed = n + answer(&ids, None, 5).len() - 1;
        assert_eq!(r.s.flush().unwrap().map(|t| t > 0), Some(fed >= PAGE));
        assert_eq!(r.s.free_pages(), (199, 199));
        assert_eq!(r.serve(5, &ids, 5, None), 0, "nothing after a flush");
    }
}

#[test]
fn a_hit_prefills_the_rest_alone() {
    let mut r = Rank::new(200, 200, 8);
    let a = doc(1, 2000);
    r.serve(1, &a, 1, None);
    // Seven prompts on the same 1920 tokens fit one step's budget: each has 100 rows left.
    for key in 2..9 {
        r.submit(key, &[&a[..1920], &doc(key, 100)[..]].concat(), 4, None);
    }
    r.step().unwrap();
    assert_eq!(r.plan, (2..9).map(|k| (k, 1920, 100)).collect::<Vec<_>>());
    r.run();
    for key in 2..9 {
        assert_eq!(r.out[&key], answer(&[&a[..1920], &doc(key, 100)[..]].concat(), None, 4));
    }
}

#[test]
fn an_answer_is_reused_by_the_next_turn() {
    let mut r = Rank::new(200, 200, 4);
    let mut ids = doc(3, 500);
    let cap = 200;
    r.serve(1, &ids, cap, None);
    ids.extend(answer(&ids, None, cap));
    // The last token was sampled, not fed: what is cached stops before it.
    let cached = (ids.len() - 1) / PAGE * PAGE;
    ids.extend(doc(4, 300));
    assert_eq!(r.serve(2, &ids, 3, None), cached);
}

/// What the front end's `/metrics` says of the rank: a cached page in use while a request reads it, once
/// however many read it, and none when no request is left; each placed prompt looked up once, whole.
#[test]
fn the_load_line_counts_the_pages_requests_hold_and_each_lookup_once() {
    let line = |running, kv_used, queried_tokens, hit_tokens| LoadLine { running, kv_used, lookups: Lookups { queried_tokens, hit_tokens } };
    let mut r = Rank::new(200, 200, 8);
    assert_eq!(r.s.load_line(), line(0, 0, 0, 0));
    let a = doc(1, 2000);
    r.serve(1, &a, 1, None);
    assert_eq!(r.s.load_line(), line(0, 0, 2000, 0), "15 pages are cached and nobody reads them");
    for key in [2, 3] {
        r.submit(key, &[&a[..1920], &doc(key, 100)[..]].concat(), 4, None);
    }
    assert_eq!(r.s.load_line(), line(0, 0, 2000, 0), "queued: no page, no lookup");
    r.step().unwrap();
    assert_eq!(r.s.load_line(), line(2, 17, 2000 + 2 * 2020, 2 * 1920), "the 15 shared pages and one of each request");
    r.run();
    assert_eq!(r.s.load_line(), line(0, 0, 2000 + 2 * 2020, 2 * 1920));
    // Without a prefix cache: the pages of the placed requests, and no lookup.
    let mut s = ServeSched::new(100, 100, 2);
    s.submit(NewReq { key: 1, ids: a, max_out: 4, stop: vec![7], logprobs: false, sampled: None, salt: None }).unwrap();
    s.next(0).unwrap();
    assert_eq!(s.load_line(), line(1, 16, 0, 0));
}

/// The window's page at a place where two prompts part was evicted when the first one moved on: the second
/// request computes it again, keeps it, and leaves it in the cache for the third.
#[test]
fn a_shared_prefix_is_reused_from_the_third_request_on() {
    let mut r = Rank::new(200, 200, 4);
    let a = doc(1, 5000);
    r.serve(1, &a, 4, None);
    let b = [&a[..1000], &doc(2, 1500)[..]].concat();
    assert_eq!(r.serve(2, &b, 4, None), 0, "the first 1000 tokens have no window page left");
    let c = [&a[..1000], &doc(3, 1500)[..]].concat();
    assert_eq!(r.serve(3, &c, 4, None), 896);
    assert_eq!(r.serve(4, &b, 4, None), 2432, "and the second prompt is cached whole");
}

#[test]
fn cancelled_requests_give_their_pages_back() {
    let mut r = Rank::new(GA, SWA, 4);
    let a = doc(1, 3000);
    r.serve(1, &a, 2, None);
    let held = r.s.free_pages();
    let b = [&a[..2560], &doc(2, 5000)[..]].concat();
    // Its prefill takes three steps; cancelled before its end nothing of it is cached.
    for (steps, hit) in [(1, 2560), (2, 2560), (3, 2560), (4, 7552), (9, 7552)] {
        r.submit(2, &b, 20, None);
        for _ in 0..steps {
            r.step().unwrap();
        }
        assert_eq!(r.hits[&2], hit, "cancelled after {steps} steps");
        r.s.cancel(2);
        r.run();
        assert_eq!(r.s.held(), 0);
        if steps < 3 {
            assert_eq!(r.s.free_pages(), held);
        }
    }
    assert!(r.s.flush().unwrap().unwrap() > 0);
    assert_eq!(r.s.free_pages(), (GA - 1, SWA - 1));
}

#[test]
fn a_flush_waits_for_every_request() {
    let mut r = Rank::new(GA, SWA, 4);
    r.submit(1, &doc(1, 300), 4, None);
    assert_eq!(r.s.flush().unwrap(), None, "queued");
    r.step().unwrap();
    assert_eq!(r.s.flush().unwrap(), None, "running");
    r.run();
    assert!(r.s.flush().unwrap().is_some());
    let mut off = ServeSched::new(100, 100, 4);
    assert_eq!(off.flush().unwrap(), Some(0), "without a cache there is nothing to drop");
    assert!(off.cache_json().is_null() && r.s.cache_json()["inserts"] == 1);
}

#[test]
fn cached_prefixes_make_room_for_requests_and_no_more() {
    let mut r = Rank::new(41, 200, 4);
    // Three prompts of 10 pages stay; the fourth request needs 26 of the 10 free pages and more.
    for key in 1..4 {
        r.serve(key, &doc(key, 1281), 1, None);
    }
    assert_eq!(r.s.free_pages().0, 10);
    assert_eq!(r.serve(4, &doc(4, 3200), 1, None), 0);
    // Oldest first: two prompts went; the third is still there.
    assert_eq!(r.serve(5, &doc(3, 1281), 1, None), 1280);
    assert_eq!(r.serve(6, &doc(1, 1281), 1, None), 0);
    assert!(r.s.cache_json()["evicted_tokens"].as_u64().unwrap() >= 2560);
}

#[test]
fn a_request_that_does_not_fit_yet_holds_nothing_and_evicts_nothing() {
    let mut r = Rank::new(41, 200, 4);
    r.serve(1, &doc(1, 641), 1, None);
    r.s.submit(NewReq { key: 2, ids: doc(2, 2000), max_out: 1900, stop: vec![], logprobs: false, sampled: None, salt: None }).unwrap();
    r.step().unwrap();
    // Request 3 needs 24 pages past its hit of 5: 5 are free and none can be evicted.
    r.submit(3, &[&doc(1, 640)[..], &doc(3, 100)[..]].concat(), 2900, None);
    for _ in 0..5 {
        r.step().unwrap();
        assert!(!r.hits.contains_key(&3));
    }
    assert_eq!(r.s.cache_json()["evictions"], 0);
    r.s.cancel(2);
    r.run();
    assert_eq!(r.hits[&3], 640, "its prefix was not evicted for it");
}

/// The GPU check's two arms: a cold prefill cut where the hit starts runs the hit's rows, step by step.
#[test]
fn the_split_hook_gives_a_cold_prefill_the_rows_of_a_hit() {
    let ids = doc(1, 5000);
    for l in [128usize, 2048, 3200, 4992] {
        let mut hit = Rank::new(200, 200, 4);
        hit.s = std::mem::replace(&mut hit.s, ServeSched::new(1, 1, 1)).with_test_hooks();
        hit.serve(1, &ids[..l + 1], 1, Some("x"));
        hit.submit(2, &ids, 3, Some("x"));
        hit.step().unwrap();
        assert_eq!(hit.hits[&2], l);
        let mut hit_plans = vec![hit.plan.clone()];
        while hit.step().unwrap() {
            hit_plans.push(hit.plan.clone());
        }
        let mut cold = Rank::new(200, 200, 4);
        cold.s = std::mem::replace(&mut cold.s, ServeSched::new(1, 1, 1)).with_test_hooks();
        let mut plans = Vec::new();
        cold.submit(2, &ids, 3, Some(&format!("mimo26f-test/split={l}/y")));
        while cold.step().unwrap() {
            plans.push(cold.plan.clone());
        }
        assert!(!cold.hits.contains_key(&2));
        let at = plans.iter().position(|p| p[0].1 == l).expect("a piece starts at the split");
        assert_eq!(plans[..at].iter().map(|p| p[0].2).sum::<usize>(), l);
        assert_eq!(plans[at..], hit_plans[..], "split at {l}");
    }
    // Without the switch a salt is only a salt.
    let mut r = Rank::new(200, 200, 4);
    r.submit(1, &ids[..600], 1, Some("mimo26f-test/split=256/y"));
    r.step().unwrap();
    assert_eq!(r.plan, vec![(1, 0, 600)]);
}

/// The GPU check's negative control: the hook's wrong page is one the hit reads.
#[test]
fn the_fault_hook_makes_a_hit_read_a_wrong_window_page() {
    for keys in WINDOWS {
        let mut r = Rank::with_keys(200, 200, 4, keys);
        r.s = std::mem::replace(&mut r.s, ServeSched::new(1, 1, 1)).with_test_hooks();
        let (ids, salt) = (doc(1, 1000), Some("mimo26f-test/swa-fault/1"));
        assert_eq!(r.serve(1, &ids, 4, salt), 0, "a miss is not touched");
        r.submit(2, &ids, 4, salt);
        let e = r.step().unwrap_err();
        // The first key the hit reads is the window's first: 128 before it with 129 keys, 127 with 128.
        let first = 896 - (keys - 1);
        assert!(e.contains(&format!("request 2 at 896 reads another sliding-window key at {first}")), "{keys} keys: {e}");
    }
    assert_eq!(TestHooks::of("mimo26f-test/split=12/a"), TestHooks { split: 12, swa_fault: false });
    assert_eq!(TestHooks::of("mimo26f-test/other"), TestHooks::default());
    assert_eq!(TestHooks::of("swa-fault"), TestHooks::default());
}

/// Many requests with shared prefixes, turns, namespaces and cancels in pools too small to keep them all.
#[test]
fn every_query_reads_its_own_tokens_under_load() {
    under_load(false, SWA_KEYS);
}

/// The same with the 128-key window.
#[test]
fn every_query_reads_its_own_tokens_under_load_128_keys() {
    under_load(false, SWA_KEYS - 1);
}

/// The same with MTP: every verify writes four positions, on the pages its request reserved. A verify reads the
/// keys from 127 before its first row to its last row, up to three window pages a request (two without MTP), so
/// the window pool has a page more per running request.
#[test]
fn every_query_reads_its_own_tokens_under_load_with_mtp() {
    under_load(true, SWA_KEYS);
}

/// The same with MTP and the 128-key window.
#[test]
fn every_query_reads_its_own_tokens_under_load_with_mtp_128_keys() {
    under_load(true, SWA_KEYS - 1);
}

fn under_load(mtp: bool, keys: usize) {
    under_load_with(mtp, keys, None, false);
}

/// `under_load` with a host tier of `host` (full-attention pages, sliding-window units), when given, and with
/// the shortest prefill first and the prefill delayer when `shortest_first`.
fn under_load_with(mtp: bool, keys: usize, host: Option<(u32, u32)>, shortest_first: bool) {
    // Without a host tier a running request locks the window pages its last prompt piece left in the tree, 17 at
    // most. The shortest prefill first runs five such at once, so there the pool holds them all, a piece and five
    // pages more a request.
    let swa = match (shortest_first, mtp) {
        (true, _) => 5 * (17 + 5) + 17,
        (false, true) => SWA + 5,
        (false, false) => SWA,
    };
    let mut total = (0usize, 0u64, 0u64, 0usize);
    let (mut host_hits, mut beside, mut held) = (0, 0, 0);
    for seed in 0..6u64 {
        let mut x = mix(seed + 77);
        let mut rnd = move |n: usize| { x = mix(x); (x % n as u64) as usize };
        let mut r = match host {
            Some(h) => Rank::with_host(GA, swa, 5, mtp, keys, h),
            None if mtp => Rank::mtp_with_keys(GA, swa, 5, keys),
            None => Rank::with_keys(GA, swa, 5, keys),
        };
        if shortest_first {
            let s = std::mem::replace(&mut r.s, ServeSched::new(1, 1, 1));
            r.s = s.with_queue_policy(QueuePolicy::ShortestPrefill).with_prefill_delayer(6, None);
        }
        let docs: Vec<Vec<i64>> = (0..5).map(|d| doc(100 + d, 4000)).collect();
        let mut turns: Vec<(Vec<i64>, Option<&str>)> = Vec::new();
        let mut asked: HashMap<u64, (Vec<i64>, Option<&str>, usize)> = HashMap::new();
        let mut cancelled = Vec::new();
        let (mut key, mut kept) = (0, 0);
        while key < 160 || r.s.held() > 0 {
            // Shortest first, the waiting requests keep their prefixes on the device: arrivals in bursts, so that
            // others come back after theirs left it.
            let quiet = shortest_first && r.step % 200 >= 40;
            while key < 160 && !quiet && rnd(4) == 0 {
                key += 1;
                // There any finished answer goes on, however long ago.
                if shortest_first && !turns.is_empty() {
                    turns.push(turns[rnd(turns.len())].clone());
                }
                let (mut ids, salt) = match turns.pop().filter(|_| rnd(3) > 0) {
                    Some(t) => t,
                    None => {
                        let d = &docs[rnd(docs.len())];
                        (d[..[128, 640, 1000, 2048, 3000, 4000][rnd(6)] - rnd(2)].to_vec(), [None, None, Some("a")][rnd(3)])
                    }
                };
                ids.extend(doc(key * 7 + seed, 1 + rnd(300)));
                ids.truncate(9000);
                let cap = 1 + rnd(150);
                r.submit(key, &ids, cap, salt);
                asked.insert(key, (ids, salt, cap));
            }
            if rnd(60) == 0 && key > 0 {
                let k = 1 + rnd(key as usize) as u64;
                r.s.cancel(k);
                cancelled.push(k);
            }
            r.step().unwrap_or_else(|e| panic!("seed {seed} step {}: {e}", r.step));
            if shortest_first && r.step % 5 == 0 {
                // What a waiting request is taken to match is what the cache has.
                for q in r.s.queue.clone() {
                    let known = r.s.matched(q).unwrap();
                    let new = r.s.req(q).unwrap().new.clone();
                    assert_eq!(known, r.s.cache.as_mut().unwrap().peek(&new.ids, new.salt.as_deref()).unwrap(), "seed {seed} step {}", r.step);
                }
            }
            kept += r.s.reqs.iter().flatten().filter(|q| q.keep.is_some()).count();
            for k in r.s.take_retired() {
                let (ids, salt, cap) = &asked[&k];
                if !cancelled.contains(&k) {
                    let want = answer(ids, *salt, *cap);
                    assert_eq!(r.out[&k], want, "seed {seed} request {k}");
                    turns.push(([&ids[..], &want[..]].concat(), *salt));
                }
            }
            if rnd(400) == 0 {
                r.sched(|s| s.flush()).unwrap();
            }
        }
        let j = r.s.cache_json();
        total.0 += r.hits.len();
        total.1 += j["evicted_tokens"].as_u64().unwrap();
        total.2 += j["evicted_window_tokens"].as_u64().unwrap();
        total.3 += kept;
        beside += r.s.order_stats.beside;
        held += r.s.delay_stats().map_or(0, |d| d.held);
        r.sched(|s| s.flush()).unwrap().unwrap();
        assert_eq!(r.s.free_pages(), (GA - 1, swa - 1), "seed {seed}");
        assert_eq!(r.s.cache.as_ref().unwrap().leases(), 0);
        if let Some((ga_pages, swa_units)) = host {
            host_hits += j["host"]["hit_tokens"].as_u64().unwrap();
            // Both tiers flushed: the host pools are empty too.
            assert!(matches!(r.sched(|s| s.flush_tiers(true, true)).unwrap(), Some(Flushed::Tokens(_))));
            let h = r.s.cache_json()["host"].clone();
            assert_eq!((h["ga_pages"].clone(), h["swa_units"].clone()), (serde_json::json!([ga_pages, ga_pages]), serde_json::json!([swa_units, swa_units])), "seed {seed}");
        }
        if mtp {
            // Three drafts in four are right: a verify keeps more than one token on average.
            let m = r.s.mtp_stats.json();
            assert!(m["finished"].as_u64().unwrap() > 50 && m["verify_ct"].as_u64().unwrap() * 3 < m["completion_tokens"].as_u64().unwrap() * 2, "{m}");
        }
    }
    let (hits, full, window, kept) = total;
    // The shortest prefill first runs requests that share an uncached prefix one after the other, so few keep a
    // window page for a branch in the tree.
    let least_kept = if shortest_first { 0 } else { 100 };
    assert!(hits > 200 && full > 100_000 && window > 10_000 && kept > least_kept, "{total:?}");
    assert_eq!((beside > 0, held > 0), (shortest_first, shortest_first), "{beside} beside a chunked prompt, {held} passes held back");
    assert!(host.is_none() || host_hits > 10_000, "{host_hits} tokens hit on the host tier");
}

/// The same with a host tier behind the cache: what the device evicts stays on the host and a later hit loads
/// it back (the steps check every page it reads); the host keeps a sliding-window unit per 16 pages, so it
/// evicts too.
#[test]
fn every_query_reads_its_own_tokens_under_load_with_a_host_tier() {
    under_load_with(false, SWA_KEYS, Some((512, 32)), false);
}

/// The same with MTP: the units carry the draft heads' pages.
#[test]
fn every_query_reads_its_own_tokens_under_load_with_a_host_tier_and_mtp() {
    under_load_with(true, SWA_KEYS, Some((512, 32)), false);
}

/// The same with the shortest prefill first and the prefill delayer: short requests prefill beside a chunked
/// prompt, and some are put back into the queue.
#[test]
fn every_query_reads_its_own_tokens_under_load_shortest_first() {
    under_load_with(false, SWA_KEYS, None, true);
    under_load_with(false, SWA_KEYS, Some((512, 32)), true);
    under_load_with(true, SWA_KEYS, Some((512, 32)), true);
}

/// A device-tier flush leaves the host copies: the next hit loads them back, the same tokens as a device hit;
/// a flush of both tiers leaves nothing.
#[test]
fn after_a_device_flush_a_hit_loads_the_prefix_back_from_the_host_tier() {
    for (mtp, keys) in [false, true].into_iter().flat_map(|m| WINDOWS.map(|k| (m, k))) {
        let mut r = Rank::with_host(200, 200, 4, mtp, keys, (256, 32));
        let ids = doc(1, 3000);
        let want = (ids.len() - 1 - usize::from(mtp)) / PAGE * PAGE;
        assert_eq!(r.serve(1, &ids, 5, None), 0);
        assert_eq!(r.serve(2, &ids, 5, None), want, "a device hit, mtp {mtp}, {keys} keys");
        assert!(matches!(r.sched(|s| s.flush_tiers(true, false)).unwrap(), Some(Flushed::Tokens(t)) if t > 0));
        assert_eq!(r.s.free_pages(), (199, 199), "the device tier is empty");
        assert_eq!(r.serve(3, &ids, 5, None), want, "loaded from the host tier, mtp {mtp}, {keys} keys");
        let host = r.s.cache_json()["host"].clone();
        assert_eq!(host["hit_tokens"].as_u64(), Some(want as u64), "{host}");
        assert_eq!(host["loads"].as_u64(), Some(1));
        assert_eq!(r.serve(4, &ids, 5, None), want, "then a device hit");
        // Of the four lookups two hit on the device; what the host tier loaded back is not one.
        assert_eq!(r.s.load_line(), LoadLine { running: 0, kv_used: 0, lookups: Lookups { queried_tokens: 4 * 3000, hit_tokens: 2 * want } });
        assert_eq!(r.s.cache_json()["host"]["loads"].as_u64(), Some(1));
        assert!(matches!(r.sched(|s| s.flush_tiers(true, true)).unwrap(), Some(Flushed::Tokens(_))));
        assert_eq!(r.s.free_pages(), (199, 199));
        assert_eq!(r.serve(5, &ids, 5, None), 0, "nothing after both tiers are flushed");
    }
}

/// A request whose host hit and the rest of it do not fit on the device, even after every eviction it may make,
/// waits without being matched (the competitor checks the budget before the load-back): no device prefix is
/// evicted for it and no load-back is given up. Once the device has room it loads its prefix back.
#[test]
fn a_host_hit_that_cannot_fit_waits_without_evicting() {
    for mtp in [false, true] {
        let mut r = Rank::with_host(40, 40, 4, mtp, SWA_KEYS, (256, 32));
        let ids = doc(1, 3000);
        let want = (ids.len() - 1 - usize::from(mtp)) / PAGE * PAGE;
        assert_eq!(r.serve(1, &ids, 5, None), 0);
        assert!(matches!(r.sched(|s| s.flush_tiers(true, false)).unwrap(), Some(Flushed::Tokens(t)) if t > 0));
        // A short prefix on the device that eviction could take, then a request that holds most of the device.
        assert_eq!(r.serve(2, &doc(3, 600), 5, None), 0);
        let evicted = r.s.cache_json()["evicted_tokens"].as_u64().unwrap();
        r.submit(3, &doc(2, 3500), 5, None);
        r.submit(4, &ids, 5, None);
        // Steps until the request has waited once (the other one is placed first; a chunked prefill holds the queue).
        let mut j = r.s.cache_json();
        for _ in 0..64 {
            r.step().unwrap();
            j = r.s.cache_json();
            if j["host"]["waited_for_room"].as_u64().unwrap() > 0 {
                break;
            }
        }
        assert!(j["host"]["waited_for_room"].as_u64().unwrap() >= 1, "mtp {mtp}: {j}");
        assert!(!r.out.contains_key(&4), "mtp {mtp}: request 4 waits");
        assert_eq!(j["evicted_tokens"].as_u64(), Some(evicted), "mtp {mtp}: nothing evicted for the waiting request");
        assert_eq!(j["host"]["skipped"]["no_room"].as_u64(), Some(0), "mtp {mtp}: {j}");
        r.run();
        assert_eq!(r.out[&4], answer(&ids, None, 5), "mtp {mtp}");
        assert_eq!(r.hits.get(&4).copied(), Some(want), "mtp {mtp}: loaded from the host tier");
        let h = r.s.cache_json()["host"].clone();
        assert_eq!((h["loads"].as_u64(), h["skipped"]["no_room"].as_u64()), (Some(1), Some(0)), "mtp {mtp}: {h}");
    }
}

/// The host tier comes after the prefix cache and MTP, and only then; without it the report has no `host`.
#[test]
fn a_host_tier_needs_the_prefix_cache_and_comes_last() {
    let tier = |mtp: bool| HostTier { ga_pages: 16, swa_units: 1, mtp, copier: AnyCopier::new(crate::mimo::device::host_tier::MemoryCopier::default()) };
    assert!(ServeSched::new(4, 4, 1).with_host_tier(tier(false)).is_err(), "no prefix cache");
    let s = ServeSched::new(4, 4, 1).with_prefix_cache().unwrap();
    assert!(s.cache_json().get("host").is_none() && !s.has_host_tier());
    assert!(ServeSched::new(4, 4, 1).with_prefix_cache().unwrap().with_host_tier(tier(true)).is_err(), "a tier made for MTP on a rank without");
    let s = s.with_host_tier(tier(false)).unwrap();
    assert!(s.has_host_tier() && s.cache_json()["host"]["ga_pages"] == serde_json::json!([16, 16]));
    assert!(s.with_mtp().is_err(), "MTP after the host tier");
}

/// A request of every position the model has, on the pools that are served: cold (evicting what was cached),
/// again as a hit, and cancelled during its prefill while another request waits for its pages.
#[test]
fn one_rank_serves_a_request_of_every_position() {
    let plan = crate::mimo::launch::SERVE_PLAN;
    let all = crate::mimo::launch::MAX_POSITIONS;
    let mut r = Rank::new(plan.pool_pages, plan.swa_pool_pages, plan.max_running);
    r.s = std::mem::replace(&mut r.s, ServeSched::new(2, 2, 1)).with_max_positions(all);
    let pages = r.s.free_pages();
    assert_eq!(pages, (all / PAGE, plan.swa_pool_pages - 1));
    assert_eq!(r.serve(1, &doc(1, 20_000), 8, None), 0);
    let ids = doc(2, all - 32);
    let hit = (ids.len() - 1) / PAGE * PAGE;
    assert_eq!(r.serve(2, &ids, 32, None), 0);
    assert_eq!(r.serve(3, &ids, 32, None), hit);
    let past = NewReq { key: 9, ids: doc(3, all - 31), max_out: 32, stop: vec![7], logprobs: false, sampled: None, salt: None };
    assert!(r.s.submit(past).is_err(), "one position past the model's");
    r.submit(4, &ids, 32, Some("other"));
    for _ in 0..8 {
        assert!(r.step().unwrap());
    }
    r.submit(5, &doc(4, 300), 8, None);
    for _ in 0..3 {
        assert!(r.step().unwrap());
        assert!(r.plan.iter().all(|&(key, ..)| key == 4), "no page is left for request 5");
    }
    r.s.cancel(4);
    r.run();
    assert_eq!(r.out[&5], answer(&doc(4, 300), None, 8));
    assert!(!r.out.contains_key(&4));
    r.s.flush().unwrap();
    assert_eq!(r.s.free_pages(), pages);
    assert_eq!(r.s.pages_json()["full_attention"], serde_json::json!([all / PAGE, all / PAGE]));
}

/// MTP keys the cache by token pairs (SGLang's bigram keys with EAGLE): a prompt reuses the whole pages before its
/// last two tokens, one token less than without MTP, as the draft heads' key at a position takes the next token.
/// A hit still ends on a page whose window page the tree has: 2049 tokens (two pieces) would end on page 14,
/// whose window page the first piece's step freed, so the second request reuses nothing (2048 without MTP); it
/// computes that page again and leaves it in the cache, and the third one reuses 1920 tokens (4097 tokens the
/// same, on page 30).
#[test]
fn with_mtp_a_repeated_prompt_reuses_the_pages_before_its_last_two_tokens() {
    for ((n, second, want), keys) in [
        (1usize, 0usize, 0usize),
        (2, 0, 0),
        (3, 0, 0),
        (128, 0, 0),
        (129, 0, 0),
        (130, 128, 128),
        (131, 128, 128),
        (256, 128, 128),
        (257, 128, 128),
        (258, 256, 256),
        (2049, 0, 1920),
        (2050, 2048, 2048),
        (4096, 3968, 3968),
        (4097, 0, 3968),
        (4098, 4096, 4096),
        (5000, 4992, 4992),
    ]
    .into_iter()
    .flat_map(|c| WINDOWS.map(|k| (c, k)))
    {
        let mut r = Rank::mtp_with_keys(200, 200, 4, keys);
        let ids = doc(1, n);
        assert_eq!(r.serve(1, &ids, 1, None), 0);
        assert_eq!(r.serve(2, &ids, 9, None), second, "{n} tokens, {keys} keys");
        assert_eq!(r.serve(3, &ids, 9, None), want, "{n} tokens again, {keys} keys");
        assert_eq!(r.serve(5, &ids, 9, None), want, "{n} tokens a third time, {keys} keys");
        assert_eq!(r.serve(4, &ids, 9, Some("other")), 0, "another namespace");
        r.s.flush().unwrap();
        assert_eq!(r.s.free_pages(), (199, 199));
    }
    // A turn reuses the answer up to the pair of its last two tokens.
    let mut r = Rank::new_mtp(200, 200, 4);
    let mut ids = doc(3, 500);
    r.serve(1, &ids, 200, None);
    ids.extend(answer(&ids, None, 200));
    let cached = (ids.len() - 2) / PAGE * PAGE;
    ids.extend(doc(4, 300));
    assert_eq!(r.serve(2, &ids, 3, None), cached);
}

/// The longest MTP request of the served pools: prompt, output cap and the 4 reserved positions fill the
/// positions served; its verifies (the last one after its stop included) stay on its own pages.
#[test]
fn with_mtp_one_rank_serves_a_request_of_every_position_less_the_reserve() {
    let plan = crate::mimo::launch::SERVE_PLAN;
    let all = crate::mimo::launch::MAX_POSITIONS;
    let mut r = Rank::new_mtp(plan.pool_pages, plan.swa_pool_pages, plan.max_running);
    r.s = std::mem::replace(&mut r.s, ServeSched::new(2, 2, 1)).with_max_positions(all);
    let pages = r.s.free_pages();
    let ids = doc(2, all - 32 - MTP_RESERVED_TOKENS);
    assert_eq!(r.serve(2, &ids, 32, None), 0);
    assert_eq!(r.serve(3, &ids, 32, None), (ids.len() - 2) / PAGE * PAGE);
    let past = NewReq { key: 9, ids: doc(3, all - 31 - MTP_RESERVED_TOKENS), max_out: 32, stop: vec![7], logprobs: false, sampled: None, salt: None };
    let e = r.s.submit(past).unwrap_err().to_string();
    assert!(e.contains("plus the 4 MTP reserves exceed the 1048576 positions served"), "{e}");
    r.s.flush().unwrap();
    assert_eq!(r.s.free_pages(), pages);
    let m = r.s.mtp_stats.json();
    assert_eq!(m["finished"], 2);
    assert!(m["verify_ct"].as_u64().unwrap() < m["completion_tokens"].as_u64().unwrap(), "{m}");
}

/// The window is 129 or 128 keys, fixed before the prefix cache is made (its tree keeps the window's positions).
#[test]
fn swa_keys_are_129_or_128_and_set_before_the_cache() {
    for keys in WINDOWS {
        assert_eq!(ServeSched::new(4, 4, 1).with_swa_keys(keys).unwrap().swa_keys(), keys);
    }
    assert_eq!(ServeSched::new(4, 4, 1).swa_keys(), SWA_KEYS);
    for bad in [0, 1, 127, 130, 256] {
        assert!(ServeSched::new(4, 4, 1).with_swa_keys(bad).is_err(), "{bad}");
    }
    let cached = ServeSched::new(4, 4, 1).with_prefix_cache().unwrap();
    assert!(cached.with_swa_keys(SWA_KEYS - 1).is_err());
    let same = ServeSched::new(4, 4, 1).with_prefix_cache().unwrap();
    assert_eq!(same.with_swa_keys(SWA_KEYS).unwrap().swa_keys(), SWA_KEYS);
}
