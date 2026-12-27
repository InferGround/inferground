// Copyright 2023-2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Ported from sglang `sgl-model-gateway/src/policies/cache_aware.rs` and
// `utils.rs` (`PeriodicTask`) at v0.5.22
// (commit baa9befa381511cd4d56f83980951e5a45fffc6d); the in-flight count and
// its lease follow `core/worker.rs` (`load_counter`, `WorkerLoadGuard`) and
// `routers/http/router.rs` (`route_typed_request`: the guard taken after
// selection and attached to the response body). Modified: workers are DP
// ranks of one backend, selection is synchronous and takes the count in the
// same critical section, mesh sync is dropped, keys may be token ids, and
// requests carry a cache namespace; see UPSTREAM.md.

//! Cache-aware DP routing for the serving front end.
//!
//! The router keeps its own count of requests it assigned to each rank that
//! have not finished: `select_rank` returns a [`RankLease`] that holds one
//! unit of that count until it is dropped. Loads below are these counts, not
//! a backend snapshot, so requests routed back to back see each other even
//! before the backend has queued them.
//!
//! One approximate radix tree records which DP rank recently served which
//! prefix. Per request:
//! 1. if the ranks are imbalanced (`max - min > balance_abs_threshold` and
//!    `max > min * balance_rel_threshold`), pick the least-loaded healthy rank
//!    (random among ties);
//! 2. otherwise, if the best prefix match covers more than `cache_threshold`
//!    of the request, pick the rank owning that match, unless that rank is
//!    at its capacity (see [`CacheAwareRouter::with_rank_capacity`]) while a
//!    healthy rank is below it: then pick the least-loaded healthy rank
//!    (`capacity_divert`, on by default; off keeps upstream's rule);
//! 3. otherwise pick the least-loaded healthy rank (random among ties).
//!
//! With `backlog_balance` on and a backlog from the backend (see
//! [`CacheAwareRouter::select_rank_with_backlog`]), the least-loaded picks of
//! steps 2 and 3 compare each rank's prefill backlog first and its in-flight
//! count second; step 1 still compares in-flight counts, as upstream.
//!
//! The selected rank is recorded in the tree, and a background task trims
//! each rank's share of the tree to `max_tree_size` tree-key characters.
//! The serving front ends key by token ids, one character per token, so the
//! cap is in tokens, plus two characters and the salt's length for each
//! distinct `cache_salt` namespace.
//!
//! A `cache_threshold` of 1.0 or more (or NaN) turns step 2 off: no match
//! rate exceeds it. The router then neither matches nor records prompts and
//! runs no trim task, so the tree stays empty; upstream records every
//! selection regardless.

// Stand-in API surface kept whole even where `tree.rs` does not use it.
#[allow(dead_code, unused_imports)]
mod dashmap;
// Ported verbatim from an edition-2021 crate; keep upstream's shape.
#[allow(dead_code, clippy::collapsible_if, clippy::for_kv_map)]
mod tree;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use parking_lot::Mutex;
use rand::seq::IteratorRandom;

use self::tree::Tree;

/// Routing parameters. The defaults are the values upstream's Rust launcher
/// deploys (`sgl-model-gateway/src/main.rs:153-171`: 0.3, 64, 1.5, 120 s,
/// 2^26), not the struct defaults its unit tests use (`policies/mod.rs:106-116`:
/// 0.5, 32, 1.1, 30 s, 10000); see [`DEFAULT_MAX_TREE_SIZE`].
#[derive(Clone, Debug, PartialEq)]
pub struct CacheAwareConfig {
    /// Minimum matched fraction for affinity routing; 1.0 or more turns
    /// affinity routing off.
    pub cache_threshold: f32,
    /// Imbalance needs `max_load - min_load` above this.
    pub balance_abs_threshold: usize,
    /// ...and `max_load > min_load * balance_rel_threshold`.
    pub balance_rel_threshold: f32,
    /// Seconds between tree trims; 0 disables the background task.
    pub eviction_interval_secs: u64,
    /// Tree-key characters each rank may keep in the tree: tokens for a
    /// token key (one character per token), characters for a text key; a
    /// `cache_salt` namespace adds the salt's length plus two.
    pub max_tree_size: usize,
    /// A prefix match does not pick a rank at its capacity while another
    /// healthy rank is below it (see [`CacheAwareRouter::with_rank_capacity`]);
    /// off leaves only the imbalance rule, as upstream. A conversation's
    /// next turn diverted that way starts on a rank without its prefix.
    pub capacity_divert: bool,
    /// Requests below the match threshold, and matches diverted by
    /// `capacity_divert`, go to the rank with the fewest uncached prompt
    /// tokens still to prefill, then the fewest in flight, when the caller
    /// passes a backlog ([`CacheAwareRouter::select_rank_with_backlog`]).
    /// Off (the default) keeps the in-flight count alone, as upstream.
    pub backlog_balance: bool,
}

/// One rank's prefill backlog as the backend last reported it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Backlog {
    /// Uncached prompt tokens the rank has yet to prefill.
    pub tokens: u64,
    /// Moves whenever the backend refreshes `tokens`.
    pub epoch: u64,
}

/// Prompt tokens the router sent to one rank since the backend last
/// refreshed its backlog (upstream DP controller: `DPBudget.dispatch` adds
/// the request's length until the next load snapshot replaces it).
#[derive(Clone, Copy, Debug, Default)]
struct Pending {
    epoch: Option<u64>,
    tokens: u64,
}

/// Upstream's deployed tree cap: `sgl-model-gateway/src/main.rs:169-171`
/// (`--max-tree-size`, `default_value_t = 67108864`) and
/// `bindings/python/src/sglang_router/router_args.py:63`
/// (`max_tree_size: int = 2**26`). The struct default there (10000) is what
/// its unit tests use; as a serving cap it keeps about one long prompt per
/// rank after each trim, so later requests for the trimmed prompts lose their
/// rank and land on the one that holds them with probability 1/ranks.
pub const DEFAULT_MAX_TREE_SIZE: usize = 1 << 26;

impl Default for CacheAwareConfig {
    fn default() -> Self {
        Self {
            cache_threshold: 0.3,
            balance_abs_threshold: 64,
            balance_rel_threshold: 1.5,
            eviction_interval_secs: 120,
            max_tree_size: DEFAULT_MAX_TREE_SIZE,
            capacity_divert: true,
            backlog_balance: false,
        }
    }
}

/// What the router keys a request by. Use one form consistently: a text key
/// never matches a token key.
#[derive(Clone, Copy, Debug)]
pub enum RouteKey<'a> {
    /// The prompt text after the chat template (upstream's form).
    Text(&'a str),
    /// The prompt token ids.
    Tokens(&'a [u32]),
}

/// Requests assigned to each rank and not yet finished (upstream: one
/// `load_counter` per worker).
type InFlight = Arc<Mutex<Vec<usize>>>;

/// One unit of a rank's in-flight count (upstream `WorkerLoadGuard`). Hold it
/// for the life of the request; dropping it, on completion, cancellation or
/// error alike, gives the unit back.
#[must_use = "dropping the lease ends the request's share of the rank's load"]
pub struct RankLease {
    in_flight: InFlight,
    rank: u16,
}

impl RankLease {
    /// The rank this request was assigned to.
    pub fn rank(&self) -> u16 {
        self.rank
    }
}

impl std::fmt::Debug for RankLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RankLease").field("rank", &self.rank).finish()
    }
}

impl Drop for RankLease {
    fn drop(&mut self) {
        // Upstream `decrement_load` saturates at zero.
        let mut counts = self.in_flight.lock();
        let c = &mut counts[usize::from(self.rank)];
        *c = c.saturating_sub(1);
    }
}

/// Cache-aware DP-rank selector. Thread-safe; share it behind an `Arc`.
pub struct CacheAwareRouter {
    config: CacheAwareConfig,
    tree: Arc<Tree>,
    num_ranks: u16,
    in_flight: InFlight,
    rank_capacity: Option<usize>,
    /// Taken only while `in_flight` is held.
    pending: Mutex<Vec<Pending>>,
    _eviction_task: Option<PeriodicTask>,
}

/// Separates a namespace prefix from the key body. A noncharacter, so it does
/// not occur in prompt text.
const NAMESPACE_MARK: char = '\u{FFFF}';

/// Map a token id to a char: identity below the surrogate block, shifted past
/// it above. Ids beyond the char range collapse to U+FFFD, which can only
/// make routing less precise.
fn token_char(id: u32) -> char {
    let code = if id < 0xD800 { id } else { id.saturating_add(0x800) };
    char::from_u32(code).unwrap_or('\u{FFFD}')
}

fn tenant(rank: u16) -> String {
    rank.to_string()
}

/// Whether a prefix match can decide: some match rate in `[0, 1]` exceeds
/// the threshold. False for 1.0 and above, and for NaN.
fn affinity_on(config: &CacheAwareConfig) -> bool {
    config.cache_threshold < 1.0
}

impl CacheAwareRouter {
    /// A router over ranks `0..num_ranks`.
    pub fn new(num_ranks: u16, config: CacheAwareConfig) -> Self {
        let tree = Arc::new(Tree::new());
        // Upstream `init_workers`: every tenant starts in the tree.
        for rank in 0..num_ranks {
            tree.insert("", &tenant(rank));
        }
        // With affinity off nothing is recorded, so there is nothing to trim.
        let eviction_task = if config.eviction_interval_secs > 0 && affinity_on(&config) {
            let tree = Arc::clone(&tree);
            let max_tree_size = config.max_tree_size;
            Some(PeriodicTask::spawn(
                config.eviction_interval_secs,
                move || tree.evict_tenant_by_size(max_tree_size),
            ))
        } else {
            None
        };
        Self {
            config,
            tree,
            num_ranks,
            in_flight: Arc::new(Mutex::new(vec![0; usize::from(num_ranks)])),
            rank_capacity: None,
            pending: Mutex::new(vec![Pending::default(); usize::from(num_ranks)]),
            _eviction_task: eviction_task,
        }
    }

    /// Requests each rank runs at once (the backend's per-rank running
    /// limit); 0 leaves it unbounded, as upstream. A prefix match does not
    /// send a request to a rank whose in-flight count has reached this while
    /// another healthy rank is below it: past its capacity the request would
    /// queue behind a whole running batch while another rank has a free slot.
    /// When every healthy rank is full, the match still decides.
    pub fn with_rank_capacity(mut self, capacity: usize) -> Self {
        self.rank_capacity = (capacity > 0).then_some(capacity);
        self
    }

    pub fn config(&self) -> &CacheAwareConfig {
        &self.config
    }

    /// Build the tree key: namespace prefix (if any) plus the key body.
    /// Returns the key and the prefix length in chars.
    fn tree_key(key: RouteKey<'_>, cache_salt: Option<&str>) -> (String, usize) {
        let mut out = String::new();
        let mut prefix_chars = 0;
        if let Some(salt) = cache_salt.filter(|s| !s.is_empty()) {
            out.push(NAMESPACE_MARK);
            out.push_str(salt);
            out.push(NAMESPACE_MARK);
            prefix_chars = salt.chars().count() + 2;
        }
        match key {
            RouteKey::Text(text) => out.push_str(text),
            RouteKey::Tokens(ids) => out.extend(ids.iter().map(|&id| token_char(id))),
        }
        (out, prefix_chars)
    }

    /// Pick the rank for a request and take one unit of its in-flight count;
    /// `None` when no rank is healthy. `healthy[i]` tells whether rank `i`
    /// may take requests; its length must be `num_ranks`.
    ///
    /// The loads are read, the rank chosen and its count raised under one
    /// lock, so concurrent callers never decide on the same counts.
    pub fn select_rank(
        &self,
        key: RouteKey<'_>,
        cache_salt: Option<&str>,
        healthy: &[bool],
    ) -> Option<RankLease> {
        self.select_rank_with_backlog(key, cache_salt, healthy, None)
    }

    /// [`select_rank`](Self::select_rank) with each rank's prefill backlog
    /// (one entry per rank). With `backlog_balance` on, the least-loaded
    /// picks compare `tokens` plus the prompt tokens this router sent to the
    /// rank since its `epoch` last moved, then the in-flight count. `None`,
    /// a slice of another length, or `backlog_balance` off selects exactly
    /// as `select_rank`.
    pub fn select_rank_with_backlog(
        &self,
        key: RouteKey<'_>,
        cache_salt: Option<&str>,
        healthy: &[bool],
        backlog: Option<&[Backlog]>,
    ) -> Option<RankLease> {
        assert_eq!(healthy.len(), usize::from(self.num_ranks), "one flag per rank");
        let healthy_indices: Vec<usize> = (0..healthy.len()).filter(|&i| healthy[i]).collect();
        if healthy_indices.is_empty() {
            return None;
        }

        // With affinity off no match can decide (the rate is at most 1.0),
        // so skip the tree entirely: matching would only cost time and
        // recording would grow the tree to `max_tree_size` per rank under
        // distinct prompts. Upstream records every selection.
        let affinity = affinity_on(&self.config);
        let (text, prefix_chars) = if affinity {
            Self::tree_key(key, cache_salt)
        } else {
            (String::new(), 0)
        };
        // The tree is approximate and concurrent: match outside the lock.
        // Upstream matches only when balanced; matching first changes no
        // decision.
        let result = affinity.then(|| self.tree.prefix_match_with_counts(&text));
        // The namespace prefix is bookkeeping, not prompt: leave it out of the rate.
        let match_rate = result.as_ref().map_or(0.0, |r| {
            let matched = r.matched_char_count.saturating_sub(prefix_chars);
            let input = r.input_char_count.saturating_sub(prefix_chars);
            if input == 0 {
                0.0
            } else {
                matched as f32 / input as f32
            }
        });
        let matched_tenant = result.as_ref().map_or("", |r| r.tenant.as_ref());

        let backlog = backlog.filter(|b| self.config.backlog_balance && b.len() == usize::from(self.num_ranks));
        let mut counts = self.in_flight.lock();
        let mut pending = backlog.map(|_| self.pending.lock());
        // Backlog plus what was sent since the backend last refreshed it.
        let owed: Option<Vec<u64>> = backlog.zip(pending.as_deref_mut()).map(|(b, p)| {
            b.iter()
                .zip(p.iter_mut())
                .map(|(b, p)| {
                    if p.epoch != Some(b.epoch) {
                        *p = Pending { epoch: Some(b.epoch), tokens: 0 };
                    }
                    b.tokens.saturating_add(p.tokens)
                })
                .collect()
        });
        let least_loaded = |counts: &[usize]| match &owed {
            Some(owed) => Self::min_backlog_rank(owed, counts, &healthy_indices),
            None => Self::min_load_rank(counts, &healthy_indices),
        };
        // Upstream folds min/max over every worker, healthy or not.
        let (min_load, max_load) = counts
            .iter()
            .fold((usize::MAX, 0usize), |(min, max), &l| (min.min(l), max.max(l)));
        let min_load = if min_load == usize::MAX { 0 } else { min_load };
        let is_imbalanced = max_load.saturating_sub(min_load) > self.config.balance_abs_threshold
            && (max_load as f32) > (min_load as f32 * self.config.balance_rel_threshold);

        let (selected_idx, stale_tenant) = if is_imbalanced {
            (Self::min_load_rank(&counts, &healthy_indices), false)
        } else if match_rate > self.config.cache_threshold {
            let idx = matched_tenant
                .parse::<usize>()
                .ok()
                .filter(|&idx| idx < healthy.len() && healthy[idx]);
            let full = |i: usize| {
                self.config.capacity_divert && self.rank_capacity.is_some_and(|cap| counts[i] >= cap)
            };
            match idx {
                Some(i) if full(i) && healthy_indices.iter().any(|&h| !full(h)) => (least_loaded(&counts), false),
                _ => (idx, idx.is_none()),
            }
        } else {
            (least_loaded(&counts), false)
        };
        // The matched rank is gone or unhealthy: fall back to the first
        // healthy rank (upstream), recording nothing in the tree.
        let (idx, record) = match selected_idx {
            Some(idx) => (idx, true),
            None => (*healthy_indices.first()?, false),
        };
        counts[idx] += 1;
        if let Some(p) = pending.as_deref_mut() {
            // The rank holding the matched prefix owes only the rest; any
            // other rank, the whole prompt.
            let len = match key {
                RouteKey::Text(text) => text.chars().count(),
                RouteKey::Tokens(ids) => ids.len(),
            };
            let matched = match &result {
                Some(r) if record && matched_tenant == tenant(idx as u16) => {
                    r.matched_char_count.saturating_sub(prefix_chars).min(len)
                }
                _ => 0,
            };
            p[idx].tokens = p[idx].tokens.saturating_add((len - matched) as u64);
        }
        drop(pending);
        drop(counts);

        if record && affinity {
            self.tree.insert(&text, &tenant(idx as u16));
        }
        if stale_tenant {
            self.tree.remove_tenant(matched_tenant);
        }
        Some(RankLease {
            in_flight: Arc::clone(&self.in_flight),
            rank: idx as u16,
        })
    }

    /// Count a request whose rank was chosen outside the router (upstream:
    /// the `manual` policy takes the same guard).
    pub fn lease(&self, rank: u16) -> RankLease {
        assert!(rank < self.num_ranks, "rank {rank} out of range");
        self.in_flight.lock()[usize::from(rank)] += 1;
        RankLease {
            in_flight: Arc::clone(&self.in_flight),
            rank,
        }
    }

    /// The backend moved a request to rank `to` after routing (for example
    /// to fill a free slot): move its unit of in-flight count there and,
    /// with affinity on, record its prefix under `to`, so the next request
    /// with this prefix follows it. `key` and `cache_salt` are the ones the
    /// request was routed with. The prefix's node then answers `to`; what
    /// the tree recorded under the old rank stays until a trim. Not upstream:
    /// its gateway never sees a worker hand a request to another.
    pub fn reassign(&self, mut lease: RankLease, key: RouteKey<'_>, cache_salt: Option<&str>, to: u16) -> RankLease {
        assert!(to < self.num_ranks, "rank {to} out of range");
        assert!(Arc::ptr_eq(&lease.in_flight, &self.in_flight), "a lease of another router");
        if lease.rank == to {
            return lease;
        }
        {
            let mut counts = self.in_flight.lock();
            let from = &mut counts[usize::from(lease.rank)];
            *from = from.saturating_sub(1);
            counts[usize::from(to)] += 1;
        }
        lease.rank = to;
        if affinity_on(&self.config) {
            let (text, _) = Self::tree_key(key, cache_salt);
            self.tree.insert(&text, &tenant(to));
            self.tree.prefer_tenant(&text, &tenant(to));
        }
        lease
    }

    /// Unfinished requests per rank, as the router counts them.
    pub fn in_flight(&self) -> Vec<usize> {
        self.in_flight.lock().clone()
    }

    /// Least-loaded healthy rank, random among ties.
    fn min_load_rank(loads: &[usize], healthy_indices: &[usize]) -> Option<usize> {
        let min_load = healthy_indices.iter().map(|&i| loads[i]).min()?;
        healthy_indices
            .iter()
            .copied()
            .filter(|&i| loads[i] == min_load)
            .choose(&mut rand::rng())
    }

    /// Healthy rank owing the fewest prefill tokens, then with the fewest
    /// in flight, random among ties.
    fn min_backlog_rank(owed: &[u64], loads: &[usize], healthy_indices: &[usize]) -> Option<usize> {
        let min = healthy_indices.iter().map(|&i| (owed[i], loads[i])).min()?;
        healthy_indices
            .iter()
            .copied()
            .filter(|&i| (owed[i], loads[i]) == min)
            .choose(&mut rand::rng())
    }

    /// Forget everything recorded for `rank` (it failed or restarted).
    pub fn remove_rank(&self, rank: u16) {
        self.tree.remove_tenant(&tenant(rank));
    }

    /// Re-register `rank` after `remove_rank` (upstream `add_worker`).
    pub fn add_rank(&self, rank: u16) {
        self.tree.insert("", &tenant(rank));
    }

    /// Trim each rank's share of the tree to `max_tree_size` now.
    pub fn evict(&self) {
        self.tree.evict_tenant_by_size(self.config.max_tree_size);
    }
}

/// A background thread running `task` every `interval_secs` until dropped
/// (upstream `policies::utils::PeriodicTask`).
struct PeriodicTask {
    shutdown_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl PeriodicTask {
    fn spawn<F>(interval_secs: u64, task: F) -> Self
    where
        F: Fn() + Send + 'static,
    {
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let shutdown_clone = Arc::clone(&shutdown_flag);
        let handle = thread::spawn(move || {
            let check_interval_ms = 100u64;
            let total_sleep_ms = interval_secs * 1000;
            loop {
                let mut slept_ms = 0u64;
                while slept_ms < total_sleep_ms {
                    if shutdown_clone.load(Ordering::Relaxed) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(check_interval_ms));
                    slept_ms += check_interval_ms;
                }
                if shutdown_clone.load(Ordering::Relaxed) {
                    return;
                }
                task();
            }
        });
        Self {
            shutdown_flag,
            handle: Some(handle),
        }
    }
}

impl Drop for PeriodicTask {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    //! Ported from the non-mesh tests in upstream `cache_aware.rs` and `utils.rs`.

    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    use super::*;

    fn idle(n: usize) -> Vec<bool> {
        vec![true; n]
    }

    /// Select and give the count back at once, like upstream's policy tests,
    /// whose selections take no load.
    fn pick(router: &CacheAwareRouter, text: &str, ranks: &[bool]) -> Option<u16> {
        router.select_rank(RouteKey::Text(text), None, ranks).map(|l| l.rank())
    }

    /// Upstream `increment_load` x `n` on `rank`.
    fn load(router: &CacheAwareRouter, rank: u16, n: usize) -> Vec<RankLease> {
        (0..n).map(|_| router.lease(rank)).collect()
    }

    /// Upstream's struct defaults (`policies/mod.rs:106-116`), which its
    /// tests ported here assume, with the deployed tree cap and no trim task.
    fn no_eviction() -> CacheAwareConfig {
        CacheAwareConfig {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: DEFAULT_MAX_TREE_SIZE,
            capacity_divert: true,
            backlog_balance: false,
        }
    }

    #[test]
    fn test_cache_aware_with_balanced_load() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let ranks = idle(2);
        let r1 = pick(&router, "hello world", &ranks).unwrap();
        let r2 = pick(&router, "hello world", &ranks).unwrap();
        assert_eq!(r1, r2);
        let r3 = pick(&router, "hello", &ranks).unwrap();
        assert_eq!(r1, r3);
    }

    #[test]
    fn test_cache_aware_with_imbalanced_load() {
        let router = CacheAwareRouter::new(
            2,
            CacheAwareConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 5,
                balance_rel_threshold: 2.0,
                eviction_interval_secs: 0,
                max_tree_size: 10000,
                capacity_divert: true,
                backlog_balance: false,
            },
        );
        let ranks = idle(2);
        let _busy = load(&router, 0, 20);
        for _ in 0..5 {
            assert_eq!(pick(&router, "test", &ranks), Some(1));
        }
    }

    #[test]
    fn test_cache_aware_imbalanced_random_tie_break() {
        let router = CacheAwareRouter::new(
            5,
            CacheAwareConfig {
                cache_threshold: 0.5,
                balance_abs_threshold: 5,
                balance_rel_threshold: 2.0,
                eviction_interval_secs: 0,
                max_tree_size: 10000,
                capacity_divert: true,
                backlog_balance: false,
            },
        );
        let ranks = idle(5);
        let _busy = load(&router, 0, 50);
        let mut counts = [0; 5];
        for _ in 0..100 {
            let r = pick(&router, "same_prompt", &ranks).unwrap();
            counts[usize::from(r)] += 1;
        }
        assert_eq!(counts[0], 0, "{counts:?}");
        assert!(counts[1..].iter().all(|&c| c > 0), "{counts:?}");
    }

    #[test]
    fn test_cache_aware_random_tie_break_cold_start() {
        let router = CacheAwareRouter::new(5, no_eviction());
        let ranks = idle(5);
        let mut counts = [0; 5];
        for i in 0..100 {
            let prompt = format!("{i}_unique_request");
            let r = pick(&router, &prompt, &ranks).unwrap();
            counts[usize::from(r)] += 1;
        }
        assert!(counts.iter().all(|&c| c > 0), "{counts:?}");
    }

    #[test]
    fn test_cache_aware_worker_removal() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let mut ranks = idle(2);
        pick(&router, "test1", &ranks);
        pick(&router, "test2", &ranks);
        router.remove_rank(0);
        ranks[0] = false;
        assert_eq!(pick(&router, "test1", &ranks), Some(1));
    }

    // InferGround additions: token keys, namespaces, no healthy rank.

    #[test]
    fn token_keys_follow_prefix_affinity() {
        let router = CacheAwareRouter::new(8, no_eviction());
        let ranks = idle(8);
        let system: Vec<u32> = (0..512).map(|i| 0xD000 + i).collect();
        let first = router.select_rank(RouteKey::Tokens(&system), None, &ranks).unwrap().rank();
        for tail in 0..20u32 {
            let mut prompt = system.clone();
            prompt.extend([tail, tail + 1]);
            let lease = router.select_rank(RouteKey::Tokens(&prompt), None, &ranks);
            assert_eq!(lease.map(|l| l.rank()), Some(first));
        }
    }

    #[test]
    fn namespace_prefix_does_not_count_as_a_match() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let ranks = idle(2);
        let salt = "a-very-long-tenant-salt-that-would-dominate-the-rate";
        drop(router.select_rank(RouteKey::Text("x"), Some(salt), &ranks));
        let (key, prefix) = CacheAwareRouter::tree_key(RouteKey::Text("unrelated"), Some(salt));
        let r = router.tree.prefix_match_with_counts(&key);
        assert!(r.matched_char_count >= prefix);
        assert_eq!(r.matched_char_count.saturating_sub(prefix), 0);
    }

    #[test]
    fn no_healthy_rank_returns_none() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let ranks = vec![false; 2];
        assert!(router.select_rank(RouteKey::Text("a"), None, &ranks).is_none());
        assert_eq!(router.in_flight(), vec![0, 0]);
    }

    /// Characters the tree holds over all ranks.
    fn tree_chars(router: &CacheAwareRouter) -> usize {
        router.tree.get_used_size_per_tenant().values().sum()
    }

    #[test]
    fn affinity_off_leaves_the_tree_empty_and_routes_by_load() {
        for threshold in [1.0, 1.5, f32::NAN] {
            let router = CacheAwareRouter::new(
                8,
                CacheAwareConfig {
                    cache_threshold: threshold,
                    eviction_interval_secs: 30,
                    ..no_eviction()
                },
            );
            assert!(router._eviction_task.is_none(), "{threshold}: no trim task");
            let ranks = idle(8);
            // Distinct prompts, then exact repeats: nothing is recorded and a
            // repeat does not follow its first rank, every lease held.
            let prompts: Vec<Vec<u32>> = (0..256).map(cold_prompt).collect();
            let leases: Vec<RankLease> = prompts
                .iter()
                .chain(&prompts)
                .map(|p| router.select_rank(RouteKey::Tokens(p), Some("salt"), &ranks).unwrap())
                .collect();
            assert_eq!(tree_chars(&router), 0, "{threshold}");
            let mut assigned = [0usize; 8];
            for l in &leases {
                assigned[usize::from(l.rank())] += 1;
            }
            assert_eq!(assigned, [64; 8], "{threshold}");
        }
    }

    #[test]
    fn a_threshold_below_one_still_records_and_follows_a_full_match() {
        let router = CacheAwareRouter::new(
            8,
            CacheAwareConfig {
                cache_threshold: 0.99,
                ..no_eviction()
            },
        );
        let ranks = idle(8);
        let p = cold_prompt(7);
        let first = router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap();
        assert_eq!(tree_chars(&router), p.len());
        // A full match (rate 1.0 > 0.99) wins over the idle ranks.
        let again = router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap();
        assert_eq!(again.rank(), first.rank());
    }

    #[test]
    fn a_reassigned_request_moves_its_load_and_its_prefix() {
        let router = CacheAwareRouter::new(4, no_eviction());
        let ranks = idle(4);
        let prompt = cold_prompt(5);
        let lease = router.select_rank(RouteKey::Tokens(&prompt), Some("s"), &ranks).unwrap();
        let from = lease.rank();
        let to = (from + 1) % 4;
        let lease = router.reassign(lease, RouteKey::Tokens(&prompt), Some("s"), to);
        assert_eq!(lease.rank(), to);
        let mut expected = vec![0; 4];
        expected[usize::from(to)] = 1;
        assert_eq!(router.in_flight(), expected);
        drop(lease);
        assert_eq!(router.in_flight(), vec![0; 4]);
        // The prefix follows the request to its new rank (same salt only).
        let again = router.select_rank(RouteKey::Tokens(&prompt), Some("s"), &ranks).unwrap();
        assert_eq!(again.rank(), to);
    }

    #[test]
    fn reassigning_to_the_same_rank_or_with_affinity_off_touches_nothing_else() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let prompt = cold_prompt(1);
        let lease = router.select_rank(RouteKey::Tokens(&prompt), None, &idle(2)).unwrap();
        let rank = lease.rank();
        let chars = tree_chars(&router);
        let lease = router.reassign(lease, RouteKey::Tokens(&prompt), None, rank);
        assert_eq!((lease.rank(), tree_chars(&router)), (rank, chars));
        drop(lease);

        let off = CacheAwareRouter::new(2, CacheAwareConfig { cache_threshold: 1.0, ..no_eviction() });
        let lease = off.select_rank(RouteKey::Tokens(&prompt), None, &idle(2)).unwrap();
        let to = 1 - lease.rank();
        let lease = off.reassign(lease, RouteKey::Tokens(&prompt), None, to);
        assert_eq!(off.in_flight()[usize::from(to)], 1);
        assert_eq!(tree_chars(&off), 0);
        drop(lease);
    }

    #[test]
    #[should_panic(expected = "another router")]
    fn a_lease_of_another_router_is_refused() {
        let a = CacheAwareRouter::new(2, no_eviction());
        let b = CacheAwareRouter::new(2, no_eviction());
        let lease = a.lease(0);
        let _ = b.reassign(lease, RouteKey::Text("x"), None, 1);
    }

    // In-flight count (upstream `load_counter` + `WorkerLoadGuard`).

    /// Prompts that share no prefix: their first tokens differ.
    fn cold_prompt(i: u32) -> Vec<u32> {
        (0..64).map(|j| i * 1000 + j).collect()
    }

    fn spread(counts: &[usize]) -> usize {
        counts.iter().max().unwrap() - counts.iter().min().unwrap()
    }

    #[test]
    fn defaults_are_the_deployed_ones() {
        assert_eq!(
            CacheAwareConfig::default(),
            CacheAwareConfig {
                cache_threshold: 0.3,
                balance_abs_threshold: 64,
                balance_rel_threshold: 1.5,
                eviction_interval_secs: 120,
                max_tree_size: 67_108_864,
                capacity_divert: true,
                backlog_balance: false,
            }
        );
    }

    /// `n` prompts of `len` tokens over disjoint id ranges, sharing no
    /// prefix; ids stay below `token_char`'s collapse point.
    fn long_prompts(n: u32, len: u32) -> Vec<Vec<u32>> {
        assert!(u64::from(n) * u64::from(len) < 0x10_0000);
        (0..n).map(|i| (i * len..(i + 1) * len).collect()).collect()
    }

    /// Route every prompt once (leases dropped), trim the tree, route them
    /// again; returns how many went back to their first rank.
    fn affinity_after_trim(config: CacheAwareConfig) -> usize {
        let router = CacheAwareRouter::new(8, config);
        let ranks = idle(8);
        let prompts = long_prompts(64, 8192);
        let first: Vec<u16> = prompts
            .iter()
            .map(|p| router.select_rank(RouteKey::Tokens(p), None, &ranks).unwrap().rank())
            .collect();
        router.evict();
        prompts
            .iter()
            .zip(&first)
            .filter(|(p, r)| router.select_rank(RouteKey::Tokens(p), None, &ranks).unwrap().rank() == **r)
            .count()
    }

    #[test]
    fn a_trim_keeps_every_long_prompt_under_the_default_cap() {
        // 64 x 8k tokens over 8 ranks: 64k characters per rank, far below the
        // cap, so a trim drops nothing and every prompt returns to its rank.
        assert_eq!(affinity_after_trim(no_eviction()), 64);
    }

    #[test]
    fn a_ten_thousand_char_cap_keeps_one_long_prompt_per_rank() {
        // Upstream's struct default: a trim takes each rank down to its most
        // recent 8k-token leaf (two would be 16k > 10k), so at most 8 prompts
        // keep their rank. The rest match nothing, route by load (all zero:
        // uniform over 8 ranks) and return only by chance, about
        // Binomial(56, 1/8) of them, mean 7. Below 8 needs a rank that got no
        // prompt and no lucky return (~1e-6); 40 or more is out of reach.
        let hits = affinity_after_trim(CacheAwareConfig {
            max_tree_size: 10_000,
            ..no_eviction()
        });
        assert!((8..40).contains(&hits), "{hits}");
    }

    #[test]
    fn concurrent_cold_requests_spread_evenly() {
        // 256 requests from 32 threads, no prefix hits, every lease held: the
        // per-rank counts end within one of each other.
        let router = CacheAwareRouter::new(8, no_eviction());
        let ranks = idle(8);
        let leases: Vec<RankLease> = thread::scope(|s| {
            let handles: Vec<_> = (0..32u32)
                .map(|t| {
                    let (router, ranks) = (&router, &ranks);
                    s.spawn(move || {
                        (0..8u32)
                            .map(|k| {
                                let p = cold_prompt(t * 8 + k);
                                router.select_rank(RouteKey::Tokens(&p), None, ranks).unwrap()
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let mut assigned = [0usize; 8];
        for l in &leases {
            assigned[usize::from(l.rank())] += 1;
        }
        assert!(spread(&assigned) <= 1, "{assigned:?}");
        assert_eq!(router.in_flight(), assigned.to_vec());
        drop(leases);
        assert_eq!(router.in_flight(), vec![0; 8]);
    }

    #[test]
    fn sequential_cold_requests_fill_ranks_in_turn() {
        // The regression this count fixes: with no backend feedback between
        // requests, each new one still goes to an emptiest rank.
        let router = CacheAwareRouter::new(8, no_eviction());
        let ranks = idle(8);
        let mut held = Vec::new();
        for i in 0..80 {
            let p = cold_prompt(i);
            held.push(router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap());
            assert!(spread(&router.in_flight()) <= 1, "{:?}", router.in_flight());
        }
        assert_eq!(router.in_flight(), vec![10; 8]);
    }

    #[test]
    fn every_way_a_lease_ends_gives_the_unit_back() {
        let router = CacheAwareRouter::new(4, no_eviction());
        let ranks = idle(4);
        let p = cold_prompt(1);
        // Submit rejected: the lease is dropped before the request runs.
        drop(router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap());
        assert_eq!(router.in_flight(), vec![0; 4]);
        // Finished, cancelled or failed on another thread: the owner drops it there.
        let lease = router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap();
        let rank = usize::from(lease.rank());
        assert_eq!(router.in_flight()[rank], 1);
        thread::spawn(move || drop(lease)).join().unwrap();
        assert_eq!(router.in_flight(), vec![0; 4]);
        // A request unwinding with its lease (an error path that panics).
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lease = router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap();
            panic!("request failed");
        }));
        assert!(r.is_err());
        assert_eq!(router.in_flight(), vec![0; 4]);
        // Out-of-router assignments count and release the same way.
        let manual = router.lease(3);
        assert_eq!(router.in_flight(), vec![0, 0, 0, 1]);
        drop(manual);
        assert_eq!(router.in_flight(), vec![0; 4]);
    }

    #[test]
    fn affinity_hits_count_against_the_matched_rank() {
        let router = CacheAwareRouter::new(4, no_eviction());
        let ranks = idle(4);
        let first = router.select_rank(RouteKey::Text("shared system prompt"), None, &ranks).unwrap();
        let rank = first.rank();
        let again = router.select_rank(RouteKey::Text("shared system prompt!"), None, &ranks).unwrap();
        assert_eq!(again.rank(), rank);
        assert_eq!(router.in_flight()[usize::from(rank)], 2);
    }

    #[test]
    fn held_leases_steer_cold_requests_away() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let ranks = idle(2);
        let busy = load(&router, 0, 3);
        let mut held = Vec::new();
        for i in 0..3 {
            let p = cold_prompt(i);
            let l = router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap();
            assert_eq!(l.rank(), 1);
            held.push(l);
        }
        assert_eq!(router.in_flight(), vec![3, 3]);
        drop(busy);
        assert_eq!(router.in_flight(), vec![0, 3]);
        let p = cold_prompt(9);
        assert_eq!(router.select_rank(RouteKey::Tokens(&p), None, &ranks).unwrap().rank(), 0);
    }

    /// Upstream: one prompt sent `n` times at once fills one rank until the
    /// imbalance threshold trips.
    #[test]
    fn identical_prompts_pile_on_one_rank_without_a_capacity() {
        let router = CacheAwareRouter::new(2, no_eviction());
        let ranks = idle(2);
        let held: Vec<_> = (0..33)
            .map(|_| router.select_rank(RouteKey::Text("same prompt"), None, &ranks).unwrap())
            .collect();
        let mut counts = router.in_flight();
        counts.sort_unstable();
        assert_eq!(counts, vec![0, 33]);
        drop(held);
    }

    fn backlog_on() -> CacheAwareConfig {
        CacheAwareConfig { backlog_balance: true, ..no_eviction() }
    }

    fn backlog(tokens: &[u64], epoch: u64) -> Vec<Backlog> {
        tokens.iter().map(|&tokens| Backlog { tokens, epoch }).collect()
    }

    fn pick_tokens(router: &CacheAwareRouter, ids: &[u32], b: Option<&[Backlog]>) -> RankLease {
        router.select_rank_with_backlog(RouteKey::Tokens(ids), None, &idle(router.num_ranks.into()), b).unwrap()
    }

    #[test]
    fn backlog_balance_is_off_by_default() {
        assert!(!CacheAwareConfig::default().backlog_balance);
    }

    #[test]
    fn with_the_switch_off_a_backlog_changes_nothing() {
        // Rank 0 has fewer in flight but by far the larger backlog: the
        // in-flight count still decides, exactly as without a backlog.
        let router = CacheAwareRouter::new(2, no_eviction());
        let _held = load(&router, 1, 2);
        let b = backlog(&[1_000_000, 0], 1);
        for i in 0..20u32 {
            let ids: Vec<u32> = (0..64).map(|t| t + i * 1000).collect();
            assert_eq!(pick_tokens(&router, &ids, Some(&b)).rank(), 0);
        }
    }

    #[test]
    fn without_a_backlog_the_switch_selects_as_before() {
        let router = CacheAwareRouter::new(2, backlog_on());
        let _held = load(&router, 1, 2);
        let ids: Vec<u32> = (0..64).collect();
        assert_eq!(pick_tokens(&router, &ids, None).rank(), 0);
        // A slice of the wrong length is ignored too.
        let short = backlog(&[0], 1);
        let ids: Vec<u32> = (100..164).collect();
        assert_eq!(pick_tokens(&router, &ids, Some(&short)).rank(), 0);
    }

    #[test]
    fn a_low_match_request_goes_to_the_rank_owing_the_least_prefill() {
        let router = CacheAwareRouter::new(3, backlog_on());
        let _held = load(&router, 2, 3);
        let b = backlog(&[40_000, 9_000, 0], 1);
        // Rank 2 has the most in flight but nothing left to prefill.
        let ids: Vec<u32> = (0..64).collect();
        assert_eq!(pick_tokens(&router, &ids, Some(&b)).rank(), 2);
    }

    #[test]
    fn equal_backlogs_fall_back_to_the_in_flight_count() {
        let router = CacheAwareRouter::new(2, backlog_on());
        let _held = load(&router, 0, 1);
        let b = backlog(&[0, 0], 1);
        let ids: Vec<u32> = (0..64).collect();
        assert_eq!(pick_tokens(&router, &ids, Some(&b)).rank(), 1);
    }

    #[test]
    fn requests_sent_before_a_refresh_count_against_their_rank() {
        let router = CacheAwareRouter::new(2, backlog_on());
        let b = backlog(&[0, 0], 7);
        let long: Vec<u32> = (0..40_000).collect();
        let first = pick_tokens(&router, &long, Some(&b));
        // Same epoch: the 40k tokens just sent still count, so the next long
        // prompt goes to the other rank even after the first one finished.
        let r0 = first.rank();
        drop(first);
        let other: Vec<u32> = (100_000..140_000).collect();
        assert_eq!(pick_tokens(&router, &other, Some(&b)).rank(), 1 - r0);
        // A new epoch replaces the router's estimate with the backend's figure.
        let mut fresh = backlog(&[0, 0], 8);
        fresh[usize::from(r0)].tokens = 0;
        fresh[usize::from(1 - r0)].tokens = 5;
        let third: Vec<u32> = (200_000..200_064).collect();
        assert_eq!(pick_tokens(&router, &third, Some(&fresh)).rank(), r0);
    }

    #[test]
    fn the_rank_holding_a_match_owes_only_the_unmatched_rest() {
        let router = CacheAwareRouter::new(2, backlog_on());
        let b = backlog(&[0, 0], 1);
        let prompt: Vec<u32> = (0..1000).collect();
        let owner = pick_tokens(&router, &prompt, Some(&b)).rank();
        // The same prompt extended by 10 tokens matches the owner: it owes
        // 1000 (first request) + 10 (the rest of the second).
        let longer: Vec<u32> = (0..1010).collect();
        assert_eq!(pick_tokens(&router, &longer, Some(&b)).rank(), owner);
        let owed = router.pending.lock()[usize::from(owner)].tokens;
        assert_eq!(owed, 1010);
    }

    #[test]
    fn a_diverted_match_also_goes_by_backlog() {
        let router = CacheAwareRouter::new(3, backlog_on()).with_rank_capacity(1);
        let b0 = backlog(&[0, 0, 0], 1);
        let first = pick_tokens(&router, &(0..64).collect::<Vec<u32>>(), Some(&b0));
        let owner = usize::from(first.rank());
        let others: Vec<usize> = (0..3).filter(|&r| r != owner).collect();
        let mut b = backlog(&[0, 0, 0], 2);
        b[others[0]].tokens = 50_000;
        let again = pick_tokens(&router, &(0..64).collect::<Vec<u32>>(), Some(&b));
        assert_eq!(usize::from(again.rank()), others[1]);
    }

    #[test]
    fn the_imbalance_rule_still_compares_in_flight_counts() {
        let router = CacheAwareRouter::new(2, backlog_on());
        let _held = load(&router, 1, 40);
        // Rank 0 owes far more prefill, but rank 1 is 40 requests ahead:
        // imbalance picks rank 0 as upstream.
        let b = backlog(&[1_000_000, 0], 1);
        let ids: Vec<u32> = (0..64).collect();
        assert_eq!(pick_tokens(&router, &ids, Some(&b)).rank(), 0);
    }

    #[test]
    fn identical_prompts_spill_once_their_rank_is_full() {
        let router = CacheAwareRouter::new(2, no_eviction()).with_rank_capacity(32);
        let ranks = idle(2);
        let held: Vec<_> = (0..64)
            .map(|_| router.select_rank(RouteKey::Text("same prompt"), None, &ranks).unwrap())
            .collect();
        assert_eq!(router.in_flight(), vec![32, 32]);
        drop(held);
    }

    #[test]
    fn a_match_on_a_full_rank_goes_to_the_least_loaded_one() {
        let router = CacheAwareRouter::new(3, no_eviction()).with_rank_capacity(2);
        let ranks = idle(3);
        let first = router.select_rank(RouteKey::Text("shared prefix"), None, &ranks).unwrap();
        let owner = first.rank();
        let _busy = load(&router, owner, 1);
        let others: Vec<u16> = (0..3).filter(|&r| r != owner).collect();
        let _one = load(&router, others[0], 1);
        let spilled = router.select_rank(RouteKey::Text("shared prefix"), None, &ranks).unwrap();
        assert_eq!(spilled.rank(), others[1]);
    }

    #[test]
    fn a_match_still_decides_when_every_healthy_rank_is_full() {
        let router = CacheAwareRouter::new(2, no_eviction()).with_rank_capacity(1);
        let first = router.select_rank(RouteKey::Text("shared prefix"), None, &idle(2)).unwrap();
        let owner = first.rank();
        let other = 1 - owner;
        let mut healthy = vec![false; 2];
        healthy[usize::from(owner)] = true;
        // The idle rank is unhealthy: the full owner keeps the match.
        let again = router.select_rank(RouteKey::Text("shared prefix"), None, &healthy).unwrap();
        assert_eq!(again.rank(), owner);
        // Both healthy and full: still the owner.
        let _other_full = load(&router, other, 1);
        let third = router.select_rank(RouteKey::Text("shared prefix"), None, &idle(2)).unwrap();
        assert_eq!(third.rank(), owner);
    }

    /// With the divert off a conversation's next turn stays on the rank that
    /// holds its prefix even when that rank is full (upstream's rule).
    #[test]
    fn a_next_turn_stays_on_its_full_rank_with_the_divert_off() {
        let router = CacheAwareRouter::new(3, CacheAwareConfig { capacity_divert: false, ..no_eviction() })
            .with_rank_capacity(2);
        let ranks = idle(3);
        let first = router.select_rank(RouteKey::Tokens(&[1, 2, 3, 4, 5, 6, 7, 8]), None, &ranks).unwrap();
        let owner = first.rank();
        let _busy = load(&router, owner, 1);
        let next = router.select_rank(RouteKey::Tokens(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), None, &ranks).unwrap();
        assert_eq!(next.rank(), owner);
        assert_eq!(router.in_flight()[usize::from(owner)], 3);
    }

    /// The divert off leaves the imbalance rule as it is: a global imbalance
    /// still sends a matched prompt to the least-loaded rank.
    #[test]
    fn an_imbalance_still_moves_a_match_with_the_divert_off() {
        let router = CacheAwareRouter::new(2, CacheAwareConfig { capacity_divert: false, ..no_eviction() })
            .with_rank_capacity(32);
        let ranks = idle(2);
        let first = router.select_rank(RouteKey::Tokens(&[1, 2, 3, 4]), None, &ranks).unwrap();
        let owner = first.rank();
        let _busy = load(&router, owner, 40);
        let next = router.select_rank(RouteKey::Tokens(&[1, 2, 3, 4, 5]), None, &ranks).unwrap();
        assert_eq!(next.rank(), 1 - owner);
    }

    #[test]
    fn the_divert_is_on_by_default() {
        assert!(CacheAwareConfig::default().capacity_divert);
    }

    #[test]
    fn a_zero_capacity_is_unbounded() {
        let router = CacheAwareRouter::new(2, no_eviction()).with_rank_capacity(0);
        assert_eq!(router.rank_capacity, None);
    }

    #[test]
    fn token_char_skips_surrogates() {
        assert_eq!(token_char(0xD7FF), '\u{D7FF}');
        assert_eq!(token_char(0xD800), '\u{E000}');
        assert_eq!(token_char(u32::MAX), '\u{FFFD}');
    }

    #[test]
    fn test_periodic_task_executes() {
        let counter = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&counter);
        let _task = PeriodicTask::spawn(1, move || {
            c.fetch_add(1, Ordering::SeqCst);
        });
        thread::sleep(Duration::from_millis(1200));
        assert!(counter.load(Ordering::SeqCst) >= 1);
    }

    #[test]
    fn test_periodic_task_responds_to_shutdown() {
        let task = PeriodicTask::spawn(60, || {});
        let start = Instant::now();
        drop(task);
        assert!(start.elapsed() < Duration::from_millis(500));
    }
}
