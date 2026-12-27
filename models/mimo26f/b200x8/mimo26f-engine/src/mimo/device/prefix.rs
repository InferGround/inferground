//! The prefix cache of one rank: an `inferground_cache` radix tree (SGLang's unified tree) over the rank's
//! KV pool pages, with a host tier behind it when one is given ([`RankCache::with_host`]).
//!
//! The tree's unit is the pools' 128-token page. Its slots are positions in the full-attention pool
//! (`page * 128 + offset`); the sliding-window page of the same positions hangs off the full-attention page
//! ([`PoolPages`], SGLang's `SWATokenToKVPoolAllocator`). A cached prefix keeps all its full-attention pages
//! and whichever sliding-window pages have not been evicted; it can be reused up to a page boundary whose
//! last page still has its sliding-window page, because a query reads at most the 128 positions before it
//! (the window, [`WINDOW`] by default) and a hit ends on a page boundary.
//!
//! With MTP the tree is keyed by token pairs (SGLang's bigram keys when EAGLE is on: `(t_i, t_i+1)` per
//! position), because the draft heads' keys at a position depend on the token after it: a prefix of `L` tokens
//! covers `L - 1` positions, page-floored.
//!
//! The host tier ([`super::host_tier`]): every node the tree inserts is written through to host memory
//! (`WritePolicy::WriteThrough`; the framework refuses write-back with a sliding-window component) and stays
//! locked until its copy has landed; device eviction then demotes a node to the host instead of dropping it;
//! a match that reaches into the host part loads it back, the full-attention pages into free full-attention
//! pages and the sliding-window pages of the window before the hit's end (each with the draft heads' pages)
//! into free sliding-window pages. The loads are queued at admission and issued once per plan
//! ([`RankCache::start_loading`]), and the engine stream waits for them before the step's forward. A hit whose
//! host part cannot be loaded now (no free load slot, no device room) is cut to its device part and counted.
//!
//! Every call runs on the worker's step thread, between steps. The tree allocates only for a load-back, during
//! [`RankCache::admit`], from the scheduler's free lists lent to it for the call; otherwise the scheduler
//! ([`super::serve`]) places pages and hands them over; what the tree frees is queued until the scheduler takes
//! it ([`RankCache::take_freed`]).
//!
//! Derived from other lines' prefix caches (their allocator, their insert rules, their host-tier wiring; the
//! sources are recorded in `scripts/mimo26f/COPIED-FROM.json`), without their compressed caches, drafts and disk
//! tiers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use inferground_cache::cache::{CacheConfig, LoadBackOutcome, LocalOnly, PrefixCache, RequestCacheState};
use inferground_cache::hicache::{
    DeviceKvAllocator, DevicePoolHooks, HiCacheController, HostPoolEntry, HostPoolGeometry, HostPoolGroup, HostSlotAllocator, SwaKvOps,
    TransferDirection, WritePolicy,
};
use inferground_cache::page_key::Namespace;
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::{PoolName, TreeComponent};

use super::backend::PAGE;
use super::host_tier::{ga_token_bytes, page_slots, swa_token_bytes, HostTier, HostTierBackend, Opaque, RankL2};
use super::serve::{PageAlloc, SWA_KEYS};
use crate::{Error, Result};

/// The positions before a query that the sliding window reads by default: one page, so the page that ends at
/// a page boundary is all the first query after the boundary needs. The other accepted window is one less.
pub const WINDOW: usize = SWA_KEYS - 1;
const _: () = assert!(WINDOW == PAGE);

/// Load-backs in flight at most when another one starts: the framework rotates three event sets, and a
/// fourth load-back would reuse one still in use (`LayerDoneCounter::update_producer` asserts it is not).
const MAX_LOADS_IN_FLIGHT: usize = 2;
/// How long a plan waits for an earlier load-back's event set to come free.
const LOAD_SLOT_WAIT: Duration = Duration::from_secs(30);
/// With a host tier: the sliding-window pages an insert hands to the tree, at its end (the window, [`WINDOW`]
/// positions, is one page).
const HOST_TIER_WINDOW_PAGES: usize = 1;
/// How long an eviction short of room waits for the host tier's write-throughs in flight (the nodes they lock).
const EVICT_WAIT: Duration = Duration::from_secs(2);
/// How long a flush waits for the host tier's copies in flight.
pub const FLUSH_WAIT: Duration = Duration::from_secs(5);

fn err(m: impl std::fmt::Display) -> Error {
    Error::new(format!("prefix cache: {m}"))
}

/// The pages a slot list covers; a list that is not whole pages is a bug in the caller.
fn pages_of(slots: &[u32]) -> Vec<u32> {
    assert!(slots.len().is_multiple_of(PAGE), "{} cache slots are not whole pages", slots.len());
    slots
        .chunks(PAGE)
        .map(|c| {
            let page = c[0] / PAGE as u32;
            assert!(c.iter().enumerate().all(|(i, &s)| s == page * PAGE as u32 + i as u32), "a cached page is not one pool page");
            page
        })
        .collect()
}

/// The first `tokens` slots of the pages `ga`.
fn slots_of(ga: &[usize], tokens: usize) -> Tensor {
    let slots: Vec<u32> = (0..tokens).map(|i| (ga[i / PAGE] * PAGE + i % PAGE) as u32).collect();
    Tensor::from_slice(&slots)
}

#[derive(Default)]
struct Queue {
    ga: Vec<usize>,
    swa: Vec<usize>,
    /// Full-attention page -> its sliding-window page, for the tree's pages that have one.
    swa_of: HashMap<u32, u32>,
    /// The scheduler's free lists (full attention, sliding window), lent for one [`RankCache::admit`] with a
    /// host tier: a load-back takes its pages from them.
    lent: Option<(PageAlloc, PageAlloc)>,
}

/// The tree's view of the pools: what it frees is queued for the scheduler, and the sliding-window pages of
/// its full-attention pages are kept here. It allocates only the pages of a load-back from the host tier.
#[derive(Default)]
struct PoolPages {
    queue: Mutex<Queue>,
    /// Free token slots of the pools, as the last [`RankCache::make_room`] or the last lend gave them plus what
    /// the tree has freed and less what it took since: an eviction stops on these sizes, a load-back fits in them.
    ga_free: AtomicUsize,
    swa_free: AtomicUsize,
}

impl PoolPages {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lends the scheduler's free lists for one admission (the scheduler holds empty lists meanwhile); the free
    /// sizes are theirs plus the pages the tree freed that the scheduler has not taken yet.
    fn lend(&self, ga: &mut PageAlloc, swa: &mut PageAlloc) {
        let mut q = self.lock();
        let lent = (std::mem::replace(ga, PageAlloc::new(0)), std::mem::replace(swa, PageAlloc::new(0)));
        self.ga_free.store((lent.0.free_pages() + q.ga.len()) * PAGE, Ordering::Relaxed);
        self.swa_free.store((lent.1.free_pages() + q.swa.len()) * PAGE, Ordering::Relaxed);
        q.lent = Some(lent);
    }

    /// Gives the lent free lists back, less the pages the admission's load-backs took.
    fn give_back(&self, ga: &mut PageAlloc, swa: &mut PageAlloc) {
        if let Some((g, s)) = self.lock().lent.take() {
            *ga = g;
            *swa = s;
        }
    }

    /// `slots` token slots of whole pages for a load-back, of the full-attention pool or with `swa` of the
    /// sliding-window one: the pages the tree freed that the scheduler has not taken yet first, then the lowest
    /// free pages of the lent list. `None`, taking nothing, when there are not that many.
    fn take_pages(&self, slots: usize, swa: bool) -> Option<Tensor> {
        if !slots.is_multiple_of(PAGE) {
            return None;
        }
        let n = slots / PAGE;
        let mut q = self.lock();
        let Queue { ga: freed_ga, swa: freed_swa, lent, .. } = &mut *q;
        let freed = if swa { freed_swa } else { freed_ga };
        let lent: Option<&mut PageAlloc> = lent.as_mut().map(|(g, s)| if swa { s } else { g });
        let from_lent = n.saturating_sub(freed.len());
        if from_lent > lent.as_ref().map_or(0, |l| l.free_pages()) {
            return None;
        }
        let keep = freed.len() - (n - from_lent);
        let mut pages: Vec<u32> = freed.split_off(keep).into_iter().map(|p| p as u32).collect();
        if let Some(l) = lent {
            for _ in 0..from_lent {
                pages.push(l.alloc().expect("counted above") as u32);
            }
        }
        let free = if swa { &self.swa_free } else { &self.ga_free };
        let _ = free.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |f| Some(f.saturating_sub(slots)));
        Some(page_slots(&pages))
    }

    /// Takes back the sliding-window pages of a load-back that was given up (they are not mapped yet, so the
    /// controller frees them by their own ids).
    fn put_swa(&self, slots: &Tensor) {
        let mut q = self.lock();
        for page in pages_of(&slots.to_vec()) {
            q.swa.push(page as usize);
            self.swa_free.fetch_add(PAGE, Ordering::Relaxed);
        }
    }
}

impl DeviceKvAllocator<RankL2> for PoolPages {
    /// Never called: with `swa_ops` the controller takes a load-back's full-attention pages with
    /// [`SwaKvOps::alloc_full_only`] and its sliding-window pages through the host pool's device hooks.
    fn alloc(&self, _n: usize) -> Option<Tensor> {
        None
    }

    /// Frees full-attention pages and the sliding-window pages mapped to them.
    fn free(&self, indices: &Tensor) {
        let mut q = self.lock();
        for page in pages_of(&indices.to_vec()) {
            q.ga.push(page as usize);
            self.ga_free.fetch_add(PAGE, Ordering::Relaxed);
            if let Some(swa) = q.swa_of.remove(&page) {
                q.swa.push(swa as usize);
                self.swa_free.fetch_add(PAGE, Ordering::Relaxed);
            }
        }
    }

    fn available_size(&self) -> usize {
        self.ga_free.load(Ordering::Relaxed)
    }

    /// No fence needed: the tree frees a page only after the copies that use it retired (a written-through
    /// node stays locked until `check_events` sees its copy finish; a load-back's pages are the hit's, locked,
    /// until it retires), and every copy starts after an event recorded on the engine stream, behind the steps
    /// that wrote or read its pages.
    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &Opaque) {}

    fn swa_ops(&self) -> Option<&dyn SwaKvOps> {
        Some(self)
    }
}

impl SwaKvOps for PoolPages {
    fn swa_available_size(&self) -> usize {
        self.swa_free.load(Ordering::Relaxed)
    }

    fn translate_full_to_swa(&self, full: &Tensor) -> Tensor {
        let q = self.lock();
        let slots: Vec<u32> = full
            .to_vec()
            .into_iter()
            .map(|slot| {
                let page = slot / PAGE as u32;
                let swa = q.swa_of.get(&page).unwrap_or_else(|| panic!("cached page {page} has no sliding-window page"));
                swa * PAGE as u32 + slot % PAGE as u32
            })
            .collect();
        Tensor::from_slice(&slots)
    }

    fn set_full_to_swa_mapping(&self, full: &Tensor, swa: &Tensor) {
        let mut q = self.lock();
        for (f, s) in pages_of(&full.to_vec()).into_iter().zip(pages_of(&swa.to_vec())) {
            q.swa_of.insert(f, s);
        }
    }

    fn clear_full_to_swa_mapping(&self, full: &Tensor) {
        let mut q = self.lock();
        for page in pages_of(&full.to_vec()) {
            q.swa_of.remove(&page);
        }
    }

    /// Frees the sliding-window pages mapped to `full` and unmaps them; a page with none is skipped.
    fn free_swa(&self, full: &Tensor) {
        let mut q = self.lock();
        for page in pages_of(&full.to_vec()) {
            if let Some(swa) = q.swa_of.remove(&page) {
                q.swa.push(swa as usize);
                self.swa_free.fetch_add(PAGE, Ordering::Relaxed);
            }
        }
    }

    /// The full-attention pages of a load-back from the host tier (only while the free lists are lent).
    fn alloc_full_only(&self, n: usize) -> Option<Tensor> {
        self.take_pages(n, false)
    }

    /// Frees full-attention pages only; the mapping stays, since the same eviction may pass these pages to
    /// [`SwaKvOps::free_swa`] next.
    fn free_full_only(&self, full: &Tensor) {
        let mut q = self.lock();
        for page in pages_of(&full.to_vec()) {
            q.ga.push(page as usize);
            self.ga_free.fetch_add(PAGE, Ordering::Relaxed);
        }
    }
}

/// What a request holds in the tree from its admission until it leaves: the lock on the pages it reads.
#[derive(Debug, Default)]
pub struct Lease(RequestCacheState);

impl Lease {
    /// The leading tokens whose pages are the tree's.
    pub fn tokens(&self) -> usize {
        self.0.protected_len
    }

    /// The page boundary past the hit up to which the tree has the request's full-attention pages but not
    /// the sliding-window page that would let a request start there. The request, which computes that page
    /// again, keeps it until its prompt is cached.
    pub fn branch(&self) -> Option<usize> {
        self.0.swa_branching_seqlen
    }
}

/// A request's match at admission.
#[derive(Debug, Default)]
pub struct Hit {
    /// The full-attention pages of the cached prefix.
    pub ga: Vec<usize>,
    /// The sliding-window page of its last page (0: no hit).
    pub swa: usize,
    /// Of the hit, the tokens loaded back from the host tier (their pages are filled by the plan's load).
    pub loaded: usize,
    pub lease: Lease,
}

/// What [`RankCache::publish`] and [`RankCache::finish`] made of a request's pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kept {
    /// The request's first this many pages are the tree's, both kinds (freed if the tree had them already).
    pub pages: usize,
    /// Of the pages handed over just now, the sliding-window ones from this logical page on; those before
    /// it are still the request's.
    pub swa_from: usize,
}

/// Cumulative counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheCounts {
    /// Prompts and finished requests inserted.
    pub inserts: u64,
    /// Inserts skipped because no sliding-window page ended the insert (it could never be reused).
    pub window_gone: u64,
    pub evictions: u64,
    pub evicted_tokens: u64,
    pub evicted_window_tokens: u64,
    /// Host tier: the plans that issued a load-back.
    pub loads: u64,
    /// Host tier: placements put off before their match because the device could not hold the host part's
    /// load-back and the rest of the request (nothing was evicted for them).
    pub waited_for_room: u64,
}

/// The host tier's counts (cumulative, but for the pools' free pages).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierCounts {
    /// Hit tokens loaded back from the host tier.
    pub host_hit_tokens: u64,
    /// Tokens and bytes written through to the host tier, bytes loaded back.
    pub backup_tokens: u64,
    pub backup_bytes: u64,
    pub load_back_bytes: u64,
    /// Plans that issued a load-back.
    pub loads: u64,
    /// Admissions whose host part was not loaded: every load slot busy, no device room, too short.
    pub skipped_no_slot: u64,
    pub skipped_no_room: u64,
    pub skipped_below_threshold: u64,
    /// Host tokens recomputed because of the first two.
    pub skipped_tokens: u64,
    /// Placements put off before their match for want of device room ([`CacheCounts::waited_for_room`]).
    pub waited_for_room: u64,
    /// (free, all) full-attention host pages and sliding-window host units.
    pub ga_pages: (usize, usize),
    pub swa_units: (usize, usize),
}

impl TierCounts {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"hit_tokens": self.host_hit_tokens, "backup_tokens": self.backup_tokens, "backup_bytes": self.backup_bytes,
                           "load_back_bytes": self.load_back_bytes, "loads": self.loads,
                           "skipped": {"no_slot": self.skipped_no_slot, "no_room": self.skipped_no_room,
                                       "below_threshold": self.skipped_below_threshold, "tokens": self.skipped_tokens},
                           "waited_for_room": self.waited_for_room,
                           "ga_pages": [self.ga_pages.0, self.ga_pages.1], "swa_units": [self.swa_units.0, self.swa_units.1]})
    }
}

/// What a tiered flush did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flushed {
    /// Tokens evicted from the tiers flushed.
    Tokens(usize),
    /// Host-tier copies still in flight after the wait: nothing was evicted (the front end asks again).
    Copies(usize),
}

/// The tree, keyed by tokens or by token pairs.
enum Tree {
    Tokens(PrefixCache<Vec<i64>, RankL2, PoolPages, LocalOnly>),
    Pairs(PrefixCache<Vec<(i64, i64)>, RankL2, PoolPages, LocalOnly>),
}

/// `$body` with `$c` bound to the tree, whichever its key.
macro_rules! tree {
    ($t:expr, $c:ident => $body:expr) => {
        match $t {
            Tree::Tokens($c) => $body,
            Tree::Pairs($c) => $body,
        }
    };
}

/// The prefix cache of one rank.
pub struct RankCache {
    cache: Tree,
    pool: Arc<PoolPages>,
    /// With a host tier: its full-attention pages and sliding-window units.
    host: Option<(u32, u32)>,
    /// An admission queued a load-back since the last [`RankCache::start_loading`].
    loads_queued: bool,
    /// See [`RankCache::version`].
    version: u64,
    pub counts: CacheCounts,
}

impl std::fmt::Debug for RankCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RankCache({:?}, host {:?})", self.counts, self.host)
    }
}

fn namespace(salt: Option<&str>) -> Namespace<'_> {
    Namespace { extra_key: None, cache_salt: salt.filter(|s| !s.is_empty()) }
}

/// The tree's configuration for a sliding window of `window` positions.
fn config(window: usize, write_policy: Option<WritePolicy>) -> Result<CacheConfig> {
    if window == 0 || window > PAGE {
        return Err(err(format!("a sliding window of {window} positions: 1 to {PAGE}")));
    }
    Ok(CacheConfig {
        page_size: PAGE,
        components: vec![TreeComponent::Full, TreeComponent::Swa { window_tokens: window as u32, request_ring: false }],
        sidecars: Vec::new(),
        eviction_policy: "lru".into(),
        write_policy,
    })
}

impl RankCache {
    /// A cache keyed by tokens, or by token pairs with `pairs` (MTP), for a sliding window that reads `window`
    /// positions before a query ([`WINDOW`] or one less: at most one page).
    pub fn new(pairs: bool, window: usize) -> Result<RankCache> {
        let config = config(window, None)?;
        let pool = Arc::new(PoolPages::default());
        let cache = if pairs {
            Tree::Pairs(PrefixCache::new(config, Arc::clone(&pool), None, LocalOnly).map_err(err)?)
        } else {
            Tree::Tokens(PrefixCache::new(config, Arc::clone(&pool), None, LocalOnly).map_err(err)?)
        };
        Ok(RankCache { cache, pool, host: None, loads_queued: false, version: 0, counts: CacheCounts::default() })
    }

    /// The same cache with a host tier behind it: `host.ga_pages` full-attention host pages (the tree's anchor
    /// pool) and `host.swa_units` sliding-window host units, written through as nodes enter the tree.
    pub fn with_host(pairs: bool, window: usize, host: HostTier) -> Result<RankCache> {
        let config = config(window, Some(WritePolicy::WriteThrough))?;
        let HostTier { ga_pages, swa_units, mtp, copier } = host;
        if ga_pages == 0 || swa_units == 0 {
            return Err(err("a host tier needs full-attention pages and sliding-window units"));
        }
        let pool = Arc::new(PoolPages::default());
        let (ga_bytes, swa_bytes) = (ga_token_bytes() as usize, swa_token_bytes(mtp) as usize);
        let anchor = HostPoolEntry {
            name: PoolName::Kv,
            allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(ga_pages as usize, PAGE, ga_bytes)))),
            size_per_token: ga_bytes,
            layer_mapper: None,
            host_evict: None,
            device: None,
            packed_draft_depths: 0,
        };
        let (a, f) = (Arc::clone(&pool), Arc::clone(&pool));
        let units = HostPoolEntry {
            name: PoolName::Swa,
            allocator: Some(Arc::new(HostSlotAllocator::new(HostPoolGeometry::from_pages(swa_units as usize, PAGE, swa_bytes)))),
            size_per_token: swa_bytes,
            layer_mapper: None,
            host_evict: None,
            device: Some(DevicePoolHooks {
                alloc: Box::new(move |n| a.take_pages(n, true)),
                // Fresh pages, not mapped yet: freed by their own ids, not through `free_swa`.
                free: Box::new(move |t| f.put_swa(t)),
                evict: None,
            }),
            // The draft heads' pages are part of each unit, not pools of their own.
            packed_draft_depths: 0,
        };
        // One transfer layer: a load-back moves every layer of its pages at once.
        let controller = HiCacheController::new(
            Arc::new(HostTierBackend::new(copier)),
            Arc::clone(&pool),
            HostPoolGroup::new(anchor, vec![units]),
            PAGE,
            1,
            WritePolicy::WriteThrough,
            false,
        );
        let cache = if pairs {
            Tree::Pairs(PrefixCache::new(config, Arc::clone(&pool), Some(controller), LocalOnly).map_err(err)?)
        } else {
            Tree::Tokens(PrefixCache::new(config, Arc::clone(&pool), Some(controller), LocalOnly).map_err(err)?)
        };
        Ok(RankCache { cache, pool, host: Some((ga_pages, swa_units)), loads_queued: false, version: 0, counts: CacheCounts::default() })
    }

    /// Whether a host tier is behind the cache.
    pub fn has_host(&self) -> bool {
        self.host.is_some()
    }

    /// 1 when the tree is keyed by token pairs: a key of `n` tokens covers `n - 1` positions.
    fn pair(&self) -> usize {
        usize::from(matches!(self.cache, Tree::Pairs(_)))
    }

    /// The longest cached prefix of `ids` (whole pages, short of the last token) in the namespace of
    /// `salt`, locked until the lease ends ([`RankCache::finish`], [`RankCache::end`]). With a host tier the
    /// part of it on the host is loaded back into pages of `free_ga` and `free_swa`, the scheduler's free lists,
    /// lent to the tree for the match; the load is issued by the plan's [`RankCache::start_loading`].
    pub fn admit(&mut self, ids: &[i64], salt: Option<&str>, free_ga: &mut PageAlloc, free_swa: &mut PageAlloc) -> Result<Hit> {
        let tokens: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let host = self.host.is_some();
        if host {
            self.pool.lend(free_ga, free_swa);
        }
        let matched = tree!(&mut self.cache, c => c.match_prefix(&tokens, namespace(salt)));
        if host {
            self.pool.give_back(free_ga, free_swa);
        }
        if host {
            // A load-back moves pages, and evicts others for its own.
            self.version += 1;
        }
        let m = matched.map_err(err)?;
        if m.hit.storage_len != 0 || (m.hit.host_len != 0 && !host) {
            return Err(err("a hit on a tier this cache does not have"));
        }
        if m.load_back.outcome == LoadBackOutcome::Loaded {
            self.loads_queued = true;
        }
        let ga: Vec<usize> = pages_of(&m.device_indices.to_vec()).into_iter().map(|p| p as usize).collect();
        let swa = match ga.last() {
            None => 0,
            Some(&last) => self.swa_page(last).ok_or_else(|| err("a hit's last page has no sliding-window page"))?,
        };
        Ok(Hit { ga, swa, loaded: m.hit.host_len as usize, lease: Lease(m.cache_state()) })
    }

    /// The sliding-window page of the tree's full-attention page `ga`.
    fn swa_page(&self, ga: usize) -> Option<usize> {
        self.pool.lock().swa_of.get(&(ga as u32)).map(|&p| p as usize)
    }

    /// The pages of the cached prefix of `ids` that [`RankCache::admit`] would match in the namespace of `salt`:
    /// (on the device, further on the host). Takes no lock, queues no load-back and evicts nothing; it refreshes
    /// the recency of the matched path (the competitor's match of a waiting request before its budget check).
    pub fn peek(&mut self, ids: &[i64], salt: Option<&str>) -> Result<(usize, usize)> {
        let tokens: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let p = tree!(&mut self.cache, c => c.peek_prefix(&tokens, namespace(salt))).map_err(err)?;
        Ok((p.device_len / PAGE, p.host_len / PAGE))
    }

    /// Changes whenever a prefix [`RankCache::peek`] found may be shorter than before, or on the other tier: one
    /// was evicted, loaded back or flushed. A prefix found longer after a new one was cached does not show here.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Counts a placement put off before its match for want of device room.
    pub fn note_wait_for_room(&mut self) {
        self.counts.waited_for_room += 1;
    }

    /// Host tier: issues the load-backs the plan's admissions queued, as one copy, and makes the engine stream
    /// wait for it, so the step's forward (the next work on that stream) reads the loaded pages. True when a load
    /// was issued. Waits, at most [`LOAD_SLOT_WAIT`], until at most [`MAX_LOADS_IN_FLIGHT`] earlier loads are in
    /// flight.
    pub fn start_loading(&mut self) -> Result<bool> {
        if !std::mem::take(&mut self.loads_queued) {
            return Ok(false);
        }
        let deadline = Instant::now() + LOAD_SLOT_WAIT;
        loop {
            tree!(&mut self.cache, c => c.check_events()).map_err(err)?;
            let in_flight = tree!(&self.cache, c => c.controller().map_or(0, |x| x.load_acks_in_flight()));
            if in_flight <= MAX_LOADS_IN_FLIGHT {
                break;
            }
            if Instant::now() >= deadline {
                return Err(err(format!("{in_flight} host load-backs still in flight after {} s", LOAD_SLOT_WAIT.as_secs())));
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        let Some(index) = tree!(&mut self.cache, c => c.start_loading()).map_err(err)? else { return Ok(false) };
        tree!(&self.cache, c => {
            let counter = c.controller().ok_or_else(|| err("a load-back without a host tier"))?.layer_done_counter();
            counter.set_consumer(index);
            counter.wait_until(0);
        });
        self.counts.loads += 1;
        Ok(true)
    }

    /// Host tier: submits the queued write-throughs and retires the copies that finished (the nodes they
    /// locked are unlocked, the loads' pins dropped). Every plan, also on an idle rank: a node written through
    /// stays locked, so not evictable, until a tick sees its copy land.
    pub fn tick(&mut self) -> Result<()> {
        if self.host.is_some() {
            self.version += u64::from(self.copies_in_flight() > 0);
            tree!(&mut self.cache, c => c.check_events()).map_err(err)?;
        }
        Ok(())
    }

    /// Host-tier copies queued or in flight (write-throughs and load-backs).
    pub fn copies_in_flight(&self) -> usize {
        tree!(&self.cache, c => c.pending_write_throughs() + c.pending_load_backs())
    }

    /// The host tier's counts (`None` without one).
    pub fn tier_counts(&self) -> Option<TierCounts> {
        let (ga_pages, swa_units) = self.host?;
        let free = |pool: PoolName| -> usize {
            tree!(&self.cache, c => c
                .controller()
                .and_then(|x| x.host().entry(pool))
                .and_then(|e| e.allocator.as_ref())
                .map_or(0, |a| a.available_size() / PAGE))
        };
        let c = tree!(&self.cache, c => c.counters().clone());
        Some(TierCounts {
            host_hit_tokens: c.cached_tokens_host,
            backup_tokens: c.backup_tokens,
            backup_bytes: c.backup_bytes,
            load_back_bytes: c.load_back_bytes,
            loads: self.counts.loads,
            skipped_no_slot: c.load_back_skipped_no_slot,
            skipped_no_room: c.load_back_skipped_no_room,
            skipped_below_threshold: c.load_back_skipped_below_threshold,
            skipped_tokens: c.load_back_skipped_tokens,
            waited_for_room: self.counts.waited_for_room,
            ga_pages: (free(PoolName::Kv), ga_pages as usize),
            swa_units: (free(PoolName::Swa), swa_units as usize),
        })
    }

    /// Prepares the insert of the first `tokens` tokens of a request (as many positions, one fewer with token
    /// pairs): the pages it ends with and the first whose sliding-window page goes along, after mapping those;
    /// `None` when there is nothing to insert, or when the insert could never be reused (no sliding-window page
    /// at its end).
    fn prepare(&mut self, tokens: usize, ga: &[usize], swa: &[usize], lease: &mut Lease) -> Option<(usize, usize)> {
        let own = lease.tokens() / PAGE;
        let pair = self.pair();
        // The tree cuts the insert at the branch point itself.
        let end = match lease.branch() {
            Some(b) if b > lease.tokens() && b + pair <= tokens => b / PAGE,
            _ => tokens.saturating_sub(pair) / PAGE,
        };
        if end <= own {
            return None;
        }
        let mut first = end;
        while first > own && swa.get(first - 1).is_some_and(|&p| p != 0) {
            first -= 1;
        }
        if first == end {
            self.counts.window_gone += 1;
            return None;
        }
        if self.host.is_some() {
            // With a host tier an insert keeps the window at its end only, as SGLang's requests do (they free
            // the keys that left the window as they go): a node's sliding-window value is written through and
            // loaded back whole, and a hit reads the window before its end only. The request keeps the
            // earlier pages until it frees them.
            first = first.max(end - HOST_TIER_WINDOW_PAGES);
        }
        let mut q = self.pool.lock();
        for p in first..end {
            q.swa_of.insert(ga[p] as u32, swa[p] as u32);
        }
        drop(q);
        lease.0.swa_evicted_seqlen = first * PAGE;
        Some((end, first))
    }

    /// Caches the prompt `ids` of a running request right after its prefill (SGLang's
    /// `checkpoint_kv_cache`), before its sliding-window pages leave the window. `ga` and `swa` are its
    /// pages by logical page (`swa` 0: none). Returns what was handed over and the tree's pages for the
    /// request's first [`Kept::pages`] pages, (full attention, sliding window or 0): the request reads
    /// those from now on (its own copies of pages the tree had already are freed).
    pub fn publish(&mut self, ids: &[i64], salt: Option<&str>, ga: &[usize], swa: &[usize], lease: &mut Lease) -> Result<Option<(Kept, Vec<(usize, usize)>)>> {
        let Some((end, first)) = self.prepare(ids.len(), ga, swa, lease) else { return Ok(None) };
        let tokens: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let slots = slots_of(ga, tokens.len());
        let done = tree!(&mut self.cache, c => c.cache_checkpoint(&tokens[..], &slots, namespace(salt), &mut lease.0)).map_err(err)?;
        if lease.tokens() != end * PAGE {
            return Err(err(format!("a prompt cached up to page {end} is in the tree up to token {}", lease.tokens())));
        }
        self.counts.inserts += 1;
        // With a host tier: the prefix's copy to the host may evict another there.
        self.version += u64::from(self.host.is_some());
        let q = self.pool.lock();
        let pages = pages_of(&done.tree_indices.to_vec()).into_iter().map(|p| (p as usize, q.swa_of.get(&p).map_or(0, |&s| s as usize))).collect();
        Ok(Some((Kept { pages: end, swa_from: first }, pages)))
    }

    /// Ends the lease of a finished request, caching the positions of `tokens` it wrote. The pages past
    /// [`Kept::pages`], and the sliding-window pages before [`Kept::swa_from`] that are not the tree's, stay
    /// the request's.
    pub fn finish(&mut self, tokens: &[i64], prompt: usize, salt: Option<&str>, ga: &[usize], swa: &[usize], mut lease: Lease) -> Result<Kept> {
        let own = lease.tokens() / PAGE;
        let Some((end, first)) = self.prepare(tokens.len(), ga, swa, &mut lease) else {
            self.end(lease)?;
            return Ok(Kept { pages: own, swa_from: own });
        };
        let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let slots = slots_of(ga, ids.len());
        let done = tree!(&mut self.cache, c => c.cache_finished(&ids, &slots, prompt, namespace(salt), &mut lease.0)).map_err(err)?;
        if done.free_from != end * PAGE {
            return Err(err(format!("a request cached up to page {end} is in the tree up to token {}", done.free_from)));
        }
        self.counts.inserts += 1;
        // With a host tier: the prefix's copy to the host may evict another there.
        self.version += u64::from(self.host.is_some());
        Ok(Kept { pages: end, swa_from: first })
    }

    /// Ends the lease of a request that caches nothing.
    pub fn end(&mut self, mut lease: Lease) -> Result<()> {
        match lease.0.lock.take() {
            Some(lock) => tree!(&mut self.cache, c => c.release(lock)).map_err(err),
            None => Ok(()),
        }
    }

    /// The full-attention pages an eviction could free now.
    pub fn evictable(&self) -> usize {
        tree!(&self.cache, c => c.device_sizes()).0 / PAGE
    }

    /// The sliding-window pages an eviction could free now.
    pub fn evictable_swa(&self) -> usize {
        tree!(&self.cache, c => c.swa_sizes()).0 / PAGE
    }

    /// Evicts until `ga` full-attention and `swa` sliding-window pages could be allocated, with `free` of
    /// each free now; the tree may hold less than that. Take the pages with [`RankCache::take_freed`]. With a
    /// host tier an evicted node that was written through stays on the host.
    pub fn make_room(&mut self, free: (usize, usize), ga: usize, swa: usize) -> Result<()> {
        let short = (ga.saturating_sub(free.0) * PAGE, swa.saturating_sub(free.1) * PAGE);
        if short == (0, 0) {
            return Ok(());
        }
        self.version += 1;
        self.pool.ga_free.store(free.0 * PAGE, Ordering::Relaxed);
        self.pool.swa_free.store(free.1 * PAGE, Ordering::Relaxed);
        let mut left = short;
        let deadline = Instant::now() + EVICT_WAIT;
        loop {
            let (full, window) = tree!(&mut self.cache, c => c.evict_for_alloc_components(left.0, left.1)).map_err(err)?;
            self.counts.evictions += 1;
            self.counts.evicted_tokens += full as u64;
            self.counts.evicted_window_tokens += window as u64;
            left = (left.0.saturating_sub(full), left.1.saturating_sub(window));
            // With a host tier a node written through is locked until its copy lands: retire the copies that
            // landed and evict again, while copies are in flight and the room is still short.
            if left == (0, 0) || self.host.is_none() || self.copies_in_flight() == 0 || Instant::now() >= deadline {
                return Ok(());
            }
            tree!(&mut self.cache, c => c.check_events()).map_err(err)?;
            if self.copies_in_flight() != 0 {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }

    /// Evicts every page no request reads from the device tier (with `device`; a node written through stays
    /// on the host) and every host-only node from the host tier (with `host`); the tokens evicted. With a host
    /// tier it first waits, at most `wait`, for the copies in flight (a node written through is locked until its
    /// copy lands): [`Flushed::Copies`], evicting nothing, when they have not landed by then.
    pub fn flush_tiers(&mut self, device: bool, host: bool, wait: Duration) -> Result<Flushed> {
        if self.host.is_some() {
            let deadline = Instant::now() + wait;
            loop {
                tree!(&mut self.cache, c => c.check_events()).map_err(err)?;
                let copies = self.copies_in_flight();
                if copies == 0 {
                    break;
                }
                if Instant::now() >= deadline {
                    return Ok(Flushed::Copies(copies));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        self.version += 1;
        let mut tokens = 0;
        if device {
            tokens += tree!(&mut self.cache, c => c.evict_for_alloc(usize::MAX / 2)).map_err(err)?;
        }
        if host && self.host.is_some() {
            tokens += tree!(&mut self.cache, c => c.evict_host(usize::MAX / 2)).map_err(err)?;
        }
        Ok(Flushed::Tokens(tokens))
    }

    /// The (full-attention, sliding-window) pages the tree has freed since the last call.
    pub fn take_freed(&mut self) -> (Vec<usize>, Vec<usize>) {
        let mut q = self.pool.lock();
        (std::mem::take(&mut q.ga), std::mem::take(&mut q.swa))
    }

    /// The tokens held on the device: (full-attention, sliding-window), locked or not.
    pub fn tokens(&self) -> (usize, usize) {
        let (a, b) = tree!(&self.cache, c => (c.device_sizes(), c.swa_sizes()));
        (a.0 + a.1, b.0 + b.1)
    }

    /// The leases held.
    pub fn leases(&self) -> usize {
        tree!(&self.cache, c => c.held_locks())
    }

    /// The tree's own invariants, every mapped sliding-window page counted in it, and no free list still lent.
    #[cfg(test)]
    pub fn check(&self) -> std::result::Result<(), String> {
        if let Err(e) = tree!(&self.cache, c => c.sanity_check()) {
            // The list of nodes on both tiers, which only a write-back eviction reads: a node split while its
            // write-through is in flight can be missing from it. This cache writes through.
            if e.lines().skip(1).any(|v| !v.trim_start().starts_with("Full host coexistence missing:")) || e.lines().count() < 2 {
                return Err(e);
            }
        }
        let q = self.pool.lock();
        if q.lent.is_some() {
            return Err("the scheduler's free lists are still lent".into());
        }
        let (mapped, held) = (q.swa_of.len() * PAGE, self.tokens().1);
        drop(q);
        if mapped != held {
            return Err(format!("{mapped} mapped sliding-window tokens, {held} in the tree"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::host_tier::{AnyCopier, MemoryCopier};
    use super::*;

    /// One rank's pools and cache with a host tier over the memory copier, served as the scheduler serves:
    /// every page written holds a value of the tokens up to its end, so a hit whose pages were loaded from the
    /// wrong host page, or into the wrong device page, shows.
    struct Rig {
        c: RankCache,
        ga: PageAlloc,
        swa: PageAlloc,
        mem: Arc<MemoryCopier>,
        pair: usize,
    }

    fn doc(seed: u64, n: usize) -> Vec<i64> {
        (0..n as u64).map(|i| 1000 + ((seed * 7919 + i * 104_729) % 5000) as i64).collect()
    }

    /// The value of logical page `page` of `ids`.
    fn value(ids: &[i64], page: usize) -> u64 {
        ids[..((page + 1) * PAGE).min(ids.len())].iter().fold(7u64, |h, &t| h.wrapping_mul(1_000_003).wrapping_add(t as u64))
    }

    impl Rig {
        fn new(pairs: bool, ga: usize, swa: usize, host: (u32, u32)) -> Rig {
            let mem = Arc::new(MemoryCopier::default());
            let tier = HostTier { ga_pages: host.0, swa_units: host.1, mtp: pairs, copier: AnyCopier::new(Arc::clone(&mem)) };
            let c = RankCache::with_host(pairs, WINDOW, tier).unwrap();
            Rig { c, ga: PageAlloc::new(ga), swa: PageAlloc::new(swa), mem, pair: usize::from(pairs) }
        }

        fn settle(&mut self) {
            let (ga, swa) = self.c.take_freed();
            ga.into_iter().for_each(|p| self.ga.free(p));
            swa.into_iter().for_each(|p| self.swa.free(p));
        }

        /// Every page is free or the tree's (no request is running).
        fn balance(&self) {
            let (full, window) = self.c.tokens();
            assert_eq!(self.ga.free_pages() + full / PAGE, self.ga.capacity(), "full-attention pages");
            assert_eq!(self.swa.free_pages() + window / PAGE, self.swa.capacity(), "sliding-window pages");
            self.c.check().unwrap();
        }

        /// Admits `ids` and checks the hit's pages after its load: each holds its page's value.
        fn admit(&mut self, ids: &[i64]) -> Hit {
            let hit = self.c.admit(ids, None, &mut self.ga, &mut self.swa).unwrap();
            self.settle();
            // A load also brings back a window page alone (its full-attention pages still on the device).
            let loaded = self.c.start_loading().unwrap();
            assert!(loaded || hit.loaded == 0, "a host hit of {} tokens issued no load", hit.loaded);
            for (p, &g) in hit.ga.iter().enumerate() {
                assert_eq!(self.mem.device_value(PoolName::Kv, g as u32), value(ids, p), "full-attention page {p} of the hit");
            }
            if let Some(last) = hit.ga.len().checked_sub(1) {
                assert_eq!(self.mem.device_value(PoolName::Swa, hit.swa as u32), value(ids, last), "the hit's window page");
            }
            hit
        }

        /// Serves `ids` with an output of one token, as the scheduler does: admits it, makes room for and writes
        /// its own pages (only the window's sliding-window pages stay), and finishes it. The hit's tokens.
        fn serve(&mut self, ids: &[i64]) -> usize {
            let hit = self.admit(ids);
            let cached = hit.ga.len();
            let n = ids.len().div_ceil(PAGE);
            // The next query (at ids.len()) reads from this page on.
            let window_from = ids.len().saturating_sub(WINDOW) / PAGE;
            self.c.make_room((self.ga.free_pages(), self.swa.free_pages()), n - cached, n - cached.max(window_from)).unwrap();
            self.settle();
            let (mut ga, mut swa) = (hit.ga.clone(), vec![0; cached]);
            if let Some(last) = swa.last_mut() {
                *last = hit.swa;
            }
            for p in cached..n {
                let g = self.ga.alloc().expect("a full-attention page");
                self.mem.set_device(PoolName::Kv, g as u32, value(ids, p));
                ga.push(g);
                let s = if p >= window_from {
                    let s = self.swa.alloc().expect("a sliding-window page");
                    self.mem.set_device(PoolName::Swa, s as u32, value(ids, p));
                    s
                } else {
                    0
                };
                swa.push(s);
            }
            let kept = self.c.finish(ids, ids.len(), None, &ga, &swa, hit.lease).unwrap();
            // As the scheduler's release: what the tree did not keep is free again.
            ga.iter().skip(kept.pages).for_each(|&p| self.ga.free(p));
            for (p, &page) in swa.iter().enumerate() {
                if p >= cached && !(kept.swa_from..kept.pages).contains(&p) {
                    self.swa.free(page);
                }
            }
            self.settle();
            // The next plan's tick submits the write-through and retires it (the memory copier is done at once).
            self.c.tick().unwrap();
            self.settle();
            self.balance();
            cached * PAGE
        }

        fn flush(&mut self, device: bool, host: bool) -> usize {
            let Flushed::Tokens(n) = self.c.flush_tiers(device, host, FLUSH_WAIT).unwrap() else { panic!("copies in flight") };
            self.settle();
            self.balance();
            n
        }

        fn whole(&self, ids: &[i64]) -> usize {
            (ids.len() - 1 - self.pair) / PAGE * PAGE
        }
    }

    #[test]
    fn a_node_is_written_through_to_both_host_pools() {
        let mut r = Rig::new(false, 40, 40, (64, 8));
        let ids = doc(1, 385);
        assert_eq!(r.serve(&ids), 0);
        // Three full-attention pages and the window page of the last of them.
        let log = r.mem.log.lock().unwrap().clone();
        let backed = |pool: PoolName| log.iter().filter(|&&(to_host, p, _)| to_host && p == pool).map(|&(_, _, n)| n).sum::<usize>();
        assert_eq!((backed(PoolName::Kv), backed(PoolName::Swa)), (3, 1), "{log:?}");
        let t = r.c.tier_counts().unwrap();
        assert_eq!((t.backup_tokens, t.ga_pages, t.swa_units), (384, (61, 64), (7, 8)));
        assert_eq!(r.c.copies_in_flight(), 0);
        // A repeat is a device hit; nothing is loaded.
        assert_eq!(r.serve(&ids), 384);
        assert_eq!(r.c.tier_counts().unwrap().host_hit_tokens, 0);
    }

    #[test]
    fn after_a_device_flush_a_hit_loads_both_pools_back_into_free_pages() {
        for pairs in [false, true] {
            let mut r = Rig::new(pairs, 40, 40, (64, 8));
            let ids = doc(2, 600);
            let want = r.whole(&ids);
            assert_eq!(r.serve(&ids), 0);
            assert_eq!(r.flush(true, false), want, "the device tier is empty");
            assert_eq!(r.c.tokens(), (0, 0));
            assert_eq!(r.ga.free_pages(), r.ga.capacity());
            assert_eq!(r.serve(&ids), want, "loaded from the host tier, values checked");
            let t = r.c.tier_counts().unwrap();
            assert_eq!((t.host_hit_tokens, t.loads), (want as u64, 1));
            assert!(r.mem.log.lock().unwrap().iter().any(|&(to_host, pool, _)| !to_host && pool == PoolName::Swa), "the window page came back");
            // Then a device hit.
            assert_eq!(r.serve(&ids), want);
            assert_eq!(r.c.tier_counts().unwrap().loads, 1);
            // Both tiers flushed: nothing is left anywhere.
            assert!(r.flush(true, true) >= want);
            let t = r.c.tier_counts().unwrap();
            assert_eq!((t.ga_pages.0, t.swa_units.0), (64, 8), "host pools empty");
            assert_eq!(r.serve(&ids), 0);
        }
    }

    #[test]
    fn device_pressure_demotes_and_a_later_hit_loads_back() {
        // 16 full-attention pages: four prompts of 5 pages cannot all stay on the device.
        let mut r = Rig::new(false, 17, 17, (256, 32));
        let docs: Vec<Vec<i64>> = (0..4).map(|d| doc(10 + d, 5 * PAGE + 1)).collect();
        for d in &docs {
            assert_eq!(r.serve(d), 0);
        }
        assert!(r.c.counts.evicted_tokens > 0, "the device tier evicted");
        // The first prompt left the device; its host copy loads back.
        assert_eq!(r.serve(&docs[0]), 5 * PAGE);
        assert!(r.c.tier_counts().unwrap().host_hit_tokens > 0);
        for d in &docs {
            assert_eq!(r.serve(d), 5 * PAGE, "every prompt hits, on one tier or the other");
        }
    }

    #[test]
    fn a_host_hit_without_device_room_is_cut_to_its_device_part() {
        let mut r = Rig::new(false, 9, 9, (64, 8));
        let ids = doc(3, 3 * PAGE + 1);
        r.serve(&ids);
        r.flush(true, false);
        // Running requests hold 6 of the 8 pages: the 3 pages of the host hit do not fit.
        let held: Vec<usize> = (0..6).map(|_| r.ga.alloc().unwrap()).collect();
        let hit = r.c.admit(&ids, None, &mut r.ga, &mut r.swa).unwrap();
        r.settle();
        assert_eq!((hit.ga.len(), hit.loaded), (0, 0));
        assert!(!r.c.start_loading().unwrap());
        let t = r.c.tier_counts().unwrap();
        assert_eq!((t.skipped_no_room, t.skipped_tokens, t.host_hit_tokens), (1, 3 * PAGE as u64, 0));
        r.c.end(hit.lease).unwrap();
        held.into_iter().for_each(|p| r.ga.free(p));
        r.balance();
        // With room again it loads.
        assert_eq!(r.serve(&ids), 3 * PAGE);
    }

    #[test]
    fn a_small_unit_pool_only_ever_loads_the_right_pages() {
        // Two units for many prompts: written-through windows evict each other on the host; whatever hits loads
        // its own values (checked by every admission) and the pages balance.
        let mut r = Rig::new(true, 30, 30, (128, 2));
        let docs: Vec<Vec<i64>> = (0..6).map(|d| doc(20 + d, 3 * PAGE + 2 + d as usize)).collect();
        for round in 0..3 {
            for d in &docs {
                r.serve(d);
            }
            if round == 1 {
                r.flush(true, false);
            }
        }
        r.flush(true, true);
        assert_eq!(r.c.tier_counts().unwrap().ga_pages, (128, 128));
    }

    #[test]
    fn the_lent_lists_go_back_even_when_nothing_loads() {
        let mut r = Rig::new(false, 20, 20, (64, 8));
        let (ga, swa) = (r.ga.free_pages(), r.swa.free_pages());
        let hit = r.c.admit(&doc(4, 500), None, &mut r.ga, &mut r.swa).unwrap();
        assert_eq!((hit.ga.len(), r.ga.free_pages(), r.swa.free_pages()), (0, ga, swa));
        r.c.end(hit.lease).unwrap();
        r.c.check().unwrap();
        // Without a host tier nothing is lent and no tick copies.
        let mut c = RankCache::new(false, WINDOW).unwrap();
        let (mut g, mut s) = (PageAlloc::new(8), PageAlloc::new(8));
        let hit = c.admit(&doc(4, 500), None, &mut g, &mut s).unwrap();
        assert!(hit.ga.is_empty() && !c.has_host() && c.tier_counts().is_none());
        assert!(!c.start_loading().unwrap());
        c.end(hit.lease).unwrap();
        c.tick().unwrap();
        assert_eq!(c.flush_tiers(true, true, FLUSH_WAIT).unwrap(), Flushed::Tokens(0));
    }
}
