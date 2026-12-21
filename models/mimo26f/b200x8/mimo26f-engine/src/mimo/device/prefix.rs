//! The prefix cache of one rank: an `inferground_cache` radix tree (SGLang's unified tree) over the rank's
//! KV pool pages, device tier only.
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
//! Every call runs on the worker's step thread, between steps. The tree never allocates: the scheduler
//! ([`super::serve`]) places pages and hands them over; what the tree frees is queued until the scheduler
//! takes it ([`RankCache::take_freed`]).
//!
//! Derived from another line's prefix cache (its allocator and its insert rules; the source is recorded in
//! `scripts/mimo26f/COPIED-FROM.json`), without its compressed caches, drafts, host and disk tiers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use inferground_cache::cache::{CacheConfig, LocalOnly, PrefixCache, RequestCacheState};
use inferground_cache::hicache::{BackendError, DeviceKvAllocator, L2Backend, L2Transfer, SwaKvOps, TransferDirection};
use inferground_cache::page_key::Namespace;
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::{PoolName, TreeComponent};

use super::backend::PAGE;
use super::serve::SWA_KEYS;
use crate::{Error, Result};

/// The positions before a query that the sliding window reads by default: one page, so the page that ends at
/// a page boundary is all the first query after the boundary needs. The other accepted window is one less.
pub const WINDOW: usize = SWA_KEYS - 1;
const _: () = assert!(WINDOW == PAGE);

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
}

/// The tree's view of the pools: what it frees is queued for the scheduler, and the sliding-window pages of
/// its full-attention pages are kept here. It allocates nothing (there is no tier to load pages from).
struct PoolPages {
    queue: Mutex<Queue>,
    /// Free token slots of the pools, as the last [`RankCache::make_room`] gave them plus what the tree has
    /// freed since: an eviction stops on these sizes.
    ga_free: AtomicUsize,
    swa_free: AtomicUsize,
}

impl PoolPages {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl DeviceKvAllocator<NoL2> for PoolPages {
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

    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &()) {}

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

    fn alloc_full_only(&self, _n: usize) -> Option<Tensor> {
        None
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

/// The host tier's copies: there is no host tier, so none is ever asked for.
struct NoL2;

impl L2Backend for NoL2 {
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
    fn backup_from_device_all_layer(&self, _stream: &(), _transfer: &L2Transfer) -> std::result::Result<(), BackendError> {
        unreachable!("a backup without a host tier")
    }
    fn load_to_device_per_layer(&self, _stream: &(), _transfer: &L2Transfer, _layer: u32) -> std::result::Result<(), BackendError> {
        unreachable!("a load without a host tier")
    }
    fn host_layer_num(&self, _pool: PoolName) -> u32 {
        0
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
}

/// The tree, keyed by tokens or by token pairs.
enum Tree {
    Tokens(PrefixCache<Vec<i64>, NoL2, PoolPages, LocalOnly>),
    Pairs(PrefixCache<Vec<(i64, i64)>, NoL2, PoolPages, LocalOnly>),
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
    pub counts: CacheCounts,
}

impl std::fmt::Debug for RankCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RankCache({:?})", self.counts)
    }
}

fn namespace(salt: Option<&str>) -> Namespace<'_> {
    Namespace { extra_key: None, cache_salt: salt.filter(|s| !s.is_empty()) }
}

impl RankCache {
    /// A cache keyed by tokens, or by token pairs with `pairs` (MTP), for a sliding window that reads `window`
    /// positions before a query ([`WINDOW`] or one less: at most one page).
    pub fn new(pairs: bool, window: usize) -> Result<RankCache> {
        if window == 0 || window > PAGE {
            return Err(err(format!("a sliding window of {window} positions: 1 to {PAGE}")));
        }
        let pool = Arc::new(PoolPages { queue: Mutex::default(), ga_free: AtomicUsize::new(0), swa_free: AtomicUsize::new(0) });
        let config = CacheConfig {
            page_size: PAGE,
            components: vec![TreeComponent::Full, TreeComponent::Swa { window_tokens: window as u32, request_ring: false }],
            sidecars: Vec::new(),
            eviction_policy: "lru".into(),
            write_policy: None,
        };
        let cache = if pairs {
            Tree::Pairs(PrefixCache::new(config, Arc::clone(&pool), None, LocalOnly).map_err(err)?)
        } else {
            Tree::Tokens(PrefixCache::new(config, Arc::clone(&pool), None, LocalOnly).map_err(err)?)
        };
        Ok(RankCache { cache, pool, counts: CacheCounts::default() })
    }

    /// 1 when the tree is keyed by token pairs: a key of `n` tokens covers `n - 1` positions.
    fn pair(&self) -> usize {
        usize::from(matches!(self.cache, Tree::Pairs(_)))
    }

    /// The longest cached prefix of `ids` (whole pages, short of the last token) in the namespace of
    /// `salt`, locked until the lease ends ([`RankCache::finish`], [`RankCache::end`]).
    pub fn admit(&mut self, ids: &[i64], salt: Option<&str>) -> Result<Hit> {
        let tokens: Vec<u32> = ids.iter().map(|&t| t as u32).collect();
        let m = tree!(&mut self.cache, c => c.match_prefix(&tokens, namespace(salt))).map_err(err)?;
        if m.hit.host_len != 0 || m.hit.storage_len != 0 {
            return Err(err("a hit on a tier this cache does not have"));
        }
        let ga: Vec<usize> = pages_of(&m.device_indices.to_vec()).into_iter().map(|p| p as usize).collect();
        let swa = match ga.last() {
            None => 0,
            Some(&last) => self.swa_page(last).ok_or_else(|| err("a hit's last page has no sliding-window page"))?,
        };
        Ok(Hit { ga, swa, lease: Lease(m.cache_state()) })
    }

    /// The sliding-window page of the tree's full-attention page `ga`.
    fn swa_page(&self, ga: usize) -> Option<usize> {
        self.pool.lock().swa_of.get(&(ga as u32)).map(|&p| p as usize)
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

    /// Evicts until `ga` full-attention and `swa` sliding-window pages could be allocated, with `free` of
    /// each free now; the tree may hold less than that. Take the pages with [`RankCache::take_freed`].
    pub fn make_room(&mut self, free: (usize, usize), ga: usize, swa: usize) -> Result<()> {
        let short = (ga.saturating_sub(free.0) * PAGE, swa.saturating_sub(free.1) * PAGE);
        if short == (0, 0) {
            return Ok(());
        }
        self.pool.ga_free.store(free.0 * PAGE, Ordering::Relaxed);
        self.pool.swa_free.store(free.1 * PAGE, Ordering::Relaxed);
        let (full, window) = tree!(&mut self.cache, c => c.evict_for_alloc_components(short.0, short.1)).map_err(err)?;
        self.counts.evictions += 1;
        self.counts.evicted_tokens += full as u64;
        self.counts.evicted_window_tokens += window as u64;
        Ok(())
    }

    /// Evicts every page no request reads; the tokens dropped.
    pub fn flush(&mut self) -> Result<usize> {
        tree!(&mut self.cache, c => c.evict_for_alloc(usize::MAX / 2)).map_err(err)
    }

    /// The (full-attention, sliding-window) pages the tree has freed since the last call.
    pub fn take_freed(&mut self) -> (Vec<usize>, Vec<usize>) {
        let mut q = self.pool.lock();
        (std::mem::take(&mut q.ga), std::mem::take(&mut q.swa))
    }

    /// The tokens held: (full-attention, sliding-window), locked or not.
    pub fn tokens(&self) -> (usize, usize) {
        let (a, b) = tree!(&self.cache, c => (c.device_sizes(), c.swa_sizes()));
        (a.0 + a.1, b.0 + b.1)
    }

    /// The leases held.
    pub fn leases(&self) -> usize {
        tree!(&self.cache, c => c.held_locks())
    }

    /// The tree's own invariants, and every mapped sliding-window page counted in it.
    #[cfg(test)]
    pub fn check(&self) -> std::result::Result<(), String> {
        tree!(&self.cache, c => c.sanity_check())?;
        let (mapped, held) = (self.pool.lock().swa_of.len() * PAGE, self.tokens().1);
        if mapped != held {
            return Err(format!("{mapped} mapped sliding-window tokens, {held} in the tree"));
        }
        Ok(())
    }
}
