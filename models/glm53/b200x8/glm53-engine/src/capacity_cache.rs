//! Worker side of the cross-request prefix cache: one
//! `inferground_cache::cache::PrefixCache` per rank, in the process that holds
//! the rank's KV, over the rank arena's `BlockPool`.
//!
//! The tree's device token slots are the arena's pages (`slot = block * 128 + offset`);
//! every cache call runs on the worker's step thread, and the slots the tree frees
//! (duplicates, evictions) are queued by the allocator and applied to the pool
//! (`BlockPool::tree_drop`) right after the call that produced them.
//!
//! Tiers (SGLang HiCache, write-through):
//! - device: the arena pages above;
//! - host: pinned host pages of the same bytes ([`HostTier`], `capacity_l2`). Every page the
//!   tree takes is backed up; a device eviction keeps the host copy, and a later match loads
//!   it back into pages the pool lends for that match (`BlockPool::tree_alloc`). Decode steps
//!   run on while the copy is in flight; the next step with prompt rows waits for it;
//! - disk: files behind the host tier ([`DiskTier`]); a request's uncached part is prefetched
//!   into the host tier before its match, within the step's [`PREFETCH_STEP_BUDGET`].
use super::Requests;
use crate::forward_device::capacity_l2::{AnyCopier, GlmL2Backend, Opaque, WorkerL2};
use crate::{Error, Result};
use inferground_cache::cache::{CacheConfig, LocalOnly, PrefetchStatus, PrefixCache, RequestCacheState, StorageConfig};
use inferground_cache::hicache::{
    DeviceKvAllocator, HiCacheController, HostPoolEntry, HostPoolGeometry, HostPoolGroup, HostSlotAllocator,
    TransferDirection, WritePolicy,
};
use inferground_cache::page_key::Namespace;
use inferground_cache::radix::tensor::Tensor;
use inferground_cache::spec::{PoolName, PrefixHit, TreeComponent};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Tokens per page (the arena block).
pub(crate) const PAGE: usize = 128;

/// The disk tier's file format. Bump `LAYOUT_VERSION` whenever a cached byte changes:
/// the KV dtype or row layout, the layer groups or their order, the page size, or the key
/// scheme (bigram keys with MTP). Files of another tag never match.
pub(crate) const LAYOUT_VERSION: u32 = 1;

/// The disk tier's format tag: the KV format (`kv`, e.g. `fp8-mla576-idx132`), the page
/// size, the key scheme (bigram keys with MTP) and the layout version. The tag names no
/// weights: one directory serves one set of weights.
pub(crate) fn storage_format_tag(kv: &str, bigram: bool) -> String {
    format!("glm53-{kv}-p{PAGE}-{}-l{LAYOUT_VERSION}", if bigram { "bigram" } else { "token" })
}

/// How long the admissions of one step may wait for disk prefetches, together. Every rank
/// waits for the slowest one at the next step boundary, so a slow disk costs hits, never
/// the step: past the budget a prefetch is cancelled, and later admissions of the step
/// skip the disk tier.
pub(crate) const PREFETCH_STEP_BUDGET: Duration = Duration::from_secs(2);

/// The disk tier keeps this much of its filesystem free (it evicts its own files first, and
/// a write that would cross it is skipped).
pub(crate) const DISK_MIN_FREE_BYTES: u64 = 1 << 30;

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-cache: {value}"))
}

/// One rank's host tier.
pub(crate) struct HostTier {
    /// The device side of the copies (and, for the disk tier, the host pages' bytes).
    pub copier: AnyCopier,
    /// Host pages (128 tokens each) of this rank.
    pub pages: u32,
    /// Bytes of one page (every KV layer).
    pub page_bytes: u64,
    /// Write-through copies a finished request's pages at once, write-back when the device
    /// evicts them.
    pub write_policy: WritePolicy,
    /// Write-back without a wait: a device eviction frees its pages at once and their copies
    /// run on; only a step with prompt rows waits for them ([`RankCache::await_copies`]).
    pub write_back_async: bool,
    pub disk: Option<DiskTier>,
}

/// One rank's disk tier: files in `dir` (shared by every rank of the server), at most
/// `bytes` of them, read and written through the host pages (`host_io`).
pub(crate) struct DiskTier {
    pub dir: std::path::PathBuf,
    pub bytes: u64,
    pub host_io: Arc<dyn inferground_cache::storage::HostPageIo>,
    /// The KV format part of the files' tag ([`storage_format_tag`]).
    pub kv_format: String,
    /// The page store; `None`: files in `dir` (`FileBackend`).
    pub files: Option<Arc<dyn inferground_cache::storage::StorageBackend>>,
}

/// The cache's view of the rank pool. Frees are queued for the worker to apply; a
/// host-tier load-back takes its device pages from blocks the pool lends for one match
/// (`lend` before the match, `take_stock` after it).
pub(crate) struct PoolAllocator {
    freed: Mutex<Vec<u32>>,
    stock: Mutex<Vec<u32>>,
    available: AtomicUsize,
    /// Between `lend` and `take_stock`: pages the tree frees (a load-back that evicts to
    /// make room) join the stock, so the load-back can use them.
    lending: AtomicBool,
}
impl PoolAllocator {
    fn new() -> Self {
        Self {
            freed: Mutex::new(Vec::new()),
            stock: Mutex::new(Vec::new()),
            available: AtomicUsize::new(0),
            lending: AtomicBool::new(false),
        }
    }
    /// Lend `blocks` for one match: the cache sees exactly them as free.
    fn lend(&self, blocks: Vec<u32>) {
        self.available.store(blocks.len() * PAGE, Ordering::Relaxed);
        *self.stock.lock().unwrap_or_else(|e| e.into_inner()) = blocks;
        self.lending.store(true, Ordering::Relaxed);
    }
    fn take_stock(&self) -> Vec<u32> {
        self.lending.store(false, Ordering::Relaxed);
        std::mem::take(&mut *self.stock.lock().unwrap_or_else(|e| e.into_inner()))
    }
}
impl DeviceKvAllocator<WorkerL2> for PoolAllocator {
    /// `n` token slots, whole pages, from the lent blocks (`None` when they run short: the
    /// host part of the match is then not loaded).
    fn alloc(&self, n: usize) -> Option<Tensor> {
        if !n.is_multiple_of(PAGE) {
            return None;
        }
        let mut stock = self.stock.lock().unwrap_or_else(|e| e.into_inner());
        let pages = n / PAGE;
        if pages > stock.len() {
            return None;
        }
        let blocks: Vec<u32> = stock.drain(..pages).collect();
        self.available.fetch_sub(n.min(self.available.load(Ordering::Relaxed)), Ordering::Relaxed);
        Some(slots_of(&blocks, n))
    }
    /// Evicted pages are tree-owned with no request on them, as lent pages are, so during a
    /// match they serve its load-back; otherwise they go back to the pool at the next settle,
    /// and count as free at once: an eviction walk stops when `available_size` reaches its
    /// target, so without them it ran on through every unlocked page of the tree.
    fn free(&self, indices: &Tensor) {
        let slots: Vec<u32> = indices.iter().collect();
        if self.lending.load(Ordering::Relaxed) {
            if let Ok(blocks) = blocks_of(&slots) {
                self.available.fetch_add(slots.len(), Ordering::Relaxed);
                self.stock.lock().unwrap_or_else(|e| e.into_inner()).extend(blocks);
                return;
            }
        }
        self.available.fetch_add(slots.len(), Ordering::Relaxed);
        self.freed.lock().unwrap_or_else(|e| e.into_inner()).extend(slots);
    }
    fn available_size(&self) -> usize {
        self.available.load(Ordering::Relaxed)
    }
    /// No fence is needed here: the step that first reads a loaded page, or first writes one
    /// whose write-back copy is in flight, waits for the copy ([`RankCache::await_copies`]),
    /// and a page whose write-through is in flight stays locked in the tree, so the pool never
    /// hands it out meanwhile.
    fn set_transfer_done_event(&self, _direction: TransferDirection, _finish: &Opaque) {}
}

/// The token slots of the first `tokens` positions of a block table.
fn slots_of(table: &[u32], tokens: usize) -> Tensor {
    let slots: Vec<u32> = (0..tokens).map(|i| table[i / PAGE] * PAGE as u32 + (i % PAGE) as u32).collect();
    Tensor::from_slice(&slots)
}

/// The blocks of page-aligned token slots (one per page, in order).
fn blocks_of(slots: &[u32]) -> Result<Vec<u32>> {
    if !slots.len().is_multiple_of(PAGE) {
        return Err(error("cache slots are not whole pages"));
    }
    slots
        .chunks(PAGE)
        .map(|page| {
            let block = page[0] / PAGE as u32;
            let whole = page.iter().enumerate().all(|(i, &s)| s == block * PAGE as u32 + i as u32);
            if whole { Ok(block) } else { Err(error("a cache page is not one arena block")) }
        })
        .collect()
}

/// A request's cache namespace: its `cache_salt` (vLLM), or the default namespace.
fn namespace(salt: Option<&str>) -> Namespace<'_> {
    Namespace { extra_key: None, cache_salt: salt.filter(|s| !s.is_empty()) }
}

/// What admission learned about one request.
pub(crate) struct Admission {
    pub hit: PrefixHit,
    /// The cache-held blocks of the hit, in order (device hit and loaded-back host hit).
    pub blocks: Vec<u32>,
}

impl Admission {
    /// Prompt tokens the request takes from the cache (device and host tiers).
    pub(crate) fn cached(&self) -> u32 {
        self.hit.device_len + self.hit.host_len
    }
}

/// What a `/flush_cache` did on one rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlushOutcome {
    /// Tokens evicted from the device and the host tier.
    Flushed { device: usize, host: usize },
    /// Copies still in flight after the wait: nothing was evicted.
    Busy { write_throughs: usize, backups: usize },
}

/// The cache tiers' counters (cumulative), as `/metrics` reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TierCounters {
    /// Prompt tokens hit on the host tier and loaded back.
    pub host_hit_tokens: u64,
    /// Tokens backed up to the host tier.
    pub host_backup_tokens: u64,
    /// Tokens prefetched from the disk tier into the host tier.
    pub disk_prefetched_tokens: u64,
    /// Tokens a disk lookup found that the prefetch did not load.
    pub disk_prefetch_unfulfilled_tokens: u64,
    /// Pages written to the disk tier.
    pub disk_backup_pages: u64,
    /// Admissions that found every load-back slot busy (upstream's three per step): a host
    /// hit there is served as a device miss.
    pub host_load_slot_full: u64,
    /// Write-back: how often and how long (ns) an eviction waited for its copies to the host.
    pub host_write_back_waits: u64,
    pub host_write_back_wait_ns: u64,
    /// Write-back: tokens dropped uncopied because the host tier had no room.
    pub host_write_back_dropped_tokens: u64,
}

/// What [`RankCache::await_copies`] made the forward stream wait for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Awaited {
    /// Load-backs were issued since the last step with prompt rows.
    pub loads: bool,
    /// Write-back copies were still running.
    pub write_backs: bool,
}

// `inferground_cache` does not export its key trait, so each key type gets its own
// concrete copy of the per-rank state.
macro_rules! rank_cache_inner {
    ($name:ident, $key:ty, $shift:expr, $bigram:expr) => {
        pub(crate) struct $name {
            cache: PrefixCache<$key, WorkerL2, PoolAllocator, LocalOnly>,
            alloc: Arc<PoolAllocator>,
            /// Per admitted request (front-end key): its cache state from admission to retirement.
            states: HashMap<u64, RequestCacheState>,
            /// A host tier is attached.
            host: bool,
            /// A disk tier is attached.
            storage: bool,
            /// What this step's admissions may still wait for disk prefetches.
            prefetch_left: Duration,
            /// [`PREFETCH_STEP_BUDGET`] (shorter in tests).
            prefetch_budget: Duration,
            /// [`TierCounters::host_load_slot_full`].
            load_slot_full: u64,
            /// The load-backs issued since a step last waited for them (their event sets).
            loads: Vec<usize>,
        }

        impl $name {
            fn new(tier: Option<HostTier>) -> Result<Self> {
                let alloc = Arc::new(PoolAllocator::new());
                let Some(tier) = tier else {
                    let config = CacheConfig {
                        page_size: PAGE,
                        components: vec![TreeComponent::Full],
                        sidecars: Vec::new(),
                        eviction_policy: "lru".into(),
                        write_policy: None,
                    };
                    let cache = PrefixCache::new(config, Arc::clone(&alloc), None, LocalOnly).map_err(error)?;
                    return Ok(Self {
                        cache,
                        alloc,
                        states: HashMap::new(),
                        host: false,
                        storage: false,
                        prefetch_left: PREFETCH_STEP_BUDGET,
                        prefetch_budget: PREFETCH_STEP_BUDGET,
                        load_slot_full: 0,
                        loads: Vec::new(),
                    });
                };
                let per_token = usize::try_from(tier.page_bytes / PAGE as u64).map_err(error)?;
                let geometry = HostPoolGeometry::from_pages(tier.pages as usize, PAGE, per_token);
                let anchor = HostPoolEntry {
                    name: PoolName::Kv,
                    allocator: Some(Arc::new(HostSlotAllocator::new(geometry))),
                    size_per_token: per_token,
                    layer_mapper: None,
                    host_evict: None,
                    device: None,
                    packed_draft_depths: 0,
                };
                let backend = Arc::new(GlmL2Backend::new(tier.copier, true));
                let controller = HiCacheController::new(
                    backend,
                    Arc::clone(&alloc),
                    HostPoolGroup::new(anchor, Vec::new()),
                    PAGE,
                    1,
                    tier.write_policy,
                    false,
                );
                let config = CacheConfig {
                    page_size: PAGE,
                    components: vec![TreeComponent::Full],
                    sidecars: Vec::new(),
                    eviction_policy: "lru".into(),
                    write_policy: Some(tier.write_policy),
                };
                let mut cache = PrefixCache::new(config, Arc::clone(&alloc), Some(controller), LocalOnly).map_err(error)?;
                if tier.write_back_async {
                    cache.set_write_back_deferred(true).map_err(error)?;
                }
                let mut storage = false;
                if let Some(disk) = tier.disk {
                    use inferground_cache::storage::{EvictionConfig, FileBackend, FileStorageConfig, StorageBackend};
                    let files: std::result::Result<Arc<dyn StorageBackend>, String> = match disk.files {
                        Some(files) => Ok(files),
                        None => FileBackend::open(FileStorageConfig {
                            dir: disk.dir.clone(),
                            format_tag: storage_format_tag(&disk.kv_format, $bigram),
                            eviction: EvictionConfig {
                                max_size_bytes: disk.bytes,
                                min_free_bytes: DISK_MIN_FREE_BYTES,
                                ..EvictionConfig::default()
                            },
                        })
                        .map(|f| Arc::new(f) as Arc<dyn StorageBackend>)
                        .map_err(|e| e.to_string()),
                    };
                    match files {
                        Ok(files) => {
                            cache = cache
                                .with_storage(files, disk.host_io, StorageConfig::default(), &[])
                                .map_err(error)?;
                            storage = true;
                        }
                        // An unusable directory degrades to the memory tiers.
                        Err(failure) => eprintln!(
                            "GLM53_DISK_TIER_OFF {}",
                            serde_json::json!({"dir": disk.dir.display().to_string(), "error": failure})
                        ),
                    }
                }
                Ok(Self {
                    cache,
                    alloc,
                    states: HashMap::new(),
                    host: true,
                    storage,
                    prefetch_left: PREFETCH_STEP_BUDGET,
                    prefetch_budget: PREFETCH_STEP_BUDGET,
                    load_slot_full: 0,
                    loads: Vec::new(),
                })
            }

            /// Apply the tree's queued frees to the pool and refresh its free size.
            fn settle(&mut self, requests: &mut Requests) -> Result<()> {
                let freed = std::mem::take(&mut *self.alloc.freed.lock().unwrap_or_else(|e| e.into_inner()));
                if !freed.is_empty() {
                    let blocks = blocks_of(&freed)?;
                    requests.pool_mut().tree_drop(&blocks).map_err(error)?;
                }
                self.alloc.available.store(requests.available_tokens() as usize, Ordering::Relaxed);
                Ok(())
            }

            fn peek(&mut self, salt: Option<&str>, prompt: &[u32]) -> Result<usize> {
                let peek = self.cache.peek_prefix(prompt, namespace(salt)).map_err(error)?;
                Ok(peek.device_len + peek.host_len)
            }

            fn admit(&mut self, key: u64, salt: Option<&str>, prompt: &[u32], requests: &mut Requests) -> Result<Admission> {
                if self.states.contains_key(&key) {
                    return Err(error("a request is admitted to the cache twice"));
                }
                // Disk tier: pull the uncached part into the host tier first (upstream
                // prefetch_from_storage before admission), so the match below hits it there.
                if self.storage {
                    self.prefetch_from_storage(prompt, salt)?;
                }
                // A host-tier load-back takes its device pages from blocks the pool lends for
                // this match (as many as the prompt has whole pages, at most the free ones);
                // the rest go straight back.
                if self.host {
                    let want = (prompt.len() / PAGE) as u32;
                    let free = requests.available_tokens() / PAGE as u32;
                    // None free: the load-back can still use pages it evicts.
                    let lent = match want.min(free) {
                        0 => Vec::new(),
                        n => requests.pool_mut().tree_alloc(n).map_err(error)?,
                    };
                    self.alloc.lend(lent);
                }
                // Upstream bounds the load-backs in flight (three); with every slot busy the
                // match skips the host tier. Counted, not waited for: the host does not block.
                if self.host && !self.cache.has_free_load_back_slot() {
                    self.load_slot_full += 1;
                }
                let matched = self.cache.match_prefix(prompt, namespace(salt));
                let unused = self.alloc.take_stock();
                if !unused.is_empty() {
                    requests.pool_mut().tree_drop(&unused).map_err(error)?;
                }
                let matched = matched.map_err(error)?;
                if matched.hit.storage_len != 0 || (matched.hit.host_len != 0 && !self.host) {
                    return Err(error("the cache matched a tier it does not have"));
                }
                let blocks = blocks_of(&matched.device_indices.to_vec())?;
                self.states.insert(key, matched.cache_state());
                self.settle(requests)?;
                Ok(Admission { hit: matched.hit, blocks })
            }

            /// Prefetch within what is left of the step's budget; past it the prefetch is
            /// cancelled (a slow disk only costs the hit).
            fn prefetch_from_storage(&mut self, prompt: &[u32], salt: Option<&str>) -> Result<()> {
                if self.prefetch_left.is_zero() {
                    return Ok(());
                }
                let start = Instant::now();
                let Some(id) = self.cache.prefetch(prompt, namespace(salt)).map_err(error)? else { return Ok(()) };
                let deadline = start + self.prefetch_left;
                let outcome = loop {
                    if let PrefetchStatus::Done { .. } = self.cache.poll_prefetch(id).map_err(error)? {
                        break Ok(());
                    }
                    if Instant::now() >= deadline {
                        break self.cache.cancel_prefetch(id).map_err(error);
                    }
                    std::thread::sleep(Duration::from_micros(200));
                };
                self.prefetch_left = self.prefetch_left.saturating_sub(start.elapsed());
                outcome
            }

            /// Issue the load-backs the admissions queued, as one copy.
            fn start_loads(&mut self) -> Result<()> {
                if let Some(index) = self.cache.start_loading().map_err(error)? {
                    self.loads.push(index);
                }
                Ok(())
            }

            fn await_copies(&mut self) -> Result<Awaited> {
                let write_backs = self.cache.await_write_backs();
                if self.loads.is_empty() {
                    return Ok(Awaited { loads: false, write_backs });
                }
                let counter = self.cache.controller().ok_or_else(|| error("a load-back with no controller"))?.layer_done_counter();
                for index in self.loads.drain(..) {
                    counter.set_consumer(index);
                    counter.wait_until(0);
                }
                Ok(Awaited { loads: true, write_backs })
            }

            fn check_prompt_step(&self) -> Result<()> {
                match (self.loads.len(), self.cache.deferred_write_backs_in_flight()) {
                    (0, 0) => Ok(()),
                    (loads, write_backs) => {
                        Err(error(format!("a step with prompt rows is not ordered behind {loads} load-backs and {write_backs} write-backs")))
                    }
                }
            }

            fn finish(
                &mut self,
                key: u64,
                salt: Option<&str>,
                tokens: &[u32],
                prompt_len: usize,
                requests: &mut Requests,
                request_id: u32,
            ) -> Result<()> {
                let Some(mut state) = self.states.remove(&key) else {
                    return Ok(());
                };
                let table = requests.table(request_id)?.to_vec();
                if tokens.len() > table.len() * PAGE {
                    return Err(error("a request wrote more tokens than its table holds"));
                }
                let protected = state.protected_len;
                // A request that retires before writing past the prefix it borrowed (cancelled
                // before its remaining prefill ran) has nothing to add: the pages its key would
                // cover end before its protected ones, which the tree's hand-off cannot express.
                // Release its lock, as for a request that never ran (SGLang caches an aborted
                // request without inserting).
                let covered = tokens.len().saturating_sub($shift) / PAGE * PAGE;
                if covered < protected {
                    if let Some(lock) = state.lock.take() {
                        self.cache.release(lock).map_err(error)?;
                    }
                    return self.settle(requests);
                }
                let done = self
                    .cache
                    .cache_finished(tokens, &slots_of(&table, tokens.len()), prompt_len, namespace(salt), &mut state)
                    .map_err(error)?;
                // The tree now owns or has freed every page before `free_from`: it took the
                // request's pages past the borrowed ones (protected), and queued frees for those
                // that duplicated pages it already held.
                if done.free_from > protected {
                    if !protected.is_multiple_of(PAGE) || !done.free_from.is_multiple_of(PAGE) {
                        return Err(error("cache hand-off boundaries are not pages"));
                    }
                    requests.pool_mut().tree_take(&table[protected / PAGE..done.free_from / PAGE]).map_err(error)?;
                }
                self.settle(requests)
            }

            fn release(&mut self, key: u64, requests: &mut Requests) -> Result<()> {
                if let Some(lock) = self.states.remove(&key).and_then(|s| s.lock) {
                    self.cache.release(lock).map_err(error)?;
                }
                self.settle(requests)
            }

            fn evict(&mut self, tokens: usize, requests: &mut Requests) -> Result<usize> {
                let evicted = self.cache.evict_for_alloc(tokens).map_err(error)?;
                self.settle(requests)?;
                Ok(evicted)
            }

            /// `/flush_cache`: evict every unlocked device node (host copies stay) and/or every
            /// host page, once the copies in flight landed. Write-throughs first: a device flush
            /// must not drop a node whose host copy is half written, and a host flush would miss
            /// a copy landing after it. For the host tier also the disk backups: a node being
            /// backed up is host-locked until its backup retires, so `evict_host` would skip it.
            /// Waits at most `wait`; with copies still in flight then, nothing is evicted.
            /// With write-back the device eviction first copies the pages the host lacks.
            fn flush(&mut self, device: bool, host: bool, requests: &mut Requests, wait: Duration) -> Result<FlushOutcome> {
                let deadline = Instant::now() + wait;
                loop {
                    self.cache.check_events().map_err(error)?;
                    let write_throughs = if device || host { self.cache.pending_write_throughs() } else { 0 };
                    let backups = if host { self.cache.pending_storage_backups() } else { 0 };
                    if write_throughs == 0 && backups == 0 {
                        break;
                    }
                    if Instant::now() >= deadline {
                        self.settle(requests)?;
                        return Ok(FlushOutcome::Busy { write_throughs, backups });
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                let mut evicted = (0, 0);
                if device {
                    evicted.0 = self.cache.evict_for_alloc(usize::MAX / 2).map_err(error)?;
                }
                if host && self.host {
                    evicted.1 = self.cache.evict_host(usize::MAX / 2).map_err(error)?;
                }
                self.settle(requests)?;
                Ok(FlushOutcome::Flushed { device: evicted.0, host: evicted.1 })
            }

            /// Per step boundary: also renews the step's prefetch budget.
            fn check_events(&mut self, requests: &mut Requests) -> Result<()> {
                self.prefetch_left = self.prefetch_budget;
                self.cache.check_events().map_err(error)?;
                self.settle(requests)
            }

            /// Copies still in flight: write-throughs and disk backups.
            fn pending(&self) -> usize {
                self.cache.pending_write_throughs() + self.cache.pending_storage_backups()
            }

            fn counters(&self) -> TierCounters {
                let c = self.cache.counters();
                TierCounters {
                    host_hit_tokens: c.cached_tokens_host,
                    host_backup_tokens: c.backup_tokens,
                    disk_prefetched_tokens: c.prefetched_tokens,
                    disk_prefetch_unfulfilled_tokens: c.storage_prefetch_unfulfilled_tokens,
                    disk_backup_pages: c.storage_backup_pages,
                    host_load_slot_full: self.load_slot_full,
                    host_write_back_waits: c.write_back_waits,
                    host_write_back_wait_ns: c.write_back_wait_ns,
                    host_write_back_dropped_tokens: c.write_back_dropped_tokens,
                }
            }
        }
    };
}
// The key of `n` tokens has `n` atoms, or `n - 1` bigrams.
rank_cache_inner!(TokenInner, Vec<i64>, 0, false);
rank_cache_inner!(BigramInner, Vec<(i64, i64)>, 1, true);

/// One rank's prefix cache. Keys are bigrams when MTP drafts run (SGLang's EAGLE keys), so
/// a cached page's draft-layer KV saw the same next token.
pub(crate) enum RankCache {
    Token(TokenInner),
    Bigram(BigramInner),
}

/// The rank's KV pages in use, as vLLM's KV cache usage counts them: neither free nor cached with
/// nobody reading them. A cached page several requests share counts once.
pub(crate) fn kv_pages_used(requests: &Requests, cache: Option<&RankCache>) -> u32 {
    let held = requests.pool_tokens().saturating_sub(requests.available_tokens()) / PAGE as u32;
    held.saturating_sub(cache.map_or(0, RankCache::evictable_pages))
}

macro_rules! each {
    ($self:ident, $inner:ident => $body:expr) => {
        match $self {
            RankCache::Token($inner) => $body,
            RankCache::Bigram($inner) => $body,
        }
    };
}

impl RankCache {
    /// `tier`: the host tier (and the disk tier behind it), or `None` for the device tier only.
    pub(crate) fn new(bigram: bool, tier: Option<HostTier>) -> Result<Self> {
        Ok(if bigram { RankCache::Bigram(BigramInner::new(tier)?) } else { RankCache::Token(TokenInner::new(tier)?) })
    }
    /// The tokens of a waiting request's `prompt` that the device and host tiers hold now, in
    /// the namespace of its `salt`. Marks them as just used; locks and loads nothing.
    pub(crate) fn peek(&mut self, salt: Option<&str>, prompt: &[u32]) -> Result<usize> {
        each!(self, c => c.peek(salt, prompt))
    }
    /// Match `prompt` for the request `key` (locks the hit) before it is admitted, within
    /// the namespace of its `salt` (pages of other salts never match). A host-tier part of
    /// the hit gets device pages and a queued load-back: [`Self::start_loads`] after the
    /// step's admissions, [`Self::await_copies`] before a step reads the pages.
    pub(crate) fn admit(&mut self, key: u64, salt: Option<&str>, prompt: &[u32], requests: &mut Requests) -> Result<Admission> {
        each!(self, c => c.admit(key, salt, prompt, requests))
    }
    /// Issue the load-backs the step's admissions queued, as one copy (one slot). It holds no
    /// step up: the pages are locked until it lands, and only prompt rows of the requests
    /// admitted since read them.
    pub(crate) fn start_loads(&mut self) -> Result<()> {
        each!(self, c => c.start_loads())
    }
    /// Before a step with prompt rows: its forward stream first waits, and the host does not,
    /// - for the load-backs issued since the last such step: any of them may hold pages these
    ///   rows read, also as a device hit of a later admission;
    /// - for the write-back copies still running ([`HostTier::write_back_async`]): these rows
    ///   write the pages the evictions freed.
    ///
    /// A step without prompt rows needs neither. Its requests got every page they will ever
    /// write at admission, and a step with their prompt rows has run since.
    pub(crate) fn await_copies(&mut self) -> Result<Awaited> {
        each!(self, c => c.await_copies())
    }
    /// The check behind [`Self::await_copies`], right before the forward of a step with prompt
    /// rows: an error if the forward stream is not ordered behind some copy. The forward would
    /// overwrite pages being copied, or read pages not yet loaded, and nothing would show it.
    pub(crate) fn check_prompt_step(&self) -> Result<()> {
        each!(self, c => c.check_prompt_step())
    }
    /// A request that wrote `tokens` (`prompt ++ emitted`, up to its committed prefix)
    /// retires: hand its pages to the tree, in the namespace of its `salt` (the one it was
    /// admitted with). Call before the request's own retirement.
    pub(crate) fn finish(
        &mut self,
        key: u64,
        salt: Option<&str>,
        tokens: &[u32],
        prompt_len: usize,
        requests: &mut Requests,
        request_id: u32,
    ) -> Result<()> {
        each!(self, c => c.finish(key, salt, tokens, prompt_len, requests, request_id))
    }
    /// A matched request that retires without finishing (not admitted, or cancelled and
    /// retired at once): release its lock only. A no-op for a request the cache never saw.
    pub(crate) fn release(&mut self, key: u64, requests: &mut Requests) -> Result<()> {
        each!(self, c => c.release(key, requests))
    }
    /// Evict at least `tokens` cached tokens so new requests can allocate.
    pub(crate) fn evict(&mut self, tokens: usize, requests: &mut Requests) -> Result<usize> {
        each!(self, c => c.evict(tokens, requests))
    }
    /// Room for a matched request of `reserved` tokens whose hit is `hit_blocks` cache-held
    /// pages: evict unlocked cached pages for any shortfall of free pages, then whether its
    /// own pages fit. False when locked cached pages (a host write-through in flight locks
    /// its device pages until the copy lands) leave too few free and evictable pages; the
    /// caller then leaves the request queued (upstream's prefill budget counts free plus
    /// evictable pages only) instead of allocating.
    pub(crate) fn make_room(&mut self, reserved: u32, hit_blocks: usize, requests: &mut Requests) -> Result<bool> {
        let own = u64::from(reserved).div_ceil(PAGE as u64).saturating_sub(hit_blocks as u64);
        let free = u64::from(requests.available_tokens()) / PAGE as u64;
        if own > free {
            self.evict(((own - free) * PAGE as u64) as usize, requests)?;
        }
        Ok(own <= u64::from(requests.available_tokens()) / PAGE as u64)
    }
    /// `/flush_cache` of the device and/or host tier (see the inner `flush`).
    pub(crate) fn flush(&mut self, device: bool, host: bool, requests: &mut Requests, wait: Duration) -> Result<FlushOutcome> {
        each!(self, c => c.flush(device, host, requests, wait))
    }
    /// Once per step boundary, and while idle with copies in flight: retires finished
    /// copies (nothing the tiers hold is freed or unlocked without it).
    pub(crate) fn check_events(&mut self, requests: &mut Requests) -> Result<()> {
        each!(self, c => c.check_events(requests))
    }
    /// Copies still in flight (write-throughs and disk backups).
    pub(crate) fn pending(&self) -> usize {
        each!(self, c => c.pending())
    }
    /// Pages the cache holds on the device that no request or copy has locked: what eviction
    /// could give back. Reads a counter the tree keeps.
    fn evictable_pages(&self) -> u32 {
        each!(self, c => (c.cache.device_sizes().0 / PAGE) as u32)
    }
    /// Whether a host tier (and a disk tier) is attached.
    pub(crate) fn tiers(&self) -> (bool, bool) {
        each!(self, c => (c.host, c.storage))
    }
    pub(crate) fn counters(&self) -> TierCounters {
        each!(self, c => c.counters())
    }
    /// The step's prefetch budget (tests: shorter than [`PREFETCH_STEP_BUDGET`]).
    #[cfg(test)]
    pub(crate) fn set_prefetch_budget(&mut self, budget: Duration) {
        each!(self, c => {
            c.prefetch_budget = budget;
            c.prefetch_left = budget;
        })
    }
    /// Locks held by admitted requests (0 when every request has retired).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn held_locks(&self) -> usize {
        each!(self, c => c.cache.held_locks())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving_batch::BatchLimits;

    fn requests(pool_tokens: u32) -> Requests {
        requests_with(pool_tokens, 16)
    }

    fn requests_with(pool_tokens: u32, active: u32) -> Requests {
        let raw = serde_json::json!({
            "num_hidden_layers":1,"num_nextn_predict_layers":1,
            "rope_parameters":{"rope_theta":8000000,"rope_type":"default"},
            "qk_rope_head_dim":64,"qk_nope_head_dim":192,"v_head_dim":256,
            "kv_lora_rank":512,"q_lora_rank":2048,"indexer_rope_interleave":true,
            "index_head_dim":128,"index_n_heads":32,"index_topk":2048,
            "indexer_types":["full"],"vocab_size":154880,"max_position_embeddings":1048576
        });
        let config = crate::config::Glm53Config::from_json(&serde_json::to_vec(&raw).unwrap()).unwrap();
        let limits = BatchLimits::from_config(&config, active, 64).unwrap();
        let mut r = Requests::new(0, pool_tokens, limits).unwrap();
        r.bind_runtime(9).unwrap();
        r
    }

    /// Admit (with whatever the cache matched), "run" the prompt and `output`, finish.
    fn serve(cache: &mut RankCache, r: &mut Requests, key: u64, seq: u64, prompt: &[u32], output: &[u32]) -> u32 {
        serve_salted(cache, r, key, None, seq, prompt, output)
    }

    /// [`serve`] in the namespace of `salt`.
    fn serve_salted(cache: &mut RankCache, r: &mut Requests, key: u64, salt: Option<&str>, seq: u64, prompt: &[u32], output: &[u32]) -> u32 {
        let id = key as u32;
        let a = cache.admit(key, salt, prompt, r).unwrap();
        cache.start_loads().unwrap();
        cache.await_copies().unwrap();
        cache.check_prompt_step().unwrap();
        let reserved = (prompt.len() + output.len() + 1) as u32;
        r.admit_with_prefix(id, seq, reserved, &a.blocks).unwrap();
        assert_eq!(r.prefix(id).unwrap(), a.cached());
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(output);
        cache.finish(key, salt, &tokens, prompt.len(), r, id).unwrap();
        unsafe { r.retire_quiescent(id, seq) }.unwrap();
        cache.check_events(r).unwrap();
        a.cached()
    }

    /// bench_serving's warmup (8-rank serving run): many identical 8,192-token prompts,
    /// admitted and finished in overlapping order. Probe of the invariant failure
    /// "protected 8064 / prefix 7936 exceed the 7936 cached slots".
    #[test]
    fn identical_long_prompts_in_overlapping_order() {
        let prompt: Vec<u32> = (0..8192u32).map(|i| (i * 7919) % 150000).collect();
        for bigram in [false, true] {
            for same_output in [true, false] {
                for overlap in [1usize, 2, 4] {
                    let mut r = requests(1 << 20);
                    let mut cache = RankCache::new(bigram, None).unwrap();
                    let mut key = 0u64;
                    let mut outcome = Ok(());
                    'rounds: for _round in 0..3 {
                        let mut live = Vec::new();
                        for _ in 0..overlap {
                            key += 1;
                            let a = cache.admit(key, None, &prompt, &mut r).unwrap();
                            let output: Vec<u32> = if same_output { (900..916).collect() } else { (0..16).map(|i| 1000 + key as u32 * 16 + i).collect() };
                            let reserved = (prompt.len() + output.len() + 1) as u32;
                            r.admit_with_prefix(key as u32, key * 8, reserved, &a.blocks).unwrap();
                            live.push((key, output, a.hit.device_len));
                        }
                        for (k, output, hit) in live {
                            let mut tokens = prompt.clone();
                            tokens.extend_from_slice(&output);
                            if let Err(e) = cache.finish(k, None, &tokens, prompt.len(), &mut r, k as u32) {
                                outcome = Err(format!("key {k} hit {hit}: {e}"));
                                break 'rounds;
                            }
                            unsafe { r.retire_quiescent(k as u32, k * 8) }.unwrap();
                        }
                    }
                    eprintln!("bigram={bigram} same_output={same_output} overlap={overlap}: {outcome:?}");
                }
            }
        }
    }

    /// The exact order rank 5 saw in that warmup: one request alone, 31 identical
    /// ones admitted before it finished, then hits admitted between the duplicates' finishes.
    #[test]
    fn hits_admitted_between_duplicate_finishes() {
        let prompt: Vec<u32> = (0..8192u32).map(|i| (i * 7919) % 150000).collect();
        for bigram in [false, true] {
            for same_output in [true, false] {
                let mut r = requests_with(1 << 20, 32);
                let mut cache = RankCache::new(bigram, None).unwrap();
                let out = |k: u64| -> Vec<u32> { if same_output { (900..932).collect() } else { (0..32).map(|i| 1000 + k as u32 * 32 + i).collect() } };
                let mut hits = std::collections::HashMap::new();
                let mut admit = |cache: &mut RankCache, r: &mut Requests, k: u64| {
                    let a = cache.admit(k, None, &prompt, r).unwrap();
                    r.admit_with_prefix(k as u32, k * 8, (prompt.len() + 33) as u32, &a.blocks).unwrap();
                    a.hit.device_len
                };
                let finish = |cache: &mut RankCache, r: &mut Requests, k: u64| -> std::result::Result<(), String> {
                    let mut tokens = prompt.clone();
                    tokens.extend(out(k));
                    cache.finish(k, None, &tokens, prompt.len(), r, k as u32).map_err(|e| format!("key {k}: {e}"))?;
                    unsafe { r.retire_quiescent(k as u32, k * 8) }.unwrap();
                    Ok(())
                };
                let mut outcome = Ok(());
                hits.insert(2, admit(&mut cache, &mut r, 2));
                for k in 3..=33 { hits.insert(k, admit(&mut cache, &mut r, k)); }
                let order: Vec<(char, u64)> = vec![('f', 2), ('a', 34), ('f', 3), ('a', 35), ('f', 4), ('a', 36), ('f', 5), ('a', 59)]
                    .into_iter().chain((6..=33).map(|k| ('f', k))).chain([34, 35, 36, 59].map(|k| ('f', k))).collect();
                for (op, k) in order {
                    if op == 'a' { hits.insert(k, admit(&mut cache, &mut r, k)); continue; }
                    if let Err(e) = finish(&mut cache, &mut r, k) { outcome = Err(e); break; }
                }
                eprintln!("bigram={bigram} same_output={same_output}: hits 34={:?} {outcome:?}", hits.get(&34));
            }
        }
    }

    /// A request admitted with a hit that retires before its remaining prefill ran (cancelled
    /// while active: it retires later with only its committed tokens). This broke the tree
    /// invariant and stopped the service (bench_serving warmup, rank 5: "protected 8064 /
    /// prefix 7936 exceed the 7936 cached slots").
    #[test]
    fn a_hit_request_retired_before_its_prefill() {
        let prompt: Vec<u32> = (0..8192u32).map(|i| (i * 7919) % 150000).collect();
        for bigram in [false, true] {
            for committed in [8064usize, 8000, 8191, 8192] {
                let mut r = requests_with(1 << 20, 32);
                let mut cache = RankCache::new(bigram, None).unwrap();
                let a = cache.admit(1, None, &prompt, &mut r).unwrap();
                r.admit_with_prefix(1, 8, (prompt.len() + 33) as u32, &a.blocks).unwrap();
                let mut tokens = prompt.clone();
                tokens.extend(900..932u32);
                cache.finish(1, None, &tokens, prompt.len(), &mut r, 1).unwrap();
                unsafe { r.retire_quiescent(1, 8) }.unwrap();
                let b = cache.admit(2, None, &prompt, &mut r).unwrap();
                r.admit_with_prefix(2, 16, (prompt.len() + 33) as u32, &b.blocks).unwrap();
                assert_eq!(b.hit.device_len, 8064);
                cache.finish(2, None, &prompt[..committed], prompt.len(), &mut r, 2)
                    .unwrap_or_else(|e| panic!("bigram={bigram} committed={committed}: {e}"));
                unsafe { r.retire_quiescent(2, 16) }.unwrap();
                assert_eq!(cache.held_locks(), 0, "bigram={bigram} committed={committed}");
                r.check_cache_counts().unwrap();
                // The cached pages stay whole: a third request hits them, and evicting all of
                // them returns every page to the pool.
                let c = cache.admit(3, None, &prompt, &mut r).unwrap();
                assert_eq!(c.hit.device_len, 8064);
                cache.release(3, &mut r).unwrap();
                cache.evict(1 << 30, &mut r).unwrap();
                assert_eq!(r.available_tokens(), 1 << 20, "bigram={bigram} committed={committed}");
            }
        }
    }

    /// A waiting request's look at the cache reports its hit, takes no lock and no page, and
    /// keeps the prefix from the next eviction.
    #[test]
    fn a_peek_reports_the_hit_and_keeps_it_from_the_next_eviction() {
        for bigram in [false, true] {
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, None).unwrap();
            let prompts: Vec<Vec<u32>> = (0..2u32).map(|p| (0..300).map(|i| 1000 * (p + 1) + i).collect()).collect();
            for (k, p) in prompts.iter().enumerate() {
                assert_eq!(cache.peek(None, p).unwrap(), 0);
                serve(&mut cache, &mut r, k as u64 + 1, 8 * k as u64, p, &[5]);
            }
            let free = r.available_tokens();
            assert_eq!(cache.peek(None, &prompts[0]).unwrap(), 256, "bigram={bigram}");
            assert_eq!(cache.peek(Some("other"), &prompts[0]).unwrap(), 0, "bigram={bigram}");
            assert_eq!((cache.held_locks(), r.available_tokens()), (0, free), "bigram={bigram}");
            // The first prompt is the older one; the look made it the more recent.
            cache.evict(256, &mut r).unwrap();
            assert_eq!(cache.peek(None, &prompts[0]).unwrap(), 256, "bigram={bigram}");
            assert_eq!(cache.peek(None, &prompts[1]).unwrap(), 0, "bigram={bigram}");
            r.check_cache_counts().unwrap();
        }
    }

    #[test]
    fn a_repeated_prompt_hits_its_pages_and_the_pool_stays_balanced() {
        for bigram in [false, true] {
            let mut r = requests(4096);
            let mut cache = RankCache::new(bigram, None).unwrap();
            let prompt: Vec<u32> = (0..300).collect();
            let output: Vec<u32> = (900..1000).collect();
            // 400 tokens: three whole pages enter the tree, the last partial one does not.
            assert_eq!(serve(&mut cache, &mut r, 1, 0, &prompt, &output), 0);
            r.check_cache_counts().unwrap();
            // The second request hits the two whole pages below the last prompt token.
            assert_eq!(serve(&mut cache, &mut r, 2, 8, &prompt, &[902]), 256);
            r.check_cache_counts().unwrap();
            // A continuation of the first request also hits its output's pages.
            let mut follow = prompt.clone();
            follow.extend(&output);
            follow.extend(100..200u32);
            let hit = serve(&mut cache, &mut r, 3, 16, &follow, &[]);
            assert_eq!(hit, 384);
            assert_eq!(cache.held_locks(), 0);
            r.check_cache_counts().unwrap();
            // Evicting everything returns every page to the pool.
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 4096);
            r.check_cache_counts().unwrap();
        }
    }

    /// An eviction for an allocation frees what it needs, least recently used first. It used to
    /// empty the whole tree: the pool's free size did not count the pages the walk had freed
    /// until the next settle, so the walk never reached its target.
    #[test]
    fn an_eviction_frees_what_it_needs_not_the_whole_tree() {
        for bigram in [false, true] {
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, None).unwrap();
            // Four prompts with nothing in common: two whole pages each enter the tree.
            let prompts: Vec<Vec<u32>> = (0..4u32).map(|p| (0..300).map(|i| 1000 * (p + 1) + i).collect()).collect();
            for (k, p) in prompts.iter().enumerate() {
                assert_eq!(serve(&mut cache, &mut r, k as u64 + 1, 8 * k as u64, p, &[5]), 0);
            }
            r.check_cache_counts().unwrap();
            let free = r.available_tokens();
            let evicted = cache.evict(128, &mut r).unwrap();
            assert!((128..4 * 256).contains(&evicted), "bigram={bigram}: evicted {evicted} of {} cached tokens", 4 * 256);
            assert_eq!(r.available_tokens() as usize, free as usize + evicted, "bigram={bigram}");
            r.check_cache_counts().unwrap();
            // The most recent prompt still hits; the least recent one went first.
            assert_eq!(serve(&mut cache, &mut r, 9, 64, &prompts[3], &[5]), 256, "bigram={bigram}");
            assert_eq!(serve(&mut cache, &mut r, 10, 72, &prompts[0], &[5]), 0, "bigram={bigram}");
            assert_eq!(cache.held_locks(), 0);
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 8192, "bigram={bigram}");
        }
    }

    /// testkit correctness.cache_equiv.device (failed before this fix): a cold request with a
    /// fresh `cache_salt` hit the pages of the same prompt under another salt. Pages are
    /// shared within a salt only; no salt and the empty salt are the same namespace.
    #[test]
    fn pages_are_shared_within_a_salt_only() {
        for bigram in [false, true] {
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, None).unwrap();
            let prompt: Vec<u32> = (0..300).collect();
            assert_eq!(serve_salted(&mut cache, &mut r, 1, Some("tenant-a"), 0, &prompt, &[5]), 0);
            assert_eq!(serve_salted(&mut cache, &mut r, 2, Some("tenant-b"), 8, &prompt, &[5]), 0);
            assert_eq!(serve_salted(&mut cache, &mut r, 3, None, 16, &prompt, &[5]), 0);
            assert_eq!(serve_salted(&mut cache, &mut r, 4, Some("tenant-a"), 24, &prompt, &[5]), 256);
            assert_eq!(serve_salted(&mut cache, &mut r, 5, Some("tenant-b"), 32, &prompt, &[5]), 256);
            assert_eq!(serve_salted(&mut cache, &mut r, 6, Some(""), 40, &prompt, &[5]), 256);
            assert_eq!(cache.held_locks(), 0);
            r.check_cache_counts().unwrap();
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 8192);
        }
    }

    #[test]
    fn an_unadmitted_match_releases_its_lock_and_holds_nothing() {
        let mut r = requests(4096);
        let mut cache = RankCache::new(true, None).unwrap();
        let prompt: Vec<u32> = (0..300).collect();
        serve(&mut cache, &mut r, 1, 0, &prompt, &[5]);
        let before = r.available_tokens();
        let a = cache.admit(7, None, &prompt, &mut r).unwrap();
        assert_eq!(a.hit.device_len, 256);
        assert_eq!(cache.held_locks(), 1);
        cache.release(7, &mut r).unwrap();
        assert_eq!(cache.held_locks(), 0);
        assert_eq!(r.available_tokens(), before);
        r.check_cache_counts().unwrap();
    }

    /// The pages `/metrics` calls in use, as vLLM's KV cache usage: a request's own, and the
    /// cached ones it reads, once however many requests read them; cached pages nobody reads
    /// are not.
    #[test]
    fn cached_pages_nobody_reads_are_not_in_use() {
        for bigram in [false, true] {
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, None).unwrap();
            let prompt: Vec<u32> = (0..300).collect();
            assert_eq!(kv_pages_used(&r, Some(&cache)), 0, "bigram={bigram}");
            run(&mut cache, &mut r, 1, &prompt, &[5]);
            assert_eq!(r.available_tokens(), 8192 - 256, "bigram={bigram}: the cache holds two pages");
            assert_eq!(kv_pages_used(&r, Some(&cache)), 0, "bigram={bigram}: nobody reads them");
            for key in [7, 8] {
                assert_eq!(cache.admit(key, None, &prompt, &mut r).unwrap().hit.device_len, 256);
                assert_eq!(kv_pages_used(&r, Some(&cache)), 2, "bigram={bigram} request {key}");
            }
            cache.release(8, &mut r).unwrap();
            assert_eq!(kv_pages_used(&r, Some(&cache)), 2, "bigram={bigram}: the other still reads them");
            cache.release(7, &mut r).unwrap();
            assert_eq!(kv_pages_used(&r, Some(&cache)), 0, "bigram={bigram}");
        }
        // Without a cache: what the admitted requests reserved.
        let mut r = requests(8192);
        r.admit_with_prefix(1, 8, 300, &[]).unwrap();
        assert_eq!(kv_pages_used(&r, None), 3);
        unsafe { r.retire_quiescent(1, 8) }.unwrap();
        assert_eq!(kv_pages_used(&r, None), 0);
    }

    #[test]
    fn page_slots_round_trip_through_blocks() {
        let table = [5, 2, 9];
        let slots = slots_of(&table, 256).to_vec();
        assert_eq!(blocks_of(&slots).unwrap(), vec![5, 2]);
        assert!(blocks_of(&slots[..200]).is_err());
        let mut broken = slots.clone();
        broken.swap(3, 4);
        assert!(blocks_of(&broken).is_err());
    }

    // -- host and disk tiers (in-memory copier) ------------------------------------------

    use crate::forward_device::capacity_l2::{AnyCopier, MemoryCopier, MemoryHostIo};

    fn tier(copier: &Arc<MemoryCopier>, pages: u32, disk: Option<&std::path::Path>) -> HostTier {
        HostTier {
            copier: AnyCopier::new(Arc::clone(copier)),
            pages,
            page_bytes: PAGE as u64 * 8,
            write_policy: WritePolicy::WriteThrough,
            write_back_async: false,
            disk: disk.map(|dir| DiskTier {
                dir: dir.to_path_buf(),
                bytes: 1 << 30,
                host_io: Arc::new(MemoryHostIo(Arc::clone(copier))),
                kv_format: "test".into(),
                files: None,
            }),
        }
    }

    /// Admit and run a request, returning its admission and its table's blocks.
    fn run(cache: &mut RankCache, r: &mut Requests, key: u64, prompt: &[u32], output: &[u32]) -> (Admission, Vec<u32>) {
        let id = key as u32;
        let a = cache.admit(key, None, prompt, r).unwrap();
        cache.start_loads().unwrap();
        cache.await_copies().unwrap();
        cache.check_prompt_step().unwrap();
        r.admit_with_prefix(id, key * 8, (prompt.len() + output.len() + 1) as u32, &a.blocks).unwrap();
        assert_eq!(r.prefix(id).unwrap(), a.cached());
        let table = r.table(id).unwrap().to_vec();
        let mut tokens = prompt.to_vec();
        tokens.extend_from_slice(output);
        cache.finish(key, None, &tokens, prompt.len(), r, id).unwrap();
        unsafe { r.retire_quiescent(id, key * 8) }.unwrap();
        cache.check_events(r).unwrap();
        (a, table)
    }

    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glm53-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Write-through, then a device eviction: the next match hits the host copy, loads it
    /// into pages the pool lent, and those pages carry the original pages' bytes.
    #[test]
    fn evicted_pages_come_back_from_the_host_tier_with_their_bytes() {
        for bigram in [false, true] {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, Some(tier(&copier, 64, None))).unwrap();
            assert_eq!(cache.tiers(), (true, false));
            let prompt: Vec<u32> = (0..300).collect();
            let (first, table) = run(&mut cache, &mut r, 1, &prompt, &(900..1000).collect::<Vec<u32>>());
            assert_eq!(first.cached(), 0);
            assert_eq!(cache.pending(), 0);
            assert!(cache.counters().host_backup_tokens >= 256, "bigram={bigram}");
            // Every device page goes; the host copies stay.
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 8192);
            let (second, _) = run(&mut cache, &mut r, 2, &prompt, &[5]);
            assert_eq!((second.hit.device_len, second.hit.host_len), (0, 256), "bigram={bigram}");
            assert_eq!(cache.counters().host_hit_tokens, 256);
            let device = copier.device.lock().unwrap().clone();
            for (i, &block) in second.blocks.iter().enumerate() {
                assert_eq!(device[&block], MemoryCopier::seed(table[i]), "bigram={bigram} page {i}");
            }
            assert_eq!(cache.held_locks(), 0);
            r.check_cache_counts().unwrap();
            // The loaded pages are device pages again: a third request hits them on the device.
            let (third, _) = run(&mut cache, &mut r, 3, &prompt, &[5]);
            assert_eq!((third.hit.device_len, third.hit.host_len), (256, 0), "bigram={bigram}");
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(r.available_tokens(), 8192);
            r.check_cache_counts().unwrap();
        }
    }

    /// Write-back: a finished request copies nothing; the device eviction copies the pages to
    /// the host first, and they come back with their bytes. A page the host still holds is not
    /// copied again.
    #[test]
    fn write_back_copies_pages_when_the_device_evicts_them() {
        for bigram in [false, true] {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(8192);
            let mut t = tier(&copier, 64, None);
            t.write_policy = WritePolicy::WriteBack;
            let mut cache = RankCache::new(bigram, Some(t)).unwrap();
            let prompt: Vec<u32> = (0..300).collect();
            let (_, table) = run(&mut cache, &mut r, 1, &prompt, &[5]);
            assert_eq!((cache.pending(), cache.counters().host_backup_tokens), (0, 0), "bigram={bigram}");
            assert_eq!(r.available_tokens(), 8192 - 256);
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!((cache.pending(), cache.counters().host_backup_tokens), (0, 256), "bigram={bigram}");
            assert!(cache.counters().host_write_back_waits > 0);
            assert_eq!(r.available_tokens(), 8192);
            let (second, _) = run(&mut cache, &mut r, 2, &prompt, &[5]);
            assert_eq!((second.hit.device_len, second.hit.host_len), (0, 256), "bigram={bigram}");
            let device = copier.device.lock().unwrap().clone();
            for (i, &block) in second.blocks.iter().enumerate() {
                assert_eq!(device[&block], MemoryCopier::seed(table[i]), "bigram={bigram} page {i}");
            }
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!(cache.counters().host_backup_tokens, 256, "bigram={bigram}");
            assert_eq!((r.available_tokens(), cache.held_locks()), (8192, 0));
            r.check_cache_counts().unwrap();
        }
    }

    /// Write-back with a host tier smaller than what the device evicts: the device pages are
    /// freed all the same and nothing stays locked. Older host pages make room for the newest
    /// ones; pages that cannot fit at all are dropped and counted.
    #[test]
    fn write_back_frees_device_pages_when_the_host_is_full() {
        for (host_pages, backed_up, dropped, hits) in [(3, 1024, 0, [0, 0, 0, 256]), (1, 0, 1024, [0; 4])] {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(8192);
            let mut t = tier(&copier, host_pages, None);
            t.write_policy = WritePolicy::WriteBack;
            let mut cache = RankCache::new(true, Some(t)).unwrap();
            let prompt = |k: u32| (k * 1000..k * 1000 + 300).collect::<Vec<u32>>();
            for k in 0..4 {
                run(&mut cache, &mut r, u64::from(k) + 1, &prompt(k), &[5]);
            }
            assert_eq!(r.available_tokens(), 8192 - 4 * 256);
            cache.evict(1 << 20, &mut r).unwrap();
            assert_eq!((r.available_tokens(), cache.pending(), cache.held_locks()), (8192, 0, 0));
            r.check_cache_counts().unwrap();
            let c = cache.counters();
            assert_eq!((c.host_backup_tokens, c.host_write_back_dropped_tokens), (backed_up, dropped));
            let hit = [0, 1, 2, 3].map(|k| run(&mut cache, &mut r, u64::from(k) + 11, &prompt(k), &[5]).0.hit.host_len);
            assert_eq!(hit, hits, "{host_pages} host pages");
        }
    }

    /// Write-back without a wait, on a copier whose copies land only when something waits for
    /// them: the eviction frees the pages at once, and a prompt step that writes them is
    /// refused until the forward stream waits for the copies. With the wait the host copies
    /// keep the evicted pages' bytes; a step that wrote without it would spoil them.
    #[test]
    fn a_prompt_step_waits_for_the_write_backs_of_the_pages_it_writes() {
        for waits in [true, false] {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(1024);
            let mut t = tier(&copier, 64, None);
            (t.write_policy, t.write_back_async) = (WritePolicy::WriteBack, true);
            let mut cache = RankCache::new(true, Some(t)).unwrap();
            let old: Vec<u32> = (0..900).collect();
            let (_, table) = run(&mut cache, &mut r, 1, &old, &[5]);
            copier.set_lazy(true);
            // A request that needs every page: the old ones are evicted under a running copy.
            let new: Vec<u32> = (5000..6000).collect();
            let a = cache.admit(2, None, &new, &mut r).unwrap();
            assert!(cache.make_room(1005, a.blocks.len(), &mut r).unwrap());
            cache.start_loads().unwrap();
            r.admit_with_prefix(2, 16, 1005, &a.blocks).unwrap();
            let pages = r.table(2).unwrap().to_vec();
            assert!(table[..7].iter().all(|p| pages.contains(p)));
            assert_eq!((cache.counters().host_backup_tokens, cache.counters().host_write_back_waits), (896, 0));
            // Decode steps of other requests may run here; a prompt step may not.
            assert!(cache.check_prompt_step().is_err());
            if waits {
                assert_eq!(cache.await_copies().unwrap(), Awaited { loads: false, write_backs: true });
                cache.check_prompt_step().unwrap();
            }
            // The prompt step writes its pages, then whatever is still running lands.
            pages.iter().for_each(|&p| copier.write(p, 7));
            copier.set_lazy(false);
            cache.check_events(&mut r).unwrap();
            cache.finish(2, None, &new, new.len(), &mut r, 2).unwrap();
            unsafe { r.retire_quiescent(2, 16) }.unwrap();
            let (again, _) = run(&mut cache, &mut r, 3, &old, &[5]);
            assert_eq!(again.hit.host_len, 896);
            let intact = again.blocks.iter().enumerate().all(|(i, &b)| copier.read(b) == MemoryCopier::seed(table[i]));
            assert_eq!(intact, waits);
            r.check_cache_counts().unwrap();
        }
    }

    /// Pages evicted under a running copy come back from the host at once: the load-back runs
    /// after the copy, also when its own target pages are ones that copy still reads.
    #[test]
    fn a_load_back_runs_after_the_write_back_of_its_pages() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1024);
        let mut t = tier(&copier, 64, None);
        (t.write_policy, t.write_back_async) = (WritePolicy::WriteBack, true);
        let mut cache = RankCache::new(true, Some(t)).unwrap();
        let prompt: Vec<u32> = (0..900).collect();
        let (_, table) = run(&mut cache, &mut r, 1, &prompt, &[5]);
        copier.set_lazy(true);
        cache.evict(1 << 20, &mut r).unwrap();
        let a = cache.admit(2, None, &prompt, &mut r).unwrap();
        assert_eq!((a.hit.device_len, a.hit.host_len), (0, 896));
        cache.start_loads().unwrap();
        assert!(cache.check_prompt_step().is_err());
        assert!(cache.await_copies().unwrap().loads);
        cache.check_prompt_step().unwrap();
        for (i, &block) in a.blocks.iter().enumerate() {
            assert_eq!(copier.read(block), MemoryCopier::seed(table[i]), "page {i}");
        }
        copier.set_lazy(false);
        cache.release(2, &mut r).unwrap();
        cache.check_events(&mut r).unwrap();
        cache.evict(1 << 20, &mut r).unwrap();
        assert_eq!((r.available_tokens(), cache.held_locks()), (1024, 0));
        r.check_cache_counts().unwrap();
    }

    /// The cache over copies issued by threads of their own, each landing late: prompts that
    /// evict each other from a small device pool get their own pages back from the host every
    /// time, under each write policy.
    #[test]
    fn pages_keep_their_bytes_when_copies_run_on_their_own_threads() {
        use crate::forward_device::capacity_copy_thread::ThreadedCopier;
        use crate::forward_device::capacity_l2::SlowCopier;
        for (policy, no_wait) in [(WritePolicy::WriteThrough, false), (WritePolicy::WriteBack, false), (WritePolicy::WriteBack, true)] {
            let copier = Arc::new(MemoryCopier::default());
            let slow = Arc::new(SlowCopier(Arc::clone(&copier), Duration::from_millis(1)));
            let mut t = tier(&copier, 64, None);
            (t.copier, t.write_policy, t.write_back_async) = (AnyCopier::new(Arc::new(ThreadedCopier::new(slow))), policy, no_wait);
            let mut r = requests(1024);
            let mut cache = RankCache::new(true, Some(t)).unwrap();
            let pages = [7u32, 3, 5, 6, 4];
            let value = |prompt: u32, page: usize| u64::from(prompt) << 32 | page as u64;
            let (mut key, mut host, mut seed) = (0u64, 0u32, 11u32);
            for round in 0..80 {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let k = (seed >> 16) % 5;
                let len = pages[k as usize] * 128 + 4;
                let prompt: Vec<u32> = (k * 10_000..k * 10_000 + len).collect();
                key += 1;
                let a = cache.admit(key, None, &prompt, &mut r).unwrap();
                // Write-through locks pages until their copy lands.
                let began = Instant::now();
                while !cache.make_room(len + 2, a.blocks.len(), &mut r).unwrap() {
                    assert!(began.elapsed() < Duration::from_secs(10), "{policy:?} round {round}: no room");
                    cache.check_events(&mut r).unwrap();
                }
                cache.start_loads().unwrap();
                cache.await_copies().unwrap();
                cache.check_prompt_step().unwrap();
                r.admit_with_prefix(key as u32, key * 8, len + 2, &a.blocks).unwrap();
                let table = r.table(key as u32).unwrap().to_vec();
                for (i, &block) in table.iter().enumerate() {
                    if i < a.blocks.len() {
                        assert_eq!(copier.read(block), value(k, i), "{policy:?} {no_wait} round {round} page {i}");
                    } else {
                        copier.write(block, value(k, i));
                    }
                }
                host += a.hit.host_len;
                cache.finish(key, None, &prompt, prompt.len(), &mut r, key as u32).unwrap();
                unsafe { r.retire_quiescent(key as u32, key * 8) }.unwrap();
                cache.check_events(&mut r).unwrap();
            }
            assert!(host > 40 * 128, "{policy:?} {no_wait}: {host} tokens from the host");
            drain(&mut cache, &mut r);
            r.check_cache_counts().unwrap();
        }
    }

    /// A request gets every page it will write at admission, so a step without prompt rows
    /// never writes a page that an eviction freed since ([`RankCache::await_copies`]).
    #[test]
    fn a_request_gets_all_its_pages_at_admission() {
        let mut r = requests(4096);
        let mut cache = RankCache::new(true, None).unwrap();
        let prompt: Vec<u32> = (0..300).collect();
        serve(&mut cache, &mut r, 1, 0, &prompt, &[5]);
        for (key, seq) in [(2, 8), (3, 16)] {
            let a = cache.admit(key, None, &prompt, &mut r).unwrap();
            let reserved = 300 + 500 + 4;
            r.admit_with_prefix(key as u32, seq, reserved, if key == 2 { &a.blocks } else { &[] }).unwrap();
            assert_eq!(r.table(key as u32).unwrap().len(), reserved.div_ceil(PAGE as u32) as usize);
        }
    }

    /// Write-back locks no finished page while a copy is in flight, so a request that needs
    /// them fits at once (write-through keeps it queued until the copy lands).
    #[test]
    fn write_back_leaves_finished_pages_evictable() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1024);
        let mut t = tier(&copier, 64, None);
        t.write_policy = WritePolicy::WriteBack;
        let mut cache = RankCache::new(true, Some(t)).unwrap();
        run(&mut cache, &mut r, 1, &(0..300).collect::<Vec<u32>>(), &[5]);
        let a = cache.admit(2, None, &(5000..5900).collect::<Vec<u32>>(), &mut r).unwrap();
        assert!(cache.make_room(1024, a.blocks.len(), &mut r).unwrap());
        assert_eq!(r.available_tokens(), 1024);
        cache.release(2, &mut r).unwrap();
        r.check_cache_counts().unwrap();
    }

    /// A load-back that finds no free page to load into is a device miss, not an error.
    #[test]
    fn a_host_hit_without_free_pages_is_a_miss() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1024);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, None))).unwrap();
        let prompt: Vec<u32> = (0..300).collect();
        run(&mut cache, &mut r, 1, &prompt, &[5]);
        cache.evict(1 << 20, &mut r).unwrap();
        // Hold every free block, as running requests would.
        let free_pages = r.available_tokens() / PAGE as u32;
        let held = r.pool_mut().tree_alloc(free_pages).unwrap();
        let a = cache.admit(2, None, &prompt, &mut r).unwrap();
        assert_eq!(a.cached(), 0);
        cache.release(2, &mut r).unwrap();
        r.pool_mut().tree_drop(&held).unwrap();
        assert_eq!(r.available_tokens(), 1024);
        r.check_cache_counts().unwrap();
    }

    /// `/flush_cache`: `device` keeps the host copies (the next match loads them back), `host`
    /// drops them, `all` drops both.
    #[test]
    fn flush_tiers_drop_what_they_name() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, None))).unwrap();
        let prompt: Vec<u32> = (0..300).collect();
        run(&mut cache, &mut r, 1, &prompt, &[5]);
        let wait = Duration::from_millis(10);
        assert!(matches!(cache.flush(true, false, &mut r, wait).unwrap(), FlushOutcome::Flushed { device: 256, host: 0 }));
        assert_eq!(r.available_tokens(), 8192);
        let (a, _) = run(&mut cache, &mut r, 2, &prompt, &[5]);
        assert_eq!(a.hit.host_len, 256);
        assert!(matches!(cache.flush(false, true, &mut r, wait).unwrap(), FlushOutcome::Flushed { device: 0, .. }));
        assert!(matches!(cache.flush(true, true, &mut r, wait).unwrap(), FlushOutcome::Flushed { .. }));
        let (b, _) = run(&mut cache, &mut r, 3, &prompt, &[5]);
        assert_eq!(b.cached(), 0);
        assert_eq!(r.available_tokens(), 8192 - 256);
        r.check_cache_counts().unwrap();
    }

    /// The disk tier survives a restart: a new cache over the same directory (and empty host
    /// memory) prefetches the pages into its host tier and loads them back.
    #[test]
    fn pages_survive_a_restart_through_the_disk_tier() {
        for bigram in [true, false] {
            restart_through_the_disk_tier(bigram);
        }
    }

    fn restart_through_the_disk_tier(bigram: bool) {
        let dir = scratch_dir(if bigram { "restart-bigram" } else { "restart-token" });
        let prompt: Vec<u32> = (0..300).collect();
        let table = {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(8192);
            let mut cache = RankCache::new(bigram, Some(tier(&copier, 64, Some(&dir)))).unwrap();
            assert_eq!(cache.tiers(), (true, true));
            let (_, table) = run(&mut cache, &mut r, 1, &prompt, &[5]);
            let deadline = Instant::now() + Duration::from_secs(10);
            while cache.pending() > 0 && Instant::now() < deadline {
                cache.check_events(&mut r).unwrap();
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(cache.pending(), 0);
            assert!(cache.counters().disk_backup_pages >= 2);
            table
        };
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut cache = RankCache::new(bigram, Some(tier(&copier, 64, Some(&dir)))).unwrap();
        let (a, _) = run(&mut cache, &mut r, 2, &prompt, &[5]);
        assert_eq!(a.hit.host_len, 256, "bigram={bigram}");
        assert!(cache.counters().disk_prefetched_tokens >= 256);
        let device = copier.device.lock().unwrap().clone();
        for (i, &block) in a.blocks.iter().enumerate() {
            assert_eq!(device[&block], MemoryCopier::seed(table[i]), "page {i}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Files of another layout (here: token keys against bigram keys) never match.
    #[test]
    fn the_disk_format_tag_names_the_key_scheme_and_the_layout_version() {
        assert_ne!(storage_format_tag("fp8-mla576-idx132", true), storage_format_tag("fp8-mla576-idx132", false));
        assert_ne!(storage_format_tag("fp8-mla576-idx132", true), storage_format_tag("bf16-mla576-idx132", true));
        assert!(storage_format_tag("fp8-mla576-idx132", true).ends_with(&format!("-l{LAYOUT_VERSION}")));
        let dir = scratch_dir("tag");
        let prompt: Vec<u32> = (0..300).collect();
        {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(8192);
            let mut cache = RankCache::new(false, Some(tier(&copier, 64, Some(&dir)))).unwrap();
            run(&mut cache, &mut r, 1, &prompt, &[5]);
            let deadline = Instant::now() + Duration::from_secs(10);
            while cache.pending() > 0 && Instant::now() < deadline {
                cache.check_events(&mut r).unwrap();
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, Some(&dir)))).unwrap();
        let (a, _) = run(&mut cache, &mut r, 2, &prompt, &[5]);
        assert_eq!(a.cached(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Wait until the copies in flight landed (write-throughs, disk backups).
    fn drain(cache: &mut RankCache, r: &mut Requests) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while cache.pending() > 0 && Instant::now() < deadline {
            cache.check_events(r).unwrap();
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(cache.pending(), 0);
    }

    /// Files of another KV format, as after a `LAYOUT_VERSION` bump, are all misses.
    #[test]
    fn files_of_another_format_all_miss() {
        let dir = scratch_dir("format");
        let prompt: Vec<u32> = (0..300).collect();
        let with = |copier: &Arc<MemoryCopier>, kv: &str| {
            let mut t = tier(copier, 64, Some(&dir));
            t.disk.as_mut().unwrap().kv_format = kv.into();
            t
        };
        {
            let copier = Arc::new(MemoryCopier::default());
            let mut r = requests(8192);
            let mut cache = RankCache::new(true, Some(with(&copier, "old"))).unwrap();
            run(&mut cache, &mut r, 1, &prompt, &[5]);
            drain(&mut cache, &mut r);
        }
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut cache = RankCache::new(true, Some(with(&copier, "new"))).unwrap();
        let (a, _) = run(&mut cache, &mut r, 2, &prompt, &[5]);
        assert_eq!(a.cached(), 0);
        assert_eq!(cache.counters().disk_prefetched_tokens, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A disk that answers slowly: every page exists, after `delay`.
    struct SlowFiles {
        delay: Duration,
    }
    impl inferground_cache::storage::StorageBackend for SlowFiles {
        fn exists(&self, _hash: &str, _pool: Option<&str>) -> bool {
            std::thread::sleep(self.delay);
            true
        }
        fn get(&self, _hash: &str, _pool: Option<&str>, _dst: &mut [u8]) -> bool {
            std::thread::sleep(self.delay);
            true
        }
        fn set(&self, _hash: &str, _pool: Option<&str>, _src: &[u8]) -> bool {
            true
        }
        fn exists_prefix(
            &self,
            hashes: &[String],
            _pools: &[inferground_cache::storage::PoolQuery],
        ) -> inferground_cache::storage::StorageHit {
            std::thread::sleep(self.delay);
            inferground_cache::storage::StorageHit { pages: hashes.len(), per_pool: Vec::new() }
        }
    }

    /// A prefetch past the step's budget is cancelled (the admission is a miss), the step's
    /// later admissions skip the disk, and the next step has its budget again.
    #[test]
    fn a_slow_disk_costs_the_hit_not_the_step() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut t = tier(&copier, 64, Some(std::path::Path::new("/nonexistent")));
        t.disk.as_mut().unwrap().files = Some(Arc::new(SlowFiles { delay: Duration::from_secs(2) }));
        let mut cache = RankCache::new(true, Some(t)).unwrap();
        assert_eq!(cache.tiers(), (true, true));
        cache.set_prefetch_budget(Duration::from_millis(100));
        let prompt: Vec<u32> = (0..300).collect();
        let started = Instant::now();
        let a = cache.admit(1, None, &prompt, &mut r).unwrap();
        assert_eq!(a.cached(), 0);
        let other: Vec<u32> = (1000..1300).collect();
        let b = cache.admit(2, None, &other, &mut r).unwrap();
        assert_eq!(b.cached(), 0);
        assert!(started.elapsed() < Duration::from_millis(1000), "{:?}", started.elapsed());
        cache.release(1, &mut r).unwrap();
        cache.release(2, &mut r).unwrap();
        // The next step: the budget is back (and spent again on the slow disk).
        cache.check_events(&mut r).unwrap();
        let started = Instant::now();
        let c = cache.admit(3, None, &prompt, &mut r).unwrap();
        assert_eq!(c.cached(), 0);
        assert!(started.elapsed() >= Duration::from_millis(100));
        cache.release(3, &mut r).unwrap();
        r.check_cache_counts().unwrap();
    }

    /// `/flush_cache` with a copy that does not land: busy, nothing evicted; once it lands
    /// the flush goes through.
    #[test]
    fn a_flush_with_a_copy_in_flight_is_busy() {
        let copier = Arc::new(MemoryCopier::default());
        copier.hold.store(true, Ordering::Relaxed);
        let mut r = requests(8192);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, None))).unwrap();
        let prompt: Vec<u32> = (0..300).collect();
        run(&mut cache, &mut r, 1, &prompt, &[5]);
        assert!(cache.pending() > 0);
        let wait = Duration::from_millis(20);
        for (device, host) in [(true, false), (false, true), (true, true)] {
            assert!(matches!(cache.flush(device, host, &mut r, wait).unwrap(), FlushOutcome::Busy { write_throughs: 1.., .. }));
        }
        assert_eq!(r.available_tokens(), 8192 - 256);
        copier.hold.store(false, Ordering::Relaxed);
        assert!(matches!(cache.flush(true, false, &mut r, wait).unwrap(), FlushOutcome::Flushed { device: 256, .. }));
        assert_eq!(r.available_tokens(), 8192);
        r.check_cache_counts().unwrap();
    }

    /// A request short of pages only by cached pages a host write-through still locks:
    /// eviction cannot free them, so allocating now fails with NOT_RESIDENT (an 8-rank
    /// C256 run with the host tier on, where the worker treated it as fatal). `make_room`
    /// says no instead, so the request can stay queued; once the copy lands the pages are
    /// evictable and the request fits.
    #[test]
    fn a_write_through_in_flight_keeps_a_request_queued() {
        for bigram in [false, true] {
            let copier = Arc::new(MemoryCopier::default());
            copier.hold.store(true, Ordering::Relaxed);
            let mut r = requests(1024);
            let mut cache = RankCache::new(bigram, Some(tier(&copier, 64, None))).unwrap();
            let first: Vec<u32> = (0..300).collect();
            run(&mut cache, &mut r, 1, &first, &[5]);
            assert!(cache.pending() > 0);
            assert_eq!(r.available_tokens(), 1024 - 256);
            // A whole-pool request with no hit. The first request retired, so its
            // reservation no longer counts, but two of the pool's eight pages are locked.
            let second: Vec<u32> = (5000..5900).collect();
            let reserved = 1024;
            let a = cache.admit(2, None, &second, &mut r).unwrap();
            assert_eq!(a.cached(), 0);
            assert!(!cache.make_room(reserved, a.blocks.len(), &mut r).unwrap());
            assert_eq!(r.available_tokens(), 1024 - 256, "bigram={bigram}");
            // Allocating anyway, as the worker did before.
            let e = r.admit_with_prefix(2, 16, reserved, &a.blocks).unwrap_err();
            assert!(e.to_string().contains("NOT_RESIDENT"), "{e}");
            cache.release(2, &mut r).unwrap();
            // The copy lands: the pages unlock, eviction frees them and the request fits.
            copier.hold.store(false, Ordering::Relaxed);
            drain(&mut cache, &mut r);
            let a = cache.admit(2, None, &second, &mut r).unwrap();
            assert!(cache.make_room(reserved, a.blocks.len(), &mut r).unwrap());
            r.admit_with_prefix(2, 16, reserved, &a.blocks).unwrap();
            assert_eq!(r.available_tokens(), 0);
            cache.release(2, &mut r).unwrap();
            unsafe { r.retire_quiescent(2, 16) }.unwrap();
            r.check_cache_counts().unwrap();
        }
    }

    /// No free page but an evictable device prefix: the load-back evicts it and loads the
    /// host hit into its pages.
    #[test]
    fn a_host_hit_loads_into_pages_it_evicts() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1024);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, None))).unwrap();
        let first: Vec<u32> = (0..300).collect();
        let (_, table) = run(&mut cache, &mut r, 1, &first, &[5]);
        cache.evict(1 << 20, &mut r).unwrap();
        let second: Vec<u32> = (5000..5300).collect();
        run(&mut cache, &mut r, 2, &second, &[5]);
        // Hold every free block: only the second prompt's device pages can make room.
        let free_pages = r.available_tokens() / PAGE as u32;
        let held = r.pool_mut().tree_alloc(free_pages).unwrap();
        let a = cache.admit(3, None, &first, &mut r).unwrap();
        cache.start_loads().unwrap();
        assert_eq!((a.hit.device_len, a.hit.host_len), (0, 256));
        let device = copier.device.lock().unwrap().clone();
        for (i, &block) in a.blocks.iter().enumerate() {
            assert_eq!(device[&block], MemoryCopier::seed(table[i]), "page {i}");
        }
        cache.release(3, &mut r).unwrap();
        r.pool_mut().tree_drop(&held).unwrap();
        // The load-back holds its pages until the step boundary that sees it landed.
        cache.check_events(&mut r).unwrap();
        cache.evict(1 << 20, &mut r).unwrap();
        assert_eq!(r.available_tokens(), 1024);
        r.check_cache_counts().unwrap();
    }

    /// More host hits in one step than there are load-back slots: they load as one copy, which
    /// takes one slot, also while it is in flight.
    #[test]
    fn every_host_hit_of_a_step_loads_as_one_copy() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1 << 16);
        let mut cache = RankCache::new(true, Some(tier(&copier, 256, None))).unwrap();
        let prompts: Vec<Vec<u32>> = (0..6u32).map(|k| (k * 1000..k * 1000 + 300).collect()).collect();
        for (k, p) in prompts.iter().enumerate() {
            run(&mut cache, &mut r, k as u64 + 1, p, &[5]);
        }
        cache.evict(1 << 20, &mut r).unwrap();
        copier.hold.store(true, Ordering::Relaxed);
        copier.log.lock().unwrap().clear();
        for (k, p) in prompts.iter().enumerate() {
            let a = cache.admit(100 + k as u64, None, p, &mut r).unwrap();
            assert_eq!(a.hit.host_len, 256, "admission {k}");
        }
        assert!(copier.log.lock().unwrap().is_empty());
        cache.start_loads().unwrap();
        assert_eq!(*copier.log.lock().unwrap(), vec![(false, 12)]);
        assert_eq!(cache.counters().host_load_slot_full, 0);
        // One wait for all of them, before the first step with prompt rows only.
        assert!(cache.check_prompt_step().is_err());
        assert!(cache.await_copies().unwrap().loads);
        cache.check_prompt_step().unwrap();
        assert!(!cache.await_copies().unwrap().loads);
        copier.hold.store(false, Ordering::Relaxed);
        for k in 0..prompts.len() {
            cache.release(100 + k as u64, &mut r).unwrap();
        }
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.counters().host_hit_tokens, 6 * 256);
        r.check_cache_counts().unwrap();
    }

    /// Load-backs of three steps still in flight: a host hit of the fourth step finds every slot
    /// busy and is a device miss, counted; once the copies land the slots free up again.
    #[test]
    fn host_hits_past_the_load_back_slots_are_counted() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(1 << 16);
        let mut cache = RankCache::new(true, Some(tier(&copier, 256, None))).unwrap();
        let prompts: Vec<Vec<u32>> = (0..5u32).map(|k| (k * 1000..k * 1000 + 300).collect()).collect();
        for (k, p) in prompts.iter().enumerate() {
            run(&mut cache, &mut r, k as u64 + 1, p, &[5]);
        }
        cache.evict(1 << 20, &mut r).unwrap();
        copier.hold.store(true, Ordering::Relaxed);
        let hits: Vec<u32> = (0..4)
            .map(|k| {
                let a = cache.admit(100 + k as u64, None, &prompts[k], &mut r).unwrap();
                cache.start_loads().unwrap();
                cache.check_events(&mut r).unwrap();
                a.hit.host_len
            })
            .collect();
        assert_eq!(hits, vec![256, 256, 256, 0]);
        assert_eq!(cache.counters().host_load_slot_full, 1);
        cache.release(103, &mut r).unwrap();
        copier.hold.store(false, Ordering::Relaxed);
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.admit(104, None, &prompts[4], &mut r).unwrap().hit.host_len, 256);
        cache.start_loads().unwrap();
        assert!(cache.await_copies().unwrap().loads);
        for k in [100, 101, 102, 104] {
            cache.release(k, &mut r).unwrap();
        }
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.held_locks(), 0);
        r.check_cache_counts().unwrap();
    }

    /// A request cancelled while its load-back is in flight: its lock goes at once, the
    /// load-back's own lock when the copy lands; nothing leaks.
    #[test]
    fn a_request_cancelled_during_its_load_back() {
        let copier = Arc::new(MemoryCopier::default());
        let mut r = requests(8192);
        let mut cache = RankCache::new(true, Some(tier(&copier, 64, None))).unwrap();
        let prompt: Vec<u32> = (0..300).collect();
        run(&mut cache, &mut r, 1, &prompt, &[5]);
        cache.evict(1 << 20, &mut r).unwrap();
        copier.hold.store(true, Ordering::Relaxed);
        let a = cache.admit(2, None, &prompt, &mut r).unwrap();
        cache.start_loads().unwrap();
        assert_eq!(a.hit.host_len, 256);
        cache.release(2, &mut r).unwrap();
        cache.check_events(&mut r).unwrap();
        copier.hold.store(false, Ordering::Relaxed);
        cache.check_events(&mut r).unwrap();
        assert_eq!(cache.held_locks(), 0);
        // The loaded pages are the tree's: evictable, and the pool balances.
        cache.evict(1 << 20, &mut r).unwrap();
        assert_eq!(r.available_tokens(), 8192);
        r.check_cache_counts().unwrap();
        // And a later request hits them again (from the host).
        let (b, _) = run(&mut cache, &mut r, 3, &prompt, &[5]);
        assert_eq!(b.cached(), 256);
    }
}
